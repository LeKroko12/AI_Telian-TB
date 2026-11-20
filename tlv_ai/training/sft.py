"""Stage 2: Supervised Fine-Tuning (Full SFT oder From-Scratch LoRA) mit Assistant-Loss-Masking."""

from __future__ import annotations

import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader

from tlv_ai.core.config import AppConfig
from tlv_ai.data.extractors import load_sft_records
from tlv_ai.data.shards import SFTDataset, collate_sft_batch
from tlv_ai.model.lora import inject_lora, merge_lora, save_lora_adapter
from tlv_ai.model.transformer import TLVTransformer
from tlv_ai.storage.db import Database
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.training.utils import (
    MetricCallback,
    cosine_lr,
    create_adamw,
    current_vram_gb,
    resolve_device_and_amp,
    safe_perplexity,
)


class SFTConfig(BaseModel):
    base_checkpoint_id: str
    dataset_paths: list[str]
    output_name: str = "tlv-sft"
    use_lora: bool = False
    lora_rank: int = Field(default=8, ge=1, le=128)
    lora_alpha: float = Field(default=16.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    merge_lora_on_save: bool = True
    steps: int = Field(default=100, ge=1, le=200_000)
    max_seq_len: int = Field(default=512, ge=64, le=4096)
    micro_batch_size: int = Field(default=2, ge=1, le=64)
    grad_accum_steps: int = Field(default=4, ge=1, le=128)
    lr: float = Field(default=2e-4, gt=0.0, le=5e-2)
    min_lr: float = Field(default=2e-5, ge=0.0, le=5e-2)
    warmup_steps: int = Field(default=10, ge=0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    gradient_checkpointing: bool = False
    use_bf16: bool = True
    device: str = "auto"
    seed: int = 42


def run_sft(
    cfg: SFTConfig,
    *,
    app_config: AppConfig,
    db: Database,
    on_metric: MetricCallback | None = None,
    stop_event: threading.Event | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    base_ckpt = db.get_checkpoint(cfg.base_checkpoint_id)
    if not base_ckpt:
        raise ValueError(f"Basis-Checkpoint '{cfg.base_checkpoint_id}' nicht gefunden.")

    device, _, amp_ctx_factory = resolve_device_and_amp(cfg.device, cfg.use_bf16)
    tokenizer = TLVTokenizer.load(base_ckpt["tokenizer_path"])
    model = TLVTransformer.load_pretrained(base_ckpt["path"], device=device)

    stage_name = "lora" if cfg.use_lora else "sft"
    if cfg.use_lora:
        inject_lora(
            model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            dropout=cfg.lora_dropout,
        )
    model.set_gradient_checkpointing(cfg.gradient_checkpointing)

    records: list[dict[str, Any]] = []
    for p in cfg.dataset_paths:
        records.extend(load_sft_records(p))
    if not records:
        raise ValueError("Keine SFT-Datensätze gefunden.")

    ds = SFTDataset(records, tokenizer, max_seq_len=min(cfg.max_seq_len, model.config.max_seq_len))
    loader = DataLoader(
        ds,
        batch_size=min(cfg.micro_batch_size, len(ds)),
        shuffle=True,
        collate_fn=partial(collate_sft_batch, pad_id=tokenizer.pad_id),
    )

    optimizer = create_adamw(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    run_rec = db.create_training_run(
        stage=stage_name,
        preset=model.config.preset_name,
        config=cfg.model_dump(),
        total_steps=cfg.steps,
        run_id=run_id,
    )
    rid = run_rec["id"]
    ckpt_id = f"{stage_name}-{rid}"
    ckpt_dir = app_config.checkpoints_path / f"{cfg.output_name}_{ckpt_id}"

    data_iter = iter(loader)

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            return next(data_iter)

    last_loss: float | None = None
    current_step = 0
    stopped = False

    try:
        model.train()
        for step in range(1, cfg.steps + 1):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

            t0 = time.perf_counter()
            lr_now = cosine_lr(
                step - 1,
                total_steps=cfg.steps,
                warmup_steps=cfg.warmup_steps,
                max_lr=cfg.lr,
                min_lr=cfg.min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            tok_count = 0

            for _ in range(cfg.grad_accum_steps):
                x, y = next_batch()
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                tok_count += int((y[:, 1:] != -100).sum().item())

                with amp_ctx_factory():
                    _, loss = model(x, labels=y, chunked_ce=True)
                    assert loss is not None
                    (loss / float(cfg.grad_accum_steps)).backward()
                accum_loss += float(loss.detach().item()) / float(cfg.grad_accum_steps)

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
            )
            optimizer.step()
            current_step = step
            last_loss = accum_loss
            dt = max(time.perf_counter() - t0, 1e-6)
            tps = tok_count / dt
            vram = current_vram_gb(device)
            ppl = safe_perplexity(accum_loss)

            db.add_training_metric(
                run_id=rid,
                step=step,
                train_loss=accum_loss,
                perplexity=ppl,
                lr=lr_now,
                tokens_per_sec=tps,
                vram_gb=vram,
            )
            db.update_training_run(rid, current_step=step, last_train_loss=accum_loss)

            if on_metric:
                on_metric(
                    {
                        "run_id": rid,
                        "stage": stage_name,
                        "step": step,
                        "total_steps": cfg.steps,
                        "train_loss": round(accum_loss, 5),
                        "val_loss": None,
                        "perplexity": round(ppl, 3),
                        "lr": lr_now,
                        "tokens_per_sec": round(tps, 1),
                        "vram_gb": vram,
                    }
                )

        if cfg.use_lora:
            save_lora_adapter(model, ckpt_dir / "lora_adapter", rank=cfg.lora_rank, alpha=cfg.lora_alpha)
            if cfg.merge_lora_on_save:
                merge_lora(model)

        model.save_pretrained(
            ckpt_dir,
            tokenizer=tokenizer,
            metadata={
                "stage": stage_name,
                "parent_id": cfg.base_checkpoint_id,
                "step": current_step,
                "use_lora": cfg.use_lora,
                "train_loss": last_loss,
            },
        )
        ckpt_rec = db.register_checkpoint(
            checkpoint_id=ckpt_id,
            name=cfg.output_name,
            stage=stage_name,
            preset=model.config.preset_name,
            path=str(ckpt_dir),
            tokenizer_path=str(ckpt_dir / "tokenizer.json"),
            parent_id=cfg.base_checkpoint_id,
            param_count=model.count_parameters(),
            step=current_step,
            train_loss=last_loss,
            metadata={"run_id": rid, "use_lora": cfg.use_lora, "samples": len(ds)},
        )
        db.update_training_run(
            rid,
            status="stopped" if stopped else "completed",
            current_step=current_step,
            last_train_loss=last_loss,
            checkpoint_id=ckpt_id,
            finished=True,
        )
        return {
            "run_id": rid,
            "status": "stopped" if stopped else "completed",
            "checkpoint": ckpt_rec,
            "step": current_step,
            "train_loss": last_loss,
        }
    except Exception as exc:
        db.update_training_run(rid, status="failed", error_message=str(exc), finished=True)
        raise
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
