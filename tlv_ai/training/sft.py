"""Stage 2: Supervised Fine-Tuning (Full SFT oder From-Scratch LoRA) mit Val-Split, best/ & Early-Stopping."""

from __future__ import annotations

import copy
import random
import shutil
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader, Subset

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
    val_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    eval_interval: int | None = Field(default=None, ge=1)
    early_stop_patience: int = Field(default=3, ge=0, le=50)
    prefer_best: bool = True
    gradient_checkpointing: bool = False
    use_bf16: bool = True
    device: str = "auto"
    seed: int = 42


@torch.no_grad()
def _evaluate_sft_loss(
    model: TLVTransformer,
    val_loader: DataLoader,
    device: torch.device,
    amp_ctx_factory: Any,
    max_batches: int = 16,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n_batches = 0
    try:
        for idx, (x, y) in enumerate(val_loader):
            if idx >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with amp_ctx_factory():
                _, loss = model(x, labels=y, chunked_ce=True)
            assert loss is not None
            total_loss += float(loss.item())
            n_batches += 1
    finally:
        if was_training:
            model.train()
    return round(total_loss / max(1, n_batches), 5)


def _save_sft_snapshot(
    target_dir: Path,
    model: TLVTransformer,
    tokenizer: TLVTokenizer,
    cfg: SFTConfig,
    metadata: dict[str, Any],
    *,
    mutate_in_place: bool = False,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if cfg.use_lora:
        save_lora_adapter(model, target_dir / "lora_adapter", rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        if cfg.merge_lora_on_save:
            target_model = model if mutate_in_place else copy.deepcopy(model).cpu()
            merge_lora(target_model)
            target_model.save_pretrained(target_dir, tokenizer=tokenizer, metadata=metadata)
            return
    model.save_pretrained(target_dir, tokenizer=tokenizer, metadata=metadata)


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
    if base_ckpt:
        base_dir = Path(base_ckpt["path"])
        tok_path = Path(base_ckpt["tokenizer_path"])
        parent_id = cfg.base_checkpoint_id
        if cfg.prefer_best:
            meta_best = base_ckpt.get("metadata", {}).get("best_path")
            best_cand = Path(meta_best) if meta_best else (base_dir / "best")
            best_val = base_ckpt.get("metadata", {}).get("best_val_loss")
            last_val = base_ckpt.get("val_loss")
            if (best_cand / "model.safetensors").exists() and (
                last_val is None or best_val is None or float(best_val) <= float(last_val)
            ):
                base_dir = best_cand
                if (best_cand / "tokenizer.json").exists():
                    tok_path = best_cand / "tokenizer.json"
    elif Path(cfg.base_checkpoint_id).is_dir():
        base_dir = Path(cfg.base_checkpoint_id)
        tok_path = base_dir / "tokenizer.json"
        parent_id = base_dir.name
    else:
        raise ValueError(f"Basis-Checkpoint '{cfg.base_checkpoint_id}' nicht gefunden.")

    device, _, amp_ctx_factory = resolve_device_and_amp(cfg.device, cfg.use_bf16)
    tokenizer = TLVTokenizer.load(tok_path)
    model = TLVTransformer.load_pretrained(base_dir, device=device)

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

    effective_seq_len = min(cfg.max_seq_len, model.config.max_seq_len)
    try:
        full_ds = SFTDataset(records, tokenizer, max_seq_len=effective_seq_len, drop_incomplete=True)
    except ValueError:
        full_ds = SFTDataset(records, tokenizer, max_seq_len=effective_seq_len, drop_incomplete=False)

    val_ds: Subset | None = None
    train_ds: Any = full_ds
    if cfg.val_ratio > 0.0 and len(full_ds) >= 4:
        indices = list(range(len(full_ds)))
        random.Random(cfg.seed).shuffle(indices)
        n_val = max(1, min(len(indices) - 1, int(round(len(indices) * cfg.val_ratio))))
        val_ds = Subset(full_ds, indices[:n_val])
        train_ds = Subset(full_ds, indices[n_val:])

    collate_fn = partial(collate_sft_batch, pad_id=tokenizer.pad_id)
    loader = DataLoader(
        train_ds,
        batch_size=min(cfg.micro_batch_size, len(train_ds)),
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=min(cfg.micro_batch_size, len(val_ds)), shuffle=False, collate_fn=collate_fn)
        if val_ds is not None
        else None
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

    eval_interval = cfg.eval_interval or max(1, min(100, cfg.steps // 10))
    data_iter = iter(loader)

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            return next(data_iter)

    last_loss: float | None = None
    last_val_loss: float | None = None
    best_val_loss: float | None = None
    best_step: int | None = None
    no_improve_evals = 0
    current_step = 0
    stopped = False
    early_stopped = False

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

            val_loss_step: float | None = None
            should_eval = val_loader is not None and (step % eval_interval == 0 or step == cfg.steps)
            if should_eval:
                assert val_loader is not None
                val_loss_step = _evaluate_sft_loss(model, val_loader, device, amp_ctx_factory, max_batches=16)
                last_val_loss = val_loss_step
                if best_val_loss is None or val_loss_step < (best_val_loss - 1e-4):
                    best_val_loss = val_loss_step
                    best_step = step
                    no_improve_evals = 0
                    _save_sft_snapshot(
                        ckpt_dir / "best",
                        model,
                        tokenizer,
                        cfg,
                        {
                            "stage": stage_name,
                            "parent_id": parent_id,
                            "step": step,
                            "use_lora": cfg.use_lora,
                            "train_loss": accum_loss,
                            "val_loss": val_loss_step,
                            "best": True,
                        },
                        mutate_in_place=False,
                    )
                else:
                    no_improve_evals += 1
                    if cfg.early_stop_patience > 0 and no_improve_evals >= cfg.early_stop_patience:
                        early_stopped = True

            ppl = safe_perplexity(val_loss_step if val_loss_step is not None else accum_loss)

            db.add_training_metric(
                run_id=rid,
                step=step,
                train_loss=accum_loss,
                val_loss=val_loss_step,
                perplexity=ppl,
                lr=lr_now,
                tokens_per_sec=tps,
                vram_gb=vram,
            )
            db.update_training_run(
                rid,
                current_step=step,
                last_train_loss=accum_loss,
                last_val_loss=last_val_loss,
            )

            if on_metric:
                on_metric(
                    {
                        "run_id": rid,
                        "stage": stage_name,
                        "step": step,
                        "total_steps": cfg.steps,
                        "train_loss": round(accum_loss, 5),
                        "val_loss": round(val_loss_step, 5) if val_loss_step is not None else None,
                        "best_val_loss": round(best_val_loss, 5) if best_val_loss is not None else None,
                        "perplexity": round(ppl, 3),
                        "lr": lr_now,
                        "tokens_per_sec": round(tps, 1),
                        "vram_gb": vram,
                    }
                )

            if early_stopped:
                break

        best_dir = ckpt_dir / "best"
        best_path_str = str(best_dir) if best_dir.exists() else None
        final_meta = {
            "stage": stage_name,
            "parent_id": parent_id,
            "step": current_step,
            "use_lora": cfg.use_lora,
            "train_loss": last_loss,
            "val_loss": last_val_loss,
            "best_val_loss": best_val_loss,
            "best_step": best_step,
            "best_path": best_path_str,
            "early_stopped": early_stopped,
        }
        _save_sft_snapshot(ckpt_dir, model, tokenizer, cfg, final_meta, mutate_in_place=True)

        # Wenn ein früherer best/-Checkpoint besser als das Laufende war, für die aktive Nutzung übernehmen
        if (
            (best_dir / "model.safetensors").exists()
            and best_val_loss is not None
            and last_val_loss is not None
            and best_val_loss < last_val_loss
        ):
            shutil.copy2(best_dir / "model.safetensors", ckpt_dir / "model.safetensors")
            if (best_dir / "lora_adapter").is_dir():
                shutil.copytree(best_dir / "lora_adapter", ckpt_dir / "lora_adapter", dirs_exist_ok=True)

        ckpt_rec = db.register_checkpoint(
            checkpoint_id=ckpt_id,
            name=cfg.output_name,
            stage=stage_name,
            preset=model.config.preset_name,
            path=str(ckpt_dir),
            tokenizer_path=str(ckpt_dir / "tokenizer.json"),
            parent_id=parent_id,
            param_count=model.count_parameters(),
            step=current_step,
            train_loss=last_loss,
            val_loss=last_val_loss,
            metadata={
                "run_id": rid,
                "use_lora": cfg.use_lora,
                "samples": len(train_ds),
                "val_samples": len(val_ds) if val_ds is not None else 0,
                "best_val_loss": best_val_loss,
                "best_step": best_step,
                "best_path": best_path_str,
                "early_stopped": early_stopped,
            },
        )
        db.update_training_run(
            rid,
            status="stopped" if stopped else "completed",
            current_step=current_step,
            last_train_loss=last_loss,
            last_val_loss=last_val_loss,
            checkpoint_id=ckpt_id,
            finished=True,
        )
        return {
            "run_id": rid,
            "status": "stopped" if stopped else "completed",
            "checkpoint": ckpt_rec,
            "step": current_step,
            "train_loss": last_loss,
            "val_loss": last_val_loss,
            "best_val_loss": best_val_loss,
            "best_step": best_step,
            "best_path": best_path_str,
            "early_stopped": early_stopped,
        }
    except Exception as exc:
        db.update_training_run(rid, status="failed", error_message=str(exc), finished=True)
        raise
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
