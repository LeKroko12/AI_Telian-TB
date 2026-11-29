"""Stage 1: From-Scratch Pre-Training (Next-Token Prediction) auf Memory-Mapped Shards."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader

from tlv_ai.core.config import AppConfig, SamplingConfig
from tlv_ai.data.shards import MemmapPretrainDataset
from tlv_ai.inference.generator import TextGenerator
from tlv_ai.model.config import ModelConfig
from tlv_ai.model.transformer import TLVTransformer
from tlv_ai.storage.db import Database
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.training.eval import evaluate_perplexity
from tlv_ai.training.utils import (
    MetricCallback,
    cosine_lr,
    create_adamw,
    current_vram_gb,
    resolve_device_and_amp,
    safe_perplexity,
)


class PretrainConfig(BaseModel):
    preset: str = "nano"
    output_name: str = "tlv-pretrain"
    shard_dir: str
    tokenizer_path: str
    resume_from: str | None = None
    reset_optimizer: bool = False
    steps: int = Field(default=200, ge=1, le=1_000_000)
    seq_len: int = Field(default=256, ge=32, le=4096)
    micro_batch_size: int = Field(default=4, ge=1, le=128)
    grad_accum_steps: int = Field(default=4, ge=1, le=256)
    lr: float = Field(default=6e-4, gt=0.0, le=1e-1)
    min_lr: float = Field(default=6e-5, ge=0.0, le=1e-1)
    warmup_steps: int = Field(default=20, ge=0)
    weight_decay: float = Field(default=0.1, ge=0.0, le=1.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    eval_interval: int = Field(default=50, ge=1)
    save_interval: int = Field(default=100, ge=1)
    sample_prompt: str = "Künstliche Intelligenz "
    sample_max_tokens: int = Field(default=48, ge=0, le=256)
    gradient_checkpointing: bool = False
    use_bf16: bool = True
    chunked_ce: bool = True
    device: str = "auto"
    seed: int = 42
    custom_model_overrides: dict[str, Any] = Field(default_factory=dict)


def run_pretrain(
    cfg: PretrainConfig,
    *,
    app_config: AppConfig,
    db: Database,
    on_metric: MetricCallback | None = None,
    stop_event: threading.Event | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    tokenizer = TLVTokenizer.load(cfg.tokenizer_path)
    device, _, amp_ctx_factory = resolve_device_and_amp(cfg.device, cfg.use_bf16)

    start_step = 0
    parent_id: str | None = None
    saved_state: dict[str, Any] | None = None

    if cfg.resume_from:
        # Checkpoint-ID (Desktop/API) über die Datenbank auflösen, sonst direkten Ordnerpfad (CLI) akzeptieren
        resume_ckpt = db.get_checkpoint(cfg.resume_from)
        if resume_ckpt:
            resume_dir = Path(resume_ckpt["path"])
            parent_id = resume_ckpt["id"]
        elif Path(cfg.resume_from).is_dir():
            resume_dir = Path(cfg.resume_from)
        else:
            raise ValueError(f"Basis-Checkpoint '{cfg.resume_from}' zum Fortsetzen nicht gefunden.")
        if not resume_dir.is_dir():
            raise ValueError(f"Checkpoint-Ordner zum Fortsetzen fehlt: {resume_dir}")
        model = TLVTransformer.load_pretrained(resume_dir, device=device)
        if model.config.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                f"Der gewählte Tokenizer ({tokenizer.vocab_size} Tokens) passt nicht zum fortgesetzten Modell "
                f"({model.config.vocab_size} Tokens). Bitte den Tokenizer wählen, mit dem das Modell trainiert wurde."
            )
        state_file = resume_dir / "training_state.pt"
        saved_state = torch.load(state_file, map_location="cpu", weights_only=True) if state_file.exists() else None
        meta_file = resume_dir / "metadata.json"
        if saved_state and "step" in saved_state:
            start_step = int(saved_state["step"])
        elif meta_file.exists():
            try:
                start_step = int(json.loads(meta_file.read_text(encoding="utf-8")).get("step", 0))
            except Exception:
                start_step = 0

        if parent_id is None and meta_file.exists():
            try:
                meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
                if meta_obj.get("run_id"):
                    parent_id = f"pt-{meta_obj['run_id']}"
            except Exception:
                pass
        if parent_id is None:
            parent_id = resume_dir.name
    else:
        overrides = dict(cfg.custom_model_overrides)
        overrides["vocab_size"] = tokenizer.vocab_size
        if cfg.seq_len > overrides.get("max_seq_len", 0):
            model_cfg = ModelConfig.from_preset(cfg.preset, **overrides)
            if cfg.seq_len > model_cfg.max_seq_len:
                model_cfg.max_seq_len = cfg.seq_len
        else:
            model_cfg = ModelConfig.from_preset(cfg.preset, **overrides)
        model = TLVTransformer(model_cfg).to(device)

    model.set_gradient_checkpointing(cfg.gradient_checkpointing)
    optimizer = create_adamw(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if saved_state and "optimizer" in saved_state and not cfg.reset_optimizer:
        try:
            optimizer.load_state_dict(saved_state["optimizer"])
        except Exception:
            pass

    train_ds = MemmapPretrainDataset(cfg.shard_dir, split="train", seq_len=cfg.seq_len)
    val_ds = MemmapPretrainDataset(cfg.shard_dir, split="val", seq_len=cfg.seq_len)
    train_loader = DataLoader(train_ds, batch_size=cfg.micro_batch_size, shuffle=True, drop_last=False)

    run_record = db.create_training_run(
        stage="pretrain",
        preset=model.config.preset_name,
        config=cfg.model_dump(),
        total_steps=start_step + cfg.steps,
        run_id=run_id,
    )
    rid = run_record["id"]
    ckpt_id = f"pt-{rid}"
    ckpt_dir = app_config.checkpoints_path / f"{cfg.output_name}_{ckpt_id}"

    data_iter = iter(train_loader)

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)

    last_train_loss: float | None = None
    last_val_loss: float | None = None
    best_val_loss: float | None = None
    best_step: int | None = None
    current_step = start_step
    stopped = False

    try:
        model.train()
        total_target_steps = start_step + cfg.steps
        for step in range(start_step + 1, total_target_steps + 1):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

            t_step = time.perf_counter()
            # Relativer LR-Zeitplan ab Resume-Startpunkt (mit sauberem Re-Warmup)
            local_step = step - start_step - 1
            lr_now = cosine_lr(
                local_step,
                total_steps=cfg.steps,
                warmup_steps=cfg.warmup_steps,
                max_lr=cfg.lr,
                min_lr=cfg.min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            tokens_this_step = 0

            for _ in range(cfg.grad_accum_steps):
                x, y = next_batch()
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                tokens_this_step += int((y[:, 1:] != -100).sum().item())

                with amp_ctx_factory():
                    _, loss = model(x, labels=y, chunked_ce=cfg.chunked_ce)
                    assert loss is not None
                    scaled = loss / float(cfg.grad_accum_steps)
                scaled.backward()
                accum_loss += float(loss.detach().item()) / float(cfg.grad_accum_steps)

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            current_step = step
            last_train_loss = accum_loss

            dt = max(time.perf_counter() - t_step, 1e-6)
            tps = tokens_this_step / dt
            vram = current_vram_gb(device)

            val_loss_step: float | None = None
            sample_text: str | None = None
            is_eval_step = (step % cfg.eval_interval == 0) or (step == total_target_steps)
            if is_eval_step:
                val_metrics = evaluate_perplexity(
                    model, val_ds, device=device, batch_size=cfg.micro_batch_size, max_batches=16, use_bf16=cfg.use_bf16
                )
                val_loss_step = val_metrics["val_loss"]
                last_val_loss = val_loss_step

                if best_val_loss is None or val_loss_step < best_val_loss:
                    best_val_loss = val_loss_step
                    best_step = step
                    model.save_pretrained(
                        ckpt_dir / "best",
                        tokenizer=tokenizer,
                        metadata={
                            "stage": "pretrain",
                            "step": step,
                            "run_id": rid,
                            "parent_id": parent_id,
                            "train_loss": accum_loss,
                            "val_loss": val_loss_step,
                            "best": True,
                        },
                    )

                if cfg.sample_max_tokens > 0:
                    try:
                        gen = TextGenerator(model, tokenizer, device=device)
                        sample_text = gen.generate(
                            cfg.sample_prompt,
                            sampling=SamplingConfig(
                                temperature=0.7,
                                top_k=40,
                                top_p=0.9,
                                max_new_tokens=cfg.sample_max_tokens,
                                seed=cfg.seed + step,
                            ),
                            stop_token_ids={tokenizer.eos_id},
                            skip_special_tokens=True,
                        ).strip()
                    except Exception:
                        sample_text = None
                model.train()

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
                        "stage": "pretrain",
                        "step": step,
                        "total_steps": total_target_steps,
                        "train_loss": round(accum_loss, 5),
                        "val_loss": round(val_loss_step, 5) if val_loss_step is not None else None,
                        "best_val_loss": round(best_val_loss, 5) if best_val_loss is not None else None,
                        "perplexity": round(ppl, 3),
                        "lr": lr_now,
                        "tokens_per_sec": round(tps, 1),
                        "vram_gb": vram,
                        "sample_text": sample_text,
                    }
                )

            if step % cfg.save_interval == 0 and step < total_target_steps:
                best_dir = ckpt_dir / "best"
                model.save_pretrained(
                    ckpt_dir,
                    tokenizer=tokenizer,
                    metadata={
                        "stage": "pretrain",
                        "step": step,
                        "run_id": rid,
                        "parent_id": parent_id,
                        "train_loss": accum_loss,
                        "val_loss": last_val_loss,
                        "best_val_loss": best_val_loss,
                        "best_step": best_step,
                    },
                )
                torch.save({"step": step, "optimizer": optimizer.state_dict()}, ckpt_dir / "training_state.pt")
                db.register_checkpoint(
                    checkpoint_id=ckpt_id,
                    name=cfg.output_name,
                    stage="pretrain",
                    preset=model.config.preset_name,
                    path=str(ckpt_dir),
                    tokenizer_path=str(ckpt_dir / "tokenizer.json"),
                    parent_id=parent_id,
                    param_count=model.count_parameters(),
                    step=step,
                    train_loss=accum_loss,
                    val_loss=last_val_loss,
                    metadata={
                        "run_id": rid,
                        "seq_len": cfg.seq_len,
                        "in_progress": True,
                        "best_val_loss": best_val_loss,
                        "best_step": best_step,
                        "best_path": str(best_dir) if best_dir.exists() else None,
                    },
                )

        best_dir = ckpt_dir / "best"
        best_path_str = str(best_dir) if best_dir.exists() else None
        model.save_pretrained(
            ckpt_dir,
            tokenizer=tokenizer,
            metadata={
                "stage": "pretrain",
                "step": current_step,
                "run_id": rid,
                "parent_id": parent_id,
                "train_loss": last_train_loss,
                "val_loss": last_val_loss,
                "best_val_loss": best_val_loss,
                "best_step": best_step,
                "best_path": best_path_str,
            },
        )
        torch.save({"step": current_step, "optimizer": optimizer.state_dict()}, ckpt_dir / "training_state.pt")

        ckpt_rec = db.register_checkpoint(
            checkpoint_id=ckpt_id,
            name=cfg.output_name,
            stage="pretrain",
            preset=model.config.preset_name,
            path=str(ckpt_dir),
            tokenizer_path=str(ckpt_dir / "tokenizer.json"),
            parent_id=parent_id,
            param_count=model.count_parameters(),
            step=current_step,
            train_loss=last_train_loss,
            val_loss=last_val_loss,
            metadata={
                "run_id": rid,
                "seq_len": cfg.seq_len,
                "best_val_loss": best_val_loss,
                "best_step": best_step,
                "best_path": best_path_str,
            },
        )
        db.update_training_run(
            rid,
            status="stopped" if stopped else "completed",
            current_step=current_step,
            last_train_loss=last_train_loss,
            last_val_loss=last_val_loss,
            checkpoint_id=ckpt_id,
            finished=True,
        )
        return {
            "run_id": rid,
            "status": "stopped" if stopped else "completed",
            "checkpoint": ckpt_rec,
            "step": current_step,
            "train_loss": last_train_loss,
            "val_loss": last_val_loss,
            "best_val_loss": best_val_loss,
            "best_step": best_step,
            "best_path": best_path_str,
        }
    except Exception as exc:
        db.update_training_run(rid, status="failed", error_message=str(exc), finished=True)
        raise
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
