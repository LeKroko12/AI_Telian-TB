"""Stage 3: Direct Preference Optimization (DPO) ohne doppelten GPU-VRAM-Verbrauch."""

from __future__ import annotations

import threading
import time
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from tlv_ai.core.config import AppConfig
from tlv_ai.data.extractors import load_dpo_records
from tlv_ai.data.shards import DPODataset
from tlv_ai.model.lora import inject_lora, merge_lora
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


class DPOConfig(BaseModel):
    base_checkpoint_id: str
    dataset_paths: list[str] = Field(default_factory=list)
    include_db_feedback: bool = True
    output_name: str = "tlv-dpo"
    beta: float = Field(default=0.1, gt=0.0, le=2.0)
    use_lora: bool = True
    lora_rank: int = Field(default=8, ge=1, le=64)
    lora_alpha: float = Field(default=16.0, gt=0.0)
    steps: int = Field(default=40, ge=1, le=50_000)
    max_seq_len: int = Field(default=512, ge=64, le=4096)
    lr: float = Field(default=5e-5, gt=0.0, le=1e-2)
    warmup_steps: int = Field(default=5, ge=0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    min_pairs: int = Field(default=50, ge=1)
    force: bool = False
    early_stop_loss: float = Field(default=0.02, ge=0.0, le=1.0)
    gradient_checkpointing: bool = True
    use_bf16: bool = True
    device: str = "auto"
    seed: int = 42


def _sequence_logprob(
    model: TLVTransformer,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Summierte Log-Wahrscheinlichkeit der Antwort-Tokens (labels != -100)."""
    logits, _ = model(input_ids, labels=None, chunked_ce=False)
    assert logits is not None
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask.float()).sum(dim=-1)


def run_dpo(
    cfg: DPOConfig,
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

    records: list[dict[str, str]] = []
    for p in cfg.dataset_paths:
        records.extend(load_dpo_records(p))
    if cfg.include_db_feedback:
        for row in db.list_dpo_pairs():
            records.append({"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row["rejected"]})
    if not records:
        raise ValueError("Keine DPO-Präferenzpaare (Dateien oder Chat-Feedback) vorhanden.")
    if len(records) < cfg.min_pairs and not cfg.force:
        raise ValueError(
            f"Zu wenige DPO-Präferenzpaare ({len(records)} < {cfg.min_pairs}). "
            "Sammle erst mindestens 50 echte Präferenzpaare (Chat-Feedback / JSONL) oder erzwinge den Lauf mit --force."
        )

    device, _, amp_ctx_factory = resolve_device_and_amp(cfg.device, cfg.use_bf16)
    tokenizer = TLVTokenizer.load(base_ckpt["tokenizer_path"])
    model = TLVTransformer.load_pretrained(base_ckpt["path"], device=device)

    ds = DPODataset(records, tokenizer, max_seq_len=min(cfg.max_seq_len, model.config.max_seq_len))

    # Referenz-Logprobs einmalig vor Gewichts-Updates vorberechnen -> 0 zusätzlicher VRAM!
    model.eval()
    ref_cache: list[tuple[float, float]] = []
    with torch.no_grad():
        for i in range(len(ds)):
            item = ds[i]
            c_ids = torch.tensor([item["chosen_ids"]], dtype=torch.long, device=device)
            c_lbs = torch.tensor([item["chosen_labels"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([item["rejected_ids"]], dtype=torch.long, device=device)
            r_lbs = torch.tensor([item["rejected_labels"]], dtype=torch.long, device=device)
            with amp_ctx_factory():
                ref_c = float(_sequence_logprob(model, c_ids, c_lbs).item())
                ref_r = float(_sequence_logprob(model, r_ids, r_lbs).item())
            ref_cache.append((ref_c, ref_r))

    if cfg.use_lora:
        inject_lora(model, rank=cfg.lora_rank, alpha=cfg.lora_alpha, dropout=0.05)
    model.set_gradient_checkpointing(cfg.gradient_checkpointing)

    optimizer = create_adamw(model, lr=cfg.lr, weight_decay=0.01)
    run_rec = db.create_training_run(
        stage="dpo",
        preset=model.config.preset_name,
        config=cfg.model_dump(),
        total_steps=cfg.steps,
        run_id=run_id,
    )
    rid = run_rec["id"]
    ckpt_id = f"dpo-{rid}"
    ckpt_dir = app_config.checkpoints_path / f"{cfg.output_name}_{ckpt_id}"

    last_loss: float | None = None
    recent_losses: list[float] = []
    window_size = min(10, max(3, len(ds)))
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
                min_lr=cfg.lr * 0.1,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            idx = (step - 1) % len(ds)
            item = ds[idx]
            ref_c, ref_r = ref_cache[idx]

            c_ids = torch.tensor([item["chosen_ids"]], dtype=torch.long, device=device)
            c_lbs = torch.tensor([item["chosen_labels"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([item["rejected_ids"]], dtype=torch.long, device=device)
            r_lbs = torch.tensor([item["rejected_labels"]], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx_factory():
                pol_c = _sequence_logprob(model, c_ids, c_lbs)
                pol_r = _sequence_logprob(model, r_ids, r_lbs)
                logits_diff = cfg.beta * ((pol_c - ref_c) - (pol_r - ref_r))
                loss = -F.logsigmoid(logits_diff).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
            )
            optimizer.step()

            loss_val = float(loss.detach().item())
            current_step = step
            last_loss = loss_val
            recent_losses.append(loss_val)
            if len(recent_losses) > window_size:
                recent_losses.pop(0)
            dt = max(time.perf_counter() - t0, 1e-6)
            toks = len(item["chosen_ids"]) + len(item["rejected_ids"])
            tps = toks / dt
            vram = current_vram_gb(device)

            db.add_training_metric(
                run_id=rid,
                step=step,
                train_loss=loss_val,
                perplexity=safe_perplexity(loss_val),
                lr=lr_now,
                tokens_per_sec=tps,
                vram_gb=vram,
            )
            db.update_training_run(rid, current_step=step, last_train_loss=loss_val)

            if on_metric:
                on_metric(
                    {
                        "run_id": rid,
                        "stage": "dpo",
                        "step": step,
                        "total_steps": cfg.steps,
                        "train_loss": round(loss_val, 5),
                        "val_loss": None,
                        "perplexity": round(safe_perplexity(loss_val), 3),
                        "lr": lr_now,
                        "tokens_per_sec": round(tps, 1),
                        "vram_gb": vram,
                    }
                )

            if (
                cfg.early_stop_loss > 0.0
                and len(recent_losses) >= max(5, window_size)
                and (sum(recent_losses) / len(recent_losses)) < cfg.early_stop_loss
            ):
                early_stopped = True
                break

        if cfg.use_lora:
            merge_lora(model)

        model.save_pretrained(
            ckpt_dir,
            tokenizer=tokenizer,
            metadata={"stage": "dpo", "parent_id": cfg.base_checkpoint_id, "step": current_step, "beta": cfg.beta},
        )
        ckpt_rec = db.register_checkpoint(
            checkpoint_id=ckpt_id,
            name=cfg.output_name,
            stage="dpo",
            preset=model.config.preset_name,
            path=str(ckpt_dir),
            tokenizer_path=str(ckpt_dir / "tokenizer.json"),
            parent_id=cfg.base_checkpoint_id,
            param_count=model.count_parameters(),
            step=current_step,
            train_loss=last_loss,
            metadata={"run_id": rid, "pairs": len(ds), "beta": cfg.beta},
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
            "early_stopped": early_stopped,
        }
    except Exception as exc:
        db.update_training_run(rid, status="failed", error_message=str(exc), finished=True)
        raise
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
