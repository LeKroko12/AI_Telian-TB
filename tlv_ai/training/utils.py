"""Gemeinsame Trainings-Hilfsfunktionen: LR-Scheduler, Optimizer, AMP & Device-Setup."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Callable

import torch
import torch.nn as nn


MetricCallback = Callable[[dict[str, Any]], None]


def resolve_device_and_amp(
    device_pref: str = "auto",
    use_bf16: bool = True,
) -> tuple[torch.device, torch.dtype, Any]:
    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_pref)

    if device.type == "cuda":
        if use_bf16 and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
            ctx_factory = lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            amp_dtype = torch.float32
            ctx_factory = nullcontext
    else:
        amp_dtype = torch.float32
        ctx_factory = nullcontext

    return device, amp_dtype, ctx_factory


def cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if total_steps <= 1:
        return max_lr
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def create_adamw(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim < 2 or "norm" in name or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})

    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8)


def safe_perplexity(loss_val: float) -> float:
    return float(math.exp(min(loss_val, 20.0)))


def current_vram_gb(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.memory_allocated(device) / (1024**3), 3)
