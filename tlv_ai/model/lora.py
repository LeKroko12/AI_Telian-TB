"""100 % eigene LoRA-Implementierung (Inject, Train, Save/Load, Verlustfreies Merge)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Low-Rank Adaptation Wrapper um ein eingefrorenes nn.Linear."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.base_layer.parameters():
            p.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((rank, base_layer.in_features), device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((base_layer.out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = (self.dropout(x) @ self.lora_a.t()) @ self.lora_b.t()
        return base_out + lora_out * self.scaling

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta = (self.lora_b @ self.lora_a) * self.scaling
        merged = nn.Linear(
            self.base_layer.in_features,
            self.base_layer.out_features,
            bias=self.base_layer.bias is not None,
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        merged.weight.copy_(self.base_layer.weight + delta.to(self.base_layer.weight.dtype))
        if self.base_layer.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base_layer.bias)
        return merged


def inject_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_modules: Iterable[str] = DEFAULT_LORA_TARGETS,
) -> int:
    """Friert das Basismodell ein und ersetzt Ziel-Linear-Layer durch LoRALinear."""
    targets = set(target_modules)
    for p in model.parameters():
        p.requires_grad = False

    replaced = 0
    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


def merge_lora(model: nn.Module) -> int:
    """Verschmilzt alle LoRALinear-Layer verlustfrei zurück in normale nn.Linear-Layer."""
    merged_count = 0
    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_to_linear())
                merged_count += 1
    return merged_count


def save_lora_adapter(
    model: nn.Module,
    save_dir: str | Path,
    *,
    rank: int,
    alpha: float,
    target_modules: Iterable[str] = DEFAULT_LORA_TARGETS,
) -> Path:
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if "lora_a" in name or "lora_b" in name:
            tensors[name] = param.detach().cpu().contiguous()
    save_file(tensors, str(out_dir / "lora_adapter.safetensors"))
    (out_dir / "lora_config.json").write_text(
        json.dumps(
            {"rank": rank, "alpha": alpha, "target_modules": list(target_modules)},
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_dir


def load_lora_adapter(model: nn.Module, adapter_dir: str | Path) -> int:
    src = Path(adapter_dir)
    cfg = json.loads((src / "lora_config.json").read_text(encoding="utf-8"))
    count = inject_lora(
        model,
        rank=int(cfg["rank"]),
        alpha=float(cfg["alpha"]),
        dropout=0.0,
        target_modules=cfg.get("target_modules", DEFAULT_LORA_TARGETS),
    )
    tensors = load_file(str(src / "lora_adapter.safetensors"), device="cpu")
    model.load_state_dict(tensors, strict=False)
    return count
