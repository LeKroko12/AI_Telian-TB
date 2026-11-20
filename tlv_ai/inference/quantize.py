"""Eigene Per-Channel INT8 Weight-Only Quantisierung für kompakte lokale Inferenz."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from tlv_ai.model.config import ModelConfig
from tlv_ai.model.transformer import TLVTransformer


class Int8Linear(nn.Module):
    """Per-Output-Channel symmetrisch quantisierter INT8-Linear-Layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.ones((out_features, 1), dtype=torch.float32))
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.float32))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "Int8Linear":
        qmod = cls(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        w = linear.weight.detach().float()
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        qweight = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
        qmod.qweight.copy_(qweight)
        qmod.scale.copy_(scale)
        if linear.bias is not None and qmod.bias is not None:
            qmod.bias.copy_(linear.bias.detach().float())
        return qmod.to(device=linear.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_model_int8(model: TLVTransformer, *, skip_lm_head: bool = True) -> TLVTransformer:
    """Quantisiert alle Linear-Layer der Transformer-Blöcke auf INT8 (Weight-Only)."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if skip_lm_head and full_name == "lm_head":
                continue
            if isinstance(child, nn.Linear):
                setattr(module, child_name, Int8Linear.from_linear(child))
    return model


def save_quantized_int8(
    model: TLVTransformer,
    save_dir: str | Path,
    *,
    tokenizer_path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if model.config.tie_embeddings and "lm_head.weight" in state and "tok_embeddings.weight" in state:
        state.pop("lm_head.weight")
    save_file(state, str(out_dir / "model_int8.safetensors"))
    cfg = model.config.to_dict()
    cfg["quantization"] = "int8_per_channel"
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if metadata is not None:
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if tokenizer_path and Path(tokenizer_path).exists():
        (out_dir / "tokenizer.json").write_text(
            Path(tokenizer_path).read_text(encoding="utf-8"), encoding="utf-8"
        )
    return out_dir


def load_quantized_int8(load_dir: str | Path, *, device: str | torch.device = "cpu") -> TLVTransformer:
    src = Path(load_dir)
    cfg_data = json.loads((src / "config.json").read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(cfg_data)
    model = TLVTransformer(config)
    quantize_model_int8(model, skip_lm_head=True)
    state = load_file(str(src / "model_int8.safetensors"), device="cpu")
    if config.tie_embeddings and "lm_head.weight" not in state and "tok_embeddings.weight" in state:
        state["lm_head.weight"] = state["tok_embeddings.weight"]
    model.load_state_dict(state, strict=True)
    if config.tie_embeddings:
        model.lm_head.weight = model.tok_embeddings.weight
    return model.to(device=device)
