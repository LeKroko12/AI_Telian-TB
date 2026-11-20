"""Modell-Konfiguration und RTX-4070-optimierte Architektur-Presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 1024
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    qk_norm: bool = True
    preset_name: str = "custom"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) muss durch n_heads ({self.n_heads}) teilbar sein.")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) muss durch n_kv_heads ({self.n_kv_heads}) teilbar sein.")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim muss für RoPE gerade sein.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    def estimate_params(self) -> int:
        emb = self.vocab_size * self.d_model
        lm_head = 0 if self.tie_embeddings else emb
        q_proj = self.d_model * self.d_model
        k_proj = self.d_model * (self.n_kv_heads * self.head_dim)
        v_proj = self.d_model * (self.n_kv_heads * self.head_dim)
        o_proj = self.d_model * self.d_model
        ffn = 3 * self.d_model * self.d_ff
        norms = 2 * self.d_model + (2 * self.head_dim if self.qk_norm else 0)
        per_layer = q_proj + k_proj + v_proj + o_proj + ffn + norms
        return emb + lm_head + self.n_layers * per_layer + self.d_model

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> "ModelConfig":
        if name not in MODEL_PRESETS:
            raise ValueError(f"Unbekanntes Preset '{name}'. Verfügbar: {list(MODEL_PRESETS.keys())}")
        base = dict(MODEL_PRESETS[name])
        base["preset_name"] = name
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "nano": {
        "vocab_size": 32768,
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 6,
        "n_kv_heads": 2,
        "d_ff": 1024,
        "max_seq_len": 1024,
        "tie_embeddings": True,
        "qk_norm": True,
    },
    "small": {
        "vocab_size": 32768,
        "d_model": 640,
        "n_layers": 14,
        "n_heads": 10,
        "n_kv_heads": 2,
        "d_ff": 1792,
        "max_seq_len": 2048,
        "tie_embeddings": True,
        "qk_norm": True,
    },
    "base": {
        "vocab_size": 32768,
        "d_model": 768,
        "n_layers": 21,
        "n_heads": 12,
        "n_kv_heads": 4,
        "d_ff": 2048,
        "max_seq_len": 2048,
        "tie_embeddings": True,
        "qk_norm": True,
    },
    "medium": {
        "vocab_size": 32768,
        "d_model": 1024,
        "n_layers": 22,
        "n_heads": 16,
        "n_kv_heads": 4,
        "d_ff": 2816,
        "max_seq_len": 2048,
        "tie_embeddings": True,
        "qk_norm": True,
    },
}
