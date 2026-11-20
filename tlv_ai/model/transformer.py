"""TLVTransformer: Vollständiges From-Scratch Decoder-Only-LLM mit Chunked-CE & Safetensors."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from tlv_ai.model.config import ModelConfig
from tlv_ai.model.layers import RMSNorm, RotaryEmbedding, TransformerBlock

if TYPE_CHECKING:
    from tlv_ai.inference.kv_cache import KVCache
    from tlv_ai.tokenizer.bpe import TLVTokenizer


class TLVTransformer(nn.Module):
    """Eigenes Decoder-Only Transformer-Sprachmodell von AI_LM_TLV."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
        self.layers = nn.ModuleList([TransformerBlock(config, i) for i in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        self.apply(self._init_weights)
        # Residual-Output-Skalierung (GPT-2/Llama-Best-Practice für stabiles From-Scratch-Training)
        resid_std = 0.02 / math.sqrt(2.0 * config.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.gradient_checkpointing = enabled

    def count_parameters(self, trainable_only: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        kv_cache: "KVCache | None" = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        x = self.tok_embeddings(input_ids)
        for layer in self.layers:
            x = layer(x, self.rope, start_pos=start_pos, kv_cache=kv_cache)
        return self.norm(x)

    def compute_loss(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        *,
        chunked: bool = True,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """
        Berechnet Next-Token Cross-Entropy-Loss.
        Im Chunked-Modus wird der große [B, T, V]-Logits-Tensor stückweise projiziert,
        was auf einer 8-GB-GPU bis zu ~1 GB VRAM spart.
        """
        shift_hidden = hidden[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
        flat_labels = shift_labels.view(-1)
        valid_tokens = (flat_labels != -100).sum()

        if valid_tokens.item() == 0:
            return flat_hidden.sum() * 0.0

        if not chunked or flat_hidden.size(0) <= chunk_size:
            logits = self.lm_head(flat_hidden)
            return F.cross_entropy(logits.float(), flat_labels, ignore_index=-100)

        total_loss = flat_hidden.new_zeros((), dtype=torch.float32)
        n_total = flat_hidden.size(0)
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            h_chunk = flat_hidden[start:end]
            y_chunk = flat_labels[start:end]
            if (y_chunk != -100).any():
                logits_chunk = self.lm_head(h_chunk)
                total_loss = total_loss + F.cross_entropy(
                    logits_chunk.float(), y_chunk, ignore_index=-100, reduction="sum"
                )
        return total_loss / valid_tokens.float()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        kv_cache: "KVCache | None" = None,
        start_pos: int = 0,
        last_only: bool = False,
        chunked_ce: bool = True,
        ce_chunk_size: int = 512,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        hidden = self.forward_hidden(input_ids, kv_cache=kv_cache, start_pos=start_pos)

        if labels is not None:
            loss = self.compute_loss(hidden, labels, chunked=chunked_ce, chunk_size=ce_chunk_size)
            logits = None if chunked_ce else self.lm_head(hidden)
            return logits, loss

        if last_only:
            hidden = hidden[:, -1:, :]
        logits = self.lm_head(hidden)
        return logits, None

    @torch.no_grad()
    def extract_embeddings(self, input_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        """Extrahiert L2-normalisierte Mean-Pooled Hidden States des eigenen Modells für RAG."""
        was_training = self.training
        self.eval()
        try:
            hidden = self.forward_hidden(input_ids)
            mask = (input_ids != pad_id).unsqueeze(-1).to(hidden.dtype)
            denom = mask.sum(dim=1).clamp(min=1.0)
            pooled = (hidden * mask).sum(dim=1) / denom
            return F.normalize(pooled.float(), p=2, dim=-1)
        finally:
            if was_training:
                self.train()

    def save_pretrained(
        self,
        save_dir: str | Path,
        *,
        tokenizer: "TLVTokenizer | None" = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Tied Weights sauber für Safetensors behandeln (keine doppelten Shared-Storage-Tensoren)
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        if self.config.tie_embeddings and "lm_head.weight" in state and "tok_embeddings.weight" in state:
            state.pop("lm_head.weight")

        save_file(state, str(out_dir / "model.safetensors"))
        (out_dir / "config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if metadata is not None:
            (out_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if tokenizer is not None:
            tokenizer.save(out_dir / "tokenizer.json")
        return out_dir

    @classmethod
    def load_pretrained(
        cls,
        load_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> "TLVTransformer":
        src_dir = Path(load_dir)
        cfg_data = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
        config = ModelConfig.from_dict(cfg_data)
        model = cls(config)

        state = load_file(str(src_dir / "model.safetensors"), device="cpu")
        if config.tie_embeddings and "lm_head.weight" not in state and "tok_embeddings.weight" in state:
            state["lm_head.weight"] = state["tok_embeddings.weight"]

        model.load_state_dict(state, strict=True)
        if config.tie_embeddings:
            model.lm_head.weight = model.tok_embeddings.weight

        if dtype is not None:
            model = model.to(dtype=dtype)
        return model.to(device=device)
