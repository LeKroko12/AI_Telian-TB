"""Evaluation: Validierungs-Perplexity und A/B-Checkpoint-Vergleich."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from tlv_ai.core.config import SamplingConfig
from tlv_ai.data.shards import MemmapPretrainDataset
from tlv_ai.inference.generator import TextGenerator
from tlv_ai.inference.quantize import load_quantized_int8
from tlv_ai.model.transformer import TLVTransformer
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.tokenizer.special_tokens import format_chat_prompt
from tlv_ai.training.utils import resolve_device_and_amp, safe_perplexity


@torch.no_grad()
def evaluate_perplexity(
    model: TLVTransformer,
    dataset: MemmapPretrainDataset,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 4,
    max_batches: int = 16,
    use_bf16: bool = True,
) -> dict[str, float]:
    dev = torch.device(device)
    _, _, amp_ctx_factory = resolve_device_and_amp(str(dev), use_bf16)
    was_training = model.training
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    n_batches = 0

    try:
        for batch_idx, (x, y) in enumerate(loader):
            if batch_idx >= max_batches:
                break
            x = x.to(dev)
            y = y.to(dev)
            with amp_ctx_factory():
                _, loss = model(x, labels=y, chunked_ce=True)
            assert loss is not None
            total_loss += float(loss.item())
            n_batches += 1
    finally:
        if was_training:
            model.train()

    avg_loss = total_loss / max(1, n_batches)
    return {
        "val_loss": round(avg_loss, 5),
        "perplexity": round(safe_perplexity(avg_loss), 3),
        "batches": n_batches,
    }


def compare_checkpoints(
    ckpt_a_dir: str | Path,
    ckpt_b_dir: str | Path,
    prompts: list[str],
    *,
    val_shard_dir: str | Path | None = None,
    sampling: SamplingConfig | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    dev, _, _ = resolve_device_and_amp(device, use_bf16=True)
    samp = sampling or SamplingConfig(temperature=0.3, max_new_tokens=96, seed=42)

    def eval_one(ckpt_dir: Path) -> dict[str, Any]:
        tok = TLVTokenizer.load(ckpt_dir / "tokenizer.json")
        if (ckpt_dir / "model_int8.safetensors").exists():
            mod = load_quantized_int8(ckpt_dir, device=dev)
        else:
            mod = TLVTransformer.load_pretrained(ckpt_dir, device=dev)
        mod.eval()
        gen = TextGenerator(mod, tok, device=dev)

        outputs: list[dict[str, Any]] = []
        for p in prompts:
            formatted = format_chat_prompt([{"role": "user", "content": p}], add_generation_prompt=True)
            t0 = time.perf_counter()
            text = gen.generate(formatted, sampling=samp, skip_special_tokens=True)
            dt = max(time.perf_counter() - t0, 1e-6)
            outputs.append({"prompt": p, "response": text, "elapsed_sec": round(dt, 3)})

        ppl_info = None
        if val_shard_dir and (Path(val_shard_dir) / "manifest.json").exists():
            val_ds = MemmapPretrainDataset(val_shard_dir, split="val", seq_len=min(256, mod.config.max_seq_len))
            ppl_info = evaluate_perplexity(mod, val_ds, device=dev, max_batches=8)

        info = {
            "path": str(ckpt_dir),
            "preset": mod.config.preset_name,
            "param_count": mod.count_parameters(),
            "perplexity": ppl_info,
            "outputs": outputs,
        }
        del mod
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return info

    return {
        "model_a": eval_one(Path(ckpt_a_dir)),
        "model_b": eval_one(Path(ckpt_b_dir)),
    }
