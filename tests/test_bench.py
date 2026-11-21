"""Tests für den 30-Aufgaben Held-out-Benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from tlv_ai.model import ModelConfig, TLVTransformer
from tlv_ai.tokenizer import TLVTokenizer
from tlv_ai.training.bench import BENCHMARK_SUITE, run_benchmark


def test_benchmark_runs_on_tiny_model_and_writes_json(tmp_path: Path) -> None:
    assert len(BENCHMARK_SUITE) == 30

    tok = TLVTokenizer()
    tok.train(
        [
            "Was ist die Hauptstadt von Frankreich? Paris.",
            "def add(a: int, b: int) -> int: return a + b",
            '<|tool_call|>{"name": "list_dir", "arguments": {"path": "tlv_ai"}}<|/tool_call|>',
        ],
        vocab_size=400,
        min_frequency=1,
    )
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=512,
        preset_name="test-tiny",
    )
    model = TLVTransformer(cfg)
    ckpt_dir = tmp_path / "tiny_ckpt"
    model.save_pretrained(ckpt_dir, tokenizer=tok, metadata={"stage": "sft", "step": 1})

    report = run_benchmark(
        ckpt_dir,
        exports_dir=tmp_path / "exports",
        device="cpu",
        max_new_tokens=16,
    )
    assert report["total_tasks"] == 30
    assert set(report["categories"].keys()) == {"knowledge", "code", "agent"}
    assert report["categories"]["knowledge"]["count"] == 10
    assert report["categories"]["code"]["count"] == 10
    assert report["categories"]["agent"]["count"] == 10

    report_path = Path(report["report_path"])
    assert report_path.exists()
    parsed = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed["total_tasks"] == 30
