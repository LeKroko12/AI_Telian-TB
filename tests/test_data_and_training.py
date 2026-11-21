"""Integrations-Tests für Daten-Pipeline, Shards sowie Pre-Training, SFT, LoRA & DPO auf GPU/CPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tlv_ai.agent import build_system_prompt
from tlv_ai.core.config import ConfigManager
from tlv_ai.data import (
    MemmapPretrainDataset,
    build_pretrain_shards,
    build_sft_mix,
    create_bootstrap_datasets,
    deduplicate_texts,
    extract_path,
    iter_text_blocks,
)
from tlv_ai.data.extractors import extract_file
from tlv_ai.storage.db import Database
from tlv_ai.tokenizer import TLVTokenizer, tokenize_sft_conversation
from tlv_ai.training import DPOConfig, PretrainConfig, SFTConfig, compare_checkpoints, run_dpo, run_pretrain, run_sft


def test_full_training_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg_mgr = ConfigManager(root=tmp_path)
    app_cfg = cfg_mgr.config
    db = Database(app_cfg.db_path)

    # 1. Starter-Korpus erstellen & Extraktor prüfen
    boot = create_bootstrap_datasets(app_cfg.raw_data_path, db=db)
    docs = extract_path(app_cfg.raw_data_path)
    assert len(docs) >= 3
    cleaned, stats = deduplicate_texts([d.content for d in docs], min_chars=15)
    assert stats["kept"] >= 3

    # 2. Eigenen Byte-Level BPE Tokenizer trainieren
    tok = TLVTokenizer()
    tok.train(cleaned, vocab_size=512, min_frequency=2)
    tok_path = tok.save(app_cfg.tokenizers_path / "test_bpe.json")

    # 3. Binary Shards bauen & Memmap-Dataset prüfen
    shard_dir = app_cfg.shards_path / "default"
    manifest = build_pretrain_shards(cleaned, tok, shard_dir, val_ratio=0.1)
    assert manifest["total_train_tokens"] > 100
    train_ds = MemmapPretrainDataset(shard_dir, split="train", seq_len=64)
    x0, y0 = train_ds[0]
    assert x0.shape == (64,) and y0.shape == (64,)

    # 4. Pre-Training Smoke-Run
    metrics_seen: list[dict] = []
    pt_cfg = PretrainConfig(
        preset="nano",
        output_name="smoke-pt",
        shard_dir=str(shard_dir),
        tokenizer_path=str(tok_path),
        steps=12,
        seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=1,
        lr=3e-3,
        warmup_steps=2,
        eval_interval=6,
        save_interval=12,
        sample_max_tokens=12,
        custom_model_overrides={"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "d_ff": 128},
    )
    pt_res = run_pretrain(pt_cfg, app_config=app_cfg, db=db, on_metric=metrics_seen.append)
    assert pt_res["status"] == "completed"
    assert len(metrics_seen) == 12
    assert metrics_seen[-1]["train_loss"] < metrics_seen[0]["train_loss"]
    assert pt_res["best_path"] and (Path(pt_res["best_path"]) / "model.safetensors").exists()
    pt_ckpt = pt_res["checkpoint"]

    # 5. Checkpoint-Resume prüfen (mit reset_optimizer & Re-Warmup)
    resume_metrics: list[dict] = []
    resume_cfg = pt_cfg.model_copy(
        update={
            "resume_from": pt_ckpt["path"],
            "reset_optimizer": True,
            "steps": 4,
            "warmup_steps": 2,
            "eval_interval": 2,
            "output_name": "smoke-pt-resume",
        }
    )
    resumed = run_pretrain(resume_cfg, app_config=app_cfg, db=db, on_metric=resume_metrics.append)
    assert resumed["step"] == 16
    assert resume_metrics[1]["lr"] > resume_metrics[0]["lr"]
    assert any(m.get("sample_text") is not None for m in resume_metrics)

    # 6. LoRA SFT Smoke-Run auf Starter-Chat/Agent-Daten (inkl. Val-Split & best/)
    sft_cfg = SFTConfig(
        base_checkpoint_id=pt_ckpt["id"],
        dataset_paths=[boot["sft_path"]],
        output_name="smoke-lora-sft",
        use_lora=True,
        lora_rank=4,
        steps=6,
        max_seq_len=128,
        micro_batch_size=2,
        grad_accum_steps=1,
        lr=1e-3,
        val_ratio=0.2,
        eval_interval=3,
    )
    sft_metrics: list[dict] = []
    sft_res = run_sft(sft_cfg, app_config=app_cfg, db=db, on_metric=sft_metrics.append)
    assert sft_res["status"] == "completed"
    assert any(m["val_loss"] is not None for m in sft_metrics)
    assert sft_res["best_path"] and (Path(sft_res["best_path"]) / "model.safetensors").exists()
    sft_ckpt = sft_res["checkpoint"]
    assert sft_ckpt["parent_id"] == pt_ckpt["id"]

    # 7. DPO Schutz (< 50 Paare ohne force blockiert) + Lauf mit force=True
    db.add_dpo_pair("Was ist AI_LM_TLV?", "Eine 100 % lokale KI.", "Keine Ahnung.")
    dpo_blocked_cfg = DPOConfig(
        base_checkpoint_id=sft_ckpt["id"],
        dataset_paths=[boot["dpo_path"]],
        include_db_feedback=True,
        output_name="smoke-dpo-blocked",
        steps=4,
        max_seq_len=128,
        force=False,
    )
    with pytest.raises(ValueError, match="50"):
        run_dpo(dpo_blocked_cfg, app_config=app_cfg, db=db)

    dpo_cfg = dpo_blocked_cfg.model_copy(update={"output_name": "smoke-dpo", "force": True, "use_lora": True, "lora_rank": 4})
    dpo_res = run_dpo(dpo_cfg, app_config=app_cfg, db=db)
    assert dpo_res["status"] == "completed"
    dpo_ckpt = dpo_res["checkpoint"]

    # 8. A/B Checkpoint-Vergleich
    comp = compare_checkpoints(
        pt_ckpt["path"],
        dpo_ckpt["path"],
        prompts=["Wer bist du?"],
        val_shard_dir=shard_dir,
    )
    assert comp["model_a"]["perplexity"]["val_loss"] > 0
    assert len(comp["model_b"]["outputs"]) == 1


def test_iter_text_blocks_handles_files_above_25mb(tmp_path: Path) -> None:
    big_file = tmp_path / "huge_corpus.txt"
    para = ("Dies ist ein deutschsprachiger Beispielabsatz für große Pre-Training-Dateien ohne 25-MB-Limit. " * 28) + "\n\n"
    # ~26,5 MB schreiben
    with big_file.open("w", encoding="utf-8") as f:
        for i in range(10500):
            f.write(f"Absatz {i}: {para}")

    assert big_file.stat().st_size > 25 * 1024 * 1024
    assert extract_file(big_file) is None

    blocks = list(iter_text_blocks(big_file, target_chars=3000))
    assert len(blocks) > 5000
    assert sum(len(b) for b in blocks) > 24 * 1024 * 1024


def test_parallel_shards_identical_and_no_leakage(tmp_path: Path) -> None:
    texts = [
        f"Dokument Nummer {i}: Moderne Transformer nutzen RMSNorm, RoPE, SwiGLU und Grouped-Query Attention für effizientes Training. " * 4
        for i in range(180)
    ]
    tok = TLVTokenizer()
    tok.train(texts[:40], vocab_size=450, min_frequency=2)

    sh1 = tmp_path / "sh_1"
    sh4 = tmp_path / "sh_4"
    m1 = build_pretrain_shards(texts, tok, sh1, val_ratio=0.1, shard_size_tokens=1500, seed=42, workers=1)
    m4 = build_pretrain_shards(texts, tok, sh4, val_ratio=0.1, shard_size_tokens=1500, seed=42, workers=4)

    assert m1["total_train_tokens"] == m4["total_train_tokens"]
    assert m1["total_val_tokens"] == m4["total_val_tokens"]
    assert m1["document_count"] == m4["document_count"] == 180
    assert m1["train_shards"] == m4["train_shards"]
    assert m1["val_shards"] == m4["val_shards"]
    assert len(m4["train_shards"]) >= 2

    for name in m4["train_shards"] + m4["val_shards"]:
        assert (sh1 / name).read_bytes() == (sh4 / name).read_bytes()

    ds_train = MemmapPretrainDataset(sh4, split="train", seq_len=32)
    x_first, _ = ds_train[0]
    x_last, _ = ds_train[-1]
    assert x_first.shape == (32,) and x_last.shape == (32,)


def test_sft_clean_turn_truncation_and_sft_mix(tmp_path: Path) -> None:
    tok = TLVTokenizer()
    tok.train(
        [
            "Hallo Welt wie geht es dir heute? Mir geht es sehr gut danke.",
            "def solve(x): return x * 2",
        ],
        vocab_size=400,
        min_frequency=1,
    )

    conv = [
        {"role": "system", "content": "Du bist ein Assistent."},
        {"role": "user", "content": "Erste kurze Frage?"},
        {"role": "assistant", "content": "Erste kurze Antwort."},
        {"role": "user", "content": "Zweite viel längere Frage " * 25},
        {"role": "assistant", "content": "Zweite lange Antwort " * 25},
    ]
    ids, lbs = tokenize_sft_conversation(tok, conv, max_length=110, drop_incomplete=True)
    assert 10 < len(ids) <= 110
    assert tok.special_ids.end_id in ids[-2:]
    assert any(x != -100 for x in lbs)

    # SFT-Mix Builder testen
    db = Database(tmp_path / "db.sqlite")
    corp_dir = tmp_path / "raw" / "corpora"
    corp_dir.mkdir(parents=True)

    oasst_p = corp_dir / "oasst1_de_en_sft_4.jsonl"
    oasst_recs = [
        {"messages": [{"role": "system", "content": "Du bist ein hilfreicher Assistent."}, {"role": "user", "content": f"Hallo {i}"}, {"role": "assistant", "content": f"Antwort {i}"}]}
        for i in range(6)
    ]
    oasst_p.write_text("\n".join(json.dumps(r) for r in oasst_recs) + "\n", encoding="utf-8")
    db.add_dataset(name="OASST", kind="sft", source_path="hf://oasst1", stored_path=str(oasst_p), tags=["oasst1"])

    agent_p = corp_dir / "agent_tools_de_sft_3.jsonl"
    agent_recs = [
        {
            "messages": [
                {"role": "system", "content": "Alter Agent Prompt"},
                {"role": "user", "content": f"Liste {i}"},
                {"role": "assistant", "thought": "Prüfen", "tool_call": '{"name":"list_dir","arguments":{"path":"."}}', "content": ""},
                {"role": "tool", "content": '{"ok":true}'},
                {"role": "assistant", "content": f"Fertig {i}"},
            ]
        }
        for i in range(3)
    ]
    agent_p.write_text("\n".join(json.dumps(r) for r in agent_recs) + "\n", encoding="utf-8")
    db.add_dataset(name="Agent", kind="sft", source_path="local://agent", stored_path=str(agent_p), tags=["agent"])

    code_p = corp_dir / "python_code_sft_4.jsonl"
    code_recs = [
        {"messages": [{"role": "user", "content": f"Code {i}"}, {"role": "assistant", "content": f"def f{i}(): return {i}"}]}
        for i in range(4)
    ]
    code_p.write_text("\n".join(json.dumps(r) for r in code_recs) + "\n", encoding="utf-8")
    db.add_dataset(name="Python", kind="sft", source_path="hf://python", stored_path=str(code_p), tags=["python", "code"])

    mix_res = build_sft_mix(db=db, raw_dir=tmp_path / "raw", tokenizer=tok, name="sft_test_mix", max_seq_len=1024, max_repeat=2)
    assert Path(mix_res["path"]).exists()
    assert mix_res["sampled_per_pool"]["agent"] <= 3 * 2
    assert mix_res["unique_per_pool"]["chat_de"] >= 6
    assert mix_res["sampled_per_pool"]["rag"] >= 10
    lines = [json.loads(ln) for ln in Path(mix_res["path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_agent_sys = build_system_prompt("agent")
    expected_chat_sys = build_system_prompt("chat")
    assert any(ln["messages"][0]["content"] == expected_agent_sys for ln in lines)
    assert any(ln["messages"][0]["content"] == expected_chat_sys for ln in lines)
    assert any(ln.get("rag_context") for ln in lines)
