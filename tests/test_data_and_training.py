"""Integrations-Tests für Daten-Pipeline, Shards sowie Pre-Training, SFT, LoRA & DPO auf GPU/CPU."""

from pathlib import Path

import torch

from tlv_ai.core.config import ConfigManager
from tlv_ai.data import (
    MemmapPretrainDataset,
    build_pretrain_shards,
    create_bootstrap_datasets,
    deduplicate_texts,
    extract_path,
)
from tlv_ai.storage.db import Database
from tlv_ai.tokenizer import TLVTokenizer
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

    # 4. Pre-Training Smoke-Run (nutzt CUDA RTX 4070 automatisch falls verfügbar)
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
        custom_model_overrides={"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "d_ff": 128},
    )
    pt_res = run_pretrain(pt_cfg, app_config=app_cfg, db=db, on_metric=metrics_seen.append)
    assert pt_res["status"] == "completed"
    assert len(metrics_seen) == 12
    # Loss muss sichtbar sinken
    assert metrics_seen[-1]["train_loss"] < metrics_seen[0]["train_loss"]
    pt_ckpt = pt_res["checkpoint"]

    # 5. Checkpoint-Resume prüfen
    resume_cfg = pt_cfg.model_copy(update={"resume_from": pt_ckpt["path"], "steps": 4, "output_name": "smoke-pt-resume"})
    resumed = run_pretrain(resume_cfg, app_config=app_cfg, db=db)
    assert resumed["step"] == 16

    # 6. LoRA SFT Smoke-Run auf Starter-Chat/Agent-Daten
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
    )
    sft_res = run_sft(sft_cfg, app_config=app_cfg, db=db)
    assert sft_res["status"] == "completed"
    sft_ckpt = sft_res["checkpoint"]
    assert sft_ckpt["parent_id"] == pt_ckpt["id"]

    # 7. DPO Alignment Smoke-Run (inkl. DB-Feedback)
    db.add_dpo_pair("Was ist AI_LM_TLV?", "Eine 100 % lokale KI.", "Keine Ahnung.")
    dpo_cfg = DPOConfig(
        base_checkpoint_id=sft_ckpt["id"],
        dataset_paths=[boot["dpo_path"]],
        include_db_feedback=True,
        output_name="smoke-dpo",
        steps=4,
        max_seq_len=128,
        use_lora=True,
        lora_rank=4,
    )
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
