"""Ein verschobenes/installiertes Projekt findet seine Daten und Checkpoints wieder."""

from __future__ import annotations

import shutil
from pathlib import Path

from tlv_ai.core.state import create_app_state


def test_project_can_be_moved(tmp_path: Path) -> None:
    src = tmp_path / "alt"
    state = create_app_state(root=src)
    ckpt_dir = state.config_manager.config.checkpoints_path / "tlv-test_sft-abc"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    tok = state.config_manager.config.tokenizers_path / "tok.json"
    tok.write_text("{}", encoding="utf-8")
    state.db.register_checkpoint(
        checkpoint_id="sft-abc", name="tlv-test", stage="sft", preset="nano",
        path=str(ckpt_dir), tokenizer_path=str(ckpt_dir / "tokenizer.json"),
    )
    state.config_manager.update({"active_checkpoint_id": "sft-abc", "active_tokenizer_path": str(tok)})
    del state

    dst = tmp_path / "neu"
    shutil.move(str(src), str(dst))
    moved = create_app_state(root=dst)
    cfg = moved.config_manager.config

    assert Path(cfg.project_root) == dst.resolve()
    assert Path(cfg.workspace_dir) == dst.resolve()
    assert Path(cfg.active_tokenizer_path) == (dst / "data" / "tokenizers" / "tok.json").resolve()
    ckpt = moved.db.get_checkpoint("sft-abc")
    assert Path(ckpt["path"]) == (dst / "checkpoints" / "tlv-test_sft-abc").resolve()
    assert Path(ckpt["tokenizer_path"]).exists()
