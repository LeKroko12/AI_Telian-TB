"""Stellt den Inhalt des Installers zusammen: frisches Projekt mit nur dem aktuellen Modell.

Aufruf (aus dem Projektordner):
    uv run python packaging/stage_installer.py [--checkpoint <ID>] [--out build/installer_payload]

Ergebnis: <out>/data (Config, leere Datenbank mit registriertem Modell, Tokenizer) und
<out>/checkpoints/<Modell>/ (nur die finalen Gewichte, ohne best/-Kopie).
Gibt am Ende eine Zeile ``MODEL=<name>`` und ``CHECKPOINT=<id>`` aus (für das Build-Skript).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from tlv_ai.core.state import create_app_state

MODEL_FILES = ("config.json", "metadata.json", "model.safetensors", "tokenizer.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", help="Checkpoint-ID (Standard: aktuell aktives Modell)")
    ap.add_argument("--out", default="build/installer_payload")
    args = ap.parse_args()

    src_root = Path.cwd()
    src = create_app_state(root=src_root)
    src_cfg = src.config_manager.config
    ckpt_id = args.checkpoint or src_cfg.active_checkpoint_id
    ckpt = src.db.get_checkpoint(ckpt_id) if ckpt_id else None
    if not ckpt:
        raise SystemExit(f"Checkpoint nicht gefunden: {ckpt_id!r}. Mit --checkpoint <ID> angeben.")
    ckpt_src = Path(ckpt["path"])
    missing = [f for f in MODEL_FILES if not (ckpt_src / f).exists()]
    if missing:
        raise SystemExit(f"Im Checkpoint fehlen Dateien: {missing}")

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    dst = create_app_state(root=out)
    dst_cfg = dst.config_manager.config

    # Modell (nur finale Gewichte)
    ckpt_dst = dst_cfg.checkpoints_path / ckpt_src.name
    ckpt_dst.mkdir(parents=True)
    for f in MODEL_FILES:
        shutil.copy2(ckpt_src / f, ckpt_dst / f)

    # Tokenizer für Daten/Shards (gleicher Tokenizer wie im Modell)
    tok_dst = dst_cfg.tokenizers_path / f"{ckpt['name']}_tokenizer.json"
    shutil.copy2(ckpt_src / "tokenizer.json", tok_dst)

    meta = ckpt.get("metadata") or {}
    dst.db.register_checkpoint(
        checkpoint_id=ckpt["id"], name=ckpt["name"], stage=ckpt["stage"], preset=ckpt["preset"],
        path=str(ckpt_dst), tokenizer_path=str(ckpt_dst / "tokenizer.json"), parent_id=None,
        param_count=ckpt["param_count"], step=ckpt["step"], train_loss=ckpt["train_loss"],
        val_loss=ckpt["val_loss"], metadata=meta if isinstance(meta, dict) else {},
    )
    # Einstellungen übernehmen (ohne persönliche Pfade)
    dst.config_manager.update(
        {
            "active_checkpoint_id": ckpt["id"],
            "active_tokenizer_path": str(tok_dst),
            "system_prompt": src_cfg.system_prompt,
            "default_mode": src_cfg.default_mode,
            "sampling": src_cfg.sampling.model_dump(),
            "permissions": src_cfg.permissions.model_dump(),
            "rag_enabled": False,
        }
    )
    del dst
    # SQLite-Nebendateien entfernen, damit nur eine saubere Datenbank installiert wird
    for extra in out.glob("data/*.db-*"):
        extra.unlink(missing_ok=True)

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"Payload: {out}  ({size / 1e6:.0f} MB)")
    print(json.dumps({"MODEL": ckpt["name"], "CHECKPOINT": ckpt["id"]}))


if __name__ == "__main__":
    main()
