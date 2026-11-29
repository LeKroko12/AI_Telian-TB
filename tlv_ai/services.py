"""Gemeinsame Anwendungslogik für Desktop-App, HTTP-API und CLI.

Alle Funktionen arbeiten direkt auf dem ``AppState`` und liefern einfache ``dict``s.
Fachliche Fehler werden als ``ServiceError`` (mit HTTP-ähnlichem ``status``) gemeldet.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable

from tlv_ai.core.config import SamplingConfig
from tlv_ai.core.hardware import current_vram_snapshot, inspect_hardware
from tlv_ai.data.cleaning import deduplicate_texts, text_sha256
from tlv_ai.data.extractors import extract_path
from tlv_ai.core.state import AppState


class ServiceError(Exception):
    """Fachlicher Fehler mit Status (404 = nicht gefunden, 400 = ungültig)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# === System ===
def hardware_report() -> dict[str, Any]:
    from tlv_ai.agent.tools import TOOL_DEFINITIONS
    from tlv_ai.model.config import MODEL_PRESETS, ModelConfig

    presets_info = {}
    for name in MODEL_PRESETS:
        mc = ModelConfig.from_preset(name)
        presets_info[name] = {**mc.to_dict(), "estimated_params": mc.estimate_params()}
    return {
        "hardware": inspect_hardware().model_dump(),
        "vram_live": current_vram_snapshot(),
        "presets": presets_info,
        "tools": TOOL_DEFINITIONS,
    }


# === Tokenizer ===
def resolve_tokenizer_path(state: AppState, requested: str | None = None) -> Path:
    if requested:
        p = Path(requested)
        if p.exists():
            return p
    cfg = state.config_manager.config
    if cfg.active_tokenizer_path and Path(cfg.active_tokenizer_path).exists():
        return Path(cfg.active_tokenizer_path)
    tok_files = sorted(cfg.tokenizers_path.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)
    if tok_files:
        return tok_files[0]
    raise ServiceError("Kein trainierter Tokenizer gefunden. Bitte zuerst einen Tokenizer trainieren.", 404)


def _same_path(a: str | Path | None, b: str | Path | None) -> bool:
    if not a or not b:
        return False
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return str(a) == str(b)


def list_tokenizers(state: AppState) -> list[dict[str, Any]]:
    cfg = state.config_manager.config
    items: list[dict[str, Any]] = []
    for p in sorted(cfg.tokenizers_path.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
            items.append(
                {
                    "name": p.stem,
                    "path": str(p),
                    "vocab_size": meta.get("vocab_size", 0),
                    "merges": len(meta.get("merges", [])),
                    "active": _same_path(p, cfg.active_tokenizer_path),
                }
            )
        except Exception:
            continue
    return items


def gather_texts_for_datasets(state: AppState, dataset_ids: list[str] | None, kind: str | None = None) -> list[str]:
    all_ds = state.db.list_datasets(kind=kind)
    selected = [d for d in all_ds if not dataset_ids or d["id"] in dataset_ids]
    texts: list[str] = []
    for ds in selected:
        p = Path(ds["stored_path"])
        if p.exists():
            for doc in extract_path(p):
                texts.append(doc.content)
    return texts


def train_tokenizer(
    state: AppState,
    *,
    name: str = "tlv_bpe",
    vocab_size: int = 4096,
    min_frequency: int = 2,
    dataset_ids: list[str] | None = None,
) -> dict[str, Any]:
    from tlv_ai.tokenizer.bpe import TLVTokenizer

    texts = gather_texts_for_datasets(state, dataset_ids, kind=None)
    if not texts:
        raise ServiceError(
            "Keine Datensätze zum Tokenizer-Training gefunden. Erstelle erst den Starter-Korpus oder importiere Daten."
        )
    cleaned, _ = deduplicate_texts(texts, min_chars=10)
    tok = TLVTokenizer()
    stats = tok.train(cleaned, vocab_size=vocab_size, min_frequency=min_frequency)
    safe_stem = "".join(c for c in name if c.isalnum() or c in "-_") or "tlv_bpe"
    out_path = state.config_manager.config.tokenizers_path / f"{safe_stem}.json"
    tok.save(out_path)
    state.config_manager.update({"active_tokenizer_path": str(out_path)})
    return {"path": str(out_path), "name": safe_stem, **stats}


def inspect_tokenizer(state: AppState, text: str, tokenizer_path: str | None = None) -> dict[str, Any]:
    from tlv_ai.tokenizer.bpe import TLVTokenizer

    tok_path = resolve_tokenizer_path(state, tokenizer_path)
    tok = TLVTokenizer.load(tok_path)
    pieces = tok.inspect(text)
    chars = len(text)
    n_toks = len(pieces)
    return {
        "tokenizer_path": str(tok_path),
        "vocab_size": tok.vocab_size,
        "char_count": chars,
        "token_count": n_toks,
        "chars_per_token": round(chars / max(1, n_toks), 2),
        "tokens": [
            {"id": p.token_id, "text": p.text, "bytes_hex": p.bytes_hex, "is_special": p.is_special}
            for p in pieces
        ],
    }


# === Datensätze & Shards ===
def bootstrap_datasets(state: AppState) -> dict[str, Any]:
    from tlv_ai.data.bootstrap import create_bootstrap_datasets

    return create_bootstrap_datasets(state.config_manager.config.raw_data_path, db=state.db)


def fetch_corpus(
    state: AppState,
    pack_id: str,
    max_samples: int | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    from tlv_ai.data.corpora import fetch_open_corpus

    try:
        return fetch_open_corpus(
            pack_id,
            raw_dir=state.config_manager.config.raw_data_path,
            db=state.db,
            max_samples=max_samples,
            progress_cb=progress_cb,
        )
    except Exception as exc:
        raise ServiceError(str(exc)) from exc


def corpus_catalog() -> list[dict[str, Any]]:
    from tlv_ai.data.corpora import OPEN_CORPUS_CATALOG

    return OPEN_CORPUS_CATALOG


def import_bytes(
    state: AppState,
    filename: str,
    content: bytes,
    *,
    kind: str = "pretrain",
    name: str = "",
    tags: list[str] | None = None,
    also_index_rag: bool = False,
    rag_collection: str = "default",
) -> dict[str, Any]:
    """Speichert eine hochgeladene Datei unter data/raw/uploads und registriert sie als Datensatz."""
    cfg = state.config_manager.config
    safe_name = Path(filename or "upload.txt").name
    dest_dir = cfg.raw_data_path / "uploads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    dest.write_bytes(content)

    docs = extract_path(dest)
    char_count = sum(len(d.content) for d in docs)
    sha = text_sha256("\n".join(d.content for d in docs)) if docs else text_sha256(str(len(content)))
    ds = state.db.add_dataset(
        name=name.strip() or safe_name,
        kind=kind,
        source_path=safe_name,
        stored_path=str(dest),
        file_count=max(1, len(docs)),
        byte_size=len(content),
        char_count=char_count,
        sha256=sha,
        tags=tags or [],
    )
    if also_index_rag:
        ds["rag_result"] = state.rag.index_path(rag_collection, dest)
    return ds


def import_path(
    state: AppState,
    path: str | Path,
    *,
    kind: str = "pretrain",
    name: str | None = None,
    tags: list[str] | None = None,
    also_index_rag: bool = False,
    rag_collection: str = "default",
) -> dict[str, Any]:
    """Importiert eine Datei oder einen ganzen Ordner (wird zu einer bereinigten .txt zusammengeführt)."""
    src = Path(path).resolve()
    if not src.exists():
        raise ServiceError(f"Pfad nicht gefunden: {src}", 404)
    docs = extract_path(src)
    if not docs:
        raise ServiceError("Keine unterstützten Text-/Code-/PDF-Dateien gefunden.")

    dest_dir = state.config_manager.config.raw_data_path / "imports"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{src.name}"
        shutil.copy2(src, dest)
    else:
        dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{src.name}.txt"
        dest.write_text("\n\n".join(d.content for d in docs), encoding="utf-8")

    ds = state.db.add_dataset(
        name=name or src.name,
        kind=kind,
        source_path=str(src),
        stored_path=str(dest),
        file_count=len(docs),
        byte_size=dest.stat().st_size,
        char_count=sum(len(d.content) for d in docs),
        sha256=text_sha256("\n".join(d.content[:500] for d in docs)),
        tags=tags or [],
    )
    if also_index_rag:
        ds["rag_result"] = state.rag.index_path(rag_collection, src)
    return ds


def delete_dataset(state: AppState, ds_id: str) -> None:
    if not state.db.delete_dataset(ds_id):
        raise ServiceError("Dataset nicht gefunden.", 404)


def list_shards(state: AppState) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for manifest_path in sorted(state.config_manager.config.shards_path.glob("*/manifest.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["name"] = manifest_path.parent.name
            data["path"] = str(manifest_path.parent)
            out.append(data)
        except Exception:
            continue
    return out


def build_shards(
    state: AppState,
    *,
    dataset_ids: list[str] | None = None,
    tokenizer_path: str | None = None,
    shard_name: str = "default",
    val_ratio: float = 0.05,
) -> dict[str, Any]:
    from tlv_ai.data.shards import build_pretrain_shards
    from tlv_ai.tokenizer.bpe import TLVTokenizer

    tokenizer = TLVTokenizer.load(resolve_tokenizer_path(state, tokenizer_path))
    all_ds = state.db.list_datasets(kind="pretrain") or state.db.list_datasets()
    selected = [d for d in all_ds if not dataset_ids or d["id"] in dataset_ids]
    file_paths: list[Path] = []
    seen: set[Path] = set()
    for d in selected:
        p = Path(d["stored_path"])
        if p.exists() and p.resolve() not in seen:
            seen.add(p.resolve())
            file_paths.append(p)
    if not file_paths:
        raise ServiceError("Keine gültigen Datensatz-Dateien für Shard-Erstellung vorhanden.")

    safe_name = "".join(c for c in shard_name if c.isalnum() or c in "-_.").strip(".") or "default"
    out_dir = state.config_manager.config.shards_path / safe_name
    manifest = build_pretrain_shards(file_paths, tokenizer, out_dir, val_ratio=val_ratio)
    manifest["name"] = safe_name
    manifest["path"] = str(out_dir)
    return manifest


# === Modelle ===
def delete_model(state: AppState, ckpt_id: str) -> None:
    if state.runtime.checkpoint_id == ckpt_id:
        state.runtime.unload()
    if not state.db.delete_checkpoint(ckpt_id):
        raise ServiceError("Checkpoint nicht gefunden.", 404)
    if state.config_manager.config.active_checkpoint_id == ckpt_id:
        state.config_manager.update({"active_checkpoint_id": None})


def export_int8(state: AppState, ckpt_id: str) -> dict[str, Any]:
    from tlv_ai.inference.quantize import quantize_model_int8, save_quantized_int8
    from tlv_ai.model.transformer import TLVTransformer

    ckpt = state.db.get_checkpoint(ckpt_id)
    if not ckpt:
        raise ServiceError("Checkpoint nicht gefunden.", 404)
    if ckpt.get("stage") == "quantized" or (Path(ckpt["path"]) / "model_int8.safetensors").exists():
        raise ServiceError("Dieses Modell ist bereits im INT8-Format exportiert.")
    model = TLVTransformer.load_pretrained(ckpt["path"], device="cpu")
    quantize_model_int8(model)
    export_id = f"int8-{uuid.uuid4().hex[:8]}"
    out_dir = state.config_manager.config.exports_path / f"{ckpt['name']}_{export_id}"
    save_quantized_int8(
        model,
        out_dir,
        tokenizer_path=ckpt["tokenizer_path"],
        metadata={"parent_id": ckpt_id, "quantization": "int8_per_channel"},
    )
    rec = state.db.register_checkpoint(
        checkpoint_id=export_id,
        name=f"{ckpt['name']} (INT8)",
        stage="quantized",
        preset=ckpt["preset"],
        path=str(out_dir),
        tokenizer_path=str(out_dir / "tokenizer.json"),
        parent_id=ckpt_id,
        param_count=ckpt["param_count"],
        step=ckpt["step"],
        train_loss=ckpt["train_loss"],
        val_loss=ckpt["val_loss"],
        metadata={"quantization": "int8_per_channel"},
    )
    return {"checkpoint": rec}


def compare_models(
    state: AppState,
    checkpoint_a: str,
    checkpoint_b: str,
    prompts: list[str],
    *,
    val_shard_dir: str | None = None,
    sampling: SamplingConfig | None = None,
) -> dict[str, Any]:
    from tlv_ai.training.eval import compare_checkpoints

    ckpt_a = state.db.get_checkpoint(checkpoint_a)
    ckpt_b = state.db.get_checkpoint(checkpoint_b)
    if not ckpt_a or not ckpt_b:
        raise ServiceError("Mindestens ein Checkpoint wurde nicht gefunden.", 404)
    state.runtime.unload()
    return compare_checkpoints(
        ckpt_a["path"], ckpt_b["path"], prompts, val_shard_dir=val_shard_dir, sampling=sampling
    )


# === RAG & Memories ===
def rag_index_text(state: AppState, collection: str, title: str, content: str) -> dict[str, Any]:
    return state.rag.index_text(
        collection, title=title, content=content, source_path=f"manual://{uuid.uuid4().hex[:8]}/{title}"
    )


def rag_index_bytes(state: AppState, collection: str, filename: str, content: bytes) -> dict[str, Any]:
    dest_dir = state.config_manager.config.raw_data_path / "rag_uploads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{Path(filename or 'doc.txt').name}"
    dest.write_bytes(content)
    return state.rag.index_path(collection, dest)


def rag_index_path(state: AppState, collection: str, path: str | Path) -> dict[str, Any]:
    try:
        return state.rag.index_path(collection, path)
    except FileNotFoundError as exc:
        raise ServiceError(str(exc), 404) from exc


def add_memory(state: AppState, key: str, content: str, tags: list[str] | None = None) -> dict[str, Any]:
    mem = state.db.save_memory(key, content, tags or [])
    state.rag.index_text(
        "memories", title=f"Memory: {key}", content=f"{key}: {content}", source_path=f"memory://{mem['id']}"
    )
    return mem


def message_feedback(
    state: AppState,
    msg_id: str,
    feedback: int,
    *,
    prompt: str | None = None,
    chosen: str | None = None,
    rejected: str | None = None,
) -> dict[str, Any]:
    state.db.set_message_feedback(msg_id, feedback)
    pair = None
    if prompt and chosen and rejected:
        pair = state.db.add_dpo_pair(prompt, chosen, rejected, source="ui_feedback")
    return {"ok": True, "dpo_pair": pair}
