"""FastAPI-Anwendung: 100 % lokaler API- & WebSocket-Server inkl. statischer Web-UI."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tlv_ai import __version__
from tlv_ai.agent.tools import TOOL_DEFINITIONS, ToolRequest
from tlv_ai.core.config import SamplingConfig
from tlv_ai.core.hardware import current_vram_snapshot, inspect_hardware
from tlv_ai.data.bootstrap import create_bootstrap_datasets
from tlv_ai.data.cleaning import deduplicate_texts, text_sha256
from tlv_ai.data.corpora import OPEN_CORPUS_CATALOG, fetch_open_corpus
from tlv_ai.data.extractors import extract_path
from tlv_ai.data.shards import build_pretrain_shards
from tlv_ai.inference.quantize import quantize_model_int8, save_quantized_int8
from tlv_ai.model.config import MODEL_PRESETS, ModelConfig
from tlv_ai.model.transformer import TLVTransformer
from tlv_ai.server.state import AppState, create_app_state
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.training.eval import compare_checkpoints


# --- Request Schemas ---
class ImportPathReq(BaseModel):
    path: str
    kind: str = "pretrain"
    name: str | None = None
    tags: list[str] = Field(default_factory=list)
    also_index_rag: bool = False
    rag_collection: str = "default"


class FetchCorpusReq(BaseModel):
    pack_id: str
    max_samples: int | None = None


class BuildShardsReq(BaseModel):
    dataset_ids: list[str] | None = None
    tokenizer_path: str | None = None
    shard_name: str = "default"
    val_ratio: float = Field(default=0.05, ge=0.01, le=0.5)


class TrainTokenizerReq(BaseModel):
    name: str = "tlv_bpe"
    vocab_size: int = Field(default=4096, ge=300, le=65536)
    min_frequency: int = Field(default=2, ge=1, le=100)
    dataset_ids: list[str] | None = None


class InspectTokenizerReq(BaseModel):
    text: str
    tokenizer_path: str | None = None


class StartTrainingReq(BaseModel):
    stage: str = "pretrain"  # pretrain | sft | lora | dpo
    config: dict[str, Any]


class CompareModelsReq(BaseModel):
    checkpoint_a: str
    checkpoint_b: str
    prompts: list[str]
    val_shard_dir: str | None = None
    sampling: SamplingConfig | None = None


class CreateCollectionReq(BaseModel):
    name: str
    description: str = ""


class RAGIndexPathReq(BaseModel):
    collection: str = "default"
    path: str


class RAGIndexTextReq(BaseModel):
    collection: str = "default"
    title: str
    content: str


class RAGSearchReq(BaseModel):
    query: str
    collection: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class SaveMemoryReq(BaseModel):
    key: str
    content: str
    tags: list[str] = Field(default_factory=list)


class CreateConversationReq(BaseModel):
    title: str = "Neuer Chat"
    mode: str = "chat"


class ChatSyncReq(BaseModel):
    conversation_id: str | None = None
    message: str
    mode: str | None = None
    use_rag: bool | None = None
    rag_collection: str | None = None
    checkpoint_id: str | None = None
    sampling: SamplingConfig | None = None


class FeedbackReq(BaseModel):
    feedback: int  # +1 oder -1
    prompt: str | None = None
    chosen: str | None = None
    rejected: str | None = None


class DPOPairReq(BaseModel):
    prompt: str
    chosen: str
    rejected: str


def _resolve_tokenizer_path(state: AppState, requested: str | None = None) -> Path:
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
    raise HTTPException(status_code=404, detail="Kein trainierter Tokenizer gefunden. Bitte zuerst einen Tokenizer trainieren.")


def _gather_texts_for_datasets(state: AppState, dataset_ids: list[str] | None, kind: str | None = None) -> list[str]:
    all_ds = state.db.list_datasets(kind=kind)
    selected = [d for d in all_ds if not dataset_ids or d["id"] in dataset_ids]
    texts: list[str] = []
    for ds in selected:
        p = Path(ds["stored_path"])
        if p.exists():
            for doc in extract_path(p):
                texts.append(doc.content)
    return texts


def create_app(root: Path | None = None, state: AppState | None = None) -> FastAPI:
    app_state = state or create_app_state(root=root)

    app = FastAPI(
        title="AI_LM_TLV — 100 % Lokale From-Scratch-KI",
        version=__version__,
    )
    app.state.tlv = app_state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # === System, Hardware & Settings ===
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "runtime": app_state.runtime.status()}

    @app.get("/api/hardware")
    def hardware() -> dict[str, Any]:
        rep = inspect_hardware()
        presets_info = {}
        for name in MODEL_PRESETS:
            mc = ModelConfig.from_preset(name)
            presets_info[name] = {**mc.to_dict(), "estimated_params": mc.estimate_params()}
        return {
            "hardware": rep.model_dump(),
            "vram_live": current_vram_snapshot(),
            "presets": presets_info,
            "tools": TOOL_DEFINITIONS,
        }

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return app_state.config_manager.config.model_dump()

    @app.patch("/api/settings")
    def patch_settings(patch: dict[str, Any]) -> dict[str, Any]:
        updated = app_state.config_manager.update(patch)
        return updated.model_dump()

    # === Datasets ===
    @app.get("/api/datasets")
    def list_datasets(kind: str | None = None) -> list[dict[str, Any]]:
        return app_state.db.list_datasets(kind=kind)

    @app.get("/api/datasets/catalog")
    def datasets_catalog() -> list[dict[str, Any]]:
        return OPEN_CORPUS_CATALOG

    @app.post("/api/datasets/fetch-corpus")
    def api_fetch_corpus(req: FetchCorpusReq) -> dict[str, Any]:
        cfg = app_state.config_manager.config
        try:
            return fetch_open_corpus(
                req.pack_id,
                raw_dir=cfg.raw_data_path,
                db=app_state.db,
                max_samples=req.max_samples,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/datasets/bootstrap")
    def bootstrap_datasets() -> dict[str, Any]:
        cfg = app_state.config_manager.config
        return create_bootstrap_datasets(cfg.raw_data_path, db=app_state.db)

    @app.post("/api/datasets/upload")
    async def upload_dataset(
        file: UploadFile = File(...),
        kind: str = Form("pretrain"),
        name: str = Form(""),
        tags: str = Form(""),
        also_index_rag: bool = Form(False),
        rag_collection: str = Form("default"),
    ) -> dict[str, Any]:
        cfg = app_state.config_manager.config
        safe_name = Path(file.filename or "upload.txt").name
        dest_dir = cfg.raw_data_path / "uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        content_bytes = await file.read()
        dest.write_bytes(content_bytes)

        docs = extract_path(dest)
        char_count = sum(len(d.content) for d in docs)
        sha = text_sha256("\n".join(d.content for d in docs)) if docs else text_sha256(str(len(content_bytes)))
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        ds = app_state.db.add_dataset(
            name=name.strip() or safe_name,
            kind=kind,
            source_path=safe_name,
            stored_path=str(dest),
            file_count=max(1, len(docs)),
            byte_size=len(content_bytes),
            char_count=char_count,
            sha256=sha,
            tags=tag_list,
        )
        if also_index_rag:
            ds["rag_result"] = app_state.rag.index_path(rag_collection, dest)
        return ds

    @app.post("/api/datasets/import-path")
    def import_dataset_path(req: ImportPathReq) -> dict[str, Any]:
        src = Path(req.path).resolve()
        if not src.exists():
            raise HTTPException(status_code=404, detail=f"Pfad nicht gefunden: {src}")
        docs = extract_path(src)
        if not docs:
            raise HTTPException(status_code=400, detail="Keine unterstützten Text-/Code-/PDF-Dateien gefunden.")

        cfg = app_state.config_manager.config
        if src.is_file():
            dest_dir = cfg.raw_data_path / "imports"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{src.name}"
            shutil.copy2(src, dest)
            stored = str(dest)
            byte_size = dest.stat().st_size
        else:
            # Verzeichnis-Korpus sauber als bereinigte Datei zusammenführen
            dest_dir = cfg.raw_data_path / "imports"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{src.name}.txt"
            merged = "\n\n".join(d.content for d in docs)
            dest.write_text(merged, encoding="utf-8")
            stored = str(dest)
            byte_size = dest.stat().st_size

        char_count = sum(len(d.content) for d in docs)
        sha = text_sha256("\n".join(d.content[:500] for d in docs))
        ds = app_state.db.add_dataset(
            name=req.name or src.name,
            kind=req.kind,
            source_path=str(src),
            stored_path=stored,
            file_count=len(docs),
            byte_size=byte_size,
            char_count=char_count,
            sha256=sha,
            tags=req.tags,
        )
        if req.also_index_rag:
            ds["rag_result"] = app_state.rag.index_path(req.rag_collection, src)
        return ds

    @app.delete("/api/datasets/{ds_id}")
    def delete_dataset(ds_id: str) -> dict[str, bool]:
        ok = app_state.db.delete_dataset(ds_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Dataset nicht gefunden.")
        return {"deleted": True}

    @app.get("/api/shards")
    def list_shards() -> list[dict[str, Any]]:
        cfg = app_state.config_manager.config
        out: list[dict[str, Any]] = []
        for manifest_path in sorted(cfg.shards_path.glob("*/manifest.json")):
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                data["name"] = manifest_path.parent.name
                data["path"] = str(manifest_path.parent)
                out.append(data)
            except Exception:
                continue
        return out

    @app.post("/api/datasets/build-shards")
    def api_build_shards(req: BuildShardsReq) -> dict[str, Any]:
        tok_path = _resolve_tokenizer_path(app_state, req.tokenizer_path)
        tokenizer = TLVTokenizer.load(tok_path)
        raw_texts = _gather_texts_for_datasets(app_state, req.dataset_ids, kind="pretrain")
        if not raw_texts:
            raw_texts = _gather_texts_for_datasets(app_state, req.dataset_ids, kind=None)
        cleaned, clean_stats = deduplicate_texts(raw_texts, min_chars=15)
        if not cleaned:
            raise HTTPException(status_code=400, detail="Keine bereinigten Texte für Shard-Erstellung vorhanden.")

        out_dir = app_state.config_manager.config.shards_path / req.shard_name
        manifest = build_pretrain_shards(cleaned, tokenizer, out_dir, val_ratio=req.val_ratio)
        manifest["path"] = str(out_dir)
        manifest["cleaning"] = clean_stats
        return manifest

    # === Tokenizer ===
    @app.get("/api/tokenizer/list")
    def list_tokenizers() -> list[dict[str, Any]]:
        cfg = app_state.config_manager.config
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
                        "active": str(p) == cfg.active_tokenizer_path,
                    }
                )
            except Exception:
                continue
        return items

    @app.post("/api/tokenizer/train")
    def train_tokenizer(req: TrainTokenizerReq) -> dict[str, Any]:
        texts = _gather_texts_for_datasets(app_state, req.dataset_ids, kind=None)
        if not texts:
            raise HTTPException(
                status_code=400,
                detail="Keine Datensätze zum Tokenizer-Training gefunden. Erstelle erst den Starter-Korpus oder importiere Daten.",
            )
        cleaned, _ = deduplicate_texts(texts, min_chars=10)
        tok = TLVTokenizer()
        stats = tok.train(cleaned, vocab_size=req.vocab_size, min_frequency=req.min_frequency)
        safe_stem = "".join(c for c in req.name if c.isalnum() or c in "-_") or "tlv_bpe"
        out_path = app_state.config_manager.config.tokenizers_path / f"{safe_stem}.json"
        tok.save(out_path)
        app_state.config_manager.update({"active_tokenizer_path": str(out_path)})
        return {"path": str(out_path), "name": safe_stem, **stats}

    @app.post("/api/tokenizer/inspect")
    def inspect_tokenizer(req: InspectTokenizerReq) -> dict[str, Any]:
        tok_path = _resolve_tokenizer_path(app_state, req.tokenizer_path)
        tok = TLVTokenizer.load(tok_path)
        pieces = tok.inspect(req.text)
        chars = len(req.text)
        n_toks = len(pieces)
        return {
            "tokenizer_path": str(tok_path),
            "vocab_size": tok.vocab_size,
            "char_count": chars,
            "token_count": n_toks,
            "chars_per_token": round(chars / max(1, n_toks), 2),
            "tokens": [
                {
                    "id": p.token_id,
                    "text": p.text,
                    "bytes_hex": p.bytes_hex,
                    "is_special": p.is_special,
                }
                for p in pieces
            ],
        }

    # === Training ===
    @app.get("/api/training/status")
    def training_status() -> dict[str, Any]:
        return {**app_state.trainer.status(), "vram": current_vram_snapshot()}

    @app.get("/api/training/runs")
    def list_training_runs() -> list[dict[str, Any]]:
        return app_state.db.list_training_runs()

    @app.get("/api/training/runs/{run_id}")
    def get_training_run(run_id: str) -> dict[str, Any]:
        run = app_state.db.get_training_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Trainingslauf nicht gefunden.")
        return run

    @app.post("/api/training/start")
    def start_training(req: StartTrainingReq) -> dict[str, Any]:
        # Aktives Inferenz-Modell vor Training entladen, um volle 8 GB VRAM freizugeben
        app_state.runtime.unload()
        try:
            return app_state.trainer.start(req.stage, req.config)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/training/stop")
    def stop_training() -> dict[str, Any]:
        stopped = app_state.trainer.stop()
        return {"stop_requested": stopped}

    @app.websocket("/ws/training")
    async def ws_training(ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()
        q = app_state.trainer.subscribe(loop)
        try:
            await ws.send_json({"type": "status", "data": app_state.trainer.status()})
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15.0)
                    await ws.send_json(event)
                except asyncio.TimeoutError:
                    await ws.send_json({"type": "heartbeat", "vram": current_vram_snapshot()})
        except WebSocketDisconnect:
            pass
        finally:
            app_state.trainer.unsubscribe(loop, q)

    # === Models & Evaluation ===
    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        return {
            "checkpoints": app_state.db.list_checkpoints(),
            "runtime": app_state.runtime.status(),
            "active_checkpoint_id": app_state.config_manager.config.active_checkpoint_id,
        }

    @app.post("/api/models/{ckpt_id}/load")
    def load_model(ckpt_id: str) -> dict[str, Any]:
        try:
            ckpt = app_state.runtime.load_checkpoint(ckpt_id)
            return {"loaded": True, "checkpoint": ckpt, "runtime": app_state.runtime.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/models/unload")
    def unload_model() -> dict[str, Any]:
        app_state.runtime.unload()
        return {"unloaded": True, "runtime": app_state.runtime.status()}

    @app.delete("/api/models/{ckpt_id}")
    def delete_model(ckpt_id: str) -> dict[str, bool]:
        if app_state.runtime.checkpoint_id == ckpt_id:
            app_state.runtime.unload()
        ok = app_state.db.delete_checkpoint(ckpt_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Checkpoint nicht gefunden.")
        return {"deleted": True}

    @app.post("/api/models/{ckpt_id}/export-int8")
    def export_model_int8(ckpt_id: str) -> dict[str, Any]:
        ckpt = app_state.db.get_checkpoint(ckpt_id)
        if not ckpt:
            raise HTTPException(status_code=404, detail="Checkpoint nicht gefunden.")
        model = TLVTransformer.load_pretrained(ckpt["path"], device="cpu")
        quantize_model_int8(model)
        export_id = f"int8-{uuid.uuid4().hex[:8]}"
        out_dir = app_state.config_manager.config.exports_path / f"{ckpt['name']}_{export_id}"
        save_quantized_int8(
            model,
            out_dir,
            tokenizer_path=ckpt["tokenizer_path"],
            metadata={"parent_id": ckpt_id, "quantization": "int8_per_channel"},
        )
        rec = app_state.db.register_checkpoint(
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

    @app.post("/api/models/compare")
    def api_compare_models(req: CompareModelsReq) -> dict[str, Any]:
        ckpt_a = app_state.db.get_checkpoint(req.checkpoint_a)
        ckpt_b = app_state.db.get_checkpoint(req.checkpoint_b)
        if not ckpt_a or not ckpt_b:
            raise HTTPException(status_code=404, detail="Mindestens ein Checkpoint wurde nicht gefunden.")
        app_state.runtime.unload()
        return compare_checkpoints(
            ckpt_a["path"],
            ckpt_b["path"],
            req.prompts,
            val_shard_dir=req.val_shard_dir,
            sampling=req.sampling,
        )

    # === RAG & Memories ===
    @app.get("/api/rag/collections")
    def rag_collections() -> list[dict[str, Any]]:
        return app_state.rag.list_collections()

    @app.post("/api/rag/collections")
    def rag_create_collection(req: CreateCollectionReq) -> dict[str, Any]:
        return app_state.rag.ensure_collection(req.name, req.description)

    @app.delete("/api/rag/collections/{name_or_id}")
    def rag_delete_collection(name_or_id: str) -> dict[str, bool]:
        return {"deleted": app_state.rag.delete_collection(name_or_id)}

    @app.post("/api/rag/index-path")
    def rag_index_path(req: RAGIndexPathReq) -> dict[str, Any]:
        try:
            return app_state.rag.index_path(req.collection, req.path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/rag/index-text")
    def rag_index_text(req: RAGIndexTextReq) -> dict[str, Any]:
        return app_state.rag.index_text(
            req.collection,
            title=req.title,
            content=req.content,
            source_path=f"manual://{uuid.uuid4().hex[:8]}/{req.title}",
        )

    @app.post("/api/rag/upload")
    async def rag_upload_file(
        file: UploadFile = File(...),
        collection: str = Form("default"),
    ) -> dict[str, Any]:
        cfg = app_state.config_manager.config
        safe_name = Path(file.filename or "doc.txt").name
        dest_dir = cfg.raw_data_path / "rag_uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        dest.write_bytes(await file.read())
        return app_state.rag.index_path(collection, dest)

    @app.post("/api/rag/search")
    def rag_search(req: RAGSearchReq) -> dict[str, Any]:
        hits = app_state.rag.search(req.query, collection_name=req.collection, top_k=req.top_k)
        return {"query": req.query, "results": [h.to_dict() for h in hits]}

    @app.get("/api/memories")
    def list_memories() -> list[dict[str, Any]]:
        return app_state.db.list_memories()

    @app.post("/api/memories")
    def add_memory(req: SaveMemoryReq) -> dict[str, Any]:
        mem = app_state.db.save_memory(req.key, req.content, req.tags)
        app_state.rag.index_text(
            "memories", title=f"Memory: {req.key}", content=f"{req.key}: {req.content}", source_path=f"memory://{mem['id']}"
        )
        return mem

    # === Conversations, Chat & Agent WebSocket ===
    @app.get("/api/conversations")
    def list_conversations() -> list[dict[str, Any]]:
        return app_state.db.list_conversations()

    @app.post("/api/conversations")
    def create_conversation(req: CreateConversationReq) -> dict[str, Any]:
        return app_state.db.create_conversation(
            title=req.title, mode=req.mode, checkpoint_id=app_state.config_manager.config.active_checkpoint_id
        )

    @app.get("/api/conversations/{conv_id}")
    def get_conversation(conv_id: str) -> dict[str, Any]:
        conv = app_state.db.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Konversation nicht gefunden.")
        return conv

    @app.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: str) -> dict[str, bool]:
        return {"deleted": app_state.db.delete_conversation(conv_id)}

    @app.post("/api/messages/{msg_id}/feedback")
    def message_feedback(msg_id: str, req: FeedbackReq) -> dict[str, Any]:
        app_state.db.set_message_feedback(msg_id, req.feedback)
        pair = None
        if req.prompt and req.chosen and req.rejected:
            pair = app_state.db.add_dpo_pair(req.prompt, req.chosen, req.rejected, source="ui_feedback")
        return {"ok": True, "dpo_pair": pair}

    @app.get("/api/dpo/pairs")
    def list_dpo_pairs() -> list[dict[str, Any]]:
        return app_state.db.list_dpo_pairs()

    @app.post("/api/dpo/pairs")
    def create_dpo_pair(req: DPOPairReq) -> dict[str, Any]:
        return app_state.db.add_dpo_pair(req.prompt, req.chosen, req.rejected, source="manual")

    @app.post("/api/chat")
    def chat_sync(req: ChatSyncReq) -> dict[str, Any]:
        cid = req.conversation_id
        if not cid:
            conv = app_state.db.create_conversation(
                title=req.message[:48], mode=req.mode or app_state.config_manager.config.default_mode
            )
            cid = conv["id"]
        try:
            msg = app_state.agent.run_turn(
                conversation_id=cid,
                user_message=req.message,
                mode=req.mode,
                use_rag=req.use_rag,
                rag_collection=req.rag_collection,
                checkpoint_id=req.checkpoint_id,
                sampling=req.sampling,
            )
            return {"conversation_id": cid, "message": msg}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.websocket("/ws/chat")
    async def ws_chat(ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        pending_approvals: dict[str, tuple[threading.Event, dict[str, bool]]] = {}
        active_cancel: threading.Event | None = None
        active_worker: threading.Thread | None = None

        async def writer() -> None:
            while True:
                ev = await out_q.get()
                if ev is None:
                    break
                await ws.send_json(ev)

        writer_task = asyncio.create_task(writer())

        try:
            while True:
                data = await ws.receive_json()
                msg_type = data.get("type")

                if msg_type == "approval_response":
                    call_id = str(data.get("call_id", ""))
                    if call_id in pending_approvals:
                        ev, holder = pending_approvals[call_id]
                        holder["approved"] = bool(data.get("approved", False))
                        ev.set()
                    continue

                if msg_type == "cancel":
                    if active_cancel is not None:
                        active_cancel.set()
                    continue

                if msg_type != "send":
                    continue

                if active_worker is not None and active_worker.is_alive():
                    await out_q.put({"type": "error", "error": "Eine Antwort wird bereits generiert."})
                    continue

                text = str(data.get("message", "")).strip()
                if not text:
                    continue

                conv_id = data.get("conversation_id")
                if not conv_id:
                    conv = app_state.db.create_conversation(
                        title=text[:48], mode=data.get("mode") or app_state.config_manager.config.default_mode
                    )
                    conv_id = conv["id"]
                    await out_q.put({"type": "conversation_created", "conversation": conv})

                cancel_ev = threading.Event()
                active_cancel = cancel_ev

                def on_event(ev: dict[str, Any]) -> None:
                    loop.call_soon_threadsafe(out_q.put_nowait, ev)

                def approval_cb(req_obj: ToolRequest) -> bool:
                    wait_ev = threading.Event()
                    holder = {"approved": False}
                    pending_approvals[req_obj.call_id] = (wait_ev, holder)
                    loop.call_soon_threadsafe(
                        out_q.put_nowait,
                        {
                            "type": "approval_required",
                            "data": {
                                "call_id": req_obj.call_id,
                                "name": req_obj.name,
                                "category": req_obj.category,
                                "arguments": req_obj.arguments,
                                "preview": req_obj.preview,
                                "diff": req_obj.diff,
                            },
                        },
                    )
                    wait_ev.wait(timeout=300.0)
                    pending_approvals.pop(req_obj.call_id, None)
                    return holder["approved"]

                sampling_obj = SamplingConfig.model_validate(data["sampling"]) if data.get("sampling") else None
                send_payload = dict(data)
                target_conv_id = str(conv_id)

                def run_bg() -> None:
                    try:
                        app_state.agent.run_turn(
                            conversation_id=target_conv_id,
                            user_message=text,
                            mode=send_payload.get("mode"),
                            use_rag=send_payload.get("use_rag"),
                            rag_collection=send_payload.get("rag_collection"),
                            checkpoint_id=send_payload.get("checkpoint_id"),
                            sampling=sampling_obj,
                            on_event=on_event,
                            approval_callback=approval_cb,
                            cancel_event=cancel_ev,
                        )
                    except Exception as exc:
                        loop.call_soon_threadsafe(out_q.put_nowait, {"type": "error", "error": str(exc)})

                active_worker = threading.Thread(target=run_bg, daemon=True)
                active_worker.start()
        except WebSocketDisconnect:
            pass
        finally:
            if active_cancel is not None:
                active_cancel.set()
            for ev, holder in list(pending_approvals.values()):
                holder["approved"] = False
                ev.set()
            pending_approvals.clear()
            await out_q.put(None)
            try:
                await writer_task
            except Exception:
                pass

    # === Gebaute lokale Web-UI (web/dist) direkt ausliefern ===
    web_dist = Path(app_state.config_manager.config.project_root) / "web" / "dist"
    if web_dist.exists() and (web_dist / "index.html").exists():
        assets_dir = web_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> Any:
            if full_path.startswith("api/") or full_path.startswith("ws/"):
                raise HTTPException(status_code=404, detail="Endpoint nicht gefunden.")
            candidate = web_dist / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(web_dist / "index.html"))

    return app
