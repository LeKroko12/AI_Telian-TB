"""FastAPI-Anwendung: optionale, 100 % lokale HTTP-/WebSocket-API (Headless-Betrieb).

Die eigentliche Logik liegt in ``tlv_ai.services`` und wird auch von der Desktop-App genutzt.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from tlv_ai import __version__, services
from tlv_ai.agent.tools import ToolRequest
from tlv_ai.core.config import SamplingConfig
from tlv_ai.core.hardware import current_vram_snapshot
from tlv_ai.core.state import AppState, create_app_state
from tlv_ai.services import ServiceError

T = TypeVar("T")


def _call(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Führt eine Service-Funktion aus und übersetzt ServiceError in HTTPException."""
    try:
        return fn(*args, **kwargs)
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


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
    effort: Literal["low", "medium", "high"] | None = None


class FeedbackReq(BaseModel):
    feedback: int  # +1 oder -1
    prompt: str | None = None
    chosen: str | None = None
    rejected: str | None = None


class DPOPairReq(BaseModel):
    prompt: str
    chosen: str
    rejected: str


def create_app(root: Path | None = None, state: AppState | None = None) -> FastAPI:
    app_state = state or create_app_state(root=root)

    app = FastAPI(title="AI_LM_TLV — 100 % Lokale From-Scratch-KI", version=__version__)
    app.state.tlv = app_state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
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
        return services.hardware_report()

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return app_state.config_manager.config.model_dump()

    @app.patch("/api/settings")
    def patch_settings(patch: dict[str, Any]) -> dict[str, Any]:
        return app_state.config_manager.update(patch).model_dump()

    # === Datasets ===
    @app.get("/api/datasets")
    def list_datasets(kind: str | None = None) -> list[dict[str, Any]]:
        return app_state.db.list_datasets(kind=kind)

    @app.get("/api/datasets/catalog")
    def datasets_catalog() -> list[dict[str, Any]]:
        return services.corpus_catalog()

    @app.post("/api/datasets/fetch-corpus")
    def api_fetch_corpus(req: FetchCorpusReq) -> dict[str, Any]:
        return _call(services.fetch_corpus, app_state, req.pack_id, req.max_samples)

    @app.post("/api/datasets/bootstrap")
    def bootstrap_datasets() -> dict[str, Any]:
        return services.bootstrap_datasets(app_state)

    @app.post("/api/datasets/upload")
    async def upload_dataset(
        file: UploadFile = File(...),
        kind: str = Form("pretrain"),
        name: str = Form(""),
        tags: str = Form(""),
        also_index_rag: bool = Form(False),
        rag_collection: str = Form("default"),
    ) -> dict[str, Any]:
        return services.import_bytes(
            app_state,
            file.filename or "upload.txt",
            await file.read(),
            kind=kind,
            name=name,
            tags=[t.strip() for t in tags.split(",") if t.strip()],
            also_index_rag=also_index_rag,
            rag_collection=rag_collection,
        )

    @app.post("/api/datasets/import-path")
    def import_dataset_path(req: ImportPathReq) -> dict[str, Any]:
        return _call(
            services.import_path,
            app_state,
            req.path,
            kind=req.kind,
            name=req.name,
            tags=req.tags,
            also_index_rag=req.also_index_rag,
            rag_collection=req.rag_collection,
        )

    @app.delete("/api/datasets/{ds_id}")
    def delete_dataset(ds_id: str) -> dict[str, bool]:
        _call(services.delete_dataset, app_state, ds_id)
        return {"deleted": True}

    @app.get("/api/shards")
    def list_shards() -> list[dict[str, Any]]:
        return services.list_shards(app_state)

    @app.post("/api/datasets/build-shards")
    def api_build_shards(req: BuildShardsReq) -> dict[str, Any]:
        return _call(
            services.build_shards,
            app_state,
            dataset_ids=req.dataset_ids,
            tokenizer_path=req.tokenizer_path,
            shard_name=req.shard_name,
            val_ratio=req.val_ratio,
        )

    # === Tokenizer ===
    @app.get("/api/tokenizer/list")
    def list_tokenizers() -> list[dict[str, Any]]:
        return services.list_tokenizers(app_state)

    @app.post("/api/tokenizer/train")
    def train_tokenizer(req: TrainTokenizerReq) -> dict[str, Any]:
        return _call(
            services.train_tokenizer,
            app_state,
            name=req.name,
            vocab_size=req.vocab_size,
            min_frequency=req.min_frequency,
            dataset_ids=req.dataset_ids,
        )

    @app.post("/api/tokenizer/inspect")
    def inspect_tokenizer(req: InspectTokenizerReq) -> dict[str, Any]:
        return _call(services.inspect_tokenizer, app_state, req.text, req.tokenizer_path)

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
        return {"stop_requested": app_state.trainer.stop()}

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
        _call(services.delete_model, app_state, ckpt_id)
        return {"deleted": True}

    @app.post("/api/models/{ckpt_id}/export-int8")
    def export_model_int8(ckpt_id: str) -> dict[str, Any]:
        return _call(services.export_int8, app_state, ckpt_id)

    @app.post("/api/models/compare")
    def api_compare_models(req: CompareModelsReq) -> dict[str, Any]:
        return _call(
            services.compare_models,
            app_state,
            req.checkpoint_a,
            req.checkpoint_b,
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
        return _call(services.rag_index_path, app_state, req.collection, req.path)

    @app.post("/api/rag/index-text")
    def rag_index_text(req: RAGIndexTextReq) -> dict[str, Any]:
        return services.rag_index_text(app_state, req.collection, req.title, req.content)

    @app.post("/api/rag/upload")
    async def rag_upload_file(file: UploadFile = File(...), collection: str = Form("default")) -> dict[str, Any]:
        return services.rag_index_bytes(app_state, collection, file.filename or "doc.txt", await file.read())

    @app.post("/api/rag/search")
    def rag_search(req: RAGSearchReq) -> dict[str, Any]:
        hits = app_state.rag.search(req.query, collection_name=req.collection, top_k=req.top_k)
        return {"query": req.query, "results": [h.to_dict() for h in hits]}

    @app.get("/api/memories")
    def list_memories() -> list[dict[str, Any]]:
        return app_state.db.list_memories()

    @app.post("/api/memories")
    def add_memory(req: SaveMemoryReq) -> dict[str, Any]:
        return services.add_memory(app_state, req.key, req.content, req.tags)

    # === Conversations & Chat ===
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
        return services.message_feedback(
            app_state, msg_id, req.feedback, prompt=req.prompt, chosen=req.chosen, rejected=req.rejected
        )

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
                effort=req.effort,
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
                            effort=send_payload.get("effort"),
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

    return app
