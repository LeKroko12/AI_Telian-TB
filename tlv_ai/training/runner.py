"""Asynchroner Background-Job-Runner für Live-Training & WebSocket-Metrik-Streaming."""

from __future__ import annotations

import asyncio
import threading
import uuid
from typing import Any, Callable

from tlv_ai.core.config import AppConfig
from tlv_ai.storage.db import Database
from tlv_ai.training.dpo import DPOConfig, run_dpo
from tlv_ai.training.pretrain import PretrainConfig, run_pretrain
from tlv_ai.training.sft import SFTConfig, run_sft


class TrainingJobRunner:
    """Führt jeweils einen GPU-Trainingslauf im Hintergrund aus und streamt Live-Metriken."""

    def __init__(self, app_config: AppConfig, db: Database) -> None:
        self.app_config = app_config
        self.db = db
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._active_run_id: str | None = None
        self._active_stage: str | None = None
        self._last_metric: dict[str, Any] | None = None
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._thread is not None and self._thread.is_alive(),
                "run_id": self._active_run_id,
                "stage": self._active_stage,
                "last_metric": self._last_metric,
            }

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        with self._lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))

    def add_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        """Registriert einen synchronen Callback (z. B. Desktop-App); wird im Trainings-Thread aufgerufen."""
        with self._lock:
            self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def _broadcast(self, event: dict[str, Any]) -> None:
        with self._lock:
            if event.get("type") == "metric":
                self._last_metric = event.get("data")
            subs = list(self._subscribers)
            listeners = list(self._listeners)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, event)
            except Exception:
                pass
        for fn in listeners:
            try:
                fn(event)
            except Exception:
                pass

    def start(self, stage: str, config_payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError(f"Ein Trainingslauf ({self._active_run_id}) ist bereits aktiv.")
            run_id = str(uuid.uuid4())[:12]
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._active_run_id = run_id
            self._active_stage = stage
            self._last_metric = None

            def worker() -> None:
                def on_metric(m: dict[str, Any]) -> None:
                    self._broadcast({"type": "metric", "data": m})

                try:
                    if stage == "pretrain":
                        cfg = PretrainConfig.model_validate(config_payload)
                        res = run_pretrain(
                            cfg, app_config=self.app_config, db=self.db,
                            on_metric=on_metric, stop_event=stop_event, run_id=run_id,
                        )
                    elif stage in ("sft", "lora"):
                        payload = dict(config_payload)
                        if stage == "lora":
                            payload["use_lora"] = True
                        cfg_sft = SFTConfig.model_validate(payload)
                        res = run_sft(
                            cfg_sft, app_config=self.app_config, db=self.db,
                            on_metric=on_metric, stop_event=stop_event, run_id=run_id,
                        )
                    elif stage == "dpo":
                        cfg_dpo = DPOConfig.model_validate(config_payload)
                        res = run_dpo(
                            cfg_dpo, app_config=self.app_config, db=self.db,
                            on_metric=on_metric, stop_event=stop_event, run_id=run_id,
                        )
                    else:
                        raise ValueError(f"Unbekannte Trainings-Stage: {stage}")
                    self._broadcast({"type": "finished", "data": res})
                except Exception as exc:
                    self._broadcast({"type": "error", "data": {"run_id": run_id, "error": str(exc)}})

            self._thread = threading.Thread(target=worker, name=f"tlv-train-{run_id}", daemon=True)
            self._thread.start()
            return {"run_id": run_id, "stage": stage, "status": "started"}

    def stop(self) -> bool:
        with self._lock:
            if self._stop_event is not None and self._thread is not None and self._thread.is_alive():
                self._stop_event.set()
                return True
            return False
