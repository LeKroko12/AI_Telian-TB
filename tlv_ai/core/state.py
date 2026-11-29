"""Zentraler Anwendungszustand für Desktop-App, Server, CLI und Tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tlv_ai.agent.engine import AgentEngine, ModelRuntime
from tlv_ai.core.config import ConfigManager
from tlv_ai.rag.store import RAGStore
from tlv_ai.storage.db import Database
from tlv_ai.training.runner import TrainingJobRunner


@dataclass
class AppState:
    config_manager: ConfigManager
    db: Database
    rag: RAGStore
    runtime: ModelRuntime
    agent: AgentEngine
    trainer: TrainingJobRunner


def create_app_state(root: Path | None = None) -> AppState:
    cfg_mgr = ConfigManager(root=root)
    cfg = cfg_mgr.config
    cfg.ensure_directories()
    db = Database(cfg.db_path)
    db.relocate_checkpoints(cfg.checkpoints_path)  # Projekt verschoben/installiert → Pfade nachziehen
    db.mark_orphaned_runs_stopped()  # beim Start läuft kein Training → abgebrochene Altläufe abschließen
    rag = RAGStore(db)
    runtime = ModelRuntime(db, cfg_mgr)
    agent = AgentEngine(runtime=runtime, db=db, rag=rag, config_manager=cfg_mgr)
    trainer = TrainingJobRunner(cfg, db)
    return AppState(
        config_manager=cfg_mgr,
        db=db,
        rag=rag,
        runtime=runtime,
        agent=agent,
        trainer=trainer,
    )
