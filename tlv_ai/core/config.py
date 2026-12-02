"""Zentrale Konfiguration für AI_LM_TLV."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PermissionAction = Literal["allow", "ask", "deny"]


def default_project_root() -> Path:
    env_root = os.environ.get("TLV_AI_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path.cwd().resolve()


class SamplingConfig(BaseModel):
    temperature: float = Field(default=0.7, ge=0.0, le=2.5)
    top_k: int = Field(default=50, ge=0, le=1000)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    max_new_tokens: int = Field(default=512, ge=1, le=4096)
    seed: int | None = None


class PermissionPolicy(BaseModel):
    read: PermissionAction = "allow"
    write: PermissionAction = "ask"
    shell: PermissionAction = "ask"
    memory: PermissionAction = "allow"
    sandbox_strict: bool = True
    max_agent_steps: int = Field(default=8, ge=1, le=32)


DEFAULT_SYSTEM_PROMPT = (
    "Du bist AI_LM_TLV, eine 100 % lokal laufende KI. "
    "Antworte präzise, ehrlich und hilfreich auf Deutsch oder Englisch — passend zur Nutzeranfrage."
)


class AppConfig(BaseModel):
    project_root: str = Field(default_factory=lambda: str(default_project_root()))
    data_dir: str = "data"
    checkpoints_dir: str = "checkpoints"
    exports_dir: str = "exports"
    workspace_dir: str = Field(default_factory=lambda: str(default_project_root()))
    active_checkpoint_id: str | None = None
    active_tokenizer_path: str | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    default_mode: Literal["chat", "agent"] = "chat"
    rag_enabled: bool = True
    effort: Literal["low", "medium", "high"] = "low"  # Denkaufwand im Chat (siehe inference/effort.py)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    permissions: PermissionPolicy = Field(default_factory=PermissionPolicy)
    host: str = "127.0.0.1"
    port: int = 8000

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return (Path(self.project_root) / p).resolve()

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def checkpoints_path(self) -> Path:
        return self.resolve_path(self.checkpoints_dir)

    @property
    def exports_path(self) -> Path:
        return self.resolve_path(self.exports_dir)

    @property
    def workspace_path(self) -> Path:
        return self.resolve_path(self.workspace_dir)

    @property
    def db_path(self) -> Path:
        return self.data_path / "tlv_ai.db"

    @property
    def raw_data_path(self) -> Path:
        return self.data_path / "raw"

    @property
    def shards_path(self) -> Path:
        return self.data_path / "shards"

    @property
    def tokenizers_path(self) -> Path:
        return self.data_path / "tokenizers"

    def ensure_directories(self) -> None:
        for path in (
            self.data_path,
            self.raw_data_path,
            self.shards_path,
            self.tokenizers_path,
            self.checkpoints_path,
            self.exports_path,
        ):
            path.mkdir(parents=True, exist_ok=True)


class ConfigManager:
    """Lädt und speichert AppConfig persistent in data/config.json."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or default_project_root()).resolve()
        self.config_file = self.root / "data" / "config.json"
        self._config = self._load_or_init()

    def _load_or_init(self) -> AppConfig:
        if self.config_file.exists():
            try:
                raw = json.loads(self.config_file.read_text(encoding="utf-8"))
                cfg = AppConfig.model_validate(raw)
                if self._relocate(cfg):
                    self._save(cfg)
                cfg.ensure_directories()
                return cfg
            except Exception:
                pass
        cfg = AppConfig(project_root=str(self.root), workspace_dir=str(self.root))
        cfg.ensure_directories()
        self._save(cfg)
        return cfg

    def _relocate(self, cfg: AppConfig) -> bool:
        """Passt Pfade an, wenn der Projektordner verschoben/installiert wurde. Liefert True bei Änderungen."""
        try:
            moved = Path(cfg.project_root).resolve() != self.root
        except OSError:
            moved = True
        if not moved:
            return False
        old_root = cfg.project_root
        cfg.project_root = str(self.root)
        if cfg.workspace_dir == old_root or not Path(cfg.workspace_dir).exists():
            cfg.workspace_dir = str(self.root)
        tok = cfg.active_tokenizer_path
        if tok and not Path(tok).exists():
            candidate = self.root / cfg.data_dir / "tokenizers" / Path(tok).name
            cfg.active_tokenizer_path = str(candidate) if candidate.exists() else None
        return True

    def _save(self, cfg: AppConfig) -> None:
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        self.config_file.write_text(
            cfg.model_dump_json(indent=2),
            encoding="utf-8",
        )

    @property
    def config(self) -> AppConfig:
        return self._config

    def update(self, patch: dict) -> AppConfig:
        merged = self._config.model_dump()
        for key, value in patch.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        self._config = AppConfig.model_validate(merged)
        self._config.ensure_directories()
        self._save(self._config)
        return self._config


_GLOBAL_MANAGER: ConfigManager | None = None


def get_config_manager(root: Path | None = None) -> ConfigManager:
    global _GLOBAL_MANAGER
    if root is not None:
        return ConfigManager(root=root)
    if _GLOBAL_MANAGER is None:
        _GLOBAL_MANAGER = ConfigManager()
    return _GLOBAL_MANAGER
