"""Granulare Berechtigungs-Engine und Workspace-Sandbox-Schutz für Agent-Tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tlv_ai.core.config import PermissionAction, PermissionPolicy

ToolCategory = Literal["read", "write", "shell", "memory"]


@dataclass
class PermissionDecision:
    action: PermissionAction
    category: ToolCategory
    reason: str


class PermissionGuard:
    """Prüft Berechtigungen (`allow`/`ask`/`deny`) und verhindert Pfadausbrüche aus dem Workspace."""

    def __init__(self, policy: PermissionPolicy, workspace_root: Path) -> None:
        self.policy = policy
        self.workspace_root = workspace_root.resolve()

    def check_category(self, category: ToolCategory) -> PermissionDecision:
        action: PermissionAction = getattr(self.policy, category, "deny")
        reasons = {
            "allow": f"Kategorie '{category}' ist automatisch erlaubt.",
            "ask": f"Kategorie '{category}' erfordert explizite Nutzer-Freigabe.",
            "deny": f"Kategorie '{category}' ist durch die Sicherheitsrichtlinie blockiert.",
        }
        return PermissionDecision(action=action, category=category, reason=reasons[action])

    def resolve_safe_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        candidate = p.resolve() if p.is_absolute() else (self.workspace_root / p).resolve()
        if self.policy.sandbox_strict:
            try:
                candidate.relative_to(self.workspace_root)
            except ValueError as exc:
                raise PermissionError(
                    f"Sandbox-Verletzung: Pfad '{raw_path}' liegt außerhalb des erlaubten Workspace '{self.workspace_root}'."
                ) from exc
        return candidate
