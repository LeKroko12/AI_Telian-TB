"""Optionale lokale FastAPI-API (REST + WebSockets) für AI_LM_TLV.

Importe erfolgen lazy, damit z. B. die Desktop-App ``tlv_ai.server.state`` nutzen kann,
ohne FastAPI zu laden.
"""

from __future__ import annotations

from typing import Any

from tlv_ai.core.state import AppState, create_app_state

__all__ = ["AppState", "create_app", "create_app_state"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from tlv_ai.server.app import create_app

        return create_app
    raise AttributeError(name)
