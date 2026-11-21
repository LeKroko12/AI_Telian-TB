"""Kompatibilitäts-Re-Export: der Anwendungszustand liegt in ``tlv_ai.core.state``."""

from tlv_ai.core.state import AppState, create_app_state

__all__ = ["AppState", "create_app_state"]
