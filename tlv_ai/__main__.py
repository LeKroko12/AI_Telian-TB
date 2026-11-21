"""Modul-Einstiegspunkt für `python -m tlv_ai ...` ohne runpy-Warnung."""

from __future__ import annotations

from tlv_ai.cli.main import app

if __name__ == "__main__":
    app()
