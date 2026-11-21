"""Einstiegspunkt für die gebaute TLV-AI.exe (PyInstaller)."""

import sys

from tlv_ai.desktop.app import main

if __name__ == "__main__":
    sys.exit(main())
