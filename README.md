# AI_LM_TLV — 100 % Lokale From-Scratch-KI
# UNOPTIMIERT, SEHR KLEIN, NICHT FÜR WICHTGE AKTIVITÄTEN NUTZEN, NICHT GLAUBEN WAS DIE KI SAGT !!!

**AI_LM_TLV** ist ein vollständig eigenständiges, 100 % lokal laufendes KI-System von Grund auf — ohne Cloud-APIs, ohne fremde vortrainierte Modellgewichte und mit voller Kontrolle über Tokenizer, Architektur, Daten, Training, lokales Langzeitgedächtnis (RAG) und Agent-Berechtigungen.

## Kernfunktionen

- **100 % eigener Byte-Level BPE Tokenizer** (`tlv_ai/tokenizer/`): 0 % Unknown-Tokens, optimiert für Deutsch, Englisch & Quellcode inkl. nativer Spezial-Tokens (`<|think|>`, `<|tool_call|>`, `<|tool_result|>`, `<|context|>`).
- **Moderne Transformer-Architektur von Grund auf** (`tlv_ai/model/`): RMSNorm, RoPE, Grouped-Query Attention (GQA) mit optionaler QK-Norm & nativer Flash/SDPA-Beschleunigung, SwiGLU, Chunked Cross-Entropy Loss (spart ~1 GB VRAM), Safetensors-Speicherung, eigene LoRA-Engine und Per-Channel INT8-Quantisierung.
- **RTX-4070-optimierte Presets (8 GB VRAM)**: `nano` (~25M), `small` (~83M), `base` (~157M) und `medium` (~282M Parameter) mit `bfloat16` AMP, Gradient Accumulation und Gradient Checkpointing.
- **Komplette Daten- & Trainings-Suite** (`tlv_ai/data/`, `tlv_ai/training/`): Extraktoren für PDF, Markdown, TXT, Code-Repos & JSONL, Deduplizierung, Memory-Mapped Binary Shards (`.bin`), Pre-Training (mit Resume), SFT (Assistant-Only Loss-Masking), LoRA-Adapter, DPO-Alignment und A/B-Checkpoint-Vergleich.
- **100 % Offline Hybrid-RAG** (`tlv_ai/rag/`): SQLite FTS5 (BM25) + Feature-Hashed Char/Word-N-Gram Vektoren + Reciprocal Rank Fusion (RRF).
- **Chat- & Agent-Engine** (`tlv_ai/agent/`): Umschaltbar zwischen reinem Chat-Modus und autonomem Agent-Modus (`read_file`, `write_file`, `edit_file`, `list_dir`, `grep_code`, `run_command`, `rag_search`, `save_memory`) mit Workspace-Sandbox und `Allow` / `Ask` (Diff-Vorschau) / `Deny`-Berechtigungen.
- **Desktop-App & Terminal-CLI** (`tlv_ai/desktop/`, `tlv_ai/cli/`): native Windows-11-Anwendung (`TLV-AI.exe`, PySide6 + Fluent-Design) mit Chat & Agent; Modelle, Training (Live-Loss-Kurve), Daten & Tokenizer sowie Gedächtnis (RAG) unter Einstellungen → Developer – oder direkt im Terminal (`tlv chat`). Optional gibt es eine Headless-HTTP-API (`tlv serve`).

---

## Schnellstart

```powershell
# 1. Abhängigkeiten mit CUDA-PyTorch synchronisieren (inkl. Desktop-App)
uv sync --extra dev --extra desktop

# 2. Hardware & CUDA-GPU prüfen
uv run tlv hardware

# 3. Starter-Korpus erstellen, eigenen Tokenizer trainieren & Binary Shards bauen
uv run tlv data bootstrap
uv run tlv tokenizer train --vocab-size 4096
uv run tlv data build-shards

# 4. Erstes eigenes Modell lokal auf der GPU trainieren (Pre-Training -> SFT)
uv run tlv train pretrain --preset nano --steps 100
uv run tlv train sft --steps 50

# 5. Projekt ins lokale RAG-Gedächtnis indexieren
uv run tlv rag index .

# 6. Desktop-App starten
uv run tlv desktop

# Oder direkt im Terminal chatten / im Agent-Modus arbeiten:
uv run tlv chat --mode agent --rag
```

## Desktop-App (TLV-AI.exe)

Die Oberfläche ist eine native Desktop-Anwendung – kein Browser, kein Server.

```powershell
# Direkt aus dem Projekt starten
uv run tlv desktop

# Eigenständige exe bauen -> dist\TLV-AI\TLV-AI.exe (inkl. PyTorch/CUDA, ~3–4 GB)
.\scripts\build_exe.ps1
```

- **Projektordner:** Liegt die exe in einem Ordner mit `data/` bzw. `checkpoints/` (oder im Unterordner `dist\`), wird dieser automatisch genutzt. Sonst fragt die App beim ersten Start nach einem Ordner und merkt ihn sich (`%APPDATA%\TLV-AI\desktop.json`). Wechsel jederzeit über *Datei → Projektordner wechseln …*.
- **Aufbau:** Links steht nur der Chatverlauf, rechts der Chat. Modelle, Training, Daten und Gedächtnis liegen unter *Einstellungen → Developer*. Das Design folgt Windows 11 (Hell/Dunkel und Akzentfarbe wie im System).
- **Tastenkürzel:** `Strg+N` neuer Chat, `Strg+,` Einstellungen, `Esc` zurück zum Chat, `F5` aktualisieren; im Chat sendet `Enter` (`Umschalt+Enter` = neue Zeile).
- **Logdatei der exe:** `%APPDATA%\TLV-AI\tlv-ai.log`.

## Installer (Setup.exe mit aktuellem Modell)

```powershell
# Offline-Installer bauen -> dist\installer\TLV-Setup-<Version>-<Modell>.exe
.\scripts\build_installer.ps1                        # aktives Modell, vorhandene exe
.\scripts\build_installer.ps1 -RebuildExe            # exe vorher neu bauen
.\scripts\build_installer.ps1 -Checkpoint sft-xxxx   # anderes Modell einpacken
```

- Enthält die Desktop-App (inkl. PyTorch/CUDA) und **nur das ausgewählte Modell** samt Tokenizer – keine Trainingsdaten, keine Chats.
- Installiert pro Benutzer nach `%LOCALAPPDATA%\Programs\TLV` (keine Admin-Rechte nötig), mit Startmenü- und optionaler Desktop-Verknüpfung.
- Bei Updates und Deinstallation bleiben Chats und Einstellungen (`data\`) erhalten.
- Benötigt Inno Setup 6 (`winget install JRSoftware.InnoSetup`).

## Eigene Daten trainieren

```powershell
# Beliebige PDF-, Markdown-, TXT-, JSONL-Dateien oder ganze Code-Ordner importieren
uv run tlv data import C:\Pfad\zu\deinen\Dokumenten --kind pretrain
uv run tlv data import C:\Pfad\zu\deinen\chats.jsonl --kind sft

# Shards neu bauen und weitertrainieren
uv run tlv data build-shards
uv run tlv train pretrain --preset small --steps 2000 --grad-ckpt
```

## Tests ausführen

```powershell
uv run pytest -v
```

> **Hinweis zu Windows (`tlv.exe`-Sperre):** Solange `tlv desktop` oder `tlv serve` läuft, sperrt Windows `tlv.exe`. Beende die App vor `uv sync` oder rufe CLI-Befehle direkt über `.\.venv\Scripts\python.exe -m tlv_ai ...` auf.
