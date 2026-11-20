# AI_LM_TLV — 100 % Lokale From-Scratch-KI

**AI_LM_TLV** ist ein vollständig eigenständiges, 100 % lokal laufendes KI-System von Grund auf — ohne Cloud-APIs, ohne fremde vortrainierte Modellgewichte und mit voller Kontrolle über Tokenizer, Architektur, Daten, Training, lokales Langzeitgedächtnis (RAG) und Agent-Berechtigungen.

## Kernfunktionen

- **100 % eigener Byte-Level BPE Tokenizer** (`tlv_ai/tokenizer/`): 0 % Unknown-Tokens, optimiert für Deutsch, Englisch & Quellcode inkl. nativer Spezial-Tokens (`<|think|>`, `<|tool_call|>`, `<|tool_result|>`, `<|context|>`).
- **Moderne Transformer-Architektur von Grund auf** (`tlv_ai/model/`): RMSNorm, RoPE, Grouped-Query Attention (GQA) mit optionaler QK-Norm & nativer Flash/SDPA-Beschleunigung, SwiGLU, Chunked Cross-Entropy Loss (spart ~1 GB VRAM), Safetensors-Speicherung, eigene LoRA-Engine und Per-Channel INT8-Quantisierung.
- **RTX-4070-optimierte Presets (8 GB VRAM)**: `nano` (~25M), `small` (~83M), `base` (~157M) und `medium` (~282M Parameter) mit `bfloat16` AMP, Gradient Accumulation und Gradient Checkpointing.
- **Komplette Daten- & Trainings-Suite** (`tlv_ai/data/`, `tlv_ai/training/`): Extraktoren für PDF, Markdown, TXT, Code-Repos & JSONL, Deduplizierung, Memory-Mapped Binary Shards (`.bin`), Pre-Training (mit Resume), SFT (Assistant-Only Loss-Masking), LoRA-Adapter, DPO-Alignment und A/B-Checkpoint-Vergleich.
- **100 % Offline Hybrid-RAG** (`tlv_ai/rag/`): SQLite FTS5 (BM25) + Feature-Hashed Char/Word-N-Gram Vektoren + Reciprocal Rank Fusion (RRF).
- **Chat- & Agent-Engine** (`tlv_ai/agent/`): Umschaltbar zwischen reinem Chat-Modus und autonomem Agent-Modus (`read_file`, `write_file`, `edit_file`, `list_dir`, `grep_code`, `run_command`, `rag_search`, `save_memory`) mit Workspace-Sandbox und `Allow` / `Ask` (Diff-Vorschau) / `Deny`-Berechtigungen.
- **Lokale Web-UI & Terminal-CLI** (`web/`, `tlv_ai/cli/`): Bedienung im Browser (`http://127.0.0.1:8000`) oder direkt im Terminal (`tlv chat`).

---

## Schnellstart

```powershell
# 1. Abhängigkeiten mit CUDA-PyTorch synchronisieren
uv sync --extra dev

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

# 6. Web-UI + Backend lokal starten (http://127.0.0.1:8000)
uv run tlv serve

# Oder direkt im Terminal chatten / im Agent-Modus arbeiten:
uv run tlv chat --mode agent --rag
```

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
