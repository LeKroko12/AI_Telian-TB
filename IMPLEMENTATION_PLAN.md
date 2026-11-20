# Implementierungsplan: `AI_LM_TLV` — 100 % Lokale From-Scratch-KI

## Zielbeschreibung

Wir entwickeln **`AI_LM_TLV`** (Paketname `tlv_ai`), ein vollständig eigenständiges, **100 % lokal laufendes KI-System von Grund auf** — ohne Cloud-APIs, ohne fremde vortrainierte Gewichte und ohne Drittanbieter-Zensur. Du besitzt die vollständige Kontrolle über jede Komponente: Tokenizer, Modellarchitektur, Trainingsdaten, Trainingsläufe (Pre-Training, SFT, LoRA, DPO), lokales Langzeitgedächtnis (RAG), Agent-Berechtigungen sowie Bedienung über **lokale Web-UI** und **Terminal-CLI**.

Das System wird gezielt für deine lokale Hardware optimiert:
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (**8 GB VRAM**, Ada Lovelace mit nativem `bfloat16` & PyTorch SDPA/FlashAttention, Treiber 610.91 / CUDA 13.3)
- **CPU / RAM:** Intel Core i7-13620H (10 Kerne / 16 Threads), ~32 GB RAM
- **Speicher:** ~183 GB frei auf `C:`

---

## Systemarchitektur

```mermaid
flowchart TD
    subgraph UI["Bedienung (100% Lokal)"]
        WEB["Web-UI (React + Vite + TypeScript)"]
        CLI["Terminal-CLI (Typer + Rich)"]
    end

    subgraph API["Lokaler Backend-Server (FastAPI 127.0.0.1:8000)"]
        REST["REST & WebSocket Streaming API"]
        RUNNER["Training & Eval Job-Runner"]
    end

    subgraph CORE["KI-Kern (100% From Scratch in PyTorch)"]
        TOK["Eigener Byte-Level BPE Tokenizer"]
        MOD["TLV-Transformer (RMSNorm, RoPE, GQA, SwiGLU)"]
        INF["Inferenz-Engine (KV-Cache, Sampling, INT8)"]
        TRN["Trainings-Suite (Pre-Train, SFT, LoRA, DPO)"]
    end

    subgraph DATA["Daten & Lokales Gedächtnis"]
        ING["Daten-Pipeline (PDF, MD, Code, JSONL, Korpora)"]
        SHARD["Memory-Mapped Token-Shards (.bin)"]
        RAG["Hybrid-RAG (SQLite FTS5 BM25 + Vektoren + RRF)"]
        DB["SQLite Registry & Safetensors Checkpoints"]
    end

    subgraph AGENT["Agent-Runtime (Chat- vs. Agent-Modus)"]
        LOOP["ReAct / Tool-Calling Loop"]
        PERM["Berechtigungs-Guard (Allow / Ask / Deny)"]
        TOOLS["System-Tools (Files, Edit, Grep, Shell, RAG)"]
    end

    WEB --> REST
    CLI --> LOOP
    CLI --> TRN
    REST --> LOOP
    REST --> RUNNER
    RUNNER --> TRN
    LOOP --> PERM
    PERM --> TOOLS
    LOOP --> INF
    LOOP --> RAG
    INF --> MOD
    INF --> TOK
    TRN --> MOD
    TRN --> SHARD
    ING --> TOK
    ING --> SHARD
    ING --> RAG
    TRN --> DB
    MOD --> DB
```

---

## Wichtige Hinweise & Design-Entscheidungen (User Review Required)

> [!IMPORTANT]
> **Realistische Erwartungen an 100 % From-Scratch-Training auf 1× RTX 4070 (8 GB VRAM)**
> Ein komplett selbst trainiertes LLM startet mit zufälligen Gewichten (reines Rauschen). Die Software liefert die komplette produktionsreife Infrastruktur inkl. eines **eingebauten synthetischen Starter-Datensatzes (Deutsch + Englisch + Code + Tool-Calls)**, mit dem wir die gesamte Pipeline sofort auf deiner RTX 4070 testen und nachvollziehen können.
> Für echtes, flüssiges Sprach-, Wissens- und Coding-Verständnis im `small` (83M) bis `medium` (282M) Bereich benötigt ein From-Scratch-Modell jedoch große Trainingskorpora (mehrere hundert MB bis mehrere GB Text/Code, z. B. lokale Wikipedia-Dumps, Bücher, eigene Codebases) und mehrere Stunden bis Tage lokales Pre-Training + anschließendes SFT-Training. Unsere `np.memmap`-Shard-Pipeline ist von Anfang an genau dafür ausgelegt, sodass du Multi-GB-Korpora ohne RAM-Engpass trainieren und jederzeit pausieren/fortsetzen kannst.

> [!IMPORTANT]
> **Sicherheits- & Kontrollmodell im Agent-Modus**
> Im **Chat-Modus** hat die KI keinerlei Zugriff auf dein Dateisystem oder Terminal. Im **Agent-Modus** kann die KI Werkzeuge (`read_file`, `write_file`, `edit_file`, `grep_code`, `run_command`) vorschlagen. Standardmäßig sind:
> - Lese-Tools (`read_file`, `list_dir`, `grep_code`, `rag_search`) auf `Allow` innerhalb eines von dir gewählten Workspace-Ordners gesetzt,
> - Schreib- und Terminal-Tools (`write_file`, `edit_file`, `run_command`) auf **`Ask` (explizite Freigabe mit Diff-/Befehls-Vorschau)** gesetzt.
> Alle Regeln sind jederzeit in der UI und CLI vollständig konfigurierbar.

> [!NOTE]
> **100 % Offline-RAG ohne fremde Gewichte**
> Da wir vollständig auf fremde vortrainierte Modelle verzichten, arbeitet das lokale Langzeitgedächtnis (RAG) komplett eigenständig per **Hybrid-Retrieval**:
> 1. **SQLite FTS5 (BM25)** für exakte Treffer in Code, Fachbegriffen und deutschen Texten,
> 2. **Character/Word N-Gram TF-IDF Vektorindex** (pure NumPy) für unscharfe Suche, deutsche Komposita und Ähnlichkeitssuche,
> 3. **Optional Modell-eigene Embeddings** (Mean-Pooling aus den Hidden States *deines eigenen trainierten Transformers*),
> kombiniert über **Reciprocal Rank Fusion (RRF)**.

> [!NOTE]
> **Python- & CUDA-Umgebung**
> Wir nutzen `uv` für eine isolierte Projekt-Umgebung (`.venv`) mit PyTorch-CUDA (`cu130` bzw. `cu128` Index), sodass deine globale Python-Installation unberührt bleibt und die RTX 4070 sofort mit `bfloat16` und nativer PyTorch-SDPA (FlashAttention) rechnet. Falls einzelne C-Extensions noch kein Wheel für Python 3.14 bieten, nutzt `uv` automatisch Python 3.12 im Projekt-`.venv`.

---

## Modell-Presets (optimiert für RTX 4070 — 8 GB VRAM)

Alle Parameter sind in der Web-UI & Config frei anpassbar. Vier getestete Presets werden mitgeliefert:

| Preset | Parameter | `d_model` | Layer | Heads / KV-Heads (GQA) | `d_ff` (SwiGLU) | Kontext | Geschätzter Trainings-VRAM (`bf16` + Checkpointing) | Einsatzzweck |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`nano`** | ~25M | 384 | 8 | 6 / 2 | 1024 | 1024 | ~1.4 GB | Sofort-Tests, schnelle Experimente, Pipeline-Verifikation (Minuten) |
| **`small`** | ~83M | 640 | 14 | 10 / 2 | 1792 | 2048 | ~3.4 GB | Schnelles lokales Pre-Training & domänenspezifischer Assistent |
| **`base`** | ~157M | 768 | 21 | 12 / 4 | 2048 | 2048 | ~5.0 GB | Ausgewogener Haupt-Assistent für Deutsch, Englisch & Code |
| **`medium`** | ~282M | 1024 | 22 | 16 / 4 | 2816 | 2048 | ~6.4 GB (mit Chunked-CE & Grad-Ckpt) | Maximale Kapazität auf 8 GB VRAM (Pre-Training + LoRA-SFT) |

*(Standard-Vokabulargröße: `32.768` Tokens mit Weight-Tying; frei wählbar z. B. `8.192` bis `65.536`.)*

---

## Vorgeschlagene Änderungen (Dateistruktur & Komponenten)

Das Projekt wird im Repository `AI_LM_TLV` modular aufgebaut:

### 1. Projekt-Fundament, Konfiguration & Datenbank

#### [NEW] `pyproject.toml`
- Definiert das Python-Paket `tlv-ai` mit CLI-Einstiegspunkt `tlv = "tlv_ai.cli.main:app"`.
- Konfiguriert `uv`-Sources für PyTorch mit CUDA (`https://download.pytorch.org/whl/cu130` bzw. Fallback `cu128`).
- Abhängigkeiten: `torch`, `numpy`, `safetensors`, `regex`, `pypdf`, `fastapi`, `uvicorn[standard]`, `websockets`, `python-multipart`, `pydantic`, `typer`, `rich`, `psutil` sowie Dev-Tools `pytest`, `httpx`.

#### [NEW] `.gitignore`
- Ignoriert `.venv/`, `data/` (Trainingskorpora, Shards, SQLite-DB), `checkpoints/`, `web/node_modules/`, `web/dist/`, `__pycache__/`.

#### [NEW] `tlv_ai/core/config.py`
- Zentrale Pydantic-Konfiguration (`AppConfig`, Pfadverwaltung für `data/`, `checkpoints/`, `exports/`, Standard-System-Prompt, Agent-Berechtigungen, aktive Modell-ID).

#### [NEW] `tlv_ai/core/hardware.py`
- Erkennt GPU, VRAM-Belegung (frei/genutzt), `bfloat16`-Fähigkeit, RAM & CPU-Kerne; berechnet automatische Empfehlungen für Micro-Batch-Size, Gradient-Accumulation und Gradient-Checkpointing.

#### [NEW] `tlv_ai/storage/db.py`
- Lokale SQLite-Datenbank (`data/tlv_ai.db`) mit Tabellen für:
  - `datasets` (Metadaten, Typ `pretrain`/`sft`/`dpo`/`rag`, Tokenzahl, Pfad, SHA-256),
  - `training_runs` & `training_metrics` (Step, Train-Loss, Val-Loss, Perplexity, LR, Tokens/s, VRAM),
  - `checkpoints` (Modell-Preset, Pfad, Abstammung/Parent, Basis-Tokenizer, Tags),
  - `conversations` & `messages` (inkl. Thought/Tool-Traces & User-Feedback für DPO!),
  - `rag_collections`, `rag_documents`, `rag_chunks` + `rag_chunks_fts` (FTS5 Volltextindex).

---

### 2. 100 % Eigener Byte-Level BPE Tokenizer

#### [NEW] `tlv_ai/tokenizer/special_tokens.py`
- Feste Spezial-Tokens ab Tag 1, damit Chat, Reasoning, RAG und Tool-Calling nativ im Vokabular verankert sind:
  ```python
  SPECIAL_TOKENS = [
      "<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
      "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
      "<|think|>", "<|/think|>",
      "<|tool_call|>", "<|/tool_call|>",
      "<|tool_result|>", "<|/tool_result|>",
      "<|context|>", "<|/context|>",
  ]
  ```
- Enthält außerdem `format_chat_prompt(...)` und `tokenize_sft_example(...)` zur exakten Erzeugung der Loss-Masken.

#### [NEW] `tlv_ai/tokenizer/bpe.py`
- Vollständige **From-Scratch-Implementierung eines Byte-Level BPE Tokenizers**:
  - Unicode-fähiges Regex-Pre-Splitting (optimiert für Deutsch inkl. Umlaute/ß, Englisch, Zahlen und Code-Einrückungen/Symbole).
  - Byte-Level-Basisalphabet (256 Bytes -> garantiert 0 % `<|unk|>` auf beliebigen Zeichen, Emojis oder Binär-/Code-Snippets).
  - Schnelles inkrementelles Pair-Frequency-Training mit Heap/Inverted-Index sowie korpus-basiertem Stratified Sampling (trainiert Vokabulare bis 32k effizient auf lokalen Daten).
  - Schneller Encoding-Cache für häufige Wort-Chunks, exakte Decode-Funktion und saubere Serialisierung als eigenes `tokenizer.json`.

---

### 3. Eigene Moderne Transformer-Architektur & Inferenz-Engine

#### [NEW] `tlv_ai/model/config.py`
- `ModelConfig`-Dataclass mit allen Presets (`nano`, `small`, `base`, `medium`), exakter Parameter-Berechnung und Validierung (`d_model % n_heads == 0`, `n_heads % n_kv_heads == 0`).

#### [NEW] `tlv_ai/model/layers.py`
- Eigenimplementierungen aller modernen Bausteine:
  - `RMSNorm`: numerisch stabil in `float32`-Akkumulation.
  - `RotaryEmbedding` (RoPE): vorab berechnete `cos`/`sin`-Caches mit dynamischer Erweiterung und konfigurierbarem `rope_theta`.
  - `GroupedQueryAttention` (GQA): optional mit **QK-Norm** (verhindert Logit-Explosionen beim From-Scratch-Training), KV-Cache-Integration und `torch.nn.functional.scaled_dot_product_attention` (automatisch FlashAttention auf RTX 4070).
  - `SwiGLUFFN`: `down(silu(gate(x)) * up(x))`.
  - `TransformerBlock`: Pre-Norm Residual-Block mit optionalem Gradient-Checkpointing.

#### [NEW] `tlv_ai/model/transformer.py`
- `TLVTransformer(nn.Module)`:
  - Vollständiger Decoder-Only-Transformer mit konfigurierbarem Weight-Tying, sauberer Skalierungs-Initialisierung (residual scaling $1/\sqrt{2L}$),
  - **Chunked Cross-Entropy Loss** (berechnet den Loss in Sequenz-Blöcken, spart bis zu ~1 GB VRAM bei `V=32768`!),
  - `extract_embeddings(input_ids)` (liefert Mean-Pooled Hidden States für modell-eigenes RAG),
  - Sicheres Laden/Speichern über **`safetensors`** (`model.safetensors` + `config.json` + `tokenizer.json` + `metadata.json`).

#### [NEW] `tlv_ai/model/lora.py`
- Eigene From-Scratch-LoRA-Implementierung (`LoRALinear`, `inject_lora`, `merge_lora`, `save_lora_adapter`, `load_lora_adapter`): erlaubt ressourcenschonendes Fachwissen-/Stil-Training auf eigenen Checkpoints und verlustfreies Zusammenführen (`merge`).

#### [NEW] `tlv_ai/inference/kv_cache.py` & `tlv_ai/inference/quantize.py`
- Effizienter `KVCache` pro Layer für schnelle autoregressive Generierung.
- Eigene **Per-Channel INT8 Weight-Only Quantisierung** (`Int8Linear`) zum Export kleiner, extrem schneller Inferenz-Checkpoints (auch für CPU-Fallback).

#### [NEW] `tlv_ai/inference/generator.py`
- Streaming-Textgenerator mit Temperature, Top-K, Top-P, Min-P, Repetition Penalty, Seed-Reproduzierbarkeit, Stop-Sequenzen und Abbruch-Signal (`cancel_event`).

---

### 4. Daten-Pipeline & Komplette Trainings-Suite

#### [NEW] `tlv_ai/data/extractors.py` & `tlv_ai/data/cleaning.py`
- Liest `.txt`, `.md`, `.pdf` (via `pypdf`), `.jsonl`, `.json`, `.csv` sowie ganze Code-Verzeichnisse (mit automatischem `.gitignore`- und Binär-Filter).
- Normalisierung (Unicode NFC), Duplikat-Entfernung (SHA-256 Dokument- & Absatz-Hashing), Qualitätsfilter (Mindestlänge, Wiederholungs-Ratio).

#### [NEW] `tlv_ai/data/shards.py`
- Tokenisiert beliebig große Text- & Code-Korpora in **Memory-Mapped Binary Shards** (`train_0000.bin`, `val_0000.bin`, `uint16`/`uint32`) inkl. `manifest.json`.
- `MemmapPretrainDataset`: liest Trainingssequenzen mit nahezu 0 MB RAM-Verbrauch direkt von SSD.
- `SFTDataset` & `DPODataset`: verarbeitet Chat-/Instruction-/Tool-Calling-JSONL-Dateien und DPO-Präferenzpaare.

#### [NEW] `tlv_ai/data/bootstrap.py`
- Erstellt einen sauberen, mehrsprachigen **Starter-Korpus (Deutsch + Englisch + Python/JS-Code + Chat + Tool-Calling-Beispiele)**, damit du direkt nach der Installation ohne externe Downloads deinen ersten Tokenizer bauen, ein `nano`-Modell pre-trainieren, per SFT/LoRA feintunen und im Chat/Agent testen kannst.

#### [NEW] `tlv_ai/training/pretrain.py`
- Pre-Training-Trainer: `bfloat16` AMP, Gradient-Accumulation, Gradient-Clipping, Gradient-Checkpointing, Cosine-Decay mit Warmup, periodische Validation-Perplexity, Sample-Generierung während des Trainings, lückenloses Resume-Checkpointing und sauberes Stop-Signal.

#### [NEW] `tlv_ai/training/sft.py` & `tlv_ai/training/dpo.py`
- **SFT-Trainer**: berechnet Cross-Entropy **ausschließlich auf Assistant-, Think- und Tool-Call-Tokens** (Masking von System-/User-/Tool-Result-Tokens); wahlweise Full Fine-Tuning oder LoRA.
- **DPO-Trainer**: trainiert direkt auf `chosen` vs. `rejected` Antworten (inkl. der im Chat per Daumen hoch/runter bewerteten Antworten!).

#### [NEW] `tlv_ai/training/runner.py` & `tlv_ai/training/eval.py`
- Asynchroner Job-Manager für Trainingsläufe mit Live-Telemetrie (Step, Loss, PPL, LR, Tokens/s, VRAM) an Web-UI und CLI.
- Evaluations-Modul zum direkten **A/B-Vergleich zweier Checkpoints** (Perplexity auf Validierungs-Shards + Prompt-Benchmark nebeneinander).

---

### 5. Lokales Langzeitgedächtnis (Hybrid-RAG) & Autonomer Agent

#### [NEW] `tlv_ai/rag/chunker.py` & `tlv_ai/rag/store.py`
- Code- und Dokument-bewusstes Chunking (behält Dateipfad, Zeilennummern, Markdown-Überschriften, PDF-Seitenzahlen).
- Hybrid-Suche aus **SQLite FTS5 (BM25)** + **N-Gram TF-IDF Vektoren** (optional zusätzlich **Modell-eigene Hidden-State-Embeddings**) verschmolzen über **Reciprocal Rank Fusion (RRF)**.

#### [NEW] `tlv_ai/agent/permissions.py`
- Granulare Policy-Engine pro Tool-Kategorie (`read`, `write`, `shell`, `memory`): `allow` | `ask` | `deny` + Workspace-Sandbox-Prüfung (verhindert Pfadausbruch `..` außerhalb des erlaubten Projektordners).

#### [NEW] `tlv_ai/agent/tools.py`
- Vollständige lokale Werkzeug-Suite:
  - `read_file` (Zeilenbereiche, Größenlimit)
  - `write_file` & `edit_file` (mit exakter Unified-Diff-Vorschau vor Freigabe)
  - `list_dir` & `grep_code` (schnelle Dateibaum- & Regex-Code-Suche)
  - `run_command` (PowerShell/Shell mit Timeout & Output-Limit)
  - `rag_search` & `save_memory` (Abruf & Speicherung im lokalen Langzeitgedächtnis)

#### [NEW] `tlv_ai/agent/engine.py`
- Zentraler **Chat- & Agent-Orchestrator**:
  - Umschaltbar zwischen **`chat`** (reines Sprachmodell, optional mit RAG) und **`agent`** (ReAct-Schleife mit `<|think|>` + `<|tool_call|>` Parser, fehlertoleranter JSON-Extraktion, interaktivem Approval-Callback und Max-Step-Schutz).
  - Protokolliert jeden Schritt als strukturierte Events (`token`, `thought`, `rag_context`, `tool_request`, `tool_result`, `done`) für Live-Anzeige in Web-UI und CLI.

---

### 6. Terminal-CLI, FastAPI-Backend & Lokale Web-UI

#### [NEW] `tlv_ai/cli/main.py`
- Vollständige `Typer` + `Rich`-CLI:
  - `tlv hardware` — GPU/CUDA/VRAM-Check & Preset-Empfehlung
  - `tlv data bootstrap | import <pfad> | build-shards | list`
  - `tlv tokenizer train | inspect "<text>"`
  - `tlv train pretrain | sft | lora | dpo`
  - `tlv eval compare <ckpt_a> <ckpt_b>`
  - `tlv rag index <pfad> | query "<frage>"`
  - `tlv chat [--mode chat|agent] [--rag] [--workspace <pfad>]` — interaktiver Terminal-Assistent mit Live-Streaming, Diff-Anzeige und Freigabe-Abfragen
  - `tlv serve [--port 8000]` — startet Backend + Web-UI lokal auf `127.0.0.1`

#### [NEW] `tlv_ai/server/app.py` & Router unter `tlv_ai/server/routes/`
- FastAPI-Server (strikt gebunden an `127.0.0.1`, keinerlei externe Netzwerkaufrufe):
  - `/api/chat` & `/ws/chat` (Streaming, Agent-Tool-Approvals, Modus-Umschaltung, DPO-Feedback-Export)
  - `/api/datasets` (Upload, Ordner-Import, Shard-Bau, Bootstrap-Generator)
  - `/api/tokenizer` (Trainieren, Live-Token-Visualisierung)
  - `/api/training` & `/ws/training` (Pretrain/SFT/LoRA/DPO starten/stoppen, Live-Loss/PPL/VRAM-Metriken)
  - `/api/models` (Checkpoints auflisten, laden, A/B vergleichen, INT8/Safetensors exportieren)
  - `/api/rag` (Collections verwalten, Dateien/Ordner indexieren, Retrieval testen)
  - `/api/settings` (System-Prompt, Sampling, Agent-Permissions, Workspace-Pfad, Hardware-Status)
  - Auslieferung des gebauten Frontends (`web/dist`) direkt über `tlv serve`.

#### [NEW] `web/` (React + Vite + TypeScript)
- Moderne, lokal gehostete Dark-Mode Studio-Oberfläche (deutschsprachig, responsiv, ohne externe CDN-Fonts/Tracker):
  1. **Chat & Agent Studio**: Umschalter Chat / Agent / RAG, Live-Token-Stream, klappbare `<think>`- und Tool-Call-Karten, interaktive **Freigabe-Dialoge mit Diff-Ansicht**, Feedback-Buttons (speichert DPO-Daten), Sampling-Regler.
  2. **Daten & Tokenizer Studio**: Drag-&-Drop-Upload (PDF, MD, TXT, JSONL), lokaler Ordner-/Repo-Import, Starter-Korpus-Button, Shard-Builder, Live-Tokenizer-Inspektor (zeigt farbige Token-Grenzen & IDs).
  3. **Training Studio**: Preset-/Custom-Architektur-Wahl, Stage-Auswahl (Pre-Training / SFT / LoRA / DPO), Hyperparameter, Start/Stop, Echtzeit-Diagramme für Loss, Perplexity & GPU-VRAM.
  4. **Modelle & Evaluation**: Checkpoint-Bibliothek, aktives Modell wechseln, A/B-Prompt-Vergleich, INT8-Export.
  5. **Wissensdatenbank (RAG) & Kontrolle**: Collections indexieren, Such-Tester, System-Prompt-Editor, Tool-Berechtigungsmatrix (`Allow` / `Ask` / `Deny`).

---

## Verifikationsplan

### Automatisierte Tests (`pytest` + Frontend-Build)
Nach der Implementierung führen wir eine umfassende Test-Suite direkt in der Projekt-Umgebung aus:
1. **Umgebungs- & GPU-Check:**
   ```powershell
   uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
   ```
2. **Unit- & Integrations-Tests (`tests/`):**
   ```powershell
   uv run pytest -v
   ```
   Abgedeckte Tests:
   - `test_tokenizer.py`: BPE-Training, Roundtrip-Treue (Deutsch/Umlaute, Code, Sonderzeichen, Spezial-Tokens), Save/Load.
   - `test_model.py`: Forward/Backward aller Presets (Formen & Parameteranzahl), **KV-Cache-Äquivalenztest** (Ausgabe mit KV-Cache == ohne KV-Cache auf numerische Toleranz), Chunked-CE-Äquivalenz, LoRA-Inject/Merge-Äquivalenz, INT8-Quantisierung, Safetensors-Roundtrip.
   - `test_data_and_training.py`: Extraktion (TXT/MD/Code/JSONL/PDF), Deduplizierung, Memmap-Shards, **echter GPU-Smoke-Run** (Pre-Training -> Loss sinkt messbar, SFT mit Assistant-Masking, LoRA-Training, DPO-Schritt, Checkpoint-Resume).
   - `test_rag.py`: Code-/Dokument-Chunking, BM25 + TF-IDF + RRF Retrieval-Qualität, Persistenz in SQLite.
   - `test_agent.py`: Chat- vs. Agent-Modus, Tool-Call-Parsing, Workspace-Sandbox-Schutz (Pfadausbruch wird blockiert), Permission-Engine (`allow`/`ask`/`deny`), Mock-ReAct-Schleife.
   - `test_server.py`: FastAPI REST- & WebSocket-Endpunkte inkl. Status, Datasets, RAG, Settings.
3. **Web-UI Build-Verifikation:**
   ```powershell
   cd web && npm install && npm run build
   ```

### End-to-End-Verifikation & Manuelle Prüfung
1. **Vollständiger GPU-Durchlauf über die CLI:**
   - `uv run tlv data bootstrap` -> erzeugt Starter-Korpus
   - `uv run tlv tokenizer train` -> trainiert eigenen BPE-Tokenizer
   - `uv run tlv data build-shards` -> erstellt binäre Shards
   - `uv run tlv train pretrain --preset nano --steps 100` -> trainiert dein erstes eigenes Modell auf der RTX 4070
   - `uv run tlv train sft --steps 50` -> trainiert Chat- & Tool-Calling-Format
   - `uv run tlv rag index .` -> indexiert das Projekt lokal
2. **Manuelle Prüfung:**
   - Starte `uv run tlv serve` und öffne `http://127.0.0.1:8000` im Browser: prüfe Chat- & Agent-Modus (inkl. Tool-Freigabe), Daten-Upload, Tokenizer-Inspektor, Live-Training-Graphen und RAG-Suche.
   - Starte `uv run tlv chat --mode agent --rag` im Terminal und teste das interaktive Streaming sowie die Freigabe-Abfragen.

---

## Offene Punkte vor Start

1. **Projekt- & Paketname:** Passt `AI_LM_TLV` (Python-Paket `tlv_ai`, CLI-Befehl `tlv`) oder wünschst du dir einen anderen Namen?
2. **Sprache der Benutzeroberfläche:** Soll die Web-UI und CLI komplett auf **Deutsch** (empfohlen) oder Englisch sein?
