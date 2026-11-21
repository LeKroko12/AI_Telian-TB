# Plan: AI_LM_TLV — Ausbaustufe v3 (500 MB + Kritische Fixes + Agent & Benchmark)

> [!NOTE]
> Dieser Plan ist **vollständig eigenständig** — auch in einer neuen Unterhaltung reicht der Satz: **„Führe `next_steps_plan.md` komplett aus“** (für einen automatisierten Lauf über Nacht gerne mit `/goal`).

---

## Ausgangslage (Stand Commit `d1efe8f TLV-T-V_1`)

Der erste große Lauf (`small`, 67,2M Parameter, RTX 4070 Laptop GPU 8 GB VRAM) ist abgeschlossen:

| Checkpoint | Stage | Ergebnis |
|---|---|---|
| `pt-e4bce715-f3e` | Pre-Training, 3.500 Steps | bester Val-Loss **3,128** (Step 2500), danach Anstieg auf **3,244** (Overfitting auf 10,7M Tokens) |
| `sft-2447f598-1fe` | Full SFT, 1.000 Steps | Train-Loss 0,18; **aktuell aktiv** |
| `dpo-4b07eeee-f8e` | DPO, 60 Steps | Loss 0,000 auf nur 5 Paaren, kaum Wirkung |

**Festgelegte Entscheidungen für v3:**
- **Datenmenge:** **~500 MB** (~120–150 Mio. Tokens, DE + EN + Python-Code + vollständiges OpenAssistant DE/EN + echte Workspace-Agent-Beispiele)
- **Download-Strategie:** **Parquet-Direktdownload (`pyarrow`)** als schneller Hauptweg (~500 MB in < 1–2 Min., 0× Fehler 429) + sequenzieller `/rows`-Downloader mit `Retry-After` & `.partial`-Resume als Fallback
- **Modell & Tokenizer:** **`small` (~67,2M Parameter)** ab `pt-e4bce715-f3e` weitertrainieren (Resume); **Tokenizer `data/tokenizers/tlv_v2_8k.json` bleibt unverändert!**

---

## Architektur & Ablauf (v3)

```mermaid
flowchart LR
    A["1. Kritische Code-Fixes\n(25MB-Limit, Resume-LR, best/)"] --> B["2. Parquet-Downloader\n(~500 MB DE/EN/Code/Chat)"]
    B --> C["3. Streaming + Multiprocessing\nShards (corpus_v3, tlv_v2_8k)"]
    D["4. Einheitlicher Agent-Prompt\n(<250 Tok) + Workspace-Tool-SFT"] --> F
    C --> E["5. Resume Pre-Training\npt-e4bce715-f3e (~1 Epoche)"]
    E --> F["6. Full SFT (seq_len=1024,\nVal-Split, best/)"]
    F --> G["7. Held-out-Benchmark\n(tlv eval bench)"]
    G --> H["8. DPO erst ab >= 50 Paaren"]
```

---

## Wichtige Hinweise

> [!IMPORTANT]
> **Tokenizer `tlv_v2_8k.json` NICHT neu trainieren!** Nur mit unverändertem Vokabular (`8.192` Tokens) lässt sich `pt-e4bce715-f3e` sauber per `--resume` fortsetzen.

> [!IMPORTANT]
> **Zeitbedarf (RTX 4070 Laptop GPU, 8 GB VRAM):**
> - Parquet-Download (~500 MB): **ca. 1–3 Min.**
> - Paralleler Shard-Bau (8 Worker): **ca. 5–12 Min.**
> - Pre-Training (`small`, ~8.000 Steps × 16.384 Tokens ≈ 131 Mio. Tokens): **ca. 2,5–3 Std.**
> - Full SFT (`seq_len=1024`, ~1.500 Steps, Val-Split): **ca. 30–45 Min.**

> [!WARNING]
> **Realistische Erwartung:** Ein 67M-Modell auf 500 MB erreicht deutlich flüssigeres Deutsch/Englisch, stabilen Python-Code und funktionierende einfache Tool-Calls (`list_dir`, `read_file`, `grep_code`) — aber kein enzyklopädisches Weltwissen auf Frontier-Niveau. Fortschritt wird objektiv über den neuen Held-out-Benchmark (`tlv eval bench`) gegen `sft-2447f598-1fe` gemessen.

---

## Vorgeschlagene Code-Änderungen (Reihenfolge nach Abhängigkeit)

### 0. Abhängigkeiten & Modul-Einstiegspunkt

#### [MODIFY] `pyproject.toml`
- `pyarrow>=18.0.0` in `dependencies` aufnehmen (für schnellen Parquet-Direktdownload ohne HF-API-Rate-Limits).

#### [NEW] `tlv_ai/__main__.py`
- Ermöglicht sauberen Aufruf per `.\.venv\Scripts\python.exe -m tlv_ai ...` ohne `runpy`-Warnung (wichtig, solange `tlv.exe` von einem laufenden `tlv serve` gesperrt ist).

---

### 1. Kritischer Fix: 25-MB-Dateilimit beseitigen & Streaming-Extraktion

#### [MODIFY] `tlv_ai/data/extractors.py`
- **Problem bisher:** `MAX_FILE_BYTES = 25 * 1024 * 1024` verwirft jede Einzeldatei > 25 MB stillschweigend (`return None`). Bei 500 MB Korpusdateien (`fineweb2_de` ~170 MB, `wikipedia_de` ~200 MB) würden die Daten beim Shard-Bau komplett ignoriert!
- **Lösung:**
  - Neue Streaming-Funktion `iter_text_blocks(path: Path, *, target_chars: int = 3000) -> Iterator[str]`, die `.txt` und `.jsonl` zeilenweise ohne Größenlimit liest und saubere ~3.000-Zeichen-Blöcke ausgibt (minimaler RAM-Verbrauch).
  - `MAX_FILE_BYTES` gilt nur noch beim generischen Verzeichnis-Crawling (`extract_path`) für unbekannte Code-/Log-Dateien, **nicht** für registrierte Pre-Training-Korpusdateien.

---

### 2. Schneller Parquet-Korpus-Downloader + sequenzieller Fallback

#### [MODIFY] `tlv_ai/data/corpora.py`
- **Hauptweg (Parquet via `pyarrow`):**
  - Fragt `https://datasets-server.huggingface.co/parquet?dataset=<dataset>&config=<config>&split=<split>` ab (1 einziger API-Call, kein Login nötig).
  - Lädt nur so viele `.parquet`-Dateien nacheinander herunter, bis `max_samples` erreicht sind, liest sie per `pyarrow.parquet.ParquetFile.iter_batches(batch_size=1024)` und streamt die Texte/Zeilen direkt auf Disk (0× HTTP 429, ~50× schneller!).
- **Fallback (sequenzielles `/rows`):**
  - Falls ein Datensatz kein Parquet anbietet: 1 Request zur Zeit (~0,3 s Pause), `Retry-After`-Header beachten (bis 8 Versuche, max. 60 s), fehlgeschlagene Seiten am Ende wiederholen & als `missing_pages` melden, direktes Streaming in `.partial`-Datei + `*.progress.json` für nahtloses Fortsetzen.
- **`OPEN_CORPUS_CATALOG` Limits anheben:**
  - `fineweb_de`: `max_samples = 120_000`
  - `wiki_de`: `max_samples = 25_000`
  - `wiki_en`: `max_samples = 20_000`
  - `python_code`: `max_samples = 18_000`
  - `oasst1_chat`: `max_samples = 85_000` (vollständiger Datensatz, damit alle Eltern-Kind-Dialogbäume auf DE & EN vollständig rekonstruiert werden!)
  - `default_samples` bleiben moderat für schnelle Web-UI-Klicks.
- **Alte kleine Duplikat-Dateien sauber handhaben:** Vor erneutem Laden desselben `pack_id` optional alte kleinere Datei ersetzen, damit sich `data/raw/corpora/` nicht unnötig füllt.

#### [MODIFY] `tlv_ai/cli/main.py`
- `tlv data fetch` zeigt Fortschrittsbalken (Rich), genutzte Methode (`parquet` vs `rows`), Dateigröße und ggf. `missing_pages`.

---

### 3. Paralleler Streaming-Shard-Bau & $O(\log N)$-Lookup

#### [MODIFY] `tlv_ai/data/shards.py`
- `build_pretrain_shards` akzeptiert Dateipfade oder Text-Iteratoren via `iter_text_blocks`, dedupliziert Blöcke per SHA-256 (95/5-Split ohne Leckage), tokenisiert parallel per `multiprocessing.Pool(workers)` (Standard: `min(8, os.cpu_count())`) und streamt Token-Puffer direkt in `train_XXXX.bin` / `val_XXXX.bin` (`uint16`), ohne alle Token-Listen im RAM zu halten.
- `MemmapPretrainDataset.__getitem__`: lineare Schleife durch `bisect.bisect_right(self.cumulative_blocks, idx) - 1` ersetzen ($O(\log N)$ bei 60+ Shards).

#### [MODIFY] `tlv_ai/cli/main.py` → `data build-shards`
- Option `--workers` (Standard `8`) hinzufügen und Dateipfade direkt per Streaming an `build_pretrain_shards` übergeben (kein komplettes Einlesen aller 500 MB in den RAM!).

---

### 4. Einheitlicher kompakter Agent-Prompt & echter Workspace-Tool-SFT-Generator

#### [NEW] `tlv_ai/agent/prompts.py`
- Eine einzige gemeinsame Quelle für Engine **und** SFT-Generator:
  ```python
  def compact_tool_instructions() -> str: ...  # Ziel: < 250 Tokens statt 473!

  def build_system_prompt(mode: str, base_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
      if mode == "agent":
          return f"{base_prompt}\n\n{compact_tool_instructions()}"
      return base_prompt
  ```

#### [MODIFY] `tlv_ai/agent/engine.py`
- `run_turn()` nutzt `build_system_prompt(active_mode, cfg.system_prompt)` statt `_agent_tool_instructions()`.

#### [MODIFY] `tlv_ai/data/corpora.py` → `_generate_agent_tool_sft`
- Nutzt exakt `build_system_prompt("agent")`.
- Generiert **400–600 vielfältige Beispiele direkt aus dem echten Workspace (`tlv_ai/`, `tests/`, `web/src/`)**:
  - Echte `list_dir`-, `read_file`- und `grep_code`-Ausgaben aus realen Dateien.
  - Verschiedene deutsche & englische Nutzerformulierungen.
  - Mehrstufige Abläufe (`list_dir` → `read_file` → Antwort; `grep_code` → `read_file` → Erklärung).
  - Beispiele für `write_file` / `edit_file` / `run_command` inkl. abgelehnter Freigaben.
  - **Negative Beispiele (Agent-Modus OHNE Tool-Call):** Wissens-/Code-Fragen, bei denen das Modell direkt antworten soll, ohne ein Werkzeug aufzurufen.

---

### 5. Kritische Fixes in Pre-Training & SFT (Resume-LR, `best/`-Checkpoint, Live-Samples, Val-Split)

#### [MODIFY] `tlv_ai/training/pretrain.py`
- **Resume-LR-Schedule-Fix:** Bei `resume_from` läuft `cosine_lr` relativ zu den neuen Steps (`local_step = step - start_step - 1`, `total_steps = cfg.steps`) mit sauberem Re-Warmup (`warmup_steps`), statt schlagartig ohne Warmup zu starten.
- **Neues Feld `reset_optimizer: bool = False`** (CLI-Flag `--reset-optimizer`): Beim Weitertrainieren auf einem **neuen, viel größeren Korpus** (`corpus_v3`) werden die alten AdamW-Momente sauber zurückgesetzt, während die Modellgewichte und `start_step` erhalten bleiben.
- **`best/`-Checkpoint automatisch sichern:** Sobald ein neuer tiefster `val_loss` erreicht wird, wird zusätzlich `ckpt_dir / "best"` gespeichert (und in der DB als `best_val_loss` vermerkt), sodass leichtes Overfitting am Laufende niemals das beste Modell überschreibt!
- **Periodische Sample-Generierung (schließt den letzten offenen Kernpunkt aus `IMPLEMENTATION_PLAN.md`):** Alle `eval_interval` Steps generiert das Modell eine kurze 48-Token-Probe (z. B. `"Künstliche Intelligenz "`) und loggt sie im CLI-Output & Metrik-Event.

#### [MODIFY] `tlv_ai/training/sft.py` & [MODIFY] `tlv_ai/tokenizer/special_tokens.py`
- **SFT-Validierungssplit (`val_ratio: float = 0.05`):** Misst periodisch `val_loss` auf zurückgehaltenen Konversationen, loggt ihn in `training_metrics` (erscheint live im Training Studio!), speichert `best/` bei bestem `val_loss` und unterstützt `early_stop_patience: int = 3`.
- **Saubere Truncation:** Überlange SFT-Beispiele (> `max_seq_len`), bei denen die Assistant-Antwort samt `<|end|>` abgeschnitten würde, werden sauber auf vollständige Turns gekürzt oder im Mix herausgefiltert, damit das Modell immer sauberes Beenden lernt.

#### [NEW] `tlv_ai/data/sft_mix.py` + CLI `tlv data build-sft-mix`
- Baut reproduzierbar einen ausgewogenen SFT-Mix (max. **2× Wiederholung** pro Quelle, Längenfilter `<= 1024` Tokens):
  - ~40 % echte DE/EN-Dialoge (`oasst1_chat`),
  - ~30 % echte Workspace-Agent-Tool-Calling-Beispiele (`agent_tools_de` + `starter_sft`),
  - ~30 % Python-Code-Aufgaben (`python_code`).

---

### 6. Held-out-Benchmark & DPO-Schutz

#### [NEW] `tlv_ai/training/bench.py` + CLI `tlv eval bench <checkpoint>`
- Fester Satz aus ~30 **Held-out-Fragen** (nicht im Trainingskorpus):
  - 10 Allgemeinwissen/Sprache DE & EN (z. B. Hauptstadt Frankreich, einfache Logik, Zusammenfassung)
  - 10 Python-Coding-Aufgaben (Syntax-Check per `compile()` + Funktionsprüfung)
  - 10 Agent-Aufgaben (prüft gültigen `<|tool_call|>`, korrektes Tool + Argumente, sowie 3 Fragen, bei denen *kein* Tool aufgerufen werden darf)
- Gibt übersichtliche Rich-Tabelle + Gesamtscore aus und speichert JSON unter `exports/bench/<checkpoint>_<timestamp>.json` zum direkten Vorher/Nachher-Vergleich.

#### [MODIFY] `tlv_ai/training/dpo.py`
- Standardmäßig Abbruch mit klarem Hinweis bei **< 50 Präferenzpaaren** (umgehbar mit `--force`).
- Frühstopp, wenn der mittlere DPO-Loss unter `0.02` fällt (verhindert Überanpassung).

#### [MODIFY] `README.md`
- Kurzer Hinweis zu `tlv.exe`-Sperre bei laufendem `tlv serve` und der sauberen Alternative `.\.venv\Scripts\python.exe -m tlv_ai ...`.

---

## Kompletter Ablauf für morgen (Copy & Paste)

```powershell
# 0) Laufenden Server vorher stoppen (Strg + C), dann pyarrow synchronisieren
uv sync --extra dev
$py = ".\.venv\Scripts\python.exe"

# 1) ~500 MB Trainingsdaten per Parquet (schnell, 0x 429) laden
& $py -m tlv_ai data fetch fineweb_de --samples 60000
& $py -m tlv_ai data fetch wiki_de --samples 12000
& $py -m tlv_ai data fetch wiki_en --samples 6000
& $py -m tlv_ai data fetch python_code --samples 12000
& $py -m tlv_ai data fetch oasst1_chat --samples 85000
& $py -m tlv_ai data fetch agent_tools_de --samples 600

# 2) Shards parallel bauen — mit dem BESTEHENDEN 8k-Tokenizer!
& $py -m tlv_ai data build-shards --name corpus_v3 --tokenizer data/tokenizers/tlv_v2_8k.json --workers 8

# 3) Baseline-Benchmark auf v2 messen (Vorher-Wert)
& $py -m tlv_ai eval bench sft-2447f598-1fe

# 4) Pre-Training fortsetzen (1 Epoche: Steps ≈ Train-Tokens / 16.384, mit neuem Optimizer & Re-Warmup)
& $py -m tlv_ai train pretrain --preset small --name tlv-small-v3-pretrain `
    --shards corpus_v3 --tokenizer data/tokenizers/tlv_v2_8k.json `
    --resume checkpoints/tlv-small-v2-pretrain_pt-e4bce715-f3e --reset-optimizer `
    --steps 8000 --seq-len 512 --batch-size 4 --grad-accum 8 --lr 0.0003 --grad-ckpt

# 5) Ausgewogenen SFT-Mix bauen & Full SFT mit seq_len=1024 + Validierung starten
& $py -m tlv_ai data build-sft-mix --name sft_v3 --max-seq-len 1024
& $py -m tlv_ai train sft --name tlv-small-v3-sft --data data/raw/corpora/sft_v3.jsonl `
    --steps 1500 --seq-len 1024 --batch-size 2 --grad-accum 8 --lr 0.0001 --grad-ckpt

# 6) Nachher-Benchmark direkt vergleichen
& $py -m tlv_ai eval bench <neue-sft-id>
```

> [!TIP]
> Die genaue Step-Zahl in Schritt 4 nach Schritt 2 anpassen: **`--steps ≈ Train-Tokens ÷ 16.384`** (für ~1 volle Epoche ohne Auswendiglernen).

---

## Verifikationsplan

### Automatisierte Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Neue/erweiterte Tests:
- `test_corpora.py`: Parquet-Lesepfad + sequenzieller `/rows`-Fallback mit gemocktem `429` + `Retry-After` + `.partial`-Resume.
- `test_data_and_training.py`:
  - `iter_text_blocks` verarbeitet Dateien > 25 MB ohne Abbruch,
  - paralleler Shard-Bau (`workers=4`) liefert identische Token-Zahlen & 0 Duplikat-Leckage,
  - `pretrain` mit `--resume --reset-optimizer` startet mit sauberem Re-Warmup und speichert `best/`,
  - `sft` mit `val_ratio` loggt `val_loss` und speichert `best/`.
- `test_agent.py`: `AgentEngine` und `_generate_agent_tool_sft` nutzen identischen System-Prompt; `compact_tool_instructions()` < 250 Tokens mit `tlv_v2_8k`.
- `test_bench.py`: Held-out-Benchmark läuft auf Tiny-Modell durch und schreibt JSON-Bericht.
- `test_dpo_guard`: DPO blockiert < 50 Paare ohne `--force`.

### Erfolgskriterien für morgen
- **Daten:** Alle 5 Korpora vollständig (0 fehlende Seiten, ~500 MB, > 100 Mio. Train-Tokens in `corpus_v3`).
- **Pre-Training:** `best/` Val-Loss deutlich **unter 3,13** ohne Overfitting-Verlust.
- **Benchmark:** Klar höherer Gesamtscore als `sft-2447f598-1fe`; gültige `<|tool_call|>`-Aufrufe bei Datei-Fragen im Agent-Modus.
- **Manuelle Prüfung in der Web-UI (`uv run tlv serve`):** Chat-Fragen (DE/EN/Code) + Agent-Frage *„Welche Ordner gibt es in tlv_ai?“* → `list_dir`-Tool-Karte mit echtem Projektergebnis.
