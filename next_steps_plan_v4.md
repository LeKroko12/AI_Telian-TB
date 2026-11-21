# Plan: AI_LM_TLV — Ausbaustufe v4 (Chinchilla-Skalierung: ~3,5–4,5 GB / ~1,0–1,4 Mrd. Tokens)

> [!NOTE]
> Dieser Plan ist **vollständig eigenständig**. Zu einem späteren Zeitpunkt reicht in einer neuen Unterhaltung der Satz: **„Führe `next_steps_plan_v4.md` komplett aus“** (ideal als Overnight-Lauf über `/goal`).

---

## Ausgangslage nach v3 / v3.1

Das `small`-Modell (**67,2M Parameter**, 8k-Tokenizer `data/tokenizers/tlv_v2_8k.json`) wurde in v3/v3.1 auf ~500 MB (~156,7 Mio. Train-Tokens) vortrainiert (`pt-3375dd2b-68b`, gleichmäßiger Val-Loss **2,788** / PPL **16,25**) und per SFT auf sauberes Chat-/RAG-/Agent-Verhalten abgestimmt.

**Warum v4 den nächsten echten Qualitätssprung bringt:**
- Für **67,2M Parameter** liegt das **Chinchilla-Optimum bei ~1,34 Mrd. Pre-Training-Tokens** (~3,5–4,5 GB bereinigtem Text) — rund **8–9× mehr** als die 156,7 Mio. Tokens aus v3.
- In v3 stammten nur ~72 MB (~13 %) aus englischen Texten. Mit einem ausgewogenen Multi-GB-Korpus (~50 % Deutsch, ~40 % Englisch, ~10 % Code) steigen Satzbau, Leseverständnis, Python-Korrektheit und einfaches Weltwissen deutlich an.

> [!IMPORTANT]
> **Tokenizer `data/tokenizers/tlv_v2_8k.json` (8.192 Tokens) weiterhin NICHT neu trainieren!**
> Nur so kann v4 nahtlos ab `pt-3375dd2b-68b` weiterlernen, ohne die bereits gelernten Repräsentationen zu verlieren.

> [!IMPORTANT]
> **Zeit- & Speicherbedarf (RTX 4070 Laptop GPU, 8 GB VRAM):**
> - Parquet-Downloads (~3,5–4,5 GB Rohdaten): **ca. 15–30 Min.**
> - Paralleler Shard-Bau (`--workers 8`): **ca. 35–70 Min.** (~3 GB Binary Shards auf Disk; sicherstellen, dass > 25 GB auf `C:` frei sind)
> - Pre-Training (`small`, ~60.000–75.000 Steps × 16.384 Tokens ≈ 1,0–1,2 Mrd. Tokens bei ~15.000 tok/s): **ca. 16–22 Std.** (über Nacht + Tag, oder in 2–3 Abschnitten über 500-Step-Checkpoints fortsetzbar)
> - Full SFT (`seq_len=1024`, ~1.200 Steps): **ca. 15–25 Min.**

---

## Architektur & Ablauf (v4)

```mermaid
flowchart LR
    A["1. v4-Code-Vorbereitung\n(eval Stride, .gitignore, fineweb_edu_en, Datum)"] --> B["2. Multi-GB Parquet-Download\n(~3.5–4.5 GB DE/EN/Code)"]
    B --> C["3. Streaming-Shards corpus_v4\n(~1.0–1.3 Mrd. Tokens, tlv_v2_8k)"]
    C --> D["4. Resume Pre-Training\nab pt-3375dd2b-68b (~1 Epoche)"]
    D --> E["5. Full SFT auf sft_v3_1 / v4\n(seq_len=1024, Val-Split, best/)"]
    E --> F["6. Held-out-Benchmark\n(eval bench vs v2/v3/v3.1)"]
```

---

## Code-Vorbereitungen vor dem v4-Lauf

### 1. Gleichmäßiges Validierungs-Sampling in `evaluate_perplexity()`
#### [MODIFY] `tlv_ai/training/eval.py`
- **Problem bisher:** `evaluate_perplexity()` liest über `DataLoader(..., shuffle=False)` bis `max_batches` immer nur die allerersten Blöcke von `val_0000.bin`. Liegt am Anfang von `val_0000.bin` ein einzelner Teilkorpus (z. B. `python_code`), bildet `best/` nicht den echten Gesamt-Val-Loss über alle Sprachen ab.
- **Lösung:** `max_batches` Indizes gleichmäßig über `range(len(dataset))` striden (z. B. `Subset(dataset, stride_indices)` mit bis zu `32` Batches), sodass `best/` in `pretrain.py` immer die echte Gesamt-Perplexity über alle Val-Shards misst.

### 2. `.gitignore` sauber korrigieren
#### [MODIFY] `.gitignore`
- `data/` durch `/data/` ersetzen, damit nur der Datenordner im Projekt-Root ignoriert wird und `tlv_ai/data/` normal von Git getrackt bleibt.

### 3. Neuer englischer Qualitätskorpus `fineweb_edu_en` & höhere Katalog-Limits
#### [MODIFY] `tlv_ai/data/corpora.py`
- In `OPEN_CORPUS_CATALOG` hinzufügen:
  - `fineweb_edu_en`: Dataset `HuggingFaceFW/fineweb-edu`, Config `sample-10BT`, Split `train`, `default_samples = 2000`, `max_samples = 500_000`, Tags `["en", "pretrain", "fineweb-edu"]`.
- Katalog-`max_samples` für v4 anheben:
  - `fineweb_de`: `max_samples = 500_000`
  - `wiki_de`: `max_samples = 80_000`
  - `wiki_en`: `max_samples = 80_000`
  - `python_code`: `max_samples = 18_000` (oder zusätzlicher permissiver Python-Code-Korpus falls gewünscht)

### 4. Optional: Zeit-/Datums-Werkzeug für Live-Fragen im Agent-Modus
#### [MODIFY] `tlv_ai/agent/tools.py`, `tlv_ai/agent/prompts.py`, `tlv_ai/data/corpora.py`
- Optionales Read-Tool `get_current_time()` (liefert aktuelles lokales Datum, Wochentag & Uhrzeit), damit Fragen wie *„Welcher Tag ist heute?“* im Agent-Modus exakt und aktuell beantwortet werden können (auch Trainingsbeispiele dafür in `_generate_agent_tool_sft` ergänzen; `compact_tool_instructions()` bleibt < 250 Tokens).

---

## Kompletter Ablauf für den v4-Overnight-Lauf (Copy & Paste)

```powershell
# 0) Laufenden Server vorher stoppen (Strg + C) und Umgebung prüfen
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -p no:faulthandler -v

# 1) ~3,5–4,5 GB Trainingsdaten per Parquet (DE + EN + Code) laden
& $py -m tlv_ai data fetch fineweb_de --samples 450000
& $py -m tlv_ai data fetch wiki_de --samples 80000
& $py -m tlv_ai data fetch fineweb_edu_en --samples 350000
& $py -m tlv_ai data fetch wiki_en --samples 60000
& $py -m tlv_ai data fetch python_code --samples 18000
& $py -m tlv_ai data fetch oasst1_chat --samples 85000
& $py -m tlv_ai data fetch agent_tools_de --samples 800

# 2) Shards parallel bauen (unveränderter 8k-Tokenizer tlv_v2_8k.json!)
& $py -m tlv_ai data build-shards --name corpus_v4 --tokenizer data/tokenizers/tlv_v2_8k.json --workers 8

# 3) Step-Zahl für ~1 Epoche ablesen: steps = Train-Tokens / 16.384 (erwartet ~60.000 - 75.000 Steps)
# Pre-Training ab pt-3375dd2b-68b mit neuem Optimizer & Re-Warmup fortsetzen:
& $py -m tlv_ai train pretrain --preset small --name tlv-small-v4-pretrain `
    --shards corpus_v4 --tokenizer data/tokenizers/tlv_v2_8k.json `
    --resume checkpoints/tlv-small-v3-pretrain_pt-3375dd2b-68b --reset-optimizer `
    --steps <Train-Tokens / 16384> --seq-len 512 --batch-size 4 --grad-accum 8 --lr 0.0002 --grad-ckpt

# Hinweis bei Unterbrechung: Jeder 500-Step-Checkpoint enthält training_state.pt;
# zum Weiterführen einfach mit --resume checkpoints/tlv-small-v4-pretrain_<id> (OHNE --reset-optimizer) fortsetzen.

# 4) SFT-Mix bauen & Full SFT auf dem neuen best/-Pretrain-Checkpoint ausführen
& $py -m tlv_ai data build-sft-mix --name sft_v4 --max-seq-len 1024 --tokenizer data/tokenizers/tlv_v2_8k.json
& $py -m tlv_ai train sft --base <neue-v4-pretrain-id> --name tlv-small-v4-sft --data data/raw/corpora/sft_v4.jsonl `
    --steps 1200 --seq-len 1024 --batch-size 2 --grad-accum 8 --lr 0.0001 --eval-interval 100 --early-stop-patience 3 --grad-ckpt

# 5) Held-out-Benchmark gegen v2, v3 und v3.1 vergleichen
& $py -m tlv_ai eval bench <neue-v4-sft-id>
```

---

## Verifikations- & Erfolgskriterien für v4
- **Tests:** `.\.venv\Scripts\python.exe -m pytest -p no:faulthandler -v` komplett grün (inkl. Tests für gestridetes `evaluate_perplexity` und `fineweb_edu_en`).
- **Korpus `corpus_v4`:** > **900 Mio. Train-Tokens** (~3,5–4,5 GB), `0` fehlende Seiten, ausgewogen DE (~50 %) + EN (~40 %) + Code (~10 %).
- **Pre-Training:** Gleichmäßiger Val-Loss deutlich **unter 2,40** (gegenüber `2,79` in v3 und `3,88` in v2).
- **Benchmark (`eval bench`):** Klarer Anstieg bei `knowledge` und `code` sowie stabil > 60–70 % bei `agent` gegenüber v3/v3.1.
- **Realistische Grenze:** Auch nach Chinchilla-Optimal bleibt `small` ein kompaktes 67M-Modell — deutlich flüssiger im Gespräch und bei Basis-Fakten/Python, aber weiterhin kein Ersatz für vortrainierte 1B–7B-Modelle bei breitem Faktenwissen.
