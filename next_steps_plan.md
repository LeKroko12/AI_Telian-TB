# Plan: AI_LM_TLV — Nächste Ausbaustufe (v3)

> [!NOTE]
> Dieser Plan liegt auch im Projekt unter `NEXT_STEPS_PLAN.md`. Wenn dein Limit zurückgesetzt ist, reicht es, mir zu schreiben: **„Führe NEXT_STEPS_PLAN.md aus“**. Bei einem Wechsel in eine neue Unterhaltung enthält der Plan alles nötige an Kontext.

## Ausgangslage (Stand 20.11.2026, 21:00)

Der erste große Lauf (`small`, 67,2M Parameter) ist durchgelaufen:

| Checkpoint | Stage | Ergebnis |
|---|---|---|
| `pt-e4bce715-f3e` | Pre-Training, 3.500 Steps | bester Val-Loss **3,128** bei Step 2500, danach Anstieg auf **3,244** (Auswendiglernen) |
| `sft-2447f598-1fe` | Full SFT, 1.000 Steps | Train-Loss 0,18; **aktuell aktiv** |
| `dpo-4b07eeee-f8e` | DPO, 60 Steps | Loss 0,000 auf nur 5 Paaren, kaum Wirkung |

Benchmark: Trainingsfragen werden fast wörtlich korrekt beantwortet, neue Fragen („Hauptstadt von Frankreich?“) nicht. Der Agent ruft keine Werkzeuge auf.

### Gemessene Ursachen

1. **Zu wenige und unvollständige Daten.** Shards `corpus_v2_100mb` haben nur **10,7 Mio. Train-Tokens**. Das Modell hat sie etwa 5-mal gesehen. Die parallelen Downloads (3 Worker) sind bei Fehler 429 still gescheitert:

   | Datei | Soll | Ist |
   |---|---|---|
   | `fineweb2_de_2900.txt` | 8.000 Artikel | 2.900 (8,5 MB) |
   | `wikipedia_de_55.txt` | 1.800 Artikel | **55** (0,19 MB) |
   | `wikipedia_en_994.txt` | 1.000 Artikel | 994 (23,4 MB) ✅ |
   | `oasst1_de_en_sft_96.jsonl` | ~3.000 Dialoge | **96** |
   | `python_code_*_8000` | 8.000 | 8.000 ✅ |

2. **Agent-Prompt passt nicht zum Training.** Im Betrieb hängt `AgentEngine` eine Werkzeugliste an den System-Prompt (**473 Tokens** gemessen mit `tlv_v2_8k`, Chat-Prompt nur 67). Die SFT-Beispiele hatten einen kurzen, anderen Prompt und eine Sequenzlänge von **512**. Das Modell hat das Agent-Format also nie so gesehen, wie es im Betrieb ankommt.
3. **SFT ohne Validierung und mit starker Wiederholung.** 45 Agent-Beispiele wurden 12-fach wiederholt, ohne Validierungsmessung. Auswendiglernen bleibt so unbemerkt.
4. **DPO mit 5 Paaren** ist wirkungslos.
5. **Kein Test gegen Auswendiglernen.** Die bisherigen Testfragen stehen fast alle wörtlich in den Trainingsdaten.

---

## User Review Required

> [!IMPORTANT]
> **Tokenizer `tlv_v2_8k` bleibt unverändert.** Nur dann kann `pt-e4bce715-f3e` weitertrainiert werden (Resume). Ein neuer Tokenizer hieße: Pre-Training wieder von Null.

> [!IMPORTANT]
> **Zeitbedarf:** Downloads ca. 20–40 Min. (bewusst langsam, um Fehler 429 zu vermeiden), Shard-Bau ca. 5–15 Min., Pre-Training bei ~15.000 tok/s **ca. 2,5–3 Std.** für eine Epoche über ~135 Mio. Tokens, SFT ca. 30–45 Min. Gut geeignet für einen Lauf über Nacht (z. B. mit `/goal`).

> [!WARNING]
> **Erwartung:** Auch mit 500 MB Daten bleibt ein 67M-Modell klein. Realistisch sind flüssigere deutsche Sätze, weniger Unsinn, besseres Code-Format und funktionierende einfache Tool-Calls. Kein verlässliches Weltwissen auf dem Niveau großer Modelle. Die Hauptstadt-Frage ist ein guter Gradmesser.

## Open Questions

> [!IMPORTANT]
> 1. **Datenmenge:** 200 MB (Pre-Training ca. 1 Std.) oder **500 MB (empfohlen, ca. 2,5–3 Std.)**? Platz auf `C:` (~183 GB frei) reicht in beiden Fällen.
> 2. **Eigene Daten:** Soll ein eigener Ordner (Notizen, PDFs, Code) in denselben Lauf? Wenn ja: Pfad mitbringen.
> 3. **Modellgröße:** Ich empfehle bei `small` (67M) zu bleiben und weiterzutrainieren. `base` (157M) lohnt erst ab deutlich über 1 GB Text.

---

## Proposed Changes

```mermaid
flowchart LR
    A["1. Downloader reparieren"] --> B["2. 200-500 MB laden"]
    B --> C["3. Shards parallel bauen (tlv_v2_8k)"]
    D["4. Agent-Prompt angleichen + Tool-SFT-Generator"] --> F
    C --> E["5. Resume Pre-Training pt-e4bce715-f3e"]
    E --> F["6. SFT mit Val-Split, seq_len 1024"]
    F --> G["7. Held-out-Benchmark"]
    G --> H["8. DPO erst ab 50 echten Korrekturen"]
```

### 1. Robuster Korpus-Downloader

#### [MODIFY] `tlv_ai/data/corpora.py`
- `_fetch_hf_rows` wieder **sequenziell** (1 Request zur Zeit, ~0,3 s Pause), mit Backoff, der den `Retry-After`-Header beachtet (bis 8 Versuche, max. 60 s Wartezeit).
- Fehlgeschlagene Seiten werden **nicht mehr still übersprungen**: Sie werden am Ende erneut versucht und im Ergebnis als `missing_pages` gemeldet.
- Ergebnisse werden **direkt auf die Festplatte gestreamt** (eine Zeile pro Eintrag), statt 500 MB im RAM zu sammeln. Ein abgebrochener Download kann ab dem letzten Offset fortgesetzt werden (`.partial`-Datei + Offset in `*.progress.json`).
- `OPEN_CORPUS_CATALOG`: `max_samples` anheben (FineWeb DE 100.000, Wikipedia DE/EN je 20.000, OpenAssistant alle ~85.000 Zeilen). Die `default_samples` bleiben klein, damit die Web-UI nicht versehentlich riesige Downloads startet.
- OpenAssistant: Zeilen im ganzen Datensatz laden (Dialogbäume brauchen ihre Eltern-Nachrichten). Ziel sind **mehrere tausend** DE/EN-Dialoge statt 96.

```python
# Skizze: sequenzieller Abruf mit Retry-After
for attempt in range(8):
    resp = client.get(url, params=params)
    if resp.status_code in (429, 500, 502, 503, 504):
        wait = float(resp.headers.get("Retry-After", 2 ** attempt))
        time.sleep(min(wait, 60.0))
        continue
    resp.raise_for_status()
    break
```

#### [MODIFY] `tlv_ai/cli/main.py`
- `tlv data fetch` zeigt einen Fortschrittsbalken (Rich) und meldet fehlende Seiten.

### 2. Shard-Bau für große Korpora

#### [MODIFY] `tlv_ai/data/shards.py`
- Tokenisierung mit `multiprocessing.Pool` (ca. 8 Worker bei 16 Threads). Unser BPE-Encoder ist reines Python und würde bei 500 MB sonst sehr lange brauchen.
- Blöcke werden direkt in Shard-Dateien geschrieben, statt alle Token-Listen im RAM zu halten.
- Die Block-Deduplizierung (SHA-256) und der 95/5-Split bleiben wie sie sind.

#### [MODIFY] `tlv_ai/cli/main.py` → `data build-shards`
- Neue Option `--tokenizer` ist schon vorhanden. Neu kommt `--workers` dazu.

### 3. Agent-Prompt zwischen Training und Betrieb angleichen

#### [NEW] `tlv_ai/agent/prompts.py`
Eine **einzige Quelle** für System-Prompts, die Engine **und** SFT-Generator gemeinsam nutzen:

```python
def build_system_prompt(mode: str, base_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    if mode == "agent":
        return f"{base_prompt}\n\n{compact_tool_instructions()}"
    return base_prompt
```

- `compact_tool_instructions()` ist eine kürzere Werkzeugliste (Ziel **unter 250 Tokens** statt 473): Name, Argumente und ein kurzer Satz pro Werkzeug.

#### [MODIFY] `tlv_ai/agent/engine.py`
- `run_turn` nutzt `build_system_prompt(active_mode, cfg.system_prompt)` statt der eigenen Zusammensetzung.

#### [MODIFY] `tlv_ai/data/corpora.py` → `_generate_agent_tool_sft`
- Nutzt exakt `build_system_prompt("agent")`.
- Erzeugt **mehrere hundert abwechslungsreiche Beispiele aus dem echten Workspace**: Es werden echte Dateien, Ordner und `grep`-Treffer aus `tlv_ai/` gelesen. Damit stimmen die Tool-Ergebnisse in den Trainingsdaten mit der Realität überein.
- Verschiedene Formulierungen (DE/EN), mehrstufige Abläufe (`list_dir` → `read_file` → Antwort), abgelehnte Freigaben, und **Beispiele ohne Werkzeug** (z. B. Wissensfragen im Agent-Modus), damit das Modell lernt, *wann* es ein Werkzeug braucht.

### 4. SFT mit Validierung und ohne Überwiederholung

#### [MODIFY] `tlv_ai/training/sft.py`
- Neues Feld `val_ratio` (Standard 0,05). Der Val-Loss wird alle N Schritte gemessen und gespeichert, so dass er im Training Studio als Kurve erscheint.
- Optional `early_stop_patience`: Stopp, wenn der Val-Loss mehrfach hintereinander steigt. Der beste Checkpoint wird behalten.

#### Neuer SFT-Mix (Skript statt Ad-hoc-Code)
#### [NEW] `tlv_ai/data/sft_mix.py` + CLI `tlv data build-sft-mix`
- Mischung mit maximal **2-facher** Wiederholung pro Quelle, z. B. ca. 40 % DE/EN-Chat (OpenAssistant), 30 % Agent (neu generiert), 30 % Python-Code.
- **SFT-Sequenzlänge 1024** (Agent-Prompt + Gespräch passen sonst nicht hinein). Das ist beim `small`-Preset (max. 2048) möglich und passt mit Gradient-Checkpointing gut in 8 GB VRAM.

### 5. Benchmark gegen Auswendiglernen

#### [NEW] `tlv_ai/training/bench.py` + CLI `tlv eval bench <checkpoint>`
- Feste Liste von ca. 30 Fragen, die **nicht** in den Trainingsdaten stehen: Allgemeinwissen DE/EN, kleine Code-Aufgaben, Agent-Aufgaben.
- Einfache automatische Prüfungen: erwartete Stichworte (z. B. „Paris“), Code kompiliert (`compile()`), Agent erzeugt einen gültigen `<|tool_call|>` mit dem richtigen Werkzeug.
- Ausgabe als Tabelle plus Gesamtwert und Speicherung als JSON unter `exports/bench/`, um Checkpoints vergleichen zu können.

### 6. DPO-Schutz

#### [MODIFY] `tlv_ai/training/dpo.py`
- Warnung bzw. Abbruch bei **weniger als 50 Paaren** (mit Option `--force`).
- Frühstopp, wenn die Belohnungsdifferenz gesättigt ist, statt bis Loss 0,000 weiterzulaufen.

### 7. Kleinkram

- **`tlv.exe` gesperrt:** Läuft `tlv serve`, kann `uv run` die Datei nicht ersetzen. Im README dokumentieren: vorher Server stoppen oder `.\.venv\Scripts\python.exe -m tlv_ai.cli.main …` verwenden.
- **Runpy-Warnung** bei `python -m tlv_ai.cli.main`: `tlv_ai/__main__.py` hinzufügen, damit `python -m tlv_ai …` sauber funktioniert.

---

## Ablauf mit Befehlen

```powershell
# 0) Server stoppen (Strg + C im tlv-serve-Fenster)
$py = ".\.venv\Scripts\python.exe"

# 1) Daten (Beispiel 500 MB)
& $py -m tlv_ai data fetch fineweb_de --samples 60000
& $py -m tlv_ai data fetch wiki_de --samples 12000
& $py -m tlv_ai data fetch wiki_en --samples 6000
& $py -m tlv_ai data fetch oasst1_chat --samples 85000
& $py -m tlv_ai data fetch agent_tools_de --samples 600

# 2) Shards mit dem BESTEHENDEN Tokenizer
& $py -m tlv_ai data build-shards --name corpus_v3 --tokenizer data/tokenizers/tlv_v2_8k.json --workers 8

# 3) Pre-Training fortsetzen (ca. 1 Epoche: Steps ≈ Train-Tokens / 16.384)
& $py -m tlv_ai train pretrain --preset small --name tlv-small-v3-pretrain `
    --shards corpus_v3 --tokenizer data/tokenizers/tlv_v2_8k.json `
    --resume checkpoints/tlv-small-v2-pretrain_pt-e4bce715-f3e `
    --steps 8000 --seq-len 512 --batch-size 4 --grad-accum 8 --lr 0.0003 --grad-ckpt

# 4) SFT-Mix + SFT
& $py -m tlv_ai data build-sft-mix --name sft_v3
& $py -m tlv_ai train sft --name tlv-small-v3-sft --data data/raw/corpora/sft_v3.jsonl `
    --steps 1500 --seq-len 1024 --batch-size 2 --grad-accum 8 --lr 0.0001 --grad-ckpt

# 5) Vergleich
& $py -m tlv_ai eval bench sft-2447f598-1fe
& $py -m tlv_ai eval bench <neue-sft-id>
```

> [!TIP]
> Die genaue Zahl `--steps` richtet sich nach den Train-Tokens, die der Shard-Bau ausgibt: **Steps ≈ Train-Tokens ÷ 16.384** für eine Epoche.

---

## Verification Plan

### Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Neue bzw. erweiterte Tests:
- `test_corpora.py`: Downloader mit gemocktem HTTP (429 mit `Retry-After`, danach Erfolg), keine stillen Lücken, Fortsetzen ab Offset.
- `test_data_and_training.py`: paralleler Shard-Bau liefert **identische** Shards wie der serielle Bau; SFT mit `val_ratio` speichert Val-Loss.
- `test_agent.py`: Engine und SFT-Generator erzeugen **denselben** System-Prompt; kompakte Werkzeugliste unter 250 Tokens.
- `test_bench.py`: Benchmark läuft mit einem kleinen Test-Modell und schreibt JSON.

### Erfolgskriterien
- Downloads: keine fehlenden Seiten, Wikipedia DE und OpenAssistant in voller Wunschgröße.
- Pre-Training: Val-Loss **unter 3,13** (bisheriger Bestwert) und **ohne** Anstieg gegen Ende.
- Benchmark: deutlich mehr Treffer bei den Held-out-Fragen als `sft-2447f598-1fe`. Der Agent erzeugt bei Datei-Fragen einen gültigen Tool-Call (`list_dir`/`read_file`).

### Manual Verification
- `uv run tlv serve` → Chat-Modus: Hauptstadt-Frage, eigene Wissensfrage, Python-Aufgabe.
- Agent-Modus: „Welche Ordner gibt es in tlv_ai?“ → es sollte eine `list_dir`-Karte mit echtem Ergebnis erscheinen.
- Task-Manager → GPU 1 → Graph auf **„Cuda“** umstellen, um die Last während des Trainings zu sehen.
