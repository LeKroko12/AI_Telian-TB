"""Reproduzierbarer, ausgewogener SFT-Mix-Builder (DE/EN-Chat, Agent, Code & RAG-<|context|>)."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from tlv_ai.data.cleaning import text_sha256
from tlv_ai.data.extractors import load_sft_records
from tlv_ai.storage.db import Database
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.tokenizer.special_tokens import tokenize_sft_conversation

_DE_HINT_WORDS = (
    " ist ", " und ", " der ", " die ", " das ", " ich ", " du ", " wie ", " was ",
    " bitte", " ein ", " eine ", " nicht ", " mit ", " für ", " auf ", " hilf",
)


def _classify_sft_source(ds: dict[str, Any]) -> str:
    text = f"{ds.get('name', '')} {ds.get('stored_path', '')} {ds.get('source_path', '')} {' '.join(ds.get('tags', []))}".lower()
    if "agent" in text or "starter_sft" in text or "tools" in text:
        return "agent"
    if "python" in text or "code" in text:
        return "code"
    return "chat"


def _is_mix_dataset(ds: dict[str, Any], target_name: str) -> bool:
    tags = set(ds.get("tags", []))
    if "sft_mix" in tags:
        return True
    p_name = Path(str(ds.get("stored_path", ""))).stem.lower()
    if p_name == target_name.lower() or p_name.startswith("balanced_sft_") or p_name.startswith("sft_v"):
        return True
    return str(ds.get("source_path", "")).startswith("local://sft_mix")


def _detect_chat_lang(rec: dict[str, Any]) -> str:
    msgs = rec.get("messages", [])
    sys_txt = str(msgs[0].get("content", "")) if msgs and msgs[0].get("role") == "system" else ""
    low_sys = sys_txt.lower()
    if "hilfreicher" in low_sys or "lokale" in low_sys or "deutsch" in low_sys:
        return "de"
    if "helpful 100%" in low_sys or "english" in low_sys:
        return "en"
    joined = " " + " ".join(str(m.get("content", "")).lower() for m in msgs if m.get("role") != "system")[:400] + " "
    if any(w in joined for w in _DE_HINT_WORDS) or any(ch in joined for ch in "äöüß"):
        return "de"
    return "en"


def _normalize_record_prompt(rec: dict[str, Any], pool: str) -> dict[str, Any]:
    from tlv_ai.agent.prompts import build_system_prompt

    msgs = [dict(m) for m in rec.get("messages", [])]
    if not msgs:
        return rec
    has_tool = any(m.get("tool_call") or m.get("role") == "tool" for m in msgs)
    sys_msg = str(msgs[0].get("content", "")) if msgs[0].get("role") == "system" else ""
    is_agent = has_tool or (
        pool == "agent"
        and ("agent" in sys_msg.lower() or "werkzeug" in sys_msg.lower() or "tool_call" in sys_msg.lower())
    )
    target_sys = build_system_prompt("agent" if is_agent else "chat")
    if msgs[0].get("role") == "system":
        msgs[0]["content"] = target_sys
    else:
        msgs.insert(0, {"role": "system", "content": target_sys})
    out: dict[str, Any] = {"messages": msgs}
    if rec.get("rag_context"):
        out["rag_context"] = rec["rag_context"]
    return out


def _starts_with_code_fence(rec: dict[str, Any]) -> bool:
    for m in rec.get("messages", []):
        if m.get("role") == "assistant":
            txt = str(m.get("content", "")).lstrip()
            if txt.startswith("```"):
                return True
    return False


def _fit_sft_record(
    rec: dict[str, Any],
    tokenizer: TLVTokenizer,
    max_seq_len: int,
) -> dict[str, Any] | None:
    """Prüft Token-Budget <= max_seq_len und kürzt mehrstufige Gespräche ggf. auf vollständige Turns."""
    msgs = rec.get("messages", [])
    rag_ctx = rec.get("rag_context")
    full_ids, full_labels = tokenize_sft_conversation(
        tokenizer,
        msgs,
        max_length=max_seq_len + 1,
        rag_context=rag_ctx,
        drop_incomplete=False,
    )
    if len(full_ids) <= max_seq_len:
        if len(full_ids) >= 2 and any(lb != -100 for lb in full_labels[1:]):
            return rec
        return None

    trimmed: list[dict[str, Any]] = []
    best_valid: list[dict[str, Any]] | None = None
    for m in msgs:
        trimmed.append(m)
        ids, lbs = tokenize_sft_conversation(
            tokenizer,
            trimmed,
            max_length=max_seq_len + 1,
            rag_context=rag_ctx,
            drop_incomplete=False,
        )
        if len(ids) > max_seq_len:
            break
        if m.get("role") == "assistant" and any(lb != -100 for lb in lbs[1:]):
            best_valid = list(trimmed)

    if not best_valid:
        return None
    out: dict[str, Any] = {"messages": best_valid}
    if rag_ctx:
        out["rag_context"] = rag_ctx
    return out


def _sample_with_max_repeat(
    pool_records: list[dict[str, Any]],
    target_count: int,
    *,
    max_repeat: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if not pool_records or target_count <= 0:
        return []
    cap = len(pool_records) * max_repeat
    need = min(target_count, cap)
    out: list[dict[str, Any]] = []
    for _ in range(max_repeat):
        shuffled = list(pool_records)
        rng.shuffle(shuffled)
        take = min(len(shuffled), need - len(out))
        out.extend(shuffled[:take])
        if len(out) >= need:
            break
    return out


def _generate_rag_and_identity_sft() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Erzeugt DE/EN-Identitäts-/Smalltalk-/Konzept-Beispiele (ohne Code-Spam) sowie
    geerdete und negative <|context|>-RAG-Trainingsbeispiele.
    """
    from tlv_ai.agent.prompts import build_system_prompt

    sys_chat = build_system_prompt("chat")
    identity_examples: list[dict[str, Any]] = []
    rag_examples: list[dict[str, Any]] = []

    # 1. DE/EN Begrüßungen, Identität, Fähigkeiten, ehrliche Live-Grenzen & Prosa-Erklärungen
    chat_pairs_de = [
        ("Hallo", "Hallo! Ich bin AI_LM_TLV, deine lokal laufende KI. Wie kann ich dir helfen?"),
        ("Hallo!", "Hallo! Schön, dass du da bist — wobei kann ich dich heute unterstützen?"),
        ("Hi", "Hi! Wie kann ich dir heute lokal weiterhelfen?"),
        ("Guten Tag", "Guten Tag! Womit können wir starten?"),
        ("Wie geht es dir?", "Mir geht es gut, danke der Nachfrage! Ich laufe direkt auf deinem Rechner und bin bereit für deine Fragen."),
        ("Wer bist du?", "Ich bin AI_LM_TLV, ein 100 % lokal laufendes Sprachmodell auf deiner Hardware — ohne Cloud und ohne Datenweitergabe."),
        ("Wer bist du", "Ich bin AI_LM_TLV, dein lokaler KI-Assistent für deutsche und englische Gespräche, Python-Grundlagen, lokales RAG und Agent-Werkzeuge."),
        ("Was kannst du?", "Ich kann Fragen auf Deutsch und Englisch beantworten, Texte zusammenfassen, einfache Python-Funktionen erklären oder schreiben, deine lokalen Dokumente per RAG durchsuchen und im Agent-Modus Dateien im Workspace prüfen."),
        ("Was kannst du", "Im Chat-Modus helfe ich dir bei Texten, Erklärungen, Übersetzungen und einfachem Code. Im Agent-Modus (`/mode agent`) kann ich zusätzlich Werkzeuge wie `list_dir`, `read_file`, `grep_code` und `rag_search` nutzen."),
        ("Welcher Tag ist heute?", "Ich habe im reinen Chat-Modus keinen Zugriff auf das aktuelle Datum, die Uhrzeit oder das Internet — deshalb weiß ich nicht, welcher Wochentag heute ist."),
        ("Ist heute Sonntag?", "Das kann ich leider nicht sicher beantworten, weil ich vollständig offline ohne Zugriff auf die aktuelle Systemuhr oder einen Kalender antworte."),
        ("Wie spät ist es?", "Da ich ohne Live-Uhr und Internetverbindung laufe, kenne ich die aktuelle Uhrzeit nicht."),
        ("Wie wird das Wetter morgen?", "Ich habe keinen Internetzugang und keine Live-Wetterdaten, daher kann ich keine aktuelle Wettervorhersage geben."),
        ("Was ist Python?", "Python ist eine weit verbreitete, leicht lesbare Programmiersprache. Sie eignet sich besonders gut für Datenverarbeitung, Web-Backends, Automatisierung und Künstliche Intelligenz."),
        ("Erkläre kurz was Python ist.", "Python ist eine interpretierte Hochsprache mit klarer Syntax, dynamischer Typisierung und einem großen Ökosystem an Bibliotheken für Softwareentwicklung, Wissenschaft und KI."),
        ("Was ist eine API?", "Eine API (Application Programming Interface) ist eine definierte Schnittstelle, über die zwei Programme strukturiert Daten und Funktionen austauschen können."),
        ("Was ist RAG?", "RAG (Retrieval-Augmented Generation) kombiniert ein Sprachmodell mit einer lokalen Suche: Passende Textstellen aus deinen Dokumenten werden vor der Antwort in den Kontext geladen."),
        ("Wofür steht LoRA?", "LoRA (Low-Rank Adaptation) friert die großen Modellgewichte ein und trainiert nur kleine Zusatzmatrizen A und B, um ein Modell speichersparend anzupassen."),
        ("Was ist ein Transformer?", "Ein Transformer ist eine neuronale Netzarchitektur auf Basis von Self-Attention, die Beziehungen zwischen allen Tokens im Kontext parallel verarbeiten kann."),
        ("Läufst du in der Cloud?", "Nein, ich laufe vollständig lokal auf deinem eigenen Computer — alle Modelle, Daten und das RAG-Gedächtnis bleiben offline bei dir."),
    ]
    chat_pairs_en = [
        ("Hello", "Hello! I am AI_LM_TLV, your 100% local AI assistant. How can I help you today?"),
        ("Hi!", "Hi! How can I help you today?"),
        ("How are you?", "I am doing well, thank you! I am running locally on your hardware and ready to help."),
        ("How are you", "I am running smoothly on your local machine — what would you like to work on?"),
        ("Who are you?", "I am AI_LM_TLV, a locally trained and locally running AI assistant designed for chat, coding help, local RAG retrieval, and workspace tools."),
        ("What can you do?", "I can answer questions in English and German, summarize text, assist with basic Python coding, search your local RAG knowledge base, and inspect workspace files in agent mode."),
        ("Is today sunday?", "I do not have access to the current date, clock, or internet in offline chat mode, so I cannot tell what day of the week today is."),
        ("What day is it today?", "I cannot check today's date because I run completely offline without access to a live system clock."),
        ("What is Python?", "Python is a popular, readable general-purpose programming language widely used for web development, scripting, data analysis, and machine learning."),
        ("Explain what an API is.", "An API (Application Programming Interface) is a set of rules and endpoints that allows two software components to communicate and exchange data reliably."),
        ("What is machine learning?", "Machine learning is a field of artificial intelligence where algorithms learn patterns from data instead of following only hard-coded rules."),
        ("What is RAG?", "RAG (Retrieval-Augmented Generation) retrieves relevant passages from your local documents first and places them into the prompt context so answers stay grounded."),
        ("Do you send my data to the cloud?", "No. Everything runs 100% locally on your own hardware without external cloud APIs."),
    ]
    for q, a in chat_pairs_de + chat_pairs_en:
        identity_examples.append(
            {
                "messages": [
                    {"role": "system", "content": sys_chat},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
        )

    # 2. Geerdete RAG-Beispiele mit <|context|> (DE & EN)
    rag_facts = [
        (
            "[Quelle 1: hardware_notes.md]\nDie lokale RTX 4070 Laptop GPU hat 8 GB VRAM. Mit bfloat16, Gradient Checkpointing und Chunked Cross-Entropy bleibt der Speicherverbrauch beim Training deutlich unter 2 GB.",
            [
                ("Wie viel VRAM hat die RTX 4070 laut den Notizen?", "Laut `hardware_notes.md` verfügt die RTX 4070 Laptop GPU über 8 GB VRAM."),
                ("Welche Techniken halten den VRAM-Verbrauch beim Training niedrig?", "Laut deinen Notizen halten `bfloat16`, Gradient Checkpointing und Chunked Cross-Entropy den VRAM-Bedarf deutlich unter 2 GB."),
            ],
        ),
        (
            "[Quelle 1: architektur.md]\nDer Transformer von AI_LM_TLV verwendet RMSNorm, Rotary Positional Embeddings (RoPE), Grouped-Query Attention (GQA) mit QK-Norm sowie SwiGLU im Feed-Forward-Netzwerk.",
            [
                ("Welche Normalisierung nutzt die Modellarchitektur?", "Laut `architektur.md` nutzt die Modellarchitektur `RMSNorm` sowie optionale `QK-Norm` in der Attention."),
                ("Wofür wird GQA in der Architektur eingesetzt?", "Das Modell kombiniert Grouped-Query Attention (GQA) mit RoPE, RMSNorm und SwiGLU im Feed-Forward-Netzwerk."),
            ],
        ),
        (
            "[Quelle 1: rag_spec.md]\nDas lokale Hybrid-RAG kombiniert SQLite FTS5 (BM25-Volltextsuche) mit Feature-gehashten N-Gramm-Vektoren über Reciprocal Rank Fusion (RRF) mit k=60.",
            [
                ("Wie kombiniert das lokale RAG die Suchergebnisse?", "Laut `rag_spec.md` kombiniert das Hybrid-RAG SQLite FTS5 (BM25) und N-Gramm-Vektorähnlichkeit über Reciprocal Rank Fusion (RRF)."),
                ("Which database engine powers the BM25 search?", "According to `rag_spec.md`, the BM25 full-text search is powered by SQLite FTS5 and fused with vector similarity via RRF."),
            ],
        ),
        (
            "[Quelle 1: server_guide.md]\nDer lokale FastAPI-Server läuft standardmäßig auf 127.0.0.1:8000. Unter Windows sperrt ein laufender `tlv serve`-Prozess `tlv.exe`, weshalb CLI-Befehle dann über `python -m tlv_ai` gestartet werden sollten.",
            [
                ("Auf welchem Port läuft der lokale Server standardmäßig?", "Laut `server_guide.md` läuft der FastAPI-Server standardmäßig auf `127.0.0.1:8000`."),
                ("Was tun, wenn tlv.exe unter Windows gesperrt ist?", "Wenn `tlv serve` die Datei `tlv.exe` sperrt, startest du CLI-Befehle stattdessen über `python -m tlv_ai`."),
            ],
        ),
        (
            "[Quelle 1: safetensors_info.txt]\nModellgewichte werden im Safetensors-Format gespeichert. Im Gegensatz zu Pickle führt Safetensors keinen beliebigen Code beim Laden aus und erlaubt schnelles Memory-Mapping.",
            [
                ("Warum wird Safetensors statt Pickle verwendet?", "Safetensors kann beim Laden keinen beliebigen Code ausführen und unterstützt schnelles Memory-Mapping."),
                ("Why is Safetensors preferred over Pickle?", "Safetensors prevents arbitrary code execution during loading and supports fast memory-mapping."),
            ],
        ),
        (
            "[Quelle 1: project_notes.md]\nDas Projekt AI_LM_TLV unterstützt vier Modell-Presets: nano (~25M), small (~67M mit 8k-Tokenizer), base (~157M) und medium (~282M).",
            [
                ("Welche Modell-Presets gibt es?", "Es gibt vier Presets: `nano` (~25M), `small` (~67M), `base` (~157M) und `medium` (~282M)."),
                ("What model presets are supported?", "AI_LM_TLV supports four presets: `nano` (~25M), `small` (~67M), `base` (~157M), and `medium` (~282M)."),
            ],
        ),
        (
            "[Quelle 1: shard_pipeline.txt]\nBeim Shard-Bau werden Textblöcke mit SHA-256 dedupliziert, deterministisch 95/5 in Train und Validation geteilt und als uint16 Binary Shards gespeichert.",
            [
                ("Wie werden Duplikate beim Shard-Bau verhindert?", "Jeder Textblock wird per SHA-256 gehasht und vor dem deterministischen 95/5-Split dedupliziert."),
                ("What data type is used for the binary shards?", "With vocab sizes up to 65,535, the pretraining shards are stored as `uint16` binary files."),
            ],
        ),
        (
            "[Quelle 1: agent_security.md]\nIm Agent-Modus stehen Lese-Tools und Memory auf 'allow', während Schreibzugriffe (`write_file`, `edit_file`) und Shell-Befehle (`run_command`) standardmäßig auf 'ask' stehen.",
            [
                ("Welche Rechte gelten standardmäßig für Schreib- und Shell-Tools?", "Schreibtools (`write_file`, `edit_file`) und `run_command` stehen standardmäßig auf `ask` und erfordern eine Nutzerfreigabe."),
                ("Which tool categories are allowed by default?", "Read and memory tools default to `allow`, while write and shell operations default to `ask`."),
            ],
        ),
        (
            "[Quelle 1: release_log.txt]\nIn Ausbaustufe v3 wurde der Korpus auf rund 500 MB über Parquet-Direktdownload mit pyarrow erweitert. Der Tokenizer tlv_v2_8k.json behält genau 8.192 Tokens.",
            [
                ("Wie groß ist der v2-Tokenizer?", "Der Tokenizer `tlv_v2_8k.json` umfasst genau 8.192 Tokens."),
                ("How are the open corpora downloaded in v3?", "In v3, datasets are downloaded via direct Parquet streaming with `pyarrow`, with a sequential `/rows` fallback."),
            ],
        ),
        (
            "[Quelle 1: team_memo.txt]\nInternes Projektkürzel: Projekt Alpha nutzt den Port 9042 für den lokalen Test-Cluster und speichert Backups montags um 03:00 Uhr.",
            [
                ("Welchen Port nutzt Projekt Alpha laut Memo?", "Laut `team_memo.txt` nutzt Projekt Alpha den Port `9042` für den lokalen Test-Cluster."),
                ("Wann werden laut team_memo.txt Backups erstellt?", "Backups werden laut Memo montags um 03:00 Uhr gespeichert."),
            ],
        ),
    ]
    for ctx_txt, qa_list in rag_facts:
        for rep in range(3):
            for q, a in qa_list:
                if rep == 0:
                    q_var = q
                elif rep == 1:
                    q_var = f"Bitte beantworte anhand des Kontexts: {q}" if not q.startswith(("Which", "Why", "What", "How")) else f"Based on the context: {q}"
                else:
                    q_var = f"Kurze Frage dazu: {q}" if not q.startswith(("Which", "Why", "What", "How")) else f"Quick question from the docs: {q}"
                rag_examples.append(
                    {
                        "rag_context": ctx_txt,
                        "messages": [
                            {"role": "system", "content": sys_chat},
                            {"role": "user", "content": q_var},
                            {"role": "assistant", "content": a},
                        ],
                    }
                )

    # 3. Negative RAG-Beispiele: Irrelevanter Code im <|context|> muss ignoriert werden!
    noisy_code_contexts = [
        "[Quelle 1: corpora.py (Zeilen 1-20)]\ndef _parse_retry_after(resp, attempt):\n    return min(float(2**attempt), 60.0)",
        "[Quelle 1: bootstrap.py (Zeilen 210-235)]\n{\"role\": \"user\", \"content\": \"Explain KV-Cache in a Transformer.\"}",
        "[Quelle 1: sft.py (Zeilen 140-170)]\nfor pg in optimizer.param_groups:\n    pg['lr'] = lr_now",
        "[Quelle 1: layers.py (Zeilen 18-32)]\nclass RMSNorm(nn.Module):\n    def forward(self, x):\n        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)",
    ]
    distractor_qas = [
        ("Hallo!", "Hallo! Wie kann ich dir heute lokal weiterhelfen?"),
        ("Wer bist du?", "Ich bin AI_LM_TLV, deine lokal laufende KI für Deutsch, Englisch, Code und Workspace-Aufgaben."),
        ("How are you?", "I am doing well, thank you! How can I help you today?"),
        ("What is Python?", "Python is a readable, high-level programming language widely used for automation, backend APIs, and AI."),
        ("Was kannst du?", "Ich beantworte Fragen auf Deutsch und Englisch, erkläre Konzepte, helfe bei Python und kann im Agent-Modus lokale Dateien prüfen."),
        ("Is today sunday?", "I run completely offline without access to a live calendar or clock, so I do not know today's weekday."),
    ]
    for rep in range(3):
        for idx, (q, a) in enumerate(distractor_qas):
            ctx = noisy_code_contexts[(idx + rep) % len(noisy_code_contexts)]
            rag_examples.append(
                {
                    "rag_context": ctx,
                    "messages": [
                        {"role": "system", "content": sys_chat},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ],
                }
            )

    return identity_examples, rag_examples


def build_sft_mix(
    *,
    db: Database,
    raw_dir: Path,
    tokenizer: TLVTokenizer,
    name: str = "sft_v3_1",
    max_seq_len: int = 1024,
    max_repeat: int = 2,
    seed: int = 42,
    max_chat_en: int = 1900,
    max_code: int = 900,
    include_rag_examples: bool = True,
) -> dict[str, Any]:
    """
    Baut einen ausgewogenen, sprachbalancierten SFT-Mix mit einheitlichem Chat-/Agent-Prompt,
    allen verfügbaren deutschen Chat-Dialogen, reduziertem Code-Anteil und <|context|>-RAG-Beispielen.
    """
    rng = random.Random(seed)
    chat_de_pool: list[dict[str, Any]] = []
    chat_en_plain_pool: list[dict[str, Any]] = []
    chat_en_code_pool: list[dict[str, Any]] = []
    agent_pool: list[dict[str, Any]] = []
    code_pool: list[dict[str, Any]] = []
    rag_pool: list[dict[str, Any]] = []

    seen_hashes: set[str] = set()
    dropped_overlong = 0
    dropped_dup = 0
    sources_used: list[str] = []

    for ds in db.list_datasets(kind="sft"):
        if _is_mix_dataset(ds, name):
            continue
        p = Path(ds["stored_path"])
        if not p.exists():
            continue
        pool = _classify_sft_source(ds)
        sources_used.append(str(p))
        for raw_rec in load_sft_records(p):
            raw_lang = _detect_chat_lang(raw_rec) if pool == "chat" else "en"
            norm_rec = _normalize_record_prompt(raw_rec, pool)
            fitted = _fit_sft_record(norm_rec, tokenizer, max_seq_len)
            if fitted is None:
                dropped_overlong += 1
                continue
            sig_obj = {"messages": fitted["messages"], "rag_context": fitted.get("rag_context", "")}
            sig = hashlib.sha256(json.dumps(sig_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            if sig in seen_hashes:
                dropped_dup += 1
                continue
            seen_hashes.add(sig)

            if pool == "agent":
                agent_pool.append(fitted)
            elif pool == "code":
                code_pool.append(fitted)
            else:
                if raw_lang == "de":
                    chat_de_pool.append(fitted)
                elif _starts_with_code_fence(fitted):
                    chat_en_code_pool.append(fitted)
                else:
                    chat_en_plain_pool.append(fitted)

    identity_added_de: list[dict[str, Any]] = []
    identity_added_en: list[dict[str, Any]] = []
    if include_rag_examples:
        id_recs, rag_recs = _generate_rag_and_identity_sft()
        for raw_rec in id_recs:
            raw_lang = _detect_chat_lang(raw_rec)
            norm_rec = _normalize_record_prompt(raw_rec, "chat")
            fitted = _fit_sft_record(norm_rec, tokenizer, max_seq_len)
            if fitted is None:
                continue
            sig_obj = {"messages": fitted["messages"], "rag_context": ""}
            sig = hashlib.sha256(json.dumps(sig_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            if sig not in seen_hashes:
                seen_hashes.add(sig)
                if raw_lang == "de":
                    identity_added_de.append(fitted)
                else:
                    identity_added_en.append(fitted)

        for raw_rec in rag_recs:
            norm_rec = _normalize_record_prompt(raw_rec, "chat")
            fitted = _fit_sft_record(norm_rec, tokenizer, max_seq_len)
            if fitted is None:
                continue
            sig_obj = {"messages": fitted["messages"], "rag_context": fitted.get("rag_context", "")}
            sig = hashlib.sha256(json.dumps(sig_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            if sig not in seen_hashes:
                seen_hashes.add(sig)
                rag_pool.append(fitted)

    # 1. Alle deutschen Dialoge behalten (max_repeat falls kleiner Testdatensatz) + Identitätsbeispiele
    rng.shuffle(chat_de_pool)
    sampled_de = list(chat_de_pool)
    if len(sampled_de) < 50 and max_repeat > 1:
        sampled_de = _sample_with_max_repeat(chat_de_pool, len(chat_de_pool) * max_repeat, max_repeat=max_repeat, rng=rng)
    sampled_de.extend(_sample_with_max_repeat(identity_added_de, len(identity_added_de) * min(2, max_repeat), max_repeat=min(2, max_repeat), rng=rng))

    # 2. Englische Chat-Dialoge: reine Konversationen stark bevorzugen (kein Code-Spam)
    rng.shuffle(chat_en_plain_pool)
    rng.shuffle(chat_en_code_pool)
    chat_en_combined = chat_en_plain_pool + chat_en_code_pool
    sampled_en = chat_en_combined[:max_chat_en]
    sampled_en.extend(_sample_with_max_repeat(identity_added_en, len(identity_added_en) * min(2, max_repeat), max_repeat=min(2, max_repeat), rng=rng))

    # 3. Python-Code gezielt begrenzen (~15-18 %), um versehentliche Code-Antworten zu vermeiden
    rng.shuffle(code_pool)
    sampled_code = code_pool[:max_code]

    # 4. Agent-Beispiele mit max_repeat (z. B. 2x)
    sampled_agent = _sample_with_max_repeat(agent_pool, len(agent_pool) * max_repeat, max_repeat=max_repeat, rng=rng)

    # 5. RAG-<|context|>-Beispiele (bis zu max_repeat * unique, max. 260)
    sampled_rag = _sample_with_max_repeat(rag_pool, min(260, len(rag_pool) * max(2, max_repeat)), max_repeat=max(2, max_repeat), rng=rng)

    mixed = sampled_de + sampled_en + sampled_code + sampled_agent + sampled_rag
    if not mixed:
        raise ValueError("Keine gültigen SFT-Beispiele innerhalb von max_seq_len gefunden.")
    rng.shuffle(mixed)

    out_dir = raw_dir / "corpora"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for rec in mixed:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    resolved_out = str(out_path.resolve())
    for ds in db.list_datasets(kind="sft"):
        if str(Path(ds["stored_path"]).resolve()) == resolved_out or ds["stored_path"] == str(out_path):
            db.delete_dataset(ds["id"])

    byte_size = out_path.stat().st_size
    registered = db.add_dataset(
        name=f"SFT Mix {name} ({len(mixed)} Beispiele)",
        kind="sft",
        source_path=f"local://sft_mix/{name}",
        stored_path=str(out_path),
        file_count=1,
        byte_size=byte_size,
        char_count=byte_size,
        sha256=text_sha256(out_path.read_text(encoding="utf-8")[:10000]),
        tags=["sft_mix", name, "chat", "agent", "code", "rag"],
    )

    code_fence_count = sum(1 for rec in mixed if _starts_with_code_fence(rec))
    unique_chat_de = len(chat_de_pool) + len(identity_added_de)
    unique_chat_en = len(chat_en_combined) + len(identity_added_en)

    return {
        "name": name,
        "path": str(out_path),
        "bytes": byte_size,
        "total_samples": len(mixed),
        "unique_per_pool": {
            "chat": unique_chat_de + unique_chat_en,
            "chat_de": unique_chat_de,
            "chat_en": unique_chat_en,
            "agent": len(agent_pool),
            "code": len(code_pool),
            "rag": len(rag_pool),
        },
        "sampled_per_pool": {
            "chat": len(sampled_de) + len(sampled_en),
            "chat_de": len(sampled_de),
            "chat_en": len(sampled_en),
            "agent": len(sampled_agent),
            "code": len(sampled_code),
            "rag": len(sampled_rag),
        },
        "code_fence_ratio": round(code_fence_count / max(1, len(mixed)), 4),
        "dropped_overlong": dropped_overlong,
        "dropped_duplicate": dropped_dup,
        "max_seq_len": max_seq_len,
        "max_repeat": max_repeat,
        "sources_used": sources_used,
        "dataset": registered,
    }
