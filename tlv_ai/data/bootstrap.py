"""Starter-Korpus-Generator (Deutsch, Englisch, Code, Chat, Tool-Calling & DPO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tlv_ai.data.cleaning import text_sha256
from tlv_ai.storage.db import Database

PRETRAIN_DOCUMENTS: list[str] = [
    # Deutsch: KI & Transformer-Grundlagen
    """Künstliche Intelligenz und lokale Sprachmodelle:
Ein Transformer-Sprachmodell sagt das nächste Token auf Basis des bisherigen Kontexts voraus.
Durch Byte-Pair-Encoding (BPE) wird Text in häufige Teilwörter zerlegt. Dadurch können sowohl deutsche Komposita wie Datenverarbeitungsanlage als auch Quellcode effizient kodiert werden.
Moderne Architekturen verwenden RMSNorm zur Stabilisierung der Aktivierungen, Rotary Positional Embeddings (RoPE) für relative Positionen, Grouped-Query Attention (GQA) zur Reduktion des KV-Caches und SwiGLU im Feed-Forward-Netzwerk.""",
    """Vorteile einer 100 % lokalen KI:
Wenn ein Modell lokal auf eigener Hardware wie einer NVIDIA RTX 4070 läuft, verlassen keine privaten Daten den Rechner.
Der Besitzer hat vollständige Kontrolle über den Tokenizer, die Trainingsdaten, die Gewichte im Safetensors-Format, die System-Prompts sowie die Werkzeug-Berechtigungen im Agent-Modus.
Durch Pre-Training auf eigenen Textkorpora, Supervised Fine-Tuning (SFT) mit Chat- und Tool-Beispielen sowie Direct Preference Optimization (DPO) lässt sich das Verhalten gezielt formen.""",
    """Softwareentwicklung und saubere Architektur:
Guter Code ist modular, lesbar und testbar. In Python trennt man Konfiguration, Datenhaltung, Geschäftslogik und Benutzeroberfläche klar voneinander.
Unit-Tests prüfen einzelne Funktionen wie den Tokenizer oder die Attention-Schicht, während Integrationstests ganze Abläufe von der Datenaufnahme bis zur Inferenz absichern.
Beim Debugging hilft systematisches Vorgehen: Fehler reproduzieren, Annahmen isolieren, Ursache beheben und anschließend erneut verifizieren.""",
    """Speicheroptimierung beim Training auf 8 GB VRAM:
Auf einer GPU mit 8 GB Videospeicher ist effizientes Speichermanagement entscheidend.
Mit bfloat16 Mixed-Precision halbieren sich Aktivierungs- und Gewichtsspeicher bei hoher numerischer Stabilität.
Gradient Checkpointing verwirft Zwischenaktivierungen im Forward-Pass und berechnet sie im Backward-Pass neu.
Gradient Accumulation simuliert große Batch-Größen über mehrere kleine Micro-Batches.
Zusätzlich reduziert Chunked Cross-Entropy den Spitzenbedarf bei großen Vokabularen erheblich.""",
    """Lokales Langzeitgedächtnis und Retrieval-Augmented Generation (RAG):
Ein Sprachmodell muss nicht jedes einzelne Projektdokument auswendig in seinen Gewichten speichern.
Mit Hybrid-RAG werden Dokumente, PDFs und Codebases in überlappende Chunks zerlegt und in einer lokalen SQLite-Datenbank gespeichert.
Bei einer Anfrage kombiniert der Retriever exakte BM25-Volltextsuche (SQLite FTS5) mit Vektorähnlichkeit über Reciprocal Rank Fusion (RRF).
Die relevantesten Textstellen werden in den <|context|>-Block eingefügt, sodass die KI präzise und faktenbasiert antworten kann.""",
    """Autonome KI-Agenten mit Werkzeugzugriff:
Im Gegensatz zu einem reinen Chatbot kann ein KI-Agent Werkzeuge aufrufen, Ergebnisse beobachten und mehrstufige Aufgaben lösen.
Der Ablauf folgt dem ReAct-Muster: Zuerst überlegt das Modell im <|think|>-Block, ruft dann ein Werkzeug über <|tool_call|> auf, erhält die Ausgabe in <|tool_result|> und formuliert schließlich die finale Antwort.
Wichtige Werkzeuge für Entwickler sind read_file, edit_file, write_file, list_dir, grep_code, run_command und rag_search.
Zur Sicherheit prüft eine Berechtigungs-Engine vor jedem Schreib- oder Terminal-Befehl die Zustimmung des Benutzers.""",
    # Englisch: AI & Engineering
    """Building a Local Transformer Language Model From Scratch:
A decoder-only Transformer predicts the next token autoregressively using causal self-attention.
Byte-level BPE guarantees zero unknown tokens across German, English, Unicode symbols, and programming languages.
During inference, a key-value cache stores past projections so each generated token requires only a single forward pass over the newest token rather than recomputing the entire prompt.
Sampling strategies such as temperature scaling, top-k, top-p nucleus sampling, min-p filtering, and repetition penalty provide fine-grained control over creativity and determinism.""",
    """Memory-Mapped Binary Shards and Scalable Pre-Training:
Training on large corpora requires efficient disk streaming. By pre-tokenizing cleaned documents into uint16 binary shards on disk and reading them via numpy.memmap, the training loop uses almost zero system RAM regardless of dataset size.
A cosine learning rate schedule with linear warmup stabilizes early gradient updates and smoothly anneals the learning rate toward the end of training.
Decoupled weight decay in AdamW should be applied to two-dimensional projection matrices while excluding normalization weights and biases.""",
    """Low-Rank Adaptation (LoRA) and Direct Preference Optimization (DPO):
Instead of updating every weight in a neural network during fine-tuning, LoRA freezes the base weights and injects small trainable rank-decomposition matrices A and B into linear projections.
Because B is initialized to zero, the adapted model initially produces identical outputs to the base checkpoint. After training, the delta B @ A can be merged losslessly back into the original linear weights.
DPO aligns a model directly from chosen versus rejected answer pairs without requiring a separate reward model.""",
    # Python & TypeScript Code Samples
    """# Datei: algorithms.py
from __future__ import annotations

def binary_search(items: list[int], target: int) -> int:
    \"\"\"Gibt den Index von target in einer sortierten Liste zurück oder -1.\"\"\"
    left, right = 0, len(items) - 1
    while left <= right:
        mid = (left + right) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1


def fibonacci(n: int) -> list[int]:
    \"\"\"Berechnet die ersten n Fibonacci-Zahlen iterativ in O(n).\"\"\"
    if n <= 0:
        return []
    seq = [0, 1]
    while len(seq) < n:
        seq.append(seq[-1] + seq[-2])
    return seq[:n]
""",
    """# Datei: file_stats.py
from pathlib import Path

def count_lines(directory: Path, suffix: str = ".py") -> dict[str, int]:
    \"\"\"Zählt Codezeilen pro Datei in einem Projektverzeichnis.\"\"\"
    stats: dict[str, int] = {}
    for file_path in sorted(directory.rglob(f"*{suffix}")):
        if file_path.is_file():
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            stats[str(file_path.relative_to(directory))] = len(lines)
    return stats
""",
    """// Datei: vector_math.ts
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}
""",
    # Deutsch: Alltagswissen, Planung & Struktur
    """Strukturiertes Planen komplexer Projekte:
1. Zieldefinition: Was genau soll das System leisten und welche Grenzen hat die Hardware?
2. Modularer Entwurf: Klare Schnittstellen zwischen Datenschicht, Kernlogik, API und Benutzeroberfläche.
3. Schrittweise Umsetzung: Zuerst das kleinste lauffähige Fundament bauen, sofort testen und iterativ erweitern.
4. Verifikation: Automatisierte Tests für kritische Invarianten sowie reale End-to-End-Tests.
5. Dokumentation: Klare Befehle, Architekturdiagramme und nachvollziehbare Konfiguration.""",
    """Grundlagen der Mathematik für maschinelles Lernen:
Lineare Algebra bildet das Fundament neuronaler Netze: Matrixmultiplikationen projizieren Einbettungsvektoren zwischen Dimensionen.
Die Softmax-Funktion wandelt unnormierte Logits in eine Wahrscheinlichkeitsverteilung über das Vokabular um.
Der Cross-Entropy-Loss misst den negativen Logarithmus der Wahrscheinlichkeit des korrekten Ziel-Tokens.
Die Perplexity ist definiert als exp(Loss): Ein niedrigerer Wert bedeutet sicherere und präzisere Vorhersagen.""",
]

SFT_EXAMPLES: list[dict[str, Any]] = [
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV, eine 100 % lokale KI."},
            {"role": "user", "content": "Hallo! Wer bist du und wo läufst du?"},
            {
                "role": "assistant",
                "content": "Hallo! Ich bin AI_LM_TLV, dein vollständig lokal laufendes KI-Modell. Ich arbeite direkt auf deiner Hardware ohne Cloud-Verbindung, und du kannst mich jederzeit mit deinen eigenen Daten trainieren.",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV, eine 100 % lokale KI."},
            {"role": "user", "content": "Was ist der Unterschied zwischen Pre-Training und SFT?"},
            {
                "role": "assistant",
                "thought": "Der Nutzer fragt nach zwei Trainingsphasen. Ich erkläre beide kurz und klar auf Deutsch.",
                "content": "Beim Pre-Training lernt das Modell auf großen Rohtext- und Code-Korpora die allgemeine Sprach- und Codestruktur durch Next-Token-Vorhersage. Beim Supervised Fine-Tuning (SFT) lernt es gezielt, Anweisungen im Chat- und Agent-Format zu befolgen, wobei der Loss nur auf den Antworten des Assistenten berechnet wird.",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV, ein lokaler Coding-Assistent."},
            {"role": "user", "content": "Schreibe eine Python-Funktion, die prüft, ob eine Zahl eine Primzahl ist."},
            {
                "role": "assistant",
                "thought": "Ich schreibe eine saubere, effiziente is_prime-Funktion in Python mit Wurzel-Grenze.",
                "content": "Hier ist eine effiziente Python-Funktion:\n\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    if n == 2:\n        return True\n    if n % 2 == 0:\n        return False\n    d = 3\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 2\n    return True\n```",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV im Agent-Modus mit Zugriff auf lokale Werkzeuge."},
            {"role": "user", "content": "Welche Dateien liegen aktuell im Projektordner?"},
            {
                "role": "assistant",
                "thought": "Ich rufe list_dir auf dem aktuellen Workspace auf, um den Projektinhalt genau zu sehen.",
                "tool_call": '{"name": "list_dir", "arguments": {"path": "."}}',
                "content": "",
            },
            {"role": "tool", "content": '{"ok": true, "entries": ["pyproject.toml", "tlv_ai/", "tests/", "packaging/"]}'},
            {
                "role": "assistant",
                "content": "Im Projektordner liegen aktuell `pyproject.toml` sowie die Verzeichnisse `tlv_ai/`, `tests/` und `packaging/`.",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV im Agent-Modus mit Zugriff auf lokale Werkzeuge."},
            {"role": "user", "content": "Suche im Code nach der Klasse TLVTransformer."},
            {
                "role": "assistant",
                "thought": "Ich verwende grep_code, um die Definition von TLVTransformer zu finden.",
                "tool_call": '{"name": "grep_code", "arguments": {"pattern": "class TLVTransformer", "path": "."}}',
                "content": "",
            },
            {
                "role": "tool",
                "content": '{"ok": true, "matches": [{"file": "tlv_ai/model/transformer.py", "line": 22, "text": "class TLVTransformer(nn.Module):"}]}',
            },
            {
                "role": "assistant",
                "content": "Die Klasse `TLVTransformer` ist in `tlv_ai/model/transformer.py` in Zeile 22 definiert.",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV im Agent-Modus mit Zugriff auf lokale Werkzeuge."},
            {"role": "user", "content": "Lies die ersten 20 Zeilen von pyproject.toml."},
            {
                "role": "assistant",
                "thought": "Ich lese die Datei mit read_file im Bereich Zeile 1 bis 20.",
                "tool_call": '{"name": "read_file", "arguments": {"path": "pyproject.toml", "start_line": 1, "end_line": 20}}',
                "content": "",
            },
            {
                "role": "tool",
                "content": '{"ok": true, "path": "pyproject.toml", "content": "[project]\\nname = \\"tlv-ai\\"\\nversion = \\"0.1.0\\""}',
            },
            {
                "role": "assistant",
                "content": "In `pyproject.toml` ist das Paket `tlv-ai` in Version `0.1.0` konfiguriert.",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV im Agent-Modus mit Zugriff auf lokale Werkzeuge."},
            {"role": "user", "content": "Durchsuche meine Wissensdatenbank nach Informationen zu LoRA."},
            {
                "role": "assistant",
                "thought": "Ich nutze rag_search, um relevante Abschnitte aus dem lokalen Langzeitgedächtnis zu holen.",
                "tool_call": '{"name": "rag_search", "arguments": {"query": "LoRA Adapter merge", "top_k": 3}}',
                "content": "",
            },
            {
                "role": "tool",
                "content": '{"ok": true, "results": [{"title": "lora.py", "content": "LoRA friert Basisgewichte ein und trainiert kleine Low-Rank-Matrizen A und B."}]}',
            },
            {
                "role": "assistant",
                "content": "Laut deiner lokalen Wissensdatenbank friert LoRA die Basisgewichte ein und trainiert nur kleine Low-Rank-Matrizen `A` und `B`, die danach verlustfrei verschmolzen werden können.",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are AI_LM_TLV, a 100% local AI assistant."},
            {"role": "user", "content": "Explain KV-Cache in a Transformer in two sentences."},
            {
                "role": "assistant",
                "content": "A KV-Cache stores the computed Key and Value tensors of previous tokens across attention layers. During autoregressive generation, each new token reuses those cached tensors instead of recomputing the full sequence, dramatically speeding up inference.",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV, eine 100 % lokale KI."},
            {"role": "user", "content": "Wie kann ich dich mit eigenen PDF-Dateien trainieren?"},
            {
                "role": "assistant",
                "content": "Du hast zwei Möglichkeiten: 1. Für sofortiges Wissen ohne Neutraining indexierst du deine PDFs über `tlv rag index <pfad>` oder in der Desktop-App unter 'RAG & Kontrolle'. 2. Für echtes Training importierst du die PDFs mit `tlv data import <pfad>`, baust neue Token-Shards und startest Pre-Training oder SFT/LoRA im Training Studio.",
            },
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "Du bist AI_LM_TLV, ein lokaler Coding-Assistent."},
            {"role": "user", "content": "Erkläre kurz den Unterschied zwischen `list` und `tuple` in Python."},
            {
                "role": "assistant",
                "content": "Eine `list` in Python ist veränderbar (mutable) — Elemente lassen sich hinzufügen, ändern oder entfernen. Ein `tuple` ist unveränderbar (immutable), dadurch speicherärmer und kann als Schlüssel in einem `dict` oder Element in einem `set` verwendet werden.",
            },
        ]
    },
]

DPO_EXAMPLES: list[dict[str, str]] = [
    {
        "prompt": "Wie speichere ich ein Modell sicher in Python?",
        "chosen": "Nutze das Safetensors-Format (`safetensors.torch.save_file`), da es im Gegensatz zu Pickle keinen beliebigen Code beim Laden ausführen kann und schnelles Memory-Mapping unterstützt.",
        "rejected": "Benutze einfach immer irgendwelche unsicheren Binärdateien ohne Metadaten.",
    },
    {
        "prompt": "Sollte ein KI-Agent ohne Rückfrage Shell-Befehle ausführen?",
        "chosen": "Nein. Im Standard-Sicherheitsmodell sollten Schreiboperationen und Shell-Befehle auf 'Ask' stehen, damit der Nutzer jeden Befehl vor der Ausführung prüfen und freigeben kann.",
        "rejected": "Ja, führe einfach immer jeden beliebigen Befehl blind und ohne Nachfrage aus.",
    },
    {
        "prompt": "Was bedeutet Perplexity beim Sprachmodell-Training?",
        "chosen": "Perplexity ist exp(Cross-Entropy-Loss) und misst, wie unsicher das Modell beim Vorhersagen des nächsten Tokens ist. Ein sinkender Perplexity-Wert zeigt an, dass das Modell die Datenstruktur besser lernt.",
        "rejected": "Perplexity ist die Anzahl der Grafikkarten im Computer.",
    },
    {
        "prompt": "Explain why bfloat16 is great for training on an RTX 4070.",
        "chosen": "bfloat16 keeps the same dynamic exponent range as float32 while cutting memory usage in half and running at full Tensor Core throughput on Ada Lovelace GPUs like the RTX 4070.",
        "rejected": "bfloat16 only works on CPUs and slows down training.",
    },
]


def create_bootstrap_datasets(raw_dir: Path, db: Database | None = None) -> dict[str, Any]:
    """Schreibt mehrsprachige Starter-Datensätze (Pretrain, SFT, DPO) lokal auf Disk."""
    boot_dir = raw_dir / "bootstrap"
    boot_dir.mkdir(parents=True, exist_ok=True)

    # Pre-Training-Korpus (mehrfach variiert/strukturiert für sinnvolle Shard-Länge)
    pretrain_path = boot_dir / "starter_pretrain.txt"
    pretrain_blocks = list(PRETRAIN_DOCUMENTS)
    # Ergänze strukturierte Konversations- und Code-Variationen
    for idx, ex in enumerate(SFT_EXAMPLES):
        lines = [f"### Beispiel {idx + 1}"]
        for m in ex["messages"]:
            lines.append(f"{m['role']}: {m.get('content', '')}")
        pretrain_blocks.append("\n".join(lines))
    pretrain_text = "\n\n".join(pretrain_blocks)
    pretrain_path.write_text(pretrain_text, encoding="utf-8")

    # SFT JSONL (Chat + Code + Tool-Calling)
    sft_path = boot_dir / "starter_sft_chat_agent.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for ex in SFT_EXAMPLES:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # DPO JSONL (Präferenzpaare)
    dpo_path = boot_dir / "starter_dpo_preferences.jsonl"
    with dpo_path.open("w", encoding="utf-8") as f:
        for pair in DPO_EXAMPLES:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    created: dict[str, Any] = {
        "pretrain_path": str(pretrain_path),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "datasets": [],
    }

    if db is not None:
        existing_paths = {d["stored_path"] for d in db.list_datasets()}
        specs = [
            ("Starter Pre-Training Korpus (DE/EN/Code)", "pretrain", pretrain_path, ["bootstrap", "de", "en", "code"]),
            ("Starter SFT Chat & Agent Tool-Calling", "sft", sft_path, ["bootstrap", "chat", "agent", "tools"]),
            ("Starter DPO Präferenzpaare", "dpo", dpo_path, ["bootstrap", "dpo", "alignment"]),
        ]
        for name, kind, path, tags in specs:
            if str(path) not in existing_paths:
                content = path.read_text(encoding="utf-8")
                ds = db.add_dataset(
                    name=name,
                    kind=kind,
                    source_path=str(path),
                    stored_path=str(path),
                    file_count=1,
                    byte_size=path.stat().st_size,
                    char_count=len(content),
                    sha256=text_sha256(content),
                    tags=tags,
                )
                created["datasets"].append(ds)

    return created
