"""Einheitliche System- und Agent-Prompts für Training (SFT) und Inferenz (AgentEngine)."""

from __future__ import annotations

from tlv_ai.core.config import DEFAULT_SYSTEM_PROMPT

_LEGACY_TOOL_HINT = (
    "Wenn Werkzeuge im Agent-Modus verfügbar sind, nutze sie strukturiert mit <|tool_call|>...<|/tool_call|>."
)


def compact_tool_instructions() -> str:
    """Kompakte Werkzeugliste aller 8 lokalen Agent-Tools (< 250 Tokens)."""
    return (
        'Werkzeuge via <|tool_call|>{"name": "...", "arguments": {...}}<|/tool_call|>:\n'
        "- read_file(path, start_line?, end_line?): Datei lesen\n"
        "- list_dir(path?): Ordner auflisten\n"
        "- grep_code(pattern, path?): Code suchen\n"
        "- write_file(path, content): Datei schreiben\n"
        "- edit_file(path, target, replacement): Text ersetzen\n"
        "- run_command(command, timeout_sec?): Befehl ausführen\n"
        "- rag_search(query, collection?, top_k?): Wissen suchen\n"
        "- save_memory(key, content, tags?): Wissen merken\n"
        "Nutze ein Werkzeug nur bei Bedarf; antworte sonst direkt."
    )


def build_system_prompt(mode: str, base_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Erstellt den einheitlichen System-Prompt für Chat- oder Agent-Modus."""
    clean_base = base_prompt.replace(_LEGACY_TOOL_HINT, "").strip()
    if mode == "agent":
        return f"{clean_base}\n\n{compact_tool_instructions()}"
    return clean_base
