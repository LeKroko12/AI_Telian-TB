"""Lokale Agent-Werkzeuge: Dateien lesen/schreiben/patchen, Code durchsuchen, Shell & RAG."""

from __future__ import annotations

import difflib
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tlv_ai.agent.permissions import PermissionGuard, ToolCategory
from tlv_ai.data.extractors import IGNORED_DIRS
from tlv_ai.rag.store import RAGStore
from tlv_ai.storage.db import Database


@dataclass
class ToolRequest:
    call_id: str
    name: str
    category: ToolCategory
    arguments: dict[str, Any]
    preview: str
    diff: str | None = None


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "category": "read",
        "description": "Liest eine Datei im Workspace (optional mit Zeilenbereich start_line..end_line).",
        "parameters": {"path": "string", "start_line": "int (optional)", "end_line": "int (optional)"},
    },
    {
        "name": "list_dir",
        "category": "read",
        "description": "Listet Dateien und Unterordner eines Verzeichnisses im Workspace auf.",
        "parameters": {"path": "string (default '.')"},
    },
    {
        "name": "grep_code",
        "category": "read",
        "description": "Durchsucht Text- und Code-Dateien im Workspace per Regex-Muster.",
        "parameters": {"pattern": "string", "path": "string (default '.')"},
    },
    {
        "name": "write_file",
        "category": "write",
        "description": "Erstellt oder überschreibt eine Datei im Workspace (erfordert ggf. Freigabe).",
        "parameters": {"path": "string", "content": "string"},
    },
    {
        "name": "edit_file",
        "category": "write",
        "description": "Ersetzt einen exakten Textblock in einer Datei im Workspace.",
        "parameters": {"path": "string", "target": "string", "replacement": "string"},
    },
    {
        "name": "run_command",
        "category": "shell",
        "description": "Führt einen lokalen Shell-Befehl im Workspace aus (PowerShell unter Windows).",
        "parameters": {"command": "string", "timeout_sec": "int (default 30)"},
    },
    {
        "name": "rag_search",
        "category": "read",
        "description": "Durchsucht die lokale Wissensdatenbank (Hybrid-RAG).",
        "parameters": {"query": "string", "collection": "string (optional)", "top_k": "int (default 5)"},
    },
    {
        "name": "save_memory",
        "category": "memory",
        "description": "Speichert dauerhaftes Wissen oder Nutzerpräferenzen im lokalen Langzeitgedächtnis.",
        "parameters": {"key": "string", "content": "string", "tags": "list[str] (optional)"},
    },
]

TOOL_CATEGORIES: dict[str, ToolCategory] = {t["name"]: t["category"] for t in TOOL_DEFINITIONS}


class ToolRegistry:
    """Verwaltet Vorschau-Erstellung, Berechtigungsprüfung und Ausführung aller Agent-Tools."""

    def __init__(self, guard: PermissionGuard, db: Database, rag: RAGStore) -> None:
        self.guard = guard
        self.db = db
        self.rag = rag

    def get_category(self, name: str) -> ToolCategory | None:
        return TOOL_CATEGORIES.get(name)

    def build_preview(self, call_id: str, name: str, arguments: dict[str, Any]) -> ToolRequest:
        cat = TOOL_CATEGORIES.get(name, "shell")
        diff_text: str | None = None

        if name == "write_file":
            raw_path = str(arguments.get("path", ""))
            new_content = str(arguments.get("content", ""))
            try:
                resolved = self.guard.resolve_safe_path(raw_path)
                old_lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if resolved.exists() else []
                new_lines = new_content.splitlines(keepends=True)
                diff_text = "".join(
                    difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{raw_path}", tofile=f"b/{raw_path}")
                ) or "(Neue Datei ohne vorherigen Inhalt)"
            except Exception as exc:
                diff_text = f"(Vorschau nicht möglich: {exc})"
            preview = f"Datei schreiben: {raw_path} ({len(new_content)} Zeichen)"
        elif name == "edit_file":
            raw_path = str(arguments.get("path", ""))
            target = str(arguments.get("target", ""))
            replacement = str(arguments.get("replacement", ""))
            try:
                resolved = self.guard.resolve_safe_path(raw_path)
                if resolved.exists():
                    old_text = resolved.read_text(encoding="utf-8", errors="replace")
                    new_text = old_text.replace(target, replacement, 1)
                    diff_text = "".join(
                        difflib.unified_diff(
                            old_text.splitlines(keepends=True),
                            new_text.splitlines(keepends=True),
                            fromfile=f"a/{raw_path}",
                            tofile=f"b/{raw_path}",
                        )
                    ) or "(Kein Treffer für target gefunden)"
            except Exception as exc:
                diff_text = f"(Vorschau nicht möglich: {exc})"
            preview = f"Datei bearbeiten: {raw_path}"
        elif name == "run_command":
            preview = f"Shell-Befehl ausführen: {arguments.get('command', '')}"
        else:
            preview = f"Tool '{name}' mit Argumenten {arguments}"

        return ToolRequest(
            call_id=call_id,
            name=name,
            category=cat,
            arguments=arguments,
            preview=preview,
            diff=diff_text,
        )

    def execute(self, request: ToolRequest) -> ToolResult:
        try:
            handler = getattr(self, f"_tool_{request.name}", None)
            if handler is None:
                return ToolResult(call_id=request.call_id, name=request.name, ok=False, error=f"Unbekanntes Tool: {request.name}")
            output = handler(request.arguments)
            return ToolResult(call_id=request.call_id, name=request.name, ok=True, output=output)
        except Exception as exc:
            return ToolResult(call_id=request.call_id, name=request.name, ok=False, error=str(exc))

    def _tool_read_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self.guard.resolve_safe_path(str(args["path"]))
        if not path.is_file():
            raise FileNotFoundError(f"Datei nicht gefunden: {args['path']}")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(args.get("start_line", 1)))
        end = min(len(lines), int(args.get("end_line", start + 199)))
        selected = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        return {
            "path": str(path.relative_to(self.guard.workspace_root)) if self.guard.policy.sandbox_strict else str(path),
            "total_lines": len(lines),
            "start_line": start,
            "end_line": end,
            "content": "\n".join(selected),
        }

    def _tool_list_dir(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self.guard.resolve_safe_path(str(args.get("path", ".")))
        if not path.is_dir():
            raise NotADirectoryError(f"Kein Verzeichnis: {args.get('path', '.')}")
        max_entries = int(args.get("max_entries", 100))
        entries: list[str] = []
        for item in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.name in IGNORED_DIRS:
                continue
            entries.append(f"{item.name}/" if item.is_dir() else item.name)
            if len(entries) >= max_entries:
                break
        return {"path": str(path), "entries": entries}

    def _tool_grep_code(self, args: dict[str, Any]) -> dict[str, Any]:
        pattern = str(args["pattern"])
        root = self.guard.resolve_safe_path(str(args.get("path", ".")))
        max_matches = int(args.get("max_matches", 40))
        regex = re.compile(pattern, re.IGNORECASE)
        matches: list[dict[str, Any]] = []

        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for fp in files:
            if len(matches) >= max_matches:
                break
            if not fp.is_file() or any(part in IGNORED_DIRS for part in fp.parts):
                continue
            try:
                if fp.stat().st_size > 2 * 1024 * 1024:
                    continue
                raw = fp.read_bytes()
                if b"\x00" in raw[:1024]:
                    continue
                for line_no, line in enumerate(raw.decode("utf-8", errors="ignore").splitlines(), start=1):
                    if regex.search(line):
                        rel = str(fp.relative_to(self.guard.workspace_root)) if fp.is_relative_to(self.guard.workspace_root) else str(fp)
                        matches.append({"file": rel, "line": line_no, "text": line.strip()[:200]})
                        if len(matches) >= max_matches:
                            break
            except Exception:
                continue
        return {"pattern": pattern, "matches": matches}

    def _tool_write_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self.guard.resolve_safe_path(str(args["path"]))
        content = str(args.get("content", ""))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {"path": str(path), "bytes_written": len(content.encode("utf-8"))}

    def _tool_edit_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self.guard.resolve_safe_path(str(args["path"]))
        if not path.is_file():
            raise FileNotFoundError(f"Datei nicht gefunden: {args['path']}")
        target = str(args["target"])
        replacement = str(args["replacement"])
        old_text = path.read_text(encoding="utf-8")
        if target not in old_text:
            raise ValueError("Der Ziel-Textblock ('target') wurde in der Datei nicht exakt gefunden.")
        new_text = old_text.replace(target, replacement, 1)
        path.write_text(new_text, encoding="utf-8")
        return {"path": str(path), "replaced": True}

    def _tool_run_command(self, args: dict[str, Any]) -> dict[str, Any]:
        cmd = str(args["command"])
        timeout = max(1, min(120, int(args.get("timeout_sec", 30))))
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(self.guard.workspace_root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "command": cmd,
            "exit_code": proc.returncode,
            "stdout": (proc.stdout or "")[:8000],
            "stderr": (proc.stderr or "")[:4000],
        }

    def _tool_rag_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args["query"])
        col = args.get("collection")
        top_k = int(args.get("top_k", 5))
        results = self.rag.search(query, collection_name=col, top_k=top_k)
        return {"query": query, "results": [r.to_dict() for r in results]}

    def _tool_save_memory(self, args: dict[str, Any]) -> dict[str, Any]:
        key = str(args.get("key", "Notiz"))
        content = str(args.get("content", ""))
        tags = args.get("tags") or []
        mem = self.db.save_memory(key=key, content=content, tags=list(tags))
        self.rag.index_text(
            "memories",
            title=f"Memory: {key}",
            content=f"{key}: {content}",
            source_path=f"memory://{mem['id']}",
            ext=".txt",
        )
        return {"saved": True, "memory": mem}
