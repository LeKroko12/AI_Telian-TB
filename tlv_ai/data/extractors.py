"""Extraktoren für TXT, Markdown, Code-Repositories, PDF und JSONL."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from pypdf import PdfReader

TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".log", ".csv", ".tsv", ".xml", ".html", ".htm",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".c", ".cpp", ".h", ".hpp",
    ".java", ".kt", ".cs", ".rb", ".php", ".swift", ".scala", ".lua", ".r",
    ".sql", ".sh", ".bash", ".ps1", ".bat", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".json", ".css", ".scss", ".dockerfile",
}

IGNORED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
    "__pycache__", ".pytest_cache", ".mypy_cache", "dist", "build", "target",
    ".next", ".nuxt", "checkpoints", "exports",
}

MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB pro Einzeldatei


@dataclass
class ExtractedDocument:
    source_path: str
    title: str
    content: str
    ext: str


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def _extract_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(f"[Seite {idx + 1}]\n{txt.strip()}")
    return "\n\n".join(pages)


def _format_jsonl_obj(obj: Any) -> str:
    if isinstance(obj, dict):
        if "text" in obj:
            return str(obj["text"])
        if "messages" in obj and isinstance(obj["messages"], list):
            turns = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in obj["messages"]]
            return "\n".join(turns)
        if "instruction" in obj and "output" in obj:
            inp = f"\n{obj['input']}" if obj.get("input") else ""
            return f"Aufgabe: {obj['instruction']}{inp}\nAntwort: {obj['output']}"
        if "prompt" in obj and "chosen" in obj:
            return f"{obj['prompt']}\n{obj['chosen']}"
        return json.dumps(obj, ensure_ascii=False)
    return str(obj)


def _extract_jsonl_as_text(path: Path) -> str:
    blocks: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                blocks.append(line)
                continue
            blocks.append(_format_jsonl_obj(obj))
    return "\n\n".join(blocks)


def _iter_chunked_text(text: str, *, target_chars: int) -> Iterator[str]:
    """Zerlegt einen größeren Text in saubere Blöcke bis ca. target_chars Zeichen."""
    if not text.strip():
        return
    if len(text) <= target_chars:
        yield text.strip()
        return

    buf_parts: list[str] = []
    buf_len = 0
    for para in text.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        if len(p) > target_chars * 2:
            if buf_parts:
                yield "\n\n".join(buf_parts)
                buf_parts = []
                buf_len = 0
            for i in range(0, len(p), target_chars):
                piece = p[i : i + target_chars].strip()
                if piece:
                    yield piece
            continue
        if buf_len + len(p) > target_chars and buf_parts:
            yield "\n\n".join(buf_parts)
            buf_parts = []
            buf_len = 0
        buf_parts.append(p)
        buf_len += len(p) + 2
    if buf_parts:
        yield "\n\n".join(buf_parts)


def _iter_single_file_blocks(path: Path, *, target_chars: int = 3000) -> Iterator[str]:
    """Streamt eine Einzeldatei beliebiger Größe in ~target_chars-Blöcke ohne MAX_FILE_BYTES-Limit."""
    if not path.is_file():
        return
    try:
        if path.stat().st_size == 0:
            return
    except OSError:
        return

    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            text = _extract_pdf(path)
        except Exception:
            return
        yield from _iter_chunked_text(text, target_chars=target_chars)
        return

    if ext == ".jsonl":
        buf_parts: list[str] = []
        buf_len = 0
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        entry = _format_jsonl_obj(json.loads(raw)).strip()
                    except json.JSONDecodeError:
                        entry = raw
                    if not entry:
                        continue
                    if len(entry) > target_chars * 2:
                        if buf_parts:
                            yield "\n\n".join(buf_parts)
                            buf_parts = []
                            buf_len = 0
                        yield from _iter_chunked_text(entry, target_chars=target_chars)
                        continue
                    if buf_len + len(entry) > target_chars and buf_parts:
                        yield "\n\n".join(buf_parts)
                        buf_parts = []
                        buf_len = 0
                    buf_parts.append(entry)
                    buf_len += len(entry) + 2
        except OSError:
            return
        if buf_parts:
            yield "\n\n".join(buf_parts)
        return

    if ext not in TEXT_EXTENSIONS and path.name.lower() not in {"dockerfile", "makefile", "readme", "license"}:
        return

    try:
        with path.open("rb") as fb:
            if _is_binary_bytes(fb.read(4096)):
                return
    except OSError:
        return

    is_code_header = ext not in {".txt", ".md", ".rst"}
    header_pending = is_code_header
    buf_parts = []
    buf_len = 0
    para_lines: list[str] = []
    para_len = 0

    def emit_block(text: str) -> str:
        nonlocal header_pending
        if header_pending:
            header_pending = False
            return f"# Datei: {path.name}\n{text}"
        return text

    def flush_para() -> Iterator[str]:
        nonlocal buf_parts, buf_len, para_lines, para_len
        if not para_lines:
            return
        para = "\n".join(para_lines).strip()
        para_lines = []
        para_len = 0
        if not para:
            return
        if len(para) > target_chars * 2:
            if buf_parts:
                yield emit_block("\n\n".join(buf_parts))
                buf_parts = []
                buf_len = 0
            for chunk in _iter_chunked_text(para, target_chars=target_chars):
                yield emit_block(chunk)
            return
        if buf_len + len(para) > target_chars and buf_parts:
            yield emit_block("\n\n".join(buf_parts))
            buf_parts = []
            buf_len = 0
        buf_parts.append(para)
        buf_len += len(para) + 2

    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    yield from flush_para()
                    continue
                if len(line) > target_chars * 2:
                    yield from flush_para()
                    if buf_parts:
                        yield emit_block("\n\n".join(buf_parts))
                        buf_parts = []
                        buf_len = 0
                    for i in range(0, len(line), target_chars):
                        piece = line[i : i + target_chars].strip()
                        if piece:
                            yield emit_block(piece)
                    continue
                para_lines.append(line)
                para_len += len(line) + 1
                if para_len >= target_chars:
                    yield from flush_para()
    except OSError:
        return

    yield from flush_para()
    if buf_parts:
        yield emit_block("\n\n".join(buf_parts))


def iter_text_blocks(target: str | Path, *, target_chars: int = 3000) -> Iterator[str]:
    """
    Streamt Text-Blöcke (~target_chars Zeichen) aus Einzeldateien beliebiger Größe
    oder Verzeichnissen, ohne große Korpusdateien in den RAM zu laden.
    """
    root = Path(target)
    if not root.exists():
        raise FileNotFoundError(f"Pfad nicht gefunden: {root}")
    if root.is_file():
        yield from _iter_single_file_blocks(root, target_chars=target_chars)
        return

    for item in sorted(root.rglob("*")):
        if any(part in IGNORED_DIRS for part in item.parts):
            continue
        if item.is_file():
            yield from _iter_single_file_blocks(item, target_chars=target_chars)


def extract_file(path: Path) -> ExtractedDocument | None:
    if not path.is_file():
        return None
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size == 0 or size > MAX_FILE_BYTES:
        return None

    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            text = _extract_pdf(path)
        elif ext == ".jsonl":
            text = _extract_jsonl_as_text(path)
        elif ext in TEXT_EXTENSIONS or path.name.lower() in {"dockerfile", "makefile", "readme", "license"}:
            raw = path.read_bytes()
            if _is_binary_bytes(raw[:4096]):
                return None
            text = raw.decode("utf-8", errors="replace")
            if ext not in {".txt", ".md", ".rst"}:
                text = f"# Datei: {path.name}\n{text}"
        else:
            return None
    except Exception:
        return None

    if not text.strip():
        return None
    return ExtractedDocument(
        source_path=str(path.resolve()),
        title=path.name,
        content=text,
        ext=ext or ".txt",
    )


def extract_path(target: str | Path, *, max_files: int = 5000) -> list[ExtractedDocument]:
    root = Path(target)
    if not root.exists():
        raise FileNotFoundError(f"Pfad nicht gefunden: {root}")
    if root.is_file():
        doc = extract_file(root)
        return [doc] if doc else []

    docs: list[ExtractedDocument] = []
    for item in sorted(root.rglob("*")):
        if len(docs) >= max_files:
            break
        if any(part in IGNORED_DIRS for part in item.parts):
            continue
        if item.is_file():
            doc = extract_file(item)
            if doc:
                docs.append(doc)
    return docs


def load_sft_records(path: str | Path) -> list[dict[str, Any]]:
    """Lädt SFT-Chat-/Instruction-/Tool-Calling-Datensätze aus JSONL oder JSON."""
    p = Path(path)
    raw_items: list[dict[str, Any]] = []
    if p.suffix.lower() == ".json":
        parsed = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            raw_items = [x for x in parsed if isinstance(x, dict)]
    else:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        raw_items.append(obj)
                except json.JSONDecodeError:
                    continue

    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        if "messages" in item and isinstance(item["messages"], list):
            normalized.append({"messages": item["messages"], "rag_context": item.get("rag_context")})
        elif "instruction" in item and "output" in item:
            user_text = str(item["instruction"])
            if item.get("input"):
                user_text = f"{user_text}\n\n{item['input']}"
            msgs = [{"role": "user", "content": user_text}, {"role": "assistant", "content": str(item["output"])}]
            if item.get("system"):
                msgs.insert(0, {"role": "system", "content": str(item["system"])})
            normalized.append({"messages": msgs})
        elif "prompt" in item and "response" in item:
            normalized.append(
                {
                    "messages": [
                        {"role": "user", "content": str(item["prompt"])},
                        {"role": "assistant", "content": str(item["response"])},
                    ]
                }
            )
    return normalized


def load_dpo_records(path: str | Path) -> list[dict[str, str]]:
    """Lädt DPO-Präferenzpaare (prompt, chosen, rejected) aus JSONL/JSON."""
    p = Path(path)
    items: list[dict[str, Any]] = []
    if p.suffix.lower() == ".json":
        parsed = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            items = [x for x in parsed if isinstance(x, dict)]
    else:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        items.append(obj)
                except json.JSONDecodeError:
                    continue

    out: list[dict[str, str]] = []
    for obj in items:
        if all(k in obj and str(obj[k]).strip() for k in ("prompt", "chosen", "rejected")):
            out.append(
                {
                    "prompt": str(obj["prompt"]).strip(),
                    "chosen": str(obj["chosen"]).strip(),
                    "rejected": str(obj["rejected"]).strip(),
                }
            )
    return out
