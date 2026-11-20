"""Code- und Dokument-bewusster Chunker mit Zeilennummern- und Abschnitts-Metadaten."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".c", ".cpp", ".h",
    ".java", ".cs", ".rb", ".php", ".swift", ".kt", ".sql", ".sh", ".ps1",
}

_BOUNDARY_RE = re.compile(r"^(def |async def |class |function |export |fn |pub fn |struct |impl |#{1,6}\s|\[Seite )")


@dataclass
class TextChunk:
    chunk_index: int
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_document(
    content: str,
    *,
    source_path: str,
    title: str,
    ext: str = ".txt",
    max_chars: int = 1000,
    overlap_chars: int = 180,
) -> list[TextChunk]:
    lines = content.splitlines()
    if not lines:
        return []

    is_code = ext.lower() in CODE_EXTS
    chunks: list[TextChunk] = []
    buf: list[str] = []
    buf_chars = 0
    start_line = 1

    def flush(end_line: int) -> None:
        nonlocal buf, buf_chars, start_line
        text = "\n".join(buf).strip()
        if text:
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    content=text,
                    metadata={
                        "source_path": source_path,
                        "title": title,
                        "ext": ext,
                        "is_code": is_code,
                        "start_line": start_line,
                        "end_line": end_line,
                    },
                )
            )
        # Überlappung aus den letzten Zeilen behalten
        overlap_buf: list[str] = []
        ov_len = 0
        for ln in reversed(buf):
            if ov_len + len(ln) + 1 > overlap_chars and overlap_buf:
                break
            overlap_buf.append(ln)
            ov_len += len(ln) + 1
        overlap_buf.reverse()
        buf = overlap_buf
        buf_chars = sum(len(x) + 1 for x in buf)
        start_line = max(1, end_line - len(buf) + 1)

    for idx, line in enumerate(lines, start=1):
        line_len = len(line) + 1
        # Bei Code/Markdown an natürlichen Blockgrenzen schneiden, wenn Chunk groß genug ist
        if buf_chars >= int(max_chars * 0.65) and (
            not line.strip() or _BOUNDARY_RE.match(line.lstrip())
        ):
            flush(idx - 1)
        elif buf_chars + line_len > max_chars and buf:
            flush(idx - 1)

        if not buf:
            start_line = idx
        buf.append(line)
        buf_chars += line_len

    if buf:
        text = "\n".join(buf).strip()
        if text:
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    content=text,
                    metadata={
                        "source_path": source_path,
                        "title": title,
                        "ext": ext,
                        "is_code": is_code,
                        "start_line": start_line,
                        "end_line": len(lines),
                    },
                )
            )
    return chunks
