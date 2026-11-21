"""Offener Korpus-Importer (Parquet-Hauptweg via pyarrow, sequenzieller /rows-Fallback, Workspace-Agent-SFT)."""

from __future__ import annotations

import json
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import pyarrow.parquet as pq

from tlv_ai.data.cleaning import clean_text, text_sha256
from tlv_ai.data.extractors import IGNORED_DIRS
from tlv_ai.storage.db import Database

USER_AGENT = "AI_LM_TLV/0.1 (local-from-scratch-llm-trainer)"
HF_PARQUET_URL = "https://datasets-server.huggingface.co/parquet"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"

OPEN_CORPUS_CATALOG: list[dict[str, Any]] = [
    {
        "id": "fineweb_de",
        "name": "FineWeb-2 Deutsch (Pre-Training)",
        "kind": "pretrain",
        "description": "Hochwertige, bereinigte deutschsprachige Wissens- & Webtexte für starkes Sprachverständnis.",
        "default_samples": 1000,
        "max_samples": 120_000,
        "tags": ["de", "pretrain", "fineweb-2"],
    },
    {
        "id": "wiki_de",
        "name": "Deutsche Wikipedia Artikel (Pre-Training)",
        "kind": "pretrain",
        "description": "Freie deutschsprachige Enzyklopädie-Artikel (CC-BY-SA) direkt als sauberer Klartext.",
        "default_samples": 200,
        "max_samples": 25_000,
        "tags": ["de", "pretrain", "wikipedia"],
    },
    {
        "id": "wiki_en",
        "name": "Englische Wikipedia Artikel (Pre-Training)",
        "kind": "pretrain",
        "description": "Freie englischsprachige Enzyklopädie-Artikel (CC-BY-SA) für zweisprachiges Weltwissen.",
        "default_samples": 200,
        "max_samples": 20_000,
        "tags": ["en", "pretrain", "wikipedia"],
    },
    {
        "id": "python_code",
        "name": "Python Code Instructions (SFT & Code)",
        "kind": "sft",
        "description": "Echte Python-Programmieraufgaben mit Lösungen (erzeugt SFT-JSONL + Pre-Training-Code-Datei).",
        "default_samples": 1000,
        "max_samples": 18_000,
        "tags": ["code", "python", "sft", "en"],
    },
    {
        "id": "oasst1_chat",
        "name": "OpenAssistant Dialoge DE & EN (SFT)",
        "kind": "sft",
        "description": "Echte menschliche Multi-Turn-Konversationen auf Deutsch & Englisch für flüssige Antworten.",
        "default_samples": 1500,
        "max_samples": 85_000,
        "tags": ["de", "en", "chat", "sft", "oasst1"],
    },
    {
        "id": "agent_tools_de",
        "name": "Agent Tool-Calling & Coding Suite (DE/EN SFT)",
        "kind": "sft",
        "description": "Umfangreiche ReAct-Beispiele (<|think|>, <|tool_call|>, <|tool_result|>) aus dem echten Workspace.",
        "default_samples": 120,
        "max_samples": 1_000,
        "tags": ["de", "en", "agent", "tools", "sft"],
    },
]

CATALOG_BY_ID = {item["id"]: item for item in OPEN_CORPUS_CATALOG}


def _parse_retry_after(resp: httpx.Response, attempt: int, *, max_wait: float = 60.0) -> float:
    raw = resp.headers.get("Retry-After")
    if raw is not None:
        try:
            return min(max(0.0, float(raw)), max_wait)
        except ValueError:
            pass
    return min(float(2**attempt), max_wait)


def _list_hf_parquet_files(
    dataset: str,
    config: str,
    split: str,
    *,
    client: httpx.Client | None = None,
    max_retries: int = 4,
) -> list[str]:
    """Fragt die verfügbaren Parquet-URLs über die HuggingFace Datasets-Server-API ab."""
    params = {"dataset": dataset, "config": config, "split": split}
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": USER_AGENT})
    try:
        for attempt in range(max_retries):
            resp = http.get(HF_PARQUET_URL, params=params)
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt < max_retries - 1:
                    wait = _parse_retry_after(resp, attempt)
                    if wait > 0:
                        time.sleep(wait)
                    continue
            resp.raise_for_status()
            payload = resp.json()
            files = payload.get("parquet_files", []) if isinstance(payload, dict) else []
            urls: list[str] = []
            for item in files:
                if not isinstance(item, dict) or not item.get("url"):
                    continue
                item_cfg = item.get("config")
                item_split = item.get("split")
                if item_cfg is not None and item_cfg != config:
                    continue
                if item_split is not None and item_split != split:
                    continue
                urls.append(str(item["url"]))
            return urls
        return []
    finally:
        if owns_client:
            http.close()


def _iter_hf_parquet_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    max_rows: int,
    columns: list[str] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    client: httpx.Client | None = None,
    parquet_urls: list[str] | None = None,
    max_retries: int = 5,
) -> Iterator[dict[str, Any]]:
    """Lädt Parquet-Shards nacheinander und streamt Zeilen direkt via pyarrow ohne API-Rate-Limits."""
    urls = parquet_urls if parquet_urls is not None else _list_hf_parquet_files(dataset, config, split, client=client)
    if not urls or max_rows <= 0:
        return

    owns_client = client is None
    http = client or httpx.Client(timeout=180.0, follow_redirects=True, headers={"User-Agent": USER_AGENT})
    yielded = 0

    try:
        for url in urls:
            if yielded >= max_rows:
                break
            tmp_path: Path | None = None
            try:
                for attempt in range(max_retries):
                    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tf:
                        tmp_path = Path(tf.name)
                    try:
                        with http.stream("GET", url) as resp:
                            if resp.status_code in (429, 500, 502, 503, 504):
                                wait = _parse_retry_after(resp, attempt)
                                tmp_path.unlink(missing_ok=True)
                                tmp_path = None
                                if attempt < max_retries - 1:
                                    if wait > 0:
                                        time.sleep(wait)
                                    continue
                                resp.raise_for_status()
                            resp.raise_for_status()
                            with tmp_path.open("wb") as out_f:
                                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                    if chunk:
                                        out_f.write(chunk)
                        break
                    except httpx.HTTPError:
                        if tmp_path is not None:
                            tmp_path.unlink(missing_ok=True)
                            tmp_path = None
                        if attempt == max_retries - 1:
                            raise
                        time.sleep(min(float(2**attempt), 30.0))

                assert tmp_path is not None
                pf = pq.ParquetFile(tmp_path)
                selected_cols: list[str] | None = None
                if columns:
                    avail = set(pf.schema_arrow.names)
                    selected_cols = [c for c in columns if c in avail] or None

                for batch in pf.iter_batches(batch_size=1024, columns=selected_cols):
                    for row in batch.to_pylist():
                        if yielded >= max_rows:
                            break
                        yielded += 1
                        yield row
                    if progress_cb:
                        progress_cb(min(yielded, max_rows), max_rows)
                    if yielded >= max_rows:
                        break
                del pf
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
    finally:
        if owns_client:
            http.close()


def _fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    max_rows: int,
    offset_start: int = 0,
    progress_cb: Callable[[int, int], None] | None = None,
    request_delay: float = 0.3,
    max_retries: int = 8,
    max_wait_sec: float = 60.0,
    partial_path: Path | None = None,
    progress_path: Path | None = None,
    missing_offsets_out: list[int] | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """
    Sequenzieller /rows-Downloader mit Retry-After-Backoff, .partial-Streaming,
    *.progress.json-Resume und Nachhol-Durchlauf für fehlgeschlagene Seiten.
    """
    batch_size = 100
    offsets = list(range(offset_start, offset_start + max_rows, batch_size))
    if not offsets:
        return []

    completed_offsets: set[int] = set()
    rows: list[dict[str, Any]] = []

    if partial_path is not None and progress_path is not None and partial_path.exists() and progress_path.exists():
        try:
            meta = json.loads(progress_path.read_text(encoding="utf-8"))
            if (
                meta.get("dataset") == dataset
                and meta.get("config") == config
                and meta.get("split") == split
                and int(meta.get("max_rows", -1)) == max_rows
                and int(meta.get("offset_start", -1)) == offset_start
            ):
                completed_offsets = {int(x) for x in meta.get("completed_offsets", [])}
                with partial_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict):
                                rows.append(obj)
                        except json.JSONDecodeError:
                            continue
                if progress_cb and rows:
                    progress_cb(min(len(rows), max_rows), max_rows)
        except Exception:
            completed_offsets.clear()
            rows.clear()

    if partial_path is not None:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
    if progress_path is not None:
        progress_path.parent.mkdir(parents=True, exist_ok=True)

    def save_progress(next_off: int, failed: list[int]) -> None:
        if progress_path is None:
            return
        payload = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset_start": offset_start,
            "max_rows": max_rows,
            "next_offset": next_off,
            "fetched": len(rows),
            "completed_offsets": sorted(completed_offsets),
            "failed_offsets": failed,
        }
        progress_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def append_partial(page_rows: list[dict[str, Any]]) -> None:
        if partial_path is None or not page_rows:
            return
        with partial_path.open("a", encoding="utf-8") as f:
            for item in page_rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": USER_AGENT})

    def fetch_single_page(off: int) -> tuple[bool, list[dict[str, Any]], bool]:
        length = min(batch_size, (offset_start + max_rows) - off)
        params = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": off,
            "length": length,
        }
        for attempt in range(max_retries):
            try:
                resp = http.get(HF_ROWS_URL, params=params)
                if resp.status_code in (429, 500, 502, 503, 504):
                    if attempt < max_retries - 1:
                        wait = _parse_retry_after(resp, attempt, max_wait=max_wait_sec)
                        if wait > 0:
                            time.sleep(wait)
                        continue
                    return False, [], False
                resp.raise_for_status()
                batch = resp.json().get("rows", [])
                out = [item["row"] for item in batch if isinstance(item, dict) and isinstance(item.get("row"), dict)]
                reached_end = len(batch) < length
                return True, out, reached_end
            except Exception:
                if attempt == max_retries - 1:
                    return False, [], False
                wait = min(float(2**attempt), max_wait_sec)
                if wait > 0:
                    time.sleep(wait)
        return False, [], False

    failed_offsets: list[int] = []
    req_count = 0
    try:
        for off in offsets:
            if off in completed_offsets:
                continue
            if req_count > 0 and request_delay > 0:
                time.sleep(request_delay)
            req_count += 1
            ok, page_rows, reached_end = fetch_single_page(off)
            if ok:
                completed_offsets.add(off)
                rows.extend(page_rows)
                append_partial(page_rows)
                save_progress(off + batch_size, failed_offsets)
                if progress_cb:
                    progress_cb(min(len(rows), max_rows), max_rows)
                if reached_end:
                    break
            else:
                failed_offsets.append(off)
                save_progress(off + batch_size, failed_offsets)

        # Fehlgeschlagene Seiten am Ende noch einmal sequenziell versuchen
        still_failed: list[int] = []
        for off in failed_offsets:
            if request_delay > 0:
                time.sleep(request_delay)
            ok, page_rows, _ = fetch_single_page(off)
            if ok:
                completed_offsets.add(off)
                rows.extend(page_rows)
                append_partial(page_rows)
                if progress_cb:
                    progress_cb(min(len(rows), max_rows), max_rows)
            else:
                still_failed.append(off)

        save_progress(offset_start + max_rows, still_failed)
        if missing_offsets_out is not None:
            missing_offsets_out.extend(still_failed)
        if not still_failed:
            if partial_path is not None:
                partial_path.unlink(missing_ok=True)
            if progress_path is not None:
                progress_path.unlink(missing_ok=True)
        return rows[:max_rows]
    finally:
        if owns_client:
            http.close()


def _iter_hf_dataset_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    max_rows: int,
    columns: list[str] | None,
    progress_cb: Callable[[int, int], None] | None,
    work_dir: Path,
    stem: str,
) -> tuple[Iterator[dict[str, Any]], str, list[int]]:
    """
    Liefert Zeilen primär über Parquet-Direktdownload (pyarrow) und fällt
    bei Nichtverfügbarkeit oder Fehlern auf sequenzielles /rows zurück.
    """
    missing_offsets: list[int] = []
    try:
        urls = _list_hf_parquet_files(dataset, config, split)
    except Exception:
        urls = []

    if urls:
        def parquet_or_fallback() -> Iterator[dict[str, Any]]:
            yielded_any = False
            try:
                for row in _iter_hf_parquet_rows(
                    dataset,
                    config,
                    split,
                    max_rows=max_rows,
                    columns=columns,
                    progress_cb=progress_cb,
                    parquet_urls=urls,
                ):
                    yielded_any = True
                    yield row
                return
            except Exception:
                if yielded_any:
                    raise
            # Fallback vor dem ersten Yield: /rows nutzen
            rows = _fetch_hf_rows(
                dataset,
                config,
                split,
                max_rows=max_rows,
                progress_cb=progress_cb,
                partial_path=work_dir / f"{stem}.rows.partial",
                progress_path=work_dir / f"{stem}.progress.json",
                missing_offsets_out=missing_offsets,
            )
            for row in rows:
                yield row

        return parquet_or_fallback(), "parquet", missing_offsets

    rows = _fetch_hf_rows(
        dataset,
        config,
        split,
        max_rows=max_rows,
        progress_cb=progress_cb,
        partial_path=work_dir / f"{stem}.rows.partial",
        progress_path=work_dir / f"{stem}.progress.json",
        missing_offsets_out=missing_offsets,
    )
    return iter(rows), "rows", missing_offsets


def _fetch_wikipedia_mediawiki(lang: str, max_articles: int) -> Iterator[tuple[str, str]]:
    """Fallback über die offizielle MediaWiki-API mit gedrosseltem Abruf."""
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    yielded = 0
    seen_titles: set[str] = set()
    with httpx.Client(timeout=20.0, headers={"User-Agent": USER_AGENT}) as client:
        rounds = max(1, (max_articles // 10) + 5)
        for _ in range(rounds):
            if yielded >= max_articles:
                break
            params = {
                "action": "query",
                "format": "json",
                "generator": "random",
                "grnnamespace": "0",
                "grnlimit": "10",
                "prop": "extracts",
                "explaintext": "1",
                "exlimit": "max",
            }
            resp = client.get(api_url, params=params)
            if resp.status_code == 429:
                wait = _parse_retry_after(resp, 1)
                time.sleep(max(1.0, wait))
                continue
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                title = str(page.get("title", "")).strip()
                extract = clean_text(str(page.get("extract", "")))
                if title and title not in seen_titles and len(extract) >= 250:
                    seen_titles.add(title)
                    yielded += 1
                    yield title, extract
                    if yielded >= max_articles:
                        break
            time.sleep(0.5)


def _fetch_wikipedia_articles(lang: str, max_articles: int) -> list[str]:
    """Kompatibilitäts-Wrapper: lädt Wikipedia-Artikel über HF oder MediaWiki."""
    articles: list[str] = []
    config_name = f"20231101.{lang}"
    try:
        rows = _fetch_hf_rows("wikimedia/wikipedia", config_name, "train", max_rows=max_articles)
        for r in rows:
            title = str(r.get("title", "")).strip()
            body = clean_text(str(r.get("text", "")))
            if title and len(body) >= 200:
                articles.append(f"# {title}\n\n{body}")
        if articles:
            return articles
    except Exception:
        pass
    for title, body in _fetch_wikipedia_mediawiki(lang, max_articles):
        articles.append(f"# {title}\n\n{body}")
    return articles


def _build_oasst1_conversations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rekonstruiert saubere (User -> Assistant) Dialoge auf Deutsch & Englisch aus oasst1-Zeilen."""
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        mid = r.get("message_id")
        if mid and r.get("lang") in ("de", "en") and not r.get("deleted"):
            by_id[str(mid)] = r

    conversations: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()

    for r in by_id.values():
        if r.get("role") != "assistant":
            continue
        parent_id = r.get("parent_id")
        if not parent_id or str(parent_id) not in by_id:
            continue
        chain: list[dict[str, str]] = []
        cur: dict[str, Any] | None = r
        guard = 0
        while cur is not None and guard < 8:
            role = "user" if cur.get("role") == "prompter" else "assistant"
            txt = clean_text(str(cur.get("text", "")))
            if txt:
                chain.append({"role": role, "content": txt})
            pid = cur.get("parent_id")
            cur = by_id.get(str(pid)) if pid else None
            guard += 1
        chain.reverse()
        if len(chain) >= 2 and chain[0]["role"] == "user" and chain[-1]["role"] == "assistant":
            sig = text_sha256(chain[0]["content"][:120] + chain[-1]["content"][:120])
            if sig not in seen_pairs:
                seen_pairs.add(sig)
                sys_text = (
                    "Du bist AI_LM_TLV, ein hilfreicher 100 % lokaler KI-Assistent."
                    if r.get("lang") == "de"
                    else "You are AI_LM_TLV, a helpful 100% local AI assistant."
                )
                conversations.append({"messages": [{"role": "system", "content": sys_text}, *chain]})
    return conversations


def _resolve_workspace_root(workspace_root: Path | None) -> Path | None:
    candidates = [workspace_root, Path.cwd(), Path(__file__).resolve().parents[2]]
    for cand in candidates:
        if cand is None:
            continue
        resolved = cand.resolve()
        if (resolved / "tlv_ai").is_dir():
            return resolved
    return None


def _scan_workspace_for_sft(ws_root: Path) -> tuple[list[tuple[str, list[str]]], list[tuple[str, int, str, str]], list[tuple[str, str, int, str]]]:
    """Sammelt reale Verzeichnisse, Dateiausschnitte und Symbol-Definitionen aus dem Workspace."""
    dir_entries: list[tuple[str, list[str]]] = []
    target_dirs = ["."]
    for base in ("tlv_ai", "tests", "packaging", "scripts"):
        if (ws_root / base).is_dir():
            target_dirs.append(base)
    tlv_dir = ws_root / "tlv_ai"
    if tlv_dir.is_dir():
        for sub in sorted(tlv_dir.iterdir()):
            if sub.is_dir() and sub.name not in IGNORED_DIRS:
                target_dirs.append(f"tlv_ai/{sub.name}")

    for rel_dir in target_dirs:
        p = ws_root if rel_dir == "." else (ws_root / rel_dir)
        entries: list[str] = []
        for item in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if item.name in IGNORED_DIRS or item.name.startswith("."):
                continue
            entries.append(f"{item.name}/" if item.is_dir() else item.name)
            if len(entries) >= 24:
                break
        if entries:
            dir_entries.append((rel_dir, entries))

    file_snippets: list[tuple[str, int, str, str]] = []
    code_roots = [ws_root / "tlv_ai", ws_root / "tests", ws_root / "web" / "src"]
    extra_files = [ws_root / "pyproject.toml", ws_root / "README.md"]
    cand_files: list[Path] = [f for f in extra_files if f.is_file()]
    for r in code_roots:
        if r.is_dir():
            for fp in sorted(r.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in {".py", ".ts", ".tsx"} and not any(part in IGNORED_DIRS for part in fp.parts):
                    cand_files.append(fp)

    grep_hits: list[tuple[str, str, int, str]] = []
    sym_re = re.compile(r"^(class|def)\s+([A-Za-z_][A-Za-z0-9_]*)")

    for fp in cand_files:
        rel = fp.relative_to(ws_root).as_posix()
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        if not lines:
            continue
        # Kompakter Auszug (max. 24 Zeilen / ~700 Zeichen), damit der Turn < 1024 Tokens bleibt
        end_line = min(len(lines), 24)
        numbered: list[str] = []
        total_chars = 0
        for idx in range(1, end_line + 1):
            row_txt = f"{idx}: {lines[idx - 1][:120]}"
            if total_chars + len(row_txt) > 700 and numbered:
                end_line = idx - 1
                break
            numbered.append(row_txt)
            total_chars += len(row_txt) + 1
        first_doc = next((ln.strip().strip('"#/* ') for ln in lines[:6] if ln.strip()), rel)
        file_snippets.append((rel, end_line, "\n".join(numbered), first_doc[:140]))

        if fp.suffix == ".py" and rel.startswith("tlv_ai/"):
            for line_no, ln in enumerate(lines, start=1):
                m = sym_re.match(ln)
                if m:
                    pat = f"{m.group(1)} {m.group(2)}"
                    grep_hits.append((pat, rel, line_no, ln.strip()[:160]))

    return dir_entries, file_snippets, grep_hits


def _tool_result_msg(ok: bool, output: dict[str, Any] | None = None, error: str | None = None) -> dict[str, str]:
    payload = {"ok": ok, "output": output, "error": error} if ok else {"ok": False, "error": error}
    return {"role": "tool", "content": json.dumps(payload, ensure_ascii=False)}


def _generate_agent_tool_sft(
    max_samples: int = 120,
    *,
    workspace_root: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Erzeugt 400-600 vielfältige DE/EN Agent-Tool-Calling-SFT-Beispiele aus dem echten
    Workspace mit exakt demselben kompakten System-Prompt wie AgentEngine.
    """
    from tlv_ai.agent.prompts import build_system_prompt

    sys_agent = build_system_prompt("agent")
    ws_root = _resolve_workspace_root(workspace_root)

    dir_examples: list[dict[str, Any]] = []
    read_examples: list[dict[str, Any]] = []
    grep_examples: list[dict[str, Any]] = []
    multistep_examples: list[dict[str, Any]] = []
    action_examples: list[dict[str, Any]] = []
    negative_examples: list[dict[str, Any]] = []

    if ws_root is not None:
        dir_entries, file_snippets, grep_hits = _scan_workspace_for_sft(ws_root)
    else:
        dir_entries = [
            (".", ["pyproject.toml", "README.md", "tlv_ai/", "tests/", "packaging/"]),
            ("tlv_ai", ["agent/", "cli/", "core/", "data/", "inference/", "model/", "rag/", "server/", "storage/", "tokenizer/", "training/"]),
        ]
        file_snippets = [
            ("pyproject.toml", 8, '1: [project]\n2: name = "tlv-ai"\n3: version = "0.1.0"', "Projektkonfiguration"),
            ("tlv_ai/model/transformer.py", 12, "1: class TLVTransformer(nn.Module):\n2: ...", "Transformer-Implementierung"),
        ]
        grep_hits = [
            ("class RMSNorm", "tlv_ai/model/layers.py", 18, "class RMSNorm(nn.Module):"),
            ("def inject_lora", "tlv_ai/model/lora.py", 65, "def inject_lora(model, ...):"),
        ]

    # 1. Echte list_dir Beispiele (DE & EN Variationen)
    dir_prompts_de = [
        "Welche Dateien und Ordner liegen im Verzeichnis `{d}`?",
        "Liste bitte den Inhalt von `{d}` auf.",
        "Zeig mir, was im Ordner `{d}` liegt.",
        "Was befindet sich im Projektordner `{d}`?",
    ]
    dir_prompts_en = [
        "List all files and folders in `{d}`.",
        "What is inside the directory `{d}`?",
    ]
    for idx, (rel_dir, entries) in enumerate(dir_entries):
        shown = ", ".join(f"`{e}`" for e in entries[:10])
        more = f" (insgesamt {len(entries)} Einträge)" if len(entries) > 10 else ""
        for p_idx, tmpl in enumerate(dir_prompts_de + dir_prompts_en):
            if (idx + p_idx) % 2 == 1 and len(dir_entries) > 4:
                continue
            is_en = tmpl.startswith(("List", "What"))
            prompt = tmpl.format(d=rel_dir)
            thought = (
                f"I will list the contents of '{rel_dir}' using list_dir."
                if is_en
                else f"Ich liste das Verzeichnis '{rel_dir}' mit list_dir auf."
            )
            answer = (
                f"In `{rel_dir}` are {shown}."
                if is_en
                else f"Im Verzeichnis `{rel_dir}` befinden sich {shown}{more}."
            )
            dir_examples.append(
                {
                    "messages": [
                        {"role": "system", "content": sys_agent},
                        {"role": "user", "content": prompt},
                        {
                            "role": "assistant",
                            "thought": thought,
                            "tool_call": json.dumps({"name": "list_dir", "arguments": {"path": rel_dir}}, ensure_ascii=False),
                            "content": "",
                        },
                        _tool_result_msg(True, {"path": rel_dir, "entries": entries}),
                        {"role": "assistant", "content": answer},
                    ]
                }
            )

    # 2. Echte read_file Beispiele (DE & EN Variationen)
    read_prompts = [
        ("Lies bitte `{p}` (Zeilen 1 bis {end}) und fasse kurz zusammen, was dort steht.", False),
        ("Schau in die Datei `{p}` und erkläre den Anfang der Datei.", False),
        ("Was steht am Anfang von `{p}`?", False),
        ("Read the first {end} lines of `{p}` and summarize it briefly.", True),
    ]
    for f_idx, (rel_path, end_line, content_txt, summary) in enumerate(file_snippets[:45]):
        for p_idx, (tmpl, is_en) in enumerate(read_prompts):
            if f_idx >= 12 and (f_idx + p_idx) % 2 == 1:
                continue
            prompt = tmpl.format(p=rel_path, end=end_line)
            thought = (
                f"I will read lines 1-{end_line} of '{rel_path}' via read_file."
                if is_en
                else f"Ich öffne '{rel_path}' mit read_file (Zeilen 1..{end_line})."
            )
            answer = (
                f"`{rel_path}` (lines 1–{end_line}) starts with: {summary}."
                if is_en
                else f"Die Datei `{rel_path}` (Zeilen 1–{end_line}) beginnt mit: {summary}."
            )
            read_examples.append(
                {
                    "messages": [
                        {"role": "system", "content": sys_agent},
                        {"role": "user", "content": prompt},
                        {
                            "role": "assistant",
                            "thought": thought,
                            "tool_call": json.dumps(
                                {"name": "read_file", "arguments": {"path": rel_path, "start_line": 1, "end_line": end_line}},
                                ensure_ascii=False,
                            ),
                            "content": "",
                        },
                        _tool_result_msg(
                            True,
                            {"path": rel_path, "total_lines": end_line, "start_line": 1, "end_line": end_line, "content": content_txt},
                        ),
                        {"role": "assistant", "content": answer},
                    ]
                }
            )

    # 3. Echte grep_code Beispiele
    grep_prompts = [
        ("Wo im Projekt ist `{pat}` definiert?", False),
        ("Suche im Quellcode nach `{pat}`.", False),
        ("Find where `{pat}` is defined in the codebase.", True),
    ]
    for g_idx, (pat, fname, line_no, hit_txt) in enumerate(grep_hits[:45]):
        tmpl, is_en = grep_prompts[g_idx % len(grep_prompts)]
        thought = (
            f"I will search the codebase for '{pat}' with grep_code."
            if is_en
            else f"Ich durchsuche den Workspace per grep_code nach '{pat}'."
        )
        answer = (
            f"`{pat}` is defined in `{fname}` on line {line_no}: `{hit_txt}`."
            if is_en
            else f"`{pat}` ist in `{fname}` in Zeile {line_no} definiert (`{hit_txt}`)."
        )
        grep_examples.append(
            {
                "messages": [
                    {"role": "system", "content": sys_agent},
                    {"role": "user", "content": tmpl.format(pat=pat)},
                    {
                        "role": "assistant",
                        "thought": thought,
                        "tool_call": json.dumps({"name": "grep_code", "arguments": {"pattern": pat, "path": "tlv_ai"}}, ensure_ascii=False),
                        "content": "",
                    },
                    _tool_result_msg(True, {"pattern": pat, "matches": [{"file": fname, "line": line_no, "text": hit_txt}]}),
                    {"role": "assistant", "content": answer},
                ]
            }
        )

    # 4. Mehrstufige ReAct-Abläufe (list_dir -> read_file -> Antwort; grep_code -> read_file -> Antwort)
    snippet_by_path = {p: (end_l, txt, summ) for p, end_l, txt, summ in file_snippets}
    dir_map = dict(dir_entries)
    for rel_dir, entries in dir_entries:
        py_files = [e for e in entries if e.endswith(".py") and not e.startswith("__")]
        if not py_files:
            continue
        target_name = py_files[0]
        full_rel = target_name if rel_dir == "." else f"{rel_dir}/{target_name}"
        if full_rel not in snippet_by_path:
            continue
        end_l, txt, summ = snippet_by_path[full_rel]
        multistep_examples.append(
            {
                "messages": [
                    {"role": "system", "content": sys_agent},
                    {"role": "user", "content": f"Prüfe welche Dateien in `{rel_dir}` liegen und lies danach `{full_rel}`."},
                    {
                        "role": "assistant",
                        "thought": f"Zuerst liste ich den Ordner '{rel_dir}' mit list_dir auf.",
                        "tool_call": json.dumps({"name": "list_dir", "arguments": {"path": rel_dir}}, ensure_ascii=False),
                        "content": "",
                    },
                    _tool_result_msg(True, {"path": rel_dir, "entries": entries}),
                    {
                        "role": "assistant",
                        "thought": f"Jetzt lese ich `{full_rel}` mit read_file.",
                        "tool_call": json.dumps({"name": "read_file", "arguments": {"path": full_rel, "start_line": 1, "end_line": end_l}}, ensure_ascii=False),
                        "content": "",
                    },
                    _tool_result_msg(True, {"path": full_rel, "total_lines": end_l, "start_line": 1, "end_line": end_l, "content": txt}),
                    {
                        "role": "assistant",
                        "content": f"Im Ordner `{rel_dir}` liegen u. a. {', '.join(entries[:5])}. Die Datei `{full_rel}` beschreibt: {summ}.",
                    },
                ]
            }
        )

    for pat, fname, line_no, hit_txt in grep_hits[:25]:
        if fname not in snippet_by_path:
            continue
        end_l, txt, summ = snippet_by_path[fname]
        multistep_examples.append(
            {
                "messages": [
                    {"role": "system", "content": sys_agent},
                    {"role": "user", "content": f"Finde `{pat}` im Projekt und lies den Anfang der passenden Datei."},
                    {
                        "role": "assistant",
                        "thought": f"Ich suche zuerst per grep_code nach '{pat}'.",
                        "tool_call": json.dumps({"name": "grep_code", "arguments": {"pattern": pat, "path": "."}}, ensure_ascii=False),
                        "content": "",
                    },
                    _tool_result_msg(True, {"pattern": pat, "matches": [{"file": fname, "line": line_no, "text": hit_txt}]}),
                    {
                        "role": "assistant",
                        "thought": f"Ich öffne `{fname}`, um den Kontext zu lesen.",
                        "tool_call": json.dumps({"name": "read_file", "arguments": {"path": fname, "start_line": 1, "end_line": end_l}}, ensure_ascii=False),
                        "content": "",
                    },
                    _tool_result_msg(True, {"path": fname, "total_lines": end_l, "start_line": 1, "end_line": end_l, "content": txt}),
                    {
                        "role": "assistant",
                        "content": f"`{pat}` steht in `{fname}` (Zeile {line_no}). Die Datei enthält: {summ}.",
                    },
                ]
            }
        )

    # 5. Schreib-, Shell-, RAG- & Memory-Tools inkl. abgelehnter Freigaben
    action_specs = [
        (
            "Erstelle eine Datei notes.txt mit dem Inhalt 'Lokale KI aktiv'.",
            "Ich rufe write_file auf; der Nutzer kann den Schreibzugriff freigeben.",
            {"name": "write_file", "arguments": {"path": "notes.txt", "content": "Lokale KI aktiv\n"}},
            _tool_result_msg(True, {"path": "notes.txt", "bytes_written": 16}),
            "Die Datei `notes.txt` wurde erfolgreich erstellt.",
        ),
        (
            "Schreibe eine Notiz todo.md mit dem Text '- Benchmark prüfen'.",
            "Ich versuche todo.md mit write_file zu schreiben.",
            {"name": "write_file", "arguments": {"path": "todo.md", "content": "- Benchmark prüfen\n"}},
            _tool_result_msg(False, error="Tool 'write_file' wurde blockiert oder vom Nutzer abgelehnt."),
            "Der Schreibvorgang für `todo.md` wurde nicht freigegeben, daher habe ich nichts auf Disk verändert.",
        ),
        (
            "Ersetze in notes.txt den Text 'aktiv' durch 'bereit'.",
            "Ich schlage einen Patch über edit_file vor.",
            {"name": "edit_file", "arguments": {"path": "notes.txt", "target": "aktiv", "replacement": "bereit"}},
            _tool_result_msg(True, {"path": "notes.txt", "replaced": True}),
            "Die Ersetzung in `notes.txt` wurde erfolgreich durchgeführt.",
        ),
        (
            "Bearbeite config.txt und ändere port=8000 auf port=8080.",
            "Ich rufe edit_file auf (erfordert Nutzerfreigabe).",
            {"name": "edit_file", "arguments": {"path": "config.txt", "target": "port=8000", "replacement": "port=8080"}},
            _tool_result_msg(False, error="Tool 'edit_file' wurde blockiert oder vom Nutzer abgelehnt."),
            "Die Änderung an `config.txt` wurde vom Nutzer abgelehnt und nicht angewendet.",
        ),
        (
            "Führe die pytest-Testsuite aus.",
            "Ich starte pytest über run_command (erfordert Freigabe).",
            {"name": "run_command", "arguments": {"command": "uv run pytest -v"}},
            _tool_result_msg(True, {"command": "uv run pytest -v", "exit_code": 0, "stdout": "passed"}),
            "Die Tests sind erfolgreich mit Exit-Code 0 durchgelaufen.",
        ),
        (
            "Lösche temporäre Build-Artefakte per Shell-Befehl.",
            "Ich frage einen Shell-Befehl über run_command an.",
            {"name": "run_command", "arguments": {"command": "Remove-Item -Recurse -Force build"}},
            _tool_result_msg(False, error="Tool 'run_command' wurde blockiert oder vom Nutzer abgelehnt."),
            "Der Shell-Befehl wurde blockiert bzw. nicht freigegeben — es wurden keine Dateien gelöscht.",
        ),
        (
            "Suche in meinem lokalen RAG-Speicher nach RTX 4070 Optimierungen.",
            "Ich durchsuche das lokale Hybrid-RAG mit rag_search.",
            {"name": "rag_search", "arguments": {"query": "RTX 4070 VRAM bfloat16", "top_k": 3}},
            _tool_result_msg(True, {"query": "RTX 4070 VRAM bfloat16", "results": [{"title": "starter_pretrain.txt", "content": "Mit bfloat16 und Gradient Checkpointing bleibt das Training unter 8 GB VRAM."}]}),
            "Laut deiner lokalen Wissensdatenbank senken `bfloat16` und Gradient Checkpointing den VRAM-Bedarf deutlich unter 8 GB.",
        ),
        (
            "Search the local knowledge base for LoRA adapter merging.",
            "I will search the local RAG store with rag_search.",
            {"name": "rag_search", "arguments": {"query": "LoRA adapter merge", "top_k": 3}},
            _tool_result_msg(True, {"query": "LoRA adapter merge", "results": [{"title": "lora.py", "content": "LoRA deltas merge losslessly into base linear weights."}]}),
            "According to your local knowledge base, LoRA adapters can be merged losslessly into the base linear weights after training.",
        ),
        (
            "Merke dir dauerhaft, dass ich Python-Code mit Typannotationen bevorzuge.",
            "Ich speichere diese Nutzerpräferenz im Langzeitgedächtnis via save_memory.",
            {"name": "save_memory", "arguments": {"key": "Code-Stil", "content": "Python-Code mit Typannotationen bevorzugen.", "tags": ["python", "stil"]}},
            _tool_result_msg(True, {"saved": True}),
            "Gespeichert! Ich habe mir dauerhaft gemerkt, dass du Python-Code mit Typannotationen bevorzugst.",
        ),
    ]
    for repeat_idx in range(7):
        for q, th, tc, tr_msg, ans in action_specs:
            q_var = q if repeat_idx == 0 else f"{q} (Variante {repeat_idx})" if repeat_idx > 3 else q
            if repeat_idx in (1, 2, 3):
                q_var = q.replace("Bitte ", "").replace(".", "?") if repeat_idx == 1 else f"Kannst du mir helfen: {q}" if repeat_idx == 2 else q
            action_examples.append(
                {
                    "messages": [
                        {"role": "system", "content": sys_agent},
                        {"role": "user", "content": q_var},
                        {"role": "assistant", "thought": th, "tool_call": json.dumps(tc, ensure_ascii=False), "content": ""},
                        tr_msg,
                        {"role": "assistant", "content": ans},
                    ]
                }
            )

    # 6. Negative Beispiele im Agent-Modus OHNE Tool-Call (keine Überlappung mit Held-out-Benchmark!)
    no_tool_pairs = [
        ("Hallo! Wie geht es dir?", "Hallo! Mir geht es gut, danke. Ich laufe 100 % lokal auf deinem Rechner — wie kann ich helfen?"),
        ("Wer bist du?", "Ich bin AI_LM_TLV, dein lokal laufender KI-Assistent für Chat, Code und lokale Workspace-Aufgaben."),
        ("Läufst du komplett offline?", "Ja, alle Gewichte, Tokenisierung und Werkzeuge laufen lokal auf deiner Hardware ohne Cloud-API."),
        ("Erkläre kurz den Unterschied zwischen RAM und VRAM.", "RAM ist der Hauptspeicher für CPU und Betriebssystem; VRAM ist der schnelle Grafikspeicher direkt auf der GPU für Modellgewichte und Aktivierungen."),
        ("Was ist Byte-Pair-Encoding (BPE)?", "BPE ist ein Subword-Tokenisierungsverfahren, das häufige Byte- bzw. Zeichenpaare schrittweise zu neuen Tokens zusammenfasst."),
        ("Wofür steht RMSNorm?", "RMSNorm normiert einen Vektor über das quadratische Mittel ohne Subtraktion des Mittelwerts, was Rechenzeit spart."),
        ("Was macht Grouped-Query Attention (GQA)?", "Bei GQA teilen sich mehrere Query-Heads gemeinsame Key- und Value-Heads, wodurch der KV-Cache erheblich kleiner wird."),
        ("Wie funktioniert Gradient Accumulation?", "Gradient Accumulation summiert Gradienten über mehrere kleine Micro-Batches auf, bevor der Optimizer ein gemeinsames Update ausführt."),
        ("Was bedeutet Perplexity bei Sprachmodellen?", "Perplexity entspricht exp(Loss) und zeigt an, wie unsicher das Modell beim Vorhersagen des nächsten Tokens ist — niedriger ist besser."),
        ("Was ist der Unterschied zwischen List und Set in Python?", "Eine `list` ist geordnet und erlaubt Duplikate; ein `set` ist ungeordnet, speichert jedes Element nur einmal und bietet O(1)-Mitgliedschaftstests."),
        ("Schreibe eine Python-Funktion zum Umkehren eines Strings.", "```python\ndef reverse_text(s: str) -> str:\n    return s[::-1]\n```"),
        ("Write a Python function to compute the greatest common divisor.", "```python\ndef gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```"),
        ("What is LoRA fine-tuning?", "LoRA freezes the base weights and trains small low-rank matrices A and B per linear layer, drastically cutting trainable parameters and memory."),
        ("How does cosine learning rate decay work?", "Cosine decay starts with a linear warmup and then lowers the learning rate smoothly along a cosine curve down to a minimum value."),
        ("Wann sollte ich ein Werkzeug aufrufen und wann direkt antworten?", "Ich rufe nur dann ein Werkzeug auf, wenn lokale Dateien, Code-Suche, Shell-Befehle oder das RAG-Gedächtnis benötigt werden; allgemeine Fragen beantworte ich direkt."),
        ("Nenne drei Vorteile von JSONL gegenüber einer großen JSON-Liste.", "JSONL lässt sich zeilenweise streamen, leicht anhängen und verbraucht beim Verarbeiten großer Datensätze kaum Arbeitsspeicher."),
    ]
    for rep in range(7):
        for q, a in no_tool_pairs:
            q_text = q if rep == 0 else f"Kurze Frage: {q}" if rep == 1 else f"Bitte erkläre mir: {q}" if rep == 2 else q
            negative_examples.append(
                {
                    "messages": [
                        {"role": "system", "content": sys_agent},
                        {"role": "user", "content": q_text},
                        {"role": "assistant", "content": a},
                    ]
                }
            )

    # Ausgewogen zusammenführen (auch bei kleinem max_samples alle Kategorien vertreten)
    buckets = [dir_examples, read_examples, grep_examples, multistep_examples, action_examples, negative_examples]
    rng = random.Random(42)
    for b in buckets:
        rng.shuffle(b)

    interleaved: list[dict[str, Any]] = []
    max_len_bucket = max((len(b) for b in buckets), default=0)
    for i in range(max_len_bucket):
        for b in buckets:
            if i < len(b):
                interleaved.append(b[i])
                if len(interleaved) >= max_samples:
                    return interleaved
    return interleaved[:max_samples]


def _cleanup_old_corpus_files(
    out_dir: Path,
    db: Database | None,
    patterns: list[str],
    keep_paths: set[Path],
) -> int:
    """Entfernt veraltete kleinere Dateien desselben Korpus-Pakets und zugehörige DB-Einträge."""
    keep_resolved = {p.resolve() for p in keep_paths}
    removed_paths: set[str] = set()
    removed_count = 0

    for pat in patterns:
        for old_file in out_dir.glob(pat):
            if old_file.is_file() and old_file.resolve() not in keep_resolved:
                removed_paths.add(str(old_file.resolve()))
                removed_paths.add(str(old_file))
                old_file.unlink(missing_ok=True)
                removed_count += 1

    if db is not None and removed_paths:
        for ds in db.list_datasets():
            sp = ds.get("stored_path", "")
            sp_res = str(Path(sp).resolve()) if sp else ""
            if sp in removed_paths or sp_res in removed_paths:
                db.delete_dataset(ds["id"])
    return removed_count


def fetch_open_corpus(
    pack_id: str,
    *,
    raw_dir: Path,
    db: Database | None = None,
    max_samples: int | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    replace_existing: bool = True,
) -> dict[str, Any]:
    """Lädt einen freien offenen Datensatz lokal (Parquet-Hauptweg + /rows-Fallback) und registriert ihn."""
    if pack_id not in CATALOG_BY_ID:
        raise ValueError(f"Unbekanntes Korpus-Paket '{pack_id}'. Verfügbar: {list(CATALOG_BY_ID.keys())}")

    meta = CATALOG_BY_ID[pack_id]
    n_samples = int(max_samples or meta["default_samples"])
    n_samples = max(10, min(n_samples, int(meta["max_samples"])))

    out_dir = raw_dir / "corpora"
    out_dir.mkdir(parents=True, exist_ok=True)
    registered: list[dict[str, Any]] = []

    if pack_id == "fineweb_de":
        row_iter, method, missing_offsets = _iter_hf_dataset_rows(
            "HuggingFaceFW/fineweb-2",
            "deu_Latn",
            "train",
            max_rows=n_samples,
            columns=["text"],
            progress_cb=progress_cb,
            work_dir=out_dir,
            stem="fineweb2_de",
        )
        tmp_path = out_dir / "fineweb2_de.tmp"
        count = 0
        char_count = 0
        head_parts: list[str] = []
        head_len = 0
        with tmp_path.open("w", encoding="utf-8") as f:
            for r in row_iter:
                txt = clean_text(str(r.get("text", "")))
                if len(txt) < 120:
                    continue
                if count > 0:
                    f.write("\n\n")
                    char_count += 2
                f.write(txt)
                count += 1
                char_count += len(txt)
                if head_len < 20000:
                    head_parts.append(txt[: 20000 - head_len])
                    head_len += len(txt)

        out_path = out_dir / f"fineweb2_de_{count}.txt"
        tmp_path.replace(out_path)
        if replace_existing:
            _cleanup_old_corpus_files(out_dir, db, ["fineweb2_de_*.txt"], {out_path})

        byte_size = out_path.stat().st_size
        if db is not None:
            registered.append(
                db.add_dataset(
                    name=f"FineWeb-2 Deutsch ({count} Artikel)",
                    kind="pretrain",
                    source_path="hf://HuggingFaceFW/fineweb-2/deu_Latn",
                    stored_path=str(out_path),
                    file_count=count,
                    byte_size=byte_size,
                    char_count=char_count,
                    sha256=text_sha256("".join(head_parts)[:20000]),
                    tags=meta["tags"],
                )
            )
        return {
            "pack_id": pack_id,
            "samples": count,
            "path": str(out_path),
            "bytes": byte_size,
            "method": method,
            "missing_pages": len(missing_offsets),
            "missing_offsets": missing_offsets,
            "datasets": registered,
        }

    if pack_id in ("wiki_de", "wiki_en"):
        lang = "de" if pack_id == "wiki_de" else "en"
        row_iter, method, missing_offsets = _iter_hf_dataset_rows(
            "wikimedia/wikipedia",
            f"20231101.{lang}",
            "train",
            max_rows=n_samples,
            columns=["title", "text"],
            progress_cb=progress_cb,
            work_dir=out_dir,
            stem=f"wikipedia_{lang}",
        )
        tmp_path = out_dir / f"wikipedia_{lang}.tmp"
        count = 0
        char_count = 0
        head_parts: list[str] = []
        head_len = 0
        with tmp_path.open("w", encoding="utf-8") as f:
            for r in row_iter:
                title = str(r.get("title", "")).strip()
                body = clean_text(str(r.get("text", "")))
                if not title or len(body) < 200:
                    continue
                article = f"# {title}\n\n{body}"
                if count > 0:
                    f.write("\n\n")
                    char_count += 2
                f.write(article)
                count += 1
                char_count += len(article)
                if head_len < 20000:
                    head_parts.append(article[: 20000 - head_len])
                    head_len += len(article)

            if count == 0:
                method = "mediawiki"
                for title, body in _fetch_wikipedia_mediawiki(lang, n_samples):
                    article = f"# {title}\n\n{body}"
                    if count > 0:
                        f.write("\n\n")
                        char_count += 2
                    f.write(article)
                    count += 1
                    char_count += len(article)
                    if head_len < 20000:
                        head_parts.append(article[: 20000 - head_len])
                        head_len += len(article)

        out_path = out_dir / f"wikipedia_{lang}_{count}.txt"
        tmp_path.replace(out_path)
        if replace_existing:
            _cleanup_old_corpus_files(out_dir, db, [f"wikipedia_{lang}_*.txt"], {out_path})

        byte_size = out_path.stat().st_size
        if db is not None:
            registered.append(
                db.add_dataset(
                    name=f"Wikipedia {lang.upper()} ({count} Artikel)",
                    kind="pretrain",
                    source_path=f"https://{lang}.wikipedia.org",
                    stored_path=str(out_path),
                    file_count=count,
                    byte_size=byte_size,
                    char_count=char_count,
                    sha256=text_sha256("".join(head_parts)[:20000]),
                    tags=meta["tags"],
                )
            )
        return {
            "pack_id": pack_id,
            "samples": count,
            "path": str(out_path),
            "bytes": byte_size,
            "method": method,
            "missing_pages": len(missing_offsets),
            "missing_offsets": missing_offsets,
            "datasets": registered,
        }

    if pack_id == "python_code":
        row_iter, method, missing_offsets = _iter_hf_dataset_rows(
            "iamtarun/python_code_instructions_18k_alpaca",
            "default",
            "train",
            max_rows=n_samples,
            columns=["instruction", "input", "output"],
            progress_cb=progress_cb,
            work_dir=out_dir,
            stem="python_code",
        )
        tmp_sft = out_dir / "python_code_sft.tmp"
        tmp_pt = out_dir / "python_code_pretrain.tmp"
        count = 0
        pt_chars = 0
        pt_head: list[str] = []
        pt_head_len = 0
        with tmp_sft.open("w", encoding="utf-8") as fsft, tmp_pt.open("w", encoding="utf-8") as fpt:
            for r in row_iter:
                instr = clean_text(str(r.get("instruction", "")))
                inp = clean_text(str(r.get("input", "")))
                out = clean_text(str(r.get("output", "")))
                if not instr or not out:
                    continue
                user_txt = f"{instr}\n\n{inp}" if inp else instr
                rec = {
                    "messages": [
                        {"role": "system", "content": "You are AI_LM_TLV, a precise local Python coding assistant."},
                        {"role": "user", "content": user_txt},
                        {"role": "assistant", "content": f"```python\n{out}\n```" if "```" not in out else out},
                    ]
                }
                fsft.write(json.dumps(rec, ensure_ascii=False) + "\n")
                block = f"# Task: {user_txt}\n{out}"
                if count > 0:
                    fpt.write("\n\n")
                    pt_chars += 2
                fpt.write(block)
                pt_chars += len(block)
                if pt_head_len < 10000:
                    pt_head.append(block[: 10000 - pt_head_len])
                    pt_head_len += len(block)
                count += 1

        sft_path = out_dir / f"python_code_sft_{count}.jsonl"
        pt_path = out_dir / f"python_code_pretrain_{count}.txt"
        tmp_sft.replace(sft_path)
        tmp_pt.replace(pt_path)
        if replace_existing:
            _cleanup_old_corpus_files(
                out_dir,
                db,
                ["python_code_sft_*.jsonl", "python_code_pretrain_*.txt"],
                {sft_path, pt_path},
            )

        sha = text_sha256("".join(pt_head)[:10000])
        if db is not None:
            registered.append(
                db.add_dataset(
                    name=f"Python Code SFT ({count} Beispiele)",
                    kind="sft",
                    source_path="hf://iamtarun/python_code_instructions_18k_alpaca",
                    stored_path=str(sft_path),
                    file_count=1,
                    byte_size=sft_path.stat().st_size,
                    char_count=sft_path.stat().st_size,
                    sha256=sha,
                    tags=["code", "python", "sft"],
                )
            )
            registered.append(
                db.add_dataset(
                    name=f"Python Code Korpus ({count} Snippets)",
                    kind="pretrain",
                    source_path="hf://iamtarun/python_code_instructions_18k_alpaca",
                    stored_path=str(pt_path),
                    file_count=1,
                    byte_size=pt_path.stat().st_size,
                    char_count=pt_chars,
                    sha256=sha,
                    tags=["code", "python", "pretrain"],
                )
            )
        return {
            "pack_id": pack_id,
            "samples": count,
            "path": str(sft_path),
            "pretrain_path": str(pt_path),
            "bytes": sft_path.stat().st_size + pt_path.stat().st_size,
            "method": method,
            "missing_pages": len(missing_offsets),
            "missing_offsets": missing_offsets,
            "datasets": registered,
        }

    if pack_id == "oasst1_chat":
        row_iter, method, missing_offsets = _iter_hf_dataset_rows(
            "OpenAssistant/oasst1",
            "default",
            "train",
            max_rows=n_samples,
            columns=["message_id", "parent_id", "text", "role", "lang", "deleted"],
            progress_cb=progress_cb,
            work_dir=out_dir,
            stem="oasst1",
        )
        filtered_rows = [
            r
            for r in row_iter
            if r.get("message_id") and r.get("lang") in ("de", "en") and not r.get("deleted")
        ]
        convs = _build_oasst1_conversations(filtered_rows)
        sft_path = out_dir / f"oasst1_de_en_sft_{len(convs)}.jsonl"
        tmp_path = out_dir / "oasst1_de_en_sft.tmp"
        with tmp_path.open("w", encoding="utf-8") as f:
            for c in convs:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        tmp_path.replace(sft_path)
        if replace_existing:
            _cleanup_old_corpus_files(out_dir, db, ["oasst1_de_en_sft_*.jsonl"], {sft_path})

        if db is not None and convs:
            registered.append(
                db.add_dataset(
                    name=f"OpenAssistant DE/EN Dialoge ({len(convs)} Chats)",
                    kind="sft",
                    source_path="hf://OpenAssistant/oasst1",
                    stored_path=str(sft_path),
                    file_count=1,
                    byte_size=sft_path.stat().st_size,
                    char_count=sft_path.stat().st_size,
                    sha256=text_sha256(sft_path.read_text(encoding="utf-8")[:10000]),
                    tags=meta["tags"],
                )
            )
        return {
            "pack_id": pack_id,
            "samples": len(convs),
            "path": str(sft_path),
            "bytes": sft_path.stat().st_size,
            "method": method,
            "missing_pages": len(missing_offsets),
            "missing_offsets": missing_offsets,
            "datasets": registered,
        }

    if pack_id == "agent_tools_de":
        examples = _generate_agent_tool_sft(max_samples=n_samples)
        if progress_cb:
            progress_cb(len(examples), max(1, len(examples)))
        sft_path = out_dir / f"agent_tools_de_sft_{len(examples)}.jsonl"
        tmp_path = out_dir / "agent_tools_de_sft.tmp"
        with tmp_path.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        tmp_path.replace(sft_path)
        if replace_existing:
            _cleanup_old_corpus_files(out_dir, db, ["agent_tools_de_sft_*.jsonl"], {sft_path})

        if db is not None:
            registered.append(
                db.add_dataset(
                    name=f"Agent Tool-Calling & DE/EN Chat ({len(examples)} Beispiele)",
                    kind="sft",
                    source_path="local://agent_tools_generator",
                    stored_path=str(sft_path),
                    file_count=1,
                    byte_size=sft_path.stat().st_size,
                    char_count=sft_path.stat().st_size,
                    sha256=text_sha256(sft_path.read_text(encoding="utf-8")[:10000]),
                    tags=meta["tags"],
                )
            )
        return {
            "pack_id": pack_id,
            "samples": len(examples),
            "path": str(sft_path),
            "bytes": sft_path.stat().st_size,
            "method": "local",
            "missing_pages": 0,
            "missing_offsets": [],
            "datasets": registered,
        }

    raise ValueError(f"Nicht implementiertes Paket: {pack_id}")
