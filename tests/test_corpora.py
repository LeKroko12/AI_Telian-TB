"""Tests für den Parquet-Korpus-Downloader, sequenziellen /rows-Fallback und Datei-Ersetzung."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from tlv_ai.data import corpora
from tlv_ai.storage.db import Database


def _make_parquet_bytes(rows: list[dict]) -> bytes:
    table = pa.Table.from_pylist(rows)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def test_parquet_fetch_path(tmp_path: Path, monkeypatch) -> None:
    parquet_bytes = _make_parquet_bytes(
        [
            {"text": "Dies ist ein langer deutscher FineWeb-2 Beispielartikel für das Training unserer lokalen KI. " * 3},
            {"text": "Noch ein zweiter hochwertiger deutscher Wissenstext über Transformer-Modelle und Byte-Level BPE. " * 3},
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/parquet":
            return httpx.Response(
                200,
                json={
                    "parquet_files": [
                        {
                            "dataset": "HuggingFaceFW/fineweb-2",
                            "config": "deu_Latn",
                            "split": "train",
                            "url": "https://mock.local/shard0.parquet",
                        }
                    ]
                },
            )
        if str(request.url) == "https://mock.local/shard0.parquet":
            return httpx.Response(200, content=parquet_bytes)
        return httpx.Response(404)

    real_client = httpx.Client

    def mock_client_factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(corpora.httpx, "Client", mock_client_factory)

    db = Database(tmp_path / "db.sqlite")
    res = corpora.fetch_open_corpus("fineweb_de", raw_dir=tmp_path / "raw", db=db, max_samples=10)
    assert res["method"] == "parquet"
    assert res["missing_pages"] == 0
    assert res["samples"] == 2
    assert Path(res["path"]).exists()
    assert len(db.list_datasets(kind="pretrain")) == 1


def test_rows_fallback_retry_after_and_partial_resume(tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []
    state = {"fail_offset_100": True, "rate_limit_0_done": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rows":
            off = int(request.url.params["offset"])
            calls.append(off)
            if off == 0 and not state["rate_limit_0_done"]:
                state["rate_limit_0_done"] = True
                return httpx.Response(429, headers={"Retry-After": "0"})
            if off == 100 and state["fail_offset_100"]:
                return httpx.Response(503, headers={"Retry-After": "0"})
            batch = [
                {"row": {"text": f"Artikel {off + i}: Längerer deutschsprachiger Testtext für den Korpus-Downloader." * 3}}
                for i in range(100)
            ]
            return httpx.Response(200, json={"rows": batch})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    partial = tmp_path / "dl.rows.partial"
    progress = tmp_path / "dl.progress.json"
    missing_first: list[int] = []

    rows_1 = corpora._fetch_hf_rows(
        "HuggingFaceFW/fineweb-2",
        "deu_Latn",
        "train",
        max_rows=200,
        request_delay=0.0,
        max_retries=2,
        partial_path=partial,
        progress_path=progress,
        missing_offsets_out=missing_first,
        client=client,
    )
    assert len(rows_1) == 100
    assert missing_first == [100]
    assert partial.exists() and progress.exists()

    # Jetzt ohne Offset 0 erneut abholen -> muss bei Offset 100 nahtlos fortsetzen
    calls.clear()
    state["fail_offset_100"] = False
    missing_second: list[int] = []
    rows_2 = corpora._fetch_hf_rows(
        "HuggingFaceFW/fineweb-2",
        "deu_Latn",
        "train",
        max_rows=200,
        request_delay=0.0,
        max_retries=2,
        partial_path=partial,
        progress_path=progress,
        missing_offsets_out=missing_second,
        client=client,
    )
    assert calls == [100]
    assert missing_second == []
    assert len(rows_2) == 200
    assert not partial.exists() and not progress.exists()


def test_replace_existing_cleans_old_corpus_files(tmp_path: Path) -> None:
    db = Database(tmp_path / "db.sqlite")
    corp_dir = tmp_path / "raw" / "corpora"
    corp_dir.mkdir(parents=True)
    old_file = corp_dir / "agent_tools_de_sft_10.jsonl"
    old_file.write_text('{"messages": []}\n', encoding="utf-8")
    db.add_dataset(
        name="Alte Agent-Suite",
        kind="sft",
        source_path="local://old",
        stored_path=str(old_file),
    )

    res = corpora.fetch_open_corpus(
        "agent_tools_de",
        raw_dir=tmp_path / "raw",
        db=db,
        max_samples=40,
        replace_existing=True,
    )
    assert res["method"] == "local"
    assert not old_file.exists()
    assert Path(res["path"]).exists()
    sft_rows = db.list_datasets(kind="sft")
    assert len(sft_rows) == 1
    assert Path(sft_rows[0]["stored_path"]) == Path(res["path"])
