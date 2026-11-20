"""Tests für die lokalen FastAPI REST-Endpunkte."""

from pathlib import Path

from fastapi.testclient import TestClient

from tlv_ai.server import create_app


def test_server_core_endpoints(tmp_path: Path) -> None:
    app = create_app(root=tmp_path)
    client = TestClient(app)

    # Health & Hardware
    assert client.get("/api/health").json()["ok"] is True
    hw = client.get("/api/hardware").json()
    assert "nano" in hw["presets"]
    assert "hardware" in hw

    # Settings aktualisieren
    upd = client.patch("/api/settings", json={"system_prompt": "Test-Prompt"}).json()
    assert upd["system_prompt"] == "Test-Prompt"

    # Bootstrap -> Tokenizer trainieren -> Inspect -> Shards bauen
    r_boot = client.post("/api/datasets/bootstrap")
    assert r_boot.status_code == 200
    assert len(client.get("/api/datasets").json()) >= 3

    r_tok = client.post("/api/tokenizer/train", json={"name": "api_bpe", "vocab_size": 450})
    assert r_tok.status_code == 200
    assert r_tok.json()["vocab_size"] >= 300

    r_insp = client.post("/api/tokenizer/inspect", json={"text": "Hallo <|tool_call|> Welt"})
    assert r_insp.status_code == 200
    assert any(t["is_special"] for t in r_insp.json()["tokens"])

    r_sh = client.post("/api/datasets/build-shards", json={"shard_name": "api_default"})
    assert r_sh.status_code == 200
    assert r_sh.json()["total_train_tokens"] > 50

    # RAG Index & Suche
    r_rag = client.post(
        "/api/rag/index-text",
        json={"collection": "notizen", "title": "gpu.md", "content": "RTX 4070 hat 8 GB VRAM und BF16."},
    )
    assert r_rag.status_code == 200
    r_search = client.post("/api/rag/search", json={"query": "RTX 4070 VRAM", "collection": "notizen"})
    assert r_search.status_code == 200
    assert len(r_search.json()["results"]) == 1

    # Direkter Slash-Command über /api/chat (funktioniert auch vor dem ersten Modell-Training)
    r_chat = client.post("/api/chat", json={"message": "/rag RTX 4070", "mode": "agent"})
    assert r_chat.status_code == 200
    assert "rag_search" in r_chat.json()["message"]["content"]

    # Korpus-Katalog & lokaler Agent-SFT-Generator + Kombi-Import (Training + RAG)
    cat = client.get("/api/datasets/catalog").json()
    assert any(c["id"] == "fineweb_de" for c in cat)
    r_agent_sft = client.post("/api/datasets/fetch-corpus", json={"pack_id": "agent_tools_de", "max_samples": 30})
    assert r_agent_sft.status_code == 200 and r_agent_sft.json()["samples"] >= 20

    sample_note = tmp_path / "meine_notiz.md"
    sample_note.write_text("# Projektnotiz\nDie lokale RTX 4070 trainiert AI_LM_TLV offline.\n", encoding="utf-8")
    r_imp = client.post(
        "/api/datasets/import-path",
        json={"path": str(sample_note), "kind": "pretrain", "also_index_rag": True, "rag_collection": "kombi"},
    )
    assert r_imp.status_code == 200
    assert r_imp.json()["rag_result"]["files_indexed"] == 1

    # DPO-Paar speichern
    r_dpo = client.post(
        "/api/dpo/pairs",
        json={"prompt": "Frage", "chosen": "Gute Antwort", "rejected": "Schlechte Antwort"},
    )
    assert r_dpo.status_code == 200
    assert len(client.get("/api/dpo/pairs").json()) == 1

    # Multi-Turn WebSocket-Chat (prüft Single-Reader/Writer ohne Hänger)
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({"type": "send", "message": "/rag RTX 4070", "mode": "agent"})
        conv_id = None
        while True:
            ev = ws.receive_json()
            if ev["type"] == "conversation_created":
                conv_id = ev["conversation"]["id"]
            if ev["type"] == "done":
                assert "rag_search" in ev["message"]["content"]
                break
        assert conv_id is not None

        ws.send_json({"type": "send", "conversation_id": conv_id, "message": "/ls .", "mode": "agent"})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "done":
                assert "list_dir" in ev["message"]["content"]
                break
