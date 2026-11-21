"""End-to-End-Test der Desktop-App (offscreen): Daten → Tokenizer → Shards → Training → Chat."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from tlv_ai import services  # noqa: E402
from tlv_ai.core.state import create_app_state  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    from tlv_ai.desktop.theme import apply_theme

    apply_theme(app)  # type: ignore[arg-type]
    return app  # type: ignore[return-value]


def wait_until(app: QApplication, cond: Callable[[], bool], timeout: float = 180.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError("Zeitüberschreitung beim Warten auf die UI")


def test_desktop_end_to_end(qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tlv_ai.desktop.main_window import MainWindow

    state = create_app_state(root=tmp_path)
    win = MainWindow(state)
    # Modale Dialoge im Test nie blockieren lassen
    monkeypatch.setattr(win.ctx, "error", lambda msg, title="Fehler": pytest.fail(f"UI-Fehler: {msg}"))
    win.show()

    # Alle Ansichten lassen sich ohne Daten öffnen
    for key in ("chat", "general", "agent", "models", "training", "data", "memory", "chat"):
        win.show_view(key)
        qapp.processEvents()

    # Daten-Pipeline über die Service-Schicht
    services.bootstrap_datasets(state)
    tok = services.train_tokenizer(state, name="desk_bpe", vocab_size=400)
    assert Path(tok["path"]).exists()
    insp = services.inspect_tokenizer(state, "Hallo <|tool_call|> Welt")
    assert insp["token_count"] > 0
    manifest = services.build_shards(state, shard_name="desk")
    assert manifest["total_train_tokens"] > 50
    win.ctx.signals.data_changed.emit()

    # Daten-Ansicht zeigt alles an
    data_view = win.views["data"]
    data_view.refresh()
    assert data_view.ds_table.rowCount() >= 3
    assert data_view.shard_table.rowCount() == 1
    data_view.insp_input.setPlainText("def main(): pass")
    data_view.inspect()
    assert "Tokens" in data_view.insp_stats.text()

    # Mini-Pre-Training über die Training-Ansicht starten
    tv = win.views["training"]
    win.show_view("training")
    tv._set_stage("pretrain")
    tv.preset.setCurrentIndex(tv.preset.findData("nano"))
    tv.steps.setValue(3)
    tv.seq_len.setValue(64)
    tv.batch.setValue(2)
    tv.accum.setValue(1)
    tv.out_name.setText("desk-nano")
    tv.start()
    assert state.trainer.is_running or state.db.list_checkpoints()
    wait_until(qapp, lambda: not state.trainer.is_running and bool(state.db.list_checkpoints()), timeout=600)
    wait_until(qapp, lambda: tv.start_btn.isEnabled())
    assert tv.chart.train.count() >= 1
    ckpt = state.db.list_checkpoints()[0]

    # Modell über die Modelle-Ansicht laden
    mv = win.views["models"]
    win.show_view("models")
    mv.table.selectRow(0)
    mv.load_selected()
    wait_until(qapp, lambda: state.runtime.status().get("loaded") is True)
    assert state.runtime.checkpoint_id == ckpt["id"]

    # Chat: Antwort wird gestreamt und gespeichert
    cv = win.views["chat"]
    win.show_view("chat")
    state.config_manager.update({"sampling": {"max_new_tokens": 16}})
    cv.set_mode("chat")
    cv.composer.memory.setChecked(False)
    assert cv.composer.model.currentData() == ckpt["id"]
    cv.input.setPlainText("Hallo!")
    cv.send()
    assert cv.generating
    wait_until(qapp, lambda: not cv.generating, timeout=120)
    assert cv.conv_id is not None
    conv = state.db.get_conversation(cv.conv_id)
    assert [m["role"] for m in conv["messages"]][-2:] == ["user", "assistant"]
    ids = [win.sidebar.list.item(i).data(256) for i in range(win.sidebar.list.count())]
    assert cv.conv_id in ids  # neuer Chat erscheint links im Verlauf

    # Agent-Freigabe-Dialog lässt sich aufbauen
    from tlv_ai.desktop.views.chat_view import ApprovalDialog

    dlg = ApprovalDialog({"call_id": "x", "name": "write_file", "category": "write", "arguments": {"path": "a.txt"}, "preview": "Schreibe a.txt", "diff": "+neu\n-alt"}, win)
    assert dlg.yesButton.text() == "Zulassen"

    # Gedächtnis-Seite: Text aufnehmen & suchen
    rv = win.views["memory"]
    win.show_view("memory")
    rv.idx_coll.setText("notizen")
    rv.txt_title.setText("gpu.md")
    rv.txt_body.setPlainText("Die RTX 4070 hat 8 GB VRAM.")
    rv.index_text()
    rv.q.setText("RTX 4070 VRAM")
    rv.search()
    assert "gpu.md" in rv.results.toHtml()

    win.close()
