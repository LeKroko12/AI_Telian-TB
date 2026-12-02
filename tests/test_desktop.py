"""Tests der Desktop-App (offscreen): End-to-End-Ablauf sowie Regressionstests für Tabs, Formulare, Chat & Training."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tlv_ai import services  # noqa: E402
from tlv_ai.core.state import create_app_state  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    from tlv_ai.desktop.theme import apply_theme

    apply_theme(app)  # type: ignore[arg-type]
    return app  # type: ignore[return-value]


@pytest.fixture
def qt_errors(monkeypatch: pytest.MonkeyPatch) -> list[BaseException]:
    """Sammelt Ausnahmen aus Qt-Slots (PySide6 meldet sie über ``sys.excepthook`` statt sie weiterzureichen)."""
    errors: list[BaseException] = []
    monkeypatch.setattr(sys, "excepthook", lambda _t, exc, _tb: errors.append(exc))
    return errors


@pytest.fixture
def ui_errors() -> list[str]:
    return []


@pytest.fixture
def window(qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ui_errors: list[str]) -> Iterator[Any]:
    from tlv_ai.desktop.main_window import MainWindow

    win = MainWindow(create_app_state(root=tmp_path))
    # Modale Dialoge im Test nie blockieren lassen; Fehlermeldungen sammeln statt anzeigen
    monkeypatch.setattr(win.ctx, "error", lambda msg, title="Fehler": ui_errors.append(msg))
    monkeypatch.setattr(win.ctx, "confirm", lambda *_a, **_k: True)
    win.show()
    yield win
    win.close()


def wait_until(app: QApplication, cond: Callable[[], bool], timeout: float = 180.0, errors: list[str] | None = None) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if errors:
            raise AssertionError(f"UI-Fehler: {errors}")
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError("Zeitüberschreitung beim Warten auf die UI")


def _row_of(table: Any, obj_id: str) -> int:
    return next(i for i in range(table.rowCount()) if table.row_obj(i)["id"] == obj_id)


# --- Regressionstests ohne Training ---
def test_segmented_tabs_switch_on_click(window: Any, qapp: QApplication, qt_errors: list[BaseException]) -> None:
    """Klick auf jeden Tab darf nicht abstürzen (früher: itemClicked(True) überschrieb lambda-Defaults)."""
    from tlv_ai.desktop.views.training_view import STAGES, VISIBLE

    for view_key, routes in (("data", ["datasets", "catalog", "tokenizer", "shards"]), ("memory", ["collections", "search", "notes"])):
        view = window.views[view_key]
        window.show_view(view_key)
        for route in routes[1:] + routes[:1]:
            view.seg.items[route].click()
            qapp.processEvents()
            assert view.seg.currentRouteKey() == route
            assert view.stack.currentWidget() is view._tabs[route]

    tv = window.views["training"]
    window.show_view("training")
    for key, _label in STAGES[1:] + STAGES[:1]:
        tv.seg.items[key].click()
        qapp.processEvents()
        assert tv.stage == key
        assert {k for k, row in tv.rows.items() if not row.isHidden()} == VISIBLE[key]
        # Wertebereiche passen zur jeweiligen Trainings-Konfiguration
        tv.steps.setValue(10**7)
        tv.lora_rank.setValue(10**4)
        tv.lr.setValue(1.0)
        if key == "dpo":
            assert not tv.rows["dpo_force"].isHidden()
            assert (tv.steps.value(), tv.lora_rank.value(), tv.lr.value()) == (50_000, 64, 0.01)
        else:
            assert tv.rows["dpo_force"].isHidden()
            assert (tv.steps.value(), tv.lora_rank.value(), tv.lr.value()) == (200_000, 128, 0.05)
    assert not qt_errors


def test_numberbox_accepts_german_comma_without_focus_loss(qapp: QApplication) -> None:
    from tlv_ai.desktop.widgets import NumberBox

    lr = NumberBox(0.000001, 0.05, 0.0006, 0.0001, decimals=6)
    lr.selectAll()
    QTest.keyClicks(lr, "0,0002")
    assert lr.text() == "0,0002"  # Komma wird beim Tippen akzeptiert
    assert lr.value() == pytest.approx(0.0002)  # ohne Enter/Fokuswechsel übernommen

    vocab = NumberBox(300, 65536, 8192, 1024)
    vocab.selectAll()
    QTest.keyClicks(vocab, "1024")
    assert vocab.value() == 1024

    vocab.selectAll()
    QTest.keyClicks(vocab, "12")
    QTest.keyClick(vocab, Qt.Key.Key_Return)
    assert vocab.value() == 300  # auf den erlaubten Bereich begrenzt
    assert vocab.text() == "300"

    seen: list[float] = []
    vocab.valueChanged.connect(seen.append)
    vocab.selectAll()
    QTest.keyClicks(vocab, "2048")
    assert vocab.value() == 2048 and vocab.value() == 2048
    assert seen == [2048.0]  # genau ein Commit, keine Rekursion über valueChanged


def test_chat_feedback_and_theme_switch_after_rerender(window: Any, qapp: QApplication, qt_errors: list[BaseException]) -> None:
    from qfluentwidgets import Theme, qconfig, setTheme

    from tlv_ai.desktop.views.chat_view import AssistantMessage

    st = window.ctx.state
    conv = st.db.create_conversation(title="Feedback-Test")
    st.db.add_message(conversation_id=conv["id"], role="user", content="Hallo")
    st.db.add_message(conversation_id=conv["id"], role="assistant", content="Hi!", thought="kurz überlegt",
                      rag_sources=[{"title": "notiz.md", "score": 0.5}])
    assert st.db.get_conversation(conv["id"])["messages"][-1]["feedback"] == 0  # SQLite-Default ist 0, nicht NULL

    cv = window.views["chat"]
    window.show_view("chat")
    cv.open_conversation(conv["id"])
    qapp.processEvents()
    answer = [w for w in cv.items if isinstance(w, AssistantMessage)][-1]
    assert answer.good_btn.isEnabled() and answer.fix_btn.isEnabled()
    answer.good_btn.click()
    qapp.processEvents()
    assert st.db.get_conversation(conv["id"])["messages"][-1]["feedback"] == 1
    assert not answer.good_btn.isEnabled() and not answer.fix_btn.isEnabled()
    assert answer.fb_label.text() == "Als gut markiert"

    # „Neuer Chat“ zerstört die Nachrichten-Widgets – danach darf der Hell/Dunkel-Wechsel nicht abstürzen
    cv.new_chat()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    previous = qconfig.themeMode.value
    try:
        setTheme(Theme.DARK)
        qapp.processEvents()
        setTheme(Theme.LIGHT)
        qapp.processEvents()
    finally:
        setTheme(previous)
    assert not qt_errors


def test_training_view_preselects_active_tokenizer(window: Any, qapp: QApplication) -> None:
    st = window.ctx.state
    services.bootstrap_datasets(st)
    older = services.train_tokenizer(st, name="tok_a", vocab_size=300)
    time.sleep(0.05)
    newer = services.train_tokenizer(st, name="tok_b", vocab_size=300)  # neuester steht in der Liste oben
    st.config_manager.update({"active_tokenizer_path": older["path"]})

    tv = window.views["training"]
    tv.refresh()
    assert tv.tokenizer.currentData() == older["path"]
    # Manuelle Auswahl bleibt bei refresh() erhalten
    tv.tokenizer.setCurrentIndex(tv.tokenizer.findData(newer["path"]))
    tv.refresh()
    assert tv.tokenizer.currentData() == newer["path"]

    # Datensatz-Auswahl bleibt bei refresh() erhalten
    tv.seg.items["dpo"].click()
    qapp.processEvents()
    dpo_path = st.db.list_datasets(kind="dpo")[0]["stored_path"]
    tv.data_path.setCurrentIndex(tv.data_path.findData(dpo_path))
    tv.refresh()
    assert tv.data_path.currentData() == dpo_path

    dv = window.views["data"]
    dv.refresh()
    assert [t["name"] for t in services.list_tokenizers(st) if t["active"]] == ["tok_a"]


def test_data_view_keeps_selection_on_the_same_objects(window: Any, qapp: QApplication, qt_errors: list[BaseException]) -> None:
    """Nach dem Neuladen darf die Markierung nicht auf andere Datensätze/Tokenizer wandern."""
    from PySide6.QtCore import QPoint

    st = window.ctx.state
    dv = window.views["data"]
    services.bootstrap_datasets(st)
    window.show_view("data")

    # Entfernen: danach ist nichts mehr markiert (früher rutschte die Markierung auf den nächsten Datensatz)
    first = dv.ds_table.row_obj(0)
    dv.ds_table.selectRow(0)
    dv.delete_datasets()
    assert st.db.get_dataset(first["id"]) is None
    assert dv.ds_table.selected_all() == []
    assert len(st.db.list_datasets()) == 2

    # Tokenizer: Markierung bleibt auf „alt“, auch wenn ein neuer oben einsortiert wird
    services.train_tokenizer(st, name="alt", vocab_size=300)
    dv.refresh()
    dv.tok_table.selectRow(0)
    time.sleep(0.05)
    services.train_tokenizer(st, name="neu", vocab_size=300)
    dv.refresh()
    assert dv.tok_table.selected()["name"] == "alt"
    dv.activate_tokenizer()
    assert Path(st.config_manager.config.active_tokenizer_path).stem == "alt"

    # Shard-Datensätze: Klick auf Zeile oder Kästchen schaltet genau einmal, Häkchen überstehen refresh()
    dv.seg.items["shards"].click()
    qapp.processEvents()
    item = dv.sh_ds.item(0)
    rect = dv.sh_ds.visualItemRect(item)
    for x, expected in ((rect.x() + 24, Qt.CheckState.Checked), (rect.center().x(), Qt.CheckState.Unchecked), (rect.center().x(), Qt.CheckState.Checked)):
        QTest.mouseClick(dv.sh_ds.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x, rect.center().y()))
        qapp.processEvents()
        assert item.checkState() == expected
    ds_id = item.data(Qt.ItemDataRole.UserRole)
    dv.refresh()  # baut die Liste neu auf (item ist danach ungültig)
    assert dv._checked_shard_datasets() == [ds_id]
    assert not qt_errors


def test_orphaned_running_runs_are_stopped_on_start(tmp_path: Path) -> None:
    st = create_app_state(root=tmp_path)
    run = st.db.create_training_run(stage="pretrain", preset="nano", config={}, total_steps=10)
    assert st.db.get_training_run(run["id"])["status"] == "running"

    restarted = create_app_state(root=tmp_path)  # frischer App-Start: es kann kein Training laufen
    rec = restarted.db.get_training_run(run["id"])
    assert rec["status"] == "stopped"
    assert rec["finished_at"]


def test_trainer_is_idle_when_final_event_arrives(tmp_path: Path) -> None:
    """Listener (z. B. TrainingView.refresh) müssen beim finished/error-Event bereits "nicht aktiv" sehen."""
    st = create_app_state(root=tmp_path)
    seen: list[tuple[str, bool]] = []
    done = threading.Event()

    def listener(ev: dict[str, Any]) -> None:
        seen.append((ev["type"], st.trainer.is_running))
        if ev["type"] in ("finished", "error"):
            done.set()

    st.trainer.add_listener(listener)
    st.trainer.start("gibt-es-nicht", {})
    assert done.wait(10)
    assert seen == [("started", True), ("error", False)]
    assert not st.trainer.status()["running"]


# --- End-to-End ---
def test_desktop_end_to_end(window: Any, qapp: QApplication, ui_errors: list[str], qt_errors: list[BaseException]) -> None:
    win = window
    state = win.ctx.state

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
    running_at_finish: list[bool] = []
    state.trainer.add_listener(lambda ev: ev["type"] == "finished" and running_at_finish.append(state.trainer.is_running))
    tv.start()
    assert state.trainer.is_running or state.db.list_checkpoints()
    wait_until(qapp, lambda: not state.trainer.is_running and bool(state.db.list_checkpoints()), timeout=600, errors=ui_errors)
    wait_until(qapp, lambda: tv.start_btn.isEnabled(), errors=ui_errors)
    assert running_at_finish == [False]
    assert tv.chart.train.count() >= 1
    ckpt = state.db.list_checkpoints()[0]
    assert tv.runs_table.rowCount() == 1

    # Modell über die Modelle-Ansicht laden – der aktive Tokenizer bleibt markiert
    mv = win.views["models"]
    win.show_view("models")
    mv.table.selectRow(0)
    mv.load_selected()
    wait_until(qapp, lambda: state.runtime.status().get("loaded") is True, errors=ui_errors)
    assert state.runtime.checkpoint_id == ckpt["id"]
    assert [t["path"] for t in services.list_tokenizers(state) if t["active"]] == [tok["path"]]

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
    wait_until(qapp, lambda: not cv.generating, timeout=120, errors=ui_errors)
    assert cv.conv_id is not None
    conv = state.db.get_conversation(cv.conv_id)
    assert [m["role"] for m in conv["messages"]][-2:] == ["user", "assistant"]
    ids = [win.sidebar.list.item(i).data(256) for i in range(win.sidebar.list.count())]
    assert cv.conv_id in ids  # neuer Chat erscheint links im Verlauf

    # Effort-Knopf: Standard Low, Auswahl wird gespeichert und an die Engine durchgereicht
    assert cv.composer.effort_level() == "low"
    cv.composer._effort_actions["medium"].trigger()
    assert cv.composer.effort_level() == "medium"
    assert cv.composer.effort.text() == "Medium"
    assert state.config_manager.config.effort == "medium"
    cv.input.setPlainText("Erklär mir etwas.")
    cv.send()
    wait_until(qapp, lambda: not cv.generating, timeout=180, errors=ui_errors)
    conv = state.db.get_conversation(cv.conv_id)
    assert [m["role"] for m in conv["messages"]][-2:] == ["user", "assistant"]
    assert conv["messages"][-1]["thought"]  # Medium denkt immer zuerst nach
    cv.composer._effort_actions["low"].trigger()
    assert state.config_manager.config.effort == "low"

    # Agent-Freigabe-Dialog lässt sich aufbauen
    from tlv_ai.desktop.views.chat_view import ApprovalDialog

    dlg = ApprovalDialog({"call_id": "x", "name": "write_file", "category": "write", "arguments": {"path": "a.txt"}, "preview": "Schreibe a.txt", "diff": "+neu\n-alt"}, win)
    assert dlg.yesButton.text() == "Zulassen"

    # Pre-Training per Checkpoint-ID aus „Fortsetzen von“ fortsetzen
    win.show_view("training")
    tv.refresh()
    tv.resume.setCurrentIndex(tv.resume.findData(ckpt["id"]))
    assert tv.resume.currentData() == ckpt["id"]
    tv.steps.setValue(2)
    tv.out_name.setText("desk-nano-resume")
    tv.start()
    wait_until(qapp, lambda: not state.trainer.is_running and len(state.db.list_checkpoints()) == 2, timeout=600, errors=ui_errors)
    wait_until(qapp, lambda: tv.start_btn.isEnabled(), errors=ui_errors)
    resumed = next(c for c in state.db.list_checkpoints() if c["name"] == "desk-nano-resume")
    assert resumed["parent_id"] == ckpt["id"]
    assert resumed["step"] == ckpt["step"] + 2

    # DPO mit dem Starter-Datensatz (< 50 Paare) über den neuen Schalter
    tv.seg.items["dpo"].click()
    qapp.processEvents()
    tv.base.setCurrentIndex(tv.base.findData(ckpt["id"]))
    tv.data_path.setCurrentIndex(tv.data_path.findData(state.db.list_datasets(kind="dpo")[0]["stored_path"]))
    tv.dpo_force.setChecked(True)
    tv.steps.setValue(2)
    tv.lora_rank.setValue(4)
    tv.out_name.setText("desk-dpo")
    tv.start()
    wait_until(qapp, lambda: not state.trainer.is_running and any(c["stage"] == "dpo" for c in state.db.list_checkpoints()),
               timeout=600, errors=ui_errors)
    wait_until(qapp, lambda: tv.start_btn.isEnabled(), errors=ui_errors)

    # INT8-Export; ein erneuter Export des INT8-Modells wird verständlich abgelehnt
    int8 = services.export_int8(state, ckpt["id"])["checkpoint"]
    with pytest.raises(services.ServiceError, match="bereits im INT8"):
        services.export_int8(state, int8["id"])
    cv._fill_models()
    assert cv.composer.model.findData(int8["id"]) >= 0  # INT8-Modelle sind im Chat wählbar

    # A/B-Vergleich mit einem INT8-Modell über die Modelle-Ansicht
    win.show_view("models")
    mv.refresh()
    mv.cmp_a.setCurrentIndex(mv.cmp_a.findData(ckpt["id"]))
    mv.cmp_b.setCurrentIndex(mv.cmp_b.findData(int8["id"]))
    mv.prompts.setPlainText("Wer bist du?")
    mv.compare()
    assert not mv.cmp_btn.isEnabled()
    wait_until(qapp, lambda: mv.cmp_btn.isEnabled(), timeout=300, errors=ui_errors)
    assert "Wer bist du?" in mv.cmp_out.toPlainText()

    # Löschen des aktiven Modells setzt die Auswahl zurück
    state.config_manager.update({"active_checkpoint_id": int8["id"]})
    mv.refresh()
    mv.table.selectRow(_row_of(mv.table, int8["id"]))
    mv.delete_selected()
    assert state.db.get_checkpoint(int8["id"]) is None
    assert state.config_manager.config.active_checkpoint_id is None

    # Gedächtnis-Seite: Text aufnehmen & suchen, Suche leeren
    rv = win.views["memory"]
    win.show_view("memory")
    rv.idx_coll.setText("notizen")
    rv.txt_title.setText("gpu.md")
    rv.txt_body.setPlainText("Die RTX 4070 hat 8 GB VRAM.")
    rv.index_text()
    rv.q.setText("RTX 4070 VRAM")
    rv.search()
    assert "gpu.md" in rv.results.toHtml()
    rv.q.clearSignal.emit()
    assert not rv.results.toPlainText().strip()

    assert not ui_errors
    assert not qt_errors
