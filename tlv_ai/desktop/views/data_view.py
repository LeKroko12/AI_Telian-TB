"""Developer › Daten & Tokenizer: Datensätze, offene Korpora, Tokenizer und Binary Shards."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QFileDialog, QListWidgetItem, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import (
    CheckBox,
    ComboBox,
    FluentIcon,
    LineEdit,
    ListWidget,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SegmentedWidget,
    TextBrowser,
)

from tlv_ai import services
from tlv_ai.desktop import theme
from tlv_ai.desktop.widgets import Ctx, DataTable, NumberBox, Page, SettingRow, fmt_bytes, fmt_date, fmt_num, hrow, section, secondary
from tlv_ai.desktop.workers import EventBridge

KINDS = [("pretrain", "Rohtext (Pre-Training)"), ("sft", "Chat-Beispiele (SFT)"), ("dpo", "Präferenzpaare (DPO)")]
KIND_SHORT = {"pretrain": "Rohtext", "sft": "Chat", "dpo": "Präferenz"}
TOKEN_FILLS = (["#dbeafe", "#fde2e2", "#dcfce7", "#fef3c7", "#ede9fe", "#e0f2fe"], ["#1f3a5c", "#4a2a2a", "#1e4030", "#4a3a17", "#35295a", "#173d4d"])


def _tab(*widgets: Any) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 10, 0, 0)
    lay.setSpacing(8)
    for item in widgets:
        if isinstance(item, tuple):
            lay.addWidget(item[0], item[1])
        elif isinstance(item, QWidget):
            lay.addWidget(item)
        else:
            lay.addLayout(item)
    return w


class DataView(Page):
    def __init__(self, ctx: Ctx) -> None:
        super().__init__("Daten & Tokenizer", "Trainingsdaten sammeln, Tokenizer trainieren und Daten für das Training vorbereiten.")
        self.ctx = ctx
        self.datasets: list[dict[str, Any]] = []
        self.seg = SegmentedWidget()
        self.stack = QStackedWidget()
        self._tabs: dict[str, QWidget] = {}
        for key, label, page in (
            ("datasets", "Datensätze", self._datasets_tab()),
            ("catalog", "Offene Korpora", self._catalog_tab()),
            ("tokenizer", "Tokenizer", self._tokenizer_tab()),
            ("shards", "Binary Shards", self._shards_tab()),
        ):
            self.stack.addWidget(page)
            self._tabs[key] = page
            # Kein onClick=lambda p=page: … – PivotItem.itemClicked(bool) würde p mit True überschreiben
            self.seg.addItem(key, label)
        self.seg.currentItemChanged.connect(lambda key: self.stack.setCurrentWidget(self._tabs[key]))
        self.seg.setCurrentItem("datasets")
        self.seg.setFixedWidth(520)
        self.add(self.seg)
        self.add(self.stack, 1)
        ctx.signals.data_changed.connect(self.refresh)

    # --- Datensätze ---
    def _datasets_tab(self) -> QWidget:
        self.imp_kind = ComboBox()
        for k, label in KINDS:
            self.imp_kind.addItem(label, userData=k)
        self.imp_name = LineEdit()
        self.imp_name.setPlaceholderText("Name (optional)")
        self.imp_tags = LineEdit()
        self.imp_tags.setPlaceholderText("Schlagwörter, durch Komma getrennt")
        self.imp_rag = CheckBox("Auch ins Gedächtnis aufnehmen")
        files_btn = PrimaryPushButton(FluentIcon.ADD, "Dateien importieren")
        files_btn.clicked.connect(self.import_files)
        folder_btn = PushButton(FluentIcon.FOLDER_ADD, "Ordner importieren")
        folder_btn.clicked.connect(self.import_folder)
        boot_btn = PushButton("Beispieldaten anlegen")
        boot_btn.clicked.connect(self.bootstrap)
        boot_btn.setToolTip("Kleiner Beispiel-Korpus zum Ausprobieren")

        self.ds_table = DataTable(["Name", "Art", "Dateien", "Größe", "Zeichen", "Schlagwörter", "Hinzugefügt"], multi=True)
        self.ds_summary = secondary("", wrap=False)
        del_btn = PushButton(FluentIcon.DELETE, "Auswahl entfernen")
        del_btn.clicked.connect(self.delete_datasets)
        return _tab(
            hrow(self.imp_kind, self.imp_name, self.imp_tags, self.imp_rag),
            hrow(files_btn, folder_btn, boot_btn, None),
            secondary("PDF, Markdown, Text, JSONL oder ganze Code-Ordner. Ordner werden zu einer bereinigten Textdatei zusammengefasst."),
            (self.ds_table, 1),
            hrow(self.ds_summary, None, del_btn),
        )

    def import_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Dateien importieren", "", "Text, Code und PDF (*.txt *.md *.jsonl *.json *.pdf *.py *.csv);;Alle Dateien (*.*)")
        if files:
            self._import(files)

    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Ordner importieren")
        if folder:
            self._import([folder])

    def _import(self, paths: list[str]) -> None:
        st, kind = self.ctx.state, self.imp_kind.currentData()
        name = self.imp_name.text().strip() or None
        tags = [t.strip() for t in self.imp_tags.text().split(",") if t.strip()]
        rag = self.imp_rag.isChecked()

        def job() -> list[dict[str, Any]]:
            return [services.import_path(st, p, kind=kind, name=name if len(paths) == 1 else None, tags=tags, also_index_rag=rag) for p in paths]

        def done(res: list[dict[str, Any]]) -> None:
            # Name und Schlagwörter gelten nur für diesen Import – sonst landen sie unbemerkt beim nächsten
            self.imp_name.clear()
            self.imp_tags.clear()
            self.ctx.notify(f"{len(res)} Datensatz/Datensätze importiert ({fmt_bytes(sum(r['byte_size'] for r in res))}).")
            self.ctx.signals.data_changed.emit()

        self.ctx.run(job, done, "Importiere …")

    def bootstrap(self) -> None:
        st = self.ctx.state

        def done(res: dict[str, Any]) -> None:
            added = len(res.get("datasets") or [])
            self.ctx.notify(f"{added} Beispiel-Datensatz/-Datensätze angelegt." if added > 0
                            else "Die Beispieldaten sind bereits vorhanden – es wurde nichts Neues angelegt.")
            self.ctx.signals.data_changed.emit()

        self.ctx.run(lambda: services.bootstrap_datasets(st), done, "Lege Beispieldaten an …")

    def delete_datasets(self) -> None:
        sel = self.ds_table.selected_all()
        if not sel:
            self.ctx.notify("Bitte zuerst mindestens einen Datensatz auswählen.")
            return
        names = "\n".join(f"• {d['name']}" for d in sel[:8]) + (f"\n• … und {len(sel) - 8} weitere" if len(sel) > 8 else "")
        if not self.ctx.confirm(f"Folgende Datensätze aus der Liste entfernen? Die Dateien bleiben erhalten.\n\n{names}", "Datensätze entfernen?"):
            return
        removed = 0
        try:
            for d in sel:
                services.delete_dataset(self.ctx.state, d["id"])
                removed += 1
        except services.ServiceError as exc:
            self.ctx.error(str(exc))
        if removed:
            self.ctx.notify(f"{removed} Datensatz/Datensätze aus der Liste entfernt.")
        self.ctx.signals.data_changed.emit()

    # --- Offene Korpora ---
    def _catalog_tab(self) -> QWidget:
        self.cat_table = DataTable(["Paket", "Art", "Beschreibung"], stretch_col=2)
        self.cat_table.setWordWrap(True)
        self.cat_table.itemSelectionChanged.connect(self._catalog_selected)
        self.cat_samples = NumberBox(10, 10_000_000, 1000, 500, width=150)
        self.cat_progress = ProgressBar()
        self.cat_progress.setMinimumWidth(180)
        self.cat_progress.setVisible(False)
        self.cat_btn = PrimaryPushButton(FluentIcon.DOWNLOAD, "Herunterladen")
        self.cat_btn.clicked.connect(self.fetch_corpus)
        self.cat_bridge = EventBridge(self)
        self.cat_bridge.event.connect(lambda ev: (self.cat_progress.setMaximum(max(1, int(ev.get("total") or 1))), self.cat_progress.setValue(int(ev.get("done") or 0))))
        return _tab(
            secondary("Freie Datensätze von Hugging Face, lokal gespeichert. Wähle ein Paket und die Anzahl Einträge."),
            (self.cat_table, 1),
            hrow(secondary("Einträge", wrap=False), self.cat_samples, self.cat_progress, None, self.cat_btn),
        )

    def _catalog_selected(self) -> None:
        item = self.cat_table.selected()
        if item:
            self.cat_samples.setMaximum(int(item.get("max_samples") or 10_000_000))
            self.cat_samples.setValue(int(item.get("default_samples") or 1000))

    def fetch_corpus(self) -> None:
        item = self.cat_table.selected()
        if not item:
            self.ctx.notify("Bitte zuerst ein Paket auswählen.")
            return
        st, n, bridge = self.ctx.state, self.cat_samples.value(), self.cat_bridge
        self.cat_progress.setVisible(True)
        self.cat_progress.setValue(0)
        self.cat_btn.setEnabled(False)

        def finish() -> None:
            self.cat_progress.setVisible(False)
            self.cat_btn.setEnabled(True)

        def done(res: dict[str, Any]) -> None:
            finish()
            self.ctx.notify(f"„{item['name']}“ geladen: {fmt_num(res.get('samples'))} Einträge, {fmt_bytes(res.get('bytes'))}.")
            self.ctx.signals.data_changed.emit()

        self.ctx.run(lambda: services.fetch_corpus(st, item["id"], n, progress_cb=lambda d, t: bridge.emit_event({"done": d, "total": t})),
                     done, f"Lade {item['name']} …", on_error=lambda _m: finish())

    # --- Tokenizer ---
    def _tokenizer_tab(self) -> QWidget:
        self.tok_table = DataTable(["Name", "Vokabular", "Merges", "Status"])
        self.tok_table.setMaximumHeight(170)
        act = PushButton("Als aktiv verwenden")
        act.clicked.connect(self.activate_tokenizer)

        self.tok_name = LineEdit()
        self.tok_name.setText("tlv_bpe")
        self.tok_name.setFixedWidth(180)
        self.tok_vocab = NumberBox(300, 65536, 8192, 1024)
        self.tok_minfreq = NumberBox(1, 100, 2)
        self.train_tok_btn = PrimaryPushButton("Trainieren")
        self.train_tok_btn.clicked.connect(self.train_tokenizer)

        self.insp_input = PlainTextEdit()
        self.insp_input.setPlainText("Hallo! Wie funktioniert ein Byte-Level BPE Tokenizer? def main(): print('TLV')")
        self.insp_input.setFixedHeight(64)
        self.insp_out = TextBrowser()
        self.insp_out.setMinimumHeight(80)
        self.insp_stats = secondary("", wrap=False)
        insp_btn = PushButton("Zerlegen")
        insp_btn.clicked.connect(self.inspect)
        return _tab(
            (self.tok_table, 0),
            hrow(secondary("Ein neuer Tokenizer passt nicht zu vorhandenen Modellen – danach muss neu vortrainiert werden.", wrap=False), None, act),
            section("Neuen Tokenizer trainieren"),
            SettingRow(FluentIcon.TAG, "Name", "", self.tok_name),
            SettingRow(FluentIcon.FONT, "Vokabulargröße", "Anzahl Tokens", self.tok_vocab),
            SettingRow(FluentIcon.FILTER, "Mindesthäufigkeit", "Wie oft ein Paar vorkommen muss", self.tok_minfreq, self.train_tok_btn),
            section("Text zerlegen"),
            self.insp_input,
            hrow(self.insp_stats, None, insp_btn),
            (self.insp_out, 1),
        )

    def activate_tokenizer(self) -> None:
        t = self.tok_table.selected()
        if not t:
            self.ctx.notify("Bitte zuerst einen Tokenizer auswählen.")
            return
        self.ctx.state.config_manager.update({"active_tokenizer_path": t["path"]})
        self.ctx.notify(f"Tokenizer „{t['name']}“ ist jetzt aktiv.")
        self.ctx.signals.data_changed.emit()

    def train_tokenizer(self) -> None:
        st, name, vocab, mf = self.ctx.state, self.tok_name.text().strip(), self.tok_vocab.value(), self.tok_minfreq.value()
        self.train_tok_btn.setEnabled(False)

        def done(r: dict[str, Any]) -> None:
            self.train_tok_btn.setEnabled(True)
            self.ctx.notify(f"Tokenizer „{r['name']}“ trainiert.")
            self.ctx.signals.data_changed.emit()

        self.ctx.run(lambda: services.train_tokenizer(st, name=name, vocab_size=vocab, min_frequency=mf), done,
                     "Trainiere Tokenizer …", on_error=lambda _m: self.train_tok_btn.setEnabled(True))

    def inspect(self) -> None:
        text = self.insp_input.toPlainText()
        if not text.strip():
            self.ctx.notify("Bitte zuerst einen Text zum Zerlegen eingeben.")
            return
        sel = self.tok_table.selected()
        try:
            res = services.inspect_tokenizer(self.ctx.state, text, tokenizer_path=sel["path"] if sel else None)
        except services.ServiceError as exc:
            self.ctx.error(str(exc))
            return
        fills = TOKEN_FILLS[1] if theme.pick("l", "d") == "d" else TOKEN_FILLS[0]
        parts = []
        for i, t in enumerate(res["tokens"]):
            txt = html.escape(t["text"]).replace(" ", "&nbsp;").replace("\n", "↵") or "∅"
            weight = "font-weight:600;" if t["is_special"] else ""
            parts.append(f'<span style="background:{fills[i % len(fills)]};{weight}">{txt}</span>')
        self.insp_out.setHtml(f'<div style="font-family:Consolas; font-size:10pt; line-height:170%;">{"&#8203;".join(parts)}</div>')
        self.insp_stats.setText(f"{res['token_count']} Tokens  ·  {res['char_count']} Zeichen  ·  {res['chars_per_token']} Zeichen pro Token"
                                f"  ·  Tokenizer: {Path(res['tokenizer_path']).stem}")

    # --- Shards ---
    def _shards_tab(self) -> QWidget:
        self.shard_table = DataTable(["Name", "Train-Tokens", "Val-Tokens", "Ordner"], stretch_col=3)
        self.shard_table.setMaximumHeight(200)
        self.sh_name = LineEdit()
        self.sh_name.setText("default")
        self.sh_name.setFixedWidth(180)
        self.sh_tok = ComboBox()
        self.sh_tok.setFixedWidth(220)
        self.sh_val = NumberBox(0.01, 0.5, 0.05, 0.01, decimals=2)
        self.sh_ds = ListWidget()
        # Ganze Zeile (und Leertaste) schaltet das Häkchen – nicht nur das kleine Kästchen
        self.sh_ds.itemClicked.connect(self._toggle_shard_item)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self.sh_ds, context=Qt.ShortcutContext.WidgetShortcut,
                  activated=lambda: self.sh_ds.currentItem() and self._toggle_shard_item(self.sh_ds.currentItem()))
        self.build_shards_btn = PrimaryPushButton("Shards bauen")
        self.build_shards_btn.clicked.connect(self.build_shards)
        return _tab(
            (self.shard_table, 0),
            section("Neue Shards bauen"),
            SettingRow(FluentIcon.TAG, "Name", "", self.sh_name),
            SettingRow(FluentIcon.FONT, "Tokenizer", "", self.sh_tok),
            SettingRow(FluentIcon.PIE_SINGLE, "Validierungsanteil", "Anteil, der nur zur Kontrolle dient", self.sh_val),
            secondary("Rohtext-Datensätze (ohne Auswahl werden alle verwendet):"),
            (self.sh_ds, 1),
            hrow(None, self.build_shards_btn),
        )

    @staticmethod
    def _toggle_shard_item(item: QListWidgetItem) -> None:
        checked = item.checkState() == Qt.CheckState.Checked
        item.setCheckState(Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked)

    def _checked_shard_datasets(self) -> list[str]:
        return [self.sh_ds.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.sh_ds.count())
                if self.sh_ds.item(i).checkState() == Qt.CheckState.Checked]

    def build_shards(self) -> None:
        st = self.ctx.state
        ids = self._checked_shard_datasets()
        name, tok, val = self.sh_name.text().strip() or "default", self.sh_tok.currentData(), self.sh_val.value()
        self.build_shards_btn.setEnabled(False)

        def done(r: dict[str, Any]) -> None:
            self.build_shards_btn.setEnabled(True)
            self.ctx.notify(f"Shards „{r.get('name', name)}“ gebaut: {fmt_num(r.get('total_train_tokens'))} Tokens.")
            self.ctx.signals.data_changed.emit()

        self.ctx.run(lambda: services.build_shards(st, dataset_ids=ids or None, tokenizer_path=tok, shard_name=name, val_ratio=val),
                     done, "Baue Binary Shards …", on_error=lambda _m: self.build_shards_btn.setEnabled(True))

    # --- Aktualisieren ---
    def refresh(self) -> None:
        st = self.ctx.state
        self.datasets = st.db.list_datasets()
        self.ds_table.set_rows(self.datasets, lambda d: [d["name"], KIND_SHORT.get(d["kind"], d["kind"]), d["file_count"], fmt_bytes(d["byte_size"]),
                                                         fmt_num(d["char_count"]), ", ".join(d.get("tags") or []), fmt_date(d["created_at"])])
        self.ds_summary.setText(f"{len(self.datasets)} Datensätze  ·  {fmt_bytes(sum(d['byte_size'] for d in self.datasets))}")
        self.cat_table.set_rows(services.corpus_catalog(), lambda c: [c["name"], KIND_SHORT.get(c["kind"], c["kind"]), c.get("description", "")])
        self.cat_table.resizeRowsToContents()

        toks = services.list_tokenizers(st)
        self.tok_table.set_rows(toks, lambda t: [t["name"], fmt_num(t["vocab_size"]), fmt_num(t["merges"]), "Aktiv" if t["active"] else ""])
        cur = self.sh_tok.currentData()
        self.sh_tok.clear()
        for t in toks:
            self.sh_tok.addItem(t["name"], userData=t["path"])
        if toks:
            want = cur or next((t["path"] for t in toks if t["active"]), toks[0]["path"])
            self.sh_tok.setCurrentIndex(max(0, self.sh_tok.findData(want)))

        self.shard_table.set_rows(services.list_shards(st), lambda s: [s["name"], fmt_num(s.get("total_train_tokens")), fmt_num(s.get("total_val_tokens")), s["path"]])
        checked = set(self._checked_shard_datasets())  # Häkchen beim Neuladen behalten
        self.sh_ds.clear()
        for d in self.datasets:
            if d["kind"] == "pretrain":
                it = QListWidgetItem(f"{d['name']}  ·  {fmt_bytes(d['byte_size'])}")
                it.setData(Qt.ItemDataRole.UserRole, d["id"])
                # Umschalten übernimmt _toggle_shard_item; mit ItemIsUserCheckable würde ein Klick aufs Kästchen doppelt schalten
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked if d["id"] in checked else Qt.CheckState.Unchecked)
                self.sh_ds.addItem(it)
