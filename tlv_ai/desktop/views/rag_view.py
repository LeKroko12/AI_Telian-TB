"""Developer › Gedächtnis (RAG): Sammlungen befüllen, durchsuchen und Notizen verwalten."""

from __future__ import annotations

import html
from typing import Any

from PySide6.QtWidgets import QFileDialog, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import (
    ComboBox,
    EditableComboBox,
    FluentIcon,
    LineEdit,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    SearchLineEdit,
    SegmentedWidget,
    TextBrowser,
)

from tlv_ai import services
from tlv_ai.desktop import theme
from tlv_ai.desktop.widgets import Ctx, DataTable, NumberBox, Page, fmt_date, fmt_num, hrow, section, secondary


def _tab(*items: Any) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 10, 0, 0)
    lay.setSpacing(8)
    for item in items:
        if isinstance(item, tuple):
            lay.addWidget(item[0], item[1])
        elif isinstance(item, QWidget):
            lay.addWidget(item)
        else:
            lay.addLayout(item)
    return w


class RagView(Page):
    def __init__(self, ctx: Ctx) -> None:
        super().__init__("Gedächtnis (RAG)", "Dokumente und Notizen, die das Modell beim Antworten nachschlagen kann – vollständig lokal.")
        self.ctx = ctx
        self.seg = SegmentedWidget()
        self.stack = QStackedWidget()
        self._tabs: dict[str, QWidget] = {}
        for key, label, page in (
            ("collections", "Sammlungen", self._collections_tab()),
            ("search", "Suche", self._search_tab()),
            ("notes", "Notizen", self._notes_tab()),
        ):
            self.stack.addWidget(page)
            self._tabs[key] = page
            # Kein onClick=lambda p=page: … – PivotItem.itemClicked(bool) würde p mit True überschreiben
            self.seg.addItem(key, label)
        self.seg.currentItemChanged.connect(lambda key: self.stack.setCurrentWidget(self._tabs[key]))
        self.seg.setCurrentItem("collections")
        self.seg.setFixedWidth(360)
        self.add(self.seg)
        self.add(self.stack, 1)
        ctx.signals.data_changed.connect(self.refresh)

    # --- Sammlungen ---
    def _collections_tab(self) -> QWidget:
        self.coll_table = DataTable(["Name", "Beschreibung", "Dokumente", "Abschnitte", "Erstellt"], stretch_col=1)
        self.new_coll = LineEdit()
        self.new_coll.setPlaceholderText("Name der neuen Sammlung")
        self.new_coll.setFixedWidth(240)
        add_btn = PushButton(FluentIcon.ADD, "Anlegen")
        add_btn.clicked.connect(self.create_collection)
        del_btn = PushButton(FluentIcon.DELETE, "Löschen")
        del_btn.clicked.connect(self.delete_collection)

        self.idx_coll = EditableComboBox()
        self.idx_coll.setFixedWidth(220)
        files_btn = PrimaryPushButton(FluentIcon.ADD, "Dateien aufnehmen")
        files_btn.clicked.connect(self.index_files)
        folder_btn = PushButton(FluentIcon.FOLDER_ADD, "Ordner aufnehmen")
        folder_btn.clicked.connect(self.index_folder)
        self.txt_title = LineEdit()
        self.txt_title.setPlaceholderText("Titel")
        self.txt_body = PlainTextEdit()
        self.txt_body.setPlaceholderText("Text, der ins Gedächtnis soll …")
        self.txt_body.setFixedHeight(80)
        txt_btn = PushButton("Text aufnehmen")
        txt_btn.clicked.connect(self.index_text)
        return _tab(
            (self.coll_table, 1),
            hrow(self.new_coll, add_btn, None, del_btn),
            section("Inhalte aufnehmen"),
            hrow(secondary("In Sammlung", wrap=False), self.idx_coll, files_btn, folder_btn, None),
            self.txt_title,
            self.txt_body,
            hrow(None, txt_btn),
        )

    def _target(self) -> str:
        return self.idx_coll.text().strip() or "default"

    def create_collection(self) -> None:
        name = self.new_coll.text().strip()
        if not name:
            self.ctx.notify("Bitte einen Namen für die neue Sammlung eingeben.")
            return
        self.ctx.state.rag.ensure_collection(name, "")
        self.new_coll.clear()
        self.ctx.notify(f"Sammlung „{name}“ angelegt.")
        self.refresh()

    def delete_collection(self) -> None:
        c = self.coll_table.selected()
        if not c:
            self.ctx.notify("Bitte zuerst eine Sammlung auswählen.")
            return
        if self.ctx.confirm(f"Die Sammlung „{c['name']}“ und ihr Index werden gelöscht.", "Sammlung löschen?"):
            self.ctx.state.rag.delete_collection(c["id"])
            self.ctx.notify(f"Sammlung „{c['name']}“ gelöscht.")
            self.refresh()

    def _index_paths(self, paths: list[str]) -> None:
        st, coll = self.ctx.state, self._target()

        def done(res: list[dict[str, Any]]) -> None:
            indexed = sum(int(r.get("files_indexed") or 0) for r in res)
            scanned = sum(int(r.get("files_scanned") or 0) for r in res)
            unchanged = sum(int(r.get("files_skipped_unchanged") or 0) for r in res)
            if scanned == 0:
                self.ctx.notify("Keine unterstützten Dateien gefunden – es wurde nichts aufgenommen.")
            elif indexed == 0 and unchanged:
                self.ctx.notify(f"Alle {unchanged} Datei(en) sind bereits unverändert in „{coll}“ vorhanden.")
            else:
                extra = f" ({unchanged} unverändert übersprungen)" if unchanged else ""
                self.ctx.notify(f"{indexed} Dokument(e) in „{coll}“ aufgenommen{extra}.")
            self.refresh()

        self.ctx.run(lambda: [services.rag_index_path(st, coll, p) for p in paths], done, "Nehme auf …")

    def index_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Dateien aufnehmen")
        if files:
            self._index_paths(files)

    def index_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Ordner aufnehmen")
        if folder:
            self._index_paths([folder])

    def index_text(self) -> None:
        title, text = self.txt_title.text().strip(), self.txt_body.toPlainText().strip()
        if not title or not text:
            self.ctx.notify("Bitte Titel und Text angeben.")
            return
        services.rag_index_text(self.ctx.state, self._target(), title, text)
        self.txt_title.clear()
        self.txt_body.clear()
        self.ctx.notify("Text aufgenommen.")
        self.refresh()

    # --- Suche ---
    def _search_tab(self) -> QWidget:
        self.q = SearchLineEdit()
        self.q.setPlaceholderText("Wonach suchst du?")
        # Ein einziger Suchpfad: Enter und Lupe laufen beide über SearchLineEdit.search() → searchSignal
        self.q.searchSignal.connect(lambda _t: self.search())
        self.q.returnPressed.connect(self.q.search)
        self.q_coll = ComboBox()
        self.q_coll.setFixedWidth(200)
        self.q_k = NumberBox(1, 20, 5, width=70)
        self.results = TextBrowser()
        self.q.clearSignal.connect(self.results.clear)  # Klick aufs „x“ bzw. Enter auf leerem Feld leert die Treffer
        return _tab(hrow(self.q, self.q_coll, secondary("Treffer", wrap=False), self.q_k), (self.results, 1))

    def search(self) -> None:
        query = self.q.text().strip()
        if not query:
            return
        hits = self.ctx.state.rag.search(query, collection_name=self.q_coll.currentData() or None, top_k=self.q_k.value())
        sec = theme.pick(*theme.TEXT_SECONDARY)
        if not hits:
            self.results.setHtml(f"<p style='color:{sec}'>Keine Treffer.</p>")
            return
        parts = []
        for h in hits:
            d = h.to_dict()
            parts.append(
                f"<p style='margin-bottom:16px'><b>{html.escape(d['title'] or '')}</b>"
                f"<span style='color:{sec}'>  ·  {html.escape(d['collection'] or '')}  ·  Relevanz {d['score']:.3f}</span><br>"
                f"<span style='color:{sec}; font-size:8pt'>{html.escape(d['source_path'] or '')}</span><br>"
                f"{html.escape(d['content'][:900]).replace(chr(10), '<br>')}</p>"
            )
        self.results.setHtml("".join(parts))

    # --- Notizen ---
    def _notes_tab(self) -> QWidget:
        self.mem_table = DataTable(["Stichwort", "Inhalt", "Erstellt"], stretch_col=1)
        self.mem_key = LineEdit()
        self.mem_key.setPlaceholderText("Stichwort, z. B. „Lieblingssprache“")
        self.mem_key.setFixedWidth(260)
        self.mem_val = LineEdit()
        self.mem_val.setPlaceholderText("Was soll sich TLV merken?")
        save = PrimaryPushButton("Merken")
        save.clicked.connect(self.add_memory)
        return _tab(
            secondary("Fakten, die sich TLV dauerhaft merkt – auch der Agent legt hier Notizen an."),
            (self.mem_table, 1),
            hrow(self.mem_key, self.mem_val, save),
        )

    def add_memory(self) -> None:
        key, val = self.mem_key.text().strip(), self.mem_val.text().strip()
        if not key or not val:
            self.ctx.notify("Bitte Stichwort und Inhalt angeben.")
            return
        services.add_memory(self.ctx.state, key, val)
        self.mem_key.clear()
        self.mem_val.clear()
        self.ctx.notify("Notiz gespeichert.")
        self.refresh()

    # --- Aktualisieren ---
    def refresh(self) -> None:
        st = self.ctx.state
        colls = st.rag.list_collections()
        self.coll_table.set_rows(colls, lambda c: [c["name"], c.get("description") or "", fmt_num(c["doc_count"]), fmt_num(c["chunk_count"]), fmt_date(c["created_at"])])
        names = [c["name"] for c in colls] or ["default"]
        cur = self.idx_coll.text()
        self.idx_coll.clear()
        self.idx_coll.addItems(names)
        self.idx_coll.setText(cur or names[0])
        qcur = self.q_coll.currentData()
        self.q_coll.clear()
        self.q_coll.addItem("Alle Sammlungen", userData="")
        for n in names:
            self.q_coll.addItem(n, userData=n)
        self.q_coll.setCurrentIndex(max(0, self.q_coll.findData(qcur)) if qcur else 0)
        self.mem_table.set_rows(st.db.list_memories(), lambda m: [m["key"], m["content"][:200], fmt_date(m.get("created_at"))])
