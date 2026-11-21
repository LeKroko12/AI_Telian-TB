"""Linke Leiste: nur der Chatverlauf – plus Zugang zu den Einstellungen."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QListWidgetItem, QVBoxLayout, QWidget
from qfluentwidgets import (
    Action,
    FluentIcon,
    LineEdit,
    ListWidget,
    MessageBoxBase,
    PushButton,
    RoundMenu,
    SearchLineEdit,
    NavigationPushButton,
    SubtitleLabel,
    setCustomStyleSheet,
)

from tlv_ai.desktop import theme
from tlv_ai.desktop.widgets import Ctx

ROLE_ID = Qt.ItemDataRole.UserRole
LIST_QSS = "ListWidget { background: transparent; border: none; }"


def _group(updated: str | None, now: datetime) -> str:
    try:
        ts = datetime.fromisoformat(str(updated).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        day = ts.astimezone().date()
    except Exception:
        return "Älter"
    today = now.date()
    if day == today:
        return "Heute"
    if day == today - timedelta(days=1):
        return "Gestern"
    if day > today - timedelta(days=7):
        return "Letzte 7 Tage"
    if day > today - timedelta(days=30):
        return "Letzte 30 Tage"
    return "Älter"


class RenameDialog(MessageBoxBase):
    def __init__(self, title: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.viewLayout.addWidget(SubtitleLabel("Chat umbenennen"))
        self.edit = LineEdit()
        self.edit.setText(title)
        self.edit.selectAll()
        self.viewLayout.addWidget(self.edit)
        self.yesButton.setText("Speichern")
        self.cancelButton.setText("Abbrechen")
        self.widget.setMinimumWidth(380)


class ChatSidebar(QWidget):
    conversation_selected = Signal(str)
    new_chat_requested = Signal()
    settings_requested = Signal()

    def __init__(self, ctx: Ctx) -> None:
        super().__init__()
        self.ctx = ctx
        self.current_id: str | None = None
        self._convs: list[dict[str, Any]] = []
        self.setFixedWidth(272)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 8, 12)
        lay.setSpacing(8)

        self.new_btn = PushButton(FluentIcon.ADD, "Neuer Chat")
        self.new_btn.clicked.connect(self.new_chat_requested.emit)
        lay.addWidget(self.new_btn)

        self.search = SearchLineEdit()
        self.search.setPlaceholderText("Chats durchsuchen")
        self.search.textChanged.connect(lambda _t: self._render())
        lay.addWidget(self.search)

        self.list = ListWidget()
        setCustomStyleSheet(self.list, LIST_QSS, LIST_QSS)
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(self._clicked)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        lay.addWidget(self.list, 1)

        self.settings_btn = NavigationPushButton(FluentIcon.SETTING, "Einstellungen", False)
        self.settings_btn.setCompacted(False)
        self.settings_btn.clicked.connect(lambda *_: self.settings_requested.emit())
        lay.addWidget(self.settings_btn)

        ctx.signals.conversations_changed.connect(self.refresh)

    # --- Daten ---
    def refresh(self) -> None:
        self._convs = self.ctx.state.db.list_conversations(limit=300)
        self._render()

    def _render(self) -> None:
        query = self.search.text().strip().lower()
        now = datetime.now().astimezone()
        self.list.clear()
        last_group = None
        for c in self._convs:
            title = c.get("title") or "Chat"
            if query and query not in title.lower():
                continue
            group = _group(c.get("updated_at"), now)
            if group != last_group:
                head = QListWidgetItem(group)
                head.setFlags(Qt.ItemFlag.NoItemFlags)
                f = QFont(self.font())
                f.setPointSizeF(9)
                f.setWeight(QFont.Weight.DemiBold)
                head.setFont(f)
                head.setForeground(QColor(theme.pick(*theme.TEXT_TERTIARY)))
                head.setSizeHint(QSize(0, 30))
                self.list.addItem(head)
                last_group = group
            it = QListWidgetItem(title)
            it.setData(ROLE_ID, c["id"])
            it.setToolTip(title)
            it.setSizeHint(QSize(0, 36))
            self.list.addItem(it)
            if c["id"] == self.current_id:
                it.setSelected(True)
                self.list.setCurrentItem(it)
        if not self._convs:
            empty = QListWidgetItem("Noch keine Chats")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            empty.setForeground(QColor(theme.pick(*theme.TEXT_TERTIARY)))
            self.list.addItem(empty)

    def select(self, conv_id: str | None) -> None:
        self.current_id = conv_id
        self.list.clearSelection()
        for i in range(self.list.count()):
            it = self.list.item(i)
            if conv_id and it.data(ROLE_ID) == conv_id:
                self.list.setCurrentItem(it)
                return

    # --- Interaktion ---
    def _clicked(self, item: QListWidgetItem) -> None:
        cid = item.data(ROLE_ID)
        if cid:
            self.current_id = cid
            self.conversation_selected.emit(cid)

    def _menu(self, pos: QPoint) -> None:
        item = self.list.itemAt(pos)
        if not item or not item.data(ROLE_ID):
            return
        cid = item.data(ROLE_ID)
        menu = RoundMenu(parent=self)
        menu.addAction(Action(FluentIcon.EDIT, "Umbenennen", triggered=lambda: self._rename(cid, item.text())))
        menu.addAction(Action(FluentIcon.DELETE, "Löschen", triggered=lambda: self._delete(cid, item.text())))
        menu.exec(self.list.mapToGlobal(pos))

    def _rename(self, cid: str, title: str) -> None:
        dlg = RenameDialog(title, self.window())
        if dlg.exec() and dlg.edit.text().strip():
            self.ctx.state.db.rename_conversation(cid, dlg.edit.text())
            self.ctx.signals.conversations_changed.emit()

    def _delete(self, cid: str, title: str) -> None:
        if not self.ctx.confirm(f"„{title}“ wird endgültig gelöscht.", "Chat löschen?"):
            return
        self.ctx.state.db.delete_conversation(cid)
        if cid == self.current_id:
            self.current_id = None
            self.new_chat_requested.emit()
        self.ctx.signals.conversations_changed.emit()
