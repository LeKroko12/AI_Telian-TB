"""Hauptfenster im Windows-11-Stil: links der Chatverlauf, rechts der Chat – Einstellungen ersetzen beides bei Bedarf."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QProcess
from PySide6.QtGui import QCloseEvent, QGuiApplication, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import IndeterminateProgressBar, MessageBox
from qfluentwidgets.window.fluent_window import FluentWidget

from tlv_ai.core.state import AppState
from tlv_ai.desktop import theme
from tlv_ai.desktop.root import save_root
from tlv_ai.desktop.views.chat_view import ChatView
from tlv_ai.desktop.views.settings_view import SettingsNav, SettingsView
from tlv_ai.desktop.views.sidebar import ChatSidebar
from tlv_ai.desktop.widgets import Ctx
from tlv_ai.desktop.workers import JobRunner


class MainWindow(FluentWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.setWindowTitle("TLV")
        icon = Path(__file__).with_name("tlv.ico")
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1320, 840)
        self.setMinimumSize(980, 640)
        # Mica gibt es nur unter Windows 11 mit echtem Fenster; sonst ruhige Flächenfarbe
        if QGuiApplication.platformName() != "windows":
            self.setMicaEffectEnabled(False)
        self.setCustomBackgroundColor("#f3f3f3", "#202020")

        self.jobs = JobRunner(self)
        self.ctx = Ctx(state=state, jobs=self.jobs, window=self)

        # --- Aufbau ---
        root = QHBoxLayout(self)
        root.setContentsMargins(0, self.titleBar.height(), 0, 0)
        root.setSpacing(0)

        self.sidebar = ChatSidebar(self.ctx)
        self.settings_nav = SettingsNav()
        self.left = QStackedWidget()
        self.left.addWidget(self.sidebar)
        self.left.addWidget(self.settings_nav)
        self.left.setFixedWidth(272)
        root.addWidget(self.left)

        self.layer = QFrame()
        self.layer.setObjectName("ContentLayer")
        theme.themed(
            self.layer,
            "#ContentLayer { background: #f9f9f9; border: 1px solid #e5e5e5; border-right: none; border-bottom: none; border-top-left-radius: 8px; }",
            "#ContentLayer { background: #272727; border: 1px solid #1d1d1d; border-right: none; border-bottom: none; border-top-left-radius: 8px; }",
        )
        ll = QVBoxLayout(self.layer)
        ll.setContentsMargins(1, 1, 0, 0)
        ll.setSpacing(0)
        self.busy = IndeterminateProgressBar(start=False)
        self.busy.setFixedHeight(3)
        self.busy.hide()
        ll.addWidget(self.busy)
        self.pages = QStackedWidget()
        self.chat = ChatView(self.ctx)
        self.settings = SettingsView(self.ctx, self.change_root)
        self.pages.addWidget(self.chat)
        self.pages.addWidget(self.settings)
        ll.addWidget(self.pages, 1)
        root.addWidget(self.layer, 1)
        self.titleBar.raise_()

        # Kurzzugriff für Tests & Navigation
        self.views: dict[str, QWidget] = {"chat": self.chat, **self.settings.pages}

        # --- Verbindungen ---
        self.sidebar.conversation_selected.connect(self.chat.open_conversation)
        self.sidebar.new_chat_requested.connect(self.chat.new_chat)
        self.sidebar.settings_requested.connect(lambda: self.show_view("general"))
        self.chat.conversation_changed.connect(self.sidebar.select)
        self.settings_nav.back_requested.connect(lambda: self.show_view("chat"))
        self.settings_nav.page_selected.connect(self.show_view)
        self.jobs.busy_changed.connect(self._on_busy)

        for keys, fn in (
            ("Ctrl+N", lambda: (self.show_view("chat"), self.chat.new_chat())),
            ("Ctrl+,", lambda: self.show_view("general")),
            ("Esc", lambda: self.pages.currentWidget() is self.settings and self.show_view("chat")),
            ("F5", self._refresh_current),
        ):
            QShortcut(QKeySequence(keys), self, activated=fn)

        self.sidebar.refresh()
        self.show_view("chat")

    # --- Navigation ---
    def show_view(self, key: str) -> None:
        if key == "chat":
            self.left.setCurrentWidget(self.sidebar)
            self.pages.setCurrentWidget(self.chat)
            self.chat.refresh()
            return
        self.left.setCurrentWidget(self.settings_nav)
        self.settings_nav.select(key)
        self.pages.setCurrentWidget(self.settings)
        self.settings.show_page(key)

    def _refresh_current(self) -> None:
        if self.pages.currentWidget() is self.chat:
            self.chat.refresh()
            self.sidebar.refresh()
        else:
            page = self.settings.currentWidget()
            if hasattr(page, "refresh"):
                page.refresh()

    def notify(self, msg: str) -> None:
        self.ctx.notify(msg)

    def _on_busy(self, count: int, label: str) -> None:
        self.busy.setVisible(count > 0)
        if count > 0:
            self.busy.start()
            self.busy.setToolTip(label)
        else:
            self.busy.stop()

    # --- Projektordner ---
    def change_root(self) -> None:
        current = Path(self.state.config_manager.root)
        folder = QFileDialog.getExistingDirectory(self, "Projektordner wählen", str(current))
        if not folder or Path(folder).resolve() == current.resolve():
            return
        if self.state.trainer.is_running:
            self.ctx.error("Bitte zuerst das laufende Training stoppen.")
            return
        box = MessageBox("Neu starten?", "TLV startet jetzt mit dem neuen Projektordner neu.", self)
        box.yesButton.setText("Neu starten")
        box.cancelButton.setText("Abbrechen")
        if not box.exec():
            return
        save_root(Path(folder))
        os.environ.pop("TLV_AI_ROOT", None)
        args = sys.argv[1:] if getattr(sys, "frozen", False) else ["-m", "tlv_ai.desktop"]
        QProcess.startDetached(sys.executable, args, folder)
        self.close()

    # --- Beenden ---
    def closeEvent(self, e: QCloseEvent) -> None:  # noqa: N802
        if self.state.trainer.is_running:
            box = MessageBox("Training läuft", "Training stoppen (der Stand wird gespeichert) und TLV beenden?", self)
            box.yesButton.setText("Stoppen und beenden")
            box.cancelButton.setText("Weiterlaufen lassen")
            if not box.exec():
                e.ignore()
                return
            self.state.trainer.stop()
            thread = getattr(self.state.trainer, "_thread", None)
            if thread is not None:
                thread.join(timeout=120)
        e.accept()

