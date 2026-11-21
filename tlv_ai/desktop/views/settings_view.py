"""Einstellungen: Allgemein, Agent & Rechte und der Developer-Bereich (Modelle, Training, Daten, Gedächtnis)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QFileDialog, QListWidgetItem, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import (
    ComboBox,
    FluentIcon,
    ListWidget,
    PlainTextEdit,
    PushButton,
    SimpleCardWidget,
    StrongBodyLabel,
    SwitchButton,
    NavigationPushButton,
    TitleLabel,
    setCustomStyleSheet,
)

from tlv_ai.desktop import theme
from tlv_ai.desktop.views.data_view import DataView
from tlv_ai.desktop.views.models_view import ModelsView
from tlv_ai.desktop.views.rag_view import RagView
from tlv_ai.desktop.views.training_view import TrainingView
from tlv_ai.desktop.widgets import Ctx, NumberBox, Page, SettingRow, section, secondary

ROLE_KEY = Qt.ItemDataRole.UserRole
LIST_QSS = "ListWidget { background: transparent; border: none; }"
ACTIONS = [("allow", "Immer erlauben"), ("ask", "Nachfragen"), ("deny", "Nie erlauben")]

NAV_ITEMS: list[tuple[str | None, str, FluentIcon | None]] = [
    ("general", "Allgemein", FluentIcon.SETTING),
    ("agent", "Agent & Rechte", FluentIcon.ROBOT),
    (None, "Developer", None),
    ("models", "Modelle", FluentIcon.TILES),
    ("training", "Training", FluentIcon.SPEED_HIGH),
    ("data", "Daten & Tokenizer", FluentIcon.DOCUMENT),
    ("memory", "Gedächtnis (RAG)", FluentIcon.LIBRARY),
]


def open_folder(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", str(path)])  # noqa: S603, S607


def combo(items: list[tuple[str, str]], current: str, on_change: Callable[[str], None], width: int = 200) -> ComboBox:
    cb = ComboBox()
    for val, text in items:
        cb.addItem(text, userData=val)
    cb.setCurrentIndex(max(0, cb.findData(current)))
    cb.setMinimumWidth(width)
    cb.currentIndexChanged.connect(lambda _i: on_change(cb.currentData()))
    return cb


# --- Navigation (ersetzt links den Chatverlauf, solange die Einstellungen offen sind) ---
class SettingsNav(QWidget):
    back_requested = Signal()
    page_selected = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(272)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 8, 12)
        lay.setSpacing(6)
        back = NavigationPushButton(FluentIcon.LEFT_ARROW, "Zurück zum Chat", False)
        back.setCompacted(False)
        back.clicked.connect(lambda *_: self.back_requested.emit())
        lay.addWidget(back)
        title = TitleLabel("Einstellungen")
        title.setContentsMargins(10, 8, 0, 8)
        lay.addWidget(title)
        self.list = ListWidget()
        setCustomStyleSheet(self.list, LIST_QSS, LIST_QSS)
        for key, text, icon in NAV_ITEMS:
            it = QListWidgetItem(text)
            if key is None:
                it.setFlags(Qt.ItemFlag.NoItemFlags)
                f = QFont(self.font())
                f.setPointSizeF(9)
                f.setWeight(QFont.Weight.DemiBold)
                it.setFont(f)
                it.setForeground(QColor(theme.pick(*theme.TEXT_TERTIARY)))
                it.setSizeHint(QSize(0, 34))
            else:
                it.setIcon(icon.icon())
                it.setData(ROLE_KEY, key)
                it.setSizeHint(QSize(0, 38))
            self.list.addItem(it)
        self.list.itemClicked.connect(lambda it: it.data(ROLE_KEY) and self.page_selected.emit(it.data(ROLE_KEY)))
        lay.addWidget(self.list, 1)

    def select(self, key: str) -> None:
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(ROLE_KEY) == key:
                self.list.setCurrentItem(it)


# --- Seiten ---
class GeneralPage(Page):
    def __init__(self, ctx: Ctx, change_root: Callable[[], None]) -> None:
        super().__init__("Allgemein", scroll=True)
        self.ctx = ctx
        cfg = ctx.state.config_manager.config

        self.add(section("Darstellung"))
        self.add(
            SettingRow(
                FluentIcon.BRUSH, "Farbmodus", "Hell, dunkel oder wie in Windows eingestellt",
                combo([("auto", "Wie Windows"), ("light", "Hell"), ("dark", "Dunkel")], theme.theme_mode(), theme.set_theme_mode),
            )
        )

        self.add(section("Unterhaltung"))
        self.add(
            SettingRow(
                FluentIcon.CHAT, "Standard-Modus", "Agent darf Dateien lesen/schreiben und Befehle ausführen – mit Rückfrage",
                combo([("chat", "Chat"), ("agent", "Agent")], cfg.default_mode, lambda v: self._save({"default_mode": v})),
            )
        )
        prompt_card = SimpleCardWidget()
        pl = QVBoxLayout(prompt_card)
        pl.setContentsMargins(16, 14, 16, 14)
        pl.addWidget(StrongBodyLabel("Systemanweisung"))
        pl.addWidget(secondary("Grundlegende Anweisung, die jedem Gespräch vorangestellt wird."))
        self.prompt = PlainTextEdit()
        self.prompt.setPlainText(cfg.system_prompt)
        self.prompt.setFixedHeight(96)
        self._prompt_timer = QTimer(self)
        self._prompt_timer.setSingleShot(True)
        self._prompt_timer.timeout.connect(lambda: self._save({"system_prompt": self.prompt.toPlainText().strip()}))
        self.prompt.textChanged.connect(lambda: self._prompt_timer.start(700))
        pl.addWidget(self.prompt)
        self.add(prompt_card)

        self.add(section("Antwortverhalten"))
        s = cfg.sampling
        self.temp = self._dspin(0.0, 2.5, 0.05, s.temperature)
        self.top_p = self._dspin(0.05, 1.0, 0.05, s.top_p)
        self.rep = self._dspin(1.0, 2.0, 0.05, s.repetition_penalty)
        self.top_k = self._spin(0, 1000, 5, s.top_k)
        self.max_tok = self._spin(16, 4096, 32, s.max_new_tokens)
        for icon, title, desc, w in (
            (FluentIcon.PALETTE, "Kreativität (Temperatur)", "Niedrig = sachlich und vorhersehbar, hoch = vielfältiger", self.temp),
            (FluentIcon.FONT_SIZE, "Maximale Antwortlänge", "In Tokens", self.max_tok),
            (FluentIcon.FILTER, "Top-p", "Nur die wahrscheinlichsten Wörter mit dieser Gesamtwahrscheinlichkeit", self.top_p),
            (FluentIcon.FILTER, "Top-k", "Nur die k wahrscheinlichsten Wörter (0 = aus)", self.top_k),
            (FluentIcon.SYNC, "Wiederholungsstrafe", "Verhindert, dass sich Formulierungen wiederholen", self.rep),
        ):
            self.add(SettingRow(icon, title, desc, w))
        for w in (self.temp, self.top_p, self.rep, self.top_k, self.max_tok):
            w.valueChanged.connect(lambda _v: self._save_sampling())

        self.add(section("Projekt"))
        root = Path(ctx.state.config_manager.root)
        change = PushButton("Ändern …")
        change.clicked.connect(change_root)
        open_btn = PushButton(FluentIcon.FOLDER, "Öffnen")
        open_btn.clicked.connect(lambda: open_folder(root))
        self.add(SettingRow(FluentIcon.FOLDER, "Projektordner", str(root), open_btn, change))
        self.content.addStretch(1)

    def _dspin(self, lo: float, hi: float, step: float, val: float) -> NumberBox:
        return NumberBox(lo, hi, val, step, decimals=2)

    def _spin(self, lo: int, hi: int, step: int, val: int) -> NumberBox:
        return NumberBox(lo, hi, val, step)

    def _save(self, patch: dict[str, Any]) -> None:
        try:
            self.ctx.state.config_manager.update(patch)
        except Exception as exc:  # noqa: BLE001
            self.ctx.error(str(exc))

    def _save_sampling(self) -> None:
        self._save(
            {
                "sampling": {
                    "temperature": self.temp.value(),
                    "top_p": self.top_p.value(),
                    "top_k": self.top_k.value(),
                    "repetition_penalty": self.rep.value(),
                    "max_new_tokens": self.max_tok.value(),
                }
            }
        )


class AgentPage(Page):
    def __init__(self, ctx: Ctx) -> None:
        super().__init__("Agent & Rechte", "Lege fest, was der Agent ohne Rückfrage tun darf.", scroll=True)
        self.ctx = ctx
        cfg = ctx.state.config_manager.config
        p = cfg.permissions

        self.add(section("Berechtigungen"))
        for key, icon, title, desc in (
            ("read", FluentIcon.VIEW, "Dateien lesen", "Dateien und Ordner im Arbeitsordner ansehen und durchsuchen"),
            ("write", FluentIcon.EDIT, "Dateien schreiben", "Dateien anlegen oder ändern – mit Vorschau der Änderungen"),
            ("shell", FluentIcon.COMMAND_PROMPT, "Befehle ausführen", "Programme und Skripte in der Konsole starten"),
            ("memory", FluentIcon.SAVE, "Notizen merken", "Fakten dauerhaft im Gedächtnis speichern"),
        ):
            self.add(SettingRow(icon, title, desc, combo(ACTIONS, getattr(p, key), lambda v, k=key: self._save({"permissions": {k: v}}))))

        sandbox = SwitchButton()
        sandbox.setOnText("An")
        sandbox.setOffText("Aus")
        sandbox.setChecked(p.sandbox_strict)
        sandbox.checkedChanged.connect(lambda v: self._save({"permissions": {"sandbox_strict": bool(v)}}))
        self.add(SettingRow(FluentIcon.CERTIFICATE, "Strikte Sandbox", "Zugriff nur innerhalb des Arbeitsordners", sandbox))

        steps = NumberBox(1, 32, p.max_agent_steps)
        steps.valueChanged.connect(lambda v: self._save({"permissions": {"max_agent_steps": int(v)}}))
        self.add(SettingRow(FluentIcon.SPEED_MEDIUM, "Maximale Arbeitsschritte", "Pro Nachricht", steps))

        self.ws_row = SettingRow(FluentIcon.FOLDER, "Arbeitsordner", cfg.workspace_dir, self._button("Ändern …", self._pick_workspace))
        self.add(self.ws_row)

        self.add(section("Gedächtnis"))
        rag = SwitchButton()
        rag.setOnText("An")
        rag.setOffText("Aus")
        rag.setChecked(cfg.rag_enabled)
        rag.checkedChanged.connect(lambda v: self._save({"rag_enabled": bool(v)}))
        self.add(SettingRow(FluentIcon.LIBRARY, "Gedächtnis standardmäßig nutzen", "Passende Notizen und Dokumente in Antworten einbeziehen", rag))
        topk = NumberBox(1, 20, cfg.rag_top_k)
        topk.valueChanged.connect(lambda v: self._save({"rag_top_k": int(v)}))
        self.add(SettingRow(FluentIcon.SEARCH, "Anzahl Fundstellen", "Wie viele Textstellen pro Antwort herangezogen werden", topk))
        self.content.addStretch(1)

    def _button(self, text: str, fn: Callable[[], None]) -> PushButton:
        b = PushButton(text)
        b.clicked.connect(fn)
        return b

    def _pick_workspace(self) -> None:
        cur = self.ctx.state.config_manager.config.workspace_dir
        folder = QFileDialog.getExistingDirectory(self, "Arbeitsordner wählen", cur)
        if folder:
            self._save({"workspace_dir": folder})
            self.ws_row.setContent(folder)

    def _save(self, patch: dict[str, Any]) -> None:
        try:
            self.ctx.state.config_manager.update(patch)
        except Exception as exc:  # noqa: BLE001
            self.ctx.error(str(exc))


class SettingsView(QStackedWidget):
    """Inhalt der Einstellungen; die Navigation liegt in ``SettingsNav``."""

    def __init__(self, ctx: Ctx, change_root: Callable[[], None]) -> None:
        super().__init__()
        self.ctx = ctx
        self.pages: dict[str, QWidget] = {
            "general": GeneralPage(ctx, change_root),
            "agent": AgentPage(ctx),
            "models": ModelsView(ctx),
            "training": TrainingView(ctx),
            "data": DataView(ctx),
            "memory": RagView(ctx),
        }
        for p in self.pages.values():
            self.addWidget(p)

    def show_page(self, key: str) -> None:
        page = self.pages[key]
        self.setCurrentWidget(page)
        if hasattr(page, "refresh"):
            try:
                page.refresh()
            except Exception as exc:  # noqa: BLE001
                self.ctx.error(f"Aktualisieren fehlgeschlagen: {exc}")
