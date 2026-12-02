"""Chat: zentrierte Unterhaltung, Live-Streaming, Agent-Freigaben und Feedback."""

from __future__ import annotations

import json
import threading
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QActionGroup, QColor, QGuiApplication, QKeyEvent, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import (
    Action,
    BodyLabel,
    CheckableMenu,
    ComboBox,
    FluentIcon,
    MenuIndicatorType,
    MessageBoxBase,
    PlainTextEdit,
    PrimaryToolButton,
    SegmentedWidget,
    SmoothScrollArea,
    SubtitleLabel,
    TitleLabel,
    ToolTipFilter,
    TransparentDropDownPushButton,
    TransparentPushButton,
    TransparentTogglePushButton,
    TransparentToolButton,
)

from tlv_ai import services
from tlv_ai.agent.tools import ToolRequest
from tlv_ai.desktop import theme
from tlv_ai.desktop.widgets import Ctx, secondary
from tlv_ai.desktop.workers import EventBridge
from tlv_ai.inference.effort import DEFAULT_EFFORT, EFFORT_LEVELS, EFFORT_PROFILES

COLUMN_WIDTH = 780
EFFORT_ICONS = {"low": FluentIcon.SPEED_OFF, "medium": FluentIcon.SPEED_MEDIUM, "high": FluentIcon.SPEED_HIGH}


# --- Dialoge ---
class DiffHighlighter(QSyntaxHighlighter):
    def highlightBlock(self, text: str) -> None:  # noqa: N802 (Qt-API)
        if text.startswith("+") and not text.startswith("+++"):
            color = theme.pick(*theme.SUCCESS)
        elif text.startswith("-") and not text.startswith("---"):
            color = theme.pick(*theme.CRITICAL)
        else:
            return
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        self.setFormat(0, len(text), fmt)


def code_box(text: str, max_height: int = 240) -> PlainTextEdit:
    box = PlainTextEdit()
    box.setPlainText(text)
    box.setReadOnly(True)
    box.setFont(theme.mono_font(9))
    lines = len(text.splitlines()) or 1
    box.setFixedHeight(min(max_height, 22 + lines * box.fontMetrics().lineSpacing()))
    return box


class ApprovalDialog(MessageBoxBase):
    """Fragt vor Schreib-/Shell-Aktionen des Agents nach – mit Vorschau der Änderungen."""

    def __init__(self, data: dict[str, Any], parent: QWidget) -> None:
        super().__init__(parent)
        self.viewLayout.setSpacing(8)
        self.viewLayout.addWidget(SubtitleLabel("Aktion zulassen?"))
        self.viewLayout.addWidget(BodyLabel(f"Der Agent möchte „{data.get('name')}“ ausführen ({data.get('category')})."))
        if data.get("preview"):
            self.viewLayout.addWidget(secondary(str(data["preview"])))
        args = data.get("arguments") or {}
        if args:
            self.viewLayout.addWidget(code_box(json.dumps(args, ensure_ascii=False, indent=2), 140))
        if data.get("diff"):
            box = code_box(str(data["diff"]), 320)
            DiffHighlighter(box.document())
            self.viewLayout.addWidget(box)
        self.yesButton.setText("Zulassen")
        self.cancelButton.setText("Ablehnen")
        self.widget.setMinimumWidth(620)


class CorrectionDialog(MessageBoxBase):
    """„Antwort verbessern“: bessere Antwort erfassen → DPO-Trainingspaar."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.viewLayout.addWidget(SubtitleLabel("Antwort verbessern"))
        self.viewLayout.addWidget(secondary("Wie hätte eine gute Antwort gelautet? Sie wird als Trainingsbeispiel (DPO) gespeichert."))
        self.edit = PlainTextEdit()
        self.edit.setMinimumHeight(140)
        self.viewLayout.addWidget(self.edit)
        self.yesButton.setText("Speichern")
        self.cancelButton.setText("Abbrechen")
        self.widget.setMinimumWidth(560)


# --- Nachrichten ---
class Expander(QWidget):
    """Dezenter Ausklapper für Gedankengang, Tool-Aufrufe und Quellen."""

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.btn = TransparentPushButton(FluentIcon.CHEVRON_RIGHT_MED, "")
        self.btn.clicked.connect(self._flip)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.hide()
        lay.addWidget(self.btn, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(self.body)
        # theme.themed() meldet sich beim Zerstören (Chat-Wechsel / „Neuer Chat“) wieder ab
        theme.themed(self.body, *(
            f"font-family: {theme.MONO}; font-size: 8.5pt; color: {theme.TEXT_SECONDARY[i]};"
            f"background: {theme.SUBTLE_FILL[i]}; border-radius: 6px; padding: 8px 10px;"
            for i in (0, 1)
        ))
        self.hide()

    def _flip(self) -> None:
        vis = not self.body.isVisible()
        self.body.setVisible(vis)
        self.btn.setIcon(FluentIcon.CHEVRON_DOWN_MED if vis else FluentIcon.CHEVRON_RIGHT_MED)

    def set(self, title: str, text: str) -> None:
        self.btn.setText(title)
        self.body.setText(text)
        self.setVisible(bool(text))


def _tool_text(events: list[dict[str, Any]]) -> str:
    out = []
    for ev in events:
        status = "ok" if ev.get("ok") else ("abgelehnt" if ev.get("approved") is False else "Fehler")
        res = str(ev.get("output") or ev.get("error") or "").strip()
        res = res[:600] + (" …" if len(res) > 600 else "")
        out.append(f"{ev.get('name')}  {json.dumps(ev.get('arguments') or {}, ensure_ascii=False)}  → {status}\n{res}")
    return "\n\n".join(out)


def _rag_text(sources: list[dict[str, Any]]) -> str:
    return "\n".join(f"{s.get('title') or s.get('source_path')}  ·  Score {s.get('score', 0):.3f}" for s in sources)


class UserMessage(QWidget):
    def __init__(self, text: str) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(80, 6, 0, 6)
        lay.addStretch(1)
        self.bubble = QFrame()
        self.bubble.setObjectName("UserBubble")
        bl = QVBoxLayout(self.bubble)
        bl.setContentsMargins(14, 9, 14, 9)
        self.label = BodyLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # Breite am Text ausrichten (bis max. 560 px), damit kurze Sätze nicht früh umbrechen
        widest = max((self.label.fontMetrics().horizontalAdvance(line) for line in text.splitlines() or [""]), default=0)
        self.label.setMinimumWidth(min(widest + 4, 532))
        self.bubble.setMaximumWidth(560)
        bl.addWidget(self.label)
        lay.addWidget(self.bubble)
        theme.themed(
            self.bubble,
            "#UserBubble { background: #e8e8e8; border-radius: 14px; }",
            "#UserBubble { background: #353535; border-radius: 14px; }",
        )


class AssistantMessage(QWidget):
    """Antwort als Fließtext ohne Blase, darunter kleine Aktionen."""

    feedback = Signal(object, int)

    def __init__(self, msg: dict[str, Any]) -> None:
        super().__init__()
        self.msg = msg
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 8)
        lay.setSpacing(4)
        self.rag = Expander()
        self.thought = Expander()
        self.tools = Expander()
        for e in (self.rag, self.thought, self.tools):
            lay.addWidget(e)
        self.status = secondary("Denkt nach …")
        self.status.hide()
        lay.addWidget(self.status)
        self.text = BodyLabel()
        self.text.setTextFormat(Qt.TextFormat.MarkdownText)
        self.text.setWordWrap(True)
        self.text.setOpenExternalLinks(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.text.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.text)

        self.actions = QWidget()
        al = QHBoxLayout(self.actions)
        al.setContentsMargins(0, 2, 0, 0)
        al.setSpacing(2)
        self.copy_btn = self._tool(FluentIcon.COPY, "Kopieren")
        self.good_btn = self._tool(FluentIcon.ACCEPT, "Gute Antwort")
        self.fix_btn = self._tool(FluentIcon.EDIT, "Antwort verbessern")
        self.copy_btn.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.msg.get("content") or ""))
        self.good_btn.clicked.connect(lambda: self.feedback.emit(self, 1))
        self.fix_btn.clicked.connect(lambda: self.feedback.emit(self, -1))
        self.fb_label = secondary("")
        for w in (self.copy_btn, self.good_btn, self.fix_btn):
            al.addWidget(w)
        al.addSpacing(6)
        al.addWidget(self.fb_label)
        al.addStretch(1)
        lay.addWidget(self.actions)
        self.update_from(msg)

    def _tool(self, icon: FluentIcon, tip: str) -> TransparentToolButton:
        b = TransparentToolButton(icon)
        b.setFixedSize(30, 30)
        b.setToolTip(tip)
        b.installEventFilter(ToolTipFilter(b))
        return b

    def update_from(self, msg: dict[str, Any], streaming: bool = False) -> None:
        self.msg = msg
        content = msg.get("content") or ""
        self.text.setText(content)
        self.text.setVisible(bool(content))
        self.status.setVisible(streaming and not content)
        self.thought.set("Gedankengang", msg.get("thought") or "")
        tools = msg.get("tool_events") or []
        self.tools.set(f"{len(tools)} Werkzeug-Aufruf(e)", _tool_text(tools) if tools else "")
        rag = msg.get("rag_sources") or []
        self.rag.set(f"{len(rag)} Quelle(n) aus dem Gedächtnis", _rag_text(rag) if rag else "")
        self.actions.setVisible(not streaming and bool(msg.get("id")))
        # In SQLite ist messages.feedback standardmäßig 0 (nicht NULL) → 0/None heißt „noch nicht bewertet“
        fb = msg.get("feedback")
        self.fb_label.setText({1: "Als gut markiert", -1: "Verbesserung gespeichert"}.get(fb, ""))
        can_rate = fb not in (1, -1)
        self.good_btn.setEnabled(can_rate)
        self.fix_btn.setEnabled(can_rate)


class Composer(QFrame):
    """Eingabefeld mit Modus, Modell, Gedächtnis-Schalter, Effort und Senden/Stopp."""

    submit = Signal()
    effort_changed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("Composer")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 10, 10)
        lay.setSpacing(6)
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Nachricht an TLV")
        self.input.setFixedHeight(28)
        self.input.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.input.textChanged.connect(self._grow)
        self.input.installEventFilter(self)
        lay.addWidget(self.input)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.mode = SegmentedWidget()
        self.mode.addItem("chat", "Chat")
        self.mode.addItem("agent", "Agent")
        self.mode.setFixedWidth(150)
        self.model = ComboBox()
        self.model.setMinimumWidth(180)
        self.model.setToolTip("Modell")
        self.model.installEventFilter(ToolTipFilter(self.model))
        self.memory = TransparentTogglePushButton(FluentIcon.LIBRARY, "Gedächtnis")
        self.memory.setToolTip("Lokales Gedächtnis (RAG) einbeziehen")
        self.memory.installEventFilter(ToolTipFilter(self.memory))
        self.effort = TransparentDropDownPushButton(EFFORT_ICONS[DEFAULT_EFFORT], EFFORT_PROFILES[DEFAULT_EFFORT].label)
        self.effort.setToolTip("Effort: wie lange TLV vor der Antwort nachdenkt")
        self.effort.installEventFilter(ToolTipFilter(self.effort))
        self._effort_level = DEFAULT_EFFORT
        self._effort_actions: dict[str, Action] = {}
        effort_menu = CheckableMenu(parent=self, indicatorType=MenuIndicatorType.RADIO)
        effort_group = QActionGroup(self)
        effort_group.setExclusive(True)
        for level in EFFORT_LEVELS:
            prof = EFFORT_PROFILES[level]
            act = Action(EFFORT_ICONS[level], f"{prof.label}  ·  {prof.description}", self)
            act.setCheckable(True)
            act.triggered.connect(lambda _checked=False, lv=level: self.set_effort(lv, notify=True))
            effort_group.addAction(act)
            effort_menu.addAction(act)
            self._effort_actions[level] = act
        self._effort_actions[DEFAULT_EFFORT].setChecked(True)
        self.effort.setMenu(effort_menu)
        self.send_btn = PrimaryToolButton(FluentIcon.UP)
        self.send_btn.setFixedSize(36, 36)
        self.send_btn.clicked.connect(self.submit.emit)
        row.addWidget(self.mode)
        row.addWidget(self.model)
        row.addWidget(self.memory)
        row.addWidget(self.effort)
        row.addStretch(1)
        row.addWidget(self.send_btn)
        lay.addLayout(row)
        theme.themed(
            self,
            "#Composer { background: #ffffff; border: 1px solid #d9d9d9; border-radius: 14px; }"
            " QPlainTextEdit { background: transparent; border: none; color: #1b1b1b; font-size: 10.5pt; }",
            "#Composer { background: #2c2c2c; border: 1px solid #3d3d3d; border-radius: 14px; }"
            " QPlainTextEdit { background: transparent; border: none; color: #ffffff; font-size: 10.5pt; }",
        )

    def eventFilter(self, obj: Any, e: Any) -> bool:  # noqa: N802
        if obj is self.input and isinstance(e, QKeyEvent) and e.type() == QKeyEvent.Type.KeyPress:
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self.submit.emit()
                return True
        return super().eventFilter(obj, e)

    def _grow(self) -> None:
        doc_h = self.input.document().size().height() * self.input.fontMetrics().lineSpacing()
        self.input.setFixedHeight(int(max(28, min(180, doc_h + 8))))

    def effort_level(self) -> str:
        return self._effort_level

    def set_effort(self, level: str, notify: bool = False) -> None:
        if level not in EFFORT_PROFILES:
            level = DEFAULT_EFFORT
        self._effort_level = level
        self.effort.setText(EFFORT_PROFILES[level].label)
        self.effort.setIcon(EFFORT_ICONS[level])
        self._effort_actions[level].setChecked(True)
        if notify:
            self.effort_changed.emit(level)

    def set_busy(self, busy: bool) -> None:
        self.send_btn.setIcon(FluentIcon.PAUSE_BOLD if busy else FluentIcon.UP)
        self.send_btn.setToolTip("Antwort stoppen" if busy else "Senden (Enter)")


# --- Ansicht ---
class ChatView(QWidget):
    approval_needed = Signal(dict)
    conversation_changed = Signal(object)

    def __init__(self, ctx: Ctx) -> None:
        super().__init__()
        self.ctx = ctx
        self.conv_id: str | None = None
        self.messages: list[dict[str, Any]] = []
        self.items: list[QWidget] = []
        self.stream_widget: AssistantMessage | None = None
        self.stream: dict[str, Any] = {}
        self.cancel_event: threading.Event | None = None
        self.generating = False
        self._pending: dict[str, tuple[threading.Event, dict[str, bool]]] = {}
        self._stick = False
        self._filling_models = False
        self._live_think_steps: set[Any] = set()

        self.bridge = EventBridge(self)
        self.bridge.event.connect(self._on_event)
        self.approval_needed.connect(self._ask_approval)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 18)
        root.setSpacing(0)

        # Verlauf (zentrierte Spalte)
        self.scroll = SmoothScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        host = QWidget()
        host.setStyleSheet("background: transparent;")
        hl = QHBoxLayout(host)
        hl.setContentsMargins(24, 24, 24, 12)
        self.column = QWidget()
        self.column.setMaximumWidth(COLUMN_WIDTH)
        self.col_layout = QVBoxLayout(self.column)
        self.col_layout.setContentsMargins(0, 0, 0, 0)
        self.col_layout.setSpacing(6)
        self.col_layout.addStretch(1)
        hl.addStretch(1)
        hl.addWidget(self.column, 100)
        hl.addStretch(1)
        self.scroll.setWidget(host)
        self.scroll.verticalScrollBar().rangeChanged.connect(self._autoscroll)

        # Leerzustand
        self.empty = QWidget()
        el = QVBoxLayout(self.empty)
        el.addStretch(3)
        hello = TitleLabel("Wie kann ich helfen?")
        hello.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_sub = secondary("", wrap=False)
        self.empty_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(hello)
        el.addWidget(self.empty_sub)
        el.addStretch(2)

        root.addWidget(self.empty, 1)
        root.addWidget(self.scroll, 1)

        # Eingabe (gleiche Spaltenbreite)
        self.composer = Composer()
        self.composer.submit.connect(self.send)
        self.composer.model.currentIndexChanged.connect(self._model_chosen)
        cl = QHBoxLayout()
        cl.setContentsMargins(24, 0, 24, 0)
        cl.addStretch(1)
        self.composer.setMaximumWidth(COLUMN_WIDTH)
        cl.addWidget(self.composer, 100)
        cl.addStretch(1)
        root.addLayout(cl)
        hint = secondary("TLV läuft vollständig lokal. Antworten können Fehler enthalten.", wrap=False)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setContentsMargins(0, 8, 0, 0)
        root.addWidget(hint)

        cfg = ctx.state.config_manager.config
        self.composer.mode.setCurrentItem(cfg.default_mode)
        self.composer.memory.setChecked(cfg.rag_enabled)
        self.composer.set_effort(cfg.effort)
        self.composer.effort_changed.connect(self._effort_chosen)
        ctx.signals.model_changed.connect(self._fill_models)
        ctx.signals.data_changed.connect(self._fill_models)
        self._show_empty(True)

    # Kompatible Kurzzugriffe (Tests & Hauptfenster)
    @property
    def input(self) -> QPlainTextEdit:
        return self.composer.input

    def set_mode(self, mode: str) -> None:
        self.composer.mode.setCurrentItem(mode)

    def _mode(self) -> str:
        item = self.composer.mode.currentItem()
        return "agent" if item is not None and item.text() == "Agent" else "chat"

    def _effort_chosen(self, level: str) -> None:
        # Auswahl merken, damit sie auch nach einem Neustart gilt
        if self.ctx.state.config_manager.config.effort != level:
            self.ctx.state.config_manager.update({"effort": level})

    # --- Modelle ---
    def _fill_models(self) -> None:
        st = self.ctx.state
        active = st.runtime.checkpoint_id if st.runtime.status().get("loaded") else st.config_manager.config.active_checkpoint_id
        self._filling_models = True
        combo = self.composer.model
        combo.clear()
        ckpts = st.db.list_checkpoints()  # inkl. INT8-Exporte – ModelRuntime lädt model_int8.safetensors direkt
        if not ckpts:
            combo.addItem("Kein Modell", userData="")
            combo.setEnabled(False)
        else:
            combo.setEnabled(True)
            for c in ckpts:
                combo.addItem(c["name"], userData=c["id"])
            idx = combo.findData(active) if active else -1
            combo.setCurrentIndex(max(0, idx))
        self._filling_models = False
        name = combo.currentText() if ckpts else "kein Modell – unter Einstellungen › Developer trainieren oder laden"
        self.empty_sub.setText(f"Lokales Modell: {name}")

    def _model_chosen(self, _idx: int) -> None:
        if self._filling_models:
            return
        cid = self.composer.model.currentData()
        st = self.ctx.state
        if not cid or cid == st.config_manager.config.active_checkpoint_id:
            return
        if st.runtime.status().get("loaded") and st.runtime.checkpoint_id != cid:
            st.runtime.unload()
        st.config_manager.update({"active_checkpoint_id": cid})
        self.empty_sub.setText(f"Lokales Modell: {self.composer.model.currentText()}")
        self.ctx.signals.model_changed.emit()

    # --- Verlauf ---
    def refresh(self) -> None:
        self._fill_models()

    def _show_empty(self, on: bool) -> None:
        self.empty.setVisible(on)
        self.scroll.setVisible(not on)

    def _autoscroll(self, _min: int, maximum: int) -> None:
        if self.generating or self._stick:
            self.scroll.verticalScrollBar().setValue(maximum)
            self._stick = False

    def new_chat(self) -> None:
        if self.generating:
            return
        self.conv_id = None
        self._render([])
        self.conversation_changed.emit(None)
        self.input.setFocus()

    def open_conversation(self, cid: str) -> None:
        if self.generating:
            # Sidebar-Auswahl auf den laufenden Chat zurücksetzen, statt still einen anderen markiert zu lassen
            self.conversation_changed.emit(self.conv_id)
            return
        conv = self.ctx.state.db.get_conversation(cid)
        if not conv:
            return
        self.conv_id = cid
        if conv.get("mode") in ("chat", "agent"):
            self.set_mode(conv["mode"])
        self._render([m for m in conv.get("messages", []) if m.get("role") in ("user", "assistant")])
        self.conversation_changed.emit(cid)

    def _render(self, messages: list[dict[str, Any]]) -> None:
        for w in self.items:
            w.setParent(None)
            w.deleteLater()
        self.items = []
        self.messages = list(messages)
        for m in self.messages:
            self._add(m)
        self._show_empty(not self.messages)
        self._stick = True

    def _add(self, msg: dict[str, Any], streaming: bool = False) -> QWidget:
        if msg.get("role") == "user":
            w: QWidget = UserMessage(msg.get("content", ""))
        else:
            w = AssistantMessage(msg)
            w.feedback.connect(self._on_feedback)
            if streaming:
                w.update_from(msg, streaming=True)
        self.col_layout.insertWidget(self.col_layout.count() - 1, w)
        self.items.append(w)
        self._show_empty(False)
        return w

    # --- Senden & Streaming ---
    def send(self) -> None:
        if self.generating:
            self.stop()
            return
        text = self.input.toPlainText().strip()
        if not text:
            return
        st = self.ctx.state
        if st.trainer.is_running:
            self.ctx.error("Während ein Training läuft, ist die GPU belegt. Warte, bis es fertig ist, oder stoppe es unter Einstellungen › Developer › Training.")
            return
        mode = self._mode()
        if not self.conv_id:
            conv = st.db.create_conversation(title=text[:48], mode=mode, checkpoint_id=st.config_manager.config.active_checkpoint_id)
            self.conv_id = conv["id"]
            self.ctx.signals.conversations_changed.emit()
            self.conversation_changed.emit(self.conv_id)
        self.input.clear()
        user_msg = {"role": "user", "content": text}
        self.messages.append(user_msg)
        self._add(user_msg)
        self.stream = {"role": "assistant", "content": "", "thought": "", "tool_events": [], "rag_sources": []}
        self.stream_widget = self._add(dict(self.stream), streaming=True)  # type: ignore[assignment]
        self._set_generating(True)

        cancel = threading.Event()
        self.cancel_event = cancel
        conv_id, use_rag, bridge = self.conv_id, self.composer.memory.isChecked(), self.bridge
        effort = self.composer.effort_level()
        self._live_think_steps = set()

        def approval_cb(req: ToolRequest) -> bool:
            wait = threading.Event()
            holder = {"approved": False}
            self._pending[req.call_id] = (wait, holder)
            self.approval_needed.emit(
                {"call_id": req.call_id, "name": req.name, "category": req.category, "arguments": req.arguments, "preview": req.preview, "diff": req.diff}
            )
            wait.wait(timeout=600.0)
            self._pending.pop(req.call_id, None)
            return holder["approved"]

        def worker() -> None:
            try:
                st.agent.run_turn(
                    conversation_id=conv_id,
                    user_message=text,
                    mode=mode,
                    use_rag=use_rag,
                    effort=effort,
                    on_event=bridge.emit_event,
                    approval_callback=approval_cb,
                    cancel_event=cancel,
                )
            except Exception as exc:  # noqa: BLE001
                bridge.emit_event({"type": "error", "error": str(exc)})

        threading.Thread(target=worker, name="tlv-chat", daemon=True).start()

    def stop(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
        for wait, holder in list(self._pending.values()):
            holder["approved"] = False
            wait.set()

    def _set_generating(self, on: bool) -> None:
        self.generating = on
        self.composer.set_busy(on)

    def _on_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t == "token":
            self.stream["content"] += ev.get("text") or ""
        elif t == "thinking":
            # Medium/High: Gedankengang live mitschreiben (pro Agent-Schritt ein Absatz)
            step = ev.get("step")
            if step not in self._live_think_steps:
                self._live_think_steps.add(step)
                if self.stream["thought"]:
                    self.stream["thought"] += "\n"
            self.stream["thought"] += ev.get("text") or ""
        elif t == "thought":
            if ev.get("step") in self._live_think_steps:
                return  # schon live gestreamt
            self.stream["thought"] = (self.stream["thought"] + "\n" if self.stream["thought"] else "") + (ev.get("text") or "")
        elif t == "rag_context":
            self.stream["rag_sources"] = ev.get("sources") or []
        elif t == "tool_result":
            self.stream["tool_events"].append(ev.get("data") or {})
        elif t == "done":
            msg = ev.get("message") or {}
            if self.stream_widget:
                self.stream_widget.update_from(msg)
            self.messages.append(msg)
            self.stream_widget = None
            self._set_generating(False)
            self.ctx.signals.conversations_changed.emit()
            self.ctx.signals.model_changed.emit()
            return
        elif t == "error":
            self._set_generating(False)
            if self.stream_widget and not self.stream["content"]:
                self.stream_widget.setParent(None)
                self.stream_widget.deleteLater()
                if self.stream_widget in self.items:
                    self.items.remove(self.stream_widget)
            self.stream_widget = None
            self.ctx.error(str(ev.get("error")))
            return
        if self.stream_widget:
            self.stream_widget.update_from(self.stream, streaming=True)

    def _ask_approval(self, data: dict[str, Any]) -> None:
        entry = self._pending.get(data["call_id"])
        if not entry:
            return
        approved = bool(ApprovalDialog(data, self.window()).exec())
        wait, holder = entry
        holder["approved"] = approved
        wait.set()

    # --- Feedback ---
    def _on_feedback(self, widget: AssistantMessage, value: int) -> None:
        msg = widget.msg
        if not msg.get("id"):
            return
        st = self.ctx.state
        if value == 1:
            services.message_feedback(st, msg["id"], 1)
        else:
            dlg = CorrectionDialog(self.window())
            if not dlg.exec():
                return
            idx = self.messages.index(msg) if msg in self.messages else len(self.messages)
            prompt = next((m["content"] for m in reversed(self.messages[:idx]) if m.get("role") == "user"), "")
            chosen = dlg.edit.toPlainText().strip()
            services.message_feedback(st, msg["id"], -1, prompt=prompt, chosen=chosen or None, rejected=msg.get("content"))
        msg["feedback"] = value
        widget.update_from(msg)

