"""Gemeinsame UI-Bausteine im Windows-11-Stil: App-Kontext, Seiten, Einstellungszeilen, Tabellen, Loss-Chart."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QItemSelectionModel, QMargins, QObject, QPointF, QRegularExpression, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QRegularExpressionValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    FluentIconBase,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBox,
    SettingCard,
    SmoothScrollArea,
    StrongBodyLabel,
    TableWidget,
    TitleLabel,
    isDarkTheme,
    qconfig,
    themeColor,
)

from tlv_ai.core.state import AppState
from tlv_ai.desktop import theme
from tlv_ai.desktop.workers import JobRunner


# --- Formatierung ---
def fmt_bytes(n: float | int | None) -> str:
    if not n:
        return "0 B"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}".replace(".", ",")
        size /= 1024
    return f"{size:.1f} TB"


def fmt_num(n: float | int | None) -> str:
    if n is None:
        return "–"
    n = float(n)
    if abs(n) >= 1e9:
        return f"{n / 1e9:.2f} Mrd.".replace(".", ",", 1)
    if abs(n) >= 1e6:
        return f"{n / 1e6:.1f} Mio.".replace(".", ",", 1)
    return f"{n:,.0f}".replace(",", ".")


def fmt_loss(v: float | None) -> str:
    return "–" if v is None else f"{v:.3f}"


def fmt_date(iso: str | None) -> str:
    if not iso:
        return "–"
    d = iso.replace("T", " ")[:16]
    return f"{d[8:10]}.{d[5:7]}.{d[0:4]} {d[11:16]}" if len(d) >= 16 else d


# --- App-Kontext ---
class AppSignals(QObject):
    model_changed = Signal()
    data_changed = Signal()
    conversations_changed = Signal()


@dataclass
class Ctx:
    """Gemeinsamer Kontext aller Ansichten (Zustand, Hintergrund-Jobs, Meldungen)."""

    state: AppState
    jobs: JobRunner
    window: QWidget
    signals: AppSignals = field(default_factory=AppSignals)

    def notify(self, msg: str) -> None:
        InfoBar.success("", msg, duration=3500, position=InfoBarPosition.BOTTOM_RIGHT, parent=self.window)

    def error(self, msg: str, title: str = "Fehler") -> None:
        InfoBar.error(title, msg, duration=9000, position=InfoBarPosition.BOTTOM_RIGHT, parent=self.window)

    def confirm(self, text: str, title: str = "Bitte bestätigen") -> bool:
        box = MessageBox(title, text, self.window)
        box.yesButton.setText("Ja")
        box.cancelButton.setText("Abbrechen")
        return bool(box.exec())

    def run(
        self,
        fn: Callable[[], Any],
        on_done: Callable[[Any], None] | None = None,
        label: str = "Arbeite …",
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        def _err(msg: str) -> None:
            if on_error:
                on_error(msg)
            self.error(msg)

        self.jobs.run(fn, on_done, _err, label)


# --- Texte ---
def secondary(text: str = "", wrap: bool = True) -> CaptionLabel:
    lbl = CaptionLabel(text)
    lbl.setTextColor(QColor(theme.TEXT_SECONDARY[0]), QColor(theme.TEXT_SECONDARY[1]))
    lbl.setWordWrap(wrap)
    return lbl


def body(text: str = "", wrap: bool = True) -> BodyLabel:
    lbl = BodyLabel(text)
    lbl.setWordWrap(wrap)
    return lbl


def section(text: str) -> StrongBodyLabel:
    lbl = StrongBodyLabel(text)
    lbl.setContentsMargins(2, 14, 0, 2)
    return lbl


def hrow(*widgets: QWidget | None, spacing: int = 8) -> QHBoxLayout:
    """Horizontale Reihe; ``None`` fügt einen dehnbaren Abstand ein."""
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        if w is None:
            lay.addStretch(1)
        else:
            lay.addWidget(w)
    return lay


# --- Seiten ---
class Page(QWidget):
    """Einstellungsseite: Titel, optionale Beschreibung, Aktionen rechts, darunter Inhalt."""

    def __init__(self, title: str, subtitle: str = "", actions: Iterable[QWidget] = (), scroll: bool = False) -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(36, 22, 36, 24)
        outer.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(8)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(TitleLabel(title))
        if subtitle:
            col.addWidget(secondary(subtitle))
        head.addLayout(col, 1)
        for a in actions:
            head.addWidget(a, 0, Qt.AlignmentFlag.AlignBottom)
        outer.addLayout(head)
        outer.addSpacing(14)

        if scroll:
            area = SmoothScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.Shape.NoFrame)
            area.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }")
            inner = QWidget()
            inner.setStyleSheet("background: transparent;")
            self.content = QVBoxLayout(inner)
            self.content.setContentsMargins(0, 0, 10, 10)
            self.content.setSpacing(4)
            area.setWidget(inner)
            outer.addWidget(area, 1)
        else:
            self.content = QVBoxLayout()
            self.content.setSpacing(8)
            outer.addLayout(self.content, 1)

    def add(self, w: QWidget, stretch: int = 0) -> None:
        self.content.addWidget(w, stretch)

    def add_layout(self, lay: Any, stretch: int = 0) -> None:
        self.content.addLayout(lay, stretch)


class SettingRow(SettingCard):
    """Einstellungszeile wie in den Windows-Einstellungen: Icon, Titel, Beschreibung, Bedienelement rechts."""

    def __init__(self, icon: FluentIconBase, title: str, content: str = "", *widgets: QWidget) -> None:
        super().__init__(icon, title, content or None)
        for w in widgets:
            self.hBoxLayout.addWidget(w, 0, Qt.AlignmentFlag.AlignRight)
            self.hBoxLayout.addSpacing(8)
        self.hBoxLayout.addSpacing(8)


# --- Zahlenfeld ---
class NumberBox(LineEdit):
    """Zahlenfeld im Fluent-Stil (Ersatz für SpinBox, deren Text unter Qt 6.12 nicht gezeichnet wird).

    Pfeil hoch/runter und Mausrad ändern den Wert um ``step``. Getippte Werte (auch mit deutschem
    Komma) werden bei Enter, beim Verlassen des Felds und spätestens beim Auslesen über ``value()``
    übernommen und auf den erlaubten Bereich begrenzt.
    """

    valueChanged = Signal(float)

    def __init__(self, lo: float = 0, hi: float = 100, value: float = 0, step: float = 1, decimals: int = 0, width: int = 110) -> None:
        super().__init__()
        self._lo, self._hi, self._step, self._dec = lo, hi, step, decimals
        self._value = value
        self._committing = False
        self.setFixedWidth(width)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._update_validator()
        self.editingFinished.connect(self._commit)
        self.setValue(value)

    def _update_validator(self) -> None:
        # Bewusst nur ein Zeichen-Filter statt QDoubleValidator/QIntValidator: Diese lehnen das deutsche
        # Komma ab bzw. melden Zwischenstände als "Intermediate", wodurch Qt kein editingFinished sendet.
        sign = "-?" if self._lo < 0 else ""
        pattern = rf"^{sign}[0-9]*[.,]?[0-9]*$" if self._dec else rf"^{sign}[0-9]*$"
        self.setValidator(QRegularExpressionValidator(QRegularExpression(pattern), self))

    def _fmt(self, v: float) -> str:
        return f"{v:.{self._dec}f}" if self._dec else str(int(round(v)))

    def value(self) -> Any:
        self._commit()  # noch nicht übernommene Eingabe (z. B. direkter Klick auf einen Button) berücksichtigen
        return round(self._value, self._dec) if self._dec else int(round(self._value))

    def setValue(self, v: float) -> None:  # noqa: N802 (Qt-Stil)
        v = min(max(float(v), self._lo), self._hi)
        changed = v != self._value
        self._value = v
        self.setText(self._fmt(v))
        if changed:
            self.valueChanged.emit(v)

    def setRange(self, lo: float, hi: float) -> None:  # noqa: N802
        self._lo, self._hi = lo, hi
        self._update_validator()
        self.setValue(self._value)

    def setMaximum(self, hi: float) -> None:  # noqa: N802
        self.setRange(self._lo, hi)

    def setSingleStep(self, step: float) -> None:  # noqa: N802
        self._step = step

    def _commit(self) -> None:
        if self._committing:
            return
        text = self.text().strip()
        if text == self._fmt(self._value):
            return
        self._committing = True
        try:
            try:
                self.setValue(float(text.replace(",", ".")))
            except ValueError:
                self.setText(self._fmt(self._value))
        finally:
            self._committing = False

    def focusOutEvent(self, e: Any) -> None:  # noqa: N802
        self._commit()
        super().focusOutEvent(e)

    def keyPressEvent(self, e: Any) -> None:  # noqa: N802
        if e.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self._commit()
            self.setValue(self._value + (self._step if e.key() == Qt.Key.Key_Up else -self._step))
            return
        super().keyPressEvent(e)

    def wheelEvent(self, e: Any) -> None:  # noqa: N802
        if not self.hasFocus():
            e.ignore()
            return
        self._commit()
        self.setValue(self._value + (self._step if e.angleDelta().y() > 0 else -self._step))


# --- Tabellen ---
class DataTable(TableWidget):
    """Schreibgeschützte Fluent-Tabelle; jede Zeile trägt ihr Datenobjekt."""

    def __init__(self, headers: Sequence[str], stretch_col: int = 0, multi: bool = False) -> None:
        super().__init__()
        self.setColumnCount(len(headers))
        self.setHorizontalHeaderLabels(list(headers))
        self.setBorderVisible(True)
        self.setBorderRadius(8)
        self.setWordWrap(False)
        self.verticalHeader().hide()
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection if multi else QAbstractItemView.SelectionMode.SingleSelection
        )
        hh = self.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(stretch_col, QHeaderView.ResizeMode.Stretch)
        self._rows: list[Any] = []

    @staticmethod
    def _key(obj: Any) -> Any:
        """Stabiler Schlüssel einer Zeile (Datensätze/Modelle: id, Tokenizer/Shards: path)."""
        return (obj.get("id") or obj.get("path")) if isinstance(obj, dict) else None

    def set_rows(self, rows: Sequence[Any], cells: Callable[[Any], Sequence[Any]]) -> None:
        # Qt merkt sich die Markierung pro Zeilennummer. Ohne Abgleich zeigt sie nach dem Neuladen auf ein
        # anderes Objekt (z. B. nach „Auswahl entfernen“ auf den nächsten Datensatz) – daher über den Schlüssel halten.
        keep = {k for o in self.selected_all() if (k := self._key(o)) is not None}
        self._rows = list(rows)
        self.setRowCount(len(self._rows))
        for r, obj in enumerate(self._rows):
            for c, val in enumerate(cells(obj)):
                item = QTableWidgetItem("" if val is None else str(val))
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(r, c, item)
        target = [r for r, obj in enumerate(self._rows) if self._key(obj) in keep]
        if target != sorted(i.row() for i in self.selectionModel().selectedRows()):
            sm = self.selectionModel()
            sm.clearSelection()
            flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
            for r in target:
                sm.select(self.model().index(r, 0), flags)
        self.updateSelectedRows()  # Fluent-Delegate zeichnet die Markierung nach

    def row_obj(self, row: int) -> Any | None:
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def selected(self) -> Any | None:
        rows = self.selectionModel().selectedRows()
        return self.row_obj(rows[0].row()) if rows else None

    def selected_all(self) -> list[Any]:
        return [o for i in self.selectionModel().selectedRows() if (o := self.row_obj(i.row())) is not None]


# --- Loss-Chart ---
class LossChart(QChartView):
    """Schlichter Linienchart für Train-/Val-Loss, passt sich Hell/Dunkel an."""

    def __init__(self) -> None:
        chart = QChart()
        chart.setBackgroundVisible(False)
        chart.setPlotAreaBackgroundVisible(False)
        chart.setMargins(QMargins(0, 0, 0, 0))
        chart.legend().setAlignment(Qt.AlignmentFlag.AlignTop)
        self.train = QLineSeries(name="Train-Loss")
        self.val = QLineSeries(name="Val-Loss")
        chart.addSeries(self.train)
        chart.addSeries(self.val)
        self.ax = QValueAxis()
        self.ay = QValueAxis()
        self.ax.setLabelFormat("%d")
        self.ay.setLabelFormat("%.2f")
        chart.addAxis(self.ax, Qt.AlignmentFlag.AlignBottom)
        chart.addAxis(self.ay, Qt.AlignmentFlag.AlignLeft)
        for s in (self.train, self.val):
            s.attachAxis(self.ax)
            s.attachAxis(self.ay)
        super().__init__(chart)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: transparent; border: none;")
        self.clear()
        self._restyle()
        # Abgesichert gegen bereits zerstörte Charts; trennt sich bei destroyed automatisch
        theme.on_theme_change(self, self._restyle, qconfig.themeChanged, qconfig.themeColorChanged)

    def _restyle(self, *_: Any) -> None:
        dark = isDarkTheme()
        text = QColor(theme.TEXT_SECONDARY[1] if dark else theme.TEXT_SECONDARY[0])
        grid = QColor(255, 255, 255, 22) if dark else QColor(0, 0, 0, 18)
        self.train.setPen(QPen(themeColor(), 2))
        self.val.setPen(QPen(QColor(theme.SUCCESS[1] if dark else theme.SUCCESS[0]), 2))
        self.chart().legend().setLabelColor(text)
        for ax in (self.ax, self.ay):
            ax.setLabelsColor(text)
            ax.setGridLineColor(grid)
            ax.setLinePenColor(grid)

    def clear(self) -> None:
        self.train.clear()
        self.val.clear()
        self.ax.setRange(0, 10)
        self.ay.setRange(0, 5)

    def add_point(self, step: int, train: float | None, val: float | None) -> None:
        if train is not None:
            self.train.append(QPointF(step, train))
            if self.train.count() > 2000:
                self.train.removePoints(0, self.train.count() - 2000)
        if val is not None:
            self.val.append(QPointF(step, val))
        self._rescale()

    def set_points(self, points: list[tuple[int, float | None, float | None]]) -> None:
        self.train.replace([QPointF(s, t) for s, t, _ in points if t is not None])
        self.val.replace([QPointF(s, v) for s, _, v in points if v is not None])
        self._rescale()

    def _rescale(self) -> None:
        pts = self.train.points() + self.val.points()
        if not pts:
            return
        xs = [p.x() for p in pts]
        ys = [p.y() for p in pts]
        self.ax.setRange(min(xs), max(max(xs), min(xs) + 1))
        lo, hi = min(ys), max(ys)
        pad = max((hi - lo) * 0.08, 0.05)
        self.ay.setRange(max(0.0, lo - pad), hi + pad)
