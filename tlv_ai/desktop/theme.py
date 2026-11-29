"""Windows-11-Fluent-Theme: Hell/Dunkel nach System, Windows-Akzentfarbe, ruhige Typografie."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QObject, SignalInstance
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import Theme, isDarkTheme, qconfig, setTheme, setThemeColor
from shiboken6 import isValid

from tlv_ai.desktop.root import load_pref, save_pref

MODES = {"auto": Theme.AUTO, "light": Theme.LIGHT, "dark": Theme.DARK}
MONO = "Consolas, 'Courier New', monospace"


def mono_font(size: float = 9) -> QFont:
    f = QFont("Consolas", 9)
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPointSizeF(size)
    return f
FALLBACK_ACCENT = "#0067c0"  # Standard-Blau von Windows 11


def system_accent() -> QColor:
    try:
        from qframelesswindow.utils import getSystemAccentColor

        color = getSystemAccentColor()
        if color.isValid() and color.name() not in ("#000000", "#ffffff"):
            return color
    except Exception:
        pass
    return QColor(FALLBACK_ACCENT)


def theme_mode() -> str:
    mode = load_pref("theme", "auto") or "auto"
    return mode if mode in MODES else "auto"


def set_theme_mode(mode: str) -> None:
    save_pref("theme", mode)
    setTheme(MODES.get(mode, Theme.AUTO))


def apply_theme(app: QApplication) -> None:
    font = QFont("Segoe UI", 10)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(font)
    setTheme(MODES[theme_mode()])
    setThemeColor(system_accent())


def on_theme_change(owner: QObject, fn: Callable[..., object], *signals: SignalInstance) -> None:
    """Verbindet ``fn`` mit Theme-Signalen und trennt die Verbindung, sobald ``owner`` zerstört wird.

    Ohne diese Abmeldung bleiben Slots an ``qconfig`` hängen und greifen nach ``deleteLater()``
    auf bereits gelöschte C++-Objekte zu (``RuntimeError: Internal C++ object … already deleted``).
    """
    sigs = signals or (qconfig.themeChanged,)

    def guarded(*args: object) -> None:
        if isValid(owner):
            fn(*args)

    def cleanup(*_: object) -> None:
        for sig in sigs:
            try:
                sig.disconnect(guarded)
            except (RuntimeError, TypeError):
                pass

    for sig in sigs:
        sig.connect(guarded)
    owner.destroyed.connect(cleanup)


def themed(widget: QWidget, light_qss: str, dark_qss: str) -> None:
    """Eigenes Stylesheet für normale Qt-Widgets, das beim Wechsel Hell/Dunkel mitwechselt."""

    def apply(*_: object) -> None:
        widget.setStyleSheet(dark_qss if isDarkTheme() else light_qss)

    apply()
    on_theme_change(widget, apply)


def pick(light: str, dark: str) -> str:
    """Wählt die passende Farbe zum aktuellen Hell/Dunkel-Modus."""
    return dark if isDarkTheme() else light


# Häufig genutzte, neutrale Farben (hell, dunkel)
TEXT_SECONDARY = ("#5f5f5f", "#c8c8c8")
TEXT_TERTIARY = ("#8a8a8a", "#9a9a9a")
LAYER = ("rgba(255,255,255,0.55)", "rgba(255,255,255,0.035)")
LAYER_BORDER = ("rgba(0,0,0,0.07)", "rgba(0,0,0,0.25)")
SUBTLE_FILL = ("rgba(0,0,0,0.045)", "rgba(255,255,255,0.07)")
STROKE = ("rgba(0,0,0,0.10)", "rgba(255,255,255,0.09)")
SUCCESS = ("#0f7b0f", "#6ccb5f")
CAUTION = ("#9d5d00", "#fce100")
CRITICAL = ("#c42b1c", "#ff99a4")
