"""Hintergrund-Jobs & thread-sichere Event-Brücke zur UI."""

from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal


class _JobSignals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Job(QRunnable):
    def __init__(self, fn: Callable[[], Any], signals: _JobSignals) -> None:
        super().__init__()
        self.fn = fn
        self.signals = signals
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as exc:  # noqa: BLE001 – Fehler gehen als Meldung an die UI
            traceback.print_exc()
            self.signals.failed.emit(str(exc) or exc.__class__.__name__)
            return
        self.signals.done.emit(result)


class JobRunner(QObject):
    """Führt Funktionen im Thread-Pool aus; Callbacks laufen im UI-Thread."""

    busy_changed = Signal(int, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pool = QThreadPool.globalInstance()
        self._alive: set[_JobSignals] = set()
        self._labels: list[str] = []

    @property
    def busy_count(self) -> int:
        return len(self._labels)

    def run(
        self,
        fn: Callable[[], Any],
        on_done: Callable[[Any], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        label: str = "",
    ) -> None:
        signals = _JobSignals()
        self._alive.add(signals)
        self._labels.append(label)
        self.busy_changed.emit(len(self._labels), label)

        def finish() -> None:
            self._alive.discard(signals)
            if label in self._labels:
                self._labels.remove(label)
            self.busy_changed.emit(len(self._labels), self._labels[-1] if self._labels else "")

        def handle_done(result: Any) -> None:
            finish()
            if on_done:
                on_done(result)

        def handle_failed(msg: str) -> None:
            finish()
            if on_error:
                on_error(msg)

        signals.done.connect(handle_done)
        signals.failed.connect(handle_failed)
        self.pool.start(_Job(fn, signals))


class EventBridge(QObject):
    """Leitet Events aus beliebigen Threads per Qt-Signal sicher in den UI-Thread."""

    event = Signal(dict)

    def emit_event(self, ev: dict[str, Any]) -> None:
        self.event.emit(ev)
