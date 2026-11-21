"""Einstiegspunkt der Desktop-App (``tlv desktop`` bzw. ``TLV-AI.exe``)."""

from __future__ import annotations

import multiprocessing
import sys
import traceback
from pathlib import Path


def _choose_root_dialog() -> Path | None:
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from tlv_ai.desktop.root import default_new_root

    box = QMessageBox()
    box.setWindowTitle("TLV – Projektordner")
    box.setText(
        "<b>Willkommen bei TLV</b><br><br>"
        "Wähle einen Projektordner für Daten, Tokenizer und Checkpoints.<br>"
        "Hast du schon ein Projekt (z. B. den Git-Ordner mit <code>data/</code> und <code>checkpoints/</code>), wähle diesen."
    )
    existing = box.addButton("Vorhandenen Ordner wählen …", QMessageBox.ButtonRole.AcceptRole)
    new = box.addButton(f"Neu anlegen: {default_new_root()}", QMessageBox.ButtonRole.YesRole)
    box.addButton("Abbrechen", QMessageBox.ButtonRole.RejectRole)
    box.exec()
    clicked = box.clickedButton()
    if clicked is new:
        return default_new_root()
    if clicked is existing:
        folder = QFileDialog.getExistingDirectory(None, "Projektordner wählen", str(Path.home()))
        return Path(folder) if folder else None
    return None


def _install_excepthook() -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox

    def hook(exc_type: type[BaseException], exc: BaseException, tb: object) -> None:
        traceback.print_exception(exc_type, exc, tb)  # type: ignore[arg-type]
        if QApplication.instance() is not None:
            QMessageBox.critical(None, "Unerwarteter Fehler", f"{exc_type.__name__}: {exc}")

    sys.excepthook = hook


def _redirect_output_if_windowed() -> None:
    """Fensteranwendung (exe ohne Konsole): stdout/stderr in eine Logdatei umleiten."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    from tlv_ai.desktop.root import SETTINGS_DIR

    try:
        SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
        log = open(SETTINGS_DIR / "tlv-ai.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    except OSError:
        import io

        log = io.StringIO()
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log


def _selftest() -> int:
    """`TLV-AI.exe --selftest`: prüft Projektordner, Datenbank, PyTorch/CUDA und Qt ohne Fenster."""
    import json

    from tlv_ai.core.hardware import inspect_hardware
    from tlv_ai.core.state import create_app_state
    from tlv_ai.desktop import root as root_mod

    project_root = root_mod.find_root()
    report: dict[str, object] = {"project_root": str(project_root)}
    if project_root is not None:
        root_mod.activate_root(project_root)
        state = create_app_state(root=project_root)
        report["checkpoints"] = len(state.db.list_checkpoints())
        report["datasets"] = len(state.db.list_datasets())
    hw = inspect_hardware().model_dump()
    report["cuda"] = hw.get("cuda_available")
    report["gpu"] = hw.get("gpu_name")
    from PySide6 import __version__ as qt_version
    from PySide6.QtCharts import QChart  # noqa: F401 – Import-Test

    report["pyside6"] = qt_version
    print(json.dumps(report, ensure_ascii=False))
    return 0


def main() -> int:
    multiprocessing.freeze_support()
    _redirect_output_if_windowed()
    if "--selftest" in sys.argv:
        return _selftest()

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication, QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox

    from tlv_ai.desktop import root as root_mod
    from tlv_ai.desktop.theme import apply_theme

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("TLV")
    app.setOrganizationName("TLV-AI")
    icon_path = Path(__file__).with_name("tlv.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    apply_theme(app)
    _install_excepthook()

    project_root = root_mod.find_root()
    if project_root is None:
        project_root = _choose_root_dialog()
        if project_root is None:
            return 0
        root_mod.save_root(project_root)
    root_mod.activate_root(project_root)

    try:
        from tlv_ai.core.state import create_app_state
        from tlv_ai.desktop.main_window import MainWindow

        state = create_app_state(root=project_root)
        window = MainWindow(state)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        QMessageBox.critical(None, "Start fehlgeschlagen", f"Die App konnte nicht gestartet werden:\n\n{exc}\n\nProjektordner: {project_root}")
        return 1

    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
