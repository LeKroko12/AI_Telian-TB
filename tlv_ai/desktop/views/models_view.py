"""Developer › Modelle: Checkpoints laden, exportieren, löschen und zwei Modelle vergleichen."""

from __future__ import annotations

import html
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSplitter, QVBoxLayout, QWidget
from qfluentwidgets import ComboBox, FluentIcon, PlainTextEdit, PrimaryPushButton, PushButton, TextBrowser

from tlv_ai import services
from tlv_ai.core.hardware import current_vram_snapshot, inspect_hardware
from tlv_ai.desktop import theme
from tlv_ai.desktop.widgets import Ctx, DataTable, Page, fmt_date, fmt_loss, fmt_num, hrow, section, secondary

STAGE_LABELS = {"pretrain": "Pre-Training", "sft": "SFT", "lora": "LoRA", "dpo": "DPO", "quantized": "INT8"}


class ModelsView(Page):
    def __init__(self, ctx: Ctx) -> None:
        self.load_btn = PrimaryPushButton(FluentIcon.PLAY, "Laden")
        self.unload_btn = PushButton("Entladen")
        self.export_btn = PushButton(FluentIcon.ZIP_FOLDER, "INT8-Export")
        self.delete_btn = PushButton(FluentIcon.DELETE, "Entfernen")
        super().__init__("Modelle", "Trainierte Checkpoints. Das geladene Modell wird auch im Chat verwendet.",
                         [self.delete_btn, self.export_btn, self.unload_btn, self.load_btn])
        self.ctx = ctx
        self._hw: dict[str, Any] | None = None
        self.load_btn.clicked.connect(self.load_selected)
        self.unload_btn.clicked.connect(self.unload)
        self.export_btn.clicked.connect(self.export_selected)
        self.delete_btn.clicked.connect(self.delete_selected)

        self.status = secondary("", wrap=False)
        self.add(self.status)

        split = QSplitter(Qt.Orientation.Vertical)
        split.setHandleWidth(16)
        split.setStyleSheet("QSplitter::handle { background: transparent; }")
        self.table = DataTable(["", "Name", "ID", "Stufe", "Größe", "Parameter", "Schritte", "Train-Loss", "Val-Loss", "Erstellt"], stretch_col=1)
        self.table.cellDoubleClicked.connect(lambda *_: self.load_selected())
        split.addWidget(self.table)

        cmp = QWidget()
        cl = QVBoxLayout(cmp)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(8)
        cl.addWidget(section("Zwei Modelle vergleichen"))
        self.cmp_a = ComboBox()
        self.cmp_b = ComboBox()
        for c in (self.cmp_a, self.cmp_b):
            c.setMinimumWidth(240)
        self.cmp_btn = PushButton(FluentIcon.SYNC, "Vergleichen")
        self.cmp_btn.clicked.connect(self.compare)
        cl.addLayout(hrow(secondary("A", wrap=False), self.cmp_a, secondary("B", wrap=False), self.cmp_b, None, self.cmp_btn))
        self.prompts = PlainTextEdit()
        self.prompts.setPlainText("Was ist ein Transformer?\nSchreibe eine Python-Funktion, die eine Liste umkehrt.\nErkläre kurz, was RAG ist.")
        self.prompts.setFixedHeight(80)
        self.prompts.setToolTip("Ein Prompt pro Zeile")
        cl.addWidget(self.prompts)
        self.cmp_out = TextBrowser()
        self.cmp_out.setMinimumHeight(120)
        cl.addWidget(self.cmp_out, 1)
        split.addWidget(cmp)
        split.setSizes([330, 380])
        self.add(split, 1)

        ctx.signals.data_changed.connect(self.refresh)
        ctx.signals.model_changed.connect(self.refresh)

    # --- Anzeige ---
    def refresh(self) -> None:
        st = self.ctx.state
        rt = st.runtime.status()
        loaded = st.runtime.checkpoint_id if rt.get("loaded") else None
        active = st.config_manager.config.active_checkpoint_id
        ckpts = st.db.list_checkpoints()

        def mark(c: dict[str, Any]) -> str:
            return "Geladen" if c["id"] == loaded else ("Aktiv" if c["id"] == active else "")

        self.table.set_rows(
            ckpts,
            lambda c: [mark(c), c["name"], c["id"], STAGE_LABELS.get(c["stage"], c["stage"]), c["preset"], fmt_num(c["param_count"]),
                       c["step"], fmt_loss(c.get("train_loss")), fmt_loss(c.get("val_loss")), fmt_date(c["created_at"])],
        )
        for combo in (self.cmp_a, self.cmp_b):
            cur = combo.currentData()
            combo.clear()
            for c in ckpts:
                combo.addItem(f"{c['name']}  ·  {c['id']}", userData=c["id"])
            if cur:
                combo.setCurrentIndex(max(0, combo.findData(cur)))
        if self.cmp_b.count() > 1 and self.cmp_b.currentIndex() == self.cmp_a.currentIndex():
            self.cmp_b.setCurrentIndex(1)
        self._update_status(rt)

    def _update_status(self, rt: dict[str, Any]) -> None:
        if self._hw is None:
            try:
                self._hw = inspect_hardware().model_dump()
            except Exception:
                self._hw = {}
        hw = self._hw
        if hw.get("cuda_available"):
            vram = current_vram_snapshot() or {}
            free = float(vram.get("free_gb", hw.get("vram_free_gb")) or 0)
            dev = f"{str(hw.get('gpu_name', 'GPU')).replace('NVIDIA GeForce ', '')}  ·  {free:.1f} von {float(hw.get('vram_total_gb') or 0):.1f} GB frei"
        else:
            dev = "Keine CUDA-GPU gefunden – Berechnung auf der CPU"
        model = f"Geladen: {rt['checkpoint_id']}" if rt.get("loaded") else "Kein Modell im Speicher"
        self.status.setText(f"{dev}     ·     {model}")

    # --- Aktionen ---
    def load_selected(self) -> None:
        c = self.table.selected()
        if not c:
            self.ctx.notify("Bitte zuerst ein Modell in der Liste auswählen.")
            return
        if self.ctx.state.trainer.is_running:
            self.ctx.error("Während ein Training läuft, kann kein Modell geladen werden.")
            return

        def done(_res: Any) -> None:
            self.ctx.notify(f"„{c['name']}“ ist geladen.")
            self.ctx.signals.model_changed.emit()

        self.ctx.run(lambda: self.ctx.state.runtime.load_checkpoint(c["id"]), done, f"Lade {c['name']} …")

    def unload(self) -> None:
        self.ctx.state.runtime.unload()
        self.ctx.signals.model_changed.emit()
        self.ctx.notify("Modell aus dem Speicher entladen.")

    def delete_selected(self) -> None:
        c = self.table.selected()
        if not c:
            self.ctx.notify("Bitte zuerst ein Modell auswählen.")
            return
        if not self.ctx.confirm(f"„{c['name']}“ ({c['id']}) wird aus der Liste entfernt.", "Modell entfernen?"):
            return
        try:
            services.delete_model(self.ctx.state, c["id"])
        except services.ServiceError as exc:
            self.ctx.error(str(exc))
        else:
            self.ctx.notify(f"„{c['name']}“ wurde aus der Liste entfernt.")
        self.ctx.signals.model_changed.emit()

    def export_selected(self) -> None:
        c = self.table.selected()
        if not c:
            self.ctx.notify("Bitte zuerst ein Modell auswählen.")
            return

        def done(res: dict[str, Any]) -> None:
            self.ctx.notify(f"INT8-Export erstellt: {res['checkpoint']['id']}")
            self.ctx.signals.model_changed.emit()

        self.ctx.run(lambda: services.export_int8(self.ctx.state, c["id"]), done, "Exportiere …")

    def compare(self) -> None:
        a, b = self.cmp_a.currentData(), self.cmp_b.currentData()
        prompts = [p.strip() for p in self.prompts.toPlainText().splitlines() if p.strip()]
        if not a or not b or not prompts:
            self.ctx.notify("Bitte zwei Modelle und mindestens einen Prompt angeben.")
            return
        if self.ctx.state.trainer.is_running:
            self.ctx.error("Während ein Training läuft, ist kein Vergleich möglich.")
            return
        self.cmp_out.setHtml(f"<p style='color:{theme.pick(*theme.TEXT_SECONDARY)}'>Vergleiche … beide Modelle werden nacheinander geladen.</p>")
        self.cmp_btn.setEnabled(False)

        def done(res: dict[str, Any]) -> None:
            self.cmp_btn.setEnabled(True)
            self.ctx.signals.model_changed.emit()
            self.cmp_out.setHtml(self._render(res))

        def failed(msg: str) -> None:
            self.cmp_btn.setEnabled(True)
            self.ctx.signals.model_changed.emit()  # compare_models hat das geladene Modell entladen
            self.cmp_out.setHtml(f"<p style='color:{theme.pick(*theme.CRITICAL)}'>Vergleich fehlgeschlagen: {html.escape(msg)}</p>")

        self.ctx.run(lambda: services.compare_models(self.ctx.state, a, b, prompts), done, "Vergleiche Modelle …", on_error=failed)

    def _render(self, res: dict[str, Any]) -> str:
        ma, mb = res["model_a"], res["model_b"]
        esc = html.escape
        sec = theme.pick(*theme.TEXT_SECONDARY)
        fill = theme.pick("#f3f3f3", "#2b2b2b")

        def cell(o: dict[str, Any]) -> str:
            return (f"<td width='50%' style='padding:8px; background:{fill}; vertical-align:top'>{esc(o['response']).replace(chr(10), '<br>')}"
                    f"<br><span style='color:{sec}; font-size:8pt'>{o['elapsed_sec']} s</span></td>")

        head = "".join(f"<td><b>{label}</b> <span style='color:{sec}'>{esc(m.get('preset') or '')} · {fmt_num(m.get('param_count'))} Parameter</span></td>"
                       for label, m in (("A", ma), ("B", mb)))
        rows = "".join(f"<tr><td colspan='2' style='padding:12px 2px 4px'><b>{esc(oa['prompt'])}</b></td></tr><tr>{cell(oa)}{cell(ob)}</tr>"
                       for oa, ob in zip(ma["outputs"], mb["outputs"]))
        return f"<table width='100%' cellspacing='6'><tr>{head}</tr>{rows}</table>"
