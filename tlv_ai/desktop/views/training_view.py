"""Developer › Training: Pre-Training, SFT, LoRA und DPO mit Live-Verlauf."""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QSplitter, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    ComboBox,
    FluentIcon,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    SegmentedWidget,
    SmoothScrollArea,
    StrongBodyLabel,
    SwitchButton,
)

from tlv_ai import services
from tlv_ai.desktop import theme
from tlv_ai.desktop.widgets import Ctx, DataTable, LossChart, NumberBox, Page, SettingRow, fmt_date, fmt_loss, section, secondary
from tlv_ai.desktop.workers import EventBridge
from tlv_ai.model.config import MODEL_PRESETS, ModelConfig

STAGES = [("pretrain", "Pre-Training"), ("sft", "Feintuning"), ("lora", "LoRA"), ("dpo", "DPO")]
STAGE_HINTS = {
    "pretrain": "Lernt Sprache aus Rohtext (Binary Shards). Optional wird ein vorhandener Checkpoint fortgesetzt.",
    "sft": "Passt alle Gewichte an Chat-Beispiele an (SFT-Datensätze).",
    "lora": "Speichersparendes Feintuning mit LoRA-Adaptern auf Chat-Beispielen.",
    "dpo": "Richtet das Modell an Präferenzen aus (DPO-Datensätze und Chat-Feedback).",
}
RUN_STATUS = {"running": "läuft", "completed": "fertig", "stopped": "gestoppt", "failed": "Fehler", "queued": "wartet"}
VISIBLE = {
    "pretrain": {"out_name", "preset", "shard", "tokenizer", "resume", "steps", "seq_len", "batch", "accum", "lr", "grad_ckpt"},
    "sft": {"out_name", "base", "data_path", "steps", "seq_len", "batch", "accum", "lr", "grad_ckpt"},
    "lora": {"out_name", "base", "data_path", "steps", "seq_len", "batch", "accum", "lr", "lora_rank", "grad_ckpt"},
    "dpo": {"out_name", "base", "data_path", "steps", "lr", "lora_rank", "beta", "dpo_force"},
}
# Wertebereiche je Stage passend zu PretrainConfig/SFTConfig bzw. DPOConfig: (Schritte max, Schritte Standard, LoRA-Rang max, Lernrate max)
LIMITS = {"dpo": (50_000, 40, 64, 0.01)}
DEFAULT_LIMITS = (200_000, 100, 128, 0.05)


class Metric(QWidget):
    def __init__(self, label: str) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.value = StrongBodyLabel("–")
        lay.addWidget(self.value)
        lay.addWidget(secondary(label, wrap=False))

    def set(self, text: str) -> None:
        self.value.setText(text)


class TrainingView(Page):
    def __init__(self, ctx: Ctx) -> None:
        self.start_btn = PrimaryPushButton(FluentIcon.PLAY, "Training starten")
        self.stop_btn = PushButton("Stoppen")
        self.stop_btn.setEnabled(False)
        super().__init__("Training", "Trainiere dein Modell lokal auf der Grafikkarte.", [self.stop_btn, self.start_btn])
        self.ctx = ctx
        self.stage = "pretrain"
        self.t_start: float | None = None
        self.step_start = 0
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)

        self.bridge = EventBridge(self)
        self.bridge.event.connect(self._on_event)
        ctx.state.trainer.add_listener(self.bridge.emit_event)

        self._listed_runs: set[str] = set()
        self.seg = SegmentedWidget()
        for key, label in STAGES:
            # Kein onClick=lambda k=key: … – PivotItem.itemClicked(bool) würde k mit True überschreiben
            self.seg.addItem(key, label)
        self.seg.currentItemChanged.connect(self._set_stage)
        self.seg.setFixedWidth(460)
        self.hint = secondary("")
        self.add(self.seg)
        self.add(self.hint)

        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.setHandleWidth(16)
        vsplit.setStyleSheet("QSplitter::handle { background: transparent; }")
        top = QWidget()
        tl = QHBoxLayout(top)
        tl.setContentsMargins(0, 6, 0, 0)
        tl.setSpacing(24)
        tl.addWidget(self._form(), 5)
        tl.addWidget(self._live(), 6)
        vsplit.addWidget(top)

        runs = QWidget()
        rl = QVBoxLayout(runs)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(section("Bisherige Läufe"))
        self.runs_table = DataTable(["Gestartet", "Art", "Größe", "Status", "Schritte", "Train-Loss", "Val-Loss", "Ergebnis"], stretch_col=7)
        self.runs_table.setToolTip("Doppelklick zeigt den Verlauf des Laufs")
        self.runs_table.cellDoubleClicked.connect(self._show_run)
        rl.addWidget(self.runs_table, 1)
        vsplit.addWidget(runs)
        vsplit.setSizes([560, 190])
        self.add(vsplit, 1)

        self.seg.setCurrentItem("pretrain")
        self._set_stage("pretrain")
        ctx.signals.data_changed.connect(self.refresh)

    # --- Formular ---
    def _form(self) -> QWidget:
        area = SmoothScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }")
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(4)

        self.out_name = LineEdit()
        self.out_name.setFixedWidth(200)
        self.preset = ComboBox()
        for name in MODEL_PRESETS:
            try:
                params = ModelConfig.from_preset(name).estimate_params()
                self.preset.addItem(f"{name}  ·  ~{params / 1e6:.0f} Mio.", userData=name)
            except Exception:
                self.preset.addItem(name, userData=name)
        self.preset.currentIndexChanged.connect(lambda _i: self.stage == "pretrain" and self.out_name.setText(f"tlv-{self.preset.currentData()}"))
        self.shard = ComboBox()
        self.tokenizer = ComboBox()
        self.resume = ComboBox()
        self.base = ComboBox()
        self.data_path = ComboBox()
        for c in (self.preset, self.shard, self.tokenizer, self.resume, self.base, self.data_path):
            c.setFixedWidth(200)
        self.steps = self._spin(1, 200_000, 100, 100)
        self.seq_len = self._spin(64, 4096, 256, 64)
        self.batch = self._spin(1, 64, 4)
        self.accum = self._spin(1, 128, 4)
        self.lora_rank = self._spin(1, 128, 8)
        self.lr = NumberBox(0.000001, 0.05, 0.0006, 0.0001, decimals=6)
        self.beta = NumberBox(0.01, 2.0, 0.1, 0.05, decimals=2)
        self.grad_ckpt = SwitchButton()
        self.grad_ckpt.setOnText("An")
        self.grad_ckpt.setOffText("Aus")
        self.dpo_force = SwitchButton()
        self.dpo_force.setOnText("An")
        self.dpo_force.setOffText("Aus")

        self.rows: dict[str, SettingRow] = {}
        for key, icon, title, desc, w in (
            ("out_name", FluentIcon.TAG, "Name", "", self.out_name),
            ("preset", FluentIcon.TILES, "Modellgröße", "", self.preset),
            ("shard", FluentIcon.DOCUMENT, "Trainingsdaten", "Binary Shards", self.shard),
            ("tokenizer", FluentIcon.FONT, "Tokenizer", "", self.tokenizer),
            ("resume", FluentIcon.HISTORY, "Fortsetzen von", "", self.resume),
            ("base", FluentIcon.TILES, "Ausgangsmodell", "", self.base),
            ("data_path", FluentIcon.DOCUMENT, "Datensatz", "", self.data_path),
            ("steps", FluentIcon.STOP_WATCH, "Schritte", "", self.steps),
            ("seq_len", FluentIcon.ALIGNMENT, "Sequenzlänge", "Tokens pro Beispiel", self.seq_len),
            ("batch", FluentIcon.LAYOUT, "Batchgröße", "Pro Schritt auf der GPU", self.batch),
            ("accum", FluentIcon.ADD_TO, "Gradient-Akkumulation", "Effektive Batchgröße = Batch × Akkumulation", self.accum),
            ("lr", FluentIcon.SPEED_MEDIUM, "Lernrate", "", self.lr),
            ("lora_rank", FluentIcon.UNIT, "LoRA-Rang", "", self.lora_rank),
            ("beta", FluentIcon.UNIT, "DPO-β", "", self.beta),
            ("dpo_force", FluentIcon.INFO, "Wenige Präferenzpaare erlauben",
             "Auch mit weniger als 50 Paaren starten (z. B. Starter-Datensatz) – Ergebnis ist dann wenig aussagekräftig", self.dpo_force),
            ("grad_ckpt", FluentIcon.SAVE, "Speicher sparen", "Gradient Checkpointing – langsamer, braucht weniger VRAM", self.grad_ckpt),
        ):
            row = SettingRow(icon, title, desc, w)
            self.rows[key] = row
            lay.addWidget(row)
        lay.addStretch(1)
        area.setWidget(inner)
        return area

    def _spin(self, lo: int, hi: int, val: int, step: int = 1) -> NumberBox:
        return NumberBox(lo, hi, val, step)

    def _set_stage(self, stage: str) -> None:
        self.stage = stage
        self.hint.setText(STAGE_HINTS[stage])
        for key, row in self.rows.items():
            row.setVisible(key in VISIBLE[stage])
        name, lr, seq = {"pretrain": (f"tlv-{self.preset.currentData()}", 0.0006, 256), "sft": ("tlv-sft", 0.0002, 512),
                         "lora": ("tlv-lora", 0.0002, 512), "dpo": ("tlv-dpo", 0.00005, 512)}[stage]
        steps_max, steps_default, rank_max, lr_max = LIMITS.get(stage, DEFAULT_LIMITS)
        self.steps.setRange(1, steps_max)
        self.steps.setValue(steps_default)
        self.lora_rank.setRange(1, rank_max)
        self.lr.setRange(0.000001, lr_max)
        self.out_name.setText(name)
        self.lr.setValue(lr)
        self.seq_len.setValue(seq)
        self._fill_data_paths()

    def _fill_data_paths(self) -> None:
        kind = "dpo" if self.stage == "dpo" else "sft"
        cur = self.data_path.currentData()
        self.data_path.clear()
        self.data_path.addItem("Alle passenden Datensätze", userData="")
        for d in self.ctx.state.db.list_datasets(kind=kind):
            self.data_path.addItem(d["name"], userData=d["stored_path"])
        if cur:
            self.data_path.setCurrentIndex(max(0, self.data_path.findData(cur)))

    # --- Live-Bereich ---
    def _live(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        grid = QGridLayout()
        grid.setHorizontalSpacing(28)
        grid.setVerticalSpacing(10)
        self.m_step = Metric("Schritt")
        self.m_loss = Metric("Train-Loss")
        self.m_val = Metric("Val-Loss (bester)")
        self.m_ppl = Metric("Perplexität")
        self.m_tps = Metric("Tokens/s")
        self.m_vram = Metric("VRAM")
        self.m_lr = Metric("Lernrate")
        self.m_eta = Metric("Restzeit")
        for i, m in enumerate((self.m_step, self.m_loss, self.m_val, self.m_ppl, self.m_tps, self.m_vram, self.m_lr, self.m_eta)):
            grid.addWidget(m, i // 4, i % 4)
        lay.addLayout(grid)
        self.chart = LossChart()
        lay.addWidget(self.chart, 1)
        self.sample = BodyLabel("")
        self.sample.setWordWrap(True)
        self.sample.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.sample.setFont(theme.mono_font(8.5))
        lay.addWidget(self.sample)
        return w

    # --- Aktionen ---
    def start(self) -> None:
        st = self.ctx.state
        stage = self.stage
        if stage == "pretrain":
            if not self.shard.currentData() or not self.tokenizer.currentData():
                self.ctx.error("Zuerst unter „Daten & Tokenizer“ einen Tokenizer trainieren und Binary Shards bauen.")
                return
            config: dict[str, Any] = {
                "preset": self.preset.currentData(), "output_name": self.out_name.text().strip() or "tlv",
                "shard_dir": self.shard.currentData(), "tokenizer_path": self.tokenizer.currentData(),
                "resume_from": self.resume.currentData() or None, "steps": self.steps.value(), "seq_len": self.seq_len.value(),
                "micro_batch_size": self.batch.value(), "grad_accum_steps": self.accum.value(), "lr": self.lr.value(),
                "gradient_checkpointing": self.grad_ckpt.isChecked(), "use_bf16": True,
            }
        else:
            if not self.base.currentData():
                self.ctx.error("Bitte ein Ausgangsmodell wählen – vorher ist ein Pre-Training nötig.")
                return
            kind = "dpo" if stage == "dpo" else "sft"
            paths = [self.data_path.currentData()] if self.data_path.currentData() else [d["stored_path"] for d in st.db.list_datasets(kind=kind)]
            if stage == "dpo":
                config = {"base_checkpoint_id": self.base.currentData(), "dataset_paths": paths, "include_db_feedback": True,
                          "output_name": self.out_name.text().strip() or "tlv-dpo", "beta": self.beta.value(), "use_lora": True,
                          "lora_rank": self.lora_rank.value(), "steps": self.steps.value(), "lr": self.lr.value(),
                          "force": self.dpo_force.isChecked()}
            else:
                if not paths:
                    self.ctx.error("Keine Chat-Beispiele vorhanden. Importiere zuerst einen SFT-Datensatz.")
                    return
                config = {"base_checkpoint_id": self.base.currentData(), "dataset_paths": paths,
                          "output_name": self.out_name.text().strip() or "tlv-sft", "use_lora": stage == "lora",
                          "lora_rank": self.lora_rank.value(), "steps": self.steps.value(), "max_seq_len": self.seq_len.value(),
                          "micro_batch_size": self.batch.value(), "grad_accum_steps": self.accum.value(), "lr": self.lr.value(),
                          "gradient_checkpointing": self.grad_ckpt.isChecked()}
        st.runtime.unload()  # volle VRAM fürs Training
        self.ctx.signals.model_changed.emit()
        try:
            st.trainer.start(stage, config)
        except Exception as exc:  # noqa: BLE001
            self.ctx.error(str(exc))
            return
        self.chart.clear()
        self.t_start = None
        self.sample.setText("")
        self._set_running(True)
        self.ctx.notify(f"{dict(STAGES)[stage]} gestartet.")
        self.refresh_runs()

    def stop(self) -> None:
        if self.ctx.state.trainer.stop():
            self.stop_btn.setEnabled(False)
            self.ctx.notify("Wird gestoppt – der aktuelle Stand wird gespeichert.")

    def _set_running(self, on: bool) -> None:
        self.start_btn.setEnabled(not on)
        self.stop_btn.setEnabled(on)
        self.start_btn.setText("Training läuft …" if on else "Training starten")

    def _on_event(self, ev: dict[str, Any]) -> None:
        t, data = ev.get("type"), ev.get("data") or {}
        if t == "started":
            self.refresh_runs()
        elif t == "metric":
            self._set_running(True)
            self._show_metric(data)
            self.chart.add_point(int(data.get("step", 0)), data.get("train_loss"), data.get("val_loss"))
            # Der DB-Eintrag entsteht erst nach dem Laden des Modells → beim ersten Messpunkt nachziehen
            if data.get("run_id") and data["run_id"] not in self._listed_runs:
                self.refresh_runs()
        elif t == "finished":
            self._set_running(False)
            ckpt_id = (data.get("checkpoint") or {}).get("id", "")
            if data.get("status") == "stopped":
                self.ctx.notify(f"Training gestoppt – Zwischenstand gespeichert: {ckpt_id}")
            else:
                self.ctx.notify(f"Training abgeschlossen: {ckpt_id}")
            self.ctx.signals.data_changed.emit()
        elif t == "error":
            self._set_running(False)
            self.ctx.error(f"Training fehlgeschlagen: {data.get('error')}")
            self.refresh_runs()

    def _show_metric(self, m: dict[str, Any]) -> None:
        step, total = int(m.get("step", 0)), int(m.get("total_steps") or 0)
        now = time.monotonic()
        if self.t_start is None:
            self.t_start, self.step_start = now, step
        self.m_step.set(f"{step} / {total}" if total else str(step))
        self.m_loss.set(fmt_loss(m.get("train_loss")))
        best, val = m.get("best_val_loss"), m.get("val_loss")
        self.m_val.set(f"{fmt_loss(val)} ({fmt_loss(best)})" if best is not None else fmt_loss(val))
        self.m_ppl.set(f"{m['perplexity']:.2f}" if m.get("perplexity") is not None else "–")
        self.m_tps.set(f"{m['tokens_per_sec']:,.0f}".replace(",", ".") if m.get("tokens_per_sec") else "–")
        self.m_vram.set(f"{m['vram_gb']:.1f} GB" if m.get("vram_gb") else "–")
        self.m_lr.set(f"{m['lr']:.1e}" if m.get("lr") else "–")
        done = step - self.step_start
        if total and done > 0:
            remaining = int((now - self.t_start) / done * max(0, total - step))
            h, rem = divmod(remaining, 3600)
            self.m_eta.set(f"{h} h {rem // 60:02d} min" if h else f"{rem // 60} min {rem % 60:02d} s")
        if m.get("sample_text"):
            self.sample.setText(f"Beispiel: {str(m['sample_text'])[:360]}")

    def _show_run(self, row: int, _col: int) -> None:
        run = self.runs_table.row_obj(row)
        if not run or self.ctx.state.trainer.is_running:
            return
        full = self.ctx.state.db.get_training_run(run["id"]) or {}
        metrics = full.get("metrics", [])
        self.t_start = None
        if metrics:
            self.chart.set_points([(m["step"], m.get("train_loss"), m.get("val_loss")) for m in metrics])
            self._show_metric({**metrics[-1], "total_steps": full.get("total_steps")})
        else:
            # Lauf ohne Messpunkte (z. B. sofort fehlgeschlagen): alten Verlauf nicht stehen lassen
            self.chart.clear()
            for m in (self.m_step, self.m_loss, self.m_val, self.m_ppl, self.m_tps, self.m_vram, self.m_lr):
                m.set("–")
            self.sample.setText("")
        self.m_eta.set("–")

    # --- Aktualisieren ---
    def refresh_runs(self) -> None:
        runs = self.ctx.state.db.list_training_runs()
        self._listed_runs = {r["id"] for r in runs}
        self.runs_table.set_rows(
            runs,
            lambda r: [fmt_date(r["started_at"]), dict(STAGES).get(r["stage"], r["stage"]), r["preset"], RUN_STATUS.get(r["status"], r["status"]),
                       f"{r['current_step']} / {r['total_steps']}", fmt_loss(r.get("last_train_loss")), fmt_loss(r.get("last_val_loss")),
                       r.get("checkpoint_id") or (r.get("error_message") or "")[:80]],
        )

    def refresh(self) -> None:
        st = self.ctx.state
        self._set_running(st.trainer.is_running)
        last = st.trainer.status().get("last_metric")
        if last:
            self._show_metric(last)

        def fill(combo: ComboBox, items: list[tuple[str, str]], empty: str | None = None) -> None:
            cur = combo.currentData()
            combo.clear()
            if empty is not None:
                combo.addItem(empty, userData="")
            for label, val in items:
                combo.addItem(label, userData=val)
            if cur:
                combo.setCurrentIndex(max(0, combo.findData(cur)))

        fill(self.shard, [(f"{s['name']}  ·  {s.get('total_train_tokens', 0) / 1e6:.1f} Mio. Tokens", s["path"]) for s in services.list_shards(st)])
        toks = services.list_tokenizers(st)
        # Vorher merken: ComboBox.addItem wählt sofort Index 0, danach wäre currentData() nie leer
        cur_tok = self.tokenizer.currentData()
        fill(self.tokenizer, [(t["name"], t["path"]) for t in toks])
        active_tok = next((t["path"] for t in toks if t["active"]), None)
        for want in (cur_tok, active_tok):
            idx = self.tokenizer.findData(want) if want else -1
            if idx >= 0:
                self.tokenizer.setCurrentIndex(idx)
                break
        ckpts = st.db.list_checkpoints()
        fill(self.resume, [(c["name"], c["id"]) for c in ckpts if c["stage"] == "pretrain"], empty="Neu beginnen")
        fill(self.base, [(f"{c['name']}  ·  {c['stage']}", c["id"]) for c in ckpts if c["stage"] != "quantized"])
        self._fill_data_paths()
        self.refresh_runs()
