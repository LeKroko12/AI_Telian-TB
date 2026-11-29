# Patch-Plan: Defekte Buttons, Tab-Leisten & Funktionen in der TLV Desktop-App

## Zielbeschreibung

In der Desktop-App von **AI_LM_TLV** (PySide6 6.12.0 + QFluentWidgets 1.11.3) stürzen sämtliche `SegmentedWidget`-Tab-Leisten beim Klicken ab – darunter der im Screenshot gemeldete Fehler `TypeError: 'PySide6.QtWidgets.QStackedWidget.setCurrentWidget' called with wrong argument types: ... (bool)` unter **Daten & Tokenizer**, sowie `KeyError: True` unter **Training** und `TypeError` unter **Gedächtnis (RAG)**.

Eine systematische Prüfung aller Desktop-Views, Widgets, Signal-Slot-Verbindungen und der angebundenen Backend-Module (`services.py`, `db.py`, `runner.py`, `pretrain.py`, `dpo.py`, `eval.py`, `engine.py`) hat insgesamt **10 Problemfelder** aufgedeckt. Neben den defekten Tab-Leisten sind u. a. Chat-Feedback-Buttons dauerhaft deaktiviert, das Pre-Training-Fortsetzen per Checkpoint-ID schlägt fehl, der Hell/Dunkel-Wechsel nach Chat-Aktionen stürzt ab, `NumberBox` übernimmt Eingaben mit Komma oder ohne Fokusverlust nicht, eine Race Condition im `TrainingJobRunner` sperrt den Start-Button, und in der UI fehlt eine DPO-Option für Datensätze unter 50 Paaren.

```mermaid
flowchart LR
    A["SegmentedWidget / PivotItem.itemClicked(bool)"] -->|"übergibt True als 1. Positionsargument"| B["onClick=lambda p=page / k=key"]
    B -->|"überschreibt Default-Parameter!"| C["TypeError (bool) / KeyError: True"]
    D["Fix: seg.currentItemChanged(str)"] -->|"übergibt routeKey (str)"| E["Wechselt Tab / Stage fehlerfrei"]
```

---

## Übersicht aller gefundenen Probleme

| # | Schwere | Bereich | Datei(en) & Zeilen | Ursache & Auswirkung |
|---|---|---|---|---|
| 1 | **Kritisch** | **Daten & Tokenizer**, **Training**, **Gedächtnis (RAG)** | `tlv_ai/desktop/views/data_view.py:63`, `tlv_ai/desktop/views/training_view.py:78`, `tlv_ai/desktop/views/rag_view.py:54` | `SegmentedWidget.addItem(..., onClick=lambda p=page: ...)` bzw. `lambda k=key: ...`. In `qfluentwidgets` emittiert `PivotItem.itemClicked = Signal(bool)` bei Klick `True` als 1. Positionsargument und überschreibt damit `p`/`k` → `TypeError: QStackedWidget.setCurrentWidget(bool)` bzw. `KeyError: True`. **Kein einziger Tab-Wechsel funktioniert.** |
| 2 | **Kritisch** | **Training (Pre-Training)** | `tlv_ai/desktop/views/training_view.py:237,365`, `tlv_ai/training/pretrain.py:83-106` | „Fortsetzen von“ (`resume_from`) speichert die Checkpoint-**ID** (`c["id"]`), aber `run_pretrain()` interpretiert `cfg.resume_from` direkt als Dateipfad `Path(cfg.resume_from)` ohne DB-Lookup → `FileNotFoundError`. |
| 3 | **Kritisch** | **Chat** | `tlv_ai/storage/db.py:101`, `tlv_ai/desktop/views/chat_view.py:243-246` | In SQLite hat `messages.feedback` den Default `0` (nicht `NULL`). `AssistantMessage.update_from()` prüft jedoch `fb is None` → „Gute Antwort“ (`good_btn`) und „Antwort verbessern“ (`fix_btn`) sind bei jeder gespeicherten Antwort dauerhaft deaktiviert. |
| 4 | **Kritisch** | **Einstellungen › Farbmodus / Chat** | `tlv_ai/desktop/theme.py:53-60`, `tlv_ai/desktop/views/chat_view.py:118,171`, `tlv_ai/desktop/widgets.py:359-360` | `theme.themed()` und `Expander` (`qconfig.themeChanged.connect(self._style)`) melden sich bei Widget-Zerstörung nicht ab. Nach „Neuer Chat“ oder Chat-Wechsel (`DeferredDelete`) wirft ein Hell/Dunkel-Wechsel `RuntimeError: libshiboken: Internal C++ object (PySide6.QtWidgets.QFrame) already deleted.` |
| 5 | **Hoch** | **Alle Formulare (`NumberBox`)** | `tlv_ai/desktop/widgets.py:213-284` | `NumberBox.value()` committet offenen Text nicht; `QDoubleValidator(QLocale.c())` lehnt deutsches Komma (`,`) ab, und bei `Intermediate`-Eingaben sendet Qt kein `editingFinished`. Getippte Werte wie `0,0002` oder `1024` werden beim direkten Klick auf Aktionsbuttons ignoriert und die alten Werte verwendet. |
| 6 | **Hoch** | **Training (Status & Läufe)** | `tlv_ai/training/runner.py:32-44,83-128`, `tlv_ai/desktop/views/training_view.py:290-297,341-343` | **Race Condition**: `TrainingJobRunner._broadcast({"type": "finished", ...})` feuert noch im laufenden Worker-Thread, sodass `TrainingView.refresh()` `st.trainer.is_running == True` sehen und `start_btn` dauerhaft auf „Training läuft …“ sperren kann. Zudem erscheinen neue Läufe erst verspätet in `runs_table`, ein Stopp meldet fälschlich „Training abgeschlossen“, und abgestürzte Altläufe (z. B. `c3e29e55-e14`) bleiben dauerhaft auf `running`. |
| 7 | **Hoch** | **Training (DPO)** | `tlv_ai/desktop/views/training_view.py:41,139-145,247-250`, `tlv_ai/training/dpo.py:44-45,92-96` | `DPOConfig` verlangt mind. 50 Paare (Fehlermeldung verweist auf CLI `--force`), in der UI fehlt eine Option für `force=True` – damit lässt sich nicht einmal der Starter-DPO-Datensatz trainieren. Außerdem sind `lora_rank` (bis `128` vs. `64`), `steps` (bis `200_000` vs. `50_000`) und `lr` (bis `0.05` vs. `0.01`) breiter als `DPOConfig` erlaubt. |
| 8 | **Mittel** | **Tokenizer-Status & Vorauswahl** | `tlv_ai/agent/engine.py:127`, `tlv_ai/services.py:74`, `tlv_ai/desktop/views/training_view.py:190-195,361-363` | `ModelRuntime.load_checkpoint()` überschreibt `active_tokenizer_path` mit dem Pfad im Checkpoint-Ordner, sodass unter *Daten & Tokenizer* kein Tokenizer mehr als „Aktiv“ erscheint. `list_tokenizers()` nutzt rohen String-Vergleich. In `TrainingView.refresh()` greift die Vorauswahl des aktiven Tokenizers nicht (`ComboBox.addItem` setzt sofort Index `0`, sodass `not self.tokenizer.currentData()` `False` ist), und `_fill_data_paths()` verliert bei `refresh()` die aktuelle Datensatz-Auswahl. |
| 9 | **Mittel** | **Modelle & Chat (INT8 / Löschen)** | `tlv_ai/services.py:303-318`, `tlv_ai/training/eval.py:77`, `tlv_ai/desktop/views/chat_view.py:420`, `tlv_ai/desktop/views/models_view.py:136-144,158-174` | Doppelter INT8-Export und A/B-Modellvergleich mit einem INT8-Checkpoint stürzen mit `FileNotFoundError` ab (`model.safetensors` vs. `model_int8.safetensors`). `ChatView._fill_models()` filtert `quantized` aus. `delete_model()` setzt `active_checkpoint_id` nicht zurück. Bei Fehlern im Vergleich bleibt „Vergleiche …“ im Ausgabefeld stehen. |
| 10 | **Niedrig–Mittel** | **Bedienung, Feedback & Kantenfälle** | `data_view.py`, `rag_view.py`, `models_view.py`, `training_view.py`, `chat_view.py`, `services.py` | Mehrere Buttons geben bei leerer Auswahl/Eingabe keine Rückmeldung (`delete_datasets`, `activate_tokenizer`, `inspect`, `create_collection`, `delete_collection`, `add_memory`, `delete_selected`); `cat_progress` hat keine Mindestbreite; Hintergrund-Buttons (`train_tokenizer`, `build_shards`, `compare`) erlauben Doppelklicks; `shard_name` wird nicht bereinigt; `SearchLineEdit.clearSignal` leert Suchergebnisse nicht; `bootstrap` meldet nicht ob neue Daten angelegt wurden; `_show_run` leert Chart bei 0 Metriken nicht; `ChatView` vergisst `deleteLater()` im Fehlerpfad und Sidebar-Sync bei `open_conversation` während Generierung. |

---

## Benutzer-Feedback erforderlich / Offene Punkte

> [!IMPORTANT]
> **Zwei Design-Entscheidungen zur Freigabe vor der Umsetzung:**
> 1. **Verwaiste `running`-Trainingsläufe beim App-Start bereinigen**: In der lokalen Datenbank können abgebrochene Läufe dauerhaft auf `running` stehen (z. B. `c3e29e55-e14`). Beim frischen App-Start (`create_app_state`) läuft garantiert kein Training – sollen alle `running`/`queued`-Einträge automatisch auf `stopped` gesetzt werden?
> 2. **INT8-Modelle im Chat & A/B-Vergleich**: `ModelRuntime` unterstützt INT8-Checkpoints (`model_int8.safetensors`) bereits. Sollen INT8-Modelle auch im Chat-Dropdown und im A/B-Modellvergleich (`compare_checkpoints`) freigeschaltet werden (und nur ein doppelter INT8-Export sauber mit Hinweis abgefangen werden)?

---

## Vorgeschlagene Änderungen

### 1. Backend, Datenbank & Services

#### [MODIFY] [db.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/storage/db.py)
- Neue Methode `mark_orphaned_runs_stopped()` hinzufügen, um verwaiste `running`-/`queued`-Läufe aus früheren App-Abbrüchen beim Start sauber abzuschließen:
  ```python
  def mark_orphaned_runs_stopped(self) -> int:
      now = utc_now()
      with self.connection() as conn:
          cur = conn.execute(
              "UPDATE training_runs SET status = 'stopped', finished_at = COALESCE(finished_at, ?) "
              "WHERE status IN ('running', 'queued')",
              (now,),
          )
          return cur.rowcount
  ```

#### [MODIFY] [state.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/core/state.py)
- In `create_app_state()` direkt nach `db.relocate_checkpoints(cfg.checkpoints_path)` `db.mark_orphaned_runs_stopped()` aufrufen.

#### [MODIFY] [engine.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/agent/engine.py)
- In `ModelRuntime.load_checkpoint()` (Zeile 127) `active_tokenizer_path` nur noch dann setzen, wenn bisher kein gültiger Tokenizer in der Konfiguration existiert, damit das Laden eines Modells nicht die Tokenizer-Markierung unter *Daten & Tokenizer* überschreibt:
  ```python
  patch: dict[str, Any] = {"active_checkpoint_id": checkpoint_id}
  cur_tok = self.config_manager.config.active_tokenizer_path
  if not cur_tok or not Path(cur_tok).exists():
      patch["active_tokenizer_path"] = str(tok_path)
  self.config_manager.update(patch)
  ```

#### [MODIFY] [services.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/services.py)
- **`list_tokenizers()` (Zeile 74)**: Pfadvergleich für `"active"` robust über `Path.resolve()` statt reinem String-Vergleich.
- **`build_shards()` (Zeile 296)**: `shard_name` gegen ungültige Pfadzeichen bereinigen (`safe_name = "".join(c for c in shard_name if c.isalnum() or c in "-_.") or "default"`).
- **`delete_model()` (Zeile 303)**: Wenn `state.config_manager.config.active_checkpoint_id == ckpt_id`, `state.config_manager.update({"active_checkpoint_id": None})` aufrufen.
- **`export_int8()` (Zeile 314)**: Bereits quantisierte Checkpoints (`ckpt.get("stage") == "quantized"` oder `(Path(ckpt["path"]) / "model_int8.safetensors").exists()`) frühzeitig mit `ServiceError("Dieses Modell ist bereits im INT8-Format exportiert.")` abfangen.

#### [MODIFY] [pretrain.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/training/pretrain.py)
- In `run_pretrain()` (Zeilen 83–106) `cfg.resume_from` analog zu `run_sft()` über die Datenbank auflösen (und bei direktem Pfad als Fallback nutzen):
  - Erst `resume_ckpt = db.get_checkpoint(cfg.resume_from)` prüfen → `resume_dir = Path(resume_ckpt["path"])`, `parent_id = resume_ckpt["id"]`.
  - Sonst prüfen, ob `Path(cfg.resume_from).is_dir()`.
  - Sonst klaren `ValueError(f"Basis-Checkpoint '{cfg.resume_from}' zum Fortsetzen nicht gefunden.")` werfen.
  - Nach Laden des Modells prüfen, ob `model.config.vocab_size == tokenizer.vocab_size`; bei Abweichung klaren `ValueError` werfen.

#### [MODIFY] [runner.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/training/runner.py)
- Explizites `self._running: bool = False` einführen:
  - In `start()` unter `self._lock` `self._running = True` setzen; `is_running` und `status()["running"]` prüfen `self._running and self._thread is not None and self._thread.is_alive()`.
  - In `worker()` **vor** `self._broadcast({"type": "finished", ...})` und `self._broadcast({"type": "error", ...})` unter `self._lock` `self._running = False` setzen (beseitigt Race Condition mit `TrainingView.refresh()`).
  - Nach Thread-Start ein `"started"`-Event senden, damit die UI `runs_table` aktualisiert, sobald der DB-Eintrag angelegt wurde.

#### [MODIFY] [eval.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/training/eval.py)
- In `compare_checkpoints()` (Zeile 77) INT8-Modelle unterstützen:
  ```python
  if (ckpt_dir / "model_int8.safetensors").exists():
      mod = load_quantized_int8(ckpt_dir, device=dev)
  else:
      mod = TLVTransformer.load_pretrained(ckpt_dir, device=dev)
  ```

---

### 2. Gemeinsame UI-Bausteine (`theme.py`, `widgets.py`)

#### [MODIFY] [theme.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/desktop/theme.py)
- `themed(widget, light_qss, dark_qss)` gegen zerstörte C++-Widgets absichern:
  ```python
  from shiboken6 import isValid

  def themed(widget: QWidget, light_qss: str, dark_qss: str) -> None:
      def apply(*_: object) -> None:
          if not isValid(widget):
              return
          widget.setStyleSheet(dark_qss if isDarkTheme() else light_qss)

      def cleanup(*_: object) -> None:
          try:
              qconfig.themeChanged.disconnect(apply)
          except (RuntimeError, TypeError):
              pass

      apply()
      qconfig.themeChanged.connect(apply)
      widget.destroyed.connect(cleanup)
  ```

#### [MODIFY] [widgets.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/desktop/widgets.py)
- **`NumberBox`** (Zeilen 213–284):
  - `QRegularExpressionValidator` für Dezimalzahlen (`r"^[0-9]*[.,]?[0-9]*$"`) und Ganzzahlen (`r"^-?[0-9]*$"`), damit deutsches Komma `,` und Zwischenwerte beim Tippen akzeptiert werden.
  - `focusOutEvent()` überschreiben, um beim Verlassen des Felds immer `self._commit()` auszuführen.
  - In `value()` zuerst `self._commit()` ausführen (mit `_committing`-Guard gegen Rekursion über `valueChanged`), damit beim direkten Klick auf Buttons immer der aktuell eingetippte Wert gelesen wird.
- **`LossChart`** (Zeilen 359–360):
  - `_restyle()` mit `isValid(self)` absichern und bei `self.destroyed` sauber von `qconfig.themeChanged` und `qconfig.themeColorChanged` trennen.

---

### 3. Ansichten: Daten & Tokenizer, Training, Gedächtnis (RAG)

#### [MODIFY] [data_view.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/desktop/views/data_view.py)
- **Tab-Leiste (Zeile 63)** reparieren:
  ```python
  self._tabs: dict[str, QWidget] = {}
  for key, label, page in (
      ("datasets", "Datensätze", self._datasets_tab()),
      ("catalog", "Offene Korpora", self._catalog_tab()),
      ("tokenizer", "Tokenizer", self._tokenizer_tab()),
      ("shards", "Binary Shards", self._shards_tab()),
  ):
      self.stack.addWidget(page)
      self._tabs[key] = page
      self.seg.addItem(key, label)
  self.seg.currentItemChanged.connect(lambda key: self.stack.setCurrentWidget(self._tabs[key]))
  self.seg.setCurrentItem("datasets")
  ```
- **Button-Feedback & Absicherung**:
  - `delete_datasets()`: Bei leerer Auswahl `ctx.notify("Bitte zuerst mindestens einen Datensatz auswählen.")`; `try/except services.ServiceError`; Erfolgs-Meldung nach dem Entfernen.
  - `bootstrap()`: Zwischen neu angelegten und bereits vorhandenen Beispieldaten in der Benachrichtigung unterscheiden.
  - `cat_progress`: `setMinimumWidth(180)` setzen, damit der Fortschrittsbalken nicht zu schmal wird.
  - `activate_tokenizer()`: Bei fehlender Auswahl `ctx.notify("Bitte zuerst einen Tokenizer auswählen.")`.
  - `train_tokenizer()` & `build_shards()`: Buttons als `self.train_tok_btn` / `self.build_shards_btn` während laufender Jobs sperren und in `done`/`on_error` wieder aktivieren.
  - `inspect()`: Hinweis bei leerem Text; falls ein Tokenizer in `tok_table` ausgewählt ist, dessen Pfad an `services.inspect_tokenizer(..., tokenizer_path=...)` übergeben.

#### [MODIFY] [training_view.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/desktop/views/training_view.py)
- **Stage-Auswahl (Zeile 78)** reparieren:
  ```python
  for key, label in STAGES:
      self.seg.addItem(key, label)
  self.seg.currentItemChanged.connect(self._set_stage)
  ```
- **DPO-Option & Wertebereiche**:
  - Neue `SettingRow` `dpo_force` (`SwitchButton`: „Auch mit weniger als 50 Paaren starten“, in `VISIBLE["dpo"]`) ergänzen und `"force": self.dpo_force.isChecked()` an das DPO-Config-Dict übergeben.
  - In `_set_stage()` Wertebereiche je Stage passend setzen (`dpo`: `steps` max `50_000` / default `40`, `lora_rank` max `64`, `lr` max `0.01`; andere Stages: `steps` max `200_000` / default `100`, `lora_rank` max `128`, `lr` max `0.05`).
- **Auswahl-Stabilität in `refresh()` & `_fill_data_paths()`**:
  - Aktiven Tokenizer in `refresh()` korrekt vorauswählen: `cur_tok = self.tokenizer.currentData()` *vor* `clear()` merken und `want = cur_tok or active_tok` setzen.
  - In `_fill_data_paths()` die vorherige Auswahl (`cur = self.data_path.currentData()`) nach `clear()` wiederherstellen.
- **Event- & Lauf-Anzeige**:
  - Auf `"started"`-Event (sowie ersten Metric-Event, falls der Lauf noch nicht in der Tabelle steht) `self.refresh_runs()` aufrufen.
  - Bei `"finished"` anhand von `data.get("status") == "stopped"` zwischen „Training gestoppt“ und „Training abgeschlossen“ unterscheiden.
  - In `_show_run()`: Bei Läufen ohne Metriken `self.chart.clear()` aufrufen und die Metrik-Kacheln zurücksetzen.

#### [MODIFY] [rag_view.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/desktop/views/rag_view.py)
- **Tab-Leiste (Zeile 54)** reparieren: Analog zu `DataView` über `self._tabs` und `self.seg.currentItemChanged.connect(...)`.
- **Button-Feedback & Suche**:
  - `create_collection()`: Hinweis bei leerem Namen, Bestätigung per `ctx.notify(...)` nach Anlegen.
  - `delete_collection()`: Hinweis bei fehlender Auswahl, Bestätigung nach Löschen.
  - `_index_paths()`: Rückmeldung bei `files_scanned == 0` bzw. `files_skipped_unchanged > 0` differenzieren.
  - `add_memory()`: Hinweis, wenn Stichwort oder Inhalt leer ist.
  - `_search_tab()`: `self.q.clearSignal.connect(self.results.clear)` verbinden und doppelte Suche bei `Enter` verhindern (nur über `returnPressed` oder `searchSignal` mit Guard auslösen).

---

### 4. Ansichten: Modelle & Chat

#### [MODIFY] [models_view.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/desktop/views/models_view.py)
- `delete_selected()`: Hinweis per `ctx.notify("Bitte zuerst ein Modell auswählen.")`, wenn nichts markiert ist; Bestätigung nach Entfernen.
- `compare()`: Vergleichs-Button (`self.cmp_btn`) während des Laufs deaktivieren, in `done` und `on_error` wieder aktivieren und bei Fehler eine Fehlermeldung in `self.cmp_out` anzeigen statt „Vergleiche …“ stehen zu lassen.

#### [MODIFY] [chat_view.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tlv_ai/desktop/views/chat_view.py)
- **`AssistantMessage.update_from()` (Zeilen 243–246)**:
  ```python
  fb = msg.get("feedback")
  self.fb_label.setText({1: "Als gut markiert", -1: "Verbesserung gespeichert"}.get(fb, ""))
  can_rate = fb not in (1, -1)
  self.good_btn.setEnabled(can_rate)
  self.fix_btn.setEnabled(can_rate)
  ```
- **`Expander` (Zeilen 117–125)**: `theme.themed(self.body, ...)` statt ungeschütztem `qconfig.themeChanged.connect(self._style)` verwenden.
- **`ChatView._fill_models()` (Zeile 420)**: Auch `quantized` (INT8) Checkpoints im Dropdown anbieten.
- **`ChatView._on_event("error")` (Zeile 594)**: `self.stream_widget.deleteLater()` ergänzen.
- **`ChatView.open_conversation()` (Zeile 469)**: Wenn `self.generating` aktiv ist, `self.conversation_changed.emit(self.conv_id)` emittieren, damit die Sidebar-Auswahl konsistent bleibt.

---

### 5. Automatisierte Tests erweitern

#### [MODIFY] [test_desktop.py](file:///C:/Users/bened/Documents/GitHub/AI_LM_TLV/tests/test_desktop.py)
- Bestehenden Test erweitern bzw. Regressionstests mit echten Qt-Klicks (`item.click()`, `btn.click()`, `QTest.keyClicks(...)`) und überwachtem `sys.excepthook` ergänzen:
  1. **Tab-Klicks** auf alle `SegmentedWidget`-Items in `DataView` (4 Tabs), `TrainingView` (4 Stages inkl. Feld-Sichtbarkeit und `dpo_force`-Schalter) und `RagView` (3 Tabs).
  2. **`NumberBox`** mit deutschem Komma (`0,0002`) und ohne Fokusverlust (`value()` liefert direkt den getippten Wert).
  3. **Chat-Feedback-Buttons** sind bei `feedback=0` aktiv; Klick auf `good_btn` speichert `feedback=1` in der DB und deaktiviert die Buttons.
  4. **Theme-Wechsel (Hell ↔ Dunkel)** nach `ChatView._render([])` + `DeferredDelete` ohne `RuntimeError`.
  5. **Pre-Training Resume per Checkpoint-ID** über `TrainingView.resume`.
  6. **DPO mit `dpo_force=True`**, **INT8-Export** (inkl. Fehlerprüfung bei erneutem Export auf INT8) & **INT8-Modellvergleich**, sowie **Löschen des aktiven Modells** (setzt `active_checkpoint_id` auf `None`).
  7. **Bereinigung verwaister `running`-Läufe** bei `create_app_state()`.

---

## Verifikationsplan

### Automatisierte Tests
```powershell
uv run pytest tests/test_desktop.py tests/test_data_and_training.py tests/test_relocate.py tests/test_server.py -v
```
Anschließend Gesamtlauf der Testsuite:
```powershell
uv run pytest -q
```

### Manuelle Verifikation in der Desktop-App (`uv run tlv desktop`)
1. **Einstellungen › Daten & Tokenizer**: Alle 4 Tabs (*Datensätze*, *Offene Korpora*, *Tokenizer*, *Binary Shards*) anklicken; Text zerlegen; Zahlenfeld mit Komma (z. B. `0,10` bei Validierungsanteil) testen; Buttons ohne Auswahl klicken.
2. **Einstellungen › Training**: Alle 4 Tabs (*Pre-Training*, *Feintuning*, *LoRA*, *DPO*) anklicken; unter *Pre-Training* einen Checkpoint bei „Fortsetzen von“ wählen und kurzen Lauf starten & stoppen; prüfen, dass der Start-Button nach Ende/Stopp sofort wieder aktiv ist; unter *DPO* den neuen Schalter für `< 50` Paare testen.
3. **Einstellungen › Gedächtnis (RAG)**: Alle 3 Tabs (*Sammlungen*, *Suche*, *Notizen*) anklicken; Sammlung anlegen, Text aufnehmen, suchen und Suche leeren.
4. **Einstellungen › Modelle**: Modell laden/entladen, INT8-Export testen (und erneut auf INT8-Modell → verständlicher Hinweis), A/B-Vergleich testen.
5. **Chat & Allgemein**: Nachricht senden, „Gute Antwort“ / „Antwort verbessern“ prüfen, „Neuer Chat“ klicken und unter *Einstellungen › Allgemein* zwischen Hell und Dunkel wechseln.
