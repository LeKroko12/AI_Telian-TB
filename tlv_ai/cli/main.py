"""Interaktive deutsche Terminal-CLI für AI_LM_TLV (`tlv`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.syntax import Syntax
from rich.table import Table

from tlv_ai.agent.tools import ToolRequest
from tlv_ai.core.config import SamplingConfig
from tlv_ai.core.hardware import inspect_hardware
from tlv_ai.data.bootstrap import create_bootstrap_datasets
from tlv_ai.data.cleaning import deduplicate_texts, text_sha256
from tlv_ai.data.corpora import OPEN_CORPUS_CATALOG, fetch_open_corpus
from tlv_ai.data.extractors import extract_path
from tlv_ai.data.shards import build_pretrain_shards
from tlv_ai.inference.quantize import quantize_model_int8, save_quantized_int8
from tlv_ai.model.transformer import TLVTransformer
from tlv_ai.server.app import create_app
from tlv_ai.server.state import AppState, create_app_state
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.training.dpo import DPOConfig, run_dpo
from tlv_ai.training.eval import compare_checkpoints
from tlv_ai.training.pretrain import PretrainConfig, run_pretrain
from tlv_ai.training.sft import SFTConfig, run_sft

console = Console()
app = typer.Typer(help="AI_LM_TLV — 100 % lokale From-Scratch-KI (Tokenizer, Training, RAG, Agent, Web-UI).")

data_app = typer.Typer(help="Trainingsdaten verwalten, importieren und tokenisieren.")
tok_app = typer.Typer(help="Eigenen Byte-Level BPE Tokenizer trainieren & prüfen.")
train_app = typer.Typer(help="Pre-Training, SFT, LoRA und DPO lokal auf GPU/CPU ausführen.")
models_app = typer.Typer(help="Checkpoints verwalten, laden & als INT8 exportieren.")
eval_app = typer.Typer(help="Checkpoints vergleichen & Perplexity messen.")
rag_app = typer.Typer(help="Lokales Hybrid-RAG / Langzeitgedächtnis indexieren & durchsuchen.")

app.add_typer(data_app, name="data")
app.add_typer(tok_app, name="tokenizer")
app.add_typer(train_app, name="train")
app.add_typer(models_app, name="models")
app.add_typer(eval_app, name="eval")
app.add_typer(rag_app, name="rag")


def _state() -> AppState:
    return create_app_state()


def _find_tokenizer(state: AppState, tokenizer_path: str | None) -> Path:
    if tokenizer_path and Path(tokenizer_path).exists():
        return Path(tokenizer_path)
    cfg = state.config_manager.config
    if cfg.active_tokenizer_path and Path(cfg.active_tokenizer_path).exists():
        return Path(cfg.active_tokenizer_path)
    files = sorted(cfg.tokenizers_path.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if files:
        return files[0]
    console.print("[red]Kein Tokenizer gefunden.[/red] Starte zuerst: `tlv tokenizer train`")
    raise typer.Exit(1)


@app.command("hardware")
def cmd_hardware() -> None:
    """Zeigt GPU/CUDA/RAM-Diagnose und RTX-Empfehlungen für Modell-Presets."""
    rep = inspect_hardware()
    panel_txt = (
        f"[bold]OS:[/bold] {rep.os_name} | [bold]Python:[/bold] {rep.python_version} | [bold]PyTorch:[/bold] {rep.torch_version}\n"
        f"[bold]CPU:[/bold] {rep.cpu_cores_physical} Kerne ({rep.cpu_cores_logical} Threads) | "
        f"[bold]RAM:[/bold] {rep.ram_available_gb:.1f} / {rep.ram_total_gb:.1f} GB frei\n"
        f"[bold]GPU:[/bold] {rep.gpu_name or 'Keine CUDA-GPU'} | "
        f"[bold]CUDA:[/bold] {rep.cuda_version or '-'} | "
        f"[bold]VRAM:[/bold] {rep.vram_free_gb:.2f} / {rep.vram_total_gb:.2f} GB frei | "
        f"[bold]BF16:[/bold] {'Ja' if rep.bf16_supported else 'Nein'}"
    )
    console.print(Panel(panel_txt, title="AI_LM_TLV Hardware-Diagnose", border_style="cyan"))

    tbl = Table(title="Empfohlene Trainings-Presets")
    for col in ("Preset", "Micro-Batch", "Grad-Accum", "Checkpointing", "BF16", "VRAM ~", "Hinweis"):
        tbl.add_column(col)
    for r in rep.recommendations:
        status_color = "green" if r.feasible else "red"
        tbl.add_row(
            f"[{status_color}]{r.preset}[/{status_color}]",
            str(r.micro_batch_size),
            str(r.grad_accum_steps),
            "Ja" if r.gradient_checkpointing else "Nein",
            "Ja" if r.use_bf16 else "Nein",
            f"{r.estimated_vram_gb:.1f} GB",
            r.note,
        )
    console.print(tbl)


# === DATA ===
@data_app.command("bootstrap")
def cmd_data_bootstrap() -> None:
    """Erstellt den eingebauten Starter-Korpus (DE/EN/Code/Chat/Tool-Calling/DPO)."""
    st = _state()
    res = create_bootstrap_datasets(st.config_manager.config.raw_data_path, db=st.db)
    console.print(
        Panel(
            f"[green]Starter-Korpus bereit![/green]\n"
            f"- Pre-Training: {res['pretrain_path']}\n"
            f"- SFT (Chat & Agent): {res['sft_path']}\n"
            f"- DPO (Präferenzen): {res['dpo_path']}",
            title="Bootstrap-Datensätze",
        )
    )


@data_app.command("catalog")
def cmd_data_catalog() -> None:
    """Zeigt alle verfügbaren freien Trainings-Korpora (DE/EN/Code/Chat/Agent)."""
    tbl = Table(title="Verfügbare Open-Korpora (`tlv data fetch <id>`)")
    for col in ("ID", "Name", "Typ", "Standard", "Beschreibung"):
        tbl.add_column(col)
    for item in OPEN_CORPUS_CATALOG:
        tbl.add_row(item["id"], item["name"], item["kind"], str(item["default_samples"]), item["description"])
    console.print(tbl)


@data_app.command("fetch")
def cmd_data_fetch(
    pack_id: str = typer.Argument(..., help="Korpus-ID (siehe `tlv data catalog`)"),
    samples: int | None = typer.Option(None, help="Anzahl Beispiele/Artikel"),
) -> None:
    """Lädt einen freien Trainings-Korpus lokal herunter und registriert ihn in der DB."""
    st = _state()
    with console.status(f"Lade Korpus '{pack_id}' lokal herunter..."):
        res = fetch_open_corpus(pack_id, raw_dir=st.config_manager.config.raw_data_path, db=st.db, max_samples=samples)
    mb = res["bytes"] / (1024 * 1024)
    console.print(
        f"[green]Korpus '{pack_id}' gespeichert:[/green] {res['samples']} Einträge ({mb:.2f} MB) → {res['path']}"
    )


@data_app.command("import")
def cmd_data_import(
    path: Path = typer.Argument(..., help="Datei oder Ordner (TXT, MD, Code-Repo, PDF, JSONL)"),
    kind: str = typer.Option("pretrain", help="Datensatz-Typ: pretrain | sft | dpo | rag"),
    name: str | None = typer.Option(None, help="Anzeigename"),
    rag: bool = typer.Option(False, "--rag/--no-rag", help="Gleichzeitig ins lokale RAG-Gedächtnis indexieren"),
    collection: str = typer.Option("default", help="RAG-Collection bei --rag"),
) -> None:
    """Importiert lokale Dateien oder ganze Code-Ordner ins Training (und optional direkt ins RAG)."""
    st = _state()
    src = path.resolve()
    docs = extract_path(src)
    if not docs:
        console.print(f"[red]Keine unterstützten Dateien unter {src} gefunden.[/red]")
        raise typer.Exit(1)

    dest_dir = st.config_manager.config.raw_data_path / "imports"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        stored = src
    else:
        stored = dest_dir / f"{src.name}_merged.txt"
        stored.write_text("\n\n".join(d.content for d in docs), encoding="utf-8")

    chars = sum(len(d.content) for d in docs)
    ds = st.db.add_dataset(
        name=name or src.name,
        kind=kind,
        source_path=str(src),
        stored_path=str(stored),
        file_count=len(docs),
        byte_size=stored.stat().st_size,
        char_count=chars,
        sha256=text_sha256(docs[0].content[:1000]),
    )
    console.print(f"[green]Importiert:[/green] {ds['name']} (ID: {ds['id']}, {len(docs)} Dateien, {chars:,} Zeichen)")
    if rag:
        r_res = st.rag.index_path(collection, src)
        console.print(f"[cyan]Zusätzlich ins RAG ({collection}) indexiert:[/cyan] {r_res['files_indexed']} Dateien, {r_res['chunks_added']} Chunks.")


@data_app.command("list")
def cmd_data_list() -> None:
    """Listet alle registrierten Datensätze auf."""
    st = _state()
    rows = st.db.list_datasets()
    tbl = Table(title="Registrierte Datensätze")
    for col in ("ID", "Name", "Typ", "Dateien", "Zeichen", "Pfad"):
        tbl.add_column(col)
    for d in rows:
        tbl.add_row(d["id"], d["name"], d["kind"], str(d["file_count"]), f"{d['char_count']:,}", d["stored_path"])
    console.print(tbl)


@data_app.command("build-shards")
def cmd_build_shards(
    name: str = typer.Option("default", help="Name des Shard-Ordners"),
    tokenizer: str | None = typer.Option(None, help="Pfad zu tokenizer.json"),
    val_ratio: float = typer.Option(0.05, help="Validierungsanteil (0.01 - 0.5)"),
) -> None:
    """Tokenisiert Pre-Training-Datensätze in Memory-Mapped Binary Shards (.bin)."""
    st = _state()
    tok_path = _find_tokenizer(st, tokenizer)
    tok = TLVTokenizer.load(tok_path)
    datasets = st.db.list_datasets(kind="pretrain") or st.db.list_datasets()
    texts: list[str] = []
    for ds in datasets:
        p = Path(ds["stored_path"])
        if p.exists():
            for doc in extract_path(p):
                texts.append(doc.content)
    cleaned, stats = deduplicate_texts(texts, min_chars=15)
    out_dir = st.config_manager.config.shards_path / name
    manifest = build_pretrain_shards(cleaned, tok, out_dir, val_ratio=val_ratio)
    console.print(
        Panel(
            f"[green]Shards erstellt unter {out_dir}[/green]\n"
            f"Dokumente: {stats['kept']} (Duplikate entfernt: {stats['dropped_duplicate']})\n"
            f"Train-Tokens: {manifest['total_train_tokens']:,} | Val-Tokens: {manifest['total_val_tokens']:,} | Dtype: {manifest['dtype']}",
            title="Token-Shards",
        )
    )


# === TOKENIZER ===
@tok_app.command("train")
def cmd_tok_train(
    name: str = typer.Option("tlv_bpe", help="Name des Tokenizers"),
    vocab_size: int = typer.Option(4096, help="Ziel-Vokabulargröße (z. B. 4096, 8192, 32768)"),
    min_freq: int = typer.Option(2, help="Minimale Paar-Häufigkeit"),
) -> None:
    """Trainiert einen eigenen Byte-Level BPE Tokenizer auf deinen Datensätzen."""
    st = _state()
    datasets = st.db.list_datasets()
    if not datasets:
        console.print("[yellow]Keine Datensätze gefunden — erstelle zuerst den Starter-Korpus...[/yellow]")
        create_bootstrap_datasets(st.config_manager.config.raw_data_path, db=st.db)
        datasets = st.db.list_datasets()

    texts: list[str] = []
    for ds in datasets:
        p = Path(ds["stored_path"])
        if p.exists():
            for doc in extract_path(p):
                texts.append(doc.content)
    cleaned, _ = deduplicate_texts(texts, min_chars=10)
    tok = TLVTokenizer()
    with console.status(f"Trainiere Byte-Level BPE Tokenizer (Ziel: {vocab_size} Tokens)..."):
        stats = tok.train(cleaned, vocab_size=vocab_size, min_frequency=min_freq)

    out_path = st.config_manager.config.tokenizers_path / f"{name}.json"
    tok.save(out_path)
    st.config_manager.update({"active_tokenizer_path": str(out_path)})
    console.print(
        f"[green]Tokenizer gespeichert:[/green] {out_path} | Vokabular: {stats['vocab_size']} | Merges: {stats['merges_learned']}"
    )


@tok_app.command("inspect")
def cmd_tok_inspect(
    text: str = typer.Argument(..., help="Text zur Token-Analyse"),
    tokenizer: str | None = typer.Option(None, help="Pfad zu tokenizer.json"),
) -> None:
    """Zeigt alle Token-Stücke und Token-IDs für einen Text an."""
    st = _state()
    tok = TLVTokenizer.load(_find_tokenizer(st, tokenizer))
    pieces = tok.inspect(text)
    tbl = Table(title=f"Tokenisierung ({len(pieces)} Tokens für {len(text)} Zeichen)")
    for col in ("#", "Token-ID", "Text", "Bytes (Hex)", "Spezial"):
        tbl.add_column(col)
    for idx, p in enumerate(pieces):
        tbl.add_row(str(idx), str(p.token_id), repr(p.text), p.bytes_hex, "Ja" if p.is_special else "")
    console.print(tbl)


# === TRAINING ===
@train_app.command("pretrain")
def cmd_train_pretrain(
    preset: str = typer.Option("nano", help="Architektur-Preset: nano | small | base | medium"),
    name: str = typer.Option("tlv-pretrain", help="Checkpoint-Name"),
    shards: str = typer.Option("default", help="Shard-Ordnername oder Pfad"),
    tokenizer: str | None = typer.Option(None, help="Pfad zu tokenizer.json"),
    steps: int = typer.Option(100, help="Anzahl Optimizer-Schritte"),
    seq_len: int = typer.Option(256, help="Kontextlänge pro Trainingsbeispiel"),
    batch_size: int = typer.Option(4, help="Micro-Batch-Größe"),
    grad_accum: int = typer.Option(4, help="Gradient-Accumulation-Schritte"),
    lr: float = typer.Option(6e-4, help="Maximale Lernrate"),
    grad_ckpt: bool = typer.Option(False, help="Gradient Checkpointing (spart VRAM)"),
    resume: str | None = typer.Option(None, help="Checkpoint-Pfad zum Fortsetzen"),
) -> None:
    """Startet das From-Scratch Pre-Training (Stage 1) auf deiner GPU/CPU."""
    st = _state()
    tok_path = _find_tokenizer(st, tokenizer)
    shard_path = Path(shards) if Path(shards).exists() else (st.config_manager.config.shards_path / shards)
    if not (shard_path / "manifest.json").exists():
        console.print(f"[red]Shards nicht gefunden unter {shard_path}.[/red] Führe zuerst `tlv data build-shards` aus.")
        raise typer.Exit(1)

    cfg = PretrainConfig(
        preset=preset,
        output_name=name,
        shard_dir=str(shard_path),
        tokenizer_path=str(tok_path),
        resume_from=resume,
        steps=steps,
        seq_len=seq_len,
        micro_batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=lr,
        warmup_steps=min(200, max(10, steps // 20)),
        gradient_checkpointing=grad_ckpt,
        eval_interval=min(250, max(10, steps // 10)),
        save_interval=min(500, max(25, steps // 4)),
    )

    log_every = min(50, max(1, steps // 20))

    def on_m(m: dict[str, Any]) -> None:
        if m["step"] == 1 or m["step"] % log_every == 0 or m["val_loss"] is not None:
            val_str = f" | val_loss={m['val_loss']:.4f}" if m["val_loss"] is not None else ""
            console.print(
                f"[cyan]Step {m['step']}/{m['total_steps']}[/cyan] "
                f"loss={m['train_loss']:.4f}{val_str} | ppl={m['perplexity']:.2f} | "
                f"lr={m['lr']:.2e} | {m['tokens_per_sec']:.0f} tok/s | VRAM={m['vram_gb']:.2f} GB"
            )

    res = run_pretrain(cfg, app_config=st.config_manager.config, db=st.db, on_metric=on_m)
    ckpt = res["checkpoint"]
    st.config_manager.update({"active_checkpoint_id": ckpt["id"]})
    console.print(
        Panel(
            f"[green]Pre-Training abgeschlossen![/green]\n"
            f"Checkpoint-ID: [bold]{ckpt['id']}[/bold] ({ckpt['param_count']:,} Parameter)\n"
            f"Pfad: {ckpt['path']}",
            title="Checkpoint gespeichert",
        )
    )


@train_app.command("sft")
def cmd_train_sft(
    base: str | None = typer.Option(None, help="Basis-Checkpoint-ID (Standard: neuester Checkpoint)"),
    data: Path | None = typer.Option(None, help="SFT-JSONL-Datei (Standard: alle SFT-Datensätze)"),
    name: str = typer.Option("tlv-sft", help="Checkpoint-Name"),
    lora: bool = typer.Option(False, help="LoRA statt Full Fine-Tuning verwenden"),
    lora_rank: int = typer.Option(8, help="LoRA-Rang"),
    steps: int = typer.Option(50, help="Trainings-Schritte"),
    seq_len: int = typer.Option(512, help="Maximale Sequenzlänge"),
    batch_size: int = typer.Option(2, help="Micro-Batch-Größe"),
    grad_accum: int = typer.Option(4, help="Gradient-Accumulation-Schritte"),
    grad_ckpt: bool = typer.Option(False, help="Gradient Checkpointing aktivieren"),
    lr: float = typer.Option(2e-4, help="Lernrate"),
) -> None:
    """Startet Supervised Fine-Tuning (Full SFT oder LoRA) auf Chat-/Agent-Daten."""
    st = _state()
    base_id = base or st.config_manager.config.active_checkpoint_id
    if not base_id:
        ckpts = st.db.list_checkpoints()
        if not ckpts:
            console.print("[red]Kein Basis-Checkpoint vorhanden. Starte zuerst `tlv train pretrain`.[/red]")
            raise typer.Exit(1)
        base_id = ckpts[0]["id"]

    if data is not None:
        ds_paths = [str(data.resolve())]
    else:
        ds_paths = [d["stored_path"] for d in st.db.list_datasets(kind="sft") if Path(d["stored_path"]).exists()]
    if not ds_paths:
        console.print("[red]Keine SFT-Datensätze gefunden.[/red]")
        raise typer.Exit(1)

    cfg = SFTConfig(
        base_checkpoint_id=base_id,
        dataset_paths=ds_paths,
        output_name=name,
        use_lora=lora,
        lora_rank=lora_rank,
        steps=steps,
        max_seq_len=seq_len,
        micro_batch_size=batch_size,
        grad_accum_steps=grad_accum,
        gradient_checkpointing=grad_ckpt,
        lr=lr,
    )

    def on_m(m: dict[str, Any]) -> None:
        if m["step"] == 1 or m["step"] % max(1, steps // 20) == 0 or m["step"] == steps:
            console.print(
                f"[magenta]{m['stage'].upper()} Step {m['step']}/{m['total_steps']}[/magenta] "
                f"loss={m['train_loss']:.4f} | ppl={m['perplexity']:.2f} | {m['tokens_per_sec']:.0f} tok/s | VRAM={m['vram_gb']:.2f} GB"
            )

    res = run_sft(cfg, app_config=st.config_manager.config, db=st.db, on_metric=on_m)
    ckpt = res["checkpoint"]
    st.config_manager.update({"active_checkpoint_id": ckpt["id"]})
    console.print(f"[green]{ckpt['stage'].upper()} fertig![/green] Checkpoint-ID: [bold]{ckpt['id']}[/bold]")


@train_app.command("dpo")
def cmd_train_dpo(
    base: str | None = typer.Option(None, help="Basis-Checkpoint-ID"),
    data: Path | None = typer.Option(None, help="Optionale DPO-JSONL-Datei"),
    name: str = typer.Option("tlv-dpo", help="Checkpoint-Name"),
    steps: int = typer.Option(30, help="DPO-Schritte"),
    beta: float = typer.Option(0.1, help="DPO-Beta"),
) -> None:
    """Startet Direct Preference Optimization (DPO) auf Präferenzpaaren & Chat-Feedback."""
    st = _state()
    base_id = base or st.config_manager.config.active_checkpoint_id
    if not base_id:
        ckpts = st.db.list_checkpoints()
        if not ckpts:
            console.print("[red]Kein Basis-Checkpoint gefunden.[/red]")
            raise typer.Exit(1)
        base_id = ckpts[0]["id"]

    ds_paths = [str(data.resolve())] if data else [
        d["stored_path"] for d in st.db.list_datasets(kind="dpo") if Path(d["stored_path"]).exists()
    ]
    cfg = DPOConfig(base_checkpoint_id=base_id, dataset_paths=ds_paths, output_name=name, steps=steps, beta=beta)

    def on_m(m: dict[str, Any]) -> None:
        if m["step"] == 1 or m["step"] % max(1, steps // 6) == 0 or m["step"] == steps:
            console.print(f"[yellow]DPO Step {m['step']}/{m['total_steps']}[/yellow] loss={m['train_loss']:.4f}")

    res = run_dpo(cfg, app_config=st.config_manager.config, db=st.db, on_metric=on_m)
    ckpt = res["checkpoint"]
    st.config_manager.update({"active_checkpoint_id": ckpt["id"]})
    console.print(f"[green]DPO abgeschlossen![/green] Checkpoint-ID: [bold]{ckpt['id']}[/bold]")


# === MODELS & EVAL ===
@models_app.command("list")
def cmd_models_list() -> None:
    """Zeigt alle lokalen Checkpoints an."""
    st = _state()
    active = st.config_manager.config.active_checkpoint_id
    tbl = Table(title="Lokale Modell-Checkpoints")
    for col in ("Aktiv", "ID", "Name", "Stage", "Preset", "Parameter", "Step", "Loss"):
        tbl.add_column(col)
    for c in st.db.list_checkpoints():
        tbl.add_row(
            "*" if c["id"] == active else "",
            c["id"],
            c["name"],
            c["stage"],
            c["preset"],
            f"{c['param_count']:,}",
            str(c["step"]),
            f"{c['train_loss']:.4f}" if c["train_loss"] is not None else "-",
        )
    console.print(tbl)


@models_app.command("export-int8")
def cmd_models_export_int8(ckpt_id: str = typer.Argument(..., help="Checkpoint-ID")) -> None:
    """Quantisiert einen Checkpoint auf INT8 (Per-Channel) und exportiert ihn lokal."""
    st = _state()
    ckpt = st.db.get_checkpoint(ckpt_id)
    if not ckpt:
        console.print("[red]Checkpoint nicht gefunden.[/red]")
        raise typer.Exit(1)
    model = TLVTransformer.load_pretrained(ckpt["path"], device="cpu")
    quantize_model_int8(model)
    out_dir = st.config_manager.config.exports_path / f"{ckpt['name']}_int8"
    save_quantized_int8(model, out_dir, tokenizer_path=ckpt["tokenizer_path"])
    console.print(f"[green]INT8-Modell exportiert nach:[/green] {out_dir}")


@eval_app.command("compare")
def cmd_eval_compare(
    ckpt_a: str = typer.Argument(..., help="Erste Checkpoint-ID"),
    ckpt_b: str = typer.Argument(..., help="Zweite Checkpoint-ID"),
    prompt: list[str] = typer.Option(["Wer bist du?", "Schreibe eine Python-Funktion."], help="Test-Prompts"),
) -> None:
    """Vergleicht zwei Checkpoints direkt nebeneinander."""
    st = _state()
    ca = st.db.get_checkpoint(ckpt_a)
    cb = st.db.get_checkpoint(ckpt_b)
    if not ca or not cb:
        console.print("[red]Mindestens ein Checkpoint nicht gefunden.[/red]")
        raise typer.Exit(1)
    res = compare_checkpoints(ca["path"], cb["path"], list(prompt))
    for i, p in enumerate(prompt):
        console.print(Panel(f"[bold]Prompt:[/bold] {p}", border_style="blue"))
        console.print(f"[cyan]Modell A ({ckpt_a}):[/cyan] {res['model_a']['outputs'][i]['response']}")
        console.print(f"[magenta]Modell B ({ckpt_b}):[/magenta] {res['model_b']['outputs'][i]['response']}")


# === RAG ===
@rag_app.command("index")
def cmd_rag_index(
    path: Path = typer.Argument(..., help="Datei oder Projektverzeichnis zum Indexieren"),
    collection: str = typer.Option("default", help="Name der Wissens-Collection"),
) -> None:
    """Indexiert Dokumente, PDFs oder Codebases ins lokale Hybrid-RAG."""
    st = _state()
    res = st.rag.index_path(collection, path)
    console.print(
        f"[green]RAG indexiert ({collection}):[/green] {res['files_indexed']} neu, "
        f"{res['files_skipped_unchanged']} unverändert, {res['chunks_added']} Chunks."
    )


@rag_app.command("query")
def cmd_rag_query(
    query: str = typer.Argument(..., help="Suchanfrage"),
    collection: str | None = typer.Option(None, help="Optionale Collection"),
    top_k: int = typer.Option(5, help="Anzahl Treffer"),
) -> None:
    """Durchsucht das lokale Langzeitgedächtnis (BM25 + Vektoren + RRF)."""
    st = _state()
    hits = st.rag.search(query, collection_name=collection, top_k=top_k)
    if not hits:
        console.print("[yellow]Keine Treffer gefunden.[/yellow]")
        return
    for idx, h in enumerate(hits, start=1):
        snippet = h.content[:360].replace("\n", " ")
        console.print(
            Panel(
                f"{snippet}...",
                title=f"#{idx} {h.title} ({h.collection}) | RRF={h.score:.4f}",
                border_style="green",
            )
        )


# === INTERAKTIVER CHAT & AGENT ===
@app.command("chat")
def cmd_chat(
    mode: str = typer.Option("chat", help="Modus: chat | agent"),
    rag: bool = typer.Option(True, "--rag/--no-rag", help="Lokales RAG automatisch einbinden"),
    checkpoint: str | None = typer.Option(None, help="Checkpoint-ID"),
    workspace: Path | None = typer.Option(None, help="Workspace-Pfad für Agent-Tools"),
    temperature: float = typer.Option(0.7, help="Sampling-Temperatur"),
) -> None:
    """Startet den interaktiven Terminal-Assistenten im Chat- oder Agent-Modus."""
    st = _state()
    conv = st.db.create_conversation(title="CLI-Session", mode=mode, checkpoint_id=checkpoint)
    current_mode = mode
    rag_enabled = rag
    samp = SamplingConfig(temperature=temperature)

    console.print(
        Panel(
            f"[bold cyan]AI_LM_TLV Terminal-Assistent[/bold cyan]\n"
            f"Modus: [bold]{current_mode}[/bold] | RAG: [bold]{'An' if rag_enabled else 'Aus'}[/bold]\n"
            f"Befehle: `/mode chat|agent`, `/rag on|off`, `/rag <suche>`, `/ls`, `/read <pfad>`, `/exit`",
            border_style="cyan",
        )
    )

    def on_event(ev: dict[str, Any]) -> None:
        et = ev.get("type")
        if et == "token":
            console.print(ev.get("text", ""), end="", highlight=False)
        elif et == "rag_context":
            srcs = ", ".join(s["title"] for s in ev.get("sources", [])[:3])
            console.print(f"\n[dim]RAG-Kontext geladen: {srcs}[/dim]")
        elif et == "tool_result":
            d = ev.get("data", {})
            status = "[green]OK[/green]" if d.get("ok") else "[red]FEHLER[/red]"
            console.print(f"\n[dim]Tool {d.get('name')}: {status}[/dim]")

    def approval_cb(req: ToolRequest) -> bool:
        console.print()
        console.print(Panel(req.preview, title=f"Freigabe erforderlich: {req.name} ({req.category})", border_style="yellow"))
        if req.diff:
            console.print(Syntax(req.diff, "diff", theme="monokai"))
        return Confirm.ask("Diesen Tool-Aufruf erlauben?", default=False)

    while True:
        try:
            user_input = console.input("\n[bold green]Du > [/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Beendet.[/dim]")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input.startswith("/mode "):
            new_m = user_input.split(maxsplit=1)[1].strip().lower()
            if new_m in ("chat", "agent"):
                current_mode = new_m
                console.print(f"[cyan]Modus gewechselt zu: {current_mode}[/cyan]")
            continue
        if user_input in ("/rag on", "/rag off"):
            rag_enabled = user_input.endswith("on")
            console.print(f"[cyan]RAG: {'An' if rag_enabled else 'Aus'}[/cyan]")
            continue

        console.print("[bold cyan]AI_LM_TLV > [/bold cyan]", end="")
        try:
            st.agent.run_turn(
                conversation_id=conv["id"],
                user_message=user_input,
                mode=current_mode,
                use_rag=rag_enabled,
                checkpoint_id=checkpoint,
                sampling=samp,
                workspace_override=workspace,
                on_event=on_event,
                approval_callback=approval_cb,
            )
            console.print()
        except Exception as exc:
            console.print(f"\n[red]Fehler:[/red] {exc}")


# === SERVER ===
@app.command("serve")
def cmd_serve(
    host: str = typer.Option("127.0.0.1", help="Lokale Bind-Adresse"),
    port: int = typer.Option(8000, help="Port"),
) -> None:
    """Startet das lokale Backend + die Web-UI im Browser (100 % lokal)."""
    console.print(
        Panel(
            f"[bold green]AI_LM_TLV Studio läuft lokal unter http://{host}:{port}[/bold green]\n"
            f"100 % offline · Strg+C zum Beenden",
            border_style="green",
        )
    )
    uvicorn.run(create_app(), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
