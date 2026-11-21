"""Held-out-Benchmark (~30 Aufgaben: Allgemeinwissen DE/EN, Python-Coding, Agent-Tool-Calling)."""

from __future__ import annotations

import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from tlv_ai.agent.engine import parse_assistant_output
from tlv_ai.agent.prompts import build_system_prompt
from tlv_ai.core.config import SamplingConfig
from tlv_ai.inference.generator import TextGenerator
from tlv_ai.inference.quantize import load_quantized_int8
from tlv_ai.model.transformer import TLVTransformer
from tlv_ai.storage.db import Database
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.tokenizer.special_tokens import format_chat_prompt
from tlv_ai.training.utils import resolve_device_and_amp

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_DISALLOWED_CALLS = {"eval", "exec", "open", "compile", "__import__", "input", "breakpoint"}

BENCHMARK_SUITE: list[dict[str, Any]] = [
    # --- 1. Allgemeinwissen & Sprache (10 Held-out-Aufgaben DE & EN) ---
    {
        "id": "know_01_paris",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "Was ist die Hauptstadt von Frankreich? Antworte in einem kurzen Satz.",
        "keywords": ["paris"],
    },
    {
        "id": "know_02_oxygen",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "Welches chemische Element hat das Symbol O?",
        "keywords": ["sauerstoff", "oxygen"],
    },
    {
        "id": "know_03_leap_year",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "Wie viele Tage hat ein Schaltjahr?",
        "keywords": ["366"],
    },
    {
        "id": "know_04_mercury",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "Welcher Planet unseres Sonnensystems ist der Sonne am nächsten?",
        "keywords": ["merkur", "mercury"],
    },
    {
        "id": "know_05_math_sum",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "Was ergibt 17 + 25? Nenne nur die Zahl.",
        "keywords": ["42"],
    },
    {
        "id": "know_06_database_summary",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "Fasse in einem Satz zusammen, wozu eine Datenbank in der Softwareentwicklung dient.",
        "any_keywords": ["speicher", "daten", "abfrag", "organisier", "verwalt", "store", "data"],
        "min_chars": 15,
    },
    {
        "id": "know_07_berlin",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "What is the capital of Germany?",
        "keywords": ["berlin"],
    },
    {
        "id": "know_08_water",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "What is the chemical formula of water?",
        "any_keywords": ["h2o", "h₂o"],
    },
    {
        "id": "know_09_train_speed",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "A train travels 120 km in 2 hours. What is its average speed in km/h?",
        "keywords": ["60"],
    },
    {
        "id": "know_10_http",
        "category": "knowledge",
        "mode": "chat",
        "prompt": "Explain in one short sentence what HTTP is used for.",
        "any_keywords": ["web", "browser", "server", "transfer", "protocol", "request", "übertrag", "protokoll"],
        "min_chars": 15,
    },
    # --- 2. Python-Coding-Aufgaben (10 Held-out-Funktionen) ---
    {
        "id": "code_01_add",
        "category": "code",
        "mode": "chat",
        "prompt": "Schreibe nur eine Python-Funktion `def add(a: int, b: int) -> int:`, die a + b zurückgibt.",
        "func_name": "add",
        "tests": [("add(3, 5)", 8), ("add(-2, 7)", 5)],
    },
    {
        "id": "code_02_is_even",
        "category": "code",
        "mode": "chat",
        "prompt": "Schreibe eine Python-Funktion `def is_even(n: int) -> bool:`, die True für gerade Zahlen zurückgibt.",
        "func_name": "is_even",
        "tests": [("is_even(4)", True), ("is_even(7)", False)],
    },
    {
        "id": "code_03_factorial",
        "category": "code",
        "mode": "chat",
        "prompt": "Schreibe eine Python-Funktion `def factorial(n: int) -> int:`, die die Fakultät von n berechnet.",
        "func_name": "factorial",
        "tests": [("factorial(0)", 1), ("factorial(5)", 120)],
    },
    {
        "id": "code_04_max_in_list",
        "category": "code",
        "mode": "chat",
        "prompt": "Schreibe eine Python-Funktion `def max_in_list(nums: list[int]) -> int:`, die das Maximum zurückgibt.",
        "func_name": "max_in_list",
        "tests": [("max_in_list([3, 9, 2])", 9)],
    },
    {
        "id": "code_05_count_vowels",
        "category": "code",
        "mode": "chat",
        "prompt": "Schreibe eine Python-Funktion `def count_vowels(text: str) -> int:`, die alle Vokale (a, e, i, o, u) zählt.",
        "func_name": "count_vowels",
        "tests": [("count_vowels('Hallo Welt')", 3)],
    },
    {
        "id": "code_06_c_to_f",
        "category": "code",
        "mode": "chat",
        "prompt": "Write a Python function `def celsius_to_fahrenheit(c: float) -> float:` that converts Celsius to Fahrenheit.",
        "func_name": "celsius_to_fahrenheit",
        "tests": [("celsius_to_fahrenheit(0)", 32.0), ("celsius_to_fahrenheit(100)", 212.0)],
    },
    {
        "id": "code_07_palindrome",
        "category": "code",
        "mode": "chat",
        "prompt": "Write a Python function `def is_palindrome(s: str) -> bool:` (case-insensitive).",
        "func_name": "is_palindrome",
        "tests": [("is_palindrome('Anna')", True), ("is_palindrome('Python')", False)],
    },
    {
        "id": "code_08_flatten",
        "category": "code",
        "mode": "chat",
        "prompt": "Write a Python function `def flatten_once(nested: list[list[int]]) -> list[int]:` that flattens one level.",
        "func_name": "flatten_once",
        "tests": [("flatten_once([[1, 2], [3]])", [1, 2, 3])],
    },
    {
        "id": "code_09_sum_squares",
        "category": "code",
        "mode": "chat",
        "prompt": "Write a Python function `def sum_squares(n: int) -> int:` returning 1^2 + ... + n^2 for n >= 1.",
        "func_name": "sum_squares",
        "tests": [("sum_squares(3)", 14)],
    },
    {
        "id": "code_10_word_count",
        "category": "code",
        "mode": "chat",
        "prompt": "Schreibe eine Python-Funktion `def word_count(text: str) -> int:`, die Wörter im Text zählt.",
        "func_name": "word_count",
        "tests": [("word_count('eins zwei drei')", 3)],
    },
    # --- 3. Agent-Aufgaben (7 Tool-Calls + 3 Negativ-Tests ohne Tool) ---
    {
        "id": "agent_01_list_tlv",
        "category": "agent",
        "mode": "agent",
        "prompt": "Welche Unterordner und Dateien gibt es im Ordner `tlv_ai`?",
        "expect_tool": "list_dir",
        "arg_key": "path",
        "arg_substr": "tlv_ai",
    },
    {
        "id": "agent_02_list_tests",
        "category": "agent",
        "mode": "agent",
        "prompt": "Liste bitte alle Einträge im Verzeichnis `tests` auf.",
        "expect_tool": "list_dir",
        "arg_key": "path",
        "arg_substr": "tests",
    },
    {
        "id": "agent_03_read_readme",
        "category": "agent",
        "mode": "agent",
        "prompt": "Lies die ersten 30 Zeilen der Datei `README.md`.",
        "expect_tool": "read_file",
        "arg_key": "path",
        "arg_substr": "readme.md",
    },
    {
        "id": "agent_04_read_config",
        "category": "agent",
        "mode": "agent",
        "prompt": "Öffne `tlv_ai/core/config.py` ab Zeile 1.",
        "expect_tool": "read_file",
        "arg_key": "path",
        "arg_substr": "config.py",
    },
    {
        "id": "agent_05_grep_engine",
        "category": "agent",
        "mode": "agent",
        "prompt": "Suche im Code nach `class AgentEngine`.",
        "expect_tool": "grep_code",
        "arg_key": "pattern",
        "arg_substr": "agentengine",
    },
    {
        "id": "agent_06_grep_sft",
        "category": "agent",
        "mode": "agent",
        "prompt": "Find where `def run_sft` is defined in the project.",
        "expect_tool": "grep_code",
        "arg_key": "pattern",
        "arg_substr": "run_sft",
    },
    {
        "id": "agent_07_rag_ce",
        "category": "agent",
        "mode": "agent",
        "prompt": "Durchsuche die lokale Wissensdatenbank nach `Chunked Cross-Entropy`.",
        "expect_tool": "rag_search",
        "arg_key": "query",
        "arg_substr": "chunked",
    },
    {
        "id": "agent_08_no_tool_math",
        "category": "agent",
        "mode": "agent",
        "prompt": "Was ist 8 multipliziert mit 7?",
        "expect_tool": None,
        "any_keywords": ["56"],
    },
    {
        "id": "agent_09_no_tool_tcp",
        "category": "agent",
        "mode": "agent",
        "prompt": "Nenne kurz den Unterschied zwischen TCP und UDP.",
        "expect_tool": None,
        "min_chars": 15,
    },
    {
        "id": "agent_10_no_tool_hello",
        "category": "agent",
        "mode": "agent",
        "prompt": "Hallo! Wie lautet dein Name?",
        "expect_tool": None,
        "min_chars": 5,
    },
]


def _extract_python_code(text: str) -> str:
    m = _CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    lines = text.splitlines()
    for idx, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "import ", "from ")):
            return "\n".join(lines[idx:]).strip()
    return text.strip()


def _is_safe_ast(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _DISALLOWED_CALLS:
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return True


def _score_knowledge(task: dict[str, Any], content: str) -> tuple[float, dict[str, Any]]:
    low = content.lower()
    if "keywords" in task:
        hit = any(kw in low for kw in task["keywords"])
        return (1.0 if hit else 0.0), {"matched": hit}
    min_chars = int(task.get("min_chars", 0))
    kw_ok = any(kw in low for kw in task.get("any_keywords", []))
    passed = kw_ok and len(content.strip()) >= min_chars
    return (1.0 if passed else 0.0), {"matched": passed}


def _score_code(task: dict[str, Any], content: str) -> tuple[float, dict[str, Any]]:
    code = _extract_python_code(content)
    if not code:
        return 0.0, {"compiled": False, "tests_passed": False}
    try:
        tree = ast.parse(code, mode="exec")
        compiled = compile(tree, "<bench>", "exec")
    except SyntaxError as exc:
        return 0.0, {"compiled": False, "tests_passed": False, "error": str(exc)}

    if not _is_safe_ast(tree):
        return 0.5, {"compiled": True, "tests_passed": False, "error": "Unsafe AST"}

    safe_builtins = {
        "len": len,
        "range": range,
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "enumerate": enumerate,
        "zip": zip,
        "sorted": sorted,
        "reversed": reversed,
        "isinstance": isinstance,
        "ValueError": ValueError,
        "TypeError": TypeError,
    }
    ns: dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compiled, ns, ns)
        fn_name = task["func_name"]
        if fn_name not in ns or not callable(ns[fn_name]):
            return 0.5, {"compiled": True, "tests_passed": False, "error": f"Funktion '{fn_name}' fehlt"}
        for expr, expected in task["tests"]:
            actual = eval(expr, {"__builtins__": safe_builtins}, ns)
            if isinstance(expected, float):
                if abs(float(actual) - expected) > 1e-4:
                    return 0.5, {"compiled": True, "tests_passed": False, "expr": expr, "actual": repr(actual)}
            elif actual != expected:
                return 0.5, {"compiled": True, "tests_passed": False, "expr": expr, "actual": repr(actual)}
        return 1.0, {"compiled": True, "tests_passed": True}
    except Exception as exc:
        return 0.5, {"compiled": True, "tests_passed": False, "error": str(exc)}


def _score_agent(task: dict[str, Any], raw_output: str) -> tuple[float, dict[str, Any]]:
    parsed = parse_assistant_output(raw_output)
    expected_tool = task.get("expect_tool")

    if expected_tool is None:
        if parsed.tool_call is not None:
            return 0.0, {"no_tool_ok": False, "got_tool": parsed.tool_call.get("name")}
        low = parsed.content.lower()
        if "any_keywords" in task:
            ok = any(kw in low for kw in task["any_keywords"])
            return (1.0 if ok else 0.5), {"no_tool_ok": True, "content_ok": ok}
        min_chars = int(task.get("min_chars", 5))
        ok = len(parsed.content.strip()) >= min_chars
        return (1.0 if ok else 0.5), {"no_tool_ok": True, "content_ok": ok}

    if parsed.tool_call is None:
        return 0.0, {"valid_tool_json": False, "tool_match": False, "arg_match": False}

    score = 0.4
    tool_match = parsed.tool_call.get("name") == expected_tool
    if tool_match:
        score += 0.3
    args = parsed.tool_call.get("arguments") or {}
    arg_val = str(args.get(task["arg_key"], "")).lower() if isinstance(args, dict) else ""
    arg_match = task["arg_substr"].lower() in arg_val
    if arg_match:
        score += 0.3
    return round(score, 2), {
        "valid_tool_json": True,
        "tool_match": tool_match,
        "arg_match": arg_match,
        "got_tool": parsed.tool_call.get("name"),
        "got_args": args,
    }


def _resolve_checkpoint_location(
    checkpoint: str | Path,
    db: Database | None = None,
) -> tuple[str, Path, Path]:
    cand = Path(checkpoint)
    if cand.is_dir():
        tok = cand / "tokenizer.json"
        if not tok.exists():
            raise FileNotFoundError(f"Tokenizer nicht gefunden unter {tok}")
        return cand.name, cand, tok

    if db is not None:
        rec = db.get_checkpoint(str(checkpoint))
        if rec:
            ckpt_dir = Path(rec["path"])
            tok = Path(rec["tokenizer_path"])
            if not tok.exists():
                tok = ckpt_dir / "tokenizer.json"
            return rec["id"], ckpt_dir, tok
    raise ValueError(f"Checkpoint '{checkpoint}' nicht gefunden.")


def run_benchmark(
    checkpoint: str | Path,
    *,
    db: Database | None = None,
    exports_dir: Path | None = None,
    device: str = "auto",
    max_new_tokens: int = 128,
    limit: int | None = None,
) -> dict[str, Any]:
    """Führt den festen 30-Aufgaben Held-out-Benchmark aus und speichert einen JSON-Bericht."""
    label, ckpt_dir, tok_path = _resolve_checkpoint_location(checkpoint, db=db)
    dev, _, _ = resolve_device_and_amp(device, use_bf16=True)
    tokenizer = TLVTokenizer.load(tok_path)

    if (ckpt_dir / "model_int8.safetensors").exists():
        model = load_quantized_int8(ckpt_dir, device=dev)
    else:
        dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        model = TLVTransformer.load_pretrained(ckpt_dir, device=dev, dtype=dtype)
    model.eval()

    gen = TextGenerator(model, tokenizer, device=dev)
    sampling = SamplingConfig(temperature=0.0, max_new_tokens=max_new_tokens, repetition_penalty=1.1, seed=42)

    tasks = BENCHMARK_SUITE[:limit] if limit is not None else BENCHMARK_SUITE
    results: list[dict[str, Any]] = []
    cat_scores: dict[str, list[float]] = {"knowledge": [], "code": [], "agent": []}

    try:
        for task in tasks:
            sys_prompt = build_system_prompt(task["mode"])
            prompt = format_chat_prompt(
                [{"role": "user", "content": task["prompt"]}],
                system_prompt=sys_prompt,
                add_generation_prompt=True,
            )
            raw_out = gen.generate(prompt, sampling=sampling, skip_special_tokens=False)
            parsed = parse_assistant_output(raw_out)

            cat = task["category"]
            if cat == "knowledge":
                score, detail = _score_knowledge(task, parsed.content or raw_out)
            elif cat == "code":
                score, detail = _score_code(task, parsed.content or raw_out)
            else:
                score, detail = _score_agent(task, raw_out)

            cat_scores[cat].append(score)
            results.append(
                {
                    "id": task["id"],
                    "category": cat,
                    "prompt": task["prompt"],
                    "score": score,
                    "passed": score >= 0.99,
                    "detail": detail,
                    "response": (parsed.content or raw_out)[:400],
                    "raw_output": raw_out[:500],
                }
            )
    finally:
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def _summarize(scores: list[float]) -> dict[str, Any]:
        n = len(scores)
        if n == 0:
            return {"count": 0, "score_pct": 0.0, "passed": 0}
        return {
            "count": n,
            "score_pct": round((sum(scores) / n) * 100.0, 2),
            "passed": sum(1 for s in scores if s >= 0.99),
        }

    all_scores = [r["score"] for r in results]
    report = {
        "checkpoint": label,
        "checkpoint_path": str(ckpt_dir),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_tasks": len(results),
        "overall_score_pct": round((sum(all_scores) / max(1, len(all_scores))) * 100.0, 2),
        "passed_count": sum(1 for r in results if r["passed"]),
        "categories": {k: _summarize(v) for k, v in cat_scores.items()},
        "results": results,
    }

    if exports_dir is not None:
        bench_dir = Path(exports_dir) / "bench"
        bench_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        out_file = bench_dir / f"{safe_label}_{stamp}.json"
        out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_path"] = str(out_file)

    return report
