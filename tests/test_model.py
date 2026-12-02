"""Tests für TLVTransformer, KV-Cache-Äquivalenz, Chunked-CE, LoRA, INT8 & Safetensors."""

from pathlib import Path

import pytest
import torch

from tlv_ai.core.config import SamplingConfig
from tlv_ai.inference import KVCache, TextGenerator, load_quantized_int8, quantize_model_int8, save_quantized_int8
from tlv_ai.model import MODEL_PRESETS, ModelConfig, TLVTransformer, inject_lora, merge_lora
from tlv_ai.tokenizer import TLVTokenizer


def _tiny_config(tie: bool = True) -> ModelConfig:
    return ModelConfig(
        vocab_size=300,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        tie_embeddings=tie,
        qk_norm=True,
        preset_name="test-tiny",
    )


def test_presets_valid_and_param_counts() -> None:
    expected_ranges = {
        "nano": (20_000_000, 32_000_000),
        "small": (70_000_000, 95_000_000),
        "base": (140_000_000, 175_000_000),
        "medium": (260_000_000, 310_000_000),
    }
    for name in MODEL_PRESETS:
        cfg = ModelConfig.from_preset(name)
        est = cfg.estimate_params()
        lo, hi = expected_ranges[name]
        assert lo <= est <= hi, f"Preset {name} hat unerwartete Parameterzahl: {est}"


def test_kv_cache_exact_equivalence() -> None:
    torch.manual_seed(0)
    model = TLVTransformer(_tiny_config())
    model.eval()
    seq = torch.randint(0, 300, (1, 16))

    with torch.no_grad():
        full_logits, _ = model(seq, kv_cache=None, start_pos=0)
        assert full_logits is not None

        # Prefill 10 Tokens, dann 6 Tokens einzeln mit KV-Cache dekodieren
        cache = KVCache(model.config.n_layers)
        prefill_logits, _ = model(seq[:, :10], kv_cache=cache, start_pos=0)
        assert prefill_logits is not None
        assert torch.allclose(full_logits[:, :10, :], prefill_logits, atol=1e-5)

        for pos in range(10, 16):
            step_logits, _ = model(seq[:, pos : pos + 1], kv_cache=cache, start_pos=pos)
            assert step_logits is not None
            assert torch.allclose(full_logits[:, pos : pos + 1, :], step_logits, atol=1e-5)


def test_chunked_cross_entropy_equivalence() -> None:
    torch.manual_seed(1)
    model = TLVTransformer(_tiny_config())
    x = torch.randint(0, 300, (2, 24))
    y = x.clone()
    y[:, :5] = -100

    _, loss_full = model(x, labels=y, chunked_ce=False)
    _, loss_chunked = model(x, labels=y, chunked_ce=True, ce_chunk_size=7)
    assert loss_full is not None and loss_chunked is not None
    assert torch.allclose(loss_full, loss_chunked, atol=1e-5)


def test_lora_identity_and_lossless_merge() -> None:
    torch.manual_seed(2)
    model = TLVTransformer(_tiny_config())
    model.eval()
    x = torch.randint(0, 300, (1, 10))

    with torch.no_grad():
        base_out, _ = model(x)

    n_inj = inject_lora(model, rank=4, alpha=8.0, dropout=0.0)
    assert n_inj == 2 * 7  # 2 Layer * 7 Projektionen

    # Direkt nach Injection muss Output identisch sein (lora_b == 0)
    with torch.no_grad():
        lora_init_out, _ = model(x)
    assert torch.allclose(base_out, lora_init_out, atol=1e-6)

    # Nach Änderung von lora_b muss Merge exakt dieselbe Ausgabe liefern
    for name, p in model.named_parameters():
        if "lora_b" in name:
            with torch.no_grad():
                p.fill_(0.05)

    with torch.no_grad():
        before_merge, _ = model(x)
    n_merged = merge_lora(model)
    assert n_merged == n_inj
    with torch.no_grad():
        after_merge, _ = model(x)
    assert torch.allclose(before_merge, after_merge, atol=1e-5)


def test_safetensors_int8_embeddings_and_streaming(tmp_path: Path) -> None:
    torch.manual_seed(3)
    tok = TLVTokenizer()
    cfg = _tiny_config(tie=True)
    cfg.vocab_size = tok.vocab_size
    model = TLVTransformer(cfg)
    model.eval()

    # Embeddings
    inp = torch.randint(0, tok.vocab_size, (2, 8))
    emb = model.extract_embeddings(inp)
    assert emb.shape == (2, cfg.d_model)
    norms = torch.linalg.norm(emb, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Safetensors Save/Load
    save_dir = model.save_pretrained(tmp_path / "ckpt", tokenizer=tok, metadata={"step": 5})
    reloaded = TLVTransformer.load_pretrained(save_dir, device="cpu")
    with torch.no_grad():
        o1, _ = model(inp)
        o2, _ = reloaded(inp)
    assert torch.allclose(o1, o2, atol=1e-6)
    assert reloaded.lm_head.weight.data_ptr() == reloaded.tok_embeddings.weight.data_ptr()

    # Streaming Generation (inkl. überlangem Prompt > max_seq_len -> muss trotzdem Antwort-Budget reservieren)
    gen = TextGenerator(reloaded, tok, device="cpu")
    out = gen.generate("Hallo", sampling=SamplingConfig(temperature=0.0, max_new_tokens=8))
    assert isinstance(out, str) and len(out) > 0
    long_prompt = "Hallo Welt Testprompt " * 80
    long_chunks = list(gen.stream(long_prompt, sampling=SamplingConfig(temperature=0.7, max_new_tokens=20, seed=42)))
    assert long_chunks[-1].tokens_generated >= 6

    # INT8 Quantisierung + Save/Load
    quantize_model_int8(reloaded)
    q_dir = save_quantized_int8(reloaded, tmp_path / "ckpt_int8", tokenizer_path=save_dir / "tokenizer.json")
    q_loaded = load_quantized_int8(q_dir, device="cpu")
    with torch.no_grad():
        oq, _ = q_loaded(inp)
    assert oq.shape == o1.shape
    assert torch.isfinite(oq).all()


def test_effort_sampling_and_think_budget() -> None:
    """Budget Forcing: <|/think|> frühestens nach min_tokens, spätestens nach max_tokens; Low bleibt unverändert."""
    from tlv_ai.inference.effort import ThinkBudget, effort_sampling, get_effort
    from tlv_ai.inference.generator import THINK_GRACE_TOKENS
    from tlv_ai.tokenizer.special_tokens import SPECIAL_TOKENS

    base = SamplingConfig(temperature=0.7, max_new_tokens=512)
    assert effort_sampling(base, "low") == base
    assert get_effort(None).level == "low" and get_effort("quatsch").level == "low"
    med, high = effort_sampling(base, "medium"), effort_sampling(base, "high")
    assert base.max_new_tokens < med.max_new_tokens < high.max_new_tokens <= 4096
    assert high.temperature < med.temperature < base.temperature

    torch.manual_seed(5)
    tok = TLVTokenizer()
    cfg = _tiny_config(tie=True)
    cfg.vocab_size = tok.vocab_size
    gen = TextGenerator(TLVTransformer(cfg), tok, device="cpu")
    end_id = tok.special_ids.think_end_id
    control_ids = set(range(len(SPECIAL_TOKENS)))
    for seed in range(3):
        samp = SamplingConfig(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, max_new_tokens=100, seed=seed)
        chunks = list(gen.stream("<|assistant|>\n<|think|>\n", sampling=samp, think=ThinkBudget(min_tokens=5, max_tokens=12), min_new_tokens=4))
        ids = [c.token_id for c in chunks if c.token_id >= 0 and not c.finished]
        assert end_id in ids
        pos = ids.index(end_id)
        assert 5 <= pos <= 12 + THINK_GRACE_TOKENS  # Denkblock schließt innerhalb des Budgets (+ Satzende)
        assert not control_ids & set(ids[:pos])  # kein Stop/Tool-Call mitten im Denken
        assert ids.count(end_id) == 1
        assert len(ids) - pos - 1 >= 4 or chunks[-1].finish_reason != "stop_token"
