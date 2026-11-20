"""Tests für den 100 % eigenen Byte-Level BPE Tokenizer und SFT-Masking."""

from pathlib import Path

from tlv_ai.tokenizer import TLVTokenizer, format_chat_prompt, tokenize_sft_conversation


def test_bpe_train_roundtrip_and_persistence(tmp_path: Path) -> None:
    corpus = [
        "Künstliche Intelligenz läuft 100 % lokal auf einer RTX 4070 GPU mit bfloat16!",
        "Ärgerliche Umlaute: äöü ÄÖÜ ß Straße Größe Übung — plus Emojis 🚀🧠.",
        "def binary_search(items: list[int], target: int) -> int:\n    return -1\n",
        "Künstliche Intelligenz trainiert Datenverarbeitungsanlagen lokal mit PyTorch.",
    ] * 10

    tok = TLVTokenizer()
    stats = tok.train(corpus, vocab_size=600, min_frequency=2)
    assert stats["merges_learned"] > 50
    assert tok.vocab_size == 16 + 256 + stats["merges_learned"]

    samples = [
        "Hallo Welt! Größe, Straße, Übung, ß, äöü 🚀",
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        '<|system|>\nDu bist lokal.\n<|end|>\n<|tool_call|>{"name": "list_dir"}<|/tool_call|>',
    ]
    for s in samples:
        ids = tok.encode(s, add_bos=False, add_eos=False, allow_special=True)
        decoded = tok.decode(ids, skip_special_tokens=False)
        assert decoded == s

    # Spezial-Tokens müssen atomare einzelne IDs bleiben
    special_ids = tok.encode("<|think|><|/think|><|tool_call|><|/tool_call|>")
    assert special_ids == [
        tok.special_ids.think_start_id,
        tok.special_ids.think_end_id,
        tok.special_ids.tool_call_start_id,
        tok.special_ids.tool_call_end_id,
    ]

    # Save & Load Roundtrip
    saved = tok.save(tmp_path / "tokenizer.json")
    loaded = TLVTokenizer.load(saved)
    assert loaded.vocab_size == tok.vocab_size
    for s in samples:
        assert loaded.encode(s) == tok.encode(s)
        assert loaded.decode(loaded.encode(s)) == s


def test_sft_assistant_only_loss_masking() -> None:
    tok = TLVTokenizer()
    msgs = [
        {"role": "system", "content": "Du bist eine lokale KI."},
        {"role": "user", "content": "Was ist 2+2?"},
        {"role": "assistant", "thought": "Einfache Addition.", "content": "2+2 ist 4."},
    ]
    input_ids, labels = tokenize_sft_conversation(tok, msgs, max_length=512)
    assert len(input_ids) == len(labels)
    # System- und User-Bereich müssen mit -100 maskiert sein
    assert labels[0] == -100
    assert -100 in labels
    # Assistant-Antwort muss unmarkierte Ziel-Tokens enthalten
    unmasked_ids = [lid for lid in labels if lid != -100]
    unmasked_text = tok.decode(unmasked_ids)
    assert "Einfache Addition." in unmasked_text
    assert "2+2 ist 4." in unmasked_text
    assert "Was ist 2+2?" not in unmasked_text

    prompt = format_chat_prompt(msgs[:2], rag_context="Fakt: 2+2=4", add_generation_prompt=True)
    assert "<|context|>" in prompt
    assert prompt.endswith("<|assistant|>\n")
