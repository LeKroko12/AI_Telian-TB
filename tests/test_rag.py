"""Tests für das 100 % lokale Hybrid-RAG (Chunking, BM25 + Vektoren + RRF)."""

from pathlib import Path

from tlv_ai.rag import RAGStore
from tlv_ai.storage.db import Database


def test_rag_hybrid_retrieval_german_and_code(tmp_path: Path) -> None:
    db = Database(tmp_path / "rag_test.db")
    rag = RAGStore(db)

    src_dir = tmp_path / "docs"
    src_dir.mkdir()
    (src_dir / "architektur.md").write_text(
        "# Lokale KI-Architektur\n\n"
        "Die Datenverarbeitungsanlage nutzt Grouped-Query Attention (GQA) und RoPE "
        "für effiziente lokale Inferenz auf einer NVIDIA RTX 4070.\n",
        encoding="utf-8",
    )
    (src_dir / "quant.py").write_text(
        "def quantize_per_channel(weight):\n"
        "    '''Symmetrische INT8 Quantisierung pro Ausgabekanal.'''\n"
        "    return weight\n",
        encoding="utf-8",
    )

    stats = rag.index_path("projekt", src_dir)
    assert stats["files_indexed"] == 2
    assert stats["chunks_added"] >= 2

    # Erneutes Indexieren überspringt unveränderte Dateien
    stats2 = rag.index_path("projekt", src_dir)
    assert stats2["files_indexed"] == 0
    assert stats2["files_skipped_unchanged"] == 2

    # Deutsche Komposita- & Fachbegriff-Suche
    hits_de = rag.search("Grouped-Query Attention RTX 4070", collection_name="projekt", top_k=3)
    assert len(hits_de) >= 1
    assert hits_de[0].title == "architektur.md"

    # Code-Symbol-Suche
    hits_code = rag.search("quantize_per_channel INT8", collection_name="projekt", top_k=3)
    assert len(hits_code) >= 1
    assert hits_code[0].title == "quant.py"

    ctx = rag.format_context(hits_de)
    assert "architektur.md" in ctx

    # Smalltalk / Stoppwörter dürfen auf einem Code-/Projekt-Index keine Zufallstreffer auslösen
    assert rag.search("Hallo", collection_name="projekt", filter_stopwords=True, min_vector_sim=0.18) == []
    assert rag.search("How are you", collection_name="projekt", filter_stopwords=True, min_vector_sim=0.18) == []
    assert rag.search("Who is Trump", collection_name="projekt", filter_stopwords=True, min_vector_sim=0.18) == []
    strong_hits = rag.search("Grouped-Query Attention RTX 4070", collection_name="projekt", filter_stopwords=True, min_vector_sim=0.18)
    assert len(strong_hits) >= 1
    assert strong_hits[0].vector_sim >= 0.18
