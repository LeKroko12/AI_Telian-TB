"""Daten-Pipeline: Extraktion, Reinigung, Memory-Mapped Shards & Bootstrap-Korpus."""

from tlv_ai.data.bootstrap import create_bootstrap_datasets
from tlv_ai.data.cleaning import clean_text, deduplicate_texts, is_high_quality
from tlv_ai.data.corpora import OPEN_CORPUS_CATALOG, fetch_open_corpus
from tlv_ai.data.extractors import (
    ExtractedDocument,
    extract_path,
    iter_text_blocks,
    load_dpo_records,
    load_sft_records,
)
from tlv_ai.data.shards import (
    DPODataset,
    MemmapPretrainDataset,
    SFTDataset,
    build_pretrain_shards,
    collate_sft_batch,
)
from tlv_ai.data.sft_mix import build_sft_mix

__all__ = [
    "DPODataset",
    "ExtractedDocument",
    "MemmapPretrainDataset",
    "OPEN_CORPUS_CATALOG",
    "SFTDataset",
    "build_pretrain_shards",
    "build_sft_mix",
    "clean_text",
    "collate_sft_batch",
    "create_bootstrap_datasets",
    "deduplicate_texts",
    "extract_path",
    "fetch_open_corpus",
    "is_high_quality",
    "iter_text_blocks",
    "load_dpo_records",
    "load_sft_records",
]
