"""索引就绪检查与 BM25-only 回退：不联网。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from contract_qa.config import Settings
from contract_qa.index import build_bm25, build_chroma
from contract_qa.llm import ApiError
from contract_qa.retrieval import Retriever

ROW = {
    "clause_id": "DOC001-C0001",
    "doc_id": "DOC001",
    "clause_no": "第一条",
    "chapter_path": ["第一章 总则"],
    "page_start": 1,
    "page_end": 1,
    "text": "付款方式：合同价款分三次支付。",
}
EXTRA_ROWS = [
    {
        **ROW,
        "clause_id": "DOC002-C0001",
        "doc_id": "DOC002",
        "text": "乙方应当按时交付货物。",
    },
    {
        **ROW,
        "clause_id": "DOC003-C0001",
        "doc_id": "DOC003",
        "text": "甲方负责组织验收。",
    },
]


def _settings(tmp_path: Path, *, dense_weight: float = 1.0, embedding_key: str = "test-key"):
    return Settings(
        llm_api_key="",
        llm_base_url="",
        llm_model="m",
        embedding_api_key=embedding_key,
        embedding_base_url="https://example.com/v1",
        embedding_model="m",
        chroma_path=tmp_path / "chroma",
        processed_dir=tmp_path / "processed",
        dense_weight=dense_weight,
        bm25_weight=1.0,
    )


def _write_record(processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    rows = [ROW, *EXTRA_ROWS]
    (processed_dir / "DOC001.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_ensure_ready_reports_missing_clause_files(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    retriever = Retriever(settings)

    with pytest.raises(FileNotFoundError) as exc:
        retriever.ensure_ready()
    assert "contract-qa parse" in str(exc.value)
    assert not settings.chroma_path.exists()


def test_ensure_ready_reports_missing_bm25(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_record(settings.processed_dir)
    retriever = Retriever(settings)

    with pytest.raises(FileNotFoundError) as exc:
        retriever.ensure_ready()
    assert "BM25" in str(exc.value)
    assert "contract-qa index" in str(exc.value)


def test_ensure_ready_reports_missing_vector_index(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_record(settings.processed_dir)
    retriever = Retriever(settings)
    build_bm25(list(retriever.records.values()), settings)

    with pytest.raises(FileNotFoundError) as exc:
        Retriever(settings).ensure_ready()
    assert "向量索引" in str(exc.value)
    assert "contract-qa index" in str(exc.value)
    assert not settings.chroma_path.exists()


def test_dense_weight_zero_allows_bm25_only_without_chroma(tmp_path: Path) -> None:
    settings = _settings(tmp_path, dense_weight=0.0, embedding_key="")
    _write_record(settings.processed_dir)
    retriever = Retriever(settings)
    build_bm25(list(retriever.records.values()), settings)

    Retriever(settings).ensure_ready()
    hits = Retriever(settings).search("付款方式")
    assert [hit.clause_id for hit in hits] == ["DOC001-C0001"]
    assert not settings.chroma_path.exists()


def test_ensure_ready_requires_embedding_key_when_vector_index_exists(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_record(settings.processed_dir)
    retriever = Retriever(settings)
    build_bm25(list(retriever.records.values()), settings)
    with patch("contract_qa.index.embed_texts", return_value=[[0.1, 0.2]] * 3):
        build_chroma(list(retriever.records.values()), settings)

    no_key = _settings(tmp_path, embedding_key="")
    with pytest.raises(ApiError) as exc:
        Retriever(no_key).ensure_ready()
    assert "EMBEDDING_API_KEY" in str(exc.value)
    assert exc.value.retryable is False


def test_dense_search_converts_missing_collection_to_file_not_found(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.chroma_path.mkdir(parents=True)  # 空目录：没有 clauses 集合
    _write_record(settings.processed_dir)
    retriever = Retriever(settings)

    with pytest.raises(FileNotFoundError) as exc:
        retriever.dense_search("付款", 2)
    assert "向量索引集合" in str(exc.value)
    assert "contract-qa index" in str(exc.value)
