"""按文档限定召回：过滤必须在截断前生效。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from contract_qa.config import Settings
from contract_qa.index import build_bm25
from contract_qa.retrieval import Retriever


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_api_key="",
        llm_base_url="",
        llm_model="m",
        embedding_api_key="",
        embedding_base_url="https://example.com/v1",
        embedding_model="m",
        chroma_path=tmp_path / "chroma",
        processed_dir=tmp_path / "processed",
        dense_weight=0.0,
        bm25_weight=1.0,
    )


def _row(clause_id: str, doc_id: str, text: str) -> dict:
    return {
        "clause_id": clause_id,
        "doc_id": doc_id,
        "clause_no": "第一条",
        "chapter_path": ["第一章"],
        "page_start": 1,
        "page_end": 1,
        "text": text,
    }


def _write_corpus(processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        _row("DOC_A-C0001", "DOC_A", "付款方式 付款方式 付款方式 付款方式 验收后付款。"),
    ]
    rows += [
        _row(f"DOC_F{i}-C0001", f"DOC_F{i}", f"甲方负责第{i}批货物的运输与保管。")
        for i in range(1, 8)
    ]
    rows.append(_row("DOC_B-C0001", "DOC_B", "预付款在合同签订后支付。"))
    (processed_dir / "DOC001.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_scoped_bm25_filters_before_candidate_truncation(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_corpus(settings.processed_dir)

    def make_retriever() -> Retriever:
        retriever = Retriever(settings)
        build_bm25(list(retriever.records.values()), settings)
        # 本用例只测 BM25 前置过滤，用替身隔离向量库与 Embedding 依赖
        retriever.dense_search = lambda query, top_k, *, doc_ids=None: []
        return retriever

    unscoped = make_retriever().search("付款方式 预付", top_k=1, candidates=1)
    assert unscoped and unscoped[0].clause_id == "DOC_A-C0001"

    scoped = make_retriever().search(
        "付款方式 预付", top_k=1, candidates=1, doc_ids=["DOC_B"]
    )
    assert [hit.clause_id for hit in scoped] == ["DOC_B-C0001"]


class _FakeCollection:
    def __init__(self) -> None:
        self.kwargs: dict | None = None

    def query(self, **kwargs):
        self.kwargs = kwargs
        return {"ids": [["DOC001-C0001"]], "distances": [[0.1]]}


def test_scoped_dense_query_pushes_where_filter_to_chroma(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    collection = _FakeCollection()
    retriever = Retriever.__new__(Retriever)
    retriever.settings = settings
    retriever.records = {"DOC001-C0001": SimpleNamespace(doc_id="DOC001")}
    retriever._collection = collection

    with patch("contract_qa.retrieval.embed_texts", return_value=[[0.2]]):
        hits = retriever.dense_search("付款", 2, doc_ids={"DOC002", "DOC001"})

    assert [cid for cid, _ in hits] == ["DOC001-C0001"]
    assert collection.kwargs is not None
    assert collection.kwargs["where"] == {"doc_id": {"$in": ["DOC001", "DOC002"]}}

    with patch("contract_qa.retrieval.embed_texts", return_value=[[0.2]]):
        retriever.dense_search("付款", 2)
    assert "where" not in collection.kwargs
