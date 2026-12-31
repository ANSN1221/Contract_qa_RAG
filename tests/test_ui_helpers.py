"""展示层纯函数测试：文案统计、单页引用、拒答与生成失败区分。"""

from __future__ import annotations

import json
from types import SimpleNamespace

from contract_qa.presentation import (
    AnswerStatus,
    answer_status,
    format_page_range,
    summarize_manifest,
)


def test_format_page_range_single_and_multi_page() -> None:
    assert format_page_range(3, 3) == "第 3 页"
    assert format_page_range(3, 5) == "第 3-5 页"


def test_summarize_manifest_dynamic_counts(tmp_path) -> None:
    manifest = {
        "documents": [
            {"doc_id": "DOC1", "clause_count": 14, "clauses_written": 14},
            {"doc_id": "DOC2", "clause_count": 27, "clauses_written": 25},
            {"doc_id": "DOC3", "clause_count": 0, "clauses_written": 0},
            "bad-entry",
        ]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert summarize_manifest(tmp_path) == "当前已索引 2 份合同文件，共 39 条条款。"


def test_summarize_manifest_missing_or_broken_returns_empty(tmp_path) -> None:
    assert summarize_manifest(tmp_path) == ""
    (tmp_path / "manifest.json").write_text("{not json", encoding="utf-8")
    assert summarize_manifest(tmp_path) == ""
    (tmp_path / "manifest.json").write_text("[]", encoding="utf-8")
    assert summarize_manifest(tmp_path) == ""


def _result(**overrides):
    base = {"answerable": False, "route": "contract_qa", "error": ""}
    base.update(overrides)
    return SimpleNamespace(**base)


def test_answer_status_maps_states() -> None:
    assert answer_status(_result(answerable=True)) == AnswerStatus(
        "success", "可回答 · 已给出引用"
    )
    assert answer_status(_result(route="out_of_scope")).level == "info"
    assert answer_status(_result(error="生成调用失败：HTTP 500")) == AnswerStatus(
        "error", "生成失败：模型调用或输出解析出错，不是正确的拒答。"
    )
    assert answer_status(_result()) == AnswerStatus(
        "warning", "未在所给条款中找到依据（正确拒答）"
    )
