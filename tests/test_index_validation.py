"""条款 JSONL 与 manifest.json 的容错校验测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contract_qa.config import Settings
from contract_qa.index import load_records, read_clause_rows


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_api_key="",
        llm_base_url="",
        llm_model="m",
        embedding_api_key="",
        embedding_base_url="",
        embedding_model="m",
        chroma_path=tmp_path / "chroma",
        processed_dir=tmp_path / "processed",
    )


def _row(**overrides):
    row = {
        "clause_id": "DOC001-C0001",
        "doc_id": "DOC001",
        "clause_no": "第一条",
        "chapter_path": ["第一章"],
        "page_start": 1,
        "page_end": 1,
        "text": "合同总价：人民币壹万元。",
    }
    row.update(overrides)
    return row


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("field", "bad_value", "expected"),
    [
        ("clause_id", ["DOC001"], "clause_id"),
        ("clause_id", "   ", "clause_id"),
        ("doc_id", 123, "doc_id"),
        ("text", None, "text"),
        ("chapter_path", "第一章", "chapter_path"),
        ("chapter_path", [1], "chapter_path"),
        ("page_start", True, "page_start"),
        ("page_end", "1", "page_end"),
        ("page_start", -1, "不能为负数"),
    ],
)
def test_read_clause_rows_reports_type_errors_with_line_number(
    tmp_path: Path, field: str, bad_value, expected: str
):
    path = tmp_path / "DOC001.jsonl"
    _write_jsonl(path, [_row(**{field: bad_value})])
    with pytest.raises(ValueError) as exc:
        read_clause_rows(path)
    assert path.name in str(exc.value)
    assert "第 1 行" in str(exc.value)
    assert expected in str(exc.value)


def test_page_range_reversed_is_rejected(tmp_path: Path):
    path = tmp_path / "DOC001.jsonl"
    _write_jsonl(path, [_row(page_start=5, page_end=3)])
    with pytest.raises(ValueError, match="page_start"):
        read_clause_rows(path)


def test_manifest_non_object_warns_and_falls_back_to_empty_titles(tmp_path: Path):
    settings = _settings(tmp_path)
    settings.processed_dir.mkdir(parents=True)
    _write_jsonl(settings.processed_dir / "DOC001.jsonl", [_row()])
    (settings.processed_dir / "manifest.json").write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.warns(UserWarning, match="manifest.json 解析失败"):
        records = load_records(settings)
    assert len(records) == 1
    assert records[0].doc_title == ""
    assert records[0].short_name == ""


def test_manifest_documents_not_list_warns(tmp_path: Path):
    settings = _settings(tmp_path)
    settings.processed_dir.mkdir(parents=True)
    _write_jsonl(settings.processed_dir / "DOC001.jsonl", [_row()])
    (settings.processed_dir / "manifest.json").write_text(
        json.dumps({"documents": {"doc_id": "DOC001", "title": "合同"}}), encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="documents 必须是数组"):
        records = load_records(settings)
    assert records[0].doc_title == ""


def test_manifest_skips_bad_documents_and_keeps_valid_titles(tmp_path: Path):
    settings = _settings(tmp_path)
    settings.processed_dir.mkdir(parents=True)
    _write_jsonl(settings.processed_dir / "DOC001.jsonl", [_row()])
    (settings.processed_dir / "manifest.json").write_text(
        json.dumps(
            {
                "documents": [
                    None,
                    {"doc_id": 123, "title": "坏文档"},
                    {"doc_id": "DOC001", "title": "采购合同", "short_name": "采购合同"},
                    {"doc_id": "DOC001", "title": 999},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    records = load_records(settings)
    assert records[0].doc_title == ""
    # 同一 DOC001 后一条非法 title 覆盖为空，但不应影响加载
    assert records[0].short_name == ""


def test_manifest_valid_title_loaded(tmp_path: Path):
    settings = _settings(tmp_path)
    settings.processed_dir.mkdir(parents=True)
    _write_jsonl(settings.processed_dir / "DOC001.jsonl", [_row()])
    (settings.processed_dir / "manifest.json").write_text(
        json.dumps(
            {"documents": [{"doc_id": "DOC001", "title": "采购合同", "short_name": "采购合同"}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    records = load_records(settings)
    assert records[0].doc_title == "采购合同"
    assert records[0].short_name == "采购合同"


def test_manifest_filters_skipped_scanned_and_stale_documents(tmp_path: Path):
    settings = _settings(tmp_path)
    settings.processed_dir.mkdir(parents=True)
    for doc_id in ("DOC001", "DOC002", "DOC003", "DOC999"):
        _write_jsonl(
            settings.processed_dir / f"{doc_id}.jsonl",
            [_row(clause_id=f"{doc_id}-C0001", doc_id=doc_id)],
        )
    (settings.processed_dir / "manifest.json").write_text(
        json.dumps(
            {
                "documents": [
                    {"doc_id": "DOC001", "title": "有效合同"},
                    {"doc_id": "DOC002", "title": "扫描件", "scanned": True},
                ],
                "skipped": [{"doc_id": "DOC003", "reason": "文件缺失"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    records = load_records(settings)

    assert [record.clause_id for record in records] == ["DOC001-C0001"]
    assert records[0].doc_title == "有效合同"


def test_manifest_with_only_skipped_docs_loads_no_stale_jsonl(tmp_path: Path):
    settings = _settings(tmp_path)
    settings.processed_dir.mkdir(parents=True)
    _write_jsonl(settings.processed_dir / "DOC001.jsonl", [_row()])
    (settings.processed_dir / "manifest.json").write_text(
        json.dumps(
            {
                "documents": [],
                "skipped": [{"doc_id": "DOC001", "reason": "文件缺失"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    assert load_records(settings) == []
