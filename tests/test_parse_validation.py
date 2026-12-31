"""登记表安全校验与 manifest 原子写出测试。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from contract_qa.parse import load_register, run_parse

HEADER = ["doc_id", "file_name", "document_type", "title", "status"]


def _write_register(root: Path, rows: list[list[str]]) -> Path:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "raw").mkdir(parents=True, exist_ok=True)
    path = data / "document-register.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def test_valid_register_is_loaded(tmp_path: Path):
    path = _write_register(tmp_path, [["DOC001", "contract.pdf", "合同", "采购合同", "ready"]])
    rows = load_register(path)
    assert len(rows) == 1
    assert rows[0]["doc_id"] == "DOC001"


@pytest.mark.parametrize(
    "doc_id",
    ["../escape", "DOC/001", "DOC001.jsonl", "", "DOC 001"],
)
def test_invalid_doc_id_rejected(tmp_path: Path, doc_id: str):
    path = _write_register(tmp_path, [[doc_id or " ", "contract.pdf", "合同", "标题", "ready"]])
    with pytest.raises(ValueError) as exc:
        load_register(path)
    assert "第 2 行" in str(exc.value)
    assert "doc_id" in str(exc.value)


def test_whitespace_only_file_name_rejected(tmp_path: Path):
    path = _write_register(tmp_path, [["DOC001", "   ", "合同", "标题", "ready"]])
    with pytest.raises(ValueError) as exc:
        load_register(path)
    assert "第 2 行" in str(exc.value)
    assert "file_name" in str(exc.value)


def test_register_values_are_trimmed_before_use(tmp_path: Path):
    path = _write_register(
        tmp_path, [[" DOC001 ", " contract.pdf ", "合同", "标题", "ready"]]
    )
    rows = load_register(path)
    assert rows == [
        {
            "doc_id": "DOC001",
            "file_name": "contract.pdf",
            "document_type": "合同",
            "title": "标题",
            "status": "ready",
        }
    ]


@pytest.mark.parametrize(
    "file_name", ["../outside.pdf", "/etc/passwd", "sub/contract.pdf", "..", "."]
)
def test_path_in_file_name_rejected(tmp_path: Path, file_name: str):
    path = _write_register(tmp_path, [["DOC001", file_name, "合同", "标题", "ready"]])
    with pytest.raises(ValueError) as exc:
        load_register(path)
    assert "第 2 行" in str(exc.value)
    assert "file_name" in str(exc.value)


def test_duplicate_doc_id_rejected_with_first_line(tmp_path: Path):
    path = _write_register(
        tmp_path,
        [
            ["DOC001", "a.pdf", "合同", "甲", "ready"],
            ["DOC001", "b.pdf", "合同", "乙", "ready"],
        ],
    )
    with pytest.raises(ValueError) as exc:
        load_register(path)
    assert "第 3 行" in str(exc.value)
    assert "第 2 行" in str(exc.value)
    assert "重复" in str(exc.value)


def test_run_parse_rejects_traversal_before_writing(tmp_path: Path):
    _write_register(tmp_path, [["../escape", "a.pdf", "合同", "甲", "ready"]])
    with pytest.raises(ValueError, match="doc_id"):
        run_parse(tmp_path)
    assert not (tmp_path / "escape.jsonl").exists()


def test_run_parse_writes_manifest_atomically_and_reports_missing_pdf(tmp_path: Path):
    _write_register(tmp_path, [["DOC001", "missing.pdf", "合同", "甲", "ready"]])
    payload = run_parse(tmp_path)
    manifest_path = Path(payload["manifest_path"])
    assert manifest_path.exists()
    assert not manifest_path.with_suffix(".json.tmp").exists()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["skipped"] == [{"doc_id": "DOC001", "reason": "文件缺失"}]
    assert data["documents"] == []
