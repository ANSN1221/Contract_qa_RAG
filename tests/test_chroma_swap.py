"""Chroma 集合替换的原子性与失败回滚（使用真实本地 PersistentClient）。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import chromadb
import pytest

from contract_qa.config import Settings
from contract_qa.index import COLLECTION_NAME, ClauseRecord, build_chroma


def _fake_embed(texts, settings):
    return [[0.1, 0.2] for _ in texts]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_api_key="",
        llm_base_url="",
        llm_model="m",
        embedding_api_key="k",
        embedding_base_url="https://example.com/v1",
        embedding_model="m",
        chroma_path=tmp_path / "chroma",
        processed_dir=tmp_path / "processed",
    )


def _record(clause_id: str, text: str) -> ClauseRecord:
    return ClauseRecord(
        clause_id=clause_id,
        doc_id="DOC1",
        doc_title="测试合同",
        clause_no="第一条",
        chapter_path=["第一章"],
        page_start=1,
        page_end=1,
        text=text,
    )


def _ids(path: Path) -> list[str]:
    collection = chromadb.PersistentClient(path=str(path)).get_collection(COLLECTION_NAME)
    return sorted(collection.get()["ids"])


def test_rebuild_replaces_old_collection_without_leftovers(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    old = [_record("OLD-1", "旧条款")]
    new = [_record("NEW-1", "新条款一"), _record("NEW-2", "新条款二")]

    with patch("contract_qa.index.embed_texts", side_effect=_fake_embed):
        assert build_chroma(old, settings) == 1
        assert build_chroma(new, settings) == 2

    assert _ids(settings.chroma_path) == ["NEW-1", "NEW-2"]
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    names = {c.name for c in client.list_collections()}
    assert names == {COLLECTION_NAME}


def test_rename_failure_rolls_back_to_old_collection(tmp_path: Path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    old = [_record("OLD-1", "旧条款")]
    new = [_record("NEW-1", "新条款")]
    with patch("contract_qa.index.embed_texts", side_effect=_fake_embed):
        build_chroma(old, settings)

        original_modify = chromadb.api.models.Collection.Collection.modify

        def flaky_modify(self, name=None, metadata=None, configuration=None):
            if name == COLLECTION_NAME and self.name == f"{COLLECTION_NAME}__staging":
                raise RuntimeError("simulated rename failure")
            return original_modify(self, name=name, metadata=metadata, configuration=configuration)

        monkeypatch.setattr(chromadb.api.models.Collection.Collection, "modify", flaky_modify)
        with pytest.raises(RuntimeError, match="已回滚到旧索引"):
            build_chroma(new, settings)

    assert _ids(settings.chroma_path) == ["OLD-1"]
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    names = {c.name for c in client.list_collections()}
    assert COLLECTION_NAME in names
    assert f"{COLLECTION_NAME}__backup" not in names
    assert f"{COLLECTION_NAME}__staging" in names  # 新索引保留供排查/恢复


def test_staging_write_failure_keeps_old_collection(tmp_path: Path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    old = [_record("OLD-1", "旧条款")]
    new = [_record("NEW-1", "新条款")]
    with patch("contract_qa.index.embed_texts", side_effect=_fake_embed):
        build_chroma(old, settings)

        original_add = chromadb.api.models.Collection.Collection.add

        def failing_add(self, *args, **kwargs):
            if self.name == f"{COLLECTION_NAME}__staging":
                raise RuntimeError("disk full")
            return original_add(self, *args, **kwargs)

        monkeypatch.setattr(chromadb.api.models.Collection.Collection, "add", failing_add)
        with pytest.raises(RuntimeError, match="临时集合构建失败"):
            build_chroma(new, settings)

    assert _ids(settings.chroma_path) == ["OLD-1"]
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    names = {c.name for c in client.list_collections()}
    assert names == {COLLECTION_NAME}
