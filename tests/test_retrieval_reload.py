"""索引重建后长驻进程旧 Chroma 句柄自动重载测试：不联网。"""

from __future__ import annotations

import unittest
from unittest import mock

from chromadb.errors import NotFoundError

from contract_qa.retrieval import Retriever


class _StaleCollection:
    def query(self, **kwargs):
        raise NotFoundError("Collection [old-uuid] does not exist")


class _FreshCollection:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return {"ids": [["DOC001-C0001"]], "distances": [[0.25]]}


def _retriever() -> Retriever:
    retriever = Retriever.__new__(Retriever)
    retriever.settings = mock.Mock()
    retriever._collection = None
    return retriever


class StaleCollectionReloadTest(unittest.TestCase):
    def test_dense_search_reloads_collection_once_after_not_found(self):
        retriever = _retriever()
        fresh = _FreshCollection()
        collections = [_StaleCollection(), fresh]
        loads = 0

        def load_collection():
            nonlocal loads
            loads += 1
            retriever._collection = collections.pop(0)
            return retriever._collection

        retriever._load_collection = load_collection  # type: ignore[method-assign]
        with mock.patch("contract_qa.retrieval.embed_texts", return_value=[[0.1, 0.2]]):
            hits = retriever.dense_search("合同总价", 3)

        self.assertEqual(loads, 2)
        self.assertEqual(hits, [("DOC001-C0001", 0.75)])
        self.assertEqual(fresh.calls[0]["n_results"], 3)

    def test_unrelated_query_error_is_not_swallowed(self):
        retriever = _retriever()

        class Broken:
            def query(self, **kwargs):
                raise RuntimeError("boom")

        retriever._load_collection = lambda: Broken()  # type: ignore[method-assign]
        with (
            mock.patch("contract_qa.retrieval.embed_texts", return_value=[[0.1]]),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            retriever.dense_search("合同总价", 3)


if __name__ == "__main__":
    unittest.main()
