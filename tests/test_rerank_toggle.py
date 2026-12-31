"""重排开关在全链路的透传与错误提示测试：不联网。"""

from __future__ import annotations

import json
import unittest
from unittest import mock

from contract_qa.agent import ContractAgent
from contract_qa.graph import QAGraph
from contract_qa.index import ClauseRecord
from contract_qa.llm import ApiError, ToolCall, ToolChatResult
from contract_qa.retrieval import Hit, Retriever


class _FakeSettings:
    rerank_enabled = True
    rerank_candidates = 16

    def __init__(self) -> None:
        self.rerank_api_key = "key"
        self.rerank_base_url = "https://example.com/v1"
        self.rerank_model = "reranker"

    @property
    def has_rerank(self) -> bool:
        return True


class _FakeRetriever:
    def __init__(self) -> None:
        self.records: dict = {}
        self.rerank_error = ""
        self.calls: list[dict] = []

    def search(self, query: str, top_k: int = 8, *, use_rerank: bool | None = None):
        self.calls.append({"query": query, "top_k": top_k, "use_rerank": use_rerank})
        return []


class StickyRerankErrorTest(unittest.TestCase):
    def _retriever(self) -> Retriever:
        retriever = Retriever.__new__(Retriever)
        retriever.settings = _FakeSettings()
        retriever.bm25_weight = 1.0
        retriever.dense_weight = 0.0
        retriever.rerank_error = ""
        retriever.index_warning = ""
        retriever.records = {"a": type("R", (), {"text": "甲"})()}
        retriever.bm25_search = lambda query, top_k: [("a", 1.0)]
        retriever.dense_search = lambda query, top_k: []
        return retriever

    def test_error_is_cleared_when_rerank_is_disabled_next_time(self):
        retriever = self._retriever()
        with mock.patch("contract_qa.retrieval.rerank", side_effect=ApiError("401 鉴权失败")):
            retriever.search("问题", top_k=1, use_rerank=True)
        self.assertIn("401", retriever.rerank_error)

        retriever.search("问题", top_k=1, use_rerank=False)
        self.assertEqual(retriever.rerank_error, "")


class GraphRerankToggleTest(unittest.TestCase):
    def test_retrieve_passes_explicit_flag_and_surfaces_rerank_error(self):
        retriever = _FakeRetriever()
        graph = QAGraph(settings=mock.Mock(), retriever=retriever)
        state = graph._retrieve(
            {"question": "q", "queries": ["q"], "top_k": 4, "use_rerank": False}
        )
        self.assertIs(retriever.calls[0]["use_rerank"], False)
        self.assertEqual(state["node_errors"], [])

        retriever.rerank_error = "缺少 RERANK_API_KEY"
        state = graph._retrieve({"question": "q", "queries": ["q"], "top_k": 4})
        self.assertIn("rerank: 缺少 RERANK_API_KEY", state["node_errors"])

    def test_ask_exposes_use_rerank_keyword(self):
        retriever = _FakeRetriever()
        graph = QAGraph(settings=mock.Mock(), retriever=retriever)
        graph.app = mock.Mock()
        graph.app.invoke.return_value = {"answer": "a", "answerable": False, "citation_ids": []}
        graph.ask("问题", use_rerank=True)
        invoked = graph.app.invoke.call_args.args[0]
        self.assertIs(invoked["use_rerank"], True)


class AgentRerankToggleTest(unittest.TestCase):
    def test_tool_search_forwards_use_rerank(self):
        record = ClauseRecord(
            clause_id="DOC001-C0001",
            doc_id="DOC001",
            doc_title="测试合同",
            clause_no="第一条",
            chapter_path=["第一章"],
            page_start=1,
            page_end=1,
            text="付款方式：分三次支付",
        )
        retriever = _FakeRetriever()
        retriever.records = {record.clause_id: record}
        retriever.search = mock.Mock(return_value=[Hit(record.clause_id, 0.5, 1, 1, record)])

        def turn(name: str, args: dict, call_id: str) -> ToolChatResult:
            return ToolChatResult(
                content="",
                tool_calls=[ToolCall(id=call_id, name=name, arguments=json.dumps(args))],
                prompt_tokens=1,
                completion_tokens=1,
            )

        turns = [
            turn("search_clauses", {"query": "付款"}, "c1"),
            turn(
                "answer",
                {"answer": "分三次", "answerable": False, "citations": []},
                "c2",
            ),
        ]
        settings = mock.Mock()
        settings.has_llm = True
        settings.verify_llm = False
        with mock.patch("contract_qa.agent.chat_with_tools", side_effect=turns):
            agent = ContractAgent(settings=settings, retriever=retriever, max_rounds=2)
            agent.ask("怎么付款？", use_rerank=True)
        retriever.search.assert_called_once()
        self.assertIs(retriever.search.call_args.kwargs["use_rerank"], True)


if __name__ == "__main__":
    unittest.main()
