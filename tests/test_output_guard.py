"""模型畸形输出与 Agent 并发/参数容错的回归测试：不联网。"""

from __future__ import annotations

import json
import threading
import time
import unittest
from unittest import mock

from contract_qa.agent import ContractAgent, _safe_int
from contract_qa.graph import QAGraph, _as_bool, _as_str_list
from contract_qa.index import ClauseRecord
from contract_qa.llm import ApiError, ChatResult, ToolCall, ToolChatResult
from contract_qa.retrieval import Hit


def _record() -> ClauseRecord:
    return ClauseRecord(
        clause_id="DOC001-C0001",
        doc_id="DOC001",
        doc_title="测试合同",
        clause_no="第一条",
        chapter_path=["第一章 总则"],
        page_start=1,
        page_end=1,
        text="付款方式：分三次支付",
    )


class _Retriever:
    def __init__(self) -> None:
        record = _record()
        self.records = {record.clause_id: record}
        self.searches: list[tuple[str, int]] = []

    def search(self, query: str, top_k: int = 8, *, use_rerank: bool | None = None):
        self.searches.append((query, top_k))
        record = next(iter(self.records.values()))
        return [Hit(record.clause_id, 0.5, 1, 1, record)]


class CoercionTest(unittest.TestCase):
    def test_as_bool_only_accepts_explicit_truthy_strings(self):
        self.assertTrue(_as_bool("true"))
        self.assertTrue(_as_bool("TRUE"))
        self.assertTrue(_as_bool("1"))
        self.assertFalse(_as_bool("false"))
        self.assertFalse(_as_bool("false", True))
        self.assertFalse(_as_bool("maybe", False))
        self.assertTrue(_as_bool("maybe", True))
        self.assertFalse(_as_bool(None, False))
        # 中文布尔与 NaN/Infinity：中文模型会回「是/否」，JSON 畸形值不能变成 True
        self.assertTrue(_as_bool("是"))
        self.assertFalse(_as_bool("否", True))
        self.assertFalse(_as_bool(float("nan"), False))
        self.assertTrue(_as_bool(float("nan"), True))
        self.assertFalse(_as_bool(float("inf"), False))

    def test_as_str_list_never_iterates_characters_or_dicts(self):
        self.assertEqual(_as_str_list("DOC001-C0001"), ["DOC001-C0001"])
        self.assertEqual(_as_str_list(["A", "  ", None, 3, True, {"x": 1}]), ["A", "3"])
        self.assertEqual(_as_str_list({"a": 1}), [])
        self.assertEqual(_as_str_list(None), [])


class GraphOutputCoercionTest(unittest.TestCase):
    def _graph(self) -> QAGraph:
        return QAGraph(settings=mock.Mock(), retriever=_Retriever())

    def test_generate_coerces_string_answerable_and_citations(self):
        reply = ChatResult(
            content=json.dumps(
                {
                    "answer": "分三次支付",
                    "answerable": "true",
                    "citations": "DOC001-C0001",
                },
                ensure_ascii=False,
            ),
            prompt_tokens=1,
            completion_tokens=1,
        )
        with mock.patch("contract_qa.graph.chat", return_value=reply):
            out = self._graph()._generate(
                {"question": "怎么付款？", "hits": [{"clause_id": "DOC001-C0001", "score": 1.0}]}
            )
        self.assertIs(out["answerable"], True)
        self.assertEqual(out["citation_ids"], ["DOC001-C0001"])

    def test_generate_ignores_structured_citations_instead_of_crashing(self):
        reply = ChatResult(
            content=json.dumps(
                {"answer": "分三次支付", "answerable": "false", "citations": {"a": 1}}
            ),
            prompt_tokens=1,
            completion_tokens=1,
        )
        with mock.patch("contract_qa.graph.chat", return_value=reply):
            out = self._graph()._generate(
                {"question": "怎么付款？", "hits": [{"clause_id": "DOC001-C0001", "score": 1.0}]}
            )
        self.assertIs(out["answerable"], False)
        self.assertEqual(out["citation_ids"], [])

    def test_verify_coerces_string_supported_false(self):
        reply = ChatResult(
            content=json.dumps(
                {
                    "supported": "false",
                    "problems": ["答案包含引用条款未写的推断"],
                    "fix_hint": "删除推断",
                },
                ensure_ascii=False,
            ),
            prompt_tokens=1,
            completion_tokens=1,
        )
        with mock.patch("contract_qa.graph.chat", return_value=reply):
            out = self._graph()._verify(
                {
                    "question": "怎么付款？",
                    "answer": "分三次支付",
                    "answerable": True,
                    "citation_ids": ["DOC001-C0001"],
                    "hits": [{"clause_id": "DOC001-C0001", "score": 1.0}],
                }
            )
        self.assertEqual(out["verify_problems"], ["答案包含引用条款未写的推断"])
        self.assertEqual(out["verify_feedback"], "删除推断")

    def test_rewrite_string_queries_becomes_single_query(self):
        reply = ChatResult(
            content='{"queries": "付款方式"}', prompt_tokens=1, completion_tokens=1
        )
        with mock.patch("contract_qa.graph.chat", return_value=reply):
            out = self._graph()._rewrite({"question": "怎么付款？"})
        self.assertEqual(out["queries"], ["付款方式"])


class GraphConcurrencyTest(unittest.TestCase):
    def test_concurrent_ask_is_serialized_on_shared_graph(self):
        active = 0
        peak = 0
        guard = threading.Lock()

        class SlowApp:
            def invoke(self, state):
                nonlocal active, peak
                with guard:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.03)
                with guard:
                    active -= 1
                return {"answer": "ok", "answerable": False}

        graph = QAGraph(settings=mock.Mock(), retriever=_Retriever())
        graph.app = SlowApp()
        results: list[object] = []
        threads = [
            threading.Thread(target=lambda: results.append(graph.ask("怎么付款？")))
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(results), 2)
        self.assertEqual(peak, 1)


class AgentRobustnessTest(unittest.TestCase):
    def _settings(self, verify_llm: bool = True) -> mock.Mock:
        settings = mock.Mock()
        settings.has_llm = True
        settings.verify_llm = verify_llm
        return settings

    def test_safe_int_handles_invalid_and_out_of_range_values(self):
        self.assertEqual(_safe_int(None, 8, 1, 20), 8)
        self.assertEqual(_safe_int("not-a-number", 8, 1, 20), 8)
        self.assertEqual(_safe_int("5", 8, 1, 20), 5)
        self.assertEqual(_safe_int("100", 8, 1, 20), 20)
        self.assertEqual(_safe_int(0, 1, 0, 3), 0)
        self.assertEqual(_safe_int(-5, 1, 0, 3), 0)
        self.assertEqual(_safe_int(True, 8, 1, 20), 8)

    def test_malformed_tool_args_and_answer_fields_do_not_crash(self):
        seq = [
            ToolChatResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="search_clauses",
                        arguments=json.dumps({"query": "付款", "top_k": "bad"}),
                    )
                ],
                prompt_tokens=1,
                completion_tokens=1,
            ),
            ToolChatResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="read_neighbors",
                        arguments=json.dumps(
                            {"clause_id": "DOC001-C0001", "before": "oops", "after": 99}
                        ),
                    )
                ],
                prompt_tokens=1,
                completion_tokens=1,
            ),
            ToolChatResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="answer",
                        arguments=json.dumps(
                            {
                                "answer": "分三次支付",
                                "answerable": "true",
                                "citations": "DOC001-C0001",
                            },
                            ensure_ascii=False,
                        ),
                    )
                ],
                prompt_tokens=1,
                completion_tokens=1,
            ),
        ]
        retriever = _Retriever()
        verify_reply = ChatResult(
            content='{"supported": true, "problems": []}', prompt_tokens=1, completion_tokens=1
        )
        with (
            mock.patch("contract_qa.agent.chat_with_tools", side_effect=seq),
            mock.patch("contract_qa.agent.chat", return_value=verify_reply),
        ):
            result = ContractAgent(settings=self._settings(), retriever=retriever).ask("怎么付款？")
        self.assertEqual(retriever.searches, [("付款", 8)])
        self.assertTrue(result.answerable)
        self.assertEqual([c["clause_id"] for c in result.citations], ["DOC001-C0001"])
        self.assertFalse(result.needs_review)

    def test_verify_api_error_is_recorded_in_node_errors_not_timings(self):
        answer = ToolChatResult(
            content="",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="answer",
                    arguments=json.dumps(
                        {
                            "answer": "分三次支付",
                            "answerable": True,
                            "citations": ["DOC001-C0001"],
                        },
                        ensure_ascii=False,
                    ),
                )
            ],
            prompt_tokens=1,
            completion_tokens=1,
        )
        retriever = _Retriever()
        turns = [
            ToolChatResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="s1",
                        name="search_clauses",
                        arguments=json.dumps({"query": "付款"}),
                    )
                ],
                prompt_tokens=1,
                completion_tokens=1,
            ),
            answer,
        ]
        with (
            mock.patch("contract_qa.agent.chat_with_tools", side_effect=turns),
            mock.patch("contract_qa.agent.chat", side_effect=ApiError("timeout")),
        ):
            # 引用未读到时规则层会拦下并跳过模型校验；先检索一轮再交卷
            result = ContractAgent(settings=self._settings(), retriever=retriever).ask(
                "怎么付款？"
            )
        self.assertTrue(result.answerable)
        self.assertTrue(any(error.startswith("verify:") for error in result.node_errors))
        self.assertNotIn("verify: timeout", result.timings)

    def test_concurrent_ask_is_serialized_on_shared_agent(self):
        active = 0
        peak = 0
        guard = threading.Lock()

        def fake_chat_with_tools(messages, tools, settings):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.03)
            with guard:
                active -= 1
            return ToolChatResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="answer",
                        arguments=json.dumps(
                            {"answer": "ok", "answerable": False, "citations": []}
                        ),
                    )
                ],
                prompt_tokens=1,
                completion_tokens=1,
            )

        agent = ContractAgent(
            settings=self._settings(verify_llm=False), retriever=_Retriever(), max_rounds=1
        )
        results: list[object] = []
        with mock.patch("contract_qa.agent.chat_with_tools", side_effect=fake_chat_with_tools):
            threads = [
                threading.Thread(target=lambda: results.append(agent.ask("怎么付款？")))
                for _ in range(2)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(len(results), 2)
        self.assertEqual(peak, 1)


if __name__ == "__main__":
    unittest.main()
