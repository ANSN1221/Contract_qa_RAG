"""CLI 引用页码展示与问答输出测试：不联网。"""

from __future__ import annotations

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

from contract_qa.cli import format_page_range, run_ask


class PageRangeTest(unittest.TestCase):
    def test_single_page_is_not_rendered_as_a_range(self):
        self.assertEqual(format_page_range(1, 1), "第1页")
        self.assertEqual(format_page_range(12, 12), "第12页")

    def test_multi_page_range_keeps_both_bounds(self):
        self.assertEqual(format_page_range(1, 3), "第1-3页")


class RunAskOutputTest(unittest.TestCase):
    def _result(self, page_start: int, page_end: int):
        return SimpleNamespace(
            question="合同总价是多少？",
            route="contract_qa",
            route_reason="合同问题",
            queries=["合同总价"],
            answer="合同总价为 10 万元。",
            answerable=True,
            citations=[
                {
                    "label": "采购合同 · 第一条",
                    "text": "合同总价为人民币壹拾万元。",
                    "page_start": page_start,
                    "page_end": page_end,
                }
            ],
            citation_violations=[],
            needs_review=False,
            review_reasons=[],
            node_errors=[],
            error="",
            attempts=1,
            hits=[],
            timings={"route": 0.1},
            prompt_tokens=10,
            completion_tokens=5,
        )

    def test_run_ask_prints_compact_page_for_single_page_citation(self):
        runner = mock.Mock()
        runner.ask.return_value = self._result(1, 1)
        out = io.StringIO()
        with (
            mock.patch("contract_qa.graph.get_graph", return_value=runner),
            contextlib.redirect_stdout(out),
        ):
            code = run_ask("合同总价是多少？", top_k=8, show_hits=False)
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("第1页", text)
        self.assertNotIn("第1-1页", text)

    def test_run_ask_keeps_multi_page_range(self):
        runner = mock.Mock()
        runner.ask.return_value = self._result(2, 4)
        out = io.StringIO()
        with (
            mock.patch("contract_qa.graph.get_graph", return_value=runner),
            contextlib.redirect_stdout(out),
        ):
            run_ask("合同总价是多少？", top_k=8, show_hits=False)
        self.assertIn("第2-4页", out.getvalue())


if __name__ == "__main__":
    unittest.main()
