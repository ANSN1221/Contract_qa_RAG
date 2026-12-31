"""路由节点对畸形输出类型的容错测试：不联网。"""

from __future__ import annotations

import json
import unittest
from unittest import mock

from contract_qa.graph import QAGraph
from contract_qa.llm import ChatResult


class RouteOutputGuardTest(unittest.TestCase):
    def _graph(self) -> QAGraph:
        return QAGraph(settings=mock.Mock(), retriever=mock.Mock())

    def _route(self, content: str) -> dict:
        reply = ChatResult(content=content, prompt_tokens=2, completion_tokens=3)
        with mock.patch("contract_qa.graph.chat", return_value=reply):
            return self._graph()._route({"question": "合同总价是多少？"})

    def test_non_string_route_falls_back_without_crashing(self):
        for value in (["out_of_scope"], {"name": "out_of_scope"}, 1, None):
            with self.subTest(value=value):
                out = self._route(json.dumps({"route": value, "reason": "test"}))
                self.assertEqual(out["route"], "contract_qa")
                self.assertEqual(out["prompt_tokens"], 2)
                self.assertEqual(out["completion_tokens"], 3)

    def test_valid_out_of_scope_route_still_works(self):
        out = self._route(json.dumps({"route": "out_of_scope", "reason": "打招呼"}))
        self.assertEqual(out["route"], "out_of_scope")
        self.assertEqual(out["route_reason"], "打招呼")


if __name__ == "__main__":
    unittest.main()
