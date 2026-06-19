from __future__ import annotations

import unittest

from swarm_rag.json_utils import parse_json_object, parse_worker_json_like


class JsonUtilsTests(unittest.TestCase):
    def test_parse_json_object_extracts_fenced_json(self) -> None:
        parsed = parse_json_object('```json\n{"decision":"maybe"}\n```')
        self.assertEqual(parsed["decision"], "maybe")

    def test_parse_json_object_extracts_chatty_json(self) -> None:
        parsed = parse_json_object('Sure:\n{"decision":"relevant","reason":"x"}\nThanks')
        self.assertEqual(parsed["reason"], "x")

    def test_parse_worker_json_like_recovers_fields(self) -> None:
        parsed = parse_worker_json_like(
            '{"decision":"relevant","reason":"x","evidence_spans":["quote"],'
            '"broken extra"'
        )
        self.assertEqual(parsed["decision"], "relevant")
        self.assertEqual(parsed["reason"], "x")
        self.assertEqual(parsed["evidence_spans"], ["quote"])


if __name__ == "__main__":
    unittest.main()
