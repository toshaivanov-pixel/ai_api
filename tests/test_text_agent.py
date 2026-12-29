import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest

from text_agent import History, HistoryError, request_claude, request_openai, respond


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "history.json"

    def test_persistence_context_and_clear(self):
        history = History(self.path)
        seen = []
        def request(messages):
            seen.append(messages)
            return "ответ", None
        respond(history, "первый", request)
        restored = History(self.path)
        respond(restored, "второй", request)
        self.assertEqual([m["content"] for m in seen[1]], ["первый", "ответ", "второй"])
        restored.save([])
        self.assertEqual(History(self.path).messages, [])

    def test_failure_preserves_history(self):
        history = History(self.path)
        respond(history, "привет", lambda _: ("ответ", None))
        before = self.path.read_text(encoding="utf-8")
        def fail(_):
            raise ValueError("ошибка API")
        with self.assertRaises(ValueError):
            respond(history, "ошибка", fail)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertEqual(len(history.messages), 2)

    def test_corrupt_history_not_overwritten(self):
        self.path.write_text("не JSON", encoding="utf-8")
        with self.assertRaises(HistoryError):
            History(self.path)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "не JSON")

    def test_openai_request(self):
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return NS(choices=[NS(message=NS(content="ok"))])
        client = NS(chat=NS(completions=NS(create=create)))
        self.assertEqual(request_openai(client, "model", [{"role": "user", "content": "hi"}])[0], "ok")
        self.assertEqual(calls[0]["messages"][0]["role"], "system")

    def test_claude_request_and_optional_thinking_usage(self):
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return NS(content=[NS(type="thinking"), NS(type="text", text="ответ")], usage=NS(input_tokens=10, output_tokens=20), stop_reason="end_turn")
        text, stats = request_claude(NS(messages=NS(create=create)), "claude", [], 1500, 4096)
        self.assertEqual(text, "ответ")
        self.assertIsNone(stats["thinking"])
        self.assertEqual(calls[0]["thinking"], {"type": "enabled", "budget_tokens": 1500})

    def test_invalid_history_structure(self):
        self.path.write_text(json.dumps([{"role": "user", "content": "unfinished"}]), encoding="utf-8")
        with self.assertRaises(HistoryError):
            History(self.path)


if __name__ == "__main__":
    unittest.main()
