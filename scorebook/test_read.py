"""What is sent to the model, checked without any API call. Run: python -m unittest scorebook.test_read

When the model is upgraded or retired, change MODEL / THINKING / EFFORT in scorebook/read.py
and run this test: every request kind must still go out with that model and without a shape
current models reject with a 400.
"""
import importlib
import json
import os
import unittest
from unittest import mock

from scorebook import read

PNG = b"\x89PNG test"


def all_bodies(r):
    bodies = {k: build(PNG, 5) for k, build in r.REQUESTS.items()}
    bodies["corners"] = r.corners_request(PNG, 5)
    return bodies


class RequestBody(unittest.TestCase):
    def check(self, r, effort):
        bodies = all_bodies(r)
        self.assertEqual(set(bodies), set(r.KINDS))
        for kind, body in bodies.items():
            with self.subTest(kind=kind):
                self.assertEqual(body["model"], r.MODEL)
                self.assertEqual(body["max_tokens"], r.MAX_TOKENS)
                # rejected with a 400 by Opus 5.5 and later
                self.assertEqual(body["thinking"], {"type": "adaptive"})
                self.assertNotIn("budget_tokens", json.dumps(body["thinking"]))
                self.assertNotIn("tool_choice", body)
                self.assertNotIn("tools", body)
                for gone in ("temperature", "top_p", "top_k"):
                    self.assertNotIn(gone, body)
                self.assertNotEqual(body["messages"][-1]["role"], "assistant")  # no prefill
                if effort:
                    self.assertEqual(body["output_config"], {"effort": effort})
                else:
                    self.assertNotIn("output_config", body)
                json.dumps(body)  # serialisable as sent
        self.assertEqual(r.sent_record(), {"model": r.MODEL, "thinking": "adaptive",
                                           "effort": effort or "default"})

    def test_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SB_MODEL", None)
            os.environ.pop("SB_EFFORT", None)
            r = importlib.reload(read)
            self.assertEqual(r.MODEL, "claude-opus-5-5")
            self.check(r, None)

    def test_model_and_effort_from_one_place(self):
        with mock.patch.dict(os.environ, {"SB_MODEL": "claude-test-model", "SB_EFFORT": "high"}):
            r = importlib.reload(read)
            self.check(r, "high")
            self.assertTrue(all(b["model"] == "claude-test-model" for b in all_bodies(r).values()))

    @classmethod
    def tearDownClass(cls):
        importlib.reload(read)


if __name__ == "__main__":
    unittest.main()
