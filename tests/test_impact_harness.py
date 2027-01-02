"""Read-only impact inspection and local inference permissions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forkfem import Lab, qwen
from forkfem.harness import Dashboard
from forkfem.impact import Impact
from forkfem.impact_report import run_impact
from forkfem.queue import encode


class ImpactHarnessTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lab = Lab(Path(tmp.name) / "lab", pool=Path(tmp.name) / "pool")
        self.app = Dashboard(self.lab)
        self.assertEqual(self.app.call("impacts", {}), [])
        self.assertFalse(self.lab.root.exists())
        result = run_impact(
            Impact(cells=(3, 3, 1), duration_s=4e-6),
            root=self.lab.root, pool=self.lab.queue.pool,
        )
        self.uid = result["id"]
        self.path = Path(result["directory"]) / "impact.json"
        self.data = json.loads(self.path.read_text("utf8"))

    def test_read_only_and_bounded(self):
        with patch.object(Lab, "work", side_effect=AssertionError("unexpected worker")), patch(
            "forkfem.impact.ImpactCPU.advance", side_effect=AssertionError("unexpected solve")
        ):
            self.assertEqual([r["id"] for r in self.app.call("impacts", {})], [self.uid])
            record = self.app.call("impact", {"id": self.uid})
            self.assertEqual(record["history"], self.data["history"])
            self.assertEqual(record["summary"], self.data["summary"])
            self.assertFalse(self.lab.queue.db.exists())
            for op, args in (
                ("impact", {"id": "../impact.json"}),
                ("impacts", {"root": "elsewhere"}),
                ("impact", {"id": self.uid, "backend": "cuda"}),
                ("preview", {"impact_id": self.uid, "ids": [], "lang": "zh"}),
                ("run_impact", {"id": self.uid}),
            ):
                with self.subTest(op=op), self.assertRaises(ValueError):
                    self.app.call(op, args)
        self.path.write_bytes(b" " * ((2 << 20) + 1))
        self.assertEqual(self.app.call("impacts", {}), [])
        with self.assertRaises(ValueError):
            self.app.call("impact", {"id": self.uid})

    def test_invalid_history_and_inconsistent_summary(self):
        history = self.data["history"]
        for target, key, value in (
            (history, "time_s", [0.0] * len(history["time_s"])),
            (history, "ball_m", []),
            (history, "force_n", ["invalid"] * len(history["force_n"])),
            (self.data["summary"], "peak_center_m", 123.0),
            (self.data["summary"], "separated", "yes"),
        ):
            with self.subTest(key=key), patch.dict(target, {key: value}):
                self.path.write_text(encode(self.data), encoding="utf8")
                with self.assertRaises(ValueError):
                    self.app.call("impact", {"id": self.uid})
                with self.assertRaises(ValueError):
                    self.app.call("preview", {"impact_id": self.uid, "lang": "en"})

    def test_explicit_send_only_with_matching_preview(self):
        self.data["summary"]["note"] = "ignored-note"
        self.data["device"]["name"] = "ignored-device"
        self.path.write_text(encode(self.data), encoding="utf8")
        args = {"impact_id": self.uid, "lang": "zh"}
        with patch("forkfem.qwen.ask", return_value="mock") as ask:
            result = self.app.call("preview", args)
            payload = result["payload"]
            for hidden in (self.uid, "ignored-note", "ignored-device", "mass_kg", "history"):
                self.assertNotIn(hidden, encode(payload))
            summary = json.loads(payload["messages"][1]["content"])
            self.assertEqual(summary["peak_force_n"], self.data["summary"]["peak_force_n"])
            self.assertEqual(summary["physics"], "UNVALIDATED")
            send = {**args, "digest": result["digest"]}
            with self.assertRaises(ValueError):
                self.app.call("analyze", send)
            app = Dashboard(self.lab, model=qwen.DEFAULT_MODEL)
            with self.assertRaises(ValueError):
                app.call("analyze", {**send, "lang": "en"})
            ask.assert_not_called()
            self.assertEqual(app.call("analyze", send)["text"], "mock")
            ask.assert_called_once_with(payload, 11434)
