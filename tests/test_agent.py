from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from forkfem import Lab
from forkfem.agent import Session, Tools, decode
from forkfem.queue import encode


class Agent(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.lab = Lab(self.base / "lab", pool=self.base / "pool")

    def test_default_read_only(self):
        t = Tools(self.lab)
        self.assertEqual(len(t.describe()), 5)
        self.assertFalse(t.call("plan")["submitted"])
        for name in ("submit", "pause", "fork", "work", "exec", "cancel", "replay"):
            with self.assertRaises(ValueError):
                t.call(name, {})
        self.assertFalse(self.lab.root.exists())

    def test_no_freeform_fields(self):
        t = Tools(self.lab, execute=True)
        for payload in (
            {"model": {"path": "secret"}},
            {"code": "abc"},
            {"key": None},
            {"backend": "cuda"},
            {"model": {"mode": "unknown"}},
            {"key": "../a"},
        ):
            with self.assertRaises(ValueError):
                t.call("submit", {"key": "try", **payload})
        with self.assertRaises(ValueError):
            t.call("work")
        with self.assertRaises(ValueError):
            Tools(self.lab, drive=True)
        self.assertFalse(self.lab.root.exists())

    def test_backend_isolation(self):
        t = Tools(self.lab, execute=True, drive=True)
        other = self.lab.submit(backend="cuda")
        with self.assertRaises(ValueError):
            t.call("pause", {"id": other})
        self.assertIsNone(t.call("work")["result"])
        self.assertEqual(self.lab.status(other)["status"], "QUEUED")

    def test_input_strictness(self):
        for text in ('{"x":1,"x":2}', '{"v":NaN}', '{"v":1e400}', "[Infinity]"):
            with self.assertRaises(ValueError):
                decode(text)

    def test_mcp_lifecycle(self):
        s = Session(Tools(self.lab, execute=True, drive=True), mcp=True)

        def message(method, params=None, notify=False):
            return s.handle(
                {
                    "jsonrpc": "2.0",
                    "method": method,
                    "params": params or {},
                    **({} if notify else {"id": 1}),
                }
            )

        self.assertIn("error", message("tools/list"))
        answer = message(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        )
        self.assertEqual(answer["result"]["protocolVersion"], "2025-06-18")
        self.assertIsNone(message("notifications/initialized", notify=True))
        self.assertEqual(len(message("tools/list")["result"]["tools"]), 12)
        self.assertIsNone(
            message("tools/call", {"name": "submit", "arguments": {"key": "ignored"}}, True)
        )
        self.assertFalse(self.lab.root.exists())
        self.assertIn("error", message("tools/call", {"name": "made_up"}))

        def call(name, **args):
            return message("tools/call", {"name": name, "arguments": args})["result"]

        self.assertTrue(call("submit", steps=-1, key="bad")["isError"])
        uid = call("submit", steps=5, key="first")["structuredContent"]["id"]
        self.assertEqual(call("work")["structuredContent"]["result"]["id"], uid)
        children = [
            call("fork", parent=uid, kick_m_s=k, key=str(k), steps=32)["structuredContent"]["id"]
            for k in (-0.2, 0.2)
        ]
        for child in children:
            self.assertEqual(call("work")["structuredContent"]["result"]["id"], child)
            r = call("replay", id=child)["structuredContent"]
            self.assertEqual(r["numerics"], "PASS")
            self.assertFalse(r["training_eligible"])
        choice = call("compare", left=children[0], right=children[1])["structuredContent"]
        self.assertIn(choice["selected"], children)

    def test_actual_jsonl_stdio(self):
        stream = [
            "?",
            "x" * 70000,
            encode({"id": 3, "op": "submit", "args": {"key": "a"}}),
            encode({"id": 4, "op": "plan"}),
        ]
        p = subprocess.run(
            [sys.executable, "-B", "-m", "forkfem", "agent", "--root", str(self.lab.root)],
            input="\n".join(stream) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        result = [decode(s) for s in p.stdout.splitlines()]
        self.assertEqual([r["ok"] for r in result], [False, False, False, True])
        self.assertFalse(self.lab.root.exists())

    def test_actual_mcp_stdio(self):
        packets = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "plan", "arguments": {}},
            },
        ]
        p = subprocess.run(
            [sys.executable, "-B", "-m", "forkfem", "agent", "--mcp", "--root", str(self.lab.root)],
            input="".join(encode(x) + "\n" for x in packets),
            text=True,
            capture_output=True,
            check=True,
        )
        replies = [decode(s) for s in p.stdout.splitlines()]
        self.assertEqual([x["id"] for x in replies], [1, 2, 3])
        self.assertFalse(replies[-1]["result"]["structuredContent"]["submitted"])
        self.assertFalse(self.lab.root.exists())
