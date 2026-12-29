"""Queue, UI and Ollama integration checks without a solver or model."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from forkfem import Lab, evidence, qwen
from forkfem.harness import Dashboard, server
from forkfem.queue import encode


@contextmanager
def running(httpd):
    with httpd:
        thread = Thread(target=httpd.serve_forever, args=(0.03,), daemon=True)
        thread.start()
        try:
            yield httpd.server_port
        finally:
            httpd.shutdown()
            thread.join(3)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.lab = Lab(root / "test", pool=root / "pool")
        self.app = Dashboard(self.lab, manage=True)
        self.no_worker = patch.object(Lab, "work", side_effect=AssertionError("unexpected solve"))
        self.no_worker.start()
        self.addCleanup(self.no_worker.stop)

    def jobs(self, page=0, state="", search=""):
        return self.app.call("jobs", {"page": page, "state": state, "search": search})

    def test_sample_is_a_recording(self):
        data = self.app.call("recording", {})
        self.assertEqual(data["source"], evidence.source_id())
        self.assertTrue(data["restart_equal"])
        for curve, peak in zip(data["tip"], data["peaks_mm"], strict=True):
            self.assertEqual(len(curve), data["steps"] // data["stride"] + 1)
            self.assertAlmostEqual(max(map(abs, curve[data["checkpoint"]:])), peak)
        self.assertFalse(self.lab.root.exists())

    def test_offline_and_dashboard_match(self):
        html = Path(__file__).resolve().parents[1] / "docs/index.html"
        record = json.loads(re.search(r'id="data">(.+?)</script>', html.read_text("utf8"))[1])
        for key, value in qwen.recording().items():
            self.assertEqual(value, record[key], key)

    def test_read_only_by_default(self):
        app = Dashboard(self.lab)
        self.assertFalse(app.call("settings", {})["manage"])
        for op in ("submit", "fork", "pause", "release", "cancel", "work", "recover", "replay"):
            with self.subTest(op=op), self.assertRaises(ValueError):
                app.call(op, {"key": "none"})
        self.assertEqual(self.jobs()["total"], 0)
        self.assertFalse(self.lab.root.exists())

    def test_queue_transitions_and_backend(self):
        uid = self.app.call("submit", {"key": "demo-01"})["id"]
        self.assertEqual(uid, self.app.call("submit", {"key": "demo-01"})["id"])
        self.assertEqual(self.app.call("job", {"id": uid})["status"], "QUEUED")
        for action, expected in (("pause", "HELD"), ("release", "QUEUED"), ("cancel", "CANCELLED")):
            self.assertEqual(self.app.call(action, {"id": uid})["state"], expected)
        with self.assertRaises(ValueError):
            self.app.call("submit", {"key": "gpu", "backend": "cuda"})
        with self.assertRaises(ValueError):
            self.app.call("fork", {"key": "early", "parent": uid})
        for name in ("work", "replay", "recover"):
            with self.assertRaises(ValueError):
                self.app.call(name, {})

    def test_search_and_pagination(self):
        for n in range(53):
            self.app.call("submit", {"key": f"trial-{n}"})
        self.assertEqual(self.jobs()["total"], 53)
        self.assertEqual(len(self.jobs(page=2)["jobs"]), 3)
        self.assertEqual(self.jobs(state="HELD")["total"], 0)
        self.assertEqual(self.jobs(search="TRIAL-10")["total"], 1)
        self.assertEqual(self.jobs(search="%' OR 1=1")["total"], 0)
        with self.assertRaises(ValueError):
            self.jobs(page=-1)

    def test_no_arbitrary_arguments(self):
        for op, args in (
            ("job", {"id": "../"}),
            ("jobs", {"state": "", "page": 0, "search": "", "path": "other"}),
            ("curve", {"id": "bad"}),
            ("preview", {"ids": [], "lang": "zh", "url": "elsewhere"}),
            ("preview", {"ids": "secret", "lang": "en"}),
            ("preview", {"ids": [], "lang": "invalid"}),
            ("submit", {"key": "bad", "model": {"code": "run"}}),
        ):
            with self.subTest(op=op), self.assertRaises(ValueError):
                self.app.call(op, args)

    def test_qwen_opt_in_and_payload_binding(self):
        args = {"ids": [], "lang": "zh"}
        with patch("forkfem.qwen.ask", return_value="mock") as ask:
            data = self.app.call("preview", args)
            self.assertEqual(data["digest"], hashlib.sha256(encode(data["payload"]).encode()).hexdigest())
            with self.assertRaises(ValueError):
                self.app.call("analyze", {**args, "digest": data["digest"]})
            app = Dashboard(self.lab, model=qwen.DEFAULT_MODEL)
            with self.assertRaises(ValueError):
                app.call("analyze", {**args, "lang": "en", "digest": data["digest"]})
            ask.assert_not_called()
            response = app.call("analyze", {**args, "digest": data["digest"]})
            self.assertEqual(response["text"], "mock")
            ask.assert_called_once_with(data["payload"], 11434)

    def test_private_fields_stay_out_of_messages(self):
        uid = self.lab.submit(key="private-label")
        row = self.lab.status(uid)
        with self.assertRaises(ValueError):
            qwen.summary(self.lab, [uid])
        row["status"] = "COMPLETED"
        stub = {"numerics": "PASS", "last_step": 160, "sampled_peak_tip_m": 0.001,
                "final_tip_m": -0.0001, "max_relative_drift": 1e-12, "private": "ignore-this"}
        with patch.object(self.lab, "status", return_value=row), patch.object(
            self.lab, "review", return_value=stub
        ) as review:
            data = qwen.summary(self.lab, [uid])
            review.assert_called_once_with(uid, replay=False)
        self.assertEqual(data["branches"][0]["peak_mm"], 1)
        text = encode(qwen.request_body(data))
        for value in ("private-label", uid, "ignore-this", "young_pa", "request_key", "source"):
            self.assertNotIn(value, text)

    def test_http_assets_and_request_boundary(self):
        with running(server(self.app, 0)) as port:
            host = f"127.0.0.1:{port}"
            headers = {"Origin": "http://" + host, "Content-Type": "application/json",
                       "X-ForkFEM": "dashboard"}

            def send(path, method="GET", body=None, custom=None):
                conn = HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    conn.request(method, path, body, {**headers, **(custom or {})})
                    r = conn.getresponse()
                    self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))
                    self.assertIn("frame-ancestors 'none'", r.getheader("Content-Security-Policy"))
                    return r.status, r.read()
                finally:
                    conn.close()

            for asset in ("/", "/harness.css", "/harness.js"):
                status, contents = send(asset)
                self.assertEqual(status, 200)
                self.assertGreater(len(contents), 1000)
            self.assertEqual(send("/../jobs.sqlite3")[0], 404)
            body = encode({"op": "submit", "args": {"key": "test"}})
            for override in ({"Host": "bad.local"}, {"Origin": "null"},
                             {"Origin": "https://example.org"}, {"X-ForkFEM": ""},
                             {"Content-Type": "text/plain"}):
                self.assertEqual(send("/api", "POST", body, override)[0], 403)
            self.assertEqual(send("/api", "POST", '{"op":"submit","op":"plan","args":{}}')[0], 400)
            self.assertEqual(send("/api", "POST", "x" * 16385)[0], 413)
            self.assertFalse(self.lab.root.exists())
            self.assertEqual(send("/api", "POST", body)[0], 200)
            self.assertEqual(self.jobs()["counts"], {"QUEUED": 1})


class LocalModelTests(unittest.TestCase):
    def test_chat_contract_and_failure_paths(self):
        requests = []
        response = {"done": True, "message": {"content": "Local test response"}}

        class Stub(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(code)
                if code == 302:
                    self.send_header("Location", "/other")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        request = qwen.request_body(qwen.sample_summary())
        with running(HTTPServer(("127.0.0.1", 0), Stub)) as port:
            code, body = 200, encode(response).encode()
            self.assertEqual(qwen.ask(request, port), response["message"]["content"])
            self.assertEqual(requests, [("/api/chat", request)])
            failures = [
                (302, b""), (404, b""), (500, b""), (200, b"bad json"),
                (200, b"x" * (qwen.MAX_REPLY + 1)),
                (200, b'{"done":false}'),
                (200, b'{"done":true,"message":{"content":"text","tool_calls":[1]}}'),
            ]
            for code, body in failures:
                with self.assertRaises(ValueError):
                    qwen.ask(request, port)
            self.assertEqual(len(requests), 1 + len(failures))

    def test_model_selection_is_bounded(self):
        for model in ("", "qwen3.5:cloud", "http://example.org"):
            with self.assertRaises(ValueError):
                qwen.request_body({}, model)
        with self.assertRaises(ValueError):
            qwen.ask({}, 0)
