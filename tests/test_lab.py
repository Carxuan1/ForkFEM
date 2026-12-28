from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from forkfem import Lab, Model


class Isolated(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "lab"
        self.pool = Path(temp.name) / "pool"
        self.lab = Lab(self.root, pool=self.pool)
        self.model = Model(cells=(6, 2, 1))

    def run_segment(self, **kwargs):
        uid = self.lab.submit(self.model, **kwargs)
        self.assertEqual(self.lab.work()["id"], uid)
        return uid


class Lifecycle(Isolated):
    def test_preview_does_not_write(self):
        plan = self.lab.plan(self.model)
        self.assertFalse(plan["submitted"])
        self.assertEqual(plan["nodes"], 42)
        self.assertFalse(self.root.exists())
        self.assertEqual(self.lab.queue.recent(), [])
        self.assertFalse(self.root.exists())

    def test_pause_at_synchronization_point(self):
        uid = self.lab.submit(self.model, steps=80, stride=7)

        def stop(job, t):
            if t >= 21:
                self.lab.control(job, "pause")

        result = self.lab.work(on_sample=stop)
        self.assertEqual(result["status"], "PAUSED")
        self.assertEqual(self.lab.status(uid)["step"], 21)
        child = self.lab.fork(uid, steps=59, stride=7)
        self.lab.work()
        direct = self.run_segment(steps=80, stride=7)
        self.assertEqual(
            self.lab._read(child)[1].tobytes(), self.lab._read(direct)[1][3:].tobytes()
        )
        self.assertEqual(self.lab.review(child, replay=True)["max_cpu_replay_relative_l2"], 0)
        self.assertEqual(self.lab.status(uid)["status"], "PAUSED")

    def test_child_changes_only_half_velocity(self):
        uid = self.run_segment(steps=29)
        before = (self.root / uid / "states.npy").read_bytes()
        a = self.lab.fork(uid, kick_m_s=0.5, steps=111)
        b = self.lab.fork(uid, kick_m_s=-0.5, steps=111)
        self.lab.work()
        self.lab.work()
        compare = self.lab.compare(a, b, replay=True)
        self.assertIn(compare["selected"], (a, b))
        self.assertFalse(compare["training_eligible"])
        self.assertEqual(compare["physics"], "UNVALIDATED")
        af, bf = self.lab._read(a)[1], self.lab._read(b)[1]
        np.testing.assert_array_equal(af[0, 0], bf[0, 0])
        self.assertFalse(np.array_equal(af[0, 1], bf[0, 1]))
        self.assertEqual((self.root / uid / "states.npy").read_bytes(), before)

    def test_mismatched_samples_and_lineage(self):
        first = self.run_segment()
        other = self.run_segment()
        a = self.lab.fork(first, stride=10)
        b = self.lab.fork(first, stride=20)
        c = self.lab.fork(other, stride=10)
        for _ in range(3):
            self.lab.work()
        for pair in ((a, b), (a, c), (a, a), (first, other)):
            with self.assertRaises(ValueError):
                self.lab.compare(*pair)

    def test_zero_velocity_tie(self):
        root = self.lab.submit(Model(speed_m_s=0), steps=1)
        self.lab.work()
        children = [self.lab.fork(root, steps=5) for _ in range(2)]
        self.lab.work()
        self.lab.work()
        self.assertIsNone(self.lab.compare(*children, replay=True)["selected"])

    def test_untrusted_record(self):
        uid = self.run_segment()
        child = self.lab.fork(uid)
        file = self.root / uid / "record.json"
        file.write_bytes(file.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.lab.work()
        self.assertEqual(self.lab.status(child)["status"], "FAILED")
        with self.assertRaises(ValueError):
            self.lab.fork(uid)
        self.run_segment(steps=5)

    def test_ancestor_mutation_after_completion(self):
        parent = self.run_segment()
        a, b = self.lab.fork(parent), self.lab.fork(parent)
        self.lab.work()
        self.lab.work()
        path = self.root / parent / "states.npy"
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        for check in (
            lambda: self.lab.compare(a, b),
            lambda: self.lab.review(a),
            lambda: self.lab.fork(b),
        ):
            with self.assertRaisesRegex(ValueError, "digest"):
                check()

    def test_invalid_proposals_and_identifiers(self):
        for key in ("../", "/tmp", "t" * 32, None, 0):
            with self.assertRaises(ValueError):
                self.lab.status(key)
        for spec in (
            {"backend": "auto"},
            {"steps": 0},
            {"steps": 500, "stride": 1},
            {"priority": True},
            {"steps": 1.5},
            {"stride": 257},
            {"model": Model(cells=(64, 32, 10)), "steps": 100, "stride": 1},
            {"model": Model(cells=(64, 32, 10)), "steps": 10000, "stride": 200},
        ):
            with self.assertRaises(ValueError):
                self.lab.submit(**spec)
        self.assertFalse(self.root.exists())

    def test_rejected_result_cannot_fork(self):
        uid = self.lab.submit(
            Model(mode="axial", cells=(8, 2, 1), young_pa=1e8, speed_m_s=25), steps=80, stride=8
        )
        self.assertEqual(self.lab.work()["status"], "REJECTED")
        self.assertIn("SMALL_GRADIENT_LIMIT", self.lab.review(uid)["reasons"])
        with self.assertRaises(ValueError):
            self.lab.fork(uid)


class Scheduling(Isolated):
    def test_priority_hold_and_cancel(self):
        low = self.lab.submit(priority=1, steps=1)
        high = self.lab.submit(priority=9, steps=1)
        top = self.lab.submit(priority=9, steps=1)
        self.assertEqual(self.lab.control(high, "pause"), "HELD")
        self.assertEqual(self.lab.work()["id"], top)
        self.assertEqual(self.lab.control(high, "release"), "QUEUED")
        self.assertEqual(self.lab.work()["id"], high)
        self.assertEqual(self.lab.control(low, "cancel"), "CANCELLED")
        self.assertIsNone(self.lab.work())
        with self.assertRaises(ValueError):
            self.lab.control(high, "cancel")

    def test_idempotent_concurrent_submission(self):
        with ThreadPoolExecutor(max_workers=3) as workers:
            ids = set(workers.map(lambda _: self.lab.submit(key="same", steps=4), range(8)))
        self.assertEqual(len(ids), 1)
        with self.assertRaises(ValueError):
            self.lab.submit(key="same", steps=5)

    def test_shared_exclusion_without_opening_a_gpu(self):
        other = Lab(self.root.parent / "other", pool=self.pool)
        uid = self.lab.submit(backend="cuda")
        held = other.submit(backend="cuda")
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with self.lab.queue.claim("cuda") as claim:
                self.assertEqual(claim.id, uid)
                self.assertEqual(self.lab.queue.recover(), [])
                self.assertIsNone(other.work("cuda"))
                self.assertEqual(other.status(held)["status"], "QUEUED")
                raise RuntimeError("abort")
        self.assertEqual(self.lab.status(uid)["status"], "FAILED")
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with other.queue.claim("cuda") as claim:
                self.assertEqual(claim.id, held)
                raise RuntimeError("abort")

    def test_child_process_exit_recovery(self):
        uid = self.lab.submit(steps=4)
        code = (
            "import os,sys;from forkfem.queue import Queue;"
            "q=Queue(sys.argv[1],sys.argv[2]);ctx=q.claim('cpu');"
            "c=ctx.__enter__();assert c.id==sys.argv[3];os._exit(0)"
        )
        subprocess.run(
            [sys.executable, "-B", "-c", code, str(self.root), str(self.pool), uid], check=True
        )
        self.assertEqual(self.lab.status(uid)["status"], "RUNNING")
        self.assertEqual(self.lab.queue.recover(), [uid])
        self.assertEqual(self.lab.status(uid)["status"], "INTERRUPTED")
        self.assertEqual(self.lab.queue.recover(), [])
        self.run_segment(steps=2)
