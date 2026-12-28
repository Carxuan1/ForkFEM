"""Local experiment API. Control is bounded by the same checks for humans and agents."""

from __future__ import annotations

import math
from pathlib import Path
import shutil

import numpy as np

from . import evidence
from .model import CPU, Mesh, Model, integer, real
from .queue import Queue, backend_name, job_id


def _proposal(model, backend, steps, stride, priority, kick, parent=None):
    if not isinstance(model, Model):
        raise ValueError("expected a Model")
    backend_name(backend)
    integer(steps, 1, 20_000, "steps")
    integer(stride, 1, 256, "stride")
    integer(priority, 0, 9, "priority")
    kick = real(kick, -100, 100, "kick_m_s")
    samples = 1 + math.ceil(steps / stride)
    state_bytes = 48 * model.nodes * samples
    if samples > 257 or state_bytes > 64 << 20:
        raise ValueError("reduce cells or steps, or increase stride (257 frames, 64 MiB limit)")
    if math.prod(model.cells) * steps > 40_000_000:
        raise ValueError("reduce work to at most 40 million element steps per segment")
    return {
        "model": model.spec(),
        "backend": backend,
        "steps": steps,
        "stride": stride,
        "priority": priority,
        "kick_m_s": kick,
        "state_bytes": state_bytes,
        "start": parent["step"] if parent else 0,
        "parent": parent["id"] if parent else None,
        "parent_receipt": parent["receipt"] if parent else None,
        "depth": parent["spec"]["depth"] + 1 if parent else 0,
        "source": evidence.source_id(),
    }


class Lab:
    """One queue and a tree of immutable checkpoints rooted at a trusted directory."""

    def __init__(self, root=".forkfem", *, pool=None):
        self.root = Path(root).resolve()
        self.queue = Queue(self.root, pool)

    def plan(self, model=None, *, backend="cpu", steps=160, stride=16, priority=5):
        model = model if model is not None else Model()
        spec = _proposal(model, backend, steps, stride, priority, 0)
        return {
            **Mesh(model).plan(),
            "backend": backend,
            "sample_bytes": spec["state_bytes"],
            "frames": 1 + math.ceil(steps / stride),
            "steps": steps,
            "stride": stride,
            "slots": 1,
            "submitted": False,
        }

    def submit(self, model=None, *, backend="cpu", steps=160, stride=16, priority=5, key=None):
        model = model if model is not None else Model()
        return self.queue.submit(_proposal(model, backend, steps, stride, priority, 0), key)

    def fork(self, parent, *, steps=640, stride=16, kick_m_s=0, priority=5, key=None):
        """Fork the final saved state. The only intervention is an impulse at this boundary."""
        row = self.queue.get(parent)
        if row["status"] not in ("COMPLETED", "PAUSED"):
            raise ValueError("only a completed or paused, verified state can be forked")
        if row["spec"]["depth"] >= 16:
            raise ValueError("branch depth limit reached")
        self._read(parent)
        spec = _proposal(
            Model(**row["spec"]["model"]), row["backend"], steps, stride, priority, kick_m_s, row
        )
        return self.queue.submit(spec, key)

    def status(self, uid):
        return self.queue.get(uid)

    def control(self, uid, action):
        return self.queue.control(uid, action)

    def _initial(self, spec, mesh):
        if spec["source"] != evidence.source_id():
            raise ValueError("source changed after submission")
        if spec["parent"] is None:
            if (
                spec["depth"] != 0
                or spec["start"] != 0
                or spec["kick_m_s"] != 0
                or spec["parent_receipt"] is not None
            ):
                raise ValueError("invalid root specification")
            return np.stack(mesh.initial())
        parent = self.queue.get(spec["parent"])
        if (
            parent["status"] not in ("COMPLETED", "PAUSED")
            or parent["receipt"] != spec["parent_receipt"]
            or parent["step"] != spec["start"]
            or parent["spec"]["model"] != spec["model"]
            or parent["backend"] != spec["backend"]
            or parent["spec"]["depth"] + 1 != spec["depth"]
            or not 1 <= spec["depth"] <= 16
        ):
            raise ValueError("parent and child are incompatible")
        _, old, _ = self._read(parent["id"])
        initial = old[-1].copy()
        initial[1] += spec["kick_m_s"] * mesh.profile
        return initial

    def _read(self, uid, *, replay=False):
        row = self.queue.get(uid)
        spec = row["spec"]
        mesh = Mesh(Model(**spec["model"]))
        # Resolve the ancestry before loading this segment's full state history.
        initial = self._initial(spec, mesh)
        rec, frames = evidence.load(self.root, row)
        check = evidence.verify(mesh, spec, rec["steps"], frames, initial, replay=replay)
        if rec["status"] == "COMPLETED" and rec["steps"][-1] != spec["start"] + spec["steps"]:
            raise ValueError("incomplete job marked completed")
        if rec["status"] == "PAUSED" and rec["steps"][-1] >= spec["start"] + spec["steps"]:
            raise ValueError("invalid pause")
        if rec["dt_s"] != mesh.dt or (
            check["numerics"] != rec["result"]["numerics"] and "CPU_REPLAY" not in check["reasons"]
        ):
            raise ValueError("numerical verdict or time step changed")
        if (rec["result"]["numerics"] == "PASS") != (rec["status"] != "REJECTED"):
            raise ValueError("status differs from the numerical verdict")
        return rec, frames, check

    def review(self, uid, *, replay=False):
        rec, _, result = self._read(job_id(uid), replay=replay)
        return {
            "id": uid,
            "status": rec["status"],
            "record": "INTACT",
            "device": rec["device"],
            "last_step": rec["steps"][-1],
            "parent": rec["spec"]["parent"],
            **result,
        }

    def compare(self, left, right, *, replay=False):
        if left == right:
            raise ValueError("choose two different jobs")
        a, b = (self.queue.get(uid) for uid in (left, right))
        if (
            a["status"] != "COMPLETED"
            or b["status"] != "COMPLETED"
            or a["spec"]["parent"] is None
            or any(
                a["spec"][k] != b["spec"][k]
                for k in (
                    "parent",
                    "parent_receipt",
                    "model",
                    "backend",
                    "source",
                    "start",
                    "steps",
                    "stride",
                )
            )
        ):
            raise ValueError("comparison requires completed siblings on the same sample grid")
        reviews = [self.review(uid, replay=replay) for uid in (left, right)]
        if any(r["numerics"] != "PASS" for r in reviews):
            raise ValueError("ineligible comparison")
        x, y = (r["sampled_peak_tip_m"] for r in reviews)
        tie = math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-14)
        return {
            "objective": "minimize_sampled_absolute_tip",
            "parent": a["spec"]["parent"],
            "peak_tip_m": {left: x, right: y},
            "selected": None if tie else (left if x < y else right),
            "cpu_replayed": replay,
            "physics": "UNVALIDATED",
            "training_eligible": False,
        }

    def work(self, backend="cpu", *, on_sample=None):
        """Run at most one eligible job. A busy resource leaves the request queued."""
        with self.queue.claim(backend) as claim:
            if claim is None:
                return None
            spec, uid = claim.spec, claim.id
            if backend != spec["backend"]:
                raise ValueError("backend mismatch")
            if shutil.disk_usage(self.root).free < spec["state_bytes"] + (32 << 20):
                raise RuntimeError("insufficient disk headroom")
            mesh = Mesh(Model(**spec["model"]))
            initial = self._initial(spec, mesh)
            if backend == "cuda":
                from .cuda import CUDA as Solver
            else:
                Solver = CPU
            t = spec["start"]
            end = t + spec["steps"]
            steps = [t]
            states = np.empty((1 + math.ceil(spec["steps"] / spec["stride"]), *initial.shape))
            states[0] = initial
            with Solver(mesh, *initial) as solver:
                while t < end:
                    count = min(spec["stride"], end - t)
                    solver.advance(count)
                    t += count
                    states[len(steps)] = solver.snapshot()
                    steps.append(t)
                    if not np.isfinite(states[len(steps) - 1]).all():
                        raise ValueError("non-finite state")
                    if on_sample is not None:
                        on_sample(uid, t)
                    if self.queue.progress(uid, t):
                        break
                device = solver.info
            states = states[: len(steps)]
            result = evidence.verify(mesh, spec, steps, states, initial)
            status = "COMPLETED" if t == end else "PAUSED"
            if result["numerics"] != "PASS":
                status = "REJECTED"
            if spec["source"] != evidence.source_id():
                raise ValueError("source changed during the job")
            record = {
                "schema": evidence.SCHEMA,
                "source": spec["source"],
                "id": uid,
                "spec": spec,
                "steps": steps,
                "dt_s": mesh.dt,
                "device": device,
                "slot": claim.slot,
                "result": result,
                "status": status,
            }
            receipt = evidence.save(self.root, uid, record, states)
            self.queue.finish(uid, status, receipt, t)
            return {"id": uid, "status": status, "receipt": receipt, **result}
