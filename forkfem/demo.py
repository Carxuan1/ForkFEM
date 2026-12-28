"""Auditable example policy. All interventions use the public agent tools."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from .agent import Tools
from .lab import Lab
from .model import Mesh, Model
from .queue import backend_name, encode


def _visual_data(mesh, histories, checkpoint, summary):
    # Keep both faces including their full width. Quantization is for display only.
    nx, ny, nz = mesh.shape
    grid = np.arange(mesh.model.nodes).reshape(mesh.shape)
    surface = grid[:, :, (0, nz - 1)].reshape(-1)
    skin = np.stack([h[:, surface] for h in histories])
    scale = max(1e-15, float(np.max(np.abs(skin))) / 32000)
    packed = np.rint(skin / scale).astype("<i2")
    return {
        "case": mesh.model.spec(),
        "checkpoint": checkpoint,
        "dt": mesh.dt,
        "shape": [nx, ny, 2],
        "axis": mesh.axis,
        "scale": scale,
        "surface": base64.b64encode(packed.tobytes()).decode("ascii"),
        "tip": [(a[:, mesh.sensor, mesh.axis].mean(axis=1) * 1000).tolist() for a in histories],
        **summary,
    }


def demo(folder, backend="cpu", mode="bend"):
    """Create a new, isolated experiment. Never operate somebody else's queue."""
    backend_name(backend)
    model = Model(mode=mode)
    lab = Lab(folder)
    lab.root.mkdir(parents=True, exist_ok=False)
    tools = Tools(lab, execute=True, backend=backend)
    log = []

    def call(op, **args):
        result = tools.call(op, args)
        log.append({"op": op, "args": args, "result": result})
        return result

    def run(expected, hook=None):
        item = lab.work(backend, on_sample=hook)
        if item is None:
            raise RuntimeError("Resource busy. Job retained in this demo's queue.")
        if item["id"] != expected or item["status"] not in ("PAUSED", "COMPLETED"):
            raise RuntimeError(f"unexpected job result: {item}")
        log.append({"op": "worker", "result": item})

    stride, cut, future = 16, 160, 2240
    common = {"model": model.spec(), "stride": stride, "backend": backend}
    plan = call("plan", steps=320, **common)
    root = call("submit", steps=320, key="pulse", **common)["id"]

    def pause(uid, step):
        if step == cut:
            call("pause", id=uid)

    run(root, pause)
    obs = call("review", id=root)
    if obs["status"] != "PAUSED" or obs["last_step"] != cut:
        raise RuntimeError("checkpoint missed")
    # Same actuator shape and impulse magnitude in the two active branches.
    # The velocity projection is observed at the checkpoint, not read from the future.
    delta = obs["projection_m_s"]
    kicks = (-delta, 0.0, delta)
    children = [
        call("fork", parent=root, steps=future, stride=stride, key=k, kick_m_s=v)["id"]
        for k, v in zip(("counter", "coast", "reinforce"), kicks)
    ]
    for uid in children:
        run(uid)
    baseline = call("submit", steps=cut + future, key="continuous", **common)["id"]
    run(baseline)
    decision = lab.compare(children[0], children[2], replay=True)
    log.append({"op": "compare", "cpu_replay": True, "result": decision})
    saved = [lab._read(uid) for uid in [root, *children, baseline]]
    prefix, *forks, continuous = [f for _, f, _ in saved]
    i = len(prefix) - 1
    equal = (
        prefix.tobytes() == continuous[: i + 1].tobytes()
        and forks[1].tobytes() == continuous[i:].tobytes()
    )
    if not equal:
        raise RuntimeError("unforced branch differs from continuous execution")
    peaks = [check["sampled_peak_tip_m"] * 1000 for _, _, check in saved[1:4]]
    winner = None if decision["selected"] is None else children.index(decision["selected"])
    paired = [check for _, _, check in saved[1:4]]
    summary = {
        "backend": backend,
        "mode": mode,
        "slot": saved[0][0]["slot"],
        "device": saved[0][0]["device"],
        "nodes": plan["nodes"],
        "cells": plan["cells"],
        "kicks": list(kicks),
        "peaks_mm": peaks,
        "selected": winner,
        "steps": saved[-1][0]["steps"][-1],
        "stride": stride,
        "restart_equal": equal,
        "drift": max(p["max_relative_drift"] for p in paired),
        "numerics": [p["numerics"] for p in paired],
        "source": saved[0][0]["source"],
        "physics": "UNVALIDATED",
        "training_eligible": False,
    }
    histories = [np.concatenate((prefix[:-1, 0], f[:, 0])) for f in forks]
    visual = _visual_data(Mesh(model), histories, i, summary)
    visual["trace"] = [
        {
            "op": e["op"],
            "args": e.get("args", {}),
            "id": e["result"].get("id"),
            "status": e["result"].get("status"),
            "cpu_replay": e.get("cpu_replay", False),
        }
        for e in log
    ]
    template = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    serialized = encode(visual).replace("<", "\\u003c")
    files = {
        "index.html": template.replace("__FORKFEM_PAYLOAD__", serialized),
        "actions.jsonl": "".join(encode(line) + "\n" for line in log),
        "summary.json": encode(
            {
                **summary,
                "parent": root,
                "branches": children,
                "baseline": baseline,
                "decision": decision,
            }
        )
        + "\n",
    }
    for name, text in files.items():
        with (lab.root / name).open("x", encoding="utf8", newline="\n") as stream:
            stream.write(text)
    return {**summary, "report": str(lab.root / "index.html")}
