"""Run with Python after installing ForkFEM. No model account is needed."""

import json
from pathlib import Path
import tempfile

from forkfem import Lab, Model


def experiment(lab: Lab):
    # Use a dedicated queue. The operator can also run a worker in another process.
    def process(uid, hook=None):
        result = lab.work("cpu", on_sample=hook)
        if not result or result["id"] != uid:
            raise RuntimeError("CPU slot unavailable")
        if result["numerics"] != "PASS":
            raise RuntimeError(result["reasons"])

    def pause_at_160(uid, step):
        if step == 160:
            lab.control(uid, "pause")

    model = Model(mode="twist")
    print("Plan", lab.plan(model, steps=320))
    root = lab.submit(model, steps=320, key="initial")
    process(root, pause_at_160)
    observed = lab.review(root, replay=True)
    if observed["status"] != "PAUSED" or observed["numerics"] != "PASS":
        raise RuntimeError("No usable checkpoint")
    v = observed["projection_m_s"]
    a = lab.fork(root, kick_m_s=-v, steps=640, key="a")
    b = lab.fork(root, kick_m_s=v, steps=640, key="b")
    process(a)
    process(b)
    return lab.compare(a, b, replay=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(experiment(Lab(Path(tmp) / "lab")), indent=2))
