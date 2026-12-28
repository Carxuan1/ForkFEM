# ForkFEM

**Track a simulation back to its inputs, run a 3D finite element model on CPU or CUDA, and let a local agent compare the results.**

[简体中文](README.zh-CN.md) · [Mechanics](docs/mechanics.md) · [Agent tools](docs/agents.md) · [Architecture](docs/architecture.md) · [Tests](docs/verification.md)

![A three-dimensional cantilever in three recorded branches with their signed tip-displacement histories.](docs/preview.png)

*Made by **Carxuan1**. The image shows a recorded calculation. Download this repository and open [docs/index.html](docs/index.html) locally to rotate the beam, scrub through time, read the action log or download the curves. The replay runs offline.*

## Three questions behind ForkFEM

- **Which run produced this curve?** Each job records the model, status, checkpoint lineage and intervention. The scheduler manages a local queue, CPU slots and one GPU slot.
- **What needs to be computed again?** The CUDA backend keeps state on the device between samples. Branches reuse the same checkpoint until their actions diverge. The NumPy backend can independently replay saved segments.
- **What can an agent inspect locally?** The MCP server uses standard input and output. It starts with five read-only tools. Queue changes and execution require separate permissions. Choose a local client and model if your data must stay on your machine. The demo uses a deterministic controller and includes no model.

## Try it

Run these commands in a checkout using an active Python 3.11+ virtual environment.

```bash
python -m pip install .
python -m forkfem demo
```

Open the new `runs/<id>/index.html` path printed by the command. No account, language model, commercial solver or graphics card is required. NumPy is the only runtime dependency for the CPU route.

For an NVIDIA GPU with a matching driver and CUDA Toolkit including NVRTC, request CUDA explicitly. The job fails if CUDA is unavailable. It never switches to CPU silently.

```bash
python -m forkfem demo --backend cuda
python -m forkfem demo --mode twist
python -m forkfem demo --mode axial
```

## The experiment

A cantilever is already moving. At step 160 a deterministic controller uses the agent interface to request a pause. From exactly the same displacement and half-step velocity, it tries two equal and opposite velocity increments. The branch with zero intervention provides a restart control.

| Branch | Action at the checkpoint | Sampled peak absolute tip displacement |
|---|---|---:|
| A | Subtract the projected velocity component | 0.127 mm |
| B | Continue without intervention | 0.298 mm |
| C | Add the projected component | 0.553 mm |

These rounded values belong to the included bending example. At each sample we average the z displacement over the free face. We then take the largest absolute value across the window. The window includes the checkpoint, ends at step 2,400 and samples every 16 steps. A and C are independently replayed on CPU. Branch B must reproduce the corresponding saved fields of a separate uninterrupted calculation byte for byte.

The reviewer checks the job state, file integrity and numerical diagnostics separately. **The included model has no physical validation or training approval.**

## From a policy to an agent

```python
from forkfem import Lab, Model
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    lab = Lab(folder)
    parent = lab.submit(Model(mode="bend"), steps=160)
    lab.work()
    v = lab.review(parent)["projection_m_s"]
    a = lab.fork(parent, kick_m_s=-v, steps=640)
    b = lab.fork(parent, kick_m_s=+v, steps=640)
    lab.work()
    lab.work()
    print(lab.compare(a, b, replay=True))
```

The [complete Python example](examples/queue_and_fork.py) requests a pause while a worker is running. The [MCP client example](examples/mcp_client.py) uses stdio and the optional official Python MCP client. The bundled controller is deterministic. You supply a model only if you want one.

| Interface | Command | Capability |
|---|---|---|
| Preview | `python -m forkfem call plan` | Mesh, time step and storage estimate |
| Agent | `python -m forkfem agent --mcp` | Read-only MCP endpoint on stdio |
| JSON Lines | `python -m forkfem agent --execute` | Queue, pause, release, cancel and fork |
| Worker | `python -m forkfem worker --limit 3` | Process up to three eligible CPU jobs, then exit |
| Inspector | `python -m forkfem tools --execute --drive` | Print all twelve tool schemas without executing them |

The agent defaults to read-only access. Enable execution only in a dedicated, trusted local directory. Use the [operator guide](docs/agents.md) for a working client configuration, request shapes, limits and separate worker permissions.

## What ships

- A full-integration, eight-node brick for small-strain isotropic elasticity on uniform grids. Lumped mass and an explicit staggered update. Bending, torsional and axial excitations.
- An FP64 NumPy reference and a CUDA C++ kernel compiled through NVRTC. The GPU keeps the working state resident between samples.
- A local transactional job queue with priority aging, process locks, bounded foreground workers, request deduplication and explicit interruption recovery.
- Versioned state files, parent receipts, independent energy quadrature, constraint checks, sampled geometric diagnostics and optional CPU replay.
- A portable HTML replay plus command-line, Python, JSON Lines and MCP entry points.

Current limits include a single user, one CUDA device, one rectangular body clamped at one end, a prescribed velocity profile and linear material behavior. There is no contact, damage, arbitrary CAD import, distributed solver or unattended service. No performance claim is made. See [numerical scope](docs/mechanics.md) before interpreting results.

## Validate or extend

```bash
python -m unittest discover -s tests -v
```

CUDA tests require explicit opt-in. See [verification](docs/verification.md). To contribute, start with a reproducible counterexample, a new reference case or a backend that preserves the checkpoint contract. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Credit

Created by **Carxuan1** with AI coding assistance. Please cite the version you used via [CITATION.cff](CITATION.cff). If you publish a new example, a link to the original project helps others retrace it.

Copyright © 2026 Carxuan1. ForkFEM is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). See [NOTICE](NOTICE) for authorship and external components.
