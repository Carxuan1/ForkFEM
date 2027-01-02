# ForkFEM

**Pause a 3D finite element simulation, fork the same checkpoint and compare the outcomes. Track the queue in a browser and ask a local Qwen model to explain the measurements.**

[简体中文](README.zh-CN.md) · [Ball impact](docs/impact.md) · [Operators](docs/operators.md) · [Mechanics](docs/mechanics.md) · [Agent tools](docs/agents.md) · [Architecture](docs/architecture.md) · [Tests](docs/verification.md)

![ForkFEM Harness with a local job queue and three recorded branches](docs/harness.png)

By **Carxuan1**. The screenshot shows a populated CPU demo queue alongside the bundled CUDA recording. A new queue starts empty. To explore the 3D replay offline, download this repository and open [docs/index.html](docs/index.html) locally.

## Open Harness

From the checkout in a Python 3.11+ virtual environment, run

```bash
python -m pip install .
python -m forkfem harness --manage
```

Open the [local dashboard](http://127.0.0.1:8789/#en). Explore the included time series, export CSV or preview a Qwen request without a GPU or model. Omit `--manage` for a read-only queue.

To try your own job, choose **New job** and **Add to queue**. In another terminal in the same directory, run `python -m forkfem worker --limit 1`. Then open the completed job, fork it twice and compare the completed branches on the same sample grid. The dashboard never starts a worker.

If Ollama and [Qwen3.5 9B](https://ollama.com/library/qwen3.5:9b) are installed locally, stop the first dashboard and run

```bash
python -m forkfem harness --manage --qwen
```

Choose **Local Qwen**, review the measurements and click **Send to local Qwen**. The model receives only fixed instructions and selected metrics. It has no queue access. For a terminal preview run `python -m forkfem qwen`. Add `--send` to contact Ollama. See the [Harness guide](docs/harness.md) and [Python example](examples/local_qwen.py).

## Drop a rigid sphere onto a metal plate

After installation, run `python -m forkfem impact` in the same working directory. Open the printed folder's `plot.svg` or choose **Ball impact** in Harness. Inspect force, center displacement, rebound and energy. Export the SI histories or preview a local Qwen analysis. The default case runs on CPU and needs no worker.

See the [paired CPU/CUDA measurements](docs/impact-benchmark.md) for four alternating pairs on the default mesh. CPU was faster with all 949 samples. CUDA was faster for stepping with only a final readback.

The [bilingual guide](docs/impact.md) covers height or speed input, mesh sensitivity, time refinement, a 100-case manifest and optional CUDA comparisons. See the [operator index](docs/operators.md) for reusable Hex8, material frame, elasticity, assembly, contact and balance functions. The example uses synthetic inputs and has no experimental validation.

## Three questions behind ForkFEM

- **Which run produced this curve?** Each job records the model, status, checkpoint lineage and intervention. The scheduler manages a local queue, CPU slots and one GPU slot.
- **What needs to be computed again?** The CUDA backend keeps state on the device between samples. Branches reuse the same checkpoint until their actions diverge. The NumPy backend can independently replay saved segments.
- **What can an agent inspect locally?** The MCP server uses standard input and output. It starts with five read-only tools. Queue changes and execution require separate permissions. Choose a local client and model if your data must stay on your machine. The demo uses a deterministic controller and includes no model.

## Generate your own 3D replay

![A three-dimensional cantilever in three recorded branches with their signed tip-displacement histories.](docs/preview.png)

```bash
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
- A transactional local queue with priority aging, process locks, bounded workers, request deduplication and orphan detection. Continue from a verified checkpoint by forking a new job.
- Versioned state files, parent receipts, independent energy quadrature, constraint checks, sampled geometric diagnostics and optional CPU replay.
- A portable HTML replay plus command-line, Python, JSON Lines and MCP entry points.

The forkable queue supports a [cantilever](docs/mechanics.md) with prescribed initial motion. The separate [impact example](docs/impact.md) supports central frictionless normal contact on a four-edge-clamped plate. Both use small-strain elasticity. Current limits include a single user, one CUDA device, no arbitrary CAD import, damage, distributed solver or unattended service.

## Validate or extend

```bash
python -m unittest discover -s tests -v
```

CUDA tests require explicit opt-in. See [verification](docs/verification.md). To contribute, start with a reproducible counterexample, a new reference case or a backend that preserves the checkpoint contract. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Credit

Created by **Carxuan1** with AI coding assistance. Please cite the version you used via [CITATION.cff](CITATION.cff). If you publish a new example, a link to the original project helps others retrace it.

Copyright © 2026 Carxuan1. ForkFEM is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). See [NOTICE](NOTICE) for authorship and external components.
