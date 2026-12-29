# How the platform fits together

```text
Python Lab     JSON Lines     MCP stdio     Harness UI
     │              └── Tools ───┴──────────────┘
     └───────────┬─────┘
                 ▼
        plan / submit / fork ──────────────┐
                 │                         │
          SQLite job queue            record review
                 │                         ▲
       CPU slot or CUDA slot               │
                 ▼                         │
       leased foreground worker ── saved frames + receipt
          │                │
    NumPy reference   CUDA C++ / NVRTC
```

## Decision 001 · A branch is a new experiment

An operator may hold a queued job or ask a running job to stop at its next sample. A pause is written as a finished segment. On a new branch, geometry, material, time step, excitation profile and backend stay fixed. A caller may change the duration, recording interval, priority and one additive velocity intervention at the fork. A zero kick resumes the state. The original job and its arrays stay untouched.

A new job references a specific parent ID and receipt. The reviewer walks the ancestor chain and checks the first child frame against the final parent frame after the declared intervention. Histories have at most 16 fork levels. The cost is additional file I/O. The benefit is that every new trajectory retains an inspectable origin.

## Decision 002 · The queue chooses a worker slot before CUDA opens

The SQLite queue uses short write transactions. Workers claim the highest priority eligible job of their selected backend. A priority of 9 beats 0. Waiting adds one point per minute and ties break by insertion order. Aging uses wall-clock time, including time on hold. Ordering applies within one queue. There is no global fairness guarantee across queues.

A lock in the per-user pool holds a worker slot through computation, diagnostics and record publication. A separate job marker distinguishes live work from a crashed worker. A second worker that finds a busy slot returns without dequeuing that job. CPU and CUDA have different slots. This is cooperative admission for ForkFEM processes, not hardware isolation or a multi-user quota.

| Setting | Default | Operator responsibility |
|---|---|---|
| `FORKFEM_POOL` | `~/.forkfem-pool` | Share one local path among cooperating processes on this host |
| `FORKFEM_CPU_SLOTS` | 1 | Pick the same value on all workers, at most the smaller of 32 and logical CPU count |
| GPU | One lock for device 0 | Coordinate with other software and budget for the host thread separately |
| Job | 65,536 cells, 20,000 steps and 40 million cell-steps maximum | Any lower combined limit wins |
| Output | At most 257 samples and 64 MiB of state per segment | Include separate disk space for logs and multiple jobs |

The worker checks disk space, but the operator must budget RAM, device memory, external jobs and native library threads. A CPU slot is one job, not an operating-system core limit. Set BLAS thread counts explicitly on shared machines. Different CUDA visibility masks, user accounts or separate lock pools can defeat coordination. Use an outer scheduler on shared research hardware. Never point a worker at untrusted files or a network filesystem.

## Decision 003 · Keep records separate from decisions

```text
QUEUED ─── HELD                 (release returns to QUEUED)
   │   └── CANCELLED            (before execution only)
   ▼
RUNNING ── PAUSING ── PAUSED   (resume by creating a child)
   ├────── COMPLETED            (may win a race with a pause at the last step)
   ├────── REJECTED             (saved for diagnosis only)
   ├────── FAILED               (exception)
   └────── INTERRUPTED          (owner gone, explicit recovery)
```

After an abnormal exit, `python -m forkfem recover --root trial` checks OS lock ownership, marks orphaned active jobs interrupted and leaves their artifacts alone. It never kills a process, removes an active lock or relaunches a job. A crash can leave an unpublished directory. Only records with a receipt in the queue are readable.

Each `<job>/states.npy` has shape `[samples, 2, nodes, 3]` in native FP64. The two arrays are displacement and incoming half velocity. Node order is x, y, z with z fastest. `record.json` stores the exact model, boundaries implied by the solver version, parent receipt, sampling steps, source fingerprint, device information, status, metrics and state digest. The job database holds the digest of that JSON record. A source mismatch refuses replay. Retain the checkout and runtime environment used to produce the job.

The hash covers the numerical, record and scheduling modules. It is not a signature, snapshot of the whole environment or defense against malicious alteration of both database and files. `review` verifies records and recomputes diagnostics. `replay` additionally reconstructs one segment on CPU and compares every saved displacement and half velocity. Numerical eligibility does not imply physical validity.

## Decision 004 · Separate the dashboard, worker and model

The [local Harness](harness.md) reads the same SQLite queue as the CLI. Its management mode uses the operator's selected backend and the same bounded tool calls. A worker runs in another terminal. HTTP never exposes execution, replay, arbitrary paths or custom commands. The server binds to IPv4 loopback, validates the Host and browser Origin, and serves three fixed assets. Local processes belong to the trust boundary.

The recorded chart is a projection of the bundled demonstration, separate from live jobs. Review of a local job starts from the original state files and rechecks the parent chain. The optional model sees a fixed summary. The dashboard compares a digest of the exact outgoing request with the preview before sending. This protects against stale measurements. It is not authentication. The model has no execution tools.

## Extension contract

A backend must implement the context-manager lifecycle, `advance(steps)`, `snapshot()` and device metadata. It must start from a copy of the incoming state, return an independent FP64 state at a sample point and release resources on exceptions. Adding a backend also requires extending the backend allowlist, slot mapping, source fingerprint, controls and negative tests. The two built-in backends are deliberately explicit. Untrusted code cannot register a solver through a tool call.

## Related projects

[AgentFEM](https://github.com/haoming-luo/agentfem) describes an AI-native finite element workflow. [cae-lanes](https://github.com/Amano-Tooko/cae-lanes) focuses on simulation and numerical verification for agents. [MOOSE](https://mooseframework.inl.gov/source/outputs/Checkpoint.html) documents full-state checkpoint and recovery. ForkFEM explores a specific experiment in which a controller can compare alternative continuations and test an unforced branch against a continuous calculation. These are useful points of reference, with no affiliation or bundled third-party solver.
