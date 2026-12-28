# Agents and operators

## Three levels of authority

Use a fresh directory for each trusted user or agent. The queue is local. There is no network listener, background daemon or access-control service. A process with ordinary filesystem access can bypass the tool surface. Treat the host and lab directory as trusted.

| Launch flags on `python -m forkfem agent` | Tools added | What can happen |
|---|---|---|
| Default | `plan`, `list_jobs`, `status`, `review`, `compare` | Read-only, including CPU diagnostics on saved frames |
| `--execute` | `submit`, `fork`, `pause`, `release`, `cancel` | Change this queue. No worker is started by the agent |
| `--execute --drive` | `work`, `replay` | Execute one eligible job, or replay a segment on CPU. Comparison also replays both siblings |

Select a single backend for write operations with `--backend cpu` (default) or `--backend cuda`. A plan may preview either backend. When an agent is allowed to drive a worker, it can process **any eligible job of that backend in the selected queue**. Only grant that permission on a dedicated queue. There is a per-segment limit but no cumulative spending limit.

## MCP stdio

Install ForkFEM in a virtual environment first. Use your client's stdio configuration with the absolute path to its Python executable. The example below starts a read-only session. Replace the two example paths. On Windows the interpreter is typically under `Scripts/python.exe`.

```json
{
  "mcpServers": {
    "forkfem": {
      "command": "/absolute/path/to/venv/bin/python",
      "args": ["-m", "forkfem", "agent", "--mcp", "--root", "/absolute/path/to/new-lab"]
    }
  }
}
```

To allow direct CPU trials, append `"--execute", "--drive"` inside `args`. A separate process can issue a pause while a worker is running. Each session processes requests sequentially. The implementation targets the [MCP 2025-06-18 lifecycle](https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle) and [stdio transport](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports). It implements initialization, ping, tool discovery and tool calls. It does not provide HTTP, prompts, resources or background tasks.

Try this instruction after enabling direct CPU trials in an empty queue.

> Plan a bending case for 160 steps and save every 16 steps. Submit it with a unique key and work once. Read its projection_m_s from review. From its checkpoint, branch into two 640-step continuations using the negative and positive projection as kick_m_s. Work twice, review both jobs and compare their sampled tip peaks. Report the limits of the numerical evidence. Stop on any failed check.

To test the endpoint without a language model, the optional [client script](../examples/mcp_client.py) opens its own temporary queue. Run it from a checkout in the same environment.

```bash
python -m pip install "mcp>=1.20,<2"
python examples/mcp_client.py
```

## JSON Lines and CLI

```bash
python -m forkfem agent --root trial --execute --drive
```

Send one UTF-8 JSON object per line, up to 64 KiB including the line ending. These three lines can be pasted into stdin in order.

```jsonl
{"id":1,"op":"plan","args":{"model":{"mode":"bend"},"steps":160,"stride":16}}
{"id":2,"op":"submit","args":{"key":"bend-1","steps":160,"stride":16}}
{"id":3,"op":"work"}
```

Use the returned job ID for `{"id":4,"op":"review","args":{"id":"<job-id>"}}`. The outer ID correlates messages. The inner ID identifies an experiment. The `key` deduplicates submissions inside a queue. Reusing the same key with different input fails. A successful call only means the tool ran. Inspect `status`, `record`, `numerics` and `physics` separately.

For one-shot commands, `call` accepts a JSON object as its second positional argument or `-` to read the object from stdin. A worker without jobs exits. It does not poll or schedule more work.

```bash
python -m forkfem tools --execute --drive
python -m forkfem call plan --root trial
python -m forkfem worker --root trial --backend cpu --limit 3
python -m forkfem call list_jobs --root trial
```

## Request shapes

| Tool | Inputs | Important detail |
|---|---|---|
| `plan`, `submit` | Optional `model`, `steps`, `stride`, `priority`, `backend` | `submit` also requires a request `key` |
| `fork` | `parent`, `key`, optional `steps`, `stride`, `priority`, `kick_m_s` | Inherits the complete model, solver and time step. Defaults to a zero kick |
| `list_jobs`, `work` | None | Last 50 jobs or one bounded worker claim |
| `status`, `pause`, `release`, `cancel`, `review`, `replay` | `id` | IDs are 32 lowercase hex characters |
| `compare` | `left`, `right` | Two completed siblings with matching sampling windows and intact ancestry |

Read [model.py](../forkfem/model.py) for exact SI input ranges. An invalid request fails before submission. Use `plan` to inspect time step and state storage. Planning does not probe hardware. A queued job can be held then released. A running job pauses at a sample boundary unless it finishes first. A paused experiment remains sealed. Continue it with `fork` and zero kick for the desired number of additional steps.

## 中文速查

默认只读。加 `--execute` 允许修改队列，再加 `--drive` 允许推进一个任务、重放及带 CPU 复核的比较。允许执行时请使用独立空目录。工具端不接收任意命令、代码或输出路径。单个连接串行处理请求，若要在运行中暂停，请另开一个指向相同目录的控制连接。处于 `HELD` 的排队任务用 `release` 恢复，已经落盘的 `PAUSED` 记录用 `fork` 派生新任务。
