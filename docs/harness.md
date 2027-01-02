# Harness and local Qwen

[中文操作指南](#中文操作指南) · [Back to the project](../README.md)

## Use the queue

After `python -m pip install .`, start the dashboard from a working directory you trust. It serves its own HTML, JavaScript, styles and sample recording. Only Python and NumPy are required. No external web assets, model downloads or background workers are started.

```bash
python -m forkfem harness --root trial --manage --qwen
```

Open [127.0.0.1:8789](http://127.0.0.1:8789/#en) and stop with Ctrl+C. Choose a different local port with `--port 8790`. A port of zero selects an available port. The command prints the URL.

1. Inspect the three recorded paths. These samples come from the public [replay](index.html). They have no native state arrays. To fork, use a saved native job.
2. Add a bending job named `first` with 160 steps and stride 16. Preview the time step and state budget before submitting. A request key is unique within a queue. Reusing the key with identical settings returns the same ID.
3. Run the first command below in a second terminal. Select the completed row. Fork twice with distinct keys, 640 steps, stride 16 and velocity increments of −0.2 and +0.2 m/s. Run the second command after both are queued. A worker claims by priority and waiting time. Use a fresh directory for this exercise.
4. Select one completed branch, choose its sibling, then **Compare branches**. Only children of the same verified parent with matching models, backend and sample grid qualify. The comparison minimizes the sampled absolute sensor peak. **Review and plot** checks one stored segment. These actions never replay a solver.

```bash
python -m forkfem worker --root trial --limit 1
python -m forkfem worker --root trial --limit 2
```

A held job can return to the queue. A running job may pause at the next sample. A paused segment stays sealed. Use a zero increment to continue from its checkpoint. A crash leaves an interrupted job once the operator runs `recover`. Check [queue semantics](architecture.md) for limits.

| Option | What it enables |
|---|---|
| No flags | Read-only view of `.forkfem`, recorded example, plan and payload preview |
| `--manage` | Submit, hold, release, request pause, cancel queued jobs and fork verified records |
| `--backend cuda` | Manage CUDA jobs. Use the same flag for the worker and check GPU availability first. |
| `--root PATH` | Inspect one trusted local queue, including a previous demo directory |
| `--qwen` | Permit an explicit request to local Ollama after preview |
| `--model qwen3.5:4b` | Select an installed local model in the allowed Qwen3.5 list |
| `--ollama-port 11434` | Set the local inference port. The host stays fixed at 127.0.0.1. |

## Inspect an impact report

Run `python -m forkfem impact --root trial` separately, then select **Ball impact**. The report picker lists completed local reports, newest first. Switch quantities, export all columns or preview a local model request. Use `python -m forkfem qwen --root trial --impact REPORT_ID` to preview from the terminal. The [impact guide](impact.md) covers the physical assumptions and optional analysis. These reports cannot be forked.

## Inspect the model request

Install [Ollama](https://ollama.com/) separately and make a [Qwen3.5 model](https://ollama.com/library/qwen3.5:9b) available on that computer. If downloads are allowed, `ollama pull qwen3.5:9b` fetches the optional weights. Confirm the model name with `ollama list`. In an offline environment, provision the model in advance. No weights are part of this repository.

```bash
python -m forkfem qwen
python -m forkfem qwen --send
python examples/local_qwen.py --lang zh
```

The first command prints the request for the recording. The second sends it. To use your queue, supply `--root trial` and one full job ID or two full sibling IDs as positional arguments. Find IDs under **Job ID, parameters and provenance**. A two-job request labels the supplied IDs A and B in that order. These labels are local to the comparison.

The [example](../examples/local_qwen.py) and dashboard use the [Ollama chat API](https://docs.ollama.com/api/chat). A request contains fixed instructions and a small JSON summary of mode, backend, sample window, velocity intervention, displacement and numerical checks. It excludes file paths, names, job IDs, model definitions, logs and state arrays. The dashboard checks that the request still matches the preview. New records require a fresh preview. A reply is rendered as plain text. It never executes commands, edits jobs, modifies verification results or establishes physical validity.

## Deployment boundary

Use only a trusted single-user computer and trusted local directories. This loopback service has no multi-user authentication. Keep it off public interfaces and do not proxy it to a network. Another process on this computer could make requests. Verify that your local inference server uses local weights, handles logs appropriately and has enough memory. ForkFEM does not schedule Ollama or arbitrate between it and a GPU worker. Run them separately on constrained hardware.

If the server is down, inspect the URL printed at startup. If the queue is empty, check the exact working directory and `--root`. If the chat API returns 404, check that the requested model exists locally. With inference disabled, previews still work. There is no cloud fallback.

## 中文操作指南

在已安装 ForkFEM 的目录执行以下命令。网页只监听本机，不会自动启动求解或加载模型。

```bash
python -m forkfem harness --root trial --manage --qwen
```

打开[本机工作台](http://127.0.0.1:8789/#zh)。端口被占用时加 `--port 8790`，按 Ctrl+C 退出。去掉 `--manage` 使队列只读，去掉 `--qwen` 只保留请求预览。已有 demo 目录可直接作为 `--root`。所有终端都要指向同一目录。

1. 首屏三条曲线来自已保存的公开算例。可以导出 CSV、查看第 160 步前后的位移，也可直接预览 Qwen 请求。记录中没有可继续求解的完整场。
2. 用新目录练习时，先加入一个 160 步、间隔 16 步的弯曲任务。在第二个终端运行 `python -m forkfem worker --root trial --limit 1`。同一任务名和相同参数重复提交只会得到原编号。
3. 选中已完成的任务，创建两个名称不同的分支。各续算 640 步，采样间隔 16，速度增量分别填 −0.2 与 0.2 m/s。再执行 `python -m forkfem worker --root trial --limit 2`。两条分支都完成后，选中其中一条，选择另一条并点「比较分支」。对比依据是采样位移绝对峰值，可能遗漏采样点之间的极值。
4. 排队任务可以暂挂、放回或取消。运行中的任务可申请在下一次采样时暂停。暂停后可创建速度增量为零的分支继续计算。崩溃后的 `recover` 只标记中断。若要管理 CUDA 队列，网页和工作进程都需要加 `--backend cuda`。
5. 在本机独立配置 [Ollama](https://ollama.com/) 与 [Qwen3.5 9B](https://ollama.com/library/qwen3.5:9b)，用 `ollama list` 确认模型。联网且允许下载时可运行 `ollama pull qwen3.5:9b`。离线机器需提前准备权重。已安装较小模型时可以加 `--model qwen3.5:4b` 等参数。页面先显示实际请求，点「发送给本机 Qwen」才会调用本机服务。模型只能解读指标，不能执行指令。
6. 命令行也可以直接试用。运行 `python -m forkfem qwen --lang zh` 预览已有算例，加 `--send` 调用本机模型。附加 `--root trial` 和一个完整任务编号可解读单次结果，两个同源分支编号可对比。模型里的 A、B 分别按输入顺序编号。

单独运行 `python -m forkfem impact --root trial`，再点「落球冲击」读取新报告。可切换曲线、导出 CSV、预览模型请求。终端预览用 `python -m forkfem qwen --root trial --impact REPORT_ID --lang zh`。报告不支持断点派生。详见[落球案例指南](impact.zh-CN.md)。

请在可信的单用户电脑上运行，不要将此端口转发到局域网或公网。确认本机推理服务只使用本地模型，并检查日志策略。ForkFEM 不会代替你调度 Ollama。显存有限时请让 GPU 求解和推理错峰进行。
