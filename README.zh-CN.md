# ForkFEM

**一次有限元计算跑到第 160 步，接下来有三种选择。ForkFEM 可以从同一断点分别续算，在网页里比较结果，再让本地 Qwen 帮你读懂差异。**

[English](README.md) · [金属板落球冲击](docs/impact.zh-CN.md) · [通用算子](docs/operators.md) · [力学原理](docs/mechanics.md) · [Agent 接口](docs/agents.md) · [调度架构](docs/architecture.md) · [验证记录](docs/verification.md)

![ForkFEM Harness 的本机任务队列与已保存的三条分支](docs/harness-zh.png)

作者 **Carxuan1**。上图左侧是已运行的 CPU 示例队列，右侧是随包提供的 CUDA 算例记录。新建队列初始为空。下载仓库后也可直接双击 [docs/index.html](docs/index.html)，离线查看三维回放和操作记录。

## 先打开 Harness

在 Python 3.11 或更高版本的虚拟环境中，进入仓库根目录执行

```bash
python -m pip install .
python -m forkfem harness --manage
```

打开 [本机工作台](http://127.0.0.1:8789/#zh)。可以先拖动时间轴、导出 CSV，或点「本地 Qwen 分析」查看请求。无需显卡和模型。去掉 `--manage` 后队列只读。

要用自己的数据，点「新建任务」再「加入队列」。在同一目录的第二个终端执行 `python -m forkfem worker --limit 1`。完成后从父任务创建分支，比较相同采样区间的两次续算。网页不会自动启动求解。

如果本机已配置 Ollama 和 [Qwen3.5 9B](https://ollama.com/library/qwen3.5:9b)，停止原网页服务后执行

```bash
python -m forkfem harness --manage --qwen
```

先预览，再点「发送给本机 Qwen」。仅传入固定指令和筛选过的指标。模型没有队列控制权。也可以在终端运行 `python -m forkfem qwen --lang zh` 预览请求，加 `--send` 才会调用本机模型。详见[中文操作指南](docs/harness.md#中文操作指南)与 [Python 示例](examples/local_qwen.py)。

## 金属板落球冲击

安装后在同一目录运行 `python -m forkfem impact`。打开输出目录中的 `plot.svg`，或在 Harness 点「落球冲击」，可查看接触力、板中心位移、球的回弹与能量变化，导出 SI 制时程或预览本机 Qwen 分析。默认用 CPU 前台计算，无需启动队列工作进程。

[CPU 与 CUDA 实测](docs/impact-benchmark.md)给出了四组交替计时。默认网格保存 949 个采样点时 CPU 更快，只测时间推进与末态回传时 CUDA 更快。

[中文案例指南](docs/impact.zh-CN.md)给出初速与落高输入、网格敏感性、步长细化、100 工况清单和可选 CUDA 对照。[算子索引](docs/operators.md)列出可复用的 Hex8、材料坐标、弹性、内力装配、接触及守恒检查入口。案例采用合成输入，未经实验验证。

## 做仿真时的三个问题

- **算例多了，怎样追踪每条曲线的来源？** 每个任务保留模型输入、运行状态、断点来源和干预记录。调度器管理本机队列、CPU 并发和单卡 GPU 占用。
- **网格细了，哪些计算可以复用？** CUDA 求解器在采样之间把状态保存在显存里。从同一断点试不同动作时，分支前的计算可以共用。NumPy 后端可独立重放分支。
- **数据不能出内网，Agent 能做什么？** MCP 通过标准输入输出通信，默认提供 5 个只读工具。改动队列和执行计算分别授权。数据需要留在本地时，客户端和模型也应采用本地部署。演示使用规则控制器，未内置模型。

## 生成自己的三维回放

![悬臂梁三条分支与测点时程](docs/preview-zh.png)

```bash
python -m forkfem demo
```

命令结束后打开输出中的 `runs/<新编号>/index.html`。CPU 版本只依赖 NumPy。示例用一个可读的规则控制器，不需要大模型账号、显卡或商业求解器。

如果安装了 NVIDIA 驱动和带 NVRTC 的 CUDA Toolkit，可以指定 GPU。请求失败会明确报错，不会改用 CPU 冒充 GPU 运行。

```bash
python -m forkfem demo --backend cuda
python -m forkfem demo --mode twist
python -m forkfem demo --mode axial
```

## 一根梁，三种选择

梁已经开始振动。第 160 步，控制器通过 Agent 接口请求暂停，保存位移场和半步速度场。随后将居中速度按质量投影到初始激励振型，得到一个有符号的速度分量。这个时刻之后可以有不同的动作。

| 分支 | 对速度场做一次干预 | 自由端采样位移绝对峰值 |
|---|---|---:|
| A | 减去投影分量 | 0.127 mm |
| B | 保持原状态 | 0.298 mm |
| C | 加上投影分量 | 0.553 mm |

数值来自本仓库默认弯曲算例，统计区间为第 160 到第 2400 步，间隔 16 步。每个采样时刻先取自由端截面节点的平均 z 位移，再比较绝对值。离散采样可能漏掉真实极值。控制器只在 A、C 中选择，并用 CPU 分别重放这两条路径。

B 用来检查重启。我们另外从零连续计算一次。两种运行在共同采样点保存的全场位移和半步速度必须逐字节一致，演示才能完成。

**运行成功、记录完整、数值检查通过、实物验证是不同的判断。** 当前算例未经实物验证，不作为训练数据或工程设计依据。

## 让自己的 Agent 接进来

| 目的 | 命令 |
|---|---|
| 只预览网格、步长和存储预算 | `python -m forkfem call plan` |
| 用标准输入输出提供只读 MCP 工具 | `python -m forkfem agent --mcp` |
| 用 JSON Lines 允许提交、暂停和派生任务 | `python -m forkfem agent --execute` |
| 执行最多 3 个排队的 CPU 任务 | `python -m forkfem worker --limit 3` |
| 查看完整 12 个工具的参数定义 | `python -m forkfem tools --execute --drive` |

默认只读。加 `--execute` 允许改动队列，另加 `--drive` 才允许执行任务和 CPU 重放。在独立可信的目录中开启这些权限。接入示例见 [MCP 客户端](examples/mcp_client.py) 和 [Python 暂停与分支](examples/queue_and_fork.py)。

## 平台范围

- **求解**　规则网格上的三维八节点实体，八点全积分，集中质量，显式交错时间积分。支持弯曲、扭转及轴向激励。
- **设备**　双精度 NumPy 参考实现和原生 CUDA C++ 内核。GPU 在采样之间保留工作状态。
- **调度**　SQLite 持久队列、本机进程锁、优先级和等待加权、CPU 工作槽、单 GPU 互斥、请求去重、识别中断。已保存且通过数值检查的断点可派生新任务。
- **复核**　断点来源、文件摘要、约束、端点独立能量积分、采样几何检查和 CPU 重放。
- **边界**　断点分支队列支持悬臂梁。独立落球案例支持四边固支板的中心无摩擦法向接触。两者均使用小应变线弹性，面向单机、单用户，尚未覆盖任意几何、损伤、分布式求解或实物标定。

## 参与和引用

```bash
python -m unittest discover -s tests -v
```

默认跳过真机 CUDA 测试。启用方式见[验证记录](docs/verification.md)。欢迎提交能让现有检查误判的小算例，或能保留断点语义的新后端。请先看[贡献说明](CONTRIBUTING.md)。

由 **Carxuan1** 发起，开发中使用了 AI 编程辅助。欢迎通过[引用信息](CITATION.cff)标注使用的版本，分享新算例时也欢迎附上原项目链接。

Copyright © 2026 Carxuan1。项目采用 [GNU 通用公共许可证第 3 版](LICENSE)（仅限第 3 版，`GPL-3.0-only`）。作者及外部依赖说明见 [NOTICE](NOTICE)。
