# Ball impact on CPU and CUDA / 落球冲击实测

[中文案例](impact.zh-CN.md) · [English guide](impact.md) · [Paired benchmark / 配对脚本](../examples/impact_pairs.py)

**For this small case, use CPU to obtain every sample.** The full run took 109.90 ms on CPU and 271.28 ms on CUDA by median. In a separate run with an initialized solver and only a final readback inside the timer, CUDA took 20.93 ms against 36.42 ms on CPU. All four pairs agreed on the faster backend in each measurement.

**默认小算例需要逐步时程时，CPU 更快。** 完整运行的 CPU 和 CUDA 中位耗时分别为 109.90 和 271.28 ms，CUDA 耗时约为 CPU 的 2.47 倍。单独测初始化后的推进和末态回传，CPU 为 36.42 ms，CUDA 为 20.93 ms，此时 CUDA 快约 1.74 倍。四对数据在各自计时范围内的快慢顺序一致。

## Timings in ms / 逐对耗时（毫秒）

| Pair / 组 | Order / 顺序 | Full CPU | Full CUDA | Advance + readback CPU | Advance + readback CUDA |
|---|---|---:|---:|---:|---:|
| 1 | CPU → CUDA | 111.5809 | 394.1118 | 37.7378 | 20.3908 |
| 2 | CUDA → CPU | 109.0623 | 270.5379 | 34.9731 | 20.9951 |
| 3 | CPU → CUDA | 108.4397 | 272.0200 | 39.3668 | 21.3231 |
| 4 | CUDA → CPU | 110.7303 | 265.4299 | 35.0926 | 20.8581 |
| **Median / 中位数** | | **109.8963** | **271.2790** | **36.4152** | **20.9266** |

- **Full** measures one `simulate` call. It includes mesh creation, the local slot lock, CUDA context creation, NVRTC compilation, uploads, stepping, 949 synchronized samples with CPU diagnostics, and cleanup. Imports and report file writes are outside the clock. The first device call is retained. There was no warm-up before the first pair.
- **Advance + readback** starts a separate run at first touch. Both backends complete setup and an initial snapshot before the clock starts. The timer covers 948 steps, kernel dispatch on CUDA, and a final synchronized snapshot of both bodies. No intermediate diagnostics are requested. This measure includes host overhead. It does not measure kernel time alone.
- Within a pair, both full runs precede both advance runs. Both sections use the displayed order. Ratios use the medians of the two backends. The workload changes between sections, so their difference cannot isolate the cost of any one operation.

完整运行计入建模、本地槽位锁、CUDA 上下文和编译、上传、时间推进、949 次同步取样与 CPU 诊断及清理。计时不含 Python 导入和报告写盘。第一轮未预热，首次 CUDA 耗时保留。第二种计时从初触状态另起一次求解，先完成初始化与一次同步快照，再计 948 步推进及最终全场同步回传，中间不采样。该数值含主机发起开销，不能当作纯内核耗时。每组先比较两次完整运行，再按相同顺序比较两次推进。倍率取两端中位数之比，不用两种计时的差值推断单项开销。

## Agreement / 数值一致性

CPU is the reference. The table reports the largest difference over all four pairs. The first seven rows use the full histories. The last two use the separate final snapshots. Relative L2 is `‖CUDA − CPU‖₂ / ‖CPU‖₂`. The final-state check floors the denominator at 10⁻¹⁴ in the corresponding SI unit.

以 CPU 为参考，取四组中的最大差异。前七行比较全部 949 个时刻，最后两行比较单独推进后的全场。相对 L2 为差值范数除以 CPU 参考范数。末态检查的分母下限为相应国际单位下的 10⁻¹⁴。

| Quantity / 量 | Relative L2 / 相对 L2 | Max absolute difference / 最大绝对差 |
|---|---:|---:|
| Contact force / 接触力 | 2.978e-15 | 2.132e-13 N |
| Plate center / 板中心位移 | 3.438e-15 | 7.656e-21 m |
| Ball displacement / 球位移 | 6.171e-16 | 5.506e-21 m |
| Ball speed (signed) / 球竖向速度 | 8.804e-16 | 1.943e-16 m/s |
| Total energy / 总能量 | 8.842e-15 | 5.191e-18 J |
| Strain energy / 应变能 | 3.005e-14 | 5.231e-18 J |
| Support force / 支承反力 | 2.074e-14 | 5.784e-12 N |
| Final plate displacement field / 末态板位移场 | 7.733e-15 | 1.313e-20 m |
| Final plate half-step velocity field / 末态板半步速度场 | 2.009e-13 | 4.836e-15 m/s |

Both backends recorded a peak force of **63.14042347 N**, peak absolute top-center motion of **1.590520898 µm**, first separation at **127.8481013 µs** and a final ball velocity of **+0.080000753 m/s** to the digits shown. Across all 12 channels the largest relative L2 difference was 3.005 × 10⁻¹⁴. Peak force and peak center motion differed by 3.33 × 10⁻¹⁶ and 2.22 × 10⁻¹⁵ in relative terms. Maximum relative energy drift was 2.385 × 10⁻⁵ on each backend.

两端的接触力峰值、板中心位移绝对峰值、首次分离时刻和球末速度在所列精度下一致。12 条时程中最大相对 L2 差为 3.005 × 10⁻¹⁴，来自应变能。两端各自的最大相对能量漂移均约为 2.385 × 10⁻⁵。后者反映各自随时间的能量变化，与双后端差异是两个指标。

The [device test](../tests/test_impact_cuda.py) passed for odd and even in-plane meshes, sampled full fields, bytewise CUDA restart and detection of excessive compression between samples. These checks address numerical agreement on a synthetic elastic problem. The [mesh sensitivity](impact.md#reproduce-the-numerical-checks) and lack of experimental validation still apply.

另行通过[真机测试](../tests/test_impact_cuda.py)，覆盖面内奇偶网格、采样全场、CUDA 断点重启逐字节一致性与步间压入超限检测。该案例仍有[网格敏感性](impact.zh-CN.md#复核数值)，没有实验验证。不能据此推断更大模型的加速倍数。

## Reproduction / 复现

- [Solver revision / 求解器版本](https://github.com/Carxuan1/ForkFEM/commit/5b8495645e5b1a144b246ae30bd0684f9ed73d33) · default `Impact()` · 9 × 9 × 2 Hex8 · 300 plate nodes · FP64 · Δt = 0.3164556962 µs · 300 µs · stride 1.
- Windows x64 · AMD Ryzen 7 9800X3D · GeForce RTX 5070 Ti · NVIDIA driver 595.79 · NVRTC 12.4 · PTX target `compute_90` · device capability 12.0 · Python 3.12.14 · NumPy 2.3.5.
- One process, one CPU compute thread, exclusive scheduled slot. The entire four-pair command took 2.51 s including startup and checks. Five host samples found no other compute worker. Light display and system copy activity was visible. Sampling cannot rule out brief activity. GPU temperature was 39 °C at both boundaries, with power readings of 28.52 and 55.08 W. These are boundary readings only.

同一进程内交替测量，CPU 数值库限制为单线程。独占调度时段内，完整四组命令含启动和检查共用时 2.51 s。五次主机采样未检出其他计算任务，可见少量桌面图形与系统复制活动，间歇采样可能遗漏短时活动。温度和功率仅记录开始与结束时的读数。

From an installed checkout on a reserved GPU, use PowerShell. The [script](../examples/impact_pairs.py) returns seconds in JSON, per-pair summaries, errors and device information. The example requires explicit device opt-in.

在已安装依赖的仓库根目录、取得显卡使用时段后，用 PowerShell 运行。脚本输出每组秒数、摘要、误差和设备信息。下列测试仅启用落球相关的真机检查。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
python -m examples.impact_pairs --cuda --repeat 4
$env:FORKFEM_TEST_CUDA = "1"
python -m unittest discover -s tests -p test_impact_cuda.py -v
Remove-Item Env:FORKFEM_TEST_CUDA
```
