# ForkFEM operators / 通用算子

The baseline is [95c3264](https://github.com/Carxuan1/ForkFEM/tree/95c3264).
“Existing” means present in that revision. “New” identifies additions here.
The general Hex8 routines are NumPy references. The time steppers use a
precomputed stiffness matrix for identical rectangular cells.

下表以公开版本 [95c3264](https://github.com/Carxuan1/ForkFEM/tree/95c3264) 为基线。
通用 Hex8 算子用 NumPy 实现。时间推进器针对均匀长方体网格复用单元刚度矩阵。

[Impact example](impact.md) · [落球冲击案例](impact.zh-CN.md) · [Beam mechanics / 悬臂梁原理](mechanics.md)

## Existing / 原有

| Entry / 入口 | Scope / 适用范围 | Execution / 执行位置 |
|---|---|---|
| [model.py](../forkfem/model.py) · `CORNERS`, `SIGNS`, `GAUSS`, `gradients`, `element` | Rectangular Hex8, 2 × 2 × 2 quadrature and isotropic stiffness / 长方体单元、八点全积分、各向同性刚度 | CPU setup / CPU 预计算 |
| `Mesh` · `conn`, `mass`, `inv`, `dt`, `force` | Uniform grid, equal mass shares, fixed nodes, step bound and assembled Ku / 均匀网格、等分集中质量、固定节点、步长上界和内力装配 | CPU, with Ku also in [step.cu](../forkfem/step.cu) / CUDA 核也计算 Ku |
| `CPU.advance`, [CUDA.advance](../forkfem/cuda.py) | Leapfrog with incoming half-step velocities / 交错半步速度的显式推进 | CPU and CUDA / 双后端 |
| [evidence.verify](../forkfem/evidence.py) | Beam records only. Discrete free-vibration energy, corner geometry and optional replay / 仅悬臂梁记录，检查自由振动离散能量、角点几何，可选重算 | CPU |

## New / 新增

All [operators.py](../forkfem/operators.py) functions below run on CPU.
Use SI units and the corner order `4*x + 2*y + z` for binary local coordinates.
Both six-component vectors use `xx, yy, zz, xy, yz, zx`. Only strain doubles the shear components.

以下通用算子均在 CPU 执行。采用国际单位制，局部角点按取值为 0 或 1 的坐标编号
`4*x + 2*y + z`。应力、应变均按 `xx, yy, zz, xy, yz, zx` 排列，仅应变使用工程剪切分量。

| Entry / 入口 | Scope / 适用范围 |
|---|---|
| `shape`, `mapping`, `quadrature` | Trilinear shape values and derivatives, physical mapping, gradients and Gauss volumes / 三线性形函数及导数、几何映射、空间梯度和高斯积分体积 |
| `strain`, `isotropic`, `stress` | Small strain and linear elasticity with isotropic or supplied symmetric positive-definite 6 × 6 stiffness / 小应变线弹性，支持各向同性或指定对称正定刚度矩阵 |
| `material_frame`, `rotate_vector`, `rotate_tensor` | Right-handed material axes as columns, vector and second-order tensor transforms / 右手材料基按列存放，支持向量与二阶张量双向变换 |
| `internal_force`, `assemble`, `lumped_mass` | Integrate stresses, scatter nodal forces and row-sum masses with scalar or per-cell density / 应力积分、节点内力装配、按行求和集中质量，支持逐单元密度 |
| `reactions`, `momentum`, `kinetic_energy`, `strain_energy` | Stationary support force on the body, linear momentum, kinetic and elastic energies / 固定支承对物体的反力、线动量、动能和弹性应变能 |
| `mesh_quality` | Sample corner and Gauss Jacobians, reject nonpositive determinants and report distortion / 检查角点和高斯点，拒绝非正雅可比行列式并报告畸变指标。Sampling cannot certify the full cell / 采样不能保证单元内部处处有效 |

### Impact only / 冲击模型专用

[impact.py](../forkfem/impact.py) combines `top_center`, `hertz_contact`,
`ImpactMesh.external` and `rigid_step` for frictionless central normal contact.
`ImpactCPU.advance` and [ImpactCUDA.advance](../forkfem/impact_cuda.py)
advance both bodies. The [contact kernel](../forkfem/impact.cu) updates the
sphere and applies the opposite impulse to the plate before the existing plate kernel.
`sample` and `summarize` measure the synchronized histories on CPU.

该案例仅模拟无摩擦、中心法向冲击。新增双线性插值、单边赫兹接触、节点力分配与球的单自由度更新。
CUDA 先更新球并向板施加反向冲量，再调用原有板单元推进核。两种后端均由 CPU 对齐采样时刻并汇总时程。

## Check the same displacement two ways / 用同一位移场交叉核验

Run in Python from the checkout with NumPy installed. Compare direct stress integration
against the uniform-grid stiffness action, then check elastic energy and mass.

在已安装 NumPy 的仓库根目录启动 Python，比较直接应力积分和均匀网格刚度法的内力，再核验应变能和质量。

```python
import numpy as np
from forkfem import operators as op
from forkfem.model import Mesh, Model

model = Model(cells=(3, 2, 2))
mesh = Mesh(model)
xyz, conn = mesh.xyz, mesh.conn
u = np.random.default_rng(42).normal(size=xyz.shape) * 1e-5
u[mesh.fixed] = 0

print(op.mesh_quality(xyz, conn))
_, grad, dv = op.quadrature(xyz[conn])
eps = op.strain(u[conn], grad)
sig = op.stress(eps, op.isotropic(model.young_pa, model.poisson))
f = op.assemble(conn, op.internal_force(sig, grad, dv), len(xyz))
ku = mesh.force(u)
np.testing.assert_allclose(f, ku, rtol=1e-12, atol=1e-9)
np.testing.assert_allclose(op.strain_energy(eps, sig, dv), 0.5 * np.sum(u * ku))
np.testing.assert_allclose(op.lumped_mass(xyz, conn, model.density_kg_m3), mesh.mass)
print("Relative force error", np.linalg.norm(f - ku) / np.linalg.norm(ku))
```

## Tests / 测试

```bash
python -m unittest discover -s tests -p "test_operators.py" -v
python -m unittest discover -s tests -p "test_impact*.py" -v
```

[Operator tests](../tests/test_operators.py) include distorted-cell virtual work,
rotated elasticity and a corner inversion missed by Gauss sampling.
[Impact tests](../tests/test_impact.py) cover action and reaction, rebound and time refinement.
The two CUDA kernels compiled offline with NVRTC 12.4 for `compute_80`.
The [impact device tests](../tests/test_impact_cuda.py) passed on a GeForce RTX 5070 Ti. See [paired timings and errors](impact-benchmark.md).

算子测试覆盖畸变单元虚功、材料轴旋转和高斯点未发现的角点倒置。冲击测试覆盖作用力与反作用力、
回弹和时间步细化。两个 CUDA 核已通过 NVRTC 12.4 的 `compute_80` 离线编译。
GeForce RTX 5070 Ti 实机测试通过，详见[冲击算例双后端计时与误差](impact-benchmark.md)。
