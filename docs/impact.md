# Normal impact of a rigid sphere on a clamped metal plate

[简体中文](impact.zh-CN.md) · [Operator index](operators.md) · [Solver](../forkfem/impact.py) · [Harness](harness.md)

Follow the ball as it slows, the plate as it bends and the transfer of energy through contact. Both bodies move in response to the same force. The inputs are synthetic and have no experimental calibration.

## Run one case

In a Python 3.11+ virtual environment at the repository root, run the following commands. The CPU route needs only NumPy.

```bash
python -m pip install .
python -m forkfem impact
python -m forkfem harness
```

Open [Harness](http://127.0.0.1:8789/#en), choose **Ball impact** and select a report. The newest opens first. Inspect force, plate center displacement, both displacements, ball velocity, indentation or energy. Move the cursor to read each sample. A dashed line marks first observed separation. You can also open `plot.svg` directly.

`impact` runs one foreground solve on CPU by default. It uses the [worker slot locks](architecture.md) and fails if busy. Use the same trusted `--root` for the solver and dashboard (default `.forkfem`). Each `impacts/<id>/` directory contains `history.csv` in SI units, `plot.svg` and `impact.json` with inputs, device, sampling grid and results. Harness recomputes the sampled summary on read without starting a solver. These read-only reports are separate from the beam queue. They have no sealed receipt or restart fields and cannot be forked in Harness.

### Change the inputs

```bash
python -m forkfem impact --mass-kg 0.018 --speed-m-s 0.08 --radius-m 0.035
python -m forkfem impact --height-m 0.0005 --thickness-m 0.005 --cells 11 11 3
python -m forkfem impact --duration-s 0.0004 --stride 2
```

Choose a positive incident speed or an equivalent drop height. `--height-m` uses `v = √(2 × 9.80665 × h)` for free fall in vacuum. Integration starts at first touch with velocity −v. Gravity, friction and damping are absent during the impact window. This approximation excludes the descent itself and cases with appreciable gravitational impulse.

```python
from forkfem.impact import Impact, ImpactMesh, simulate

case = Impact.from_height(0.0005, size_m=(0.10, 0.08, 0.006),
                          cells=(11, 9, 2), young_pa=70e9, poisson=0.30)
print(ImpactMesh(case).plan())
report = simulate(case)
print(report["summary"])
```

## Mechanical model

| Default quantity | Value |
|---|---|
| Length × width × thickness | 90 × 90 × 6 mm |
| Isotropic small-strain elasticity | E = 70 GPa, ν = 0.30, ρ = 2700 kg/m³ |
| Mesh and supports | 9 × 9 × 2 fully integrated Hex8 cells. All three translations fixed on the four lateral faces. Remaining surfaces free except for contact. |
| Rigid sphere | Mass 20 g and curvature radius 40 mm specified independently. Vertical translation only. |
| Loading | Central normal incidence at 0.10 m/s, duration 300 µs, time-step safety factor 0.70 |

Up is positive. Let `w` be top-center displacement and `z` ball displacement relative to first touch. The in-plane contact coordinate is fixed. Bilinear weights `N` interpolate one, two or four top nodes depending on whether the center falls on a node, edge or face interior. The unilateral [Hertz law](https://docs.lammps.org/pair_granular.html#normal-contact-models) uses the plate's effective modulus in the rigid-sphere limit.

```text
w = Nᵀ u_top,z                  δ = max(w − z, 0)
k = (4/3) √R E/(1 − ν²)        F = k δ^(3/2)
ball force = +F                 plate nodal forces = −N F
contact potential = (2/5) F δ   plate strain energy = (1/2) uᵀ K u
```

Transposing the interpolation preserves resultant force and virtual work. Each leapfrog step uses both old positions to advance both half-step velocities and then both positions. At zero compression there is no traction. Recontact is possible. The plate reuses the [Hex8 stiffness, mass and step bound](mechanics.md). Convert twice the initial kinetic energy into contact potential to obtain a guard compression δg. Add `1.5 k √δg × (1/m_ball + Σ Nᵢ²/mᵢ)` to the mass-scaled plate stiffness bound. Divide twice the safety factor by the square root of the sum and round the step down to land on the final time. Exceeding the guard raises an error, reported at the next snapshot on CUDA. Always check time refinement.

**Limits.** Radius enters a local force law. This fixed-point model has no moving surface search or resolved contact pressure field. Local contact compliance can overlap the compliance already represented by the mesh. The mesh changes the footprint of the nodal load. Coarse fully integrated bricks can also overestimate bending stiffness. Use the example to study small, reversible elastic motion. There is no yield check, plasticity, residual dent or failure model. Low speed and energy balance alone cannot establish elastic behavior in a real plate.

## Reproduce the numerical checks

```bash
python -m unittest discover -s tests -v
python -m examples.verify_impact
python -m examples.impact_benchmark --repeat 3
```

On Windows with Python 3.12 and NumPy 2.3.5, the default FP64 CPU run took 948 steps with 949 samples. The sampled peak force was **63.14 N**, the peak absolute center displacement **1.591 µm**, first observed separation **127.85 µs** and final ball velocity **+0.08000 m/s**. Compare the same 949 instants on the default mesh at three integration steps. Each relative L2 difference uses the finer history norm as denominator.

| Steps | Max relative energy drift | Force vs next finer step | Center motion vs next finer step |
|---:|---:|---:|---:|
| 948 | 2.385 × 10⁻⁵ | 3.625 × 10⁻⁵ | 9.454 × 10⁻⁵ |
| 1,896 | 6.031 × 10⁻⁶ | 9.255 × 10⁻⁶ | 2.457 × 10⁻⁵ |
| 3,792 | 1.520 × 10⁻⁶ | — | — |

- Total energy uses synchronized velocities for both kinetic terms, plus strain and contact energies. Drift is relative to initial kinetic energy. During loading at step 118, direct quadrature gave a relative strain energy gap of about 2.69 × 10⁻¹³ and a relative internal force L2 gap of 5.28 × 10⁻¹⁴.
- The external impulse comes from the supports. Subtract the trapezoidal integral of the support reaction from the change in combined vertical momentum and normalize by initial ball momentum magnitude. The maximum relative residual was about 1.44 × 10⁻¹² at stride 1. Larger strides introduce quadrature error and may miss peaks, contact or separation. The default stride fits at most 2,001 samples, always including the endpoint.
- [Tests](../tests/test_impact.py) also check maximum compression against the fixed-wall energy solution, rebound, load distribution, ball impulse and restart from the state of both bodies.

| Cells | Peak force (N) | Peak absolute center motion (µm) |
|---|---:|---:|
| 7 × 7 × 2 | 66.59 | 1.297 |
| 9 × 9 × 2 | 63.14 | 1.591 |
| 13 × 13 × 3 | 58.72 | 1.928 |
| 17 × 17 × 4 | 56.32 | 2.090 |

Each mesh uses its own step estimate and stride 1, with the contact point at a face center. **The peaks remain mesh sensitive.** The time study, quadrature and balance checks establish neither spatial convergence nor experimental validation.

## Plan a sweep

```bash
python -m examples.impact_sweep plan runs/impact-100.json --count 100
python -m examples.impact_sweep run runs/impact-100.json --start 0 --limit 1
```

The first command writes a new 10-mass × 10-speed manifest without overwriting, submitting or solving. It defaults to three rows if `--count` is omitted. The second runs the selected rows serially on CPU, starting at zero and defaulting to one row. Each output includes a report ID for Harness. Coordinate resource slots and leave room for other jobs' peak disk usage before increasing the limit.

## Optional local Qwen and CUDA

Replace `REPORT_ID` with the full printed ID. The first command previews a request without fetching or loading a model. With a local Ollama and Qwen installation, add `--send` for an explicit local request. In the dashboard, start `python -m forkfem harness --qwen`, preview and then send. Only fixed instructions and selected measurements and flags enter the request. Paths, IDs and histories stay out. The model has no control over computation. Only previews and mock service interactions were tested here.

```bash
python -m forkfem qwen --impact REPORT_ID --lang en
python -m examples.impact_benchmark --nvrtc-only
```

The second command compiles both kernels without opening a device. Offline compilation passed with NVRTC 12.4 targeting compute_80. The [paired device results](impact-benchmark.md) cover timing, accuracy and restart on a GeForce RTX 5070 Ti. With a reserved device, follow the [hardware test instructions](verification.md) or run the following commands.

```bash
python -m forkfem impact --backend cuda
python -m examples.impact_pairs --cuda --repeat 4
```

Each device step applies the contact impulses and moves the sphere before the existing brick kernel updates the plate. State stays resident between synchronized snapshots. Diagnostics run on CPU. There is no silent fallback. The [paired benchmark](../examples/impact_pairs.py) calls the [original comparison checks](../examples/impact_benchmark.py) and uses the same mesh, steps, FP64 and stride 1 on both paths. It times mesh and device setup, compilation, advancement, synchronization, diagnostics and cleanup, excluding report writes. It reports individual times, medians and history and peak errors. For this fixed case it requires relative energy drift below 10⁻³, momentum residual below 10⁻⁷, and CPU/GPU relative history L2 and peak errors below 10⁻⁸. A second timing isolates advancement and final readback. See the paired results for both measurements.
