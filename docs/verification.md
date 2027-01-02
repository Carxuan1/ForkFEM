# Reproducing the checks

Run from an installed checkout. Keep each lab in its own directory.

```bash
python -m unittest discover -s tests -v
python -m forkfem demo --mode bend
python -m forkfem demo --mode twist
python -m forkfem demo --mode axial
```

The default suite skips three hardware tests, including the [impact state and restart comparison](../tests/test_impact_cuda.py). Do not count a skip as a pass. For the plate time study, mesh sensitivity, CPU benchmark and offline compilation check, see [impact verification](impact.md#reproduce-the-numerical-checks).

The [ball impact measurements](impact-benchmark.md) give individual CPU and CUDA timings, field and history errors, and a device-only test command for this case.

To exercise a dedicated NVIDIA device with CUDA Toolkit 12 or later, first obtain the device through your host's resource policy. ForkFEM's own cooperative lock covers other instances using the same pool.

PowerShell

```powershell
$env:FORKFEM_TEST_CUDA = "1"
python -m unittest discover -s tests -v
python -m forkfem demo --backend cuda
Remove-Item Env:FORKFEM_TEST_CUDA
```

POSIX shell

```bash
FORKFEM_TEST_CUDA=1 python -m unittest discover -s tests -v
python -m forkfem demo --backend cuda
```

On Windows, set `CUDA_PATH` to a matching toolkit if NVRTC is not detected. On Linux, the loader needs `libcuda.so.1` and a compatible NVRTC shared library. GPU acceleration is explicit. The code uses runtime compilation. No driver, toolkit binary or proprietary solver is distributed.

## Dashboard and model checks without a simulation

```bash
python -m unittest discover -s tests -p test_harness.py -v
python -m forkfem qwen
```

These checks use an isolated queue, the public recording and a loopback HTTP stub. They check page assets, request boundaries, queue permissions, payload filtering and failure behavior without launching a solver or loading a model. A stub confirms the protocol only. To evaluate a local model separately, follow the [Harness guide](harness.md) and compare its statements with the supplied measurements.

## Why more than a CPU/GPU comparison?

| Check | Failure it can reveal |
|---|---|
| Shape-function partition, coordinate reproduction and total mass | Cell indexing, metric or density error |
| Six rigid modes, constant-strain patch | Wrong shear convention, spurious stiffness, assembly error |
| Exact discrete axial mode | Incorrect startup, step phase or boundary update |
| Frequency refinement | Incorrect continuum limit on a simple axial case |
| CPU and GPU saved-state comparison | Device indexing, buffer swapping or precision issue |
| Restart against uninterrupted calculation | Dropped half-step state or shifted action time |
| Independent endpoint integration | A mismatch between the assembled action and the strain energy |
| Damaged ancestor, incompatible sample grid or rejected state | Invalid evidence reused in a new comparison |
| Concurrent submission, lock contention and process death | Duplicated work or leaked ownership |

For the analytic axial test, Poisson's ratio is zero. For N cells of spacing h, wave speed c and the fixed-free fundamental mode, the lumped discrete angular frequency is 2c sin(π/(4N)) / h. With θ = 2 asin(ω Δt / 2), the exact discrete displacement is v₀ Δt sin(nθ) / sin(θ). This probes both spatial assembly and the time index without treating either solver as ground truth.

`review` and `compare` do not silently repair missing artifacts. The optional CPU replay compares saved arrays using relative L2 error with a denominator floor of 10⁻¹⁴ in the respective SI units. The review threshold is 10⁻⁸. Read [mechanics](mechanics.md) for energy and geometry criteria.

## Evidence boundaries

The recorded example is a synthetic small-strain beam calculation. The included HTML stores quantized surface positions for visualization, full-precision sampled sensor curves, the source fingerprint, a compact action log and a numerical summary. It is not the simulation checkpoint. Re-run the demo to create the native state files, queue and action log. On another machine, inspect floating-point differences before claiming equivalence.

The recorded bending example passed all three numerical reviews. The 141 saved frames from step 160 through 2,400 on the unforced branch matched the corresponding full fields of the continuous run byte for byte. The largest relative drift of the discrete energy invariant across the three CUDA branches was about 6.21 × 10⁻¹².

Development checks were performed with Windows x64, Python 3.12, NumPy 2.3.5 and an NVIDIA GeForce RTX 5070 Ti with NVRTC 12.4. The optional MCP client was exercised using Python SDK 1.28.1. No Linux or macOS execution is implied. No material, impact, failure prediction or speedup claim follows from the demo.
