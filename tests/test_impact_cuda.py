"""CPU checks for benchmark gates and opt-in device checks for the impact solver."""

from copy import deepcopy
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples.impact_benchmark import check_run, compare
from forkfem.impact import Impact, ImpactCPU, ImpactMesh, leased, simulate
from forkfem.impact_cuda import ImpactCUDA


class ImpactChecks(unittest.TestCase):
    def test_guard_before_device_initialization(self):
        m = ImpactMesh(Impact())
        m.contact_nodes[0] = -1
        with patch("forkfem.cuda._libraries", side_effect=AssertionError("opened CUDA")):
            with self.assertRaisesRegex(ValueError, "stencil"):
                with ImpactCUDA(m, *m.initial()):
                    self.fail("accepted invalid contact node")

    def test_benchmark_rejects_bad_data(self):
        with tempfile.TemporaryDirectory() as pool:
            cpu = simulate(Impact(), stride=1, pool=pool)
        check_run(cpu)
        trial = deepcopy(cpu)
        self.assertEqual(compare(cpu, trial)["relative_l2"]["force_n"], 0)
        trial["summary"]["max_relative_energy_drift"] = 0.01
        with self.assertRaisesRegex(ValueError, "diagnostics"):
            check_run(trial)
        trial["history"]["force_n"][5] += 1.0
        with self.assertRaisesRegex(ValueError, "parity"):
            compare(cpu, trial)
        trial["history"]["time_s"][5] += 1e-7
        with self.assertRaisesRegex(ValueError, "grids"):
            compare(cpu, trial)


@unittest.skipUnless(
    os.getenv("FORKFEM_TEST_CUDA") == "1", "explicit CUDA test permission required"
)
class ImpactDevice(unittest.TestCase):
    def test_full_fields_and_restart(self):
        for cells in ((9, 9, 2), (8, 8, 2)):
            with self.subTest(cells=cells):
                m = ImpactMesh(Impact(cells=cells))

                def trajectory(engine):
                    previous, frames = 0, {}
                    with engine(m, *m.initial()) as solver:
                        for step in (0, 1, 2, 31, 32, m.steps):
                            solver.advance(step - previous)
                            frames[step] = solver.snapshot()
                            previous = step
                    return frames

                with leased("cpu"):
                    reference = trajectory(ImpactCPU)
                with leased("cuda"):
                    device = trajectory(ImpactCUDA)
                    # Restore both bodies during compression, from an odd buffer flip.
                    with ImpactCUDA(m, *device[31]) as resumed:
                        resumed.advance(m.steps - 31)
                        restart = resumed.snapshot()
                for step, frame in reference.items():
                    for actual, expected in zip(device[step], frame, strict=True):
                        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-13)
                for actual, expected in zip(restart, device[m.steps], strict=True):
                    self.assertEqual(np.asarray(actual).tobytes(), np.asarray(expected).tobytes())

        with leased("cuda"):
            m.overlap_guard = 1e-12
            with ImpactCUDA(m, *m.initial()) as solver:
                solver.advance(8)
                with self.assertRaisesRegex(ValueError, "compression"):
                    solver.snapshot()
