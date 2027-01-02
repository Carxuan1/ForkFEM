"""Independent limits, balance checks, output round trips and bounded execution."""

from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from examples import impact_sweep
from examples.verify_impact import integration_check, time_check
from forkfem import cli
from forkfem.impact import (
    Impact, ImpactCPU, ImpactMesh, hertz_contact, leased, rigid_step, simulate,
)


class Contact(unittest.TestCase):
    def test_rigid_wall_reference(self):
        # With the target held stationary, 1/2 m v0^2 = 2/5 k delta_max^(5/2).
        case = Impact()
        k = 4 / 3 * case.young_pa / (1 - case.poisson**2) * case.radius_m**0.5
        self.assertAlmostEqual(ImpactMesh(case).hertz / k, 1)
        exact = (1.25 * case.mass_kg * case.speed_m_s**2 / k)**0.4
        dt = exact / (300 * case.speed_m_s)
        z, half, peak = 0.0, -case.speed_m_s, 0.0
        for _ in range(1500):
            delta, force, _ = hertz_contact(0, z, k)
            peak = max(peak, delta)
            if z > 0:
                self.assertEqual((force, delta), (0, 0))
                break
            z, half = rigid_step(z, half, force, case.mass_kg, dt)
        else:
            self.fail("sphere did not rebound")
        self.assertAlmostEqual(peak / exact, 1, delta=1e-5)
        self.assertAlmostEqual(half / case.speed_m_s, 1, delta=1e-5)

    def test_action_reaction_and_work(self):
        for cells, count in [((8, 6, 2), 1), ((7, 8, 2), 2), ((5, 5, 1), 4)]:
            m = ImpactMesh(Impact(cells=cells))
            nodes = m.contact_nodes
            self.assertEqual(len(nodes), count)
            self.assertFalse(np.any(m.fixed[nodes]))
            np.testing.assert_allclose(m.weights @ m.xyz[nodes], [0.045, 0.045, 0.006])
            u = np.random.default_rng(3).normal(size=m.xyz.shape) * 1e-7
            center, delta, force, potential = m.contact(u, -1e-6)
            self.assertGreater(force, 0)
            load = m.external(force)
            np.testing.assert_allclose(load.sum(axis=0), [0, 0, -force])
            self.assertAlmostEqual(float(np.sum(u * load)), -force * center)
            self.assertAlmostEqual(potential, 0.4 * force * delta)
            self.assertEqual(m.contact(u, center + 1e-7)[1:], (0, 0, 0))

    def test_input_and_time_step_guards(self):
        for args in ({"mass_kg": 0}, {"radius_m": -1.0}, {"speed_m_s": np.nan},
                     {"cells": (1, 3, 1)}, {"duration_s": True}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Impact(**args)
        with self.assertRaises(ValueError):
            Impact.from_height(0.1, speed_m_s=1)
        with self.assertRaises(ValueError):
            ImpactMesh(Impact(duration_s=0.1))
        with self.assertRaises(ValueError):
            simulate(Impact(), stride=1, refinement=4)
        with self.assertRaises(ValueError):
            simulate(backend="auto")
        m = ImpactMesh(Impact())
        self.assertEqual(m.plan()["dofs_including_constraints"], 901)
        self.assertAlmostEqual(m.plan()["plate_mass_kg"], 0.09**2 * 0.006 * 2700)
        with self.assertRaises(ValueError):
            m.contact(np.zeros_like(m.xyz), -2 * m.overlap_guard)
        self.assertAlmostEqual(Impact.from_height(0.001).speed_m_s**2, 0.0196133)

    def test_checkpoint_state_contains_both_bodies(self):
        mesh = ImpactMesh(Impact())
        with leased("cpu"), ImpactCPU(mesh, *mesh.initial()) as solver:
            solver.advance(85)
            midway = solver.snapshot()
            self.assertLess(midway[2], 0)
            self.assertFalse(np.any(midway[0][mesh.fixed]))
            solver.advance(mesh.steps - 85)
            end = solver.snapshot()
            with ImpactCPU(mesh, *midway) as restart:
                restart.advance(mesh.steps - 85)
                for left, right in zip(end, restart.snapshot(), strict=True):
                    np.testing.assert_array_equal(left, right)

    def test_separation_and_support_impulse(self):
        run = simulate()
        h, s = run["history"], run["summary"]
        self.assertTrue(s["separated"])
        self.assertLess(min(h["center_m"]), 0)
        self.assertGreater(s["final_ball_m_s"], 0)
        self.assertLess(s["final_ball_m_s"], run["model"]["speed_m_s"])
        self.assertEqual(h["force_n"][0], 0)
        self.assertEqual(h["force_n"][-1], 0)
        self.assertGreater(h["ball_m"][-1], h["center_m"][-1])
        self.assertLess(s["max_relative_energy_drift"], 1e-4)
        self.assertLess(s["max_relative_momentum_error"], 1e-8)
        f = np.array(h["force_n"])
        impulse = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(h["time_s"]))
        np.testing.assert_allclose(impulse, run["model"]["mass_kg"] * (
            np.asarray(h["ball_m_s"][1:]) - h["ball_m_s"][0]), atol=1e-14)
        self.assertFalse(simulate(Impact(duration_s=1e-6))["summary"]["separated"])

    def test_direct_quadrature_and_time_refinement(self):
        result = integration_check(Impact())
        self.assertLess(result["strain_energy_relative_gap"], 1e-10)
        self.assertLess(result["force_relative_l2"], 1e-10)
        for first, second in time_check()["successive_relative_l2"].values():
            self.assertLess(first, 1e-3)
            self.assertLess(second, first / 3)


class Reports(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_cli_files_and_preview(self):
        args = ["--root", str(self.root)]
        out = cli.run(cli.parse(["impact", *args, "--height-m", "0.0005",
                                 "--cells", "5", "6", "2", "--stride", "7"]))
        folder = Path(out["directory"])
        with (folder / "history.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        report = json.loads((folder / "impact.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), len(report["history"]["force_n"]))
        self.assertAlmostEqual(float(rows[-1]["time_s"]), Impact.duration_s)
        self.assertEqual(ET.parse(folder / "plot.svg").getroot().tag, "{http://www.w3.org/2000/svg}svg")
        with patch("forkfem.qwen.ask", side_effect=AssertionError("unexpected inference")):
            preview = cli.run(cli.parse(["qwen", *args, "--impact", out["id"]]))
        self.assertFalse(preview["sent"])
        self.assertNotIn(out["id"], json.dumps(preview))
        self.assertIn("peak_force_n", json.dumps(preview))
        self.assertFalse((self.root / "jobs.sqlite3").exists())

    def test_slot_contention(self):
        with patch.dict("os.environ", FORKFEM_CPU_SLOTS="1"):
            with leased("cpu", pool=self.root), self.assertRaisesRegex(RuntimeError, "slot"):
                simulate(pool=self.root)

    def test_manifest_does_not_execute(self):
        manifest = self.root / "cases.json"
        with patch.object(impact_sweep, "run_impact") as run:
            self.assertEqual(impact_sweep.generate(manifest, 100)["executed"], 0)
            run.assert_not_called()
            rows = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len({(r["speed_m_s"], r["mass_kg"]) for r in rows}), 100)
            with self.assertRaises(FileExistsError):
                impact_sweep.generate(manifest, 1)
            with self.assertRaises(ValueError):
                impact_sweep.execute(manifest, 99, 2, self.root)
            run.return_value = {}
            with redirect_stdout(StringIO()):
                impact_sweep.execute(manifest, 2, 1, self.root)
            run.assert_called_once_with(Impact(**rows[2]), root=self.root)
