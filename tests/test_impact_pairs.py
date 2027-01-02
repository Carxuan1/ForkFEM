"""Check pairing, timing units and rejection without opening a device."""

import unittest
from unittest.mock import patch

from examples import impact_pairs as pairs


class PairChecks(unittest.TestCase):
    def test_alternates_and_compares_within_each_pair(self):
        calls = []
        index = 0

        def full(case, backend):
            nonlocal index
            n = index // 2 + 1
            index += 1
            calls.append(("full", backend))
            return {
                "summary": {"peak_force_n": float(n), "peak_center_m": 1.,
                            "max_relative_energy_drift": 0.},
                "history": {"time_s": [0., 1.], "force_n": [0., float(n)]},
                "model": {}, "steps": 1, "dt_s": 1., "stride": 1,
                "device": {"backend": backend},
            }, n * (2 if backend == "cpu" else 4)

        def state(case, backend):
            calls.append(("advance", backend))
            return ([1.], [2.], 3., 4.), 3 if backend == "cpu" else 1

        with patch.object(pairs, "full_run", full), patch.object(pairs, "final_state", state):
            data = pairs.paired(2)
        expected = [(task, backend) for order in (("cpu", "cuda"), ("cuda", "cpu"))
                    for task in ("full", "advance") for backend in order]
        self.assertEqual(calls, expected)
        self.assertEqual(data["timings"]["full_s"]["cpu"]["median"], 3)
        self.assertEqual(data["timings"]["full_s"]["cpu_over_cuda_medians"], 0.5)
        self.assertEqual(data["timings"]["advance_and_readback_s"]["cpu_over_cuda_medians"], 3)
        self.assertEqual(data["pairs"][1]["history_errors"]["max_abs"]["force_n"], 0)

    def test_invalid_pair_count_and_corrupt_state(self):
        with self.assertRaises(ValueError):
            pairs.paired(3)
        for invalid in (1e-5, float("nan")):
            with self.assertRaisesRegex(ValueError, "u_m"):
                pairs.state_errors(([0.], [0.], 0., 0.), ([invalid], [0.], 0., 0.))
