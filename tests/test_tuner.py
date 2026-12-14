import random
import unittest
from collections import Counter

import tuner
from tests.helpers import run_session


class GamutTests(unittest.TestCase):
    def test_every_presentable_stimulus_is_in_gamut(self):
        for axis, max_delta in tuner.MAX_DELTAS.items():
            for sign in (1, -1):
                for y in (tuner.BASE_Y * (1 - tuner.LUMINANCE_JITTER), tuner.BASE_Y * (1 + tuner.LUMINANCE_JITTER)):
                    v = tuner.CONFUSION_VECTORS_UV[axis]
                    with self.subTest(axis=axis, sign=sign, y=y):
                        self.assertTrue(tuner._in_gamut(
                            tuner.UN_D65 + sign * max_delta * v[0], tuner.VN_D65 + sign * max_delta * v[1], y))


class StaircaseTests(unittest.TestCase):
    def test_ceiling_rule(self):
        sc = tuner.Staircase(initial_delta=0.06, min_delta=0.003, max_delta=0.06)
        while not sc.completed:
            sc.record_response(False)
        self.assertEqual(sc.stop_reason, "ceiling")
        self.assertEqual(sc.get_threshold(), 0.06)

    def test_floor_rule(self):
        sc = tuner.Staircase(initial_delta=0.04, min_delta=0.003, max_delta=0.06)
        while not sc.completed:
            sc.record_response(True)
        self.assertEqual(sc.stop_reason, "floor")


class ClassificationRegressionTests(unittest.TestCase):
    """Synthetic observers through the full session. Accuracy floors are set below what the
    algorithm achieves (~98% for dichromats in 500-run simulations) to tolerate noise."""

    RUNS = 60

    def classify(self, kind, threshold, seed):
        rng = random.Random(seed)
        return Counter(run_session(kind, threshold, rng)["primary_deficiency"] for _ in range(self.RUNS))

    def assert_mostly(self, counts, expected, fraction):
        self.assertGreaterEqual(counts[expected] / self.RUNS, fraction, counts)

    def test_normal(self):
        self.assert_mostly(self.classify("normal", 0, 1), "normal", 0.95)

    def test_dichromats(self):
        for kind, label in [("protan", "protanopia"), ("deutan", "deuteranopia"), ("tritan", "tritanopia")]:
            with self.subTest(kind=kind):
                self.assert_mostly(self.classify(kind, 1.0, 2), label, 0.9)

    def test_moderate_anomalous(self):
        for kind, label in [("protan", "protanomaly"), ("deutan", "deuteranomaly")]:
            with self.subTest(kind=kind):
                self.assert_mostly(self.classify(kind, 0.035, 3), label, 0.85)

    def test_achromat(self):
        self.assert_mostly(self.classify("all", 1.0, 4), "achromatopsia", 0.85)


if __name__ == "__main__":
    unittest.main()
