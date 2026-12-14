import io
import unittest
import numpy as np
from PIL import Image

import sim
from tests.helpers import across_axis, linear_rgb_to_uv, on_axis

GREY = on_axis("protan", 0.0)
DICHROMACIES = {"protanopia": "protan", "deuteranopia": "deutan", "tritanopia": "tritan"}


def simulated_distance(cb_type, a, b, severity=1.0):
    p = sim.get_simulation_params(cb_type, severity)
    sa, sb = (sim.apply_simulation_linear(x, p) for x in (a, b))
    return float(np.linalg.norm(linear_rgb_to_uv(sa) - linear_rgb_to_uv(sb)))


class DichromacyModelTests(unittest.TestCase):
    def test_confusion_pairs_become_indistinguishable(self):
        for cb_type, axis in DICHROMACIES.items():
            for sign in (1, -1):
                with self.subTest(cb_type=cb_type, sign=sign):
                    d = simulated_distance(cb_type, GREY, on_axis(axis, sign * 0.05))
                    self.assertLess(d, 0.003)

    def test_colours_off_the_confusion_line_stay_distinct(self):
        for cb_type, axis in DICHROMACIES.items():
            with self.subTest(cb_type=cb_type):
                self.assertGreater(simulated_distance(cb_type, GREY, across_axis(axis, 0.03)), 0.02)

    def test_white_and_black_are_preserved(self):
        for cb_type in sim.CVD_BASE_TYPES:
            p = sim.get_simulation_params(cb_type, 1.0)
            np.testing.assert_allclose(sim.apply_simulation_linear(np.ones(3), p), np.ones(3), atol=2e-3)
            np.testing.assert_allclose(sim.apply_simulation_linear(np.zeros(3), p), np.zeros(3), atol=1e-6)

    def test_severity_zero_and_normal_are_identity(self):
        x = np.array([0.2, 0.5, 0.8])
        for cb_type in sim.SUPPORTED_TYPES:
            sev = 0.0 if cb_type != "normal" else 1.0
            np.testing.assert_allclose(sim.apply_simulation_linear(x, sim.get_simulation_params(cb_type, sev)), x, atol=1e-6)

    def test_partial_severity_is_between_normal_and_dichromat(self):
        pair = (GREY, on_axis("deutan", 0.05))
        d = [simulated_distance("deuteranomaly", *pair, severity=s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
        self.assertTrue(all(a > b for a, b in zip(d, d[1:])), d)

    def test_machado_interpolation_is_continuous(self):
        a = np.array(sim.get_simulation_params("protanomaly", 0.349999)["h1"])
        b = np.array(sim.get_simulation_params("protanomaly", 0.35)["h1"])
        np.testing.assert_allclose(a, b, atol=1e-4)

    def test_unknown_type_rejected(self):
        with self.assertRaises(ValueError):
            sim.get_simulation_params("purple", 1.0)


class ImageTests(unittest.TestCase):
    def test_alpha_is_preserved(self):
        img = np.zeros((2, 2, 4), dtype=np.uint8)
        img[..., 0] = 200
        img[..., 3] = [[0, 64], [128, 255]]
        out = sim.convert_image(img, cb_type="protanopia")
        self.assertEqual(out.shape, (2, 2, 4))
        np.testing.assert_array_equal(out[..., 3], img[..., 3])

    def test_exif_orientation_is_applied(self):
        img = Image.new("RGB", (4, 2), (255, 0, 0))
        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90 degrees clockwise when displayed
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        buf.seek(0)
        self.assertEqual(sim.load_image_array(buf).shape[:2], (4, 2))

    def test_old_profile_matrix_is_ignored(self):
        prof = {"primary_deficiency": "deuteranopia", "severity": 1.0, "custom_matrix": [[1, 0, 0]] * 3}
        self.assertEqual(sim.params_for_profile(prof), sim.get_simulation_params("deuteranopia", 1.0))


if __name__ == "__main__":
    unittest.main()
