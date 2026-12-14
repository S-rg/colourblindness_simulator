from __future__ import annotations
import math
import random
import numpy as np

import tuner

INV_XYZ_TO_SRGB = np.linalg.inv(tuner.M_XYZ_TO_sRGB)


def linear_rgb_to_uv(rgb_lin: np.ndarray) -> np.ndarray:
    X, Y, Z = INV_XYZ_TO_SRGB @ rgb_lin
    d = X + 15 * Y + 3 * Z
    return np.array([4 * X / d, 9 * Y / d])


def on_axis(axis: str, delta: float, y: float = tuner.BASE_Y) -> np.ndarray:
    """Linear RGB of a colour `delta` from white along an axis's confusion line."""
    v = tuner.CONFUSION_VECTORS_UV[axis]
    return tuner._uv_to_linear_rgb(tuner.UN_D65 + delta * v[0], tuner.VN_D65 + delta * v[1], y)


def across_axis(axis: str, delta: float, y: float = tuner.BASE_Y) -> np.ndarray:
    v = tuner.CONFUSION_VECTORS_UV[axis]
    return tuner._uv_to_linear_rgb(tuner.UN_D65 - delta * v[1], tuner.VN_D65 + delta * v[0], y)


def make_observer(kind: str, line_threshold: float, normal: float = 0.007, lapse: float = 0.03):
    """Synthetic observer: threshold `line_threshold` along their own confusion line and
    `normal` across it. Returns p(correct) for a 3-alternative trial."""
    vecs = tuner.CONFUSION_VECTORS_UV

    def p_correct(axis: str, delta: float) -> float:
        if kind == "normal":
            e = delta / normal
        elif kind == "all":
            e = delta / line_threshold
        else:
            c = abs(float(np.dot(vecs[axis], vecs[kind])))
            s = math.sqrt(max(0.0, 1.0 - c * c))
            e = math.hypot(delta * c / line_threshold, delta * s / normal)
        pc = 1 / 3 + (2 / 3) * (1 - math.exp(-(e ** 3.5)))
        return (1 - lapse) * pc + lapse / 3

    return p_correct


def run_session(kind: str, line_threshold: float, rng: random.Random) -> dict:
    observer = make_observer(kind, line_threshold)
    session = tuner.CalibrationSession("test", rng=rng)
    while not session.is_complete():
        trial = session.current_trial
        target = trial["_target_index"]
        ok = rng.random() < observer(trial["_axis"], trial["delta"])
        session.submit_answer(target if ok else (target + 1) % 3)
    return session.get_summary()
