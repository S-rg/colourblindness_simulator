from __future__ import annotations
import math
import random
from typing import Any, Optional
import numpy as np

from sim import linear_to_srgb, get_simulation_params


# CIE 1976 UCS chromaticity coordinates for neutral D65 white point (sRGB white)
# Derived from standard D65 xy coordinates (0.3127, 0.3290):
# u' = 4x / (-2x + 12y + 3) = 0.1978398
# v' = 9y / (-2x + 12y + 3) = 0.4683363
UN_D65 = 0.1978398
VN_D65 = 0.4683363
UV_NEUTRAL = np.array([UN_D65, VN_D65], dtype=np.float64)

# Copunctal points in CIE 1976 (u', v') chromaticity space
# Standard values from Cambridge Colour Test (Regan, Reffin, Mollon 1994)
COPUNCTAL_UV: dict[str, np.ndarray] = {
    "protan": np.array([0.6579, 0.5013], dtype=np.float64),
    "deutan": np.array([-1.2174, 0.7826], dtype=np.float64),
    "tritan": np.array([0.2573, 0.0000], dtype=np.float64),
}

# Normalized unit vectors in CIE 1976 (u', v') along the confusion lines through white.
# Stimuli are presented on both sides of white (random polarity), so the sign is irrelevant.
CONFUSION_VECTORS_UV: dict[str, np.ndarray] = {}
for k, cp in COPUNCTAL_UV.items():
    diff = cp - UV_NEUTRAL
    CONFUSION_VECTORS_UV[k] = diff / np.linalg.norm(diff)

# Transformation matrix from CIE XYZ to linear sRGB
M_XYZ_TO_sRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)

AXIS_METADATA: dict[str, dict[str, str]] = {
    "deutan": {
        "name": "Deutan (Green)",
        "description": "Green chromatic discrimination test",
    },
    "protan": {
        "name": "Protan (Red)",
        "description": "Red chromatic discrimination test",
    },
    "tritan": {
        "name": "Tritan (Blue)",
        "description": "Blue chromatic discrimination test",
    },
}

# Background luminance (CIE Y, linear). A darker grey than 0.5 leaves far more room
# inside the sRGB gamut for saturated stimuli (~0.06 u'v' red-green instead of ~0.05).
BASE_Y = 0.30

# Each card's luminance is independently jittered by up to +/- this fraction. The test
# stimuli are isoluminant only for a *normal* observer (CIE Y); a dichromat sees the
# coloured card as ~7% brighter or darker. Random luminance per card masks that cue, the
# same idea as the luminance-noise mosaic in the Cambridge Colour Test.
LUMINANCE_JITTER = 0.15

# Smallest presented chromatic distance. Below this the 8-bit display steps are too coarse.
MIN_DELTA = 0.003

# Upper limits of normal discrimination in u'v'. Cambridge Colour Test normal limits are
# roughly 0.010 (protan/deutan) and 0.015 (tritan); a little slack is added for uncalibrated
# consumer displays.
NORMAL_THRESHOLDS: dict[str, float] = {
    "protan": 0.012,
    "deutan": 0.012,
    "tritan": 0.018,
}

# Per-axis severity above which the result is reported as a dichromacy (-opia).
DICHROMAT_SEVERITY = 0.85


def _uv_to_linear_rgb(u: float, v: float, Y: float) -> np.ndarray:
    denom = 6.0 * u - 16.0 * v + 12.0
    x = 9.0 * u / denom
    y = 4.0 * v / denom
    xyz = np.array([(x / y) * Y, Y, ((1.0 - x - y) / y) * Y], dtype=np.float64)
    return M_XYZ_TO_sRGB @ xyz


def uv_to_srgb(u: float, v: float, Y: float = BASE_Y) -> np.ndarray:
    """Convert CIE 1976 (u', v') chromaticity and luminance Y to 8-bit sRGB."""
    denom = 6.0 * u - 16.0 * v + 12.0
    if abs(denom) < 1e-7 or 4.0 * v / denom <= 1e-7:
        return np.array([128, 128, 128], dtype=int)
    srgb_companded = linear_to_srgb(_uv_to_linear_rgb(u, v, Y))
    return np.clip(np.round(srgb_companded * 255.0), 0, 255).astype(int)


def _in_gamut(u: float, v: float, Y: float) -> bool:
    rgb = _uv_to_linear_rgb(u, v, Y)
    return bool(np.all(rgb >= 0.0) and np.all(rgb <= 1.0))


def max_displayable_delta(axis: str, base_y: float = BASE_Y, jitter: float = LUMINANCE_JITTER) -> float:
    """Largest distance from white along `axis` that stays inside sRGB for both polarities
    and the whole jittered luminance range, so presented stimuli are never clipped."""
    vec = CONFUSION_VECTORS_UV[axis]
    lo, hi = 0.0, 0.5
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ok = all(
            _in_gamut(UN_D65 + s * mid * vec[0], VN_D65 + s * mid * vec[1], y)
            for s in (1.0, -1.0)
            for y in (base_y * (1.0 - jitter), base_y, base_y * (1.0 + jitter))
        )
        lo, hi = (mid, hi) if ok else (lo, mid)
    return math.floor(lo * 0.98 * 1000) / 1000  # small safety margin


MAX_DELTAS: dict[str, float] = {axis: max_displayable_delta(axis) for axis in CONFUSION_VECTORS_UV}


class Staircase:
    """Adaptive staircase tracking the 70.7% point of the psychometric function.

    * Fast start: 1-down/1-up with large steps until the first reversal, so observers with
      good discrimination reach their threshold in a handful of trials.
    * Then 2-down/1-up with smaller steps; the threshold is the geometric mean of the
      reversals after discarding the first `discard_reversals`.
    * Ceiling rule: repeated misses at the largest displayable delta end the staircase with
      the threshold at the ceiling (i.e. no measurable discrimination on this axis).
    * Floor rule: a run of correct answers at the smallest delta ends it at the floor.
    """

    def __init__(
        self,
        initial_delta: float,
        min_delta: float,
        max_delta: float,
        target_reversals: int = 8,
        discard_reversals: int = 2,
        max_trials: int = 40,
        fast_step: float = 1.5,
        slow_step: float = 1.2,
        ceiling_misses_to_stop: int = 4,
        floor_hits_to_stop: int = 6,
    ):
        self.min_delta = min_delta
        self.max_delta = max_delta
        self.delta = float(np.clip(initial_delta, min_delta, max_delta))
        self.target_reversals = target_reversals
        self.discard_reversals = discard_reversals
        self.max_trials = max_trials
        self.fast_step = fast_step
        self.slow_step = slow_step
        self.ceiling_misses_to_stop = ceiling_misses_to_stop
        self.floor_hits_to_stop = floor_hits_to_stop

        self.consecutive_correct = 0
        self.direction: Optional[str] = None
        self.reversals: list[float] = []
        self.history: list[tuple[float, bool]] = []
        self.ceiling_misses = 0
        self.floor_hits = 0
        self.stop_reason: Optional[str] = None
        self.completed = False

    @property
    def _fast_phase(self) -> bool:
        return not self.reversals

    def _step_down(self) -> None:
        if self.direction == "up":
            self.reversals.append(self.delta)
        self.direction = "down"
        step = self.fast_step if self._fast_phase else self.slow_step
        self.delta = max(self.min_delta, self.delta / step)

    def _step_up(self) -> None:
        if self.direction == "down":
            self.reversals.append(self.delta)
        self.direction = "up"
        step = self.fast_step if self._fast_phase else self.slow_step
        self.delta = min(self.max_delta, self.delta * step)

    def record_response(self, is_correct: bool) -> bool:
        if self.completed:
            return True

        at_ceiling = self.delta >= self.max_delta - 1e-12
        at_floor = self.delta <= self.min_delta + 1e-12
        self.history.append((self.delta, is_correct))

        if at_ceiling and not is_correct:
            self.ceiling_misses += 1
        if at_floor:
            self.floor_hits = self.floor_hits + 1 if is_correct else 0

        if is_correct:
            self.consecutive_correct += 1
            if self._fast_phase or self.consecutive_correct >= 2:
                self._step_down()
                self.consecutive_correct = 0
        else:
            self._step_up()
            self.consecutive_correct = 0

        if self.ceiling_misses >= self.ceiling_misses_to_stop:
            self.stop_reason = "ceiling"
        elif self.floor_hits >= self.floor_hits_to_stop:
            self.stop_reason = "floor"
        elif len(self.reversals) >= self.target_reversals:
            self.stop_reason = "reversals"
        elif len(self.history) >= self.max_trials:
            self.stop_reason = "max_trials"
        self.completed = self.stop_reason is not None
        return self.completed

    def progress(self) -> float:
        if self.completed:
            return 1.0
        by_rev = len(self.reversals) / self.target_reversals
        by_trials = len(self.history) / self.max_trials
        return float(min(0.99, max(by_rev, by_trials)))

    def get_threshold(self) -> float:
        if self.stop_reason == "ceiling":
            return self.max_delta
        if self.stop_reason == "floor":
            return self.min_delta
        usable = self.reversals[self.discard_reversals:]
        if len(usable) >= 2:
            return math.exp(sum(math.log(v) for v in usable) / len(usable))
        # Too few reversals (ran out of trials): average the last few presented levels.
        if self.history:
            tail = [d for d, _ in self.history[-8:]]
            return math.exp(sum(math.log(d) for d in tail) / len(tail))
        return self.delta


def severity_from_threshold(axis: str, threshold: float) -> float:
    """Map a threshold to 0..1 on a log scale between the normal limit and the display
    ceiling. Thresholds are roughly log-normally distributed, so a log mapping spreads
    anomalous trichromats over the range instead of bunching them near zero."""
    normal = NORMAL_THRESHOLDS[axis]
    ceiling = MAX_DELTAS[axis]
    if threshold <= normal:
        return 0.0
    return float(np.clip(math.log(threshold / normal) / math.log(ceiling / normal), 0.0, 1.0))


class CalibrationSession:
    def __init__(
        self,
        user_name: str = "guest",
        axes: Optional[list[str]] = None,
        rng: Optional[random.Random] = None,
    ):
        self.user_name = user_name
        axes = [a for a in (axes or ["deutan", "protan", "tritan"]) if a in CONFUSION_VECTORS_UV]
        self.axes = list(dict.fromkeys(axes)) or ["deutan", "protan", "tritan"]
        self.rng = rng or random.Random()
        self.staircases: dict[str, Staircase] = {
            axis: Staircase(
                initial_delta=0.04,
                min_delta=MIN_DELTA,
                max_delta=MAX_DELTAS[axis],
            )
            for axis in self.axes
        }
        self.current_trial: Optional[dict[str, Any]] = None
        self.trial_counter = 0
        self._prepare_next_trial()

    def is_complete(self) -> bool:
        return all(sc.completed for sc in self.staircases.values())

    def progress(self) -> float:
        return sum(sc.progress() for sc in self.staircases.values()) / len(self.staircases)

    def _jittered_y(self) -> float:
        return BASE_Y * (1.0 + self.rng.uniform(-LUMINANCE_JITTER, LUMINANCE_JITTER))

    def _prepare_next_trial(self) -> Optional[dict[str, Any]]:
        if self.is_complete():
            self.current_trial = None
            return None

        # Interleave the staircases at random so the observer can't anticipate which
        # axis (or which tint) is coming, and practice/fatigue affect all axes equally.
        axis = self.rng.choice([a for a, sc in self.staircases.items() if not sc.completed])
        delta = self.staircases[axis].delta
        vec = CONFUSION_VECTORS_UV[axis]
        polarity = self.rng.choice((1.0, -1.0))
        u_target = UN_D65 + polarity * delta * vec[0]
        v_target = VN_D65 + polarity * delta * vec[1]

        target_index = self.rng.randint(0, 2)
        cards = []
        for i in range(3):
            u, v = (u_target, v_target) if i == target_index else (UN_D65, VN_D65)
            rgb = uv_to_srgb(u, v, Y=self._jittered_y())
            cards.append(
                {
                    "r": int(rgb[0]),
                    "g": int(rgb[1]),
                    "b": int(rgb[2]),
                    "hex": f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}",
                }
            )

        self.trial_counter += 1
        self.current_trial = {
            "trial_id": self.trial_counter,
            "delta": round(float(delta), 4),
            "progress": round(self.progress(), 3),
            "cards": cards,
            "_axis": axis,
            "_polarity": polarity,
            "_target_index": target_index,
        }
        return self.current_trial

    def get_current_trial(self) -> Optional[dict[str, Any]]:
        if self.current_trial is None:
            return None
        # Hide which axis is being tested: naming it ("Red test") primes the observer.
        return {k: v for k, v in self.current_trial.items() if not k.startswith("_")}

    def submit_answer(self, chosen_index: Optional[int]) -> dict[str, Any]:
        if self.is_complete() or self.current_trial is None:
            return {"error": "Session complete", "is_complete": True}

        correct_index = self.current_trial["_target_index"]
        cant_tell = chosen_index is None or chosen_index == -1
        is_correct = (not cant_tell) and (chosen_index == correct_index)
        axis = self.current_trial["_axis"]
        staircase = self.staircases[axis]
        axis_completed = staircase.record_response(is_correct)

        feedback = {
            "is_correct": is_correct,
            "cant_tell": cant_tell,
            "correct_index": correct_index,
            "chosen_index": chosen_index,
            "axis": axis,
            "delta": self.current_trial["delta"],
            "axis_completed": axis_completed,
            "session_completed": False,
        }

        self._prepare_next_trial()
        feedback["session_completed"] = self.is_complete()
        return feedback

    def get_summary(self) -> dict[str, Any]:
        thresholds: dict[str, float] = {}
        severities: dict[str, float] = {}
        stop_reasons: dict[str, Optional[str]] = {}

        for axis in self.axes:
            sc = self.staircases[axis]
            th = sc.get_threshold()
            thresholds[axis] = round(float(th), 4)
            severities[axis] = round(severity_from_threshold(axis, th), 2)
            stop_reasons[axis] = sc.stop_reason

        rg_axes = [a for a in ("protan", "deutan") if a in severities]
        rg_sev = max((severities[a] for a in rg_axes), default=0.0)
        tritan_sev = severities.get("tritan", 0.0)
        max_sev = max(severities.values())
        notes: list[str] = []

        if max_sev <= 0.15:
            primary = "normal"
            display_deficiency = "Normal Vision"
            severity = 0.0
            notes.append("All discrimination thresholds are within normal trichromatic limits.")
        else:
            if len(self.axes) == 3 and min(severities.values()) >= 0.6:
                # Poor discrimination along every axis, not along one confusion line.
                severity = min(severities.values())
                family = "achromat"
                notes.append(
                    "Discrimination is reduced along all three axes. This can indicate "
                    "achromatopsia, but also an uncalibrated display or inattention."
                )
            elif tritan_sev > rg_sev:
                severity = tritan_sev
                family = "tritan"
            else:
                severity = rg_sev
                family = self._red_green_type(thresholds, notes)

            pct = int(round(severity * 100))
            dichromat = severity >= DICHROMAT_SEVERITY
            names = {
                "deutan": ("deuteranopia", "deuteranomaly", "Deuteranopia (Green-blind)", "Deuteranomaly (Green-weak, {}%)"),
                "protan": ("protanopia", "protanomaly", "Protanopia (Red-blind)", "Protanomaly (Red-weak, {}%)"),
                "tritan": ("tritanopia", "tritanomaly", "Tritanopia (Blue-blind)", "Tritanomaly (Blue-weak, {}%)"),
                "achromat": ("achromatopsia", "achromatomaly", "Achromatopsia (Total color blindness)", "Achromatomaly (Reduced color vision, {}%)"),
            }[family]
            primary = names[0] if dichromat else names[1]
            display_deficiency = names[2] if dichromat else names[3].format(pct)

            elevated = ", ".join(
                f"{a} {thresholds[a]} (normal < {NORMAL_THRESHOLDS[a]})"
                for a in self.axes
                if severities[a] > 0
            )
            notes.insert(0, f"Elevated thresholds: {elevated}.")

        return {
            "user_name": self.user_name,
            "display_name": f"{self.user_name} ({display_deficiency})",
            "primary_deficiency": primary,
            "display_deficiency": display_deficiency,
            "severity": round(float(severity), 2),
            "thresholds": thresholds,
            "severities_by_axis": severities,
            "stop_reasons": stop_reasons,
            "trials": self.trial_counter,
            "simulation": get_simulation_params(primary, severity),
            "notes": " ".join(notes),
        }

    @staticmethod
    def _red_green_type(thresholds: dict[str, float], notes: list[str]) -> str:
        """Protan and deutan confusion lines through white are only ~17 degrees apart, so
        both axes are elevated in either deficiency. The type is the axis that is worse."""
        if "protan" not in thresholds or "deutan" not in thresholds:
            return "protan" if "protan" in thresholds else "deutan"
        p, d = thresholds["protan"], thresholds["deutan"]
        kind = "protan" if p > d else "deutan"
        if max(p, d) / min(p, d) < 1.3:
            notes.append(
                "Red-green deficiency detected, but protan and deutan thresholds are close, "
                f"so the {kind} classification is uncertain."
            )
        return kind
