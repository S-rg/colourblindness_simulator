from __future__ import annotations
import datetime
import json
import math
from pathlib import Path
from typing import Any, Optional

from sim import SUPPORTED_TYPES


PROFILES_DIR = Path(__file__).resolve().parent / "profiles"

MAX_TEXT_LENGTH = 300


def _preset(name: str, display: str, deficiency: str, severity: float, notes: str) -> dict[str, Any]:
    return {
        "profile_name": name,
        "display_name": display,
        "is_preset": True,
        "primary_deficiency": deficiency,
        "severity": severity,
        "notes": notes,
    }


DEFAULT_PRESETS: dict[str, dict[str, Any]] = {
    p["profile_name"]: p
    for p in [
        _preset("preset_normal", "Normal Vision", "normal", 0.0, "Standard trichromatic vision."),
        _preset("preset_deuteranopia", "Deuteranopia (Green-blind, 100%)", "deuteranopia", 1.0,
                "Missing M (green) cones. Machado et al. 2009."),
        _preset("preset_protanopia", "Protanopia (Red-blind, 100%)", "protanopia", 1.0,
                "Missing L (red) cones. Machado et al. 2009."),
        _preset("preset_tritanopia", "Tritanopia (Blue-blind, 100%)", "tritanopia", 1.0,
                "Missing S (blue) cones. Brettel et al. 1997."),
        _preset("preset_deuteranomaly_50", "Deuteranomaly (Green-weak, 50%)", "deuteranomaly", 0.5,
                "Shifted M cone sensitivity at 50% severity. Machado et al. 2009."),
        _preset("preset_achromatopsia", "Achromatopsia (Total color blindness)", "achromatopsia", 1.0,
                "Monochrome vision based on relative luminance."),
    ]
}


class ProfileError(ValueError):
    pass


class ProfileExistsError(ProfileError):
    pass


def ensure_profiles_dir() -> Path:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    return PROFILES_DIR


def sanitize_profile_name(name: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in str(name).strip())
    cleaned = cleaned.strip("_")[:64]
    if not cleaned:
        cleaned = f"profile_{int(datetime.datetime.now().timestamp())}"
    return cleaned.lower()


def _clean_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ProfileError("Text fields must be strings")
    return value.strip()[:MAX_TEXT_LENGTH]


def _validate(profile_data: dict[str, Any]) -> dict[str, Any]:
    deficiency = profile_data.get("primary_deficiency", "normal")
    if deficiency not in SUPPORTED_TYPES:
        raise ProfileError(f"primary_deficiency must be one of {SUPPORTED_TYPES}")

    try:
        severity = float(profile_data.get("severity", 0.0))
    except (TypeError, ValueError):
        raise ProfileError("severity must be a number")
    if not math.isfinite(severity) or not 0.0 <= severity <= 1.0:
        raise ProfileError("severity must be between 0 and 1")

    thresholds = profile_data.get("thresholds") or {}
    if not isinstance(thresholds, dict) or len(thresholds) > 3:
        raise ProfileError("thresholds must be an object with at most 3 axes")
    clean_thresholds: dict[str, float] = {}
    for axis, value in thresholds.items():
        if axis not in ("protan", "deutan", "tritan"):
            raise ProfileError(f"Unknown threshold axis '{axis}'")
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ProfileError("threshold values must be numbers")
        if not math.isfinite(v) or v < 0:
            raise ProfileError("threshold values must be non-negative numbers")
        clean_thresholds[axis] = v

    return {
        "primary_deficiency": deficiency,
        "severity": severity,
        "thresholds": clean_thresholds,
        "display_name": _clean_text(profile_data.get("display_name")),
        "notes": _clean_text(profile_data.get("notes")),
    }


def save_profile(name: str, profile_data: dict[str, Any], overwrite: bool = False) -> dict[str, Any]:
    """Validate and save a profile. Raises ProfileError on bad data and ProfileExistsError
    if a profile with this name exists and `overwrite` is false."""
    ensure_profiles_dir()
    clean_name = sanitize_profile_name(name)
    if clean_name in DEFAULT_PRESETS:
        raise ProfileError("That name is reserved for a built-in preset")

    fields = _validate(profile_data)
    file_path = PROFILES_DIR / f"{clean_name}.json"
    if file_path.exists() and not overwrite:
        raise ProfileExistsError(f"A profile named '{clean_name}' already exists")

    data = {
        "profile_name": clean_name,
        "display_name": fields["display_name"] or str(name)[:MAX_TEXT_LENGTH],
        "is_preset": False,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "primary_deficiency": fields["primary_deficiency"],
        "severity": fields["severity"],
        "thresholds": fields["thresholds"],
        "notes": fields["notes"],
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data


def load_profile(name: str) -> Optional[dict[str, Any]]:
    clean_name = sanitize_profile_name(name)
    if clean_name in DEFAULT_PRESETS:
        return DEFAULT_PRESETS[clean_name].copy()

    file_path = PROFILES_DIR / f"{clean_name}.json"
    if not file_path.is_file():
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def list_profiles() -> list[dict[str, Any]]:
    ensure_profiles_dir()
    results: list[dict[str, Any]] = []

    for preset in DEFAULT_PRESETS.values():
        results.append(preset.copy())

    for p in sorted(PROFILES_DIR.glob("*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            results.append(
                {
                    "profile_name": data.get("profile_name", p.stem),
                    "display_name": data.get("display_name", p.stem),
                    "is_preset": False,
                    "created_at": data.get("created_at"),
                    "primary_deficiency": data.get("primary_deficiency", "normal"),
                    "severity": data.get("severity", 0.0),
                    "notes": data.get("notes", ""),
                }
            )
        except Exception:
            continue

    return results


def delete_profile(name: str) -> bool:
    clean_name = sanitize_profile_name(name)
    if clean_name in DEFAULT_PRESETS:
        return False

    file_path = PROFILES_DIR / f"{clean_name}.json"
    if file_path.is_file():
        file_path.unlink()
        return True
    return False
