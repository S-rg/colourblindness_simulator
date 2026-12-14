"""Colour vision deficiency simulation.

Models (all applied to linear sRGB):
* protan / deutan: Machado et al. 2009, interpolated between the tabulated severities.
* tritan: Brettel et al. 1997 two-half-plane projection, blended with the original by severity.
* achromat: projection onto relative luminance, blended with the original by severity.

Every model is expressed in one form so the server and the WebGL camera shader share it:

    H   = h1 if dot(sep_normal, rgb) >= 0 else h2
    out = mix * (H @ rgb) + (1 - mix) * rgb

Single-matrix models just set h1 == h2.
"""
from __future__ import annotations
import argparse
import sys
from typing import Any
import numpy as np

from cvd_models import BRETTEL_TRITAN, LUMINANCE_WEIGHTS, MACHADO_2009


CVD_BASE_TYPES: dict[str, str] = {
    "deuteranopia": "deutan",
    "deuteranomaly": "deutan",
    "protanopia": "protan",
    "protanomaly": "protan",
    "tritanopia": "tritan",
    "tritanomaly": "tritan",
    "achromatopsia": "achromat",
    "achromatomaly": "achromat",
}

# Types accepted wherever a deficiency is named; "normal" means no simulation.
SUPPORTED_TYPES: list[str] = ["normal", *CVD_BASE_TYPES]

_MACHADO = {
    "protan": {s: np.array(m, dtype=np.float64) for s, m in MACHADO_2009["protanomaly"].items()},
    "deutan": {s: np.array(m, dtype=np.float64) for s, m in MACHADO_2009["deuteranomaly"].items()},
}
_IDENTITY = np.eye(3, dtype=np.float64)
_ACHROMAT = np.tile(np.array(LUMINANCE_WEIGHTS, dtype=np.float64), (3, 1))
_ANY_SIDE = np.zeros(3, dtype=np.float64)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )


def linear_to_srgb(rgb_lin: np.ndarray) -> np.ndarray:
    rgb_lin = np.clip(rgb_lin, 0.0, 1.0)
    return np.where(
        rgb_lin <= 0.0031308,
        rgb_lin * 12.92,
        1.055 * (rgb_lin ** (1.0 / 2.4)) - 0.055,
    )


def _machado_matrix(base: str, severity: float) -> np.ndarray:
    table = _MACHADO[base]
    pos = severity * 10.0
    lo = int(np.floor(pos))
    if lo >= 10:
        return table[1.0].copy()
    frac = pos - lo
    a, b = table[round(lo / 10, 1)], table[round((lo + 1) / 10, 1)]
    return (1.0 - frac) * a + frac * b


def get_simulation_params(cb_type: str = "deuteranopia", severity: float = 1.0) -> dict[str, Any]:
    """Return the simulation for a deficiency type and severity (0..1) in the shared
    {h1, h2, sep_normal, mix} form (see module docstring)."""
    key = (cb_type or "").strip().lower()
    if key != "normal" and key not in CVD_BASE_TYPES:
        raise ValueError(f"Unknown CVD type '{cb_type}'. Supported: {SUPPORTED_TYPES}")
    s = float(np.clip(severity, 0.0, 1.0))

    if key == "normal" or s == 0.0:
        h1 = h2 = _IDENTITY
        normal, mix = _ANY_SIDE, 1.0
    else:
        base = CVD_BASE_TYPES[key]
        if base in _MACHADO:
            h1 = h2 = _machado_matrix(base, s)
            normal, mix = _ANY_SIDE, 1.0
        elif base == "tritan":
            h1 = np.array(BRETTEL_TRITAN["h1"], dtype=np.float64)
            h2 = np.array(BRETTEL_TRITAN["h2"], dtype=np.float64)
            normal, mix = np.array(BRETTEL_TRITAN["sep_normal"], dtype=np.float64), s
        else:
            h1 = h2 = _ACHROMAT
            normal, mix = _ANY_SIDE, s

    return {
        "type": key,
        "severity": s,
        "h1": np.round(h1, 6).tolist(),
        "h2": np.round(h2, 6).tolist(),
        "sep_normal": np.round(normal, 6).tolist(),
        "mix": mix,
    }


def params_for_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Simulation params for a saved profile. Older profiles also carry a `custom_matrix`
    built from incorrect matrices; it is ignored in favour of type + severity."""
    return get_simulation_params(
        profile.get("primary_deficiency", "normal"),
        float(profile.get("severity", 0.0)),
    )


def apply_simulation_linear(rgb_lin: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Apply simulation params to linear RGB values of shape (..., 3)."""
    h1 = np.asarray(params["h1"], dtype=np.float32)
    h2 = np.asarray(params["h2"], dtype=np.float32)
    normal = np.asarray(params["sep_normal"], dtype=np.float32)
    mix = np.float32(params["mix"])
    rgb_lin = np.asarray(rgb_lin, dtype=np.float32)

    out = rgb_lin @ h1.T
    if not np.array_equal(h1, h2):
        side = (rgb_lin @ normal) >= 0.0
        out = np.where(side[..., None], out, rgb_lin @ h2.T)
    return mix * out + (1.0 - mix) * rgb_lin


def convert_image(
    image: np.ndarray,
    severity: float = 1.0,
    cb_type: str = "deuteranopia",
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Simulate CVD on an (H, W, 3) or (H, W, 4) image. Alpha is passed through unchanged."""
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"Expected image with shape (H, W, 3) or (H, W, 4), got {image.shape}")
    if params is None:
        params = get_simulation_params(cb_type, severity)

    alpha = image[..., 3:] if image.shape[2] == 4 else None
    rgb = image[..., :3]
    if image.dtype == np.uint8:
        rgb_norm = rgb.astype(np.float32) / 255.0
    else:
        rgb_norm = np.clip(rgb.astype(np.float32), 0.0, 1.0)

    sim_lin = np.clip(apply_simulation_linear(srgb_to_linear(rgb_norm), params), 0.0, 1.0)
    sim_srgb = linear_to_srgb(sim_lin)
    out = np.clip(np.round(sim_srgb * 255.0), 0, 255).astype(np.uint8)

    if alpha is not None:
        alpha_u8 = alpha if image.dtype == np.uint8 else np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
        out = np.concatenate([out, alpha_u8], axis=-1)
    return out


def load_image_array(source) -> np.ndarray:
    """Open an image file/stream as an RGB or RGBA uint8 array, applying EXIF orientation
    so the result matches what browsers display."""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(source))
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    return np.array(img.convert("RGBA" if has_alpha else "RGB"))


if __name__ == "__main__":
    from PIL import Image
    import profiles

    parser = argparse.ArgumentParser(description="Simulate color blindness on an image.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument(
        "--profile",
        default=None,
        help="Optional saved profile name (overrides --type and --severity).",
    )
    parser.add_argument(
        "--type",
        default="deuteranopia",
        choices=list(CVD_BASE_TYPES.keys()),
        help="Color blindness type (default: deuteranopia).",
    )
    parser.add_argument(
        "--severity",
        type=float,
        default=1.0,
        help="Severity from 0.0 to 1.0 (default: 1.0).",
    )
    parser.add_argument("--out", default="simulated.png", help="Output image path.")
    args = parser.parse_args()

    arr = load_image_array(args.image)

    if args.profile:
        prof = profiles.load_profile(args.profile)
        if not prof:
            print(f"Profile '{args.profile}' not found.", file=sys.stderr)
            sys.exit(1)
        sim_arr = convert_image(arr, params=params_for_profile(prof))
        desc = f"profile '{args.profile}' ({prof.get('display_name', '')})"
    else:
        sim_arr = convert_image(arr, severity=args.severity, cb_type=args.type)
        desc = f"{args.type}, severity={args.severity}"

    Image.fromarray(sim_arr).save(args.out)
    print(f"Saved simulated image ({desc}) to {args.out}")
