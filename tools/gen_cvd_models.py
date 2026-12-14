"""Regenerate cvd_models.py.

Requires the colour-science package (not a runtime dependency of the app):
    pip install colour-science
    python tools/gen_cvd_models.py
"""
from __future__ import annotations
import warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
import colour  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "cvd_models.py"

# Smith & Pokorny XYZ -> LMS (Judd-Vos), as used by Vienot et al. 1999
SMITH_POKORNY = np.array([[0.15514, 0.54312, -0.03286], [-0.15514, 0.45684, 0.03286], [0, 0, 0.01608]])
RGB_TO_LMS = SMITH_POKORNY @ colour.RGB_COLOURSPACES["sRGB"].matrix_RGB_to_XYZ
LMS_TO_RGB = np.linalg.inv(RGB_TO_LMS)
WHITE = RGB_TO_LMS @ np.ones(3)
CMFS = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]


def projection(missing: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Linear-RGB matrix replacing cone `missing` by the plane through origin, a and b."""
    n = np.cross(a, b)
    p = np.eye(3)
    p[missing] = 0
    for o in (i for i in range(3) if i != missing):
        p[missing, o] = -n[o] / n[missing]
    return LMS_TO_RGB @ p @ RGB_TO_LMS


def brettel_tritan() -> dict:
    a485, a660 = SMITH_POKORNY @ CMFS[485], SMITH_POKORNY @ CMFS[660]
    h1, h2 = projection(2, WHITE, a485), projection(2, WHITE, a660)
    # Separating plane contains the white axis and the projection direction (S axis).
    n_lms = np.cross(WHITE, np.array([0.0, 0.0, 1.0]))
    if n_lms @ a485 < 0:
        n_lms = -n_lms  # orient so that dot >= 0 selects the 485 nm wing (h1)
    n_rgb = RGB_TO_LMS.T @ n_lms
    return {"h1": h1, "h2": h2, "sep_normal": n_rgb / np.abs(n_rgb).max()}


def fmt(m, ind: str) -> str:
    rows = "".join(f"{ind}    [{', '.join(f'{v:.6f}' for v in r)}],\n" for r in np.asarray(m))
    return f"[\n{rows}{ind}]"


def main() -> None:
    # Sanity check: the same pipeline should reproduce the published Vienot 1999 matrices.
    vienot_protan = projection(0, WHITE, RGB_TO_LMS @ np.array([0.0, 0.0, 1.0]))
    assert abs(vienot_protan[0, 0] - 0.11238) < 0.01, vienot_protan

    lines = [Path(__file__).with_name("cvd_models_header.txt").read_text().rstrip(), ""]
    lines.append("MACHADO_2009: dict[str, dict[float, list[list[float]]]] = {")
    for kind, table in colour.blindness.CVD_MATRICES_MACHADO2010.items():
        lines.append(f'    "{kind.lower()}": {{')
        for s, m in table.items():
            lines.append(f"        {s:.1f}: {fmt(m, '        ')},")
        lines.append("    },")
    lines.append("}\n")
    b = brettel_tritan()
    lines.append("# dot(sep_normal, rgb_linear) >= 0 -> project with h1 (485 nm wing), else h2 (660 nm wing)")
    lines.append("BRETTEL_TRITAN: dict[str, list] = {")
    lines.append(f'    "h1": {fmt(b["h1"], "    ")},')
    lines.append(f'    "h2": {fmt(b["h2"], "    ")},')
    lines.append(f'    "sep_normal": [{", ".join(f"{v:.6f}" for v in b["sep_normal"])}],')
    lines.append("}\n")
    lines.append("# Rec. 709 / sRGB relative luminance weights for linear RGB (achromatopsia).")
    lines.append("LUMINANCE_WEIGHTS: list[float] = [0.212656, 0.715158, 0.072186]\n")
    OUT.write_text("\n".join(lines))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
