"""Fits a line to the |S21| that was read off the figures, and saves it in `cases.json`.

    python data/simulated/cst_meshed_plane/fit.py

A line of `length_mm` has solid planes for `solid_end_mm` at both ends. Between them, the impedance, the effective
permittivity and the loss of the copper are free. The copper adds its reactance too, as much as its resistance, and both
go with the square root of the frequency.
"""

from __future__ import annotations
from pathlib import Path
import json
import re

import numpy as np

C0_M_S = 299792458.0
LOSS_HZ = 8e9
DB_PER_NEPER = 20.0 / np.log(10.0)
# The ends over solid copper, from our 2D solver: impedance, εr and dB/m. They are only 7 % of the line.
SOLID_END = (62.75, 1.0, 6.42)


def line(z0_ohms: float, eps_eff: float, loss_db_m: float, length_m: float, f_hz: np.ndarray) -> np.ndarray:
    """ABCD matrices. The impedance and the permittivity are those without loss."""
    beta = 2.0 * np.pi * f_hz * np.sqrt(eps_eff) / C0_M_S
    fades = loss_db_m / DB_PER_NEPER * np.sqrt(f_hz / LOSS_HZ)
    series = np.sqrt(1.0 + 2.0 * fades * (1.0 + 1.0j) / (1.0j * beta))
    angle, z = 1.0j * beta * series * length_m, z0_ohms * series
    rows = [[np.cosh(angle), z * np.sinh(angle)], [np.sinh(angle) / z, np.cosh(angle)]]
    return np.array(rows).transpose(2, 0, 1)


def s21_db(middle: np.ndarray, setup: dict, f_hz: np.ndarray) -> np.ndarray:
    end_m, port = setup["solid_end_mm"] * 1e-3, setup["port_ohms"]
    end = line(*SOLID_END, end_m, f_hz)
    m = end @ line(*middle, setup["length_mm"] * 1e-3 - 2.0 * end_m, f_hz) @ end
    through = 2.0 / (m[:, 0, 0] + m[:, 0, 1] / port + m[:, 1, 0] * port + m[:, 1, 1])
    return 20.0 * np.log10(np.abs(through))


def fit(setup: dict, points: np.ndarray) -> tuple[np.ndarray, float]:
    """The three numbers, and what is left between the fit and the points (rms, dB)."""
    f_hz, values = points[:, 0] * 1e9, points[:, 1]
    found = np.array([100.0, 1.3, 5.0])
    for _ in range(60):
        left = s21_db(found, setup, f_hz) - values
        steps = 1e-5 * np.diag(found)
        slopes = np.array([(s21_db(found + s, setup, f_hz) - values - left) / s.sum() for s in steps]).T
        # A misread point counts less
        weight = (1.0 + (left / 0.03) ** 2) ** -0.25
        found = found - 0.7 * np.linalg.lstsq(slopes * weight[:, None], left * weight, rcond=None)[0]
    return found, float(np.sqrt(np.mean((s21_db(found, setup, f_hz) - values) ** 2)))


def main() -> None:
    path = Path(__file__).with_name("cases.json")
    setup = json.loads(path.read_text(encoding="utf-8"))
    for name, case in setup["cases"].items():
        (z0_ohms, eps_eff, loss), left_db = fit(setup, np.array(case["s21_db"]))
        case["fitted"] = {"z0_ohms": round(z0_ohms, 1), "eps_eff": round(eps_eff, 3), "loss_db_m": round(loss, 2)}
        print(f"{name}: {case['fitted']}, {left_db:.3f} dB rms left")
    text = json.dumps(setup, indent=2, ensure_ascii=False)
    # Each point on one line
    text = re.sub(r"\[\s+(-?[\d.]+),\s+(-?[\d.]+)\s+\]", r"[\1, \2]", text)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
