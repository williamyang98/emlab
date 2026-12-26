"""Custom Python optimiser built on top of `em_lab.via_25d` (CPU) and `em_lab.via_3d` (GPU).

Demonstrates the **Study -> Design -> Solver** pattern in `em_lab`:

  - **Study (your Python code)**: define any custom objective (here: TDR peak deviation plus
    worst |S11| below 15 GHz) and drive it with your own optimiser (a tiny pure-NumPy
    Nelder-Mead simplex here, easily swapped for SciPy, Optuna, or PyTorch).
  - **Design**: reuse `ViaConfig` / `Via25dConfig` presets (or substitute your own custom
    `ContinuousScene` geometry).
  - **Solver**: explore rapidly on the CPU with `em_lab.via_25d.solve` (~50-250 ms per run
    with `maturin develop --release`; a debug build takes seconds),
    then optionally verify the winning design on the GPU with `em_lab.via_3d.simulate`.

Run from the repository root (CPU-only by default, a few seconds with a release build):
    python engine/em_lab_py/examples/demo_via_optimiser.py
    python engine/em_lab_py/examples/demo_via_optimiser.py --preset 4_layer_through_hole_differential
    python engine/em_lab_py/examples/demo_via_optimiser.py --verify-3d
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import numpy as np

from em_lab import gpu, via_25d, via_3d
from em_lab.rf_math import to_db
from em_lab.via_25d import Via25dConfig, Via25dResults
from em_lab.via_3d import ViaConfig

MM = 1e-3
S11_BAND_HZ = 15e9


def build_candidate(base: ViaConfig, ring_m: float, antipad_m: float, pitch_m: float | None) -> ViaConfig:
    """Apply candidate dimensions while keeping the antipad clear of the return vias."""
    max_antipad = 2 * (ring_m - 0.05 * MM) - base.return_vias.via.diameter_m
    clamped_antipad = min(antipad_m, max(max_antipad, base.drill_diameter_m + 0.16 * MM))
    changes: dict[str, object] = {
        "return_vias": base.return_vias.replace(distance_m=ring_m),
        "antipad_diameter_m": clamped_antipad,
    }
    if pitch_m is not None:
        changes["via_pitch_m"] = pitch_m
    return base.replace(**changes)  # type: ignore[arg-type]


def custom_objective(results: Via25dResults, target_ohms: float) -> tuple[float, float, float]:
    """Custom multi-objective score: TDR peak deviation (ohms) + |S11| penalty below 15 GHz.

    Returns `(score, tdr_peak_err_ohms, worst_s11_db)`.
    """
    tdr = results.tdr
    overall = tdr.overall
    assert overall is not None
    tdr_peak_err = max(abs(overall.min_ohms - target_ohms), abs(overall.max_ohms - target_ohms))

    in_band = (results.freqs_hz > 0.0) & (results.freqs_hz <= S11_BAND_HZ)
    worst_s11_db = float(to_db(results.s11[in_band]).max())

    # Penalise |S11| worse than -20 dB alongside TDR ripple.
    s11_penalty = max(0.0, worst_s11_db + 20.0) * 0.5
    return tdr_peak_err + s11_penalty, tdr_peak_err, worst_s11_db


def nelder_mead(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    max_evals: int = 24,
) -> tuple[np.ndarray, float]:
    """Compact bounded Nelder-Mead simplex search (pure NumPy, zero extra dependencies)."""
    n = len(x0)
    clamp = lambda x: np.clip(x, lo, hi)
    simplex = [clamp(x0.copy())]
    for i in range(n):
        v = x0.copy()
        step = 0.12 * (hi[i] - lo[i])
        v[i] = clamp(v + np.eye(n)[i] * step)[i]
        if abs(v[i] - x0[i]) < 1e-9:
            v[i] = clamp(v - np.eye(n)[i] * step)[i]
        simplex.append(v)

    vals = [f(v) for v in simplex]
    evals = len(vals)

    while evals < max_evals:
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        centroid = np.mean(simplex[:-1], axis=0)

        # Reflection
        xr = clamp(centroid + (centroid - simplex[-1]))
        fr = f(xr)
        evals += 1
        if vals[0] <= fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
            continue

        # Expansion
        if fr < vals[0] and evals < max_evals:
            xe = clamp(centroid + 2.0 * (xr - centroid))
            fe = f(xe)
            evals += 1
            if fe < fr:
                simplex[-1], vals[-1] = xe, fe
            else:
                simplex[-1], vals[-1] = xr, fr
            continue

        # Contraction
        if evals < max_evals:
            xc = clamp(centroid + 0.5 * (simplex[-1] - centroid))
            fc = f(xc)
            evals += 1
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
                continue

        # Shrink toward best
        for i in range(1, n + 1):
            if evals >= max_evals:
                break
            simplex[i] = clamp(simplex[0] + 0.5 * (simplex[i] - simplex[0]))
            vals[i] = f(simplex[i])
            evals += 1

    best = int(np.argmin(vals))
    return simplex[best], vals[best]


def main() -> None:
    preset_names = list(Via25dConfig.presets())
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--preset",
        default="4_layer_through_hole",
        choices=preset_names,
        help="Via preset to optimise",
    )
    parser.add_argument("--max-evals", type=int, default=20, help="2.5D evaluations budget")
    parser.add_argument("--verify-3d", action="store_true", help="Verify before/after on GPU FDTD")
    parser.add_argument("--resolution-mm", type=float, default=0.1, help="3D FDTD cell size (mm)")
    args = parser.parse_args()

    base_25d = Via25dConfig.from_preset(args.preset)
    base = base_25d.via
    target = base.port_ohms
    is_diff = base.via_pitch_m is not None

    print(f"Preset: {args.preset} (target {target:.0f} ohm)")
    # Query valid geometric bounds directly from Rust's ViaConfig::param_bounds
    param_names = ["return_via_distance_m", "antipad_diameter_m"]
    x0_vals = [base.return_vias.distance_m, base.antipad_diameter_m]
    if is_diff:
        assert base.via_pitch_m is not None
        param_names.append("via_pitch_m")
        x0_vals.append(base.via_pitch_m)
    bounds = [base.param_bounds(name) for name in param_names]
    x0 = np.array(x0_vals)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])

    best_cfg: list[ViaConfig] = [base]
    best_score = [float("inf")]
    n_eval = [0]
    t0 = time.perf_counter()

    def evaluate(x: np.ndarray) -> float:
        n_eval[0] += 1
        pitch = float(x[2]) if is_diff else None
        try:
            cand = build_candidate(base, float(x[0]), float(x[1]), pitch)
            res = via_25d.solve(base_25d.replace(via=cand))
        except ValueError:
            return 1e6
        score, peak_err, s11_db = custom_objective(res, target)
        if score < best_score[0]:
            best_score[0] = score
            best_cfg[0] = cand
            mark = " *best*"
        else:
            mark = ""
        pitch_str = f"  P={cand.via_pitch_m / MM:.3f}" if cand.via_pitch_m is not None else ""
        print(
            f"  [{n_eval[0]:2d}] Rc={cand.return_vias.distance_m / MM:.3f} mm"
            f"  Da={cand.antipad_diameter_m / MM:.3f} mm{pitch_str}"
            f"  | TDR err={peak_err:4.1f} ohm  S11={s11_db:5.1f} dB  score={score:5.2f}{mark}"
        )
        return score

    print("\nRunning custom Python Nelder-Mead study on em_lab.via_25d (CPU)...")
    nelder_mead(evaluate, x0, lo, hi, max_evals=args.max_evals)
    elapsed = time.perf_counter() - t0
    opt = best_cfg[0]
    print(f"\nFinished {n_eval[0]} 2.5D solves in {elapsed:.2f} s.")
    print(
        f"Best design: Rc={opt.return_vias.distance_m / MM:.3f} mm,"
        f" Da={opt.antipad_diameter_m / MM:.3f} mm"
        + (f", P={opt.via_pitch_m / MM:.3f} mm" if opt.via_pitch_m is not None else "")
    )

    if args.verify_3d:
        print(f"\nVerifying Original vs Optimised in 3D FDTD ({args.resolution_mm} mm GPU mesh)...")
        ctx = gpu.GpuContext()
        for label, cfg in [("Original", base), ("Optimised", opt)]:
            r3d = via_3d.simulate(ctx, cfg.replace(resolution_m=args.resolution_mm * MM))
            assert r3d.tdr is not None and r3d.tdr.overall is not None
            assert r3d.freqs_hz is not None and r3d.s11 is not None
            in_band = (r3d.freqs_hz > 0.0) & (r3d.freqs_hz <= S11_BAND_HZ)
            s11_db = float(to_db(r3d.s11[in_band]).max())
            print(
                f"  {label:<10} TDR [{r3d.tdr.overall.min_ohms:.1f}, {r3d.tdr.overall.max_ohms:.1f}] ohm"
                f"  worst |S11| (<15 GHz) = {s11_db:.1f} dB"
            )


if __name__ == "__main__":
    main()
