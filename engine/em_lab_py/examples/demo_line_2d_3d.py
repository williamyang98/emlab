"""One PCB line solved in 2D and simulated in 3D, with the results beside each other.

Both take the same `em_lab.line_design.LineConfig`, as the Transmission Line page of the workbench does:

  - 2D solves the fields across the line in a moment. It gives the impedances, the speed and the loss.
  - 3D sends a pulse down the line on the GPU. It adds how the impedance changes with frequency, and what comes back
    from the line and through it.

Run from the repository root:
    python engine/em_lab_py/examples/demo_line_2d_3d.py
    python engine/em_lab_py/examples/demo_line_2d_3d.py --preset microstrip_coplanar_differential
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from em_lab import gpu, transmission_line_2d, transmission_line_3d
from em_lab.line_design import LineConfig
from em_lab.rf_math import LineModes, to_db

MM = 1e-3
LOSS_AT_GHZ = (1.0, 5.0, 10.0, 20.0)


def compare(modes_2d: LineModes, modes_3d: LineModes) -> None:
    """The numbers that both solvers give, for each way that a wave can travel along the line."""
    print(f"\n{'':<28}{'2D':>10}{'3D':>10}{'3D - 2D':>10}")
    for name in ("single", "differential", "common"):
        in_2d, in_3d = getattr(modes_2d, name), getattr(modes_3d, name)
        if in_2d is None or in_3d is None:
            continue
        for what, a, b in (
            ("impedance (ohm)", in_2d.z0_ohms, in_3d.z0_ohms),
            ("effective er", in_2d.eps_eff, in_3d.eps_eff),
            ("delay (ps/cm)", in_2d.delay_s_per_m * 1e10, in_3d.delay_s_per_m * 1e10),
        ):
            label = what if name == "single" else f"{name} {what}"
            print(f"{label:<28}{a:>10.2f}{b:>10.2f}{b / a - 1:>10.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--preset", default="microstrip_single", choices=LineConfig.presets(), metavar="NAME")
    parser.add_argument("--resolution-mm", type=float, help="cell size in 3D (mm), instead of the preset's")
    args = parser.parse_args()

    line = LineConfig.from_preset(args.preset)
    if args.resolution_mm is not None:
        line = line.replace(settings_3d=line.settings_3d.replace(resolution_m=args.resolution_mm * MM))
    gap = "" if line.gap_m is None else f", {line.gap_m / MM:.2f} mm apart"
    print(f"{line.label}: traces {line.width_m / MM:.2f} mm wide{gap}, {line.etch_angle_deg:.0f} degree sides")

    start = time.perf_counter()
    results_2d = transmission_line_2d.solve(line)
    seconds_2d = time.perf_counter() - start

    context = gpu.GpuContext()
    start = time.perf_counter()
    results_3d = transmission_line_3d.simulate(context, line)
    seconds_3d = time.perf_counter() - start
    print(f"Solved in {seconds_2d:.2f} s in 2D and {seconds_3d:.1f} s in 3D")
    compare(results_2d.tem.modes, results_3d.modes)

    # The copper and the dielectrics turn some of the signal into heat. 3D only knows it in the band of its pulse
    loss = transmission_line_2d.loss(line, results_2d, np.array(LOSS_AT_GHZ) * 1e9)
    parts = [loss.dielectric_db_per_m, loss.copper_db_per_m, loss.total_db_per_m]
    in_3d = [np.full(len(LOSS_AT_GHZ), np.nan)] * 3
    if (measured := results_3d.loss) is not None:
        in_3d = [
            np.interp(loss.freqs_hz, measured.freqs_hz, part, left=np.nan, right=np.nan)
            for part in (measured.dielectric_db_per_m, measured.copper_db_per_m, measured.total_db_per_m)
        ]
    print("\nLoss (dB/m)     dielectric     in 3D    copper     in 3D     total     in 3D")
    columns = [column for pair in zip(parts, in_3d) for column in pair]
    for ghz, *losses in zip(LOSS_AT_GHZ, *columns):
        print(f"  at {ghz:>4.0f} GHz    " + "".join(f"{value:>10.2f}" for value in losses))

    network = results_3d.network or results_3d.odd_network
    if network is None:
        return
    f_max_hz = transmission_line_3d.run_settings(line).f_max_hz
    assert f_max_hz is not None
    print(f"\nOnly in 3D: over frequency   {'Z0 (ohm)':>10}{'er':>10}{'S11 (dB)':>10}{'S21 (dB)':>10}")
    for fraction in (0.1, 0.25, 0.5, 0.75):
        i = int(np.argmin(np.abs(network.freqs_hz - fraction * f_max_hz)))
        s11, s21 = to_db(network.s11)[i], to_db(network.s21)[i]
        row = f"{network.z0_port1[i].real:>10.2f}{network.eps_eff[i]:>10.3f}{s11:>10.1f}{s21:>10.2f}"
        print(f"  at {network.freqs_hz[i] / 1e9:>4.0f} GHz                 {row}")


if __name__ == "__main__":
    main()
