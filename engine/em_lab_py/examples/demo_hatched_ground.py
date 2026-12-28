"""A differential pair on a flexible board, over a hatched ground plane.

Flexible boards often have a grid of copper bars instead of solid ground, so that they bend. Its openings raise the
impedance, and this shows by how much and what to do about it:

  - solid copper, a fine hatch and a coarse one, solved in 2D;
  - why the impedance rises: what the openings do to the capacitance and the inductance;
  - the trace width that gets the impedance back;
  - ground beside the pair, with vias down to the hatch;
  - with `--simulate`, solid copper and the coarse hatch in 3D on the GPU, in about a minute.

Run from the repository root:
    python engine/em_lab_py/examples/demo_hatched_ground.py
    python engine/em_lab_py/examples/demo_hatched_ground.py --bar-mm 0.15 --gap-mm 0.45
    python engine/em_lab_py/examples/demo_hatched_ground.py --simulate
"""

from __future__ import annotations

import argparse
import time

from em_lab import gpu, transmission_line_2d, transmission_line_3d
from em_lab.line_design import CoplanarGuard, GuardStitchingVias, LineConfig, PlaneHatch
from em_lab.rf_math import LineMode

MM = 1e-3
LOSS_AT_HZ = 10e9


def differential(line: LineConfig) -> LineMode:
    mode = transmission_line_2d.solve(line).tem.modes.differential
    assert mode is not None, "the line is a pair"
    return mode


def compare(lines: dict[str, LineConfig]) -> None:
    """Each line in 2D, a row each."""
    print(f"\n{'':<26}{'copper':>8}{'impedance':>12}{'delay':>12}{'loss at 10 GHz':>17}")
    for name, line in lines.items():
        results = transmission_line_2d.solve(line)
        mode = results.tem.modes.differential
        assert mode is not None, "the line is a pair"
        share = 1.0 if line.hatch_below is None else line.hatch_below.copper_share
        loss = transmission_line_2d.loss(line, results, [LOSS_AT_HZ]).total_db_per_m[0]
        print(
            f"{name:<26}{share:>8.0%}{mode.z0_ohms:>8.1f} ohm"
            f"{mode.delay_s_per_m * 1e10:>6.1f} ps/cm{loss / 100:>11.2f} dB/cm"
        )


def explain(line: LineConfig) -> None:
    """What the openings change. `solve` does these steps by itself."""
    planar = transmission_line_2d.planar(line)
    assert planar is not None, "the line has a hatched plane"
    change = planar.hatch_effect().signal
    print("\nWhat the openings of the coarse hatch do to the pair:")
    print(f"  less copper for the charge:      capacitance {change.capacitance - 1:+.0%}")
    print(f"  a longer way for the current:    inductance  {change.inductance - 1:+.0%}")
    print(f"  so sqrt(L / C) is higher:        impedance   {change.impedance - 1:+.0%}")


def width_for(line: LineConfig, target_ohms: float, tolerance_ohms: float = 0.1) -> LineConfig:
    """`line` with traces as wide as it takes for `target_ohms`, at the same gap."""
    previous, width = line.width_m, 1.1 * line.width_m
    previous_error = differential(line).z0_ohms - target_ohms
    for _ in range(12):
        error = differential(line.replace(width_m=width)).z0_ohms - target_ohms
        if abs(error) <= tolerance_ohms:
            return line.replace(width_m=width)
        step = (previous - width) * error / (error - previous_error)
        previous, previous_error, width = width, error, width + step
    raise RuntimeError(f"no width found for {target_ohms:.0f} ohm")


def simulate(solid: LineConfig, hatched: LineConfig, resolution_m: float) -> None:
    """Both lines in 3D, next to 2D."""
    context = gpu.GpuContext()
    # Without loss in the copper, which would take another run of each line
    settings = solid.settings_3d.replace(resolution_m=resolution_m)
    solid, hatched = (line.replace(settings_3d=settings, copper_roughness_m=None) for line in (solid, hatched))
    # The impedance rises with frequency, so both lines need the same pulse, and are read over the same frequencies
    f_max_hz = transmission_line_3d.run_settings(hatched).f_max_hz
    solid = solid.replace(settings_3d=settings.replace(f_max_hz=f_max_hz))
    start = time.perf_counter()
    over_solid, over_hatch = (transmission_line_3d.simulate(context, line) for line in (solid, hatched))
    print(f"\nIn 3D, in {time.perf_counter() - start:.0f} s:")
    low, high = over_hatch.band_hz
    print(f"  from {low / 1e9:.0f} to {high / 1e9:.0f} GHz     solid     hatched     change")
    in_3d = [results.modes_between(low, high).differential for results in (over_solid, over_hatch)]
    for name, modes in (("2D", [differential(solid), differential(hatched)]), ("3D", in_3d)):
        before, after = modes
        assert before is not None and after is not None
        print(
            f"  {name:<14}{before.z0_ohms:>8.1f} ohm{after.z0_ohms:>8.1f} ohm"
            f"{after.z0_ohms / before.z0_ohms - 1:>+10.1%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--bar-mm", type=float, default=0.2, help="width of the bars of the coarse hatch")
    parser.add_argument("--gap-mm", type=float, default=0.6, help="space between them")
    parser.add_argument("--simulate", action="store_true", help="also run 3D, which needs a GPU")
    parser.add_argument("--resolution-mm", type=float, default=0.015, help="cell size in 3D")
    args = parser.parse_args()

    solid = LineConfig.from_preset("flex_differential")
    assert solid.gap_m is not None, "the preset is a pair"
    print(f"{solid.label}: traces {solid.width_m / MM:.2f} mm wide, {solid.gap_m / MM:.2f} mm apart")

    coarse_hatch = PlaneHatch(args.bar_mm * MM, args.gap_mm * MM)
    fine_hatch = PlaneHatch(0.5 * coarse_hatch.bar_m, 0.5 * coarse_hatch.gap_m)
    coarse = solid.replace(hatch_below=coarse_hatch)
    compare({"solid": solid, "fine hatch": solid.replace(hatch_below=fine_hatch), "coarse hatch": coarse})
    explain(coarse)

    target_ohms = differential(solid).z0_ohms
    wider = width_for(coarse, target_ohms)
    print(f"\nFor {target_ohms:.0f} ohm over the coarse hatch: {wider.width_m / MM:.2f} mm wide traces")

    # The vias of each guard are linked by a strip of ground on the hatch
    vias = GuardStitchingVias(pitch_m=1.0 * MM, via_radius_m=0.1 * MM, inset_from_edge_m=0.25 * MM)
    fence = CoplanarGuard(gap_m=0.1 * MM, guard_width_m=0.5 * MM, stitching=vias)
    fenced = {name: line.replace(coplanar_guard=fence) for name, line in (("solid", solid), ("coarse hatch", coarse))}
    compare({f"{name}, with fence": line for name, line in fenced.items()})

    if args.simulate:
        simulate(solid, coarse, args.resolution_mm * MM)


if __name__ == "__main__":
    main()
