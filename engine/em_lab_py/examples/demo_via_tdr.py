"""Time-domain reflectometry of a via through a 4-layer board, simulated in 3D on the GPU.

Shows `em_lab.via_3d` next to the 2D reference in `em_lab.rf_math`:

  - a via in a cage of ground vias, run while printing its progress;
  - the impedance of each section of the signal path, read off the TDR trace;
  - the same via with a larger antipad, which takes capacitance away from its pads.

Run from the repository root:
    python engine/em_lab_py/examples/demo_via_tdr.py
    python engine/em_lab_py/examples/demo_via_tdr.py --resolution-mm 0.05   # slower, more accurate
    python engine/em_lab_py/examples/demo_via_tdr.py --csv tdr.csv          # the traces, to plot
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from em_lab import gpu
from em_lab.rf_math import TdrProfile, to_db
from em_lab.via_25d import CoaxAnalytics
from em_lab.via_3d import Via3dResults, Via3dSimulation, ViaConfig

MM = 1e-3


def run(context: gpu.GpuContext, name: str, config: ViaConfig) -> Via3dResults:
    sim = Via3dSimulation(context.stream(), config)
    nx, ny, nz = sim.simulation.size
    print(f"\n{name}: {nx} x {ny} x {nz} cells, {sim.total_steps} steps")
    start = time.perf_counter()
    for percent in range(10, 101, 10):
        target = sim.total_steps * percent // 100
        sim.step(target - sim.simulation.current_step)
        print(f"\r  {percent:3d}%  {time.perf_counter() - start:5.1f} s", end="", flush=True)
    results = sim.run()  # nothing left to step: waits for the last samples
    print()
    return results


def report(results: Via3dResults) -> TdrProfile:
    tdr = results.tdr
    assert tdr is not None and results.freqs_hz is not None and results.s11 is not None
    print("  section               length    round trip      min    mean     max")
    for r in tdr.regions:
        print(
            f"  {r.name:<18}{(r.end_m - r.start_m) / MM:7.2f} mm"
            f"{(r.end_s - r.start_s) * 1e12:10.1f} ps"
            f"{r.min_ohms:10.1f}{r.mean_ohms:8.1f}{r.max_ohms:8.1f} ohm"
        )
    s11_db = to_db(results.s11)
    print(f"  worst |S11| below 10 GHz: {s11_db[results.freqs_hz < 10e9].max():.1f} dB")
    print(f"  ringing left at the end: {results.tail_pct_of_peak:.2f}% of the peak")
    return tdr


def save(path: str, profiles: dict[str, TdrProfile]) -> None:
    """One row per sample along the path: run, round trip, distance and impedance."""
    with open(path, "w", encoding="utf-8") as file:
        file.write("run,round_trip_ps,distance_mm,z_ohms\n")
        for name, tdr in profiles.items():
            assert tdr.distance_m is not None and tdr.overall is not None
            on_path = (tdr.time_s >= 0) & (tdr.time_s <= tdr.overall.end_s)
            rows = zip(tdr.time_s[on_path], tdr.distance_m[on_path], tdr.z_ohms[on_path])
            file.writelines(f"{name},{t * 1e12:.3f},{d / MM:.4f},{z:.3f}\n" for t, d, z in rows)
    print(f"\nSaved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--resolution-mm", type=float, default=0.1)
    parser.add_argument("--csv", metavar="FILE", help="save the TDR traces")
    args = parser.parse_args()

    via = ViaConfig.coax_4layer().replace(resolution_m=args.resolution_mm * MM)
    context = gpu.GpuContext()
    profiles = {}
    for name, config in {
        "1.4 mm antipads": via,
        "1.8 mm antipads": via.replace(antipad_diameter_m=1.8 * MM),
    }.items():
        results = run(context, name, config)
        profiles[name] = report(results)

    reference = via.core_analytics()
    assert isinstance(reference, CoaxAnalytics)
    print(f"\nThe via's core as a long line, solved in 2D: {reference.z0_ohms:.1f} ohm")
    if args.csv:
        save(args.csv, profiles)


if __name__ == "__main__":
    main()
