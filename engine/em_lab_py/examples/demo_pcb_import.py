"""Impedance profiling along single-ended and differential PCB traces with via jumps (CPU).

Demonstrates `em_lab.pcb_import`:
  1. Serialises and reloads a `PcbBoard` JSON manifest (the canonical 2D-vector IR).
  2. Walks a 4-layer single-ended trace (`F.Cu` -> 45-deg bend -> ground-plane cutout -> PTH via
     with 2 return vias -> `B.Cu`), slicing perpendicular 2D cross-sections into `electrostatic_2d`
     and cascading the via jump via `via_25d` for broadband S-parameters and TDR.
  3. Walks a 4-layer differential pair (`USB_DP` / `USB_DN`) with fanout and a differential via
     jump flanked by 4 ground return vias.

Run from the repository root (needs no GPU):
    python engine/em_lab_py/examples/demo_pcb_import.py
"""

from __future__ import annotations

import time

from em_lab import pcb_import
from em_lab.pcb_import import CrossSectionConfig, PcbBoard, TraceProfileResults
from em_lab.rf_math import to_db


def print_report(title: str, res: TraceProfileResults, elapsed_s: float) -> None:
    zs = [s.primary_z_ohms for s in res.samples]
    in_band = (res.freqs_hz > 0.0) & (res.freqs_hz <= 20e9)
    worst_s11_db = float(to_db(res.s11[in_band]).max())
    worst_s21_db = float(to_db(res.s21[in_band]).min())
    tdr_z = res.tdr_distance_z_ohms
    print(f"\n=== {title} ({elapsed_s * 1e3:.0f} ms) ===")
    print(
        f"  Nets: {', '.join(res.net_names)} | Target: {res.target_z0_ohms:.0f} ohm | "
        f"Length: {res.total_length_m * 1e3:.2f} mm | Slices: {len(res.samples)} | "
        f"Via jumps: {len(res.via_jumps)}"
    )
    print(f"  2D cross-section Z range: {min(zs):.1f} .. {max(zs):.1f} ohm")
    print(f"  Cascaded TDR Z range:     {float(tdr_z.min()):.1f} .. {float(tdr_z.max()):.1f} ohm")
    print(f"  Broadband (<=20 GHz):     worst |S11| = {worst_s11_db:.1f} dB, worst |S21| = {worst_s21_db:.2f} dB")
    for idx, vj in enumerate(res.via_jumps, 1):
        pitch = f", pitch={vj.via_pitch_m * 1e3:.2f} mm" if vj.via_pitch_m is not None else ""
        print(
            f"  Via #{idx} @ s={vj.distance_m * 1e3:.2f} mm (L{vj.entry_layer}->L{vj.exit_layer}): "
            f"Z={vj.z0_ohms:.1f} ohm, barrel alone {vj.core_z_ohms:.1f} ohm, drill={vj.drill_diameter_m * 1e3:.2f} mm, "
            f"antipad={vj.antipad_diameter_m * 1e3:.2f} mm, return_vias={vj.return_via_count}{pitch}"
        )


def main() -> None:
    cuts = CrossSectionConfig(sample_step_m=0.5e-3)

    # 1. Single-ended trace with ground-plane cutout + 45-degree bend + PTH via jump
    se_board = PcbBoard.from_json(PcbBoard.demo_4layer_single_ended().to_json())
    t0 = time.perf_counter()
    se_res = pcb_import.analyze_trace(se_board, "SIG1", cuts=cuts)
    print_report("4-Layer Single-Ended Trace (with GND cutout + via jump)", se_res, time.perf_counter() - t0)

    # 2. Differential pair with fanout + differential via jump
    diff_board = PcbBoard.from_json(PcbBoard.demo_4layer_differential().to_json())
    t0 = time.perf_counter()
    diff_res = pcb_import.analyze_differential_pair(diff_board, "USB_DP", "USB_DN", cuts=cuts)
    print_report("4-Layer Differential Pair (with fanout + diff via jump)", diff_res, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
