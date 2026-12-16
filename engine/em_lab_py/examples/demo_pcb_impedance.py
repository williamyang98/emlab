"""Impedance of the traces and vias of one 4-layer board, solved in 2D on the CPU.

Shows `em_lab.transmission_line_2d` and `em_lab.via_2d` next to the closed-form references in
`em_lab.rf_math`, and what those leave out:

  - a sweep of the trace width, solved in parallel threads, against Hammerstad-Jensen;
  - the same trace with a solder mask, etched sides and a coplanar ground, which have no formula;
  - a differential pair, against Kirschning-Jansen;
  - a differential via in a cage of ground vias, against a boundary-element solution;
  - a whole via through the board, as a lumped capacitance and inductance.

Run from the repository root (needs no GPU):
    python engine/em_lab_py/examples/demo_pcb_impedance.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from em_lab import transmission_line_2d, via_2d
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup, StackupLayer
from em_lab.rf_math import CoupledMicrostripAnalytics, DiffCoaxAnalytics, microstrip_hammerstad_jensen
from em_lab.transmission_line_2d import CoplanarGuard2d, TransmissionLine2dConfig
from em_lab.via_2d import StitchingCage2d, ViaCopperSpec, ViaSide2dConfig, ViaTop2dConfig

MM = 1e-3
PREPREG_M, EPSILON_R = 0.2 * MM, 4.2

BOARD = PcbStackup.standard_4layer(PREPREG_M, EPSILON_R, 1.0 * MM, 4.4, COPPER_OZ_M)


def traces() -> None:
    line = TransmissionLine2dConfig(
        stackup=BOARD, resolution_m=0.015 * MM, max_cell_m=0.2 * MM, side_margin_m=1.5 * MM
    )
    widths = [w * MM for w in (0.2, 0.3, 0.4, 0.5, 0.6)]
    with ThreadPoolExecutor() as pool:  # solving releases the GIL
        results = list(pool.map(transmission_line_2d.solve, [line.replace(width_m=w) for w in widths]))

    print("Trace on the top layer     solved Z0   Hammerstad-Jensen")
    for width, result in zip(widths, results):
        formula = microstrip_hammerstad_jensen(width, PREPREG_M, EPSILON_R, COPPER_OZ_M)
        print(f"  {width / MM:.1f} mm wide          {result.tem.z0_ohms:7.1f} ohm {formula.z0_ohms:9.1f} ohm")

    mask = StackupLayer.dielectric("Solder mask", 0.025 * MM, 3.5, solder_mask=True)
    bare = line.replace(width_m=0.4 * MM)
    masked = bare.replace(stackup=PcbStackup([mask, *BOARD.layers, mask]))
    etched = masked.replace(etch_angle_deg=65.0)
    guarded = etched.replace(coplanar_guard=CoplanarGuard2d(gap_m=0.15 * MM))
    print("\n0.4 mm trace, as built")
    for name, config in [
        ("bare copper", bare),
        ("+ solder mask", masked),
        ("+ 65 degree etch", etched),
        ("+ coplanar ground", guarded),
    ]:
        print(f"  {name:<20}{transmission_line_2d.solve(config).tem.z0_ohms:7.1f} ohm")

    pair = line.replace(width_m=0.3 * MM, gap_m=0.2 * MM)
    tem, formula_pair = transmission_line_2d.solve(pair).tem, pair.analytics()
    assert isinstance(formula_pair, CoupledMicrostripAnalytics)
    print("\n0.3 mm pair, 0.2 mm apart       solved   Kirschning-Jansen")
    print(f"  differential        {tem.z_diff_ohms:15.1f} ohm {formula_pair.z_diff_ohms:9.1f} ohm")
    print(f"  common              {tem.z_common_ohms:15.1f} ohm {formula_pair.z_common_ohms:9.1f} ohm")


def vias() -> None:
    pair = ViaTop2dConfig(
        barrel_diameter_m=0.3 * MM,
        via_pitch_m=1.0 * MM,
        ground_return=StitchingCage2d(count=4, cage_radius_m=1.2 * MM, rod_diameter_m=0.3 * MM),
        dielectric_er=4.4,
        resolution_m=0.04 * MM,
    )
    solved, reference = via_2d.solve(pair).tem.z_diff_ohms, pair.analytics()
    assert isinstance(reference, DiffCoaxAnalytics)
    print("\nDifferential via in the core    solved   boundary elements")
    print(f"  4 + 4 ground vias   {solved:15.1f} ohm {reference.z_diff_ohms:9.1f} ohm")

    pad, plane = ViaCopperSpec.signal(0.5 * MM), ViaCopperSpec.plane(antipad_diameter_m=0.8 * MM)
    via = ViaSide2dConfig(
        stackup=BOARD,
        copper_specs=[pad, plane, plane, pad],
        barrel_diameter_m=0.25 * MM,
        barrel_thickness_m=0.02 * MM,
        barrel_fill_er=1.0,
        board_radius_m=2.0 * MM,
        resolution_m=0.02 * MM,
    )
    print("\nSingle via through the board       C         L       sqrt(L/C)")
    for antipad_mm in (0.7, 0.9, 1.2):
        plane = ViaCopperSpec.plane(antipad_diameter_m=antipad_mm * MM)
        r = via_2d.solve(via.replace(copper_specs=[pad, plane, plane, pad]))
        print(
            f"  {antipad_mm:.1f} mm antipads     {r.capacitance_f * 1e15:9.0f} fF"
            f"{r.inductance_h * 1e12:7.0f} pH {r.z0_ohms:8.1f} ohm"
        )


if __name__ == "__main__":
    traces()
    vias()
