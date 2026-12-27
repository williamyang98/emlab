"""Impedance of the traces and vias of one 4-layer board, solved in 2D / 2.5D on the CPU.

Shows `em_lab.line_design`, `em_lab.transmission_line_2d` and `em_lab.via_25d` next to the closed-form references in
`em_lab.rf_math`, and what those leave out:

  - a sweep of the trace width, solved in parallel threads, against Hammerstad-Jensen;
  - the same trace with a solder mask, etched sides and a coplanar ground, which have no formula;
  - a differential pair, against Kirschning-Jansen;
  - a 4-layer differential via and a single-ended 4-layer via solved with the fast 2.5D solver.

Run from the repository root (needs no GPU):
    python engine/em_lab_py/examples/demo_pcb_impedance.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from em_lab import transmission_line_2d, via_25d
from em_lab.line_design import CoplanarGuard, LineConfig, Settings2d
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup, StackupLayer
from em_lab.rf_math import CoupledMicrostripAnalytics, microstrip_hammerstad_jensen, to_db
from em_lab.via_25d import Via25dConfig

MM = 1e-3
PREPREG_M, EPSILON_R = 0.2 * MM, 4.2

BOARD = PcbStackup.standard_4layer(PREPREG_M, EPSILON_R, 1.0 * MM, 4.4, COPPER_OZ_M)


def traces() -> None:
    settings = Settings2d(resolution_m=0.015 * MM, max_cell_m=0.2 * MM, side_margin_m=1.5 * MM)
    line = LineConfig(stackup=BOARD, settings_2d=settings)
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
    guarded = etched.replace(coplanar_guard=CoplanarGuard(gap_m=0.15 * MM))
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
    print("\n4-layer vias (2.5D hybrid solver)    core Z0      TDR min/max        worst S21")
    for preset in ("4_layer_through_hole", "4_layer_through_hole_differential", "6_layer_backdrilled"):
        cfg = Via25dConfig.from_preset(preset)
        r = via_25d.solve(cfg)
        overall = r.tdr.overall
        assert overall is not None
        in_band = (r.freqs_hz > 0.0) & (r.freqs_hz <= 20e9)
        worst_s21_db = float(to_db(r.s21[in_band]).min())
        print(
            f"  {preset:<34}{r.core_z0_ohms:7.1f} ohm"
            f"   {overall.min_ohms:5.1f} / {overall.max_ohms:5.1f} ohm"
            f"   {worst_s21_db:6.2f} dB"
        )


if __name__ == "__main__":
    traces()
    vias()
