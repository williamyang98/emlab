"""Antipads and pads of single layers: what each does to a via, and tuning them one by one.

Shows how `em_lab.via_3d.ViaConfig` describes a via layer by layer, on a backdrilled 6-layer board:

  - `with_layer` gives one copper layer an antipad or pad of its own, or a pair one slot round both vias there;
  - `em_lab.via_25d.solve` shows what that does to the impedance along the via (CPU, well under a second);
  - `em_lab.via_25d.optimise` tunes the antipads of chosen layers, and leaves all else as it is;
  - `em_lab.via_3d.simulate` can check the result in 3D (GPU).

Run from the repository root:
    python engine/em_lab_py/examples/demo_via_layers.py
    python engine/em_lab_py/examples/demo_via_layers.py --verify-3d
"""

from __future__ import annotations

import argparse

from em_lab import gpu, via_25d, via_3d
from em_lab.rf_math import TdrProfile
from em_lab.via_3d import ViaConfig

MM = 1e-3


def span(tdr: TdrProfile | None) -> str:
    """Lowest and highest impedance along the path."""
    assert tdr is not None and tdr.overall is not None
    return f"{tdr.overall.min_ohms:5.1f} to {tdr.overall.max_ohms:.1f} ohm"


def solved(via: ViaConfig) -> str:
    return span(via_25d.solve(via).tdr)


def compare_slots() -> None:
    """A pair with a circle round each via, or one slot round both, on some of its planes."""
    pair = ViaConfig.from_preset("4_layer_through_hole_differential").replace(antipad_diameter_m=0.8 * MM)
    planes = [i for i, layer in enumerate(pair.stackup.layers) if layer.kind == "plane"]
    first = pair.with_layer(planes[0], antipad_shape="slot")
    both = first.with_layer(planes[1], antipad_shape="slot")
    print("\nSlots round both vias of a pair, which take away the copper between them")
    for via in (pair, first, both, pair.replace(antipad_shape="slot")):
        slots = ", ".join(f"L{i}" for i in via.slot_layers()) or "none"
        print(f"  slots on {slots:<15} {solved(via)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--verify-3d", action="store_true", help="simulate before and after on the GPU")
    parser.add_argument("--resolution-mm", type=float, default=0.1, help="cell size in 3D (mm)")
    args = parser.parse_args()

    via = ViaConfig.from_preset("6_layer_backdrilled")
    # A layer's number is its index in the stackup. The dielectrics between them have the odd ones.
    copper = [i for i, layer in enumerate(via.stackup.layers) if layer.kind != "dielectric"]
    # The path only goes down to the exit layer; the next plane still faces its pad
    near = [i for i in copper if i <= via.exit_layer + 2]
    print(f"Signal from L{via.entry_layer} to L{via.exit_layer}, {solved(via)}")
    for i in near:
        pad = f"pad {via.pad_diameter_at(i) / MM:.2f} mm" if via.has_pad(i) else "no pad"
        print(f"  L{i:<2} {via.stackup.layers[i].name:<16} antipad {via.antipad_diameter_at(i) / MM:.2f} mm, {pad}")

    print("\nChanging one layer at a time")
    for i in near:
        for antipad_mm in (0.8, 1.4):
            changed = via.with_layer(i, antipad_diameter_m=antipad_mm * MM)
            print(f"  L{i} with an antipad of {antipad_mm} mm   {solved(changed)}")
    unused = next(i for i in near if not via.has_pad(i))
    print(f"  L{unused} with an unused pad           {solved(via.with_layer(unused, pad=True))}")

    smaller = via.with_layer(via.exit_layer, pad_diameter_m=via.pad_diameter_m - 0.1 * MM)
    print(f"  L{via.exit_layer} with a pad 0.1 mm smaller    {solved(smaller)}")

    compare_slots()

    print("\nTuning the antipads, with the return vias, traces and pads as they are")
    one, one_results = via_25d.optimise(via, tune=[("antipad_diameter_m", unused)])
    each, each_results = via_25d.optimise(via, tune=[("antipad_diameter_m", i) for i in near])
    for name, best, results in (
        (f"only L{unused}", one.via, one_results),
        ("each layer", each.via, each_results),
    ):
        antipads = ", ".join(f"L{i} {best.antipad_diameter_at(i) / MM:.2f}" for i in near)
        print(f"  {name:<11} {span(results.tdr)}   antipads: {antipads} mm")

    if args.verify_3d:
        # Wide antipads leave the end of a trace without ground below it, which raises its impedance. 2.5D doesn't
        # have that, so it can open them too far: look at the highest impedance here.
        print(f"\nIn 3D, with cells of {args.resolution_mm} mm")
        context = gpu.GpuContext()
        for name, config in (("before", via), ("each layer", each.via)):
            results_3d = via_3d.simulate(context, config.replace(resolution_m=args.resolution_mm * MM))
            print(f"  {name:<11} {span(results_3d.tdr)}")


if __name__ == "__main__":
    main()
