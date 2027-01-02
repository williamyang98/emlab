"""A 10 GHz patch antenna on RT/duroid 5880, with its match and its radiation shown while it runs.

The antenna is `em_lab.antenna_3d.PatchConfig.rogers_10ghz()`. This script only runs it, shows it and checks it:

- S11 and the resonance, next to the formulas of Balanis, and the band below -10 dB.
- The far field in the XZ and the YZ plane and as a 3D lobe, with its directivity, gain and efficiency.
- The geometry over the fields: the Mesh layer (`--mesh`) has the grid, and the Geometry tab says how the feed, the
  port and the far-field box snapped to it.

It exits with 1 if a result is out of its range. Run it from the repository root:

    python engine/em_lab_py/examples/demo_patch_antenna.py
    python engine/em_lab_py/examples/demo_patch_antenna.py --mesh
    python engine/em_lab_py/examples/demo_patch_antenna.py --headless
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import struct
import time
import zlib

import numpy as np
from numpy.typing import NDArray

from em_lab import antenna_3d, gpu, profiler, ui

MM = 1e-3
GHZ = 1e9

#: Steps between two updates of the window, and between two evaluations of the far field for it.
STEPS_PER_FRAME = 16
STEPS_PER_FAR_FIELD = 128

#: A row of the report: name, measured, expected, note, and whether it is in its range.
MetricRow = tuple[str, str, str, str, bool]


def check(config: antenna_3d.PatchConfig, results: antenna_3d.AntennaResults) -> list[MetricRow]:
    """The results of a complete run next to what a patch like this should have."""
    resonance, far = results.resonance, results.far_field
    assert resonance is not None and far is not None, "the run is complete"
    formula_hz = config.estimated_resonance_hz
    error = resonance.freq_hz / formula_hz - 1.0
    width_hz = resonance.bandwidth_hz
    return [
        (
            "Resonance",
            f"{resonance.freq_hz / GHZ:.2f} GHz",
            f"{formula_hz / GHZ:.2f} GHz",
            f"{100 * error:+.1f} % from Balanis",
            abs(error) < 0.08,
        ),
        ("S11 at resonance", f"{resonance.s11_db:.1f} dB", "<= -10 dB", "50 ohm", resonance.s11_db <= -10.0),
        (
            "Bandwidth",
            "none" if width_hz is None else f"{width_hz / 1e6:.0f} MHz",
            "> 0 MHz",
            "S11 below -10 dB",
            width_hz is not None,
        ),
        (
            "Directivity",
            f"{far.directivity_dbi:.2f} dBi",
            "5 to 9.5 dBi",
            f"at {far.freq_hz / GHZ:.2f} GHz",
            5.0 <= far.directivity_dbi <= 9.5,
        ),
        (
            "Efficiency",
            f"{100 * far.efficiency:.0f} %",
            f"{100 * config.estimated_efficiency:.0f} %",
            "Jackson, without the feed",
            abs(far.efficiency - config.estimated_efficiency) < 0.05,
        ),
        ("Front to back", f"{far.front_to_back_db:.1f} dB", ">= 8 dB", "up and down", far.front_to_back_db >= 8.0),
        (
            "Run time",
            f"{results.s11_drift:.3f}",
            "<= 0.02",
            "change of S11 at the end",
            results.was_long_enough is True,
        ),
    ]


def show(
    win: ui.Window,
    run: antenna_3d.AntennaSimulation,
    config: antenna_3d.PatchConfig,
    results: antenna_3d.AntennaResults,
    metrics: list[MetricRow] | None = None,
) -> None:
    """Updates the plots, the lobe and the report of the window."""
    if len(results.freqs_hz) == 0:
        return
    freqs_ghz = results.freqs_hz / GHZ
    t_ns = np.arange(len(results.port_voltage_v)) * results.dt_s * 1e9
    plots = [
        (
            "S11",
            "Frequency (GHz)",
            "S11 (dB)",
            [("S11", freqs_ghz, results.s11_db), ("-10 dB", freqs_ghz, np.full_like(freqs_ghz, -10.0), True)],
        ),
        ("Voltage at the port", "Time (ns)", "Voltage (V)", [("V(t)", t_ns, results.port_voltage_v)]),
    ]

    far = results.far_field
    if far is not None:
        at = f"at {far.freq_hz / GHZ:.2f} GHz"
        xz, yz = far.xz_plane.directivity_dbi[0], far.yz_plane.directivity_dbi[0]
        angles_deg = np.linspace(0.0, 360.0, len(xz))
        win.set_polar_plots([(f"Directivity {at}", [("XZ plane", angles_deg, xz), ("YZ plane", angles_deg, yz, True)])])
        n_theta, n_phi = far.sphere_shape
        win.set_radiation_pattern(far.sphere, n_theta=n_theta, n_phi=n_phi, title=f"Patch antenna {at}")

    nx, ny, nz = run.simulation.size
    info = [
        ("Patch", f"{config.patch_length_m / MM:.1f} x {config.patch_width_m / MM:.1f} mm"),
        ("Substrate", f"eps_r {config.epsilon_r:.2f}, {config.substrate_height_m / MM:.2f} mm"),
        ("Feed", f"{config.feed_z0_ohms:.1f} ohm, {config.inset_length_m / MM:.1f} mm into the patch"),
        ("Grid", f"{nx} x {ny} x {nz} cells, {config.resolution_m / MM:.2f} mm in the substrate"),
    ]
    if metrics is None:
        summary = f"{run.simulation.current_time * 1e9:.2f} of {config.run_duration_s * 1e9:.1f} ns simulated"
    else:
        summary = "[PASS]" if all(row[-1] for row in metrics) else "[FAIL]"
    win.set_report(summary=summary, info=info, metrics=metrics, plots=plots)


def _write_rgba_png(path: Path, rgba: NDArray[np.uint8]) -> None:
    """Minimal pure-Python RGBA PNG writer (zero external image library dependencies)."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFF_FFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def save_scene(path: Path, ctx: gpu.GpuContext, run: antenna_3d.AntennaSimulation, z_slice: int) -> None:
    """Draws the fields, the geometry and the lobe without a window."""
    sim, far = run.simulation, run.results().far_field
    assert far is not None, "the run is complete"
    target = ui.RenderTarget(ctx, width=960, height=720)
    cam = ui.Camera3D.fit_to_grid(sim.size)
    lobe = ui.LobeRenderer(camera=cam)
    n_theta, n_phi = far.sphere_shape
    lobe.set_pattern(
        far.sphere,
        n_theta=n_theta,
        n_phi=n_phi,
        title=f"Patch antenna at {far.freq_hz / GHZ:.2f} GHz",
        origin=run.far_field_box.center_cells,
    )
    overlay = ui.OverlayRenderer(camera=cam, labels=True)
    overlay.sync_from_simulation(sim)
    overlay.lobe_colorbar = lobe.colorbar_range

    target.clear(sim.stream())
    ui.render(sim, ui.VolumeRenderer(camera=cam), target)
    field = ui.SliceRenderer(camera=cam, slice_axis="z", slice_index=z_slice, scale_db=12.0, xray_transparency=True)
    ui.render(sim, field, target)
    ui.render(sim, lobe, target)
    ui.render(sim, overlay, target)
    sim.flush()
    _write_rgba_png(path, target.read_to_cpu(sim.stream()).wait())
    print(f"Saved the scene to {path}")


def run_live(run: antenna_3d.AntennaSimulation, config: antenna_3d.PatchConfig, win: ui.Window) -> bool:
    """Runs the antenna, and shows its results so far. `False` if the window was closed."""
    sim = run.simulation
    while sim.current_step < run.total_steps:
        run.step(min(STEPS_PER_FRAME, run.total_steps - sim.current_step))
        sim.flush()
        # The far field takes longer, as it waits for the GPU
        show(win, run, config, run.evaluate() if sim.current_step % STEPS_PER_FAR_FIELD == 0 else run.results())
        if not win.poll(sim, timeout_ms=0.0, redraw=True):
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="A 10 GHz patch antenna: S11, gain and radiation pattern")
    parser.add_argument("--headless", action="store_true", help="Run without a window")
    parser.add_argument("--no-wait", action="store_true", help="Close the window at the end of the run")
    parser.add_argument("--mesh", action="store_true", help="Start with the grid shown")
    parser.add_argument(
        "--save-scene-png", type=Path, default=None, help="Save a picture of the fields, the antenna and the lobe"
    )
    args = parser.parse_args()

    ctx = gpu.GpuContext()
    config = antenna_3d.PatchConfig.rogers_10ghz()
    run = antenna_3d.AntennaSimulation(ctx.stream(), config)
    z_slice = run.mesh.grid.cell_at((0.0, 0.0, 0.5 * config.substrate_height_m))[2]  # in the substrate

    win: ui.Window | None = None
    if not args.headless:
        win = ui.Window(
            run.simulation,
            title="Patch antenna at 10 GHz",
            suggested_z_slice=z_slice,
            geometry=(run.scene, run.discrete, run.mesh),
        )
        win.set_layers(geometry=True, mesh=args.mesh)
        # The inspector's labels replace those of the overlays
        win.set_inspector(visible=True, labels=True)
        win.set_overlays(
            probes=True, sources=True, pec_sheets=True, lumped_elements=True, pml_bounds=True, labels=False
        )

    start = time.perf_counter()
    with profiler.session("Patch antenna"):
        if win is not None and not run_live(run, config, win):
            return  # closed during the run
        results = run.run()
    elapsed = time.perf_counter() - start

    metrics = check(config, results)
    passed = all(row[-1] for row in metrics)
    print(f"[{'PASS' if passed else 'FAIL'}] Patch antenna at 10 GHz: {run.total_steps} steps in {elapsed:.1f} s")
    for name, measured, expected, note, ok in metrics:
        print(f"  {name:17s} {measured:>10s}  expected {expected:13s} ({note}) [{'OK' if ok else 'FAIL'}]")

    if args.save_scene_png is not None:
        save_scene(args.save_scene_png, ctx, run, z_slice)
    if win is not None:
        show(win, run, config, results, metrics)
        win.focus_tab("overview")
        win.poll(run.simulation, timeout_ms=0.0, redraw=True)
        if args.no_wait:
            win.close()
        else:
            print("Close the window to exit.")
            asyncio.run(ui.pump_window_until_closed(win, fps=60.0))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
