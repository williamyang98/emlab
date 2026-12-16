"""Dedicated demo for `remote_workbench` via `ui.Window`.

Demonstrates using the optional live running-simulation workbench alongside a Python/NumPy
+ `asyncio` workflow (the same pattern used by KiCad 9+ IPC plugins and custom scripts):
  - The Setup tab (right dock) shows the exact simulation setup sent from Python (grid
    dimensions, physical domain, spacing, timestep `dt`, current step & physical time, CPML
    slabs), and lists every probe, source, PEC sheet and lumped element; click one to highlight
    its box in the 3D scene.
  - The 3D scene draws boxes for all registered field probes (location + size), current sources,
    PEC sheets, the lumped 50-ohm termination, and the CPML inner boundaries.
  - Attaches the declared scene and its mesh (`Window(..., geometry=(scene, discrete, report))`):
    the 3D scene's Geometry layer draws the shapes over the field, the Mesh layer the graded Yee
    grid, and the Geometry tab (left dock) shows what each feature snapped to, every grid line
    and what placed it, grading rulers, and per-cell materials and R/C/L (click or hover a cell).
  - When the run finishes, `Window.set_report` fills the Metrics tab with a run summary and the
    Plots tab with every probe's waveform, and `Window.focus_tab("plots")` brings it forward.
  - Runs non-blocking `asyncio` probe readbacks concurrently with live rendering (and shows
    how `VolumeRenderer` + `RenderTarget` work identically with or without an active `Window`).

Run from the repository root:
    python engine/em_lab_py/examples/demo_remote_workbench.py
    python engine/em_lab_py/examples/demo_remote_workbench.py --mesh --no-wait
    python engine/em_lab_py/examples/demo_remote_workbench.py --no-geometry
    python engine/em_lab_py/examples/demo_remote_workbench.py --headless
"""

from __future__ import annotations

import argparse
import asyncio
import time

import numpy as np
from numpy.typing import NDArray

from em_lab import ec_fdtd_3d, gpu, profiler, ui

#: A declared scene with the `(DiscreteScene, MeshReport)` that `Mesher.mesh` made of it.
Geometry = tuple[ec_fdtd_3d.ContinuousScene, ec_fdtd_3d.DiscreteScene, ec_fdtd_3d.MeshReport]

#: The probes, in the order `build_microstrip_setup` returns them: four line voltages (V), then the
#: peak |Ez| over a block of substrate (V/m).
PROBE_NAMES = ["port1_v", "mid_v", "port2_v", "near_field_vz", "substrate_box"]

#: `(times_s, values)`, as `ProbeHandle.wait_history` returns them.
Samples = tuple[NDArray[np.float64], NDArray[np.float32]]


def build_microstrip_setup(
    ctx: gpu.GpuContext,
) -> tuple[
    ec_fdtd_3d.Simulation,
    ec_fdtd_3d.SourceHandle,
    list[ec_fdtd_3d.ProbeHandle],
    NDArray[np.float32],
    int,
    Geometry,
]:
    """Builds a 50-ohm FR-4 microstrip PCB trace with PEC sheets, lumped load, and field probes.

    Everything is declared in metres on a `ContinuousScene` and meshed on a graded grid: 0.2 mm
    cells in the substrate, growing in the air above it. Also returns the scene and its mesh, for
    the window's geometry layers and inspector.
    """
    length, width, h, w = 20e-3, 8.8e-3, 0.8e-3, 0.8e-3
    y0, y1 = (width - w) / 2, (width + w) / 2
    yc = width / 2

    def across_substrate(x: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return ((x, y0, 0.0), (x, y1, h))

    def voltage_line(x: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return ((x, yc, 0.0), (x, yc, h))

    scene = ec_fdtd_3d.ContinuousScene()
    # Zero-thickness PEC ground plane and microstrip signal trace on FR-4
    scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(0.0, (0, length), (0, width)))
    scene.add(ec_fdtd_3d.Material.fr4(), ec_fdtd_3d.Shape.cuboid((0, 0, 0), (length, width, h)))
    scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(h, (0.4e-3, 19.6e-3), (y0, y1)))
    # Matched 50-ohm lumped load at the far end of the trace, launch source near -X end
    scene.add_resistor(across_substrate(19.2e-3), "z", 50.0)
    launch = scene.add_source(across_substrate(0.8e-3), "z")

    # Several field probes of different sizes so their 3D/2D boxes are visible
    probe_ids = [
        scene.add_probe(voltage_line(3.6e-3), "voltage", "z"),
        scene.add_probe(voltage_line(10e-3), "voltage", "z"),
        scene.add_probe(voltage_line(17.2e-3), "voltage", "z"),
        # Vz just above the trace plane, 1 mm beside the trace
        scene.add_probe(((10e-3, y1 + 1e-3, h), (10e-3, y1 + 1e-3, h + 0.2e-3)), "voltage", "z"),
        # Peak Ez over a block of substrate under the trace
        scene.add_probe(((6e-3, y0 - 0.4e-3, 0.0), (9.2e-3, y1 + 0.4e-3, h)), "electric", "z", "max_abs"),
    ]
    for pid, name in zip(probe_ids, PROBE_NAMES, strict=True):
        scene.label(pid, name)

    # PIT-007: straddling cells at the trace's edges; the board runs into the x and y PML.
    mesher = (
        ec_fdtd_3d.Mesher(30e9)
        .resolution(0.2e-3)
        .pml_axis("x", 6)
        .pml_axis("y", 6)
        .pml_axis("z", 4)
        .padding_axis("z", 0.2e-3, 2.0e-3)
        .thirds_rule(True)
        .pml_through_axis("x", True, True)
        .pml_through_axis("y", True, True)
    )
    discrete, report = mesher.mesh(scene)
    sim = discrete.bake_simulation(context=ctx)
    src = sim.source(launch)
    probes = [sim.probe(pid).handle for pid in probe_ids]
    # Suggest the slice through the middle of the substrate.
    _, _, k_sub = report.grid.cell_at((length / 2, yc, h / 2))

    total_steps = 320
    t = np.arange(total_steps, dtype=np.float32)
    arg = (t - 28.0) / 6.5
    pulse = (-arg * np.exp(-0.5 * arg**2) * 2.5).astype(np.float32)
    return sim, src, probes, pulse, k_sub, (scene, discrete, report)


def push_run_report(
    win: ui.Window,
    samples: list[Samples],
    elapsed_s: float,
    offscreen_frames: int,
    asyncio_ticks: int,
) -> None:
    """Fills the Metrics tab with a run summary and the Plots tab with every probe's waveform."""

    def series(i: int) -> tuple[str, NDArray[np.float64], NDArray[np.float32]]:
        times_s, values = samples[i]
        return (PROBE_NAMES[i], times_s * 1e9, values)

    peaks = [float(np.max(np.abs(values))) if len(values) else 0.0 for _, values in samples]
    win.set_report(
        summary="Gaussian-derivative pulse launched down a matched 50-ohm microstrip.",
        info=[
            ("Samples per probe", str(len(samples[0][0]))),
            ("Wall time", f"{elapsed_s:.2f} s"),
            ("Offscreen snapshots", str(offscreen_frames)),
            ("Concurrent asyncio ticks", str(asyncio_ticks)),
            *((f"Peak |{name}|", f"{peak:.3g}") for name, peak in zip(PROBE_NAMES, peaks, strict=True)),
        ],
        plots=[
            ("Line voltages", "t (ns)", "V", [series(i) for i in range(4)]),
            ("Peak |Ez| in the substrate", "t (ns)", "V/m", [series(4)]),
        ],
    )


async def run_async_demo(
    headless: bool, no_wait: bool, show_geometry: bool, show_mesh: bool
) -> None:
    ctx = gpu.GpuContext()
    sim, src, probes, pulse, suggested_z, geometry = build_microstrip_setup(ctx)
    target = ui.RenderTarget(ctx, width=320, height=180)
    vol_renderer = ui.VolumeRenderer(camera=ui.Camera3D.fit_to_grid(sim.size))

    win: ui.Window | None = None
    if not headless:
        win = ui.Window(
            sim,
            title="EC-FDTD Running Simulation (Microstrip + Probes)",
            suggested_z_slice=suggested_z,
            geometry=geometry if show_geometry else None,
        )
        if show_geometry:
            # The Geometry layer is on by default; the Mesh layer (Yee grid lines) is opt-in.
            win.set_layers(mesh=show_mesh)
            win.set_inspector(visible=True, labels=True, rulers=True)

    ticks = 0
    done = False

    async def background_app_heartbeat() -> None:
        nonlocal ticks
        while not done:
            ticks += 1
            await asyncio.sleep(0.01)

    hb = asyncio.create_task(background_app_heartbeat())
    t0 = time.perf_counter()
    chunk = 8
    offscreen_frames = 0

    try:
        with profiler.session("Microstrip Demo"):
            for start in range(0, len(pulse), chunk):
                for v in pulse[start : start + chunk]:
                    sim.update_source(src, float(v))
                    sim.step()
                    sim.sample_probes(probes)

                if start % 64 == 0:
                    target.clear(sim.stream())
                    ui.render(sim, vol_renderer, target)
                    img = await target.read_to_cpu(sim.stream())
                    assert img.shape == (180, 320, 4)
                    offscreen_frames += 1

                sim.flush()
                if win is not None and not win.poll(sim, timeout_ms=0.0, redraw=True):
                    break
                await asyncio.sleep(0.0)

            sim.flush_probes(probes)
            sim.flush()
            samples = [p.wait_history() for p in probes]
            histories = [values for _, values in samples]
    finally:
        done = True
        await hb

    elapsed = time.perf_counter() - t0
    print(
        f"Completed {sim.current_step} steps in {elapsed:.2f}s | "
        f"probes=({len(histories[0])}, {len(histories)}) | offscreen_snapshots={offscreen_frames} | "
        f"concurrent asyncio ticks={ticks}"
    )

    if win is not None and win.is_open:
        push_run_report(win, samples, elapsed, offscreen_frames, ticks)
        win.focus_tab("plots")
        win.poll(sim, timeout_ms=0.0, redraw=True)
        if no_wait:
            win.close()
        else:
            print(
                "Window remains interactive: inspect the probe boxes, and with the geometry attached "
                "click a shape or hover a cell (Mesh layer on) in the inspector — close window to exit."
            )
            await ui.pump_window_until_closed(win, fps=60.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dedicated remote_workbench demo for Python bindings")
    parser.add_argument("--headless", action="store_true", help="Run without opening a native window")
    parser.add_argument("--no-wait", action="store_true", help="Close window immediately after run completes")
    parser.add_argument(
        "--no-geometry",
        action="store_true",
        help="Don't attach the declared scene (no Geometry/Mesh layers or inspector)",
    )
    parser.add_argument("--mesh", action="store_true", help="Start with the Mesh (Yee grid) layer shown")
    args = parser.parse_args()
    asyncio.run(
        run_async_demo(
            headless=args.headless,
            no_wait=args.no_wait,
            show_geometry=not args.no_geometry,
            show_mesh=args.mesh,
        )
    )


if __name__ == "__main__":
    main()
