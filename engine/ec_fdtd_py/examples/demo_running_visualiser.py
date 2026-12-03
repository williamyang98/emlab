"""Dedicated demo for `visualise_running` via `ec_fdtd.Window`.

Demonstrates using the optional live running-simulation visualiser alongside a Python/NumPy
+ `asyncio` workflow (the same pattern used by KiCad 9+ IPC plugins and custom scripts):
  - Displays the exact simulation setup sent from Python (grid dimensions, physical domain,
    spacing, timestep `dt`, current step & physical time, CPML slabs).
  - Visualizes 3D & 2D bounding-box overlays for all registered field probes (location + size),
    current sources, PEC sheets, lumped 50-ohm termination, and CPML inner boundaries.
  - Runs non-blocking `asyncio` probe readbacks concurrently with live rendering (and shows
    how `OffscreenRenderer` works identically with or without an active `Window`).

Run from the repository root:
    .\\venv\\Scripts\\python.exe engine\\ec_fdtd_py\\examples\\demo_running_visualiser.py
    .\\venv\\Scripts\\python.exe engine\\ec_fdtd_py\\examples\\demo_running_visualiser.py --async --no-wait
    .\\venv\\Scripts\\python.exe engine\\ec_fdtd_py\\examples\\demo_running_visualiser.py --headless
"""

from __future__ import annotations

import argparse
import asyncio
import time

import numpy as np
from numpy.typing import NDArray

import ec_fdtd


def build_microstrip_setup(
    ctx: ec_fdtd.WgpuContext,
) -> tuple[ec_fdtd.Simulation, NDArray[np.float32], int]:
    """Builds a 50-ohm FR-4 microstrip PCB trace with PEC sheets, lumped load, and field probes."""
    nx, ny, nz = 112, 56, 20
    pml = (6, 6, 6, 6, 4, 4)
    dx = 0.2e-3
    sim = ec_fdtd.Simulation(
        size=(nx, ny, nz),
        cell_spacing=(dx, dx, dx),
        pml=pml,
        bake=False,
        context=ctx,
    )

    z_gnd = 5
    z_sub_end = 9  # 4 cells FR-4 (0.8 mm)
    y0 = ny // 2 - 2
    y1 = ny // 2 + 2

    with sim.edit_materials(bake=False) as m:
        m.epsilon_r[z_gnd:z_sub_end, :, :] = ec_fdtd.FR4_EPSILON_R

    # Zero-thickness PEC ground plane and microstrip signal trace
    sim.add_pec_sheet("z", z_gnd, (0, nx), (0, ny))
    sim.add_pec_sheet("z", z_sub_end, (8, nx - 8), (y0, y1))

    # Matched 50-ohm lumped load at the far end of the trace
    sim.add_lumped_resistor((nx - 10, y0, z_gnd), (1, y1 - y0, z_sub_end - z_gnd), "z", 50.0)
    sim.bake_materials()

    # Launch current source near -X end
    sim.add_current_source(
        (10, y0, z_gnd),
        (1, y1 - y0, z_sub_end - z_gnd),
        direction="z",
        value=1.0,
        label="port1_launch",
    )

    # Register several field probes of different sizes so their 3D/2D boxes are visible
    sim.add_line_voltage_probe("port1_v", "z", (24, ny // 2, z_gnd), z_sub_end - z_gnd)
    sim.add_line_voltage_probe("mid_v", "z", (nx // 2, ny // 2, z_gnd), z_sub_end - z_gnd)
    sim.add_line_voltage_probe("port2_v", "z", (nx - 20, ny // 2, z_gnd), z_sub_end - z_gnd)
    sim.add_point_probe("near_field_vz", "vz", (nx // 2, y1 + 5, z_sub_end))
    sim.add_probe(
        "substrate_box",
        "vz",
        offset=(36, y0 - 2, z_gnd),
        size=(16, (y1 - y0) + 4, z_sub_end - z_gnd),
        reduction="max_abs",
    )

    total_steps = 320
    t = np.arange(total_steps, dtype=np.float32)
    arg = (t - 28.0) / 6.5
    pulse = (-arg * np.exp(-0.5 * arg**2) * 2.5).astype(np.float32)
    return sim, pulse, z_gnd + 2


def push_live_probe_plots(win: ec_fdtd.Window, sim: ec_fdtd.Simulation, samples: NDArray[np.float32]) -> None:
    if samples.shape[0] < 2:
        return
    t_ns = (np.arange(samples.shape[0], dtype=np.float32) * float(sim.dt) * 1e9)
    win.set_report(
        summary=f"Async probe readback active ({samples.shape[0]} samples across {samples.shape[1]} probes).",
        plots=[
            (
                "Port Voltages V(t)",
                "Time (ns)",
                "Voltage (V)",
                [
                    ("port1_v", t_ns, samples[:, 0]),
                    ("mid_v", t_ns, samples[:, 1]),
                    ("port2_v", t_ns, samples[:, 2]),
                ],
            ),
            (
                "Near-Field & Substrate Box",
                "Time (ns)",
                "Field (V)",
                [
                    ("near_field_vz", t_ns, samples[:, 3]),
                    ("substrate_box (max|Vz|)", t_ns, samples[:, 4], True),
                ],
            ),
        ],
    )


async def run_async_demo(headless: bool, no_wait: bool, viewer: str) -> None:
    ctx = ec_fdtd.WgpuContext()
    sim, pulse, suggested_z = build_microstrip_setup(ctx)
    renderer = ec_fdtd.OffscreenRenderer(width=320, height=180, context=ctx)

    win: ec_fdtd.Window | None = None
    if not headless:
        win = ec_fdtd.Window(
            sim,
            title="EC-FDTD Running Simulation (Microstrip + Probes)",
            viewer=viewer,  # type: ignore[arg-type]
            suggested_z_slice=suggested_z,
        )
        win.set_overlays(
            probes=True,
            sources=True,
            pec_sheets=True,
            lumped_elements=True,
            pml_bounds=True,
            labels=True,
        )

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
    in_flight_probes: ec_fdtd.PendingProbeReadback | None = None
    offscreen_frames = 0

    try:
        for start in range(0, len(pulse), chunk):
            sim.run_with_waveforms(pulse[start : start + chunk], batch_size=chunk, record_stride=1)

            # Kick off non-blocking GPU probe readback without stalling the solver
            if in_flight_probes is None:
                in_flight_probes = sim.begin_read_probes()
            else:
                ready = in_flight_probes.try_take()
                if ready is not None:
                    if win is not None:
                        push_live_probe_plots(win, sim, ready)
                    in_flight_probes = sim.begin_read_probes()

            # Demonstrate OffscreenRenderer working seamlessly whether Window is active or headless
            if start % 64 == 0:
                img = await ec_fdtd.render_volume_async(renderer, sim, poll_interval_s=0.0)
                assert img.shape == (180, 320, 4)
                offscreen_frames += 1

            if win is not None and not win.poll(sim, timeout_ms=0.0, redraw=True):
                break
            await asyncio.sleep(0.0)

        final_samples = await ec_fdtd.read_probes_async(sim, poll_interval_s=0.0)
        if win is not None and win.is_open:
            push_live_probe_plots(win, sim, final_samples)
            win.poll(sim, timeout_ms=0.0, redraw=True)
    finally:
        done = True
        await hb

    elapsed = time.perf_counter() - t0
    print(
        f"Completed {sim.current_step} steps in {elapsed:.2f}s | "
        f"probes={final_samples.shape} | offscreen_snapshots={offscreen_frames} | "
        f"concurrent asyncio ticks={ticks}"
    )

    if win is not None and win.is_open:
        if no_wait:
            win.close()
        else:
            print("Window remains interactive (inspect 3D/2D probe boxes) — close window to exit.")
            await ec_fdtd.pump_window_until_closed(win, fps=60.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dedicated visualise_running demo for Python bindings")
    parser.add_argument("--headless", action="store_true", help="Run without opening a native window")
    parser.add_argument("--no-wait", action="store_true", help="Close window immediately after run completes")
    parser.add_argument("--viewer", choices=["volume", "slice"], default="volume")
    args = parser.parse_args()
    asyncio.run(run_async_demo(headless=args.headless, no_wait=args.no_wait, viewer=args.viewer))


if __name__ == "__main__":
    main()
