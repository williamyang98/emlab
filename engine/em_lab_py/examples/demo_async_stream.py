"""Async streaming & offscreen rendering benchmark comparing 6 GPU-to-CPU strategies:

  1. Baseline headless FDTD only
  2. Naive synchronous full-field readback (`sim.read_data(field="Vz").wait()`) every K steps
  3. Ring-buffered `FieldStreamer` (2D Z-slice + 2D Y-slice + 2x downsampled 3D volume)
     with a fast concurrent `asyncio` consumer (lossless)
  4. Ring-buffered `FieldStreamer` with a *slow* 15 ms/frame downstream visualiser (`overflow="drop_oldest"`),
     demonstrating that GPU FDTD execution is NOT delayed by slow Python plotting/UI consumers
  5. Synchronous GPU volume render (`ui.render(sim, vol, target)` + `target.read_to_cpu(stream).wait()`)
  6. 3-stage bounded async GPU volume render pipeline (`gpu_producer` -> `asyncio.Queue` ->
     `readback_drainer` -> bounded `queue.Queue` -> consumer thread, lossless, O(1) RAM)

Run from the repository root:
    python engine/em_lab_py/examples/demo_async_stream.py
    python engine/em_lab_py/examples/demo_async_stream.py --captures 120 --width 640 --height 360
    python engine/em_lab_py/examples/demo_async_stream.py --trace trace.json
"""

from __future__ import annotations

import argparse
import asyncio
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from em_lab import ec_fdtd_3d, gpu, profiler, ui

# The board in metres: an FR-4 microstrip with a PEC ground and trace, meshed with 0.2 mm cells in
# the substrate and graded up in the air above it.
RESOLUTION = 0.2e-3
BOARD_LENGTH = 22.4e-3
BOARD_WIDTH = 10.4e-3
SUBSTRATE_H = 0.8e-3
TRACE_W = 0.8e-3


def build_microstrip_sim(
    ctx: gpu.GpuContext,
    total_steps: int,
) -> tuple[ec_fdtd_3d.Simulation, ec_fdtd_3d.SourceHandle, NDArray[np.float32], ec_fdtd_3d.MeshGrid]:
    """Declares the microstrip in metres, meshes it, and bakes it: `(sim, src, pulse, grid)`."""
    y0 = (BOARD_WIDTH - TRACE_W) / 2
    scene = ec_fdtd_3d.ContinuousScene()
    scene.add(
        ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(0.0, (0, BOARD_LENGTH), (0, BOARD_WIDTH))
    )
    scene.add(
        ec_fdtd_3d.Material.fr4(),
        ec_fdtd_3d.Shape.cuboid((0, 0, 0), (BOARD_LENGTH, BOARD_WIDTH, SUBSTRATE_H)),
    )
    scene.add(
        ec_fdtd_3d.Material.pec(),
        ec_fdtd_3d.Shape.sheet_xy(SUBSTRATE_H, (0, BOARD_LENGTH), (y0, y0 + TRACE_W)),
    )
    # Launch a smooth wideband bipolar Gaussian pulse near the -X PML interface.
    launch = scene.add_source(((0.8e-3, y0, 0.0), (0.8e-3, y0 + TRACE_W, SUBSTRATE_H)), "z")
    # PIT-007: straddling cells at the trace's edges; the board runs into the x and y PML.
    mesher = (
        ec_fdtd_3d.Mesher(30e9)
        .resolution(RESOLUTION)
        .pml_axis("x", 8)
        .pml_axis("y", 6)
        .pml_axis("z", 4)
        .padding_axis("z", RESOLUTION, 2.2e-3)
        .thirds_rule(True)
        .pml_through_axis("x", True, True)
        .pml_through_axis("y", True, True)
    )
    discrete, report = mesher.mesh(scene)
    sim = discrete.bake_simulation(context=ctx)
    src = sim.source(launch)

    n_steps = max(1, int(total_steps))
    t = np.mod(np.arange(n_steps, dtype=np.float32), 240.0)
    arg = (t - 28.0) / 7.0
    pulse = (-arg * np.exp(-0.5 * arg**2) * 3.0).astype(np.float32)
    return sim, src, pulse, report.grid


def bench_baseline_fdtd(ctx: gpu.GpuContext, captures: int, steps_per_capture: int) -> float:
    total_steps = captures * steps_per_capture
    sim, src, wave, _ = build_microstrip_sim(ctx, total_steps)
    sim.step()
    sim.sync()
    sim.reset_fields()

    t0 = time.perf_counter()
    for i in range(captures):
        s0 = i * steps_per_capture
        for v in wave[s0 : s0 + steps_per_capture]:
            sim.update_source(src, float(v))
            sim.step()
    sim.sync()
    return time.perf_counter() - t0


def bench_naive_sync_full_field(
    ctx: gpu.GpuContext,
    captures: int,
    steps_per_capture: int,
) -> tuple[float, float]:
    total_steps = captures * steps_per_capture
    sim, src, wave, _ = build_microstrip_sim(ctx, total_steps)
    _ = sim.read_data(field="Vz").wait()
    sim.reset_fields()

    peak_v = 0.0
    t0 = time.perf_counter()
    for i in range(captures):
        s0 = i * steps_per_capture
        for v in wave[s0 : s0 + steps_per_capture]:
            sim.update_source(src, float(v))
            sim.step()
        vz = sim.read_data(field="Vz").wait()
        peak_v = max(peak_v, float(np.max(np.abs(vz))))
    elapsed = time.perf_counter() - t0
    return elapsed, peak_v


async def bench_async_streamer(
    ctx: gpu.GpuContext,
    captures: int,
    steps_per_capture: int,
    consumer_delay_s: float = 0.0,
    max_in_flight: int = 8,
) -> tuple[float, float, int, int, float, int]:
    """Returns (producer_elapsed_s, total_elapsed_s, consumed_frames, dropped_frames, peak_v, bg_ticks)."""
    total_steps = captures * steps_per_capture
    sim, src, wave, grid = build_microstrip_sim(ctx, total_steps)

    streamer = ec_fdtd_3d.FieldStreamer(
        sim,
        max_in_flight=max_in_flight,
        overflow="drop_oldest",
    )
    # Stream 2 orthogonal 2D slices + 2x downsampled 3D volume in ONE packed GPU submission per frame
    # Slice through the middle of the substrate and along the trace's centre line.
    _, j_mid, k_sub = grid.cell_at((BOARD_LENGTH / 2, BOARD_WIDTH / 2, SUBSTRATE_H / 2))
    streamer.add_slice("xy_sub", "Vz", axis="z", index=k_sub)
    streamer.add_slice("xz_center", "Vz", axis="y", index=j_mid)
    streamer.add_subvolume("vol_2x", "Vz", stride=2)

    # Warm-up shader & staging pool
    streamer.capture()
    _ = streamer.drain()
    streamer.reset_stream()
    sim.reset_fields()

    consumed = 0
    peak_v = 0.0
    producer_elapsed = 0.0
    bg_ticks = 0
    done = False

    async def producer() -> None:
        nonlocal producer_elapsed
        t_p0 = time.perf_counter()
        for i in range(captures):
            s0 = i * steps_per_capture
            for v in wave[s0 : s0 + steps_per_capture]:
                sim.update_source(src, float(v))
                sim.step()
            streamer.capture()
            sim.flush()
            await asyncio.sleep(0.0)
        sim.sync()
        producer_elapsed = time.perf_counter() - t_p0
        streamer.finish()

    async def consumer() -> None:
        nonlocal consumed, peak_v
        async for frame in ec_fdtd_3d.stream_frames_async(streamer):
            # User-defined NumPy / custom visualiser processing
            xy = frame["xy_sub"]
            peak_v = max(peak_v, float(np.max(np.abs(xy))))
            consumed += 1
            if consumer_delay_s > 0.0:
                await asyncio.sleep(consumer_delay_s)

    async def concurrent_app_heartbeat() -> None:
        nonlocal bg_ticks
        while not done:
            bg_ticks += 1
            await asyncio.sleep(0.002)

    t0 = time.perf_counter()
    hb = asyncio.create_task(concurrent_app_heartbeat())
    await asyncio.gather(producer(), consumer())
    done = True
    await hb
    total_elapsed = time.perf_counter() - t0
    return producer_elapsed, total_elapsed, consumed, streamer.dropped_frames, peak_v, bg_ticks


def bench_sync_volume_render(
    ctx: gpu.GpuContext,
    captures: int,
    steps_per_capture: int,
    width: int,
    height: int,
) -> tuple[float, int]:
    """Synchronous `ui.render(sim, vol, target)` + `target.read_to_cpu(stream).wait()` every K steps."""
    total_steps = captures * steps_per_capture
    sim, src, wave, _ = build_microstrip_sim(ctx, total_steps)
    stream = sim.stream()
    target = ui.RenderTarget(ctx, width=width, height=height)
    cam = ui.Camera3D.fit_to_grid(sim.size)
    vol = ui.VolumeRenderer(
        camera=cam, quantity="voltage", axis="z", scale_db=14.0, density=0.22
    )

    # Warm-up shaders & staging pool
    target.clear(stream)
    ui.render(sim, vol, target)
    _ = target.read_to_cpu(stream).wait()
    sim.reset_fields()

    checksum = 0
    t0 = time.perf_counter()
    for i in range(captures):
        s0 = i * steps_per_capture
        for v in wave[s0 : s0 + steps_per_capture]:
            sim.update_source(src, float(v))
            sim.step()
        target.clear(stream)
        ui.render(sim, vol, target)
        frame = target.read_to_cpu(stream).wait()
        checksum ^= int(frame[0, 0, 0])
    return time.perf_counter() - t0, checksum


async def bench_async_3stage_render(
    ctx: gpu.GpuContext,
    captures: int,
    steps_per_capture: int,
    width: int,
    height: int,
    max_in_flight: int = 3,
    encode_queue_size: int = 4,
) -> tuple[float, float, int, int, int]:
    """3-stage bounded async RenderTarget pipeline (GPU producer -> readback drainer -> consumer thread).

    Returns (producer_elapsed_s, total_elapsed_s, consumed_frames, checksum, bg_ticks).
    """
    total_steps = captures * steps_per_capture
    sim, src, wave, _ = build_microstrip_sim(ctx, total_steps)
    stream = sim.stream()
    target = ui.RenderTarget(ctx, width=width, height=height)
    cam = ui.Camera3D.fit_to_grid(sim.size)
    vol = ui.VolumeRenderer(
        camera=cam, quantity="voltage", axis="z", scale_db=14.0, density=0.22
    )

    # Warm-up shaders & staging pool
    target.clear(stream)
    ui.render(sim, vol, target)
    _ = target.read_to_cpu(stream).wait()
    sim.reset_fields()

    readback_q: asyncio.Queue[ui.ImageReadback | None] = asyncio.Queue(
        maxsize=max(1, max_in_flight)
    )
    encode_q: queue.Queue[NDArray[np.uint8] | None] = queue.Queue(
        maxsize=max(1, encode_queue_size)
    )

    consumed = 0
    checksum = 0
    producer_elapsed = 0.0
    bg_ticks = 0
    done = False

    def consumer_worker() -> None:
        nonlocal consumed, checksum
        while True:
            frame = encode_q.get()
            if frame is None:
                break
            checksum ^= int(frame[0, 0, 0])
            consumed += 1
            del frame

    async def gpu_producer() -> None:
        nonlocal producer_elapsed
        t_p0 = time.perf_counter()
        try:
            for i in range(captures):
                s0 = i * steps_per_capture
                for v in wave[s0 : s0 + steps_per_capture]:
                    sim.update_source(src, float(v))
                    sim.step()
                target.clear(stream)
                ui.render(sim, vol, target)
                ticket = target.read_to_cpu(stream)
                sim.flush()
                await readback_q.put(ticket)
        finally:
            producer_elapsed = time.perf_counter() - t_p0
            await readback_q.put(None)

    async def readback_drainer() -> None:
        try:
            while True:
                ticket = await readback_q.get()
                if ticket is None:
                    break
                frame = await ticket
                await asyncio.to_thread(encode_q.put, frame)
        finally:
            await asyncio.to_thread(encode_q.put, None)

    async def concurrent_app_heartbeat() -> None:
        nonlocal bg_ticks
        while not done:
            bg_ticks += 1
            await asyncio.sleep(0.002)

    worker = threading.Thread(target=consumer_worker, name="render_consumer", daemon=True)
    worker.start()

    t0 = time.perf_counter()
    hb = asyncio.create_task(concurrent_app_heartbeat())
    try:
        await asyncio.gather(gpu_producer(), readback_drainer())
        await asyncio.to_thread(worker.join)
    finally:
        done = True
        await hb
    total_elapsed = time.perf_counter() - t0
    return producer_elapsed, total_elapsed, consumed, checksum, bg_ticks


def main() -> None:
    parser = argparse.ArgumentParser(description="Async FieldStreamer & RenderTarget benchmark")
    parser.add_argument("--captures", type=int, default=72, help="Number of streamed frame snapshots")
    parser.add_argument("--steps-per-capture", type=int, default=4, help="FDTD steps between captures")
    parser.add_argument("--width", type=int, default=640, help="Offscreen render width")
    parser.add_argument("--height", type=int, default=360, help="Offscreen render height")
    parser.add_argument("--max-in-flight", type=int, default=3, help="Max in-flight render readbacks")
    parser.add_argument(
        "--trace",
        type=Path,
        help="Then profile strategies 2 and 3 again, and save a Chrome trace here (open in ui.perfetto.dev)",
    )
    args = parser.parse_args()

    frame_mb = math.ceil((args.width * args.height * 4) / (1024 * 1024))
    staging_pool_mb = max(64, frame_mb * (args.max_in_flight + 1))
    ctx = gpu.GpuContext(staging_pool_mb=staging_pool_mb)
    total_steps = args.captures * args.steps_per_capture
    print(
        f"Profiling async streaming & rendering (graded FR-4 microstrip, "
        f"{args.captures} captures x {args.steps_per_capture} steps = {total_steps} steps, "
        f"render={args.width}x{args.height}, staging_pool={staging_pool_mb} MiB)..."
    )

    t_base = bench_baseline_fdtd(ctx, args.captures, args.steps_per_capture)
    t_naive, peak_naive = bench_naive_sync_full_field(ctx, args.captures, args.steps_per_capture)
    t_prod_fast, t_tot_fast, n_fast, drop_fast, peak_fast, ticks_fast = asyncio.run(
        bench_async_streamer(ctx, args.captures, args.steps_per_capture, consumer_delay_s=0.0)
    )
    t_prod_slow, t_tot_slow, n_slow, drop_slow, peak_slow, ticks_slow = asyncio.run(
        bench_async_streamer(ctx, args.captures, args.steps_per_capture, consumer_delay_s=0.015)
    )
    t_sync_ren, _ = bench_sync_volume_render(
        ctx, args.captures, args.steps_per_capture, args.width, args.height
    )
    t_prod_ren, t_tot_ren, n_ren, _, ticks_ren = asyncio.run(
        bench_async_3stage_render(
            ctx,
            args.captures,
            args.steps_per_capture,
            args.width,
            args.height,
            max_in_flight=args.max_in_flight,
        )
    )

    print("\n--- Async streaming & rendering results ---")
    print(
        f"  1. Baseline FDTD only                      : {t_base*1e3:7.1f} ms "
        f"({total_steps / t_base:7.1f} steps/s)"
    )
    print(
        f"  2. Naive sync read_data('Vz').wait()       : {t_naive*1e3:7.1f} ms "
        f"({total_steps / t_naive:7.1f} steps/s, overhead = {(t_naive - t_base)*1e3/args.captures:5.2f} ms/frame, peak={peak_naive:.3f} V)"
    )
    print(
        f"  3. Async FieldStreamer (fast consumer)     : FDTD={t_prod_fast*1e3:6.1f} ms / total={t_tot_fast*1e3:6.1f} ms "
        f"({total_steps / t_prod_fast:7.1f} steps/s, overhead = {(t_prod_fast - t_base)*1e3/args.captures:5.2f} ms/frame, "
        f"received={n_fast}/{args.captures}, dropped={drop_fast}, peak={peak_fast:.3f} V, ticks={ticks_fast})"
    )
    print(
        f"  4. Async FieldStreamer (slow 15ms UI)      : FDTD={t_prod_slow*1e3:6.1f} ms / total={t_tot_slow*1e3:6.1f} ms "
        f"({total_steps / t_prod_slow:7.1f} steps/s, overhead = {(t_prod_slow - t_base)*1e3/args.captures:5.2f} ms/frame, "
        f"received={n_slow}/{args.captures}, dropped={drop_slow}, peak={peak_slow:.3f} V, ticks={ticks_slow})"
    )
    print(
        f"  5. Sync VolumeRenderer + read_to_cpu.wait(): {t_sync_ren*1e3:7.1f} ms "
        f"({args.captures / t_sync_ren:6.1f} FPS, overhead = {(t_sync_ren - t_base)*1e3/args.captures:5.2f} ms/frame)"
    )
    print(
        f"  6. Async 3-stage RenderTarget ({args.max_in_flight}-slot)     : prod={t_prod_ren*1e3:6.1f} ms / total={t_tot_ren*1e3:6.1f} ms "
        f"({args.captures / t_tot_ren:6.1f} FPS, overhead = {(t_tot_ren - t_base)*1e3/args.captures:5.2f} ms/frame, "
        f"received={n_ren}/{args.captures}, ticks={ticks_ren})"
    )

    if args.trace is not None:
        # Recording costs a little, so it is a separate run from the timings above.
        with profiler.record("async streaming") as recording:
            with profiler.scope("2. naive sync read_data"):
                bench_naive_sync_full_field(ctx, args.captures, args.steps_per_capture)
            with profiler.scope("3. async FieldStreamer"):
                asyncio.run(
                    bench_async_streamer(ctx, args.captures, args.steps_per_capture, consumer_delay_s=0.0)
                )
        recording.profile.write_chrome_trace(args.trace)
        print(f"\n{recording.profile}\nSaved {args.trace}: open it in https://ui.perfetto.dev")


if __name__ == "__main__":
    main()
