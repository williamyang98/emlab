"""Option 3 demo: ring-buffered zero-stall GPU field streaming to decoupled asyncio consumers.

Profiles GPU FDTD throughput across four modes:
  1. Baseline headless FDTD only
  2. Naive synchronous full-field readback (`sim.read_field("vz")`) every K steps
  3. Ring-buffered `FieldStreamer` (2D Z-slice + 2D Y-slice + 2x downsampled 3D volume)
     with a fast concurrent `asyncio` consumer (lossless)
  4. Ring-buffered `FieldStreamer` with a *slow* 15 ms/frame downstream visualiser (`overflow="drop_oldest"`),
     demonstrating that GPU FDTD execution is NOT delayed by slow Python plotting/UI consumers.

Run from the repository root:
    python engine/ec_fdtd_py/examples/demo_async_stream.py
"""

from __future__ import annotations

import argparse
import asyncio
import time

import numpy as np
from numpy.typing import NDArray

import ec_fdtd

TEST_SIZE: tuple[int, int, int] = (128, 64, 24)

def build_microstrip_sim(
    ctx: ec_fdtd.GpuContext,
) -> tuple[ec_fdtd.Simulation, ec_fdtd.SourceHandle, NDArray[np.float32]]:
    nx, ny, nz = TEST_SIZE
    pml = (8, 6, 4)
    dx = 0.2e-3
    setup = ec_fdtd.Setup(
        size=(nx, ny, nz),
        cell_spacing=(dx, dx, dx),
        pml=pml,
    )
    z_gnd = 5
    z_sub_end = 9
    y0, y1 = ny // 2 - 2, ny // 2 + 2
    setup.epsilon_r[z_gnd:z_sub_end, :, :] = ec_fdtd.FR4_EPSILON_R
    setup.add_pec_sheet("z", z_gnd, (0, nx), (0, ny))
    setup.add_pec_sheet("z", z_sub_end, (0, nx), (y0, y1))

    sim = setup.bake_simulation(context=ctx)
    src = sim.add_source(
        (12, y0, z_gnd), (1, y1 - y0, z_sub_end - z_gnd), direction="z", value=1.0
    )

    t = np.arange(512, dtype=np.float32)
    arg = (t - 28.0) / 7.0
    pulse = (-arg * np.exp(-0.5 * arg**2) * 3.0).astype(np.float32)
    return sim, src, pulse


def bench_baseline_fdtd(ctx: ec_fdtd.GpuContext, captures: int, steps_per_capture: int) -> float:
    sim, src, pulse = build_microstrip_sim(ctx)
    wave = pulse[: captures * steps_per_capture]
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
    ctx: ec_fdtd.GpuContext,
    captures: int,
    steps_per_capture: int,
) -> tuple[float, float]:
    sim, src, pulse = build_microstrip_sim(ctx)
    wave = pulse[: captures * steps_per_capture]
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
    ctx: ec_fdtd.GpuContext,
    captures: int,
    steps_per_capture: int,
    consumer_delay_s: float = 0.0,
    max_in_flight: int = 8,
) -> tuple[float, float, int, int, float, int]:
    """Returns (producer_elapsed_s, total_elapsed_s, consumed_frames, dropped_frames, peak_v, bg_ticks)."""
    sim, src, pulse = build_microstrip_sim(ctx)
    wave = pulse[: captures * steps_per_capture]

    streamer = ec_fdtd.FieldStreamer(
        sim,
        max_in_flight=max_in_flight,
        overflow="drop_oldest",
    )
    # Stream 2 orthogonal 2D slices + 2x downsampled 3D volume in ONE packed GPU submission per frame
    streamer.add_slice("xy_sub", "Vz", axis="z", index=7)
    streamer.add_slice("xz_center", "Vz", axis="y", index=32)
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
        async for frame in ec_fdtd.stream_frames_async(streamer):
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero stall async FieldStreamer benchmark")
    parser.add_argument("--captures", type=int, default=72, help="Number of streamed frame snapshots")
    parser.add_argument("--steps-per-capture", type=int, default=4, help="FDTD steps between captures")
    args = parser.parse_args()

    ctx = ec_fdtd.GpuContext()
    total_steps = args.captures * args.steps_per_capture
    print(
        f"Profiling async FieldStreamer ({TEST_SIZE[0]}x{TEST_SIZE[1]}x{TEST_SIZE[2]} microstrip, "
        f"{args.captures} captures x {args.steps_per_capture} steps = {total_steps} steps)..."
    )

    t_base = bench_baseline_fdtd(ctx, args.captures, args.steps_per_capture)
    t_naive, peak_naive = bench_naive_sync_full_field(ctx, args.captures, args.steps_per_capture)
    t_prod_fast, t_tot_fast, n_fast, drop_fast, peak_fast, ticks_fast = asyncio.run(
        bench_async_streamer(ctx, args.captures, args.steps_per_capture, consumer_delay_s=0.0)
    )
    t_prod_slow, t_tot_slow, n_slow, drop_slow, peak_slow, ticks_slow = asyncio.run(
        bench_async_streamer(ctx, args.captures, args.steps_per_capture, consumer_delay_s=0.015)
    )

    print("\n--- Async streaming results ---")
    print(
        f"  1. Baseline FDTD only                 : {t_base*1e3:7.1f} ms "
        f"({total_steps / t_base:7.1f} steps/s)"
    )
    print(
        f"  2. Naive sync read_field('vz')        : {t_naive*1e3:7.1f} ms "
        f"({total_steps / t_naive:7.1f} steps/s, overhead = {(t_naive - t_base)*1e3/args.captures:.2f} ms/frame, peak={peak_naive:.3f} V)"
    )
    print(
        f"  3. Async FieldStreamer (fast consumer): FDTD={t_prod_fast*1e3:6.1f} ms / total={t_tot_fast*1e3:6.1f} ms "
        f"({total_steps / t_prod_fast:7.1f} steps/s, overhead = {(t_prod_fast - t_base)*1e3/args.captures:.2f} ms/frame, "
        f"received={n_fast}/{args.captures}, dropped={drop_fast}, peak={peak_fast:.3f} V, ticks={ticks_fast})"
    )
    print(
        f"  4. Async FieldStreamer (slow 15ms UI) : FDTD={t_prod_slow*1e3:6.1f} ms / total={t_tot_slow*1e3:6.1f} ms "
        f"({total_steps / t_prod_slow:7.1f} steps/s, FDTD overhead = {(t_prod_slow - t_base)*1e3/args.captures:.2f} ms/frame, "
        f"received={n_slow}/{args.captures}, dropped={drop_slow}, peak={peak_slow:.3f} V, ticks={ticks_slow})"
    )


if __name__ == "__main__":
    main()
