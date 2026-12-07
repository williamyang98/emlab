"""Option 2 demo: headless GPU offscreen rendering, dynamic camera programming,
profiling (FDTD-only vs sync vs pipelined async), and zero-dependency video export.

Run from the repository root:
    python engine/ec_fdtd_py/examples/demo_headless_video.py
    python engine/ec_fdtd_py/examples/demo_headless_video.py --width 640 --height 360 --frames 90 --out video.avi
    python engine/ec_fdtd_py/examples/demo_headless_video.py --view slice --out slice.apng
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
import zlib

import numpy as np
from numpy.typing import NDArray

import ec_fdtd


# ---------------------------------------------------------------------------
# Zero-dependency video exporters (.avi, .apng, plus optional ffmpeg .mp4)
# ---------------------------------------------------------------------------


class UncompressedAviWriter:
    """Writes standard uncompressed 24-bit BGR RIFF AVI playable in VLC / Media Player / FFmpeg."""

    def __init__(self, path: Path, width: int, height: int, fps: int = 30) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.fps = max(1, int(fps))
        self.row_stride = ((width * 3 + 3) // 4) * 4
        self.frame_size = self.row_stride * height
        self._frames: list[bytes] = []

    def append_rgba(self, rgba: NDArray[np.uint8]) -> None:
        h, w, c = rgba.shape
        if (w, h, c) != (self.width, self.height, 4):
            raise ValueError(f"Expected frame shape {(self.height, self.width, 4)}, got {rgba.shape}")
        # AVI BI_RGB bottom-up BGR24 rows padded to 4-byte boundary.
        bgr = np.ascontiguousarray(rgba[::-1, :, 2::-1])
        pad = self.row_stride - self.width * 3
        if pad > 0:
            padded = np.zeros((self.height, self.row_stride), dtype=np.uint8)
            padded[:, : self.width * 3] = bgr.reshape(self.height, self.width * 3)
            self._frames.append(padded.tobytes())
        else:
            self._frames.append(bgr.tobytes())

    def close(self) -> int:
        n = len(self._frames)
        us_per_frame = int(round(1_000_000 / self.fps))
        max_bytes_per_sec = self.frame_size * self.fps

        # Main AVI header (avih, 56 bytes)
        avih = struct.pack(
            "<14I",
            us_per_frame,
            max_bytes_per_sec,
            0,
            0x10,  # AVIF_HASINDEX
            n,
            0,
            1,  # 1 stream
            self.frame_size,
            self.width,
            self.height,
            0,
            0,
            0,
            0,
        )
        # Stream header (strh, 56 bytes)
        strh = struct.pack(
            "<4s4sIHHIIIIIIII4h",
            b"vids",
            b"DIB ",
            0,
            0,
            0,
            0,
            1,
            self.fps,
            0,
            n,
            self.frame_size,
            0xFFFFFFFF,
            0,
            0,
            0,
            self.width,
            self.height,
        )
        # BITMAPINFOHEADER (strf, 40 bytes)
        strf = struct.pack(
            "<IiiHHIIiiII",
            40,
            self.width,
            self.height,
            1,
            24,
            0,  # BI_RGB
            self.frame_size,
            0,
            0,
            0,
            0,
        )

        def chunk(tag: bytes, payload: bytes) -> bytes:
            pad = b"\x00" if (len(payload) & 1) else b""
            return tag + struct.pack("<I", len(payload)) + payload + pad

        def riff_list(list_type: bytes, payload: bytes) -> bytes:
            return chunk(b"LIST", list_type + payload)

        strl = riff_list(b"strl", chunk(b"strh", strh) + chunk(b"strf", strf))
        hdrl = riff_list(b"hdrl", chunk(b"avih", avih) + strl)

        movi_chunks = bytearray()
        idx1_entries = bytearray()
        offset = 4  # relative to 'movi'
        for raw in self._frames:
            frame_chunk = chunk(b"00db", raw)
            movi_chunks.extend(frame_chunk)
            idx1_entries.extend(struct.pack("<4sIII", b"00db", 0x10, offset, len(raw)))
            offset += len(frame_chunk)

        movi = riff_list(b"movi", bytes(movi_chunks))
        idx1 = chunk(b"idx1", bytes(idx1_entries))
        body = b"AVI " + hdrl + movi + idx1
        riff = b"RIFF" + struct.pack("<I", len(body)) + body

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(riff)
        return len(riff)


def write_apng(path: Path, frames: list[NDArray[np.uint8]], fps: int = 30) -> int:
    """Writes a standard animated PNG (.apng) using only stdlib zlib + struct."""
    if not frames:
        raise ValueError("Cannot write APNG with 0 frames")
    height, width, _ = frames[0].shape
    delay_num = 1
    delay_den = max(1, int(fps))

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    def encode_scanlines(rgba: NDArray[np.uint8]) -> bytes:
        # Filter byte 0 (None) per scanline.
        h, w, _ = rgba.shape
        buf = np.empty((h, w * 4 + 1), dtype=np.uint8)
        buf[:, 0] = 0
        buf[:, 1:] = np.ascontiguousarray(rgba).reshape(h, w * 4)
        return zlib.compress(buf.tobytes(), level=3)

    out = bytearray(b"\x89PNG\r\n\x1a\n")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    out.extend(png_chunk(b"IHDR", ihdr))
    out.extend(png_chunk(b"acTL", struct.pack(">II", len(frames), 0)))

    seq = 0
    for idx, frame in enumerate(frames):
        fctl = struct.pack(
            ">IIIIIHHBB",
            seq,
            width,
            height,
            0,
            0,
            delay_num,
            delay_den,
            0,  # APNG_DISPOSE_OP_NONE
            0,  # APNG_BLEND_OP_SOURCE
        )
        seq += 1
        out.extend(png_chunk(b"fcTL", fctl))
        compressed = encode_scanlines(frame)
        if idx == 0:
            out.extend(png_chunk(b"IDAT", compressed))
        else:
            out.extend(png_chunk(b"fdAT", struct.pack(">I", seq) + compressed))
            seq += 1

    out.extend(png_chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return len(out)


def write_ffmpeg_mp4(path: Path, frames: list[NDArray[np.uint8]], fps: int = 30) -> int:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH; use .avi or .apng output instead.")
    height, width, _ = frames[0].shape
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    proc = subprocess.run(
        cmd,
        input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.decode(errors='replace')}")
    return path.stat().st_size


# ---------------------------------------------------------------------------
# Simulation builder & programmable camera choreography
# ---------------------------------------------------------------------------


def build_microstrip_sim(
    ctx: ec_fdtd.GpuContext,
) -> tuple[ec_fdtd.Simulation, ec_fdtd.SourceHandle, NDArray[np.float32]]:
    """Builds a 3D FR-4 microstrip wave-propagation scene with rich 3D field structure."""
    nx, ny, nz = 128, 64, 24
    pml = (8, 6, 4)
    dx = 0.2e-3
    setup = ec_fdtd.Setup(
        size=(nx, ny, nz),
        cell_spacing=(dx, dx, dx),
        pml=pml,
    )
    z_gnd = 5
    z_sub_end = 9  # 4 cells FR-4
    y_trace_start = ny // 2 - 2
    y_trace_end = ny // 2 + 2

    # FR-4 dielectric substrate across full XY plane
    setup.epsilon_r[z_gnd:z_sub_end, :, :] = ec_fdtd.FR4_EPSILON_R

    # Infinitely thin PEC ground plane & signal trace
    setup.add_pec_sheet("z", z_gnd, (0, nx), (0, ny))
    setup.add_pec_sheet("z", z_sub_end, (0, nx), (y_trace_start, y_trace_end))
    sim = setup.bake_simulation(context=ctx)

    # Launch a smooth wideband bipolar Gaussian pulse near the -X PML interface
    src_x = 12
    src = sim.add_source(
        (src_x, y_trace_start, z_gnd),
        (1, y_trace_end - y_trace_start, z_sub_end - z_gnd),
        direction="z",
        value=1.0,
        label="launch",
    )

    total_steps = 360
    t = np.arange(total_steps, dtype=np.float32)
    arg = (t - 28.0) / 7.0
    pulse = (-arg * np.exp(-0.5 * arg**2) * 3.0).astype(np.float32)
    return sim, src, pulse


def program_volume_camera(
    frame_idx: int,
    total_frames: int,
    grid_size: tuple[int, int, int],
) -> ec_fdtd.VolumeCamera:
    """Computes a smooth cinematic 3D camera + dynamic clip sweep for frame `frame_idx`."""
    u = frame_idx / max(total_frames - 1, 1)
    target, default_dist = ec_fdtd.VolumeCamera.fit_to_size(grid_size)

    # Orbit azimuth 140 degrees around the microstrip while undulating pitch & zooming in
    yaw = -0.75 + u * (math.pi * 0.85)
    pitch = 0.52 + 0.22 * math.sin(2.0 * math.pi * u)
    distance = default_dist * (0.92 - 0.18 * math.sin(math.pi * u))

    # Smooth cross-section Y-clip sweep in the middle third of the animation
    if 0.35 <= u <= 0.70:
        phase = (u - 0.35) / 0.35
        clip_y_max = 1.0 - 0.45 * math.sin(math.pi * phase)
    else:
        clip_y_max = 1.0

    return ec_fdtd.VolumeCamera(
        quantity="voltage",
        axis="z",
        scale_db=14.0,
        density=0.22,
        yaw=yaw,
        pitch=pitch,
        distance=distance,
        target=target,
        fov_deg=42.0,
        clip_min=(0.0, 0.0, 0.0),
        clip_max=(1.0, float(clip_y_max), 1.0),
        show_bounds=True,
    )


def program_slice_camera(frame_idx: int, total_frames: int, nz: int) -> ec_fdtd.SliceCamera:
    """Animates a 2D slice camera gently sweeping Z around the substrate midplane."""
    u = frame_idx / max(total_frames - 1, 1)
    z_slice = int(round(6 + 3.0 * math.sin(math.pi * u)))
    z_slice = max(0, min(nz - 1, z_slice))
    return ec_fdtd.SliceCamera(
        quantity="voltage",
        axis="z",
        z_slice=z_slice,
        scale_db=14.0,
    )


# ---------------------------------------------------------------------------
# Profiling runs: baseline FDTD vs sync render vs pipelined async render
# ---------------------------------------------------------------------------


def run_baseline_fdtd(
    ctx: ec_fdtd.GpuContext,
    total_frames: int,
    steps_per_frame: int,
) -> float:
    sim, src, pulse = build_microstrip_sim(ctx)
    total_steps = total_frames * steps_per_frame
    wave = pulse[:total_steps]
    # Warm-up 1 step so pipelines are compiled
    sim.step()
    sim.sync()
    sim.reset_fields()

    t0 = time.perf_counter()
    for f in range(total_frames):
        s0 = f * steps_per_frame
        for v in wave[s0 : s0 + steps_per_frame]:
            sim.update_source(src, float(v))
            sim.step()
    sim.sync()
    return time.perf_counter() - t0


def run_sync_render(
    ctx: ec_fdtd.GpuContext,
    width: int,
    height: int,
    view: str,
    total_frames: int,
    steps_per_frame: int,
) -> tuple[float, list[NDArray[np.uint8]]]:
    sim, src, pulse = build_microstrip_sim(ctx)
    stream = sim.stream()
    target = ec_fdtd.RenderTarget(ctx, width=width, height=height)
    vol_renderer = ec_fdtd.VolumeRenderer(program_volume_camera(0, total_frames, sim.size))
    slice_renderer = ec_fdtd.SliceRenderer(program_slice_camera(0, total_frames, sim.size[2]))
    total_steps = total_frames * steps_per_frame
    wave = pulse[:total_steps]

    # Warm-up shaders & textures before timing
    sim.render(vol_renderer, target)
    _ = target.read_to_cpu(stream).wait()
    sim.reset_fields()

    frames: list[NDArray[np.uint8]] = []
    t0 = time.perf_counter()
    for f in range(total_frames):
        s0 = f * steps_per_frame
        for v in wave[s0 : s0 + steps_per_frame]:
            sim.update_source(src, float(v))
            sim.step()
        if view == "volume":
            vol_renderer.camera = program_volume_camera(f, total_frames, sim.size)
            sim.render(vol_renderer, target)
        else:
            slice_renderer.camera = program_slice_camera(f, total_frames, sim.size[2])
            sim.render(slice_renderer, target)
        frames.append(target.read_to_cpu(stream).wait())
    elapsed = time.perf_counter() - t0
    return elapsed, frames


async def run_async_pipelined_render(
    ctx: ec_fdtd.GpuContext,
    width: int,
    height: int,
    view: str,
    total_frames: int,
    steps_per_frame: int,
    max_in_flight: int = 3,
) -> tuple[float, list[NDArray[np.uint8]], int]:
    """Overlaps GPU FDTD steps with non-blocking pooled offscreen frame readbacks in asyncio."""
    sim, src, pulse = build_microstrip_sim(ctx)
    stream = sim.stream()
    target = ec_fdtd.RenderTarget(ctx, width=width, height=height)
    vol_renderer = ec_fdtd.VolumeRenderer(program_volume_camera(0, total_frames, sim.size))
    slice_renderer = ec_fdtd.SliceRenderer(program_slice_camera(0, total_frames, sim.size[2]))
    total_steps = total_frames * steps_per_frame
    wave = pulse[:total_steps]

    # Warm-up
    sim.render(vol_renderer, target)
    _ = target.read_to_cpu(stream).wait()
    sim.reset_fields()

    ticks = 0
    done_flag = False

    async def background_app_task() -> None:
        nonlocal ticks
        while not done_flag:
            ticks += 1
            await asyncio.sleep(0.002)

    bg_task = asyncio.create_task(background_app_task())
    in_flight: deque[ec_fdtd.ImageReadback] = deque()
    frames: list[NDArray[np.uint8]] = []

    t0 = time.perf_counter()
    for f in range(total_frames):
        s0 = f * steps_per_frame
        for v in wave[s0 : s0 + steps_per_frame]:
            sim.update_source(src, float(v))
            sim.step()
        if view == "volume":
            vol_renderer.camera = program_volume_camera(f, total_frames, sim.size)
            sim.render(vol_renderer, target)
        else:
            slice_renderer.camera = program_slice_camera(f, total_frames, sim.size[2])
            sim.render(slice_renderer, target)
        in_flight.append(target.read_to_cpu(stream))
        sim.flush()

        # Drain any completed frames opportunistically without stalling
        while in_flight:
            maybe = in_flight[0].try_take()
            if maybe is None:
                break
            in_flight.popleft()
            frames.append(maybe)

        # Backpressure bound: keep at most `max_in_flight` staged frames in flight
        if len(in_flight) >= max_in_flight:
            oldest = in_flight.popleft()
            frames.append(await oldest)
        else:
            await asyncio.sleep(0.0)

    while in_flight:
        oldest = in_flight.popleft()
        frames.append(await oldest)

    elapsed = time.perf_counter() - t0
    done_flag = True
    await bg_task
    return elapsed, frames, ticks


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless Option 2 profiling & video export demo")
    parser.add_argument("--width", type=int, default=640, help="Frame width in pixels")
    parser.add_argument("--height", type=int, default=360, help="Frame height in pixels")
    parser.add_argument("--frames", type=int, default=72, help="Number of frames to render")
    parser.add_argument("--steps-per-frame", type=int, default=4, help="FDTD steps per frame")
    parser.add_argument("--fps", type=int, default=24, help="Exported video FPS")
    parser.add_argument("--view", choices=["volume", "slice"], default="volume")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output video path (.avi, .apng, or .mp4 if ffmpeg is installed). Defaults to temp dir.",
    )
    args = parser.parse_args()

    out_path: Path = args.out or (
        Path(tempfile.gettempdir()) / f"ec_fdtd_headless_{args.view}_{args.width}x{args.height}.avi"
    )

    ctx = ec_fdtd.GpuContext()
    total_steps = args.frames * args.steps_per_frame

    print(
        f"Profiling offscreen rendering to video stream ({args.view}, {args.width}x{args.height}, "
        f"{args.frames} frames x {args.steps_per_frame} steps = {total_steps} steps)..."
    )

    t_fdtd = run_baseline_fdtd(ctx, args.frames, args.steps_per_frame)
    t_sync, _sync_frames = run_sync_render(
        ctx, args.width, args.height, args.view, args.frames, args.steps_per_frame
    )
    t_async, async_frames, ticks = asyncio.run(
        run_async_pipelined_render(
            ctx, args.width, args.height, args.view, args.frames, args.steps_per_frame, max_in_flight=3
        )
    )

    print("\n--- Profiling offscreen rendering to video stream results ---")
    print(
        f"  Baseline FDTD only       : {t_fdtd*1e3:7.1f} ms "
        f"({total_steps / t_fdtd:7.1f} steps/s, {t_fdtd*1e3/total_steps:.3f} ms/step)"
    )
    print(
        f"  Sync FDTD + render       : {t_sync*1e3:7.1f} ms "
        f"({args.frames / t_sync:7.1f} FPS, render+readback overhead = {(t_sync - t_fdtd)*1e3/args.frames:.2f} ms/frame)"
    )
    print(
        f"  Async pipelined (3-slot) : {t_async*1e3:7.1f} ms "
        f"({args.frames / t_async:7.1f} FPS, overhead = {(t_async - t_fdtd)*1e3/args.frames:.2f} ms/frame, "
        f"asyncio ticks = {ticks})"
    )

    t_enc0 = time.perf_counter()
    ext = out_path.suffix.lower()
    if ext == ".avi":
        writer = UncompressedAviWriter(out_path, args.width, args.height, fps=args.fps)
        for frame in async_frames:
            writer.append_rgba(frame)
        nbytes = writer.close()
    elif ext in {".apng", ".png"}:
        nbytes = write_apng(out_path, async_frames, fps=args.fps)
    elif ext == ".mp4":
        nbytes = write_ffmpeg_mp4(out_path, async_frames, fps=args.fps)
    else:
        raise ValueError(f"Unsupported output extension '{ext}'; use .avi, .apng, or .mp4")
    t_enc = time.perf_counter() - t_enc0

    print(
        f"\nExported {len(async_frames)} frames -> {out_path} "
        f"({nbytes / (1024 * 1024):.2f} MiB in {t_enc*1e3:.1f} ms)"
    )


if __name__ == "__main__":
    main()
