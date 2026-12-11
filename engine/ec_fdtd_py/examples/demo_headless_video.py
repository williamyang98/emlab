"""Headless GPU offscreen rendering, dynamic camera programming, and O(1)-RAM streaming video export.

Demonstrates a 3-stage bounded streaming pipeline that overlaps GPU FDTD stepping/rendering,
pooled GPU->CPU texture readbacks, and video encoding in constant memory even for 1024+ frames
at 1080p/4K:

  [Stage 1: GPU Producer (asyncio)]
     sim.step() x K -> sim.render(renderer, target) -> target.read_to_cpu(stream) -> sim.flush()
           |  asyncio.Queue(maxsize=max_in_flight)   (bounds GPU staging buffers)
  [Stage 2: Readback Drainer (asyncio)]
     frame = await ticket                            (releases GPU StagingLease immediately)
           |  queue.Queue(maxsize=encode_queue)      (bounds CPU frames in RAM + backpressure)
  [Stage 3: Streaming Encoder (OS Thread / ffmpeg subprocess)]
     writer.append_rgba(frame) -> disk / ffmpeg stdin (O(1) RAM)

Run from the repository root:
    python engine/ec_fdtd_py/examples/demo_headless_video.py
    python engine/ec_fdtd_py/examples/demo_headless_video.py --width 1920 --height 1080 --frames 1024 --out video.mp4 --skip-benchmark
    python engine/ec_fdtd_py/examples/demo_headless_video.py --view slice --out slice.apng
"""

from __future__ import annotations

import argparse
import asyncio
from io import BufferedWriter
import math
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from typing import Protocol
import zlib

import numpy as np
from numpy.typing import NDArray

import ec_fdtd


# ---------------------------------------------------------------------------
# O(1)-RAM streaming video writers (.avi, .apng, and ffmpeg .mp4/.mkv/.webm)
# ---------------------------------------------------------------------------


class StreamingFrameWriter(Protocol):
    def append_rgba(self, rgba: NDArray[np.uint8]) -> None: ...
    def close(self) -> int: ...


class StreamingAviWriter:
    """Streams uncompressed 24-bit BGR RIFF AVI directly to disk in O(1) RAM.

    Writes placeholder RIFF/hdrl/movi headers on open, streams each `00db` frame chunk directly
    to disk while keeping only the 16-byte `idx1` offset entry per frame, and seeks back on
    `close()` to patch the final chunk sizes.
    """

    _MAX_RIFF_BYTES = 0xFFFF_FFFF

    def __init__(self, path: Path, width: int, height: int, fps: int = 30) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.fps = max(1, int(fps))
        self.row_stride = ((width * 3 + 3) // 4) * 4
        self.frame_size = self.row_stride * height
        self._frame_count = 0
        self._movi_payload_bytes = 4  # starts with b"movi"
        self._idx1_entries = bytearray()
        self._pad_buf = np.zeros((height, self.row_stride), dtype=np.uint8) if (self.row_stride > width * 3) else None

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp: BufferedWriter = self.path.open("wb")
        self._header_bytes = self._build_header(frame_count=0, riff_size=0, movi_size=4)
        self._fp.write(self._header_bytes)

    def _build_header(self, frame_count: int, riff_size: int, movi_size: int) -> bytes:
        us_per_frame = int(round(1_000_000 / self.fps))
        max_bytes_per_sec = self.frame_size * self.fps

        avih = struct.pack(
            "<14I",
            us_per_frame,
            max_bytes_per_sec,
            0,
            0x10,  # AVIF_HASINDEX
            frame_count,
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
            frame_count,
            self.frame_size,
            0xFFFFFFFF,
            0,
            0,
            0,
            self.width,
            self.height,
        )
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
        return (
            b"RIFF"
            + struct.pack("<I", riff_size)
            + b"AVI "
            + hdrl
            + b"LIST"
            + struct.pack("<I", movi_size)
            + b"movi"
        )

    def append_rgba(self, rgba: NDArray[np.uint8]) -> None:
        h, w, c = rgba.shape
        if (w, h, c) != (self.width, self.height, 4):
            raise ValueError(f"Expected frame shape {(self.height, self.width, 4)}, got {rgba.shape}")
        bgr = np.ascontiguousarray(rgba[::-1, :, 2::-1])
        pad_byte = b"\x00" if (self.frame_size & 1) else b""
        chunk_total = 8 + self.frame_size + len(pad_byte)
        projected = len(self._header_bytes) + self._movi_payload_bytes + chunk_total + len(self._idx1_entries) + 24
        if projected > self._MAX_RIFF_BYTES:
            raise RuntimeError(
                "Uncompressed RIFF AVI exceeded its 4 GiB container limit; "
                "use .mp4 (ffmpeg) or .apng for high-resolution / long recordings."
            )

        offset = self._movi_payload_bytes
        self._fp.write(b"00db")
        self._fp.write(struct.pack("<I", self.frame_size))
        if self._pad_buf is not None:
            self._pad_buf[:, : self.width * 3] = bgr.reshape(self.height, self.width * 3)
            self._fp.write(memoryview(self._pad_buf))
        else:
            self._fp.write(memoryview(bgr))
        if pad_byte:
            self._fp.write(pad_byte)

        self._idx1_entries.extend(struct.pack("<4sIII", b"00db", 0x10, offset, self.frame_size))
        self._movi_payload_bytes += chunk_total
        self._frame_count += 1

    def close(self) -> int:
        try:
            self._fp.write(b"idx1")
            self._fp.write(struct.pack("<I", len(self._idx1_entries)))
            self._fp.write(self._idx1_entries)
            if len(self._idx1_entries) & 1:
                self._fp.write(b"\x00")

            total_size = self._fp.tell()
            riff_size = total_size - 8
            if riff_size > self._MAX_RIFF_BYTES:
                raise RuntimeError("RIFF AVI exceeded 4 GiB container limit")
            patched = self._build_header(
                frame_count=self._frame_count,
                riff_size=riff_size,
                movi_size=self._movi_payload_bytes,
            )
            self._fp.seek(0)
            self._fp.write(patched)
            return total_size
        finally:
            self._fp.close()


class StreamingApngWriter:
    """Streams an animated PNG (.apng) directly to disk in O(1) RAM using stdlib zlib."""

    def __init__(self, path: Path, width: int, height: int, fps: int = 30) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.delay_num = 1
        self.delay_den = max(1, int(fps))
        self._frame_count = 0
        self._seq = 0
        self._scanline_buf = np.empty((height, width * 4 + 1), dtype=np.uint8)
        self._scanline_buf[:, 0] = 0

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp: BufferedWriter = self.path.open("wb")
        self._fp.write(b"\x89PNG\r\n\x1a\n")
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
        self._fp.write(self._png_chunk(b"IHDR", ihdr))
        self._actl_offset = self._fp.tell()
        self._fp.write(self._png_chunk(b"acTL", struct.pack(">II", 0, 0)))

    @staticmethod
    def _png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    def append_rgba(self, rgba: NDArray[np.uint8]) -> None:
        h, w, c = rgba.shape
        if (w, h, c) != (self.width, self.height, 4):
            raise ValueError(f"Expected frame shape {(self.height, self.width, 4)}, got {rgba.shape}")
        fctl = struct.pack(
            ">IIIIIHHBB",
            self._seq,
            self.width,
            self.height,
            0,
            0,
            self.delay_num,
            self.delay_den,
            0,  # APNG_DISPOSE_OP_NONE
            0,  # APNG_BLEND_OP_SOURCE
        )
        self._seq += 1
        self._fp.write(self._png_chunk(b"fcTL", fctl))

        self._scanline_buf[:, 1:] = np.ascontiguousarray(rgba).reshape(h, w * 4)
        compressed = zlib.compress(memoryview(self._scanline_buf), level=3)
        if self._frame_count == 0:
            self._fp.write(self._png_chunk(b"IDAT", compressed))
        else:
            self._fp.write(self._png_chunk(b"fdAT", struct.pack(">I", self._seq) + compressed))
            self._seq += 1
        self._frame_count += 1

    def close(self) -> int:
        try:
            self._fp.write(self._png_chunk(b"IEND", b""))
            total_size = self._fp.tell()
            self._fp.seek(self._actl_offset)
            self._fp.write(self._png_chunk(b"acTL", struct.pack(">II", self._frame_count, 0)))
            return total_size
        finally:
            self._fp.close()


class StreamingFfmpegMp4Writer:
    """Streams raw RGBA frames directly into an `ffmpeg` subprocess stdin pipe in O(1) RAM."""

    def __init__(self, path: Path, width: int, height: int, fps: int = 30) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found on PATH; use .avi or .apng output instead.")
        self.path = path
        self.width = width
        self.height = height
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{width}x{height}",
            "-r",
            str(max(1, int(fps))),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def append_rgba(self, rgba: NDArray[np.uint8]) -> None:
        h, w, c = rgba.shape
        if (w, h, c) != (self.width, self.height, 4):
            raise ValueError(f"Expected frame shape {(self.height, self.width, 4)}, got {rgba.shape}")
        assert self._proc.stdin is not None
        contig = np.ascontiguousarray(rgba)
        try:
            self._proc.stdin.write(memoryview(contig))
        except BrokenPipeError as exc:
            stderr = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
            raise RuntimeError(f"ffmpeg pipe closed early: {stderr}") from exc

    def close(self) -> int:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        stderr = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
        rc = self._proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}): {stderr}")
        return self.path.stat().st_size


def open_streaming_writer(path: Path, width: int, height: int, fps: int) -> StreamingFrameWriter:
    ext = path.suffix.lower()
    if ext == ".avi":
        return StreamingAviWriter(path, width, height, fps=fps)
    if ext in {".apng", ".png"}:
        return StreamingApngWriter(path, width, height, fps=fps)
    if ext in {".mp4", ".mkv", ".webm", ".mov"}:
        return StreamingFfmpegMp4Writer(path, width, height, fps=fps)
    raise ValueError(f"Unsupported output extension '{ext}'; use .mp4, .avi, or .apng")


# ---------------------------------------------------------------------------
# Simulation builder & programmable camera choreography
# ---------------------------------------------------------------------------


# The board in metres: an FR-4 microstrip with a PEC ground and trace, meshed with 0.2 mm cells in
# the substrate and graded up in the air above it.
RESOLUTION = 0.2e-3
BOARD_LENGTH = 22.4e-3
BOARD_WIDTH = 10.4e-3
SUBSTRATE_H = 0.8e-3
TRACE_W = 0.8e-3


def build_microstrip_sim(
    ctx: ec_fdtd.GpuContext,
    total_steps: int,
) -> tuple[ec_fdtd.Simulation, ec_fdtd.SourceHandle, NDArray[np.float32]]:
    """Declares a 3D FR-4 microstrip in metres, meshes it, and bakes it: `(sim, src, pulse)`."""
    y0 = (BOARD_WIDTH - TRACE_W) / 2
    scene = ec_fdtd.ContinuousScene()
    scene.add(
        ec_fdtd.Material.pec(), ec_fdtd.Shape.sheet_xy(0.0, (0, BOARD_LENGTH), (0, BOARD_WIDTH))
    )
    scene.add(
        ec_fdtd.Material.fr4(),
        ec_fdtd.Shape.cuboid((0, 0, 0), (BOARD_LENGTH, BOARD_WIDTH, SUBSTRATE_H)),
    )
    scene.add(
        ec_fdtd.Material.pec(),
        ec_fdtd.Shape.sheet_xy(SUBSTRATE_H, (0, BOARD_LENGTH), (y0, y0 + TRACE_W)),
    )
    # Launch a smooth wideband bipolar Gaussian pulse near the -X PML interface.
    launch = scene.add_source(((0.8e-3, y0, 0.0), (0.8e-3, y0 + TRACE_W, SUBSTRATE_H)), "z")
    # PIT-007: straddling cells at the trace's edges; the board runs into the x and y PML.
    mesher = (
        ec_fdtd.Mesher(30e9)
        .resolution(RESOLUTION)
        .pml_axis("x", 8)
        .pml_axis("y", 6)
        .pml_axis("z", 4)
        .padding_axis("z", RESOLUTION, 2.2e-3)
        .thirds_rule(True)
        .pml_through_axis("x", True, True)
        .pml_through_axis("y", True, True)
    )
    discrete, _ = mesher.mesh(scene)
    sim = discrete.bake_simulation(context=ctx)
    src = sim.source(launch)

    n_steps = max(1, int(total_steps))
    t = np.arange(n_steps, dtype=np.float32)
    # Repeat pulses gently on long recordings so the microstrip stays visually active past 360 steps.
    period = 240.0
    t_mod = np.mod(t, period)
    arg = (t_mod - 28.0) / 7.0
    pulse = (-arg * np.exp(-0.5 * arg**2) * 3.0).astype(np.float32)
    return sim, src, pulse


def update_scene_for_frame(
    cam: ec_fdtd.Camera3D,
    vol_renderer: ec_fdtd.VolumeRenderer,
    slice_renderer: ec_fdtd.SliceRenderer,
    view: str,
    frame_idx: int,
    total_frames: int,
    grid_size: tuple[int, int, int],
    aspect: float,
) -> None:
    """Mutates the shared `Camera3D` (and clip/slice state) for frame `frame_idx`."""
    u = frame_idx / max(total_frames - 1, 1)
    if view == "slice":
        z_slice = int(round(6 + 3.0 * math.sin(math.pi * u)))
        z_slice = max(0, min(grid_size[2] - 1, z_slice))
        fitted = ec_fdtd.Camera3D.fit_slice(
            grid_size, slice_axis="z", slice_index=z_slice, aspect=aspect
        )
        cam.target = fitted.target
        cam.yaw = fitted.yaw
        cam.pitch = fitted.pitch
        cam.distance = fitted.distance
        cam.fov_deg = fitted.fov_deg
        slice_renderer.slice_index = z_slice
        return

    base = ec_fdtd.Camera3D.fit_to_grid(grid_size)
    # Orbit azimuth 140 degrees around the microstrip while undulating pitch & zooming in
    cam.target = base.target
    cam.yaw = -0.75 + u * (math.pi * 0.85)
    cam.pitch = 0.52 + 0.22 * math.sin(2.0 * math.pi * u)
    cam.distance = base.distance * (0.92 - 0.18 * math.sin(math.pi * u))
    cam.fov_deg = 42.0

    # Smooth cross-section Y-clip sweep in the middle third of the animation
    if 0.35 <= u <= 0.70:
        phase = (u - 0.35) / 0.35
        clip_y_max = 1.0 - 0.45 * math.sin(math.pi * phase)
    else:
        clip_y_max = 1.0
    vol_renderer.clip_max = (1.0, float(clip_y_max), 1.0)


# ---------------------------------------------------------------------------
# Profiling runs: baseline FDTD vs sync render vs 3-stage streaming pipeline
# ---------------------------------------------------------------------------


def run_baseline_fdtd(
    ctx: ec_fdtd.GpuContext,
    total_frames: int,
    steps_per_frame: int,
) -> float:
    total_steps = total_frames * steps_per_frame
    sim, src, wave = build_microstrip_sim(ctx, total_steps)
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
) -> float:
    """Synchronous `.wait()` baseline (discards each frame immediately to stay O(1) RAM)."""
    total_steps = total_frames * steps_per_frame
    sim, src, wave = build_microstrip_sim(ctx, total_steps)
    stream = sim.stream()
    target = ec_fdtd.RenderTarget(ctx, width=width, height=height)
    aspect = width / max(height, 1)
    cam = ec_fdtd.Camera3D.fit_to_grid(sim.size)
    vol_renderer = ec_fdtd.VolumeRenderer(
        camera=cam, quantity="voltage", axis="z", scale_db=14.0, density=0.22
    )
    slice_renderer = ec_fdtd.SliceRenderer(
        camera=cam,
        slice_axis="z",
        slice_index=sim.size[2] // 2,
        scale_db=14.0,
        opacity=0.75 if view == "scene" else 1.0,
        xray_transparency=(view == "scene"),
    )
    overlay_renderer = ec_fdtd.OverlayRenderer(camera=cam, labels=False)
    overlay_renderer.sync_from_simulation(sim)

    def render_frame(frame_idx: int) -> None:
        update_scene_for_frame(
            cam, vol_renderer, slice_renderer, view, frame_idx, total_frames, sim.size, aspect
        )
        target.clear(stream)
        if view in ("volume", "scene"):
            sim.render(vol_renderer, target)
        if view in ("slice", "scene"):
            sim.render(slice_renderer, target)
        if view == "scene":
            sim.render(overlay_renderer, target)

    # Warm-up shaders & textures before timing
    render_frame(0)
    _ = target.read_to_cpu(stream).wait()
    sim.reset_fields()

    t0 = time.perf_counter()
    for f in range(total_frames):
        s0 = f * steps_per_frame
        for v in wave[s0 : s0 + steps_per_frame]:
            sim.update_source(src, float(v))
            sim.step()
        render_frame(f)
        _frame = target.read_to_cpu(stream).wait()
    return time.perf_counter() - t0


async def run_async_streaming_render(
    ctx: ec_fdtd.GpuContext,
    width: int,
    height: int,
    view: str,
    total_frames: int,
    steps_per_frame: int,
    out_path: Path,
    fps: int,
    max_in_flight: int = 3,
    encode_queue_size: int = 4,
) -> tuple[float, int, int]:
    """3-stage bounded streaming pipeline: GPU producer -> async readback drainer -> encoder thread."""
    total_steps = total_frames * steps_per_frame
    sim, src, wave = build_microstrip_sim(ctx, total_steps)
    stream = sim.stream()
    target = ec_fdtd.RenderTarget(ctx, width=width, height=height)
    aspect = width / max(height, 1)
    cam = ec_fdtd.Camera3D.fit_to_grid(sim.size)
    vol_renderer = ec_fdtd.VolumeRenderer(
        camera=cam, quantity="voltage", axis="z", scale_db=14.0, density=0.22
    )
    slice_renderer = ec_fdtd.SliceRenderer(
        camera=cam,
        slice_axis="z",
        slice_index=sim.size[2] // 2,
        scale_db=14.0,
        opacity=0.75 if view == "scene" else 1.0,
        xray_transparency=(view == "scene"),
    )
    overlay_renderer = ec_fdtd.OverlayRenderer(camera=cam, labels=False)
    overlay_renderer.sync_from_simulation(sim)

    def render_frame(frame_idx: int) -> None:
        update_scene_for_frame(
            cam, vol_renderer, slice_renderer, view, frame_idx, total_frames, sim.size, aspect
        )
        target.clear(stream)
        if view in ("volume", "scene"):
            sim.render(vol_renderer, target)
        if view in ("slice", "scene"):
            sim.render(slice_renderer, target)
        if view == "scene":
            sim.render(overlay_renderer, target)

    # Warm-up pipelines before timing
    render_frame(0)
    _ = target.read_to_cpu(stream).wait()
    sim.reset_fields()

    writer = open_streaming_writer(out_path, width, height, fps=fps)

    # Bounded queues enforce O(1) GPU staging RAM and O(1) CPU frame RAM end-to-end.
    loop = asyncio.get_running_loop()
    readback_q: asyncio.Queue[ec_fdtd.ImageReadback | None] = asyncio.Queue(
        maxsize=max(1, max_in_flight)
    )
    encode_q: queue.Queue[NDArray[np.uint8] | None] = queue.Queue(
        maxsize=max(1, encode_queue_size)
    )
    stop_encode = threading.Event()
    abort_event = asyncio.Event()
    encoder_error: list[BaseException] = []
    exported_bytes = 0

    def put_encode_cancellable(item: NDArray[np.uint8] | None) -> bool:
        """Pushes to `encode_q` without hanging forever if the encoder thread aborted."""
        while not stop_encode.is_set():
            try:
                encode_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def encoder_worker() -> None:
        nonlocal exported_bytes
        try:
            while True:
                frame = encode_q.get()
                if frame is None:
                    break
                writer.append_rgba(frame)
                del frame
        except BaseException as exc:  # noqa: BLE001
            encoder_error.append(exc)
            stop_encode.set()
            loop.call_soon_threadsafe(abort_event.set)
            # Drain any queued frames so references are released immediately.
            while True:
                try:
                    encode_q.get_nowait()
                except queue.Empty:
                    break
        finally:
            try:
                exported_bytes = writer.close()
            except BaseException as exc:  # noqa: BLE001
                if not encoder_error:
                    encoder_error.append(exc)
                    stop_encode.set()
                    loop.call_soon_threadsafe(abort_event.set)

    ticks = 0
    done_flag = False

    async def background_app_task() -> None:
        nonlocal ticks
        while not done_flag:
            ticks += 1
            await asyncio.sleep(0.002)

    async def put_readback_cancellable(item: ec_fdtd.ImageReadback | None) -> bool:
        """Pushes to `readback_q`, aborting immediately if `abort_event` fires."""
        if abort_event.is_set():
            return False
        put_task = asyncio.create_task(readback_q.put(item))
        abort_task = asyncio.create_task(abort_event.wait())
        done, pending = await asyncio.wait(
            {put_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for p in pending:
            p.cancel()
        if abort_task in done and put_task not in done:
            return False
        return True

    async def gpu_producer() -> None:
        try:
            for f in range(total_frames):
                if abort_event.is_set():
                    break
                s0 = f * steps_per_frame
                for v in wave[s0 : s0 + steps_per_frame]:
                    sim.update_source(src, float(v))
                    sim.step()
                render_frame(f)
                ticket = target.read_to_cpu(stream)
                sim.flush()
                # Backpressure: pauses GPU submission if `max_in_flight` readbacks are queued,
                # but wakes immediately if the encoder aborts so it can never deadlock.
                if not await put_readback_cancellable(ticket):
                    break
        finally:
            await put_readback_cancellable(None)

    async def readback_drainer() -> None:
        try:
            while not abort_event.is_set():
                get_task = asyncio.create_task(readback_q.get())
                abort_task = asyncio.create_task(abort_event.wait())
                done, pending = await asyncio.wait(
                    {get_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending:
                    p.cancel()
                if abort_task in done and get_task not in done:
                    break
                ticket = get_task.result()
                if ticket is None:
                    break
                # Event-driven await releases the GPU StagingLease immediately on completion.
                frame = await ticket
                if abort_event.is_set():
                    break
                # Push to bounded encode_q off the event loop so backpressure never stalls asyncio.
                if not await asyncio.to_thread(put_encode_cancellable, frame):
                    break
        finally:
            # Drain any remaining queued tickets so gpu_producer can never stall on readback_q.
            while True:
                try:
                    readback_q.get_nowait()
                except asyncio.QueueEmpty:
                    break
            await asyncio.to_thread(put_encode_cancellable, None)

    enc_thread = threading.Thread(target=encoder_worker, name="ec_fdtd_video_encoder", daemon=True)
    enc_thread.start()
    bg_task = asyncio.create_task(background_app_task())

    t0 = time.perf_counter()
    try:
        await asyncio.gather(gpu_producer(), readback_drainer())
        await asyncio.to_thread(enc_thread.join)
    finally:
        done_flag = True
        await bg_task

    if encoder_error:
        raise encoder_error[0]

    elapsed = time.perf_counter() - t0
    return elapsed, exported_bytes, ticks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Headless O(1)-RAM streaming GPU render & video export demo"
    )
    parser.add_argument("--width", type=int, default=640, help="Frame width in pixels")
    parser.add_argument("--height", type=int, default=360, help="Frame height in pixels")
    parser.add_argument("--frames", type=int, default=72, help="Number of frames to render")
    parser.add_argument("--steps-per-frame", type=int, default=4, help="FDTD steps per frame")
    parser.add_argument("--fps", type=int, default=24, help="Exported video FPS")
    parser.add_argument("--view", choices=["volume", "slice", "scene"], default="volume")
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=3,
        help="Max concurrent in-flight GPU->CPU texture readbacks (staging buffers)",
    )
    parser.add_argument(
        "--encode-queue",
        type=int,
        default=4,
        help="Max decoded CPU frames buffered ahead of the streaming video encoder thread",
    )
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Skip baseline FDTD and synchronous .wait() benchmark passes; run only streaming export",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output video path (.mp4 if ffmpeg is installed, .avi, or .apng). Defaults to temp dir.",
    )
    args = parser.parse_args()

    out_path: Path = args.out or (
        Path(tempfile.gettempdir()) / f"ec_fdtd_headless_{args.view}_{args.width}x{args.height}.avi"
    )

    # Auto-size the GPU staging pool budget so large frames (e.g. 1080p/4K) reuse buffers cleanly.
    frame_mb = math.ceil((args.width * args.height * 4) / (1024 * 1024))
    staging_pool_mb = max(64, frame_mb * (args.max_in_flight + 1))
    ctx = ec_fdtd.GpuContext(staging_pool_mb=staging_pool_mb)
    total_steps = args.frames * args.steps_per_frame

    print(
        f"Streaming offscreen render ({args.view}, {args.width}x{args.height}, "
        f"{args.frames} frames x {args.steps_per_frame} steps = {total_steps} steps, "
        f"max_in_flight={args.max_in_flight}, encode_queue={args.encode_queue}, "
        f"staging_pool={staging_pool_mb} MiB)..."
    )

    t_fdtd: float | None = None
    t_sync: float | None = None
    if not args.skip_benchmark:
        t_fdtd = run_baseline_fdtd(ctx, args.frames, args.steps_per_frame)
        t_sync = run_sync_render(
            ctx, args.width, args.height, args.view, args.frames, args.steps_per_frame
        )

    t_async, nbytes, ticks = asyncio.run(
        run_async_streaming_render(
            ctx,
            args.width,
            args.height,
            args.view,
            args.frames,
            args.steps_per_frame,
            out_path=out_path,
            fps=args.fps,
            max_in_flight=args.max_in_flight,
            encode_queue_size=args.encode_queue,
        )
    )

    print("\n--- Results ---")
    if t_fdtd is not None and t_sync is not None:
        print(
            f"  Baseline FDTD only          : {t_fdtd*1e3:7.1f} ms "
            f"({total_steps / t_fdtd:7.1f} steps/s, {t_fdtd*1e3/total_steps:.3f} ms/step)"
        )
        print(
            f"  Sync FDTD + render (no enc) : {t_sync*1e3:7.1f} ms "
            f"({args.frames / t_sync:7.1f} FPS, overhead = {(t_sync - t_fdtd)*1e3/args.frames:.2f} ms/frame)"
        )
    print(
        f"  Async 3-stage stream + enc  : {t_async*1e3:7.1f} ms "
        f"({args.frames / t_async:7.1f} FPS, asyncio ticks = {ticks})"
    )
    print(f"\nExported {args.frames} frames -> {out_path} ({nbytes / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
