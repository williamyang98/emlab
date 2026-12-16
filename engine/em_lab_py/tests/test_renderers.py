"""`em_lab.ui` offscreen renderers sharing a `GpuStream` with a simulation and a `FieldStreamer`."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from em_lab._native import HAS_UI

if not HAS_UI:
    pytest.skip("em_lab was built without its ui feature", allow_module_level=True)

from em_lab import ec_fdtd_3d, gpu, ui


def test_shared_stream_offscreen_renderer_and_field_streamer() -> None:
    async def run_async() -> None:
        ctx = gpu.GpuContext()
        stream = ctx.stream("shared")
        setup = ec_fdtd_3d.DiscreteScene(size=(20, 20, 16), pml=4)
        sim = setup.bake_simulation(stream=stream)
        src = sim.add_source((10, 10, 6), (1, 1, 4), direction="z", value=1.0)

        # Render via detached (FieldData, GpuStream) and stream via FieldStreamer on the same stream
        fd = sim.field_data()
        target = ui.RenderTarget(ctx, width=128, height=96)
        streamer = ec_fdtd_3d.FieldStreamer(fd, max_in_flight=8, overflow="block", stream=stream)
        streamer.add_slice("vz_mid", "Vz", axis="z", index=8)
        streamer.add_subvolume("vz_roi", "Vz", offset=(4, 4, 4), size=(8, 8, 6), stride=2)

        cam = ui.Camera3D.fit_to_grid(sim.size)
        vol_renderer = ui.VolumeRenderer(
            camera=cam, quantity="voltage", axis="z", scale_db=20.0
        )
        slice_cam = ui.Camera3D.fit_slice(
            sim.size, slice_axis="z", slice_index=8, aspect=128.0 / 96.0
        )
        slice_renderer = ui.SliceRenderer(
            camera=slice_cam,
            slice_axis="z",
            slice_index=8,
            quantity="voltage",
            field_axis="z",
            scale_db=20.0,
            opacity=1.0,
            xray_transparency=False,
        )
        assert vol_renderer.camera is cam

        img_tickets: list[ui.ImageReadback] = []
        for _ in range(6):
            sim.step()
            streamer.capture()
        target.clear(stream)
        ui.render(fd, vol_renderer, target, stream=stream)
        img_tickets.append(target.read_to_cpu(stream))
        target.clear(stream)
        ui.render(sim, slice_renderer, target)
        img_tickets.append(target.read_to_cpu(stream))
        streamer.finish()

        # Await images and stream frames concurrently without manual flush
        vol_img, slice_img = await asyncio.gather(*img_tickets)
        assert vol_img.shape == (96, 128, 4) and vol_img.dtype == np.uint8
        assert slice_img.shape == (96, 128, 4) and slice_img.dtype == np.uint8

        frames = [f async for f in ec_fdtd_3d.stream_frames_async(streamer)]
        assert len(frames) == 6
        assert frames[0]["vz_mid"].shape == (21, 21)
        assert frames[0]["vz_roi"].shape == (3, 4, 4)
        assert frames[-1].step == 6

    asyncio.run(run_async())
