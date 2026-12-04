"""Python/NumPy binding contract tests for `ec_fdtd`."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

import ec_fdtd


def _make_dipole(
    size: tuple[int, int, int] = (24, 24, 18),
    pml: int = 4,
    source_length: int = 4,
    context: ec_fdtd.GpuContext | None = None,
) -> ec_fdtd.Simulation:
    """Construct a compact free-space dipole directly via the Python API."""
    nx, ny, nz = size
    sim = ec_fdtd.Simulation(size=size, cell_spacing=(1.0, 1.0, 1.0), pml=pml, context=context)
    z0 = (nz - source_length) // 2
    sim.add_current_source(offset=(nx // 2, ny // 2, z0), size=(1, 1, source_length), direction="z")
    sim.bake_materials()
    return sim


def test_direct_constructor_materials_nonuniform_grid_and_batched_waveforms() -> None:
    sim = ec_fdtd.Simulation(
        size=(24, 20, 16),
        cell_spacing=(0.5e-3, 0.5e-3, 0.5e-3),
        pml=4,
        bake=False,
    )
    assert sim.size == (24, 20, 16)
    assert sim.pml_enabled

    # Simulation.empty remains available as a thin alias
    alias = ec_fdtd.Simulation.empty(size=(12, 12, 12), pml=2)
    assert alias.size == (12, 12, 12)
    assert alias.pml_enabled

    # Edit materials directly via NumPy arrays (shape = (nz, ny, nx))
    eps = sim.epsilon_r
    assert eps.shape == (16, 20, 24)
    assert eps.dtype == np.float32
    eps[5:8, :, :] = ec_fdtd.FR4_EPSILON_R
    sim.epsilon_r = eps

    # Paint a copper trace using fill_material_box
    sim.fill_material_box(
        offset=(4, 9, 8),
        size=(16, 2, 1),
        sigma_k=ec_fdtd.COPPER_SIGMA,
    )
    assert float(sim.sigma_k[8, 9, 10]) == pytest.approx(ec_fdtd.COPPER_SIGMA)
    assert float(sim.epsilon_r[6, 10, 10]) == pytest.approx(ec_fdtd.FR4_EPSILON_R)

    # Set mildly graded non-uniform spacing and verify grid_lines & dt update
    dx = np.full(24, 0.5e-3, dtype=np.float32)
    dy = np.full(20, 0.5e-3, dtype=np.float32)
    dz = np.linspace(0.4e-3, 0.6e-3, 16, dtype=np.float32)
    sim.set_grid_spacing(dx, dy, dz)
    x_lines, y_lines, z_lines = sim.get_grid_lines()
    assert x_lines.shape == (25,)
    assert y_lines.shape == (21,)
    assert z_lines.shape == (17,)
    assert float(z_lines[-1]) == pytest.approx(float(np.sum(dz)), rel=1e-5)
    assert sim.dt == pytest.approx(sim.calculate_minimum_timestep(), rel=1e-6)

    # Add source + probes, bake materials, and run a batched 1D Gaussian pulse
    src_idx = sim.add_current_source(offset=(6, 9, 5), size=(1, 2, 3), direction="z", value=1.0)
    assert src_idx == 0
    assert sim.num_sources == 1

    sim.add_line_voltage_probe("port_v", axis="z", offset=(14, 9, 5), length=3)
    sim.add_domain_max_abs_probe("vz_peak", field="vz")
    sim.add_domain_energy_probe("vz_energy", field="vz")
    assert sim.probe_labels() == ["port_v", "vz_peak", "vz_energy"]

    sim.bake_materials()

    pulse = ec_fdtd.gaussian_pulse(num_steps=30, t0=8.0, spread=3.0)
    sim.run_with_waveforms(pulse, batch_size=12, record_stride=1)
    assert sim.current_step == 30
    assert sim.recorded_samples == 30

    traces = sim.read_probes()
    assert traces.shape == (30, 3)
    assert traces.dtype == np.float32
    assert np.all(np.isfinite(traces))
    assert float(np.max(traces[:, 1])) > 0.0
    assert float(np.max(traces[:, 2])) > 0.0

    # Verify reset_fields zeroes GPU fields and probe sample counter
    sim.reset_fields()
    assert sim.current_step == 0
    assert sim.recorded_samples == 0
    vz = sim.read_field("vz")
    assert vz.shape == (16, 21, 25)
    assert float(np.max(np.abs(vz))) == 0.0


def test_batched_waveforms_match_custom_python_substep_loop() -> None:
    steps = 20
    waveform = ec_fdtd.modulated_gaussian(num_steps=steps, period_steps=10.0, t0=6.0, spread=3.0)

    sim_batched = _make_dipole()
    sim_batched.add_domain_max_abs_probe("vz_max", "vz")
    sim_batched.add_point_probe("vz_center", "vz", (12, 12, 9))
    sim_batched.run_with_waveforms(waveform, batch_size=8, record_stride=1)
    batched_probes = sim_batched.read_probes()
    batched_vz = sim_batched.read_field("vz")

    # Custom Python loop driving individual sub-steps in canonical EC-FDTD order
    sim_custom = _make_dipole()
    sim_custom.add_domain_max_abs_probe("vz_max", "vz")
    sim_custom.add_point_probe("vz_center", "vz", (12, 12, 9))
    for n in range(steps):
        sim_custom.set_source_value(0, float(waveform[n]))
        sim_custom.step_voltage()
        sim_custom.apply_sources()
        sim_custom.step_current()
        sim_custom.record_probes()
    custom_probes = sim_custom.read_probes()
    custom_vz = sim_custom.read_field("vz")

    np.testing.assert_allclose(custom_probes, batched_probes, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(custom_vz, batched_vz, rtol=1e-5, atol=1e-6)


def test_midstep_hook_and_direct_field_write() -> None:
    sim = _make_dipole(size=(20, 20, 16), pml=4, source_length=4)
    sim.add_domain_max_abs_probe("vz_max", "vz")
    sim.add_domain_max_abs_probe("iy_max", "iy")

    # Probe between voltage+source update and current update
    sim.set_source_value(0, 1.0)
    sim.step_voltage()
    sim.apply_sources()
    assert sim.current_step == 0
    assert sim.record_probes() == 0

    sim.step_current()
    assert sim.current_step == 1
    assert sim.record_probes() == 1

    samples = sim.read_probes()
    assert float(samples[0, 0]) > 0.0
    assert float(samples[0, 1]) == 0.0
    assert float(samples[1, 1]) > 0.0

    # Direct write_field / read_field round-trip (also accepts float64 NumPy arrays)
    vz = sim.read_field("vz")
    injected = np.zeros(vz.shape, dtype=np.float64)
    injected[8, 10, 10] = 3.25
    sim.write_field("vz", injected)
    read_back = sim.read_field("vz")
    assert float(read_back[8, 10, 10]) == pytest.approx(3.25)


def test_port_probe_multi_source_and_strict_webgpu_limits() -> None:
    strict_ctx = ec_fdtd.GpuContext(strict_webgpu_limits=True)
    assert strict_ctx.max_storage_buffers_per_shader_stage == 8

    sim = ec_fdtd.Simulation(
        size=(32, 24, 18),
        cell_spacing=(0.2e-3, 0.2e-3, 0.2e-3),
        pml=(4, 4, 4),
        context=strict_ctx,
    )
    with sim.edit_materials(bake=False) as m:
        m.epsilon_r[6:9, :, :] = ec_fdtd.FR4_EPSILON_R
    sim.add_pec_sheet("z", 6, (0, 32), (0, 24))
    sim.add_pec_sheet("z", 9, (0, 32), (10, 14))
    sim.add_current_source((6, 10, 6), (1, 5, 3), direction="z", value=1.0)
    sim.add_current_source((25, 10, 6), (1, 5, 3), direction="z", value=-1.0)
    assert sim.num_sources == 2

    port = sim.add_microstrip_port(
        label="p1",
        x_index=14,
        trace_y_range=(10, 14),
        sub_z_range=(6, 9),
        trace_z_end=9,
    )
    assert isinstance(port, ec_fdtd.PortProbe)
    assert port.label == "p1"
    assert port.x_index == 14
    assert sim.num_probes == 2

    sim.bake_materials()
    pulse = ec_fdtd.gaussian_pulse(20, t0=6.0, spread=2.0)
    waveforms = np.vstack([pulse, -pulse])
    sim.run_with_waveforms(waveforms, batch_size=10, record_stride=1)

    raw = sim.read_probes()
    assert raw.shape == (20, 2)
    v_t, i_t = port.extract_vi(raw)
    assert v_t.shape == (20,) and v_t.dtype == np.float64
    assert i_t.shape == (20,) and i_t.dtype == np.float64
    assert np.all(np.isfinite(v_t)) and np.all(np.isfinite(i_t))
    assert float(np.max(np.abs(v_t))) > 0.0


def test_validation_errors_raise_value_error() -> None:
    sim = _make_dipole(size=(20, 20, 16), pml=4, source_length=4)

    with pytest.raises(ValueError):
        sim.add_point_probe("bad_field", "ex", (5, 5, 5))  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        sim.add_point_probe("oob", "vz", (999, 0, 0))

    with pytest.raises(ValueError):
        sim.epsilon_r = np.ones((2, 2, 2), dtype=np.float32)

    with pytest.raises(ValueError):
        sim.run_with_waveforms(np.ones((3, 5), dtype=np.float32))

    with pytest.raises(ValueError):
        ec_fdtd.Simulation(size=(0, 10, 10))

    with pytest.raises(ValueError):
        sim.add_microstrip_port("bad", x_index=999, trace_y_range=(4, 8), sub_z_range=(4, 6), trace_z_end=6)


def test_edit_materials_context_manager() -> None:
    sim = ec_fdtd.Simulation(size=(16, 16, 12), cell_spacing=(1.0, 1.0, 1.0), pml=3)

    # In-place NumPy slice mutation and fill_box commit and bake cleanly on exit.
    with sim.edit_materials(bake=True) as m:
        m.epsilon_r[2:5, :, :] = 4.4
        m.fill_box((0, 6, 5), (16, 4, 1), sigma_k=ec_fdtd.COPPER_SIGMA)

    assert np.allclose(sim.epsilon_r[2:5, :, :], 4.4)
    assert np.allclose(sim.epsilon_r[0:2, :, :], 1.0)
    assert np.allclose(sim.sigma_k[5:6, 6:10, :], ec_fdtd.COPPER_SIGMA)
    assert float(sim.sigma_k[5, 0, 0]) == 0.0

    # Exception inside the context manager must not commit partial edits.
    with pytest.raises(RuntimeError, match="abort edit"):
        with sim.edit_materials(bake=False) as m:
            m.epsilon_r[:, :, :] = 9.9
            raise RuntimeError("abort edit")

    assert np.allclose(sim.epsilon_r[2:5, :, :], 4.4)
    assert np.allclose(sim.epsilon_r[0:2, :, :], 1.0)

    # Simulation runs cleanly with the baked materials.
    sim.add_current_source((8, 8, 3), (1, 1, 2), direction="z", value=1.0)
    sim.add_domain_max_abs_probe("vz_max", "vz")
    sim.run_steps(6, batch_size=6, record_stride=1)
    samples = sim.read_probes()
    assert samples.shape == (6, 1)
    assert float(samples[-1, 0]) > 0.0 and np.all(np.isfinite(samples))


def test_pec_sheets_lumped_elements_and_decay_stop() -> None:
    sim = ec_fdtd.Simulation(size=(28, 28, 28), cell_spacing=(1.0, 1.0, 1.0), pml=8)
    sim.add_pec_sheet("z", 10, (12, 16), (12, 16))
    sim.add_lumped_resistor((16, 14, 14), (1, 1, 1), direction="z", r_ohms=500.0)
    sim.add_lumped_capacitor((16, 14, 14), (1, 1, 1), direction="z", c_farads=1e-12)
    sim.add_lumped_inductor((16, 14, 14), (1, 1, 1), direction="z", l_henries=1e-5)
    sim.add_lumped_rlc((17, 14, 14), (1, 1, 1), direction="z", r_ohms=500.0, c_farads=0.5e-12)
    assert sim.num_pec_sheets == 1
    assert sim.num_lumped_elements == 4

    with pytest.raises(ValueError):
        sim.add_pec_sheet("z", 999, (0, 4), (0, 4))
    with pytest.raises(ValueError):
        sim.add_lumped_resistor((12, 12, 10), (1, 1, 1), direction="z", r_ohms=-10.0)
    with pytest.raises(ValueError):
        sim.add_lumped_rlc((12, 12, 10), (1, 1, 1), direction="z")

    sim.add_current_source((14, 14, 14), (1, 1, 1), direction="z", value=1.0)
    sim.bake_materials()
    sim.add_point_probe("obs", "vz", (17, 14, 14))

    # Zero-mean bipolar Gaussian so no static charge remains on the free-space dipole.
    t = np.arange(40, dtype=np.float32)
    arg = (t - 19.5) / 3.0
    pulse = (-arg * np.exp(-0.5 * arg**2)).astype(np.float32)
    pulse = (pulse - pulse.mean()).astype(np.float32)
    with pytest.raises(ValueError):
        sim.run_until_decayed(waveforms=pulse, decay_db=10.0)

    res = sim.run_until_decayed(
        waveforms=pulse,
        decay_db=-30.0,
        check_every=32,
        max_steps=600,
        batch_size=32,
        record_stride=1,
    )
    assert res.converged
    assert 40 <= res.steps_run < 600
    assert res.final_decay_db <= -30.0
    assert res.peak_energy > 0.0
    probes = sim.read_probes()
    assert probes.shape == (res.steps_run, 1)
    assert np.all(np.isfinite(probes))

    sim.clear_pec_sheets()
    sim.clear_lumped_elements()
    assert sim.num_pec_sheets == 0
    assert sim.num_lumped_elements == 0


def test_async_nonblocking_probe_readback() -> None:
    sim = _make_dipole(size=(20, 20, 16), pml=4, source_length=4)
    sim.add_domain_max_abs_probe("vz_max", "vz")
    sim.add_point_probe("vz_center", "vz", (10, 10, 8))

    # Before any samples are recorded, begin_read_probes returns None.
    assert sim.begin_read_probes() is None

    pulse = ec_fdtd.gaussian_pulse(num_steps=16, t0=5.0, spread=2.0)
    sim.run_with_waveforms(pulse, batch_size=8, record_stride=1)

    # 1. Explicit PendingProbeReadback.wait() matches synchronous read_probes().
    expected = sim.read_probes()
    pending = sim.begin_read_probes()
    assert pending is not None
    assert not pending.is_consumed
    waited = pending.wait()
    assert pending.is_consumed
    np.testing.assert_allclose(waited, expected, rtol=1e-6, atol=1e-7)

    # 2. Asyncio non-blocking helper resolves cleanly alongside concurrent Python coroutines.
    async def run_async_check() -> tuple[np.ndarray, int]:
        ticks = 0

        async def tick() -> None:
            nonlocal ticks
            for _ in range(3):
                ticks += 1
                await asyncio.sleep(0.0)

        data, _ = await asyncio.gather(ec_fdtd.read_probes_async(sim), tick())
        return data, ticks

    async_data, tick_count = asyncio.run(run_async_check())
    assert tick_count == 3
    np.testing.assert_allclose(async_data, expected, rtol=1e-6, atol=1e-7)


def test_offscreen_renderer_programmable_cameras_and_async() -> None:
    sim = _make_dipole(size=(24, 24, 24), pml=4, source_length=6)
    pulse = ec_fdtd.gaussian_pulse(num_steps=16, t0=5.0, spread=2.0, amplitude=2.0)
    sim.run_with_waveforms(pulse, batch_size=8)

    renderer = ec_fdtd.OffscreenRenderer(width=160, height=120)
    assert (renderer.width, renderer.height) == (160, 120)

    target, dist = ec_fdtd.VolumeCamera.fit_to_size(sim.size)
    assert dist > 0.0
    assert len(target) == 3

    cam = ec_fdtd.VolumeCamera(
        quantity="voltage",
        axis="z",
        scale_db=12.0,
        density=0.35,
        yaw=0.4,
        pitch=0.3,
    )
    frame_a = renderer.render_volume(sim, camera=cam)
    assert frame_a.shape == (120, 160, 4)
    assert frame_a.dtype == np.uint8

    # Programmatic camera orbit + look_at + clip changes output pixels.
    cam_b = cam.copy()
    cam_b.look_at((40.0, 22.0, 8.0), target)
    cam_b.clip_max = (0.6, 1.0, 1.0)
    frame_b = renderer.render_volume(sim, camera=cam_b)
    assert frame_b.shape == (120, 160, 4)
    assert int(np.count_nonzero(frame_a != frame_b)) > 200

    # 2D slice rendering across quantities + non-256-aligned resize.
    slice_cam = ec_fdtd.SliceCamera(quantity="voltage", axis="z", z_slice=12, scale_db=12.0)
    slice_img = renderer.render_slice(sim, camera=slice_cam)
    assert slice_img.shape == (120, 160, 4)
    assert slice_img.dtype == np.uint8

    renderer.resize(137, 83)
    assert (renderer.width, renderer.height) == (137, 83)

    # Async pipelined frame readbacks alongside concurrent asyncio tasks.
    async def run_async_renders() -> tuple[np.ndarray, np.ndarray]:
        p_vol = renderer.begin_render_volume(sim, camera=cam)
        sim.run_steps(2, batch_size=2)
        p_slice = renderer.begin_render_slice(sim, camera=slice_cam)
        vol_img = await p_vol
        sl_img = await p_slice
        return vol_img, sl_img

    vol_img, sl_img = asyncio.run(run_async_renders())
    assert vol_img.shape == (83, 137, 4)
    assert sl_img.shape == (83, 137, 4)

    # Convenience async helpers also work end-to-end.
    vol_img2 = asyncio.run(ec_fdtd.render_volume_async(renderer, sim, camera=cam))
    sl_img2 = asyncio.run(ec_fdtd.render_slice_async(renderer, sim, camera=slice_cam))
    assert vol_img2.shape == (83, 137, 4)
    assert sl_img2.shape == (83, 137, 4)


def test_field_streamer_and_async_slice_streaming() -> None:
    sim = _make_dipole(size=(20, 16, 12), pml=0, source_length=4)
    pulse = ec_fdtd.gaussian_pulse(num_steps=12, t0=4.0, spread=2.0, amplitude=2.0)
    sim.run_with_waveforms(pulse, batch_size=6)

    full = sim.read_field("vz")
    assert full.shape == (12, 17, 21) or full.ndim == 3

    # 1. Standalone non-blocking slice / subvolume / full-field readbacks match read_field() exactly.
    z_slice = sim.begin_read_slice("vz", axis="z", index=5, stride=(2, 3)).wait()
    np.testing.assert_array_equal(z_slice, full[5, ::2, ::3])

    y_slice = sim.begin_read_slice("vz", axis="y", index=6, stride=2).wait()
    np.testing.assert_array_equal(y_slice, full[::2, 6, ::2])

    x_slice = sim.begin_read_slice("vz", axis="x", index=7).wait()
    np.testing.assert_array_equal(x_slice, full[:, :, 7])

    sub = sim.begin_read_subvolume("vz", offset=(2, 1, 1), size=(10, 8, 6), stride=(2, 2, 2)).wait()
    np.testing.assert_array_equal(sub, full[1:7:2, 1:9:2, 2:12:2])

    full_async = asyncio.run(ec_fdtd.read_field_async(sim, "vz"))
    np.testing.assert_array_equal(full_async, full)

    # 2. Multi-channel FieldStreamer with asyncio producer/consumer decoupling.
    streamer = ec_fdtd.FieldStreamer(max_in_flight=4, overflow="drop_oldest")
    streamer.add_slice(sim, "vz_xy", "vz", axis="z", index=5)
    streamer.add_slice(sim, "vz_xz", "vz", axis="y", index=8)
    streamer.add_subvolume(sim, "vz_coarse", "vz", stride=2)
    assert streamer.channel_names == ["vz_xy", "vz_xz", "vz_coarse"]

    async def run_stream() -> list[ec_fdtd.StreamFrame]:
        received: list[ec_fdtd.StreamFrame] = []

        async def producer() -> None:
            for _ in range(6):
                sim.run_steps(2, batch_size=2)
                streamer.capture(sim)
                await asyncio.sleep(0.0)
            streamer.finish()

        async def consumer() -> None:
            async for frame in ec_fdtd.stream_frames_async(streamer):
                received.append(frame)

        await asyncio.gather(producer(), consumer())
        return received

    frames = asyncio.run(run_stream())
    assert len(frames) >= 1
    assert frames[-1].step == sim.current_step
    assert "vz_xy" in frames[-1] and "vz_xz" in frames[-1] and "vz_coarse" in frames[-1]
    assert frames[-1]["vz_xy"].shape == full[5, :, :].shape
    assert frames[-1]["vz_xz"].shape == full[:, 8, :].shape
    assert frames[-1]["vz_coarse"].shape == full[::2, ::2, ::2].shape

    # 3. Verify drop_oldest never stalls when producer outruns consumer.
    streamer.reset_stream()
    for _ in range(10):
        sim.run_steps(1, batch_size=1)
        streamer.capture(sim)
    assert streamer.captured_frames == 10
    assert streamer.dropped_frames == 6
    drained = streamer.drain()
    assert len(drained) == 4
    assert drained[-1].step == sim.current_step


def test_courant_number_and_stop_conditions() -> None:
    assert abs(ec_fdtd.DEFAULT_COURANT_NUMBER - 0.98) < 1e-6

    sim_default = ec_fdtd.Simulation((16, 16, 12), cell_spacing=(1e-3, 1e-3, 1e-3), pml=4)
    assert abs(sim_default.courant_number - 0.98) < 1e-6
    dt_default = sim_default.dt
    assert abs(sim_default.calculate_minimum_timestep() - dt_default) < 1e-18

    # Explicit Courant number in constructor and calculate_minimum_timestep().
    sim_half = ec_fdtd.Simulation(
        (16, 16, 12),
        cell_spacing=(1e-3, 1e-3, 1e-3),
        pml=4,
        courant_number=0.49,
    )
    assert abs(sim_half.courant_number - 0.49) < 1e-6
    assert abs(sim_half.dt - 0.5 * dt_default) / dt_default < 1e-5
    assert abs(sim_default.calculate_minimum_timestep(0.49) - sim_half.dt) / dt_default < 1e-5

    # Updating sim.courant_number recalculates dt.
    sim_default.courant_number = 0.49
    assert abs(sim_default.dt - sim_half.dt) / dt_default < 1e-5

    with pytest.raises(ValueError):
        sim_default.courant_number = 0.0
    with pytest.raises(ValueError):
        sim_default.courant_number = 1.05
    with pytest.raises(ValueError):
        sim_default.calculate_minimum_timestep(0.0)

    # Composable StopCondition constructors & run_until_stop().
    sim = _make_dipole(size=(20, 20, 16), pml=4, source_length=4)
    sim.add_domain_energy_probe("vz_e", "vz")
    pulse = ec_fdtd.gaussian_pulse(num_steps=16, t0=5.0, spread=2.0, amplitude=2.0)

    cond_refl = ec_fdtd.StopCondition.reflections(
        line_length_m=0.01,
        eps_eff=4.0,
        max_reflections=2.0,
        pulse_duration_s=1e-10,
    )
    cond_trans = ec_fdtd.StopCondition.transits(
        path_length_m=0.01,
        eps_eff=4.0,
        transits=4.0,
        pulse_duration_s=1e-10,
    )
    assert cond_refl.max_steps(sim.dt) == cond_trans.max_steps(sim.dt)
    assert "refl" in cond_refl.describe(sim.dt)

    cond_fixed = ec_fdtd.StopCondition.fixed_steps(24)
    res_fixed = sim.run_until_stop(cond_fixed, waveforms=pulse, batch_size=8, record_stride=1)
    assert res_fixed.steps_run == 24
    assert sim.current_step == 24
    assert sim.read_probes().shape == (24, 1)

    sim.reset_fields()
    cond_combo = ec_fdtd.StopCondition.any_of(
        [
            ec_fdtd.StopCondition.fixed_steps(128),
            ec_fdtd.StopCondition.energy_decay(decay_db=-10.0, min_steps=16, max_steps=128, check_every=16),
        ]
    )
    res_combo = sim.run_until_stop(cond_combo, waveforms=pulse, batch_size=16, record_stride=1)
    assert 16 <= res_combo.steps_run <= 128
    assert res_combo.peak_energy > 0.0


def test_probe_spatial_and_temporal_stride_and_interior_energy() -> None:
    sim = _make_dipole(size=(20, 20, 16), pml=4, source_length=4)

    with pytest.raises(ValueError):
        sim.add_interior_energy_probe("bad_spatial", "vz", stride=0)
    with pytest.raises(ValueError):
        sim.add_interior_energy_probe("bad_temporal", "vz", sample_stride=0)

    id_full = sim.add_interior_energy_probe("int_full", "vz")
    id_strided = sim.add_interior_energy_probe("int_strided", "vz", stride=(2, 2, 2))
    id_sparse = sim.add_interior_energy_probe("int_sparse", "vz", stride=2, sample_stride=4)

    pulse = ec_fdtd.gaussian_pulse(num_steps=13, t0=4.0, spread=2.0, amplitude=2.0)
    sim.run_with_waveforms(pulse, batch_size=8, record_stride=1)
    probes = sim.read_probes()
    assert probes.shape == (13, 3)

    # Temporal stride=4 updates on multiples of 4 and holds previous value otherwise.
    for s in range(13):
        if s % 4 == 0:
            np.testing.assert_allclose(probes[s, id_sparse], probes[s, id_strided], rtol=1e-6, atol=1e-7)
        else:
            assert probes[s, id_sparse] == probes[(s // 4) * 4, id_strided]

    # Spatial stride=(2,2,2) matches NumPy sum-of-squares over the interior subvolume.
    vz = sim.read_field("vz")
    interior = vz[4:12, 4:16, 4:16]
    np.testing.assert_allclose(probes[-1, id_full], float(np.sum(interior**2)), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        probes[-1, id_strided],
        float(np.sum(interior[::2, ::2, ::2] ** 2)),
        rtol=1e-5,
        atol=1e-6,
    )


def test_event_driven_asyncio_awaitables_gpu_event_and_detached_field_view() -> None:
    sim = _make_dipole(size=(20, 20, 16), pml=4, source_length=4)
    sim.add_point_probe("vz_center", "vz", (10, 10, 8))
    view = sim.field_view()
    assert view.size == (20, 20, 16)
    assert view.dt == pytest.approx(sim.dt)
    assert view.field_shape("vz") == (16, 21, 21)

    renderer = ec_fdtd.OffscreenRenderer(width=96, height=72)
    streamer = ec_fdtd.FieldStreamer(max_in_flight=4, overflow="drop_oldest")
    streamer.add_slice(view, "vz_mid", "vz", axis="z", index=8)

    async def run_async() -> None:
        sim.run_steps(6, batch_size=6, record_stride=1)

        # Direct `await` on GpuEvent (no polling sleep loop).
        ev = sim.record_event()
        await ev
        assert ev.is_ready

        # Direct `await` on ProbeReadback, ArrayReadback, ImageReadback.
        pending_probes = sim.begin_read_probes()
        assert pending_probes is not None
        probes = await pending_probes
        assert probes.shape == (6, 1)
        assert float(np.max(np.abs(probes))) > 0.0

        sl = await sim.begin_read_slice("vz", axis="z", index=8)
        assert sl.shape == (21, 21)

        # Render and stream via detached `FieldView` without borrowing `Simulation`.
        img_before = await renderer.begin_render_volume(
            view,
            camera=ec_fdtd.VolumeCamera(quantity="voltage", axis="z", scale_db=12.0, density=0.35),
        )
        assert img_before.shape == (72, 96, 4)

        streamer.capture(view, sim.current_step)
        sim.run_steps(6, batch_size=6, record_stride=1)
        sim.flush()
        streamer.capture(view, sim.current_step)
        streamer.finish()

        frames: list[ec_fdtd.StreamFrame] = []
        async for frame in ec_fdtd.stream_frames_async(streamer):
            frames.append(frame)
        assert [f.step for f in frames] == [6, 12]
        assert not np.array_equal(frames[0]["vz_mid"], frames[1]["vz_mid"])

        img_after = await renderer.begin_render_volume(
            view,
            camera=ec_fdtd.VolumeCamera(quantity="voltage", axis="z", scale_db=12.0, density=0.35),
        )
        assert not np.array_equal(img_before, img_after)

    asyncio.run(run_async())


def test_explicit_gpu_stream_and_non_blocking_decay_stop_tracker() -> None:
    ctx = ec_fdtd.GpuContext()
    sim = _make_dipole(size=(20, 20, 16), pml=4, context=ctx)
    sim.add_probe("vz_max", "vz", (0, 0, 0), (20, 20, 16), reduction="max_abs")
    view = sim.field_view()

    renderer = ec_fdtd.OffscreenRenderer(width=64, height=48, context=ctx)
    streamer = ec_fdtd.FieldStreamer(max_in_flight=4, overflow="drop_oldest", context=ctx)
    streamer.add_slice(view, "vz_mid", "vz", axis="z", index=8)

    async def run_async() -> None:
        # Compose varying source updates, stepping, probes, slice, energy, render, and streamer
        # capture into ONE explicit `GpuStream` committed automatically on context exit.
        with sim.stream("composed_py_stream") as stream:
            for t in range(8):
                sim.encode_set_source_value(stream, 0, float(np.sin(0.3 * (t + 1))))
                sim.encode_step_once(stream)
                sim.encode_record_probes(stream)
            probes_rb = sim.encode_read_probes(stream)
            slice_rb = sim.encode_read_slice(stream, "vz", axis="z", index=8)
            energy_rb = sim.encode_sample_energies(stream)
            img_rb = renderer.encode_render_volume(
                stream,
                view,
                camera=ec_fdtd.VolumeCamera(quantity="voltage", axis="z", scale_db=12.0, density=0.35),
            )
            frame_rb = streamer.encode_capture(stream, view, step=sim.current_step)
            done = stream.record_event()

        assert stream.is_submitted
        assert probes_rb is not None
        assert frame_rb is not None

        _, probes, sl, (e_v, e_i), img, frame = await asyncio.gather(
            done, probes_rb, slice_rb, energy_rb, img_rb, frame_rb
        )
        assert probes.shape == (8, 1)
        assert float(np.max(np.abs(probes))) > 0.0
        assert sl.shape == (21, 21)
        assert e_v > 0.0 and e_i > 0.0
        assert img.shape == (48, 64, 4)
        assert frame.step == 8
        assert np.array_equal(frame["vz_mid"], sl)

        # Non-blocking DecayStopTracker loop driven cleanly from Python asyncio.
        sim.reset_fields()
        wf = ec_fdtd.gaussian_pulse(12, t0=4.0, spread=1.5, amplitude=1.0)
        tracker = ec_fdtd.DecayStopTracker(
            decay_db=-10.0,
            min_steps=16,
            max_steps=128,
            check_every=16,
            batch_size=16,
            waveform_steps=len(wf),
        )
        result: ec_fdtd.DecayStopResult | None = None
        while result is None:
            outcome = sim.enqueue_decay_step(tracker, waveforms=wf)
            if isinstance(outcome, ec_fdtd.DecayStopResult):
                result = outcome
            else:
                steps_encoded, pending_e = outcome
                ev_cur, ei_cur = await pending_e
                result = tracker.record_energy(steps_encoded, ev_cur, ei_cur)

        assert 16 <= result.steps_run <= 128
        assert result.peak_energy > 0.0

    asyncio.run(run_async())





