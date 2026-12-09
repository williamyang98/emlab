"""Python/NumPy binding contract tests for the async-stream `ec_fdtd` API."""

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
) -> tuple[ec_fdtd.Simulation, ec_fdtd.SourceHandle]:
    """Construct a compact free-space dipole via pure-CPU DiscreteScene -> bake_simulation."""
    nx, ny, nz = size
    setup = ec_fdtd.DiscreteScene(size=size, cell_spacing=(1.0, 1.0, 1.0), pml=pml)
    sim = setup.bake_simulation(context=context)
    z0 = (nz - source_length) // 2
    src = sim.add_source(
        offset=(nx // 2, ny // 2, z0),
        size=(1, 1, source_length),
        direction="z",
        value=0.0,
        label="dipole",
    )
    return sim, src


def test_pure_cpu_setup_materials_nonuniform_grid_and_bake() -> None:
    setup = ec_fdtd.DiscreteScene(
        size=(24, 20, 16),
        cell_spacing=(0.5e-3, 0.5e-3, 0.5e-3),
        pml=4,
    )
    assert setup.size == (24, 20, 16)
    assert setup.pml_enabled

    # Edit materials directly in-place on live NumPy arrays (pure CPU, no GPU yet)
    assert setup.epsilon_r.shape == (16, 20, 24)
    assert setup.epsilon_r.dtype == np.float32
    setup.epsilon_r[5:8, :, :] = ec_fdtd.FR4_EPSILON_R
    setup.fill_material_box(offset=(4, 9, 8), size=(16, 2, 1), sigma_k=ec_fdtd.COPPER_SIGMA)

    # Verify copy() deep-copies the live NumPy arrays independently
    cloned = setup.copy()
    cloned.epsilon_r[0, 0, 0] = 9.9
    assert float(setup.epsilon_r[0, 0, 0]) == pytest.approx(ec_fdtd.AIR_EPSILON_R)

    assert float(setup.sigma_k[8, 9, 10]) == pytest.approx(ec_fdtd.COPPER_SIGMA)
    assert float(setup.epsilon_r[6, 10, 10]) == pytest.approx(ec_fdtd.FR4_EPSILON_R)

    # Non-uniform spacing updates grid_lines & CFL dt
    dx = np.full(24, 0.5e-3, dtype=np.float32)
    dy = np.full(20, 0.5e-3, dtype=np.float32)
    dz = np.linspace(0.4e-3, 0.6e-3, 16, dtype=np.float32)
    setup.set_grid_spacing(dx, dy, dz)
    x_lines, y_lines, z_lines = setup.get_grid_lines()
    assert x_lines.shape == (25,)
    assert y_lines.shape == (21,)
    assert z_lines.shape == (17,)
    assert float(z_lines[-1]) == pytest.approx(float(np.sum(dz)), rel=1e-5)
    assert setup.dt == pytest.approx(setup.calculate_minimum_timestep(), rel=1e-6)

    # Bake onto GPU stream, attach dynamic source & probes, step & sample
    sim = setup.bake_simulation()
    src = sim.add_source(offset=(6, 9, 5), size=(1, 2, 3), direction="z", value=1.0)
    assert src.index == 0
    assert sim.num_sources == 1

    p_v = sim.add_probe(ec_fdtd.ProbeSpec.line_voltage("port_v", "z", (14, 9, 5), 3).with_batch_size(10))
    p_max = sim.add_probe(ec_fdtd.ProbeSpec.domain_max_abs("vz_peak", "vz").with_batch_size(10))
    p_e = sim.add_probe(ec_fdtd.ProbeSpec.domain_energy("vz_energy", "vz").with_batch_size(10))
    assert sim.num_probes == 3
    assert [p.label for p in sim.probes()] == ["port_v", "vz_peak", "vz_energy"]

    pulse = ec_fdtd.gaussian_pulse(num_steps=30, t0=8.0, spread=3.0)
    with sim.stream():
        for n in range(30):
            sim.update_source(src, float(pulse[n]))
            sim.step()
            tickets = sim.sample_probes([p_v, p_max, p_e])
            if (n + 1) % 10 == 0:
                assert all(not t.is_empty for t in tickets)
            else:
                assert all(t.is_empty for t in tickets)
                assert tickets[0].wait() is None

    assert sim.current_step == 30
    times_v, vals_v = p_v.wait_history()
    _, vals_max = p_max.wait_history()
    _, vals_e = p_e.wait_history()
    assert times_v.shape == (30,) and times_v.dtype == np.float64
    assert vals_v.shape == (30,) and vals_v.dtype == np.float32
    assert np.all(np.isfinite(vals_v))
    assert float(np.max(vals_max)) > 0.0
    assert float(np.max(vals_e)) > 0.0
    assert times_v[0] == pytest.approx(sim.dt, rel=1e-9)
    assert times_v[-1] == pytest.approx(30 * sim.dt, rel=1e-9)

    # reset_fields zeroes GPU fields, step counter, and probe histories
    sim.reset_fields()
    assert sim.current_step == 0
    assert p_v.history()[0].shape == (0,)
    vz = sim.read_data(field="Vz").wait()
    assert vz.shape == (16, 21, 25)
    assert float(np.max(np.abs(vz))) == 0.0


def test_step_matches_manual_substeps_and_midstep_probe() -> None:
    steps = 20
    waveform = ec_fdtd.modulated_gaussian(num_steps=steps, period_steps=10.0, t0=6.0, spread=3.0)

    sim_a, src_a = _make_dipole()
    p_max_a = sim_a.add_probe(ec_fdtd.ProbeSpec.domain_max_abs("vz_max", "vz").with_batch_size(8))
    p_pt_a = sim_a.add_probe(ec_fdtd.ProbeSpec.point("vz_center", "vz", (12, 12, 9)).with_batch_size(8))
    with sim_a.stream():
        for n in range(steps):
            sim_a.update_source(src_a, float(waveform[n]))
            sim_a.step()
            sim_a.sample_probes([p_max_a, p_pt_a])
        sim_a.flush_all_probes()
    vz_a = sim_a.read_data(field="Vz").wait()

    sim_b, src_b = _make_dipole()
    p_max_b = sim_b.add_probe(ec_fdtd.ProbeSpec.domain_max_abs("vz_max", "vz").with_batch_size(8))
    p_pt_b = sim_b.add_probe(ec_fdtd.ProbeSpec.point("vz_center", "vz", (12, 12, 9)).with_batch_size(8))
    with sim_b.stream():
        for n in range(steps):
            sim_b.update_source(src_b, float(waveform[n]))
            sim_b.step_voltage()
            sim_b.apply_sources()
            sim_b.step_current()
            sim_b.sample_probes([p_max_b, p_pt_b])
        sim_b.flush_all_probes()
    vz_b = sim_b.read_data(field="Vz").wait()

    np.testing.assert_allclose(p_max_a.wait_history()[1], p_max_b.wait_history()[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(p_pt_a.wait_history()[1], p_pt_b.wait_history()[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(vz_a, vz_b, rtol=1e-5, atol=1e-6)


def test_runtime_write_data_fields_and_circuit_parameters() -> None:
    sim, src = _make_dipole(size=(16, 16, 14), pml=2, source_length=2)

    # 1. Subvolume write into Vz and readback verification (auto-flushed on .wait())
    patch = np.full((2, 3, 4), 3.25, dtype=np.float32)
    spec = ec_fdtd.WriteSpec("Vz", offset=(5, 6, 4), size=(4, 3, 2))
    sim.write_data(patch, spec)
    vz = sim.read_data(ec_fdtd.ReadSpec.subvolume("Vz", offset=(5, 6, 4), size=(4, 3, 2))).wait()
    np.testing.assert_allclose(vz, patch, rtol=0, atol=1e-6)

    # 2. Runtime circuit mutation: writing Rz automatically re-bakes alpha_z / beta_z in stream order
    beta_before = sim.read_data(field="beta_z", offset=(8, 8, 6), size=(1, 1, 1)).wait()
    r_patch = np.full((1, 1, 1), 10.0, dtype=np.float32)
    sim.write_data(r_patch, field="Rz", offset=(8, 8, 6), size=(1, 1, 1))
    beta_after = sim.read_data(field="beta_z", offset=(8, 8, 6), size=(1, 1, 1)).wait()
    assert float(beta_after[0, 0, 0]) < float(beta_before[0, 0, 0])

    # 3. Runtime Lz mutation re-bakes phi_z
    phi_before = sim.read_data(field="phi_z", offset=(8, 8, 6), size=(1, 1, 1)).wait()
    l_patch = np.full((1, 1, 1), 1e-6, dtype=np.float32)
    sim.write_data(l_patch, field="Lz", offset=(8, 8, 6), size=(1, 1, 1))
    phi_after = sim.read_data(field="phi_z", offset=(8, 8, 6), size=(1, 1, 1)).wait()
    assert float(phi_after[0, 0, 0]) != pytest.approx(float(phi_before[0, 0, 0]))

    # Step once to ensure mutated coefficients run cleanly on GPU
    sim.update_source(src, 1.0)
    sim.step()
    sim.sync()


def test_async_energy_decay_stop_loop_and_no_deadlock_auto_flush() -> None:
    async def run_async() -> None:
        sim, src = _make_dipole(size=(20, 20, 16), pml=4, source_length=2)
        p_obs = sim.add_probe(ec_fdtd.ProbeSpec.point("obs", "vz", (10, 10, 8)).with_batch_size(16))
        energy_probe = sim.add_probe(
            ec_fdtd.VectorProbeSpec.domain_energy("e_v", "v")
            .with_batch_size(1)
            .with_retain_history(False)
        )

        stop_triggered = False
        peak_energy = 0.0
        checks = 0

        async def listen_stop_event(ticket: ec_fdtd.VectorProbeTicket) -> None:
            nonlocal stop_triggered, peak_energy, checks
            res = await ticket
            assert res is not None
            _, vals = res
            total_energy = float(np.sum(vals[0]))
            checks += 1
            if total_energy > peak_energy:
                peak_energy = total_energy
            if checks >= 3 and peak_energy > 0.0 and total_energy < peak_energy * 0.5:
                stop_triggered = True

        tasks: list[asyncio.Task[None]] = []
        pulse = ec_fdtd.modulated_gaussian(num_steps=20, period_steps=8.0, t0=8.0, spread=2.5)

        for step in range(250):
            if stop_triggered:
                break
            val = float(pulse[step]) if step < len(pulse) else 0.0
            sim.update_source(src, val)
            sim.step()
            t_obs = sim.sample_probe(p_obs)
            if t_obs.is_empty:
                assert await t_obs is None
            if step % 20 == 19:
                e_ticket = sim.sample_probe(energy_probe)
                tasks.append(asyncio.create_task(listen_stop_event(e_ticket)))
                # Yield to event loop so auto-flush + GPU callback can fire
                await asyncio.sleep(0)

        # Notice we NEVER called sim.flush() manually — auto-flush prevents deadlocks!
        await asyncio.gather(*tasks)
        assert stop_triggered
        assert checks >= 3

        # Flush remaining partial batch on p_obs and await without manual sim.flush()
        rem_tickets = sim.flush_probes([p_obs])
        await rem_tickets[0]
        times, vals = p_obs.wait_history()
        assert len(times) == sim.current_step
        assert len(vals) == sim.current_step

    asyncio.run(run_async())


def test_probe_allow_overwrite_counts_dropped_samples() -> None:
    sim, src = _make_dipole(size=(16, 16, 14), pml=2, source_length=2)
    # Small batch_size=2 and ring_slots=2 with allow_overwrite=True
    p = sim.add_probe(
        ec_fdtd.ProbeSpec.point("drop_test", "vz", (8, 8, 7))
        .with_batch_size(2)
        .with_ring_slots(2)
        .with_allow_overwrite(True)
    )
    assert p.allow_overwrite is True
    # Enqueue many batches without flushing so the ring overflows
    sim.update_source(src, 1.0)
    for _ in range(20):
        sim.step()
        sim.sample_probe(p)
    assert p.dropped_samples > 0
    sim.flush()
    sim.sync()


def test_shared_stream_offscreen_renderer_and_field_streamer() -> None:
    async def run_async() -> None:
        ctx = ec_fdtd.GpuContext()
        stream = ctx.stream("shared")
        setup = ec_fdtd.DiscreteScene(size=(20, 20, 16), pml=4)
        sim = setup.bake_simulation(stream=stream)
        src = sim.add_source((10, 10, 6), (1, 1, 4), direction="z", value=1.0)

        # Render via detached (FieldData, GpuStream) and stream via FieldStreamer on the same stream
        fd = sim.field_data()
        target = ec_fdtd.RenderTarget(ctx, width=128, height=96)
        streamer = ec_fdtd.FieldStreamer(fd, max_in_flight=8, overflow="block", stream=stream)
        streamer.add_slice("vz_mid", "Vz", axis="z", index=8)
        streamer.add_subvolume("vz_roi", "Vz", offset=(4, 4, 4), size=(8, 8, 6), stride=2)

        cam = ec_fdtd.Camera3D.fit_to_grid(sim.size)
        vol_renderer = ec_fdtd.VolumeRenderer(
            camera=cam, quantity="voltage", axis="z", scale_db=20.0
        )
        slice_cam = ec_fdtd.Camera3D.fit_slice(
            sim.size, slice_axis="z", slice_index=8, aspect=128.0 / 96.0
        )
        slice_renderer = ec_fdtd.SliceRenderer(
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

        img_tickets: list[ec_fdtd.ImageReadback] = []
        for _ in range(6):
            sim.step()
            streamer.capture()
        target.clear(stream)
        fd.render(stream, vol_renderer, target)
        img_tickets.append(target.read_to_cpu(stream))
        target.clear(stream)
        sim.render(slice_renderer, target)
        img_tickets.append(target.read_to_cpu(stream))
        streamer.finish()

        # Await images and stream frames concurrently without manual flush
        vol_img, slice_img = await asyncio.gather(*img_tickets)
        assert vol_img.shape == (96, 128, 4) and vol_img.dtype == np.uint8
        assert slice_img.shape == (96, 128, 4) and slice_img.dtype == np.uint8

        frames = [f async for f in ec_fdtd.stream_frames_async(streamer)]
        assert len(frames) == 6
        assert frames[0]["vz_mid"].shape == (21, 21)
        assert frames[0]["vz_roi"].shape == (3, 4, 4)
        assert frames[-1].step == 6

    asyncio.run(run_async())


def test_port_probe_multi_source_and_strict_webgpu_limits() -> None:
    strict_ctx = ec_fdtd.GpuContext(strict_webgpu_limits=True)
    assert strict_ctx.max_storage_buffers_per_shader_stage == 8

    setup = ec_fdtd.DiscreteScene(
        size=(32, 24, 18),
        cell_spacing=(0.2e-3, 0.2e-3, 0.2e-3),
        pml=(4, 4, 4),
    )
    setup.epsilon_r[6:9, :, :] = ec_fdtd.FR4_EPSILON_R
    setup.add_pec_sheet("z", 6, (0, 32), (0, 24))
    setup.add_pec_sheet("z", 9, (0, 32), (10, 14))

    sim = setup.bake_simulation(context=strict_ctx)
    s0 = sim.add_source((6, 10, 6), (1, 5, 3), direction="z", value=1.0, label="s0")
    s1 = sim.add_source((25, 10, 6), (1, 5, 3), direction="z", value=-1.0, label="s1")
    assert sim.num_sources == 2

    port = sim.add_microstrip_port(
        label="p1",
        x_index=14,
        trace_y_range=(10, 14),
        sub_z_range=(6, 9),
        trace_z_end=9,
        batch_size=10,
    )
    assert isinstance(port, ec_fdtd.PortProbe)
    assert port.label == "p1"
    assert port.x_index == 14
    assert sim.num_probes == 2

    pulse = ec_fdtd.gaussian_pulse(20, t0=6.0, spread=2.0)
    handles = port.handles()
    with sim.stream():
        for n in range(20):
            v = float(pulse[n])
            sim.update_sources([(s0, v), (s1, -v)])
            sim.step()
            sim.sample_probes(handles)

    v_t, i_t = port.wait_vi()
    assert v_t.shape == (20,) and v_t.dtype == np.float64
    assert i_t.shape == (20,) and i_t.dtype == np.float64
    assert np.all(np.isfinite(v_t)) and np.all(np.isfinite(i_t))


def test_invalid_inputs_return_python_exceptions_without_panicking() -> None:
    ctx = ec_fdtd.GpuContext()

    # 1. PML thickness exceeding grid size used to panic inside bake_cpml_axis
    bad_pml = ec_fdtd.DiscreteScene(size=(10, 10, 10), pml=6)
    with pytest.raises(ValueError, match="CPML"):
        bad_pml.bake_simulation(context=ctx)

    # 2. Non-positive or NaN material properties rejected cleanly at bake time
    bad_eps = ec_fdtd.DiscreteScene(size=(8, 8, 8))
    bad_eps.epsilon_r[2, 2, 2] = -1.0
    with pytest.raises(ValueError, match="epsilon_r"):
        bad_eps.bake_simulation(context=ctx)

    bad_nan = ec_fdtd.DiscreteScene(size=(8, 8, 8))
    bad_nan.sigma_k[2, 2, 2] = float("nan")
    with pytest.raises(ValueError, match="sigma_k"):
        bad_nan.bake_simulation(context=ctx)

    # 3. Read-only FieldTarget rejected cleanly on write_data
    sim = ec_fdtd.DiscreteScene(size=(8, 8, 8)).bake_simulation(context=ctx)
    with pytest.raises(ValueError, match="read-only"):
        sim.write_data(np.ones((1, 1, 1), dtype=np.float32), field="alpha_z", offset=(1, 1, 1), size=(1, 1, 1))

    # 4. Out-of-bounds source / probe rejected cleanly
    with pytest.raises(ValueError):
        sim.add_source((100, 0, 0), (1, 1, 1), direction="z")
    with pytest.raises(ValueError):
        sim.add_probe(ec_fdtd.ProbeSpec.point("oob", "vz", (100, 0, 0)))


def test_unified_ntff_probe_async_ticket_raw_phasors_and_far_field() -> None:
    async def run_async() -> None:
        freq_hz = 10.0e9
        dx = ec_fdtd.rf.C0_SI / freq_hz / 18.0
        pml = 6
        n = 16 + 2 * pml
        mid = n // 2

        setup = ec_fdtd.DiscreteScene(size=(n, n, n), cell_spacing=(dx, dx, dx), pml=pml)
        sim = setup.bake_simulation()
        src = sim.add_source((mid, mid, mid - 1), (1, 1, 2), direction="z", value=0.0)

        # Register both a scalar probe and an NTFF Huygens box through the unified add_probe()
        p_obs = sim.add_probe(ec_fdtd.ProbeSpec.point("obs", "vz", (mid + 3, mid, mid)).with_batch_size(32))
        ntff = sim.add_probe(ec_fdtd.NtffProbeSpec.inset_from_pml("huygens", 2, [freq_hz]))

        sigma_t = 0.25 / freq_hz
        t0 = 5.0 * sigma_t
        for step in range(280):
            arg = (step * sim.dt - t0) / sigma_t
            sim.update_source(src, float(-arg * np.exp(-0.5 * arg * arg)))
            sim.step()
            tickets = sim.sample_probes([p_obs, ntff])
            assert tickets[1].is_empty

        # Await NTFF ticket directly (no manual sim.flush() needed thanks to auto-flush)
        ntff_ticket = sim.flush_probe(ntff)
        data = await ntff_ticket
        assert data is not None
        assert data.num_samples == 280
        assert len(data.faces) == 6

        # 1. Roll-your-own path: inspect raw SI FacePhasors NumPy arrays directly
        pos_x = data.face("pos_x")
        assert pos_x is not None
        assert pos_x.e1.dtype == np.complex128
        assert pos_x.e1.shape == (1, pos_x.v_len, pos_x.u_len)
        assert pos_x.centers_m.shape == (pos_x.v_len, pos_x.u_len, 3)

        # 2. Built-in Rust far-field path: z-dipole peak directivity ~ 1.76 dBi at theta = 90 deg
        p_rad = data.radiated_power()
        assert p_rad.shape == (1,) and float(p_rad[0]) > 0.0
        e_plane = data.phi_cut(0.0, n_theta=181)
        d_max_dbi = float(e_plane.directivity_dbi[0, 90])
        assert d_max_dbi == pytest.approx(10.0 * np.log10(1.5), abs=0.25)

        # 3. Full-GPU far-field path: must match CPU f64 reference to < 0.01 dB
        gpu_e_plane = await sim.eval_ntff_phi_cut(ntff, 0.0, n_theta=181, freq_indices=[0])
        np.testing.assert_allclose(gpu_e_plane.directivity_dbi, e_plane.directivity_dbi, atol=1e-2)

    asyncio.run(run_async())
