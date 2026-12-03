"""Python/NumPy binding contract tests for `ec_fdtd`."""

from __future__ import annotations

import numpy as np
import pytest

import ec_fdtd


def _make_dipole(
    size: tuple[int, int, int] = (24, 24, 18),
    pml: int = 4,
    source_length: int = 4,
    context: ec_fdtd.WgpuContext | None = None,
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
    strict_ctx = ec_fdtd.WgpuContext(strict_webgpu_limits=True)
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
    assert sim.num_probes == 5

    sim.bake_materials()
    pulse = ec_fdtd.gaussian_pulse(20, t0=6.0, spread=2.0)
    waveforms = np.vstack([pulse, -pulse])
    sim.run_with_waveforms(waveforms, batch_size=10, record_stride=1)

    raw = sim.read_probes()
    assert raw.shape == (20, 5)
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
