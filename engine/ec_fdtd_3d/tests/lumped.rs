use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    field_component::FieldComponent,
    lumped::{LumpedElement, PecSheet},
    probes::ProbeSpec,
    runner::{CurrentSource, Engine, GpuCurrentSource, Setup},
    simulation::{DecayStopConfig, Simulation},
};
use gpu_common::{
    primitives::Axis3D,
    tests::{get_test_context, get_test_context_with_limits, get_test_harness, read_array},
};
use ndarray::Array2;

#[pollster::test]
async fn pec_sheet_zeroes_only_tangential_plane_edges_and_blocks_wave() {
    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let queue = ctx.queue.clone();
    let size = Vector3::new(20, 20, 20);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_unit_empty();
    setup.grid.pml = PmlConfig::uniform(4);

    // Full XY zero-thickness PEC sheet at z = 10.
    let sheet_z = 10usize;
    setup
        .add_pec_sheet(PecSheet::xy(sheet_z, 0..size.x, 0..size.y))
        .expect("valid XY PEC sheet");

    // Source above the sheet at z = 13.
    let mut src = GpuCurrentSource::new(device.clone(), Some("above_sheet"));
    src.cpu = CurrentSource {
        offset: Vector3::new(10, 10, 13),
        size: Vector3::new(1, 1, 2),
        direction: Axis3D::Z,
        value: 1.0,
    };
    setup.sources.push(src);

    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);

    let bake_rx = read_array(&device, &queue, &setup.grid.bake_resistance.x).await;
    let bake_ry = read_array(&device, &queue, &setup.grid.bake_resistance.y).await;
    let bake_ax = read_array(&device, &queue, &setup.grid.bake_alpha.x).await;
    let bake_ay = read_array(&device, &queue, &setup.grid.bake_alpha.y).await;
    let bake_bx = read_array(&device, &queue, &setup.grid.bake_beta.x).await;
    let bake_by = read_array(&device, &queue, &setup.grid.bake_beta.y).await;

    // On z = sheet_z, all Vx and Vy edges must have R = 0, alpha = 0, beta = 0.
    for j in 0..=size.y {
        for i in 0..size.x {
            assert_eq!(bake_rx[[sheet_z, j, i]], 0.0);
            assert_eq!(bake_ax[[sheet_z, j, i]], 0.0);
            assert_eq!(bake_bx[[sheet_z, j, i]], 0.0);
        }
    }
    for j in 0..size.y {
        for i in 0..=size.x {
            assert_eq!(bake_ry[[sheet_z, j, i]], 0.0);
            assert_eq!(bake_ay[[sheet_z, j, i]], 0.0);
            assert_eq!(bake_by[[sheet_z, j, i]], 0.0);
        }
    }

    // Adjacent planes (sheet_z - 1 and sheet_z + 1) must remain untouched free space (zero thickness).
    assert!(bake_ax[[sheet_z - 1, 10, 10]] > 0.0);
    assert!(bake_ax[[sheet_z + 1, 10, 10]] > 0.0);
    assert_eq!(bake_bx[[sheet_z - 1, 10, 10]], 1.0);
    assert_eq!(bake_bx[[sheet_z + 1, 10, 10]], 1.0);

    // Run 30 steps with a Gaussian pulse above the PEC sheet.
    let mut sim = Simulation::new_baked(ctx, setup);
    let mut wf = Array2::<f32>::zeros((1, 30));
    for t in 0..30 {
        let arg = (t as f32 - 8.0) / 3.0;
        wf[[0, t]] = (-0.5 * arg * arg).exp();
    }
    sim.run_with_waveforms(&wf, 15, None).unwrap();

    let vx = sim.read_field(FieldComponent::Voltage(Axis3D::X)).await.unwrap();
    let vy = sim.read_field(FieldComponent::Voltage(Axis3D::Y)).await.unwrap();
    let vz = sim.read_field(FieldComponent::Voltage(Axis3D::Z)).await.unwrap();

    // Tangential fields on the PEC plane must be identically 0.
    let max_on_sheet_vx = vx
        .slice(ndarray::s![sheet_z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    let max_on_sheet_vy = vy
        .slice(ndarray::s![sheet_z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    assert_eq!(max_on_sheet_vx, 0.0);
    assert_eq!(max_on_sheet_vy, 0.0);

    // Full-domain PEC sheet completely shields the lower half (z < sheet_z).
    let max_above = vz
        .slice(ndarray::s![(sheet_z + 1)..size.z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    let max_below = vz
        .slice(ndarray::s![0..sheet_z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    assert!(max_above > 0.0, "expected strong field above PEC sheet");
    assert!(
        max_below < 1e-7 * max_above,
        "PEC sheet should shield lower half: above={max_above}, below={max_below}"
    );
}

#[pollster::test]
async fn lumped_resistor_and_capacitor_bake_exact_series_parallel_values() {
    let (device, queue) = get_test_harness().await;
    let size = Vector3::new(12, 12, 12);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_uniform_empty(Vector3::new(1e-3, 1e-3, 1e-3));

    // Read baseline free-space capacitance before adding lumped elements.
    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);
    let c_bg = read_array(&device, &queue, &setup.grid.bake_capacitance.z).await[[4, 5, 6]];

    // 50-ohm resistor + 2 pF capacitor distributed across (1 x 5 x 4) Z edges:
    // N_series = 4, N_parallel = 5
    // => R_edge = 50 * 5 / 4 = 62.5 ohm
    // => C_edge_add = 2e-12 * 4 / 5 = 1.6e-12 F
    let offset = Vector3::new(6, 4, 3);
    let box_size = Vector3::new(1, 5, 4);
    setup
        .add_lumped_element(LumpedElement::resistor(Axis3D::Z, offset, box_size, 50.0))
        .unwrap();
    setup
        .add_lumped_element(LumpedElement::capacitor(
            Axis3D::Z,
            offset,
            box_size,
            2.0e-12,
        ))
        .unwrap();

    engine.bake_materials_to_gpu(&queue, &mut setup);
    let bake_rz = read_array(&device, &queue, &setup.grid.bake_resistance.z).await;
    let bake_cz = read_array(&device, &queue, &setup.grid.bake_capacitance.z).await;

    let expected_r_edge = 50.0 * (5.0 / 4.0);
    let expected_c_edge = c_bg + 2.0e-12 * (4.0 / 5.0);

    for k in 3..7 {
        for j in 4..9 {
            let r = bake_rz[[k, j, 6]];
            let c = bake_cz[[k, j, 6]];
            assert!(
                (r - expected_r_edge).abs() / expected_r_edge < 1e-5,
                "R mismatch at (6,{j},{k}): got {r}, expected {expected_r_edge}"
            );
            assert!(
                (c - expected_c_edge).abs() / expected_c_edge < 1e-5,
                "C mismatch at (6,{j},{k}): got {c}, expected {expected_c_edge}"
            );
        }
    }
    // Untouched neighboring edge retains free-space capacitance.
    assert!((bake_cz[[4, 2, 6]] - c_bg).abs() < 1e-18);
}

#[pollster::test]
async fn lumped_rc_matches_ohms_law_and_exponential_rise() {
    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let size = Vector3::new(6, 6, 6);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_uniform_empty(Vector3::new(1e-3, 1e-3, 1e-3));
    // Isolate the single edge from surrounding magnetic curl (L_face -> inf => phi -> 0).
    setup.grid.mu_r.cpu.fill(1e12);

    let r_ohms = 50.0f32;
    let c_lump = 1.0e-12f32; // tau = R * C = 50 ps (~26 steps at dt ~ 1.89 ps)
    let pos = Vector3::new(3, 3, 3);
    setup
        .add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            pos,
            Vector3::new(1, 1, 1),
            Some(r_ohms),
            Some(c_lump),
            None,
        ))
        .unwrap();

    let mut src = GpuCurrentSource::new(device.clone(), Some("rc_step_src"));
    src.cpu = CurrentSource {
        offset: pos,
        size: Vector3::new(1, 1, 1),
        direction: Axis3D::Z,
        value: 1.0, // 1 A step current -> V_ss = R * I = 50 V
    };
    setup.sources.push(src);

    let mut sim = Simulation::new_baked(ctx, setup);
    let dt = sim.setup().grid.dt;
    // Total edge capacitance includes small free-space cell capacitance (~8.85 fF).
    let c_bg = ec_fdtd_3d::cpml::EPSILON_0 * 1e-3;
    let tau = r_ohms * (c_lump + c_bg);

    sim.add_probe(ProbeSpec::point(
        "v_rc",
        FieldComponent::Voltage(Axis3D::Z),
        pos,
    ))
    .unwrap();

    let steps = 400usize;
    sim.run_steps(steps, 64, Some(1));
    let samples = sim.read_probes().await;

    // Steady-state DC Ohm's law: V_ss == R * I_src == 50.0 V.
    let v_ss = samples[[steps - 1, 0]];
    assert!(
        (v_ss - r_ohms).abs() / r_ohms < 1e-3,
        "Expected exact Ohm's law V_ss={r_ohms} V, got {v_ss} V"
    );

    // Check exponential rise at step nearest t = tau: V(tau) = 50 * (1 - 1/e).
    let k_tau = (tau / dt).round() as usize;
    let t_tau = (k_tau as f32) * dt;
    let v_expected = r_ohms * (1.0 - (-t_tau / tau).exp());
    let v_measured = samples[[k_tau - 1, 0]];
    let rel_err = (v_measured - v_expected).abs() / v_expected;
    assert!(
        rel_err < 0.03,
        "RC rise mismatch at t={t_tau:.3e}s: measured={v_measured:.4}, expected={v_expected:.4} (err={:.2}%)",
        rel_err * 100.0
    );
}

#[pollster::test]
async fn lumped_lc_oscillator_resonates_at_exact_frequency_and_resets_cleanly() {
    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let size = Vector3::new(6, 6, 6);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_uniform_empty(Vector3::new(1e-3, 1e-3, 1e-3));
    // Isolate the single LC edge from surrounding magnetic field coupling.
    setup.grid.mu_r.cpu.fill(1e12);

    let l_henries = 1.0e-9f32;
    let c_lump = 1.0e-12f32; // f0 = 1 / (2*pi*sqrt(L*C)) ~ 5.033 GHz
    let pos = Vector3::new(3, 3, 3);
    setup
        .add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            pos,
            Vector3::new(1, 1, 1),
            None,
            Some(c_lump),
            Some(l_henries),
        ))
        .unwrap();

    let mut src = GpuCurrentSource::new(device.clone(), Some("lc_impulse"));
    src.cpu = CurrentSource {
        offset: pos,
        size: Vector3::new(1, 1, 1),
        direction: Axis3D::Z,
        value: 0.0,
    };
    setup.sources.push(src);

    let mut sim = Simulation::new_baked(ctx, setup);
    let dt = sim.setup().grid.dt as f64;
    let c_total = (c_lump + ec_fdtd_3d::cpml::EPSILON_0 * 1e-3) as f64;
    let f0_expected = 1.0 / (2.0 * std::f64::consts::PI * ((l_henries as f64) * c_total).sqrt());

    sim.add_probe(ProbeSpec::point(
        "v_lc",
        FieldComponent::Voltage(Axis3D::Z),
        pos,
    ))
    .unwrap();

    // Excite with a 1-step impulse and record 1024 steps of free oscillation.
    let steps = 1024usize;
    let mut wf = Array2::<f32>::zeros((1, steps));
    wf[[0, 0]] = 1.0;
    sim.run_with_waveforms(&wf, 64, Some(1)).unwrap();
    let samples = sim.read_probes().await;

    // Count upward zero-crossings to measure oscillation period accurately.
    let mut crossings = Vec::new();
    for t in 1..steps {
        let prev = samples[[t - 1, 0]] as f64;
        let curr = samples[[t, 0]] as f64;
        if prev <= 0.0 && curr > 0.0 {
            let frac = -prev / (curr - prev);
            crossings.push((t - 1) as f64 + frac);
        }
    }
    assert!(
        crossings.len() >= 5,
        "Expected multiple LC oscillation cycles, found {} crossings",
        crossings.len()
    );
    let avg_period_steps =
        (crossings.last().unwrap() - crossings.first().unwrap()) / ((crossings.len() - 1) as f64);
    let f0_measured = 1.0 / (avg_period_steps * dt);
    let rel_err = (f0_measured - f0_expected).abs() / f0_expected;
    assert!(
        rel_err < 0.01,
        "LC resonant frequency mismatch: measured={:.4} GHz, expected={:.4} GHz (err={:.3}%)",
        f0_measured * 1e-9,
        f0_expected * 1e-9,
        rel_err * 100.0
    );

    // Verify reset_fields() clears inductor branch current (so running with zero source stays 0).
    sim.reset_fields();
    sim.set_source_value(0, 0.0).unwrap();
    sim.run_steps(20, 20, Some(1));
    let after_reset = sim.read_probes().await;
    let max_after_reset = after_reset.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    assert_eq!(
        max_after_reset, 0.0,
        "Inductor current must be zeroed by reset_fields()"
    );
}

#[pollster::test]
async fn decay_stop_and_lumped_elements_fit_webgpu_8_storage_buffer_limit() {
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    let device = ctx.device.clone();
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);

    let mut pml = PmlConfig::uniform(8);
    // Lower CFS alpha_factor so low-frequency modes of this compact 28^3 box are absorbed cleanly.
    pml.alpha_factor = 0.005;
    let mut setup = Setup::new(device.clone(), Vector3::new(28, 28, 28));
    setup.grid.init_unit_empty();
    setup.grid.pml = pml;
    let mut src = GpuCurrentSource::new(device.clone(), Some("dipole"));
    src.cpu = CurrentSource {
        offset: Vector3::new(14, 14, 14),
        size: Vector3::new(1, 1, 1),
        direction: Axis3D::Z,
        value: 1.0,
    };
    setup.sources.push(src);
    // Include a finite PEC scatterer sheet + damped parallel RLC element to exercise all new
    // kernels under the WebGPU 8-storage-buffer limit.
    setup
        .add_pec_sheet(PecSheet::xy(10, 12..16, 12..16))
        .unwrap();
    setup
        .add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            Vector3::new(16, 14, 14),
            Vector3::new(1, 1, 1),
            Some(500.0),
            Some(1e-12),
            Some(1e-5),
        ))
        .unwrap();

    let mut sim = Simulation::new_baked(ctx, setup);
    sim.add_probe(ProbeSpec::point(
        "obs",
        FieldComponent::Voltage(Axis3D::Z),
        Vector3::new(17, 14, 14),
    ))
    .unwrap();

    // Zero-mean bipolar Gaussian (matching tests/runner.rs CPML absorption test).
    let pulse_len = 40usize;
    let mut wf = Array2::<f32>::zeros((1, pulse_len));
    let mut sum = 0.0f32;
    for t in 0..pulse_len {
        let arg = (t as f32 - 19.5) / 3.0;
        let val = -arg * (-0.5 * arg * arg).exp();
        wf[[0, t]] = val;
        sum += val;
    }
    let mean = sum / (pulse_len as f32);
    for t in 0..pulse_len {
        wf[[0, t]] -= mean;
    }

    let result = sim
        .run_with_waveforms_until_decayed(
            &wf,
            DecayStopConfig {
                decay_db: -30.0,
                min_steps: pulse_len,
                max_steps: 600,
                check_every: 32,
                batch_size: 32,
                record_stride: Some(1),
            },
        )
        .await
        .expect("decay stop should succeed");

    assert!(
        result.converged,
        "Expected dipole+CPML to decay by -30 dB before 600 steps (got {:.2} dB at {} steps; peak={:.3e}, final={:.3e})",
        result.final_decay_db,
        result.steps_run,
        result.peak_energy,
        result.final_energy
    );
    assert!(result.steps_run >= pulse_len && result.steps_run < 600);
    assert!(result.final_decay_db <= -30.0);
    assert!(result.peak_energy > 0.0);

    // User probe buffer must have exact row count matching steps_run (unpolluted by energy monitor).
    let samples = sim.read_probes().await;
    assert_eq!(samples.shape(), &[result.steps_run, 1]);
    assert!(samples.iter().all(|v| v.is_finite()));
}
