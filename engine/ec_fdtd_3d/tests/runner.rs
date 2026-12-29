use cgmath::{AbsDiffEq, Vector3};
use ec_fdtd_3d::{
    FieldComponent, FieldTarget, MAX_RESISTANCE, ProbeSpec, ReadSpec, DiscreteScene, SourceSpec,
    WriteSpec,
    cpml::{CpmlCoefficients, PmlConfig},
    grid::{CellMaterials, DEFAULT_COURANT_NUMBER, Grid},
};
use gpu_common::{
    GpuContext,
    primitives::{Axis3D, HasAxis3D},
    tests::{fill_array3, get_test_context, get_test_context_with_limits},
};
use ndarray::{Array3, Ix3, s};

fn into_3d(arr: ndarray::ArrayD<f32>) -> Array3<f32> {
    arr.into_dimensionality::<Ix3>().unwrap()
}

#[test]
fn setup_is_pure_cpu_and_validates_spacing_and_courant_number() {
    let size = Vector3::new(4, 3, 2);
    let mut setup = DiscreteScene::new(size);

    assert_eq!(setup.size, size);
    assert_eq!(setup.courant_number, DEFAULT_COURANT_NUMBER);
    assert!((DEFAULT_COURANT_NUMBER - 0.98).abs() < 1e-12);
    assert_eq!(setup.grid_spacing.x.shape(), &[4]);
    assert_eq!(setup.grid_spacing.y.shape(), &[3]);
    assert_eq!(setup.grid_spacing.z.shape(), &[2]);
    assert_eq!(setup.grid_lines.x.shape(), &[5]);
    assert_eq!(setup.grid_lines.y.shape(), &[4]);
    assert_eq!(setup.grid_lines.z.shape(), &[3]);
    assert_eq!(setup.epsilon_r.shape(), &[2, 3, 4]);
    assert_eq!(setup.sigma_k.shape(), &[2, 3, 4]);
    assert_eq!(setup.mu_r.shape(), &[2, 3, 4]);

    let dx = ndarray::array![0.1f32, 0.2, 0.2, 0.5];
    let dy = ndarray::array![0.25f32, 0.25, 0.5];
    let dz = ndarray::array![0.5f32, 0.5];
    setup
        .set_spacing(dx.clone(), dy.clone(), dz.clone())
        .expect("valid non-uniform spacing");

    assert_eq!(setup.grid_spacing.x, dx);
    assert_eq!(setup.grid_lines.x, ndarray::array![0.0, 0.1, 0.3, 0.5, 1.0]);
    assert_eq!(setup.grid_lines.y, ndarray::array![0.0, 0.25, 0.5, 1.0]);
    assert_eq!(setup.grid_lines.z, ndarray::array![0.0, 0.5, 1.0]);
    assert!((setup.dt - setup.calculate_minimum_timestep()).abs() < 1e-15);

    // Invalid spacing rejected
    assert!(setup.set_spacing(ndarray::array![1.0, 1.0], dy.clone(), dz.clone()).is_err());
    assert!(
        setup
            .set_spacing(ndarray::array![0.1, 0.0, 0.2, 0.5], dy.clone(), dz.clone())
            .is_err()
    );
    assert!(
        setup
            .set_spacing(ndarray::array![0.1, f32::NAN, 0.2, 0.5], dy, dz)
            .is_err()
    );

    // Courant scaling & validation
    let dt_default = setup.dt;
    let dt_half = setup.calculate_minimum_timestep_with_courant(0.49);
    assert!((dt_half - 0.5 * dt_default).abs() / dt_default < 1e-12);
    let updated_dt = setup.set_courant_number(0.49).expect("valid courant number");
    assert!((setup.courant_number - 0.49).abs() < 1e-12);
    assert!((setup.dt - updated_dt).abs() < 1e-18);

    for bad in [0.0f64, -0.5, 1.01, f64::NAN, f64::INFINITY] {
        assert!(setup.set_courant_number(bad).is_err(), "expected error for {bad}");
    }
    assert!((setup.courant_number - 0.49).abs() < 1e-12);
}

#[pollster::test]
async fn gpu_vram_fields_write_and_gpu_reset_zeroes_every_component() {
    let ctx = get_test_context().await;
    let stream = ctx.stream(Some("reset_test"));
    let setup = DiscreteScene::new(Vector3::new(2, 2, 2));
    let mut sim = setup.bake_simulation(stream).unwrap();

    let targets = [
        (FieldTarget::Voltage(Axis3D::X), 1.0f32),
        (FieldTarget::Voltage(Axis3D::Y), 101.0),
        (FieldTarget::Voltage(Axis3D::Z), 201.0),
        (FieldTarget::Current(Axis3D::X), 301.0),
        (FieldTarget::Current(Axis3D::Y), 401.0),
        (FieldTarget::Current(Axis3D::Z), 501.0),
    ];

    let fd = sim.field_data();
    for &(target, base) in &targets {
        let s = fd.target_shape(target);
        let shape = [s.z, s.y, s.x];
        let mut arr = Array3::<f32>::zeros(shape);
        fill_array3(&mut arr, base);
        sim.write_data(&arr, WriteSpec::full(target)).unwrap();
        let got = into_3d(sim.read_data(ReadSpec::full(target)).unwrap().await.unwrap());
        assert_eq!(got, arr);
    }

    sim.reset_fields();
    for &(target, _) in &targets {
        let got = into_3d(sim.read_data(ReadSpec::full(target)).unwrap().await.unwrap());
        assert!(got.iter().all(|&v| v == 0.0), "{target:?} was not zeroed");
    }
}

#[pollster::test]
#[allow(clippy::reversed_empty_ranges)]
async fn gpu_bake_materials_unit_empty_grid() {
    let ctx = get_test_context().await;
    let stream = ctx.stream(Some("bake_unit"));
    let setup = DiscreteScene::new(Vector3::new(5, 5, 5));
    let sim = setup.bake_simulation(stream).unwrap();

    let epsilon_r = into_3d(sim.read_data(ReadSpec::full(FieldTarget::EpsilonR)).unwrap().await.unwrap());
    let mu_r = into_3d(sim.read_data(ReadSpec::full(FieldTarget::MuR)).unwrap().await.unwrap());
    let sigma_k = into_3d(sim.read_data(ReadSpec::full(FieldTarget::SigmaK)).unwrap().await.unwrap());
    assert_eq!(setup.epsilon_r, epsilon_r);
    assert_eq!(setup.mu_r, mu_r);
    assert_eq!(setup.sigma_k, sigma_k);

    let bake_rx = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Resistance(Axis3D::X))).unwrap().await.unwrap());
    let bake_ry = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Resistance(Axis3D::Y))).unwrap().await.unwrap());
    let bake_rz = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Resistance(Axis3D::Z))).unwrap().await.unwrap());
    let bake_lx = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Inductance(Axis3D::X))).unwrap().await.unwrap());
    let bake_ly = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Inductance(Axis3D::Y))).unwrap().await.unwrap());
    let bake_lz = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Inductance(Axis3D::Z))).unwrap().await.unwrap());
    let bake_cx = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Capacitance(Axis3D::X))).unwrap().await.unwrap());
    let bake_cy = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Capacitance(Axis3D::Y))).unwrap().await.unwrap());
    let bake_cz = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Capacitance(Axis3D::Z))).unwrap().await.unwrap());
    let bake_ax = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Alpha(Axis3D::X))).unwrap().await.unwrap());
    let bake_ay = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Alpha(Axis3D::Y))).unwrap().await.unwrap());
    let bake_az = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Alpha(Axis3D::Z))).unwrap().await.unwrap());
    let bake_bx = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Beta(Axis3D::X))).unwrap().await.unwrap());
    let bake_by = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Beta(Axis3D::Y))).unwrap().await.unwrap());
    let bake_bz = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Beta(Axis3D::Z))).unwrap().await.unwrap());
    let bake_px = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Phi(Axis3D::X))).unwrap().await.unwrap());
    let bake_py = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Phi(Axis3D::Y))).unwrap().await.unwrap());
    let bake_pz = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Phi(Axis3D::Z))).unwrap().await.unwrap());

    const MAX_REL_ERROR: f32 = 0.01;
    const EPSILON_0: f32 = ec_fdtd_3d::cpml::EPSILON_0;
    const MU_0: f32 = ec_fdtd_3d::cpml::MU_0;
    const ESTIMATED_RESISTANCE: f32 = MAX_RESISTANCE;
    const ESTIMATED_CAPACITANCE: f32 = EPSILON_0;
    const ESTIMATED_INDUCTANCE: f32 = MU_0;

    assert!(bake_rx.iter().all(|v| v.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR * ESTIMATED_RESISTANCE)));
    assert!(bake_ry.iter().all(|v| v.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR * ESTIMATED_RESISTANCE)));
    assert!(bake_rz.iter().all(|v| v.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR * ESTIMATED_RESISTANCE)));
    assert!(bake_lx.slice(s![.., .., 1..-1]).iter().all(|v| v.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR * ESTIMATED_INDUCTANCE)));
    assert!(bake_ly.slice(s![.., 1..-1, ..]).iter().all(|v| v.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR * ESTIMATED_INDUCTANCE)));
    assert!(bake_lz.slice(s![1..-1, .., ..]).iter().all(|v| v.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR * ESTIMATED_INDUCTANCE)));
    assert!(bake_cx.slice(s![1..-1, 1..-1, ..]).iter().all(|v| v.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR * ESTIMATED_CAPACITANCE)));
    assert!(bake_cy.slice(s![1..-1, .., 1..-1]).iter().all(|v| v.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR * ESTIMATED_CAPACITANCE)));
    assert!(bake_cz.slice(s![.., 1..-1, 1..-1]).iter().all(|v| v.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR * ESTIMATED_CAPACITANCE)));

    let dt = setup.dt as f32;
    let estimated_alpha = (2.0 * dt * ESTIMATED_RESISTANCE)
        / (dt + 2.0 * ESTIMATED_CAPACITANCE * ESTIMATED_RESISTANCE);
    let estimated_beta = (-dt + 2.0 * ESTIMATED_CAPACITANCE * ESTIMATED_RESISTANCE)
        / (dt + 2.0 * ESTIMATED_CAPACITANCE * ESTIMATED_RESISTANCE);
    let estimated_phi = dt / ESTIMATED_INDUCTANCE;

    assert!(bake_ax.slice(s![1..-1, 1..-1, ..]).iter().all(|v| v.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR * estimated_alpha)));
    assert!(bake_ay.slice(s![1..-1, .., 1..-1]).iter().all(|v| v.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR * estimated_alpha)));
    assert!(bake_az.slice(s![.., 1..-1, 1..-1]).iter().all(|v| v.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR * estimated_alpha)));
    assert!(bake_bx.slice(s![1..-1, 1..-1, ..]).iter().all(|v| v.abs_diff_eq(&estimated_beta, MAX_REL_ERROR * estimated_beta)));
    assert!(bake_by.slice(s![1..-1, .., 1..-1]).iter().all(|v| v.abs_diff_eq(&estimated_beta, MAX_REL_ERROR * estimated_beta)));
    assert!(bake_bz.slice(s![.., 1..-1, 1..-1]).iter().all(|v| v.abs_diff_eq(&estimated_beta, MAX_REL_ERROR * estimated_beta)));
    assert!(bake_px.slice(s![.., .., 1..-1]).iter().all(|v| v.abs_diff_eq(&estimated_phi, MAX_REL_ERROR * estimated_phi)));
    assert!(bake_py.slice(s![.., 1..-1, ..]).iter().all(|v| v.abs_diff_eq(&estimated_phi, MAX_REL_ERROR * estimated_phi)));
    assert!(bake_pz.slice(s![1..-1, .., ..]).iter().all(|v| v.abs_diff_eq(&estimated_phi, MAX_REL_ERROR * estimated_phi)));
}

/// They leave the GPU after the bake, and come back when something reads or shows them.
#[pollster::test]
async fn gpu_materials_come_back_on_demand() {
    let ctx = get_test_context().await;
    let mut setup = DiscreteScene::new(Vector3::new(7, 6, 5));
    fill_array3(&mut setup.epsilon_r, 1.0);
    fill_array3(&mut setup.sigma_k, 0.1);
    fill_array3(&mut setup.mu_r, 2.0);
    let sim = setup.bake_simulation(ctx.stream(Some("materials"))).unwrap();
    let read = async |target| into_3d(sim.read_data(ReadSpec::full(target)).unwrap().await.unwrap());

    let circuit = [FieldTarget::Resistance(Axis3D::X), FieldTarget::Capacitance(Axis3D::Y), FieldTarget::Inductance(Axis3D::Z)];
    let mut before = Vec::new();
    for target in circuit {
        before.push(read(target).await);
    }

    assert_eq!(read(FieldTarget::EpsilonR).await, setup.epsilon_r);
    assert_eq!(read(FieldTarget::SigmaK).await, setup.sigma_k);
    assert_eq!(read(FieldTarget::MuR).await, setup.mu_r);
    // Everyone with the fields shares one copy.
    let (a, b) = (sim.field_data(), sim.field_data());
    assert_eq!(a.materials.epsilon_r.on_gpu().data, b.materials.epsilon_r.on_gpu().data);

    // Baking again now uses the copies that are there.
    for (target, before) in circuit.into_iter().zip(before) {
        assert_eq!(read(target).await, before, "{target:?}");
    }
}

#[pollster::test]
async fn gpu_cpml_disabled_and_enabled_profiles_bake_symmetrically() {
    let ctx = get_test_context().await;
    let setup = DiscreteScene::new(Vector3::new(20, 20, 20));
    let baked = |pml: PmlConfig| {
        let materials = CellMaterials::new(&ctx.device, &setup.epsilon_r, &setup.sigma_k, &setup.mu_r);
        let mut grid = Grid::new(ctx.device.clone(), setup.size, pml, materials);
        for axis in Axis3D::ALL {
            grid.grid_spacing.get_axis_mut(axis).cpu.assign(setup.grid_spacing.get_axis(axis));
            grid.grid_lines.get_axis_mut(axis).cpu.assign(setup.grid_lines.get_axis(axis));
        }
        grid.dt = setup.dt;
        grid.bake_cpml().unwrap();
        grid
    };
    let grid = baked(PmlConfig::disabled());
    assert!(grid.cpml_e.x.cpu.iter().all(|&v| v == CpmlCoefficients::IDENTITY));
    assert!(grid.cpml_m.x.cpu.iter().all(|&v| v == CpmlCoefficients::IDENTITY));

    let mut pml = PmlConfig::uniform(6);
    pml.kappa_max = 3.0;
    let grid = baked(pml);

    let cpml_ex = &grid.cpml_e.x.cpu;
    let cpml_mx = &grid.cpml_m.x.cpu;
    for i in 6..=14 {
        assert_eq!(cpml_ex[i], CpmlCoefficients::IDENTITY, "e index {i}");
    }
    for i in 6..14 {
        assert_eq!(cpml_mx[i], CpmlCoefficients::IDENTITY, "m index {i}");
    }
    for i in 0..6 {
        let neg = cpml_ex[i];
        let pos = cpml_ex[20 - i];
        assert_eq!([neg.layer, pos.layer], [i as u32, 11 - i as u32]);
        assert!(neg.inv_kappa > 0.0 && neg.inv_kappa < 1.0);
        assert!(neg.b > 0.0 && neg.b < 1.0);
        assert!(neg.a < 0.0);
        assert!((neg.inv_kappa - pos.inv_kappa).abs() < 1e-6);
        assert!((neg.b - pos.b).abs() < 1e-6);
        assert!((neg.a - pos.a).abs() < 1e-6);

        let m_neg = cpml_mx[i];
        let m_pos = cpml_mx[19 - i];
        assert_eq!([m_neg.layer, m_pos.layer], [i as u32, 11 - i as u32]);
        assert!(m_neg.inv_kappa > 0.0 && m_neg.inv_kappa < 1.0);
        assert!(m_neg.b > 0.0 && m_neg.b < 1.0);
        assert!(m_neg.a < 0.0);
        assert!((m_neg.inv_kappa - m_pos.inv_kappa).abs() < 1e-6);
        assert!((m_neg.b - m_pos.b).abs() < 1e-6);
        assert!((m_neg.a - m_pos.a).abs() < 1e-6);
    }
}

async fn run_pulse_probe(
    ctx: &GpuContext,
    size: Vector3<usize>,
    pml: PmlConfig,
    probe_offset_from_center: Vector3<usize>,
    total_steps: usize,
) -> Vec<f32> {
    let mut setup = DiscreteScene::new(size);
    setup.pml = pml;

    let stream = ctx.stream(Some("pulse_probe"));
    stream.set_auto_flush_threshold(Some(32));
    let mut sim = setup.bake_simulation(stream).unwrap();

    let center = Vector3::new(size.x / 2, size.y / 2, size.z / 2);
    let src = sim
        .add_source(SourceSpec::new(
            "pulse_source",
            center.map(|v| v as u32),
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();

    let probe_pos = center + probe_offset_from_center;
    let probe = sim
        .add_probe(
            ProbeSpec::point(
                "obs",
                FieldComponent::Voltage(Axis3D::Z),
                probe_pos.map(|v| v as u32),
            )
            .with_batch_size(32),
        )
        .unwrap();

    let t0 = 12.0f32;
    let spread = 3.0f32;
    for step in 0..total_steps {
        let arg = (step as f32 - t0) / spread;
        sim.update_source(src, -arg * (-0.5 * arg * arg).exp())
            .unwrap();
        sim.step();
        drop(sim.sample_probe(&probe).unwrap());
    }
    let _ = sim.flush_probes(&[&probe]).unwrap();
    probe
        .read_history()
        .await
        .unwrap()
        .into_iter()
        .map(|s| s.value)
        .collect()
}

#[pollster::test]
async fn gpu_cpml_absorbs_outgoing_pulse_and_remains_stable() {
    let ctx = get_test_context().await;
    let probe_offset = Vector3::new(4, 0, 0);
    let steps = 115;

    let ref_trace = run_pulse_probe(
        &ctx,
        Vector3::new(80, 80, 80),
        PmlConfig::disabled(),
        probe_offset,
        steps,
    )
    .await;

    let no_pml_trace = run_pulse_probe(
        &ctx,
        Vector3::new(28, 28, 28),
        PmlConfig::disabled(),
        probe_offset,
        steps,
    )
    .await;

    let cpml_trace = run_pulse_probe(
        &ctx,
        Vector3::new(28, 28, 28),
        PmlConfig::uniform(6),
        probe_offset,
        steps,
    )
    .await;

    let peak_ref = ref_trace.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
    assert!(peak_ref > 0.0, "reference pulse must propagate to probe");

    let max_err_no_pml = ref_trace
        .iter()
        .zip(no_pml_trace.iter())
        .map(|(r, p)| (r - p).abs())
        .fold(0.0f32, f32::max);
    let max_err_cpml = ref_trace
        .iter()
        .zip(cpml_trace.iter())
        .map(|(r, p)| (r - p).abs())
        .fold(0.0f32, f32::max);

    let rel_err_no_pml = max_err_no_pml / peak_ref;
    let rel_err_cpml = max_err_cpml / peak_ref;

    assert!(rel_err_no_pml > 0.05);
    assert!(rel_err_cpml < 0.02);
    assert!(rel_err_cpml < rel_err_no_pml * 0.2);
}

#[pollster::test]
async fn gpu_cpml_remains_stable_with_dielectric_intersecting_pml() {
    let ctx = get_test_context().await;
    let mut setup = DiscreteScene::new(Vector3::new(24, 24, 24));
    setup.epsilon_r.slice_mut(s![8..16, 8..16, 12..24]).fill(4.0);
    setup.pml = PmlConfig::uniform(6);

    let stream = ctx.stream(Some("dielectric_pml"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = setup.bake_simulation(stream).unwrap();
    let src = sim
        .add_source(SourceSpec::new(
            "dielectric_source",
            Vector3::new(10, 12, 12),
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();
    let max_vz = sim
        .add_probe(
            ProbeSpec::domain_max_abs("max_vz", FieldComponent::Voltage(Axis3D::Z))
                .with_batch_size(1),
        )
        .unwrap();

    let mut peak_early_vz = 0.0f32;
    for step in 0..300 {
        let arg = (step as f32 - 12.0) / 3.0;
        let val = if step < 40 {
            -arg * (-0.5 * arg * arg).exp()
        } else {
            0.0
        };
        sim.update_source(src, val).unwrap();
        sim.step();
        if step == 20 {
            let batch = sim.sample_probe(&max_vz).unwrap().await.unwrap().unwrap();
            peak_early_vz = batch[0].value;
        }
    }

    for target in [
        FieldTarget::Voltage(Axis3D::X),
        FieldTarget::Voltage(Axis3D::Y),
        FieldTarget::Voltage(Axis3D::Z),
        FieldTarget::Current(Axis3D::X),
        FieldTarget::Current(Axis3D::Y),
        FieldTarget::Current(Axis3D::Z),
    ] {
        let arr = sim.read_data(ReadSpec::full(target)).unwrap().await.unwrap();
        assert!(arr.iter().all(|v| v.is_finite()), "{target:?} non-finite");
    }

    let late_batch = sim.sample_probe(&max_vz).unwrap().await.unwrap().unwrap();
    let peak_late_vz = late_batch[0].value;
    assert!(peak_early_vz > 0.0);
    assert!(
        peak_late_vz < peak_early_vz * 0.05,
        "expected dielectric-intersecting CPML to absorb pulse: early={peak_early_vz}, late={peak_late_vz}"
    );
}

// @pitfall(PIT-001)
#[pollster::test]
async fn gpu_engine_runs_within_webgpu_8_storage_buffer_limit() {
    let limits = wgpu::Limits::default();
    assert_eq!(limits.max_storage_buffers_per_shader_stage, 8);
    let ctx = get_test_context_with_limits(limits).await;

    let mut setup = DiscreteScene::new(Vector3::new(16, 16, 16));
    setup.pml = PmlConfig::uniform(4);
    let mut sim = setup.bake_simulation(ctx.stream(Some("baseline"))).unwrap();
    let _src = sim
        .add_source(SourceSpec::new(
            "baseline_source",
            Vector3::new(8, 8, 8),
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            1.0,
        ))
        .unwrap();

    for _ in 0..8 {
        sim.step();
    }
    let vz = sim
        .read_data(ReadSpec::full(FieldTarget::Voltage(Axis3D::Z)))
        .unwrap()
        .await
        .unwrap();
    let ix = sim
        .read_data(ReadSpec::full(FieldTarget::Current(Axis3D::X)))
        .unwrap()
        .await
        .unwrap();

    assert!(vz.iter().all(|v| v.is_finite()));
    assert!(ix.iter().all(|v| v.is_finite()));
    let peak = vz.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
    assert!(peak > 0.0);
}

#[pollster::test]
async fn gpu_bake_returns_buffer_too_large_instead_of_panicking_when_binding_limit_exceeded() {
    // Cap storage binding size to 256 KiB (well below max_buffer_size = 256 MiB) so a 32^3 grid's
    // packed ~800 KiB buffer exceeds max_storage_buffer_binding_size, while a 4^3 grid fits.
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: 256 * 1024,
        ..Default::default()
    };
    let ctx = get_test_context_with_limits(limits).await;

    let too_big = DiscreteScene::new(Vector3::new(32, 32, 32));
    let expected_bytes = too_big.max_gpu_binding_bytes().unwrap();
    assert!(expected_bytes > 256 * 1024);

    let err = too_big
        .bake_simulation(ctx.stream(Some("oversized")))
        .err()
        .expect("oversized grid must return BufferTooLarge instead of panicking");
    match err {
        ec_fdtd_3d::FdtdError::BufferTooLarge {
            requested_bytes,
            max_bytes,
        } => {
            assert_eq!(requested_bytes, expected_bytes);
            assert_eq!(max_bytes, 256 * 1024);
        }
        other => panic!("expected FdtdError::BufferTooLarge, got {other:?}"),
    }

    // The device context must remain completely usable after the rejected bake.
    let small = DiscreteScene::new(Vector3::new(4, 4, 4));
    let mut sim = small
        .bake_simulation(ctx.stream(Some("small_after_err")))
        .unwrap();
    sim.step();
    sim.sync().unwrap();
}
