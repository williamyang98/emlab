use cgmath::{AbsDiffEq, Vector3};
use ndarray::{Array3, s};
use ec_fdtd_3d::{
    cpml::{CpmlCoefficients, PmlConfig},
    runner::{
        CurrentSource, Engine, GpuCurrentSource, Setup,
        MAX_RESISTANCE,
    },
};
use gpu_common::{
    ndgpuarray::{GpuVector3Ref, NdGpuArray},
    primitives::{Axis3D, HasAxis3D},
    tests::{fill_array3, get_test_harness, get_test_harness_with_limits, read_array},
};

#[pollster::test]
async fn gpu_current_source_write_populates_uniform_params_for_each_axis() {
    let (device, queue) = get_test_harness().await;
    let voltage = Vector3 {
        x: NdGpuArray::<f32, 3>::new(device.clone(), [2, 3, 4], Some("voltage.x"), None, None),
        y: NdGpuArray::<f32, 3>::new(device.clone(), [5, 2, 3], Some("voltage.y"), None, None),
        z: NdGpuArray::<f32, 3>::new(device.clone(), [6, 4, 2], Some("voltage.z"), None, None),
    };
    let voltage_ref = voltage.as_vec_ref();
    let cases = [
        (Axis3D::X, [2, 3, 4]),
        (Axis3D::Y, [5, 2, 3]),
        (Axis3D::Z, [6, 4, 2]),
    ];

    let current_value: f32 = 6.7;
    let offset = Vector3::<u32>::new(1, 2, 3);
    let size = Vector3::<u32>::new(4, 5, 6);

    for (direction, [nz, ny, nx]) in cases {
        let mut source = GpuCurrentSource::new(device.clone(), Some("test_source"));
        source.cpu = CurrentSource {
            offset,
            size,
            direction,
            value: current_value,
        };
        let shape = voltage_ref.get_axis(direction).shape;
        let shape = Vector3 {
            x: shape[2],
            y: shape[1],
            z: shape[0],
        };
        source.write(&queue, shape);

        let params = &source.binding.cpu;
        assert_eq!(params.data_size_x, nx as u32, "direction: {direction:?}");
        assert_eq!(params.data_size_y, ny as u32, "direction: {direction:?}");
        assert_eq!(params.data_size_z, nz as u32, "direction: {direction:?}");
        assert_eq!(params.source_offset_x, offset.x);
        assert_eq!(params.source_offset_y, offset.y);
        assert_eq!(params.source_offset_z, offset.z);
        assert_eq!(params.source_size_x, size.x);
        assert_eq!(params.source_size_y, size.y);
        assert_eq!(params.source_size_z, size.z);
        assert_eq!(params.i_source, current_value);
    }
}

#[pollster::test]
async fn setup_new_initializes_grid_arrays_for_requested_size() {
    let (device, _queue) = get_test_harness().await;
    let size = Vector3::new(2, 3, 4);
    let setup = Setup::new(device, size);

    assert_eq!(setup.size, size);
    assert!(setup.sources.is_empty());
    assert_eq!(setup.grid.dt, 0.0);
    assert_eq!(setup.grid.grid_spacing.x.cpu.shape(), &[2]);
    assert_eq!(setup.grid.grid_spacing.y.cpu.shape(), &[3]);
    assert_eq!(setup.grid.grid_spacing.z.cpu.shape(), &[4]);
    assert_eq!(setup.grid.grid_lines.x.cpu.shape(), &[3]);
    assert_eq!(setup.grid.grid_lines.y.cpu.shape(), &[4]);
    assert_eq!(setup.grid.grid_lines.z.cpu.shape(), &[5]);
    assert_eq!(setup.grid.epsilon_r.cpu.shape(), &[4, 3, 2]);
    assert_eq!(setup.grid.sigma_k.cpu.shape(), &[4, 3, 2]);
    assert_eq!(setup.grid.mu_r.cpu.shape(), &[4, 3, 2]);
    assert_eq!(setup.grid.voltage.x.shape, [5, 4, 2]);
    assert_eq!(setup.grid.voltage.y.shape, [5, 3, 3]);
    assert_eq!(setup.grid.voltage.z.shape, [4, 4, 3]);
    assert_eq!(setup.grid.current.x.shape, [4, 3, 3]);
    assert_eq!(setup.grid.current.y.shape, [4, 4, 2]);
    assert_eq!(setup.grid.current.z.shape, [5, 3, 2]);
    assert_eq!(setup.grid.bake_alpha.x.shape, [5, 4, 2]);
    assert_eq!(setup.grid.bake_beta.z.shape, [4, 4, 3]);
    assert_eq!(setup.grid.bake_phi.z.shape, [5, 3, 2]);
}

#[pollster::test]
async fn vram_fields_write_and_gpu_reset_zeroes_every_component() {
    let (device, queue) = get_test_harness().await;
    let setup = Setup::new(device.clone(), Vector3::new(2, 2, 2));
    let engine = Engine::new(device.clone());

    let mut vx = Array3::<f32>::zeros(setup.grid.voltage.x.shape);
    let mut vy = Array3::<f32>::zeros(setup.grid.voltage.y.shape);
    let mut vz = Array3::<f32>::zeros(setup.grid.voltage.z.shape);
    let mut ix = Array3::<f32>::zeros(setup.grid.current.x.shape);
    let mut iy = Array3::<f32>::zeros(setup.grid.current.y.shape);
    let mut iz = Array3::<f32>::zeros(setup.grid.current.z.shape);

    fill_array3(&mut vx, 1.0);
    fill_array3(&mut vy, 101.0);
    fill_array3(&mut vz, 201.0);
    fill_array3(&mut ix, 301.0);
    fill_array3(&mut iy, 401.0);
    fill_array3(&mut iz, 501.0);

    setup.grid.voltage.x.write(&queue, &vx);
    setup.grid.voltage.y.write(&queue, &vy);
    setup.grid.voltage.z.write(&queue, &vz);
    setup.grid.current.x.write(&queue, &ix);
    setup.grid.current.y.write(&queue, &iy);
    setup.grid.current.z.write(&queue, &iz);

    assert_eq!(read_array(&device, &queue, &setup.grid.voltage.x).await, vx);
    assert_eq!(read_array(&device, &queue, &setup.grid.voltage.y).await, vy);
    assert_eq!(read_array(&device, &queue, &setup.grid.voltage.z).await, vz);
    assert_eq!(read_array(&device, &queue, &setup.grid.current.x).await, ix);
    assert_eq!(read_array(&device, &queue, &setup.grid.current.y).await, iy);
    assert_eq!(read_array(&device, &queue, &setup.grid.current.z).await, iz);

    // Zero directly in VRAM via encoder.clear_buffer (no CPU mirror involved).
    engine.reset_fields_on_gpu(&queue, &setup);

    assert!(read_array(&device, &queue, &setup.grid.voltage.x).await.iter().all(|&v| v == 0.0));
    assert!(read_array(&device, &queue, &setup.grid.voltage.y).await.iter().all(|&v| v == 0.0));
    assert!(read_array(&device, &queue, &setup.grid.voltage.z).await.iter().all(|&v| v == 0.0));
    assert!(read_array(&device, &queue, &setup.grid.current.x).await.iter().all(|&v| v == 0.0));
    assert!(read_array(&device, &queue, &setup.grid.current.y).await.iter().all(|&v| v == 0.0));
    assert!(read_array(&device, &queue, &setup.grid.current.z).await.iter().all(|&v| v == 0.0));
}


#[pollster::test]
#[allow(clippy::reversed_empty_ranges)] // ndarray::s![1..-1] uses negative indices for end-relative slicing
async fn bake_materials_unit_empty_grid() {
    let (device, queue) = get_test_harness().await;
    let size = Vector3 { x: 5, y: 5, z: 5 };
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_unit_empty();

    // Initial GPU baked buffers are zero-initialized by WebGPU.
    assert!(read_array(&device, &queue, &setup.grid.bake_resistance.x).await.iter().all(|&v| v == 0.0));
    assert!(read_array(&device, &queue, &setup.grid.bake_alpha.x).await.iter().all(|&v| v == 0.0));
    assert!(read_array(&device, &queue, &setup.grid.bake_phi.z).await.iter().all(|&v| v == 0.0));

    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);
    let epsilon_r = read_array(&device, &queue, &setup.grid.epsilon_r.gpu).await;
    let mu_r = read_array(&device, &queue, &setup.grid.mu_r.gpu).await;
    let sigma_k = read_array(&device, &queue, &setup.grid.sigma_k.gpu).await;
    assert_eq!(setup.grid.epsilon_r.cpu, epsilon_r);
    assert_eq!(setup.grid.mu_r.cpu, mu_r);
    assert_eq!(setup.grid.sigma_k.cpu, sigma_k);
    assert!(setup.grid.epsilon_r.cpu.iter().all(|value| value.is_finite()));
    assert!(setup.grid.mu_r.cpu.iter().all(|value| value.is_finite()));
    assert!(setup.grid.sigma_k.cpu.iter().all(|value| value.is_finite()));

    let bake_rx = read_array(&device, &queue, &setup.grid.bake_resistance.x).await;
    let bake_ry = read_array(&device, &queue, &setup.grid.bake_resistance.y).await;
    let bake_rz = read_array(&device, &queue, &setup.grid.bake_resistance.z).await;
    let bake_lx = read_array(&device, &queue, &setup.grid.bake_inductance.x).await;
    let bake_ly = read_array(&device, &queue, &setup.grid.bake_inductance.y).await;
    let bake_lz = read_array(&device, &queue, &setup.grid.bake_inductance.z).await;
    let bake_cx = read_array(&device, &queue, &setup.grid.bake_capacitance.x).await;
    let bake_cy = read_array(&device, &queue, &setup.grid.bake_capacitance.y).await;
    let bake_cz = read_array(&device, &queue, &setup.grid.bake_capacitance.z).await;
    let bake_ax = read_array(&device, &queue, &setup.grid.bake_alpha.x).await;
    let bake_ay = read_array(&device, &queue, &setup.grid.bake_alpha.y).await;
    let bake_az = read_array(&device, &queue, &setup.grid.bake_alpha.z).await;
    let bake_bx = read_array(&device, &queue, &setup.grid.bake_beta.x).await;
    let bake_by = read_array(&device, &queue, &setup.grid.bake_beta.y).await;
    let bake_bz = read_array(&device, &queue, &setup.grid.bake_beta.z).await;
    let bake_px = read_array(&device, &queue, &setup.grid.bake_phi.x).await;
    let bake_py = read_array(&device, &queue, &setup.grid.bake_phi.y).await;
    let bake_pz = read_array(&device, &queue, &setup.grid.bake_phi.z).await;

    // guarantee resistances, capacitances and inductances are finite
    const MAX_REL_ERROR: f32 = 0.01;
    const LENGTH: f32 = 1.0;
    const AREA: f32 = LENGTH*LENGTH;
    const EPSILON_0: f32 = ec_fdtd_3d::cpml::EPSILON_0;
    const MU_0: f32 = ec_fdtd_3d::cpml::MU_0;
    const ESTIMATED_RESISTANCE: f32 = MAX_RESISTANCE; // @equation(3.1.13)
    const ESTIMATED_CAPACITANCE: f32 = EPSILON_0*AREA/LENGTH; // @equation(3.1.7)
    const ESTIMATED_INDUCTANCE: f32 = MU_0*AREA/LENGTH; // @equation(3.1.10)
    assert!(bake_rx.iter().all(|value| value.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR*ESTIMATED_RESISTANCE)));
    assert!(bake_ry.iter().all(|value| value.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR*ESTIMATED_RESISTANCE)));
    assert!(bake_rz.iter().all(|value| value.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR*ESTIMATED_RESISTANCE)));
    assert!(bake_lx.slice(s![..,..,1..-1]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR*ESTIMATED_INDUCTANCE)));
    assert!(bake_ly.slice(s![..,1..-1,..]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR*ESTIMATED_INDUCTANCE)));
    assert!(bake_lz.slice(s![1..-1,..,..]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR*ESTIMATED_INDUCTANCE)));
    assert!(bake_cx.slice(s![1..-1,1..-1,..]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR*ESTIMATED_CAPACITANCE)));
    assert!(bake_cy.slice(s![1..-1,..,1..-1]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR*ESTIMATED_CAPACITANCE)));
    assert!(bake_cz.slice(s![..,1..-1,1..-1]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR*ESTIMATED_CAPACITANCE)));
    // guarantee optimised baked values alpha, beta and phi are finite
    let dt: f32 = setup.grid.dt;
    let estimated_alpha: f32 = (2.0*dt*ESTIMATED_RESISTANCE)/(dt + 2.0*ESTIMATED_CAPACITANCE*ESTIMATED_RESISTANCE); // @equation(3.3.1)
    let estimated_beta: f32 = (-dt + 2.0*ESTIMATED_CAPACITANCE*ESTIMATED_RESISTANCE)/(dt + 2.0*ESTIMATED_CAPACITANCE*ESTIMATED_RESISTANCE); // @equation(3.3.4)
    let estimated_phi: f32 = dt/ESTIMATED_INDUCTANCE; // @equation(3.3.7)
    assert!(bake_ax.slice(s![1..-1,1..-1,..]).iter().all(|value| value.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR*estimated_alpha)));
    assert!(bake_ay.slice(s![1..-1,..,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR*estimated_alpha)));
    assert!(bake_az.slice(s![..,1..-1,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR*estimated_alpha)));
    assert!(bake_bx.slice(s![1..-1,1..-1,..]).iter().all(|value| value.abs_diff_eq(&estimated_beta, MAX_REL_ERROR*estimated_beta)));
    assert!(bake_by.slice(s![1..-1,..,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_beta, MAX_REL_ERROR*estimated_beta)));
    assert!(bake_bz.slice(s![..,1..-1,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_beta, MAX_REL_ERROR*estimated_beta)));
    assert!(bake_px.slice(s![..,..,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_phi, MAX_REL_ERROR*estimated_phi)));
    assert!(bake_py.slice(s![..,1..-1,..]).iter().all(|value| value.abs_diff_eq(&estimated_phi, MAX_REL_ERROR*estimated_phi)));
    assert!(bake_pz.slice(s![1..-1,..,..]).iter().all(|value| value.abs_diff_eq(&estimated_phi, MAX_REL_ERROR*estimated_phi)));
}

#[pollster::test]
async fn step_fdtd_is_finite() {
    let (device, queue) = get_test_harness().await;
    let size = Vector3::new(3, 3, 3);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_unit_empty();

    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);
    engine.step_fdtd(&queue, &mut setup);
    let voltage = Vector3 {
        x: read_array(&device, &queue, &setup.grid.voltage.x).await,
        y: read_array(&device, &queue, &setup.grid.voltage.y).await,
        z: read_array(&device, &queue, &setup.grid.voltage.z).await,
    };
    let current = Vector3 {
        x: read_array(&device, &queue, &setup.grid.current.x).await,
        y: read_array(&device, &queue, &setup.grid.current.y).await,
        z: read_array(&device, &queue, &setup.grid.current.z).await,
    };

    assert!(voltage.x.iter().all(|value| value.is_finite()));
    assert!(voltage.y.iter().all(|value| value.is_finite()));
    assert!(voltage.z.iter().all(|value| value.is_finite()));
    assert!(current.x.iter().all(|value| value.is_finite()));
    assert!(current.y.iter().all(|value| value.is_finite()));
    assert!(current.z.iter().all(|value| value.is_finite()));
}

#[pollster::test]
async fn cpml_disabled_bakes_identity_profiles() {
    let (device, _queue) = get_test_harness().await;
    let mut setup = Setup::new(device, Vector3::new(8, 8, 8));
    setup.grid.init_unit_empty();
    setup.grid.bake_cpml();

    assert!(setup.grid.cpml_e.x.cpu.iter().all(|&v| v == CpmlCoefficients::IDENTITY));
    assert!(setup.grid.cpml_e.y.cpu.iter().all(|&v| v == CpmlCoefficients::IDENTITY));
    assert!(setup.grid.cpml_e.z.cpu.iter().all(|&v| v == CpmlCoefficients::IDENTITY));
    assert!(setup.grid.cpml_m.x.cpu.iter().all(|&v| v == CpmlCoefficients::IDENTITY));
    assert!(setup.grid.cpml_m.y.cpu.iter().all(|&v| v == CpmlCoefficients::IDENTITY));
    assert!(setup.grid.cpml_m.z.cpu.iter().all(|&v| v == CpmlCoefficients::IDENTITY));
}

#[pollster::test]
async fn cpml_enabled_bakes_symmetric_graded_profiles() {
    let (device, _queue) = get_test_harness().await;
    let mut setup = Setup::new(device, Vector3::new(20, 20, 20));
    setup.grid.init_unit_empty();
    let mut pml = PmlConfig::uniform(6);
    pml.kappa_max = 3.0;
    setup.grid.pml = pml;
    setup.grid.bake_cpml();

    let cpml_ex = &setup.grid.cpml_e.x.cpu;
    let cpml_mx = &setup.grid.cpml_m.x.cpu;

    // Interior region [6..=14] for E and [6..14] for M must be unstretched identity.
    for i in 6..=14 {
        assert_eq!(cpml_ex[i], CpmlCoefficients::IDENTITY, "e index {i}");
    }
    for i in 6..14 {
        assert_eq!(cpml_mx[i], CpmlCoefficients::IDENTITY, "m index {i}");
    }

    // Inside PML: 1/kappa <= 1, 0 < b < 1, a < 0, and symmetric between -x and +x.
    for i in 0..6 {
        let neg = cpml_ex[i];
        let pos = cpml_ex[20 - i];
        assert!(neg.inv_kappa > 0.0 && neg.inv_kappa < 1.0);
        assert!(neg.b > 0.0 && neg.b < 1.0);
        assert!(neg.a < 0.0);
        assert!((neg.inv_kappa - pos.inv_kappa).abs() < 1e-6);
        assert!((neg.b - pos.b).abs() < 1e-6);
        assert!((neg.a - pos.a).abs() < 1e-6);

        let m_neg = cpml_mx[i];
        let m_pos = cpml_mx[19 - i];
        assert!(m_neg.inv_kappa > 0.0 && m_neg.inv_kappa < 1.0);
        assert!(m_neg.b > 0.0 && m_neg.b < 1.0);
        assert!(m_neg.a < 0.0);
        assert!((m_neg.inv_kappa - m_pos.inv_kappa).abs() < 1e-6);
        assert!((m_neg.b - m_pos.b).abs() < 1e-6);
        assert!((m_neg.a - m_pos.a).abs() < 1e-6);
    }
}

async fn run_pulse_probe(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: Vector3<usize>,
    pml: PmlConfig,
    probe_offset_from_center: Vector3<usize>,
    total_steps: usize,
) -> Vec<f32> {
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_unit_empty();
    setup.grid.pml = pml;

    let center = Vector3::new(size.x / 2, size.y / 2, size.z / 2);
    let mut source = GpuCurrentSource::new(device.clone(), Some("pulse_source"));
    source.cpu = CurrentSource {
        offset: Vector3::new(center.x as u32, center.y as u32, center.z as u32),
        size: Vector3::new(1, 1, 1),
        direction: Axis3D::Z,
        value: 0.0,
    };
    setup.sources.push(source);

    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(queue, &mut setup);

    let probe = center + probe_offset_from_center;
    let mut trace = Vec::with_capacity(total_steps);

    // Differentiated Gaussian (bipolar, zero DC integral) peaking around step 12.
    let t0 = 12.0f32;
    let spread = 3.0f32;
    for step in 0..total_steps {
        let arg = (step as f32 - t0) / spread;
        setup.sources[0].cpu.value = -arg * (-0.5 * arg * arg).exp();
        engine.step_fdtd(queue, &mut setup);
        let vz = read_array(device, queue, &setup.grid.voltage.z).await;
        trace.push(vz[[probe.z, probe.y, probe.x]]);
    }
    trace
}

#[pollster::test]
async fn cpml_absorbs_outgoing_pulse_and_remains_stable() {
    let (device, queue) = get_test_harness().await;
    let probe_offset = Vector3::new(4, 0, 0);
    // CFL step along an axis is c*dt/dx = 0.98/3 ~= 0.327 cells/step.
    // Over 115 steps, the wave travels ~37 cells:
    // - In 80^3 ref (wall 40 cells away), wall reflections need ~76 cells round-trip (>115 steps).
    // - In 28^3 no-PML (wall 14 cells away), reflection reaches probe at +4 after 24 cells (~73 steps + t0).
    // - In 28^3 CPML(6) (PML 8 cells away), wave enters PML well before step 115.
    let steps = 115;

    let ref_trace = run_pulse_probe(
        &device,
        &queue,
        Vector3::new(80, 80, 80),
        PmlConfig::disabled(),
        probe_offset,
        steps,
    )
    .await;

    let no_pml_trace = run_pulse_probe(
        &device,
        &queue,
        Vector3::new(28, 28, 28),
        PmlConfig::disabled(),
        probe_offset,
        steps,
    )
    .await;

    let cpml_trace = run_pulse_probe(
        &device,
        &queue,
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

    assert!(
        rel_err_no_pml > 0.05,
        "expected strong reflection in no-PML domain, got {rel_err_no_pml}"
    );
    assert!(
        rel_err_cpml < 0.02,
        "CPML relative reflection error too high: {rel_err_cpml} (no-PML was {rel_err_no_pml})"
    );
    assert!(
        rel_err_cpml < rel_err_no_pml * 0.2,
        "CPML did not significantly suppress reflections: cpml={rel_err_cpml}, no_pml={rel_err_no_pml}"
    );
}

#[pollster::test]
async fn cpml_remains_stable_with_dielectric_intersecting_pml() {
    let (device, queue) = get_test_harness().await;
    let size = Vector3::new(24, 24, 24);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_unit_empty();
    // Place a dielectric slab extending all the way through the +x CPML.
    setup.grid.epsilon_r.cpu.slice_mut(s![8..16, 8..16, 12..24]).fill(4.0);
    setup.grid.pml = PmlConfig::uniform(6);

    let mut source = GpuCurrentSource::new(device.clone(), Some("dielectric_source"));
    source.cpu = CurrentSource {
        offset: Vector3::new(10, 12, 12),
        size: Vector3::new(1, 1, 1),
        direction: Axis3D::Z,
        value: 0.0,
    };
    setup.sources.push(source);

    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);

    let mut peak_early_vz = 0.0f32;
    for step in 0..300 {
        let arg = (step as f32 - 12.0) / 3.0;
        setup.sources[0].cpu.value = if step < 40 { -arg * (-0.5 * arg * arg).exp() } else { 0.0 };
        engine.step_fdtd(&queue, &mut setup);
        if step == 20 {
            let vz = read_array(&device, &queue, &setup.grid.voltage.z).await;
            peak_early_vz = vz.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
        }
    }

    let vx = read_array(&device, &queue, &setup.grid.voltage.x).await;
    let vy = read_array(&device, &queue, &setup.grid.voltage.y).await;
    let vz = read_array(&device, &queue, &setup.grid.voltage.z).await;
    let ix = read_array(&device, &queue, &setup.grid.current.x).await;
    let iy = read_array(&device, &queue, &setup.grid.current.y).await;
    let iz = read_array(&device, &queue, &setup.grid.current.z).await;
    assert!(vx.iter().all(|v| v.is_finite()));
    assert!(vy.iter().all(|v| v.is_finite()));
    assert!(vz.iter().all(|v| v.is_finite()));
    assert!(ix.iter().all(|v| v.is_finite()));
    assert!(iy.iter().all(|v| v.is_finite()));
    assert!(iz.iter().all(|v| v.is_finite()));

    let peak_late_vz = vz.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
    assert!(peak_early_vz > 0.0);
    assert!(
        peak_late_vz < peak_early_vz * 0.05,
        "expected dielectric-intersecting CPML to absorb pulse: early={peak_early_vz}, late={peak_late_vz}"
    );
}

#[pollster::test]
async fn engine_runs_within_webgpu_8_storage_buffer_limit() {
    // WebGPU baseline spec limit: max_storage_buffers_per_shader_stage == 8.
    let limits = wgpu::Limits::default();
    assert_eq!(limits.max_storage_buffers_per_shader_stage, 8);
    let (device, queue) = get_test_harness_with_limits(limits).await;

    let mut setup = Setup::new(device.clone(), Vector3::new(16, 16, 16));
    setup.grid.init_unit_empty();
    setup.grid.pml = PmlConfig::uniform(4);

    let mut source = GpuCurrentSource::new(device.clone(), Some("baseline_source"));
    source.cpu = CurrentSource {
        offset: Vector3::new(8, 8, 8),
        size: Vector3::new(1, 1, 1),
        direction: Axis3D::Z,
        value: 1.0,
    };
    setup.sources.push(source);

    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);
    for _ in 0..8 {
        engine.step_fdtd(&queue, &mut setup);
    }
    let vz = read_array(&device, &queue, &setup.grid.voltage.z).await;
    let ix = read_array(&device, &queue, &setup.grid.current.x).await;

    assert!(vz.iter().all(|v| v.is_finite()));
    assert!(ix.iter().all(|v| v.is_finite()));
    let peak = vz.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
    assert!(peak > 0.0, "expected non-zero field after stepping under baseline limits");
}

#[pollster::test]
async fn grid_set_spacing_validates_and_rebuilds_lines_and_dt() {
    let (device, _queue) = get_test_harness().await;
    let mut setup = Setup::new(device, Vector3::new(4, 3, 2));

    let dx = ndarray::array![0.1f32, 0.2, 0.2, 0.5];
    let dy = ndarray::array![0.25f32, 0.25, 0.5];
    let dz = ndarray::array![0.5f32, 0.5];
    setup
        .grid
        .set_spacing(dx.clone(), dy.clone(), dz.clone())
        .expect("valid non-uniform spacing");

    assert_eq!(setup.grid.grid_spacing.x.cpu, dx);
    assert_eq!(setup.grid.grid_lines.x.cpu, ndarray::array![0.0, 0.1, 0.3, 0.5, 1.0]);
    assert_eq!(setup.grid.grid_lines.y.cpu, ndarray::array![0.0, 0.25, 0.5, 1.0]);
    assert_eq!(setup.grid.grid_lines.z.cpu, ndarray::array![0.0, 0.5, 1.0]);
    assert!((setup.grid.dt - setup.grid.calculate_minimum_timestep()).abs() < 1e-12);

    // Wrong length rejected
    assert!(
        setup
            .grid
            .set_spacing(ndarray::array![1.0, 1.0], dy.clone(), dz.clone())
            .is_err()
    );
    // Non-positive or NaN spacing rejected
    assert!(
        setup
            .grid
            .set_spacing(ndarray::array![0.1, 0.0, 0.2, 0.5], dy.clone(), dz.clone())
            .is_err()
    );
    assert!(
        setup
            .grid
            .set_spacing(ndarray::array![0.1, f32::NAN, 0.2, 0.5], dy, dz)
            .is_err()
    );
}

#[pollster::test]
async fn grid_readback_buffer_is_lazily_allocated() {
    let (device, queue) = get_test_harness().await;
    let mut setup = Setup::new(device.clone(), Vector3::new(8, 8, 8));
    setup.grid.init_unit_empty();
    assert!(
        !setup.grid.has_readback_buffer(),
        "Grid::new should not eagerly allocate full-grid readback buffer"
    );

    let mut engine = Engine::new(device);
    engine.bake_materials_to_gpu(&queue, &mut setup);
    engine.step_fdtd(&queue, &mut setup);
    assert!(
        !setup.grid.has_readback_buffer(),
        "GPU bake and step must not allocate full-grid readback buffer"
    );

    let _ = setup.grid.readback_buffer();
    assert!(
        setup.grid.has_readback_buffer(),
        "Calling readback_buffer() should lazily allocate readback buffer"
    );
}

#[pollster::test]
async fn courant_number_configures_cfl_timestep_and_validates_bounds() {
    let (device, _queue) = get_test_harness().await;
    let mut setup = Setup::new(device, Vector3::new(4, 4, 4));
    assert_eq!(setup.grid.courant_number, ec_fdtd_3d::grid::DEFAULT_COURANT_NUMBER);
    assert!((ec_fdtd_3d::grid::DEFAULT_COURANT_NUMBER - 0.98).abs() < 1e-6);

    setup.grid.init_uniform_empty(Vector3::new(0.001, 0.001, 0.001));
    let dt_default = setup.grid.dt;
    let dt_calc_default = setup.grid.calculate_minimum_timestep();
    assert!((dt_default - dt_calc_default).abs() < 1e-18);

    // Explicit Courant number scales dt linearly.
    let dt_half = setup.grid.calculate_minimum_timestep_with_courant(0.49);
    assert!((dt_half - 0.5 * dt_default).abs() / dt_default < 1e-5);

    // Setting courant_number on Grid updates both field and dt.
    let updated_dt = setup.grid.set_courant_number(0.49).expect("valid courant number");
    assert!((setup.grid.courant_number - 0.49).abs() < 1e-6);
    assert!((setup.grid.dt - updated_dt).abs() < 1e-18);
    assert!((updated_dt - dt_half).abs() / dt_half < 1e-5);

    // Invalid Courant numbers are rejected without mutating grid state.
    for bad in [0.0f32, -0.5, 1.01, f32::NAN, f32::INFINITY] {
        assert!(setup.grid.set_courant_number(bad).is_err(), "expected error for {bad}");
    }
    assert!((setup.grid.courant_number - 0.49).abs() < 1e-6);
}