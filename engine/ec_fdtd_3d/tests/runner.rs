use cgmath::{AbsDiffEq, Vector3};
use ndarray::s;
use ec_fdtd_3d::runner::{
    CurrentSource, Engine, GpuCurrentSource, Setup,
    MAX_RESISTANCE,
};
use gpu_common::{
    ndgpuarray::{GpuVector3Ref, NdGpuArray}, primitives::{Axis3D, HasAxis3D}, tests::{fill_array3, get_test_harness, read_array},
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
            offset: offset.clone(),
            size: size.clone(),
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
    assert_eq!(setup.grid.voltage.x.cpu.shape(), &[5, 4, 2]);
    assert_eq!(setup.grid.voltage.y.cpu.shape(), &[5, 3, 3]);
    assert_eq!(setup.grid.voltage.z.cpu.shape(), &[4, 4, 3]);
    assert_eq!(setup.grid.current.x.cpu.shape(), &[4, 3, 3]);
    assert_eq!(setup.grid.current.y.cpu.shape(), &[4, 4, 2]);
    assert_eq!(setup.grid.current.z.cpu.shape(), &[5, 3, 2]);
    assert_eq!(setup.grid.bake_alpha.x.cpu.shape(), &[5, 4, 2]);
    assert_eq!(setup.grid.bake_beta.z.cpu.shape(), &[4, 4, 3]);
    assert_eq!(setup.grid.bake_phi.z.cpu.shape(), &[5, 3, 2]);
}

#[pollster::test]
async fn copy_voltage_current_to_gpu_uploads_every_component() {
    let (device, queue) = get_test_harness().await;
    let mut setup = Setup::new(device.clone(), Vector3::new(2, 2, 2));
    let mut engine = Engine::new(device.clone());

    fill_array3(&mut setup.grid.voltage.x.cpu, 1.0);
    fill_array3(&mut setup.grid.voltage.y.cpu, 101.0);
    fill_array3(&mut setup.grid.voltage.z.cpu, 201.0);
    fill_array3(&mut setup.grid.current.x.cpu, 301.0);
    fill_array3(&mut setup.grid.current.y.cpu, 401.0);
    fill_array3(&mut setup.grid.current.z.cpu, 501.0);

    engine.copy_voltage_current_to_gpu(&queue, &setup);

    assert_eq!(
        read_array(&device, &queue, &setup.grid.voltage.x.gpu).await,
        setup.grid.voltage.x.cpu
    );
    assert_eq!(
        read_array(&device, &queue, &setup.grid.voltage.y.gpu).await,
        setup.grid.voltage.y.cpu
    );
    assert_eq!(
        read_array(&device, &queue, &setup.grid.voltage.z.gpu).await,
        setup.grid.voltage.z.cpu
    );
    assert_eq!(
        read_array(&device, &queue, &setup.grid.current.x.gpu).await,
        setup.grid.current.x.cpu
    );
    assert_eq!(
        read_array(&device, &queue, &setup.grid.current.y.gpu).await,
        setup.grid.current.y.cpu
    );
    assert_eq!(
        read_array(&device, &queue, &setup.grid.current.z.gpu).await,
        setup.grid.current.z.cpu
    );
}


#[pollster::test]
async fn bake_materials_unit_empty_grid() {
    let (device, queue) = get_test_harness().await;
    let size = Vector3 { x: 5, y: 5, z: 5 };
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_unit_empty();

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
    // initial baked values are zeroed
    assert!(setup.grid.bake_resistance.x.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_resistance.y.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_resistance.z.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_inductance.x.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_inductance.y.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_inductance.z.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_capacitance.x.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_capacitance.y.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_capacitance.z.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_alpha.x.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_alpha.y.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_alpha.z.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_beta.x.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_beta.y.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_beta.z.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_phi.x.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_phi.y.cpu.iter().all(|value| value == &0.0));
    assert!(setup.grid.bake_phi.z.cpu.iter().all(|value| value == &0.0));
    // bake materials
    engine.copy_bake_materials_to_cpu(&queue, &mut setup).await;
    // guarantee resistances, capacitances and inductances are finite
    const MAX_REL_ERROR: f32 = 0.01;
    const LENGTH: f32 = 1.0;
    const AREA: f32 = LENGTH*LENGTH;
    const EPSILON_0: f32 = 8.85e-12;
    const MU_0: f32 = 1.26e-6;
    const ESTIMATED_RESISTANCE: f32 = MAX_RESISTANCE; // @equation(3.1.13)
    const ESTIMATED_CAPACITANCE: f32 = EPSILON_0*AREA/LENGTH; // @equation(3.1.7)
    const ESTIMATED_INDUCTANCE: f32 = 0.5*MU_0*AREA/LENGTH; // @equation(3.1.10)
    assert!(setup.grid.bake_resistance.x.cpu.iter().all(|value| value.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR*ESTIMATED_RESISTANCE)));
    assert!(setup.grid.bake_resistance.y.cpu.iter().all(|value| value.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR*ESTIMATED_RESISTANCE)));
    assert!(setup.grid.bake_resistance.z.cpu.iter().all(|value| value.abs_diff_eq(&ESTIMATED_RESISTANCE, MAX_REL_ERROR*ESTIMATED_RESISTANCE)));
    assert!(setup.grid.bake_inductance.x.cpu.slice(s![..,..,1..-1]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR*ESTIMATED_INDUCTANCE)));
    assert!(setup.grid.bake_inductance.y.cpu.slice(s![..,1..-1,..]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR*ESTIMATED_INDUCTANCE)));
    assert!(setup.grid.bake_inductance.z.cpu.slice(s![1..-1,..,..]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_INDUCTANCE, MAX_REL_ERROR*ESTIMATED_INDUCTANCE)));
    assert!(setup.grid.bake_capacitance.x.cpu.slice(s![1..-1,1..-1,..]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR*ESTIMATED_CAPACITANCE)));
    assert!(setup.grid.bake_capacitance.y.cpu.slice(s![1..-1,..,1..-1]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR*ESTIMATED_CAPACITANCE)));
    assert!(setup.grid.bake_capacitance.z.cpu.slice(s![..,1..-1,1..-1]).iter().all(|value| value.abs_diff_eq(&ESTIMATED_CAPACITANCE, MAX_REL_ERROR*ESTIMATED_CAPACITANCE)));
    // guarantee optimised baked values alpha, beta and phi are finite
    let dt: f32 = setup.grid.dt;
    let estimated_alpha: f32 = (2.0*dt*ESTIMATED_RESISTANCE)/(dt + 2.0*ESTIMATED_CAPACITANCE*ESTIMATED_RESISTANCE); // @equation(3.3.1)
    let estimated_beta: f32 = (-dt + 2.0*ESTIMATED_CAPACITANCE*ESTIMATED_RESISTANCE)/(dt + 2.0*ESTIMATED_CAPACITANCE*ESTIMATED_RESISTANCE); // @equation(3.3.4)
    let estimated_phi: f32 = dt/ESTIMATED_INDUCTANCE; // @equation(3.3.7)
    assert!(setup.grid.bake_alpha.x.cpu.slice(s![1..-1,1..-1,..]).iter().all(|value| value.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR*estimated_alpha)));
    assert!(setup.grid.bake_alpha.y.cpu.slice(s![1..-1,..,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR*estimated_alpha)));
    assert!(setup.grid.bake_alpha.z.cpu.slice(s![..,1..-1,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_alpha, MAX_REL_ERROR*estimated_alpha)));
    assert!(setup.grid.bake_beta.x.cpu.slice(s![1..-1,1..-1,..]).iter().all(|value| value.abs_diff_eq(&estimated_beta, MAX_REL_ERROR*estimated_beta)));
    assert!(setup.grid.bake_beta.y.cpu.slice(s![1..-1,..,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_beta, MAX_REL_ERROR*estimated_beta)));
    assert!(setup.grid.bake_beta.z.cpu.slice(s![..,1..-1,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_beta, MAX_REL_ERROR*estimated_beta)));
    assert!(setup.grid.bake_phi.x.cpu.slice(s![..,..,1..-1]).iter().all(|value| value.abs_diff_eq(&estimated_phi, MAX_REL_ERROR*estimated_phi)));
    assert!(setup.grid.bake_phi.y.cpu.slice(s![..,1..-1,..]).iter().all(|value| value.abs_diff_eq(&estimated_phi, MAX_REL_ERROR*estimated_phi)));
    assert!(setup.grid.bake_phi.z.cpu.slice(s![1..-1,..,..]).iter().all(|value| value.abs_diff_eq(&estimated_phi, MAX_REL_ERROR*estimated_phi)));
}

#[pollster::test]
async fn step_fdtd_is_finite() {
    let (device, queue) = get_test_harness().await;
    let size = Vector3::new(3, 3, 3);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_unit_empty();

    let mut engine = Engine::new(device.clone());
    engine.bake_materials_to_gpu(&queue, &mut setup);
    engine.copy_bake_materials_to_cpu(&queue, &mut setup).await;
    engine.step_fdtd(&queue, &mut setup);
    engine.copy_voltage_current_to_cpu(&queue, &mut setup).await;
    let voltage = Vector3 {
        x: read_array(&device, &queue, &setup.grid.voltage.x.gpu).await,
        y: read_array(&device, &queue, &setup.grid.voltage.y.gpu).await,
        z: read_array(&device, &queue, &setup.grid.voltage.z.gpu).await,
    };
    let current = Vector3 {
        x: read_array(&device, &queue, &setup.grid.current.x.gpu).await,
        y: read_array(&device, &queue, &setup.grid.current.y.gpu).await,
        z: read_array(&device, &queue, &setup.grid.current.z.gpu).await,
    };
    assert_eq!(setup.grid.voltage.x.cpu, voltage.x);
    assert_eq!(setup.grid.voltage.y.cpu, voltage.y);
    assert_eq!(setup.grid.voltage.z.cpu, voltage.z);
    assert_eq!(setup.grid.current.x.cpu, current.x);
    assert_eq!(setup.grid.current.y.cpu, current.y);
    assert_eq!(setup.grid.current.z.cpu, current.z);

    assert!(voltage.x.iter().all(|value| value.is_finite()));
    assert!(voltage.y.iter().all(|value| value.is_finite()));
    assert!(voltage.z.iter().all(|value| value.is_finite()));
    assert!(current.x.iter().all(|value| value.is_finite()));
    assert!(current.y.iter().all(|value| value.is_finite()));
    assert!(current.z.iter().all(|value| value.is_finite()));
}