use cgmath::Vector3;
use ec_fdtd_3d::runner::{CurrentSource, Engine, GpuCurrentSource, Setup};
use gpu_common::{
    ndgpuarray::{GpuVector3Ref, NdGpuArray}, primitives::Axis3D, tests::{fill_array3, get_test_harness, read_array},
};

#[pollster::test]
async fn gpu_current_source_write_populates_uniform_params_for_each_axis() {
    let (device, queue) = get_test_harness().await;
    let current = Vector3 {
        x: NdGpuArray::new(device.clone(), [2, 3, 4], Some("current_x"), None, None),
        y: NdGpuArray::new(device.clone(), [5, 2, 3], Some("current_y"), None, None),
        z: NdGpuArray::new(device.clone(), [6, 4, 2], Some("current_z"), None, None),
    };
    let current_ref = current.as_vec_ref();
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
        source.write(&queue, &current_ref);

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
    let (device, queue) = get_test_harness().await;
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
async fn step_fdtd_is_finite() {
    let (device, queue) = get_test_harness().await;
    let size = Vector3::new(2, 2, 2);
    let mut setup = Setup::new(device.clone(), size);
    let mut engine = Engine::new(device.clone());

    engine.bake_materials_to_gpu(&queue, &mut setup);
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
