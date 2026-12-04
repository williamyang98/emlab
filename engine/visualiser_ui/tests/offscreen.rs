use cgmath::Vector3;
use ec_fdtd_3d::cpml::PmlConfig;
use ec_fdtd_3d::simulation::Simulation;
use ec_fdtd_scenarios::setups::{DipoleConfig, create_dipole};
use gpu_common::primitives::Axis3D;
use gpu_common::tests::{get_test_harness, get_test_harness_with_limits};
use visualiser_ui::ec_fdtd_3d_viewer::Quantity;
use visualiser_ui::offscreen::{OffscreenRenderer, SliceCameraConfig, VolumeCameraConfig};

fn make_excited_sim(device: wgpu::Device, queue: wgpu::Queue) -> Simulation {
    let cfg = DipoleConfig {
        size: Vector3::new(24, 24, 24),
        cell_spacing: Vector3::new(1e-3, 1e-3, 1e-3),
        pml: PmlConfig::disabled(),
        source_length: 6,
        source_direction: Axis3D::Z,
        source_amplitude: 2.0,
    };
    let setup = create_dipole(device.clone(), &cfg).unwrap();
    let mut sim = Simulation::new_baked(device, queue, setup);
    for _ in 0..8 {
        sim.step_once();
    }
    sim.flush();
    sim
}

#[pollster::test]
async fn offscreen_volume_and_camera_orbit_produce_distinct_frames() {
    let (device, queue) = get_test_harness().await;
    let sim = make_excited_sim(device.clone(), queue.clone());
    let view = sim.field_view();
    let mut renderer = OffscreenRenderer::new(device, queue, 160, 120).unwrap();

    let cfg_a = VolumeCameraConfig {
        quantity: Quantity::Voltage,
        axis: Axis3D::Z,
        scale_db: 12.0,
        density: 0.35,
        yaw: 0.4,
        pitch: 0.3,
        ..Default::default()
    };
    let frame_a = renderer.render_volume(&view, &cfg_a).unwrap();
    assert_eq!(frame_a.shape(), &[120, 160, 4]);

    let bg = [frame_a[[0, 0, 0]], frame_a[[0, 0, 1]], frame_a[[0, 0, 2]]];
    let mut non_bg_pixels = 0usize;
    for y in 0..120 {
        for x in 0..160 {
            if frame_a[[y, x, 0]] != bg[0]
                || frame_a[[y, x, 1]] != bg[1]
                || frame_a[[y, x, 2]] != bg[2]
            {
                non_bg_pixels += 1;
            }
        }
    }
    assert!(
        non_bg_pixels > 50,
        "expected visible volume content, only found {non_bg_pixels} non-background pixels"
    );

    let cfg_b = VolumeCameraConfig {
        yaw: 1.8,
        pitch: -0.4,
        clip_max: [0.55, 1.0, 1.0],
        ..cfg_a.clone()
    };
    let frame_b = renderer.render_volume(&view, &cfg_b).unwrap();
    assert_eq!(frame_b.shape(), &[120, 160, 4]);
    let diff_count = frame_a
        .iter()
        .zip(frame_b.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        diff_count > 500,
        "expected camera orbit + clip change to alter frame (only {diff_count} differing bytes)"
    );
}

#[pollster::test]
async fn offscreen_slice_and_resize_and_async_pipeline() {
    let (device, queue) = get_test_harness().await;
    let mut sim = make_excited_sim(device.clone(), queue.clone());
    let view = sim.field_view();
    let mut renderer = OffscreenRenderer::new(device, queue, 128, 96).unwrap();

    // Test pipelined async readbacks overlapped with simulation stepping.
    let mut pending = Vec::new();
    for i in 0..4 {
        let slice_cfg = SliceCameraConfig {
            quantity: match i % 3 {
                0 => Quantity::Voltage,
                1 => Quantity::EdgeCurrent,
                _ => Quantity::EpsilonR,
            },
            axis: Axis3D::Z,
            z_slice: 12,
            scale_db: 12.0,
            ..Default::default()
        };
        pending.push(renderer.begin_render_slice(&view, &slice_cfg));
        sim.step_once();
        sim.flush();
    }

    for mut p in pending {
        let mut frame = None;
        for _ in 0..2000 {
            if let Some(img) = p.try_take().unwrap() {
                frame = Some(img);
                break;
            }
            std::thread::yield_now();
        }
        let img = frame.unwrap_or_else(|| p.wait_blocking().unwrap());
        assert_eq!(img.shape(), &[96, 128, 4]);
    }

    // Resize and verify new output dimensions (including non-256-aligned width!).
    renderer.resize(137, 83).unwrap();
    assert_eq!((renderer.width(), renderer.height()), (137, 83));
    let resized = renderer
        .render_volume(&view, &VolumeCameraConfig::default())
        .unwrap();
    assert_eq!(resized.shape(), &[83, 137, 4]);
}

#[pollster::test]
async fn offscreen_renderer_respects_webgpu_default_limits() {
    let (device, queue) = get_test_harness_with_limits(wgpu::Limits::default()).await;
    let sim = make_excited_sim(device.clone(), queue.clone());
    let view = sim.field_view();
    let mut renderer = OffscreenRenderer::new(device, queue, 64, 64).unwrap();
    let vol = renderer
        .render_volume(&view, &VolumeCameraConfig::default())
        .unwrap();
    assert_eq!(vol.shape(), &[64, 64, 4]);
    let slice = renderer
        .render_slice(&view, &SliceCameraConfig::default())
        .unwrap();
    assert_eq!(slice.shape(), &[64, 64, 4]);
}

#[pollster::test]
async fn offscreen_multiple_cameras_in_single_gpu_stream_and_external_texture() {
    let (device, queue) = get_test_harness().await;
    let sim = make_excited_sim(device, queue);
    let ctx = sim.context().clone();
    let view = sim.field_view();
    let mut renderer = OffscreenRenderer::with_context(ctx.clone(), 96, 72).unwrap();

    let cfg_a = VolumeCameraConfig {
        quantity: Quantity::Voltage,
        axis: Axis3D::Z,
        scale_db: 12.0,
        density: 0.35,
        yaw: 0.3,
        pitch: 0.25,
        ..Default::default()
    };
    let cfg_b = VolumeCameraConfig {
        yaw: 2.0,
        pitch: -0.4,
        clip_max: [0.55, 1.0, 1.0],
        ..cfg_a.clone()
    };
    let slice_cfg = SliceCameraConfig {
        quantity: Quantity::Voltage,
        axis: Axis3D::Z,
        z_slice: 12,
        scale_db: 12.0,
        ..Default::default()
    };

    // Encode TWO distinct 3D volume cameras + ONE 2D slice render into a SINGLE `GpuStream`
    // and ONE `queue.submit` — stream-ordered uniform staging prevents clobbering.
    let mut stream = ctx.stream(Some("multi_camera_single_submit"));
    let rb_a = renderer.encode_render_volume(&mut stream, &view, &cfg_a);
    let rb_b = renderer.encode_render_volume(&mut stream, &view, &cfg_b);
    let rb_s = renderer.encode_render_slice(&mut stream, &view, &slice_cfg);

    // Also render zero-copy into an external caller-owned texture without CPU readback.
    let external_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("external_target_tex"),
        size: wgpu::Extent3d {
            width: 80,
            height: 60,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.target_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let external_view = external_tex.create_view(&wgpu::TextureViewDescriptor::default());
    renderer.encode_volume_to_texture(&mut stream, &view, &cfg_a, &external_view, (80, 60));

    let done = stream.submit_with_event();
    done.await.unwrap();

    let frame_a = rb_a.await.unwrap();
    let frame_b = rb_b.await.unwrap();
    let frame_s = rb_s.await.unwrap();
    assert_eq!(frame_a.shape(), &[72, 96, 4]);
    assert_eq!(frame_b.shape(), &[72, 96, 4]);
    assert_eq!(frame_s.shape(), &[72, 96, 4]);

    let diff_count = frame_a
        .iter()
        .zip(frame_b.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        diff_count > 300,
        "expected distinct frames from two cameras encoded in one GpuStream (only {diff_count} differing bytes)"
    );
}

#[pollster::test]
async fn offscreen_renders_via_detached_field_view_alongside_stepping_stream() {
    let (device, queue) = get_test_harness().await;
    let mut sim = make_excited_sim(device, queue);
    let ctx = sim.context().clone();
    let view = sim.field_view();
    let mut renderer = OffscreenRenderer::with_context(ctx, 96, 72).unwrap();

    let vol_cfg = VolumeCameraConfig {
        quantity: Quantity::Voltage,
        axis: Axis3D::Z,
        scale_db: 12.0,
        density: 0.35,
        ..Default::default()
    };
    let slice_cfg = SliceCameraConfig {
        quantity: Quantity::Voltage,
        axis: Axis3D::Z,
        z_slice: 12,
        scale_db: 12.0,
        ..Default::default()
    };

    // Compose stepping (`&mut sim`) and offscreen rendering (`&view`) on a single GpuStream!
    let mut stream = sim.stream(Some("step_and_render_view"));
    let frame_before_rb = renderer.encode_render_volume(&mut stream, &view, &vol_cfg);
    sim.encode_steps(&mut stream, 6, None);
    let frame_after_rb = renderer.encode_render_volume(&mut stream, &view, &vol_cfg);
    let slice_after_rb = renderer.encode_render_slice(&mut stream, &view, &slice_cfg);
    stream.submit();

    let frame_before = frame_before_rb.await.unwrap();
    let frame_after = frame_after_rb.await.unwrap();
    let slice_after = slice_after_rb.await.unwrap();
    assert_eq!(frame_before.shape(), &[72, 96, 4]);
    assert_eq!(frame_after.shape(), &[72, 96, 4]);
    assert_eq!(slice_after.shape(), &[72, 96, 4]);
    assert_ne!(
        frame_before, frame_after,
        "volume render via detached FieldView must observe field evolution across steps"
    );
}
