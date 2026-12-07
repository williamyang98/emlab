use cgmath::Vector3;
use ec_fdtd_3d::cpml::PmlConfig;
use ec_fdtd_3d::simulation::Simulation;
use ec_fdtd_3d::{RenderTarget, TextureSpec};
use ec_fdtd_scenarios::setups::{DipoleConfig, create_dipole};
use gpu_common::GpuContext;
use gpu_common::primitives::Axis3D;
use gpu_common::tests::{get_test_context, get_test_context_with_limits};
use visualiser_ui::ec_fdtd_3d_viewer::Quantity;
use visualiser_ui::offscreen::{SliceCameraConfig, SliceRenderer, VolumeCameraConfig, VolumeRenderer};

fn make_excited_sim(ctx: GpuContext) -> Simulation {
    let cfg = DipoleConfig {
        size: Vector3::new(24, 24, 24),
        cell_spacing: Vector3::new(1e-3, 1e-3, 1e-3),
        pml: PmlConfig::disabled(),
        source_length: 6,
        source_direction: Axis3D::Z,
        source_amplitude: 2.0,
    };
    let (setup, sources) = create_dipole(&cfg).unwrap();
    let mut sim = setup
        .bake_simulation(ctx.stream(Some("offscreen_sim")))
        .unwrap();
    for s in sources {
        sim.add_source(s).unwrap();
    }
    for _ in 0..8 {
        sim.step();
    }
    sim.flush();
    sim
}

#[pollster::test]
async fn offscreen_volume_and_camera_orbit_produce_distinct_frames() {
    let ctx = get_test_context().await;
    let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
    let sim = make_excited_sim(ctx);
    let stream = sim.stream();

    let cfg_a = VolumeCameraConfig {
        quantity: Quantity::Voltage,
        axis: Axis3D::Z,
        scale_db: 12.0,
        density: 0.35,
        yaw: 0.4,
        pitch: 0.3,
        ..Default::default()
    };
    let mut volume = VolumeRenderer::new(cfg_a.clone());
    sim.render(&mut volume, &target).unwrap();
    let frame_a = target
        .read_to_cpu(&stream)
        .unwrap()
        .await
        .unwrap()
        .into_array3();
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

    volume.config = VolumeCameraConfig {
        yaw: 1.8,
        pitch: -0.4,
        clip_max: [0.55, 1.0, 1.0],
        ..cfg_a
    };
    sim.render(&mut volume, &target).unwrap();
    let frame_b = target
        .read_to_cpu(&stream)
        .unwrap()
        .await
        .unwrap()
        .into_array3();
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
    let ctx = get_test_context().await;
    let mut target = RenderTarget::rgba8(&ctx, 128, 96).unwrap();
    let mut sim = make_excited_sim(ctx);
    let stream = sim.stream();
    let mut slice = SliceRenderer::default();
    let mut volume = VolumeRenderer::default();

    // Test pipelined async readbacks overlapped with simulation stepping on the shared stream.
    let mut pending = Vec::new();
    for i in 0..4 {
        slice.config = SliceCameraConfig {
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
        sim.render(&mut slice, &target).unwrap();
        pending.push(target.read_to_cpu(&stream).unwrap());
        sim.step();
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
        let img = frame
            .unwrap_or_else(|| p.wait_blocking().unwrap())
            .into_array3();
        assert_eq!(img.shape(), &[96, 128, 4]);
    }

    // Resize RenderTarget and verify non-256-aligned output dimensions.
    target.resize(137, 83).unwrap();
    assert_eq!((target.width(), target.height()), (137, 83));
    sim.render(&mut volume, &target).unwrap();
    let resized = target
        .read_to_cpu(&stream)
        .unwrap()
        .await
        .unwrap()
        .into_array3();
    assert_eq!(resized.shape(), &[83, 137, 4]);
}

#[pollster::test]
async fn offscreen_renderer_respects_webgpu_default_limits() {
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    let target = RenderTarget::rgba8(&ctx, 64, 64).unwrap();
    let sim = make_excited_sim(ctx);
    let stream = sim.stream();
    let mut volume = VolumeRenderer::default();
    let mut slice = SliceRenderer::default();

    sim.render(&mut volume, &target).unwrap();
    let vol = target
        .read_to_cpu(&stream)
        .unwrap()
        .await
        .unwrap()
        .into_array3();
    assert_eq!(vol.shape(), &[64, 64, 4]);
    sim.render(&mut slice, &target).unwrap();
    let slc = target
        .read_to_cpu(&stream)
        .unwrap()
        .await
        .unwrap()
        .into_array3();
    assert_eq!(slc.shape(), &[64, 64, 4]);
}

#[pollster::test]
async fn offscreen_multiple_cameras_in_single_gpu_stream_and_external_texture() {
    let ctx = get_test_context().await;
    let target = RenderTarget::rgba8(&ctx, 96, 72).unwrap();
    let sim = make_excited_sim(ctx.clone());
    let stream = sim.stream();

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

    let mut volume = VolumeRenderer::new(cfg_a.clone());
    let mut slice = SliceRenderer::new(slice_cfg);

    // Encode TWO distinct 3D volume cameras + ONE 2D slice render onto the shared persistent stream
    // reusing one RenderTarget and submit in ONE flush — stream-ordered uniform staging & texture
    // copies prevent clobbering.
    sim.render(&mut volume, &target).unwrap();
    let rb_a = target.read_to_cpu(&stream).unwrap();
    volume.config = cfg_b;
    sim.render(&mut volume, &target).unwrap();
    let rb_b = target.read_to_cpu(&stream).unwrap();
    sim.render(&mut slice, &target).unwrap();
    let rb_s = target.read_to_cpu(&stream).unwrap();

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
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let external_view = external_tex.create_view(&wgpu::TextureViewDescriptor::default());
    volume.config = cfg_a;
    sim.render(&mut volume, (&external_view, TextureSpec::rgba8(80, 60)))
        .unwrap();

    let done = stream.flush_with_event();
    done.await.unwrap();

    let frame_a = rb_a.await.unwrap().into_array3();
    let frame_b = rb_b.await.unwrap().into_array3();
    let frame_s = rb_s.await.unwrap().into_array3();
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
async fn offscreen_renders_via_shared_field_data_and_stream_alongside_stepping() {
    let ctx = get_test_context().await;
    let target = RenderTarget::rgba8(&ctx, 96, 72).unwrap();
    let mut sim = make_excited_sim(ctx);
    let field_data = sim.field_data();
    let stream = sim.stream();

    let mut volume = VolumeRenderer::new(VolumeCameraConfig {
        quantity: Quantity::Voltage,
        axis: Axis3D::Z,
        scale_db: 12.0,
        density: 0.35,
        ..Default::default()
    });
    let mut slice = SliceRenderer::new(SliceCameraConfig {
        quantity: Quantity::Voltage,
        axis: Axis3D::Z,
        z_slice: 12,
        scale_db: 12.0,
        ..Default::default()
    });

    // Compose stepping (`sim.step()`) and offscreen rendering (`field_data.render`)
    // seamlessly on the shared persistent GpuStream — call order IS synchronization!
    field_data.render(&stream, &mut volume, &target).unwrap();
    let frame_before_rb = target.read_to_cpu(&stream).unwrap();
    for _ in 0..6 {
        sim.step();
    }
    field_data.render(&stream, &mut volume, &target).unwrap();
    let frame_after_rb = target.read_to_cpu(&stream).unwrap();
    field_data.render(&stream, &mut slice, &target).unwrap();
    let slice_after_rb = target.read_to_cpu(&stream).unwrap();
    // Deliberately await without explicit flush() to verify deadlock-free auto-flushing!
    let frame_before = frame_before_rb.await.unwrap().into_array3();
    let frame_after = frame_after_rb.await.unwrap().into_array3();
    let slice_after = slice_after_rb.await.unwrap().into_array3();
    assert_eq!(frame_before.shape(), &[72, 96, 4]);
    assert_eq!(frame_after.shape(), &[72, 96, 4]);
    assert_eq!(slice_after.shape(), &[72, 96, 4]);
    assert_ne!(
        frame_before, frame_after,
        "volume render via shared FieldData + GpuStream must observe field evolution across steps"
    );
}
