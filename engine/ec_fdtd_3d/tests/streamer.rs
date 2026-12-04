use cgmath::Vector3;
use ec_fdtd_3d::{
    field_component::{FieldComponent, HasFieldComponents},
    runner::Setup,
    simulation::Simulation,
    streamer::{FieldStreamer, OverflowPolicy, StreamChannelSpec},
};
use gpu_common::{
    GpuContext,
    primitives::{AsNdArrayShape, Axis3D},
    tests::{get_test_context, get_test_context_with_limits},
};
use ndarray::{Array3, s};

fn make_patterned_sim(ctx: GpuContext) -> Simulation {
    let mut setup = Setup::new(ctx.device.clone(), Vector3::new(16, 12, 10));
    setup.grid.init_uniform_empty(Vector3::new(1e-3, 1e-3, 1e-3));
    let mut sim = Simulation::new_baked(ctx, setup);

    // Fill Vz with a unique deterministic value at every (z, y, x) coordinate.
    let component = FieldComponent::Voltage(Axis3D::Z);
    let size = sim.setup().grid.get_field_shape(component);
    let vz = Array3::from_shape_fn((size.z, size.y, size.x), |(z, y, x)| {
        (z as f32) * 1000.0 + (y as f32) * 20.0 + (x as f32) * 0.5 + 1.0
    });
    sim.write_field(FieldComponent::Voltage(Axis3D::Z), &vz)
        .expect("write_field must accept matching Vz shape");
    sim
}

#[pollster::test]
async fn slice_and_subvolume_extraction_matches_full_field_exact() {
    let ctx = get_test_context().await;
    let mut sim = make_patterned_sim(ctx);
    let full = sim.read_field(FieldComponent::Voltage(Axis3D::Z)).await.unwrap();

    // Z-slice (unit stride and strided)
    let z_sl = sim
        .begin_read_slice(FieldComponent::Voltage(Axis3D::Z), Axis3D::Z, 4, [1, 1])
        .unwrap()
        .await
        .unwrap();
    assert_eq!(z_sl.shape(), &[full.shape()[1], full.shape()[2]]);
    let expected_z = full.slice(s![4, .., ..]).into_dyn().to_owned();
    assert_eq!(z_sl, expected_z);

    let z_sl_s = sim
        .begin_read_slice(FieldComponent::Voltage(Axis3D::Z), Axis3D::Z, 4, [2, 3])
        .unwrap()
        .wait_blocking()
        .unwrap();
    let expected_z_s = full.slice(s![4, ..;2, ..;3]).into_dyn().to_owned();
    assert_eq!(z_sl_s, expected_z_s);

    // Y-slice
    let y_sl = sim
        .begin_read_slice(FieldComponent::Voltage(Axis3D::Z), Axis3D::Y, 5, [1, 2])
        .unwrap()
        .wait_blocking()
        .unwrap();
    let expected_y = full.slice(s![.., 5, ..;2]).into_dyn().to_owned();
    assert_eq!(y_sl, expected_y);

    // X-slice
    let x_sl = sim
        .begin_read_slice(FieldComponent::Voltage(Axis3D::Z), Axis3D::X, 7, [2, 1])
        .unwrap()
        .wait_blocking()
        .unwrap();
    let expected_x = full.slice(s![..;2, .., 7]).into_dyn().to_owned();
    assert_eq!(x_sl, expected_x);

    // 3D strided ROI subvolume (offset in x,y,z -> slice in z,y,x)
    let sub = sim
        .begin_read_subvolume(
            FieldComponent::Voltage(Axis3D::Z),
            [3, 2, 1],
            Some([10, 7, 6]),
            [2, 3, 2],
        )
        .unwrap()
        .wait_blocking()
        .unwrap();
    let expected_sub = full
        .slice(s![1..7;2, 2..9;3, 3..13;2])
        .into_dyn()
        .to_owned();
    assert_eq!(sub, expected_sub);

    // Full field direct copy fast path
    let full_async = sim
        .begin_read_field(FieldComponent::Voltage(Axis3D::Z))
        .unwrap()
        .wait_blocking()
        .unwrap();
    assert_eq!(full_async, full.into_dyn());
}

#[pollster::test]
async fn field_streamer_multichannel_and_overflow_policies() {
    let ctx = get_test_context().await;
    let mut sim = make_patterned_sim(ctx.clone());
    let view = sim.field_view();
    let component = FieldComponent::Voltage(Axis3D::Z);
    let vz_shape = view.get_field_shape(component).into_ndarray_shape();

    let mut streamer = FieldStreamer::new(ctx.clone(), 3, OverflowPolicy::DropOldest);
    streamer
        .add_channel(
            &view,
            StreamChannelSpec::slice("z_mid", FieldComponent::Voltage(Axis3D::Z), Axis3D::Z, 4, [1, 1], vz_shape)
                .unwrap(),
        )
        .unwrap();
    streamer
        .add_channel(
            &view,
            StreamChannelSpec::slice("x_cut", FieldComponent::Voltage(Axis3D::Z), Axis3D::X, 5, [1, 1], vz_shape)
                .unwrap(),
        )
        .unwrap();
    streamer
        .add_channel(
            &view,
            StreamChannelSpec::subvolume(
                "coarse_3d",
                FieldComponent::Voltage(Axis3D::Z),
                [0, 0, 0],
                None,
                [2, 2, 2],
                vz_shape,
            )
            .unwrap(),
        )
        .unwrap();

    // Capture 7 frames without consuming -> capacity 3 drops 4 oldest frames cleanly without stalling.
    for step in 1..=7 {
        assert!(streamer.capture(&view, step).unwrap());
    }
    assert_eq!(streamer.captured_frames(), 7);
    assert_eq!(streamer.dropped_frames(), 4);

    let frames = streamer.drain();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames.iter().map(|f| f.step).collect::<Vec<_>>(), vec![5, 6, 7]);
    assert_eq!(frames[0].fields.len(), 3);
    assert_eq!(frames[0].fields[0].0, "z_mid");
    assert_eq!(frames[0].fields[1].0, "x_cut");
    assert_eq!(frames[0].fields[2].0, "coarse_3d");

    // Verify DropNewest preserves oldest frames and skips excess captures.
    let mut drop_new = FieldStreamer::new(ctx, 2, OverflowPolicy::DropNewest);
    drop_new
        .add_channel(
            &view,
            StreamChannelSpec::slice("z0", FieldComponent::Voltage(Axis3D::Z), Axis3D::Z, 0, [1, 1], vz_shape)
                .unwrap(),
        )
        .unwrap();
    assert!(drop_new.capture(&view, 10).unwrap());
    assert!(drop_new.capture(&view, 20).unwrap());
    assert!(!drop_new.capture(&view, 30).unwrap());
    assert_eq!(drop_new.dropped_frames(), 1);
    let kept = drop_new.drain();
    assert_eq!(kept.iter().map(|f| f.step).collect::<Vec<_>>(), vec![10, 20]);
    sim.flush();
}

#[pollster::test]
async fn field_streamer_respects_webgpu_default_limits() {
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    let sim = make_patterned_sim(ctx.clone());
    let view = sim.field_view();
    let component = FieldComponent::Voltage(Axis3D::Z);
    let vz_shape = view.get_field_shape(component).into_ndarray_shape();

    let mut streamer = FieldStreamer::new(ctx, 4, OverflowPolicy::DropOldest);
    streamer
        .add_channel(
            &view,
            StreamChannelSpec::slice("z", FieldComponent::Voltage(Axis3D::Z), Axis3D::Z, 2, [1, 1], vz_shape)
                .unwrap(),
        )
        .unwrap();
    streamer.capture(&view, 1).unwrap();
    let frames = streamer.drain();
    assert_eq!(frames.len(), 1);
}

#[pollster::test]
async fn field_streamer_shares_gpu_context_and_supports_async_next_frame() {
    let ctx = get_test_context().await;
    let sim = make_patterned_sim(ctx.clone());
    let view = sim.field_view();
    let component = FieldComponent::Voltage(Axis3D::Z);
    let vz_shape = view.get_field_shape(component).into_ndarray_shape();

    let mut streamer = FieldStreamer::new(ctx.clone(), 4, OverflowPolicy::DropOldest);
    streamer
        .add_channel(
            &view,
            StreamChannelSpec::slice(
                "z_mid",
                FieldComponent::Voltage(Axis3D::Z),
                Axis3D::Z,
                4,
                [1, 1],
                vz_shape,
            )
            .unwrap(),
        )
        .unwrap();

    // Compose capture directly onto a caller-owned `GpuStream`.
    let mut stream = ctx.stream(Some("composed_capture"));
    let rb = streamer
        .encode_capture(&mut stream, &view, 42)
        .unwrap()
        .expect("registered channel must produce readback");
    stream.submit();
    let frame = rb.await.unwrap();
    assert_eq!(frame.step, 42);
    assert_eq!(frame.fields.len(), 1);
    assert_eq!(frame.fields[0].0, "z_mid");

    // Verify `next_frame().await` resolves via the shared `GpuContext` background poller and
    // reuses the pooled staging buffer.
    streamer.capture(&view, 43).unwrap();
    let async_frame = streamer.next_frame().await.expect("expected async frame");
    assert_eq!(async_frame.step, 43);
    assert!(ctx.staging_stats().pool_hits >= 1);
}

#[pollster::test]
async fn field_streamer_captures_via_detached_field_view_while_simulation_steps() {
    let ctx = get_test_context().await;
    let mut sim = make_patterned_sim(ctx.clone());
    // Detach a `'static` zero-copy FieldView once; no further borrows of `sim` needed to capture!
    let view = sim.field_view();
    let component = FieldComponent::Voltage(Axis3D::Z);
    let vz_shape = view.get_field_shape(component).into_ndarray_shape();

    let mut streamer = FieldStreamer::new(ctx, 4, OverflowPolicy::DropOldest);
    streamer
        .add_channel(
            &view,
            StreamChannelSpec::slice(
                "z_mid",
                FieldComponent::Voltage(Axis3D::Z),
                Axis3D::Z,
                4,
                [1, 1],
                vz_shape,
            )
            .unwrap(),
        )
        .unwrap();

    // Compose stepping (`&mut sim`) and streaming (`&view`) onto ONE shared GpuStream!
    let mut stream = sim.stream(Some("step_and_capture_view"));
    let before_rb = streamer
        .encode_capture(&mut stream, &view, sim.current_step())
        .unwrap()
        .unwrap();
    sim.encode_steps(&mut stream, 4, None);
    let after_rb = streamer
        .encode_capture(&mut stream, &view, sim.current_step())
        .unwrap()
        .unwrap();
    stream.submit();

    let before = before_rb.await.unwrap();
    let after = after_rb.await.unwrap();
    assert_eq!(before.step, 0);
    assert_eq!(after.step, 4);
    assert_eq!(before.fields[0].1.shape(), &[vz_shape[1], vz_shape[2]]);
    assert_eq!(after.fields[0].1.shape(), &[vz_shape[1], vz_shape[2]]);
    assert_ne!(
        before.fields[0].1, after.fields[0].1,
        "stepping simulation must mutate the VRAM buffer observed through the detached FieldView"
    );

    // Also verify standalone `capture` after reset_fields zeroes VRAM via clear_buffer.
    sim.reset_fields();
    assert!(streamer.capture(&view, sim.current_step()).unwrap());
    let zeroed = streamer.next_frame().await.expect("expected zeroed frame");
    assert_eq!(zeroed.step, 0);
    assert!(zeroed.fields[0].1.iter().all(|&v| v == 0.0));
}
