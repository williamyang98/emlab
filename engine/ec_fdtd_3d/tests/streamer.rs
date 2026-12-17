use cgmath::Vector3;
use ec_fdtd_3d::{
    FieldStreamer, FieldTarget, OverflowPolicy, ReadSpec, DiscreteScene, Simulation,
    StreamChannelSpec,
    WriteSpec,
};
use gpu_common::{
    GpuContext,
    primitives::Axis3D,
    tests::{get_test_context, get_test_context_with_limits},
};
use ndarray::{Array3, Ix3, s};

fn make_patterned_sim(ctx: &GpuContext) -> Simulation {
    let setup =
        DiscreteScene::uniform(Vector3::new(16, 12, 10), Vector3::new(1e-3, 1e-3, 1e-3)).unwrap();
    let mut sim = setup.bake_simulation(ctx.stream(Some("patterned"))).unwrap();

    let target = FieldTarget::Voltage(Axis3D::Z);
    let size = sim.field_data().target_shape(target);
    let vz = Array3::from_shape_fn((size.z, size.y, size.x), |(z, y, x)| {
        (z as f32) * 1000.0 + (y as f32) * 20.0 + (x as f32) * 0.5 + 1.0
    });
    sim.write_data(&vz, WriteSpec::full(target))
        .expect("write_data must accept matching Vz shape");
    sim
}

#[pollster::test]
async fn gpu_slice_and_subvolume_extraction_matches_full_field_exact() {
    let ctx = get_test_context().await;
    let sim = make_patterned_sim(&ctx);
    let target = FieldTarget::Voltage(Axis3D::Z);
    let full = sim
        .read_data(ReadSpec::full(target))
        .unwrap()
        .await
        .unwrap()
        .into_dimensionality::<Ix3>()
        .unwrap();

    // Z-slice (unit stride and strided)
    let z_sl = sim
        .read_data(ReadSpec::slice(target, Axis3D::Z, 4, [1, 1]))
        .unwrap()
        .await
        .unwrap();
    assert_eq!(z_sl.shape(), &[full.shape()[1], full.shape()[2]]);
    assert_eq!(z_sl, full.slice(s![4, .., ..]).into_dyn().to_owned());

    let z_sl_s = sim
        .read_data(ReadSpec::slice(target, Axis3D::Z, 4, [2, 3]))
        .unwrap()
        .wait_blocking()
        .unwrap();
    assert_eq!(z_sl_s, full.slice(s![4, ..;2, ..;3]).into_dyn().to_owned());

    // Y-slice
    let y_sl = sim
        .read_data(ReadSpec::slice(target, Axis3D::Y, 5, [1, 2]))
        .unwrap()
        .wait_blocking()
        .unwrap();
    assert_eq!(y_sl, full.slice(s![.., 5, ..;2]).into_dyn().to_owned());

    // X-slice
    let x_sl = sim
        .read_data(ReadSpec::slice(target, Axis3D::X, 7, [2, 1]))
        .unwrap()
        .wait_blocking()
        .unwrap();
    assert_eq!(x_sl, full.slice(s![..;2, .., 7]).into_dyn().to_owned());

    // 3D strided ROI subvolume
    let sub = sim
        .read_data(ReadSpec::subvolume(
            target,
            Vector3::new(3, 2, 1),
            Some(Vector3::new(10, 7, 6)),
            Vector3::new(2, 3, 2),
        ))
        .unwrap()
        .wait_blocking()
        .unwrap();
    assert_eq!(
        sub,
        full.slice(s![1..7;2, 2..9;3, 3..13;2]).into_dyn().to_owned()
    );
}

#[pollster::test]
async fn gpu_field_streamer_multichannel_and_overflow_policies() {
    let ctx = get_test_context().await;
    let sim = make_patterned_sim(&ctx);
    let field_data = sim.field_data();
    let stream = sim.stream();
    let target = FieldTarget::Voltage(Axis3D::Z);
    let vz_shape = field_data.target_shape(target);

    let mut streamer = FieldStreamer::new(
        field_data.clone(),
        stream.clone(),
        3,
        OverflowPolicy::DropOldest,
    );
    streamer
        .add_channel(StreamChannelSpec::slice("z_mid", target, Axis3D::Z, 4, [1, 1], vz_shape).unwrap())
        .unwrap();
    streamer
        .add_channel(StreamChannelSpec::slice("x_cut", target, Axis3D::X, 5, [1, 1], vz_shape).unwrap())
        .unwrap();
    streamer
        .add_channel(
            StreamChannelSpec::subvolume(
                "coarse_3d",
                target,
                Vector3::new(0, 0, 0),
                None,
                Vector3::new(2, 2, 2),
                vz_shape,
            )
                .unwrap(),
        )
        .unwrap();

    for _ in 1..=7 {
        assert!(streamer.capture().unwrap());
    }
    assert_eq!(streamer.captured_frames(), 7);
    assert_eq!(streamer.dropped_frames(), 4);

    let frames = streamer.drain();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].fields.len(), 3);
    assert_eq!(frames[0].fields[0].0, "z_mid");
    assert_eq!(frames[0].fields[1].0, "x_cut");
    assert_eq!(frames[0].fields[2].0, "coarse_3d");

    // Verify DropNewest preserves oldest frames and skips excess captures.
    let mut drop_new = FieldStreamer::new(field_data, stream, 2, OverflowPolicy::DropNewest);
    drop_new
        .add_channel(StreamChannelSpec::slice("z0", target, Axis3D::Z, 0, [1, 1], vz_shape).unwrap())
        .unwrap();
    assert!(drop_new.capture().unwrap());
    assert!(drop_new.capture().unwrap());
    assert!(!drop_new.capture().unwrap());
    assert_eq!(drop_new.dropped_frames(), 1);
    assert_eq!(drop_new.drain().len(), 2);
}

#[pollster::test]
async fn gpu_field_streamer_respects_webgpu_default_limits() {
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    let sim = make_patterned_sim(&ctx);
    let target = FieldTarget::Voltage(Axis3D::Z);
    let vz_shape = sim.field_data().target_shape(target);

    let mut streamer = FieldStreamer::new(
        sim.field_data(),
        sim.stream(),
        4,
        OverflowPolicy::DropOldest,
    );
    streamer
        .add_channel(StreamChannelSpec::slice("z", target, Axis3D::Z, 2, [1, 1], vz_shape).unwrap())
        .unwrap();
    streamer.capture().unwrap();
    let frames = streamer.drain();
    assert_eq!(frames.len(), 1);
}

#[pollster::test]
async fn gpu_field_streamer_synchronizes_with_simulation_via_shared_field_data_and_stream() {
    let ctx = get_test_context().await;
    let mut sim = make_patterned_sim(&ctx);
    let target = FieldTarget::Voltage(Axis3D::Z);
    let vz_shape = sim.field_data().target_shape(target);

    // Share the exact same (FieldData, GpuStream) handles — ordering is purely call order!
    let mut streamer = FieldStreamer::new(
        sim.field_data(),
        sim.stream(),
        4,
        OverflowPolicy::DropOldest,
    );
    streamer
        .add_channel(
            StreamChannelSpec::slice("z_mid", target, Axis3D::Z, 4, [1, 1], vz_shape).unwrap(),
        )
        .unwrap();

    // Capture before -> step 4 times -> capture after, all in ONE CommandEncoder!
    let before_rb = streamer.capture_ticket().unwrap().unwrap();
    for _ in 0..4 {
        sim.step();
    }
    let after_rb = streamer.capture_ticket().unwrap().unwrap();
    sim.flush();

    let before = before_rb.await.unwrap();
    let after = after_rb.await.unwrap();
    assert_eq!(before.step, 0);
    assert_eq!(after.step, 4);
    assert_ne!(before.fields[0].1, after.fields[0].1);

    // Reset fields in stream order and capture again.
    sim.reset_fields();
    assert!(streamer.capture().unwrap());
    let zeroed = streamer.next_frame().await.expect("expected zeroed frame");
    assert_eq!(zeroed.step, 0);
    assert!(zeroed.fields[0].1.iter().all(|&v| v == 0.0));
}
