//! Headless GPU integration tests for consolidated `FieldRenderShader` renderers
//! (`VolumeLayer`, `Slice3DLayer`, `Camera3D::fit_slice`, and `RenderTarget::clear`).

use cgmath::Vector3;
use ec_fdtd_3d::{DiscreteScene, RenderTarget, SourceSpec};
use gpu_common::{primitives::Axis3D, tests::get_test_context};
use visualiser_ui::{
    camera::Camera3D,
    ec_fdtd_3d_viewer::Quantity,
    layers::{Slice3DLayer, VolumeLayer},
};

fn non_background_pixels(pixels: &[u8], bg: [u8; 3]) -> usize {
    pixels
        .as_chunks::<4>().0.iter()
        .filter(|px| {
            (px[0] as i32 - bg[0] as i32).abs() > 8
                || (px[1] as i32 - bg[1] as i32).abs() > 8
                || (px[2] as i32 - bg[2] as i32).abs() > 8
        })
        .count()
}

#[test]
fn target_clear_and_head_on_slice_xyz_render_cleanly() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("slice_xyz_test"));

        let setup =
            DiscreteScene::uniform(Vector3::new(16, 14, 12), Vector3::new(1e-3, 1e-3, 1e-3))
                .unwrap();
        let mut sim = setup.bake_simulation(stream).unwrap();
        let _src = sim
            .add_source(SourceSpec::new(
                "src",
                Vector3::new(8, 7, 6),
                Vector3::new(1, 1, 1),
                Axis3D::Z,
                2.0,
            ))
            .unwrap();
        for _ in 0..8 {
            sim.step();
        }

        let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
        let aspect = 160.0 / 120.0;
        let bg = [0.02, 0.03, 0.06, 1.0];

        let mut slice = Slice3DLayer::default();
        slice.visible = true;
        slice.opacity = 1.0;
        slice.xray_transparency = false;
        slice.quantity = Quantity::Voltage;
        slice.field_axis = Axis3D::Z;
        slice.scale_db = 20.0;

        for (axis, idx) in [(Axis3D::X, 8), (Axis3D::Y, 7), (Axis3D::Z, 6)] {
            slice.slice_axis = axis;
            slice.slice_index = idx;
            slice.camera = Camera3D::fit_slice(sim.size(), axis, idx, aspect, 45.0);

            target.clear(&sim.stream(), bg);
            sim.render(&mut slice, &target).unwrap();
            let img = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();
            assert_eq!((img.width, img.height), (160, 120));
            let lit = non_background_pixels(&img.pixels, [5, 8, 15]);
            assert!(
                lit > 200,
                "Expected head-on {axis:?} slice to illuminate > 200 pixels, got {lit}"
            );
        }
    });
}

#[test]
fn volume_and_slice_pipelined_camera_orbit_produces_distinct_frames() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("pipelined_render_test"));

        let setup =
            DiscreteScene::uniform(Vector3::new(16, 16, 12), Vector3::new(1e-3, 1e-3, 1e-3))
                .unwrap();
        let mut sim = setup.bake_simulation(stream).unwrap();
        let _src = sim
            .add_source(SourceSpec::new(
                "src",
                Vector3::new(8, 8, 6),
                Vector3::new(1, 1, 1),
                Axis3D::Z,
                2.0,
            ))
            .unwrap();
        for _ in 0..8 {
            sim.step();
        }

        let target = RenderTarget::rgba8(&ctx, 128, 96).unwrap();
        let mut cam = Camera3D::fit_to_grid(sim.size());
        let mut vol = VolumeLayer::default();
        vol.visible = true;
        vol.scale_db = 20.0;
        vol.camera = cam;

        target.clear(&sim.stream(), [0.02, 0.03, 0.06, 1.0]);
        sim.render(&mut vol, &target).unwrap();
        let ticket_a = target.read_to_cpu(&sim.stream()).unwrap();

        cam.yaw += 0.9;
        vol.camera = cam;
        target.clear(&sim.stream(), [0.02, 0.03, 0.06, 1.0]);
        sim.render(&mut vol, &target).unwrap();
        let ticket_b = target.read_to_cpu(&sim.stream()).unwrap();

        sim.flush();
        let img_a = ticket_a.await.unwrap();
        let img_b = ticket_b.await.unwrap();
        assert_ne!(
            img_a.pixels, img_b.pixels,
            "Distinct camera yaw angles must produce distinct rendered frames"
        );
    });
}
