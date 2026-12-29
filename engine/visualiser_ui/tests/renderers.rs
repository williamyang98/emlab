//! Headless GPU integration tests for consolidated `FieldRenderShader` renderers
//! (`VolumeLayer`, `Slice3DLayer`, `Camera3D::fit_slice`, and `RenderTarget::clear`).

use cgmath::Vector3;
use ec_fdtd_3d::{DiscreteScene, RenderTarget, SourceSpec};
use gpu_common::{primitives::Axis3D, tests::get_test_context};
use visualiser_ui::{
    camera::Camera3D,
    layers::{Quantity, Slice3DLayer, VolumeLayer},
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
fn gpu_target_clear_and_head_on_slice_xyz_render_cleanly() {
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
fn gpu_volume_and_slice_pipelined_camera_orbit_produces_distinct_frames() {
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

#[test]
fn gpu_volume_reads_packed_voltage_y_and_z_at_nonzero_buffer_offsets() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("packed_voltage_xyz_test"));

        let setup =
            DiscreteScene::uniform(Vector3::new(16, 16, 16), Vector3::new(1e-3, 1e-3, 1e-3))
                .unwrap();
        let mut sim = setup.bake_simulation(stream).unwrap();
        // Excite ONLY a Y-directed source at the centre for 1 step so Vy is strongly non-zero
        // while Vx remains identically zero (catches binding packed buffers at offset 0).
        let _src = sim
            .add_source(SourceSpec::new(
                "src_y",
                Vector3::new(8, 8, 8),
                Vector3::new(1, 1, 1),
                Axis3D::Y,
                5.0,
            ))
            .unwrap();
        sim.step();

        let target = RenderTarget::rgba8(&ctx, 128, 96).unwrap();
        let bg = [0.02, 0.03, 0.06, 1.0];
        let mut vol = VolumeLayer::default();
        vol.visible = true;
        vol.quantity = Quantity::Voltage;
        vol.scale_db = 40.0;
        vol.density = 0.8;
        vol.show_bounds = false;
        vol.camera = Camera3D::fit_to_grid(sim.size());

        vol.axis = Axis3D::X;
        target.clear(&sim.stream(), bg);
        sim.render(&mut vol, &target).unwrap();
        let img_x = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();

        vol.axis = Axis3D::Y;
        target.clear(&sim.stream(), bg);
        sim.render(&mut vol, &target).unwrap();
        let img_y = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();

        let lit_x = non_background_pixels(&img_x.pixels, [5, 8, 15]);
        let lit_y = non_background_pixels(&img_y.pixels, [5, 8, 15]);
        assert_eq!(lit_x, 0, "Unexcited Vx should be dark after 1 step, got {lit_x}");
        assert!(lit_y > 20, "Excited Vy should illuminate > 20 pixels, got {lit_y}");

        // Repeat with a Z-directed source to verify Vz's non-zero packed buffer offset too.
        let mut sim_z = setup.bake_simulation(ctx.stream(Some("packed_voltage_z_test"))).unwrap();
        let _src_z = sim_z
            .add_source(SourceSpec::new(
                "src_z",
                Vector3::new(8, 8, 8),
                Vector3::new(1, 1, 1),
                Axis3D::Z,
                5.0,
            ))
            .unwrap();
        sim_z.step();

        vol.axis = Axis3D::X;
        target.clear(&sim_z.stream(), bg);
        sim_z.render(&mut vol, &target).unwrap();
        let img_zx = target.read_to_cpu(&sim_z.stream()).unwrap().await.unwrap();

        vol.axis = Axis3D::Z;
        target.clear(&sim_z.stream(), bg);
        sim_z.render(&mut vol, &target).unwrap();
        let img_zz = target.read_to_cpu(&sim_z.stream()).unwrap().await.unwrap();

        let lit_zx = non_background_pixels(&img_zx.pixels, [5, 8, 15]);
        let lit_zz = non_background_pixels(&img_zz.pixels, [5, 8, 15]);
        assert_eq!(lit_zx, 0, "Unexcited Vx should be dark after 1 step, got {lit_zx}");
        assert!(lit_zz > 20, "Excited Vz should illuminate > 20 pixels, got {lit_zz}");
    });
}

/// The materials leave the GPU after the bake, so the viewer has to bring them back.
#[test]
fn gpu_slices_show_the_materials() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let size = Vector3::new(16, 14, 12);
        let mut setup = DiscreteScene::uniform(size, Vector3::new(1e-3, 1e-3, 1e-3)).unwrap();
        // Another material in the upper half of x.
        for ((_, _, x), epsilon_r) in setup.epsilon_r.indexed_iter_mut() {
            *epsilon_r = if x < 8 { 1.0 } else { 9.0 };
        }
        for (sigma_k, epsilon_r) in setup.sigma_k.iter_mut().zip(&setup.epsilon_r) {
            *sigma_k = epsilon_r - 1.0;
        }
        setup.mu_r.assign(&setup.epsilon_r);
        let mut sim = setup.bake_simulation(ctx.stream(Some("material_slices"))).unwrap();
        sim.step();

        let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
        let mut slice = Slice3DLayer::default();
        slice.visible = true;
        slice.opacity = 1.0;
        slice.xray_transparency = false;
        slice.scale_db = -20.0; // colours end at 1, so 9 becomes 0.9
        slice.slice_axis = Axis3D::Z;
        slice.slice_index = 6;
        slice.camera = Camera3D::fit_slice(sim.size(), Axis3D::Z, 6, 160.0 / 120.0, 45.0);
        for quantity in [Quantity::EpsilonR, Quantity::SigmaK, Quantity::MuR] {
            slice.quantity = quantity;
            target.clear(&sim.stream(), [0.02, 0.03, 0.06, 1.0]);
            sim.render(&mut slice, &target).unwrap();
            let img = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();
            let pixel = |x: usize| &img.pixels[4 * (60 * 160 + x)..][..3];
            let (left, right) = (pixel(60), pixel(100));
            let contrast: i32 = left.iter().zip(right).map(|(a, b)| (*a as i32 - *b as i32).abs()).sum();
            assert!(contrast > 40, "{quantity:?}: {left:?} beside {right:?}");
        }
    });
}
