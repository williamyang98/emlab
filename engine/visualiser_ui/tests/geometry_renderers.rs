//! Headless GPU integration tests for `CsgGeomLayer` (analytical CSG sphere-tracing) and
//! `YeeGridLayer` (non-uniform rectilinear Yee-grid 3D DDA raystepping).

use cgmath::Vector3;
use ec_fdtd_3d::RenderTarget;
use ec_fdtd_geom::{RasteriseConfig, RasterisedScene};
use em_geom::{
    FaceSpec, GeometryScene, Material, MeshConfig, OP_FLAG_HIDDEN, OP_FLAG_HIGHLIGHT, Primitive,
    PrimitiveMeshHint, pack_materials,
};
use gpu_common::{primitives::Axis3D, tests::get_test_context};
use visualiser_ui::layers::{CsgGeomLayer, YeeGridLayer};

fn non_background_pixels(pixels: &[u8], bg: [u8; 3]) -> usize {
    pixels
        .chunks_exact(4)
        .filter(|px| {
            (px[0] as i32 - bg[0] as i32).abs() > 8
                || (px[1] as i32 - bg[1] as i32).abs() > 8
                || (px[2] as i32 - bg[2] as i32).abs() > 8
        })
        .count()
}

fn build_sample_rf_scene() -> (GeometryScene, RasterisedScene) {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let copper = scene.add_material(Material::copper()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();

    // 16 mm x 16 mm x 2 mm FR-4 substrate
    scene.add_labeled(
        "substrate",
        Primitive::cuboid([0.0, 0.0, 0.0], [16e-3, 16e-3, 2e-3]),
        fr4,
        Some(PrimitiveMeshHint::new().with_min_cells(Axis3D::Z, 4)),
    );
    // Cylindrical copper via passing through substrate
    scene.add(
        Primitive::cylinder(Axis3D::Z, [4e-3, 8e-3, 1e-3], 1.2e-3, 2.4e-3),
        copper,
    );
    // 2D PEC patch on top with an inset slot subtracted from PEC only
    scene.add(Primitive::sheet_xy(2e-3, (6e-3, 14e-3), (4e-3, 12e-3)), pec);
    scene.subtract_from(
        Primitive::cuboid([9e-3, 4e-3, 1.5e-3], [11e-3, 7e-3, 2.5e-3]),
        pec,
    );

    let mut cfg = MeshConfig::for_max_frequency(12e9);
    cfg.policy.cells_per_wavelength = 12.0;
    cfg.grid.max_grading_ratio = 1.25;
    cfg.grid.padding = FaceSpec::uniform(2e-3);

    let raster = RasterisedScene::build(&scene, &cfg, &RasteriseConfig::default()).unwrap();
    (scene, raster)
}

#[test]
fn csg_raymarch_and_yee_dda_render_cleanly_on_gpu() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("geom_render_test"));
        let (scene, raster) = build_sample_rf_scene();

        let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
        let bg = [0.04, 0.05, 0.08, 1.0];
        let bg_u8 = [10, 13, 20];

        let bounds = raster.grid().bounds();
        let bmin = Vector3::new(bounds.min.x as f32, bounds.min.y as f32, bounds.min.z as f32);
        let bmax = Vector3::new(bounds.max.x as f32, bounds.max.y as f32, bounds.max.z as f32);

        // 1. Analytical CSG raymarcher
        let mut csg = CsgGeomLayer::default();
        csg.clear_color = Some(bg);
        csg.background = bg;
        csg.set_scene(&scene, bmin, bmax, true);
        csg.render_to_target(&stream, &target).unwrap();
        let csg_img_a = target.read_to_cpu(&stream).unwrap().await.unwrap();
        let csg_lit = non_background_pixels(&csg_img_a.pixels, bg_u8);
        assert!(
            csg_lit > 1000,
            "Expected CSG raymarcher to illuminate > 1000 pixels, got {csg_lit}"
        );

        // Orbiting camera produces a distinct frame
        csg.camera.yaw += 0.8;
        csg.render_to_target(&stream, &target).unwrap();
        let csg_img_b = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_ne!(
            csg_img_a.pixels, csg_img_b.pixels,
            "Orbiting CSG camera must produce distinct frames"
        );

        // Clipping box cutaway changes the rendered image
        csg.clip_max = [0.5, 1.0, 1.0];
        csg.render_to_target(&stream, &target).unwrap();
        let csg_img_clipped = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_ne!(
            csg_img_b.pixels, csg_img_clipped.pixels,
            "CSG clip box cutaway must alter rendered pixels"
        );

        // Switching dielectric from translucent (0.45) to fully opaque (1.0) changes pixels
        csg.clip_max = [1.0, 1.0, 1.0];
        let mut mats = pack_materials(&scene);
        mats[1].color[3] = 1.0; // FR-4 fully opaque
        csg.set_material_visuals(&mats);
        csg.render_to_target(&stream, &target).unwrap();
        let csg_img_opaque = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_ne!(
            csg_img_b.pixels, csg_img_opaque.pixels,
            "Switching dielectric from translucent to opaque must alter rendered CSG pixels"
        );

        // Hiding op #0 (substrate) and highlighting op #1 (via) changes pixels
        csg.set_op_overrides(&[(1.0, OP_FLAG_HIDDEN), (1.0, OP_FLAG_HIGHLIGHT), (1.0, 0), (1.0, 0)]);
        csg.render_to_target(&stream, &target).unwrap();
        let csg_img_hidden = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_ne!(
            csg_img_opaque.pixels, csg_img_hidden.pixels,
            "Hiding/highlighting CSG ops must alter rendered pixels"
        );

        // Highlighting the Subtract op (#3, inset slot cutter) renders the coral ghost cutter
        csg.set_op_overrides(&[(1.0, 0), (1.0, 0), (1.0, 0), (1.0, OP_FLAG_HIGHLIGHT)]);
        csg.render_to_target(&stream, &target).unwrap();
        let csg_img_sub_hl = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_ne!(
            csg_img_opaque.pixels, csg_img_sub_hl.pixels,
            "Highlighting a Subtract op must render its ghost cutter / carved walls"
        );

        // 2. Non-uniform Yee-grid DDA raystepper
        let mut yee = YeeGridLayer::default();
        yee.clear_color = Some(bg);
        yee.background = bg;
        yee.show_gridlines = true;
        yee.set_raster(&scene, &raster, true);
        yee.render_to_target(&stream, &target).unwrap();
        let yee_img_lines = target.read_to_cpu(&stream).unwrap().await.unwrap();
        let yee_lit = non_background_pixels(&yee_img_lines.pixels, bg_u8);
        assert!(
            yee_lit > 1000,
            "Expected Yee-grid DDA raystepper to illuminate > 1000 pixels, got {yee_lit}"
        );

        // Toggling Yee gridlines changes rendered pixels
        yee.show_gridlines = false;
        yee.render_to_target(&stream, &target).unwrap();
        let yee_img_nolines = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_ne!(
            yee_img_lines.pixels, yee_img_nolines.pixels,
            "Toggling Yee gridlines overlay must alter rendered pixels"
        );

        // Orbiting camera produces a distinct frame
        yee.camera.yaw += 0.8;
        yee.render_to_target(&stream, &target).unwrap();
        let yee_img_orbit = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_ne!(
            yee_img_nolines.pixels, yee_img_orbit.pixels,
            "Orbiting Yee DDA camera must produce distinct frames"
        );
    });
}
