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
use visualiser_ui::{
    gizmos::{GizmoList, GizmoStyle, ShaderGizmoLines},
    layers::{CsgGeomLayer, YeeGridLayer, pack_rgba8},
    shaders::VIEW_DEPTH_FORMAT,
};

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

        // Per-cell colours override material colours; clearing them restores the image.
        let n = (0..3).map(|a| raster.grid().size[a]).product::<usize>();
        let magenta = pack_rgba8([1.0, 0.0, 1.0, 1.0]);
        yee.set_cell_colors(Some(&vec![magenta; n]));
        assert!(yee.uses_cell_colors());
        yee.render_to_target(&stream, &target).unwrap();
        let yee_img_colors = target.read_to_cpu(&stream).unwrap().await.unwrap();
        let magenta_px = yee_img_colors
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] as i32 > p[1] as i32 + 40 && p[2] as i32 > p[1] as i32 + 40)
            .count();
        assert!(magenta_px > 500, "cell colours must show: {magenta_px} magenta pixels");
        // A wrong-length buffer is ignored rather than misindexed.
        yee.set_cell_colors(Some(&[magenta; 3]));
        assert!(!yee.uses_cell_colors());
        yee.render_to_target(&stream, &target).unwrap();
        let yee_img_restored = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_eq!(yee_img_nolines.pixels, yee_img_restored.pixels);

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

/// Entry and exit distances of a ray through an axis-aligned box.
fn ray_box(o: Vector3<f32>, d: Vector3<f32>, lo: Vector3<f32>, hi: Vector3<f32>) -> (f32, f32) {
    let (mut t0, mut t1) = (f32::NEG_INFINITY, f32::INFINITY);
    for a in 0..3 {
        let (a0, a1) = ((lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]);
        t0 = t0.max(a0.min(a1));
        t1 = t1.min(a0.max(a1));
    }
    (t0, t1)
}

#[test]
fn gizmos_depth_test_against_raymarched_csg() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("gizmo_depth_test"));
        let device = stream.device().clone();
        let queue = stream.queue().clone();

        // One opaque conductor cube, 10 mm on a side, in a 20 mm box.
        let mut scene = GeometryScene::new();
        let pec = scene.add_material(Material::pec()).unwrap();
        let (lo, hi) = (Vector3::new(5e-3f32, 5e-3, 5e-3), Vector3::new(15e-3f32, 15e-3, 15e-3));
        scene.add(Primitive::cuboid([5e-3, 5e-3, 5e-3], [15e-3, 15e-3, 15e-3]), pec);
        let (bmin, bmax) = (Vector3::new(0.0f32, 0.0, 0.0), Vector3::new(20e-3f32, 20e-3, 20e-3));

        let (w, h) = (160u32, 120u32);
        let target = RenderTarget::rgba8(&ctx, w, h).unwrap();
        let format = target.format();
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gizmo_test:depth"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VIEW_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&Default::default());

        let mut csg = CsgGeomLayer::default();
        csg.set_scene(&scene, bmin, bmax, true);
        let aspect = w as f32 / h as f32;
        let view = csg.physical_view(aspect);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w as f32, h as f32));

        // Both dots sit on rays that hit the cube: the red one halfway to the surface (in front),
        // the green one beyond the cube's far side (hidden).
        let hit = |px: egui::Pos2| {
            let (o, d) = view.ray_at(rect, px);
            let (t0, t1) = ray_box(o, d, lo, hi);
            assert!(t0 < t1, "test ray must hit the cube");
            (o, d, t0, t1)
        };
        let (o, d, t0, _) = hit(egui::pos2(70.0, 60.0));
        let red_p = o + d * (0.5 * t0);
        let (o, d, _, t1) = hit(egui::pos2(90.0, 60.0));
        let green_p = o + d * (t1 + 2e-3);
        let red = [1.0, 0.0, 0.0, 1.0];
        let green = [0.0, 1.0, 0.0, 1.0];
        let mut gizmos = GizmoList::default();
        gizmos.cross(red_p, 0.0, red, 9.0);
        gizmos.cross(green_p, 0.0, green, 9.0);

        let mut lines = ShaderGizmoLines::new(device.clone(), format);
        let mut render = |style: GizmoStyle| {
            let draw = csg.prepare_draw_depth(&device, &queue, format, aspect).unwrap();
            lines.prepare(&queue, &view, [w, h], &gizmos.segments, style);
            stream.with_encoder(|enc| {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("gizmo_test:pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target.view(),
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                draw.draw(&mut rp);
                lines.draw(&mut rp);
            });
        };
        let pixel = |img: &[u8], p: Vector3<f32>| {
            let s = view.project_to_rect(rect, p).unwrap();
            let i = ((s.y as u32 * w + s.x as u32) * 4) as usize;
            [img[i], img[i + 1], img[i + 2]]
        };

        render(GizmoStyle { xray_alpha: 0.0, ..Default::default() });
        let no_xray = target.read_to_cpu(&stream).unwrap().await.unwrap().pixels;
        render(GizmoStyle { xray_alpha: 0.5, ..Default::default() });
        let xray = target.read_to_cpu(&stream).unwrap().await.unwrap().pixels;

        // In front of the cube: drawn at full strength either way.
        for img in [&no_xray, &xray] {
            let [r, g, b] = pixel(img, red_p);
            assert!(r > 240 && g < 16 && b < 16, "visible gizmo: {:?}", [r, g, b]);
        }
        // Behind it: occluded without X-ray (the cube's own colour), dimmed green with it.
        let hidden = pixel(&no_xray, green_p);
        let ghost = pixel(&xray, green_p);
        assert!(hidden[1] < 250, "occluded gizmo must not be fully drawn: {hidden:?}");
        assert!(
            ghost[1] as i32 > hidden[1] as i32 + 40 && ghost[1] < 250,
            "X-ray gizmo must be dimmed but visible: {hidden:?} -> {ghost:?}"
        );
        // The raymarched cube is unchanged by the depth pipeline away from the gizmos.
        let away = ((10 * w + 10) * 4) as usize;
        assert_eq!(no_xray[away..away + 4], xray[away..away + 4]);
    });
}
