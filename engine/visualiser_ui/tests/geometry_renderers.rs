//! Headless GPU integration tests for `CsgGeomLayer` (hybrid analytical CSG rasterizer) and
//! `YeeGridLayer` (non-uniform rectilinear Yee-grid 3D DDA raystepping).

use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, Material, MeshReport, Mesher, RenderTarget, Shape,
};
use gpu_common::{primitives::Axis3D, tests::get_test_context};
use visualiser_ui::{
    gizmos::{GizmoList, GizmoStyle, ShaderGizmoLines},
    layers::{CsgGeomLayer, YeeGridLayer, pack_rgba8},
    scene_pack::{OP_FLAG_HIDDEN, OP_FLAG_HIGHLIGHT, grid_bounds_f32, pack_materials},
    shaders::VIEW_DEPTH_FORMAT,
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

fn build_sample_rf_scene() -> (ContinuousScene, DiscreteScene, MeshReport) {
    let mut scene = ContinuousScene::new();

    // 16 mm x 16 mm x 2 mm FR-4 substrate
    let substrate = scene.add(
        Material::fr4(),
        Shape::cuboid([0.0, 0.0, 0.0], [16e-3, 16e-3, 2e-3]),
    );
    scene.label(substrate, "substrate");
    // Cylindrical copper via passing through substrate
    scene.add(
        Material::copper(),
        Shape::cylinder(Axis3D::Z, [4e-3, 8e-3, 1e-3], 1.2e-3, 2.4e-3),
    );
    // 2D PEC patch on top with an inset slot removed from PEC only
    scene.add(
        Material::pec(),
        Shape::sheet_xy(2e-3, (6e-3, 14e-3), (4e-3, 12e-3)),
    );
    scene.remove_from(
        Material::pec(),
        Shape::cuboid([9e-3, 4e-3, 1.5e-3], [11e-3, 7e-3, 2.5e-3]),
    );

    let (discrete, report) = Mesher::new(12e9)
        .cells_per_wavelength(12.0)
        .max_ratio(1.25)
        .padding(2e-3)
        .min_cells(substrate, Axis3D::Z, 4)
        .mesh(&scene)
        .unwrap();
    (scene, discrete, report)
}

#[test]
fn gpu_csg_raster_and_yee_dda_render_cleanly_on_gpu() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("geom_render_test"));
        let (scene, discrete, report) = build_sample_rf_scene();

        let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
        let bg = [0.04, 0.05, 0.08, 1.0];
        let bg_u8 = [10, 13, 20];

        let (bmin, bmax) = grid_bounds_f32(&report);

        // 1. Hybrid analytical CSG rasterizer
        let mut csg = CsgGeomLayer::default();
        csg.clear_color = Some(bg);
        csg.background = bg;
        csg.set_scene(&scene, bmin, bmax, true);
        csg.render_to_target(&stream, &target).unwrap();
        let csg_img_a = target.read_to_cpu(&stream).unwrap().await.unwrap();
        let csg_lit = non_background_pixels(&csg_img_a.pixels, bg_u8);
        assert!(
            csg_lit > 1000,
            "Expected CSG rasterizer to illuminate > 1000 pixels, got {csg_lit}"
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
        csg.set_op_overrides(&[
            (1.0, OP_FLAG_HIDDEN, [0.0; 4]),
            (1.0, OP_FLAG_HIGHLIGHT, [0.0; 4]),
            (1.0, 0, [0.0; 4]),
            (1.0, 0, [0.0; 4]),
        ]);
        csg.render_to_target(&stream, &target).unwrap();
        let csg_img_hidden = target.read_to_cpu(&stream).unwrap().await.unwrap();
        assert_ne!(
            csg_img_opaque.pixels, csg_img_hidden.pixels,
            "Hiding/highlighting CSG ops must alter rendered pixels"
        );

        // Highlighting the Subtract op (#3, inset slot cutter) renders the coral ghost cutter
        csg.set_op_overrides(&[
            (1.0, 0, [0.0; 4]),
            (1.0, 0, [0.0; 4]),
            (1.0, 0, [0.0; 4]),
            (1.0, OP_FLAG_HIGHLIGHT, [0.0; 4]),
        ]);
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
        yee.set_mesh(&scene, &discrete, &report, true);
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
        let n = report.cell_materials.len();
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
        assert!(
            magenta_px > 500,
            "cell colours must show: {magenta_px} magenta pixels"
        );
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
fn gpu_gizmos_depth_test_against_csg_raster() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("gizmo_depth_test"));
        let device = stream.device().clone();
        let queue = stream.queue().clone();

        // One opaque conductor cube, 10 mm on a side, in a 20 mm box.
        let mut scene = ContinuousScene::new();
        let (lo, hi) = (
            Vector3::new(5e-3f32, 5e-3, 5e-3),
            Vector3::new(15e-3f32, 15e-3, 15e-3),
        );
        scene.add(
            Material::pec(),
            Shape::cuboid([5e-3, 5e-3, 5e-3], [15e-3, 15e-3, 15e-3]),
        );
        let (bmin, bmax) = (
            Vector3::new(0.0f32, 0.0, 0.0),
            Vector3::new(20e-3f32, 20e-3, 20e-3),
        );

        let (w, h) = (160u32, 120u32);
        let target = RenderTarget::rgba8(&ctx, w, h).unwrap();
        let format = target.format();
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gizmo_test:depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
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
            let draw = csg
                .prepare_draw_depth(&device, &queue, format, aspect)
                .unwrap();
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

        render(GizmoStyle {
            xray_alpha: 0.0,
            ..Default::default()
        });
        let no_xray = target.read_to_cpu(&stream).unwrap().await.unwrap().pixels;
        render(GizmoStyle {
            xray_alpha: 0.5,
            ..Default::default()
        });
        let xray = target.read_to_cpu(&stream).unwrap().await.unwrap().pixels;

        // In front of the cube: drawn at full strength either way.
        for img in [&no_xray, &xray] {
            let [r, g, b] = pixel(img, red_p);
            assert!(
                r > 240 && g < 16 && b < 16,
                "visible gizmo: {:?}",
                [r, g, b]
            );
        }
        // Behind it: occluded without X-ray (the cube's own colour), dimmed green with it.
        let hidden = pixel(&no_xray, green_p);
        let ghost = pixel(&xray, green_p);
        assert!(
            hidden[1] < 250,
            "occluded gizmo must not be fully drawn: {hidden:?}"
        );
        assert!(
            ghost[1] as i32 > hidden[1] as i32 + 40 && ghost[1] < 250,
            "X-ray gizmo must be dimmed but visible: {hidden:?} -> {ghost:?}"
        );
        // The rasterized cube is unchanged by the depth pipeline away from the gizmos.
        let away = ((10 * w + 10) * 4) as usize;
        assert_eq!(no_xray[away..away + 4], xray[away..away + 4]);
    });
}

/// Regression test for coplanar `Subtract` cutouts (e.g. via antipads and trace clearances
/// sharing exact top/bottom Z bounds with a copper ground plane).
#[test]
fn gpu_csg_coplanar_antipad_and_trace_cutouts_carve_plane() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("csg_coplanar_cutout_test"));

        // 10 mm x 10 mm x 0.2 mm copper plane at z in [0.9, 1.1] mm, with:
        // - a coplanar cylindrical antipad at center (5 mm, 5 mm), r = 1.5 mm
        // - a coplanar cuboid clearance slot at x in [1.0, 3.0] mm, y in [4.0, 6.0] mm
        // Both subtractions have identical Z bounds [0.9, 1.1] mm as the plane.
        let mut scene = ContinuousScene::new();
        scene.add(
            Material::copper(),
            Shape::cuboid([0.0, 0.0, 0.9e-3], [10e-3, 10e-3, 1.1e-3]),
        );
        scene.remove_from(
            Material::copper(),
            Shape::cylinder(Axis3D::Z, [5e-3, 5e-3, 1.0e-3], 1.5e-3, 0.2e-3),
        );
        scene.remove_from(
            Material::copper(),
            Shape::cuboid([1e-3, 4e-3, 0.9e-3], [3e-3, 6e-3, 1.1e-3]),
        );

        let bmin = Vector3::new(0.0f32, 0.0, 0.0);
        let bmax = Vector3::new(10e-3f32, 10e-3, 2e-3);

        let (w, h) = (160u32, 160u32);
        let target = RenderTarget::rgba8(&ctx, w, h).unwrap();
        let bg = [0.02, 0.03, 0.05, 1.0];
        let bg_u8 = [5u8, 8, 13];

        let mut csg = CsgGeomLayer::default();
        csg.clear_color = Some(bg);
        csg.background = bg;
        csg.set_scene(&scene, bmin, bmax, true);
        // Look down at the plane from above (keeping the fitted camera distance).
        csg.camera.yaw = 0.0;
        csg.camera.pitch = 1.1;

        csg.render_to_target(&stream, &target).unwrap();
        let img = target.read_to_cpu(&stream).unwrap().await.unwrap();

        let aspect = w as f32 / h as f32;
        let view = csg.physical_view(aspect);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w as f32, h as f32));
        let sample = |p: Vector3<f32>| {
            let s = view.project_to_rect(rect, p).expect("point projects onto view");
            let x = (s.x.round() as u32).min(w - 1);
            let y = (s.y.round() as u32).min(h - 1);
            let i = ((y * w + x) * 4) as usize;
            [img.pixels[i], img.pixels[i + 1], img.pixels[i + 2]]
        };
        let is_bg = |px: [u8; 3]| {
            (px[0] as i32 - bg_u8[0] as i32).abs() <= 8
                && (px[1] as i32 - bg_u8[1] as i32).abs() <= 8
                && (px[2] as i32 - bg_u8[2] as i32).abs() <= 8
        };

        // Inside the coplanar cylindrical antipad: must be carved open to background.
        let antipad_px = sample(Vector3::new(5e-3, 5e-3, 1.1e-3));
        assert!(
            is_bg(antipad_px),
            "Coplanar cylindrical antipad center must show background {bg_u8:?}, got {antipad_px:?}"
        );

        // Inside the coplanar cuboid clearance slot: must be carved open to background.
        let slot_px = sample(Vector3::new(2e-3, 5e-3, 1.1e-3));
        assert!(
            is_bg(slot_px),
            "Coplanar cuboid clearance center must show background {bg_u8:?}, got {slot_px:?}"
        );

        // On the uncut copper plane away from cutouts: must show warm copper (not background).
        let plane_px = sample(Vector3::new(8e-3, 8e-3, 1.1e-3));
        assert!(
            !is_bg(plane_px) && plane_px[0] > 40 && plane_px[0] > plane_px[2] + 25,
            "Uncut copper plane must be rendered, got {plane_px:?}"
        );
    });
}

/// The scene viewport's stack: the declared geometry and its mesh under the fields, gizmos over
/// them, all in metres on a graded grid.
#[test]
fn gpu_composer_stacks_geometry_mesh_and_gizmos_in_metres() {
    use ec_fdtd_3d::SourceSpec;
    use visualiser_ui::{
        frame::WorldFrame,
        layers::{SceneComposer, SceneLayer},
    };

    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("composer_geometry_test"));
        let (scene, discrete, report) = build_sample_rf_scene();
        let mut sim = discrete.clone().bake_simulation(stream).unwrap();
        let n = sim.size();
        sim.add_source(SourceSpec::new(
            "src",
            Vector3::new(n.x as u32 / 2, n.y as u32 / 2, n.z as u32 / 2),
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            1.0,
        ))
        .unwrap();
        for _ in 0..6 {
            sim.step();
        }

        let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
        let mut composer = SceneComposer::with_geometry();
        composer.frame = WorldFrame::metres(&sim.field_data());
        composer.fit_camera_to_grid(n);
        composer.set_geometry(Some((&scene, &discrete, &report)));
        let bg = [5, 8, 15];

        // Analytical geometry is shown by default, the mesh hidden. With both hidden, only the
        // fields draw.
        for layer in &mut composer.layers {
            match layer {
                SceneLayer::Geometry(l) => {
                    assert!(l.visible);
                    l.visible = false;
                }
                SceneLayer::Mesh(l) => assert!(!l.visible),
                _ => {}
            }
        }
        sim.render(&mut composer, &target).unwrap();
        let fields = non_background_pixels(&target.read_to_cpu(&sim.stream()).unwrap().await.unwrap().pixels, bg);

        let (lo, hi) = grid_bounds_f32(&report);
        let mut gizmos = GizmoList::default();
        gizmos.aabb(lo, hi, [1.0, 1.0, 0.0, 1.0], 2.0);
        for layer in &mut composer.layers {
            match layer {
                SceneLayer::Geometry(l) => l.visible = true,
                SceneLayer::Mesh(l) => l.visible = true,
                SceneLayer::Gizmos(l) => l.segments = gizmos.segments.clone(),
                _ => {}
            }
        }
        sim.render(&mut composer, &target).unwrap();
        let img = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();
        let all = non_background_pixels(&img.pixels, bg);
        assert!(all > fields + 2000, "geometry adds pixels: {all} vs fields {fields}");
        let yellow = img
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] > 200 && p[1] > 200 && p[2] < 80)
            .count();
        assert!(yellow > 50, "the domain box gizmo draws: {yellow}");

        // Cleared, the geometry layers draw nothing again.
        composer.set_geometry(None);
        sim.render(&mut composer, &target).unwrap();
        let cleared = non_background_pixels(&target.read_to_cpu(&sim.stream()).unwrap().await.unwrap().pixels, bg);
        assert!(cleared <= fields + 50, "{cleared} vs {fields}");
    });
}
