//! Headless GPU compositing tests for the Photoshop-style `FieldRenderShader` layer stack
//! (`VolumeLayer`, `Slice3DLayer`, `Lobe3DLayer`, `OverlayLayer`, and `SceneComposer`).

use cgmath::Vector3;
use ec_fdtd_3d::{PecSheet, RenderTarget, DiscreteScene, SourceSpec};
use gpu_common::{primitives::Axis3D, tests::get_test_context};
use visualiser_ui::{
    camera::Camera3D,
    layers::{Lobe3DLayer, OverlayLayer, SceneComposer, SceneLayer, Slice3DLayer, VolumeLayer},
    overlays::{OverlayVisibility, SceneOverlay},
    report::RadiationPattern3D,
};

fn synthetic_pattern() -> RadiationPattern3D {
    let n_theta = 19;
    let n_phi = 37;
    let theta_rad: Vec<f64> = (0..n_theta)
        .map(|it| std::f64::consts::PI * (it as f64) / ((n_theta - 1) as f64))
        .collect();
    let phi_rad: Vec<f64> = (0..n_phi)
        .map(|ip| 2.0 * std::f64::consts::PI * (ip as f64) / ((n_phi - 1) as f64))
        .collect();
    let mut directivity_dbi = Vec::with_capacity(n_theta * n_phi);
    for &th in &theta_rad {
        let gain = (th.cos().max(0.0)).powi(2).max(1e-3);
        let dbi = 7.0 + 10.0 * gain.log10();
        for _ in &phi_rad {
            directivity_dbi.push(dbi);
        }
    }
    RadiationPattern3D {
        title: "Test Patch Lobe".to_owned(),
        freq_hz: 10.0e9,
        n_theta,
        n_phi,
        theta_rad,
        phi_rad,
        directivity_dbi,
        radiated_power_w: 1.0e-3,
        origin: None,
    }
}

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
fn gpu_sequential_layers_compose_headlessly_via_simulation_render() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("layers_seq_test"));

        let mut setup =
            DiscreteScene::uniform(Vector3::new(16, 16, 12),
                Vector3::new(1e-3, 1e-3, 1e-3)).unwrap();
        setup.add_pec_sheet(PecSheet::xy(4, 4..12, 4..12)).unwrap();
        let mut sim = setup.bake_simulation(stream).unwrap();
        let _src = sim
            .add_source(SourceSpec::new(
                "src",
                Vector3::new(8, 8, 6),
                Vector3::new(1, 1, 1),
                Axis3D::Z,
                1.0,
            ))
            .unwrap();
        for _ in 0..8 {
            sim.step();
        }

        let target = RenderTarget::rgba8(&ctx, 192, 144).unwrap();
        let camera = Camera3D::fit_to_grid(sim.size());

        let mut volume = VolumeLayer::default();
        volume.visible = true;
        volume.opacity = 1.0;
        volume.clear_color = Some([0.02, 0.03, 0.06, 1.0]);
        volume.camera = camera;

        let mut slice = Slice3DLayer::default();
        slice.visible = true;
        slice.opacity = 0.65;
        slice.clear_color = None;
        slice.camera = camera;
        slice.slice_axis = Axis3D::Z;
        slice.slice_index = 6;

        let mut lobe = Lobe3DLayer::default();
        lobe.visible = true;
        lobe.opacity = 0.60;
        lobe.clear_color = None;
        lobe.camera = camera;
        lobe.set_pattern(Some(synthetic_pattern()));

        let mut overlay = OverlayLayer::default();
        overlay.visible = true;
        overlay.opacity = 1.0;
        overlay.clear_color = None;
        overlay.camera = camera;
        overlay.scene_overlay = Some(SceneOverlay::from_simulation(&sim));
        overlay.visibility = OverlayVisibility::default();
        overlay.lobe_colorbar = lobe.colorbar_range();

        // Sequential Simulation::render calls compositing in painter's order without any window!
        sim.render(&mut volume, &target).unwrap();
        sim.render(&mut slice, &target).unwrap();
        sim.render(&mut lobe, &target).unwrap();
        sim.render(&mut overlay, &target).unwrap();

        let img = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();
        assert_eq!(img.width, 192);
        assert_eq!(img.height, 144);
        let lit = non_background_pixels(&img.pixels, [5, 8, 15]);
        assert!(
            lit > 200,
            "expected composited 4-layer image to have >200 non-background pixels, got {lit}"
        );
    });
}

#[test]
fn gpu_scene_composer_supports_layer_reordering_and_headless_render() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("composer_test"));

        let setup =
            DiscreteScene::uniform(Vector3::new(14, 14, 12),
                Vector3::new(1e-3, 1e-3, 1e-3)).unwrap();
        let mut sim = setup.bake_simulation(stream).unwrap();
        let _src = sim
            .add_source(SourceSpec::new(
                "src",
                Vector3::new(7, 7, 6),
                Vector3::new(1, 1, 1),
                Axis3D::Z,
                1.0,
            ))
            .unwrap();
        for _ in 0..6 {
            sim.step();
        }

        let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
        let mut composer = SceneComposer::default_3d();
        composer.fit_camera_to_grid(sim.size());
        composer.set_scene_overlay(Some(SceneOverlay::from_simulation(&sim)), OverlayVisibility::default());
        composer.set_radiation_pattern(Some(synthetic_pattern()));
        if let SceneLayer::Slice3D(s) = &mut composer.layers[1] {
            s.visible = true;
        }

        sim.render(&mut composer, &target).unwrap();
        let img1 = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();
        assert!(non_background_pixels(&img1.pixels, [5, 8, 15]) > 150);

        // Reorder: move Lobe3D (index 2) down below Volume (index 0) and render again.
        assert_eq!(composer.move_layer_down(2), Some(1));
        assert_eq!(composer.move_layer_down(1), Some(0));
        assert!(matches!(composer.layers[0], SceneLayer::Lobe3D(_)));

        sim.render(&mut composer, &target).unwrap();
        let img2 = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();
        assert!(non_background_pixels(&img2.pixels, [5, 8, 15]) > 150);
    });
}

/// On a uniform grid of cubic cells the metres frame is the cell frame scaled, so the composed
/// field image must not change.
#[test]
fn gpu_metres_frame_matches_cells_on_a_uniform_grid() {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("frame_test"));
        let mut setup =
            DiscreteScene::uniform(Vector3::new(16, 12, 10), Vector3::new(2e-3, 2e-3, 2e-3))
                .unwrap();
        setup.add_pec_sheet(PecSheet::xy(4, 3..13, 3..9)).unwrap();
        let mut sim = setup.bake_simulation(stream).unwrap();
        sim.add_source(SourceSpec::new(
            "src",
            Vector3::new(8, 6, 5),
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            1.0,
        ))
        .unwrap();
        for _ in 0..10 {
            sim.step();
        }

        let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
        let render = |frame: visualiser_ui::frame::WorldFrame| {
            let mut composer = SceneComposer::default_3d();
            composer.frame = frame;
            composer.fit_camera_to_grid(sim.size());
            composer.set_scene_overlay(
                Some(SceneOverlay::from_simulation(&sim)),
                OverlayVisibility::default(),
            );
            if let SceneLayer::Slice3D(s) = &mut composer.layers[1] {
                s.visible = true;
            }
            sim.render(&mut composer, &target).unwrap();
            target.read_to_cpu(&sim.stream()).unwrap()
        };
        let cells = render(visualiser_ui::frame::WorldFrame::Cells).await.unwrap();
        let metres = render(visualiser_ui::frame::WorldFrame::metres(&sim.field_data()))
            .await
            .unwrap();
        assert!(non_background_pixels(&cells.pixels, [5, 8, 15]) > 150);
        let differing = cells
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(metres.pixels.as_chunks::<4>().0)
            .filter(|(a, b)| a.iter().zip(b.iter()).any(|(x, y)| (*x as i32 - *y as i32).abs() > 24))
            .count();
        // Labels and box edges may shift by a pixel; the fields must not.
        assert!(
            differing * 100 < cells.pixels.len() / 4,
            "{differing} of {} pixels differ between the cell and metres frames",
            cells.pixels.len() / 4
        );
    });
}

/// The light viewport palette reaches the scene clear and the slice shader: with no field, a
/// solid slice over the light background has no dark pixels (the old hard-coded neutral was
/// near black), and the slice plane is the palette's neutral colour.
#[test]
fn gpu_light_viewport_palette_reaches_the_background_and_slice() {
    use visualiser_ui::ui::ViewportPalette;
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let stream = ctx.stream(Some("light_viewport_test"));
        let setup =
            DiscreteScene::uniform(Vector3::new(12, 12, 12), Vector3::new(1e-3, 1e-3, 1e-3))
                .unwrap();
        let sim = setup.bake_simulation(stream).unwrap();

        let target = RenderTarget::rgba8(&ctx, 160, 120).unwrap();
        let mut composer = SceneComposer::default_3d();
        composer.set_viewport(&ViewportPalette::LIGHT);
        composer.fit_camera_to_grid(sim.size());
        for layer in &mut composer.layers {
            match layer {
                SceneLayer::Slice3D(s) => {
                    s.visible = true;
                    s.opacity = 1.0;
                    s.xray_transparency = false;
                }
                SceneLayer::Overlay(o) => o.visible = false,
                _ => {}
            }
        }

        sim.render(&mut composer, &target).unwrap();
        let img = target.read_to_cpu(&sim.stream()).unwrap().await.unwrap();
        let to_u8 = |c: [f32; 4]| c.map(|v| (v * 255.0).round() as i32);
        let near = |px: &[u8], c: [i32; 4]| (0..3).all(|i| (px[i] as i32 - c[i]).abs() <= 3);

        let bg = to_u8(ViewportPalette::LIGHT.background);
        let corner = &img.pixels[..4];
        assert!(
            near(corner, bg),
            "corner {corner:?} is not the light background"
        );
        let darkest = img
            .pixels
            .as_chunks::<4>().0.iter()
            .map(|px| px[..3].iter().copied().max().unwrap())
            .min()
            .unwrap();
        assert!(
            darkest >= 150,
            "a pixel is too dark for the light viewport: {darkest}"
        );
        let neutral = to_u8(ViewportPalette::LIGHT.slice_neutral);
        let on_slice = img
            .pixels
            .as_chunks::<4>().0.iter()
            .filter(|px| near(&px[..], neutral))
            .count();
        assert!(
            on_slice > 500,
            "only {on_slice} pixels show the slice's light neutral"
        );
    });
}
