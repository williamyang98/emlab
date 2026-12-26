#![cfg(feature = "ui")]
//! The 3D preview widget, rendered headlessly on the GPU: what it draws where, how the camera
//! moves, and that an unchanged view isn't rendered again.

use cgmath::Vector3;
use egui_kittest::{Harness, kittest::Queryable as _};
use via_design::{
    FeedEnd, ReturnViaRing, RingAngles, ViaConfig,
    preview3d::{self, OrbitCamera, PreviewView, Via3dPreview},
};

const SIZE: egui::Vec2 = egui::vec2(480.0, 320.0);

fn render_state() -> egui_wgpu::RenderState {
    let rs = visualiser_ui::kittest::shared_render_state();
    preview3d::install(&rs);
    rs
}

struct State {
    widget: Via3dPreview,
    config: ViaConfig,
}

fn harness(
    rs: Option<&egui_wgpu::RenderState>,
    config: ViaConfig,
    view: PreviewView,
) -> Harness<'static, State> {
    let mut widget = Via3dPreview::new();
    widget.camera = OrbitCamera::view(view);
    let mut builder = Harness::builder()
        .with_size(SIZE + egui::vec2(16.0, 16.0))
        .with_pixels_per_point(1.0)
        .with_context_setup(visualiser_ui::ui::theme::install);
    if let Some(rs) = rs {
        builder = builder.renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs.clone()));
    }
    let mut h = builder.build_ui_state(
        |ui, s: &mut State| {
            s.widget.set_config(&s.config);
            s.widget.show(ui, SIZE, pcb_stackup::LengthUnit::Mm);
        },
        State { widget, config },
    );
    h.run();
    h
}

/// Where a real point of the board (metres) was drawn.
fn screen_of(h: &Harness<'_, State>, x: f64, y: f64, z: f64) -> (u32, u32) {
    let w = &h.state().widget;
    let z = w.preview().unwrap().z_map.map(z);
    let p = w.project(Vector3::new(x, y, z)).unwrap();
    (p.x.round() as u32, p.y.round() as u32)
}

#[test]
fn gpu_the_barrel_and_a_misplaced_return_via_are_drawn_where_they_are() {
    let rs = render_state();
    // A through-hole ring with a via at 0°, on the bottom exit trace.
    let config = ViaConfig {
        return_vias: ReturnViaRing {
            angles: RingAngles::Explicit(vec![0.0, 90.0]),
            mirror: false,
            ..ReturnViaRing::default()
        },
        ..ViaConfig::coax_4layer(0.1e-3)
    };
    let mut h = harness(Some(&rs), config.clone(), PreviewView::Front);
    let image = h.render().unwrap();
    let px = |(x, y): (u32, u32)| image.get_pixel(x, y).0;

    let (vx, vy) = config.via_centre();
    let (lo, hi) = config.barrel_z_range().unwrap();
    let mid = 0.5 * (lo + hi);
    let [r, g, b, _] = px(screen_of(&h, vx, vy, mid));
    assert!(r > 150 && r > g && g > b, "barrel is copper: {:?}", [r, g, b]);

    let ring = config.return_via_positions();
    let [r, g, b, _] = px(screen_of(&h, ring[0].0, ring[0].1, mid));
    assert!(r > 150 && f32::from(r) > 1.8 * f32::from(g), "misplaced via is red: {:?}", [r, g, b]);
    let [r, g, b, _] = px(screen_of(&h, ring[1].0, ring[1].1, mid));
    assert!(f32::from(r) < 1.6 * f32::from(g), "the other via isn't: {:?}", [r, g, b]);

    // Far above the board: the background.
    let bg = px(screen_of(&h, vx, vy, hi + 20e-3));
    assert!(bg[0] < 40 && bg[1] < 40 && bg[2] < 40, "background {bg:?}");

    // The ring's label says what is wrong.
    let labels = h.state().widget.drawn_labels();
    assert!(labels.iter().any(|l| l == "1 of 2 return vias misplaced"), "{labels:?}");
    assert!(labels.iter().any(|l| l == "P1"), "{labels:?}");
}

#[test]
fn gpu_the_entry_trace_shows_through_the_board_from_below() {
    let rs = render_state();
    let config = ViaConfig::coax_4layer(0.1e-3);
    let mut widget_view = OrbitCamera::view(PreviewView::Iso);
    widget_view.pitch = -widget_view.pitch;
    let mut h = harness(Some(&rs), config.clone(), PreviewView::Iso);
    h.state_mut().widget.camera = widget_view;
    h.run();
    let image = h.render().unwrap();
    // Halfway along the entry trace on the top layer, seen through every layer below it.
    // Compare directly against the empty board right beside the trace so the check is independent
    // of the active PCB colour theme (KiCad red trace through green/blue planes & dielectric).
    let x = 0.5 * (config.port1_x_m() + config.via_centre().0);
    let y = config.via_centre().1;
    let z = config.feed(FeedEnd::Entry).unwrap().z_m;
    let on_px = screen_of(&h, x, y, z);
    let off_px = screen_of(&h, x, y + 1.5e-3, z);
    let [r, g, b, _] = image.get_pixel(on_px.0, on_px.1).0;
    let [or, og, ob, _] = image.get_pixel(off_px.0, off_px.1).0;
    assert!(
        r > or.saturating_add(15),
        "entry trace should shine through the dielectric from below: on={:?}, off={:?}",
        [r, g, b],
        [or, og, ob]
    );
}

#[test]
fn dragging_orbits_and_the_buttons_snap_to_the_views() {
    let mut h = harness(None, ViaConfig::coax_4layer(0.1e-3), PreviewView::Iso);
    let before = h.state().widget.camera;
    let centre = egui::pos2(8.0 + 0.5 * SIZE.x, 8.0 + 0.5 * SIZE.y);
    h.drag_at(centre);
    h.run();
    h.hover_at(centre + egui::vec2(60.0, 25.0));
    h.run();
    h.drop_at(centre + egui::vec2(60.0, 25.0));
    h.run();
    let after = h.state().widget.camera;
    assert!(after.yaw < before.yaw && after.pitch > before.pitch, "{before:?} -> {after:?}");

    for view in PreviewView::ALL {
        h.get_by_label(view.label()).click();
        h.run();
        let (now, want) = (h.state().widget.camera, OrbitCamera::view(view));
        assert_eq!((now.yaw, now.pitch), (want.yaw, want.pitch), "{view:?}");
    }
}

#[test]
fn gpu_an_unchanged_view_is_not_rendered_again() {
    let rs = render_state();
    let mut h = harness(Some(&rs), ViaConfig::coax_4layer(0.1e-3), PreviewView::Iso);
    let id = h.state().widget.id();
    h.render().unwrap();
    h.render().unwrap();
    assert_eq!(preview3d::render_count(&rs, id), Some(1));

    h.state_mut().widget.camera.yaw += 0.2;
    h.run();
    h.render().unwrap();
    assert_eq!(preview3d::render_count(&rs, id), Some(2));

    // Every preset draws, each once.
    let presets = ViaConfig::presets();
    for (k, (name, config)) in presets.iter().enumerate() {
        h.state_mut().config = config.clone();
        h.run();
        assert!(h.state().widget.preview().is_ok(), "{name}");
        h.render().unwrap();
        assert_eq!(preview3d::render_count(&rs, id), Some(3 + k as u64), "{name}");
    }
    preview3d::forget(&rs, id);
    assert_eq!(preview3d::render_count(&rs, id), None);
}

#[test]
fn gpu_opacity_settings_rerender_without_rebuilding_and_zero_hides_the_dielectric() {
    let rs = render_state();
    let config = ViaConfig::coax_4layer(0.1e-3);
    let mut h = harness(Some(&rs), config.clone(), PreviewView::Front);
    h.state_mut().widget.settings = via_design::preview3d::PreviewSettings::bare();
    h.run();
    let id = h.state().widget.id();
    // Halfway between the barrel and the board's end, inside the core.
    let (vx, vy) = config.via_centre();
    let (lo, hi) = config.barrel_z_range().unwrap();
    let at = screen_of(&h, 0.5 * vx, vy, 0.5 * (lo + hi));
    let core = h.render().unwrap().get_pixel(at.0, at.1).0;
    let renders = preview3d::render_count(&rs, id).unwrap();

    h.state_mut().widget.settings.dielectric_opacity = 0.0;
    h.state_mut().widget.settings.see_through_copper = false;
    h.run();
    let bare = h.render().unwrap().get_pixel(at.0, at.1).0;
    assert_eq!(preview3d::render_count(&rs, id), Some(renders + 1), "one render, no rebuild");
    assert!(core[1] > bare[1] + 20, "the dielectric's green is gone: {core:?} -> {bare:?}");

    h.state_mut().widget.settings.dielectric_opacity = 1.0;
    h.run();
    let solid = h.render().unwrap().get_pixel(at.0, at.1).0;
    assert!(solid[1] > core[1], "solid is greener than see-through: {core:?} -> {solid:?}");
}

#[test]
fn looking_along_an_axis_draws_the_dimensions_round_the_picture() {
    let config = ViaConfig::through_hole_4layer_default();
    let mut h = harness(None, config, PreviewView::Top);
    let has = |h: &Harness<'_, State>, s: &str| h.state().widget.drawn_labels().iter().any(|l| l == s);
    // From above: diameters below, the trace width beside, no heights.
    for symbol in ["Dd", "Dp", "Da", "2Rc", "W0"] {
        assert!(has(&h, symbol), "{symbol} in {:?}", h.state().widget.drawn_labels());
    }
    assert!(!has(&h, "H3") && !has(&h, "T0"), "{:?}", h.state().widget.drawn_labels());

    h.state_mut().widget.settings.numeric = true;
    h.run();
    assert!(has(&h, "0.40 mm"), "barrel diameter as a length: {:?}", h.state().widget.drawn_labels());

    // From the front: the stackup chained up the side, the diameters still below, no width.
    h.state_mut().widget.settings.numeric = false;
    h.state_mut().widget.camera = OrbitCamera::view(PreviewView::Front);
    h.run();
    for symbol in ["T0", "H1", "H3", "T6", "Dd", "2Rc"] {
        assert!(has(&h, symbol), "{symbol} in {:?}", h.state().widget.drawn_labels());
    }
    assert!(!has(&h, "W0"), "{:?}", h.state().widget.drawn_labels());

    // Turned well away from an axis: labels only.
    h.state_mut().widget.camera = OrbitCamera::view(PreviewView::Iso);
    h.run();
    assert!(!has(&h, "Dd") && !has(&h, "H3"), "{:?}", h.state().widget.drawn_labels());
    // Within the snap of Front, still a drawing.
    let mut near = OrbitCamera::view(PreviewView::Front);
    near.yaw += 10f32.to_radians();
    h.state_mut().widget.camera = near;
    h.run();
    assert!(has(&h, "H3"), "{:?}", h.state().widget.drawn_labels());

    // The whole board from the side fills its picture, narrow as it is.
    h.state_mut().widget.set_focus(via_design::preview3d::Focus::All);
    h.state_mut().widget.camera = OrbitCamera::view(PreviewView::Side);
    h.run();
    h.run();
    let w = &h.state().widget;
    let b = w.preview().unwrap().bounds;
    let ys: Vec<f32> = [b.min.z, b.max.z].iter().map(|&z| w.project(Vector3::new(b.min.x, b.min.y, z)).unwrap().y).collect();
    let tall = (ys[0] - ys[1]).abs();
    assert!(tall > 0.35 * SIZE.y, "board drawn {tall} px tall of {}", SIZE.y);
}

struct Editing {
    widget: Via3dPreview,
    config: ViaConfig,
    changes: usize,
}

#[test]
fn dragging_a_return_via_looks_down_moves_it_round_the_ring_and_turns_back() {
    let config = ViaConfig::through_hole_4layer_default();
    let before = config.return_via_angles_deg().unwrap();
    let mut h = Harness::builder()
        .with_size(SIZE + egui::vec2(16.0, 16.0))
        .with_pixels_per_point(1.0)
        .with_context_setup(visualiser_ui::ui::theme::install)
        .build_ui_state(
            |ui, s: &mut Editing| {
                let (_, changed) = s.widget.edit(ui, &mut s.config, SIZE, pcb_stackup::LengthUnit::Mm);
                s.changes += usize::from(changed);
            },
            Editing { widget: Via3dPreview::new(), config, changes: 0 },
        );
    h.run();
    h.state_mut().widget.set_focus(via_design::preview3d::Focus::Vias);
    h.run();
    let iso = h.state().widget.camera;

    // The first return via, where it was drawn.
    let cfg = h.state().config.clone();
    let (a, _) = cfg.return_via_span_indices().unwrap();
    let z = h.state().widget.preview().unwrap().z_map.map(cfg.layer_z_spans().unwrap()[a].1);
    let (x, y) = cfg.return_via_positions()[0];
    let grab = h.state().widget.project(Vector3::new(x, y, z)).unwrap();

    h.drag_at(grab);
    h.run();
    h.hover_at(grab + egui::vec2(4.0, 4.0));
    h.run();
    assert!(h.state().widget.is_dragging_via());
    assert!(h.state().widget.camera.pitch > 1.5, "looking down: {:?}", h.state().widget.camera);
    // Round the barrel, a quarter turn anticlockwise on screen.
    let (cx, cy) = cfg.via_centre();
    let centre = h.state().widget.project(Vector3::new(cx, cy, z)).unwrap();
    let held = h.state().widget.project(Vector3::new(x, y, z)).unwrap();
    let r = held - centre;
    let to = centre + egui::vec2(r.y, -r.x);
    h.hover_at(to);
    h.run();
    h.drop_at(to);
    h.run();

    assert!(!h.state().widget.is_dragging_via());
    let now = h.state().widget.camera;
    assert_eq!((now.yaw, now.pitch), (iso.yaw, iso.pitch), "back to the view it started in");
    assert!(h.state().changes > 0);
    let after = h.state().config.return_via_angles_deg().unwrap();
    let turned = (after[0] - before[0]).rem_euclid(360.0);
    assert!((turned - 90.0).abs() < 6.0, "{before:?} -> {after:?}");
}


#[test]
fn gpu_focusing_zooms_to_a_group_and_draws_the_rest_faint() {
    let rs = render_state();
    let config = ViaConfig::through_hole_4layer_default();
    let mut h = harness(Some(&rs), config.clone(), PreviewView::Front);
    h.state_mut().widget.settings = via_design::preview3d::PreviewSettings::bare();
    h.run();
    let all_zoom = h.state().widget.camera.zoom;
    let (vx, vy) = config.via_centre();
    let (lo, hi) = config.barrel_z_range().unwrap();
    let barrel = |h: &mut Harness<'_, State>| {
        let at = screen_of(h, vx, vy, 0.5 * (lo + hi));
        h.render().unwrap().get_pixel(at.0, at.1).0
    };

    // The buttons pick the focus; the vias are much smaller than the board, so it zooms in.
    h.get_by_label("Vias").click();
    h.run();
    h.run();
    assert_eq!(h.state().widget.focus(), via_design::preview3d::Focus::Vias);
    assert!(h.state().widget.camera.zoom > 2.0 * all_zoom, "{all_zoom} -> {:?}", h.state().widget.camera);
    let solid = barrel(&mut h);
    assert!(solid[0] > 150 && solid[0] > solid[2] + 60, "barrel in focus is copper: {solid:?}");

    // Focused on the ground instead, the barrel is faint: little copper colour over the board.
    h.state_mut().widget.set_focus(via_design::preview3d::Focus::Ground);
    h.run();
    h.run();
    let faint = barrel(&mut h);
    assert!(
        i32::from(faint[0]) - i32::from(faint[2]) < i32::from(solid[0]) - i32::from(solid[2]) - 40,
        "barrel out of focus is faint: {solid:?} -> {faint:?}"
    );

    // Zooming by hand keeps the zoom until a focus is picked again.
    let centre = egui::pos2(8.0 + 0.5 * SIZE.x, 8.0 + 0.6 * SIZE.y);
    let before = h.state().widget.camera.zoom;
    h.hover_at(centre);
    h.event(egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, 120.0),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
        modifiers: egui::Modifiers::NONE,
    });
    for _ in 0..30 {
        h.step();
    }
    let held = h.state().widget.camera.zoom;
    assert!(held > 1.05 * before, "{before} -> {held}");
    h.run();
    assert_eq!(h.state().widget.camera.zoom, held);
    h.get_by_label("All").click();
    h.run();
    h.run();
    assert!((h.state().widget.camera.zoom - all_zoom).abs() < 1e-4 * all_zoom);
}

/// Every return via sits on a drawn circle, from above and at an angle, whatever its own angle.
#[test]
fn the_return_vias_are_on_a_ring_drawn_round_each_barrel() {
    use via_design::preview3d::Focus;
    let mut pair = ViaConfig::from_preset(via_design::ViaPreset::FourLayerToInnerDifferential);
    pair.return_vias.angles = RingAngles::Explicit(vec![100.0]);
    for (config, rings) in [(ViaConfig::through_hole_4layer_default(), 1), (pair, 2)] {
        let mut h = harness(None, config, PreviewView::Top);
        for (view, round) in [(PreviewView::Top, true), (PreviewView::Iso, false)] {
            h.state_mut().widget.camera = OrbitCamera::view(view);
            h.run();
            h.run();
            let w = &h.state().widget;
            let drawn = w.drawn_rings();
            assert_eq!(drawn.len(), rings);
            for ring in drawn {
                let size = egui::Rect::from_points(ring).size();
                assert_eq!((size.x / size.y - 1.0).abs() < 0.02, round, "{size:?} from {view:?}");
            }
            let preview = w.preview().unwrap();
            let is_ring = |d: &&via_design::PreviewDimension| d.dimension == via_design::Dimension::RingDiameter;
            let z = preview.dimensions.iter().find(is_ring).unwrap().from.z;
            for (x, y) in h.state().config.return_via_positions() {
                let via = w.project(Vector3::new(x, y, z)).unwrap();
                let points = drawn.iter().flatten();
                let off = points.map(|p| p.distance(via)).fold(f32::INFINITY, f32::min);
                assert!(off < 4.0, "a return via {off} px off its ring from {view:?}");
            }
        }
        // It goes with its dimension.
        h.state_mut().widget.set_focus(Focus::Signal);
        h.run();
        assert!(h.state().widget.drawn_rings().is_empty());
        h.state_mut().widget.set_focus(Focus::All);
        h.state_mut().widget.settings.dimensions = false;
        h.run();
        assert!(h.state().widget.drawn_rings().is_empty());
    }
}

#[test]
fn a_focus_shows_only_its_own_dimensions_and_labels() {
    let mut h = harness(None, ViaConfig::through_hole_4layer_default(), PreviewView::Top);
    let shows = |h: &mut Harness<'_, State>, focus: Focus| {
        h.state_mut().widget.set_focus(focus);
        h.run();
        h.run();
        h.state().widget.drawn_labels().to_vec()
    };
    use via_design::preview3d::Focus;
    let all = shows(&mut h, Focus::All);
    for s in ["Dd", "W0", "Pf", "P1"] {
        assert!(all.iter().any(|l| l == s), "{s} in {all:?}");
    }
    let vias = shows(&mut h, Focus::Vias);
    assert!(vias.iter().any(|l| l == "Dd") && vias.iter().any(|l| l == "6 return vias"), "{vias:?}");
    assert!(!vias.iter().any(|l| l == "W0" || l == "Pf" || l == "P1"), "{vias:?}");
    let signal = shows(&mut h, Focus::Signal);
    assert!(signal.iter().any(|l| l == "W0") && signal.iter().any(|l| l == "P1"), "{signal:?}");
    assert!(!signal.iter().any(|l| l == "Dd" || l == "Pf"), "{signal:?}");
    let fence = shows(&mut h, Focus::Fence);
    assert!(fence.iter().any(|l| l == "Pf"), "{fence:?}");
    assert!(!fence.iter().any(|l| l == "Dd" || l == "W0"), "{fence:?}");
}

#[test]
fn editing_a_parameter_shows_just_that_and_then_the_view_comes_back() {
    use via_design::preview3d::Editing as E;
    let config = ViaConfig::from_preset(via_design::ViaPreset::FourLayerToInnerDifferential);
    let mut h = harness(None, config, PreviewView::Iso);
    let own = h.state().widget.camera;
    let before = h.state().widget.drawn_labels().to_vec();
    for (editing, view, shown) in [
        (E::Dielectric { layer: 3 }, PreviewView::Front, vec!["H3", "ER3"]),
        (E::CopperThickness { layer: 4 }, PreviewView::Front, vec!["T4", "L4 · Inner Signal"]),
        (E::TraceWidth { layer: 4 }, PreviewView::Top, vec!["W4"]),
        (E::TraceGap { layer: 4 }, PreviewView::Top, vec!["S4"]),
        (E::PourGap { layer: 0 }, PreviewView::Top, vec!["G0"]),
        (E::PadGap { layer: 0 }, PreviewView::Top, vec!["Gap L0"]),
        (E::LayerAntipad { layer: 2 }, PreviewView::Top, vec!["Da L2"]),
        (E::LayerPad { layer: 4 }, PreviewView::Top, vec!["Dp L4"]),
        (E::ViaPitch, PreviewView::Top, vec!["P"]),
        (E::DrillDiameter, PreviewView::Top, vec!["Dd"]),
        (E::PadDiameter, PreviewView::Top, vec!["Dp"]),
        (E::AntipadDiameter, PreviewView::Top, vec!["Da"]),
        (E::Backdrill, PreviewView::Front, vec!["Ls"]),
        (E::RingDistance, PreviewView::Top, vec!["2Rc"]),
        (E::ReturnViaDiameter, PreviewView::Top, vec!["Dr"]),
        (E::Fence, PreviewView::Top, vec!["Pf"]),
    ] {
        h.state_mut().widget.set_editing(Some(editing));
        h.run();
        let w = &h.state().widget;
        assert_eq!(w.camera, w.camera.turned_to(view), "{editing:?}");
        assert_eq!(w.own_camera(), own, "{editing:?}");
        let drawn = w.drawn_labels();
        assert!(drawn.iter().any(|l| l == shown[0]), "{editing:?}: {drawn:?}");
        // Only its own dimension, and the name of its layer.
        let is_layer = |l: &str| l.starts_with('L') && l.contains(" · ");
        assert!(drawn.iter().all(|l| shown.contains(&l.as_str()) || is_layer(l)), "{editing:?}: {drawn:?}");
    }
    h.state_mut().widget.set_editing(None);
    h.run();
    assert_eq!(h.state().widget.camera, own);
    assert_eq!(h.state().widget.drawn_labels(), before);
}
