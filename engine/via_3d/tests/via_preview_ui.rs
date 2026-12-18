#![cfg(feature = "ui")]
//! The 3D preview widget, rendered headlessly on the GPU: what it draws where, how the camera
//! moves, and that an unchanged view isn't rendered again.

use cgmath::Vector3;
use egui_kittest::{Harness, kittest::Queryable as _};
use egui_wgpu::wgpu;
use via_3d::{
    FeedEnd, ReturnViaRing, RingAngles, ViaConfig,
    preview3d::{self, OrbitCamera, PreviewView, Via3dPreview},
};

const SIZE: egui::Vec2 = egui::vec2(480.0, 320.0);

/// egui's renderer on a shared GPU device: creating several at once can fail with `Device(Lost)`
/// on Vulkan, and kittest's default setup prefers a software adapter (WARP on Windows, which can
/// fail to create a device). Prefer a real GPU across all native backends, keeping software
/// adapters as the last resort (@pitfall(PIT-013)).
fn render_state() -> egui_wgpu::RenderState {
    type Gpu = (wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue);
    static SHARED: std::sync::OnceLock<Gpu> = std::sync::OnceLock::new();
    let (instance, adapter, device, queue) = SHARED.get_or_init(new_gpu).clone();
    let rs = egui_kittest::wgpu::create_render_state(
        egui_wgpu::WgpuSetup::Existing(egui_wgpu::WgpuSetupExisting { instance, adapter, device, queue }),
        egui_wgpu::RendererOptions::PREDICTABLE,
    );
    preview3d::install(&rs);
    rs
}

fn new_gpu() -> (wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let mut backends = wgpu::Backends::from_env().unwrap_or_else(wgpu::Backends::all);
    backends.remove(wgpu::Backends::BROWSER_WEBGPU);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    let rank = |a: &wgpu::Adapter| {
        let info = a.get_info();
        let device = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::Other | wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Cpu => 3,
        };
        let backend = match info.backend {
            wgpu::Backend::Metal | wgpu::Backend::Vulkan => 0,
            wgpu::Backend::Dx12 => 1,
            _ => 2,
        };
        (device, backend)
    };
    let adapter = adapters
        .into_iter()
        .min_by_key(rank)
        .expect("no GPU adapter (skip the tests that need one with `--skip gpu_`)");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    (instance, adapter, device, queue)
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
        return_vias: Some(ReturnViaRing {
            angles: RingAngles::Explicit(vec![0.0, 90.0]),
            mirror: false,
            ..ReturnViaRing::default()
        }),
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
    let x = 0.5 * (config.port1_x_m() + config.via_centre().0);
    let z = config.feed(FeedEnd::Entry).unwrap().z_m;
    let [r, g, b, _] = image.get_pixel(screen_of(&h, x, config.via_centre().1, z).0, screen_of(&h, x, config.via_centre().1, z).1).0;
    assert!(r > g && g > b && r > 90, "trace through the dielectric: {:?}", [r, g, b]);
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
    h.state_mut().widget.settings = via_3d::preview3d::PreviewSettings::bare();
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
    for symbol in ["2Rb", "Dp", "2Ra", "2Rc", "W"] {
        assert!(has(&h, symbol), "{symbol} in {:?}", h.state().widget.drawn_labels());
    }
    assert!(!has(&h, "H1") && !has(&h, "T0"), "{:?}", h.state().widget.drawn_labels());

    h.state_mut().widget.settings.numeric = true;
    h.run();
    assert!(has(&h, "0.40 mm"), "barrel diameter as a length: {:?}", h.state().widget.drawn_labels());

    // From the front: the stackup chained up the side, the diameters still below, no width.
    h.state_mut().widget.settings.numeric = false;
    h.state_mut().widget.camera = OrbitCamera::view(PreviewView::Front);
    h.run();
    for symbol in ["T0", "H0", "H1", "T3", "2Rb", "2Rc"] {
        assert!(has(&h, symbol), "{symbol} in {:?}", h.state().widget.drawn_labels());
    }
    assert!(!has(&h, "W"), "{:?}", h.state().widget.drawn_labels());

    // Turned well away from an axis: labels only.
    h.state_mut().widget.camera = OrbitCamera::view(PreviewView::Iso);
    h.run();
    assert!(!has(&h, "2Rb") && !has(&h, "H1"), "{:?}", h.state().widget.drawn_labels());
    // Within the snap of Front, still a drawing.
    let mut near = OrbitCamera::view(PreviewView::Front);
    near.yaw += 10f32.to_radians();
    h.state_mut().widget.camera = near;
    h.run();
    assert!(has(&h, "H1"), "{:?}", h.state().widget.drawn_labels());

    // The whole board from the side fills its picture, narrow as it is.
    h.state_mut().widget.set_focus(via_3d::preview3d::Focus::All);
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
    h.state_mut().widget.set_focus(via_3d::preview3d::Focus::Vias);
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
    h.state_mut().widget.settings = via_3d::preview3d::PreviewSettings::bare();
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
    assert_eq!(h.state().widget.focus(), via_3d::preview3d::Focus::Vias);
    assert!(h.state().widget.camera.zoom > 2.0 * all_zoom, "{all_zoom} -> {:?}", h.state().widget.camera);
    let solid = barrel(&mut h);
    assert!(solid[0] > 150 && solid[0] > solid[2] + 60, "barrel in focus is copper: {solid:?}");

    // Focused on the ground instead, the barrel is faint: little copper colour over the board.
    h.state_mut().widget.set_focus(via_3d::preview3d::Focus::Ground);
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

#[test]
fn a_focus_shows_only_its_own_dimensions_and_labels() {
    let mut h = harness(None, ViaConfig::through_hole_4layer_default(), PreviewView::Top);
    let shows = |h: &mut Harness<'_, State>, focus: Focus| {
        h.state_mut().widget.set_focus(focus);
        h.run();
        h.run();
        h.state().widget.drawn_labels().to_vec()
    };
    use via_3d::preview3d::Focus;
    let all = shows(&mut h, Focus::All);
    for s in ["2Rb", "W", "Pf", "P1"] {
        assert!(all.iter().any(|l| l == s), "{s} in {all:?}");
    }
    let vias = shows(&mut h, Focus::Vias);
    assert!(vias.iter().any(|l| l == "2Rb") && vias.iter().any(|l| l == "6 return vias"), "{vias:?}");
    assert!(!vias.iter().any(|l| l == "W" || l == "Pf" || l == "P1"), "{vias:?}");
    let signal = shows(&mut h, Focus::Signal);
    assert!(signal.iter().any(|l| l == "W") && signal.iter().any(|l| l == "P1"), "{signal:?}");
    assert!(!signal.iter().any(|l| l == "2Rb" || l == "Pf"), "{signal:?}");
    let fence = shows(&mut h, Focus::Fence);
    assert!(fence.iter().any(|l| l == "Pf"), "{fence:?}");
    assert!(!fence.iter().any(|l| l == "2Rb" || l == "W"), "{fence:?}");
}
