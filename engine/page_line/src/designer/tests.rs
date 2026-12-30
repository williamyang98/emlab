//! The controls change the design as they say, without a window, a solver or a GPU.

use design_preview::Features;
use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{NodeT as _, Queryable as _},
};
use line_design::{HatchAngle, PlaneHatch, TraceEtch};
use pcb_stackup::{DielectricKind, PcbStackup, StackupLayerKind};
use rf_math::LineTarget;
use transmission_line_3d::LinePart;
use visualiser_ui::ui::theme;

use super::*;

struct State {
    designer: LineDesigner,
    line: LineConfig,
    /// The last size whose search button was clicked.
    searched: Option<LineParam>,
}

type Panels = Harness<'static, State>;

fn harness(line: LineConfig) -> Panels {
    harness_of_width(line, 1200.0)
}

fn harness_of_width(line: LineConfig, width: f32) -> Panels {
    let mut h = Harness::builder()
        .with_size([width, 1100.0])
        .with_context_setup(theme::install)
        .build_ui_state(
            |ui, State { designer, line, searched }: &mut State| {
                ui::main_area(ui, |ui| {
                    designer.stackup_column(ui, line);
                    ui::main_area(ui, |ui| {
                        ui::panel_stack(ui, "test:params_scroll", |ui| {
                            let searching = Searching { param: None, can_start: true };
                            if let Some(param) = designer.parameter_panels(ui, line, searching) {
                                *searched = Some(param);
                            }
                            designer.mesher_3d_panel(ui, line, None);
                        });
                    });
                });
            },
            State { designer: LineDesigner::default(), line, searched: None },
        );
    h.run();
    h
}

fn preset(label: &str) -> LineConfig {
    LineConfig::presets().into_iter().find(|preset| preset.label == label).unwrap()
}

fn click(h: &mut Panels, label: &str) {
    h.get_by_label(label).click();
    h.run();
}

/// Picks `to` where a drop-down shows `from`.
fn pick(h: &mut Panels, from: &str, to: &str) {
    h.get_by(|n| n.role() == Role::ComboBox && n.value().as_deref() == Some(from)).click();
    h.run();
    click(h, to);
}

fn has(h: &Panels, label: &str) -> bool {
    h.query_by_label(label).is_some()
}

/// Types `text` into the number called `label`.
fn set(h: &mut Panels, label: &str, text: &str) {
    click(h, label);
    // The field holds the old number, all of it selected
    h.get_by_label(label).type_text(text);
    h.run();
    h.key_press(egui::Key::Enter);
    h.run();
}

fn assert_valid(h: &Panels) {
    h.state().line.validate().unwrap_or_else(|why| panic!("{why}: {:?}", h.state().line));
}

/// How often the 3D drawing of the board says `text`.
fn drawn(h: &Panels, text: &str) -> usize {
    h.state().designer.preview3d.drawn_labels().iter().filter(|label| *label == text).count()
}

/// The texts painted in `color`.
fn in_color(h: &Panels, color: egui::Color32) -> impl Iterator<Item = String> {
    fn visit(shape: &egui::Shape, color: egui::Color32, found: &mut Vec<String>) {
        match shape {
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| visit(s, color, found)),
            egui::Shape::Text(t) if t.galley.job.sections.iter().any(|section| section.format.color == color) => {
                found.push(t.galley.text().to_owned());
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    h.output().shapes.iter().for_each(|clipped| visit(&clipped.shape, color, &mut found));
    found.into_iter()
}

#[test]
fn planes_beside_the_traces_are_hatched_in_their_row() {
    let mut h = harness(preset("Stripline Single"));
    let fills = |h: &Panels| h.get_all_by(|n| n.role() == Role::ComboBox && n.value().as_deref() == Some("Solid")).count();
    assert_eq!(fills(&h), 2, "not the layer of the traces");
    assert!(!has(&h, "Hatch gap of L4") && !has(&h, "Hatched Planes"));
    h.get_by_label("Fill of L4").click();
    h.run();
    click(&mut h, "Hatched");
    assert_eq!(h.state().line.hatch_below, Some(PlaneHatch::default()));
    set(&mut h, "Hatch gap of L4", "0.6");
    set(&mut h, "Hatch bar of L4", "0.2");
    set(&mut h, "Hatch shift of L4", "0.1");
    assert!(has(&h, "44 %") && has(&h, "Hatched Planes"), "the share of copper");
    pick(&mut h, "45°", "0° / 90°");
    let own = PlaneHatch { bar_m: 0.2e-3, gap_m: 0.6e-3, angle: HatchAngle::Straight, shift_m: 0.1e-3 };
    let is_near = |a: PlaneHatch, b: PlaneHatch| {
        let sizes = |hatch: PlaneHatch| [hatch.bar_m, hatch.gap_m, hatch.shift_m];
        a.angle == b.angle && sizes(a).iter().zip(sizes(b)).all(|(a, b)| (a - b).abs() < 1e-9)
    };
    assert!(is_near(h.state().line.hatch_below.unwrap(), own));
    assert_valid(&h);
    for (button, param) in [("Find HB", LineParam::HatchBar), ("Find HG", LineParam::HatchGap)] {
        click(&mut h, button);
        assert_eq!(h.state().searched, Some(param));
    }

    // A second hatched plane starts alike, and follows, so that the two always fit
    h.get_by_label("Fill of L0").click();
    h.run();
    click(&mut h, "Hatched");
    set(&mut h, "Hatch gap of L0", "0.4");
    let line = &h.state().line;
    assert!([line.hatch_below, line.hatch_above].iter().all(|hatch| (hatch.unwrap().gap_m - 0.4e-3).abs() < 1e-9));
    assert_valid(&h);
    assert_eq!(h.get_all_by_label("Find HG").count(), 1, "one for both");

    // A pair is centred, and broadside traces have solid planes
    pick(&mut h, "single-ended", "differential");
    assert_eq!(h.state().line.hatch_below.unwrap().shift_m, 0.0);
    assert_eq!(h.get_all_by_label("centred").count(), 2);
    assert!(!has(&h, "Hatch shift of L4"));
    assert_valid(&h);
    click(&mut h, "Broadside");
    assert!(!h.state().line.is_hatched() && !has(&h, "Hatched"));
    assert_valid(&h);
}

/// The fields of all tables and forms end at the same places, whether there is room for two or three columns of settings.
#[test]
fn the_fields_of_all_panels_line_up() {
    let mut line = preset("Stripline Coplanar Differential");
    line.hatch_below = Some(PlaneHatch::default());
    line.copper_roughness_m = Some(1e-6);
    let first = ["W on L2", "Thickness of L0", "Hatch bar of L4"];
    let second = ["S on L2", "Hatch gap of L4"];
    let third = ["Top width on L2", "Height of L1"];
    let guard = ["Gap, guard", "Width, guard", "Pitch, guard"];
    for (width, first_form, second_form) in [(1200.0, &first[..], &third[..]), (1000.0, &second[..], &["Loss tangent of L1"][..])] {
        let h = harness_of_width(line.clone(), width);
        let right = |label: &str| h.get_by_label(label).rect().right();
        let same = |labels: &[&str]| {
            let at = right(labels[0]);
            assert!(labels.iter().all(|label| (right(label) - at).abs() < 0.6), "{width}: {labels:?}");
            at
        };
        let [a, b, c] = [&first[..], &second, &third].map(same);
        let d = same(&["Angle on L2", "Dielectric constant of L1"]);
        let e = right("Loss tangent of L1");
        let steps = [b - a, c - b, d - c, e - d];
        assert!(steps.iter().all(|step| (step - steps[0]).abs() < 1.0), "{width}: {steps:?}");
        assert!(e < width, "{width}: all of it is in view");
        // The guards are beside their picture or below it, in line with a column of the settings
        let form = if width > 1100.0 { second_form } else { first_form };
        assert!((same(&guard) - right(form[0])).abs() < 0.6, "{width}");
        assert!((right("Roughness, traces") - right(second_form[0])).abs() < 0.6, "{width}");
    }
}

#[test]
fn guards_their_vias_and_the_etch_are_switched_and_the_trace_keeps_its_layer() {
    let mut h = harness(LineConfig::default());
    let guard = |h: &Panels| h.state().line.coplanar_guard;
    let trace_width_m = h.state().line.trace_bottom_width_m();
    click(&mut h, "Coplanar guard");
    assert_eq!(guard(&h).unwrap().guard_width_m, Some(trace_width_m));
    assert_valid(&h);
    // Its vias fit in it, however wide it is
    click(&mut h, "Vias");
    assert!(guard(&h).unwrap().stitching.is_some());
    assert_valid(&h);
    let flood = h.get_by_label("Flood").rect();
    click(&mut h, "Flood");
    assert_eq!(guard(&h).unwrap().guard_width_m, None);
    assert!(has(&h, "to the edge") && !has(&h, "Width, guard"));
    assert_eq!(h.get_by_label("Flood").rect(), flood, "the ticks stay where they are");
    assert_valid(&h);
    click(&mut h, "Flood");
    assert_eq!(guard(&h).unwrap().guard_width_m, Some(trace_width_m));
    assert_valid(&h);
    click(&mut h, "Vias");
    assert_eq!(guard(&h).unwrap().stitching, None);

    click(&mut h, "Vias");
    set(&mut h, "Pitch, guard", "2");
    assert!((guard(&h).unwrap().stitching.unwrap().pitch_m - 2.0e-3).abs() < 1e-9);
    set(&mut h, "Width, guard", "1.2");
    set(&mut h, "Gap, guard", "0.3");
    let own = guard(&h).unwrap();
    assert!((own.guard_width_m.unwrap() - 1.2e-3).abs() < 1e-9 && (own.gap_m - 0.3e-3).abs() < 1e-9);
    assert_valid(&h);
    click(&mut h, "Find CS");
    assert_eq!(h.state().searched, Some(LineParam::GuardGap));

    let signal = h.state().line.signal_layer_index;
    click(&mut h, "+ Top Mask");
    let line = &h.state().line;
    assert!(matches!(line.stackup.layers[0].kind, StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, .. }));
    assert_eq!(line.signal_layer_index, signal + 1);
    assert_valid(&h);
}

/// Broadside traces bring their second signal layer, and the list of layers keeps both.
#[test]
fn broadside_traces_keep_their_two_layers() {
    let mut h = harness(LineConfig::default());
    let original = h.state().line.clone();
    let line = |h: &Panels| h.state().line.clone();
    assert!(h.query_by_label_contains("BS on L").is_none());
    click(&mut h, "Broadside");
    let layers = line(&h).signal_layers().unwrap();
    assert_eq!(line(&h).broadside, Some(line_design::Broadside::default()));
    assert_eq!(line(&h).plane_below_index(), None);
    assert!(has(&h, &format!("BS on L{}", layers[1])));
    assert!(h.query_by_label("Layer of the trace:").is_none());
    // There is no even mode without ground
    assert!(!line(&h).targets().contains(&LineTarget::ZComm));

    // Neither button can break the pair up, and ground goes below both layers
    h.get_by_label("+ Signal").click_accesskit();
    h.run();
    let remove: Vec<_> = h.query_all_by_label_contains("Remove L").collect();
    assert_eq!(remove.len(), line(&h).stackup.layers.len());
    remove[layers[0]].click_accesskit();
    h.run();
    assert_eq!(line(&h).signal_layers().unwrap(), layers);
    h.get_by_label("+ Ground").click_accesskit();
    h.run();
    assert_eq!(line(&h).signal_layers().unwrap(), layers);
    assert!(line(&h).plane_below_index().is_some());
    assert!(line(&h).targets().contains(&LineTarget::ZComm));
    assert_valid(&h);

    // Back to one layer
    let mut h = harness(original.clone());
    for _ in 0..2 {
        click(&mut h, "Broadside");
    }
    assert_eq!(line(&h).broadside, None);
    assert_eq!(line(&h).signal_layers().unwrap(), original.signal_layers().unwrap());
    assert_eq!(line(&h).plane_below_index(), original.plane_below_index());
}

/// One trace or a pair on each layer, with and without guards, all from the controls.
#[test]
fn the_controls_reach_every_kind_of_line() {
    let mut h = harness(preset("Microstrip Single"));
    let line = |h: &Panels| h.state().line.clone();
    click(&mut h, "Broadside");
    assert_eq!(line(&h).stackup, preset("Microstrip Broadside Pair").stackup);

    pick(&mut h, "one trace per layer", "pair on each layer");
    assert!(line(&h).has_pair_per_layer() && line(&h).broadside.is_some());
    assert!(has(&h, "S on L1"));
    assert_valid(&h);

    click(&mut h, "Coplanar guard");
    assert!(line(&h).coplanar_guard.is_some() && line(&h).broadside.is_some());
    assert_valid(&h);

    pick(&mut h, "pair on each layer", "one trace per layer");
    assert!(!line(&h).has_pair_per_layer() && line(&h).is_coupled());
    assert!(!has(&h, "S on L1"));
    assert_valid(&h);

    // The guards and the traces stay when broadside is switched off
    click(&mut h, "Broadside");
    assert!(line(&h).broadside.is_none() && line(&h).coplanar_guard.is_some());
    assert!(!line(&h).is_coupled());
    pick(&mut h, "single-ended", "differential");
    assert!(line(&h).is_coupled());
    assert_valid(&h);
}

/// The field changes the design and the drawing.
#[test]
fn the_broadside_spacing_is_edited_drawn_and_searched() {
    let mut h = harness(preset("Microstrip Broadside Mirrored Pair"));
    set(&mut h, "BS on L3", "0.3");
    let offset_m = h.state().line.broadside.unwrap().offset_m;
    assert!((offset_m - 0.3e-3).abs() < 1e-9, "{offset_m}");

    // While it is edited, the drawing shows it, as a letter or a number
    click(&mut h, "BS on L3");
    assert_eq!((drawn(&h, "BS"), drawn(&h, "0.30 mm")), (1, 0));
    h.state_mut().designer.preview3d.settings.numeric = true;
    h.run();
    assert_eq!((drawn(&h, "BS"), drawn(&h, "0.30 mm")), (0, 1));
    h.key_press(egui::Key::Escape);
    h.run();

    click(&mut h, "Find BS");
    assert_eq!(h.state().searched, Some(LineParam::BroadsideOffset));
}

/// The width at the top and the angle say the same, and the one that was edited last stays.
#[test]
fn the_slope_is_set_as_a_width_or_an_angle() {
    let mut h = harness(preset("Microstrip Single"));
    let line = |h: &Panels| h.state().line.clone();
    let layer = line(&h).signal_layer_index;
    let [top, angle] = ["Top width", "Angle"].map(|label| format!("{label} on L{layer}"));
    set(&mut h, &angle, "70");
    assert_eq!(line(&h).trace_etch, TraceEtch::AngleDeg(70.0));
    let top_m = line(&h).trace_top_width_m();
    assert!(top_m < line(&h).trace_bottom_width_m());
    // Looking at the other one, or going through it, changes nothing
    click(&mut h, &top);
    h.key_press(egui::Key::Enter);
    h.run();
    assert_eq!(line(&h).trace_etch, TraceEtch::AngleDeg(70.0));

    set(&mut h, &top, "0.1");
    assert!(matches!(line(&h).trace_etch, TraceEtch::TopWidthM(top_m) if (top_m - 0.1e-3).abs() < 1e-9));
    // A narrower trace takes its top along
    set(&mut h, &format!("W on L{layer}"), "0.08");
    assert!((line(&h).trace_top_width_m() - 0.08e-3).abs() < 1e-9);
    assert_valid(&h);

    set(&mut h, &format!("Thickness of L{layer}"), "0");
    for label in [&top, &angle] {
        assert!(h.get_by_label(label).accesskit_node().is_disabled(), "{label}");
    }
}

/// Each copper layer has its own thickness, and a click on any row selects its layer everywhere.
#[test]
fn the_layers_are_edited_and_selected_by_themselves() {
    let mut h = harness(preset("Stripline Single"));
    let copper = h.state().line.stackup.copper_indices();
    let before: Vec<_> = h.state().line.stackup.layers.iter().map(|layer| layer.thickness_m).collect();
    set(&mut h, &format!("Thickness of L{}", copper[2]), "70");
    for (i, layer) in h.state().line.stackup.layers.iter().enumerate() {
        let expected = if i == copper[2] { 70.0e-6 } else { before[i] };
        assert!((layer.thickness_m - expected).abs() < 1e-12, "L{i}");
    }
    assert_eq!(h.state().designer.selected_layer, Some(copper[2]));
    assert_valid(&h);

    click(&mut h, "Find H1");
    assert_eq!(h.state().searched, Some(LineParam::LayerThickness(1)));
    click(&mut h, "Find ER3");
    assert_eq!(h.state().searched, Some(LineParam::LayerEpsilonR(3)));
}

/// A field under the pointer marks its size and leaves the camera alone. One that is edited turns the camera to its size,
/// and back afterwards.
#[test]
fn the_drawing_shows_the_size_in_use() {
    let mut line = preset("Stripline Coplanar Differential");
    line.hatch_below = Some(PlaneHatch::default());
    let mut h = harness(line);
    let spotlight = |h: &Panels| (h.state().designer.spotlight.editing, h.state().designer.spotlight.pointed);
    let camera = |h: &Panels| h.state().designer.preview3d.camera;
    let own = camera(&h);
    let fields = [
        ("W on L2", LineSize::TraceWidth, "W"),
        ("S on L2", LineSize::PairGap, "S"),
        ("Angle on L2", LineSize::TopWidth, "W0"),
        ("Gap, guard", LineSize::GuardGap, "CS"),
        ("Width, guard", LineSize::GuardWidth, "CW"),
        ("Pitch, guard", LineSize::ViaPitch, "VP"),
        ("Thickness of L2", LineSize::CopperThickness { layer: 2 }, "T2"),
        ("Hatch bar of L4", LineSize::HatchBar { layer: 4 }, "HB"),
        ("Hatch gap of L4", LineSize::HatchGap { layer: 4 }, "HG"),
        ("Height of L1", LineSize::DielectricHeight { layer: 1 }, "H1"),
        ("Dielectric constant of L3", LineSize::EpsilonR { layer: 3 }, "ER3"),
    ];
    for (field, size, symbol) in fields {
        h.get_by_label(field).hover();
        h.run();
        assert_eq!(spotlight(&h), (None, Some(size)), "{field}");
        assert_eq!(camera(&h), own, "{field}");
        let accent = visualiser_ui::ui::Palette::of(true).accent;
        // The height of a layer stands for its constant, which no dimension measures
        let letter = if symbol == "ER3" { "H3" } else { symbol };
        assert!(in_color(&h, accent).any(|text| text.starts_with(letter)), "{field}");

        click(&mut h, field);
        assert_eq!(spotlight(&h).0, Some(size), "{field}");
        let labels = h.state().designer.preview3d.drawn_labels();
        assert!(labels.iter().any(|label| label.starts_with(symbol)), "{field}: {labels:?}");
        assert_ne!(camera(&h), own, "{field}");
        // Also when the pointer leaves
        h.hover_at(egui::pos2(1.0, 1.0));
        h.run();
        assert_eq!(spotlight(&h), (Some(size), None), "{field}");
        h.key_press(egui::Key::Escape);
        h.run();
        assert_eq!((spotlight(&h), camera(&h)), ((None, None), own), "{field}");
    }
}

/// A click on a layer selects it in the tables too, and what the mask covers wins over the mask.
#[test]
fn a_click_in_the_drawing_selects_a_layer() {
    let mut h = harness(preset("Microstrip Single"));
    let selected = |h: &Panels| h.state().designer.selected_layer;
    let trace = h.state().line.signal_layer_index;
    let plane = h.state().line.plane_below_index().unwrap();
    let middle = |h: &Panels, pick: fn(&LinePart) -> bool| {
        let view = &h.state().designer.preview3d;
        let aabb = view.preview().unwrap().parts(pick).next().unwrap().shape.aabb();
        // On the end that the camera looks at
        let mut at = 0.5 * (aabb.min + aabb.max);
        at.x = aabb.min.x;
        view.project(at).unwrap()
    };
    let click_at = |h: &mut Panels, at: egui::Pos2| {
        h.hover_at(at);
        h.run();
        for pressed in [true, false] {
            let (button, modifiers) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
            h.event(egui::Event::PointerButton { pos: at, button, pressed, modifiers });
            h.run();
        }
    };
    click(&mut h, "End");
    let at = middle(&h, |part| matches!(part, LinePart::Trace { .. }));
    click_at(&mut h, at);
    assert_eq!(selected(&h), Some(trace));
    let at = middle(&h, |part| matches!(part, LinePart::Plane { .. }));
    click_at(&mut h, at);
    assert_eq!(selected(&h), Some(plane));
    click(&mut h, "Top");
    let at = middle(&h, |part| matches!(part, LinePart::Trace { .. }));
    click_at(&mut h, at + egui::vec2(20.0, 0.0));
    assert_eq!(selected(&h), Some(trace), "not the mask over it");
}

/// Only what the line has can be brought into focus, and the drawing goes back to all of it when that goes.
#[test]
fn the_focus_follows_the_line() {
    let mut h = harness(preset("Microstrip Coplanar Single"));
    let focus = |h: &Panels| h.state().designer.preview3d.focus();
    click(&mut h, "Guard");
    assert_eq!(focus(&h), Features::FENCE);
    click(&mut h, "Coplanar guard");
    assert_eq!(focus(&h), Features::ALL);
    assert!(h.get_by_label("Guard").accesskit_node().is_disabled());
}

/// What is locked while the line is broadside, with the rows of its layers in view.
#[test]
fn the_layers_of_broadside_traces_are_locked() {
    let row_combos = |h: &Panels, value: &str| {
        h.get_all_by_role(Role::ComboBox).filter(|n| n.value().as_deref() == Some(value)).count()
    };
    let mut h = harness(preset("Stripline Single"));
    assert_eq!((row_combos(&h, "Signal"), row_combos(&h, "Ground")), (1, 2));
    assert!(!h.get_by_label("+ Signal").accesskit_node().is_disabled());

    click(&mut h, "Broadside");
    assert_eq!((row_combos(&h, "Signal"), row_combos(&h, "Ground")), (0, 0));
    assert!(h.get_by_label("+ Signal").accesskit_node().is_disabled());
    assert!(!h.get_by_label("+ Ground").accesskit_node().is_disabled());
    let layers = h.state().line.signal_layers().unwrap();
    for (i, remove) in h.get_all_by_label_contains("Remove L").enumerate() {
        if layers.contains(&i) {
            assert!(remove.accesskit_node().is_disabled(), "L{i}");
        }
    }
    // The planes can go, and the model then gets air in their place
    h.get_by_label("Remove L0").click_accesskit();
    h.run();
    let line = &h.state().line;
    assert_eq!(line.plane_above_index(), None);
    assert!(line.settings_2d.air_above_m >= line.settings_2d.side_margin_m);
    assert_valid(&h);

    click(&mut h, "Broadside");
    assert!(!h.get_by_label("+ Signal").accesskit_node().is_disabled());
}

#[test]
fn the_broadside_checkbox_says_why_it_is_disabled() {
    let stackup = PcbStackup::standard_4layer(0.2e-3, 4.2, 0.8e-3, 4.4, 0.035e-3);
    let shielded = LineConfig { stackup, ..LineConfig::default() };
    let mut h = harness(shielded.clone());
    let checkbox = h.get_by_label("Broadside");
    assert!(checkbox.accesskit_node().is_disabled());
    checkbox.hover();
    h.run_steps(40);
    assert!(h.query_by_label_contains("no ground between them").is_some());
    click(&mut h, "Broadside");
    assert_eq!(h.state().line, shielded);
}

/// Each broadside preset can be switched off and on again.
#[test]
fn broadside_presets_load_and_switch() {
    let broadside: Vec<_> = LineConfig::presets().into_iter().filter(|preset| preset.broadside.is_some()).collect();
    assert_eq!(broadside.len(), 8);
    for preset in broadside {
        let mut h = harness(preset.clone());
        assert_eq!(preset.stackup.signal_layer_indices().len(), 2, "{}", preset.label);
        click(&mut h, "Broadside");
        assert_eq!((h.state().line.broadside, &h.state().line.topology), (None, &preset.topology));
        assert_valid(&h);
        click(&mut h, "Broadside");
        assert_eq!(h.state().line.broadside, preset.broadside);
        assert_valid(&h);
    }
}

/// A material brings its loss, and another εr keeps it.
#[test]
fn the_losses_of_the_materials_are_edited() {
    let mut h = harness(LineConfig::default());
    let core = h.state().line.stackup.layers.iter().position(|layer| layer.is_dielectric()).unwrap();
    let field = format!("Loss tangent of L{core}");
    let layer = |h: &Panels| h.state().line.stackup.layers[core].clone();
    assert_eq!(layer(&h).loss_tangent(), None);
    set(&mut h, &field, "0.012");
    assert_eq!(layer(&h).loss_tangent(), Some(0.012));
    let StackupLayerKind::Dielectric { material, .. } = &layer(&h).kind else { panic!("a dielectric") };
    assert_eq!(material, "Custom");
    set(&mut h, &field, "0");
    assert_eq!(layer(&h).loss_tangent(), None);

    assert!(!has(&h, "Roughness, traces"));
    click(&mut h, "Copper loss");
    assert_eq!(h.state().line.copper_roughness_m, Some(0.0));
    set(&mut h, "Roughness, traces", "2.5");
    assert!((h.state().line.copper_roughness_m.unwrap() - 2.5e-6).abs() < 1e-12);
    assert_valid(&h);
    click(&mut h, "Copper loss");
    assert_eq!(h.state().line.copper_roughness_m, None);
}

/// Picking a preset replaces the whole design.
#[test]
fn the_preset_picker_filters_and_loads() {
    let setup = |h: &Panels| h.get_by_label("Setup").value();
    let mut h = harness(preset("Microstrip Single"));
    click(&mut h, "Setup");
    for preset in LineConfig::presets() {
        assert!(h.query_all_by_label(&preset.label).next().is_some(), "{}", preset.label);
    }
    // The search box has the focus
    h.event(egui::Event::Text("strip coplanar diff".to_owned()));
    h.run();
    assert!(h.query_by_label("Stripline Single").is_none());
    assert!(h.query_by_label("Microstrip Coplanar Differential").is_some());

    click(&mut h, "Stripline Coplanar Differential");
    assert_eq!(h.state().line, preset("Stripline Coplanar Differential"));
    assert!(h.query_by_label("Microstrip Coplanar Differential").is_none(), "still open");

    // Escape closes it and leaves the design alone
    assert_eq!(setup(&h).as_deref(), Some("Stripline Coplanar Differential"));
    click(&mut h, "Setup");
    assert!(h.query_by_label("Stripline Single").is_some());
    h.key_press(egui::Key::Escape);
    h.run_steps(4);
    assert!(h.query_by_label("Stripline Single").is_none());
    assert_eq!(h.state().line, preset("Stripline Coplanar Differential"));

    // An edit makes it a design of its own, unless it only changes how it is solved
    h.state_mut().line.settings_3d.resolution_m *= 2.0;
    h.run();
    assert_eq!(setup(&h).as_deref(), Some("Stripline Coplanar Differential"));
    h.state_mut().line.set_param(LineParam::TraceWidth, 0.123e-3);
    h.run();
    assert_eq!(setup(&h).as_deref(), Some("Custom design"));
}

/// The rest of the 3D settings follow the size of the cells, until they are to be set by hand.
#[test]
fn the_3d_settings_are_fixed_and_follow_the_board_again() {
    let mut h = harness(LineConfig::default());
    let settings = |h: &Panels| h.state().line.settings_3d;
    let following = settings(&h);
    let run = Line3d(h.state().line.clone()).run_settings();
    click(&mut h, "Scale the rest with it");
    assert_eq!(settings(&h).side_margin_m, Some(run.side_margin_m));
    assert_ne!(settings(&h), following);
    click(&mut h, "Scale the rest with it");
    assert_eq!(settings(&h), following);
}
