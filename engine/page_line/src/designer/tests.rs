//! The controls change the design as they say, without a window, a solver or a GPU.

use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{NodeT as _, Queryable as _},
};
use pcb_stackup::{DielectricKind, PcbStackup};
use rf_math::LineTarget;
use visualiser_ui::ui::{icons, theme};

use super::*;

struct State {
    designer: LineDesigner,
    line: LineConfig,
    /// The last size whose search button was clicked.
    searched: Option<LineParam>,
}

type Panels = Harness<'static, State>;

fn harness(line: LineConfig) -> Panels {
    let mut h = Harness::builder()
        .with_size([1200.0, 1100.0])
        // The fields of the shared rows have no names yet
        .with_accessibility_check(false)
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

fn assert_valid(h: &Panels) {
    h.state().line.validate().unwrap_or_else(|why| panic!("{why}: {:?}", h.state().line));
}

/// The middle of every label `text` in the drawing of the board, which is painted without widgets.
fn painted(h: &Panels, text: &str) -> Vec<egui::Pos2> {
    fn visit(shape: &egui::Shape, text: &str, found: &mut Vec<egui::Pos2>) {
        match shape {
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| visit(s, text, found)),
            egui::Shape::Text(t) if t.galley.text() == text => found.push(t.visual_bounding_rect().center()),
            _ => {}
        }
    }
    // The list of layers and the parameters have the same letters. The list is above the drawing, cut off where it
    // scrolls, and the parameters are in the next column
    let parameters_x = h.get_by_label("Size Unit").rect().left();
    let list = h.get_by_label("L0:").rect();
    let clips = h.output().shapes.iter().map(|clipped| clipped.clip_rect);
    let list_bottom = clips
        .filter(|clip| clip.contains(list.center()) && clip.height() < LAYER_LIST_HEIGHT + 20.0)
        .map(|clip| clip.bottom())
        .fold(list.bottom(), f32::max);
    let mut found = Vec::new();
    h.output().shapes.iter().for_each(|clipped| visit(&clipped.shape, text, &mut found));
    found.retain(|pos| pos.x < parameters_x && pos.y > list_bottom);
    found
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
    click(&mut h, "Flood");
    assert_eq!(guard(&h).unwrap().guard_width_m, None);
    assert_valid(&h);
    click(&mut h, "Flood");
    assert_eq!(guard(&h).unwrap().guard_width_m, Some(trace_width_m));
    assert_valid(&h);
    click(&mut h, "Vias");
    assert_eq!(guard(&h).unwrap().stitching, None);

    let before = h.state().line.trace_etch_angle_deg();
    click(&mut h, "W0");
    assert!(matches!(h.state().line.trace_etch, TraceEtch::TopWidthM(_)));
    click(&mut h, "Angle");
    assert!(matches!(h.state().line.trace_etch, TraceEtch::AngleDeg(deg) if (deg - before).abs() < 1e-6));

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
    assert!(h.query_by_label_contains("Broadside Spacing").is_none());
    click(&mut h, "Broadside");
    let layers = line(&h).signal_layers().unwrap();
    assert_eq!(line(&h).broadside, Some(line_design::Broadside::default()));
    assert_eq!(line(&h).plane_below_index(), None);
    assert!(h.query_by_label_contains("Broadside Spacing").is_some());
    assert!(h.query_by_label("Layer of the trace:").is_none());
    // There is no even mode without ground
    assert!(!line(&h).targets().contains(&LineTarget::ZComm));

    // Neither button can break the pair up, and ground goes below both layers
    h.get_by_label("+ Signal").click_accesskit();
    h.run();
    let remove: Vec<_> = h.query_all_by_label(icons::ICON_CLOSE.codepoint).collect();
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
    assert!(h.query_by_label("Spacing (mm)").is_some());
    assert_valid(&h);

    click(&mut h, "Coplanar guard");
    assert!(line(&h).coplanar_guard.is_some() && line(&h).broadside.is_some());
    assert_valid(&h);

    pick(&mut h, "pair on each layer", "one trace per layer");
    assert!(!line(&h).has_pair_per_layer() && line(&h).is_coupled());
    assert!(h.query_by_label("Spacing (mm)").is_none());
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
    assert_eq!((painted(&h, "BS = 0").len(), painted(&h, "BS").len()), (1, 0));
    for label in ["T1", "T3", "H0", "H2", "H4"] {
        assert_eq!(painted(&h, label).len(), 1, "{label}");
    }

    let field = |h: &Panels| {
        let label = h.get_by_label("Broadside Spacing (mm)").rect();
        let is_below = |r: egui::Rect| {
            (0.0..30.0).contains(&(r.top() - label.bottom())) && label.x_range().intersects(r.x_range())
        };
        let mut fields = h.get_all_by_role(Role::SpinButton).map(|n| n.rect());
        fields.find(|rect| is_below(*rect)).expect("a field for BS")
    };
    let click_at = |h: &mut Panels, pos: egui::Pos2| {
        h.hover_at(pos);
        h.drag_at(pos);
        h.drop_at(pos);
        h.run();
    };
    let pos = field(&h).center();
    click_at(&mut h, pos);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text("0.3".to_owned()));
    h.key_press(egui::Key::Enter);
    h.run();
    let offset_m = h.state().line.broadside.unwrap().offset_m;
    assert!((offset_m - 0.3e-3).abs() < 1e-9, "{offset_m}");

    // The label is between the layers
    let y = |text: &str| painted(&h, text)[0].y;
    assert!(y("T1") < y("BS") && y("BS") < y("T3"));
    assert!(painted(&h, "BS = 0").is_empty());
    h.state_mut().designer.has_numbers = true;
    h.run();
    assert_eq!(painted(&h, "0.30 mm").len(), 1);

    let mut pos = field(&h).right_center();
    pos.x += 20.0;
    click_at(&mut h, pos);
    assert_eq!(h.state().searched, Some(LineParam::BroadsideOffset));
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
    for (i, remove) in h.get_all_by_label(icons::ICON_CLOSE.codepoint).enumerate() {
        if layers.contains(&i) {
            assert!(remove.accesskit_node().is_disabled(), "L{i}");
        }
    }
    // The planes can go, and the model then gets air in their place
    h.get_all_by_label(icons::ICON_CLOSE.codepoint).next().unwrap().click_accesskit();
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

/// Each broadside preset can be switched off and on again, and is drawn with both layers.
#[test]
fn broadside_presets_load_and_switch() {
    let broadside: Vec<_> = LineConfig::presets().into_iter().filter(|preset| preset.broadside.is_some()).collect();
    assert_eq!(broadside.len(), 8);
    for preset in broadside {
        let mut h = harness(preset.clone());
        assert_eq!(painted(&h, "BS = 0").len(), 1, "{}", preset.label);
        let traces = preset.stackup.signal_layer_indices();
        assert_eq!(traces.len(), 2, "{}", preset.label);
        for i in traces {
            assert_eq!(painted(&h, &format!("T{i}")).len(), 1, "{} T{i}", preset.label);
        }
        click(&mut h, "Broadside");
        assert_eq!((h.state().line.broadside, &h.state().line.topology), (None, &preset.topology));
        assert_valid(&h);
        assert!(painted(&h, "BS = 0").is_empty());
        click(&mut h, "Broadside");
        assert_eq!(h.state().line.broadside, preset.broadside);
        assert_valid(&h);
    }
}

/// Picking a preset replaces the whole design.
#[test]
fn the_preset_picker_filters_and_loads() {
    let mut h = harness(preset("Microstrip Single"));
    click(&mut h, "Microstrip Single");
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
    click(&mut h, "Stripline Coplanar Differential");
    assert!(h.query_by_label("Stripline Single").is_some());
    h.key_press(egui::Key::Escape);
    h.run_steps(4);
    assert!(h.query_by_label("Stripline Single").is_none());
    assert_eq!(h.state().line, preset("Stripline Coplanar Differential"));

    // An edit makes it a design of its own, unless it only changes how it is solved
    h.state_mut().line.settings_3d.resolution_m *= 2.0;
    h.run();
    assert!(h.query_by_label("Custom design").is_none());
    h.state_mut().line.set_param(LineParam::TraceWidth, 0.123e-3);
    h.run();
    assert!(h.query_by_label("Custom design").is_some());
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
