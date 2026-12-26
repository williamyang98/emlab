//! The panels under the tables: the signal via, the return vias, the traces and the via fence.

use egui::{Label, RichText, Ui};
use visualiser_ui::ui;

use super::diagrams;
use super::form::{self, Cells};
use super::panels::Fields;
use crate::{
    Backdrill, BoardSide, FenceMeshing, FencePitch, RingAngles, StitchingFence, ViaConfig, ViaSearchParam, ViaShape,
    ViaSpan, preview3d::Editing,
};

/// `L4 · Inner Signal` for `layer` of the stackup.
fn layer_name(config: &ViaConfig, layer: usize) -> String {
    match config.stackup.layers.get(layer) {
        Some(l) => format!("L{layer} · {}", l.name),
        None => "—".to_owned(),
    }
}

fn layer_options(config: &ViaConfig, layers: &[usize]) -> Vec<(usize, String)> {
    layers.iter().map(|&layer| (layer, layer_name(config, layer))).collect()
}

/// A panel with a line about its contents in the title bar.
///
/// The preview shows `what`, if any, while a control in it is edited that has nothing of its own to show.
fn panel_with_note(
    ui: &mut Ui,
    title: &str,
    note: Option<String>,
    what: Option<Editing>,
    fields: &mut Fields,
    add_contents: impl FnOnce(&mut Ui, &mut Fields),
) {
    ui::title_bar(ui, title, |ui| {
        if let Some(note) = note {
            // Leaves room for the title
            ui.set_max_width(ui.available_width() - 110.0);
            ui.add(Label::new(RichText::new(&note).weak()).truncate()).on_hover_text(note);
        }
    });
    let body = ui.scope(|ui| ui::panel_body(ui, |ui| add_contents(ui, fields)));
    if let Some(what) = what {
        fields.spotlight.hold(ui, body.response.rect, what);
    }
}

/// How a round or square via of `shape` is named in a choice.
fn shapes() -> [(ViaShape, String); 2] {
    [(ViaShape::Round, "round".to_owned()), (ViaShape::Square, "square".to_owned())]
}

/// The sizes of the signal via, its drill and its pads. Returns whether it changed where the via goes.
pub(super) fn signal_via_ui(ui: &mut Ui, config: &mut ViaConfig, fields: &mut Fields) -> bool {
    let mut changed = false;
    let kind = config.via_kind().label().to_owned();
    panel_with_note(ui, "Signal Via", Some(kind), None, fields, |ui, fields| {
        let cells = &mut Cells::new(ui, "signal via");
        let picture = cells.picture(ui, 4);
        let drill = "Of the drilled hole";
        let range = 0.1e-3..=2.0e-3;
        cells.param(ui, config, ViaSearchParam::DrillDiameter, "Drill Ø", drill, range, fields, |c| {
            &mut c.drill_diameter_m
        });
        let help = "Of the pads on all layers";
        cells.param(ui, config, ViaSearchParam::PadDiameter, "Pad Ø", help, 0.2e-3..=2.5e-3, fields, |c| {
            &mut c.pad_diameter_m
        });
        let help = "Opening in the ground copper of each layer that the via passes, except those with one of their own \
                    in the table";
        let range = 0.3e-3..=5.0e-3;
        cells.param(ui, config, ViaSearchParam::AntipadDiameter, "Antipad Ø", help, range, fields, |c| {
            &mut c.antipad_diameter_m
        });
        if config.is_differential() {
            let help = "Between the centres of the + and − vias";
            let range = 0.4e-3..=3.5e-3;
            cells.param(ui, config, ViaSearchParam::ViaPitch, "Pitch", help, range, fields, |c| {
                let crate::ViaTopology::Differential { via_pitch_m, .. } = &mut c.topology else {
                    unreachable!("a pair");
                };
                via_pitch_m
            });
        }
        let has_ends = config.stackup.signal_layer_indices().len() >= 2;
        if has_ends {
            changed |= drill_span_ui(ui, cells, config);
            changed |= backdrills_ui(ui, cells, config, fields);
            let help = "Keep pads on the layers that the via passes without a trace, inside the antipads of planes and \
                        pour. They add capacitance along the barrel; many fabs remove them. The table has them for \
                        each layer.";
            changed |= cells.checkbox(ui, &mut config.unused_pads, "Unused pads", help);
        }
        cells.finish(ui);
        diagrams::signal_via(ui, picture, config, cells.marked());
        if !has_ends {
            ui.weak("The via needs two signal layers.");
        }
    });
    changed
}

/// Whether the drill is a through-hole, or the layers that it is between.
fn drill_span_ui(ui: &mut Ui, cells: &mut Cells, config: &mut ViaConfig) -> bool {
    let before = config.drill;
    let mut custom = matches!(config.drill, ViaSpan::Layers { .. });
    let kind = if custom { config.via_kind().label() } else { "custom span" };
    let options = [(false, "through all layers".to_owned()), (true, kind.to_owned())];
    let help = "Through-hole is the cheapest. A custom span makes a blind or buried via. The ends can also be dragged \
                in the table of the copper layers.";
    if cells.choice(ui, "Drilled", help, &mut custom, &options) {
        config.drill = if custom {
            ViaSpan::Layers { top: config.entry_layer, bottom: config.exit_layer }
        } else {
            ViaSpan::Through
        };
    }
    if let ViaSpan::Layers { mut top, mut bottom } = config.drill {
        let layers = |side| layer_options(config, &config.drill_end_layers(side));
        let [tops, bottoms] = [BoardSide::Top, BoardSide::Bottom].map(layers);
        cells.choice(ui, "From", "Copper layer the drill starts on", &mut top, &tops);
        cells.choice(ui, "To", "Copper layer the drill stops on", &mut bottom, &bottoms);
        config.drill = ViaSpan::Layers { top, bottom };
    }
    config.drill != before
}

/// The backdrill of each side, while the drill leaves a stub there.
fn backdrills_ui(ui: &mut Ui, cells: &mut Cells, config: &mut ViaConfig, fields: &mut Fields) -> bool {
    let mut changed = false;
    let stubs = ViaConfig { backdrill_top: None, backdrill_bottom: None, ..config.clone() }.stubs();
    let drill_diameter_m = config.drill_diameter_m;
    // At least as much wider as the field shows
    let narrowest_m = drill_diameter_m + 0.01e-3;
    for side in [BoardSide::Top, BoardSide::Bottom] {
        let slot = match side {
            BoardSide::Top => &mut config.backdrill_top,
            BoardSide::Bottom => &mut config.backdrill_bottom,
        };
        let Some(stub) = stubs.iter().find(|stub| stub.side == side).map(|stub| stub.length_m) else {
            changed |= slot.take().is_some();
            continue;
        };
        let unit = fields.unit;
        let mut on = slot.is_some();
        let help = format!("Drill out the {} stub ({}), leaving a short residual", side.label(), unit.format(stub));
        if cells.checkbox(ui, &mut on, &format!("Backdrill {}", side.label()), &help) {
            *slot = on.then(|| Backdrill {
                residual_stub_m: Backdrill::COMMON_RESIDUAL_STUB_M.min(0.5 * stub),
                ..Backdrill::for_drill(drill_diameter_m)
            });
            changed = true;
        }
        let Some(backdrill) = slot else { continue };
        backdrill.diameter_m = backdrill.diameter_m.max(narrowest_m);
        cells.end_row();
        let sizes = [
            ("Backdrill Ø", "Has to be wider than the via's drill", narrowest_m..=narrowest_m + 1.0e-3),
            ("Stub left", "Barrel that the fab leaves past the layer", 0.0..=0.99 * stub),
        ];
        for ((label, help, range), size_m) in
            sizes.into_iter().zip([&mut backdrill.diameter_m, &mut backdrill.residual_stub_m])
        {
            let name = format!("{label}, {}", side.label());
            let add = |ui: &mut Ui| form::length(ui, unit, None, size_m, range, &name);
            changed |= cells.setting(ui, (label, ""), help, |ui| {
                fields.watch_as(ui, Editing::Backdrill, add).on_hover_text(help).changed()
            });
        }
    }
    changed
}

/// `0, 45, 90` for the given angles in degrees.
fn format_angles(deg: &[f64]) -> String {
    let deg: Vec<_> = deg.iter().map(|a| format!("{}", (a * 10.0).round() / 10.0)).collect();
    deg.join(", ")
}

/// The ring of return vias: its size, placement, shape and drill span. Returns whether its structure changed.
pub(super) fn return_vias_ui(ui: &mut Ui, config: &mut ViaConfig, fields: &mut Fields) -> bool {
    let placed = config.return_via_angles_deg();
    let is_diff = config.is_differential();
    let note = placed.as_ref().ok().map(|deg| {
        let around = if is_diff { "round + " } else { "" };
        format!("{around}at {}°", format_angles(deg))
    });
    let before = config.return_vias.clone();
    panel_with_note(ui, "Return Vias", note, Some(Editing::ReturnVias), fields, |ui, fields| {
        let cells = &mut Cells::new(ui, "return vias");
        let picture = cells.picture(ui, 4);
        let help = "From the centre of the signal via to that of each return via";
        let range = 0.3e-3..=3.0e-3;
        cells.param(ui, config, ViaSearchParam::RingDistance, "Distance", help, range, fields, |c| {
            &mut c.return_vias.distance_m
        });
        let help = "Of the drill (for a square via, of the round one it stands in for)";
        let range = 0.1e-3..=1.0e-3;
        cells.param(ui, config, ViaSearchParam::ReturnViaDiameter, "Diameter", help, range, fields, |c| {
            &mut c.return_vias.via.diameter_m
        });

        let copper = config.copper_indices();
        let above_last = &copper[..copper.len().saturating_sub(1)];
        let [tops, bottoms] = [above_last, &copper].map(|layers| layer_options(config, layers));
        let ring = &mut config.return_vias;
        let mut manual = !matches!(ring.angles, RingAngles::Auto { .. });
        let help = "The return vias are on a ring round the signal via and carry its return current between the \
                    planes. Auto spreads them evenly over the arcs clear of the traces, pads and pour gaps. Manual \
                    keeps each via where you drag it in the 3D preview.";
        let options = [(false, "auto".to_owned()), (true, "manual".to_owned())];
        if cells.choice(ui, "Placed", help, &mut manual, &options) {
            ring.angles = if manual {
                RingAngles::Explicit(placed.clone().unwrap_or_else(|_| vec![90.0, 270.0]))
            } else {
                RingAngles::Auto { count: ring.angles.count().max(1) }
            };
        }
        let help = if is_diff { "Vias round each barrel" } else { "Vias in the ring" };
        cells.setting(ui, ("Count", ""), help, |ui| {
            let mut shown = ring.angles.count();
            let is_auto = matches!(ring.angles, RingAngles::Auto { .. });
            let count = if let RingAngles::Auto { count } = &mut ring.angles { count } else { &mut shown };
            let field = egui::DragValue::new(count).range(1..=16);
            let field = ui.add_enabled_ui(is_auto, |ui| form::number(ui, field, "Count, return vias")).inner;
            field.on_hover_text(help).on_disabled_hover_text("Place them automatically to change how many there are");
        });
        let help = "A square via of the same equivalent radius has sides that follow the grid";
        cells.choice(ui, "Shape", help, &mut ring.via.shape, &shapes());

        let mut custom = matches!(ring.via.span, ViaSpan::Layers { .. });
        let help = "Through-hole return vias must stay clear of the traces; buried ones only of the planes' antipads";
        let options = [(false, "through all layers".to_owned()), (true, "custom span".to_owned())];
        if cells.choice(ui, "Drilled", help, &mut custom, &options)
            && let (Some(&top), Some(&bottom)) = (copper.first(), copper.last())
        {
            ring.via.span = if custom { ViaSpan::Layers { top, bottom } } else { ViaSpan::Through };
        }
        if let ViaSpan::Layers { top, bottom } = &mut ring.via.span {
            cells.choice(ui, "From", "Copper layer the return vias start on", top, &tops);
            let below: Vec<_> = bottoms.into_iter().filter(|(layer, _)| layer > top).collect();
            *bottom = (*bottom).max(below.first().map_or(*bottom, |(layer, _)| *layer));
            cells.choice(ui, "To", "Copper layer the return vias stop on", bottom, &below);
        }
        if !is_diff {
            let help = "Keep the ring symmetric about the trace axis: auto placement mirrors the vias, and dragging \
                        one moves its mirror image too";
            cells.checkbox(ui, &mut ring.mirror, "Mirror about the traces", help);
        }
        cells.finish(ui);
        diagrams::return_vias(ui, picture, config, cells.marked());

        match &config.return_vias.angles {
            RingAngles::Placed(_) => {
                ui.weak("The vias are where they are on the board.");
            }
            RingAngles::Explicit(_) => {
                ui.weak("Drag the vias round the ring in the 3D preview.");
            }
            RingAngles::Auto { .. } => {}
        }
        if let Err(e) = &placed {
            ui.colored_label(ui.visuals().warn_fg_color, e);
        }
    });
    let ring = &config.return_vias;
    (&ring.angles, ring.mirror, ring.via.shape, ring.via.span)
        != (&before.angles, before.mirror, before.via.shape, before.via.span)
}

/// The gap of a pair's traces and that to the ground pour, where there are such.
pub(super) fn traces_ui(ui: &mut Ui, config: &mut ViaConfig, fields: &mut Fields) -> bool {
    // Where the preview shows the gap to the pour
    let poured = config.poured_feed().map(|(_, layer)| layer);
    if poured.is_none() && !config.is_differential() {
        return false;
    }
    let mut changed = false;
    ui::panel(ui, "Traces", |ui| {
        let cells = &mut Cells::new(ui, "traces");
        let picture = cells.picture(ui, 2);
        if config.is_differential() {
            let help = "Between the edges of the two traces of the pair";
            let range = 0.05e-3..=2.0e-3;
            cells.param(ui, config, ViaSearchParam::TraceGap, "Pair gap", help, range, fields, |c| {
                let crate::ViaTopology::Differential { trace_gap_m, .. } = &mut c.topology else {
                    unreachable!("a pair");
                };
                trace_gap_m
            });
        }
        if let Some(layer) = poured {
            let help = "Clearance from the trace edges to the pour";
            let gap = &mut config.pour.trace_gap_m;
            let unit = fields.unit;
            cells.setting(ui, ("Pour gap", ""), help, |ui| {
                let what = Editing::PourGap { layer };
                let range = 0.05e-3..=3.0e-3;
                let add = |ui: &mut Ui| form::length(ui, unit, None, gap, range, "Pour gap, traces");
                let field = fields.watch_as(ui, what, add);
                changed |= field.on_hover_text(help).changed();
            });
        }
        cells.finish(ui);
        diagrams::traces(ui, picture, config, cells.marked());
    });
    changed
}

/// How the pitch of the fence is given.
#[derive(Clone, Copy, PartialEq)]
enum PitchMode {
    Rf,
    Emi,
    /// Another part of a wavelength.
    Custom,
    Fixed,
}

/// The fence of ground vias along the pour's edges. Returns whether it changed.
pub(super) fn via_fence_ui(ui: &mut Ui, config: &mut ViaConfig, fields: &mut Fields) -> bool {
    let is_poured = !config.pour_layer_indices().is_empty();
    let layout = config.fence().is_some().then(|| config.fence_layout());
    let unit = fields.unit;
    let note = layout.as_ref().and_then(|layout| layout.as_ref().ok()?.as_ref()).map(|layout| {
        format!("{} vias, {} apart", layout.vias().count(), unit.format(layout.pitch_m))
    });
    let before = config.pour.fence;
    panel_with_note(ui, "Via Fence", note, Some(Editing::Fence), fields, |ui, fields| {
        if !is_poured {
            ui.weak("Needs ground copper on a signal layer: Pour in the table.");
            return;
        }
        let cells = &mut Cells::new(ui, "via fence");
        let help = "Rows of ground vias along the pour's edges beside the traces, tying it to the planes";
        let mut is_fenced = config.pour.fence.is_some();
        if cells.checkbox(ui, &mut is_fenced, "Fence along the traces", help) {
            config.pour.fence = is_fenced.then(StitchingFence::default);
        }
        let Some(fence) = &mut config.pour.fence else { return };
        let picture = cells.picture(ui, 3);
        fence_pitch_ui(ui, cells, fence, fields);
        let is_pitch = cells.marked().is_some();

        let help = "Of the drill (for a square via, of the round one it stands in for)";
        cells.length(ui, ("Diameter", "Df"), help, unit, &mut fence.via.diameter_m, 0.1e-3..=1.0e-3);
        let help = "Copper left between the pour's edge and a fence via";
        cells.length(ui, ("Edge offset", "Ef"), help, unit, &mut fence.edge_offset_m, 0.0..=2.0e-3);
        cells.choice(ui, "Shape", "Square vias line up with the grid", &mut fence.via.shape, &shapes());
        let options =
            [(FenceMeshing::Exact, "exact".to_owned()), (FenceMeshing::Snapped, "snapped".to_owned())];
        let help = "Exact keeps the vias evenly spaced, adding a few grid lines per via. Snapped puts them on grid \
                    lines the board already has: no extra cells, but the spacing is only as even as the grid.";
        cells.choice(ui, "Meshing", help, &mut fence.meshing, &options);
        cells.finish(ui);
        diagrams::via_fence(ui, picture, config, if is_pitch { Some("Pf") } else { cells.marked() });
        if let Some(Err(e)) = &layout {
            ui.colored_label(ui.visuals().warn_fg_color, e);
        }
    });
    config.pour.fence != before
}

/// The pitch as a part of a wavelength at a frequency, or as a length.
fn fence_pitch_ui(ui: &mut Ui, cells: &mut Cells, fence: &mut StitchingFence, fields: &mut Fields) {
    let mode = match fence.pitch {
        FencePitch::Fixed(_) => PitchMode::Fixed,
        FencePitch::PerWavelength { per_wavelength: k, .. } if k == FencePitch::RF_PER_WAVELENGTH => PitchMode::Rf,
        FencePitch::PerWavelength { per_wavelength: k, .. } if k == FencePitch::EMI_PER_WAVELENGTH => PitchMode::Emi,
        FencePitch::PerWavelength { .. } => PitchMode::Custom,
    };
    let mut options =
        vec![(PitchMode::Rf, "RF (λ/20)"), (PitchMode::Emi, "EMI (λ/10)"), (PitchMode::Fixed, "fixed length")];
    if mode == PitchMode::Custom {
        options.push((mode, "custom"));
    }
    let options: Vec<_> = options.into_iter().map(|(mode, name)| (mode, name.to_owned())).collect();
    let help = "At most a part of the wavelength at the highest frequency that the fence must hold, in the dielectric \
                it passes with the highest εr. λ/20 keeps an RF pour from resonating; λ/8 to λ/10 is usual along edges \
                and against EMI.";
    let mut picked = mode;
    if cells.choice(ui, "Pitch", help, &mut picked, &options) {
        let freq_hz = match (fence.pitch, StitchingFence::default().pitch) {
            (FencePitch::PerWavelength { freq_hz, .. }, _) | (_, FencePitch::PerWavelength { freq_hz, .. }) => freq_hz,
            _ => 10.0e9,
        };
        let per = |per_wavelength| FencePitch::PerWavelength { per_wavelength, freq_hz };
        fence.pitch = match picked {
            PitchMode::Rf => per(FencePitch::RF_PER_WAVELENGTH),
            PitchMode::Emi => per(FencePitch::EMI_PER_WAVELENGTH),
            PitchMode::Custom | PitchMode::Fixed => FencePitch::Fixed(1.0e-3),
        };
    }
    let what = Editing::Fence;
    match &mut fence.pitch {
        FencePitch::Fixed(pitch_m) => {
            let help = "Between the centres of two vias";
            let unit = fields.unit;
            let add = |ui: &mut Ui| form::length(ui, unit, None, pitch_m, 0.1e-3..=10.0e-3, "Pitch length, via fence");
            cells.setting(ui, ("Length", "Pf"), help, |ui| fields.watch_as(ui, what, add).on_hover_text(help));
        }
        FencePitch::PerWavelength { per_wavelength, freq_hz } => {
            let help = "At least this many vias in one wavelength";
            let field = egui::DragValue::new(per_wavelength).range(2.0..=50.0).speed(0.1).max_decimals(1);
            let add = |ui: &mut Ui| form::number(ui, field, "Per wavelength, via fence");
            cells.setting(ui, ("Per wavelength", ""), help, |ui| fields.watch_as(ui, what, add).on_hover_text(help));

            let help = "Highest frequency that the fence must hold";
            let mut ghz = *freq_hz * 1e-9;
            let field = egui::DragValue::new(&mut ghz).range(0.1..=200.0).speed(0.1).suffix(" GHz");
            let add = |ui: &mut Ui| form::number(ui, field, "Up to, via fence");
            let field =
                cells.setting(ui, ("Up to", ""), help, |ui| fields.watch_as(ui, what, add).on_hover_text(help));
            if field.changed() {
                *freq_hz = ghz * 1e9;
            }
        }
    }
}
