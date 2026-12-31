//! The panel with the details of the cross-section or via that is selected.
//!
//! @design(trace_impedance)

use visualiser_ui::ui::{self, Tone, icons};

use super::{PageSubTab, PcbImportPage, impedance::Picked};
use pcb_features::via::MAX_RETURN_VIA_DISTANCE_M;
use pcb_impedance::{PlaneGapResult, SliceResult, ViaJumpResult, ViaPart, ViaPartKind};

/// So that what is below it doesn't move with every step along the trace.
const MIN_HEIGHT: f32 = 150.0;

impl PcbImportPage {
    /// Shows nothing without a result.
    pub(super) fn details_ui(&mut self, ui: &mut egui::Ui) {
        let Some(solved) = self.solved() else {
            return;
        };
        let results = &solved.results;
        let mut is_field_wanted = false;
        let selected = self.selected();
        let title = match selected {
            Picked::Slice(_) => "Cross-Section",
            Picked::Via(_) => "Via",
            Picked::ViaPart(..) => "Part of a Via",
        };
        ui::title_bar(ui, title, |ui| {
            let button = ui.button("Show field");
            is_field_wanted = button.on_hover_text("Shows its fields in 2D Cross-Section").clicked();
        });
        ui::panel_body(ui, |ui| {
            ui.set_min_height(MIN_HEIGHT);
            ui.spacing_mut().item_spacing.y = 2.0;
            match selected {
                Picked::Slice(i) => {
                    let sample = &results.samples[i];
                    let gap = results.gap_at(i).map(|gap| &results.plane_gaps[gap]);
                    let gap = gap.map(|gap| (gap, solved.layer_name(gap.layer)));
                    cut_details_ui(ui, sample, solved.layer_name(sample.layer), gap);
                }
                Picked::Via(i) => via_details_ui(ui, &results.via_jumps[i], |layer| solved.layer_name(layer)),
                Picked::ViaPart(via, i) => {
                    let via = &results.via_jumps[via];
                    let part = &via.parts[i];
                    part_details_ui(ui, via, part, solved.layer_name(part.layer));
                }
            }
        });
        if is_field_wanted {
            self.sub_tab = PageSubTab::Slice2d;
        }
    }
}

impl PcbImportPage {
    /// What the analysis had to assume or leave out.
    pub(super) fn warnings_ui(&self, ui: &mut egui::Ui) {
        let Some(solved) = self.solved().filter(|solved| !solved.results.caveats.is_empty()) else {
            return;
        };
        ui::panel(ui, "Warnings", |ui| {
            for caveat in &solved.results.caveats {
                ui.horizontal_wrapped(|ui| {
                    ui::tone_label(ui, Tone::Warn, icons::ICON_WARNING.codepoint);
                    ui.weak(caveat);
                });
            }
        });
    }
}

fn detail_row(ui: &mut egui::Ui, label: &str, value: String) {
    egui::Sides::new().height(18.0).show(ui, |ui| ui.label(label), |ui| ui.strong(value));
}

fn cut_details_ui(ui: &mut egui::Ui, s: &SliceResult, layer: &str, gap: Option<(&PlaneGapResult, &str)>) {
    detail_row(ui, "At", format!("{:.2} mm", s.distance_m * 1e3));
    detail_row(ui, "Layer", layer.to_owned());
    if let Some((gap, plane)) = gap {
        detail_row(ui, "Gap in", plane.to_owned());
        detail_row(ui, "Impedance", format!("{:.1} Ω", gap.z0_ohms));
        detail_row(ui, "Without the detour", format!("{:.1} Ω", s.primary_z_ohms()));
        detail_row(ui, "Detour of the return", format!("+{:.2} nH", gap.inductance_h * 1e9));
        detail_row(ui, "Ground vias beside it", gap.ground_vias.len().to_string());
    } else {
        detail_row(ui, "Impedance", format!("{:.1} Ω", s.primary_z_ohms()));
    }
    if let Some(net) = s.borrowed_ground.as_ref().filter(|_| gap.is_none()) {
        detail_row(ui, "Taken as ground", net.clone());
    }
    detail_row(ui, "Trace width", format!("{:.3} mm", s.trace_width_m * 1e3));
    if let Some(gap_m) = s.pair_gap_m {
        detail_row(ui, "Gap between traces", format!("{:.3} mm", gap_m * 1e3));
    }
    detail_row(ui, "ε_eff", format!("{:.2}", s.eps_eff));
    if gap.is_some() {
        ui.add_space(4.0);
        ui.weak("The impedance is that of a line with the inductance of the detour. A pulse sees less of it, the shorter the gap is.");
    }
}

fn via_details_ui<'a>(ui: &mut egui::Ui, via: &ViaJumpResult, layer_name: impl Fn(usize) -> &'a str) {
    detail_row(ui, "At", format!("{:.2} mm", via.distance_m * 1e3));
    detail_row(ui, "Impedance", format!("{:.1} Ω", via.z0_ohms));
    detail_row(ui, "Of its barrel alone", format!("{:.1} Ω", via.core_z_ohms));
    detail_row(ui, "Drill", format!("Ø {:.2} mm", via.drill_diameter_m * 1e3));
    detail_row(ui, "Pad", format!("Ø {:.2} mm", via.pad_diameter_m * 1e3));
    for &(layer, pad_m) in via.pads.iter().filter(|(_, pad_m)| (pad_m - via.pad_diameter_m).abs() > 1e-9) {
        detail_row(ui, &format!("Pad on {}", layer_name(layer)), format!("Ø {:.2} mm", pad_m * 1e3));
    }
    detail_row(ui, "Antipad", format!("Ø {:.2} mm", via.antipad_diameter_m * 1e3));
    if let Some(pitch_m) = via.via_pitch_m {
        detail_row(ui, "Pitch", format!("{:.2} mm", pitch_m * 1e3));
    }
    let return_vias = match via.return_via_count {
        0 => format!("None that joins the planes within {:.1} mm", MAX_RETURN_VIA_DISTANCE_M * 1e3),
        n => n.to_string(),
    };
    detail_row(ui, "Return vias", return_vias);
}

/// The name of a part in a few letters.
pub(super) fn part_name(via: &ViaJumpResult, part: &ViaPart) -> &'static str {
    match part.kind {
        // The edge of a plane, or a pad that no trace is on
        ViaPartKind::Pad { .. } if ![via.entry_layer, via.exit_layer].contains(&part.layer) => "Inner",
        ViaPartKind::Trace { .. } => "Trace",
        ViaPartKind::Coupling { .. } => "Coupling",
        ViaPartKind::Pad { .. } => "Pad",
        ViaPartKind::Bend { .. } => "Bend",
        ViaPartKind::Barrel { .. } => "Barrel",
        ViaPartKind::Stub { .. } => "Stub",
    }
}

pub(super) fn part_value(part: &ViaPart) -> String {
    match part.kind {
        ViaPartKind::Coupling { farads } | ViaPartKind::Pad { farads, .. } | ViaPartKind::Stub { farads, .. } => {
            format!("{:.0} fF", farads * 1e15)
        }
        ViaPartKind::Bend { henries } => format!("{:.0} pH", henries * 1e12),
        ViaPartKind::Trace { z0_ohms, .. } | ViaPartKind::Barrel { z0_ohms, .. } => format!("{z0_ohms:.1} Ω"),
    }
}

fn part_details_ui(ui: &mut egui::Ui, via: &ViaJumpResult, part: &ViaPart, layer: &str) {
    let (what, from) = match part.kind {
        ViaPartKind::Trace { .. } => ("Impedance", "The trace beside the via, from a cut across it."),
        ViaPartKind::Coupling { .. } => {
            ("Capacitance", "Between the two sides of the pair on this layer. The pads and traces there have it, not the barrels.")
        }
        ViaPartKind::Pad { .. } => (
            "Capacitance",
            "What this layer adds to that of the barrel, from its pad or the edge of its plane. It is from the charge at the marked heights of the side view.",
        ),
        ViaPartKind::Bend { .. } => ("Inductance", "The turn from the trace into the barrel, from a formula."),
        ViaPartKind::Barrel { .. } => (
            "Impedance",
            "A line through this dielectric. The field from above is the same for each of them, apart from the permittivity.",
        ),
        ViaPartKind::Stub { .. } => {
            ("Capacitance", "Drilled beyond the trace, with an open end. The model has it as a line, and this is its capacitance at low frequency.")
        }
    };
    detail_row(ui, "Part", part_name(via, part).to_owned());
    detail_row(ui, "Layer", layer.to_owned());
    detail_row(ui, what, part_value(part));
    if part.length_m > 0.0 {
        detail_row(ui, "Length", format!("{:.3} mm", part.length_m * 1e3));
    }
    ui.add_space(4.0);
    ui.weak(from);
}
