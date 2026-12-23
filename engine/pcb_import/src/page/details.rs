//! The panel with the details of the cross-section or via that is selected.
//!
//! @design(trace_impedance)

use visualiser_ui::ui;

use super::{PageSubTab, PcbImportPage, impedance::Picked};
use crate::{PlaneGapResult, SliceResult, ViaJumpResult};

/// So that what is above it doesn't move with every step along the trace.
const MIN_HEIGHT: f32 = 150.0;

impl PcbImportPage {
    /// At the bottom of its column. Shows nothing without a result.
    pub(super) fn details_ui(&mut self, ui: &mut egui::Ui) {
        let Some(solved) = self.solved() else {
            return;
        };
        let results = &solved.results;
        let mut is_field_wanted = false;
        ui::pinned_panel(ui, "pcb_impedance:details", |ui| {
            let selected = self.selected();
            let title = match selected {
                Picked::Slice(_) => "Cross-Section",
                Picked::Via(_) => "Via",
            };
            ui::title_bar(ui, title, |ui| {
                if matches!(selected, Picked::Slice(_)) {
                    let button = ui.button("Show field");
                    is_field_wanted = button.on_hover_text("Shows its fields in 2D Cross-Section").clicked();
                }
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
                    Picked::Via(i) => via_details_ui(ui, &results.via_jumps[i]),
                }
            });
        });
        if is_field_wanted {
            self.sub_tab = PageSubTab::Slice2d;
        }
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
        detail_row(ui, "Ground vias beside it", gap.ground_vias.to_string());
    } else {
        detail_row(ui, "Impedance", format!("{:.1} Ω", s.primary_z_ohms()));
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

fn via_details_ui(ui: &mut egui::Ui, via: &ViaJumpResult) {
    detail_row(ui, "At", format!("{:.2} mm", via.distance_m * 1e3));
    detail_row(ui, "Impedance of its barrel", format!("{:.1} Ω", via.core_z_ohms));
    detail_row(ui, "Drill", format!("Ø {:.2} mm", via.drill_diameter_m * 1e3));
    detail_row(ui, "Pad", format!("Ø {:.2} mm", via.pad_diameter_m * 1e3));
    detail_row(ui, "Antipad", format!("Ø {:.2} mm", via.antipad_radius_m * 2e3));
    if let Some(pitch_m) = via.via_pitch_m {
        detail_row(ui, "Pitch", format!("{:.2} mm", pitch_m * 1e3));
    }
    let return_vias = match via.return_via_count {
        0 => format!("None within {:.1} mm", crate::profile::MAX_RETURN_VIA_DISTANCE_M * 1e3),
        n => n.to_string(),
    };
    detail_row(ui, "Return vias", return_vias);
}
