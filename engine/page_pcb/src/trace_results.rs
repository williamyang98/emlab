//! The Results tab of the trace impedance: its plots with more room than beside the board, and a table of its sections.
//!
//! @design(analysis/trace_impedance#join-it-all)

use visualiser_ui::ui::{self, Tone};

use super::{
    BOARD_MIN_WIDTH, PcbImportPage,
    impedance::{Picked, SolvedProfile},
    table::{Title, table},
};
use pcb_import::{SectionPart, TraceSection};

const TITLES: [Title; 6] = [
    ("Section", "", 150.0),
    ("Layer", "", 90.0),
    ("From", "The way along the trace from port 1", 80.0),
    ("Length", "", 80.0),
    ("Impedance", "The lowest and the highest in it", 120.0),
    ("Off target", "Where it is furthest from the target", 90.0),
];

/// What a click on a section selects: the middle of it, or its via.
fn picked_of(section: &TraceSection) -> Picked {
    match &section.part {
        SectionPart::Trace(samples) => Picked::Slice(samples.start + samples.len() / 2),
        SectionPart::Via(via) => Picked::Via(*via),
    }
}

/// Whether the place that is selected is in the section.
fn has(section: &TraceSection, selected: Picked) -> bool {
    match (&section.part, selected) {
        (SectionPart::Trace(samples), Picked::Slice(sample)) => samples.contains(&sample),
        (SectionPart::Via(own), Picked::Via(via) | Picked::ViaPart(via, _)) => *own == via,
        _ => false,
    }
}

fn layers_of(solved: &SolvedProfile, section: &TraceSection) -> String {
    match &section.part {
        SectionPart::Trace(samples) => solved.layer_name(solved.results.samples[samples.start].layer).to_owned(),
        SectionPart::Via(_) => String::new(),
    }
}

impl PcbImportPage {
    pub(super) fn trace_results_ui(&mut self, ui: &mut egui::Ui) {
        if self.solved().is_none() && self.running.is_none() {
            ui.centered_and_justified(|ui| ui.weak("Calculate a trace on the Viewer tab first."));
            return;
        }
        ui::Split::right("pcb_trace_results:details")
            .default_size(330.0)
            .min_size(290.0)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_trace_results:details_scroll", |ui| {
                    self.results_list_ui(ui);
                    self.details_ui(ui);
                    self.warnings_ui(ui);
                });
            });
        ui::main_area(ui, |ui| {
            if self.solved().is_some() {
                ui::Split::bottom("pcb_trace_results:sections")
                    .default_size(0.36 * ui.available_height())
                    .min_size(120.0)
                    .leave(270.0)
                    .show(ui, |ui| self.sections_ui(ui));
            }
            ui::main_area(ui, |ui| self.plots_ui(ui));
        });
    }

    fn sections_ui(&mut self, ui: &mut egui::Ui) {
        ui::title_bar(ui, "Sections", |_| ());
        let Some(solved) = self.solved() else { return };
        let (selected, target) = (self.selected(), solved.results.target_z0_ohms);
        let mut picked = None;
        ui::padded(ui, |ui| {
            table(ui, "pcb_trace_results:table", &TITLES, solved.sections.len(), |ui, row, column| {
                let section = &solved.sections[row];
                match column {
                    0 => {
                        let kind = match section.part {
                            SectionPart::Via(via) => format!("Via {}", via + 1),
                            SectionPart::Trace(_) if section.gap.is_some() => "Over a gap".to_owned(),
                            SectionPart::Trace(_) => "Trace".to_owned(),
                        };
                        let name = ui.selectable_label(has(section, selected), format!("{}: {kind}", row + 1));
                        if name.on_hover_text("Select it, here and on the board").clicked() {
                            picked = Some(picked_of(section));
                        }
                    }
                    1 => _ = ui.label(layers_of(solved, section)),
                    2 => _ = ui.label(format!("{:.2} mm", 1e3 * section.start_m)),
                    3 => _ = ui.label(format!("{:.2} mm", 1e3 * section.length_m)),
                    4 => {
                        let [low, high] = [section.z_min_ohms, section.z_max_ohms].map(|z| format!("{z:.1}"));
                        ui.label(if low == high { format!("{low} Ω") } else { format!("{low} to {high} Ω") });
                    }
                    _ => {
                        let percent = 100.0 * (section.worst_ohms(target) / target - 1.0);
                        let tone = if percent.abs() > self.tolerance_pct { Tone::Warn } else { Tone::Pass };
                        ui::tone_label(ui, tone, format!("{percent:+.1} %"));
                    }
                }
            });
        });
        if let Some(picked) = picked {
            self.select(picked);
        }
    }
}
