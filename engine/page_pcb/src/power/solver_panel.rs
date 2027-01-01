//! The Solver panel of DC Power: which way to solve the equations, and which one it was or is going to be, and why.
//!
//! @design(solver/electrothermal_25d#choosing-between-them)

use board_power::{Method, MethodChoice, SolvedBy, Unknowns};
use egui::DragValue;
use visualiser_ui::ui;

use crate::PcbImportPage;

const AUTOMATIC: &str = "Automatic";

/// What the two networks are solved by.
type Both = [Option<SolvedBy>; 2];

/// How `choice` solves networks that large.
fn both(choice: MethodChoice, Unknowns { current, heat }: Unknowns) -> Both {
    [current, heat].map(|unknowns| unknowns.map(|unknowns| choice.of_network(unknowns)))
}

impl PcbImportPage {
    pub(super) fn solver_panel_ui(&mut self, ui: &mut egui::Ui) {
        self.power.shows_solver = false;
        ui::foldable_panel(ui, "pcb_power:solver", "Solver", false, |ui| {
            self.power.shows_solver = true;
            method_ui(ui, &mut self.power.settings.method);
            ui.add_space(4.0);
            match self.solved_by() {
                Ok((title, both)) => {
                    ui.strong(title);
                    let rows = ["Current", "Heat"].into_iter().zip(both);
                    let rows = rows.filter_map(|(name, by)| Some((name, by?)));
                    ui::info_grid(ui, "pcb_power:solved_by", rows.map(|(name, by)| (name, format!("{}\n{}", by.method.label(), by.reason()))));
                }
                Err(why) => {
                    ui.weak(why);
                }
            }
        });
    }

    /// What the result was solved by, or what the next one will be. Otherwise why that isn't known.
    pub(super) fn solved_by(&self) -> Result<(&'static str, Both), &str> {
        let power = &self.power;
        if let Some(solved) = power.solved.as_ref().filter(|solved| !self.is_power_outdated(solved)) {
            // It may have been chosen in another way since, if that leads to the same methods
            let [current, heat] =
                [solved.results.current_solved_by, solved.results.heat_solved_by].map(|by| by.map(|by| by.unknowns));
            return Ok(("Used for this result", both(power.settings.method, Unknowns { current, heat })));
        }
        match power.previewed_mesh(&self.board) {
            Some(Ok(made)) => Ok(("For the next result", both(power.settings.method, made.mesh.unknowns))),
            Some(Err(why)) => Err(why),
            None if power.mesh_config().is_some() => Err("Splitting the board into cells to see how large it is…"),
            None => Err("How large the equations are is known once something is put on the board."),
        }
    }
}

/// `Direct: 41,210 unknowns, fewer than 100,000`.
pub(super) fn text_of(by: SolvedBy) -> String {
    format!("{}: {}", by.method.label(), by.reason())
}

fn method_ui(ui: &mut egui::Ui, MethodChoice { always, multigrid_from }: &mut MethodChoice) {
    let help = "How the equations are solved. All find the same. Direct is exact, and best for small boards. Multigrid takes less \
                time and memory for large ones. Automatic chooses for the current and the heat separately.";
    ui::setting_row(ui, "Method", help, |ui| {
        let text = always.map_or(AUTOMATIC, Method::label);
        egui::ComboBox::from_id_salt("pcb_power:method")
            .selected_text(text)
            .show_ui(ui, |ui| {
                ui.selectable_value(always, None, AUTOMATIC);
                for method in Method::ALL {
                    ui.selectable_value(always, Some(method), method.label());
                }
            })
            .response
    });
    let help = "Automatic solves by multigrid from this many unknowns on, in thousands, and directly below. Unknowns are the \
                voltages or temperatures to find. At 100 k, both take about as long on one thread, and multigrid is faster on \
                several.";
    ui.add_enabled_ui(always.is_none(), |ui| {
        let mut thousands = 1e-3 * *multigrid_from as f64;
        let field = DragValue::new(&mut thousands).speed(1.0).range(0.0..=100_000.0).max_decimals(3).suffix(" k");
        if ui::setting_row(ui, "Multigrid from", help, |ui| ui.add(field)).changed() {
            *multigrid_from = (1e3 * thousands).round() as usize;
        }
    });
}
