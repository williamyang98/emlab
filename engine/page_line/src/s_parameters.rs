//! The S-parameters of a piece of the line between two ports, from both solvers.
//!
//! Neither solver simulates this piece. 2D gives the impedance, delay and loss of the line, and 3D measures them over
//! frequency. Both then go through the same formula, so that they can be compared, for any length and ports.

use rf_math::{Complex64, LineLoss, LineTarget};
use transmission_line_2d::LineNumbers;
use visualiser_ui::{
    report::{InfoRow, PlotData, PlotSeries},
    ui::{self, ComparedColumn, ComparedRow, LengthSetting, icon_text, icons},
};

use crate::{LOSS_GHZ, LinePage, Source};

const POINTS: u32 = 2000;
/// What a line that matches its ports sends back is shown as this, instead of as minus infinity.
const LOWEST_DB: f64 = -80.0;

/// What the line is measured with. The ports have the target impedance of the page.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub length_m: f64,
    /// Up to where it is plotted.
    pub up_to_ghz: f64,
}

impl Default for Piece {
    fn default() -> Self {
        Self { length_m: 50.0e-3, up_to_ghz: 20.0 }
    }
}

/// How much comes back and how much arrives, over frequency (GHz, dB).
#[derive(Clone, Debug, PartialEq)]
struct Curves {
    s11: Vec<[f64; 2]>,
    s21: Vec<[f64; 2]>,
}

impl Curves {
    fn new(piece: Piece, port_ohms: f64, (from, to): (f64, f64), wave_at: impl Fn(f64) -> Option<LineLoss>) -> Self {
        let (mut s11, mut s21) = (Vec::new(), Vec::new());
        for i in 0..=POINTS {
            let ghz = from + (to - from) * f64::from(i) / f64::from(POINTS);
            let Some(wave) = wave_at(ghz * 1e9) else { continue };
            let db = |s: Complex64| (20.0 * s.norm().log10()).max(LOWEST_DB);
            let [back, through] = wave.s_parameters(ghz * 1e9, piece.length_m, port_ohms);
            s11.push([ghz, db(back)]);
            s21.push([ghz, db(through)]);
        }
        Self { s11, s21 }
    }

    /// The highest S11 and the lowest S21 between two frequencies.
    fn worst(&self, (from, to): (f64, f64)) -> [Option<f64>; 2] {
        let within = |curve: &[[f64; 2]], pick: fn(f64, f64) -> f64| {
            curve.iter().filter(|p| (from..=to).contains(&p[0])).map(|p| p[1]).reduce(pick)
        };
        [within(&self.s11, f64::max), within(&self.s21, f64::min)]
    }
}

/// The curves of one solver.
struct Solved {
    source: Source,
    /// Whether they are of the design.
    is_current: bool,
    curves: Curves,
}

impl Solved {
    fn color(&self, dark_mode: bool) -> egui::Color32 {
        let color = self.source.color(dark_mode);
        if self.is_current { color } else { ui::with_alpha(color, 110) }
    }
}

impl LinePage {
    /// The curves of each solver that has some, with what is to be said about them.
    fn s_curves(&self) -> (Vec<Solved>, Vec<String>) {
        let piece = self.measurements.piece;
        let port_ohms = self.goals.value(self.port_target());
        let up_to = piece.up_to_ghz;
        let (mut solved, mut notes) = (Vec::new(), Vec::new());

        if let Some(numbers) = self.quick.results().filter(|_| self.quick_is_same_kind()).map(LineNumbers::from) {
            let loss = numbers.loss(&self.design);
            if loss.is_none() {
                notes.push(format!("{} It only has that of the dielectrics here.", self.why_no_copper_loss()));
            }
            if let Some(wave) = loss.or_else(|| numbers.dielectric_loss()) {
                let curves = Curves::new(piece, port_ohms, (LOSS_GHZ.0, up_to), |_| Some(wave));
                solved.push(Solved { source: Source::Solver2d, is_current: self.is_2d_solved(), curves });
            }
        }

        match self.fdtd_run_so_far().filter(|run| run.is_pair == self.design.is_coupled()) {
            None => notes.push("Run 3D in the Calculator to add it here.".to_owned()),
            Some(run) => {
                if let Some((from, to)) = run.results.signal_band_hz() {
                    let band = (from * 1e-9, (to * 1e-9).min(up_to));
                    if band.0 < band.1 {
                        let wave_at = |hz: f64| run.results.signal_loss_at(hz);
                        let curves = Curves::new(piece, port_ohms, band, wave_at);
                        solved.push(Solved { source: Source::Fdtd3d, is_current: run.is_current, curves });
                    } else {
                        notes.push(format!("3D only starts at {:.1} GHz.", band.0));
                    }
                } else if run.results.complete {
                    notes.push("3D only drove the even mode, which carries no differential signal.".to_owned());
                }
                if let Some(changes) = self.changes_since_3d().filter(|_| !run.is_current) {
                    notes.push(format!("3D is of the design before: {changes}"));
                }
            }
        }
        (solved, notes)
    }

    /// The impedance that the ports have.
    fn port_target(&self) -> LineTarget {
        self.design.targets()[0]
    }

    /// `S11`, or `Sdd11` for the differential signal of a pair.
    fn s_name(&self, ports: &str) -> String {
        format!("{}{ports}", if self.design.is_coupled() { "Sdd" } else { "S" })
    }

    /// What comes back and what arrives, each in a plot, as one is tens of dB below the other.
    pub(crate) fn s_parameters_ui(&mut self, ui: &mut egui::Ui) {
        let (solved, notes) = self.s_curves();
        ui::Split::left("line:s_parameters").default_size(320.0).min_size(240.0).show(ui, |ui| {
            ui::panel_stack(ui, "line:s_parameters_scroll", |ui| {
                ui::panel(ui, "Line and Ports", |ui| self.piece_form(ui));
                ui::panel(ui, "Worst Values", |ui| {
                    self.worst_ui(ui, &solved);
                    for note in &notes {
                        ui.add_space(4.0);
                        ui.weak(icon_text(icons::ICON_INFO, note));
                    }
                });
            });
        });
        let dark = ui.visuals().dark_mode;
        let plot = |ui: &mut egui::Ui, ports: &str, read: fn(&Curves) -> &Vec<[f64; 2]>| {
            let series = |one: &Solved| {
                let old = if one.is_current { "" } else { ", old design" };
                PlotSeries::solid(format!("{}{old}", one.source.name()), read(&one.curves).clone())
            };
            let name = self.s_name(ports);
            let data = PlotData {
                title: name.clone(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: format!("|{name}| (dB)"),
                series: solved.iter().map(series).collect(),
            };
            ui::padded(ui, |ui| {
                let color_of = |i: usize| solved[i].color(dark);
                ui::cartesian_plot_with(ui, ("line:s", ports), &data, color_of, |export| {
                    let length = self.designer.unit.format(self.measurements.piece.length_m);
                    let port_ohms = self.goals.value(self.port_target());
                    export.context = self.plot_context();
                    export.context.push(InfoRow::new("Length", length));
                    export.context.push(InfoRow::new("Port impedance", format!("{port_ohms} Ω")));
                });
            });
        };
        let half = 0.5 * ui.available_height();
        ui::Split::bottom("line:s11").default_size(half).min_size(140.0).leave(160.0).show(ui, |ui| {
            ui::title_bar(ui, &format!("Return {}", self.s_name("11")), |_| ());
            plot(ui, "11", |curves| &curves.s11);
        });
        ui::main_area(ui, |ui| {
            ui::title_bar(ui, &format!("Transmission {}", self.s_name("21")), |_| ());
            plot(ui, "21", |curves| &curves.s21);
        });
    }

    fn piece_form(&mut self, ui: &mut egui::Ui) {
        let unit = self.designer.unit;
        let length = LengthSetting {
            label: "Length",
            help: "Of the line between the ports. It is worked out from the impedance, delay and loss, so it can be longer \
                   than what 3D simulates",
            value_m: &mut self.measurements.piece.length_m,
            range_m: 1.0e-3..=1.0,
        };
        length.row(ui, unit, false);
        let help = "The impedance of both ports, which is the target of the design. A line that has it sends nothing back";
        let target = self.port_target();
        ui::number_row(ui, "Port impedance", help, false, self.goals.field(target));
        let up_to = egui::DragValue::new(&mut self.measurements.piece.up_to_ghz).speed(0.1).range(1.0..=LOSS_GHZ.1);
        ui::number_row(ui, "Up to", "The highest frequency", false, up_to.max_decimals(1).suffix(" GHz"));
    }

    /// The worst of each solver, over the frequencies that all of them have.
    fn worst_ui(&self, ui: &mut egui::Ui, solved: &[Solved]) {
        let ends = |one: &Solved| Some((one.curves.s11.first()?[0], one.curves.s11.last()?[0]));
        let Some(shared) = solved.iter().filter_map(ends).reduce(|a, b| (a.0.max(b.0), a.1.min(b.1))) else {
            ui.weak("Nothing is solved yet.");
            return;
        };
        let dark = ui.visuals().dark_mode;
        let sources = [Source::Solver2d, Source::Fdtd3d];
        let of = |source| solved.iter().find(|one| one.source == source);
        let columns = sources.map(|source| ComparedColumn {
            title: source.name(),
            help: source.help(),
            color: source.color(dark),
            is_current: of(source).is_none_or(|one| one.is_current),
        });
        let worst = sources.map(|source| of(source).map(|one| one.curves.worst(shared)));
        let row = |i: usize, label: String, help: &'static str| {
            // Without the sign of a zero
            let text = |db: f64| format!("{:.2}", if db > -0.005 { 0.0 } else { db });
            let cells = worst.iter().map(|worst| Some(text((*worst)?[i]?))).collect();
            ComparedRow { label, help, cells }
        };
        let rows = [
            row(0, format!("Highest {} (dB)", self.s_name("11")), "The most that comes back"),
            row(1, format!("Lowest {} (dB)", self.s_name("21")), "The least that arrives"),
        ];
        ui::comparison_table(ui, 56.0, &columns, &rows);
        ui.weak(format!("From {:.1} to {:.1} GHz", shared.0, shared.1));
    }
}

#[cfg(test)]
mod tests {
    use rf_math::LineMode;

    use super::*;

    #[test]
    fn the_curves_show_what_comes_back_and_what_arrives() {
        let piece = Piece { length_m: 50.0e-3, up_to_ghz: 20.0 };
        let wave = LineLoss::from(LineMode { z0_ohms: 60.0, eps_eff: 4.0 });
        // 3D may miss a part of the frequencies
        let curves = Curves::new(piece, 50.0, (0.1, 20.0), |hz| (hz >= 2e9).then_some(wave));
        assert!(curves.s11[0][0] >= 2.0 && curves.s11.len() == curves.s21.len());
        let [s11, s21] = curves.worst((2.0, 20.0)).map(Option::unwrap);
        // A quarter of a wave long, it looks like 72 Ω
        let back: f64 = 22.0 / 122.0;
        assert!((s11 - 20.0 * back.log10()).abs() < 0.01, "{s11}");
        assert!((s21 - 10.0 * (1.0 - back * back).log10()).abs() < 0.01, "{s21}");
        assert_eq!(curves.worst((0.0, 1.0)), [None, None]);

        let matched = Curves::new(piece, 60.0, (0.1, 20.0), |_| Some(wave));
        assert!(matched.s11.iter().all(|p| p[1] == LOWEST_DB) && matched.s21.iter().all(|p| p[1].abs() < 1e-9));
    }
}
