//! The plots below the board: the impedance along the trace, and the S-parameters.
//!
//! @design(trace_impedance)

use egui::Stroke;
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, Polygon, VLine, uniform_grid_spacer};
use visualiser_ui::ui::{self, Tone};

use super::{PcbImportPage, draw::BoardColors, impedance::Picked};
use crate::{SliceResult, ViaJumpResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlotTab {
    Impedance,
    SParams,
}

impl PcbImportPage {
    pub(super) fn plots_ui(&mut self, ui: &mut egui::Ui) {
        ui::page_tabs_sides(
            ui,
            |ui| {
                for (tab, title) in
                    [(PlotTab::Impedance, "Impedance & TDR"), (PlotTab::SParams, "S-Parameters")]
                {
                    if ui::tab(ui, self.plot_tab == tab, title).clicked() {
                        self.plot_tab = tab;
                    }
                }
            },
            |ui| {
                if let Some(solved) = self.profiles.shown() {
                    let zs = || (0..solved.results.samples.len()).map(|i| solved.results.impedance_at(i));
                    let z_min = zs().fold(f64::INFINITY, f64::min);
                    let z_max = zs().fold(f64::NEG_INFINITY, f64::max);
                    ui.weak(format!("Traces: {z_min:.1} to {z_max:.1} Ω"));
                }
            },
        );

        if self.solved().is_none() {
            ui.centered_and_justified(|ui| {
                ui.weak("Click Calculate to profile trace impedance & via jumps.");
            });
            return;
        }
        if let Some(picked) = ui::padded(ui, |ui| self.plot_ui(ui)) {
            self.select(picked);
        }
    }

    /// The plot of the chosen tab, and what was clicked in it.
    fn plot_ui(&self, ui: &mut egui::Ui) -> Option<Picked> {
        let solved = self.solved()?;
        let res = &solved.results;
        let new_plot = |id: &str, x: &str, y: &str| {
            Plot::new(id.to_owned())
                .grid_color(ui::Palette::of_ui(ui).plot_axis)
                .legend(Legend::default())
                .x_axis_label(x)
                .y_axis_label(y)
        };

        let mut picked = None;
        match self.plot_tab {
            PlotTab::Impedance => {
                // Flat over the stretch that each cross-section stands for, and open at the vias
                let mut lines: Vec<Vec<[f64; 2]>> = Vec::new();
                for (s, [from, to]) in res.samples.iter().zip(res.sample_ranges_m()) {
                    let (from, to, z) = (from * 1e3, to * 1e3, s.primary_z_ohms());
                    let line = lines.last_mut().filter(|line| {
                        line.last().is_some_and(|end| (from - end[0]).abs() < 1e-6)
                    });
                    match line {
                        Some(line) => match line.last_mut() {
                            Some(end) if end[1] == z => end[0] = to,
                            _ => line.extend([[from, z], [to, z]]),
                        },
                        None => lines.push(vec![[from, z], [to, z]]),
                    }
                }
                let target = res.target_z0_ohms;
                let max_d = res.total_length_m * 1e3;
                let [low, high] =
                    [-1.0, 1.0].map(|side| target * (1.0 + side * 0.01 * self.tolerance_pct));
                let [pass, text] = [Tone::Pass.in_ui(ui), ui.visuals().text_color()];
                let [line_color, tdr_color] =
                    [0, 1].map(|i| ui::ViewportPalette::of_ui(ui).probe(i));

                let gap_color = BoardColors::of_ui(ui).plane_gap;
                let selected_via = self.selected_via;
                let plot = new_plot("pcb_import_impedance", "Distance along trace (mm)", "Impedance (Ω)")
                    .show(ui, |p| {
                        let band = vec![[0.0, low], [max_d, low], [max_d, high], [0.0, high]];
                        p.polygon(
                            Polygon::new(
                                format!("Target ±{} %", self.tolerance_pct),
                                PlotPoints::from(band),
                            )
                            .fill_color(pass.gamma_multiply(0.15))
                            .stroke(Stroke::new(1.0, pass.gamma_multiply(0.5)))
                            .allow_hover(false),
                        );
                        p.line(
                            Line::new("TDR", PlotPoints::from(res.tdr_by_distance_mm.clone()))
                                .color(tdr_color),
                        );
                        for line in lines {
                            p.line(
                                Line::new("2D cross-sections", PlotPoints::from(line))
                                    // Would fill the area between the steps
                                    .allow_band(false)
                                    .color(line_color)
                                    .width(2.0),
                            );
                        }
                        for gap in &res.plane_gaps {
                            let [from, to] = gap.range_m.map(|m| m * 1e3);
                            let points = vec![[from, gap.z0_ohms], [to, gap.z0_ohms]];
                            p.line(
                                Line::new("With the way round a plane gap", PlotPoints::from(points))
                                    .color(gap_color)
                                    .width(2.0),
                            );
                        }
                        for (i, vj) in res.via_jumps.iter().enumerate() {
                            let is_selected = selected_via == Some(i);
                            p.vline(
                                VLine::new("Vias", (vj.distance_m + 0.5 * vj.length_m) * 1e3)
                                    .color(if is_selected { text } else { text.gamma_multiply(0.6) })
                                    .style(LineStyle::dashed_loose()),
                            );
                        }
                        if selected_via.is_none()
                            && let Some(s) = res.samples.get(self.selected_slice_idx)
                        {
                            p.vline(
                                VLine::new("Selected cross-section", s.distance_m * 1e3).color(text),
                            );
                        }
                    });
                if plot.response.clicked()
                    && let Some(pos) = plot.response.interact_pointer_pos()
                {
                    let clicked_m = plot.transform.value_from_position(pos).x * 1e-3;
                    let away = |s: &SliceResult| (s.distance_m - clicked_m).abs();
                    let is_on = |vj: &ViaJumpResult| {
                        (vj.distance_m..=vj.distance_m + vj.length_m).contains(&clicked_m)
                    };
                    let via = res.via_jumps.iter().position(is_on);
                    let samples = res.samples.iter().enumerate();
                    let slice = samples.min_by(|a, b| away(a.1).total_cmp(&away(b.1)));
                    picked = via.map(Picked::Via).or(slice.map(|(i, _)| Picked::Slice(i)));
                }
            }
            PlotTab::SParams => {
                let s11_db: Vec<[f64; 2]> = res
                    .freqs_hz
                    .iter()
                    .zip(&res.s11)
                    .map(|(&f, &s)| [f * 1e-9, 20.0 * s.norm().max(1e-4).log10()])
                    .collect();
                let s21_db: Vec<[f64; 2]> = res
                    .freqs_hz
                    .iter()
                    .zip(&res.s21)
                    .map(|(&f, &s)| [f * 1e-9, 20.0 * s.norm().max(1e-4).log10()])
                    .collect();
                let [s11_color, s21_color] =
                    [0, 1].map(|i| ui::ViewportPalette::of_ui(ui).probe(i));
                let plot = new_plot("pcb_import_sparams", "Frequency (GHz)", "Magnitude (dB)");
                // Numbers at every 20 dB
                let plot = plot.y_grid_spacer(uniform_grid_spacer(|_| [100.0, 20.0, 5.0]));
                plot.show(ui, |p| {
                        p.line(Line::new("|S11|", PlotPoints::from(s11_db)).color(s11_color));
                        p.line(Line::new("|S21|", PlotPoints::from(s21_db)).color(s21_color));
                    });
            }
        }
        picked
    }
}
