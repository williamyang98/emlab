//! The plots below the board: the impedance along the trace, and the S-parameters.
//!
//! @design(trace_impedance)

use egui::{Color32, Rect, Sense, Shape, Stroke, StrokeKind, UiBuilder, vec2};
use egui_plot::{Line, LineStyle, Plot, PlotPoints, Polygon, VLine, uniform_grid_spacer};
use visualiser_ui::report::{InfoRow, PlotAxis, PlotBand, PlotExport, PlotMarker, PlotSection, PlotSeries};
use visualiser_ui::ui::{self, Tone};

use super::{PcbImportPage, draw::BoardColors, impedance::Picked, results::shown_profile, timeline::{Stop, Timeline, bar_color}};
use crate::{LumpedKind, SliceResult, TraceProfileResults, ViaJumpResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlotTab {
    Impedance,
    SParams,
}

const LEGEND_WIDTH: f32 = 150.0;

/// How a line or area of a plot looks in its legend.
#[derive(Clone, Copy)]
enum Mark {
    Line,
    Dashes,
    Area,
    /// That of what is waiting on the board.
    Square,
}

fn legend_row(ui: &mut egui::Ui, mark: Mark, color: Color32, name: &str, help: &str) {
    let row = ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(24.0, 14.0), Sense::hover());
        let ends = [rect.left_center(), rect.right_center()];
        match mark {
            Mark::Line => {
                ui.painter().line_segment(ends, Stroke::new(2.5, color));
            }
            Mark::Dashes => {
                ui.painter().extend(Shape::dashed_line(&ends, Stroke::new(2.0, color), 6.0, 3.0));
            }
            Mark::Area => {
                ui.painter().rect_filled(rect.shrink2(vec2(0.0, 2.0)), 0, color.gamma_multiply(0.3));
            }
            Mark::Square => {
                let square = Rect::from_center_size(rect.center(), vec2(10.0, 10.0));
                ui.painter().rect_stroke(square, 0, Stroke::new(1.5, color), StrokeKind::Middle);
            }
        }
        ui.label(name);
    });
    row.response.on_hover_text(help);
}

fn impedance_of(results: &TraceProfileResults, picked: Picked) -> f64 {
    match picked {
        Picked::Slice(i) => results.impedance_at(i),
        Picked::Via(i) | Picked::ViaPart(i, _) => results.via_jumps[i].z0_ohms,
    }
}

/// The impedance from port 1 to port 2 as steps `[mm, ohms]`: a line for each stretch of one colour, which starts
/// where the one before it ends.
fn steps<C: Copy + PartialEq>(stops: &[Stop], look: impl Fn(Picked) -> (C, f64)) -> Vec<(C, Vec<[f64; 2]>)> {
    let mut lines: Vec<(C, Vec<[f64; 2]>)> = Vec::new();
    for stop in stops.iter().filter(|stop| !matches!(stop.picked, Picked::ViaPart(..))) {
        let (color, z) = look(stop.picked);
        let [from, to] = stop.range_m.map(|m| m * 1e3);
        let end = lines.last().and_then(|(_, line)| line.last().copied());
        if lines.last().is_none_or(|(last, _)| *last != color) {
            lines.push((color, end.into_iter().collect()));
        }
        let Some((_, line)) = lines.last_mut() else { continue };
        match line.last_mut() {
            // Longer dashes than in many short pieces
            Some(end) if end[1] == z => end[0] = to,
            _ => line.extend([[from, z], [to, z]]),
        }
    }
    lines
}

impl PcbImportPage {
    /// What the lines of the plot are, as far as it has them.
    fn legend_ui(&self, ui: &mut egui::Ui) {
        let Some(solved) = self.solved() else {
            return;
        };
        let results = &solved.results;
        let probe = |i| ui::ViewportPalette::of_ui(ui).probe(i);
        let [first, second] = [probe(0), probe(1)];
        ui.spacing_mut().item_spacing.y = 4.0;
        if self.plot_tab == PlotTab::SParams {
            legend_row(ui, Mark::Line, first, "|S11|", "What is reflected at port 1");
            legend_row(ui, Mark::Line, second, "|S21|", "What gets through from port 1 to port 2");
            return;
        }
        let colors = BoardColors::of_ui(ui);
        let (target, tolerance) = (results.target_z0_ohms, self.tolerance_pct);
        if solved.is_complete() {
            legend_row(ui, Mark::Line, first, "TDR", "What a pulse sees from port 1, with everything connected");
        } else {
            let help = "It needs every place along the trace, and what is beside it";
            legend_row(ui, Mark::Line, colors.text_muted, "TDR (waiting)", help);
            let kinds = [
                (LumpedKind::Pad, "Pads", "What the pads on the way add to the trace"),
                (LumpedKind::Branch, "Branches", "What branches off the trace, with open ends"),
                (LumpedKind::PlaneGap, "Gaps", "The way of the return current round gaps in the plane"),
            ];
            for (kind, name, help) in kinds {
                let of_kind = || solved.beside.iter().filter(|(lumped, _)| lumped.kind == kind);
                let (n, n_solved) = (of_kind().count(), of_kind().filter(|(_, is_solved)| *is_solved).count());
                if n_solved < n {
                    let text = format!("{name}: {n_solved} of {n}");
                    legend_row(ui, Mark::Square, colors.text_muted, &text, help);
                }
            }
        }
        let looks = [
            (colors.above_target, "Above target"),
            (colors.on_target, "On target"),
            (colors.below_target, "Below target"),
        ];
        for (color, name) in looks {
            let is_there = |i| bar_color(&colors, results, Picked::Slice(i), 0.01 * tolerance) == color;
            if (0..results.samples.len()).any(is_there) {
                let help = "The impedance of the trace's cross-sections, with the detour of the return current over a gap in the plane";
                legend_row(ui, Mark::Dashes, color, name, help);
            }
        }
        if !results.via_jumps.is_empty() {
            let help = "The impedance of all of its parts together: barrel, pads, planes, bends and stubs";
            legend_row(ui, Mark::Dashes, colors.via_jump, "Via", help);
        }
        let band = format!("{target:.0} Ω ±{tolerance} %");
        legend_row(ui, Mark::Area, colors.on_target, &band, "The target and its tolerance");
    }

    /// The timeline, and the plots below it.
    pub(super) fn plots_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(solved) = self.solved() {
            let timeline = Timeline {
                solved,
                selected: self.selected(),
                tolerance: 0.01 * self.tolerance_pct,
                margins: self.timeline_margins,
            };
            let is_outdated = self.is_outdated(solved);
            let picked = timeline.show(ui, |ui| {
                if is_outdated {
                    ui::tone_chip(ui, Tone::Warn, "Outdated")
                        .on_hover_text("The settings or stackup have changed. Calculate again.");
                }
            });
            if let Some(picked) = picked {
                self.select(picked);
            }
        }
        let shown = self.plot_tab;
        let nets = self.profile_inputs().nets;
        ui::page_tabs_sides(
            ui,
            |ui| {
                for (tab, title) in
                    [(PlotTab::Impedance, "Impedance & TDR"), (PlotTab::SParams, "S-Parameters")]
                {
                    if ui::tab(ui, shown == tab, title).clicked() {
                        self.plot_tab = tab;
                    }
                }
            },
            |ui| {
                let solved = shown_profile(&self.profiles, self.running.as_ref(), &nets);
                if let Some(solved) = solved.filter(|solved| solved.is_complete()) {
                    let zs = || (0..solved.results.samples.len()).map(|i| solved.results.impedance_at(i));
                    let z_min = zs().fold(f64::INFINITY, f64::min);
                    let z_max = zs().fold(f64::NEG_INFINITY, f64::max);
                    if shown == PlotTab::Impedance {
                        let share = solved.results.share_within(0.01 * self.tolerance_pct);
                        let tone = if share >= 1.0 { Tone::Pass } else { Tone::Warn };
                        // Rounded down, so that 100 % is all of it
                        let percent = (share * 100.0 + 1e-6).floor();
                        ui::tone_label(ui, tone, format!("{percent:.0} % within ±{} %", self.tolerance_pct))
                            .on_hover_text(format!(
                                "Share of the trace's length that is near {:.0} Ω, without its vias. It has {z_min:.1} to {z_max:.1} Ω.",
                                solved.results.target_z0_ohms
                            ));
                    }
                }
            },
        );

        let missing = match self.solved() {
            None if let Some(running) = &self.running => Some(match running.partial() {
                Some(_) => "Solving the first cross-section…",
                None => "Following the trace across the board…",
            }),
            None => Some("Click Calculate to profile trace impedance & via jumps."),
            Some(solved) if self.plot_tab == PlotTab::SParams && !solved.is_complete() => {
                Some("Follows when every place along the trace is solved.")
            }
            Some(_) => None,
        };
        if let Some(missing) = missing {
            ui.centered_and_justified(|ui| ui.weak(missing));
            return;
        }
        let panel = ui.max_rect().x_range();
        let (picked, frame) = ui::padded(ui, |ui| {
            // Beside the plot, as it would cover a low one
            let mut area = ui.available_rect_before_wrap();
            let mut legend = area;
            area.max.x -= LEGEND_WIDTH;
            legend.min.x = area.max.x + 12.0;
            ui.scope_builder(UiBuilder::new().max_rect(legend), |ui| self.legend_ui(ui));
            ui.scope_builder(UiBuilder::new().max_rect(area), |ui| self.plot_ui(ui)).inner
        });
        if self.plot_tab == PlotTab::Impedance
            && let Some(frame) = frame
        {
            self.timeline_margins = [frame.left() - panel.min, panel.max - frame.right()];
        }
        if let Some(picked) = picked {
            self.select(picked);
        }
    }

    /// The plot of the chosen tab. Returns what was clicked in it, and the area between its axes.
    fn plot_ui(&self, ui: &mut egui::Ui) -> (Option<Picked>, Option<Rect>) {
        let Some(solved) = self.solved() else {
            return (None, None);
        };
        let res = &solved.results;
        let new_plot = |id: &str, x: &str, y: &str| {
            Plot::new(id.to_owned())
                .grid_color(ui::Palette::of_ui(ui).plot_axis)
                .x_axis_label(x)
                .y_axis_label(y)
        };

        let data = |title: &str, [x, y]: [&str; 2], curves: Vec<PlotSeries>| PlotExport {
            title: title.to_owned(),
            x_label: x.to_owned(),
            y_label: y.to_owned(),
            context: vec![
                InfoRow::new("Net", solved.inputs.nets.join(" and ")),
                InfoRow::new("Target", format!("{} Ω ±{} %", res.target_z0_ohms, self.tolerance_pct)),
                InfoRow::new("Length", format!("{:.2} mm", res.total_length_m * 1e3)),
                InfoRow::new("Solved", if solved.is_complete() { "completely" } else { "not yet everywhere" }),
                InfoRow::new("Settings", if self.is_outdated(solved) { "changed since" } else { "as now" }),
            ],
            curves,
            ..PlotExport::default()
        };

        let mut picked = None;
        let frame;
        match self.plot_tab {
            PlotTab::Impedance => {
                let colors = BoardColors::of_ui(ui);
                let steps = steps(&solved.stops, |picked| {
                    let color = bar_color(&colors, res, picked, 0.01 * self.tolerance_pct);
                    (color, impedance_of(res, picked))
                });
                let target = res.target_z0_ohms;
                let max_d = res.total_length_m * 1e3;
                let [low, high] =
                    [-1.0, 1.0].map(|side| target * (1.0 + side * 0.01 * self.tolerance_pct));
                let [pass, text] = [Tone::Pass.in_ui(ui), ui.visuals().text_color()];
                let tdr_color = ui::ViewportPalette::of_ui(ui).probe(0);

                let selected_via = self.selected_via;
                // A zoom isn't kept for a trace of another length
                let id = format!("pcb_import_impedance:{max_d}");
                let labels = ["Distance along trace (mm)", "Impedance (Ω)"];
                let plot = new_plot(&id, labels[0], labels[1])
                    // The TDR goes on into the port, which would leave less room for the trace
                    .default_x_bounds(0.0, max_d)
                    .y_grid_spacer(uniform_grid_spacer(|_| [100.0, 20.0, 5.0]))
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
                        for (color, points) in steps {
                            p.line(
                                Line::new("Impedance", PlotPoints::from(points))
                                    // Would fill the area between the steps
                                    .allow_band(false)
                                    .style(LineStyle::Dashed { length: 7.0 })
                                    .color(color)
                                    .width(2.0),
                            );
                        }
                        p.line(
                            Line::new("TDR", PlotPoints::from(res.tdr_by_distance_mm.clone()))
                                .color(tdr_color)
                                .width(2.5),
                        );
                        if let Some(via) = selected_via.and_then(|i| res.via_jumps.get(i)) {
                            let middle_m = via.distance_m + 0.5 * via.length_m;
                            p.vline(VLine::new("Selected via", middle_m * 1e3).color(text));
                        }
                        if selected_via.is_none()
                            && let Some(s) = res.samples.get(self.selected_slice_idx)
                        {
                            p.vline(
                                VLine::new("Selected cross-section", s.distance_m * 1e3).color(text),
                            );
                        }
                    });
                frame = *plot.transform.frame();
                ui::copy_data_button(ui, &plot.transform, || {
                    let of_places = self::steps(&solved.stops, |picked| ((), impedance_of(res, picked)));
                    let of_places = of_places.into_iter().flat_map(|(_, points)| points).collect();
                    let series =
                        [PlotSeries::solid("Trace", of_places), PlotSeries::solid("TDR", res.tdr_by_distance_mm.clone())];
                    let sections = solved.stops.iter().filter_map(|stop| {
                        let name = match stop.picked {
                            Picked::Slice(i) => format!("Cross-section {}", i + 1),
                            Picked::Via(i) => format!("Via {}", i + 1),
                            Picked::ViaPart(..) => return None,
                        };
                        let ([from, to], z) = (stop.range_m.map(|m| m * 1e3), impedance_of(res, stop.picked));
                        let curve = "Trace".to_owned();
                        Some(PlotSection { curve, name, from, to, min: z, mean: z, max: z, std: 0.0 })
                    });
                    let selected = match self.selected() {
                        Picked::Slice(i) => res.samples.get(i).map(|s| s.distance_m),
                        Picked::Via(i) | Picked::ViaPart(i, _) => {
                            res.via_jumps.get(i).map(|via| via.distance_m + 0.5 * via.length_m)
                        }
                    };
                    let line = |name: &str, axis, at| PlotMarker { name: name.to_owned(), axis, at };
                    let selected = selected.map(|at_m| line("Selected", PlotAxis::X, at_m * 1e3));
                    let name = "Within tolerance".to_owned();
                    let within = PlotBand { name, axis: PlotAxis::Y, from: low, to: high };
                    let mut export = data("Impedance", labels, series.into());
                    export.sections = sections.collect();
                    export.lines = std::iter::once(line("Target", PlotAxis::Y, target)).chain(selected).collect();
                    export.bands = vec![within];
                    export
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
                let labels = ["Frequency (GHz)", "Magnitude (dB)"];
                let plot = new_plot("pcb_import_sparams", labels[0], labels[1]);
                // Numbers at every 20 dB
                let plot = plot.y_grid_spacer(uniform_grid_spacer(|_| [100.0, 20.0, 5.0]));
                let plot = plot.show(ui, |p| {
                        p.line(Line::new("|S11|", PlotPoints::from(s11_db.clone())).color(s11_color));
                        p.line(Line::new("|S21|", PlotPoints::from(s21_db.clone())).color(s21_color));
                    });
                frame = *plot.transform.frame();
                ui::copy_data_button(ui, &plot.transform, || {
                    let series = [PlotSeries::solid("|S11|", s11_db), PlotSeries::solid("|S21|", s21_db)];
                    data("S-Parameters", labels, series.into())
                });
            }
        }
        (picked, Some(frame))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CrossSectionConfig, PcbBoard, analyze_trace_single_ended, page::timeline};

    #[test]
    fn the_impedance_is_one_path_through_the_trace_its_gap_and_its_via() {
        let board = PcbBoard::demo_4layer_single_ended();
        let results = analyze_trace_single_ended(&board, "SIG1", &CrossSectionConfig::default()).unwrap();
        let kind = |picked| match picked {
            Picked::Slice(i) if results.gap_at(i).is_some() => "gap",
            Picked::Slice(_) => "trace",
            _ => "via",
        };
        let lines = steps(&timeline::stops(&results), |picked| (kind(picked), impedance_of(&results, picked)));
        let kinds: Vec<&str> = lines.iter().map(|(kind, _)| *kind).collect();
        assert_eq!(kinds, ["trace", "gap", "trace", "via", "trace"]);
        assert!(lines.windows(2).all(|pair| pair[0].1.last() == pair[1].1.first()));
        assert_eq!(lines[0].1[0][0], 0.0);
        let end = lines[4].1.last().unwrap();
        assert!((end[0] - results.total_length_m * 1e3).abs() < 1e-6);
        assert_eq!(lines[1].1.last().unwrap()[1], results.plane_gaps[0].z0_ohms);
        assert_eq!(lines[3].1.last().unwrap()[1], results.via_jumps[0].z0_ohms);
    }
}
