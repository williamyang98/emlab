//! The Impedance and 2D Cross-Section tabs: a trace's impedance profile, its plots, and one of its cuts.

use std::sync::Arc;

use egui::{Sense, Stroke};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, Polygon, VLine};
use electrostatic_2d_ui::Workbench2dData;
use visualiser_ui::ui::{self, CalculateAction, Tone, icons};

use super::{BOARD_MIN_WIDTH, PcbImportPage, count, draw::BoardColors};
use crate::{
    CrossSectionConfig, FeatureRole, PcbBoard, SectionPart, SignalNets, SliceResult, TraceAnalysis,
    TraceProfileResults, TraceSection, board::is_ground_like_net, solve_slice_for_inspector,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TraceMode {
    SingleEnded,
    Differential,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlotTab {
    Impedance,
    SParams,
}

/// What a trace profile is calculated from, besides the board.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ProfileInputs {
    /// One net, or the two of a pair.
    nets: Vec<String>,
    pub(super) config: CrossSectionConfig,
}

impl ProfileInputs {
    fn signal_nets(&self) -> SignalNets<'_> {
        match self.nets.as_slice() {
            [pos, neg] => SignalNets::Differential { pos, neg },
            nets => SignalNets::Single(nets.first().map_or("", String::as_str)),
        }
    }
}

pub(super) struct RunningProfile {
    pub(super) inputs: ProfileInputs,
    pub(super) board: Arc<PcbBoard>,
    pub(super) analysis: TraceAnalysis,
}

pub(super) struct SolvedProfile {
    pub(super) inputs: ProfileInputs,
    /// The board as it was then: its stackup can be edited since.
    pub(super) board: Arc<PcbBoard>,
    pub(super) results: TraceProfileResults,
    pub(super) sections: Vec<TraceSection>,
}

impl PcbImportPage {
    pub(super) fn auto_select_nets(&mut self) {
        let nets = self.signal_nets();
        for net in &nets {
            if let Some((partner, true)) = pair_partner(&nets, net) {
                self.mode = TraceMode::Differential;
                self.net_primary = net.clone();
                self.net_secondary = partner;
                self.target_z0_ohms = 100.0;
                return;
            }
        }
        self.mode = TraceMode::SingleEnded;
        self.net_primary = nets.first().cloned().unwrap_or_default();
        self.net_secondary = nets.get(1).cloned().unwrap_or_default();
        self.target_z0_ohms = 50.0;
    }

    /// The nets that a trace can be of.
    fn signal_nets(&self) -> Vec<String> {
        let mut nets = self.board.net_names();
        nets.retain(|n| {
            !is_ground_like_net(Some(n), FeatureRole::Unknown) && !n.starts_with("PLANE_")
        });
        nets
    }

    fn profile_inputs(&self) -> ProfileInputs {
        let mut config = self.config.clone();
        config.target_z0_ohms = Some(self.target_z0_ohms);
        let mut nets = vec![self.net_primary.clone()];
        if self.mode == TraceMode::Differential {
            nets.push(self.net_secondary.clone());
        }
        ProfileInputs { nets, config }
    }

    /// Whether the nets, settings or stackup have changed since the profile was calculated.
    fn is_outdated(&self) -> bool {
        self.solved.as_ref().is_some_and(|solved| {
            solved.inputs != self.profile_inputs() || solved.board.stackup != self.board.stackup
        })
    }

    fn start_analysis(&mut self) {
        let inputs = self.profile_inputs();
        let board = Arc::new(self.board.clone());
        let started = match inputs.signal_nets() {
            SignalNets::Single(net) => {
                TraceAnalysis::single_ended(board.clone(), net, &inputs.config)
            }
            SignalNets::Differential { pos, neg } => {
                TraceAnalysis::differential(board.clone(), pos, neg, &inputs.config)
            }
        };
        self.profile_error = None;
        match started {
            Ok(analysis) => self.running = Some(RunningProfile { inputs, board, analysis }),
            Err(e) => self.profile_error = Some(e.to_string()),
        }
    }

    /// Solves a little more of the running profile in each frame.
    pub(super) fn poll_analysis(&mut self, ctx: &egui::Context) {
        let Some(running) = &mut self.running else {
            return;
        };
        let ctx = ctx.clone();
        let is_done = match running.analysis.poll(move || ctx.request_repaint()) {
            Ok(false) => return,
            Ok(true) => Ok(()),
            Err(e) => Err(e),
        };
        let Some(running) = self.running.take() else {
            return;
        };
        match is_done.and_then(|()| running.analysis.finish()) {
            Ok(results) => {
                let sections = results.sections();
                let RunningProfile { inputs, board, .. } = running;
                self.solved = Some(SolvedProfile { inputs, board, results, sections });
                self.selected_slice_idx = 0;
                self.inspected_slice = None;
            }
            Err(e) => self.profile_error = Some(e.to_string()),
        }
    }

    pub(super) fn select_slice(&mut self, index: usize) {
        if index != self.selected_slice_idx {
            self.selected_slice_idx = index;
            self.inspected_slice = None;
        }
    }

    fn ensure_inspected_slice(&mut self) {
        let Some(solved) = &self.solved else {
            return;
        };
        let idx = self.selected_slice_idx;
        if self.inspected_slice.as_ref().is_some_and(|(i, _)| *i == idx) {
            return;
        }
        let Some(s) = solved.results.samples.get(idx) else {
            return;
        };
        if let Ok(insp) = solve_slice_for_inspector(
            &solved.board,
            s.pos,
            s.cut_dir,
            s.layer,
            solved.inputs.signal_nets(),
            &solved.inputs.config,
        ) {
            self.inspected_slice = Some((idx, insp));
        }
    }

    pub(super) fn impedance_tab_ui(&mut self, ui: &mut egui::Ui) {
        ui::Split::left("pcb_impedance:setup")
            .min_size(280.0)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_impedance:setup_scroll", |ui| {
                    self.trace_controls_ui(ui);
                    self.incomplete_board_ui(ui);
                    self.profile_ui(ui);
                });
            });
        ui::main_area(ui, |ui| {
            ui::Split::bottom("pcb_impedance:plots")
                .default_size(0.45 * ui.available_height())
                .min_size(180.0)
                .leave(220.0)
                .show(ui, |ui| self.plots_and_summary_ui(ui));
            ui::main_area(ui, |ui| self.board_canvas_ui(ui, true));
        });
    }

    fn trace_controls_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel(ui, "Trace", |ui| {
            ui.horizontal(|ui| {
                if ui
                    .selectable_value(&mut self.mode, TraceMode::SingleEnded, "Single-Ended")
                    .clicked()
                {
                    self.target_z0_ohms = 50.0;
                }
                if ui
                    .selectable_value(&mut self.mode, TraceMode::Differential, "Differential")
                    .clicked()
                {
                    self.target_z0_ohms = 100.0;
                }
            });
            let is_pair = self.mode == TraceMode::Differential;

            let nets = self.signal_nets();
            let net_before = self.net_primary.clone();
            let (label, help) = if is_pair {
                ("Net +", "The positive net of the pair. Its partner is picked if the names match.")
            } else {
                ("Net", "The net whose trace is followed from end to end, through its vias")
            };
            net_row(ui, label, help, &nets, &mut self.net_primary);
            if is_pair {
                if self.net_primary != net_before
                    && let Some((partner, _)) = pair_partner(&nets, &self.net_primary)
                {
                    self.net_secondary = partner;
                }
                let help = "The negative net of the pair. It has to run beside the positive one.";
                net_row(ui, "Net −", help, &nets, &mut self.net_secondary);
            }
            ui::setting_row(
                ui,
                "Target",
                "The impedance the trace should have. It is also that of the ports.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.target_z0_ohms)
                            .speed(0.5)
                            .range(10.0..=200.0)
                            .suffix(" Ω"),
                    )
                },
            );
            ui::setting_row(
                ui,
                "Tolerance",
                "How far from the target the impedance may be. Most board makers promise 10 %.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.tolerance_pct)
                            .speed(0.1)
                            .range(1.0..=50.0)
                            .prefix("± ")
                            .suffix(" %"),
                    )
                },
            );
            let mut step_mm = self.config.sample_step_m * 1e3;
            let step = ui::setting_row(
                ui,
                "Sample step",
                "Distance between cross-sections. Anything shorter along the trace can be missed. \
                 Where the cross-section changes is found to 1/16 of it.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut step_mm)
                            .speed(0.05)
                            .range(0.1..=5.0)
                            .suffix(" mm"),
                    )
                },
            );
            if step.changed() {
                self.config.sample_step_m = step_mm * 1e-3;
            }

            ui.add_space(6.0);
            let valid = if self.net_primary.is_empty() {
                Err("Select a signal net".to_owned())
            } else if is_pair && self.net_secondary.is_empty() {
                Err("Select both + and − nets".to_owned())
            } else if is_pair && self.net_primary == self.net_secondary {
                Err("Select two different nets".to_owned())
            } else {
                Ok(())
            };
            let right_to_left = egui::Layout::right_to_left(egui::Align::Center);
            ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), 28.0), right_to_left, |ui| {
                match ui::calculate_button(ui, self.running.is_some(), &valid) {
                    Some(CalculateAction::Calculate) => self.start_analysis(),
                    Some(CalculateAction::Cancel) => self.running = None,
                    None => {}
                }
                if let Some(running) = &self.running {
                    ui.add(ui::progress_bar(running.analysis.progress()));
                }
            });
            if let Some(error) = &self.profile_error {
                ui::tone_label(ui, Tone::Fail, error);
            }
        });
    }

    /// What was found along the trace, from port 1 to port 2.
    fn profile_ui(&mut self, ui: &mut egui::Ui) {
        let is_outdated = self.is_outdated();
        let Some(solved) = &self.solved else {
            return;
        };
        let (res, tolerance) = (&solved.results, 0.01 * self.tolerance_pct);
        let target = res.target_z0_ohms;
        let colors = BoardColors::of_ui(ui);
        let layers = &solved.board.stackup.layers;
        let layer_name = |row: usize| layers.get(row).map_or("?", |layer| layer.name.as_str());
        let mut picked = None;

        ui::title_bar(ui, "Along the Trace", |ui| {
            if is_outdated {
                ui::tone_chip(ui, Tone::Warn, "Outdated")
                    .on_hover_text("The nets, settings or stackup have changed. Calculate again.");
            }
        });
        ui::panel_body(ui, |ui| {
            ui.label(format!(
                "{} · {:.2} mm · {}",
                res.net_names.join(" / "),
                res.total_length_m * 1e3,
                count(res.via_jumps.len(), "via")
            ));
            let share = res.share_within(tolerance);
            let tone = if share >= 1.0 { Tone::Pass } else { Tone::Warn };
            // Rounded down, so that 100 % is all of it
            let percent = (share * 100.0 + 1e-6).floor();
            let summary = format!("{percent:.0} % within ±{} % of {target:.0} Ω", self.tolerance_pct);
            ui::tone_label(ui, tone, summary)
                .on_hover_text("Share of the trace's length, without its vias");
            ui.add_space(4.0);

            for section in &solved.sections {
                let z = section.worst_ohms(target);
                let (from, to) = (section.start_m * 1e3, section.end_m() * 1e3);
                let (is_selected, what, help) = match &section.part {
                    SectionPart::Trace(range) => {
                        let s = &res.samples[range.start];
                        let mut help = format!(
                            "{:.1} to {:.1} Ω, {:.3} mm wide",
                            section.z_min_ohms,
                            section.z_max_ohms,
                            s.trace_width_m * 1e3
                        );
                        if let Some(gap_m) = s.pair_gap_m {
                            help += &format!(", {:.3} mm apart", gap_m * 1e3);
                        }
                        help += &format!(", ε_eff {:.2}\nClick to select its cross-section", s.eps_eff);
                        let what = format!("{from:.2} – {to:.2} mm  {}", layer_name(s.layer));
                        (range.contains(&self.selected_slice_idx), what, help)
                    }
                    SectionPart::Via(i) => {
                        let via = &res.via_jumps[*i];
                        let mut help = format!(
                            "Its barrel, without the capacitance of its pads. At {from:.2} mm, drill Ø {:.2} mm, pad Ø {:.2} mm, antipad Ø {:.2} mm, {}",
                            via.drill_diameter_m * 1e3,
                            via.pad_diameter_m * 1e3,
                            via.antipad_radius_m * 2e3,
                            count(via.return_via_count, "return via")
                        );
                        if let Some(pitch_m) = via.via_pitch_m {
                            help += &format!(", {:.2} mm pitch", pitch_m * 1e3);
                        }
                        let [entry, exit] = [via.entry_layer, via.exit_layer].map(layer_name);
                        (false, format!("Via  {entry} → {exit}"), help)
                    }
                };
                let row = ui::list_row(ui, is_selected).show(ui, |ui| {
                    egui::Sides::new().shrink_left().truncate().show(
                        ui,
                        |ui| ui.label(what),
                        |ui| {
                            let color = colors.impedance(z, target, tolerance);
                            ui.label(egui::RichText::new(format!("{z:.1} Ω")).color(color).strong())
                        },
                    );
                });
                let row = row.response.on_hover_text(help);
                if let SectionPart::Trace(range) = &section.part
                    && row.interact(Sense::click()).clicked()
                {
                    picked = Some((range.start + range.end) / 2);
                }
            }

            if !res.caveats.is_empty() {
                ui.add_space(6.0);
            }
            for caveat in &res.caveats {
                ui.horizontal_wrapped(|ui| {
                    ui::tone_label(ui, Tone::Warn, icons::ICON_WARNING.codepoint);
                    ui.weak(caveat);
                });
            }
        });
        if let Some(index) = picked {
            self.select_slice(index);
        }
    }

    fn plots_and_summary_ui(&mut self, ui: &mut egui::Ui) {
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
                if let Some(solved) = &self.solved {
                    let zs = || solved.results.samples.iter().map(|s| s.primary_z_ohms());
                    let z_min = zs().fold(f64::INFINITY, f64::min);
                    let z_max = zs().fold(f64::NEG_INFINITY, f64::max);
                    ui.weak(format!("Traces: {z_min:.1} to {z_max:.1} Ω"));
                }
            },
        );

        let mut picked = None;
        let Some(solved) = &self.solved else {
            ui.centered_and_justified(|ui| {
                ui.weak("Click Calculate to profile trace impedance & via jumps.");
            });
            return;
        };
        let res = &solved.results;

        ui::padded(ui, |ui| match self.plot_tab {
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

                let plot = Plot::new("pcb_import_impedance_plot")
                    .legend(Legend::default())
                    .x_axis_label("Distance along trace (mm)")
                    .y_axis_label("Impedance (Ω)")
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
                        for vj in &res.via_jumps {
                            p.vline(
                                VLine::new("Vias", (vj.distance_m + 0.5 * vj.length_m) * 1e3)
                                    .color(text.gamma_multiply(0.6))
                                    .style(LineStyle::dashed_loose()),
                            );
                        }
                        if let Some(s) = res.samples.get(self.selected_slice_idx) {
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
                    let samples = res.samples.iter().enumerate();
                    picked = samples.min_by(|a, b| away(a.1).total_cmp(&away(b.1))).map(|(i, _)| i);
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
                Plot::new("pcb_import_sparams_plot")
                    .legend(Legend::default())
                    .x_axis_label("Frequency (GHz)")
                    .y_axis_label("Magnitude (dB)")
                    .show(ui, |p| {
                        p.line(Line::new("|S11|", PlotPoints::from(s11_db)));
                        p.line(Line::new("|S21|", PlotPoints::from(s21_db)));
                    });
            }
        });
        if let Some(index) = picked {
            self.select_slice(index);
        }
    }

    pub(super) fn slice_inspector_ui(&mut self, ui: &mut egui::Ui) {
        let n_slices = self.solved.as_ref().map_or(0, |solved| solved.results.samples.len());
        if n_slices == 0 {
            ui.centered_and_justified(|ui| {
                ui.weak("Run Calculate in Impedance (2D/2.5D) first, then select any slice to view its 2D electrostatic fields.");
            });
            return;
        }
        self.selected_slice_idx = self.selected_slice_idx.min(n_slices - 1);
        self.ensure_inspected_slice();
        let is_outdated = self.is_outdated();
        let data = self.inspected_slice.as_ref().map(|(_, insp)| Workbench2dData {
            scene: Some(&insp.scene),
            discrete: &insp.discrete,
            report: &insp.report,
            solutions: &insp.solutions,
        });
        let solved = self.solved.as_ref();
        let sample = solved.and_then(|solved| {
            let s = solved.results.samples.get(self.selected_slice_idx)?;
            Some((s, solved.board.stackup.layers.get(s.layer).map_or("?", |l| l.name.as_str())))
        });
        let readout = sample.map_or_else(String::new, |(s, layer)| {
            format!(
                "s = {:.2} mm  |  {}  |  Z = {:.2} Ω  |  ε_eff = {:.2}",
                s.distance_m * 1e3,
                layer,
                s.primary_z_ohms(),
                s.eps_eff
            )
        });
        let mut one_based = self.selected_slice_idx + 1;
        let title = format!("Slice {one_based} of {n_slices}");
        let problems: Vec<String> = self
            .board
            .import_problems
            .iter()
            .filter(|p| p.affects_results())
            .map(|p| format!("{p}. {}", p.effect()))
            .collect();
        self.viewport.ui_with_header(ui, data, false, |ui| {
            ui::title_bar(ui, &title, |ui| {
                if is_outdated {
                    ui::tone_chip(ui, Tone::Warn, "Outdated").on_hover_text(
                        "The nets, settings or stackup have changed. Calculate the trace again.",
                    );
                }
                if !problems.is_empty() {
                    ui::tone_chip(ui, Tone::Warn, "Incomplete board")
                        .on_hover_text(problems.join("\n"));
                }
                // The bar goes from right to left, which would put the number before the slider
                let left_to_right = egui::Layout::left_to_right(egui::Align::Center);
                ui.allocate_ui_with_layout(egui::vec2(150.0, 24.0), left_to_right, |ui| {
                    ui.add(ui::slider(&mut one_based, 1..=n_slices)).on_hover_text(&readout);
                });
                // Too narrow for both: the title stays, and the readout is in the slider's help
                if ui.available_width() > 420.0 {
                    ui.weak(&readout);
                }
            });
        });
        if one_based != self.selected_slice_idx + 1 {
            self.select_slice(one_based - 1);
        }
    }
}

/// The other net of a pair by the usual names, and whether `net` is the positive one.
fn pair_partner(nets: &[String], net: &str) -> Option<(String, bool)> {
    [("+", "-"), ("_DP", "_DN"), ("_P", "_N")].iter().find_map(|(pos, neg)| {
        let as_negative = || net.strip_suffix(neg).map(|name| (format!("{name}{pos}"), false));
        let as_positive = net.strip_suffix(pos).map(|name| (format!("{name}{neg}"), true));
        as_positive.or_else(as_negative).filter(|(partner, _)| nets.contains(partner))
    })
}

fn net_row(ui: &mut egui::Ui, label: &str, help: &str, nets: &[String], net: &mut String) {
    ui::setting_row(ui, label, help, |ui| {
        egui::ComboBox::from_id_salt(label)
            .selected_text(net.as_str())
            .show_ui(ui, |ui| {
                for n in nets {
                    ui.selectable_value(net, n.clone(), n);
                }
            })
            .response
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partner_nets_are_found_by_name() {
        let nets = ["/D+", "/D-", "CLK_P", "RX_N", "RX_P", "USB_DN", "USB_DP"].map(String::from);
        let partner = |net| pair_partner(&nets, net);
        assert_eq!(partner("/D+"), Some(("/D-".into(), true)));
        assert_eq!(partner("USB_DN"), Some(("USB_DP".into(), false)));
        assert_eq!(partner("RX_P"), Some(("RX_N".into(), true)));
        assert_eq!(partner("CLK_P"), None, "it has no partner on the board");
    }
}
