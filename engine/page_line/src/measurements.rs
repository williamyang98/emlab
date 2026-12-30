//! The Measurements: one size or εr against the impedance in 2D, the S-parameters, the loss, and what 3D measured over
//! frequency.

use egui_plot::{HLine, Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points, VLine};
use line_design::LineConfig;
use rf_math::{DbPerM, LineLoss, LineModes, LineParam, LineTarget};
use transmission_line_2d::LineNumbers;
use transmission_line_3d::{LineResultKind, TransmissionLineResults};
use visualiser_ui::{
    report::{InfoRow, PlotAxis, PlotData, PlotExport, PlotMarker, PlotSeries},
    ui::{self, Palette, icon_text, icons, theme},
};

use crate::{
    LOSS_GHZ, LinePage, Source,
    goals::Shown,
    s_parameters::Piece,
    size_curve::{SizeCurve, crossings},
};

/// A plot of the Measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeasurementsView {
    #[default]
    Sweep,
    SParameters,
    Loss,
    Impedance,
    Permittivity,
    Voltages,
}

impl MeasurementsView {
    const ALL: [Self; 6] =
        [Self::Sweep, Self::SParameters, Self::Loss, Self::Impedance, Self::Permittivity, Self::Voltages];

    fn name_and_help(self) -> (&'static str, &'static str) {
        match self {
            Self::Sweep => ("Parameter Sweep", "Varies one size or εr over a range, and plots what 2D gives for each value"),
            Self::Loss => ("Loss over Frequency", "What the dielectrics and the copper take of the signal: solid in 2D, dashed as 3D measured it"),
            Self::Impedance => ("Z over Frequency", "Measured in 3D. 2D has one value for all frequencies"),
            Self::Permittivity => {
                ("εr over Frequency", "The effective εr, measured in 3D. 2D has one value for all frequencies")
            }
            Self::SParameters => ("S-Parameters", "What a piece of the line sends back and lets through, in 2D and 3D"),
            Self::Voltages => ("Port Voltages", "The pulse as it passes the ports in 3D"),
        }
    }
}

#[derive(Default)]
pub struct Measurements {
    pub view: MeasurementsView,
    /// What varies. The page replaces it if the line doesn't have it.
    param: Option<LineParam>,
    shown: Option<Shown>,
    range: (f64, f64),
    curve: SizeCurve,
    /// What the S-parameters are of.
    pub piece: Piece,
}

impl Measurements {
    /// Keeps to what `line` has, with its own size inside the range.
    fn fit_to(&mut self, line: &LineConfig) -> (LineParam, Shown) {
        let (params, all) = (line.params(), Shown::all_of(line));
        let kept = self.param.filter(|param| params.contains(param));
        let param = kept.unwrap_or(params[0]);
        let size = line.param_value(param).unwrap_or(0.0);
        if kept.is_none() || size < self.range.0 || size > self.range.1 {
            self.range = line.param_bounds(param);
        }
        let shown = self.shown.filter(|shown| all.contains(shown)).unwrap_or(all[0]);
        (self.param, self.shown) = (Some(param), Some(shown));
        (param, shown)
    }

    /// Varies `param` over its usual range.
    fn vary(&mut self, line: &LineConfig, param: LineParam) {
        self.param = Some(param);
        self.range = line.param_bounds(param);
    }

    /// Whether the curve of one size is complete.
    pub fn is_solved(&self) -> bool {
        !self.curve.is_running() && !self.curve.points(self.range, |_| Some(0.0)).is_empty()
    }
}

impl LinePage {
    pub(crate) fn measurements_ui(&mut self, ui: &mut egui::Ui) {
        ui::page_tabs(ui, |ui| {
            for view in MeasurementsView::ALL {
                let (name, help) = view.name_and_help();
                if ui::tab(ui, view == self.measurements.view, name).on_hover_text(help).clicked() {
                    self.measurements.view = view;
                }
            }
        });
        match self.measurements.view {
            MeasurementsView::Sweep => self.sweep_ui(ui),
            MeasurementsView::SParameters => self.s_parameters_ui(ui),
            MeasurementsView::Loss => self.loss_ui(ui),
            _ => self.frequency_ui(ui),
        }
    }

    /// One size or εr against what it does, with the form for it on the left.
    fn sweep_ui(&mut self, ui: &mut egui::Ui) {
        let (param, shown) = self.measurements.fit_to(&self.design);
        let repaint = ui.ctx().clone();
        let range = self.measurements.range;
        self.measurements.curve.follow(&self.design, param, range, move || repaint.request_repaint());

        ui::Split::left("line:curve").default_size(300.0).min_size(240.0).show(ui, |ui| {
            ui::panel_stack(ui, "line:curve_scroll", |ui| {
                ui::panel(ui, "Sweep", |ui| self.curve_form(ui, param, shown));
                ui::panel(ui, "Values for the Target", |ui| self.crossings_ui(ui, param, shown));
            });
        });
        ui::main_area(ui, |ui| {
            let title = format!("{} by {}", self.shown_name(shown), self.design.param_name(param));
            ui::title_bar(ui, &title, |ui| {
                if self.measurements.curve.is_running() {
                    ui.spinner();
                }
            });
            ui::padded(ui, |ui| match self.measurements.curve.error() {
                Some(why) => {
                    ui.centered_and_justified(|ui| ui.weak(icon_text(icons::ICON_ERROR, why)));
                }
                None => self.size_plot(ui, param, shown),
            });
        });
    }

    fn curve_form(&mut self, ui: &mut egui::Ui, param: LineParam, shown: Shown) {
        let line = &self.design;
        let label = ui.label("Parameter").id;
        egui::ComboBox::from_id_salt("line:curve_param")
            .width(ui.available_width())
            .selected_text(line.param_name(param))
            .show_ui(ui, |ui| {
                for other in line.params() {
                    if ui.selectable_label(other == param, line.param_name(other)).clicked() && other != param {
                        self.measurements.vary(line, other);
                    }
                }
            })
            .response
            .labelled_by(label)
            .on_hover_text("What is varied along the plot. It changes nothing in the design");
        ui.add_space(4.0);
        let label = ui.label("Shows").id;
        egui::ComboBox::from_id_salt("line:curve_target")
            .width(ui.available_width())
            .selected_text(shown.name())
            .show_ui(ui, |ui| {
                for other in Shown::all_of(line) {
                    ui.selectable_value(&mut self.measurements.shown, Some(other), other.name());
                }
            })
            .response
            .labelled_by(label);
        ui.add_space(8.0);

        let unit = self.designer.unit;
        let (start, end) = self.measurements.range;
        let most = line.param_bounds(param).1.max(end);
        let (from, to) = &mut self.measurements.range;
        if param.is_length() {
            let field = |label, value_m, range_m| {
                ui::LengthSetting { label, help: "The size at this end of the curve", value_m, range_m }
            };
            field("From", from, 0.005e-3..=0.95 * end).row(ui, unit, false);
            field("To", to, 1.05 * start..=most.max(10.0e-3)).row(ui, unit, false);
        } else {
            let help = "The value at this end of the curve";
            let number = |value, range| egui::DragValue::new(value).speed(0.05).range(range).fixed_decimals(2);
            ui::number_row(ui, "From", help, false, number(from, 1.0..=0.95 * end));
            ui::number_row(ui, "To", help, false, number(to, 1.05 * start..=most.max(20.0)));
        }
        ui::number_row(ui, "Target", "The dashed line in the plot", false, self.goals.field(shown));
        if shown == Shown::Loss {
            self.loss_frequency_ui(ui);
        }
    }

    fn shown_name(&self, shown: Shown) -> String {
        match shown {
            Shown::Target(target) => target.name().to_owned(),
            Shown::Loss => format!("Loss at {} GHz", self.loss_ghz),
        }
    }

    /// The solved sizes, and what the design has there of what is shown.
    fn curve_points(&self, shown: Shown) -> Vec<[f64; 2]> {
        let read = |numbers: &LineNumbers| shown.read(numbers, &self.design, self.loss_ghz * 1e9);
        self.measurements.curve.points(self.measurements.range, read)
    }

    /// Every size where the curve meets the target, with a button to take it.
    fn crossings_ui(&mut self, ui: &mut egui::Ui, param: LineParam, shown: Shown) {
        let found = crossings(&self.curve_points(shown), self.goals.value(shown));
        if found.is_empty() {
            let is_running = self.measurements.curve.is_running();
            ui.weak(if is_running { "Solving…" } else { "The curve doesn't reach the target in this range." });
        }
        for size in found {
            let symbol = self.design.param_symbol(param);
            let text = format!("{symbol} = {}", self.size_text(param, size));
            egui::Sides::new().show(
                ui,
                |ui| ui.label(text),
                |ui| {
                    if ui.button("Use").on_hover_text("Give the design this value").clicked() {
                        self.design.set_param(param, size);
                    }
                },
            );
        }
    }

    fn size_text(&self, param: LineParam, size: f64) -> String {
        if param.is_length() { self.designer.unit.format(size) } else { format!("{size:.2}") }
    }

    /// What the plots of this page are of, for a copy of their data.
    pub(crate) fn plot_context(&self) -> Vec<InfoRow> {
        let line = &self.design;
        let kind = if line.is_coupled() { "Differential pair" } else { "Single-ended" };
        let sizes = line.params().into_iter().filter_map(|param| {
            Some(InfoRow::new(line.param_name(param), self.size_text(param, line.param_value(param)?)))
        });
        let fdtd = self.fdtd_run_so_far().map(|run| {
            if run.is_current {
                return format!("cells of {}", self.designer.unit.format(line.settings_3d.resolution_m));
            }
            format!("of the design before: {}", self.changes_since_3d().unwrap_or_default())
        });
        let fdtd = fdtd.map(|text| InfoRow::new(Source::Fdtd3d.name(), text));
        std::iter::once(InfoRow::new("Line", kind)).chain(sizes).chain(fdtd).collect()
    }

    fn size_plot(&self, ui: &mut egui::Ui, param: LineParam, shown: Shown) {
        let dark = ui.visuals().dark_mode;
        let muted = Palette::of(dark).text_muted;
        let unit = self.designer.unit;
        let scaled = |size: f64| if param.is_length() { unit.from_m(size) } else { size };
        let points = self.curve_points(shown);
        let size = self.design.param_value(param).map(scaled);
        let of_design = |value: Option<f64>| Some([size?, value?]);
        let quick = self.quick.results_of(&self.design).map(LineNumbers::from);
        let quick = of_design(quick.and_then(|numbers| shown.read(&numbers, &self.design, self.loss_ghz * 1e9)));
        let fdtd = self.fdtd_run().filter(|run| run.is_current);
        let fdtd = of_design(fdtd.and_then(|run| match shown {
            Shown::Target(target) => target.read(&run.results.modes()),
            Shown::Loss => {
                let hz = self.loss_ghz * 1e9;
                Some(run.results.signal_loss()?.db_per_m(hz).total())
            }
        }));

        let name = self.design.param_name(param);
        let x_label = if param.is_length() { format!("{name} ({})", unit.label()) } else { name };
        let y_label = match shown.unit() {
            "" => self.shown_name(shown),
            unit => format!("{} ({unit})", self.shown_name(shown)),
        };
        let solved: Vec<_> = points.iter().map(|&[size, value]| [scaled(size), value]).collect();
        let markers = [(Source::Solver2d, quick), (Source::Fdtd3d, fdtd)]
            .map(|(source, point)| (source, format!("{} of the design", source.name()), point));
        let shown_plot = Plot::new(("line:size_plot", x_label.as_str(), y_label.as_str()))
            .legend(Legend::default())
            .grid_color(Palette::of(dark).plot_axis)
            .x_axis_label(x_label.as_str())
            .y_axis_label(y_label.as_str())
            .height(ui.available_height().max(110.0))
            .show(ui, |plot| {
                let color = Source::Solver2d.color(dark);
                let line = Line::new(Source::Solver2d.name(), PlotPoints::from(solved.clone()));
                plot.line(line.width(1.8).color(color));
                let goal = HLine::new("Target", self.goals.value(shown)).color(muted);
                plot.hline(goal.style(LineStyle::dashed_loose()));
                if let Some(size) = size {
                    plot.vline(VLine::new("Design", size).color(muted).style(LineStyle::dotted_dense()));
                }
                for (source, name, point) in &markers {
                    if let Some(point) = *point {
                        let marker = Points::new(name, vec![point]);
                        plot.points(marker.radius(5.0).shape(MarkerShape::Circle).color(source.color(dark)));
                    }
                }
            });
        ui::copy_data_button(ui, &shown_plot, &self.shown_name(shown), || {
            let target = PlotMarker { name: "Target".to_owned(), axis: PlotAxis::Y, at: self.goals.value(shown) };
            let design = size.map(|at| PlotMarker { name: "Design".to_owned(), axis: PlotAxis::X, at });
            let of_design = markers.into_iter().map(|(_, name, point)| PlotSeries::solid(name, Vec::from_iter(point)));
            let series = std::iter::once(PlotSeries::solid(Source::Solver2d.name(), solved)).chain(of_design).collect();
            PlotExport {
                x_label,
                y_label,
                context: self.plot_context(),
                curves: series,
                lines: std::iter::once(target).chain(design).collect(),
                ..PlotExport::default()
            }
        });
    }

    /// What the line loses over frequency, and in which of its materials.
    fn loss_ui(&self, ui: &mut egui::Ui) {
        let numbers = self.quick.results().map(LineNumbers::from);
        ui::padded(ui, |ui| match numbers.and_then(|numbers| numbers.loss(&self.design)) {
            Some(loss) => {
                let mut plot = loss_plot(&loss);
                let parts = plot.series.len();
                if let Some(run) = self.fdtd_run_so_far().filter(|run| run.is_pair == self.design.is_coupled()) {
                    let old = if run.is_current { "" } else { ", old design" };
                    let ghz = run.results.loss_tangent_curve.iter().map(|point| point[0]).filter(|ghz| *ghz <= LOSS_GHZ.1);
                    let at = |ghz: f64| Some((ghz, run.results.signal_loss_at(ghz * 1e9)?.db_per_m(ghz * 1e9)));
                    let measured: Vec<_> = ghz.filter_map(at).collect();
                    if !measured.is_empty() {
                        let curves = LOSS_PARTS.map(|(name, read)| {
                            let curve = measured.iter().map(|(ghz, loss)| [*ghz, read(loss)]).collect();
                            PlotSeries::dashed(format!("{name} in 3D{old}"), curve)
                        });
                        plot.series.extend(curves);
                    }
                }
                // Each part has one colour in both
                let dark = ui.visuals().dark_mode;
                let color_of = |i| theme::series(i % parts, dark);
                ui::cartesian_plot_with(ui, "line:loss", &plot, color_of, |export| {
                    export.context = self.plot_context();
                });
            }
            None => {
                let why = if numbers.is_some() { self.why_no_copper_loss() } else { "2D has no results yet." };
                ui.centered_and_justified(|ui| ui.weak(why));
            }
        });
    }

    /// What 3D measured, with the values of 2D across it.
    fn frequency_ui(&mut self, ui: &mut egui::Ui) {
        let Some(run) = self.fdtd_run_so_far() else {
            ui.centered_and_justified(|ui| ui.weak("Run 3D in the Calculator to see this."));
            return;
        };
        if !run.is_current
            && let Some(changes) = self.changes_since_3d()
        {
            ui::title_bar(ui, "3D is of the design before", |ui| ui.weak(changes));
        }
        // 2D is only of the same line while 3D is
        let quick = run.is_current.then(|| self.quick.results_of(&self.design)).flatten();
        let quick = quick.map(|results| results.modes());
        let (plot, sources) = frequency_plot(self.measurements.view, run.results, quick);
        let dark = ui.visuals().dark_mode;
        let color_of = |i: usize| match &sources {
            Some(sources) => sources[i].color(dark),
            None => theme::series(i, dark),
        };
        ui::padded(ui, |ui| {
            ui::cartesian_plot_with(ui, "line:curves", &plot, color_of, |export| export.context = self.plot_context());
        });
    }
}

type ReadLoss = fn(&DbPerM) -> f64;
const LOSS_PARTS: [(&str, ReadLoss); 3] =
    [("Total", DbPerM::total), ("Dielectrics", |loss| loss.dielectric), ("Copper", |loss| loss.copper)];

fn loss_plot(loss: &LineLoss) -> PlotData {
    const POINTS: u32 = 200;
    let (from, to) = LOSS_GHZ;
    let at: Vec<_> = (0..=POINTS)
        .map(|i| from + (to - from) * f64::from(i) / f64::from(POINTS))
        .map(|ghz| (ghz, loss.db_per_m(ghz * 1e9)))
        .collect();
    let series = LOSS_PARTS.map(|(name, read)| {
        PlotSeries::solid(name, at.iter().map(|(ghz, loss)| [*ghz, read(loss)]).collect())
    });
    PlotData {
        title: MeasurementsView::Loss.name_and_help().0.to_owned(),
        x_label: "Frequency (GHz)".to_owned(),
        y_label: "Loss (dB/m)".to_owned(),
        series: series.into(),
    }
}

/// A plot over frequency or time, and what each of its series is from. That is `None` where all are from 3D, so that
/// each has its own colour.
fn frequency_plot(
    view: MeasurementsView,
    results: &TransmissionLineResults,
    quick: Option<LineModes>,
) -> (PlotData, Option<Vec<Source>>) {
    let zip = |t: &[f64], y: &[f64]| -> Vec<[f64; 2]> { t.iter().zip(y).map(|(&x, &v)| [x, v]).collect() };
    let mut sources = None;
    let mut with_others = |measured: Vec<(LineTarget, &Vec<[f64; 2]>)>| {
        let mut series = Vec::new();
        let mut from = Vec::new();
        for (target, curve) in measured.into_iter().filter(|(_, curve)| !curve.is_empty()) {
            series.push(PlotSeries::solid(format!("{} 3D", target.name()), curve.clone()));
            from.push(Source::Fdtd3d);
            if let Some(value) = quick.and_then(|modes| target.read(&modes)) {
                let ends = [curve[0], curve[curve.len() - 1]].map(|[x, _]| [x, value]);
                series.push(PlotSeries::dashed(format!("{} 2D", target.name()), ends.to_vec()));
                from.push(Source::Solver2d);
            }
        }
        sources = Some(from);
        series
    };
    let (x_label, y_label, series) = match (view, &results.kind) {
        (MeasurementsView::Permittivity, LineResultKind::SingleEnded(line)) => {
            ("Frequency (GHz)", "Effective εr", with_others(vec![(LineTarget::EpsEff, &line.eps_eff_curve)]))
        }
        (MeasurementsView::Permittivity, LineResultKind::Coupled(pair)) => {
            let mut series = with_others(vec![(LineTarget::EpsEff, &pair.eps_eff_o_curve)]);
            for one in &mut series {
                one.name = one.name.replace(LineTarget::EpsEff.name(), "Odd εr");
            }
            if !pair.eps_eff_e_curve.is_empty() {
                series.push(PlotSeries::solid("Even εr 3D", pair.eps_eff_e_curve.clone()));
                if let Some(sources) = &mut sources {
                    sources.push(Source::Fdtd3d);
                }
            }
            ("Frequency (GHz)", "Effective εr", series)
        }
        (MeasurementsView::Voltages, LineResultKind::SingleEnded(line)) => {
            let series = vec![
                PlotSeries::solid("Port 1", zip(&line.time_ns, &line.v1)),
                PlotSeries::solid("Port 2", zip(&line.time_ns, &line.v2)),
            ];
            ("Time (ns)", "V", series)
        }
        (MeasurementsView::Voltages, LineResultKind::Coupled(pair)) => {
            let series = vec![
                PlotSeries::solid("Port 1, first trace", zip(&pair.time_ns, &pair.v1_a)),
                PlotSeries::solid("Port 1, second trace", zip(&pair.time_ns, &pair.v1_b)),
            ];
            ("Time (ns)", "V", series)
        }
        (_, LineResultKind::SingleEnded(line)) => {
            ("Frequency (GHz)", "Z0 (Ω)", with_others(vec![(LineTarget::Z0, &line.z0_curve)]))
        }
        (_, LineResultKind::Coupled(pair)) => {
            let measured = vec![(LineTarget::ZDiff, &pair.z_diff_curve), (LineTarget::ZComm, &pair.z_comm_curve)];
            ("Frequency (GHz)", "Impedance (Ω)", with_others(measured))
        }
    };
    let title = view.name_and_help().0.to_owned();
    (PlotData { title, x_label: x_label.to_owned(), y_label: y_label.to_owned(), series }, sources)
}
