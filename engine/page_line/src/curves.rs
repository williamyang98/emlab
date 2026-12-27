//! The Curves: one size against the impedance in 2D, and what 3D measured over frequency.

use egui_plot::{HLine, Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points, VLine};
use line_design::LineConfig;
use rf_math::{LineModes, LineParam, LineTarget};
use transmission_line_3d::{LineResultKind, TransmissionLineResults};
use visualiser_ui::{
    report::{PlotData, PlotSeries},
    ui::{self, Palette, icon_text, icons},
};

use crate::{
    LinePage, Source,
    size_curve::{SizeCurve, crossings},
};

/// A plot of the Curves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CurvesView {
    #[default]
    Size,
    Impedance,
    Permittivity,
    SParameters,
    Voltages,
}

impl CurvesView {
    const ALL: [Self; 5] = [Self::Size, Self::Impedance, Self::Permittivity, Self::SParameters, Self::Voltages];

    fn name_and_help(self) -> (&'static str, &'static str) {
        match self {
            Self::Size => ("One Size", "What 2D gives over a range of one size"),
            Self::Impedance => ("Z over Frequency", "Measured in 3D. 2D has one value for all frequencies"),
            Self::Permittivity => {
                ("εr over Frequency", "The effective εr, measured in 3D. 2D has one value for all frequencies")
            }
            Self::SParameters => ("S-Parameters", "Measured in 3D"),
            Self::Voltages => ("Port Voltages", "The pulse as it passes the ports in 3D"),
        }
    }

    /// Only a single trace has its S-parameters worked out.
    fn is_offered(self, line: &LineConfig) -> bool {
        self != Self::SParameters || !line.is_coupled()
    }
}

#[derive(Default)]
pub struct Curves {
    pub view: CurvesView,
    /// What varies. The page replaces it if the line doesn't have it.
    param: Option<LineParam>,
    target: Option<LineTarget>,
    range: (f64, f64),
    curve: SizeCurve,
}

impl Curves {
    /// Keeps to what `line` has, with its own size inside the range.
    fn fit_to(&mut self, line: &LineConfig) -> (LineParam, LineTarget) {
        let (params, targets) = (line.params(), line.targets());
        let kept = self.param.filter(|param| params.contains(param));
        let param = kept.unwrap_or(params[0]);
        let size = line.param_value(param).unwrap_or(0.0);
        if kept.is_none() || size < self.range.0 || size > self.range.1 {
            self.range = line.param_bounds(param);
        }
        let target = self.target.filter(|target| targets.contains(target)).unwrap_or(targets[0]);
        (self.param, self.target) = (Some(param), Some(target));
        (param, target)
    }

    /// Varies `param` over its usual range.
    fn vary(&mut self, line: &LineConfig, param: LineParam) {
        self.param = Some(param);
        self.range = line.param_bounds(param);
    }

    /// Whether the curve of one size is complete.
    pub fn is_solved(&self) -> bool {
        !self.curve.is_running() && self.target.is_some_and(|t| !self.curve.points(t, self.range).is_empty())
    }
}

impl LinePage {
    pub(crate) fn curves_ui(&mut self, ui: &mut egui::Ui) {
        if !self.curves.view.is_offered(&self.design) {
            self.curves.view = CurvesView::Impedance;
        }
        let views = CurvesView::ALL.into_iter().filter(|view| view.is_offered(&self.design));
        ui::page_tabs(ui, |ui| {
            for view in views {
                let (name, help) = view.name_and_help();
                if ui::tab(ui, view == self.curves.view, name).on_hover_text(help).clicked() {
                    self.curves.view = view;
                }
            }
        });
        if self.curves.view == CurvesView::Size {
            self.size_ui(ui);
        } else {
            self.frequency_ui(ui);
        }
    }

    /// One size against what it does, with the form for it on the left.
    fn size_ui(&mut self, ui: &mut egui::Ui) {
        let (param, target) = self.curves.fit_to(&self.design);
        let repaint = ui.ctx().clone();
        let range = self.curves.range;
        self.curves.curve.follow(&self.design, param, range, move || repaint.request_repaint());

        ui::Split::left("line:curve").default_size(300.0).min_size(240.0).show(ui, |ui| {
            ui::panel_stack(ui, "line:curve_scroll", |ui| {
                ui::panel(ui, "Curve", |ui| self.curve_form(ui, param, target));
                ui::panel(ui, "Sizes for the Target", |ui| self.crossings_ui(ui, param, target));
            });
        });
        ui::main_area(ui, |ui| {
            let title = format!("{} by {}", target.name(), self.design.param_name(param));
            ui::title_bar(ui, &title, |ui| {
                if self.curves.curve.is_running() {
                    ui.spinner();
                }
            });
            ui::padded(ui, |ui| match self.curves.curve.error() {
                Some(why) => {
                    ui.centered_and_justified(|ui| ui.weak(icon_text(icons::ICON_ERROR, why)));
                }
                None => self.size_plot(ui, param, target),
            });
        });
    }

    fn curve_form(&mut self, ui: &mut egui::Ui, param: LineParam, target: LineTarget) {
        let line = &self.design;
        ui.label("Size");
        egui::ComboBox::from_id_salt("line:curve_param")
            .width(ui.available_width())
            .selected_text(line.param_name(param))
            .show_ui(ui, |ui| {
                for other in line.params() {
                    if ui.selectable_label(other == param, line.param_name(other)).clicked() && other != param {
                        self.curves.vary(line, other);
                    }
                }
            });
        ui.add_space(4.0);
        ui.label("Shows");
        egui::ComboBox::from_id_salt("line:curve_target")
            .width(ui.available_width())
            .selected_text(target.name())
            .show_ui(ui, |ui| {
                for other in line.targets() {
                    ui.selectable_value(&mut self.curves.target, Some(other), other.name());
                }
            });
        ui.add_space(8.0);

        let unit = self.designer.unit;
        let (start, end) = self.curves.range;
        let most = line.param_bounds(param).1.max(end);
        let (from, to) = &mut self.curves.range;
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
        ui::number_row(ui, "Target", "The dashed line in the plot", false, self.goals.field(target));
    }

    /// Every size where the curve meets the target, with a button to take it.
    fn crossings_ui(&mut self, ui: &mut egui::Ui, param: LineParam, target: LineTarget) {
        let found = crossings(&self.curves.curve.points(target, self.curves.range), self.goals.value(target));
        if found.is_empty() {
            let is_running = self.curves.curve.is_running();
            ui.weak(if is_running { "Solving…" } else { "The curve doesn't reach the target in this range." });
        }
        for size in found {
            let symbol = self.design.param_symbol(param);
            let text = format!("{symbol} = {}", self.size_text(param, size));
            egui::Sides::new().show(
                ui,
                |ui| ui.label(text),
                |ui| {
                    if ui.button("Use").on_hover_text("Give the design this size").clicked() {
                        self.design.set_param(param, size);
                    }
                },
            );
        }
    }

    fn size_text(&self, param: LineParam, size: f64) -> String {
        if param.is_length() { self.designer.unit.format(size) } else { format!("{size:.2}") }
    }

    fn size_plot(&self, ui: &mut egui::Ui, param: LineParam, target: LineTarget) {
        let dark = ui.visuals().dark_mode;
        let muted = Palette::of(dark).text_muted;
        let unit = self.designer.unit;
        let scaled = |size: f64| if param.is_length() { unit.from_m(size) } else { size };
        let points = self.curves.curve.points(target, self.curves.range);
        let formula: Vec<[f64; 2]> = points
            .iter()
            .filter_map(|&[size, _]| {
                let mut line = self.design.clone();
                line.set_param(param, size);
                Some([scaled(size), line.formula_value(target)?])
            })
            .collect();
        let size = self.design.param_value(param).map(scaled);
        let of_design = |modes: Option<LineModes>| Some([size?, target.read(&modes?)?]);
        let quick = of_design(self.quick.results_of(&self.design).map(|results| results.modes()));
        let fdtd = self.fdtd_run().filter(|run| run.is_current);
        let fdtd = of_design(fdtd.map(|run| run.results.modes()));

        let name = self.design.param_name(param);
        let x_label = if param.is_length() { format!("{name} ({})", unit.label()) } else { name };
        let y_label = match target.unit() {
            "" => target.name().to_owned(),
            unit => format!("{} ({unit})", target.name()),
        };
        Plot::new(("line:size_plot", x_label.as_str(), y_label.as_str()))
            .legend(Legend::default())
            .grid_color(Palette::of(dark).plot_axis)
            .x_axis_label(x_label)
            .y_axis_label(y_label)
            .height(ui.available_height().max(110.0))
            .show(ui, |plot| {
                if !formula.is_empty() {
                    let line = Line::new(Source::Formula.name(), PlotPoints::from(formula));
                    plot.line(line.color(Source::Formula.color(dark)).style(LineStyle::dashed_dense()));
                }
                let solved: Vec<_> = points.iter().map(|&[size, value]| [scaled(size), value]).collect();
                let color = Source::Solver2d.color(dark);
                plot.line(Line::new(Source::Solver2d.name(), PlotPoints::from(solved)).width(1.8).color(color));
                let goal = HLine::new("Target", self.goals.value(target)).color(muted);
                plot.hline(goal.style(LineStyle::dashed_loose()));
                if let Some(size) = size {
                    plot.vline(VLine::new("Design", size).color(muted).style(LineStyle::dotted_dense()));
                }
                for (source, point) in [(Source::Solver2d, quick), (Source::Fdtd3d, fdtd)] {
                    if let Some(point) = point {
                        let marker = Points::new(format!("{} of the design", source.name()), vec![point]);
                        plot.points(marker.radius(5.0).shape(MarkerShape::Circle).color(source.color(dark)));
                    }
                }
            });
    }

    /// What 3D measured, with the values of 2D and the formula across it.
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
        // The others are only of the same line while 3D is
        let quick = run.is_current.then(|| self.quick.results_of(&self.design)).flatten();
        let quick = quick.map(|results| results.modes());
        let formula = run.results.analytics.map(|formula| formula.modes());
        let (plot, sources) = frequency_plot(self.curves.view, run.results, [quick, formula]);
        let dark = ui.visuals().dark_mode;
        ui::padded(ui, |ui| match sources {
            Some(sources) => {
                ui::cartesian_plot_in_colors(ui, "line:curves", &plot, |i| sources[i].color(dark));
            }
            None => ui::cartesian_plot(ui, "line:curves", &plot),
        });
    }
}

/// A plot over frequency or time, and what each of its series is from. That is `None` where all are from 3D, so that
/// each has its own colour.
fn frequency_plot(
    view: CurvesView,
    results: &TransmissionLineResults,
    [quick, formula]: [Option<LineModes>; 2],
) -> (PlotData, Option<Vec<Source>>) {
    let zip = |t: &[f64], y: &[f64]| -> Vec<[f64; 2]> { t.iter().zip(y).map(|(&x, &v)| [x, v]).collect() };
    let mut sources = None;
    let mut with_others = |measured: Vec<(LineTarget, &Vec<[f64; 2]>)>| {
        let mut series = Vec::new();
        let mut from = Vec::new();
        for (target, curve) in measured.into_iter().filter(|(_, curve)| !curve.is_empty()) {
            series.push(PlotSeries::solid(format!("{} 3D", target.name()), curve.clone()));
            from.push(Source::Fdtd3d);
            for (source, modes) in [(Source::Solver2d, quick), (Source::Formula, formula)] {
                if let Some(value) = modes.and_then(|modes| target.read(&modes)) {
                    let ends = [curve[0], curve[curve.len() - 1]].map(|[x, _]| [x, value]);
                    series.push(PlotSeries::dashed(format!("{} {}", target.name(), source.name()), ends.to_vec()));
                    from.push(source);
                }
            }
        }
        sources = Some(from);
        series
    };
    let (x_label, y_label, series) = match (view, &results.kind) {
        (CurvesView::Permittivity, LineResultKind::SingleEnded(line)) => {
            ("Frequency (GHz)", "Effective εr", with_others(vec![(LineTarget::EpsEff, &line.eps_eff_curve)]))
        }
        (CurvesView::Permittivity, LineResultKind::Coupled(pair)) => {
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
        (CurvesView::Voltages, LineResultKind::SingleEnded(line)) => {
            let series = vec![
                PlotSeries::solid("Port 1", zip(&line.time_ns, &line.v1)),
                PlotSeries::solid("Port 2", zip(&line.time_ns, &line.v2)),
            ];
            ("Time (ns)", "V", series)
        }
        (CurvesView::Voltages, LineResultKind::Coupled(pair)) => {
            let series = vec![
                PlotSeries::solid("Port 1, first trace", zip(&pair.time_ns, &pair.v1_a)),
                PlotSeries::solid("Port 1, second trace", zip(&pair.time_ns, &pair.v1_b)),
            ];
            ("Time (ns)", "V", series)
        }
        (CurvesView::SParameters, LineResultKind::SingleEnded(line)) => {
            let series =
                vec![PlotSeries::solid("S11", line.s11_db.clone()), PlotSeries::solid("S21", line.s21_db.clone())];
            ("Frequency (GHz)", "dB", series)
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
