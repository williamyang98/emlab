//! Side-by-side comparison of the "8. Mesh Convergence" scenarios: one terminated microstrip on
//! several meshes. A table of what each mesh measured against Hammerstad-Jensen and the
//! scenarios' mesh, the cross-mesh checks, and charts of `Z0` against cell size and frequency.

use ec_fdtd_scenarios::{
    ScenarioId,
    cases::terminated_line::{
        LineMeshKind, MeshConvergence, MeshConvergencePoint, TerminatedLineSpec,
        extrapolated_z0, mesh_convergence_checks,
    },
    rf_math::microstrip_hammerstad_jensen,
};
use egui::{Align, Color32, Layout, RichText};
use egui_extras::{Column, TableBuilder};
use egui_plot::{HLine, Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points};

use visualiser_ui::report::{PlotAxis, PlotExport, PlotMarker, PlotSeries};
use visualiser_ui::ui::{self, MetricRow, Tone};

use crate::run_state_view::run_state_tone;
use crate::scenario_ui::ScenarioRunState;

/// The catalogue category holding the meshes of the terminated line.
pub const CATEGORY: &str = "8. Mesh Convergence";

pub fn is_mesh_scenario(id: ScenarioId) -> bool {
    id.category() == CATEGORY
}

/// The mesh scenarios, in catalogue order.
pub fn mesh_scenarios() -> Vec<ScenarioId> {
    ScenarioId::ALL
        .into_iter()
        .filter(|&id| is_mesh_scenario(id))
        .collect()
}

/// Which chart the comparison tab shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeshChart {
    #[default]
    CellSize,
    Spectrum,
}

/// One mesh scenario as the comparison sees it.
pub struct MeshRow<'a> {
    pub id: ScenarioId,
    pub spec: TerminatedLineSpec,
    pub state: &'a ScenarioRunState,
    pub point: Option<&'a MeshConvergencePoint>,
}

impl MeshRow<'_> {
    pub fn new<'a>(
        id: ScenarioId,
        state: &'a ScenarioRunState,
        point: Option<&'a MeshConvergencePoint>,
    ) -> MeshRow<'a> {
        let spec = id
            .default_config()
            .downcast_ref::<MeshConvergence>()
            .cloned()
            .unwrap_or_default();
        MeshRow {
            id,
            spec: point.map_or(spec, |p| p.spec.clone()),
            state,
            point,
        }
    }

    fn measured(&self) -> Option<f64> {
        self.point.and_then(|p| p.measured_ohms)
    }
}

/// Hammerstad-Jensen `Z0` of the line, known before any mesh runs.
fn theory_ohms() -> f64 {
    microstrip_hammerstad_jensen(
        TerminatedLineSpec::TRACE_WIDTH_M,
        TerminatedLineSpec::SUBSTRATE_HEIGHT_M,
        f64::from(TerminatedLineSpec::EPSILON_R),
        0.0,
    )
    .map_or(f64::NAN, |a| a.z0_ohms)
}

/// One colour per mesh, stable across the table and both charts.
fn mesh_color(dark_mode: bool, spec: &TerminatedLineSpec) -> Color32 {
    let r = spec.resolution_m / TerminatedLineSpec::SCENARIOS_RESOLUTION_M;
    let index = match spec.mesh {
        LineMeshKind::Graded if r < 0.75 => 2,
        LineMeshKind::Graded if r > 1.5 => 1,
        LineMeshKind::Graded => 0,
        LineMeshKind::Aggressive => 3,
        LineMeshKind::Uniform => 5,
    };
    ui::series(index, dark_mode)
}

/// Pass or fail colour of a check against its tolerance.
fn verdict(ui: &egui::Ui, ok: bool) -> Color32 {
    if ok { Tone::Pass } else { Tone::Fail }.in_ui(ui)
}
/// The analytic reference: neutral, so the measured meshes stand out against it.
fn theory_color(ui: &egui::Ui) -> Color32 {
    Tone::Neutral.in_ui(ui)
}

/// What each mesh measured, against Hammerstad-Jensen and the scenarios' mesh. Returns the mesh
/// whose name was clicked.
pub fn render_table(
    ui: &mut egui::Ui,
    rows: &[MeshRow<'_>],
    selected: ScenarioId,
) -> Option<ScenarioId> {
    let theory = theory_ohms();
    let reference = rows
        .iter()
        .find(|r| r.spec == TerminatedLineSpec::scenarios_mesh())
        .and_then(MeshRow::measured);
    let points: Vec<MeshConvergencePoint> = rows.iter().filter_map(|r| r.point.cloned()).collect();
    let extrapolated = extrapolated_z0(&points);
    let mut focus = None;

    let right = Layout::right_to_left(Align::Center);
    TableBuilder::new(ui)
        .id_salt("mesh_comparison:table")
        .striped(true)
        .vscroll(false)
        .cell_layout(Layout::left_to_right(Align::Center))
        .column(Column::auto().at_least(170.0))
        .column(Column::auto().at_least(70.0))
        .column(Column::auto().at_least(90.0))
        .column(Column::auto().at_least(64.0))
        .column(Column::auto().at_least(72.0))
        .column(Column::auto().at_least(84.0))
        .column(Column::remainder().at_least(44.0))
        .header(20.0, |mut header| {
            for (title, hover) in [
                ("Mesh", "Click a mesh to focus its scenario"),
                ("Cells", "Total cells, PML included"),
                ("Cell size", "Smallest and largest cell, µm"),
                ("Z0", "Median two-plane Z0 over the measured band"),
                ("vs theory", "Relative to Hammerstad-Jensen; green within the mesh's tolerance"),
                (
                    "vs scenarios",
                    "Relative to the scenarios' mesh (Graded 0.20 mm); grading alone must stay within 1%",
                ),
                ("Status", "The scenario's own checks"),
            ] {
                header.col(|ui| {
                    ui.strong(title).on_hover_text(hover);
                });
            }
        })
        .body(|mut body| {
            body.row(20.0, |mut row| {
                row.col(|ui| {
                    ui.colored_label(theory_color(ui), "Hammerstad-Jensen");
                });
                row.col(|ui| {
                    ui.weak("analytic");
                });
                row.col(|ui| {
                    ui.weak("—");
                });
                row.col(|ui| {
                    ui.with_layout(right, |ui| {
                        ui.strong(format!("{theory:.2} Ω"));
                    });
                });
                for _ in 0..3 {
                    row.col(|ui| {
                        ui.weak("—");
                    });
                }
            });

            for r in rows {
                body.row(20.0, |mut row| {
                    row.set_selected(r.id == selected);
                    row.col(|ui| {
                        let text = RichText::new(format!("■ {}", r.spec.label()))
                            .color(mesh_color(ui.visuals().dark_mode, &r.spec));
                        if ui
                            .selectable_label(r.id == selected, text)
                            .on_hover_text(r.id.label())
                            .clicked()
                        {
                            focus = Some(r.id);
                        }
                    });
                    row.col(|ui| {
                        ui.with_layout(right, |ui| match r.point {
                            Some(p) => ui.label(format_cells(p.cells)),
                            None => ui.weak("—"),
                        });
                    });
                    row.col(|ui| {
                        ui.with_layout(right, |ui| match r.point {
                            Some(p) => ui.label(format!(
                                "{:.0}–{:.0} µm",
                                p.min_cell_m * 1e6,
                                p.max_cell_m * 1e6
                            )),
                            None => ui.weak("—"),
                        });
                    });
                    row.col(|ui| {
                        ui.with_layout(right, |ui| match r.measured() {
                            Some(z) => ui.strong(format!("{z:.2} Ω")),
                            None => ui.weak("—"),
                        });
                    });
                    row.col(|ui| {
                        ui.with_layout(right, |ui| match r.measured() {
                            Some(z) => {
                                let err = z / theory - 1.0;
                                let ok = err.abs() < r.spec.z0_tolerance();
                                ui.colored_label(
                                    verdict(ui, ok),
                                    format!("{:+.1}%", 100.0 * err),
                                )
                                .on_hover_text(format!(
                                    "tolerance ±{:.1}%",
                                    100.0 * r.spec.z0_tolerance()
                                ))
                            }
                            None => ui.weak("—"),
                        });
                    });
                    row.col(|ui| {
                        ui.with_layout(right, |ui| match (r.measured(), reference) {
                            (Some(z), Some(z_ref)) => {
                                let spread = z / z_ref - 1.0;
                                let text = format!("{:+.2}%", 100.0 * spread);
                                if r.spec.resolution_m == TerminatedLineSpec::SCENARIOS_RESOLUTION_M
                                    && r.spec != TerminatedLineSpec::scenarios_mesh()
                                {
                                    ui.colored_label(
                                        verdict(ui, spread.abs() < 0.01),
                                        text,
                                    )
                                } else if r.spec == TerminatedLineSpec::scenarios_mesh() {
                                    ui.weak("reference")
                                } else {
                                    ui.label(text)
                                }
                            }
                            _ => ui.weak("—"),
                        });
                    });
                    row.col(|ui| {
                        render_state(ui, r.state);
                    });
                });
            }

            if let Some(z) = extrapolated {
                body.row(20.0, |mut row| {
                    row.col(|ui| {
                        ui.colored_label(theory_color(ui), "Extrapolated to 0 mm")
                            .on_hover_text("Richardson extrapolation of the two finest graded meshes");
                    });
                    row.col(|ui| {
                        ui.weak("—");
                    });
                    row.col(|ui| {
                        ui.weak("—");
                    });
                    row.col(|ui| {
                        ui.with_layout(right, |ui| {
                            ui.strong(format!("{z:.2} Ω"));
                        });
                    });
                    row.col(|ui| {
                        ui.with_layout(right, |ui| {
                            let err = z / theory - 1.0;
                            ui.colored_label(
                                verdict(ui, err.abs() < 0.025),
                                format!("{:+.1}%", 100.0 * err),
                            );
                        });
                    });
                    row.col(|ui| {
                        ui.weak("—");
                    });
                    row.col(|ui| {
                        ui.weak("—");
                    });
                });
            }
        });
    focus
}

fn format_cells(cells: usize) -> String {
    if cells >= 10_000 {
        format!("{:.0}k", cells as f64 / 1e3)
    } else {
        cells.to_string()
    }
}

fn render_state(ui: &mut egui::Ui, state: &ScenarioRunState) {
    let tone = run_state_tone(state).in_ui(ui);
    match state {
        ScenarioRunState::Passed => ui.colored_label(tone, "PASS"),
        ScenarioRunState::Failed => ui.colored_label(tone, "FAIL"),
        ScenarioRunState::Error(e) => ui.colored_label(tone, "ERROR").on_hover_text(e),
        ScenarioRunState::Running {
            current_step,
            target_steps,
        } => ui.colored_label(
            tone,
            format!("{}%", 100 * current_step / (*target_steps).max(1)),
        ),
        ScenarioRunState::Queued => ui.weak("queued"),
        ScenarioRunState::NotRun => ui.weak("not run"),
    };
}

/// The cross-mesh checks of [`mesh_convergence_checks`].
pub fn render_checks(ui: &mut egui::Ui, rows: &[MeshRow<'_>]) {
    let points: Vec<MeshConvergencePoint> = rows.iter().filter_map(|r| r.point.cloned()).collect();
    let checks = mesh_convergence_checks(&points);
    ui::metrics_table(
        ui,
        "mesh_comparison:checks",
        "Across meshes",
        checks.iter().map(MetricRow::from),
    );
}

/// `Z0` against the cell size at the conductors: the graded sweep with its extrapolation to zero,
/// the other gradings at the scenarios' resolution, and Hammerstad-Jensen.
pub fn render_cell_size_chart(ui: &mut egui::Ui, rows: &[MeshRow<'_>]) {
    let theory = theory_ohms();
    let mut sweep: Vec<[f64; 2]> = rows
        .iter()
        .filter(|r| r.spec.mesh == LineMeshKind::Graded)
        .filter_map(|r| Some([r.spec.resolution_m * 1e3, r.measured()?]))
        .collect();
    sweep.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let points: Vec<MeshConvergencePoint> = rows.iter().filter_map(|r| r.point.cloned()).collect();
    let extrapolated = extrapolated_z0(&points);

    let theory_col = theory_color(ui);
    let dark_mode = ui.visuals().dark_mode;
    let shown_plot = Plot::new("mesh_comparison:cell_size")
        .grid_color(ui::Palette::of_ui(ui).plot_axis)
        .legend(Legend::default())
        .x_axis_label("Cell size at the conductors (mm)")
        .y_axis_label("Z0 (Ω)")
        .include_x(0.0)
        .include_x(0.45)
        .include_y(theory - 5.0)
        .include_y(theory + 2.0)
        .show(ui, |plot| {
            plot.hline(
                HLine::new("Hammerstad-Jensen", theory)
                    .color(theory_col)
                    .style(LineStyle::dashed_dense()),
            );
            if sweep.len() >= 2 {
                plot.line(
                    Line::new("Graded sweep", PlotPoints::from(sweep.clone()))
                        .color(mesh_color(dark_mode, &TerminatedLineSpec::scenarios_mesh()))
                        .width(1.5),
                );
            }
            if let (Some(z), Some(first)) = (extrapolated, sweep.first()) {
                plot.line(
                    Line::new(
                        "Extrapolated to 0 mm",
                        PlotPoints::from(vec![[0.0, z], *first]),
                    )
                    .color(theory_col)
                    .style(LineStyle::dotted_dense()),
                );
                plot.points(
                    Points::new("Extrapolated to 0 mm", PlotPoints::from(vec![[0.0, z]]))
                        .color(theory_col)
                        .shape(MarkerShape::Cross)
                        .radius(6.0),
                );
            }
            for r in rows {
                let Some(z) = r.measured() else { continue };
                let (shape, radius, filled) = match r.spec.mesh {
                    LineMeshKind::Graded => (MarkerShape::Circle, 5.0, true),
                    LineMeshKind::Aggressive => (MarkerShape::Diamond, 8.0, false),
                    LineMeshKind::Uniform => (MarkerShape::Square, 10.0, false),
                };
                plot.points(
                    Points::new(
                        r.spec.label(),
                        PlotPoints::from(vec![[r.spec.resolution_m * 1e3, z]]),
                    )
                    .color(mesh_color(dark_mode, &r.spec))
                    .shape(shape)
                    .radius(radius)
                    .filled(filled),
                );
            }
        });
    ui::copy_data_button(ui, &shown_plot.transform, || {
        let of_mesh = |mesh: LineMeshKind| {
            let mut points: Vec<[f64; 2]> = rows
                .iter()
                .filter(|r| r.spec.mesh == mesh)
                .filter_map(|r| Some([r.spec.resolution_m * 1e3, r.measured()?]))
                .collect();
            points.sort_by(|a, b| a[0].total_cmp(&b[0]));
            PlotSeries::solid(mesh.label(), points)
        };
        let at_zero = extrapolated.map(|z| [0.0, z]);
        let at_zero = PlotSeries::solid("Extrapolated to 0 mm", Vec::from_iter(at_zero));
        PlotExport {
            title: "Z0 vs cell size".to_owned(),
            x_label: "Cell size at the conductors (mm)".to_owned(),
            y_label: "Z0 (Ω)".to_owned(),
            curves: LineMeshKind::ALL.map(of_mesh).into_iter().chain([at_zero]).collect(),
            lines: vec![theory_line(theory)],
            ..PlotExport::default()
        }
    });
}

fn theory_line(ohms: f64) -> PlotMarker {
    PlotMarker { name: "Hammerstad-Jensen".to_owned(), axis: PlotAxis::Y, at: ohms }
}

/// `Z0(f)` over the measured band for every mesh, with Hammerstad-Jensen.
pub fn render_spectrum_chart(ui: &mut egui::Ui, rows: &[MeshRow<'_>]) {
    let theory = theory_ohms();
    let theory_col = theory_color(ui);
    let dark_mode = ui.visuals().dark_mode;
    let shown_plot = Plot::new("mesh_comparison:spectrum")
        .grid_color(ui::Palette::of_ui(ui).plot_axis)
        .legend(Legend::default())
        .x_axis_label("Frequency (GHz)")
        .y_axis_label("Z0 (Ω)")
        .include_y(theory - 5.0)
        .include_y(theory + 2.0)
        .show(ui, |plot| {
            plot.hline(
                HLine::new("Hammerstad-Jensen", theory)
                    .color(theory_col)
                    .style(LineStyle::dashed_dense()),
            );
            for r in rows {
                let Some(p) = r.point else { continue };
                let color = mesh_color(dark_mode, &r.spec);
                // The measured band has holes where the planes see the same voltage; draw each
                // stretch on its own so the holes stay visible.
                for segment in contiguous(&p.z0_curve) {
                    plot.line(
                        Line::new(r.spec.label(), PlotPoints::from(segment.to_vec()))
                            .color(color)
                            .width(1.5),
                    );
                }
            }
        });
    ui::copy_data_button(ui, &shown_plot.transform, || {
        let measured = rows.iter().filter_map(|r| Some(PlotSeries::solid(r.spec.label(), r.point?.z0_curve.clone())));
        PlotExport {
            title: "Z0(f) per mesh".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "Z0 (Ω)".to_owned(),
            curves: measured.collect(),
            lines: vec![theory_line(theory)],
            ..PlotExport::default()
        }
    });
}

/// Splits a sampled curve where the spacing jumps to more than twice its smallest step.
fn contiguous(curve: &[[f64; 2]]) -> Vec<&[[f64; 2]]> {
    let step = curve
        .windows(2)
        .map(|w| w[1][0] - w[0][0])
        .fold(f64::INFINITY, f64::min);
    let mut segments = Vec::new();
    let mut start = 0;
    for i in 1..curve.len() {
        if curve[i][0] - curve[i - 1][0] > 2.0 * step {
            segments.push(&curve[start..i]);
            start = i;
        }
    }
    if start < curve.len() {
        segments.push(&curve[start..]);
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_splits_the_curve_at_holes_in_the_band() {
        let curve = [[1.0, 0.0], [1.1, 0.0], [1.2, 0.0], [2.0, 0.0], [2.1, 0.0]];
        let segments = contiguous(&curve);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].len(), 3);
        assert_eq!(segments[1].len(), 2);
        assert!(contiguous(&[]).is_empty());
    }

    #[test]
    fn every_mesh_scenario_declares_a_terminated_line_with_its_own_colour() {
        let ids = mesh_scenarios();
        assert_eq!(ids.len(), 5);
        let state = ScenarioRunState::NotRun;
        let colors: Vec<Color32> = ids
            .iter()
            .map(|&id| {
                assert!(id.default_config().downcast_ref::<MeshConvergence>().is_some());
                mesh_color(true, &MeshRow::new(id, &state, None).spec)
            })
            .collect();
        for (i, a) in colors.iter().enumerate() {
            assert!(colors[i + 1..].iter().all(|b| b != a));
        }
    }
}
