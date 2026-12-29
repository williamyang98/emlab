//! Diagnostic reports: summary, info rows, pass/fail metric checks, cartesian and polar plots,
//! and full-sphere radiation patterns.
//!
//! Plain data with no dependencies, shared by headless validation (`ec_fdtd_scenarios`, which
//! produces and asserts on reports) and the workbench UI (`visualiser_ui`, which draws them), so
//! a report travels from a scenario, a Rust loop or a Python script to the screen unconverted.

mod kind;

use std::fmt;

pub use kind::{ComparedWith, Tier};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricStatus {
    /// Not enough samples recorded yet to evaluate this check.
    Pending,
    Pass,
    Fail,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetricCheck {
    pub name: String,
    pub measured: String,
    pub expected: String,
    pub error: String,
    pub status: MetricStatus,
}

impl MetricCheck {
    pub fn pending(name: impl Into<String>, expected: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            measured: "—".to_owned(),
            expected: expected.into(),
            error: "pending".to_owned(),
            status: MetricStatus::Pending,
        }
    }

    pub fn evaluated(
        name: impl Into<String>,
        measured: impl Into<String>,
        expected: impl Into<String>,
        error: impl Into<String>,
        passed: bool,
    ) -> Self {
        Self {
            name: name.into(),
            measured: measured.into(),
            expected: expected.into(),
            error: error.into(),
            status: if passed {
                MetricStatus::Pass
            } else {
                MetricStatus::Fail
            },
        }
    }
}

impl fmt::Display for MetricCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { name, measured, expected, error, status } = self;
        write!(f, "[{status:?}] {name}: measured={measured} | expected={expected} | {error}")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlotSeries {
    pub name: String,
    pub points: Vec<[f64; 2]>,
    pub dashed: bool,
}

impl PlotSeries {
    pub fn solid(name: impl Into<String>, points: Vec<[f64; 2]>) -> Self {
        Self {
            name: name.into(),
            points,
            dashed: false,
        }
    }

    pub fn dashed(name: impl Into<String>, points: Vec<[f64; 2]>) -> Self {
        Self {
            name: name.into(),
            points,
            dashed: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlotData {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<PlotSeries>,
}

impl PlotData {
    /// The points as a table to paste into a spreadsheet, with tabs between the columns. Each line of the plot has a
    /// column, and those with the same x values share the one for x.
    pub fn to_table_text(&self) -> String {
        let series = self.series.iter().map(|one| (one.name.as_str(), one.points.as_slice()));
        table_text(&self.x_label, &self.y_label, series)
    }
}

/// The name and the points of a line.
type NamedPoints<'a> = (&'a str, &'a [[f64; 2]]);

fn table_text<'a>(x_label: &str, y_label: &str, series: impl Iterator<Item = NamedPoints<'a>>) -> String {
    let mut groups: Vec<Vec<NamedPoints<'a>>> = Vec::new();
    for one in series.filter(|(_, points)| !points.is_empty()) {
        let xs = || one.1.iter().map(|point| point[0]);
        match groups.iter_mut().find(|group| group[0].1.iter().map(|point| point[0]).eq(xs())) {
            Some(group) => group.push(one),
            None => groups.push(vec![one]),
        }
    }

    let y_title = |name: &str| match (name, y_label) {
        ("", label) => label.to_owned(),
        (name, "") => name.to_owned(),
        (name, label) => format!("{name}: {label}"),
    };
    let titles = groups.iter().flat_map(|group| {
        std::iter::once(x_label.to_owned()).chain(group.iter().map(|(name, _)| y_title(name)))
    });
    let mut text = titles.map(|title| title.replace(['\t', '\n', '\r'], " ")).collect::<Vec<_>>().join("\t");
    text.push('\n');
    let rows = groups.iter().map(|group| group[0].1.len()).max().unwrap_or(0);
    for row in 0..rows {
        let cells = groups.iter().flat_map(|group| {
            let x = group[0].1.get(row).map(|point| point[0]);
            std::iter::once(x).chain(group.iter().map(move |(_, points)| points.get(row).map(|point| point[1])))
        });
        text += &cells.map(cell_text).collect::<Vec<_>>().join("\t");
        text.push('\n');
    }
    text
}

/// To 10 digits, which hides what is only from rounding, such as in 0.30000000000000004. Empty without a number.
fn cell_text(value: Option<f64>) -> String {
    let Some(value) = value.filter(|value| value.is_finite()) else { return String::new() };
    format!("{value:.9e}").parse::<f64>().unwrap_or(value).to_string()
}

/// One curve on a 2D polar radiation pattern plot (`[angle_deg, value_dbi]`).
#[derive(Clone, Debug, PartialEq)]
pub struct PolarPlotSeries {
    pub name: String,
    /// Ordered `(angle_deg, value_dbi)` samples where `0°` is `+Z` (top/broadside),
    /// `+90°` is right, `180°` is `-Z` (bottom), and `-90°` / `270°` is left.
    pub points_deg_dbi: Vec<[f64; 2]>,
    pub dashed: bool,
}

impl PolarPlotSeries {
    pub fn solid(name: impl Into<String>, points_deg_dbi: Vec<[f64; 2]>) -> Self {
        Self {
            name: name.into(),
            points_deg_dbi,
            dashed: false,
        }
    }

    pub fn dashed(name: impl Into<String>, points_deg_dbi: Vec<[f64; 2]>) -> Self {
        Self {
            name: name.into(),
            points_deg_dbi,
            dashed: true,
        }
    }
}

/// 2D polar radiation pattern plot (e.g., E-plane and H-plane directivity cuts).
#[derive(Clone, Debug, PartialEq)]
pub struct PolarPlotData {
    pub title: String,
    pub unit_label: String,
    pub floor_db: f64,
    pub ceil_db: Option<f64>,
    pub series: Vec<PolarPlotSeries>,
}

impl PolarPlotData {
    /// See [`PlotData::to_table_text`].
    pub fn to_table_text(&self) -> String {
        let series = self.series.iter().map(|one| (one.name.as_str(), one.points_deg_dbi.as_slice()));
        table_text("Angle (°)", &self.unit_label, series)
    }
}

/// Full-sphere 3D far-field directivity grid (`n_theta × n_phi`) for dedicated 3D lobe rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct RadiationPattern3D {
    pub title: String,
    pub freq_hz: f64,
    pub n_theta: usize,
    pub n_phi: usize,
    /// Elevation angles `theta` in `[0, pi]` (length `n_theta`).
    pub theta_rad: Vec<f64>,
    /// Azimuth angles `phi` in `[0, 2*pi]` (length `n_phi`).
    pub phi_rad: Vec<f64>,
    /// Row-major `[it * n_phi + ip]` directivity in dBi (length `n_theta * n_phi`).
    pub directivity_dbi: Vec<f64>,
    /// Total radiated power in Watts.
    pub radiated_power_w: f64,
    /// Optional 3D origin in grid-cell coordinates (e.g. NTFF Huygens box center) for scene overlay.
    /// When `None`, the lobe layer falls back to the FDTD grid center (`0.5 * grid_size`).
    pub origin: Option<[f32; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InfoRow {
    pub label: String,
    pub value: String,
}

impl InfoRow {
    pub fn new(label: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            value: value.into(),
        }
    }
}

/// A titled general-purpose table (arbitrary columns and string rows).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TableData {
    pub title: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl TableData {
    pub fn new(
        title: impl Into<String>,
        columns: impl IntoIterator<Item = impl Into<String>>,
        rows: impl IntoIterator<Item = impl IntoIterator<Item = impl Into<String>>>,
    ) -> Self {
        Self {
            title: title.into(),
            columns: columns.into_iter().map(Into::into).collect(),
            rows: rows
                .into_iter()
                .map(|r| r.into_iter().map(Into::into).collect())
                .collect(),
        }
    }
}

/// A titled prose / notes section displayed in a page's overview.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DescriptionSection {
    pub title: String,
    pub body: String,
}

impl DescriptionSection {
    pub fn new(title: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            body: body.into(),
        }
    }
}

/// A diagnostic snapshot: from a validation scenario at any step, or supplied by a caller.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub summary: String,
    pub descriptions: Vec<DescriptionSection>,
    pub info: Vec<InfoRow>,
    pub metrics: Vec<MetricCheck>,
    pub tables: Vec<TableData>,
    pub plots: Vec<PlotData>,
}

impl Report {
    /// Whether there is nothing to show: no summary, descriptions, info rows, metrics, tables or plots.
    pub fn is_empty(&self) -> bool {
        self.summary.is_empty()
            && self.descriptions.is_empty()
            && self.info.is_empty()
            && self.metrics.is_empty()
            && self.tables.is_empty()
            && self.plots.is_empty()
    }

    /// Returns `true` when at least one metric exists and every metric has status [`MetricStatus::Pass`].
    pub fn all_passed(&self) -> bool {
        !self.metrics.is_empty() && self.metrics.iter().all(|m| m.status == MetricStatus::Pass)
    }

    pub fn failed_metrics(&self) -> Vec<&MetricCheck> {
        self.metrics
            .iter()
            .filter(|m| m.status == MetricStatus::Fail)
            .collect()
    }

    /// Asserts that all metrics passed, panicking with a readable report table on failure.
    pub fn assert_all_passed(&self, scenario_name: &str) {
        if !self.all_passed() {
            let details: Vec<String> = self
                .metrics
                .iter()
                .map(|m| format!("  {m}"))
                .collect();
            panic!(
                "Scenario '{scenario_name}' failed validation ({}):\n{}",
                self.summary,
                details.join("\n")
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plot(series: Vec<PlotSeries>) -> PlotData {
        let [title, x_label, y_label] = ["Impedance", "f (GHz)", "Z0 (Ω)"].map(str::to_owned);
        PlotData { title, x_label, y_label, series }
    }

    #[test]
    fn lines_with_the_same_x_values_share_their_column() {
        let text = plot(vec![
            PlotSeries::solid("3D", vec![[1.0, 50.5], [2.0, 51.0], [3.0, 52.0]]),
            PlotSeries::dashed("2D", vec![[1.0, 50.0], [3.0, 50.0]]),
            PlotSeries::solid("Old", vec![[1.0, 60.0], [2.0, 61.0], [3.0, 62.0]]),
            PlotSeries::solid("Not there yet", Vec::new()),
        ])
        .to_table_text();
        let expected = "f (GHz)\t3D: Z0 (Ω)\tOld: Z0 (Ω)\tf (GHz)\t2D: Z0 (Ω)\n\
                        1\t50.5\t60\t1\t50\n\
                        2\t51\t61\t3\t50\n\
                        3\t52\t62\t\t\n";
        assert_eq!(text, expected);
    }

    #[test]
    fn a_table_has_no_rounding_errors_holes_or_broken_columns() {
        let text = plot(vec![PlotSeries::solid("a\tb", vec![[0.1 + 0.2, f64::NAN], [1.5e-12, -0.25]])]).to_table_text();
        assert_eq!(text, "f (GHz)\ta b: Z0 (Ω)\n0.3\t\n0.0000000000015\t-0.25\n");
        assert_eq!(plot(Vec::new()).to_table_text(), "\n");
    }

    #[test]
    fn a_polar_plot_is_a_table_over_its_angle() {
        let plot = PolarPlotData {
            title: "Elevation".to_owned(),
            unit_label: "dBi".to_owned(),
            floor_db: -30.0,
            ceil_db: None,
            series: vec![PolarPlotSeries::solid("", vec![[-90.0, 1.0], [0.0, 7.5]])],
        };
        assert_eq!(plot.to_table_text(), "Angle (°)\tdBi\n-90\t1\n0\t7.5\n");
    }
}
