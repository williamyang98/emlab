//! Structured evaluation report (setup info, typed pass/fail metrics, and 2D plot series)
//! shared by headless `cargo test` verification and the live `egui_plot` visualiser UI.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricStatus {
    /// Not enough samples recorded yet to evaluate this check.
    Pending,
    Pass,
    Fail,
}

#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
pub struct PlotData {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<PlotSeries>,
}

/// One curve on a 2D polar radiation pattern plot (`[angle_deg, value_dbi]`).
#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
pub struct PolarPlotData {
    pub title: String,
    pub unit_label: String,
    pub floor_db: f64,
    pub ceil_db: Option<f64>,
    pub series: Vec<PolarPlotSeries>,
}

/// Full-sphere 3D far-field directivity grid (`n_theta × n_phi`) for dedicated 3D lobe rendering.
#[derive(Clone, Debug)]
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
    pub origin: Option<[f32; 3]>,
}

#[derive(Clone, Debug)]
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

/// Complete diagnostic snapshot produced by a validation scenario at any step.
#[derive(Clone, Debug, Default)]
pub struct ScenarioReport {
    pub summary: String,
    pub info: Vec<InfoRow>,
    pub metrics: Vec<MetricCheck>,
    pub plots: Vec<PlotData>,
}

impl ScenarioReport {
    /// Returns `true` when at least one metric exists and every metric has status [`MetricStatus::Pass`].
    pub fn all_passed(&self) -> bool {
        !self.metrics.is_empty()
            && self
                .metrics
                .iter()
                .all(|m| m.status == MetricStatus::Pass)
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
                .map(|m| {
                    format!(
                        "  [{:?}] {}: measured={} | expected={} | {}",
                        m.status, m.name, m.measured, m.expected, m.error
                    )
                })
                .collect();
            panic!(
                "Scenario '{scenario_name}' failed validation ({}):\n{}",
                self.summary,
                details.join("\n")
            );
        }
    }
}
