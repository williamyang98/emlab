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
