//! What the summary shows of each test, which tests a filter keeps, and the totals. Nothing here draws anything.

use std::fmt::Write as _;

use sim_report::{ComparedWith, MetricStatus, Report, Tier};
use test_catalog::{PeakMemory, Solver, TestId, TestResult, TestState};

/// How a test did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    NotRun,
    Waiting,
    /// The part that is done, from 0 to 1, if it is known.
    Running(Option<f32>),
    Passed,
    Failed,
    /// It could not run to its end.
    Error,
}

/// The verdicts that the user can filter by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    Failed,
    NotRun,
}

impl Outcome {
    pub const ALL: [Self; 3] = [Self::Failed, Self::Passed, Self::NotRun];

    pub fn label(self) -> &'static str {
        match self {
            Self::Passed => "Passed",
            Self::Failed => "Failed",
            Self::NotRun => "Not run",
        }
    }
}

impl Verdict {
    pub fn outcome(self) -> Outcome {
        match self {
            Self::Passed => Outcome::Passed,
            Self::Failed | Self::Error => Outcome::Failed,
            Self::NotRun | Self::Waiting | Self::Running(_) => Outcome::NotRun,
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::NotRun => "Not run".to_owned(),
            Self::Waiting => "Waiting".to_owned(),
            Self::Running(None) => "Running".to_owned(),
            Self::Running(Some(done)) => format!("{:.0} %", (100.0 * done).clamp(0.0, 100.0)),
            Self::Passed => "Pass".to_owned(),
            Self::Failed => "Fail".to_owned(),
            Self::Error => "Error".to_owned(),
        }
    }
}

/// One test of the summary.
#[derive(Clone, Copy)]
pub struct Row<'a> {
    pub id: TestId,
    pub verdict: Verdict,
    /// How the last run went, here or on the test's own page.
    pub report: Option<&'a Report>,
    /// The time and memory of the last run, if it was from the summary.
    pub result: Option<&'a TestResult>,
    pub error: Option<&'a str>,
    /// From 0 to 1.
    pub gpu_busy: Option<f64>,
}

impl<'a> Row<'a> {
    /// `on_page` is the last result on the test's own page, which only counts if there is none in `state`.
    pub fn new(
        id: TestId,
        state: TestState<'a>,
        on_page: Option<(&'a Report, bool)>,
        gpu_busy: Option<f64>,
    ) -> Self {
        let row = Self { id, verdict: Verdict::NotRun, report: None, result: None, error: None, gpu_busy: None };
        let verdict_of = |has_passed| if has_passed { Verdict::Passed } else { Verdict::Failed };
        match state {
            TestState::NotRun => on_page.map_or(row, |(report, has_passed)| Self {
                verdict: verdict_of(has_passed),
                report: Some(report),
                ..row
            }),
            TestState::Waiting => Self { verdict: Verdict::Waiting, ..row },
            TestState::Running(done) => Self { verdict: Verdict::Running(done), ..row },
            TestState::Done(Ok(result)) => Self {
                verdict: verdict_of(result.passed()),
                report: Some(&result.report),
                result: Some(result),
                gpu_busy,
                ..row
            },
            TestState::Done(Err(why)) => Self { verdict: Verdict::Error, error: Some(why), ..row },
        }
    }

    /// How many checks passed, and how many there are.
    pub fn checks(&self) -> Option<(usize, usize)> {
        let metrics = &self.report?.metrics;
        Some((metrics.iter().filter(|check| check.status == MetricStatus::Pass).count(), metrics.len()))
    }

    /// Building and running it.
    pub fn time_s(&self) -> Option<f64> {
        self.result.map(|result| result.build_s + result.run_s)
    }

    /// What it ran on, and how much of it was used if that is known.
    pub fn ran_on(&self) -> Option<String> {
        let result = self.result?;
        Some(match (result.workers, self.gpu_busy) {
            (Some(1), _) => "1 worker".to_owned(),
            (Some(workers), _) => format!("{workers} workers"),
            (None, Some(busy)) => format!("GPU, {:.0} % busy", 100.0 * busy),
            (None, None) => "GPU".to_owned(),
        })
    }

    /// Without that of the GPU for a test on the CPU, which can only be of the page that is drawn meanwhile.
    pub fn own_memory(&self) -> Option<PeakMemory> {
        let memory = self.result?.memory;
        Some(if self.id.needs_gpu() { memory } else { PeakMemory { gpu_bytes: 0, ..memory } })
    }

    /// The most memory of the kind that it uses most.
    pub fn memory(&self) -> Option<String> {
        let PeakMemory { cpu_bytes, gpu_bytes } = self.own_memory()?;
        match cpu_bytes.max(gpu_bytes) {
            0 => None,
            most => Some(format!("{} {}", bytes_label(most), if gpu_bytes >= cpu_bytes { "GPU" } else { "CPU" })),
        }
    }
}

/// Which tests the table shows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filter {
    /// Words that are all in the title, slug, category or solver.
    pub text: String,
    pub solver: Option<Solver>,
    pub compared_with: Option<ComparedWith>,
    pub outcome: Option<Outcome>,
}

impl Filter {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn keeps(&self, row: &Row<'_>) -> bool {
        let id = row.id;
        let is_other = self.solver.is_some_and(|solver| solver != id.solver())
            || self.compared_with.is_some_and(|with| with != id.compared_with())
            || self.outcome.is_some_and(|outcome| outcome != row.verdict.outcome());
        if is_other {
            return false;
        }
        let text = format!("{} {} {} {}", id.title(), id.slug(), id.category(), id.solver().label()).to_lowercase();
        self.text.to_lowercase().split_whitespace().all(|word| text.contains(word))
    }
}

/// The tests that a run of `rows` has: all that can run here, and those that take long only if asked for.
pub fn to_run(rows: &[Row<'_>], has_long: bool) -> Vec<TestId> {
    let ids = rows.iter().map(|row| row.id);
    ids.filter(|id| id.is_available() && (has_long || id.tier() != Tier::Long)).collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub passed: usize,
    pub failed: usize,
    pub not_run: usize,
    /// Of those with a time.
    pub time_s: f64,
}

impl Totals {
    pub fn of(rows: &[Row<'_>]) -> Self {
        let mut totals = Self::default();
        for row in rows {
            match row.verdict.outcome() {
                Outcome::Passed => totals.passed += 1,
                Outcome::Failed => totals.failed += 1,
                Outcome::NotRun => totals.not_run += 1,
            }
            totals.time_s += row.time_s().unwrap_or_default();
        }
        totals
    }

    /// Such as `40 passed · 1 failed · 25 not run · 38.2 s`.
    pub fn label(&self) -> String {
        let mut parts = Vec::new();
        for (n, what) in [(self.passed, "passed"), (self.failed, "failed"), (self.not_run, "not run")] {
            if n > 0 {
                parts.push(format!("{n} {what}"));
            }
        }
        if self.time_s > 0.0 {
            parts.push(time_label(self.time_s));
        }
        parts.join(" · ")
    }
}

pub fn time_label(seconds: f64) -> String {
    match seconds {
        ..0.9995 => format!("{:.0} ms", 1e3 * seconds),
        ..99.95 => format!("{seconds:.1} s"),
        _ => format!("{:.0} min {:02.0} s", (seconds / 60.0).floor(), (seconds % 60.0).floor()),
    }
}

pub fn bytes_label(bytes: u64) -> String {
    let mib = bytes as f64 / (1024.0 * 1024.0);
    match mib {
        ..1.0 => format!("{:.0} KiB", bytes as f64 / 1024.0),
        ..1024.0 => format!("{mib:.0} MiB"),
        _ => format!("{:.1} GiB", mib / 1024.0),
    }
}

/// `rows` as a Markdown table, for an issue or a message. `gpu` is the name of the graphics card.
pub fn to_markdown(rows: &[Row<'_>], gpu: &str) -> String {
    let mut out = format!("{}\n\nGPU: {gpu}\n\n", Totals::of(rows).label());
    out += "| Test | Result | Solver | Compared with | Checks | Time | Ran on | Memory |\n";
    out += "|---|---|---|---|---:|---:|---|---:|\n";
    for row in rows {
        let or_dash = |cell: Option<String>| cell.unwrap_or_else(|| "–".to_owned());
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            row.id.slug(),
            row.verdict.label(),
            row.id.solver().label(),
            row.id.compared_with().label(),
            or_dash(row.checks().map(|(passed, all)| format!("{passed}/{all}"))),
            or_dash(row.time_s().map(time_label)),
            or_dash(row.ran_on()),
            or_dash(row.memory()),
        );
    }
    for row in rows.iter().filter(|row| row.verdict.outcome() == Outcome::Failed) {
        let _ = writeln!(out, "\n{}:", row.id.slug());
        for why in what_failed(row) {
            let _ = writeln!(out, "- {why}");
        }
    }
    out
}

/// One line for each thing that is wrong.
pub fn what_failed(row: &Row<'_>) -> Vec<String> {
    if let Some(why) = row.error {
        return vec![why.to_owned()];
    }
    if let Some(result) = row.result {
        return result.failures();
    }
    let checks = row.report.iter().flat_map(|report| &report.metrics);
    checks.filter(|check| check.status != MetricStatus::Pass).map(ToString::to_string).collect()
}

#[cfg(test)]
mod tests {
    use sim_report::MetricCheck;

    use super::*;

    fn id(slug: &str) -> TestId {
        TestId::from_slug(slug).unwrap()
    }

    fn report(statuses: &[MetricStatus]) -> Report {
        let check = |&status: &MetricStatus| MetricCheck {
            name: "Z0".to_owned(),
            measured: "52 Ω".to_owned(),
            expected: "50 Ω".to_owned(),
            error: "4 %".to_owned(),
            status,
        };
        Report { metrics: statuses.iter().map(check).collect(), ..Report::default() }
    }

    fn result(statuses: &[MetricStatus]) -> TestResult {
        TestResult {
            report: report(statuses),
            converged: true,
            build_s: 0.5,
            run_s: 1.75,
            steps: Some(100),
            cells: Some([10, 20, 30]),
            memory: PeakMemory { cpu_bytes: 3 << 20, gpu_bytes: 40 << 20 },
            workers: None,
        }
    }

    fn not_run(id: TestId) -> Row<'static> {
        Row::new(id, TestState::NotRun, None, None)
    }

    fn all() -> Vec<Row<'static>> {
        TestId::all().map(not_run).collect()
    }

    #[test]
    fn a_filter_keeps_what_has_all_of_it() {
        let kept = |filter: Filter| all().into_iter().filter(|row| filter.keeps(row)).count();
        assert_eq!(kept(Filter::default()), TestId::all().count());
        assert_eq!(kept(Filter { text: "COAX_via cells_".to_owned(), ..Filter::default() }), 4);
        let solver = Some(Solver::Electrostatic2d);
        let vias_in_2d = Filter { text: "coax_via".to_owned(), solver, ..Filter::default() };
        assert_eq!(kept(vias_in_2d), 0);
        let one_thread = Filter { compared_with: Some(ComparedWith::OneThread), ..Filter::default() };
        assert_eq!(kept(one_thread), 3);
        assert_eq!(kept(Filter { outcome: Some(Outcome::Passed), ..Filter::default() }), 0);
    }

    #[test]
    fn a_run_leaves_out_the_long_ones_unless_asked() {
        let (rows, coax) = (all(), id("coax_via/cells_25um"));
        let [quick, every] = [false, true].map(|has_long| to_run(&rows, has_long));
        assert!(!quick.contains(&coax) && every.contains(&coax));
        assert!(every.iter().all(|id| quick.contains(id) == (id.tier() != Tier::Long)));
    }

    #[test]
    fn a_result_from_the_summary_goes_before_one_from_the_page() {
        let id = id("microstrip/fr4_50ohm");
        let on_page = report(&[MetricStatus::Fail]);
        let from_page = Row::new(id, TestState::NotRun, Some((&on_page, false)), None);
        assert_eq!((from_page.verdict, from_page.checks(), from_page.time_s()), (Verdict::Failed, Some((0, 1)), None));

        let result = result(&[MetricStatus::Pass; 2]);
        let row = Row::new(id, TestState::Done(Ok(&result)), Some((&on_page, false)), Some(0.834));
        assert_eq!((row.verdict, row.checks()), (Verdict::Passed, Some((2, 2))));
        assert_eq!(row.ran_on().as_deref(), Some("GPU, 83 % busy"));
        assert_eq!(row.memory().as_deref(), Some("40 MiB GPU"));

        // One that runs again has no result until it ends
        assert_eq!(Row::new(id, TestState::Waiting, Some((&on_page, false)), None).checks(), None);
    }

    #[test]
    fn the_copied_table_has_the_totals_and_says_what_failed() {
        let failed = result(&[MetricStatus::Pass, MetricStatus::Fail]);
        let rows = [
            Row::new(id("microstrip/fr4_50ohm"), TestState::Done(Ok(&failed)), None, None),
            Row::new(id("coax_via/cells_25um"), TestState::Done(Err("no memory")), None, None),
            not_run(id("pool_via/four_layer")),
        ];
        let text = to_markdown(&rows, "Some GPU");
        assert!(text.starts_with("2 failed · 1 not run · 2.2 s\n\nGPU: Some GPU\n"), "{text}");
        let row = "| microstrip/fr4_50ohm | Fail | 3D FDTD | Formula | 1/2 | 2.2 s | GPU | 40 MiB GPU |";
        assert!(text.contains(row), "{text}");
        assert!(text.contains("coax_via/cells_25um:\n- no memory"), "{text}");
        assert!(text.contains("microstrip/fr4_50ohm:\n- [Fail] Z0"), "{text}");
    }

    #[test]
    fn times_and_sizes_are_short() {
        assert_eq!([0.0042, 0.9996, 12.34, 125.0].map(time_label), ["4 ms", "1.0 s", "12.3 s", "2 min 05 s"]);
        assert_eq!([2048, 5 << 20, 3 << 29].map(bytes_label), ["2 KiB", "5 MiB", "1.5 GiB"]);
    }
}
