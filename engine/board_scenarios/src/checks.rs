//! The checks that the scenarios share, with their numbers as text.

use std::ops::RangeInclusive;

use sim_report::MetricCheck;

/// Such as `+4.2 %`.
pub(crate) fn percent(ratio: f64) -> String {
    format!("{:+.1} %", 100.0 * (ratio - 1.0))
}

/// Whether `ours` divided by `theirs` is in a range. `unit` is of the numbers times `scale`, and empty
/// without one.
pub(crate) fn ratio(
    name: &str,
    [ours, theirs]: [f64; 2],
    (scale, unit): (f64, &str),
    limits: RangeInclusive<f64>,
) -> MetricCheck {
    let ratio = ours / theirs;
    let text = |number: f64| format!("{:.3} {unit}", number * scale).trim_end().to_owned();
    let [low, high] = [limits.start(), limits.end()].map(|limit| {
        let percent = 100.0 * (limit - 1.0);
        // Such as `+2 %`, or `+0.5 %`
        let digits = usize::from((percent - percent.round()).abs() > 1e-6);
        format!("{percent:+.digits$} %")
    });
    MetricCheck::evaluated(
        name,
        text(ours),
        format!("{}, {low} to {high}", text(theirs)),
        percent(ratio),
        limits.contains(&ratio),
    )
}

/// Whether `value` is below `limit`, with `digits` after the point.
pub(crate) fn below(name: &str, value: f64, limit: f64, unit: &str, digits: usize) -> MetricCheck {
    let text = |number: f64| format!("{number:.digits$} {unit}").trim_end().to_owned();
    MetricCheck::evaluated(
        name,
        text(value),
        format!("below {}", text(limit)),
        format!("{:.0} % of the limit", 100.0 * value / limit),
        value < limit,
    )
}
