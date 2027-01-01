//! The checks that the scenarios share, with their numbers as text.

use sim_report::MetricCheck;

fn percent(ratio: f64) -> String {
    format!("{:+.0} %", 100.0 * (ratio - 1.0))
}

/// Whether the rise `ours` is between `limits` times `theirs`, in K.
pub(crate) fn ratio(name: &str, ours: f64, theirs: f64, limits: [f64; 2]) -> MetricCheck {
    let ratio = ours / theirs;
    let [low, high] = limits.map(percent);
    MetricCheck::evaluated(
        name,
        format!("{ours:.1} K"),
        format!("{theirs:.1} K, {low} to {high}"),
        format!("{:+.1} %", 100.0 * (ratio - 1.0)),
        (limits[0]..=limits[1]).contains(&ratio),
    )
}

/// Whether each rise is between the limits for it times the one in `theirs`, in K.
pub(crate) fn ratios(name: &str, ours: &[f64], theirs: &[f64], limits: impl Fn(f64) -> [f64; 2]) -> MetricCheck {
    let list = |rises: &[f64], digits: usize| {
        let rises: Vec<_> = rises.iter().map(|rise| format!("{rise:.digits$}")).collect();
        format!("{} K", rises.join(", "))
    };
    let pairs = || ours.iter().zip(theirs).map(|(ours, &theirs)| (ours / theirs, limits(theirs)));
    let [low, high] = [f64::min, f64::max].map(|pick| 100.0 * (pairs().map(|(ratio, _)| ratio).fold(f64::NAN, pick) - 1.0));
    MetricCheck::evaluated(
        name,
        list(ours, 1),
        list(theirs, 0),
        format!("{low:+.1} to {high:+.1} %"),
        ours.len() == theirs.len() && pairs().all(|(ratio, [low, high])| (low..=high).contains(&ratio)),
    )
}

/// Whether something is `ratio` times as warm as expected, which is a range and a margin around it.
pub(crate) fn within(name: &str, ratio: f64, [low, high]: [f64; 2], margin: f64) -> MetricCheck {
    let expected = if low == high { percent(low) } else { format!("{} to {}", percent(low), percent(high)) };
    let outside = if ratio < low { ratio - low } else { ratio - high };
    let is_inside = (low..=high).contains(&ratio);
    let error = if is_inside { "inside".to_owned() } else { format!("{:+.1} points", 100.0 * outside) };
    MetricCheck::evaluated(
        name,
        format!("{:+.1} %", 100.0 * (ratio - 1.0)),
        format!("{expected}, ± {:.0} points", 100.0 * margin),
        error,
        (low - margin..=high + margin).contains(&ratio),
    )
}

#[cfg(test)]
mod tests {
    use sim_report::MetricStatus::{Fail, Pass};

    use super::*;

    #[test]
    fn a_rise_that_is_no_number_or_outside_fails() {
        let of = |ours: f64| ratio("rise", ours, 20.0, [0.8, 1.15]).status;
        assert_eq!([of(16.5), of(15.5), of(23.5), of(f64::NAN)], [Pass, Fail, Fail, Fail]);
        let of = |ours: [f64; 2]| ratios("rises", &ours, &[10.0, 60.0], |rise| [0.8, if rise > 50.0 { 1.25 } else { 1.15 }]);
        assert_eq!([[9.0, 70.0], [12.0, 60.0], [9.0, f64::NAN]].map(|ours| of(ours).status), [Pass, Fail, Fail]);
        assert_eq!(of([9.0, 72.0]).error, "-10.0 to +20.0 %");
        let of = |ratio: f64| within("ratio", ratio, [1.1, 1.2], 0.05).status;
        assert_eq!([of(1.06), of(1.15), of(1.04), of(1.26), of(f64::NAN)], [Pass, Pass, Fail, Fail, Fail]);
    }
}
