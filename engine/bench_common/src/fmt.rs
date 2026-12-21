//! Formatting helpers shared across benchmark Markdown reports.

/// Formats a duration in seconds with an appropriate SI unit (`ns`, `µs`, `ms`, `s`).
pub fn fmt_s(s: f64) -> String {
    let a = s.abs();
    if a == 0.0 {
        "0 s".to_owned()
    } else if a < 1e-9 {
        format!("{:.0} ps", s * 1e12)
    } else if a < 1e-6 {
        format!("{:.0} ns", s * 1e9)
    } else if a < 1e-3 {
        format!("{:.1} µs", s * 1e6)
    } else if a < 1.0 {
        format!("{:.1} ms", s * 1e3)
    } else {
        format!("{s:.2} s")
    }
}
