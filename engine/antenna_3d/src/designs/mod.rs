//! The antennas: for each its config, how it is drawn, and what else is only about it. They don't know each other, nor how
//! they are run and measured.

pub mod inverted_f;
pub mod patch;
pub mod slot;

/// `count` frequencies from `lowest` to `highest`.
pub(crate) fn evenly_spaced(lowest: f64, highest: f64, count: usize) -> Vec<f64> {
    let step = (highest - lowest) / (count - 1) as f64;
    (0..count).map(|k| lowest + step * k as f64).collect()
}
