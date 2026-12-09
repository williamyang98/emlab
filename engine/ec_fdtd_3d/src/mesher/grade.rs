//! 1D smoothly graded cell widths between fixed anchor lines.

use crate::error::{FdtdError, FdtdResult};

/// Constraints on a single 1D interval `[a_m, a_{m+1}]` between consecutive anchors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntervalSpec {
    pub length: f64,
    pub max_step: f64,
    pub min_cells: usize,
}

/// Relative slack on "cells no wider than `max_step`": lengths built from metre coordinates
/// carry rounding (`0.0052 - 0.0048 = 0.0004000000000000001`), which must not cost an extra cell.
const STEP_TOLERANCE: f64 = 1e-9;

/// Fewest cells no wider than `step` (within [`STEP_TOLERANCE`]) that cover `length`.
fn cells_to_cover(length: f64, step: f64) -> usize {
    (length / step * (1.0 - STEP_TOLERANCE)).ceil() as usize
}

/// Evaluates the maximum total length achievable by `n` cells whose widths satisfy:
/// `u_i = min(h_cap, s_left * r^i, s_right * r^(n - 1 - i))`.
fn max_profile_sum(n: usize, s_left: f64, s_right: f64, h_cap: f64, r: f64) -> f64 {
    let mut sum = 0.0;
    let mut rl = s_left;
    // Compute left/right geometric envelopes without powi overflow on large n.
    // Since u_i is capped at h_cap, we clamp rl and rr at h_cap.
    let mut right_env = vec![0.0f64; n];
    let mut rr = s_right.min(h_cap);
    for i in (0..n).rev() {
        right_env[i] = rr;
        rr = (rr * r).min(h_cap);
    }
    rl = rl.min(h_cap);
    for &re in &right_env {
        sum += rl.min(re);
        rl = (rl * r).min(h_cap);
    }
    sum
}

/// Builds the exact cell widths for one interval of length `spec.length`, returning `n` cells
/// summing to `spec.length` with every interior ratio `<= r`, every cell `<= spec.max_step`,
/// `n >= spec.min_cells`, `w[0] <= s_left`, and `w[n-1] <= s_right`.
fn subdivide_interval(
    spec: IntervalSpec,
    s_left: f64,
    s_right: f64,
    r: f64,
    axis_label: &'static str,
) -> FdtdResult<Vec<f64>> {
    let l = spec.length;
    let h_cap = spec.max_step.min(l / (spec.min_cells as f64));
    let sl = s_left.min(h_cap);
    let sr = s_right.min(h_cap);

    // Find smallest n >= min_cells such that max_profile_sum(n) >= L.
    let mut n = spec.min_cells.max(1);
    // Fast lower bound: even if every cell were h_cap, we need at least ceil(L / h_cap).
    let n_lb = cells_to_cover(l, h_cap);
    if n_lb > n {
        n = n_lb;
    }

    const MAX_CELLS_PER_INTERVAL: usize = 200_000;
    // Exponential search to bracket n, then binary search.
    let mut lo = n;
    let mut hi = n;
    while max_profile_sum(hi, sl, sr, h_cap, r) < l * (1.0 - STEP_TOLERANCE) {
        lo = hi + 1;
        hi = hi.saturating_mul(2).min(MAX_CELLS_PER_INTERVAL);
        if lo > MAX_CELLS_PER_INTERVAL {
            return Err(FdtdError::Meshing(format!(
                "{axis_label}: an interval of length {l} needs more than \
                 {MAX_CELLS_PER_INTERVAL} cells; check max_frequency, min_cell or max_ratio"
            )));
        }
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if max_profile_sum(mid, sl, sr, h_cap, r) >= l * (1.0 - STEP_TOLERANCE) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let n_star = lo;

    // Build the profile u_i, then cap it to sum to exactly L.
    let mut right_env = vec![0.0f64; n_star];
    let mut rr = sr;
    for i in (0..n_star).rev() {
        right_env[i] = rr;
        rr = (rr * r).min(h_cap);
    }

    let mut profile = Vec::with_capacity(n_star);
    let mut rl = sl;
    for &re in &right_env {
        profile.push(rl.min(re));
        rl = (rl * r).min(h_cap);
    }

    Ok(cap_to_length(profile, l))
}

/// Widths `min(u_i, c)` summing to `length`, for the cap `c` that makes them fit.
///
/// The profile covers `length` (up to [`STEP_TOLERANCE`]), so only its widest cells shrink:
/// the end cells stay at their anchor targets, and adjacent ratios stay within the profile's.
/// Scaling the whole profile instead would shrink the end cells below their targets, and the
/// anchor ratio check would then tighten the neighbouring intervals in a cascade.
fn cap_to_length(profile: Vec<f64>, length: f64) -> Vec<f64> {
    let total: f64 = profile.iter().sum();
    if total <= length {
        // Short only by rounding slack: stretch uniformly.
        let scale = length / total;
        return profile.into_iter().map(|u| u * scale).collect();
    }
    // Water-fill: with the profile sorted, find the `k` smallest cells kept whole and the cap
    // `c` shared by the rest, so that `sum(kept) + (n - k) * c == length`.
    let mut sorted = profile.clone();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let mut kept = 0.0;
    let mut cap = sorted[n - 1];
    for (k, &u) in sorted.iter().enumerate() {
        let c = (length - kept) / ((n - k) as f64);
        if c <= u {
            cap = c;
            break;
        }
        kept += u;
    }
    profile.into_iter().map(|u| u.min(cap)).collect()
}

/// Computes the largest step reachable at the far end of an interval of length `length`
/// starting from step `s_start` with geometric growth `r`.
fn max_reachable_step(s_start: f64, length: f64, r: f64) -> f64 {
    if r <= 1.0 + 1e-12 {
        return s_start;
    }
    // Sum of N terms: s_start * (r^N - 1) / (r - 1) <= length  =>  r^N <= 1 + length*(r-1)/s_start.
    // The cell across the far anchor can be at most `r` times the last cell `s_start * r^(N-1)`,
    // i.e. `s_start * r^N`.
    let max_rn = 1.0 + (length * (r - 1.0)) / s_start;
    s_start * max_rn.max(r)
}

/// Generates exact interior 1D cell widths spanning `anchors[0]..anchors[m]` from sorted
/// `anchors` and per-interval constraints, plus the number of cells in each interval. Boundary
/// extrusion is applied separately by [`extrude_and_build_lines`].
pub(crate) fn generate_graded_1d(
    anchors: &[f64],
    intervals: &[IntervalSpec],
    max_grading_ratio: f64,
    axis_label: &'static str,
) -> FdtdResult<(Vec<f64>, Vec<usize>)> {
    let m = intervals.len();
    assert_eq!(anchors.len(), m + 1);

    // Special case: ratio == 1.0 -> uniform subdivision per interval at global min target step.
    if max_grading_ratio <= 1.0 + 1e-9 {
        let mut h_global = f64::INFINITY;
        for iv in intervals {
            let h = iv.max_step.min(iv.length / (iv.min_cells as f64));
            h_global = h_global.min(h);
        }
        let mut dx = Vec::new();
        let mut counts = Vec::with_capacity(m);
        for iv in intervals {
            let n = cells_to_cover(iv.length, h_global).max(iv.min_cells).max(1);
            let w = iv.length / (n as f64);
            dx.extend(std::iter::repeat_n(w, n));
            counts.push(n);
        }
        return Ok((dx, counts));
    }

    let r = max_grading_ratio;

    // 1. Initialize anchor target step sizes `s[0..=m]`.
    let h_eff: Vec<f64> = intervals
        .iter()
        .map(|iv| iv.max_step.min(iv.length / (iv.min_cells as f64)))
        .collect();

    let mut s = vec![0.0f64; m + 1];
    s[0] = h_eff[0];
    s[m] = h_eff[m - 1];
    for k in 1..m {
        s[k] = h_eff[k - 1].min(h_eff[k]);
    }

    // 2. Analytical forward/backward sweep so anchor steps are mutually reachable.
    for _ in 0..64 {
        let mut changed = false;
        for k in 0..m {
            let reach = max_reachable_step(s[k], intervals[k].length, r);
            if reach < s[k + 1] * (1.0 - 1e-12) {
                s[k + 1] = reach;
                changed = true;
            }
        }
        for k in (0..m).rev() {
            let reach = max_reachable_step(s[k + 1], intervals[k].length, r);
            if reach < s[k] * (1.0 - 1e-12) {
                s[k] = reach;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 3. Outer relaxation loop: subdivide each interval, check cross-anchor ratios, and tighten
    //    any violating anchor until every adjacent pair across the entire axis satisfies `<= r`.
    let mut interval_cells: Vec<Vec<f64>> = Vec::with_capacity(m);
    let ratio_tol = r * (1.0 + 1e-6);

    for iter in 0..64 {
        interval_cells.clear();
        for k in 0..m {
            let cells = subdivide_interval(intervals[k], s[k], s[k + 1], r, axis_label)?;
            interval_cells.push(cells);
        }

        let mut violated = false;
        for k in 1..m {
            let w_left = *interval_cells[k - 1].last().expect("non-empty interval");
            let w_right = *interval_cells[k].first().expect("non-empty interval");
            let ratio = w_left.max(w_right) / w_left.min(w_right);
            if ratio > ratio_tol {
                // Tighten anchor step bound so the larger side shrinks to <= min * r.
                let new_bound = (w_left.min(w_right) * r * 0.999).min(s[k] * 0.999);
                s[k] = new_bound;
                violated = true;
            }
        }

        if !violated {
            break;
        }

        if iter == 63 {
            return Err(FdtdError::Meshing(format!(
                "{axis_label}: grading did not converge within 64 iterations for max_ratio={r}"
            )));
        }

        // Re-propagate tightened anchors.
        for k in 0..m {
            let reach = max_reachable_step(s[k], intervals[k].length, r);
            if reach < s[k + 1] {
                s[k + 1] = reach;
            }
        }
        for k in (0..m).rev() {
            let reach = max_reachable_step(s[k + 1], intervals[k].length, r);
            if reach < s[k] {
                s[k] = reach;
            }
        }
    }

    // Flatten intervals and verify exact anchor placement.
    let counts = interval_cells.iter().map(Vec::len).collect();
    let mut inner_dx = Vec::new();
    for cells in interval_cells {
        inner_dx.extend(cells);
    }

    Ok((inner_dx, counts))
}

/// Extrudes `neg`/`pos` boundary cells (each as wide as the adjacent interior edge cell) outside
/// the interior cells starting at `inner_start`, and builds the cumulative grid lines.
pub(crate) fn extrude_and_build_lines(
    inner_start: f64,
    inner_dx: Vec<f64>,
    neg: usize,
    pos: usize,
) -> (Vec<f64>, Vec<f64>) {
    let first_w = *inner_dx.first().expect("inner_dx is non-empty");
    let last_w = *inner_dx.last().expect("inner_dx is non-empty");

    let mut dx = Vec::with_capacity(neg + inner_dx.len() + pos);
    dx.extend(std::iter::repeat_n(first_w, neg));
    dx.extend(inner_dx);
    dx.extend(std::iter::repeat_n(last_w, pos));

    let origin = inner_start - (neg as f64) * first_w;
    let mut lines = Vec::with_capacity(dx.len() + 1);
    let mut acc = origin;
    lines.push(acc);
    for &w in &dx {
        acc += w;
        lines.push(acc);
    }

    (dx, lines)
}
