//! Generic monotonic safeguarded log-geometry weighted binary search shared across RF designers
//! (`transmission_line_3d`, `via_3d`, etc.).

/// Monotonicity direction of the target metric with respect to the searched parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Monotonicity {
    /// Target increases as the parameter increases (`df/dx > 0`).
    Increasing,
    /// Target decreases as the parameter increases (`df/dx < 0`).
    Decreasing,
    /// Infer direction automatically from the first two distinct evaluations.
    AutoDetect,
}

impl Monotonicity {
    pub fn label(self) -> &'static str {
        match self {
            Self::Increasing => "↑ Increasing",
            Self::Decreasing => "↓ Decreasing",
            Self::AutoDetect => "↔ Auto",
        }
    }
}

/// Interpolation coordinate space for weighted bisection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainSpace {
    /// Logarithmic space `ln(x)` — natural for PCB trace/via geometry (`Z0 ~ ln(R/a)` or `ln(h/W)`).
    Log,
    /// Linear space `x` — natural for permittivity `εr` or parameters that may approach `0`.
    Linear,
}

/// How to reduce a frequency-dependent FDTD curve (`Z0(f)`, `Z_diff(f)`, etc.) to a scalar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrequencyEval {
    /// Arithmetic mean of curve points inside `[f_lo_ghz, f_hi_ghz]` (falls back to all in-band
    /// points if none lie strictly inside the window).
    BandAverage { f_lo_ghz: f64, f_hi_ghz: f64 },
    /// Linearly interpolated value at a specific frequency `freq_ghz`.
    SingleFrequency { freq_ghz: f64 },
}

impl FrequencyEval {
    pub fn eval_curve(self, curve: &[[f64; 2]]) -> Option<f64> {
        if curve.is_empty() {
            return None;
        }
        match self {
            Self::BandAverage { f_lo_ghz, f_hi_ghz } => {
                let lo = f_lo_ghz.min(f_hi_ghz);
                let hi = f_lo_ghz.max(f_hi_ghz);
                let mut sum = 0.0;
                let mut count = 0usize;
                for &[f, v] in curve {
                    if f >= lo && f <= hi && v.is_finite() {
                        sum += v;
                        count += 1;
                    }
                }
                if count > 0 {
                    return Some(sum / count as f64);
                }
                let mut all_sum = 0.0;
                let mut all_count = 0usize;
                for &[_, v] in curve {
                    if v.is_finite() {
                        all_sum += v;
                        all_count += 1;
                    }
                }
                (all_count > 0).then(|| all_sum / all_count as f64)
            }
            Self::SingleFrequency { freq_ghz } => {
                if curve.len() == 1 {
                    return curve[0][1].is_finite().then_some(curve[0][1]);
                }
                if freq_ghz <= curve[0][0] {
                    return Some(curve[0][1]);
                }
                let last = curve[curve.len() - 1];
                if freq_ghz >= last[0] {
                    return Some(last[1]);
                }
                for w in curve.windows(2) {
                    let (f0, v0) = (w[0][0], w[0][1]);
                    let (f1, v1) = (w[1][0], w[1][1]);
                    if freq_ghz >= f0 && freq_ghz <= f1 {
                        let span = f1 - f0;
                        let t = if span > 1e-12 {
                            (freq_ghz - f0) / span
                        } else {
                            0.0
                        };
                        return Some(v0 + t * (v1 - v0));
                    }
                }
                Some(last[1])
            }
        }
    }
}

/// Terminal or active state of [`WeightedBinarySearch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchStatus {
    Running,
    Converged { best_index: usize },
    MaxIterationsReached { best_index: usize },
    OutOfBounds { message: String, best_index: Option<usize> },
    Failed(String),
}

impl SearchStatus {
    pub fn is_finished(&self) -> bool {
        !matches!(self, Self::Running)
    }

    pub fn best_index(&self) -> Option<usize> {
        match *self {
            Self::Converged { best_index } | Self::MaxIterationsReached { best_index } => {
                Some(best_index)
            }
            Self::OutOfBounds { best_index, .. } => best_index,
            Self::Running | Self::Failed(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BracketSide {
    Low,
    High,
}

/// Pure, deterministic safeguarded log-space weighted binary search (Illinois-dampened clamped
/// secant + monotonicity-aware bracketing).
#[derive(Clone, Debug)]
pub struct WeightedBinarySearch {
    bounds: (f64, f64),
    target_value: f64,
    tolerance: f64,
    min_param_step: f64,
    max_iterations: usize,
    monotonicity: Monotonicity,
    space: DomainSpace,
    safeguard_alpha: f64,

    lo: Option<(f64, f64)>,
    hi: Option<(f64, f64)>,
    last_side: Option<BracketSide>,
    same_side_streak: usize,
    warm_start_slope: Option<f64>,
    pending_x: Option<f64>,
    evals: Vec<(f64, f64)>,
    status: SearchStatus,
}

impl WeightedBinarySearch {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bounds: (f64, f64),
        target_value: f64,
        tolerance: f64,
        min_param_step: f64,
        max_iterations: usize,
        monotonicity: Monotonicity,
        space: DomainSpace,
        initial_guess: Option<f64>,
        warm_start_slope: Option<f64>,
    ) -> Result<Self, String> {
        let (b_lo, b_hi) = bounds;
        if !b_lo.is_finite() || !b_hi.is_finite() || b_hi <= b_lo {
            return Err("search bounds must satisfy min < max".to_owned());
        }
        if space == DomainSpace::Log && b_lo <= 0.0 {
            return Err("log-space search requires min bound > 0".to_owned());
        }
        if !target_value.is_finite() || !tolerance.is_finite() || tolerance <= 0.0 {
            return Err("target and positive tolerance must be finite".to_owned());
        }
        let max_iterations = max_iterations.max(1);
        let first_x = initial_guess
            .filter(|x| x.is_finite())
            .map(|x| x.clamp(b_lo, b_hi))
            .unwrap_or_else(|| interpolate_domain(b_lo, b_hi, 0.5, space));

        Ok(Self {
            bounds: (b_lo, b_hi),
            target_value,
            tolerance,
            min_param_step: min_param_step.max(1e-12),
            max_iterations,
            monotonicity,
            space,
            safeguard_alpha: 0.18,
            lo: None,
            hi: None,
            last_side: None,
            same_side_streak: 0,
            warm_start_slope,
            pending_x: Some(first_x),
            evals: Vec::new(),
            status: SearchStatus::Running,
        })
    }

    pub fn status(&self) -> &SearchStatus {
        &self.status
    }

    pub fn next_candidate(&self) -> Option<f64> {
        if self.status.is_finished() {
            None
        } else {
            self.pending_x
        }
    }

    pub fn current_bracket(&self) -> (f64, f64) {
        (
            self.lo.map_or(self.bounds.0, |(x, _)| x),
            self.hi.map_or(self.bounds.1, |(x, _)| x),
        )
    }

    pub fn best_eval_index(&self) -> Option<usize> {
        self.evals
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (a.1 - self.target_value)
                    .abs()
                    .total_cmp(&(b.1 - self.target_value).abs())
            })
            .map(|(i, _)| i)
    }

    /// Records an evaluation `(x, y)` and advances the search state, returning the updated status.
    pub fn record(&mut self, x: f64, y: f64) -> SearchStatus {
        if self.status.is_finished() {
            return self.status.clone();
        }
        if !x.is_finite() || !y.is_finite() {
            self.status = SearchStatus::Failed("non-finite evaluation encountered".to_owned());
            self.pending_x = None;
            return self.status.clone();
        }

        let eval_idx = self.evals.len();
        self.evals.push((x, y));

        let err = y - self.target_value;
        if err.abs() <= self.tolerance {
            self.status = SearchStatus::Converged {
                best_index: eval_idx,
            };
            self.pending_x = None;
            return self.status.clone();
        }

        if self.monotonicity == Monotonicity::AutoDetect && self.evals.len() >= 2 {
            let (x0, y0) = self.evals[0];
            if (x - x0).abs() > 1e-12 && (y - y0).abs() > 1e-12 {
                self.monotonicity = if (y - y0) * (x - x0) > 0.0 {
                    Monotonicity::Increasing
                } else {
                    Monotonicity::Decreasing
                };
                let (x0, y0) = self.evals[0];
                self.update_bracket(x0, y0);
            }
        }

        if self.monotonicity != Monotonicity::AutoDetect {
            self.update_bracket(x, y);
        }

        if self.evals.len() >= self.max_iterations {
            let best_index = self.best_eval_index().unwrap_or(eval_idx);
            self.status = SearchStatus::MaxIterationsReached { best_index };
            self.pending_x = None;
            return self.status.clone();
        }

        let tol_x = (self.bounds.1 - self.bounds.0) * 1e-6;
        if let Some((lx, ly)) = self.lo
            && self.hi.is_none()
            && (self.bounds.1 - lx).abs() <= tol_x
        {
            self.status = SearchStatus::OutOfBounds {
                message: format!(
                    "Target {:.3} unreachable above upper bound (measured {:.3})",
                    self.target_value, ly
                ),
                best_index: self.best_eval_index(),
            };
            self.pending_x = None;
            return self.status.clone();
        }
        if let Some((hx, hy)) = self.hi
            && self.lo.is_none()
            && (hx - self.bounds.0).abs() <= tol_x
        {
            self.status = SearchStatus::OutOfBounds {
                message: format!(
                    "Target {:.3} unreachable below lower bound (measured {:.3})",
                    self.target_value, hy
                ),
                best_index: self.best_eval_index(),
            };
            self.pending_x = None;
            return self.status.clone();
        }

        self.pending_x = self.compute_next_x();
        if self.pending_x.is_none() {
            let best_index = self.best_eval_index().unwrap_or(eval_idx);
            self.status = SearchStatus::Converged { best_index };
        }
        self.status.clone()
    }

    fn update_bracket(&mut self, x: f64, y: f64) {
        let root_is_right = match self.monotonicity {
            Monotonicity::Increasing => y < self.target_value,
            Monotonicity::Decreasing => y > self.target_value,
            Monotonicity::AutoDetect => return,
        };
        if root_is_right {
            if self.hi.is_none_or(|(hx, _)| x < hx)
                && self.lo.is_none_or(|(lx, _)| x >= lx)
            {
                self.lo = Some((x, y));
                if self.last_side == Some(BracketSide::Low) {
                    self.same_side_streak += 1;
                } else {
                    self.last_side = Some(BracketSide::Low);
                    self.same_side_streak = 1;
                }
            }
        } else if self.lo.is_none_or(|(lx, _)| x > lx)
            && self.hi.is_none_or(|(hx, _)| x <= hx)
        {
            self.hi = Some((x, y));
            if self.last_side == Some(BracketSide::High) {
                self.same_side_streak += 1;
            } else {
                self.last_side = Some(BracketSide::High);
                self.same_side_streak = 1;
            }
        }
    }

    fn compute_next_x(&mut self) -> Option<f64> {
        if self.monotonicity == Monotonicity::AutoDetect {
            let (x0, _) = self.evals[0];
            let mid = interpolate_domain(self.bounds.0, self.bounds.1, 0.5, self.space);
            let next = if (x0 - mid).abs() > 0.05 * (self.bounds.1 - self.bounds.0) {
                mid
            } else {
                interpolate_domain(x0, self.bounds.1, 0.5, self.space)
            };
            return Some(next);
        }

        match (self.lo, self.hi) {
            (Some((lx, ly)), Some((hx, hy))) => {
                if (hx - lx).abs() <= self.min_param_step {
                    return None;
                }
                let mut f_lo = ly - self.target_value;
                let mut f_hi = hy - self.target_value;

                if f_lo * f_hi >= 0.0 {
                    return Some(interpolate_domain(lx, hx, 0.5, self.space));
                }

                if self.same_side_streak >= 2 {
                    let damp = 0.5_f64.powi((self.same_side_streak - 1).min(4) as i32);
                    match self.last_side {
                        Some(BracketSide::Low) => f_hi *= damp,
                        Some(BracketSide::High) => f_lo *= damp,
                        None => {}
                    }
                }
                let denom = f_hi - f_lo;
                let w = if denom.abs() > 1e-15 {
                    ((-f_lo) / denom).clamp(self.safeguard_alpha, 1.0 - self.safeguard_alpha)
                } else {
                    0.5
                };
                Some(interpolate_domain(lx, hx, w, self.space))
            }
            (Some((lx, ly)), None) => {
                if let Some(slope) = self.warm_start_slope.take()
                    && slope.is_finite()
                    && slope.abs() > 1e-12
                {
                    let est = lx + 1.25 * (self.target_value - ly) / slope;
                    if est > lx && est <= self.bounds.1 {
                        return Some(est);
                    }
                }
                if self.same_side_streak >= 2 {
                    return Some(self.bounds.1);
                }
                let next = interpolate_domain(lx, self.bounds.1, 0.55, self.space);
                if (self.bounds.1 - next).abs() <= self.min_param_step {
                    Some(self.bounds.1)
                } else {
                    Some(next)
                }
            }
            (None, Some((hx, hy))) => {
                if let Some(slope) = self.warm_start_slope.take()
                    && slope.is_finite()
                    && slope.abs() > 1e-12
                {
                    let est = hx + 1.25 * (self.target_value - hy) / slope;
                    if est < hx && est >= self.bounds.0 {
                        return Some(est);
                    }
                }
                if self.same_side_streak >= 2 {
                    return Some(self.bounds.0);
                }
                let next = interpolate_domain(self.bounds.0, hx, 0.45, self.space);
                if (next - self.bounds.0).abs() <= self.min_param_step {
                    Some(self.bounds.0)
                } else {
                    Some(next)
                }
            }
            (None, None) => Some(interpolate_domain(
                self.bounds.0,
                self.bounds.1,
                0.5,
                self.space,
            )),
        }
    }
}

fn interpolate_domain(lo: f64, hi: f64, w: f64, space: DomainSpace) -> f64 {
    let w = w.clamp(0.0, 1.0);
    match space {
        DomainSpace::Log if lo > 0.0 && hi > 0.0 => {
            ((1.0 - w) * lo.ln() + w * hi.ln()).exp().clamp(lo, hi)
        }
        _ => (lo + w * (hi - lo)).clamp(lo, hi),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_search_decreasing_log_space_converges_fast() {
        let h = 0.8e-3_f64;
        let f = |w: f64| 37.0 * (5.98 * h / (0.8 * w)).ln();
        let mut s = WeightedBinarySearch::new(
            (0.2e-3, 4.0e-3),
            50.0,
            0.25,
            1e-6,
            15,
            Monotonicity::Decreasing,
            DomainSpace::Log,
            Some(1.0e-3),
            None,
        )
        .unwrap();

        let mut evals = 0;
        while let Some(x) = s.next_candidate() {
            evals += 1;
            if s.record(x, f(x)).is_finished() {
                break;
            }
        }
        assert!(matches!(s.status(), SearchStatus::Converged { .. }));
        assert!(evals <= 6, "expected fast convergence, took {evals} evals");
    }

    #[test]
    fn weighted_search_increasing_and_out_of_bounds() {
        let mut s = WeightedBinarySearch::new(
            (0.1, 2.0),
            50.0,
            0.05,
            1e-6,
            20,
            Monotonicity::Increasing,
            DomainSpace::Linear,
            Some(0.5),
            None,
        )
        .unwrap();
        while let Some(x) = s.next_candidate() {
            if s.record(x, 10.0 + 40.0 * x).is_finished() {
                break;
            }
        }
        assert!(matches!(s.status(), SearchStatus::Converged { .. }));

        let mut oob = WeightedBinarySearch::new(
            (0.1, 1.0),
            200.0,
            0.1,
            1e-6,
            12,
            Monotonicity::Increasing,
            DomainSpace::Linear,
            Some(0.5),
            None,
        )
        .unwrap();
        while let Some(x) = oob.next_candidate() {
            if oob.record(x, 10.0 + 40.0 * x).is_finished() {
                break;
            }
        }
        assert!(matches!(oob.status(), SearchStatus::OutOfBounds { .. }));
    }

    #[test]
    fn frequency_eval_single_and_band_average() {
        let curve = [[1.0, 48.0], [2.0, 50.0], [3.0, 52.0]];
        let single = FrequencyEval::SingleFrequency { freq_ghz: 1.5 }
            .eval_curve(&curve)
            .unwrap();
        assert!((single - 49.0).abs() < 1e-12);
        let avg = FrequencyEval::BandAverage {
            f_lo_ghz: 1.0,
            f_hi_ghz: 3.0,
        }
        .eval_curve(&curve)
        .unwrap();
        assert!((avg - 50.0).abs() < 1e-12);
    }
}
