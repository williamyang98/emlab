//! The fit of the via body in [`super::ViaOptimiser`]: which parameters can be tuned and how far, how a TDR curve
//! becomes a residual across the via, and the bounded Gauss–Newton step with its Broyden updates.
//!
//! How it works: @design(analysis/via_tuning#via-body).


use pcb_stackup::{DielectricKind, StackupLayerKind};

use crate::{ViaConfig, ViaSearchParam};

/// Clearance kept between the antipad edge and the return vias when both can move (metres).
pub const ANTIPAD_TO_ROD_M: f64 = 0.05e-3;
/// Spacing of the resampled TDR residual (picoseconds).
const SAMPLE_PS: f64 = 1.0;
/// Levenberg damping relative to the most sensitive parameter: holds back trades between
/// parameters that do nearly the same thing (pitch and ring, pad and antipad).
const DAMPING: f64 = 0.03;
/// Largest relative parameter change of one Gauss–Newton step.
pub const MAX_STEP: f64 = 0.25;
/// Stalled refinements that end an optimisation: what is left is remeshing noise.
pub const MAX_STALLS: usize = 2;

/// One tuned parameter and the range it may move in (metres).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ViaOptimiseVar {
    pub param: ViaSearchParam,
    pub bounds: (f64, f64),
}

/// Progress of an optimiser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViaOptimiseStatus {
    Running,
    /// No step is predicted to improve the best design beyond remeshing noise.
    Converged,
    /// `max_runs` was reached, and another run was planned.
    RunLimit,
    /// The user ended it.
    Stopped,
    Failed(String),
}

/// Via body parameters of `config` that can be fitted, with whether each is tuned by default.
///
/// The pad defaults to fixed because it trades off one-for-one against the antipad. A pair
/// tunes both pitch and ring: either one alone stops raising the core once it outgrows the
/// other. A board without planes has no antipad to tune. Each layer's own antipad or pad costs one more run, so none is
/// tuned by default. Drills and heights are fixed too: what can be drilled and pressed is mostly given.
pub fn body_params(config: &ViaConfig) -> Vec<(ViaSearchParam, bool)> {
    let mut out = vec![(ViaSearchParam::RingDistance, true)];
    if config.is_differential() {
        out.push((ViaSearchParam::ViaPitch, true));
    }
    if config.has_antipad() {
        out.push((ViaSearchParam::AntipadDiameter, true));
    }
    if config.has_exit_antipad() {
        let asymmetric = !config.feeds_match() || config.has_own_exit_antipad();
        out.push((ViaSearchParam::ExitAntipadDiameter, asymmetric));
    }
    // After those for several layers, which would overwrite them
    out.extend(config.antipad_layers().into_iter().map(|layer| (ViaSearchParam::LayerAntipad(layer), false)));
    let pads = config.pad_layers();
    // Nothing follows it once every pad has a size of its own
    if pads.iter().any(|&layer| !config.has_own_pad_size(layer)) {
        out.push((ViaSearchParam::PadDiameter, false));
    }
    out.extend(pads.into_iter().map(|layer| (ViaSearchParam::LayerPad(layer), false)));
    out.extend([ViaSearchParam::DrillDiameter, ViaSearchParam::ReturnViaDiameter].map(|param| (param, false)));
    let layers = config.stackup.layers.iter().enumerate();
    let heights = layers.filter(|(_, layer)| is_board_dielectric(&layer.kind));
    out.extend(heights.map(|(i, _)| (ViaSearchParam::LayerThickness(i), false)));
    out
}

/// Whether a layer is a core or prepreg, and not solder mask, whose height nobody chooses.
fn is_board_dielectric(kind: &StackupLayerKind) -> bool {
    matches!(kind, StackupLayerKind::Dielectric { kind: DielectricKind::Dielectric, .. })
}

/// The [`body_params`] of `config` that are tuned by default.
pub fn default_body(config: &ViaConfig) -> Vec<ViaSearchParam> {
    body_params(config)
        .into_iter()
        .filter_map(|(param, on)| on.then_some(param))
        .collect()
}

/// `body` with the range each parameter may move in, from the clearances of `config`.
pub fn body_vars(config: &ViaConfig, body: &[ViaSearchParam]) -> Vec<ViaOptimiseVar> {
    body.iter()
        .map(|&param| ViaOptimiseVar {
            param,
            bounds: joint_bounds(param, config, body),
        })
        .collect()
}

/// [`ViaConfig::param_bounds`], except that a clearance to
/// another *tuned* parameter is taken at that parameter's far end: the two move together and are
/// re-checked on every candidate.
fn joint_bounds(param: ViaSearchParam, config: &ViaConfig, body: &[ViaSearchParam]) -> (f64, f64) {
    let mut c = config.clone();
    let antipads = body.iter().copied().filter(|p| p.is_antipad());
    match param {
        ViaSearchParam::RingDistance => {
            for antipad in antipads {
                c.set_param(antipad, config.param_bounds(ViaSearchParam::AntipadDiameter).0);
            }
        }
        _ if param.is_antipad() && body.contains(&ViaSearchParam::RingDistance) => {
            let hi = config.param_bounds(ViaSearchParam::RingDistance).1;
            c.set_param(ViaSearchParam::RingDistance, hi);
        }
        _ if param.is_pad() => {
            for antipad in antipads {
                c.set_param(antipad, joint_bounds(antipad, config, body).1);
            }
        }
        _ => {}
    }
    c.param_bounds(param)
}

/// Name of the run that probes `param`.
pub fn probe_label(param: ViaSearchParam) -> &'static str {
    match param {
        ViaSearchParam::RingDistance => "Probe ring",
        ViaSearchParam::ViaPitch => "Probe pitch",
        ViaSearchParam::AntipadDiameter => "Probe antipad",
        ViaSearchParam::ExitAntipadDiameter => "Probe exit antipad",
        ViaSearchParam::LayerAntipad(_) => "Probe one antipad",
        ViaSearchParam::PadDiameter => "Probe pad",
        ViaSearchParam::LayerPad(_) => "Probe one pad",
        ViaSearchParam::DrillDiameter => "Probe drill",
        ViaSearchParam::ReturnViaDiameter => "Probe return vias",
        ViaSearchParam::LayerThickness(_) => "Probe height",
        _ => "Probe",
    }
}

/// Values of `body` in `config`, in the same order.
pub fn body_values(body: &[ViaOptimiseVar], config: &ViaConfig) -> Vec<f64> {
    body.iter()
        .map(|v| config.param_value(v.param).unwrap_or(v.bounds.0))
        .collect()
}

/// Sets `body` to `x` on a copy of `base`, keeping a tuned antipad clear of the return vias and a tuned drill inside a
/// tuned pad.
pub fn with_body(body: &[ViaOptimiseVar], base: &ViaConfig, x: &[f64]) -> ViaConfig {
    let mut config = base.clone();
    for (var, &value) in body.iter().zip(x) {
        config.set_param(var.param, value.clamp(var.bounds.0, var.bounds.1));
    }
    let tunes = |is: fn(ViaSearchParam) -> bool| body.iter().any(|v| is(v.param));
    if tunes(|param| param == ViaSearchParam::DrillDiameter) && tunes(ViaSearchParam::is_pad) {
        let smallest_m = |via: &ViaConfig| via.pad_diameter_range_m().0;
        let ring_m = (smallest_m(base) - base.drill_diameter_m).min(0.2e-3);
        config.drill_diameter_m = config.drill_diameter_m.min(smallest_m(&config) - ring_m);
    }
    let limit = 2.0 * (config.return_vias.inner_radius_m() - ANTIPAD_TO_ROD_M);
    for antipad in body.iter().map(|v| v.param).filter(|p| p.is_antipad()) {
        if let Some(diameter_m) = config.param_value(antipad).filter(|&diameter_m| diameter_m > limit) {
            config.set_param(antipad, diameter_m.min(limit));
        }
    }
    config
}

/// `base` with `body` at `x * (1 + u)`, backing off towards `x` until the geometry is valid.
pub fn valid_step(
    body: &[ViaOptimiseVar],
    base: &ViaConfig,
    x: &[f64],
    u: &[f64],
) -> Option<ViaConfig> {
    (0..5).find_map(|halvings| {
        let scale = 0.5f64.powi(halvings);
        let moved: Vec<f64> = x
            .iter()
            .zip(u)
            .map(|(x, u)| x * (1.0 + scale * u))
            .collect();
        let config = with_body(body, base, &moved);
        config.validate().is_ok().then_some(config)
    })
}

/// Where the fit's window sits on the TDR time axis (picoseconds).
///
/// @design(analysis/via_tuning#how-it-reads-the-curve)
pub struct TdrWindow {
    pub via_start: f64,
    pub via_end: f64,
    pub margin: f64,
    pub sigma: f64,
}

impl TdrWindow {
    pub fn of(config: &ViaConfig) -> Result<Self, String> {
        let transitions = config.transitions()?;
        Ok(Self {
            via_start: transitions[1].round_trip_s * 1e12,
            via_end: transitions[4].round_trip_s * 1e12,
            margin: config.tdr_margin_s(&transitions) * 1e12,
            sigma: config.tdr_edge_sigma_s() * 1e12,
        })
    }

    fn samples(&self) -> impl Iterator<Item = f64> + '_ {
        let n = ((self.via_end - self.via_start + 2.0 * self.margin) / SAMPLE_PS).round() as usize;
        (0..=n).map(|k| self.via_start - self.margin + k as f64 * SAMPLE_PS)
    }

    /// Shares of the reading at `t` that still see the entry trace and already see the exit trace,
    /// instead of the via: 1 on that trace, falling to 0 inside the via over one TDR edge (logistic
    /// stand-in for the Gaussian CDF).
    pub fn line_shares(&self, t: f64) -> [f64; 2] {
        let cdf = |u: f64| 1.0 / (1.0 + (-1.702 * u).exp());
        [1.0 - cdf((t - self.via_start) / self.sigma), cdf((t - self.via_end) / self.sigma)]
    }
}

fn sample_trace(trace: &[[f64; 2]], t: f64) -> f64 {
    let i = trace.partition_point(|p| p[0] < t).clamp(1, trace.len() - 1);
    let (a, b) = (trace[i - 1], trace[i]);
    let frac = ((t - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + frac * (b[1] - a[1])
}

/// How far a TDR curve is from the target across the via.
pub struct TdrFit {
    /// RMS of `Z - Z_target` across the via, including one TDR edge either side of it.
    pub via_rms_ohms: f64,
    /// Largest `|Z - Z_target|` over the same window.
    pub via_peak_ohms: f64,
    /// `Z - Z_target` across the via, with the traces' own errors removed.
    pub residual: Vec<f64>,
}

impl TdrFit {
    /// Compares the curve `by_time_ps` of `config` with `target`, given how far the entry and the
    /// exit trace are off (`line_errors`).
    pub fn new(
        config: &ViaConfig,
        by_time_ps: &[[f64; 2]],
        line_errors: [f64; 2],
        target: f64,
    ) -> Result<Self, String> {
        if by_time_ps.len() < 2 {
            return Err("the run produced no TDR curve".to_owned());
        }
        let window = TdrWindow::of(config)?;
        let (mut sum_sq, mut peak, mut residual) = (0.0, 0.0f64, Vec::new());
        for t in window.samples() {
            let error = sample_trace(by_time_ps, t) - target;
            if !error.is_finite() {
                return Err("the TDR curve has non-finite samples".to_owned());
            }
            sum_sq += error * error;
            peak = peak.max(error.abs());
            residual.push(error - dot(&line_errors, &window.line_shares(t)));
        }
        Ok(Self {
            via_rms_ohms: (sum_sq / residual.len() as f64).sqrt(),
            via_peak_ohms: peak,
            residual,
        })
    }
}

/// One run reduced to what the fit needs.
pub struct FitPoint {
    /// [`TdrFit::residual`] of the run.
    pub residual: Vec<f64>,
    /// [`body_values`] of the run.
    pub x: Vec<f64>,
}

impl FitPoint {
    /// Relative change of each body parameter from `self` to `to`.
    pub fn relative_step(&self, to: &Self) -> Vec<f64> {
        to.x.iter()
            .zip(&self.x)
            .map(|(new, old)| new / old - 1.0)
            .collect()
    }
}

/// `d(residual) / d(relative change)`, one column per body parameter; filled in by the probes.
#[derive(Default)]
pub struct Jacobian {
    columns: Vec<Vec<f64>>,
}

impl Jacobian {
    /// How many parameters have been probed: the index of the next one.
    pub fn probed(&self) -> usize {
        self.columns.len()
    }

    /// Adds the next parameter's column from the run `to`, which moved only that one.
    pub fn push_probe(&mut self, from: &FitPoint, to: &FitPoint) {
        let u = from.relative_step(to)[self.probed()];
        if u.abs() < 1e-6 {
            self.push_fixed(from);
            return;
        }
        let column = (to.residual.iter().zip(&from.residual))
            .map(|(new, old)| (new - old) / u)
            .collect();
        self.columns.push(column);
    }

    /// Adds a zero column, which holds the next parameter where it is.
    pub fn push_fixed(&mut self, at: &FitPoint) {
        self.columns.push(vec![0.0; at.residual.len()]);
    }

    /// Corrects the columns so they reproduce the step `from -> to` exactly (Broyden's update).
    pub fn update(&mut self, from: &FitPoint, to: &FitPoint) {
        let u = from.relative_step(to);
        let norm_sq = dot(&u, &u);
        if norm_sq < 1e-8 {
            return;
        }
        // The window can change by a sample between runs, so stop at the shortest.
        let samples = (self.columns.iter().map(Vec::len))
            .chain([from.residual.len(), to.residual.len()])
            .min()
            .unwrap_or(0);
        for k in 0..samples {
            let actual = to.residual[k] - from.residual[k];
            let predicted: f64 = self.columns.iter().zip(&u).map(|(c, u)| c[k] * u).sum();
            let miss = (actual - predicted) / norm_sq;
            for (column, u) in self.columns.iter_mut().zip(&u) {
                column[k] += miss * u;
            }
        }
    }

    /// The relative step away from `at` predicted to flatten the via best, with every parameter
    /// inside its bounds and moving by at most `trust`.
    pub fn best_step(&self, body: &[ViaOptimiseVar], at: &FitPoint, trust: f64) -> Vec<f64> {
        let (lo, hi): (Vec<f64>, Vec<f64>) = (body.iter().zip(&at.x))
            .map(|(v, x)| {
                (
                    (v.bounds.0 / x - 1.0).clamp(-trust, 0.0),
                    (v.bounds.1 / x - 1.0).clamp(0.0, trust),
                )
            })
            .unzip();
        bounded_least_squares(&self.columns, &at.residual, &lo, &hi)
    }
}

/// Which way (`1.0` or `-1.0`) to move body parameter `i` to bring `residual` closer to zero.
pub fn probe_direction(body: &[ViaOptimiseVar], i: usize, residual: &[f64]) -> f64 {
    let split_antipad = body
        .iter()
        .any(|v| v.param == ViaSearchParam::ExitAntipadDiameter);
    let half = (residual.len() / 2).max(1);
    // For split entry/exit antipads, steer each probe by its own half of the via window.
    let part = match body[i].param {
        ViaSearchParam::AntipadDiameter if split_antipad => &residual[..half.min(residual.len())],
        ViaSearchParam::ExitAntipadDiameter => &residual[residual.len().saturating_sub(half)..],
        _ => residual,
    };
    // More copper adds capacitance or shortens the way of the field. Everything else here opens the via up.
    let raises_z = match body[i].param {
        param if param.is_pad() => -1.0,
        ViaSearchParam::DrillDiameter | ViaSearchParam::ReturnViaDiameter => -1.0,
        _ => 1.0,
    };
    if part.iter().sum::<f64>() < 0.0 { raises_z } else { -raises_z }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Minimises `|r + J u|² + λ|u|²` inside the box `lo..hi` by coordinate descent. `λ` ([`DAMPING`])
/// settles parameters whose columns are nearly parallel.
fn bounded_least_squares(
    jacobian: &[Vec<f64>],
    residual: &[f64],
    lo: &[f64],
    hi: &[f64],
) -> Vec<f64> {
    let n = jacobian.len();
    let h: Vec<Vec<f64>> = jacobian
        .iter()
        .map(|a| jacobian.iter().map(|b| dot(a, b)).collect())
        .collect();
    let g: Vec<f64> = jacobian.iter().map(|a| dot(a, residual)).collect();
    let damping = DAMPING * (0..n).map(|i| h[i][i]).fold(0.0, f64::max);
    let mut u = vec![0.0; n];
    for _ in 0..500 {
        for i in 0..n {
            let curvature = h[i][i] + damping;
            if curvature > 0.0 {
                let slope = g[i] + dot(&h[i], &u) - h[i][i] * u[i];
                u[i] = (-slope / curvature).clamp(lo[i], hi[i]);
            }
        }
    }
    u
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ViaPreset;

    #[test]
    fn step_that_misses_only_its_own_parameters_leaves_the_rest_alone() {
        let base = ViaConfig::from_preset(ViaPreset::FourLayer);
        let ring = body_vars(&base, &[ViaSearchParam::RingDistance]);
        let moved = with_body(&ring, &base, &[ring[0].bounds.0]);
        assert_eq!(moved.return_vias.distance_m, ring[0].bounds.0);
        assert_eq!(moved.antipad_diameter_m, base.antipad_diameter_m);

        // Tuned together, the antipad gives way to the ring instead.
        let both = body_vars(&base, &[ViaSearchParam::RingDistance, ViaSearchParam::AntipadDiameter]);
        let moved = with_body(&both, &base, &[both[0].bounds.0, both[1].bounds.1]);
        assert!(moved.antipad_radius_m() < moved.return_vias.inner_radius_m());
        // And so does that of one layer, while the others stay
        let layer = body_vars(&base, &[ViaSearchParam::RingDistance, ViaSearchParam::LayerAntipad(2)]);
        let moved = with_body(&layer, &base, &[layer[0].bounds.0, layer[1].bounds.1]);
        assert!(moved.antipad_radius_at(2) < moved.return_vias.inner_radius_m());
        assert_eq!(moved.antipad_diameter_at(4), base.antipad_diameter_at(4));
    }

    #[test]
    fn a_tuned_drill_keeps_a_ring_of_copper_in_a_tuned_pad() {
        let base = ViaConfig::from_preset(ViaPreset::FourLayer);
        for pad in [ViaSearchParam::PadDiameter, ViaSearchParam::LayerPad(6)] {
            let both = body_vars(&base, &[pad, ViaSearchParam::DrillDiameter]);
            let moved = with_body(&both, &base, &[both[0].bounds.0, both[1].bounds.1]);
            let [pad, drill] = [moved.pad_diameter_at(6), moved.drill_diameter_m];
            assert!(pad - drill > 0.199e-3, "{pad} {drill}");
        }
    }

    #[test]
    fn jacobian_reproduces_the_steps_it_was_given() {
        let point = |x: [f64; 2], residual: [f64; 3]| FitPoint {
            residual: residual.to_vec(),
            x: x.to_vec(),
        };
        let start = point([1.0, 2.0], [4.0, 4.0, 4.0]);
        let mut j = Jacobian::default();
        j.push_probe(&start, &point([1.1, 2.0], [5.0, 4.0, 4.0]));
        // A probe that could not move says nothing about its parameter.
        j.push_probe(&start, &start);
        assert_eq!((j.probed(), &j.columns[1]), (2, &vec![0.0; 3]));

        let to = point([1.1, 2.2], [5.0, 6.0, 3.0]);
        j.update(&start, &to);
        for k in 0..3 {
            let predicted = 0.1 * (j.columns[0][k] + j.columns[1][k]);
            assert!((predicted - (to.residual[k] - start.residual[k])).abs() < 1e-9);
        }
        // A curve that is one sample shorter must not be read past its end.
        j.update(&start, &FitPoint { residual: vec![1.0; 2], x: vec![0.9, 2.0] });
    }

    #[test]
    fn bounded_least_squares_respects_the_box() {
        let j = vec![vec![1.0, 0.0], vec![0.0, 2.0]];
        let u = bounded_least_squares(&j, &[-1.0, -1.0], &[-0.2, -1.0], &[0.2, 1.0]);
        assert!((u[0] - 0.2).abs() < 1e-12);
        // Undamped minimum 0.5, pulled in by the damping on the stronger column.
        assert!((u[1] - 0.5 / (1.0 + DAMPING)).abs() < 1e-12);
    }
}
