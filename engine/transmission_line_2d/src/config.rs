//! [`TransmissionLine2dConfig`]: composable 2D PCB transmission-line cross-section descriptor
//! backed by [`pcb_stackup::PcbStackup`], owning validation, analytical reference models,
//! [`ContinuousScene2d`] construction, and [`Mesher2d`] setup.

use electrostatic_2d::{
    Axis2d, ContinuousScene2d, DiscreteScene2d, Material2d, MeshReport2d, Mesher2d, Shape2d,
};
use pcb_stackup::{CopperRole, DielectricKind, PcbStackup, StackupLayerKind};
use rf_math::{
    CoupledMicrostripAnalytics, CoupledStriplineAnalytics, MicrostripAnalytics, StriplineAnalytics,
    coupled_microstrip_kirschning_jensen, coupled_stripline_cohn, microstrip_hammerstad_jensen,
    stripline_cohn,
};

const FR4_EPSILON_R: f32 = 4.4;

/// Signal conductor arrangement on the active signal layer.
#[derive(Clone, Debug, PartialEq)]
pub enum SignalTopology2d {
    /// Single-ended trace of bottom width `width_m`.
    SingleEnded { width_m: f64 },
    /// Symmetric edge-coupled differential pair of bottom width `width_m` and edge-to-edge `gap_m`.
    DifferentialPair { width_m: f64, gap_m: f64 },
}

/// Coplanar ground flood (GCPW) or finite-width guard traces on both sides of the signal trace(s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoplanarGuard2d {
    /// Edge-to-edge clearance between the outermost signal trace and each guard trace (metres).
    pub gap_m: f64,
    /// Width of each guard trace (`None` = flood to the board edges, i.e. GCPW).
    pub guard_width_m: Option<f64>,
}

/// Analytical closed-form reference for the configured line, when a textbook model applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineAnalytics2d {
    Microstrip(MicrostripAnalytics),
    CoupledMicrostrip(CoupledMicrostripAnalytics),
    Stripline(StriplineAnalytics),
    CoupledStripline(CoupledStriplineAnalytics),
}

impl LineAnalytics2d {
    pub fn nominal_z0_ohms(&self) -> f64 {
        match *self {
            Self::Microstrip(m) => m.z0_ohms,
            Self::CoupledMicrostrip(m) => m.z_diff_ohms,
            Self::Stripline(s) => s.z0_ohms,
            Self::CoupledStripline(s) => s.z_diff_ohms,
        }
    }
}

/// Shifted `y` levels for the active signal layer and its reference plane(s).
/// The top face of `plane_below` always sits at `y = 0.0`.
#[derive(Clone, Debug, PartialEq)]
pub struct StackYLevels {
    pub layer_spans: Vec<(f64, f64)>,
    pub plane_below_idx: usize,
    pub plane_above_idx: Option<usize>,
    pub y_board_lo: f64,
    pub y_board_hi: f64,
    pub y_sig_lo: f64,
    pub y_sig_hi: f64,
    pub y_gnd_bot_lo: f64,
    pub y_gnd_bot_hi: f64,
    pub y_gnd_top_lo: Option<f64>,
    pub y_gnd_top_hi: Option<f64>,
}

fn dielectric_material(label: &str, epsilon_r: f32, kind: DielectricKind, stripe_idx: usize) -> Material2d {
    let color = match kind {
        DielectricKind::Dielectric if stripe_idx.is_multiple_of(2) => [0.16, 0.45, 0.24, 0.55],
        DielectricKind::Dielectric => [0.22, 0.54, 0.30, 0.50],
        DielectricKind::SolderMask => [0.10, 0.52, 0.42, 0.45],
    };
    Material2d::dielectric(label, f64::from(epsilon_r), color)
}

/// Etched trapezoidal copper cross-section specification for 2D signal traces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TraceEtch {
    /// Sidewall etch angle in degrees measured from the horizontal substrate plane
    /// (`90.0` = vertical / rectangular; typical FR-4 acid etch is `65°–75°`).
    ///
    /// Physically invariant when sweeping trace width `W` or copper thickness `T`:
    /// `W_top = W_bot - 2 * T / tan(angle_deg)`.
    AngleDeg(f64),
    /// Polar-style explicit upper (top) trace width `W2` in metres (`W2 == W1` = rectangular).
    TopWidthM(f64),
}

impl Default for TraceEtch {
    fn default() -> Self {
        Self::AngleDeg(90.0)
    }
}

impl TraceEtch {
    /// Resolves the upper (top) copper width in metres for a trace of bottom width `w_bottom_m`
    /// and copper thickness `thickness_m`.
    pub fn top_width_m(self, w_bottom_m: f64, thickness_m: f64) -> f64 {
        if thickness_m <= 1e-12 {
            return w_bottom_m;
        }
        match self {
            Self::AngleDeg(deg) => {
                if (deg - 90.0).abs() <= 1e-4 {
                    w_bottom_m
                } else {
                    let undercut = thickness_m / deg.to_radians().tan();
                    (w_bottom_m - 2.0 * undercut).max(0.0)
                }
            }
            Self::TopWidthM(w_top) => w_top,
        }
    }

    /// Returns the sidewall angle in degrees measured from the horizontal substrate (`90°` =
    /// rectangular).
    pub fn angle_deg(self, w_bottom_m: f64, thickness_m: f64) -> f64 {
        match self {
            Self::AngleDeg(deg) => deg,
            Self::TopWidthM(w_top) => {
                let dx = 0.5 * (w_bottom_m - w_top);
                if thickness_m <= 1e-12 || dx.abs() <= 1e-12 {
                    90.0
                } else {
                    thickness_m.atan2(dx).to_degrees()
                }
            }
        }
    }

    /// Returns the IPC etch factor `EF = T / dx = 2*T / (W_bot - W_top)`, or `None` when
    /// vertical/rectangular (`EF = ∞`).
    pub fn etch_factor(self, w_bottom_m: f64, thickness_m: f64) -> Option<f64> {
        if thickness_m <= 1e-12 {
            return None;
        }
        let dx = 0.5 * (w_bottom_m - self.top_width_m(w_bottom_m, thickness_m));
        if dx <= 1e-12 {
            None
        } else {
            Some(thickness_m / dx)
        }
    }

    /// Returns `true` when the trace cross-section is effectively rectangular.
    pub fn is_rectangular(self, w_bottom_m: f64, thickness_m: f64) -> bool {
        thickness_m <= 1e-12
            || (self.top_width_m(w_bottom_m, thickness_m) - w_bottom_m).abs() <= 1e-9
    }

    /// Converts to [`TraceEtch::AngleDeg`] while preserving the current trapezoid geometry.
    pub fn to_angle_mode(self, w_bottom_m: f64, thickness_m: f64) -> Self {
        Self::AngleDeg(self.angle_deg(w_bottom_m, thickness_m).clamp(30.0, 90.0))
    }

    /// Converts to [`TraceEtch::TopWidthM`] while preserving the current trapezoid geometry.
    pub fn to_top_width_mode(self, w_bottom_m: f64, thickness_m: f64) -> Self {
        Self::TopWidthM(
            self.top_width_m(w_bottom_m, thickness_m)
                .clamp(1e-6, w_bottom_m.max(1e-6)),
        )
    }
}

/// Composable 2D PCB transmission-line configuration backed by [`PcbStackup`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransmissionLine2dConfig {
    pub label: String,
    /// Ordered top-to-bottom PCB stackup.
    pub stackup: PcbStackup,
    /// Index in `stackup.layers` of the copper layer carrying the signal trace(s).
    pub signal_layer_index: usize,
    pub topology: SignalTopology2d,
    /// Etched trapezoidal copper sidewall specification (default: `90°` rectangular).
    pub trace_etch: TraceEtch,
    pub coplanar_guard: Option<CoplanarGuard2d>,
    /// Target fine cell size around traces and gaps (metres).
    pub resolution_m: f64,
    /// Upper bound on cell width in stretched outer air regions (metres).
    pub max_cell_m: f64,
    /// Geometric grading ratio between adjacent cells (`>= 1.0`).
    pub max_ratio: f64,
    /// Open-air padding below the board (metres).
    pub air_below_m: f64,
    /// Open-air padding above the board (metres).
    pub air_above_m: f64,
    /// Lateral board + air margin outside the outermost conductor (metres).
    pub side_margin_m: f64,
}

impl Default for TransmissionLine2dConfig {
    fn default() -> Self {
        Self::microstrip_50ohm_fr4()
    }
}

impl TransmissionLine2dConfig {
    /// Standard ~50 Ω FR-4 microstrip (35 µm copper, 0.8 mm substrate, 1.48 mm trace).
    pub fn microstrip_50ohm_fr4() -> Self {
        Self {
            label: "FR-4 Microstrip (~50 Ω)".to_owned(),
            stackup: PcbStackup::microstrip_2layer(0.8e-3, FR4_EPSILON_R, 0.035e-3, None),
            signal_layer_index: 0,
            topology: SignalTopology2d::SingleEnded { width_m: 1.48e-3 },
            trace_etch: TraceEtch::default(),
            coplanar_guard: None,
            resolution_m: 0.035e-3,
            max_cell_m: 0.4e-3,
            max_ratio: 1.25,
            air_below_m: 0.4e-3,
            air_above_m: 3.2e-3,
            side_margin_m: 3.2e-3,
        }
    }

    /// Etched trapezoidal ~50 Ω FR-4 microstrip (`60°` sidewall etch angle).
    pub fn microstrip_trapezoid_50ohm_fr4() -> Self {
        let mut cfg = Self::microstrip_50ohm_fr4();
        cfg.label = "FR-4 Trapezoidal Microstrip (~50 Ω)".to_owned();
        cfg.trace_etch = TraceEtch::AngleDeg(60.0);
        cfg
    }

    /// Standard ~100 Ω FR-4 differential microstrip pair.
    pub fn diff_microstrip_100ohm_fr4() -> Self {
        Self {
            label: "FR-4 Diff Microstrip (~100 Ω)".to_owned(),
            stackup: PcbStackup::microstrip_2layer(0.8e-3, FR4_EPSILON_R, 0.035e-3, None),
            signal_layer_index: 0,
            topology: SignalTopology2d::DifferentialPair {
                width_m: 1.1e-3,
                gap_m: 0.8e-3,
            },
            trace_etch: TraceEtch::default(),
            coplanar_guard: None,
            resolution_m: 0.035e-3,
            max_cell_m: 0.4e-3,
            max_ratio: 1.25,
            air_below_m: 0.4e-3,
            air_above_m: 3.2e-3,
            side_margin_m: 3.5e-3,
        }
    }

    /// Standard ~50 Ω FR-4 centred stripline (3-copper-layer stackup).
    pub fn stripline_50ohm_fr4() -> Self {
        let h_each = 0.4e-3;
        let t_cu = 0.035e-3;
        let stackup = PcbStackup::stripline_3layer(h_each, FR4_EPSILON_R, h_each, FR4_EPSILON_R, t_cu);
        Self {
            label: "FR-4 Stripline (~50 Ω)".to_owned(),
            stackup,
            signal_layer_index: 2,
            topology: SignalTopology2d::SingleEnded { width_m: 0.36e-3 },
            trace_etch: TraceEtch::default(),
            coplanar_guard: None,
            resolution_m: 0.025e-3,
            max_cell_m: 0.3e-3,
            max_ratio: 1.25,
            air_below_m: 0.3e-3,
            air_above_m: 0.3e-3,
            side_margin_m: 2.0e-3,
        }
    }

    /// Standard ~100 Ω FR-4 differential stripline pair.
    pub fn diff_stripline_100ohm_fr4() -> Self {
        let mut cfg = Self::stripline_50ohm_fr4();
        cfg.label = "FR-4 Diff Stripline (~100 Ω)".to_owned();
        cfg.topology = SignalTopology2d::DifferentialPair {
            width_m: 0.28e-3,
            gap_m: 0.30e-3,
        };
        cfg
    }

    /// Standard ~50 Ω FR-4 grounded coplanar waveguide (GCPW).
    pub fn gcpw_50ohm_fr4() -> Self {
        let mut cfg = Self::microstrip_50ohm_fr4();
        cfg.label = "FR-4 GCPW (~50 Ω)".to_owned();
        cfg.topology = SignalTopology2d::SingleEnded { width_m: 0.90e-3 };
        cfg.coplanar_guard = Some(CoplanarGuard2d {
            gap_m: 0.25e-3,
            guard_width_m: None,
        });
        cfg
    }

    /// All built-in presets for UI selectors.
    pub fn presets() -> Vec<Self> {
        vec![
            Self::microstrip_50ohm_fr4(),
            Self::microstrip_trapezoid_50ohm_fr4(),
            Self::diff_microstrip_100ohm_fr4(),
            Self::stripline_50ohm_fr4(),
            Self::diff_stripline_100ohm_fr4(),
            Self::gcpw_50ohm_fr4(),
        ]
    }

    #[inline]
    pub fn is_coupled(&self) -> bool {
        matches!(self.topology, SignalTopology2d::DifferentialPair { .. })
    }

    /// Reference to the active signal copper layer, if valid.
    pub fn active_signal_layer(&self) -> Option<&pcb_stackup::StackupLayer> {
        self.stackup.layers.get(self.signal_layer_index)
    }

    /// Index of the nearest reference `Plane` below `signal_layer_index`.
    pub fn plane_below_index(&self) -> Option<usize> {
        ((self.signal_layer_index + 1)..self.stackup.layers.len()).find(|&i| {
            matches!(
                self.stackup.layers[i].kind,
                StackupLayerKind::Copper {
                    role: CopperRole::Plane,
                    ..
                }
            )
        })
    }

    /// Index of the nearest reference `Plane` above `signal_layer_index`, if any.
    pub fn plane_above_index(&self) -> Option<usize> {
        (0..self.signal_layer_index).rev().find(|&i| {
            matches!(
                self.stackup.layers[i].kind,
                StackupLayerKind::Copper {
                    role: CopperRole::Plane,
                    ..
                }
            )
        })
    }

    /// Returns `true` when the active signal layer has zero thickness (2D PEC sheet).
    pub fn uses_pec_sheets(&self) -> bool {
        self.active_signal_layer()
            .is_some_and(|l| l.thickness_m.abs() <= 1e-12)
    }

    /// Computes shifted `y` levels (`plane_below` top face at `y = 0.0`).
    pub fn stack_y_levels(&self) -> Result<StackYLevels, String> {
        let spans = self.stackup.z_spans_from_bottom();
        if self.signal_layer_index >= self.stackup.layers.len() {
            return Err(format!(
                "signal_layer_index {} out of range ({} layers)",
                self.signal_layer_index,
                self.stackup.layers.len()
            ));
        }
        if !self.stackup.layers[self.signal_layer_index].is_signal() {
            return Err(format!(
                "signal_layer_index {} ('{}') is not a Signal layer",
                self.signal_layer_index, self.stackup.layers[self.signal_layer_index].name
            ));
        }

        // Stackup layers are ordered top-to-bottom (index 0 = top, last = bottom).
        let plane_below_idx = ((self.signal_layer_index + 1)..self.stackup.layers.len())
            .find(|&i| {
                matches!(
                    self.stackup.layers[i].kind,
                    StackupLayerKind::Copper {
                        role: CopperRole::Plane,
                        ..
                    }
                )
            })
            .ok_or_else(|| "stackup needs a reference Plane layer below the signal layer".to_owned())?;

        let plane_above_idx = (0..self.signal_layer_index).rev().find(|&i| {
            matches!(
                self.stackup.layers[i].kind,
                StackupLayerKind::Copper {
                    role: CopperRole::Plane,
                    ..
                }
            )
        });

        // Shift so the top of `plane_below` is at y = 0.0.
        let y_shift = spans[plane_below_idx].1;
        let shifted: Vec<(f64, f64)> = spans
            .into_iter()
            .map(|(lo, hi)| (lo - y_shift, hi - y_shift))
            .collect();

        let y_board_lo = shifted.last().map(|s| s.0).unwrap_or(0.0);
        let y_board_hi = shifted.first().map(|s| s.1).unwrap_or(0.0);
        let (y_sig_lo, y_sig_hi) = shifted[self.signal_layer_index];
        let (y_gnd_bot_lo, y_gnd_bot_hi) = shifted[plane_below_idx];
        let (y_gnd_top_lo, y_gnd_top_hi) = match plane_above_idx {
            Some(idx) => (Some(shifted[idx].0), Some(shifted[idx].1)),
            None => (None, None),
        };

        Ok(StackYLevels {
            layer_spans: shifted,
            plane_below_idx,
            plane_above_idx,
            y_board_lo,
            y_board_hi,
            y_sig_lo,
            y_sig_hi,
            y_gnd_bot_lo,
            y_gnd_bot_hi,
            y_gnd_top_lo,
            y_gnd_top_hi,
        })
    }

    /// Returns the copper thickness (metres) of the active signal layer.
    pub fn signal_thickness_m(&self) -> f64 {
        self.stackup
            .layers
            .get(self.signal_layer_index)
            .map_or(0.0, |l| l.thickness_m)
    }

    /// Returns the base (bottom) trace width `W1` in metres.
    pub fn trace_bottom_width_m(&self) -> f64 {
        match self.topology {
            SignalTopology2d::SingleEnded { width_m }
            | SignalTopology2d::DifferentialPair { width_m, .. } => width_m,
        }
    }

    /// Returns the resolved upper (top) trace width `W2` in metres after etching.
    pub fn trace_top_width_m(&self) -> f64 {
        self.trace_etch
            .top_width_m(self.trace_bottom_width_m(), self.signal_thickness_m())
    }

    /// Returns the resolved sidewall etch angle in degrees (`90°` = rectangular).
    pub fn trace_etch_angle_deg(&self) -> f64 {
        self.trace_etch
            .angle_deg(self.trace_bottom_width_m(), self.signal_thickness_m())
    }

    /// Returns the IPC etch factor `EF = T / dx`, or `None` when rectangular.
    pub fn trace_etch_factor(&self) -> Option<f64> {
        self.trace_etch
            .etch_factor(self.trace_bottom_width_m(), self.signal_thickness_m())
    }

    pub fn validate(&self) -> Result<(), String> {
        self.stackup.validate()?;
        self.stack_y_levels()?;

        match self.topology {
            SignalTopology2d::SingleEnded { width_m } => {
                if !width_m.is_finite() || width_m <= 0.0 {
                    return Err(format!("trace width must be > 0 (got {width_m})"));
                }
            }
            SignalTopology2d::DifferentialPair { width_m, gap_m } => {
                if !width_m.is_finite() || width_m <= 0.0 {
                    return Err(format!("trace width must be > 0 (got {width_m})"));
                }
                if !gap_m.is_finite() || gap_m <= 0.0 {
                    return Err(format!("differential gap must be > 0 (got {gap_m})"));
                }
            }
        }
        let w_bot = self.trace_bottom_width_m();
        let t_cu = self.signal_thickness_m();
        match self.trace_etch {
            TraceEtch::AngleDeg(deg) => {
                if !deg.is_finite() || !(25.0..=90.0).contains(&deg) {
                    return Err(format!("etch angle must be in [25°, 90°] (got {deg:.1}°)"));
                }
                if t_cu > 1e-12 && self.trace_etch.top_width_m(w_bot, t_cu) <= 1e-9 {
                    return Err(format!(
                        "etch angle {deg:.1}° pinches trace top width to ≤ 0 for W={:.3} mm, T={:.3} mm",
                        w_bot * 1e3,
                        t_cu * 1e3
                    ));
                }
            }
            TraceEtch::TopWidthM(w_top) => {
                if !w_top.is_finite() || w_top <= 0.0 {
                    return Err(format!("top trace width W2 must be > 0 (got {w_top})"));
                }
                if w_top > w_bot * (1.0 + 1e-6) {
                    return Err(format!(
                        "top trace width W2 ({:.3} mm) must be ≤ bottom width W1 ({:.3} mm)",
                        w_top * 1e3,
                        w_bot * 1e3
                    ));
                }
            }
        }
        if let Some(guard) = self.coplanar_guard {
            if !guard.gap_m.is_finite() || guard.gap_m <= 0.0 {
                return Err(format!("guard gap must be > 0 (got {})", guard.gap_m));
            }
            if let Some(w) = guard.guard_width_m
                && (!w.is_finite() || w <= 0.0)
            {
                return Err(format!("guard width must be > 0 (got {w})"));
            }
        }
        if !self.resolution_m.is_finite() || self.resolution_m <= 0.0 {
            return Err("resolution_m must be > 0".to_owned());
        }
        if !self.max_cell_m.is_finite() || self.max_cell_m < self.resolution_m {
            return Err("max_cell_m must be >= resolution_m".to_owned());
        }
        if !self.max_ratio.is_finite() || self.max_ratio < 1.0 {
            return Err("max_ratio must be >= 1.0".to_owned());
        }
        for (name, v) in [
            ("air_below_m", self.air_below_m),
            ("air_above_m", self.air_above_m),
            ("side_margin_m", self.side_margin_m),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{name} must be >= 0 (got {v})"));
            }
        }
        Ok(())
    }

    /// Computes closed-form textbook reference analytics when applicable (no coplanar guards or
    /// top coverlay).
    pub fn analytics(&self) -> Option<Result<LineAnalytics2d, String>> {
        if self.coplanar_guard.is_some() {
            return None;
        }
        let levels = match self.stack_y_levels() {
            Ok(l) => l,
            Err(e) => return Some(Err(e)),
        };

        let sig_idx = self.signal_layer_index;
        let d_below = self.stackup.dielectric_between(sig_idx, levels.plane_below_idx)?;
        let t = (levels.y_sig_hi - levels.y_sig_lo).max(0.0);

        if let Some(plane_above) = levels.plane_above_idx {
            let d_above = self.stackup.dielectric_between(plane_above, sig_idx)?;
            return match self.topology {
                SignalTopology2d::SingleEnded { width_m } => Some(
                    stripline_cohn(
                        width_m,
                        d_below.total_thickness_m,
                        d_below.effective_er,
                        d_above.total_thickness_m,
                        d_above.effective_er,
                        t,
                    )
                    .map(LineAnalytics2d::Stripline),
                ),
                SignalTopology2d::DifferentialPair { width_m, gap_m }
                    if (d_below.total_thickness_m - d_above.total_thickness_m).abs() < 1e-9
                        && (d_below.effective_er - d_above.effective_er).abs() < 1e-5 =>
                {
                    let b = d_below.total_thickness_m + d_above.total_thickness_m + t;
                    Some(
                        coupled_stripline_cohn(width_m, gap_m, b, d_below.effective_er, t)
                            .map(LineAnalytics2d::CoupledStripline),
                    )
                }
                _ => None,
            };
        }

        if self.stackup.coverlay_above(sig_idx).is_some() {
            return None;
        }
        match self.topology {
            SignalTopology2d::SingleEnded { width_m } => Some(
                microstrip_hammerstad_jensen(
                    width_m,
                    d_below.total_thickness_m,
                    d_below.effective_er,
                    t,
                )
                .map(LineAnalytics2d::Microstrip),
            ),
            SignalTopology2d::DifferentialPair { width_m, gap_m } => Some(
                coupled_microstrip_kirschning_jensen(
                    width_m,
                    gap_m,
                    d_below.total_thickness_m,
                    d_below.effective_er,
                    t,
                )
                .map(LineAnalytics2d::CoupledMicrostrip),
            ),
        }
    }

    /// Half-width of the active conductor ensemble (signal traces + optional guards).
    fn conductor_half_width(&self) -> f64 {
        let sig_half = match self.topology {
            SignalTopology2d::SingleEnded { width_m } => 0.5 * width_m,
            SignalTopology2d::DifferentialPair { width_m, gap_m } => 0.5 * gap_m + width_m,
        };
        match self.coplanar_guard {
            Some(CoplanarGuard2d {
                gap_m,
                guard_width_m: Some(gw),
            }) => sig_half + gap_m + gw,
            Some(CoplanarGuard2d {
                gap_m,
                guard_width_m: None,
            }) => sig_half + gap_m,
            None => sig_half,
        }
    }

    /// Builds the 2D Cartesian [`ContinuousScene2d`] in metres.
    pub fn build(&self) -> Result<ContinuousScene2d, String> {
        self.validate()?;
        let levels = self.stack_y_levels()?;

        let board_half_x = self.conductor_half_width() + self.side_margin_m;
        let mut scene = ContinuousScene2d::cartesian();

        let gnd = scene.add_net("gnd");
        let sig_nets = match self.topology {
            SignalTopology2d::SingleEnded { .. } => vec![scene.add_net("sig")],
            SignalTopology2d::DifferentialPair { .. } => {
                vec![scene.add_net("sig_p"), scene.add_net("sig_n")]
            }
        };

        // 1. Dielectric layers across the board width (including prepreg/resin filling buried
        //    copper signal layers when a dielectric layer sits directly above the signal layer,
        //    and conformal tapered soldermask draping over surface signal traces).
        let mut diel_stripe = 0usize;
        let t_cu = levels.y_sig_hi - levels.y_sig_lo;
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Dielectric {
                epsilon_r, kind, ..
            } = layer.kind
            {
                let (mut y0, y1) = levels.layer_spans[idx];
                let covers_signal = idx + 1 == self.signal_layer_index && t_cu > 1e-12;
                let stripe = diel_stripe;
                if kind == DielectricKind::Dielectric {
                    diel_stripe += 1;
                }
                if covers_signal && kind == DielectricKind::SolderMask {
                    let h_mask = (y1 - y0).max(0.0);
                    let mat = dielectric_material(&layer.name, epsilon_r, kind, stripe);
                    // Base coat on bare substrate outside/between traces
                    let base_y_hi = (levels.y_sig_lo + h_mask).min(y1);
                    if base_y_hi > levels.y_sig_lo {
                        let id = scene.add_dielectric(
                            mat.clone(),
                            Shape2d::rect([-board_half_x, levels.y_sig_lo], [board_half_x, base_y_hi]),
                        );
                        scene.label(id, layer.name.clone());
                    }
                    // Conformal hood over each signal trace, matching the copper etch taper
                    let w_bot = self.trace_bottom_width_m();
                    let w_top = self.trace_etch.top_width_m(w_bot, t_cu);
                    let w_hood_bot = w_bot + 2.0 * h_mask;
                    let w_hood_top = if self.trace_etch.is_rectangular(w_bot, t_cu) {
                        w_hood_bot
                    } else {
                        let slope_inv = (0.5 * (w_bot - w_top)) / t_cu;
                        (w_hood_bot - 2.0 * (t_cu + h_mask) * slope_inv).max(w_top)
                    };
                    let trace_centers: Vec<f64> = match self.topology {
                        SignalTopology2d::SingleEnded { .. } => vec![0.0],
                        SignalTopology2d::DifferentialPair { width_m, gap_m } => {
                            let xc = 0.5 * (gap_m + width_m);
                            vec![-xc, xc]
                        }
                    };
                    for xc in trace_centers {
                        let hood = if (w_hood_bot - w_hood_top).abs() <= 1e-9 {
                            Shape2d::rect(
                                [xc - 0.5 * w_hood_bot, levels.y_sig_lo],
                                [xc + 0.5 * w_hood_bot, y1],
                            )
                        } else {
                            Shape2d::trapezoid(xc, levels.y_sig_lo, y1, w_hood_bot, w_hood_top)
                        };
                        let id = scene.add_dielectric(mat.clone(), hood);
                        scene.label(id, format!("{}_hood", layer.name));
                    }
                    // Conformal coat over optional coplanar guard pours
                    if let Some(guard) = self.coplanar_guard {
                        let sig_outer = match self.topology {
                            SignalTopology2d::SingleEnded { width_m } => 0.5 * width_m,
                            SignalTopology2d::DifferentialPair { width_m, gap_m } => {
                                0.5 * gap_m + width_m
                            }
                        };
                        let g_inner = sig_outer + guard.gap_m;
                        let g_outer = match guard.guard_width_m {
                            Some(w) => (g_inner + w).min(board_half_x),
                            None => board_half_x,
                        };
                        if g_outer > g_inner {
                            for sign in [-1.0_f64, 1.0_f64] {
                                let x0 = ((sign * g_inner).min(sign * g_outer) - h_mask)
                                    .max(-board_half_x);
                                let x1 = ((sign * g_inner).max(sign * g_outer) + h_mask)
                                    .min(board_half_x);
                                let id = scene.add_dielectric(
                                    mat.clone(),
                                    Shape2d::rect([x0, levels.y_sig_lo], [x1, y1]),
                                );
                                scene.label(id, format!("{}_guard_hood", layer.name));
                            }
                        }
                    }
                    continue;
                }

                if covers_signal {
                    y0 = levels.y_sig_lo;
                }
                if y1 > y0 {
                    let mat = dielectric_material(&layer.name, epsilon_r, kind, stripe);
                    let id = scene.add_dielectric(
                        mat,
                        Shape2d::rect([-board_half_x, y0], [board_half_x, y1]),
                    );
                    scene.label(id, layer.name.clone());
                }
            }
        }

        // 2. Reference ground planes (bottom and optional top)
        for &plane_idx in &[Some(levels.plane_below_idx), levels.plane_above_idx] {
            if let Some(idx) = plane_idx {
                let (y0, y1) = levels.layer_spans[idx];
                let shape = if (y1 - y0).abs() <= 1e-12 {
                    Shape2d::segment([-board_half_x, y0], [board_half_x, y0])
                } else {
                    Shape2d::rect([-board_half_x, y0], [board_half_x, y1])
                };
                let id = scene.add_conductor(gnd, shape);
                scene.label(id, self.stackup.layers[idx].name.clone());
            }
        }

        // 3. Signal trace(s) on the active signal layer (trapezoid when etched and thickness > 0)
        let y_lo = levels.y_sig_lo;
        let y_hi = levels.y_sig_hi;
        let t_cu = y_hi - y_lo;
        let make_trace_shape = |x_center: f64, w_bottom: f64| -> Shape2d {
            if t_cu.abs() <= 1e-12 {
                Shape2d::segment(
                    [x_center - 0.5 * w_bottom, y_lo],
                    [x_center + 0.5 * w_bottom, y_lo],
                )
            } else if self.trace_etch.is_rectangular(w_bottom, t_cu) {
                Shape2d::rect(
                    [x_center - 0.5 * w_bottom, y_lo],
                    [x_center + 0.5 * w_bottom, y_hi],
                )
            } else {
                let w_top = self.trace_etch.top_width_m(w_bottom, t_cu);
                Shape2d::trapezoid(x_center, y_lo, y_hi, w_bottom, w_top)
            }
        };

        match self.topology {
            SignalTopology2d::SingleEnded { width_m } => {
                let id = scene.add_conductor(sig_nets[0], make_trace_shape(0.0, width_m));
                scene.label(id, "trace");
            }
            SignalTopology2d::DifferentialPair { width_m, gap_m } => {
                let xc = 0.5 * (gap_m + width_m);
                let id_p = scene.add_conductor(sig_nets[0], make_trace_shape(-xc, width_m));
                let id_n = scene.add_conductor(sig_nets[1], make_trace_shape(xc, width_m));
                scene.label(id_p, "trace_p");
                scene.label(id_n, "trace_n");
            }
        }

        // 4. Optional coplanar ground / guard traces tied to `gnd`
        if let Some(guard) = self.coplanar_guard {
            let sig_outer = match self.topology {
                SignalTopology2d::SingleEnded { width_m } => 0.5 * width_m,
                SignalTopology2d::DifferentialPair { width_m, gap_m } => 0.5 * gap_m + width_m,
            };
            let g_inner = sig_outer + guard.gap_m;
            let g_outer = match guard.guard_width_m {
                Some(w) => (g_inner + w).min(board_half_x),
                None => board_half_x,
            };
            if g_outer > g_inner {
                for (sign, name) in [(-1.0_f64, "guard_left"), (1.0_f64, "guard_right")] {
                    let x0 = (sign * g_inner).min(sign * g_outer);
                    let x1 = (sign * g_inner).max(sign * g_outer);
                    let shape = if (y_hi - y_lo).abs() <= 1e-12 {
                        Shape2d::segment([x0, y_lo], [x1, y_lo])
                    } else {
                        Shape2d::rect([x0, y_lo], [x1, y_hi])
                    };
                    let id = scene.add_conductor(gnd, shape);
                    scene.label(id, name);
                }
            }
        }

        Ok(scene)
    }

    /// Builds the graded [`Mesher2d`] for `scene`.
    pub fn mesher(&self, scene: &ContinuousScene2d) -> Result<Mesher2d, String> {
        let levels = self.stack_y_levels()?;
        let fine_half_x = self.conductor_half_width()
            + match self.coplanar_guard {
                Some(g) => g.gap_m,
                None => 0.5 * self.conductor_half_width().max(self.resolution_m * 4.0),
            };
        let fine_y_lo = levels.y_gnd_bot_hi;
        let fine_y_hi = levels
            .y_gnd_top_lo
            .unwrap_or(levels.y_sig_hi + (levels.y_sig_lo - levels.y_gnd_bot_hi).max(4.0 * self.resolution_m));

        let fine_box = electrostatic_2d::Aabb2d::new(
            [-fine_half_x, fine_y_lo],
            [fine_half_x, fine_y_hi],
        );

        let mut mesher = Mesher2d::new()
            .max_cell(self.max_cell_m)
            .max_ratio(self.max_ratio)
            .padding_axis(Axis2d::X, 0.0, 0.0)
            .padding_axis(Axis2d::Y, self.air_below_m, self.air_above_m)
            .refine(fine_box, self.resolution_m);

        // Ensure thin copper traces and etched sidewalls have adequate resolution
        let _ = scene;
        let t_cu = levels.y_sig_hi - levels.y_sig_lo;
        if t_cu > 1e-12 {
            let w_bot = self.trace_bottom_width_m();
            let w_top = self.trace_etch.top_width_m(w_bot, t_cu);
            let is_tapered = (w_bot - w_top).abs() > 1e-9;

            let cu_box = electrostatic_2d::Aabb2d::new(
                [-fine_half_x, levels.y_sig_lo],
                [fine_half_x, levels.y_sig_hi],
            );
            mesher = mesher.min_cells(cu_box, Axis2d::Y, if is_tapered { 4 } else { 2 });

            // Refine horizontally across each sloped copper sidewall so thin undercuts aren't
            // swallowed by coarser trace cells.
            if is_tapered {
                let half_bot = 0.5 * w_bot;
                let half_top = 0.5 * w_top;
                let centers: Vec<f64> = match self.topology {
                    SignalTopology2d::SingleEnded { .. } => vec![0.0],
                    SignalTopology2d::DifferentialPair { width_m, gap_m } => {
                        let xc = 0.5 * (gap_m + width_m);
                        vec![-xc, xc]
                    }
                };
                for xc in centers {
                    let left_wall = electrostatic_2d::Aabb2d::new(
                        [xc - half_bot.max(half_top), levels.y_sig_lo],
                        [xc - half_bot.min(half_top), levels.y_sig_hi],
                    );
                    let right_wall = electrostatic_2d::Aabb2d::new(
                        [xc + half_bot.min(half_top), levels.y_sig_lo],
                        [xc + half_bot.max(half_top), levels.y_sig_hi],
                    );
                    mesher = mesher
                        .min_cells(left_wall, Axis2d::X, 4)
                        .min_cells(right_wall, Axis2d::X, 4);
                }
            }
        }

        Ok(mesher)
    }

    /// Convenience: builds `ContinuousScene2d` and meshes it into `(ContinuousScene2d, DiscreteScene2d, MeshReport2d)`.
    pub fn mesh(&self) -> Result<(ContinuousScene2d, DiscreteScene2d, MeshReport2d), String> {
        let scene = self.build()?;
        let mesher = self.mesher(&scene)?;
        let (discrete, report) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
        Ok((scene, discrete, report))
    }
}
