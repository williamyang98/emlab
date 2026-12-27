//! [`TransmissionLine2dConfig`]: composable 2D PCB transmission-line cross-section descriptor
//! backed by [`pcb_stackup::PcbStackup`], owning validation, analytical reference models,
//! [`ContinuousScene2d`] construction, and [`Mesher2d`] setup.

use electrostatic_2d::{
    Axis2d, ContinuousScene2d, DiscreteScene2d, Material2d, MeshReport2d, Mesher2d, Shape2d,
};
use pcb_stackup::{CopperContent, DielectricKind, PcbStackup, StackupLayer, StackupLayerKind};
use rf_math::{
    LineAnalytics, coupled_microstrip_kirschning_jensen, coupled_stripline_cohn,
    microstrip_hammerstad_jensen, stripline_cohn,
};

pub(crate) const FR4_EPSILON_R: f32 = 4.4;

/// Signal conductor arrangement on the active signal layer.
#[derive(Clone, Debug, PartialEq)]
pub enum SignalTopology2d {
    /// Single-ended trace of bottom width `width_m`.
    SingleEnded { width_m: f64 },
    /// Symmetric edge-coupled differential pair of bottom width `width_m` and edge-to-edge `gap_m`.
    DifferentialPair { width_m: f64, gap_m: f64 },
}

/// Coplanar ground flood (GCPW) or finite-width guard traces on both sides of the signal trace(s).
///
/// Their sides have the slope of the signal trace's ([`TransmissionLine2dConfig::trace_etch`]).
/// They are held at ground, as if stitched to the plane below all along the line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoplanarGuard2d {
    /// Clearance between the outermost signal trace and each guard trace, at the bottom of the
    /// copper (metres).
    pub gap_m: f64,
    /// Width of each guard trace at its bottom (`None` = flood to the board edges, i.e. GCPW).
    pub guard_width_m: Option<f64>,
}

/// Traces on two signal layers that face each other, with the same copper on both. Their wide sides
/// face each other too.
///
/// With [`SignalTopology2d::SingleEnded`] there is one trace per layer, `+` above `-`. With
/// [`SignalTopology2d::DifferentialPair`] each layer has a pair, and the lower one is mirrored, so
/// that every trace faces one of the other polarity. Either way there are two nets, and the line is
/// differential.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Broadside2d {
    /// How far the copper of the lower layer is moved sideways from below that of the upper layer,
    /// centre to centre (metres).
    pub offset_m: f64,
}

/// A signal layer that carries copper.
struct SignalRow {
    /// Index in the stackup.
    layer: usize,
    /// The side of the copper that was not etched, and is the widest.
    y_base: f64,
    y_top: f64,
    /// Index of the layer that covers the copper, if there is one.
    cover: Option<usize>,
}

impl SignalRow {
    fn thickness_m(&self) -> f64 {
        (self.y_top - self.y_base).abs()
    }

    /// The height `h` above the base, in the direction in which the copper was plated.
    fn y_at(&self, h: f64) -> f64 {
        self.y_base + if self.y_top < self.y_base { -h } else { h }
    }
}

/// One piece of copper on a signal layer: a trace or a guard.
struct LayerCopper {
    name: String,
    /// Which of the line's [`SignalRow`]s it is on.
    row: usize,
    /// Index of its signal net, or `None` for a guard.
    signal: Option<usize>,
    /// Left and right edge at the bottom of the copper.
    x: [f64; 2],
    /// How far the left and right side lean inwards from the bottom of the copper to its top.
    lean: [f64; 2],
}

impl LayerCopper {
    /// The cross-section on `row`: a sheet if that has no thickness.
    fn shape(&self, row: &SignalRow) -> Shape2d {
        let [x0, x1] = self.x;
        if row.thickness_m() <= 1e-12 {
            Shape2d::segment([x0, row.y_base], [x1, row.y_base])
        } else {
            Self::sloped(self.x, [x0 + self.lean[0], x1 - self.lean[1]], row.y_base, row.y_top)
        }
    }

    /// The solder mask over the copper: `h` thick on top and, measured along the board, on the
    /// sides, which keep the copper's slope. It ends at `±x_max`.
    fn mask_shape(&self, row: &SignalRow, h: f64, x_max: f64) -> Shape2d {
        let t = row.thickness_m();
        let bottom = [self.x[0] - h, self.x[1] + h];
        // Never narrower than the top of the copper, however flat the slope
        let lean = self.lean.map(|l| (l * (t + h) / t).min(l + h));
        let top = [bottom[0] + lean[0], bottom[1] - lean[1]];
        let clip = |x: [f64; 2]| x.map(|x| x.clamp(-x_max, x_max));
        Self::sloped(clip(bottom), clip(top), row.y_base, row.y_at(t + h))
    }

    fn sloped(bottom: [f64; 2], top: [f64; 2], y_base: f64, y_top: f64) -> Shape2d {
        if bottom == top {
            let (y_lo, y_hi) = (y_base.min(y_top), y_base.max(y_top));
            return Shape2d::rect([bottom[0], y_lo], [bottom[1], y_hi]);
        }
        Shape2d::polygon(vec![
            [bottom[0], y_base],
            [bottom[1], y_base],
            [top[1], y_top],
            [top[0], y_top],
        ])
    }
}

/// Shifted `y` levels for the active signal layer and its reference plane(s).
/// The top face of `plane_below` sits at `y = 0.0`, or that of the lower signal layer of broadside
/// traces without a plane below.
#[derive(Clone, Debug, PartialEq)]
pub struct StackYLevels {
    pub layer_spans: Vec<(f64, f64)>,
    /// Only `None` for broadside traces.
    pub plane_below_idx: Option<usize>,
    pub plane_above_idx: Option<usize>,
    pub y_board_lo: f64,
    pub y_board_hi: f64,
    pub y_sig_lo: f64,
    pub y_sig_hi: f64,
    pub y_gnd_bot_lo: Option<f64>,
    pub y_gnd_bot_hi: Option<f64>,
    pub y_gnd_top_lo: Option<f64>,
    pub y_gnd_top_hi: Option<f64>,
}

fn dielectric_material(layer: &StackupLayer, kind: DielectricKind, stripe_idx: usize) -> Material2d {
    let color = match kind {
        DielectricKind::Dielectric if stripe_idx.is_multiple_of(2) => [0.16, 0.45, 0.24, 0.55],
        DielectricKind::Dielectric => [0.22, 0.54, 0.30, 0.50],
        DielectricKind::SolderMask => [0.10, 0.52, 0.42, 0.45],
    };
    Material2d::dielectric(&layer.name, layer.epsilon_r().map_or(1.0, f64::from), color)
        .with_loss_tangent(layer.loss_tangent().map_or(0.0, f64::from))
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
    /// Explicit upper (top) trace width `W0` in metres (`W0 == W` = rectangular).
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
    /// Index in `stackup.layers` of the copper layer carrying the signal trace(s). Not used by
    /// broadside traces, which are on the stackup's only two signal layers.
    pub signal_layer_index: usize,
    pub topology: SignalTopology2d,
    /// Etched trapezoidal copper sidewall specification (default: `90°` rectangular).
    pub trace_etch: TraceEtch,
    pub coplanar_guard: Option<CoplanarGuard2d>,
    /// Puts copper on two signal layers (`None` = only on `signal_layer_index`).
    pub broadside: Option<Broadside2d>,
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
    /// A bare ~50 Ω microstrip: a 1.48 mm trace of 35 µm copper, on 0.8 mm of FR-4 over ground.
    fn default() -> Self {
        Self {
            label: "Transmission line".to_owned(),
            stackup: PcbStackup::microstrip_2layer(0.8e-3, FR4_EPSILON_R, 0.035e-3, None),
            signal_layer_index: 0,
            topology: SignalTopology2d::SingleEnded { width_m: 1.48e-3 },
            trace_etch: TraceEtch::default(),
            coplanar_guard: None,
            broadside: None,
            resolution_m: 0.035e-3,
            max_cell_m: 0.4e-3,
            max_ratio: 1.25,
            air_below_m: 0.4e-3,
            air_above_m: 3.2e-3,
            side_margin_m: 3.2e-3,
        }
    }
}

impl TransmissionLine2dConfig {
    /// Whether the line has two signal nets: a pair, or broadside traces.
    #[inline]
    pub fn is_coupled(&self) -> bool {
        self.has_pair_per_layer() || self.broadside.is_some()
    }

    /// Whether there are two traces beside each other on a layer.
    #[inline]
    pub fn has_pair_per_layer(&self) -> bool {
        matches!(self.topology, SignalTopology2d::DifferentialPair { .. })
    }

    /// The signal layers that carry copper, from the top: two for broadside traces.
    pub fn signal_layers(&self) -> Result<Vec<usize>, String> {
        if self.broadside.is_some() {
            return Ok(self.stackup.broadside_layers()?.to_vec());
        }
        let idx = self.signal_layer_index;
        match self.stackup.layers.get(idx) {
            None => Err(format!(
                "signal_layer_index {idx} out of range ({} layers)",
                self.stackup.layers.len()
            )),
            Some(layer) if !layer.is_signal() => {
                Err(format!("signal_layer_index {idx} ('{}') is not a Signal layer", layer.name))
            }
            Some(_) => Ok(vec![idx]),
        }
    }

    /// Turns the line into broadside traces right below each other, with the second signal layer
    /// that [`PcbStackup::make_broadside`] gives it.
    pub fn enable_broadside(&mut self) -> Result<(), String> {
        let [upper, _] = self.stackup.make_broadside(self.signal_layer_index)?;
        self.signal_layer_index = upper;
        self.broadside = Some(Broadside2d::default());
        self.open_broadside_air();
        Ok(())
    }

    /// Gives broadside traces at least as much air on a side without a plane as beside them.
    pub fn open_broadside_air(&mut self) {
        if self.broadside.is_none() {
            return;
        }
        if self.plane_below_index().is_none() {
            self.air_below_m = self.air_below_m.max(self.side_margin_m);
        }
        if self.plane_above_index().is_none() {
            self.air_above_m = self.air_above_m.max(self.side_margin_m);
        }
    }

    /// Whether any conductor is ground. Without one, a pair only has an odd mode.
    pub fn has_ground(&self) -> bool {
        self.coplanar_guard.is_some()
            || self.plane_below_index().is_some()
            || self.plane_above_index().is_some()
    }

    /// Keeps the traces of the upper layer, and makes the lower one ground.
    pub fn disable_broadside(&mut self) {
        if self.broadside.take().is_some()
            && let Ok([upper, lower]) = self.stackup.broadside_layers()
        {
            self.signal_layer_index = upper;
            let mut signal = Some(upper);
            self.stackup.set_copper_content(lower, CopperContent::GROUND, &mut signal);
        }
    }

    /// Reference to the active signal copper layer, if valid.
    pub fn active_signal_layer(&self) -> Option<&pcb_stackup::StackupLayer> {
        self.stackup.layers.get(self.signal_layer_index)
    }

    /// Index of the nearest reference `Plane` below every trace.
    pub fn plane_below_index(&self) -> Option<usize> {
        self.stackup.nearest_plane_below(*self.signal_layers().ok()?.last()?)
    }

    /// Index of the nearest reference `Plane` above every trace, if any.
    pub fn plane_above_index(&self) -> Option<usize> {
        self.stackup.nearest_plane_above(*self.signal_layers().ok()?.first()?)
    }

    /// Returns `true` when the active signal layer has zero thickness (2D PEC sheet).
    pub fn uses_pec_sheets(&self) -> bool {
        self.active_signal_layer()
            .is_some_and(|l| l.thickness_m.abs() <= 1e-12)
    }

    /// Computes shifted `y` levels (see [`StackYLevels`]).
    pub fn stack_y_levels(&self) -> Result<StackYLevels, String> {
        let spans = self.stackup.z_spans_from_bottom();
        let signal_layers = self.signal_layers()?;
        let (upper, lower) = (signal_layers[0], signal_layers[signal_layers.len() - 1]);
        let plane_below_idx = self.stackup.nearest_plane_below(lower);
        let plane_above_idx = self.stackup.nearest_plane_above(upper);
        if plane_below_idx.is_none() && self.broadside.is_none() {
            return Err("stackup needs a reference Plane layer below the signal layer".to_owned());
        }

        let y_shift = spans[plane_below_idx.unwrap_or(lower)].1;
        let shifted: Vec<(f64, f64)> = spans
            .into_iter()
            .map(|(lo, hi)| (lo - y_shift, hi - y_shift))
            .collect();

        let y_board_lo = shifted.last().map(|s| s.0).unwrap_or(0.0);
        let y_board_hi = shifted.first().map(|s| s.1).unwrap_or(0.0);
        let (y_sig_lo, y_sig_hi) = shifted[upper];
        let level = |idx: Option<usize>| idx.map(|idx| shifted[idx]).unzip();
        let (y_gnd_bot_lo, y_gnd_bot_hi) = level(plane_below_idx);
        let (y_gnd_top_lo, y_gnd_top_hi) = level(plane_above_idx);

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

    /// Returns the base (bottom) trace width `W` in metres.
    pub fn trace_bottom_width_m(&self) -> f64 {
        match self.topology {
            SignalTopology2d::SingleEnded { width_m }
            | SignalTopology2d::DifferentialPair { width_m, .. } => width_m,
        }
    }

    /// Returns the resolved upper (top) trace width `W0` in metres after etching.
    pub fn trace_top_width_m(&self) -> f64 {
        self.trace_etch
            .top_width_m(self.trace_bottom_width_m(), self.signal_thickness_m())
    }

    /// How far each side of the trace leans inwards from its bottom to its top (metres). The guards
    /// are etched with the trace, so their sides lean as far.
    pub fn side_lean_m(&self) -> f64 {
        self.side_lean_at_m(self.signal_thickness_m())
    }

    /// [`Self::side_lean_m`] for copper of thickness `t`.
    fn side_lean_at_m(&self, t: f64) -> f64 {
        let w = self.trace_bottom_width_m();
        if self.trace_etch.is_rectangular(w, t) {
            0.0
        } else {
            0.5 * (w - self.trace_etch.top_width_m(w, t))
        }
    }

    /// Width of each guard at the top of the copper, or `None` without guards of a finite width.
    pub fn guard_top_width_m(&self) -> Option<f64> {
        Some(self.coplanar_guard?.guard_width_m? - 2.0 * self.side_lean_m())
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
        let t_cu = self
            .signal_layers()?
            .into_iter()
            .map(|idx| self.stackup.layers[idx].thickness_m)
            .fold(0.0, f64::max);
        let lean = self.side_lean_at_m(t_cu);
        if let Some(broadside) = self.broadside
            && !broadside.offset_m.is_finite()
        {
            return Err(format!("broadside offset must be finite (got {})", broadside.offset_m));
        }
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
                    return Err(format!("top trace width W0 must be > 0 (got {w_top})"));
                }
                if w_top > w_bot * (1.0 + 1e-6) {
                    return Err(format!(
                        "top trace width W0 ({:.3} mm) must be ≤ bottom width W ({:.3} mm)",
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
            if let Some(w) = guard.guard_width_m
                && w - 2.0 * lean <= 1e-9
            {
                return Err(format!(
                    "guards are too narrow for their slope: each side leans in by {:.3} mm, so they \
                     must be wider than {:.3} mm",
                    lean * 1e3,
                    2.0 * lean * 1e3
                ));
            }
            if guard.guard_width_m.is_none()
                && lean > 0.0
                && self.side_margin_m <= lean
            {
                return Err("side_margin_m must be wider than the slope of the guards".to_owned());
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

    /// Computes closed-form textbook reference analytics when applicable (no coplanar guards,
    /// broadside traces or top coverlay).
    pub fn analytics(&self) -> Option<Result<LineAnalytics, String>> {
        if self.coplanar_guard.is_some() || self.broadside.is_some() {
            return None;
        }
        let levels = match self.stack_y_levels() {
            Ok(l) => l,
            Err(e) => return Some(Err(e)),
        };

        let sig_idx = self.signal_layer_index;
        let d_below = self.stackup.dielectric_between(sig_idx, levels.plane_below_idx?)?;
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
                    .map(LineAnalytics::Stripline),
                ),
                SignalTopology2d::DifferentialPair { width_m, gap_m }
                    if (d_below.total_thickness_m - d_above.total_thickness_m).abs() < 1e-9
                        && (d_below.effective_er - d_above.effective_er).abs() < 1e-5 =>
                {
                    let b = d_below.total_thickness_m + d_above.total_thickness_m + t;
                    Some(
                        coupled_stripline_cohn(width_m, gap_m, b, d_below.effective_er, t)
                            .map(LineAnalytics::CoupledStripline),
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
                .map(LineAnalytics::Microstrip),
            ),
            SignalTopology2d::DifferentialPair { width_m, gap_m } => Some(
                coupled_microstrip_kirschning_jensen(
                    width_m,
                    gap_m,
                    d_below.total_thickness_m,
                    d_below.effective_er,
                    t,
                )
                .map(LineAnalytics::CoupledMicrostrip),
            ),
        }
    }

    /// The signal layers that carry copper, from the top.
    fn signal_rows(&self, levels: &StackYLevels) -> Result<Vec<SignalRow>, String> {
        let rows = self.signal_layers()?.into_iter().enumerate().map(|(i, layer)| {
            let (y_lo, y_hi) = levels.layer_spans[layer];
            if i == 0 {
                SignalRow { layer, y_base: y_lo, y_top: y_hi, cover: layer.checked_sub(1) }
            } else {
                // Plated onto the other side of the core
                let cover = Some(layer + 1).filter(|&idx| idx < self.stackup.layers.len());
                SignalRow { layer, y_base: y_hi, y_top: y_lo, cover }
            }
        });
        Ok(rows.collect())
    }

    /// The traces and guards on `rows`, in a model that reaches to `±board_half_x`.
    fn layer_copper(&self, rows: &[SignalRow], board_half_x: f64) -> Vec<LayerCopper> {
        let offset = self.broadside.map_or(0.0, |b| b.offset_m);
        let mut copper = Vec::new();
        for (row, signal_row) in rows.iter().enumerate() {
            let lean = self.side_lean_at_m(signal_row.thickness_m());
            let is_lower = row > 0;
            let shift = match (self.broadside, is_lower) {
                (None, _) => 0.0,
                (Some(_), false) => -0.5 * offset,
                (Some(_), true) => 0.5 * offset,
            };
            let name = |name: &str| format!("{name}{}", if is_lower { "_lower" } else { "" });
            let mut trace = |signal: usize, x_center: f64, width_m: f64| {
                let x_center = x_center + shift;
                copper.push(LayerCopper {
                    name: name(match signal {
                        _ if !self.is_coupled() => "trace",
                        0 => "trace_p",
                        _ => "trace_n",
                    }),
                    row,
                    signal: Some(signal),
                    x: [x_center - 0.5 * width_m, x_center + 0.5 * width_m],
                    lean: [lean; 2],
                });
            };
            let signal_half = match self.topology {
                SignalTopology2d::SingleEnded { width_m } => {
                    trace(row, 0.0, width_m);
                    0.5 * width_m
                }
                SignalTopology2d::DifferentialPair { width_m, gap_m } => {
                    let xc = 0.5 * (gap_m + width_m);
                    trace(row, -xc, width_m);
                    trace(1 - row, xc, width_m);
                    0.5 * gap_m + width_m
                }
            };
            let Some(guard) = self.coplanar_guard else { continue };
            for (side, side_name) in [(-1.0, "guard_left"), (1.0, "guard_right")] {
                let inner = shift + side * (signal_half + guard.gap_m);
                // A flood goes on past the model, so it has no outer side that could lean
                let (outer, outer_lean) = match guard.guard_width_m {
                    Some(w) => (inner + side * w, lean),
                    None => (side * board_half_x, 0.0),
                };
                if side * (outer - inner) <= 0.0 {
                    continue;
                }
                let (x, lean) = if side < 0.0 {
                    ([outer, inner], [outer_lean, lean])
                } else {
                    ([inner, outer], [lean, outer_lean])
                };
                copper.push(LayerCopper { name: name(side_name), row, signal: None, x, lean });
            }
        }
        copper
    }

    /// Half-width of the active conductor ensemble (signal traces + optional guards).
    fn conductor_half_width(&self) -> f64 {
        let shift = self.broadside.map_or(0.0, |b| 0.5 * b.offset_m.abs());
        let sig_half = shift + match self.topology {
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
        let rows = self.signal_rows(&levels)?;
        let copper = self.layer_copper(&rows, board_half_x);
        let mut scene = ContinuousScene2d::cartesian();

        let gnd = scene.add_net("gnd");
        let sig_nets = if self.is_coupled() {
            vec![scene.add_net("sig_p"), scene.add_net("sig_n")]
        } else {
            vec![scene.add_net("sig")]
        };

        // 1. Dielectric layers across the board width (including prepreg/resin filling buried
        //    copper signal layers when a dielectric layer lies directly on the copper,
        //    and conformal soldermask draping over surface signal traces and guards).
        let mut diel_stripe = 0usize;
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Dielectric { kind, .. } = layer.kind {
                let (mut y0, mut y1) = levels.layer_spans[idx];
                let covered = rows
                    .iter()
                    .position(|row| row.cover == Some(idx) && row.thickness_m() > 1e-12);
                let stripe = diel_stripe;
                if kind == DielectricKind::Dielectric {
                    diel_stripe += 1;
                }
                if let Some(row_idx) = covered
                    && kind == DielectricKind::SolderMask
                {
                    let row = &rows[row_idx];
                    let h_mask = (y1 - y0).max(0.0);
                    let mat = dielectric_material(layer, kind, stripe);
                    // Base coat on bare substrate outside/between traces
                    if h_mask > 0.0 {
                        let y_coat = row.y_at(h_mask);
                        let shape = Shape2d::rect(
                            [-board_half_x, row.y_base.min(y_coat)],
                            [board_half_x, row.y_base.max(y_coat)],
                        );
                        let id = scene.add_dielectric(mat.clone(), shape);
                        scene.label(id, layer.name.clone());
                    }
                    // The coat over each trace and guard
                    for piece in copper.iter().filter(|piece| piece.row == row_idx) {
                        let shape = piece.mask_shape(row, h_mask, board_half_x);
                        let id = scene.add_dielectric(mat.clone(), shape);
                        let part = if piece.signal.is_none() { "guard_hood" } else { "hood" };
                        scene.label(id, format!("{}_{part}", layer.name));
                    }
                    continue;
                }

                if let Some(row_idx) = covered {
                    // Fills the space around the copper
                    y0 = y0.min(rows[row_idx].y_base);
                    y1 = y1.max(rows[row_idx].y_base);
                }
                if y1 > y0 {
                    let mat = dielectric_material(layer, kind, stripe);
                    let id = scene.add_dielectric(
                        mat,
                        Shape2d::rect([-board_half_x, y0], [board_half_x, y1]),
                    );
                    scene.label(id, layer.name.clone());
                }
            }
        }

        // 2. Reference ground planes (bottom and optional top)
        for &plane_idx in &[levels.plane_below_idx, levels.plane_above_idx] {
            if let Some(idx) = plane_idx {
                let (y0, y1) = levels.layer_spans[idx];
                let shape = if (y1 - y0).abs() <= 1e-12 {
                    Shape2d::segment([-board_half_x, y0], [board_half_x, y0])
                } else {
                    Shape2d::rect([-board_half_x, y0], [board_half_x, y1])
                };
                let id = scene.add_conductor(gnd, shape);
                scene.label(id, format!("L{idx} {}", self.stackup.layers[idx].name));
            }
        }

        // 3. Signal trace(s) and coplanar guards on their signal layers
        for piece in &copper {
            let net = piece.signal.map_or(gnd, |signal| sig_nets[signal]);
            let id = scene.add_conductor(net, piece.shape(&rows[piece.row]));
            scene.label(id, piece.name.clone());
        }

        Ok(scene)
    }

    /// The graded [`Mesher2d`] for [`Self::build`]'s scene.
    pub fn mesher(&self) -> Result<Mesher2d, String> {
        self.validate()?;
        let levels = self.stack_y_levels()?;
        let fine_half_x = self.conductor_half_width()
            + match self.coplanar_guard {
                Some(g) => g.gap_m,
                None => 0.5 * self.conductor_half_width().max(self.resolution_m * 4.0),
            };
        let rows = self.signal_rows(&levels)?;
        let lowest = &rows[rows.len() - 1];
        // The field reaches about as far into open air as it does to the other conductor
        let reach = (levels.y_sig_lo - levels.y_gnd_bot_hi.unwrap_or(lowest.y_base))
            .max(4.0 * self.resolution_m);
        let fine_y_lo = levels.y_gnd_bot_hi.unwrap_or(lowest.y_top - reach);
        let fine_y_hi = levels.y_gnd_top_lo.unwrap_or(levels.y_sig_hi + reach);

        let fine_box = electrostatic_2d::Aabb2d::new(
            [-fine_half_x, fine_y_lo],
            [fine_half_x, fine_y_hi],
        );

        let mut mesher = Mesher2d::new()
            .max_cell(self.max_cell_m)
            .max_ratio(self.max_ratio)
            .padding_axis(Axis2d::X, 0.0, 0.0)
            .padding_axis(Axis2d::Y, self.air_below_m, self.air_above_m)
            .refine(fine_box, self.resolution_m)
            .corner_cell(self.resolution_m / 8.0);

        // At least two cells across thin copper
        for row in rows.iter().filter(|row| row.thickness_m() > 1e-12) {
            let (y_lo, y_hi) = levels.layer_spans[row.layer];
            let cu_box =
                electrostatic_2d::Aabb2d::new([-fine_half_x, y_lo], [fine_half_x, y_hi]);
            mesher = mesher.min_cells(cu_box, Axis2d::Y, 2);
        }

        Ok(mesher)
    }

    /// Convenience: builds `ContinuousScene2d` and meshes it into `(ContinuousScene2d, DiscreteScene2d, MeshReport2d)`.
    pub fn mesh(&self) -> Result<(ContinuousScene2d, DiscreteScene2d, MeshReport2d), String> {
        let scene = self.build()?;
        let mesher = self.mesher()?;
        let (discrete, report) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
        Ok((scene, discrete, report))
    }
}
