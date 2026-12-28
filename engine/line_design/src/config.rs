//! [`LineConfig`] and what it is made of.

use pcb_stackup::{CopperContent, PcbStackup, StackupLayer};
use rf_math::{
    LineAnalytics, coupled_microstrip_kirschning_jensen, coupled_stripline_cohn, microstrip_hammerstad_jensen,
    stripline_cohn,
};

use crate::{FR4_EPSILON_R, PlaneHatch, Settings2d, Settings3d, TraceEtch, validate_losses};

/// The traces on a signal layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineTopology {
    /// One trace, `width_m` wide at its bottom.
    SingleEnded { width_m: f64 },
    /// Two equal traces beside each other, `width_m` wide and `gap_m` apart at their bottom.
    DifferentialPair { width_m: f64, gap_m: f64 },
}

/// Ground vias at regular distances along the guards. Only 3D has them: in 2D, guards are at ground all along the
/// line. Without vias, guards float in 3D, and the impedance is some percent higher.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuardStitchingVias {
    /// From the centre of one via to that of the next, along the line (metres).
    pub pitch_m: f64,
    pub via_radius_m: f64,
    /// From the edge of the guard that faces the trace to the centre of the via (metres).
    pub inset_from_edge_m: f64,
}

/// Ground copper on the signal layer, on both sides of the trace or pair. Its sides have the slope of the trace's
/// ([`LineConfig::trace_etch`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoplanarGuard {
    /// Clearance between the outermost trace and each guard, at the bottom of the copper (metres).
    pub gap_m: f64,
    /// Width of each guard at its bottom. `None` is a flood to the edges of the board.
    pub guard_width_m: Option<f64>,
    pub stitching: Option<GuardStitchingVias>,
}

impl CoplanarGuard {
    /// How wide the ground is that links the vias of a guard on a hatched plane (metres). They are in its middle, and it
    /// starts below the edge that faces the trace. `None` without vias.
    pub fn plane_strip_width_m(&self) -> Option<f64> {
        let width_m = 2.0 * self.stitching?.inset_from_edge_m;
        Some(width_m.min(self.guard_width_m.unwrap_or(f64::INFINITY)))
    }
}

/// Traces on two signal layers that face each other, with the same copper on both. Their wide sides
/// face each other too.
///
/// With [`LineTopology::SingleEnded`] there is one trace per layer, `+` above `-`. With
/// [`LineTopology::DifferentialPair`] each layer has a pair, and the lower one is mirrored, so
/// that every trace faces one of the other polarity. Either way there are two nets, and the line is
/// differential.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Broadside {
    /// How far the copper of the lower layer is moved sideways from below that of the upper layer,
    /// centre to centre (metres).
    pub offset_m: f64,
}

/// The bottom and top of the layers. The top of the plane below the traces is at 0, or that of the lower signal layer
/// of broadside traces without a plane below.
#[derive(Clone, Debug, PartialEq)]
pub struct LineLevels {
    /// Of every layer of the stackup.
    pub layer_spans: Vec<(f64, f64)>,
    /// Only `None` for broadside traces.
    pub plane_below_idx: Option<usize>,
    pub plane_above_idx: Option<usize>,
    pub board: (f64, f64),
    /// The signal layer, or the upper one of two.
    pub signal: (f64, f64),
    pub plane_below: Option<(f64, f64)>,
    pub plane_above: Option<(f64, f64)>,
}

/// A straight trace or pair on a [`PcbStackup`], and how each solver is to solve it.
#[derive(Clone, Debug, PartialEq)]
pub struct LineConfig {
    pub label: String,
    /// Ordered top-to-bottom PCB stackup.
    pub stackup: PcbStackup,
    /// Index in `stackup.layers` of the copper layer carrying the signal trace(s). Not used by
    /// broadside traces, which are on the stackup's only two signal layers.
    pub signal_layer_index: usize,
    pub topology: LineTopology,
    /// The slope of the sides of the copper (default: none).
    pub trace_etch: TraceEtch,
    pub coplanar_guard: Option<CoplanarGuard>,
    /// Puts copper on two signal layers (`None` = only on `signal_layer_index`).
    pub broadside: Option<Broadside>,
    /// The pattern of the plane below the traces (`None` = solid copper).
    pub hatch_below: Option<PlaneHatch>,
    /// The pattern of the plane above the traces (`None` = solid copper).
    pub hatch_above: Option<PlaneHatch>,
    /// Roughness of the copper of the traces and the ground (metres): Rz, as in data sheets of foils. 0 is smooth
    /// copper, which still has a loss from its skin effect. `None` is copper without any loss.
    pub copper_roughness_m: Option<f64>,
    pub settings_2d: Settings2d,
    pub settings_3d: Settings3d,
}

impl Default for LineConfig {
    /// A bare ~50 Ω microstrip: a 1.48 mm trace of 35 µm copper, on 0.8 mm of FR-4 over ground.
    fn default() -> Self {
        Self {
            label: "Transmission line".to_owned(),
            stackup: PcbStackup::microstrip_2layer(0.8e-3, FR4_EPSILON_R, 0.035e-3, None),
            signal_layer_index: 0,
            topology: LineTopology::SingleEnded { width_m: 1.48e-3 },
            trace_etch: TraceEtch::default(),
            coplanar_guard: None,
            broadside: None,
            hatch_below: None,
            hatch_above: None,
            copper_roughness_m: None,
            settings_2d: Settings2d::default(),
            settings_3d: Settings3d::default(),
        }
    }
}

impl GuardStitchingVias {
    /// Vias of 0.3 mm, or thinner ones where the guards have no room for them. `None` is a flood.
    pub fn fitting(guard_width_m: Option<f64>) -> Self {
        let width_m = guard_width_m.unwrap_or(f64::INFINITY);
        Self {
            pitch_m: 1.5e-3,
            via_radius_m: (0.25 * width_m).min(0.15e-3),
            inset_from_edge_m: (0.5 * width_m).min(0.45e-3),
        }
    }

    fn validate(self, guard_width_m: Option<f64>) -> Result<(), String> {
        let Self { pitch_m, via_radius_m, inset_from_edge_m } = self;
        let is_positive = |value: f64| value.is_finite() && value > 0.0;
        if !is_positive(pitch_m) || !is_positive(via_radius_m) || !is_positive(inset_from_edge_m - via_radius_m) {
            return Err(
                "stitching vias need a positive pitch_m and via_radius_m, and inset_from_edge_m > via_radius_m".into(),
            );
        }
        if pitch_m <= 2.0 * via_radius_m {
            return Err("pitch_m of stitching vias must be more than 2 * via_radius_m".to_owned());
        }
        if guard_width_m.is_some_and(|width_m| inset_from_edge_m + via_radius_m > width_m) {
            return Err("stitching vias extend outside guard_width_m".to_owned());
        }
        Ok(())
    }
}

impl LineConfig {
    /// Whether the line has two signal nets: a pair, or broadside traces.
    #[inline]
    pub fn is_coupled(&self) -> bool {
        self.has_pair_per_layer() || self.broadside.is_some()
    }

    /// Whether there are two traces beside each other on a layer.
    #[inline]
    pub fn has_pair_per_layer(&self) -> bool {
        matches!(self.topology, LineTopology::DifferentialPair { .. })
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
        self.broadside = Some(Broadside::default());
        self.open_broadside_air();
        Ok(())
    }

    /// Gives broadside traces at least as much air on a side without a plane as beside them.
    pub fn open_broadside_air(&mut self) {
        if self.broadside.is_none() {
            return;
        }
        let has_plane = [self.plane_below_index(), self.plane_above_index()].map(|plane| plane.is_some());
        let air = &mut self.settings_2d;
        if !has_plane[0] {
            air.air_below_m = air.air_below_m.max(air.side_margin_m);
        }
        if !has_plane[1] {
            air.air_above_m = air.air_above_m.max(air.side_margin_m);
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
    pub fn active_signal_layer(&self) -> Option<&StackupLayer> {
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

    /// Whether the traces have a plane on both sides.
    pub fn is_stripline(&self) -> bool {
        self.plane_below_index().is_some() && self.plane_above_index().is_some()
    }

    /// From the traces of a stripline to the plane below and to the one above (metres).
    pub fn stripline_heights_m(&self) -> Option<(f64, f64)> {
        let to_plane = |upper, lower| Some(self.stackup.dielectric_between(upper, lower)?.total_thickness_m);
        let (below, above) = (self.plane_below_index()?, self.plane_above_index()?);
        Some((to_plane(self.signal_layer_index, below)?, to_plane(above, self.signal_layer_index)?))
    }

    /// The heights of the layers (see [`LineLevels`]).
    pub fn levels(&self) -> Result<LineLevels, String> {
        let spans = self.stackup.z_spans_from_bottom();
        let signal_layers = self.signal_layers()?;
        let (upper, lower) = (signal_layers[0], signal_layers[signal_layers.len() - 1]);
        let plane_below_idx = self.stackup.nearest_plane_below(lower);
        let plane_above_idx = self.stackup.nearest_plane_above(upper);
        if plane_below_idx.is_none() && self.broadside.is_none() {
            return Err("stackup needs a reference Plane layer below the signal layer".to_owned());
        }

        let zero = spans[plane_below_idx.unwrap_or(lower)].1;
        let layer_spans: Vec<(f64, f64)> = spans.into_iter().map(|(lo, hi)| (lo - zero, hi - zero)).collect();
        Ok(LineLevels {
            board: (layer_spans[layer_spans.len() - 1].0, layer_spans[0].1),
            signal: layer_spans[upper],
            plane_below: plane_below_idx.map(|idx| layer_spans[idx]),
            plane_above: plane_above_idx.map(|idx| layer_spans[idx]),
            layer_spans,
            plane_below_idx,
            plane_above_idx,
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
            LineTopology::SingleEnded { width_m }
            | LineTopology::DifferentialPair { width_m, .. } => width_m,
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
    pub fn side_lean_at_m(&self, t: f64) -> f64 {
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

    /// Whether the line can be built. Each solver also checks its own settings, and has things that it can't do.
    pub fn validate(&self) -> Result<(), String> {
        self.stackup.validate()?;
        validate_losses(&self.stackup, self.copper_roughness_m)?;
        self.levels()?;

        match self.topology {
            LineTopology::SingleEnded { width_m } => {
                if !width_m.is_finite() || width_m <= 0.0 {
                    return Err(format!("trace width must be > 0 (got {width_m})"));
                }
            }
            LineTopology::DifferentialPair { width_m, gap_m } => {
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
            if let Some(vias) = guard.stitching {
                vias.validate(guard.guard_width_m)?;
            }
        }
        self.validate_hatches()
    }

    /// Computes closed-form textbook reference analytics when applicable (no coplanar guards,
    /// broadside traces, hatched planes or top coverlay).
    pub fn analytics(&self) -> Option<Result<LineAnalytics, String>> {
        if self.coplanar_guard.is_some() || self.broadside.is_some() || self.is_hatched() {
            return None;
        }
        let levels = match self.levels() {
            Ok(l) => l,
            Err(e) => return Some(Err(e)),
        };

        let sig_idx = self.signal_layer_index;
        let d_below = self.stackup.dielectric_between(sig_idx, levels.plane_below_idx?)?;
        let t = (levels.signal.1 - levels.signal.0).max(0.0);

        if let Some(plane_above) = levels.plane_above_idx {
            let d_above = self.stackup.dielectric_between(plane_above, sig_idx)?;
            return match self.topology {
                LineTopology::SingleEnded { width_m } => Some(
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
                LineTopology::DifferentialPair { width_m, gap_m }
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
            LineTopology::SingleEnded { width_m } => Some(
                microstrip_hammerstad_jensen(
                    width_m,
                    d_below.total_thickness_m,
                    d_below.effective_er,
                    t,
                )
                .map(LineAnalytics::Microstrip),
            ),
            LineTopology::DifferentialPair { width_m, gap_m } => Some(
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
}
