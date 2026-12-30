//! [`PlaneHatch`]: a ground plane that is a grid of bars instead of solid copper, as on flexible boards.

use std::f64::consts::SQRT_2;

use crate::{LineConfig, LineTopology};

/// How the bars of a hatch lie to the line. There are always two sets of them, at a right angle to each other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HatchAngle {
    /// Along the line and across it.
    Straight,
    /// At 45° to the line on either side, so that it never runs along a gap.
    #[default]
    Diagonal,
}

impl HatchAngle {
    pub const ALL: [Self; 2] = [Self::Straight, Self::Diagonal];

    pub fn degrees(self) -> f64 {
        match self {
            Self::Straight => 0.0,
            Self::Diagonal => 45.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Straight => "0° / 90°",
            Self::Diagonal => "45°",
        }
    }
}

/// The pattern of a hatched plane: bars with square openings between them.
///
/// The return current has to go around the openings, and less of the plane faces the trace. So the impedance is higher
/// than over solid copper. A cut through the line can't show that, so 2D adds what `planar_mom` gives for the openings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneHatch {
    /// Width of each bar (metres).
    pub bar_m: f64,
    /// Between the edges of two bars: the side of each opening (metres).
    pub gap_m: f64,
    pub angle: HatchAngle,
    /// How far the middle of the trace or pair is moved sideways from where bars cross (metres).
    pub shift_m: f64,
}

impl Default for PlaneHatch {
    fn default() -> Self {
        Self { bar_m: 0.2e-3, gap_m: 0.3e-3, angle: HatchAngle::default(), shift_m: 0.0 }
    }
}

impl PlaneHatch {
    /// From the middle of one bar to that of the next (metres).
    pub fn pitch_m(&self) -> f64 {
        self.bar_m + self.gap_m
    }

    /// The part of the plane that is copper. It doesn't set the impedance: a finer hatch with the same share is closer
    /// to solid copper.
    pub fn copper_share(&self) -> f64 {
        1.0 - (self.gap_m / self.pitch_m()).powi(2)
    }

    /// The distance along the line after which the hatch repeats (metres).
    pub fn period_m(&self) -> f64 {
        match self.angle {
            HatchAngle::Straight => self.pitch_m(),
            HatchAngle::Diagonal => self.pitch_m() * SQRT_2,
        }
    }

    /// The hatch looks the same from both sides of the line when it is shifted by a multiple of this (metres).
    pub fn symmetric_shift_m(&self) -> f64 {
        0.5 * self.period_m()
    }

    fn is_symmetric(&self) -> bool {
        let steps = self.shift_m / self.symmetric_shift_m();
        (steps - steps.round()).abs() < 1e-3
    }

    fn validate(&self) -> Result<(), String> {
        for (name, value) in [("bars", self.bar_m), ("gaps", self.gap_m)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("the {name} of a hatched plane must be wider than 0 (got {value})"));
            }
        }
        if !self.shift_m.is_finite() {
            return Err(format!("the shift of a hatched plane must be finite (got {})", self.shift_m));
        }
        Ok(())
    }
}

impl LineConfig {
    /// The hatch of `layer`, if that is a plane beside the traces and it is hatched.
    pub fn hatch_of(&self, layer: usize) -> Option<PlaneHatch> {
        let is = |plane: Option<usize>| plane == Some(layer);
        self.hatch_below
            .filter(|_| is(self.plane_below_index()))
            .or_else(|| self.hatch_above.filter(|_| is(self.plane_above_index())))
    }

    /// Where the hatch of `layer` is kept. `None` for a layer that can't be hatched: only the planes right below and
    /// above the traces can.
    pub fn hatch_mut(&mut self, layer: usize) -> Option<&mut Option<PlaneHatch>> {
        if self.broadside.is_some() {
            None
        } else if self.plane_below_index() == Some(layer) {
            Some(&mut self.hatch_below)
        } else if self.plane_above_index() == Some(layer) {
            Some(&mut self.hatch_above)
        } else {
            None
        }
    }

    /// Whether a plane is hatched.
    pub fn is_hatched(&self) -> bool {
        self.hatch_below.is_some() || self.hatch_above.is_some()
    }

    /// The hatch of the plane below the traces, or else of the one above. A second one has the same pattern.
    pub fn hatch(&self) -> Option<PlaneHatch> {
        self.hatch_below.or(self.hatch_above)
    }

    /// Gives every hatched plane the bars, the gaps and the angle of `like`, as two of them have to fit each other. Each
    /// keeps its shift, except that a pair stays centred on what it was centred on: the bars or the openings.
    pub fn set_hatch_pattern(&mut self, like: PlaneHatch) {
        let is_pair = self.has_pair_per_layer();
        for own in [&mut self.hatch_below, &mut self.hatch_above].into_iter().flatten() {
            let shift_m = if is_pair && own.is_symmetric() {
                (own.shift_m / own.symmetric_shift_m()).round() * like.symmetric_shift_m()
            } else {
                own.shift_m
            };
            *own = PlaneHatch { shift_m, ..like };
        }
    }

    /// Straight ground on the hatched planes, below or above each row of vias: from where to where across the line, with
    /// the middle of the trace or pair at 0 (metres). It ties the vias to the hatch and leaves the openings below the
    /// traces. `None` for solid planes and guards without vias.
    pub fn plane_strips_m(&self) -> Option<[[f64; 2]; 2]> {
        let guard = self.coplanar_guard.filter(|_| self.is_hatched())?;
        let copper_m = match self.topology {
            LineTopology::SingleEnded { width_m } => width_m,
            LineTopology::DifferentialPair { width_m, gap_m } => 2.0 * width_m + gap_m,
        };
        let inner = 0.5 * copper_m + guard.gap_m;
        let outer = inner + guard.plane_strip_width_m()?;
        Some([[-outer, -inner], [inner, outer]])
    }

    /// Changes the hatches as little as needed after an edit of the board or the traces: drops those of planes that are
    /// gone, and centres a pair.
    pub fn fit_hatches(&mut self) {
        if self.broadside.is_some() {
            (self.hatch_below, self.hatch_above) = (None, None);
        }
        self.hatch_below = self.hatch_below.filter(|_| self.plane_below_index().is_some());
        self.hatch_above = self.hatch_above.filter(|_| self.plane_above_index().is_some());
        if self.has_pair_per_layer() {
            for hatch in [&mut self.hatch_below, &mut self.hatch_above].into_iter().flatten() {
                if !hatch.is_symmetric() {
                    hatch.shift_m = 0.0;
                }
            }
        }
    }

    pub(crate) fn validate_hatches(&self) -> Result<(), String> {
        if !self.is_hatched() {
            return Ok(());
        }
        if self.broadside.is_some() {
            return Err("the planes of broadside traces can't be hatched".to_owned());
        }
        for (hatch, plane, side) in
            [(self.hatch_below, self.plane_below_index(), "below"), (self.hatch_above, self.plane_above_index(), "above")]
        {
            let Some(hatch) = hatch else { continue };
            if plane.is_none() {
                return Err(format!("there is no plane {side} the traces to hatch"));
            }
            hatch.validate()?;
            if self.has_pair_per_layer() && !hatch.is_symmetric() {
                return Err("a pair has to be centred on the hatch, as its two traces would differ: use a shift of 0"
                    .to_owned());
            }
        }
        if let (Some(below), Some(above)) = (self.hatch_below, self.hatch_above)
            && (below.angle != above.angle || (below.pitch_m() - above.pitch_m()).abs() > 1e-9)
        {
            return Err("two hatched planes need the same angle, and the same sum of bar and gap".to_owned());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rf_math::LineParam;

    use super::*;
    use crate::{CoplanarGuard, GuardStitchingVias, LinePreset};

    fn hatched(preset: LinePreset, hatch: PlaneHatch) -> LineConfig {
        LineConfig { hatch_below: Some(hatch), ..LineConfig::from_preset(preset) }
    }

    #[test]
    fn vias_of_guards_are_linked_on_hatched_planes() {
        let mut line = hatched(LinePreset::MicrostripSingle, PlaneHatch::default());
        line.topology = LineTopology::DifferentialPair { width_m: 0.2e-3, gap_m: 0.1e-3 };
        assert_eq!(line.plane_strips_m(), None);
        let vias = GuardStitchingVias { pitch_m: 0.5e-3, via_radius_m: 0.1e-3, inset_from_edge_m: 0.2e-3 };
        for (guard_width_m, width_m) in [(None, 0.4e-3), (Some(1.0e-3), 0.4e-3), (Some(0.35e-3), 0.35e-3)] {
            line.coplanar_guard = Some(CoplanarGuard { gap_m: 0.15e-3, guard_width_m, stitching: Some(vias) });
            let [left, right] = line.plane_strips_m().unwrap();
            assert_eq!(left, [-right[1], -right[0]]);
            assert!((right[0] - 0.4e-3).abs() < 1e-12 && (right[1] - right[0] - width_m).abs() < 1e-12, "{right:?}");
        }
        line.hatch_below = None;
        assert_eq!(line.plane_strips_m(), None, "a solid plane has copper everywhere");
        line.coplanar_guard.as_mut().unwrap().stitching = None;
        line.hatch_below = Some(PlaneHatch::default());
        assert_eq!(line.plane_strips_m(), None);
    }

    #[test]
    fn a_hatch_has_the_sizes_that_its_bars_and_gaps_give() {
        let hatch = PlaneHatch { bar_m: 0.05e-3, gap_m: 0.05e-3, ..PlaneHatch::default() };
        assert!((hatch.copper_share() - 0.75).abs() < 1e-12);
        assert!((hatch.period_m() - 0.1e-3 * SQRT_2).abs() < 1e-12);
        assert_eq!(PlaneHatch { angle: HatchAngle::Straight, ..hatch }.period_m(), 0.1e-3);
    }

    #[test]
    fn only_planes_beside_single_layers_of_traces_can_be_hatched() {
        let mut line = LineConfig::from_preset(LinePreset::StriplineSingle);
        let [above, signal, below] = line.stackup.copper_indices()[..] else { panic!("three layers of copper") };
        assert!(line.hatch_mut(signal).is_none());
        *line.hatch_mut(above).unwrap() = Some(PlaneHatch::default());
        assert!(line.hatch_of(above).is_some() && line.hatch_of(below).is_none() && line.is_hatched());
        line.validate().unwrap();
        assert!(line.analytics().is_none(), "no formula has a hatch");

        *line.hatch_mut(below).unwrap() = Some(PlaneHatch { gap_m: 0.5e-3, ..PlaneHatch::default() });
        assert!(line.validate().unwrap_err().contains("same angle"));

        // A microstrip has nothing above it
        line.stackup = LineConfig::from_preset(LinePreset::MicrostripSingle).stackup;
        line.signal_layer_index = 1;
        assert!(line.validate().unwrap_err().contains("no plane above"));
        line.fit_hatches();
        line.validate().unwrap();
        assert!(line.hatch_above.is_none() && line.hatch_below.is_some());

        line.enable_broadside().unwrap();
        assert!(line.validate().unwrap_err().contains("broadside"));
        line.fit_hatches();
        line.validate().unwrap();
        assert!(!line.is_hatched());
    }

    #[test]
    fn sizes_of_a_hatch_have_to_be_possible() {
        let good = PlaneHatch::default();
        for bad in [
            PlaneHatch { bar_m: 0.0, ..good },
            PlaneHatch { gap_m: -0.1e-3, ..good },
            PlaneHatch { gap_m: f64::NAN, ..good },
            PlaneHatch { shift_m: f64::INFINITY, ..good },
        ] {
            assert!(hatched(LinePreset::MicrostripSingle, bad).validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn two_hatched_planes_change_together() {
        let mut line = hatched(LinePreset::StriplineSingle, PlaneHatch { shift_m: 0.1e-3, ..PlaneHatch::default() });
        line.hatch_above = Some(PlaneHatch::default());
        line.set_param(LineParam::HatchGap, 0.6e-3);
        line.set_param(LineParam::HatchBar, 0.1e-3);
        line.validate().unwrap();
        let own = |shift_m| Some(PlaneHatch { bar_m: 0.1e-3, gap_m: 0.6e-3, angle: HatchAngle::Diagonal, shift_m });
        assert_eq!([line.hatch_below, line.hatch_above], [own(0.1e-3), own(0.0)]);
        assert_eq!(line.param_value(LineParam::HatchGap), Some(0.6e-3));

        // Only the plane above is hatched
        line.hatch_below = None;
        line.set_param(LineParam::HatchBar, 0.3e-3);
        assert_eq!((line.param_value(LineParam::HatchBar), line.hatch_below), (Some(0.3e-3), None));
    }

    #[test]
    fn pairs_stay_centred() {
        let shifted = PlaneHatch { shift_m: 0.1e-3, ..PlaneHatch::default() };
        let mut line = hatched(LinePreset::MicrostripSingle, shifted);
        line.validate().unwrap();
        line.topology = LineTopology::DifferentialPair { width_m: 0.2e-3, gap_m: 0.2e-3 };
        assert!(line.validate().unwrap_err().contains("centred"));
        line.fit_hatches();
        line.validate().unwrap();
        assert_eq!(line.hatch_below.unwrap().shift_m, 0.0);
        // Over the middle of the openings is as symmetric as over a bar
        let straight = PlaneHatch { angle: HatchAngle::Straight, shift_m: 0.25e-3, ..PlaneHatch::default() };
        line.hatch_below = Some(straight);
        line.fit_hatches();
        line.validate().unwrap();
        assert_eq!(line.hatch_below, Some(straight));
        // And they stay there when the openings get larger, or the bars turn
        line.set_param(LineParam::HatchGap, 0.6e-3);
        line.validate().unwrap();
        assert!((line.hatch_below.unwrap().shift_m - 0.4e-3).abs() < 1e-12);
        line.set_hatch_pattern(PlaneHatch::default());
        line.validate().unwrap();
        assert!((line.hatch_below.unwrap().shift_m - 0.25e-3 * SQRT_2).abs() < 1e-12);
    }
}
