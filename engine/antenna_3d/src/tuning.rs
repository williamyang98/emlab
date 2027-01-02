//! Finds the length at which an antenna resonates at its target.
//!
//! The resonance follows the length closely, so a few runs do. [`tune_antenna`] does them all. To run them in another way,
//! such as in a window that draws in between, drive [`AntennaConfig::tuning`] as [`ParamSearch`] says.

use gpu_common::GpuContext;
use rf_math::{Monotonicity, ParamSearch, SearchDesign, SearchSpec};

use crate::{AntennaConfig, AntennaResults, InvertedFConfig, InvertedFShape, simulate_antenna};

/// How far the resonance may end up from the target, as a part of it.
const TOLERANCE: f64 = 0.004;
/// Boards aren't made more exactly, so the lengths are whole steps.
const LENGTH_STEP_M: f64 = 0.01e-3;
/// About how the resonance falls with the length: as its power of this. It would be 1 for an antenna that is all length,
/// but the field also reaches past the ends, and an inverted-F has its height too.
const FALLS_AS_POWER: f64 = 0.75;

/// What is changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntennaParam {
    /// Of the patch, the arm or the slot. An arm with folds gets longer by deeper ones.
    Length,
}

/// What is to reach the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntennaTarget {
    Resonance,
}

pub type AntennaTuning = ParamSearch<AntennaConfig>;

impl AntennaConfig {
    /// The length that sets the resonance. `None` if it can't be changed, as for a published antenna.
    pub fn length_m(&self) -> Option<f64> {
        self.clone().length_mut().copied()
    }

    fn length_mut(&mut self) -> Option<&mut f64> {
        match self {
            Self::Patch(config) => Some(&mut config.patch_length_m),
            Self::InvertedF(config) => match &mut config.shape {
                InvertedFShape::Straight(arm) => Some(&mut arm.arm_length_m),
                InvertedFShape::Meandered(arm) => Some(&mut arm.fold_depth_m),
                InvertedFShape::TiSwru120 => None,
            },
            Self::Slot(config) => Some(&mut config.slot_length_m),
        }
    }

    /// A search for the length at which the antenna resonates at [`Self::target_hz`]. All other sizes stay. Its first run is
    /// of the antenna as it is, except that the highest frequency of a patch is raised if the target needs it.
    pub fn tuning(&self) -> Result<AntennaTuning, String> {
        self.validate()?;
        let mut base = self.clone();
        if let Self::Patch(patch) = &mut base {
            patch.make_room_for_target();
        }
        let length_m = self.length_m().ok_or("The sizes of this antenna are given, so there is none to change")?;
        let target_hz = self.target_hz();
        let spec =
            SearchSpec::new(&base, AntennaParam::Length, AntennaTarget::Resonance, target_hz, TOLERANCE * target_hz);
        // A fold that is deeper is longer on the way down and on the way up
        let grows_by = match &self {
            Self::InvertedF(InvertedFConfig { shape: shape @ InvertedFShape::Meandered(arm), .. }) => {
                2.0 * arm.folds as f64 / shape.arm_length_m()
            }
            _ => 1.0 / length_m,
        };
        ParamSearch::from_base(&base, spec, -FALLS_AS_POWER * target_hz * grows_by)
    }

    fn with_length(&self, length_m: f64) -> Self {
        let mut config = self.clone();
        config.set_param(AntennaParam::Length, length_m);
        config
    }

    /// The last length on the way from `from_m` to `to_m` with which the antenna can be made, if it can with the first.
    fn last_possible_length_m(&self, from_m: f64, to_m: f64) -> f64 {
        let is_possible = |length_m| self.with_length(length_m).validate().is_ok();
        if is_possible(to_m) {
            return to_m;
        }
        let (mut good, mut bad) = (from_m, to_m);
        while (good - bad).abs() > 1e-4 * LENGTH_STEP_M {
            let middle = 0.5 * (good + bad);
            *(if is_possible(middle) { &mut good } else { &mut bad }) = middle;
        }
        good
    }
}

impl SearchDesign for AntennaConfig {
    type Param = AntennaParam;
    type Target = AntennaTarget;
    type Results = AntennaResults;

    const MIN_LENGTH_STEP_M: f64 = LENGTH_STEP_M;
    const MAX_RUNS: usize = 8;

    fn param_value(&self, _: AntennaParam) -> Option<f64> {
        self.length_m()
    }

    fn set_param(&mut self, _: AntennaParam, value: f64) {
        if let Some(length_m) = self.length_mut()
            && (value - *length_m).abs() > 0.5 * LENGTH_STEP_M
        {
            *length_m = (value / LENGTH_STEP_M).round() * LENGTH_STEP_M;
        }
    }

    fn is_length(_: AntennaParam) -> bool {
        true
    }

    /// From half to twice the length, as far as the rest leaves room.
    fn param_bounds(&self, _: AntennaParam) -> (f64, f64) {
        let Some(length_m) = self.length_m() else { return (0.0, 0.0) };
        let end = |factor: f64| self.last_possible_length_m(length_m, factor * length_m) / LENGTH_STEP_M;
        // Whole steps inside of what is possible, and always with the length as it is. A step that is only missed by a
        // rounding error counts
        let (shortest, longest) = ((end(0.5) - 1e-3).ceil() * LENGTH_STEP_M, (end(2.0) + 1e-3).floor() * LENGTH_STEP_M);
        (shortest.min(length_m), longest.max(length_m))
    }

    fn param_trend(&self, _: AntennaParam, _: AntennaTarget) -> Monotonicity {
        Monotonicity::Decreasing
    }

    fn measure(_: AntennaTarget, results: &AntennaResults) -> Option<f64> {
        results.resonance().map(|resonance| resonance.freq_hz)
    }
}

/// Changes the length of the antenna until it resonates at its target. [`ParamSearch::best`] has the antenna that comes
/// closest, and [`ParamSearch::status`] says if the target is out of reach.
pub async fn tune_antenna(ctx: &GpuContext, config: impl Into<AntennaConfig>) -> Result<AntennaTuning, String> {
    let mut tuning = config.into().tuning()?;
    while let Some(next) = tuning.next_config() {
        let results = simulate_antenna(ctx, next.clone()).await?;
        tuning.record(next, results)?;
    }
    Ok(tuning)
}
