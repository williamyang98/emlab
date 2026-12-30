//! What the 2D Workbench has of hatched planes: the charge and the current from above, which a solve of the line doesn't
//! keep, and the steps from the impedance over solid planes to that over hatched ones. Draws nothing.

use std::sync::atomic::{AtomicU64, Ordering};

use design_runs::QuickSolver;
use job_pool::{JobHandle, submit};
use line_design::LineConfig;
use rf_math::{LineMode, LineModes};
use transmission_line_2d::{HatchPictures, HatchPicturesJob, Line2d, ModeFactors, PlanarLine, PlanarMode};

/// Solves the pictures of a hatched line. Another copper roughness changes nothing in them.
pub struct SolverPictures;

/// A line, and how its traces are driven.
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub line: LineConfig,
    pub mode: PlanarMode,
}

/// The pictures of a line.
pub struct SolvedPictures {
    /// Another one for each solve.
    pub id: u64,
    pub line: PlanarLine,
    pub pictures: HatchPictures,
}

impl QuickSolver for SolverPictures {
    type Design = Seen;
    type Results = SolvedPictures;
    type Running = (PlanarLine, JobHandle<HatchPicturesJob>);

    const NAME: &'static str = "Hatch from above";

    fn start(seen: &Seen, on_progress: impl Fn() + Clone + Send + 'static) -> Result<Self::Running, String> {
        let job = Line2d(seen.line.clone()).hatch_pictures(seen.mode)?.ok_or("the line has no hatched plane")?;
        Ok((job.line.clone(), submit(job).on_done(on_progress)))
    }

    fn poll((line, job): &mut Self::Running) -> Option<Result<SolvedPictures, String>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let solved = |pictures| SolvedPictures { id: NEXT.fetch_add(1, Ordering::Relaxed), line: line.clone(), pictures };
        job.try_take().map(|result| result.map(solved).map_err(|error| error.to_string()))
    }

    fn validate(seen: &Seen) -> Result<(), String> {
        Line2d(seen.line.clone()).validate()
    }

    fn gives_the_same(a: &Seen, b: &Seen) -> bool {
        a.mode == b.mode && a.line.is_same_in_2d(&b.line)
    }

    fn session_name(seen: &Seen) -> String {
        format!("Hatch from above: {}", seen.line.label)
    }
}

/// The impedance over solid planes, what the openings change, and the impedance over hatched ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HatchSteps {
    pub solid: LineMode,
    /// With the thickness of the copper.
    pub factors: ModeFactors,
    pub hatched: LineMode,
}

/// The mode of a line that a [`PlanarMode`] drives.
pub fn driven_mode(modes: &LineModes, mode: PlanarMode) -> Option<LineMode> {
    match mode {
        PlanarMode::Signal => modes.single.or(modes.odd),
        PlanarMode::Even => modes.even,
    }
}

impl HatchSteps {
    /// `modes` are those that 2D gives for the line with its hatched planes.
    pub fn new(modes: &LineModes, mode: PlanarMode, pictures: &HatchPictures) -> Option<Self> {
        let (hatched, factors) = (driven_mode(modes, mode)?, pictures.factors);
        let solid = LineMode {
            z0_ohms: hatched.z0_ohms / factors.impedance(),
            eps_eff: hatched.eps_eff / factors.eps_eff(),
        };
        Some(Self { solid, factors, hatched })
    }
}

#[cfg(test)]
mod tests {
    use line_design::{LinePreset, PlaneHatch};

    use super::*;

    #[test]
    fn the_steps_start_at_the_impedance_over_solid_planes() {
        let mut line = LineConfig::from_preset(LinePreset::MicrostripDifferential);
        let solid = Line2d(line.clone()).solve().unwrap().modes();
        line.hatch_below = Some(PlaneHatch::default());
        let hatched = Line2d(line.clone()).solve().unwrap().modes();
        for mode in [PlanarMode::Signal, PlanarMode::Even] {
            let job = Line2d(line.clone()).hatch_pictures(mode).unwrap().unwrap();
            let steps = HatchSteps::new(&hatched, mode, &job.execute().unwrap()).unwrap();
            let expected = driven_mode(&solid, mode).unwrap();
            assert!((steps.solid.z0_ohms / expected.z0_ohms - 1.0).abs() < 1e-4, "{steps:?}, not {expected:?}");
            assert!((steps.solid.eps_eff / expected.eps_eff - 1.0).abs() < 1e-4);
            assert!(steps.factors.capacitance < 1.0 && steps.factors.inductance > 1.0);
        }
    }

    #[test]
    fn only_a_hatched_line_has_pictures() {
        let line = LineConfig::from_preset(LinePreset::MicrostripSingle);
        let seen = Seen { line, mode: PlanarMode::Signal };
        assert!(SolverPictures::start(&seen, || ()).is_err());
        let rough = Seen { line: LineConfig { copper_roughness_m: Some(9e-6), ..seen.line.clone() }, ..seen.clone() };
        assert!(SolverPictures::gives_the_same(&seen, &rough));
        assert!(!SolverPictures::gives_the_same(&seen, &Seen { mode: PlanarMode::Even, ..seen.clone() }));
    }
}
