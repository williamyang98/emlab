//! Validation and scaling benchmark scenarios for [`electrostatic_2d`].
//!
//! Each scenario is shared between:
//! - Headless automated physics verification (`cargo test -p test_catalog`)
//! - Performance & memory profiling (`cargo run --release -p bench_scenarios -- 2d`)
//! - Interactive 2D inspection in the workbench (`page_tests_2d`).

pub mod cases;
mod exact;

use electrostatic_2d::{
    ContinuousScene2d, CoordSystem2d, DiscreteScene2d, MeshReport2d, RunningSolve2d, Solution2d, Solve2d,
};
use via_25d::{RunningVia25d, Via25dConfig, Via25dResults};
use sim_report::{ComparedWith, Report, Tier};

/// Logical category grouping 2D electrostatic scenarios.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scenario2dCategory {
    Analytical,
    TransmissionLine,
    ViaTop,
    ViaSide,
    Via25d,
    Scaling,
}

impl Scenario2dCategory {
    pub const ALL: &'static [Self] = &[
        Self::Analytical,
        Self::TransmissionLine,
        Self::ViaTop,
        Self::ViaSide,
        Self::Via25d,
        Self::Scaling,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Analytical => "Analytical",
            Self::TransmissionLine => "Transmission Line 2D",
            Self::ViaTop => "Via Top 2D",
            Self::ViaSide => "Via Side 2D",
            Self::Via25d => "Via 2.5D",
            Self::Scaling => "Scaling & Stress",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Analytical => "analytical",
            Self::TransmissionLine => "line_2d",
            Self::ViaTop => "via_top",
            Self::ViaSide => "via_side",
            Self::Via25d => "via_25d",
            Self::Scaling => "scaling_2d",
        }
    }
}

/// Stable identifier for every built-in 2D electrostatic validation scenario.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scenario2dId {
    AnalyticalParallelPlate,
    AnalyticalCoaxCartesian,
    AnalyticalCoaxCylindrical,
    AnalyticalWireOverPlane,
    AnalyticalTwoWires,
    AnalyticalOffsetCoax,
    AnalyticalLayeredCoax,
    AnalyticalSpheres,
    AnalyticalDiscOverPlane,
    AnalyticalStripline,
    AnalyticalStriplinePair,
    AnalyticalCoplanar,
    LineMicrostripSingle,
    LineMicrostripDiff,
    LineStriplineSingle,
    LineStriplineDiff,
    LineMicrostripCpw,
    LineStriplineBroadside,
    ViaTopSingleCage,
    ViaTopDiffCage,
    ViaTopSingleAntipad,
    ViaTopDiffAntipad,
    ViaSide3LayerFr4,
    ViaSide4LayerFr4,
    Via25dFourLayerSingle,
    Via25dFourLayerDiff,
    Via25dSixLayerStub,
    Via25dSixLayerBackdrilled,
    ScalingCoaxCoarse,
    ScalingCoaxMedium,
    ScalingCoaxFine,
    ScalingCoupledBus8,
}

impl Scenario2dId {
    pub const ALL: &'static [Self] = &[
        Self::AnalyticalParallelPlate,
        Self::AnalyticalCoaxCartesian,
        Self::AnalyticalCoaxCylindrical,
        Self::AnalyticalWireOverPlane,
        Self::AnalyticalTwoWires,
        Self::AnalyticalOffsetCoax,
        Self::AnalyticalLayeredCoax,
        Self::AnalyticalSpheres,
        Self::AnalyticalDiscOverPlane,
        Self::AnalyticalStripline,
        Self::AnalyticalStriplinePair,
        Self::AnalyticalCoplanar,
        Self::LineMicrostripSingle,
        Self::LineMicrostripDiff,
        Self::LineStriplineSingle,
        Self::LineStriplineDiff,
        Self::LineMicrostripCpw,
        Self::LineStriplineBroadside,
        Self::ViaTopSingleCage,
        Self::ViaTopDiffCage,
        Self::ViaTopSingleAntipad,
        Self::ViaTopDiffAntipad,
        Self::ViaSide3LayerFr4,
        Self::ViaSide4LayerFr4,
        Self::Via25dFourLayerSingle,
        Self::Via25dFourLayerDiff,
        Self::Via25dSixLayerStub,
        Self::Via25dSixLayerBackdrilled,
        Self::ScalingCoaxCoarse,
        Self::ScalingCoaxMedium,
        Self::ScalingCoaxFine,
        Self::ScalingCoupledBus8,
    ];

    pub const fn category(self) -> Scenario2dCategory {
        match self {
            Self::AnalyticalParallelPlate
            | Self::AnalyticalCoaxCartesian
            | Self::AnalyticalCoaxCylindrical
            | Self::AnalyticalWireOverPlane
            | Self::AnalyticalTwoWires
            | Self::AnalyticalOffsetCoax
            | Self::AnalyticalLayeredCoax
            | Self::AnalyticalSpheres
            | Self::AnalyticalDiscOverPlane
            | Self::AnalyticalStripline
            | Self::AnalyticalStriplinePair
            | Self::AnalyticalCoplanar => Scenario2dCategory::Analytical,
            Self::LineMicrostripSingle
            | Self::LineMicrostripDiff
            | Self::LineStriplineSingle
            | Self::LineStriplineDiff
            | Self::LineMicrostripCpw
            | Self::LineStriplineBroadside => Scenario2dCategory::TransmissionLine,
            Self::ViaTopSingleCage
            | Self::ViaTopDiffCage
            | Self::ViaTopSingleAntipad
            | Self::ViaTopDiffAntipad => Scenario2dCategory::ViaTop,
            Self::ViaSide3LayerFr4 | Self::ViaSide4LayerFr4 => Scenario2dCategory::ViaSide,
            Self::Via25dFourLayerSingle
            | Self::Via25dFourLayerDiff
            | Self::Via25dSixLayerStub
            | Self::Via25dSixLayerBackdrilled => Scenario2dCategory::Via25d,
            Self::ScalingCoaxCoarse
            | Self::ScalingCoaxMedium
            | Self::ScalingCoaxFine
            | Self::ScalingCoupledBus8 => Scenario2dCategory::Scaling,
        }
    }

    /// Stable machine-readable slug without the `2d/` solver prefix (e.g. `line_2d/microstrip_single`).
    pub const fn slug(self) -> &'static str {
        match self {
            Self::AnalyticalParallelPlate => "analytical/parallel_plate",
            Self::AnalyticalCoaxCartesian => "analytical/coax_cartesian",
            Self::AnalyticalCoaxCylindrical => "analytical/coax_cylindrical",
            Self::AnalyticalWireOverPlane => "analytical/wire_over_plane",
            Self::AnalyticalTwoWires => "analytical/two_wires",
            Self::AnalyticalOffsetCoax => "analytical/offset_coax",
            Self::AnalyticalLayeredCoax => "analytical/layered_coax",
            Self::AnalyticalSpheres => "analytical/spheres",
            Self::AnalyticalDiscOverPlane => "analytical/disc_over_plane",
            Self::AnalyticalStripline => "analytical/stripline_thin",
            Self::AnalyticalStriplinePair => "analytical/stripline_pair_thin",
            Self::AnalyticalCoplanar => "analytical/coplanar_thin",
            Self::LineMicrostripSingle => "line_2d/microstrip_single",
            Self::LineMicrostripDiff => "line_2d/microstrip_diff",
            Self::LineStriplineSingle => "line_2d/stripline_single",
            Self::LineStriplineDiff => "line_2d/stripline_diff",
            Self::LineMicrostripCpw => "line_2d/microstrip_cpw",
            Self::LineStriplineBroadside => "line_2d/stripline_broadside",
            Self::ViaTopSingleCage => "via_top/single_cage",
            Self::ViaTopDiffCage => "via_top/diff_cage",
            Self::ViaTopSingleAntipad => "via_top/single_antipad",
            Self::ViaTopDiffAntipad => "via_top/diff_antipad",
            Self::ViaSide3LayerFr4 => "via_side/3layer_fr4",
            Self::ViaSide4LayerFr4 => "via_side/4layer_fr4",
            Self::Via25dFourLayerSingle => "via_25d/4layer_single",
            Self::Via25dFourLayerDiff => "via_25d/4layer_diff",
            Self::Via25dSixLayerStub => "via_25d/6layer_stub",
            Self::Via25dSixLayerBackdrilled => "via_25d/6layer_backdrilled",
            Self::ScalingCoaxCoarse => "scaling_2d/coax_coarse",
            Self::ScalingCoaxMedium => "scaling_2d/coax_medium",
            Self::ScalingCoaxFine => "scaling_2d/coax_fine",
            Self::ScalingCoupledBus8 => "scaling_2d/coupled_bus_8",
        }
    }

    /// Human-readable title for reports and the workbench UI.
    pub const fn title(self) -> &'static str {
        match self {
            Self::AnalyticalParallelPlate => "Parallel-Plate Capacitor (Cartesian)",
            Self::AnalyticalCoaxCartesian => "Coaxial Cable (Cartesian 2D)",
            Self::AnalyticalCoaxCylindrical => "Coaxial Cylinder (Axisymmetric r,z)",
            Self::AnalyticalWireOverPlane => "Round Wire over a Plane",
            Self::AnalyticalTwoWires => "Two Round Wires",
            Self::AnalyticalOffsetCoax => "Coaxial Cable, Off-Centre",
            Self::AnalyticalLayeredCoax => "Coaxial Cable with Two Dielectrics",
            Self::AnalyticalSpheres => "Sphere in a Sphere (Axisymmetric r,z)",
            Self::AnalyticalDiscOverPlane => "Disc over a Plane (Axisymmetric r,z)",
            Self::AnalyticalStripline => "Stripline without Thickness",
            Self::AnalyticalStriplinePair => "Stripline Pair without Thickness",
            Self::AnalyticalCoplanar => "Coplanar Line without Thickness",
            Self::LineMicrostripSingle => "Microstrip 50 Ω Single-Ended",
            Self::LineMicrostripDiff => "Microstrip 100 Ω Differential Pair",
            Self::LineStriplineSingle => "Stripline 50 Ω Single-Ended",
            Self::LineStriplineDiff => "Stripline 100 Ω Differential Pair",
            Self::LineMicrostripCpw => "Coplanar Microstrip 50 Ω",
            Self::LineStriplineBroadside => "Broadside-Coupled Stripline Pair",
            Self::ViaTopSingleCage => "Via Top: Single-Ended Stitching Cage",
            Self::ViaTopDiffCage => "Via Top: Differential Stitching Cage",
            Self::ViaTopSingleAntipad => "Via Top: Single-Ended Antipad Plane",
            Self::ViaTopDiffAntipad => "Via Top: Differential Antipad Plane",
            Self::ViaSide3LayerFr4 => "Via Side: 3-Layer FR-4 Axisymmetric",
            Self::ViaSide4LayerFr4 => "Via Side: 4-Layer FR-4 Axisymmetric",
            Self::Via25dFourLayerSingle => "Via 2.5D: 4-Layer Single-Ended Through-Hole",
            Self::Via25dFourLayerDiff => "Via 2.5D: 4-Layer Differential Through-Hole",
            Self::Via25dSixLayerStub => "Via 2.5D: 6-Layer Through Via with Stub",
            Self::Via25dSixLayerBackdrilled => "Via 2.5D: 6-Layer Backdrilled",
            Self::ScalingCoaxCoarse => "Scaling: Coax 2D Coarse (~4k DOF)",
            Self::ScalingCoaxMedium => "Scaling: Coax 2D Medium (~20k DOF)",
            Self::ScalingCoaxFine => "Scaling: Coax 2D Fine (~80k DOF)",
            Self::ScalingCoupledBus8 => "Scaling: 8-Conductor Coupled Bus",
        }
    }

    pub const fn tier(self) -> Tier {
        Tier::Quick
    }

    pub const fn compared_with(self) -> ComparedWith {
        match self {
            Self::AnalyticalParallelPlate
            | Self::AnalyticalCoaxCartesian
            | Self::AnalyticalCoaxCylindrical
            | Self::AnalyticalWireOverPlane
            | Self::AnalyticalTwoWires
            | Self::AnalyticalOffsetCoax
            | Self::AnalyticalLayeredCoax
            | Self::AnalyticalSpheres
            | Self::AnalyticalDiscOverPlane
            | Self::AnalyticalStripline
            | Self::AnalyticalStriplinePair
            | Self::AnalyticalCoplanar
            | Self::LineMicrostripSingle
            | Self::LineMicrostripDiff
            | Self::LineStriplineSingle
            | Self::LineStriplineDiff
            | Self::ViaTopSingleAntipad
            | Self::ScalingCoaxCoarse
            | Self::ScalingCoaxMedium
            | Self::ScalingCoaxFine => ComparedWith::Formula,
            Self::ViaTopSingleCage | Self::ViaTopDiffCage => ComparedWith::OtherSolver,
            // No formula has guards or traces above each other, so these have the impedance they are designed for
            Self::LineMicrostripCpw
            | Self::LineStriplineBroadside
            | Self::ViaTopDiffAntipad
            | Self::ViaSide3LayerFr4
            | Self::ViaSide4LayerFr4
            | Self::Via25dFourLayerSingle
            | Self::Via25dFourLayerDiff
            | Self::Via25dSixLayerStub
            | Self::Via25dSixLayerBackdrilled
            | Self::ScalingCoupledBus8 => ComparedWith::Limits,
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        let stripped = slug.strip_prefix("2d/").unwrap_or(slug);
        Self::ALL.iter().copied().find(|id| id.slug() == stripped)
    }

    /// Builds and meshes the scenario on the CPU (inside `scope!("scenario build")`),
    /// returning a [`BuiltScenario2d`] ready to solve synchronously or in the background.
    pub fn build(self) -> Result<BuiltScenario2d, String> {
        scope::scope!("scenario build");
        cases::build(self)
    }
}

/// Meshed 2D scenario ready to solve on this thread ([`Self::run_sync`]) or on a background
/// worker ([`Self::solve`]).
pub struct BuiltScenario2d {
    pub id: Scenario2dId,
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub mesh: MeshReport2d,
    pub solve: ScenarioSolve,
}

type FinishVia = Box<dyn FnOnce(Via25dResults) -> Result<Scenario2dRun, String> + Send>;

pub enum ScenarioSolve {
    Fields(Solve2d<Scenario2dRun>),
    /// A whole 2.5D via, which makes its own meshes.
    Via { config: Box<Via25dConfig>, finish: FinishVia },
}

impl ScenarioSolve {
    /// Solves on this thread.
    pub fn run(self) -> Result<Scenario2dRun, String> {
        match self {
            Self::Fields(solve) => solve.run(),
            Self::Via { config, finish } => finish(via_25d::run_sync(&config)?),
        }
    }

    /// Solves in the background. `on_progress` is called now and then, for example to request a repaint.
    pub fn start(self, on_progress: impl Fn() + Clone + Send + 'static) -> Result<RunningScenario, String> {
        Ok(match self {
            Self::Fields(solve) => RunningScenario::Fields(solve.start(on_progress)),
            Self::Via { config, finish } => {
                RunningScenario::Via { via: Box::new(config.start(on_progress)?), finish: Some(finish) }
            }
        })
    }
}

/// A [`ScenarioSolve`] in the background. Dropping it stops it.
pub enum RunningScenario {
    Fields(RunningSolve2d<Scenario2dRun>),
    Via { via: Box<RunningVia25d>, finish: Option<FinishVia> },
}

impl RunningScenario {
    /// The results once they are there, and `None` before and after that. Never blocks.
    pub fn poll(&mut self) -> Option<Result<Scenario2dRun, String>> {
        match self {
            Self::Fields(running) => running.poll(),
            Self::Via { via, finish } => {
                let results = via.poll()?;
                Some(results.and_then(finish.take()?))
            }
        }
    }
}

impl BuiltScenario2d {
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.discrete.grid().num_nodes()
    }

    #[inline]
    pub fn grid_dims(&self) -> [usize; 2] {
        let g = self.discrete.grid();
        [g.nx(), g.ny()]
    }

    #[inline]
    pub fn coord_system(&self) -> CoordSystem2d {
        self.discrete.coord_system()
    }

    /// Runs the solver synchronously on this thread (inside `scope!("scenario solve")`).
    pub fn run_sync(self) -> Result<Scenario2dRun, String> {
        scope::scope!("scenario solve");
        self.solve.run()
    }
}

/// Completed 2D scenario result: field solutions for visualization + validation [`Report`].
#[derive(Clone, Debug)]
pub struct Scenario2dRun {
    pub id: Scenario2dId,
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub mesh: MeshReport2d,
    pub solutions: Vec<(String, Solution2d)>,
    pub report: Report,
}

impl Scenario2dRun {
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.discrete.grid().num_nodes()
    }

    #[inline]
    pub fn grid_dims(&self) -> [usize; 2] {
        let g = self.discrete.grid();
        [g.nx(), g.ny()]
    }

    #[inline]
    pub fn all_passed(&self) -> bool {
        self.report.all_passed()
    }
}
