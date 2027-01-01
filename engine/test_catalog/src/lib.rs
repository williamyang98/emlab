//! Every validation test in one list, and what runs them.
//!
//! The tests are declared where their solver is: [`ec_fdtd_scenarios`], [`electrostatic_2d_scenarios`] and
//! [`electrothermal_25d_scenarios`], and in [`board_scenarios`] for lines, vias and traces on boards, which several
//! solvers can do. Those in [`pool`] are here.
//! [`TestId`] puts them together, with what a list of them shows. `cargo test`, `bench_scenarios` and an app take them
//! from here, so all of them run the same ones.
//!
//! [`TestId::start`] runs one a bit at a time without ever waiting, as a page in the browser has to. `TestId::run`
//! waits for it. [`TestRunner`] runs several, one after the other, and keeps their results but not their fields.
//!
//! Nothing here draws anything.

pub mod pool;
mod runner;
mod running;

use board_scenarios::BoardScenarioId;
use ec_fdtd_scenarios::ScenarioId;
use electrostatic_2d_scenarios::Scenario2dId;
use electrothermal_25d_scenarios::ScenarioId as HeatScenarioId;
use sim_report::{ComparedWith, Tier};

use pool::PoolScenarioId;
pub use runner::{TestRunner, TestState};
pub use running::{PeakMemory, RunningTest, TestResult};

/// What a test is a test of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Solver {
    Fdtd3d,
    Electrostatic2d,
    /// Vias and traces, from many 2D cuts that are joined to a circuit.
    Joined25d,
    /// Current and heat in the copper of a board.
    Electrothermal25d,
    /// What the app hands to the job pool: traces on boards and 2.5D vias.
    Pool,
}

impl Solver {
    pub const ALL: [Self; 5] =
        [Self::Fdtd3d, Self::Electrostatic2d, Self::Joined25d, Self::Electrothermal25d, Self::Pool];

    /// Its name in saved bench results: that of a crate.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fdtd3d => "ec_fdtd_3d",
            Self::Electrostatic2d => "electrostatic_2d",
            Self::Joined25d => "via_25d",
            Self::Electrothermal25d => "electrothermal_25d",
            Self::Pool => "job_pool",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fdtd3d => "3D FDTD",
            Self::Electrostatic2d => "2D electrostatic",
            Self::Joined25d => "2.5D",
            Self::Electrothermal25d => "DC and heat",
            Self::Pool => "Job pool",
        }
    }
}

/// One test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TestId {
    Fdtd3d(ScenarioId),
    Electrostatic2d(Scenario2dId),
    Board(BoardScenarioId),
    Electrothermal25d(HeatScenarioId),
    Pool(PoolScenarioId),
}

impl TestId {
    /// Every test, in the order to show them.
    pub fn all() -> impl Iterator<Item = Self> {
        let fdtd = ScenarioId::ALL.into_iter().map(Self::Fdtd3d);
        let electrostatic = Scenario2dId::ALL.iter().copied().map(Self::Electrostatic2d);
        let boards = BoardScenarioId::all().map(Self::Board);
        let heat = HeatScenarioId::ALL.into_iter().map(Self::Electrothermal25d);
        fdtd.chain(electrostatic).chain(boards).chain(heat).chain(PoolScenarioId::ALL.map(Self::Pool))
    }

    /// Every [`Self::namespace`], in the order of the list.
    pub fn namespaces() -> Vec<&'static str> {
        let mut namespaces: Vec<_> = Self::all().map(Self::namespace).collect();
        namespaces.dedup();
        namespaces
    }

    /// `<namespace>/<case>`, such as `microstrip/fr4_50ohm`.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Fdtd3d(id) => id.slug(),
            Self::Electrostatic2d(id) => id.slug(),
            Self::Board(id) => id.slug(),
            Self::Electrothermal25d(id) => id.slug(),
            Self::Pool(id) => id.slug(),
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::all().find(|id| id.slug() == slug)
    }

    /// See [`slug_matches`].
    pub fn matches(self, pattern: &str) -> bool {
        slug_matches(self.slug(), pattern)
    }

    pub fn namespace(self) -> &'static str {
        self.slug().split_once('/').map_or(self.slug(), |(namespace, _)| namespace)
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Fdtd3d(id) => id.label(),
            Self::Electrostatic2d(id) => id.title(),
            Self::Board(id) => id.title(),
            Self::Electrothermal25d(id) => id.title(),
            Self::Pool(id) => id.title(),
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::Fdtd3d(id) => id.category(),
            Self::Electrostatic2d(id) => id.category().label(),
            Self::Board(id) => id.category(),
            Self::Electrothermal25d(id) => id.category(),
            Self::Pool(id) => id.category(),
        }
    }

    pub fn solver(self) -> Solver {
        match self {
            Self::Fdtd3d(_) => Solver::Fdtd3d,
            Self::Electrostatic2d(_) => Solver::Electrostatic2d,
            Self::Board(id) if id.is_3d() => Solver::Fdtd3d,
            Self::Board(id) if id.is_2d() => Solver::Electrostatic2d,
            Self::Board(_) => Solver::Joined25d,
            Self::Electrothermal25d(_) => Solver::Electrothermal25d,
            Self::Pool(_) => Solver::Pool,
        }
    }

    pub fn tier(self) -> Tier {
        match self {
            Self::Fdtd3d(id) => id.tier(),
            Self::Electrostatic2d(id) => id.tier(),
            Self::Board(id) => id.tier(),
            Self::Electrothermal25d(id) => id.tier(),
            Self::Pool(id) => id.tier(),
        }
    }

    pub fn compared_with(self) -> ComparedWith {
        match self {
            Self::Fdtd3d(id) => id.compared_with(),
            Self::Electrostatic2d(id) => id.compared_with(),
            Self::Board(id) => id.compared_with(),
            Self::Electrothermal25d(id) => id.compared_with(),
            Self::Pool(_) => ComparedWith::OneThread,
        }
    }

    pub fn needs_gpu(self) -> bool {
        match self {
            Self::Fdtd3d(_) => true,
            Self::Board(id) => id.needs_gpu(),
            Self::Electrostatic2d(_) | Self::Electrothermal25d(_) | Self::Pool(_) => false,
        }
    }

    /// Whether it reads files that are only in the repository, so not in the browser or a downloaded app.
    pub fn needs_repository(self) -> bool {
        match self {
            Self::Fdtd3d(_) | Self::Electrostatic2d(_) | Self::Electrothermal25d(_) => false,
            Self::Board(id) => id.needs_repository(),
            Self::Pool(id) => id.needs_repository(),
        }
    }

    /// Whether it can run here: it has the files that it needs. It may still need a GPU.
    pub fn is_available(self) -> bool {
        match self {
            Self::Fdtd3d(_) | Self::Electrostatic2d(_) | Self::Electrothermal25d(_) => true,
            Self::Board(id) => id.is_available(),
            Self::Pool(id) => id.is_available(),
        }
    }
}

/// Whether `slug` is `pattern`, or starts with it when it ends in `*`.
pub fn slug_matches(slug: &str, pattern: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => slug.starts_with(prefix),
        None => slug == pattern,
    }
}

/// Lets Web Workers run what only the tests hand to the job pool. Their solvers have other jobs: see
/// [`pcb_import::register_jobs`].
pub fn register_jobs() {
    electrothermal_25d_scenarios::register_jobs();
    job_pool::register::<pool::SolveOnOneThread>();
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn every_slug_and_namespace_is_there_once() {
        let slugs: HashSet<_> = TestId::all().map(TestId::slug).collect();
        assert_eq!(slugs.len(), TestId::all().count());
        for id in TestId::all() {
            assert_eq!(TestId::from_slug(id.slug()), Some(id));
        }
        let namespaces = TestId::namespaces();
        assert_eq!(namespaces.iter().collect::<HashSet<_>>().len(), namespaces.len(), "{namespaces:?}");
    }

    #[test]
    fn a_pattern_is_a_slug_or_the_start_of_one() {
        let matching = |pattern: &str| TestId::all().filter(|id| id.matches(pattern)).count();
        assert_eq!(matching("coax_via/cells_*"), 4);
        assert_eq!(matching("coax_via/cells_25um"), 1);
        assert_eq!(matching("coax_via/cells_"), 0);
    }

    #[test]
    fn only_vias_in_3d_are_long() {
        let long: Vec<_> = TestId::all().filter(|id| id.tier() == Tier::Long).collect();
        assert!(long.iter().all(|id| id.needs_gpu() && id.namespace().contains("via")), "{long:?}");
        assert_eq!(long.iter().filter(|id| id.namespace() == "coax_via").count(), 2);
    }
}
