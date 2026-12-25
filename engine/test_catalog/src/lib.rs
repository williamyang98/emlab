//! Every validation test in one list, and what runs them.
//!
//! The tests are declared where their solver is: [`ec_fdtd_scenarios`], [`electrostatic_2d_scenarios`] and [`pool`].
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

use ec_fdtd_scenarios::ScenarioId;
use electrostatic_2d_scenarios::Scenario2dId;
use sim_report::{ComparedWith, Tier};

use pool::PoolScenarioId;
pub use runner::{TestRunner, TestState};
pub use running::{PeakMemory, RunningTest, TestResult};

/// What a test is a test of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Solver {
    Fdtd3d,
    Electrostatic2d,
    /// What the app hands to the job pool: traces on boards and 2.5D vias.
    Pool,
}

impl Solver {
    pub const ALL: [Self; 3] = [Self::Fdtd3d, Self::Electrostatic2d, Self::Pool];

    /// The name of its crate, which saved bench results have.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fdtd3d => "ec_fdtd_3d",
            Self::Electrostatic2d => "electrostatic_2d",
            Self::Pool => "job_pool",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fdtd3d => "3D FDTD",
            Self::Electrostatic2d => "2D electrostatic",
            Self::Pool => "Job pool",
        }
    }
}

/// One test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TestId {
    Fdtd3d(ScenarioId),
    Electrostatic2d(Scenario2dId),
    Pool(PoolScenarioId),
}

impl TestId {
    /// Every test, in the order to show them.
    pub fn all() -> impl Iterator<Item = Self> {
        let fdtd = ScenarioId::ALL.into_iter().map(Self::Fdtd3d);
        let electrostatic = Scenario2dId::ALL.iter().copied().map(Self::Electrostatic2d);
        fdtd.chain(electrostatic).chain(PoolScenarioId::ALL.map(Self::Pool))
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
            Self::Pool(id) => id.title(),
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::Fdtd3d(id) => id.category(),
            Self::Electrostatic2d(id) => id.category().label(),
            Self::Pool(id) => id.category(),
        }
    }

    pub fn solver(self) -> Solver {
        match self {
            Self::Fdtd3d(_) => Solver::Fdtd3d,
            Self::Electrostatic2d(_) => Solver::Electrostatic2d,
            Self::Pool(_) => Solver::Pool,
        }
    }

    pub fn tier(self) -> Tier {
        match self {
            Self::Fdtd3d(id) => id.tier(),
            Self::Electrostatic2d(id) => id.tier(),
            Self::Pool(id) => id.tier(),
        }
    }

    pub fn compared_with(self) -> ComparedWith {
        match self {
            Self::Fdtd3d(id) => id.compared_with(),
            Self::Electrostatic2d(id) => id.compared_with(),
            Self::Pool(_) => ComparedWith::OneThread,
        }
    }

    pub fn needs_gpu(self) -> bool {
        matches!(self, Self::Fdtd3d(_))
    }

    /// Whether it reads files that are only in the repository, so not in the browser or a downloaded app.
    pub fn needs_repository(self) -> bool {
        matches!(self, Self::Pool(id) if id.needs_repository())
    }

    /// Whether it can run here: it has the files that it needs. It may still need a GPU.
    pub fn is_available(self) -> bool {
        match self {
            Self::Fdtd3d(_) | Self::Electrostatic2d(_) => true,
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
    fn only_the_finest_vias_are_long() {
        let long: Vec<_> = TestId::all().filter(|id| id.tier() == Tier::Long).map(TestId::slug).collect();
        assert_eq!(long, ["coax_via/cells_50um", "coax_via/cells_25um"]);
    }
}
