//! [`SolveJob`]: a 2D electrostatic solve as a job for the [`job_pool`].
//!
//! @design(web_workers)

use job_pool::{Job, JobContext, JobError};
use serde::{Deserialize, Serialize};

use crate::{
    CapacitanceMatrix, DiscreteScene2d, NetId, SceneSolver, Solution2d, TemParameters,
    results::solve_tem_with_fields,
};

/// A self-contained, serialisable 2D electrostatic compute job.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SolveJob {
    /// Factorise `scene` once and solve for each net-voltage excitation list.
    SolveNets {
        scene: DiscreteScene2d,
        excitations: Vec<Vec<(NetId, f64)>>,
    },
    /// Like [`Self::SolveNets`], with the nets of `floating` at the voltage at which they have no net charge.
    /// See [`SceneSolver::solve_nets_with_floating`].
    SolveNetsWithFloating {
        scene: DiscreteScene2d,
        reference: NetId,
        floating: Vec<NetId>,
        excitations: Vec<Vec<(NetId, f64)>>,
    },
    /// Factorise `scene` and its vacuum ($\varepsilon_r = 1$) copy sharing the symbolic Cholesky
    /// ordering, and solve `excitations` on both. Returns `[dielectric..., vacuum...]`.
    SolveNetsAndVacuum {
        scene: DiscreteScene2d,
        excitations: Vec<Vec<(NetId, f64)>>,
    },
    /// Factorise `scene` once and compute its Maxwell capacitance matrix.
    CapacitanceMatrix {
        scene: DiscreteScene2d,
        reference: Option<NetId>,
    },
    /// Compute quasi-TEM parameters (`C`, `C0`, `L`, `Z0`/`Z_diff`, `eps_eff`) and also solve
    /// any requested `field_excitations` for 2D voltage / E-field visualisation.
    SolveTem {
        scene: DiscreteScene2d,
        reference: NetId,
        field_excitations: Vec<Vec<(NetId, f64)>>,
    },
}

/// Output produced by [`SolveJob::execute`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SolveOutput {
    Solutions(Vec<Solution2d>),
    Capacitance(CapacitanceMatrix),
    Tem {
        tem: TemParameters,
        solutions: Vec<Solution2d>,
        /// See [`crate::TemResults2d::loss_tangent`].
        loss_tangent: f64,
        /// See [`crate::TemResults2d::squares_per_m`].
        squares_per_m: Option<f64>,
        /// How long it took (seconds).
        solve_s: f64,
    },
}

impl Job for SolveJob {
    const NAME: &'static str = "2D solve";
    type Output = SolveOutput;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<SolveOutput, JobError<String>> {
        self.execute().map_err(JobError::Failed)
    }
}

impl SolveJob {
    /// Executes the job synchronously on the current thread.
    pub fn execute(self) -> Result<SolveOutput, String> {
        scope::scope!("SolveJob");
        let started_ns = scope::timing::now_ns();
        let factorise = |scene| {
            scope::scope!("es2d::factorise");
            SceneSolver::new(scene).map_err(|e| e.to_string())
        };
        let solve_all = |solver: &SceneSolver, excitations: &[Vec<(NetId, f64)>]| {
            let solve = |excitation: &Vec<_>| solver.solve_nets(excitation).map_err(|e| e.to_string());
            excitations.iter().map(solve).collect::<Result<Vec<_>, String>>()
        };
        Ok(match self {
            Self::SolveNetsWithFloating { scene, reference, floating, excitations } => {
                let solver = factorise(scene)?;
                scope::scope!("es2d::solve_excitations");
                let solve = |voltages: &Vec<_>| solver.solve_nets_with_floating(reference, voltages, &floating);
                let solutions = excitations.iter().map(solve).collect::<Result<_, _>>();
                SolveOutput::Solutions(solutions.map_err(|e| e.to_string())?)
            }
            Self::SolveNets { scene, excitations } => {
                let solver = factorise(scene)?;
                scope::scope!("es2d::solve_excitations");
                SolveOutput::Solutions(solve_all(&solver, &excitations)?)
            }
            Self::SolveNetsAndVacuum { scene, excitations } => {
                let vacuum_scene = scene.with_vacuum_dielectric();
                let solver = factorise(scene)?;
                let mut solutions = {
                    scope::scope!("es2d::solve_excitations");
                    solve_all(&solver, &excitations)?
                };
                let vacuum_solver = {
                    scope::scope!("es2d::factorise");
                    SceneSolver::new_with_symbolic_from(vacuum_scene, &solver).map_err(|e| e.to_string())?
                };
                scope::scope!("es2d::solve_excitations");
                solutions.extend(solve_all(&vacuum_solver, &excitations)?);
                SolveOutput::Solutions(solutions)
            }
            Self::CapacitanceMatrix { scene, reference } => {
                let solver = factorise(scene)?;
                scope::scope!("es2d::extract_capacitance");
                SolveOutput::Capacitance(solver.capacitance_matrix(reference).map_err(|e| e.to_string())?)
            }
            Self::SolveTem { scene, reference, field_excitations } => {
                let solved = {
                    scope::scope!("es2d::solve_tem_c_c0_l");
                    solve_tem_with_fields(&scene, reference).map_err(|e| e.to_string())?
                };
                let solutions = {
                    scope::scope!("es2d::solve_field_plots");
                    let plots = field_excitations.iter().map(|v| solved.solver.solve_nets_from(&solved.units, v));
                    plots.collect::<Result<_, _>>().map_err(|e| e.to_string())?
                };
                let loss_tangent = solved.loss_tangent().map_err(|e| e.to_string())?;
                let squares_per_m = solved.squares_per_m();
                let solve_s = 1e-9 * (scope::timing::now_ns() - started_ns) as f64;
                SolveOutput::Tem { tem: solved.tem, solutions, loss_tangent, squares_per_m, solve_s }
            }
        })
    }
}
