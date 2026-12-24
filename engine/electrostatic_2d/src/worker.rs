//! [`SolveJob`]: a 2D electrostatic solve as a job for the [`job_pool`], and how long each of its phases took.
//!
//! @design(web_workers)

use job_pool::{Job, JobContext, JobError};
use serde::{Deserialize, Serialize};

use crate::{
    CapacitanceMatrix, DiscreteScene2d, NetId, SceneSolver, Solution2d, TemParameters,
    results::solve_tem_with_solver,
};

/// Named phase timed inside a 2D electrostatic worker solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkerSpanKind {
    SolveNetsJob,
    CapacitanceJob,
    SolveTemJob,
    FactoriseDielectric,
    SolveExcitations,
    ExtractCapacitance,
    SolveTemParams,
    SolveFieldPlots,
}

impl WorkerSpanKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SolveNetsJob => "es2d::solve_nets",
            Self::CapacitanceJob => "es2d::capacitance_matrix",
            Self::SolveTemJob => "es2d::solve_tem",
            Self::FactoriseDielectric => "es2d::factorise",
            Self::SolveExcitations => "es2d::solve_excitations",
            Self::ExtractCapacitance => "es2d::extract_capacitance",
            Self::SolveTemParams => "es2d::solve_tem_c_c0_l",
            Self::SolveFieldPlots => "es2d::solve_field_plots",
        }
    }
}

/// One timed phase recorded inside the background worker (native thread or WASM Web Worker),
/// with nanosecond offsets relative to the start of the job.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WorkerSpan {
    pub kind: WorkerSpanKind,
    pub depth: u16,
    pub start_offset_ns: u64,
    pub end_offset_ns: u64,
}

/// Complete timing breakdown of one worker solve.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SolveProfile {
    pub total_ns: u64,
    pub spans: Vec<WorkerSpan>,
}

struct SpanRecorder {
    #[cfg(not(target_arch = "wasm32"))]
    origin: std::time::Instant,
    #[cfg(target_arch = "wasm32")]
    origin_ms: f64,
    spans: Vec<WorkerSpan>,
}

impl SpanRecorder {
    fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            origin: std::time::Instant::now(),
            #[cfg(target_arch = "wasm32")]
            origin_ms: js_sys::Date::now(),
            spans: Vec::with_capacity(8),
        }
    }

    fn elapsed_ns(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.origin.elapsed().as_nanos().min(u64::MAX as u128) as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            ((js_sys::Date::now() - self.origin_ms).max(0.0) * 1_000_000.0) as u64
        }
    }

    /// Runs `f` as a [`scope`] named after `kind`, and times it.
    #[track_caller]
    fn record<T>(&mut self, kind: WorkerSpanKind, depth: u16, f: impl FnOnce() -> T) -> T {
        let _scope = scope::Scope::enter(kind.as_str());
        let start = self.elapsed_ns();
        let out = f();
        let end = self.elapsed_ns();
        self.spans.push(WorkerSpan {
            kind,
            depth,
            start_offset_ns: start,
            end_offset_ns: end.max(start),
        });
        out
    }

    fn finish(self) -> SolveProfile {
        SolveProfile {
            total_ns: self.elapsed_ns(),
            spans: self.spans,
        }
    }
}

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
    },
}

/// Output paired with its worker-side timing breakdown.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProfiledSolveOutput {
    pub output: SolveOutput,
    pub profile: SolveProfile,
}

impl Job for SolveJob {
    const NAME: &'static str = "2D solve";
    type Output = ProfiledSolveOutput;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<ProfiledSolveOutput, JobError<String>> {
        self.execute_profiled().map_err(JobError::Failed)
    }
}

impl SolveJob {
    /// Executes the job synchronously on the current thread.
    pub fn execute(self) -> Result<SolveOutput, String> {
        self.execute_profiled().map(|p| p.output)
    }

    /// Executes the job synchronously and returns both the output and worker-side timing spans.
    pub fn execute_profiled(self) -> Result<ProfiledSolveOutput, String> {
        scope::scope!("SolveJob");
        let mut rec = SpanRecorder::new();
        let job_start = rec.elapsed_ns();
        let (job_kind, output) = match self {
            Self::SolveNetsWithFloating { scene, reference, floating, excitations } => {
                let solver = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || SceneSolver::new(scene))
                    .map_err(|e| e.to_string())?;
                let solve = |voltages: &Vec<_>| solver.solve_nets_with_floating(reference, voltages, &floating);
                let solutions = rec
                    .record(WorkerSpanKind::SolveExcitations, 1, || excitations.iter().map(solve).collect::<Result<_, _>>())
                    .map_err(|e| e.to_string())?;
                (WorkerSpanKind::SolveNetsJob, SolveOutput::Solutions(solutions))
            }
            Self::SolveNets { scene, excitations } => {
                let solver = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || {
                        SceneSolver::new(scene)
                    })
                    .map_err(|e| e.to_string())?;
                let solutions = rec.record(WorkerSpanKind::SolveExcitations, 1, || {
                    let mut sols = Vec::with_capacity(excitations.len());
                    for exc in &excitations {
                        sols.push(solver.solve_nets(exc).map_err(|e| e.to_string())?);
                    }
                    Ok::<_, String>(sols)
                })?;
                (WorkerSpanKind::SolveNetsJob, SolveOutput::Solutions(solutions))
            }
            Self::SolveNetsAndVacuum { scene, excitations } => {
                let vacuum_scene = scene.with_vacuum_dielectric();
                let solver_diel = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || {
                        SceneSolver::new(scene)
                    })
                    .map_err(|e| e.to_string())?;
                let mut solutions = rec.record(WorkerSpanKind::SolveExcitations, 1, || {
                    let mut sols = Vec::with_capacity(2 * excitations.len());
                    for exc in &excitations {
                        sols.push(solver_diel.solve_nets(exc).map_err(|e| e.to_string())?);
                    }
                    Ok::<_, String>(sols)
                })?;
                let solver_vac = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || {
                        SceneSolver::new_with_symbolic_from(vacuum_scene, &solver_diel)
                    })
                    .map_err(|e| e.to_string())?;
                rec.record(WorkerSpanKind::SolveExcitations, 1, || {
                    for exc in &excitations {
                        solutions.push(solver_vac.solve_nets(exc).map_err(|e| e.to_string())?);
                    }
                    Ok::<_, String>(())
                })?;
                (WorkerSpanKind::SolveNetsJob, SolveOutput::Solutions(solutions))
            }
            Self::CapacitanceMatrix { scene, reference } => {
                let solver = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || {
                        SceneSolver::new(scene)
                    })
                    .map_err(|e| e.to_string())?;
                let cap = rec
                    .record(WorkerSpanKind::ExtractCapacitance, 1, || {
                        solver.capacitance_matrix(reference)
                    })
                    .map_err(|e| e.to_string())?;
                (WorkerSpanKind::CapacitanceJob, SolveOutput::Capacitance(cap))
            }
            Self::SolveTem {
                scene,
                reference,
                field_excitations,
            } => {
                let (tem, solver) = rec
                    .record(WorkerSpanKind::SolveTemParams, 1, || {
                        solve_tem_with_solver(&scene, reference)
                    })
                    .map_err(|e| e.to_string())?;
                let mut solutions = Vec::with_capacity(field_excitations.len());
                if !field_excitations.is_empty() {
                    solutions = rec.record(WorkerSpanKind::SolveFieldPlots, 1, || {
                        let mut sols = Vec::with_capacity(field_excitations.len());
                        for exc in &field_excitations {
                            sols.push(solver.solve_nets(exc).map_err(|e| e.to_string())?);
                        }
                        Ok::<_, String>(sols)
                    })?;
                }
                (
                    WorkerSpanKind::SolveTemJob,
                    SolveOutput::Tem { tem, solutions },
                )
            }
        };
        let job_end = rec.elapsed_ns();
        rec.spans.insert(
            0,
            WorkerSpan {
                kind: job_kind,
                depth: 0,
                start_offset_ns: job_start,
                end_offset_ns: job_end.max(job_start),
            },
        );
        Ok(ProfiledSolveOutput {
            output,
            profile: rec.finish(),
        })
    }
}
