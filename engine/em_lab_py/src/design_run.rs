//! What the Python simulations of the 3D designs (`em_lab.via_3d`, `em_lab.transmission_line_3d`,
//! `em_lab.antenna_3d` and `em_lab.phased_array_3d`) share. They hold their `Simulation` as a Python object, so that
//! the caller can also step it, stream its fields or show it in a window.

use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, MeshReport, PulsedRun, Simulation,
    pulsed_run::run_to_completion,
};
use pyo3::{exceptions::PyRuntimeError, prelude::*};

use crate::{
    fdtd_3d::{
        PyContinuousScene, PyDiscreteScene, PyMeshReport, PyMesher, PyProbeHandle, PyProbeTicket,
        PySimulation, PySourceHandle,
    },
    fdtd_err_to_py,
};

/// Steps queued between checks for Ctrl-C.
const CHUNK_STEPS: usize = 256;

pub(crate) fn runtime_err(message: impl Into<String>) -> PyErr {
    PyRuntimeError::new_err(message.into())
}

/// Meshes a design's scene, or the one the caller made from it, without the GIL.
pub(crate) fn mesh_scene(
    py: Python<'_>,
    PyContinuousScene { inner: scene }: PyContinuousScene,
    PyMesher { inner: mesher }: PyMesher,
) -> PyResult<(ContinuousScene, DiscreteScene, MeshReport)> {
    let (discrete, report) = py.detach(|| mesher.mesh(&scene)).map_err(fdtd_err_to_py)?;
    Ok((scene, discrete, report))
}

/// A design's scene, its mesh, the simulation baked from it, and the design's own handles `run`.
pub(crate) struct DesignRun<R> {
    pub scene: Py<PyContinuousScene>,
    pub discrete: Py<PyDiscreteScene>,
    pub mesh: Py<PyMeshReport>,
    pub simulation: Py<PySimulation>,
    pub run: R,
}

impl<R: Send + Sync> DesignRun<R> {
    pub fn new(
        py: Python<'_>,
        (sim, run): (Simulation, R),
        (scene, discrete, report): (ContinuousScene, DiscreteScene, MeshReport),
    ) -> PyResult<Self> {
        Ok(Self {
            scene: Py::new(py, PyContinuousScene { inner: scene })?,
            discrete: Py::new(py, PyDiscreteScene::from_inner(py, discrete))?,
            mesh: Py::new(py, PyMeshReport { inner: report })?,
            simulation: Py::new(py, PySimulation { inner: sim })?,
            run,
        })
    }

    /// Calls `f` without the GIL. Other threads cannot use `simulation` until it returns.
    pub fn with_sim<T: Send, E: Into<String> + Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&R, &mut Simulation) -> Result<T, E> + Send,
    ) -> PyResult<T> {
        let mut sim = self.simulation.try_borrow_mut(py)?;
        let sim = &mut sim.inner;
        py.detach(|| f(&self.run, sim)).map_err(runtime_err)
    }

    pub fn current_step(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.simulation.try_borrow(py)?.inner.current_step())
    }

    /// Steps until `total_steps`, stopping on Ctrl-C.
    pub fn step_until(
        &self,
        py: Python<'_>,
        total_steps: usize,
        step: impl Fn(&R, &mut Simulation, usize) -> Result<(), String> + Sync,
    ) -> PyResult<()> {
        loop {
            py.check_signals()?;
            let remaining = total_steps.saturating_sub(self.current_step(py)?);
            if remaining == 0 {
                return Ok(());
            }
            self.with_sim(py, |run, sim| step(run, sim, remaining.min(CHUNK_STEPS)))?;
        }
    }
}

impl<R: PulsedRun + Send + Sync> DesignRun<R> {
    pub fn sources(&self) -> Vec<PySourceHandle> {
        self.run
            .sources()
            .iter()
            .map(|&inner| PySourceHandle { inner })
            .collect()
    }

    pub fn probes(&self) -> Vec<PyProbeHandle> {
        let probes = self.run.probes().into_iter();
        probes
            .map(|probe| PyProbeHandle {
                inner: probe.clone(),
            })
            .collect()
    }

    pub fn source_updates(&self, step: usize) -> Vec<(PySourceHandle, f32)> {
        let sources = self.sources().into_iter().enumerate();
        sources
            .map(|(idx, source)| (source, self.run.source_sample(step, idx)))
            .collect()
    }

    pub fn total_steps(&self) -> usize {
        self.run.total_steps()
    }

    pub fn step(&self, py: Python<'_>, steps: usize) -> PyResult<()> {
        self.with_sim(py, |run, sim| run.step(sim, steps))
    }

    pub fn step_nonblocking(&self, py: Python<'_>, max_steps: usize) -> PyResult<usize> {
        self.with_sim(py, |run, sim| run.step_nonblocking(sim, max_steps))
    }

    pub fn reset(&self, py: Python<'_>) -> PyResult<()> {
        self.with_sim(py, |run, sim| {
            run.reset(sim);
            Ok::<_, String>(())
        })
    }

    pub fn flush_probes(&self, py: Python<'_>) -> PyResult<Vec<PyProbeTicket>> {
        let tickets = self.with_sim(py, |run, sim| {
            run.flush_probes(sim).map_err(|e| e.to_string())
        })?;
        Ok(tickets.into_iter().map(PyProbeTicket::new).collect())
    }

    /// Runs what is left and waits for every sample.
    pub fn finish(&self, py: Python<'_>) -> PyResult<()> {
        self.step_until(py, self.run.total_steps(), |run, sim, steps| {
            run.step(sim, steps)
        })?;
        self.with_sim(py, |run, sim| {
            pollster::block_on(run_to_completion(run, sim))
        })
    }
}

/// The Python class and `simulate` function of a design driven by a pulse: `$runs` is its
/// `PulsedRun`, and `$bake` goes from a stream, the config's `inner` and a meshed scene to the simulation. `$methods` are
/// those that only this design has.
macro_rules! pulsed_simulation_class {
    (
        $(#[$doc:meta])*
        $class:ident, $name:literal, $module:literal,
        config: $config:ident, results: $results:ident, runs: $run:ty, bake: $bake:path
        $(, methods: { $($methods:tt)* })? $(,)?
    ) => {
        $(#[$doc])*
        #[pyclass(name = $name, module = $module, frozen)]
        pub struct $class {
            design: $crate::design_run::DesignRun<$run>,
            config: $config,
        }

        #[pymethods]
        impl $class {
            $($($methods)*)?

            /// Meshes the design and bakes it onto `stream`. `scene` is meshed instead of
            /// `config.build()`, with `mesher` instead of `config.mesher()`. Releases the GIL.
            #[new]
            #[pyo3(signature = (stream, config, *, scene = None, mesher = None))]
            fn new(
                py: Python<'_>,
                stream: &$crate::gpu::PyGpuStream,
                config: $config,
                scene: Option<$crate::fdtd_3d::PyContinuousScene>,
                mesher: Option<$crate::fdtd_3d::PyMesher>,
            ) -> PyResult<Self> {
                let scene = scene.map_or_else(|| config.build(), Ok)?;
                let mesher = mesher.map_or_else(|| config.mesher(), Ok)?;
                let meshed = $crate::design_run::mesh_scene(py, scene, mesher)?;
                let (stream, inner) = (stream.inner.clone(), config.inner.clone());
                let simulation = py
                    .detach(|| $bake(stream, inner, &meshed.0, meshed.1.clone(), &meshed.2))
                    .map_err($crate::design_run::runtime_err)?;
                Ok(Self {
                    design: $crate::design_run::DesignRun::new(
                        py,
                        simulation.into_parts(),
                        meshed,
                    )?,
                    config,
                })
            }

            #[getter]
            fn config(&self) -> $config {
                self.config.clone()
            }

            #[getter]
            fn scene(&self, py: Python<'_>) -> Py<$crate::fdtd_3d::PyContinuousScene> {
                self.design.scene.clone_ref(py)
            }

            /// The meshed scene. Changing it does not change the simulation.
            #[getter]
            fn discrete(&self, py: Python<'_>) -> Py<$crate::fdtd_3d::PyDiscreteScene> {
                self.design.discrete.clone_ref(py)
            }

            #[getter]
            fn mesh(&self, py: Python<'_>) -> Py<$crate::fdtd_3d::PyMeshReport> {
                self.design.mesh.clone_ref(py)
            }

            /// The simulation that `step` and `run` advance.
            #[getter]
            fn simulation(&self, py: Python<'_>) -> Py<$crate::fdtd_3d::PySimulation> {
                self.design.simulation.clone_ref(py)
            }

            /// Steps for the pulse to pass and its reflections to die down.
            #[getter]
            fn total_steps(&self) -> usize {
                self.design.total_steps()
            }

            /// The driven sources.
            #[getter]
            fn sources(&self) -> Vec<$crate::fdtd_3d::PySourceHandle> {
                self.design.sources()
            }

            /// The probes that `results` needs a sample of after every step.
            #[getter]
            fn probes(&self) -> Vec<$crate::fdtd_3d::PyProbeHandle> {
                self.design.probes()
            }

            /// The value of each source during `step`, for `Simulation.update_sources`.
            fn source_updates(&self, step: usize) -> Vec<($crate::fdtd_3d::PySourceHandle, f32)> {
                self.design.source_updates(step)
            }

            /// Queues `steps` steps with their source updates and probe samples. Releases the GIL,
            /// and blocks while the GPU is too far behind.
            fn step(&self, py: Python<'_>, steps: usize) -> PyResult<()> {
                self.design.step(py, steps)
            }

            /// Queues as many of `max_steps` as fit without blocking, and returns how many.
            fn step_nonblocking(&self, py: Python<'_>, max_steps: usize) -> PyResult<usize> {
                self.design.step_nonblocking(py, max_steps)
            }

            /// Starts reading back the samples that do not fill a batch yet, and returns a ticket
            /// per probe. Full batches from before may still be on their way: call
            /// `ProbeHandle.wait_history` on each of `probes`, or poll `results().complete` at the
            /// end of the run.
            fn flush_probes(
                &self,
                py: Python<'_>,
            ) -> PyResult<Vec<$crate::fdtd_3d::PyProbeTicket>> {
                self.design.flush_probes(py)
            }

            /// Clears the fields and probe histories, ready for step 0.
            fn reset(&self, py: Python<'_>) -> PyResult<()> {
                self.design.reset(py)
            }

            /// The results so far, from the samples that have been read back. Does not wait.
            fn results(&self, py: Python<'_>) -> PyResult<$results> {
                let steps = self.design.current_step(py)?;
                let run = &self.design.run;
                $results::new(py, py.detach(|| ec_fdtd_3d::PulsedRun::results(run, steps)))
            }

            /// Runs the remaining steps, waits for every sample and returns the results. Releases
            /// the GIL.
            fn run(&self, py: Python<'_>) -> PyResult<$results> {
                self.design.finish(py)?;
                self.results(py)
            }

            fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
                let (step, total) = (self.design.current_step(py)?, self.total_steps());
                Ok(format!("{}(step {step} of {total})", $name))
            }
        }

        /// Meshes, bakes and runs a design. `scene` and `mesher` replace those of `config`.
        /// Releases the GIL.
        #[pyfunction]
        #[pyo3(signature = (context, config, *, scene = None, mesher = None))]
        fn simulate(
            py: Python<'_>,
            context: &$crate::gpu::PyGpuContext,
            config: $config,
            scene: Option<$crate::fdtd_3d::PyContinuousScene>,
            mesher: Option<$crate::fdtd_3d::PyMesher>,
        ) -> PyResult<$results> {
            let stream = $crate::gpu::PyGpuStream::new(context.inner.stream(Some($name)));
            $class::new(py, &stream, config, scene, mesher)?.run(py)
        }
    };
}

pub(crate) use pulsed_simulation_class;
