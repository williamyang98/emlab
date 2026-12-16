use std::sync::Arc;

use cgmath::Vector3;
use ec_fdtd_3d::FieldData;
use pyo3::prelude::*;
use remote_workbench::visualiser_ui::{
    driver::{SimSource, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
};

use crate::fdtd_3d::PySimulation;

/// Visualiser driver for `em_lab.ui.run_visualiser(sim, on_step)`.
///
/// Holds a detached zero-copy [`FieldData`] for GPU rendering plus a `Py<PySimulation>` reference
/// so Python's `on_step(sim, steps)` callback operates directly on the caller's `Simulation`
/// object without moving ownership out of [`PySimulation`].
pub(crate) struct PyCallbackDriver {
    title: String,
    py_sim: Py<PySimulation>,
    on_step: Py<PyAny>,
    field_data: FieldData,
    grid_size: Vector3<usize>,
    current_step: usize,
    pml_enabled: bool,
    is_running: bool,
    suggested_z: usize,
    last_error: Option<String>,
    overlay: SceneOverlay,
    /// The declared scene and mesh, for the 3D scene's geometry layers and the Geometry tab.
    geometry: Option<Arc<SceneGeometry>>,
}

impl PyCallbackDriver {
    pub(crate) fn new(
        py: Python<'_>,
        title: String,
        py_sim: Py<PySimulation>,
        on_step: Py<PyAny>,
    ) -> Self {
        let (field_data, grid_size, current_step, pml_enabled, overlay) = {
            let mut sim_ref = py_sim.borrow_mut(py);
            let sim = sim_ref.sim_mut();
            sim.flush();
            (
                sim.field_data(),
                sim.size(),
                sim.current_step(),
                sim.pml().is_enabled(),
                SceneOverlay::from_simulation(sim),
            )
        };
        let suggested_z = grid_size.z / 2;
        Self {
            title,
            py_sim,
            on_step,
            field_data,
            grid_size,
            current_step,
            pml_enabled,
            is_running: false,
            suggested_z,
            last_error: None,
            overlay,
            geometry: None,
        }
    }

    /// Attaches the declared scene and the mesh the simulation was baked from. Fails when the
    /// mesh is not this grid.
    pub(crate) fn with_scene_geometry(mut self, geometry: Arc<SceneGeometry>) -> Result<Self, String> {
        geometry.check_matches(&self.field_data)?;
        self.geometry = Some(geometry);
        Ok(self)
    }

    fn refresh_cached_state(&mut self, py: Python<'_>) {
        let mut sim_ref = self.py_sim.borrow_mut(py);
        let sim = sim_ref.sim_mut();
        sim.flush();
        self.field_data = sim.field_data();
        self.grid_size = sim.size();
        self.current_step = sim.current_step();
        self.pml_enabled = sim.pml().is_enabled();
        self.overlay = SceneOverlay::from_simulation(sim);
    }
}

impl SimSource for PyCallbackDriver {
    fn field_data(&self) -> FieldData {
        self.field_data.clone()
    }

    fn status(&self) -> SourceStatus {
        SourceStatus {
            title: self.title.clone(),
            current_step: self.current_step,
            is_running: self.is_running,
            pml_enabled: self.pml_enabled,
            grid_size: self.grid_size,
            can_step: true,
            can_reset: true,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.suggested_z
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        Some(&self.overlay)
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        self.geometry.clone()
    }

    fn set_running(&mut self, running: bool) {
        if running {
            self.last_error = None;
        }
        self.is_running = running;
    }

    fn step(&mut self, steps: usize) {
        if steps == 0 {
            return;
        }
        let call_result: Result<(), String> = Python::attach(|py| {
            let res = self.on_step.call1(py, (&self.py_sim, steps));
            self.refresh_cached_state(py);
            match res {
                Ok(_) => Ok(()),
                Err(py_err) => Err(py_err.to_string()),
            }
        });

        match call_result {
            Ok(()) => {
                self.last_error = None;
            }
            Err(err) => {
                self.is_running = false;
                self.last_error = Some(err);
            }
        }
    }

    fn reset(&mut self) {
        self.is_running = false;
        self.last_error = None;
        Python::attach(|py| {
            {
                let mut sim_ref = self.py_sim.borrow_mut(py);
                sim_ref.sim_mut().reset_fields();
            }
            self.refresh_cached_state(py);
        });
    }
}

impl WorkbenchPage for PyCallbackDriver {}
