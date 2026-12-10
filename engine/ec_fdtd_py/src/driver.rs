use cgmath::Vector3;
use ec_fdtd_3d::FieldData;
use pyo3::prelude::*;
use visualise_running::visualiser_ui::{
    driver::{DriverStatus, SimulationDriver},
    overlays::{OverlayVisibility, SceneOverlay},
    ui::{self, Actions},
};

use crate::PySimulation;

/// Visualiser driver for `Simulation.run_visualiser(on_step)`.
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
    visibility: OverlayVisibility,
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
            visibility: OverlayVisibility::default(),
        }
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

impl SimulationDriver for PyCallbackDriver {
    fn field_data(&self) -> FieldData {
        self.field_data.clone()
    }

    fn status(&self) -> DriverStatus {
        DriverStatus {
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

    fn overlay_visibility(&self) -> Option<OverlayVisibility> {
        Some(self.visibility)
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

    fn has_side_panel(&self) -> bool {
        true
    }

    fn side_panel_title(&self) -> &str {
        "Simulation Info"
    }

    fn render_menu_items(&mut self, ui: &mut egui::Ui, _actions: &mut Actions) {
        ui::overlay_menu(ui, &mut self.visibility);
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui, _actions: &mut Actions) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading(&self.title);
            ui.separator();
            ui.strong("Simulation Setup");
            ui::sim_setup_grid(ui, "py_sim:setup_grid", &self.overlay, self.current_step);

            ui.add_space(6.0);
            ui.separator();
            ui.strong("3D / 2D Overlays & Elements");
            ui::overlay_inspector(ui, "py_sim", &self.overlay, &mut self.visibility);
        });
    }
}
