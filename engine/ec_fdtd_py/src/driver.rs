use cgmath::Vector3;
use ec_fdtd_3d::grid::FieldView;
use pyo3::prelude::*;
use visualiser_ui::{
    driver::{DriverStatus, SimulationDriver},
    ec_fdtd_3d_viewer::GridComponents,
    overlays::{OverlayVisibility, SceneOverlay},
};

use crate::PySimulation;

/// Visualiser driver for `Simulation.run_visualiser(on_step)`.
///
/// Holds a detached zero-copy [`FieldView`] for GPU rendering plus a `Py<PySimulation>` reference
/// so Python's `on_step(sim, steps)` callback operates directly on the caller's `Simulation`
/// object without moving ownership out of [`PySimulation`].
pub struct PyCallbackDriver {
    title: String,
    py_sim: Py<PySimulation>,
    on_step: Py<PyAny>,
    field_view: FieldView,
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
    pub fn new(
        py: Python<'_>,
        title: String,
        py_sim: Py<PySimulation>,
        on_step: Py<PyAny>,
    ) -> Self {
        let (field_view, grid_size, current_step, pml_enabled, overlay) = {
            let mut sim_ref = py_sim.borrow_mut(py);
            let sim = sim_ref.sim_mut();
            sim.flush();
            let setup = sim.setup();
            (
                sim.field_view(),
                setup.size,
                sim.current_step(),
                setup.grid.pml.is_enabled(),
                SceneOverlay::from_simulation(sim),
            )
        };
        let suggested_z = grid_size.z / 2;
        Self {
            title,
            py_sim,
            on_step,
            field_view,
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
        let setup = sim.setup();
        self.field_view = sim.field_view();
        self.grid_size = setup.size;
        self.current_step = sim.current_step();
        self.pml_enabled = setup.grid.pml.is_enabled();
        self.overlay = SceneOverlay::from_simulation(sim);
    }
}

impl SimulationDriver for PyCallbackDriver {
    fn grid_components(&self) -> GridComponents {
        self.field_view.clone()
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

    fn render_menu_items(&mut self, ui: &mut egui::Ui, show_side_panel: &mut bool) {
        ui.menu_button("Simulation", |ui| {
            ui.checkbox(show_side_panel, "Show Simulation Info Panel");
        });
    }

    fn render_side_panel(&mut self, ui: &mut egui::Ui) -> bool {
        Python::attach(|py| {
            let sim_ref = self.py_sim.borrow(py);
            let sim = sim_ref.sim();
            let setup = sim.setup();
            let grid = &setup.grid;
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading(&self.title);
                ui.separator();

                egui::Grid::new("py_sim_info_grid")
                    .num_columns(2)
                    .spacing([8.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("Grid size:");
                        ui.label(format!(
                            "{} × {} × {}",
                            setup.size.x, setup.size.y, setup.size.z
                        ));
                        ui.end_row();

                        ui.label("Timestep dt:");
                        ui.label(format!("{:.4e} s", grid.dt));
                        ui.end_row();

                        ui.label("Current step:");
                        ui.label(format!("{}", sim.current_step()));
                        ui.end_row();
                    });

                ui.add_space(8.0);
                ui.strong(format!("Sources ({})", setup.sources.len()));
                for (idx, src) in setup.sources.iter().enumerate() {
                    let c = src.cpu;
                    ui.label(format!(
                        "#{idx}: {:?} @ ({},{},{}) size ({},{},{}) I={:.3e}",
                        c.direction,
                        c.offset.x,
                        c.offset.y,
                        c.offset.z,
                        c.size.x,
                        c.size.y,
                        c.size.z,
                        c.value
                    ));
                }

                ui.add_space(8.0);
                let probes = sim.probes();
                ui.strong(format!(
                    "Probes ({} · {} samples)",
                    probes.len(),
                    probes.recorded_samples()
                ));
                for (idx, spec) in probes.specs().iter().enumerate() {
                    ui.label(format!(
                        "#{idx}: {} ({:?}, {:?})",
                        spec.label, spec.field, spec.reduction
                    ));
                }
            });
        });
        false
    }
}
