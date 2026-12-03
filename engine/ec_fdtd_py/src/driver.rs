use ec_fdtd_3d::simulation::Simulation;
use pyo3::prelude::*;
use visualiser_ui::{
    driver::{DriverStatus, SimulationDriver},
    ec_fdtd_3d_viewer::GridComponents,
    overlays::{OverlayVisibility, SceneOverlay},
};

use crate::PySimulation;

/// Visualiser driver for `Simulation.run_visualiser(on_step)`.
///
/// Owns the [`Simulation`] while the native visualiser window is open, temporarily moving it back
/// into the caller's `Py<PySimulation>` handle during each `on_step(sim, steps)` invocation so
/// Python code can call every method on the original `Simulation` object without borrow conflicts.
pub struct PyCallbackDriver {
    title: String,
    sim: Option<Simulation>,
    py_sim: Py<PySimulation>,
    on_step: Py<PyAny>,
    is_running: bool,
    suggested_z: usize,
    last_error: Option<String>,
    overlay: SceneOverlay,
    visibility: OverlayVisibility,
}

impl PyCallbackDriver {
    pub fn new(
        title: String,
        sim: Simulation,
        py_sim: Py<PySimulation>,
        on_step: Py<PyAny>,
    ) -> Self {
        let suggested_z = sim.setup().size.z / 2;
        let overlay = SceneOverlay::from_simulation(&sim);
        Self {
            title,
            sim: Some(sim),
            py_sim,
            on_step,
            is_running: false,
            suggested_z,
            last_error: None,
            overlay,
            visibility: OverlayVisibility::default(),
        }
    }

    pub fn into_simulation(mut self) -> Simulation {
        self.sim
            .take()
            .expect("PyCallbackDriver must hold Simulation on exit")
    }

    fn sim(&self) -> &Simulation {
        self.sim
            .as_ref()
            .expect("PyCallbackDriver simulation missing outside callback")
    }

    fn sim_mut(&mut self) -> &mut Simulation {
        self.sim
            .as_mut()
            .expect("PyCallbackDriver simulation missing outside callback")
    }
}

impl SimulationDriver for PyCallbackDriver {
    fn grid_components(&self) -> GridComponents {
        (&self.sim().setup().grid).into()
    }

    fn status(&self) -> DriverStatus {
        let sim = self.sim();
        let setup = sim.setup();
        DriverStatus {
            title: self.title.clone(),
            current_step: sim.current_step(),
            is_running: self.is_running,
            pml_enabled: setup.grid.pml.is_enabled(),
            grid_size: setup.size,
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
        let sim = self
            .sim
            .take()
            .expect("PyCallbackDriver simulation missing before callback");

        let call_result: Result<(), String> = Python::attach(|py| {
            {
                let mut py_ref = self.py_sim.borrow_mut(py);
                py_ref.restore_sim(sim);
            }

            let res = self.on_step.call1(py, (&self.py_sim, steps));

            let returned_sim = {
                let mut py_ref = self.py_sim.borrow_mut(py);
                py_ref.take_sim_unchecked()
            };
            self.sim = Some(returned_sim);

            match res {
                Ok(_) => Ok(()),
                Err(py_err) => Err(py_err.to_string()),
            }
        });

        match call_result {
            Ok(()) => {
                self.sim_mut().flush();
                self.last_error = None;
            }
            Err(err) => {
                self.is_running = false;
                self.last_error = Some(err);
            }
        }
        self.overlay = SceneOverlay::from_simulation(self.sim());
    }

    fn reset(&mut self) {
        self.is_running = false;
        self.last_error = None;
        self.sim_mut().reset_fields();
        self.overlay = SceneOverlay::from_simulation(self.sim());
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
        let sim = self.sim();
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
        false
    }
}
