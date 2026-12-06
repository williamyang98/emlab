use std::time::Duration;

use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
};
use visualise_running::{LaunchOptions, RunningWindow};

use crate::{
    PySimulation,
    offscreen::{PySliceCamera, PyVolumeCamera},
    parse::parse_viewer_kind,
};

/// Non-blocking native 3D/2D visualiser window bound zero-copy to a live `Simulation`.
///
/// Unlike `sim.inspect()` / `sim.run_visualiser()`, `Window` never takes ownership of the
/// simulation or blocks the Python main loop — call `win.poll()` (or `await pump_window_until_closed(win)`)
/// alongside your own stepping loop, `asyncio`, or `FieldStreamer`.
#[pyclass(name = "Window", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyWindow {
    inner: Option<RunningWindow>,
}

impl PyWindow {
    fn win_mut(&mut self) -> PyResult<&mut RunningWindow> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("Window has already been closed"))
    }
}

#[pymethods]
impl PyWindow {
    #[new]
    #[pyo3(signature = (
        sim,
        title = "Python Simulation",
        viewer = "volume",
        window_size = (1280.0, 800.0),
        suggested_z_slice = None
    ))]
    fn new(
        sim: &mut PySimulation,
        title: &str,
        viewer: &str,
        window_size: (f32, f32),
        suggested_z_slice: Option<usize>,
    ) -> PyResult<Self> {
        let viewer_kind = parse_viewer_kind(viewer)?;
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            viewer_kind,
            steps_per_frame: 1,
            suggested_z_slice,
        };
        let ctx = sim.sim().context().clone();
        let win = RunningWindow::open(&ctx, sim.sim_mut(), options)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner: Some(win) })
    }

    #[getter]
    fn is_open(&self) -> bool {
        self.inner.as_ref().is_some_and(RunningWindow::is_open)
    }

    fn set_title(&mut self, title: &str) -> PyResult<()> {
        self.win_mut()?.set_title(title);
        Ok(())
    }

    fn sync(&mut self, sim: &mut PySimulation) -> PyResult<()> {
        self.win_mut()?.sync_from_simulation(sim.sim_mut());
        Ok(())
    }

    fn set_step(&mut self, step: usize) -> PyResult<()> {
        self.win_mut()?.set_step(step);
        Ok(())
    }

    fn set_viewer(&mut self, viewer: &str) -> PyResult<()> {
        let kind = parse_viewer_kind(viewer)?;
        self.win_mut()?.set_viewer_kind(kind);
        Ok(())
    }

    fn set_volume_camera(&mut self, camera: &PyVolumeCamera) -> PyResult<()> {
        self.win_mut()?.set_volume_camera(&camera.inner);
        Ok(())
    }

    fn set_slice_camera(&mut self, camera: &PySliceCamera) -> PyResult<()> {
        self.win_mut()?.set_slice_camera(&camera.inner);
        Ok(())
    }

    #[pyo3(signature = (sim = None, timeout_ms = 0.0, redraw = true))]
    fn poll(
        &mut self,
        mut sim: Option<PyRefMut<'_, PySimulation>>,
        timeout_ms: f64,
        redraw: bool,
    ) -> PyResult<bool> {
        let Some(win) = self.inner.as_mut() else {
            return Ok(false);
        };
        let timeout = Duration::from_secs_f64(timeout_ms.max(0.0) / 1000.0);
        let sim_opt = sim.as_deref_mut().map(PySimulation::sim_mut);
        let still_open = win
            .poll(sim_opt, timeout, redraw)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        if !still_open {
            self.inner = None;
        }
        Ok(still_open)
    }

    fn wait_until_closed(&mut self) -> PyResult<()> {
        if let Some(mut win) = self.inner.take() {
            win.wait_until_closed()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        }
        Ok(())
    }

    fn close(&mut self) {
        if let Some(mut win) = self.inner.take() {
            win.close();
        }
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.close();
    }
}
