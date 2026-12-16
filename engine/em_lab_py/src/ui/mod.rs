//! `em_lab.ui`: offscreen renderers and the native workbench window. Built only with the `ui`
//! feature, so a headless build carries no `egui` or `winit`.

mod driver;
mod renderers;
mod window;

use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyAny,
};
use remote_workbench::LaunchOptions;

use crate::{
    fdtd_3d::{PySimulation, extract_field_data_and_stream},
    gpu::PyGpuStream,
};
use driver::PyCallbackDriver;
use renderers::{
    PyCamera3D, PyImageReadback, PyLobeRenderer, PyOverlayRenderer, PyRenderTarget,
    PySliceRenderer, PyVolumeRenderer, render_field_data_to_target,
};
use window::{PyGeometry, PyWindow, scene_geometry};

/// Renders the live GPU fields of `source` into `target` (100% GPU, no CPU readback). `source` is
/// a `Simulation`, rendered on its own stream unless `stream` is given, or a `FieldData`, which
/// needs `stream`. Chain `target.read_to_cpu(stream)` to copy the image back to CPU.
#[pyfunction]
#[pyo3(signature = (source, renderer, target, stream = None))]
fn render(
    source: &Bound<'_, PyAny>,
    renderer: &Bound<'_, PyAny>,
    target: &PyRenderTarget,
    stream: Option<&PyGpuStream>,
) -> PyResult<()> {
    let (field_data, stream) = extract_field_data_and_stream(source, stream)?;
    render_field_data_to_target(&field_data, &stream, renderer, target)
}

/// Opens the workbench on `sim` zero-copy and blocks until it is closed. Start, Step and Reset
/// step it with its sources held constant, or are disabled when `read_only`.
/// `geometry=(scene, discrete, report)` fills the Geometry tab and the 3D scene's geometry layers,
/// as for `Window`.
#[pyfunction]
#[pyo3(signature = (
    sim,
    title = "Python Simulation",
    read_only = false,
    steps_per_frame = 16,
    window_size = (1280.0, 800.0),
    geometry = None
))]
fn inspect(
    py: Python<'_>,
    sim: &mut PySimulation,
    title: &str,
    read_only: bool,
    steps_per_frame: usize,
    window_size: (f32, f32),
    geometry: Option<PyGeometry<'_>>,
) -> PyResult<()> {
    let geometry = geometry.as_ref().map(|g| scene_geometry(py, g));
    let options = LaunchOptions {
        window_title: title.to_owned(),
        initial_size: Some([window_size.0, window_size.1]),
        steps_per_frame,
        suggested_z_slice: None,
    };
    let ctx = sim.sim().context().clone();
    let sim = sim.sim_mut();
    py.detach(|| {
        if read_only {
            let fd = sim.field_data();
            remote_workbench::inspect_field_data(&ctx, fd, title, geometry, options)
        } else {
            remote_workbench::inspect_simulation(&ctx, sim, title, false, geometry, options)
        }
    })
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Opens the workbench on `sim` and blocks until it is closed, calling `on_step(sim, steps)`
/// whenever Start or Step advances it; an exception pauses playback and is shown in the toolbar.
/// `geometry` as for `inspect`.
#[pyfunction]
#[pyo3(signature = (
    sim,
    on_step,
    title = "Python Simulation",
    steps_per_frame = 16,
    window_size = (1280.0, 800.0),
    geometry = None
))]
fn run_visualiser(
    sim: &Bound<'_, PySimulation>,
    on_step: Py<PyAny>,
    title: &str,
    steps_per_frame: usize,
    window_size: (f32, f32),
    geometry: Option<PyGeometry<'_>>,
) -> PyResult<()> {
    let py = sim.py();
    let options = LaunchOptions {
        window_title: title.to_owned(),
        initial_size: Some([window_size.0, window_size.1]),
        steps_per_frame,
        suggested_z_slice: None,
    };
    let ctx = sim.borrow().sim().context().clone();
    let mut driver = PyCallbackDriver::new(py, title.to_owned(), sim.clone().unbind(), on_step);
    if let Some(g) = &geometry {
        driver = driver
            .with_scene_geometry(scene_geometry(py, g))
            .map_err(PyValueError::new_err)?;
    }
    // The driver takes the GIL back for each `on_step`; other Python threads run in between.
    py.detach(move || remote_workbench::launch_driver(&ctx, driver, options).map(|_| ()))
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCamera3D>()?;
    m.add_class::<PyVolumeRenderer>()?;
    m.add_class::<PySliceRenderer>()?;
    m.add_class::<PyLobeRenderer>()?;
    m.add_class::<PyOverlayRenderer>()?;
    m.add_class::<PyRenderTarget>()?;
    m.add_class::<PyImageReadback>()?;
    m.add_class::<PyWindow>()?;
    m.add_function(wrap_pyfunction!(render, m)?)?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    m.add_function(wrap_pyfunction!(run_visualiser, m)?)?;
    Ok(())
}
