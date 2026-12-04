//! Script-owned zero-copy running-simulation visualiser window (`ec_fdtd.Window`) backed by
//! `visualise_running::RunningWindow`, plus non-blocking `PendingProbeReadback` bindings for
//! synchronous and `asyncio` Python applications.

use std::time::Duration;

use ec_fdtd_3d::probes::PendingProbeReadback;
use numpy::{IntoPyArray, PyArray2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use visualise_running::{LaunchOptions, RunningWindow};
use visualiser_ui::{
    overlays::OverlayHighlight,
    plot_panel::{
        UiInfoRow, UiMetricCheck, UiMetricStatus, UiPlotData, UiPlotSeries, UiReport,
    },
};

use crate::{
    PySimulation, await_via_helper, invoke_py_callback,
    offscreen::{PySliceCamera, PyVolumeCamera},
    parse::{extract_array1_f32, parse_viewer_kind},
};

/// Non-blocking in-flight GPU probe readback started by `Simulation.begin_read_probes()`.
///
/// Poll `try_take()` from a simulation loop, await directly in `asyncio` (`await pending`), or
/// call `wait()` (which releases the GIL) when you need the result immediately.
#[pyclass(name = "ProbeReadback")]
pub struct PyProbeReadback {
    pending: Option<PendingProbeReadback>,
}

impl PyProbeReadback {
    pub(crate) fn new(pending: PendingProbeReadback) -> Self {
        Self {
            pending: Some(pending),
        }
    }
}

#[pymethods]
impl PyProbeReadback {
    #[getter]
    fn is_consumed(&self) -> bool {
        self.pending
            .as_ref()
            .is_none_or(PendingProbeReadback::is_consumed)
    }

    /// Polls the GPU non-blockingly and returns the `(num_samples, num_probes)` `float32` array
    /// once ready, or `None` if the GPU copy/map is still in flight (or already consumed).
    fn try_take<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let Some(pending) = self.pending.as_mut() else {
            return Ok(None);
        };
        let Some(data) = pending
            .try_take()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        else {
            return Ok(None);
        };
        self.pending = None;
        Ok(Some(data.into_pyarray(py)))
    }

    /// Registers a one-shot callback invoked when the GPU readback completes (or immediately if
    /// already ready). Designed for `loop.call_soon_threadsafe(...)` in `asyncio`.
    fn on_ready(&self, callback: Py<PyAny>) {
        match self.pending.as_ref() {
            Some(pending) => {
                pending.on_ready(move || invoke_py_callback(callback));
            }
            None => invoke_py_callback(callback),
        }
    }

    fn __await__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        await_via_helper(slf.py(), slf.as_any(), "_await_readback")
    }

    /// Releases the GIL and waits until the GPU probe readback completes.
    fn wait<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let pending = self.pending.take().ok_or_else(|| {
            PyRuntimeError::new_err("ProbeReadback has already been consumed")
        })?;
        let data = py
            .detach(move || pending.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(data.into_pyarray(py))
    }
}

fn parse_metric_status(obj: &Bound<'_, PyAny>) -> PyResult<UiMetricStatus> {
    if let Ok(passed) = obj.extract::<bool>() {
        return Ok(if passed {
            UiMetricStatus::Pass
        } else {
            UiMetricStatus::Fail
        });
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "pass" | "passed" | "ok" => Ok(UiMetricStatus::Pass),
            "fail" | "failed" | "error" => Ok(UiMetricStatus::Fail),
            "pending" | "wait" | "running" => Ok(UiMetricStatus::Pending),
            other => Err(PyValueError::new_err(format!(
                "Invalid metric status '{other}'; expected bool or 'pass'/'fail'/'pending'"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "Metric status must be a bool or 'pass'/'fail'/'pending'",
    ))
}

fn parse_report_parts(
    summary: Option<&str>,
    info: Option<&Bound<'_, PyAny>>,
    metrics: Option<&Bound<'_, PyAny>>,
    plots: Option<&Bound<'_, PyAny>>,
) -> PyResult<UiReport> {
    let mut info_rows = Vec::new();
    if let Some(info_obj) = info
        && !info_obj.is_none()
    {
        for item in info_obj.try_iter()? {
            let pair = item?;
            let (label, value): (String, String) = pair.extract()?;
            info_rows.push(UiInfoRow { label, value });
        }
    }

    let mut metric_rows = Vec::new();
    if let Some(metrics_obj) = metrics
        && !metrics_obj.is_none()
    {
        for item in metrics_obj.try_iter()? {
            let row = item?;
            let (name, measured, expected, error, status_obj): (
                String,
                String,
                String,
                String,
                Bound<'_, PyAny>,
            ) = row.extract()?;
            let status = parse_metric_status(&status_obj)?;
            metric_rows.push(UiMetricCheck {
                name,
                measured,
                expected,
                error,
                status,
            });
        }
    }

    let mut plot_rows = Vec::new();
    if let Some(plots_obj) = plots
        && !plots_obj.is_none()
    {
        for item in plots_obj.try_iter()? {
            let p = item?;
            let (title, x_label, y_label, series_obj): (
                String,
                String,
                String,
                Bound<'_, PyAny>,
            ) = p.extract()?;
            let mut series = Vec::new();
            for s_item in series_obj.try_iter()? {
                let s_entry = s_item?;
                let len = s_entry.len()?;
                let (s_name, x_any, y_any, dashed): (
                    String,
                    Bound<'_, PyAny>,
                    Bound<'_, PyAny>,
                    bool,
                ) = if len == 3 {
                    let (n, x, y): (String, Bound<'_, PyAny>, Bound<'_, PyAny>) =
                        s_entry.extract()?;
                    (n, x, y, false)
                } else if len == 4 {
                    s_entry.extract()?
                } else {
                    return Err(PyValueError::new_err(
                        "Plot series must be (name, x, y) or (name, x, y, dashed)",
                    ));
                };
                let xs = extract_array1_f32(&x_any)?;
                let ys = extract_array1_f32(&y_any)?;
                if xs.len() != ys.len() {
                    return Err(PyValueError::new_err(format!(
                        "Plot series '{s_name}' x length ({}) != y length ({})",
                        xs.len(),
                        ys.len()
                    )));
                }
                let points: Vec<[f64; 2]> = xs
                    .iter()
                    .zip(ys.iter())
                    .map(|(&x, &y)| [x as f64, y as f64])
                    .collect();
                series.push(UiPlotSeries {
                    name: s_name,
                    points,
                    dashed,
                });
            }
            plot_rows.push(UiPlotData {
                title,
                x_label,
                y_label,
                series,
            });
        }
    }

    Ok(UiReport {
        summary: summary.unwrap_or_default().to_owned(),
        info: info_rows,
        metrics: metric_rows,
        plots: plot_rows,
    })
}

/// Non-blocking, script-owned native GPU visualiser window dedicated to a live running simulation
/// (`visualise_running`).
///
/// Shares GPU buffers zero-copy with any `Simulation` created on the same `WgpuContext` without
/// taking ownership of `Simulation`. Automatically displays the simulation setup, current step
/// and physical time, and interactive 3D/2D overlays for field probes (location + box extent),
/// current sources, PEC sheets, lumped RLC elements, and CPML boundaries.
#[pyclass(unsendable, name = "Window")]
pub struct PyWindow {
    inner: Option<RunningWindow>,
}

#[pymethods]
impl PyWindow {
    #[new]
    #[pyo3(signature = (
        sim,
        title = "EC-FDTD 3D Running Visualiser",
        viewer = "volume",
        window_size = (1440.0, 900.0),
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
        let ctx = sim.gpu_context().clone();
        let s = sim.sim_mut();
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            viewer_kind,
            steps_per_frame: 16,
            suggested_z_slice,
        };
        let win = RunningWindow::open(&ctx, s, options)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner: Some(win) })
    }

    #[getter]
    fn is_open(&self) -> bool {
        self.inner.as_ref().is_some_and(RunningWindow::is_open)
    }

    /// Synchronizes step count, setup metadata, and 3D/2D probe/source/PEC/lumped overlays from `sim`.
    fn sync_setup(&mut self, sim: &mut PySimulation) {
        let s = sim.sim_mut();
        if let Some(win) = self.inner.as_mut() {
            win.sync_from_simulation(s);
        }
    }

    /// Swaps the active GPU simulation displayed by the 3D/2D viewers zero-copy inside the same window.
    #[pyo3(signature = (sim, title = None, suggested_z_slice = None))]
    fn set_simulation(
        &mut self,
        sim: &mut PySimulation,
        title: Option<&str>,
        suggested_z_slice: Option<usize>,
    ) {
        let s = sim.sim_mut();
        if let Some(win) = self.inner.as_mut() {
            win.set_simulation(s, title.map(str::to_owned), suggested_z_slice);
        }
    }

    fn set_title(&mut self, title: &str) {
        if let Some(win) = self.inner.as_mut() {
            win.set_title(title);
        }
    }

    fn set_step(&mut self, step: usize) {
        if let Some(win) = self.inner.as_mut() {
            win.set_step(step);
        }
    }

    fn set_viewer(&mut self, viewer: &str) -> PyResult<()> {
        let kind = parse_viewer_kind(viewer)?;
        if let Some(win) = self.inner.as_mut() {
            win.set_viewer_kind(kind);
        }
        Ok(())
    }

    /// Applies a programmable `VolumeCamera` configuration directly to the live 3D viewer.
    fn set_volume_camera(&mut self, camera: &PyVolumeCamera) {
        if let Some(win) = self.inner.as_mut() {
            win.set_volume_camera(&camera.inner);
        }
    }

    /// Applies a programmable `SliceCamera` configuration directly to the live 2D slice viewer.
    fn set_slice_camera(&mut self, camera: &PySliceCamera) {
        if let Some(win) = self.inner.as_mut() {
            win.set_slice_camera(&camera.inner);
        }
    }

    /// Configures which 3D/2D setup overlays are drawn on top of the live GPU fields.
    #[pyo3(signature = (
        probes = None,
        sources = None,
        pec_sheets = None,
        lumped_elements = None,
        pml_bounds = None,
        labels = None,
    ))]
    fn set_overlays(
        &mut self,
        probes: Option<bool>,
        sources: Option<bool>,
        pec_sheets: Option<bool>,
        lumped_elements: Option<bool>,
        pml_bounds: Option<bool>,
        labels: Option<bool>,
    ) {
        if let Some(win) = self.inner.as_mut() {
            let mut vis = win.overlay_visibility();
            if let Some(v) = probes {
                vis.probes = v;
            }
            if let Some(v) = sources {
                vis.sources = v;
            }
            if let Some(v) = pec_sheets {
                vis.pec_sheets = v;
            }
            if let Some(v) = lumped_elements {
                vis.lumped_elements = v;
            }
            if let Some(v) = pml_bounds {
                vis.pml_bounds = v;
            }
            if let Some(v) = labels {
                vis.labels = v;
            }
            win.set_overlay_visibility(vis);
        }
    }

    /// Highlights one field probe bounding box by its probe index (or `None` to clear highlight).
    #[pyo3(signature = (probe_id = None))]
    fn highlight_probe(&mut self, probe_id: Option<usize>) {
        if let Some(win) = self.inner.as_mut() {
            let mut vis = win.overlay_visibility();
            vis.highlighted = probe_id.map(OverlayHighlight::Probe);
            win.set_overlay_visibility(vis);
        }
    }

    /// Highlights one overlay bounding box (`kind`: `'probe'`, `'source'`, `'pec'`, or `'lumped'`),
    /// or clears the highlight when `kind` or `index` is `None`.
    #[pyo3(signature = (kind = None, index = None))]
    fn highlight_overlay(&mut self, kind: Option<&str>, index: Option<usize>) -> PyResult<()> {
        let target = match (kind, index) {
            (Some(k), Some(i)) => Some(match k.trim().to_ascii_lowercase().as_str() {
                "probe" | "probes" => OverlayHighlight::Probe(i),
                "source" | "sources" | "current_source" => OverlayHighlight::Source(i),
                "pec" | "pec_sheet" | "pec_sheets" => OverlayHighlight::PecSheet(i),
                "lumped" | "lumped_element" | "lumped_elements" | "rlc" => {
                    OverlayHighlight::Lumped(i)
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Invalid overlay kind '{other}'; expected 'probe', 'source', 'pec', or 'lumped'"
                    )));
                }
            }),
            (None, None) | (None, Some(_)) | (Some(_), None) => None,
        };
        if let Some(win) = self.inner.as_mut() {
            let mut vis = win.overlay_visibility();
            vis.highlighted = target;
            win.set_overlay_visibility(vis);
        }
        Ok(())
    }

    /// Pushes optional user diagnostics and live `egui_plot` curves to the window.
    #[pyo3(signature = (summary = "", info = None, metrics = None, plots = None))]
    fn set_report(
        &mut self,
        summary: &str,
        info: Option<&Bound<'_, PyAny>>,
        metrics: Option<&Bound<'_, PyAny>>,
        plots: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let report = parse_report_parts(Some(summary), info, metrics, plots)?;
        if let Some(win) = self.inner.as_mut() {
            win.set_report(report);
        }
        Ok(())
    }

    /// Clears any user-supplied diagnostics/plots and hides the bottom plot panel.
    fn clear_report(&mut self) {
        if let Some(win) = self.inner.as_mut() {
            win.clear_report();
        }
    }

    /// Pumps OS/GUI events and optionally renders one frame, returning `True` while open.
    ///
    /// Pass `timeout_ms=0.0` (default) for non-blocking polling from scripts or `asyncio` loops.
    /// If `sim` is supplied, flushes pending GPU commands and synchronizes step count and setup/probe overlays.
    #[pyo3(signature = (sim = None, timeout_ms = 0.0, redraw = true))]
    fn poll(
        &mut self,
        mut sim: Option<PyRefMut<'_, PySimulation>>,
        timeout_ms: f64,
        redraw: bool,
    ) -> PyResult<bool> {
        if !timeout_ms.is_finite() || timeout_ms < 0.0 {
            return Err(PyValueError::new_err(
                "timeout_ms must be finite and >= 0.0",
            ));
        }
        let Some(win) = self.inner.as_mut() else {
            return Ok(false);
        };
        let sim_mut = sim.as_deref_mut().map(PySimulation::sim_mut);
        let open = win
            .poll(sim_mut, Duration::from_secs_f64(timeout_ms * 1e-3), redraw)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        if !open {
            self.inner = None;
        }
        Ok(open)
    }

    /// Keeps pumping the window interactively at ~60 FPS until the user closes it.
    fn wait_until_closed(&mut self) -> PyResult<()> {
        if let Some(win) = self.inner.as_mut() {
            win.wait_until_closed()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        }
        self.inner = None;
        Ok(())
    }

    /// Closes the native window immediately.
    fn close(&mut self) {
        if let Some(mut win) = self.inner.take() {
            win.close();
        }
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (_exc_type = None, _exc_val = None, _exc_tb = None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.close();
    }
}
