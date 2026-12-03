//! Script-owned zero-copy native visualiser window (`ec_fdtd.Window`) and non-blocking
//! `PendingProbeReadback` bindings for synchronous and `asyncio` Python applications.

use std::time::Duration;

use ec_fdtd_3d::probes::PendingProbeReadback;
use ec_fdtd_scenarios::report::{InfoRow, MetricCheck, MetricStatus, PlotData, PlotSeries, ScenarioReport};
use gpu_common::WgpuContext;
use numpy::{IntoPyArray, PyArray2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use visualiser::{LaunchOptions, PumpWindow};
use visualiser_ui::{
    ec_fdtd_3d_viewer::GridComponents,
    scripted_driver::{ScriptedDriver, ScriptedItemStatus, ScriptedSuiteItem},
};

use crate::{
    PySimulation,
    offscreen::{PySliceCamera, PyVolumeCamera},
    parse::{extract_array1_f32, parse_viewer_kind},
};

/// Non-blocking in-flight GPU probe readback started by `Simulation.begin_read_probes()`.
///
/// Poll `try_take()` from a simulation loop or `asyncio` coroutine without stalling the GPU or
/// blocking the Python event loop, or call `wait()` (which releases the GIL) when you need the
/// result immediately.
#[pyclass(name = "PendingProbeReadback")]
pub struct PyPendingProbeReadback {
    device: wgpu::Device,
    pending: Option<PendingProbeReadback>,
}

impl PyPendingProbeReadback {
    pub(crate) fn new(device: wgpu::Device, pending: PendingProbeReadback) -> Self {
        Self {
            device,
            pending: Some(pending),
        }
    }
}

#[pymethods]
impl PyPendingProbeReadback {
    #[getter]
    fn is_consumed(&self) -> bool {
        self.pending.is_none()
    }

    /// Polls the GPU non-blockingly and returns the `(num_samples, num_probes)` `float32` array
    /// once ready, or `None` if the GPU copy/map is still in flight (or already consumed).
    fn try_take<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f32>>> {
        let pending = self.pending.as_ref()?;
        let data = pending.try_take(&self.device)?;
        self.pending = None;
        Some(data.into_pyarray(py))
    }

    /// Releases the GIL and waits until the GPU probe readback completes.
    fn wait<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let pending = self.pending.take().ok_or_else(|| {
            PyRuntimeError::new_err("PendingProbeReadback has already been consumed")
        })?;
        let device = self.device.clone();
        let data = py.detach(move || pending.wait_and_take(&device));
        Ok(data.into_pyarray(py))
    }
}

fn parse_metric_status(obj: &Bound<'_, PyAny>) -> PyResult<MetricStatus> {
    if let Ok(passed) = obj.extract::<bool>() {
        return Ok(if passed {
            MetricStatus::Pass
        } else {
            MetricStatus::Fail
        });
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "pass" | "passed" | "ok" => Ok(MetricStatus::Pass),
            "fail" | "failed" | "error" => Ok(MetricStatus::Fail),
            "pending" | "wait" | "running" => Ok(MetricStatus::Pending),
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
) -> PyResult<ScenarioReport> {
    let mut info_rows = Vec::new();
    if let Some(info_obj) = info
        && !info_obj.is_none()
    {
        for item in info_obj.try_iter()? {
            let pair = item?;
            let (label, value): (String, String) = pair.extract()?;
            info_rows.push(InfoRow::new(label, value));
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
            metric_rows.push(MetricCheck {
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
                series.push(if dashed {
                    PlotSeries::dashed(s_name, points)
                } else {
                    PlotSeries::solid(s_name, points)
                });
            }
            plot_rows.push(PlotData {
                title,
                x_label,
                y_label,
                series,
            });
        }
    }

    Ok(ScenarioReport {
        summary: summary.unwrap_or_default().to_owned(),
        info: info_rows,
        metrics: metric_rows,
        plots: plot_rows,
    })
}

fn parse_report_dict(dict: &Bound<'_, PyDict>) -> PyResult<ScenarioReport> {
    let summary: Option<String> = dict
        .get_item("summary")?
        .and_then(|v| if v.is_none() { None } else { Some(v) })
        .map(|v| v.extract())
        .transpose()?;
    let info = dict.get_item("info")?;
    let metrics = dict.get_item("metrics")?;
    let plots = dict.get_item("plots")?;
    parse_report_parts(
        summary.as_deref(),
        info.as_ref(),
        metrics.as_ref(),
        plots.as_ref(),
    )
}

fn extract_sim_snapshot(
    sim: &mut PySimulation,
    suggested_z_slice: Option<usize>,
) -> PyResult<(WgpuContext, GridComponents, bool, usize, usize)> {
    let ctx = sim.wgpu_context().clone();
    let s = sim.sim_mut()?;
    s.flush();
    let setup = s.setup();
    let components: GridComponents = (&setup.grid).into();
    let pml_enabled = setup.grid.pml.is_enabled();
    let z = suggested_z_slice.unwrap_or(setup.size.z / 2);
    let step = s.current_step();
    Ok((ctx, components, pml_enabled, z, step))
}

/// Non-blocking, script-owned native GPU visualiser window.
///
/// Shares GPU buffers zero-copy with any `Simulation` created on the same `WgpuContext` without
/// taking ownership of the `Simulation`, so Python scripts (synchronous or `asyncio`) remain free
/// to step simulations, swap between multiple tests in the same window, and push live pass/fail
/// metrics, suite summaries, and `egui_plot` curves.
#[pyclass(unsendable, name = "Window")]
pub struct PyWindow {
    inner: Option<PumpWindow<ScriptedDriver>>,
}

#[pymethods]
impl PyWindow {
    #[new]
    #[pyo3(signature = (
        sim,
        title = "EC-FDTD 3D Visualiser",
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
        let (ctx, components, pml_enabled, z, step) =
            extract_sim_snapshot(sim, suggested_z_slice)?;
        let driver = ScriptedDriver::new(title, components, pml_enabled, z, step);
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            viewer_kind,
            steps_per_frame: 16,
        };
        let win = PumpWindow::open(&ctx, driver, options)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner: Some(win) })
    }

    #[getter]
    fn is_open(&self) -> bool {
        self.inner.as_ref().is_some_and(PumpWindow::is_open)
    }

    /// Swaps the active GPU grid displayed by the 3D/2D viewers zero-copy inside the same window.
    #[pyo3(signature = (sim, title = None, suggested_z_slice = None))]
    fn set_simulation(
        &mut self,
        sim: &mut PySimulation,
        title: Option<&str>,
        suggested_z_slice: Option<usize>,
    ) -> PyResult<()> {
        let (_, components, pml_enabled, z, step) =
            extract_sim_snapshot(sim, suggested_z_slice)?;
        if let Some(win) = self.inner.as_mut() {
            win.with_driver_mut(|d| {
                d.set_simulation_view(
                    components,
                    title.map(str::to_owned),
                    pml_enabled,
                    Some(z),
                    step,
                );
            });
            if let Some(t) = title {
                win.set_window_title(t);
            }
        }
        Ok(())
    }

    fn set_title(&mut self, title: &str) {
        if let Some(win) = self.inner.as_mut() {
            win.with_driver_mut(|d| d.set_title(title));
            win.set_window_title(title);
        }
    }

    fn set_step(&mut self, step: usize) {
        if let Some(win) = self.inner.as_mut() {
            win.with_driver_mut(|d| d.set_step(step));
        }
    }

    fn set_viewer(&mut self, viewer: &str) -> PyResult<()> {
        let kind = parse_viewer_kind(viewer)?;
        if let Some(win) = self.inner.as_mut() {
            win.with_ui_mut(|ui| ui.set_viewer_kind(kind));
        }
        Ok(())
    }

    /// Applies a programmable `VolumeCamera` configuration directly to the live 3D viewer.
    fn set_volume_camera(&mut self, camera: &PyVolumeCamera) {
        if let Some(win) = self.inner.as_mut() {
            win.with_ui_mut(|ui| ui.volume_viewer_mut().apply_camera_config(&camera.inner));
        }
    }

    /// Applies a programmable `SliceCamera` configuration directly to the live 2D slice viewer.
    fn set_slice_camera(&mut self, camera: &PySliceCamera) {
        if let Some(win) = self.inner.as_mut() {
            win.with_ui_mut(|ui| ui.grid_viewer_mut().apply_camera_config(&camera.inner));
        }
    }

    /// Updates the side-panel metrics/info and bottom-panel `egui_plot` charts.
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
            win.with_driver_mut(|d| d.set_report(report));
        }
        Ok(())
    }

    /// Updates the Suite Overview list shown in the side panel.
    ///
    /// Each entry is a dict with keys:
    /// - `name: str` (required)
    /// - `status: str` (`"not_run"`, `"running"`, `"passed"`, `"failed"`)
    /// - `summary: str` (optional)
    /// - `report: dict` (optional; keys `summary`, `info`, `metrics`, `plots`)
    /// - `sim: Simulation` (optional; enables clicking the test card to inspect its 3D/2D field)
    /// - `suggested_z_slice: int` (optional)
    /// - `step: int` (optional)
    fn set_suite_items(&mut self, items: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut parsed = Vec::new();
        for entry in items.try_iter()? {
            let obj = entry?;
            let dict = obj.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err("Each suite item must be a dict")
            })?;
            let name: String = dict
                .get_item("name")?
                .ok_or_else(|| PyValueError::new_err("Suite item missing required key 'name'"))?
                .extract()?;
            let status_str: String = dict
                .get_item("status")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_else(|| "not_run".to_owned());
            let status = ScriptedItemStatus::parse(&status_str).map_err(PyValueError::new_err)?;
            let summary: String = dict
                .get_item("summary")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();

            let report = match dict.get_item("report")? {
                Some(r) if !r.is_none() => {
                    let r_dict = r.cast::<PyDict>().map_err(|_| {
                        PyValueError::new_err("Suite item 'report' must be a dict")
                    })?;
                    Some(parse_report_dict(r_dict)?)
                }
                _ => None,
            };

            let suggested_z_opt: Option<usize> = dict
                .get_item("suggested_z_slice")?
                .and_then(|v| if v.is_none() { None } else { Some(v) })
                .map(|v| v.extract())
                .transpose()?;
            let step_opt: Option<usize> = dict
                .get_item("step")?
                .and_then(|v| if v.is_none() { None } else { Some(v) })
                .map(|v| v.extract())
                .transpose()?;

            let (components, pml_enabled, suggested_z, step) = match dict.get_item("sim")? {
                Some(sim_any) if !sim_any.is_none() => {
                    let mut sim_ref = sim_any.extract::<PyRefMut<'_, PySimulation>>()?;
                    let (_, comps, pml, z, cur_step) =
                        extract_sim_snapshot(&mut sim_ref, suggested_z_opt)?;
                    (Some(comps), pml, z, step_opt.unwrap_or(cur_step))
                }
                _ => (None, false, suggested_z_opt.unwrap_or(0), step_opt.unwrap_or(0)),
            };

            parsed.push(ScriptedSuiteItem {
                name,
                status,
                summary,
                report,
                components,
                pml_enabled,
                suggested_z,
                step,
            });
        }

        if let Some(win) = self.inner.as_mut() {
            win.with_driver_mut(|d| d.set_suite_items(parsed));
        }
        Ok(())
    }

    /// Pops the next UI action requested by the user (e.g. `"run_all"` or `"focus:<name>"`).
    fn take_action(&mut self) -> Option<String> {
        self.inner
            .as_mut()
            .and_then(|win| win.with_driver_mut(ScriptedDriver::take_action))
    }

    /// Pumps OS/GUI events and optionally renders one frame, returning `True` while open.
    ///
    /// Pass `timeout_ms=0.0` (default) for non-blocking polling from scripts or `asyncio` loops.
    /// If `sim` is supplied, flushes pending GPU commands and updates the displayed step count.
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
        if let Some(sim_ref) = sim.as_deref_mut() {
            let s = sim_ref.sim_mut()?;
            s.flush();
            let step = s.current_step();
            if let Some(win) = self.inner.as_mut() {
                win.with_driver_mut(|d| d.set_step(step));
            }
        }
        let Some(win) = self.inner.as_mut() else {
            return Ok(false);
        };
        let open = win
            .poll(Duration::from_secs_f64(timeout_ms * 1e-3), redraw)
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
