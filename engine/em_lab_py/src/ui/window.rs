use std::{sync::Arc, time::Duration};

use gpu_common::primitives::Axis3D;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PySequence},
};
use remote_workbench::{
    LaunchOptions, RemoteWindow,
    page_remote::{OVERVIEW_TAB, PLOTS_TAB, REMOTE_VIEW, TABLES_TAB},
    visualiser_ui::{
        camera::CameraView,
        geometry_inspector::SceneGeometry,
        report::{
            DescriptionSection, InfoRow, MetricCheck, MetricStatus, PlotData, PlotSeries,
            PolarPlotData, PolarPlotSeries, Report, TableData,
        },
        ui::{Dock, TabId, ViewId},
    },
};

use super::renderers::{PyCamera3D, far_field_to_pattern_3d};
use crate::{
    fdtd_3d::{PyContinuousScene, PyDiscreteScene, PyFarFieldResult, PyMeshReport, PySimulation},
    parse::extract_array1_f32,
};

fn parse_camera_view(s: &str) -> PyResult<CameraView> {
    match s.to_ascii_lowercase().as_str() {
        "iso" | "isometric" => Ok(CameraView::Iso),
        "x" => Ok(CameraView::Axis(Axis3D::X)),
        "y" => Ok(CameraView::Axis(Axis3D::Y)),
        "z" => Ok(CameraView::Axis(Axis3D::Z)),
        _ => Err(PyValueError::new_err(format!(
            "Invalid camera view '{s}': expected 'iso', 'x', 'y', or 'z'"
        ))),
    }
}

/// A tab by its short name: `"overview"`, `"plots"`, `"tables"` (in Remote View), or `"search"` /
/// `"setup"`, `"mesh"` / `"geometry"`, `"layers"` (in Workbench).
fn parse_tab(s: &str) -> PyResult<TabId> {
    match s.to_ascii_lowercase().as_str() {
        "overview" => Ok(OVERVIEW_TAB),
        "plots" => Ok(PLOTS_TAB),
        "tables" => Ok(TABLES_TAB),
        "search" | "setup" => Ok(TabId::SEARCH),
        "mesh" | "geometry" => Ok(TabId::MESH),
        "layers" => Ok(TabId::LAYERS),
        _ => Err(PyValueError::new_err(format!(
            "Invalid tab '{s}': expected 'overview', 'plots', 'tables', 'search', 'mesh', or 'layers'"
        ))),
    }
}

/// `(ContinuousScene, DiscreteScene, MeshReport)`, as `Mesher.mesh` returns the last two.
pub(crate) type PyGeometry<'py> = (
    PyRef<'py, PyContinuousScene>,
    PyRef<'py, PyDiscreteScene>,
    PyRef<'py, PyMeshReport>,
);

pub(crate) fn scene_geometry(py: Python<'_>, geometry: &PyGeometry<'_>) -> Arc<SceneGeometry> {
    let (scene, discrete, report) = geometry;
    Arc::new(SceneGeometry {
        scene: scene.inner.clone(),
        discrete: discrete.snapshot(py),
        report: report.inner.clone(),
    })
}

type PyMetricRow = (String, String, String, String, Option<bool>);
type PyTableRow = (String, Vec<String>, Vec<Vec<String>>);
type ParsedSeries = (String, Vec<[f64; 2]>, bool);

fn extract_xy_series(
    series_obj: &Bound<'_, PySequence>,
    kind: &str,
) -> PyResult<Vec<ParsedSeries>> {
    let mut series = Vec::with_capacity(series_obj.len()?);
    for s_idx in 0..series_obj.len()? {
        let s_item = series_obj.get_item(s_idx)?;
        let s_seq = s_item.cast::<PySequence>().map_err(|_| {
            PyValueError::new_err(format!("Each {kind} must be a 3-tuple or 4-tuple"))
        })?;
        let len = s_seq.len()?;
        if len != 3 && len != 4 {
            return Err(PyValueError::new_err(format!(
                "Each {kind} must be a 3-tuple or 4-tuple"
            )));
        }
        let name: String = s_seq.get_item(0)?.extract()?;
        let xs = extract_array1_f32(&s_seq.get_item(1)?)?;
        let ys = extract_array1_f32(&s_seq.get_item(2)?)?;
        let dashed = if len == 4 {
            s_seq.get_item(3)?.extract::<bool>()?
        } else {
            false
        };
        let n = xs.len().min(ys.len());
        let mut points = Vec::with_capacity(n);
        for k in 0..n {
            points.push([xs[k] as f64, ys[k] as f64]);
        }
        series.push((name, points, dashed));
    }
    Ok(series)
}

fn extract_plot_series(series_obj: &Bound<'_, PySequence>) -> PyResult<Vec<PlotSeries>> {
    Ok(extract_xy_series(series_obj, "plot series")?
        .into_iter()
        .map(|(name, points, dashed)| PlotSeries {
            name,
            points,
            dashed,
        })
        .collect())
}

/// Non-blocking native workbench window bound zero-copy to a live `Simulation`: the layered 3D
/// scene with docks of tabs around it. Setup (grid, timing, probes and sources) on the right, the
/// Geometry and Layers tabs on the left, and Metrics and Plots once `set_report` /
/// `set_polar_plots` give them something to show.
///
/// Unlike `em_lab.ui.inspect` / `em_lab.ui.run_visualiser`, `Window` never takes ownership of the
/// simulation or blocks the Python main loop — call `win.poll()` (or `await pump_window_until_closed(win)`)
/// alongside your own stepping loop, `asyncio`, or `FieldStreamer`.
#[pyclass(name = "Window", module = "em_lab.ui", unsendable)]
pub struct PyWindow {
    inner: Option<RemoteWindow>,
}

impl PyWindow {
    fn win_mut(&mut self) -> PyResult<&mut RemoteWindow> {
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
        window_size = (1280.0, 800.0),
        suggested_z_slice = None,
        geometry = None
    ))]
    fn new(
        py: Python<'_>,
        sim: &mut PySimulation,
        title: &str,
        window_size: (f32, f32),
        suggested_z_slice: Option<usize>,
        geometry: Option<PyGeometry<'_>>,
    ) -> PyResult<Self> {
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            steps_per_frame: 1,
            suggested_z_slice,
        };
        let ctx = sim.sim().context().clone();
        let mut win = RemoteWindow::open(&ctx, sim.sim_mut(), options)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        if let Some(g) = &geometry {
            win.set_scene_geometry(Some(scene_geometry(py, g)))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        Ok(Self { inner: Some(win) })
    }

    /// Shows the declared scene and the mesh the displayed simulation was baked from: the 3D
    /// scene's Geometry and Mesh layers and the Geometry tab (the inspector). Pass the scene given
    /// to `Mesher.mesh` and the `(DiscreteScene, MeshReport)` it returned. Raises `ValueError` when
    /// the mesh is not the simulation's grid.
    fn set_geometry(
        &mut self,
        py: Python<'_>,
        scene: PyRef<'_, PyContinuousScene>,
        discrete: PyRef<'_, PyDiscreteScene>,
        report: PyRef<'_, PyMeshReport>,
    ) -> PyResult<()> {
        let geometry = scene_geometry(py, &(scene, discrete, report));
        self.win_mut()?
            .set_scene_geometry(Some(geometry))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Removes the scene geometry, emptying the Geometry and Mesh layers and the Geometry tab.
    fn clear_geometry(&mut self) -> PyResult<()> {
        self.win_mut()?
            .set_scene_geometry(None)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Whether a scene geometry is attached.
    #[getter]
    fn has_geometry(&mut self) -> PyResult<bool> {
        Ok(self.win_mut()?.has_scene_geometry())
    }

    /// Shows or hides the 3D scene's Geometry (declared shapes), Mesh (Yee grid lines) and
    /// Gizmos (inspector feature boxes, labels, rulers) layers. `None` leaves a layer as it is.
    #[pyo3(signature = (geometry = None, mesh = None, gizmos = None))]
    fn set_layers(
        &mut self,
        geometry: Option<bool>,
        mesh: Option<bool>,
        gizmos: Option<bool>,
    ) -> PyResult<()> {
        self.win_mut()?.set_geometry_layers(geometry, mesh, gizmos);
        Ok(())
    }

    /// `{"geometry": bool, "mesh": bool, "gizmos": bool}`: which geometry layers are shown.
    #[getter]
    fn layers(&mut self) -> PyResult<std::collections::HashMap<&'static str, bool>> {
        let (geometry, mesh, gizmos) = self.win_mut()?.geometry_layers();
        Ok([("geometry", geometry), ("mesh", mesh), ("gizmos", gizmos)].into())
    }

    /// Opens the left dock on the Geometry tab (the inspector), or closes the left dock, and picks
    /// what the inspector draws. `None` leaves a setting as it is. The tab is offered while a
    /// geometry is attached.
    #[pyo3(signature = (
        visible = None,
        dielectrics = None,
        conductors = None,
        feature_gizmos = None,
        lowered_items = None,
        labels = None,
        rulers = None,
        domain = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn set_inspector(
        &mut self,
        visible: Option<bool>,
        dielectrics: Option<bool>,
        conductors: Option<bool>,
        feature_gizmos: Option<bool>,
        lowered_items: Option<bool>,
        labels: Option<bool>,
        rulers: Option<bool>,
        domain: Option<bool>,
    ) -> PyResult<()> {
        let win = self.win_mut()?;
        if let Some(v) = visible {
            win.set_show_inspector(v);
        }
        let mut d = win.inspector_display();
        for (setting, value) in [
            (&mut d.dielectrics, dielectrics),
            (&mut d.conductors, conductors),
            (&mut d.feature_gizmos, feature_gizmos),
            (&mut d.lowered_items, lowered_items),
            (&mut d.labels, labels),
            (&mut d.rulers, rulers),
            (&mut d.domain_boxes, domain),
        ] {
            if let Some(v) = value {
                *setting = v;
            }
        }
        win.set_inspector_display(d);
        Ok(())
    }

    /// Opens or closes the docks around the 3D scene. `None` leaves a dock as it is.
    #[pyo3(signature = (left = None, right = None, bottom = None))]
    fn show_docks(
        &mut self,
        left: Option<bool>,
        right: Option<bool>,
        bottom: Option<bool>,
    ) -> PyResult<()> {
        let win = self.win_mut()?;
        for (dock, open) in [(Dock::Left, left), (Dock::Right, right), (Dock::Bottom, bottom)] {
            if let Some(open) = open {
                win.set_dock_open(dock, open);
            }
        }
        Ok(())
    }

    /// Opens the view and dock holding `tab` and selects it: `"overview"`, `"plots"`,
    /// `"tables"` (in Remote View), or `"setup"`, `"geometry"`, `"layers"` (in Workbench).
    fn focus_tab(&mut self, tab: &str) -> PyResult<()> {
        let id = parse_tab(tab)?;
        self.win_mut()?.focus_tab(id);
        Ok(())
    }

    /// The active page tab: `"remote"`, `"workbench"`, or `"profiler"`.
    #[getter]
    fn view(&mut self) -> PyResult<&'static str> {
        let win = self.win_mut()?;
        if win.showing_profiler() {
            return Ok("profiler");
        }
        if win.view() == REMOTE_VIEW {
            Ok("remote")
        } else {
            Ok("workbench")
        }
    }

    /// Switches the active page tab: `"remote"` (Remote View), `"workbench"`, or `"profiler"`.
    fn set_view(&mut self, view: &str) -> PyResult<()> {
        let win = self.win_mut()?;
        match view.to_ascii_lowercase().as_str() {
            "remote" | "remote_view" | "overview" => win.set_view(REMOTE_VIEW),
            "workbench" | "workspace" => win.set_view(ViewId::WORKBENCH),
            "profiler" => win.set_showing_profiler(true),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Invalid view '{view}': expected 'remote', 'workbench', or 'profiler'"
                )));
            }
        }
        Ok(())
    }

    /// Sets the label of the page-specific tab (defaults to `"Remote View"`).
    fn set_view_title(&mut self, title: &str) -> PyResult<()> {
        self.win_mut()?.set_view_title(title);
        Ok(())
    }

    /// `{"left" | "right" | "bottom" | "center": {"open": bool, "active": str | None, "tabs": list[str]}}`:
    /// each dock's state in the active view, the tab it shows, and the tabs it offers.
    #[getter]
    fn docks<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let win = self.win_mut()?;
        let active_view = win.view();
        let tabs = win.tabs();
        let out = PyDict::new(py);
        for (key, dock) in [
            ("left", Dock::Left),
            ("right", Dock::Right),
            ("bottom", Dock::Bottom),
            ("center", Dock::Center),
        ] {
            let names: Vec<&str> = tabs
                .iter()
                .filter(|t| t.view == active_view && t.dock == dock)
                .map(|t| t.id.short_name())
                .collect();
            let entry = PyDict::new(py);
            entry.set_item("open", win.dock_open(dock))?;
            entry.set_item("active", win.active_tab(dock).map(TabId::short_name))?;
            entry.set_item("tabs", names)?;
            out.set_item(key, entry)?;
        }
        Ok(out)
    }

    #[getter]
    fn is_open(&self) -> bool {
        self.inner.as_ref().is_some_and(RemoteWindow::is_open)
    }

    fn set_title(&mut self, title: &str) -> PyResult<()> {
        self.win_mut()?.set_title(title);
        Ok(())
    }

    fn sync(&mut self, sim: &mut PySimulation) -> PyResult<()> {
        self.win_mut()?.sync_from_simulation(sim.sim_mut());
        Ok(())
    }

    /// Displays `sim` instead. The previous simulation's geometry is removed; pass this one's
    /// as `geometry=(scene, discrete, report)` to show it.
    #[pyo3(signature = (sim, title = None, suggested_z_slice = None, geometry = None))]
    fn set_simulation(
        &mut self,
        py: Python<'_>,
        sim: &mut PySimulation,
        title: Option<String>,
        suggested_z_slice: Option<usize>,
        geometry: Option<PyGeometry<'_>>,
    ) -> PyResult<()> {
        let win = self.win_mut()?;
        win.set_simulation(sim.sim_mut(), title, suggested_z_slice);
        if let Some(g) = &geometry {
            win.set_scene_geometry(Some(scene_geometry(py, g)))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        Ok(())
    }

    #[pyo3(signature = (
        probes = None,
        sources = None,
        pec_sheets = None,
        lumped_elements = None,
        pml_bounds = None,
        labels = None,
        ntff_boxes = None,
        axes = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn set_overlays(
        &mut self,
        probes: Option<bool>,
        sources: Option<bool>,
        pec_sheets: Option<bool>,
        lumped_elements: Option<bool>,
        pml_bounds: Option<bool>,
        labels: Option<bool>,
        ntff_boxes: Option<bool>,
        axes: Option<bool>,
    ) -> PyResult<()> {
        let win = self.win_mut()?;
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
        if let Some(v) = ntff_boxes {
            vis.ntff_boxes = v;
        }
        if let Some(v) = axes {
            vis.axes = v;
        }
        win.set_overlay_visibility(vis);
        Ok(())
    }

    /// Sets the report shown in Remote View: `summary`, `descriptions` `(title, body)`, `info`
    /// rows `(label, value)`, `metrics` rows `(name, measured, expected, error, passed)`
    /// (`passed=None` for pending), `tables` `(title, columns, rows)`, and `plots`
    /// `(title, x_label, y_label, series)` with series `(name, xs, ys[, dashed])`. Replaces the
    /// previous report.
    #[pyo3(signature = (
        summary = "",
        info = None,
        metrics = None,
        plots = None,
        tables = None,
        descriptions = None
    ))]
    fn set_report(
        &mut self,
        summary: &str,
        info: Option<Vec<(String, String)>>,
        metrics: Option<Vec<PyMetricRow>>,
        plots: Option<&Bound<'_, PySequence>>,
        tables: Option<Vec<PyTableRow>>,
        descriptions: Option<Vec<(String, String)>>,
    ) -> PyResult<()> {
        let mut report = Report {
            summary: summary.to_owned(),
            descriptions: descriptions
                .unwrap_or_default()
                .into_iter()
                .map(|(title, body)| DescriptionSection { title, body })
                .collect(),
            info: info
                .unwrap_or_default()
                .into_iter()
                .map(|(label, value)| InfoRow { label, value })
                .collect(),
            metrics: metrics
                .unwrap_or_default()
                .into_iter()
                .map(|(name, measured, expected, error, passed)| MetricCheck {
                    name,
                    measured,
                    expected,
                    error,
                    status: match passed {
                        Some(true) => MetricStatus::Pass,
                        Some(false) => MetricStatus::Fail,
                        None => MetricStatus::Pending,
                    },
                })
                .collect(),
            tables: tables
                .unwrap_or_default()
                .into_iter()
                .map(|(title, columns, rows)| TableData {
                    title,
                    columns,
                    rows,
                })
                .collect(),
            plots: Vec::new(),
        };

        if let Some(plots_seq) = plots {
            for idx in 0..plots_seq.len()? {
                let item = plots_seq.get_item(idx)?;
                let (title, x_label, y_label, series_obj): (
                    String,
                    String,
                    String,
                    Bound<'_, PySequence>,
                ) = item.extract()?;
                let series = extract_plot_series(&series_obj)?;
                report.plots.push(PlotData {
                    title,
                    x_label,
                    y_label,
                    series,
                });
            }
        }

        self.win_mut()?.set_report(report);
        Ok(())
    }

    /// Sets the summary text in Remote View without clearing other report sections.
    fn set_summary(&mut self, summary: &str) -> PyResult<()> {
        self.win_mut()?.set_summary(summary);
        Ok(())
    }

    /// Appends a titled description card to Remote View's Overview dock.
    fn add_description(&mut self, title: &str, body: &str) -> PyResult<()> {
        self.win_mut()?
            .add_description(DescriptionSection::new(title, body));
        Ok(())
    }

    /// Appends a key/value info row to Remote View's Overview dock.
    fn add_info(&mut self, label: &str, value: &str) -> PyResult<()> {
        self.win_mut()?.add_info(InfoRow::new(label, value));
        Ok(())
    }

    /// Appends a pass/fail metric check to Remote View's Overview dock.
    #[pyo3(signature = (name, measured, expected, error = "", passed = None))]
    fn add_metric(
        &mut self,
        name: &str,
        measured: &str,
        expected: &str,
        error: &str,
        passed: Option<bool>,
    ) -> PyResult<()> {
        self.win_mut()?.add_metric(MetricCheck {
            name: name.to_owned(),
            measured: measured.to_owned(),
            expected: expected.to_owned(),
            error: error.to_owned(),
            status: match passed {
                Some(true) => MetricStatus::Pass,
                Some(false) => MetricStatus::Fail,
                None => MetricStatus::Pending,
            },
        });
        Ok(())
    }

    /// Appends a structured table to Remote View's Tables tab.
    fn add_table(
        &mut self,
        title: &str,
        columns: Vec<String>,
        rows: Vec<Vec<String>>,
    ) -> PyResult<()> {
        self.win_mut()?.add_table(TableData {
            title: title.to_owned(),
            columns,
            rows,
        });
        Ok(())
    }

    /// Appends a cartesian plot to Remote View's Plots tab.
    fn add_plot(
        &mut self,
        title: &str,
        x_label: &str,
        y_label: &str,
        series: &Bound<'_, PySequence>,
    ) -> PyResult<()> {
        let series = extract_plot_series(series)?;
        self.win_mut()?.add_plot(PlotData {
            title: title.to_owned(),
            x_label: x_label.to_owned(),
            y_label: y_label.to_owned(),
            series,
        });
        Ok(())
    }

    /// Sets the polar radiation-pattern plots, shown in the Plots tab after the report's plots.
    ///
    /// Each entry in `polar_plots` is a tuple `(title, series_list)` where each series is
    /// `(name, angles_deg, values_dbi[, dashed])`.
    #[pyo3(signature = (polar_plots, floor_db = -30.0))]
    fn set_polar_plots(
        &mut self,
        polar_plots: &Bound<'_, PySequence>,
        floor_db: f64,
    ) -> PyResult<()> {
        let mut out = Vec::with_capacity(polar_plots.len()?);
        for idx in 0..polar_plots.len()? {
            let item = polar_plots.get_item(idx)?;
            let (title, series_obj): (String, Bound<'_, PySequence>) = item.extract()?;
            let series = extract_xy_series(&series_obj, "polar series")?
                .into_iter()
                .map(|(name, points_deg_dbi, dashed)| PolarPlotSeries {
                    name,
                    points_deg_dbi,
                    dashed,
                })
                .collect();
            out.push(PolarPlotData {
                title,
                unit_label: "dBi".to_owned(),
                floor_db,
                ceil_db: None,
                series,
            });
        }
        self.win_mut()?.set_polar_plots(out);
        Ok(())
    }

    /// Sets the 3D radiation lobe, drawn by the 3D scene's Lobe layer, from a full-sphere
    /// `FarFieldResult` returned by `sim.eval_ntff_sphere(...)`. `None` clears it.
    #[pyo3(signature = (far_field, n_theta, n_phi, freq_idx = 0, title = None, origin = None))]
    fn set_radiation_pattern(
        &mut self,
        far_field: Option<&PyFarFieldResult>,
        n_theta: usize,
        n_phi: usize,
        freq_idx: usize,
        title: Option<String>,
        origin: Option<(f32, f32, f32)>,
    ) -> PyResult<()> {
        let pat = match far_field {
            Some(ff) => Some(far_field_to_pattern_3d(
                &ff.inner, n_theta, n_phi, freq_idx, title, origin,
            )?),
            None => None,
        };
        self.win_mut()?.set_radiation_pattern_3d(pat);
        Ok(())
    }

    /// Removes the report, the polar plots and the radiation lobe, hiding Metrics and Plots.
    fn clear_report(&mut self) -> PyResult<()> {
        self.win_mut()?.clear_report();
        Ok(())
    }

    fn set_step(&mut self, step: usize) -> PyResult<()> {
        self.win_mut()?.set_step(step);
        Ok(())
    }

    /// Turns the 3D camera to the isometric view (`"iso"`) or straight down an axis
    /// (`"x"`, `"y"`, `"z"`), keeping its target and distance.
    fn set_camera_view(&mut self, view: &str) -> PyResult<()> {
        let view = parse_camera_view(view)?;
        self.win_mut()?.snap_camera(view);
        Ok(())
    }

    fn set_camera_3d(&mut self, camera: &PyCamera3D) -> PyResult<()> {
        self.win_mut()?.set_camera_3d(camera.inner);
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
