//! `ContinuousScene`, `Mesher` and the meshing results: geometry and features in metres, meshed
//! onto a graded grid and baked into a `Simulation` that looks them up by `SceneId`.

use cgmath::{Quaternion, Vector3};
use ec_fdtd_3d::{
    Aabb, ContinuousScene, FarFieldId, FarFieldRegion, LinePort, LinePortId, LumpedPortHandle,
    Material, MaterialKind, Measure, MeshGrid, MeshReport, Mesher, PortId, ProbeId, Region,
    ScaledProbe, SceneId, Shape, ShapeId, SourceId, mesher::FaceSpec,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};
use ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyArray3};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyAny,
};

use super::{PyDiscreteScene, PyProbeHandle, PySourceHandle};
use crate::{
    fdtd_err_to_py,
    parse::{parse_axis, parse_reduction},
};

type Vec3 = (f64, f64, f64);

fn v3(v: Vec3) -> Vector3<f64> {
    Vector3::new(v.0, v.1, v.2)
}

fn t3(v: Vector3<f64>) -> Vec3 {
    (v.x, v.y, v.z)
}

fn aabb_tuple(b: Aabb) -> (Vec3, Vec3) {
    (t3(b.min), t3(b.max))
}

/// A box in metres: a `Shape` (its bounding box) or `((x0, y0, z0), (x1, y1, z1))`.
fn parse_aabb(obj: &Bound<'_, PyAny>) -> PyResult<Aabb> {
    if let Ok(shape) = obj.cast::<PyShape>() {
        return Ok(shape.borrow().inner.aabb());
    }
    let (lo, hi): (Vec3, Vec3) = obj.extract().map_err(|_| {
        PyTypeError::new_err("expected a Shape or a box ((x0, y0, z0), (x1, y1, z1)) in metres")
    })?;
    Ok(Aabb::new(v3(lo), v3(hi)))
}

// ============================================================================
// SceneId
// ============================================================================

/// Stable id of one `ContinuousScene` declaration (a shape, port, load, source, probe, far-field
/// box or line port). Pass it to `Simulation.source/probe/port/line_port/far_field` after baking,
/// or to `Mesher.refine/max_step/min_cells` to refine around a shape.
#[pyclass(name = "SceneId", module = "em_lab.ec_fdtd_3d", frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PySceneId {
    pub(crate) inner: SceneId,
}

impl From<SceneId> for PySceneId {
    fn from(inner: SceneId) -> Self {
        Self { inner }
    }
}

macro_rules! typed_id {
    ($fn:ident, $ty:ty, $variant:ident, $what:literal) => {
        pub(crate) fn $fn(&self) -> PyResult<$ty> {
            match self.inner {
                SceneId::$variant(id) => Ok(id),
                other => Err(PyTypeError::new_err(format!(
                    concat!("expected a ", $what, " id, got {}"),
                    other
                ))),
            }
        }
    };
}

impl PySceneId {
    typed_id!(shape, ShapeId, Shape, "shape");
    typed_id!(source, SourceId, Source, "source");
    typed_id!(probe, ProbeId, Probe, "probe");
    typed_id!(port, PortId, Port, "port");
    typed_id!(far_field, FarFieldId, FarField, "far-field");
    typed_id!(line_port, LinePortId, LinePort, "line port");
}

#[pymethods]
impl PySceneId {
    /// `'shape'`, `'port'`, `'load'`, `'source'`, `'probe'`, `'far_field'` or `'line_port'`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            SceneId::Shape(_) => "shape",
            SceneId::Port(_) => "port",
            SceneId::Load(_) => "load",
            SceneId::Source(_) => "source",
            SceneId::Probe(_) => "probe",
            SceneId::FarField(_) => "far_field",
            SceneId::LinePort(_) => "line_port",
        }
    }

    /// Declaration order within its kind.
    #[getter]
    fn index(&self) -> usize {
        match self.inner {
            SceneId::Shape(id) => id.index(),
            SceneId::Port(id) => id.index(),
            SceneId::Load(id) => id.index(),
            SceneId::Source(id) => id.index(),
            SceneId::Probe(id) => id.index(),
            SceneId::FarField(id) => id.index(),
            SceneId::LinePort(id) => id.index(),
        }
    }

    fn __repr__(&self) -> String {
        format!("SceneId({})", self.inner)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.hash(&mut h);
        h.finish()
    }
}

// ============================================================================
// Material
// ============================================================================

/// A named material: a dielectric (`epsilon_r`, `sigma_k` in S/m, `mu_r`, `loss_tangent`) or PEC.
#[pyclass(name = "Material", module = "em_lab.ec_fdtd_3d", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyMaterial {
    pub(crate) inner: Material,
}

#[pymethods]
impl PyMaterial {
    #[staticmethod]
    fn air() -> Self {
        Self {
            inner: Material::air(),
        }
    }

    #[staticmethod]
    fn pec() -> Self {
        Self {
            inner: Material::pec(),
        }
    }

    #[staticmethod]
    fn fr4() -> Self {
        Self {
            inner: Material::fr4(),
        }
    }

    #[staticmethod]
    fn copper() -> Self {
        Self {
            inner: Material::copper(),
        }
    }

    #[staticmethod]
    fn rogers_ro4350b() -> Self {
        Self {
            inner: Material::rogers_ro4350b(),
        }
    }

    /// A dielectric. `color` is the viewer's RGBA tint.
    #[staticmethod]
    #[pyo3(signature = (
        name, epsilon_r, sigma_k = 0.0, mu_r = 1.0, color = (0.5, 0.5, 0.5, 0.45), loss_tangent = 0.0
    ))]
    fn dielectric(
        name: &str,
        epsilon_r: f32,
        sigma_k: f32,
        mu_r: f32,
        color: (f32, f32, f32, f32),
        loss_tangent: f32,
    ) -> PyResult<Self> {
        let inner = Material::dielectric(
            name,
            epsilon_r,
            sigma_k,
            mu_r,
            [color.0, color.1, color.2, color.3],
        )
        .with_loss_tangent(loss_tangent);
        inner.validate().map_err(fdtd_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn is_pec(&self) -> bool {
        matches!(self.inner.kind, MaterialKind::Pec)
    }

    /// `None` for PEC.
    #[getter]
    fn epsilon_r(&self) -> Option<f32> {
        match self.inner.kind {
            MaterialKind::Dielectric { epsilon_r, .. } => Some(epsilon_r),
            MaterialKind::Pec => None,
        }
    }

    /// `None` for PEC.
    #[getter]
    fn sigma_k(&self) -> Option<f32> {
        match self.inner.kind {
            MaterialKind::Dielectric { sigma_k, .. } => Some(sigma_k),
            MaterialKind::Pec => None,
        }
    }

    /// `None` for PEC.
    #[getter]
    fn mu_r(&self) -> Option<f32> {
        match self.inner.kind {
            MaterialKind::Dielectric { mu_r, .. } => Some(mu_r),
            MaterialKind::Pec => None,
        }
    }

    /// `None` for PEC.
    #[getter]
    fn loss_tangent(&self) -> Option<f32> {
        match self.inner.kind {
            MaterialKind::Dielectric { loss_tangent, .. } => Some(loss_tangent),
            MaterialKind::Pec => None,
        }
    }

    #[getter]
    fn refractive_index(&self) -> f64 {
        self.inner.kind.refractive_index()
    }

    fn __repr__(&self) -> String {
        match self.inner.kind {
            MaterialKind::Pec => format!("Material('{}', PEC)", self.inner.name),
            MaterialKind::Dielectric {
                epsilon_r,
                sigma_k,
                mu_r,
                loss_tangent,
            } => format!(
                "Material('{}', epsilon_r={epsilon_r}, sigma_k={sigma_k}, mu_r={mu_r}, loss_tangent={loss_tangent})",
                self.inner.name
            ),
        }
    }
}

// ============================================================================
// Shape
// ============================================================================

/// A solid or a zero-thickness sheet in metres.
#[pyclass(name = "Shape", module = "em_lab.ec_fdtd_3d", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyShape {
    pub(crate) inner: Shape,
}

fn shape(inner: Shape) -> PyResult<PyShape> {
    inner.validate().map_err(fdtd_err_to_py)?;
    Ok(PyShape { inner })
}

#[pymethods]
impl PyShape {
    /// An axis-aligned box from corner `min` to corner `max`.
    #[staticmethod]
    fn cuboid(min: Vec3, max: Vec3) -> PyResult<Self> {
        shape(Shape::cuboid([min.0, min.1, min.2], [max.0, max.1, max.2]))
    }

    /// A sheet in the plane `z`.
    #[staticmethod]
    fn sheet_xy(z: f64, x_range: (f64, f64), y_range: (f64, f64)) -> PyResult<Self> {
        shape(Shape::sheet_xy(z, x_range, y_range))
    }

    /// A sheet in the plane `y`.
    #[staticmethod]
    fn sheet_xz(y: f64, x_range: (f64, f64), z_range: (f64, f64)) -> PyResult<Self> {
        shape(Shape::sheet_xz(y, x_range, z_range))
    }

    /// A sheet in the plane `x`.
    #[staticmethod]
    fn sheet_yz(x: f64, y_range: (f64, f64), z_range: (f64, f64)) -> PyResult<Self> {
        shape(Shape::sheet_yz(x, y_range, z_range))
    }

    /// A cylinder along `axis`, centred on `center`.
    #[staticmethod]
    fn cylinder(axis: &str, center: Vec3, radius: f64, height: f64) -> PyResult<Self> {
        shape(Shape::cylinder(
            parse_axis(axis)?,
            [center.0, center.1, center.2],
            radius,
            height,
        ))
    }

    #[staticmethod]
    fn sphere(center: Vec3, radius: f64) -> PyResult<Self> {
        shape(Shape::sphere([center.0, center.1, center.2], radius))
    }

    /// A truncated cone along `axis`, centred on `center`.
    #[staticmethod]
    fn frustum(axis: &str, center: Vec3, r_bottom: f64, r_top: f64, height: f64) -> PyResult<Self> {
        shape(Shape::frustum(
            parse_axis(axis)?,
            [center.0, center.1, center.2],
            r_bottom,
            r_top,
            height,
        ))
    }

    /// This shape rotated by the unit quaternion `rotation = (w, x, y, z)`, then translated.
    #[pyo3(signature = (translation, rotation = (1.0, 0.0, 0.0, 0.0)))]
    fn transformed(&self, translation: Vec3, rotation: (f64, f64, f64, f64)) -> PyResult<Self> {
        let q = Quaternion::new(rotation.0, rotation.1, rotation.2, rotation.3);
        shape(
            self.inner
                .clone()
                .transformed([translation.0, translation.1, translation.2], q),
        )
    }

    #[getter]
    fn is_sheet(&self) -> bool {
        self.inner.is_sheet()
    }

    /// Bounding box `((x0, y0, z0), (x1, y1, z1))` in metres.
    #[getter]
    fn aabb(&self) -> (Vec3, Vec3) {
        aabb_tuple(self.inner.aabb())
    }

    /// Volume (m³), or area (m²) for a sheet.
    #[getter]
    fn measure(&self) -> f64 {
        self.inner.measure()
    }

    fn __repr__(&self) -> String {
        format!("Shape({:?})", self.inner)
    }
}

// ============================================================================
// ContinuousScene
// ============================================================================

fn parse_measure(quantity: &str, axis: Axis3D, reduction: &str) -> PyResult<Measure> {
    match quantity.to_ascii_lowercase().as_str() {
        "voltage" | "v" => Ok(Measure::Voltage(axis)),
        "current" | "i" => Ok(Measure::Current(axis)),
        "electric" | "e" => Ok(Measure::Electric(axis, parse_reduction(reduction)?)),
        "magnetic" | "h" => Ok(Measure::Magnetic(axis, parse_reduction(reduction)?)),
        other => Err(PyValueError::new_err(format!(
            "Invalid probe quantity '{other}': expected 'voltage', 'current', 'electric' or \
             'magnetic'"
        ))),
    }
}

/// Shapes and materials in metres in painter's order (later shapes win), plus the features that
/// drive and measure them: lumped ports and loads, sources, probes, far-field boxes and
/// transmission-line ports. Every declaration returns a `SceneId`.
///
/// Holds no grid: mesh it with `Mesher(f_max_hz).mesh(scene)`, which returns the
/// `DiscreteScene` to bake and a `MeshReport` describing the grid.
#[pyclass(name = "ContinuousScene", module = "em_lab.ec_fdtd_3d", from_py_object)]
#[derive(Clone, Default)]
pub struct PyContinuousScene {
    pub(crate) inner: ContinuousScene,
}

#[pymethods]
impl PyContinuousScene {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Paints `shape` with `material` over everything declared before it.
    fn add(&mut self, material: &PyMaterial, shape: &PyShape) -> PySceneId {
        SceneId::from(self.inner.add(material.inner.clone(), shape.inner.clone())).into()
    }

    /// Carves `shape` back to air.
    fn remove(&mut self, shape: &PyShape) -> PySceneId {
        SceneId::from(self.inner.remove(shape.inner.clone())).into()
    }

    /// Carves `shape` back to air only where the current material is `material`.
    fn remove_from(&mut self, material: &PyMaterial, shape: &PyShape) -> PySceneId {
        SceneId::from(
            self.inner
                .remove_from(material.inner.clone(), shape.inner.clone()),
        )
        .into()
    }

    /// A lumped port of `impedance_ohms` across `region` along `direction`: a matched resistor
    /// with voltage and current probes, plus a source when `driven`. Look it up after baking with
    /// `Simulation.port(id)`.
    #[pyo3(signature = (region, direction, impedance_ohms, driven = true))]
    fn add_port(
        &mut self,
        region: &Bound<'_, PyAny>,
        direction: &str,
        impedance_ohms: f64,
        driven: bool,
    ) -> PyResult<PySceneId> {
        let (region, direction) = (parse_aabb(region)?, parse_axis(direction)?);
        let id = if driven {
            self.inner.add_port(region, direction, impedance_ohms)
        } else {
            self.inner
                .add_passive_port(region, direction, impedance_ohms)
        };
        Ok(SceneId::from(id).into())
    }

    /// A resistor of `ohms` across `region` along `direction`. A box spreads it over a block of
    /// parallel edges, a zero-thickness box over a sheet of them, a zero-width box over a line;
    /// the value is the total.
    fn add_resistor(
        &mut self,
        region: &Bound<'_, PyAny>,
        direction: &str,
        ohms: f32,
    ) -> PyResult<PySceneId> {
        let id = self
            .inner
            .add_resistor(parse_aabb(region)?, parse_axis(direction)?, ohms);
        Ok(SceneId::from(id).into())
    }

    /// A capacitor of `farads` across `region` along `direction`.
    fn add_capacitor(
        &mut self,
        region: &Bound<'_, PyAny>,
        direction: &str,
        farads: f32,
    ) -> PyResult<PySceneId> {
        let id = self
            .inner
            .add_capacitor(parse_aabb(region)?, parse_axis(direction)?, farads);
        Ok(SceneId::from(id).into())
    }

    /// An inductor of `henries` across `region` along `direction`.
    fn add_inductor(
        &mut self,
        region: &Bound<'_, PyAny>,
        direction: &str,
        henries: f32,
    ) -> PyResult<PySceneId> {
        let id = self
            .inner
            .add_inductor(parse_aabb(region)?, parse_axis(direction)?, henries);
        Ok(SceneId::from(id).into())
    }

    /// A short circuit (PEC edges) across `region` along `direction`.
    fn add_short(&mut self, region: &Bound<'_, PyAny>, direction: &str) -> PyResult<PySceneId> {
        let id = self
            .inner
            .add_short(parse_aabb(region)?, parse_axis(direction)?);
        Ok(SceneId::from(id).into())
    }

    /// An ideal source across `region` along `direction`. After baking, drive it with
    /// `sim.update_source(sim.source(id), value)`.
    fn add_source(&mut self, region: &Bound<'_, PyAny>, direction: &str) -> PyResult<PySceneId> {
        let id = self
            .inner
            .add_source(parse_aabb(region)?, parse_axis(direction)?);
        Ok(SceneId::from(id).into())
    }

    /// A probe over `region` recording `quantity` along `axis`:
    ///
    /// - `'voltage'`: the line integral of E across the region along `axis` (volts).
    /// - `'current'`: the current through the region along `axis` (amps).
    /// - `'electric'` / `'magnetic'`: the field component (V/m, A/m), reduced over the region
    ///   with `reduction` (`'mean'`, `'sum'`, `'max_abs'`, ...).
    #[pyo3(signature = (region, quantity, axis, reduction = "mean"))]
    fn add_probe(
        &mut self,
        region: &Bound<'_, PyAny>,
        quantity: &str,
        axis: &str,
        reduction: &str,
    ) -> PyResult<PySceneId> {
        let measure = parse_measure(quantity, parse_axis(axis)?, reduction)?;
        let id = self.inner.add_probe(parse_aabb(region)?, measure);
        Ok(SceneId::from(id).into())
    }

    /// A transmission-line measurement plane across `axis = at` between the `signal` and
    /// `reference` conductor shapes. The voltage loop spans the gap below the signal; the
    /// current loop wraps the signal with `margin_across` beside it and `margin_above` over it.
    #[pyo3(signature = (axis, at, signal, reference, margin_across = 0.0, margin_above = 0.0))]
    fn add_line_port(
        &mut self,
        axis: &str,
        at: f64,
        signal: &PySceneId,
        reference: &PySceneId,
        margin_across: f64,
        margin_above: f64,
    ) -> PyResult<PySceneId> {
        let port = LinePort::new(parse_axis(axis)?, at, signal.shape()?, reference.shape()?)
            .margins(margin_across, margin_above);
        Ok(SceneId::from(self.inner.add_line_port(port)).into())
    }

    /// A far-field (NTFF) box recording at `freqs_hz`: either a box in metres, or an `int` to
    /// inset the box that many cells inside the PML.
    fn add_far_field(
        &mut self,
        region: &Bound<'_, PyAny>,
        freqs_hz: Vec<f64>,
    ) -> PyResult<PySceneId> {
        let region = match region.extract::<usize>() {
            Ok(n) => FarFieldRegion::Inset(n),
            Err(_) => FarFieldRegion::Box(parse_aabb(region)?),
        };
        Ok(SceneId::from(self.inner.add_far_field(region, freqs_hz)).into())
    }

    /// Names a declaration for reports and debugging.
    fn label(&mut self, id: &PySceneId, label: &str) {
        self.inner.label(id.inner, label);
    }

    fn label_of(&self, id: &PySceneId) -> Option<String> {
        self.inner.label_of(id.inner).map(str::to_owned)
    }

    /// `"shape #3 'trace'"`-style description of a declaration.
    fn describe(&self, id: &PySceneId) -> String {
        self.inner.describe(id.inner)
    }

    /// Bounding box of every shape, `((x0, y0, z0), (x1, y1, z1))` in metres.
    fn bounds(&self) -> PyResult<(Vec3, Vec3)> {
        self.inner.bounds().map(aabb_tuple).map_err(fdtd_err_to_py)
    }

    /// Bounding box of one declaration, or `None` if the scene has no such id.
    fn bounds_of(&self, id: &PySceneId) -> Option<(Vec3, Vec3)> {
        self.inner.bounds_of(id.inner).map(aabb_tuple)
    }

    /// Raises `ValueError` if a shape, material or feature is invalid.
    fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(fdtd_err_to_py)
    }

    #[getter]
    fn num_shapes(&self) -> usize {
        self.inner.ops().len()
    }

    /// Ids of every shape operation, in painter's order.
    fn shape_ids(&self) -> Vec<PySceneId> {
        self.inner
            .shape_ids()
            .map(|id| SceneId::from(id).into())
            .collect()
    }

    /// Ids of every feature (port, load, source, probe, far field, line port).
    fn feature_ids(&self) -> Vec<PySceneId> {
        self.inner.feature_ids().map(PySceneId::from).collect()
    }

    fn __contains__(&self, id: &PySceneId) -> bool {
        self.inner.contains(id.inner)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "ContinuousScene({} shapes, {} features)",
            self.inner.ops().len(),
            self.inner.feature_ids().count()
        )
    }
}

// ============================================================================
// Mesher
// ============================================================================

/// A refinement region: a shape's `SceneId` (its bounds, resolved when meshing) or a box.
fn parse_region(obj: &Bound<'_, PyAny>) -> PyResult<Region> {
    if let Ok(id) = obj.cast::<PySceneId>() {
        return Ok(Region::Shape(id.borrow().shape()?));
    }
    Ok(Region::Box(parse_aabb(obj)?))
}

/// Grid generator for a `ContinuousScene`: graded cells from a wavelength rule (or a
/// `resolution` in the densest material), anchored on every shape and feature edge.
///
/// Builder methods return a new `Mesher`, so they chain:
/// `Mesher(15e9).resolution(0.2e-3).pml(8).padding(2e-3)`.
#[pyclass(name = "Mesher", module = "em_lab.ec_fdtd_3d", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyMesher {
    pub(crate) inner: Mesher,
}

#[pymethods]
impl PyMesher {
    /// Defaults for a highest frequency `f_max_hz`: 15 cells per wavelength, grading ratio 1.3,
    /// no padding, no PML.
    #[new]
    fn new(f_max_hz: f64) -> Self {
        Self {
            inner: Mesher::new(f_max_hz),
        }
    }

    /// RF band defaults: `f_min_hz`, 8 PML cells with quarter-wave clearance, thirds rule.
    #[staticmethod]
    fn rf_band(f_min_hz: f64, f_max_hz: f64) -> Self {
        Self {
            inner: Mesher::rf_band(f_min_hz, f_max_hz),
        }
    }

    fn max_frequency(&self, hz: f64) -> Self {
        Self {
            inner: self.inner.clone().max_frequency(hz),
        }
    }

    fn min_frequency(&self, hz: f64) -> Self {
        Self {
            inner: self.inner.clone().min_frequency(hz),
        }
    }

    fn cells_per_wavelength(&self, n: f64) -> Self {
        Self {
            inner: self.inner.clone().cells_per_wavelength(n),
        }
    }

    /// Cells `metres` wide in the scene's densest material, graded by refractive index
    /// elsewhere.
    fn resolution(&self, metres: f64) -> Self {
        Self {
            inner: self.inner.clone().resolution(metres),
        }
    }

    fn max_ratio(&self, ratio: f64) -> Self {
        Self {
            inner: self.inner.clone().max_ratio(ratio),
        }
    }

    fn max_cell(&self, metres: f64) -> Self {
        Self {
            inner: self.inner.clone().max_cell(metres),
        }
    }

    fn min_cell(&self, metres: f64) -> Self {
        Self {
            inner: self.inner.clone().min_cell(metres),
        }
    }

    /// The same air padding (metres) on every face.
    fn padding(&self, metres: f64) -> Self {
        Self {
            inner: self.inner.clone().padding(metres),
        }
    }

    fn quarter_wave_padding(&self, on: bool) -> Self {
        Self {
            inner: self.inner.clone().quarter_wave_padding(on),
        }
    }

    /// The same number of PML cells on every face.
    fn pml(&self, cells: usize) -> Self {
        Self {
            inner: self.inner.clone().pml(cells),
        }
    }

    fn thirds_rule(&self, on: bool) -> Self {
        Self {
            inner: self.inner.clone().thirds_rule(on),
        }
    }

    fn thirds_edge(&self, metres: f64) -> Self {
        Self {
            inner: self.inner.clone().thirds_edge(metres),
        }
    }

    fn subcell_samples(&self, n: usize) -> Self {
        Self {
            inner: self.inner.clone().subcell_samples(n),
        }
    }

    fn cut_copper(&self, on: bool) -> Self {
        Self {
            inner: self.inner.clone().cut_copper(on),
        }
    }

    fn courant_number(&self, c: f64) -> Self {
        Self {
            inner: self.inner.clone().courant_number(c),
        }
    }

    /// Air padding below (`neg`) and above (`pos`) the scene along `axis`.
    fn padding_axis(&self, axis: &str, neg: f64, pos: f64) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.clone().padding_axis(parse_axis(axis)?, neg, pos),
        })
    }

    /// Quarter-wave padding below (`neg`) and above (`pos`) the scene along `axis`.
    fn quarter_wave_padding_axis(&self, axis: &str, neg: bool, pos: bool) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .quarter_wave_padding_axis(parse_axis(axis)?, neg, pos),
        })
    }

    /// Marks the faces of `axis` a structure runs into the PML through on purpose: they get no
    /// quarter-wave clearance, and the scene must reach them.
    fn pml_through_axis(&self, axis: &str, neg: bool, pos: bool) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.clone().pml_through_axis(parse_axis(axis)?, neg, pos),
        })
    }

    /// PML cells on both faces of `axis`.
    fn pml_axis(&self, axis: &str, cells: usize) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.clone().pml_axis(parse_axis(axis)?, cells),
        })
    }

    /// Cells no wider than `max_step` (metres) in `region` (a shape id or a box), on every axis.
    fn refine(&self, region: &Bound<'_, PyAny>, max_step: f64) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.clone().refine(parse_region(region)?, max_step),
        })
    }

    /// Cells no wider than `max_step` (metres) across `region` along `axis`.
    fn max_step(&self, region: &Bound<'_, PyAny>, axis: &str, max_step: f64) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .max_step(parse_region(region)?, parse_axis(axis)?, max_step),
        })
    }

    /// At least `n` cells across `region` along `axis`.
    fn min_cells(&self, region: &Bound<'_, PyAny>, axis: &str, n: usize) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .min_cells(parse_region(region)?, parse_axis(axis)?, n),
        })
    }

    /// CPML grading settings. `epsilon_r_eff` is the background permittivity at the PML (for a
    /// substrate that runs into it); the thickness comes from `pml`/`pml_axis`.
    #[pyo3(signature = (
        epsilon_r_eff = None,
        polynomial_order = None,
        kappa_max = None,
        alpha_factor = None,
        alpha_order = None,
        sigma_factor = None
    ))]
    fn pml_settings(
        &self,
        epsilon_r_eff: Option<f32>,
        polynomial_order: Option<f32>,
        kappa_max: Option<f32>,
        alpha_factor: Option<f32>,
        alpha_order: Option<f32>,
        sigma_factor: Option<f32>,
    ) -> Self {
        let mut s = self.inner.pml_settings.clone();
        for (field, value) in [
            (&mut s.epsilon_r_eff, epsilon_r_eff),
            (&mut s.polynomial_order, polynomial_order),
            (&mut s.kappa_max, kappa_max),
            (&mut s.alpha_factor, alpha_factor),
            (&mut s.alpha_order, alpha_order),
            (&mut s.sigma_factor, sigma_factor),
        ] {
            if let Some(v) = value {
                *field = v;
            }
        }
        Self {
            inner: self.inner.clone().pml_settings(s),
        }
    }

    #[getter]
    fn f_max_hz(&self) -> f64 {
        self.inner.f_max_hz
    }

    /// This mesher with `resolution` turned into the `cells_per_wavelength` that gives it in
    /// `scene`'s densest material.
    fn resolved(&self, scene: &PyContinuousScene) -> Self {
        Self {
            inner: self.inner.resolved(&scene.inner),
        }
    }

    /// The cells per wavelength this mesher uses for `scene` (from `resolution`, if set).
    fn cells_per_wavelength_for(&self, scene: &PyContinuousScene) -> f64 {
        self.inner.resolved(&scene.inner).cells_per_wavelength
    }

    /// Guideline violations in these settings (for example too few cells per wavelength).
    fn guideline_warnings(&self) -> Vec<String> {
        self.inner.guideline_warnings()
    }

    /// Generates only the grid for `scene`.
    fn grid(&self, py: Python<'_>, scene: &PyContinuousScene) -> PyResult<PyMeshGrid> {
        let (m, s) = (self.inner.clone(), scene.inner.clone());
        let inner = py.detach(move || m.grid(&s)).map_err(fdtd_err_to_py)?;
        Ok(PyMeshGrid { inner })
    }

    /// Meshes `scene`: generates the grid, rasterises the shapes and snaps every feature.
    /// Returns `(DiscreteScene, MeshReport)`.
    fn mesh(
        &self,
        py: Python<'_>,
        scene: &PyContinuousScene,
    ) -> PyResult<(PyDiscreteScene, PyMeshReport)> {
        let (m, s) = (self.inner.clone(), scene.inner.clone());
        let (discrete, report) = py.detach(move || m.mesh(&s)).map_err(fdtd_err_to_py)?;
        Ok((
            PyDiscreteScene::from_inner(py, discrete),
            PyMeshReport { inner: report },
        ))
    }

    /// Meshes `scene` onto a given `grid` (for example another scene's, so two runs share cells
    /// and timestep). Only the sampling settings and `courant_number` apply.
    fn mesh_onto(
        &self,
        py: Python<'_>,
        scene: &PyContinuousScene,
        grid: &PyMeshGrid,
    ) -> PyResult<(PyDiscreteScene, PyMeshReport)> {
        let (m, s, g) = (self.inner.clone(), scene.inner.clone(), grid.inner.clone());
        let (discrete, report) = py
            .detach(move || m.mesh_onto(&s, g))
            .map_err(fdtd_err_to_py)?;
        Ok((
            PyDiscreteScene::from_inner(py, discrete),
            PyMeshReport { inner: report },
        ))
    }

    fn __repr__(&self) -> String {
        let m = &self.inner;
        match m.resolution {
            Some(r) => format!(
                "Mesher(f_max_hz={:e}, resolution={r:e}, max_ratio={})",
                m.f_max_hz, m.max_ratio
            ),
            None => format!(
                "Mesher(f_max_hz={:e}, cells_per_wavelength={}, max_ratio={})",
                m.f_max_hz, m.cells_per_wavelength, m.max_ratio
            ),
        }
    }
}

// ============================================================================
// MeshGrid / MeshReport
// ============================================================================

type Axes<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// An inclusive node box `((i0, j0, k0), (i1, j1, k1))`.
type NodeTuple = ((usize, usize, usize), (usize, usize, usize));

fn axis_arrays<'py>(py: Python<'py>, v: &Vector3<Vec<f64>>) -> Axes<'py> {
    (
        Array1::from_vec(v.x.clone()).into_pyarray(py),
        Array1::from_vec(v.y.clone()).into_pyarray(py),
        Array1::from_vec(v.z.clone()).into_pyarray(py),
    )
}

/// A rectilinear grid in metres: cell widths and line coordinates per axis, PML cells per face.
#[pyclass(name = "MeshGrid", module = "em_lab.ec_fdtd_3d", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyMeshGrid {
    pub(crate) inner: MeshGrid,
}

#[pymethods]
impl PyMeshGrid {
    /// A uniform grid of `size` cells of `cell` metres from `origin`, with `pml` cells on each
    /// face (inside `size`). Mesh onto it with `Mesher.mesh_onto`.
    #[staticmethod]
    #[pyo3(signature = (origin, cell, size, pml = (0, 0, 0)))]
    fn uniform(
        origin: Vec3,
        cell: Vec3,
        size: (usize, usize, usize),
        pml: (usize, usize, usize),
    ) -> PyResult<Self> {
        let pml = Vector3::new(pml.0, pml.1, pml.2);
        let inner = MeshGrid::uniform(
            v3(origin),
            v3(cell),
            Vector3::new(size.0, size.1, size.2),
            FaceSpec::new(pml, pml),
        )
        .map_err(fdtd_err_to_py)?;
        Ok(Self { inner })
    }

    /// Cells per axis `(nx, ny, nz)`, PML included.
    #[getter]
    fn size(&self) -> (usize, usize, usize) {
        let s = self.inner.size;
        (s.x, s.y, s.z)
    }

    /// Grid line coordinates `(x, y, z)` in metres (`n + 1` per axis).
    #[getter]
    fn lines<'py>(&self, py: Python<'py>) -> Axes<'py> {
        axis_arrays(py, &self.inner.lines)
    }

    /// Cell widths `(dx, dy, dz)` in metres (`n` per axis).
    #[getter]
    fn spacing<'py>(&self, py: Python<'py>) -> Axes<'py> {
        axis_arrays(py, &self.inner.spacing)
    }

    /// PML cells `((-x, -y, -z), (+x, +y, +z))`.
    #[getter]
    fn pml(&self) -> ((usize, usize, usize), (usize, usize, usize)) {
        let b = self.inner.boundary_cells;
        ((b.neg.x, b.neg.y, b.neg.z), (b.pos.x, b.pos.y, b.pos.z))
    }

    /// The whole domain `((x0, y0, z0), (x1, y1, z1))` in metres, PML included.
    #[getter]
    fn bounds(&self) -> (Vec3, Vec3) {
        aabb_tuple(self.inner.bounds())
    }

    /// The narrowest cell on each axis, in metres.
    #[getter]
    fn min_spacing(&self) -> Vec3 {
        let min = |w: &Vec<f64>| w.iter().copied().fold(f64::INFINITY, f64::min);
        let s = &self.inner.spacing;
        (min(&s.x), min(&s.y), min(&s.z))
    }

    /// The grid line nearest `coord` on `axis`: `(index, line - coord)`.
    fn nearest_line(&self, axis: &str, coord: f64) -> PyResult<(usize, f64)> {
        Ok(self.inner.nearest_line(parse_axis(axis)?, coord))
    }

    /// The cell `(i, j, k)` containing `point` (metres).
    fn cell_at(&self, point: Vec3) -> PyResult<(usize, usize, usize)> {
        let c = self.inner.cell_at(v3(point)).map_err(fdtd_err_to_py)?;
        Ok((c.x, c.y, c.z))
    }

    /// Centre coordinate of cell `index` on `axis`, in metres.
    fn cell_center(&self, axis: &str, index: usize) -> PyResult<f64> {
        let axis = parse_axis(axis)?;
        if index >= *self.inner.size.get_axis(axis) {
            return Err(PyValueError::new_err(format!(
                "cell {index} is outside the {} axis ({} cells)",
                axis.label(),
                self.inner.size.get_axis(axis)
            )));
        }
        Ok(self.inner.cell_center(axis, index))
    }

    /// The largest ratio between neighbouring cells on `axis`.
    fn max_ratio(&self, axis: &str) -> PyResult<f64> {
        Ok(self.inner.max_ratio_on_axis(parse_axis(axis)?))
    }

    fn __repr__(&self) -> String {
        let s = self.inner.size;
        format!("MeshGrid({}x{}x{})", s.x, s.y, s.z)
    }
}

/// What meshing produced: the grid, per-cell materials, warnings, and a trace of what each
/// declaration became.
#[pyclass(name = "MeshReport", module = "em_lab.ec_fdtd_3d", frozen)]
pub struct PyMeshReport {
    pub(crate) inner: MeshReport,
}

#[pymethods]
impl PyMeshReport {
    #[getter]
    fn grid(&self) -> PyMeshGrid {
        PyMeshGrid {
            inner: self.inner.grid.clone(),
        }
    }

    /// Guideline violations, large snaps and shapes that lost all their cells.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }

    /// Where the grid breaks a PIT-007 rule the mesher enabled (also among the warnings).
    #[getter]
    fn violations(&self) -> Vec<String> {
        self.inner.violations.iter().map(ToString::to_string).collect()
    }

    /// `True` when there are no warnings.
    #[getter]
    fn is_clean(&self) -> bool {
        self.inner.is_clean()
    }

    /// Dominant material index per cell, shape `(nz, ny, nx)` (`0` is air).
    #[getter]
    fn cell_materials<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<u16>> {
        self.inner.cell_materials.clone().into_pyarray(py)
    }

    /// Fraction of each cell's samples taken by its dominant material, shape `(nz, ny, nx)`.
    #[getter]
    fn dominant_fraction<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        self.inner.dominant_fraction().into_pyarray(py)
    }

    /// Readable summary of what declaration `id` became on the grid, or `None`.
    fn trace(&self, id: &PySceneId) -> Option<String> {
        self.inner.trace(id.inner).map(ToString::to_string)
    }

    /// The node box `((i0, j0, k0), (i1, j1, k1))` declaration `id` snapped to (inclusive).
    fn cells_of(&self, id: &PySceneId) -> Option<NodeTuple> {
        self.inner.trace(id.inner).map(|t| {
            let (lo, hi) = (t.cells.lo, t.cells.hi);
            ((lo.x, lo.y, lo.z), (hi.x, hi.y, hi.z))
        })
    }

    /// The box `id` snapped to in metres (features only), or `None`.
    fn snapped(&self, id: &PySceneId) -> Option<(Vec3, Vec3)> {
        self.inner
            .trace(id.inner)
            .and_then(|t| t.snapped)
            .map(aabb_tuple)
    }

    /// Readable summaries of every declaration.
    fn traces(&self) -> Vec<String> {
        self.inner.traces().map(ToString::to_string).collect()
    }

    fn __repr__(&self) -> String {
        let s = self.inner.grid.size;
        format!(
            "MeshReport(grid {}x{}x{}, {} warnings)",
            s.x,
            s.y,
            s.z,
            self.inner.warnings.len()
        )
    }
}

// ============================================================================
// Baked feature handles
// ============================================================================

/// A probe declared on a `ContinuousScene`, baked: its GPU `handle` and the `scale` that turns
/// raw samples into physical units (for example the cell count of a voltage line).
#[pyclass(name = "ScaledProbe", module = "em_lab.ec_fdtd_3d")]
#[derive(Clone)]
pub struct PyScaledProbe {
    pub(crate) inner: ScaledProbe,
}

#[pymethods]
impl PyScaledProbe {
    #[getter]
    fn handle(&self) -> PyProbeHandle {
        PyProbeHandle {
            inner: self.inner.handle.clone(),
        }
    }

    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }

    #[getter]
    fn label(&self) -> String {
        self.inner.handle.label().to_owned()
    }

    /// `(times, values)` in physical units, as float64 arrays.
    fn history<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let (t, v): (Vec<f64>, Vec<f64>) = self.inner.history().into_iter().unzip();
        (
            Array1::from_vec(t).into_pyarray(py),
            Array1::from_vec(v).into_pyarray(py),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "ScaledProbe('{}', scale={})",
            self.inner.handle.label(),
            self.inner.scale
        )
    }
}

/// A lumped port declared on a `ContinuousScene`, baked: its source (if driven), its voltage and
/// current probes, and its impedance.
#[pyclass(name = "LumpedPort", module = "em_lab.ec_fdtd_3d")]
#[derive(Clone)]
pub struct PyLumpedPort {
    pub(crate) inner: LumpedPortHandle,
}

#[pymethods]
impl PyLumpedPort {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    /// The port's source, or `None` for a passive port.
    #[getter]
    fn source(&self) -> Option<PySourceHandle> {
        self.inner.source.map(|inner| PySourceHandle { inner })
    }

    #[getter]
    fn voltage(&self) -> PyScaledProbe {
        PyScaledProbe {
            inner: self.inner.voltage.clone(),
        }
    }

    #[getter]
    fn current(&self) -> PyScaledProbe {
        PyScaledProbe {
            inner: self.inner.current.clone(),
        }
    }

    #[getter]
    fn impedance_ohms(&self) -> f64 {
        self.inner.impedance_ohms
    }

    /// The source value that drives an open-circuit voltage `v_open` through the port's
    /// impedance (pass it to `Simulation.update_source`).
    fn source_value(&self, v_open: f64) -> f32 {
        self.inner.source_value(v_open)
    }

    /// `(v, i)` histories trimmed to the same length, as float64 arrays.
    fn vi_history<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let (v, i) = self.inner.extract_vi_from_history();
        (
            Array1::from_vec(v).into_pyarray(py),
            Array1::from_vec(i).into_pyarray(py),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "LumpedPort('{}', {} ohm, {})",
            self.inner.label,
            self.inner.impedance_ohms,
            if self.inner.source.is_some() {
                "driven"
            } else {
                "passive"
            }
        )
    }
}
