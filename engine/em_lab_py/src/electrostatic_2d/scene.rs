//! Materials, shapes and the scene they are painted on.

use std::hash::{DefaultHasher, Hash, Hasher};

use electrostatic_2d::{Aabb2d, ContinuousScene2d, Material2d, NetId, Shape2d, ShapeId};
use numpy::{AllowTypeChange, PyArrayLike2};
use pyo3::{exceptions::PyTypeError, prelude::*, types::PyAny};

use super::{coord_system_name, find_net, parse_coord_system, to_py};
use crate::{fields::class_repr, value_err};

type Point = (f64, f64);

fn aabb_tuple(b: Aabb2d) -> (Point, Point) {
    (b.min.into(), b.max.into())
}

/// A box in metres: a `Shape2d` (its bounding box) or `((x0, y0), (x1, y1))`.
pub(super) fn parse_aabb(obj: &Bound<'_, PyAny>) -> PyResult<Aabb2d> {
    if let Ok(shape) = obj.cast::<PyShape2d>() {
        return Ok(shape.get().inner.aabb());
    }
    let (lo, hi): (Point, Point) = obj.extract().map_err(|_| {
        PyTypeError::new_err("expected a Shape2d or a box ((x0, y0), (x1, y1)) in metres")
    })?;
    Ok(Aabb2d::new(lo.into(), hi.into()))
}

/// Names a shape of one `ContinuousScene2d`, to label it or refine the mesh around it.
#[pyclass(name = "ShapeId", module = "em_lab.electrostatic_2d", frozen, eq, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyShapeId {
    pub(super) inner: ShapeId,
}

impl From<ShapeId> for PyShapeId {
    fn from(inner: ShapeId) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyShapeId {
    /// Position in painter's order.
    #[getter]
    fn index(&self) -> usize {
        self.inner.index()
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish()
    }

    fn __repr__(&self) -> String {
        format!("ShapeId({})", self.inner.0)
    }
}

/// A named lossless dielectric.
#[pyclass(name = "Material2d", module = "em_lab.electrostatic_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyMaterial2d {
    inner: Material2d,
}

#[pymethods]
impl PyMaterial2d {
    #[staticmethod]
    fn air() -> Self {
        Self { inner: Material2d::air() }
    }

    #[staticmethod]
    fn fr4() -> Self {
        Self { inner: Material2d::fr4() }
    }

    #[staticmethod]
    fn rogers_ro4350b() -> Self {
        Self { inner: Material2d::rogers_ro4350b() }
    }

    #[staticmethod]
    fn soldermask() -> Self {
        Self { inner: Material2d::soldermask() }
    }

    /// `color` is the viewer's RGBA tint.
    #[staticmethod]
    #[pyo3(signature = (name, epsilon_r, color = (0.5, 0.5, 0.5, 0.45)))]
    fn dielectric(name: &str, epsilon_r: f64, color: (f32, f32, f32, f32)) -> PyResult<Self> {
        let inner = Material2d::dielectric(name, epsilon_r, color.into());
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn epsilon_r(&self) -> f64 {
        self.inner.epsilon_r
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Material2d",
            &[
                ("name", format!("{:?}", self.inner.name)),
                ("epsilon_r", format!("{:?}", self.inner.epsilon_r)),
            ],
        )
    }
}

/// An area, or a zero-thickness line for an ideal conductor, in metres.
#[pyclass(name = "Shape2d", module = "em_lab.electrostatic_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyShape2d {
    inner: Shape2d,
}

fn shape(inner: Shape2d) -> PyResult<PyShape2d> {
    inner.validate().map_err(to_py)?;
    Ok(PyShape2d { inner })
}

#[pymethods]
impl PyShape2d {
    /// The rectangle from corner `min` to corner `max`.
    #[staticmethod]
    fn rect(min: Point, max: Point) -> PyResult<Self> {
        shape(Shape2d::rect(min.into(), max.into()))
    }

    #[staticmethod]
    fn circle(center: Point, radius: f64) -> PyResult<Self> {
        shape(Shape2d::circle(center.into(), radius))
    }

    /// The closed polygon through three or more `(x, y)` vertices.
    #[staticmethod]
    fn polygon(vertices: PyArrayLike2<'_, f64, AllowTypeChange>) -> PyResult<Self> {
        let vertices = vertices.as_array();
        if vertices.ncols() != 2 {
            return Err(value_err("vertices must be (x, y) pairs"));
        }
        shape(Shape2d::polygon(vertices.rows().into_iter().map(|v| [v[0], v[1]]).collect()))
    }

    /// A trapezoid with horizontal edges, such as an etched trace, centred on `x_center`.
    #[staticmethod]
    fn trapezoid(
        x_center: f64,
        y_bottom: f64,
        y_top: f64,
        w_bottom: f64,
        w_top: f64,
    ) -> PyResult<Self> {
        shape(Shape2d::trapezoid(x_center, y_bottom, y_top, w_bottom, w_top))
    }

    /// The zero-thickness line from `a` to `b`. Only a conductor can be one.
    #[staticmethod]
    fn segment(a: Point, b: Point) -> PyResult<Self> {
        shape(Shape2d::segment(a.into(), b.into()))
    }

    #[getter]
    fn is_segment(&self) -> bool {
        self.inner.is_segment()
    }

    /// Bounding box `((x0, y0), (x1, y1))` in metres.
    #[getter]
    fn aabb(&self) -> (Point, Point) {
        aabb_tuple(self.inner.aabb())
    }

    fn __repr__(&self) -> String {
        format!("Shape2d({:?})", self.inner)
    }
}

/// Dielectrics and conductors in metres, in painter's order: later shapes win. The background is
/// air. Conductors belong to a named net, and everything on one net is at one potential.
///
/// Mesh it with `Mesher2d().mesh(scene)`.
#[pyclass(name = "ContinuousScene2d", module = "em_lab.electrostatic_2d", from_py_object)]
#[derive(Clone)]
pub struct PyContinuousScene2d {
    pub(crate) inner: ContinuousScene2d,
}

impl PyContinuousScene2d {
    fn declared_net(&mut self, name: &str) -> NetId {
        self.inner
            .net_by_name(name)
            .unwrap_or_else(|| self.inner.add_net(name))
    }
}

#[pymethods]
impl PyContinuousScene2d {
    /// `'cartesian'` is an `(x, y)` section extruded along z; `'cylindrical'` is an `(r, z)`
    /// section revolved about `r = 0`.
    #[new]
    #[pyo3(signature = (coord_system = "cartesian"))]
    fn new(coord_system: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ContinuousScene2d::new(parse_coord_system(coord_system)?),
        })
    }

    #[getter]
    fn coord_system(&self) -> &'static str {
        coord_system_name(self.inner.coord_system())
    }

    /// Net names, in the order of capacitance matrices.
    #[getter]
    fn nets(&self) -> Vec<String> {
        self.inner.nets().to_vec()
    }

    /// Declares `net` unless the scene has it. `add_conductor` does this too, so it only matters
    /// for the order of `nets`.
    fn add_net(&mut self, net: &str) {
        self.declared_net(net);
    }

    /// Paints `shape` with `material` over the dielectrics before it.
    fn add_dielectric(&mut self, material: &PyMaterial2d, shape: &PyShape2d) -> PyShapeId {
        self.inner
            .add_dielectric(material.inner.clone(), shape.inner.clone())
            .into()
    }

    /// Adds `shape` to the conductors of `net`.
    fn add_conductor(&mut self, net: &str, shape: &PyShape2d) -> PyShapeId {
        let net = self.declared_net(net);
        self.inner.add_conductor(net, shape.inner.clone()).into()
    }

    /// Carves `shape` back to air, out of dielectrics and conductors alike.
    fn remove(&mut self, shape: &PyShape2d) -> PyShapeId {
        self.inner.remove(shape.inner.clone()).into()
    }

    /// Carves `shape` back to air only where the dielectric is `material`.
    fn remove_dielectric(&mut self, material: &PyMaterial2d, shape: &PyShape2d) -> PyShapeId {
        self.inner
            .remove_dielectric(material.inner.clone(), shape.inner.clone())
            .into()
    }

    /// Cuts `shape` out of the conductors of `net`, such as an antipad out of a ground plane.
    fn remove_conductor(&mut self, net: &str, shape: &PyShape2d) -> PyResult<PyShapeId> {
        let net = find_net(self.inner.nets(), net)?;
        Ok(self.inner.remove_conductor(net, shape.inner.clone()).into())
    }

    /// Names a shape for error messages.
    fn label(&mut self, id: &PyShapeId, label: &str) {
        self.inner.label(id.inner, label);
    }

    fn label_of(&self, id: &PyShapeId) -> Option<String> {
        self.inner.label_of(id.inner).map(str::to_owned)
    }

    /// The ids of every shape, in painter's order.
    fn shape_ids(&self) -> Vec<PyShapeId> {
        self.inner.shapes().map(|(id, _)| id.into()).collect()
    }

    /// The geometry of one declaration, or `None` if the scene has no such id.
    fn shape(&self, id: &PyShapeId) -> Option<PyShape2d> {
        self.inner.op(id.inner).map(|op| PyShape2d { inner: op.shape().clone() })
    }

    /// The net at a point, or `None` where there is no conductor.
    fn net_at(&self, point: Point) -> Option<&str> {
        self.inner
            .eval_conductor(point.into(), 0.0, 0.0)
            .and_then(|net| self.inner.net_name(net))
    }

    /// The permittivity at a point. A conductor does not change it.
    fn epsilon_r_at(&self, point: Point) -> f64 {
        self.inner
            .material(self.inner.eval_dielectric(point.into()))
            .map_or(1.0, |m| m.epsilon_r)
    }

    /// Bounding box of every shape, cutouts included, `((x0, y0), (x1, y1))` in metres. The mesh
    /// covers it.
    fn bounds(&self) -> PyResult<(Point, Point)> {
        self.inner.bounds().map(aabb_tuple).map_err(to_py)
    }

    /// Raises `ValueError` if a shape is invalid.
    fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(to_py)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "ContinuousScene2d({}, {} shapes, nets {:?})",
            self.coord_system(),
            self.inner.ops().len(),
            self.inner.nets()
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyShapeId>()?;
    m.add_class::<PyMaterial2d>()?;
    m.add_class::<PyShape2d>()?;
    m.add_class::<PyContinuousScene2d>()
}
