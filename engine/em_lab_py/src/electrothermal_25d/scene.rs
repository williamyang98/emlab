//! Materials, shapes, and the scene that they are in.

use electrothermal_25d::{
    Barrel, Contact, ContinuousScene25d, Fill, HeatSource, LayerId, Material25d, MaterialId, NetId, Pads, PlanarShape, Port,
    SeriesResistor, SheetOp,
};
use numpy::{AllowTypeChange, PyArrayLike2};
use pyo3::{
    prelude::*,
    types::{PyAny, PyDict},
};

use super::{Point, checked, layer_pair, to_py};
use crate::{
    fields::{class_repr, float_repr, set_fields},
    value_err,
};

/// How well something conducts current and heat.
#[pyclass(name = "Material25d", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyMaterial25d {
    inner: Material25d,
}

impl From<Material25d> for PyMaterial25d {
    fn from(inner: Material25d) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyMaterial25d {
    #[new]
    #[pyo3(signature = (name, *, conductivity_s_m, heat_w_mk, resistance_per_k = 0.0))]
    fn new(name: String, conductivity_s_m: f64, heat_w_mk: (f64, f64), resistance_per_k: f64) -> Self {
        Material25d { name, conductivity_s_m, resistance_per_k, heat_w_mk: heat_w_mk.into() }.into()
    }

    #[staticmethod]
    fn copper() -> Self {
        Material25d::copper().into()
    }

    #[staticmethod]
    fn solder() -> Self {
        Material25d::solder().into()
    }

    #[staticmethod]
    fn brass() -> Self {
        Material25d::brass().into()
    }

    #[staticmethod]
    fn fr4() -> Self {
        Material25d::fr4().into()
    }

    #[staticmethod]
    fn air() -> Self {
        Material25d::air().into()
    }

    #[staticmethod]
    fn insulator(name: String, through_w_mk: f64, along_w_mk: f64) -> Self {
        Material25d::insulator(name, through_w_mk, along_w_mk).into()
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn conductivity_s_m(&self) -> f64 {
        self.inner.conductivity_s_m
    }

    #[getter]
    fn resistance_per_k(&self) -> f64 {
        self.inner.resistance_per_k
    }

    #[getter]
    fn heat_w_mk(&self) -> (f64, f64) {
        self.inner.heat_w_mk.into()
    }

    fn resistance_at(&self, celsius: f64) -> f64 {
        self.inner.resistance_at(celsius)
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Material25d",
            &[
                ("name", format!("{:?}", self.inner.name)),
                ("conductivity_s_m", float_repr(self.inner.conductivity_s_m)),
                ("heat_w_mk", format!("{:?}", self.heat_w_mk())),
                ("resistance_per_k", float_repr(self.inner.resistance_per_k)),
            ],
        )
    }
}

/// A flat shape in metres.
#[pyclass(name = "PlanarShape", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPlanarShape {
    inner: PlanarShape,
}

fn shape(inner: PlanarShape) -> PyResult<PyPlanarShape> {
    if inner.has_valid_size() { Ok(PyPlanarShape { inner }) } else { Err(value_err("a shape needs a size that isn't negative")) }
}

fn ring(vertices: &PyArrayLike2<'_, f64, AllowTypeChange>) -> PyResult<Vec<[f64; 2]>> {
    let vertices = vertices.as_array();
    if vertices.ncols() != 2 || vertices.nrows() < 3 {
        return Err(value_err("a polygon needs three or more (x, y) pairs"));
    }
    Ok(vertices.rows().into_iter().map(|v| [v[0], v[1]]).collect())
}

#[pymethods]
impl PyPlanarShape {
    #[staticmethod]
    #[pyo3(signature = (min, max, *, corner_radius_m = 0.0, rotation_rad = 0.0))]
    fn rect(min: Point, max: Point, corner_radius_m: f64, rotation_rad: f64) -> PyResult<Self> {
        let mut rect = PlanarShape::rect(min.into(), max.into());
        if let PlanarShape::RoundedRect { corner_radius_m: radius, rotation_rad: rotation, .. } = &mut rect {
            (*radius, *rotation) = (corner_radius_m, rotation_rad);
        }
        shape(rect)
    }

    #[staticmethod]
    fn circle(center: Point, radius_m: f64) -> PyResult<Self> {
        shape(PlanarShape::circle(center.into(), radius_m))
    }

    #[staticmethod]
    fn trace(a: Point, b: Point, width_m: f64) -> PyResult<Self> {
        shape(PlanarShape::trace(a.into(), b.into(), width_m))
    }

    #[staticmethod]
    #[pyo3(signature = (outer, holes = vec![]))]
    fn polygon(
        outer: PyArrayLike2<'_, f64, AllowTypeChange>,
        holes: Vec<PyArrayLike2<'_, f64, AllowTypeChange>>,
    ) -> PyResult<Self> {
        shape(PlanarShape::Polygon { outer: ring(&outer)?, holes: holes.iter().map(ring).collect::<PyResult<_>>()? })
    }

    #[getter]
    fn aabb(&self) -> (Point, Point) {
        let (min, max) = self.inner.aabb();
        (min.into(), max.into())
    }

    fn contains(&self, point: Point) -> bool {
        self.inner.contains_point(point.into())
    }

    fn moved_by(&self, by: Point) -> Self {
        Self { inner: self.inner.moved_by(by.into()) }
    }

    fn __repr__(&self) -> String {
        format!("PlanarShape({:?})", self.inner)
    }
}

/// Layers by their place from the top, with a shape on each.
type PyPads = Vec<(usize, PyPlanarShape)>;

#[derive(FromPyObject)]
enum PadsArg {
    One((usize, PyPlanarShape)),
    Many(PyPads),
}

impl From<PadsArg> for Pads {
    fn from(pads: PadsArg) -> Self {
        let pads = match pads {
            PadsArg::One(pad) => vec![pad],
            PadsArg::Many(pads) => pads,
        };
        pads.into_iter().map(|(layer, shape)| (LayerId(layer as u32), shape.inner)).collect()
    }
}

fn pads_to_py(pads: &Pads) -> PyPads {
    pads.iter().map(|(layer, shape)| (layer.index(), PyPlanarShape { inner: shape.clone() })).collect()
}

/// Where something touches the copper of a net.
#[pyclass(name = "Contact", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyContact {
    net: String,
    pads: Pads,
}

#[pymethods]
impl PyContact {
    #[new]
    fn new(net: String, pads: PadsArg) -> Self {
        Self { net, pads: pads.into() }
    }

    #[getter]
    fn net(&self) -> &str {
        &self.net
    }

    #[getter]
    fn pads(&self) -> PyPads {
        pads_to_py(&self.pads)
    }

    fn __repr__(&self) -> String {
        format!("Contact({:?}, {} pads)", self.net, self.pads.len())
    }
}

/// The contacts of one side of a port.
#[derive(FromPyObject)]
enum SideArg {
    One(PyContact),
    Many(Vec<PyContact>),
}

/// A tube that joins sheets, such as a via.
#[pyclass(name = "Barrel", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyBarrel {
    /// With ids that mean nothing outside of a scene.
    inner: Barrel,
    net: Option<String>,
    material: Material25d,
    /// With the section of each (m²).
    fill: Vec<(Material25d, f64)>,
}

impl PyBarrel {
    fn changed(mut self, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "center" => {
                    let ([x, y], to) = (self.inner.center(), value.extract::<Point>()?);
                    self.inner.ends = if self.inner.is_slot() {
                        self.inner.ends.map(|end| [end[0] + to.0 - x, end[1] + to.1 - y])
                    } else {
                        [to.into(); 2]
                    };
                }
                "ends" => {
                    let (from, to): (Point, Point) = value.extract()?;
                    self.inner.ends = [from.into(), to.into()];
                }
                "diameter_m" => self.inner.diameter_m = value.extract()?,
                "wall_m" => self.inner.wall_m = value.extract()?,
                "layers" => self.inner.layers = <[usize; 2]>::from(value.extract::<(usize, usize)>()?).map(|k| LayerId(k as u32)),
                "net" => self.net = value.extract()?,
                "material" => self.material = value.extract::<PyMaterial25d>()?.inner,
                "fill" => {
                    let fill: Vec<(PyMaterial25d, f64)> = value.extract()?;
                    self.fill = fill.into_iter().map(|(material, section_m2)| (material.inner, section_m2)).collect();
                }
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(self)
    }
}

#[pymethods]
impl PyBarrel {
    #[new]
    #[pyo3(signature = (center, diameter_m, wall_m, layers, net, **fields))]
    fn new(
        center: Point,
        diameter_m: f64,
        wall_m: f64,
        layers: (usize, usize),
        net: Option<String>,
        fields: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let layers = [layers.0, layers.1].map(|layer| LayerId(layer as u32));
        let inner = Barrel { ends: [center.into(); 2], diameter_m, wall_m, material: MaterialId::AIR, layers, net: None, fill: Vec::new() };
        Self { inner, net, material: Material25d::copper(), fill: Vec::new() }.changed("Barrel", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        self.clone().changed("replace", changes)
    }

    #[getter]
    fn center(&self) -> Point {
        self.inner.center().into()
    }

    #[getter]
    fn ends(&self) -> (Point, Point) {
        self.inner.ends.map(Into::into).into()
    }

    #[getter]
    fn diameter_m(&self) -> f64 {
        self.inner.diameter_m
    }

    #[getter]
    fn wall_m(&self) -> f64 {
        self.inner.wall_m
    }

    #[getter]
    fn layers(&self) -> (usize, usize) {
        layer_pair(self.inner.layers)
    }

    #[getter]
    fn net(&self) -> Option<&str> {
        self.net.as_deref()
    }

    #[getter]
    fn material(&self) -> PyMaterial25d {
        self.material.clone().into()
    }

    #[getter]
    fn fill(&self) -> Vec<(PyMaterial25d, f64)> {
        self.fill.iter().map(|(material, section_m2)| (material.clone().into(), *section_m2)).collect()
    }

    #[getter]
    fn section_m2(&self) -> f64 {
        self.inner.section_m2()
    }

    #[getter]
    fn inner_section_m2(&self) -> f64 {
        self.inner.inner_section_m2()
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Barrel",
            &[
                ("center", format!("{:?}", self.center())),
                ("diameter_m", float_repr(self.inner.diameter_m)),
                ("wall_m", float_repr(self.inner.wall_m)),
                ("layers", format!("{:?}", self.layers())),
                ("net", self.net.as_ref().map_or_else(|| "None".to_owned(), |net| format!("{net:?}"))),
            ],
        )
    }
}

/// One shape on a sheet.
#[pyclass(name = "SheetOp", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PySheetOp {
    net: Option<String>,
    shape: PyPlanarShape,
    is_removed: bool,
}

/// A sheet or a dielectric of a scene.
#[pyclass(name = "Layer", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyLayer {
    name: String,
    thickness_m: f64,
    fill: PyMaterial25d,
    conductor: Option<PyMaterial25d>,
    ops: Vec<PySheetOp>,
}

/// A port of a scene.
#[pyclass(name = "Port", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyPort {
    name: String,
    plus: Vec<PyContact>,
    minus: Vec<PyContact>,
}

/// A resistor of a scene.
#[pyclass(name = "SeriesResistor", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PySeriesResistor {
    name: String,
    ends: (PyContact, PyContact),
    resistance_ohm: f64,
}

/// A heat source of a scene.
#[pyclass(name = "HeatSource", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyHeatSource {
    name: String,
    pads: PyPads,
}

/// Layers from the top, shapes of copper on them, and what joins or touches these.
#[pyclass(name = "ContinuousScene25d", module = "em_lab.electrothermal_25d", from_py_object)]
#[derive(Clone)]
pub struct PyContinuousScene25d {
    pub(crate) inner: ContinuousScene25d,
}

impl PyContinuousScene25d {
    fn declared_net(&mut self, name: &str) -> NetId {
        self.inner.net_by_name(name).unwrap_or_else(|| self.inner.add_net(name))
    }

    fn net(&self, name: &str) -> PyResult<NetId> {
        let unknown = || value_err(format!("unknown net '{name}': the scene has {:?}", self.inner.nets()));
        self.inner.net_by_name(name).ok_or_else(unknown)
    }

    fn material(&mut self, material: &PyMaterial25d) -> MaterialId {
        let known = self.inner.materials().iter().position(|other| *other == material.inner);
        known.map_or_else(|| self.inner.add_material(material.inner.clone()), |index| MaterialId(index as u32))
    }

    fn layer(&self, layer: usize) -> PyResult<LayerId> {
        Ok(LayerId(checked(layer, self.inner.layers().len(), "layer")? as u32))
    }

    fn contact(&self, contact: PyContact) -> PyResult<Contact> {
        for (layer, _) in &contact.pads {
            self.layer(layer.index())?;
        }
        Ok(Contact { net: self.net(&contact.net)?, pads: contact.pads })
    }

    fn contacts(&self, side: SideArg) -> PyResult<Vec<Contact>> {
        let contacts = match side {
            SideArg::One(contact) => vec![contact],
            SideArg::Many(contacts) => contacts,
        };
        contacts.into_iter().map(|contact| self.contact(contact)).collect()
    }

    fn net_name(&self, net: NetId) -> String {
        self.inner.nets()[net.index()].clone()
    }

    fn material_to_py(&self, id: MaterialId) -> PyMaterial25d {
        self.inner.material(id).clone().into()
    }

    fn contact_to_py(&self, contact: &Contact) -> PyContact {
        PyContact { net: self.net_name(contact.net), pads: contact.pads.clone() }
    }
}

#[pymethods]
impl PyContinuousScene25d {
    #[new]
    fn new() -> Self {
        Self { inner: ContinuousScene25d::new() }
    }

    fn add_net(&mut self, net: &str) {
        self.declared_net(net);
    }

    #[pyo3(signature = (name, thickness_m, *, conductor = None, fill = None))]
    fn add_sheet(
        &mut self,
        name: String,
        thickness_m: f64,
        conductor: Option<PyMaterial25d>,
        fill: Option<PyMaterial25d>,
    ) -> usize {
        let conductor = self.material(&conductor.unwrap_or_else(PyMaterial25d::copper));
        let fill = self.material(&fill.unwrap_or_else(PyMaterial25d::air));
        self.inner.add_sheet(name, conductor, fill, thickness_m).index()
    }

    #[pyo3(signature = (name, thickness_m, material = None))]
    fn add_dielectric(&mut self, name: String, thickness_m: f64, material: Option<PyMaterial25d>) -> usize {
        let material = self.material(&material.unwrap_or_else(PyMaterial25d::fr4));
        self.inner.add_dielectric(name, material, thickness_m).index()
    }

    fn add_shape(&mut self, layer: usize, net: Option<&str>, shape: &PyPlanarShape) -> PyResult<()> {
        let layer = self.layer(layer)?;
        let net = net.map(|net| self.declared_net(net));
        self.inner.add_shape(layer, net, shape.inner.clone());
        Ok(())
    }

    fn remove_shape(&mut self, layer: usize, shape: &PyPlanarShape) -> PyResult<()> {
        self.inner.remove_shape(self.layer(layer)?, shape.inner.clone());
        Ok(())
    }

    fn add_barrel(&mut self, barrel: PyBarrel) -> PyResult<usize> {
        for layer in barrel.inner.layers {
            self.layer(layer.index())?;
        }
        let net = barrel.net.as_deref().map(|net| self.net(net)).transpose()?;
        let material = self.material(&barrel.material.into());
        let fill = barrel.fill.into_iter().map(|(filling, section_m2)| Fill { material: self.material(&filling.into()), section_m2 });
        let fill = fill.collect();
        Ok(self.inner.add_barrel(Barrel { net, material, fill, ..barrel.inner }).index())
    }

    #[pyo3(signature = (name, plus, minus = None))]
    fn add_port(&mut self, name: String, plus: SideArg, minus: Option<SideArg>) -> PyResult<usize> {
        let plus = self.contacts(plus)?;
        let minus = minus.map_or_else(|| Ok(Vec::new()), |minus| self.contacts(minus))?;
        Ok(self.inner.add_port(name, plus, minus).index())
    }

    fn add_resistor(&mut self, name: String, a: PyContact, b: PyContact, resistance_ohm: f64) -> PyResult<usize> {
        let ends = [self.contact(a)?, self.contact(b)?];
        Ok(self.inner.add_resistor(name, ends, resistance_ohm).index())
    }

    fn add_heat_source(&mut self, name: String, pads: PadsArg) -> PyResult<usize> {
        let pads = Pads::from(pads);
        for (layer, _) in &pads {
            self.layer(layer.index())?;
        }
        Ok(self.inner.add_heat_source(name, pads).index())
    }

    #[getter]
    fn outline(&self) -> Option<PyPlanarShape> {
        self.inner.outline.clone().map(|inner| PyPlanarShape { inner })
    }

    #[setter]
    fn set_outline(&mut self, outline: Option<PyPlanarShape>) {
        self.inner.outline = outline.map(|outline| outline.inner);
    }

    #[getter]
    fn nets(&self) -> Vec<String> {
        self.inner.nets().to_vec()
    }

    #[getter]
    fn layers(&self) -> Vec<PyLayer> {
        let op = |op: &SheetOp| PySheetOp {
            net: if let SheetOp::Add { net: Some(net), .. } = op { Some(self.net_name(*net)) } else { None },
            shape: PyPlanarShape { inner: op.shape().clone() },
            is_removed: matches!(op, SheetOp::Remove { .. }),
        };
        let layers = self.inner.layers().iter().map(|layer| PyLayer {
            name: layer.name.clone(),
            thickness_m: layer.thickness_m,
            fill: self.material_to_py(layer.fill),
            conductor: layer.conductor.map(|id| self.material_to_py(id)),
            ops: layer.ops.iter().map(op).collect(),
        });
        layers.collect()
    }

    #[getter]
    fn barrels(&self) -> Vec<PyBarrel> {
        let barrels = self.inner.barrels().iter().map(|barrel| PyBarrel {
            inner: Barrel { material: MaterialId::AIR, net: None, fill: Vec::new(), ..barrel.clone() },
            net: barrel.net.map(|net| self.net_name(net)),
            material: self.inner.material(barrel.material).clone(),
            fill: barrel.fill.iter().map(|fill| (self.inner.material(fill.material).clone(), fill.section_m2)).collect(),
        });
        barrels.collect()
    }

    #[getter]
    fn ports(&self) -> Vec<PyPort> {
        let side = |contacts: &[Contact]| contacts.iter().map(|contact| self.contact_to_py(contact)).collect();
        let port = |Port { name, plus, minus }: &Port| PyPort { name: name.clone(), plus: side(plus), minus: side(minus) };
        self.inner.ports().iter().map(port).collect()
    }

    #[getter]
    fn resistors(&self) -> Vec<PySeriesResistor> {
        let resistor = |SeriesResistor { name, ends: [a, b], resistance_ohm }: &SeriesResistor| PySeriesResistor {
            name: name.clone(),
            ends: (self.contact_to_py(a), self.contact_to_py(b)),
            resistance_ohm: *resistance_ohm,
        };
        self.inner.resistors().iter().map(resistor).collect()
    }

    #[getter]
    fn heat_sources(&self) -> Vec<PyHeatSource> {
        let source = |HeatSource { name, pads }: &HeatSource| PyHeatSource { name: name.clone(), pads: pads_to_py(pads) };
        self.inner.heat_sources().iter().map(source).collect()
    }

    fn distance_m(&self, upper: usize, lower: usize) -> PyResult<f64> {
        let (upper, lower) = (self.layer(upper)?, self.layer(lower)?);
        if upper >= lower {
            return Err(value_err("the second layer has to be below the first"));
        }
        Ok(self.inner.distance_m(upper, lower))
    }

    fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(to_py)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Self>().is_ok_and(|other| other.borrow().inner == self.inner)
    }

    fn __repr__(&self) -> String {
        let scene = &self.inner;
        format!(
            "ContinuousScene25d({} layers, {} nets, {} barrels, {} ports)",
            scene.layers().len(),
            scene.nets().len(),
            scene.barrels().len(),
            scene.ports().len()
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMaterial25d>()?;
    m.add_class::<PyPlanarShape>()?;
    m.add_class::<PyContact>()?;
    m.add_class::<PyBarrel>()?;
    m.add_class::<PySheetOp>()?;
    m.add_class::<PyLayer>()?;
    m.add_class::<PyPort>()?;
    m.add_class::<PySeriesResistor>()?;
    m.add_class::<PyHeatSource>()?;
    m.add_class::<PyContinuousScene25d>()
}
