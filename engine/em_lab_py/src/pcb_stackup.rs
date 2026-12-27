//! `em_lab.pcb_stackup`: the layers of a board, shared by the line and via designs.

use pcb_stackup::{
    COPPER_CONDUCTIVITY_S_M, CopperWeight, DielectricKind, DielectricPreset,
    DielectricSummary, PcbStackup, StackupLayer, StackupLayerKind,
};
use pyo3::{
    exceptions::PyIndexError,
    prelude::*,
    types::{PyDict, PyTuple},
};

use crate::{
    fields::{class_repr, float_repr, set_fields, short_f64},
    value_err,
};

/// One layer of a `PcbStackup`: a copper signal or plane layer, or a dielectric.
#[pyclass(name = "StackupLayer", module = "em_lab.pcb_stackup", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyStackupLayer {
    inner: StackupLayer,
}

fn copper(mut layer: StackupLayer, conductivity: f32) -> PyStackupLayer {
    if let StackupLayerKind::Copper { conductivity_s_m, .. } = &mut layer.kind {
        *conductivity_s_m = conductivity;
    }
    PyStackupLayer { inner: layer }
}

fn changed_layer(
    mut layer: StackupLayer,
    function: &str,
    changes: Option<&Bound<'_, PyDict>>,
) -> PyResult<StackupLayer> {
    let name = layer.name.clone();
    set_fields(function, changes, |field, value| {
        match (field, &mut layer.kind) {
            ("name", _) => layer.name = value.extract()?,
            ("thickness_m", _) => layer.thickness_m = value.extract()?,
            ("conductivity_s_m", StackupLayerKind::Copper { conductivity_s_m, .. }) => {
                *conductivity_s_m = value.extract()?;
            }
            ("material", StackupLayerKind::Dielectric { material, .. }) => {
                *material = value.extract()?;
            }
            ("epsilon_r", StackupLayerKind::Dielectric { epsilon_r, .. }) => {
                *epsilon_r = value.extract()?;
            }
            ("loss_tangent", StackupLayerKind::Dielectric { loss_tangent, .. }) => {
                *loss_tangent = value.extract()?;
            }
            ("conductivity_s_m", _) => {
                return Err(value_err(format!("dielectric layer '{name}' has no {field}")));
            }
            ("material" | "epsilon_r" | "loss_tangent", _) => {
                return Err(value_err(format!("copper layer '{name}' has no {field}")));
            }
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(layer)
}

#[pymethods]
impl PyStackupLayer {
    /// Copper carrying traces. A `thickness_m` of 0 is an ideal sheet.
    #[staticmethod]
    #[pyo3(signature = (name, thickness_m, conductivity_s_m = COPPER_CONDUCTIVITY_S_M))]
    fn signal(name: &str, thickness_m: f64, conductivity_s_m: f32) -> Self {
        copper(StackupLayer::signal(name, thickness_m), conductivity_s_m)
    }

    /// A solid reference plane.
    #[staticmethod]
    #[pyo3(signature = (name, thickness_m, conductivity_s_m = COPPER_CONDUCTIVITY_S_M))]
    fn plane(name: &str, thickness_m: f64, conductivity_s_m: f32) -> Self {
        copper(StackupLayer::plane(name, thickness_m), conductivity_s_m)
    }

    /// Copper carrying traces with ground poured round them: ground for the layers beside it too.
    #[staticmethod]
    #[pyo3(signature = (name, thickness_m, conductivity_s_m = COPPER_CONDUCTIVITY_S_M))]
    fn poured_signal(name: &str, thickness_m: f64, conductivity_s_m: f32) -> Self {
        copper(StackupLayer::poured_signal(name, thickness_m), conductivity_s_m)
    }

    /// A dielectric of `material` (by default, `name`). A solder mask can only be the top or
    /// bottom layer, and is draped over the copper next to it. `loss_tangent` is the one at
    /// 10 GHz. Only vias use it, in 2.5D and 3D.
    #[staticmethod]
    #[pyo3(signature = (name, thickness_m, epsilon_r, material = None, solder_mask = false, loss_tangent = None))]
    fn dielectric(
        name: &str,
        thickness_m: f64,
        epsilon_r: f32,
        material: Option<&str>,
        solder_mask: bool,
        loss_tangent: Option<f32>,
    ) -> Self {
        let kind = if solder_mask {
            DielectricKind::SolderMask
        } else {
            DielectricKind::Dielectric
        };
        let material = material.unwrap_or(name);
        Self {
            inner: StackupLayer::dielectric(name, material, thickness_m, epsilon_r, kind)
                .with_loss_tangent(loss_tangent),
        }
    }

    /// `'signal'`, `'poured_signal'`, `'plane'`, `'dielectric'` or `'solder_mask'`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner.kind {
            StackupLayerKind::Copper { content, .. } if content.is_plane() => "plane",
            StackupLayerKind::Copper { content, .. } if content.has_ground() => "poured_signal",
            StackupLayerKind::Copper { .. } => "signal",
            StackupLayerKind::Dielectric { kind: DielectricKind::Dielectric, .. } => "dielectric",
            StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, .. } => "solder_mask",
        }
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn thickness_m(&self) -> f64 {
        self.inner.thickness_m
    }

    #[getter]
    fn is_copper(&self) -> bool {
        self.inner.is_copper()
    }

    /// `None` for a dielectric.
    #[getter]
    fn conductivity_s_m(&self) -> Option<f64> {
        match self.inner.kind {
            StackupLayerKind::Copper { conductivity_s_m, .. } => Some(short_f64(conductivity_s_m)),
            StackupLayerKind::Dielectric { .. } => None,
        }
    }

    /// `None` for copper.
    #[getter]
    fn epsilon_r(&self) -> Option<f64> {
        self.inner.epsilon_r().map(short_f64)
    }

    /// `None` for copper, and if it isn't known.
    #[getter]
    fn loss_tangent(&self) -> Option<f64> {
        self.inner.loss_tangent().map(short_f64)
    }

    /// `None` for copper.
    #[getter]
    fn material(&self) -> Option<&str> {
        match &self.inner.kind {
            StackupLayerKind::Dielectric { material, .. } => Some(material),
            StackupLayerKind::Copper { .. } => None,
        }
    }

    /// A copy with the given fields changed. The kind of layer stays.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_layer(self.inner.clone(), "replace", changes).map(|inner| Self { inner })
    }

    fn __repr__(&self) -> String {
        let l = &self.inner;
        let mut fields = vec![
            ("name", format!("{:?}", l.name)),
            ("thickness_m", float_repr(l.thickness_m)),
        ];
        if let StackupLayerKind::Dielectric { material, epsilon_r, loss_tangent, kind } = &l.kind {
            fields.push(("epsilon_r", format!("{epsilon_r:?}")));
            fields.push(("material", format!("{material:?}")));
            if *kind == DielectricKind::SolderMask {
                fields.push(("solder_mask", "True".to_owned()));
            }
            if let Some(tan) = loss_tangent {
                fields.push(("loss_tangent", format!("{tan:?}")));
            }
        }
        let constructor = if l.is_copper() { self.kind() } else { "dielectric" };
        class_repr(&format!("StackupLayer.{constructor}"), &fields)
    }
}

/// The dielectric between two copper layers, as one slab.
#[pyclass(name = "DielectricSummary", module = "em_lab.pcb_stackup", frozen, eq, get_all)]
#[derive(PartialEq)]
pub struct PyDielectricSummary {
    total_thickness_m: f64,
    effective_er: f64,
    max_er: f64,
    layer_count: usize,
    is_homogeneous: bool,
}

impl From<DielectricSummary> for PyDielectricSummary {
    fn from(s: DielectricSummary) -> Self {
        Self {
            total_thickness_m: s.total_thickness_m,
            effective_er: s.effective_er,
            max_er: short_f64(s.max_er),
            layer_count: s.layer_count,
            is_homogeneous: s.is_homogeneous,
        }
    }
}

#[pymethods]
impl PyDielectricSummary {
    fn __repr__(&self) -> String {
        class_repr(
            "DielectricSummary",
            &[
                ("total_thickness_m", float_repr(self.total_thickness_m)),
                ("effective_er", float_repr(self.effective_er)),
                ("max_er", float_repr(self.max_er)),
                ("layer_count", self.layer_count.to_string()),
                ("is_homogeneous", if self.is_homogeneous { "True" } else { "False" }.to_owned()),
            ],
        )
    }
}

/// A board's layers from top (index 0) to bottom. Immutable, and always valid: an impossible
/// stackup raises `ValueError` when it is made.
#[pyclass(name = "PcbStackup", module = "em_lab.pcb_stackup", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPcbStackup {
    pub(crate) inner: PcbStackup,
}

fn stackup(inner: PcbStackup) -> PyResult<PyPcbStackup> {
    inner.validate().map_err(value_err)?;
    Ok(PyPcbStackup { inner })
}

#[pymethods]
impl PyPcbStackup {
    #[new]
    fn new(layers: Vec<PyStackupLayer>) -> PyResult<Self> {
        stackup(PcbStackup {
            layers: layers.into_iter().map(|l| l.inner).collect(),
        })
    }

    /// Signal, substrate, ground. `coverlay = (thickness_m, epsilon_r)` adds a solder mask.
    #[staticmethod]
    #[pyo3(signature = (substrate_height_m, epsilon_r, copper_thickness_m, coverlay = None))]
    fn microstrip_2layer(
        substrate_height_m: f64,
        epsilon_r: f32,
        copper_thickness_m: f64,
        coverlay: Option<(f64, f32)>,
    ) -> PyResult<Self> {
        stackup(PcbStackup::microstrip_2layer(
            substrate_height_m,
            epsilon_r,
            copper_thickness_m,
            coverlay,
        ))
    }

    /// Ground, dielectric, signal, dielectric, ground.
    #[staticmethod]
    fn stripline_3layer(
        height_below_m: f64,
        er_below: f32,
        height_above_m: f64,
        er_above: f32,
        copper_thickness_m: f64,
    ) -> PyResult<Self> {
        stackup(PcbStackup::stripline_3layer(
            height_below_m,
            er_below,
            height_above_m,
            er_above,
            copper_thickness_m,
        ))
    }

    /// Signal, prepreg, ground, core, ground, prepreg, signal.
    #[staticmethod]
    fn standard_4layer(
        prepreg_height_m: f64,
        prepreg_er: f32,
        core_height_m: f64,
        core_er: f32,
        copper_thickness_m: f64,
    ) -> PyResult<Self> {
        stackup(PcbStackup::standard_4layer(
            prepreg_height_m,
            prepreg_er,
            core_height_m,
            core_er,
            copper_thickness_m,
        ))
    }

    /// Copper layers signal, ground, signal, ground, signal, ground, on FR-4.
    #[staticmethod]
    fn standard_6layer(copper_thickness_m: f64) -> PyResult<Self> {
        stackup(PcbStackup::standard_6layer(copper_thickness_m))
    }

    /// The layers, top to bottom.
    #[getter]
    fn layers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.inner.layers.iter().map(|l| PyStackupLayer { inner: l.clone() }),
        )
    }

    fn __len__(&self) -> usize {
        self.inner.layers.len()
    }

    /// A copy with fields of layer `index` changed, as by `StackupLayer.replace`.
    #[pyo3(signature = (index, **changes))]
    fn replace_layer(&self, index: usize, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = self.inner.clone();
        let count = inner.layers.len();
        let layer = inner
            .layers
            .get_mut(index)
            .ok_or_else(|| PyIndexError::new_err(format!("layer {index} of {count}")))?;
        *layer = changed_layer(layer.clone(), "replace_layer", changes)?;
        stackup(inner)
    }

    /// A copy with every copper layer `thickness_m` thick.
    fn with_copper_thickness(&self, thickness_m: f64) -> PyResult<Self> {
        let mut inner = self.inner.clone();
        inner.set_all_copper_thickness_m(thickness_m);
        stackup(inner)
    }

    #[getter]
    fn total_thickness_m(&self) -> f64 {
        self.inner.total_thickness_m()
    }

    #[getter]
    fn max_epsilon_r(&self) -> f64 {
        short_f64(self.inner.max_epsilon_r())
    }

    /// `(bottom, top)` height of each layer above the bottom of the board, in `layers` order.
    fn z_spans_from_bottom(&self) -> Vec<(f64, f64)> {
        self.inner.z_spans_from_bottom()
    }

    fn signal_layer_indices(&self) -> Vec<usize> {
        self.inner.signal_layer_indices()
    }

    fn plane_layer_indices(&self) -> Vec<usize> {
        self.inner.plane_layer_indices()
    }

    /// The upper and lower of exactly two signal layers with no plane between them, as broadside
    /// traces need. Raises `ValueError` for any other stackup.
    fn broadside_layers(&self) -> PyResult<(usize, usize)> {
        self.inner.broadside_layers().map(|[upper, lower]| (upper, lower)).map_err(value_err)
    }

    fn nearest_plane_above(&self, index: usize) -> Option<usize> {
        self.inner.nearest_plane_above(index.min(self.inner.layers.len()))
    }

    fn nearest_plane_below(&self, index: usize) -> Option<usize> {
        self.inner.nearest_plane_below(index.min(self.inner.layers.len()))
    }

    /// The dielectric between layers `top` and `bottom`, or `None` if there is none.
    fn dielectric_between(&self, top: usize, bottom: usize) -> Option<PyDielectricSummary> {
        self.inner.dielectric_between(top, bottom).map(Into::into)
    }

    /// The dielectric covering signal layer `index`, or `None` if it is bare or under a plane.
    fn coverlay_above(&self, index: usize) -> Option<PyDielectricSummary> {
        self.inner
            .coverlay_above(index.min(self.inner.layers.len()))
            .map(Into::into)
    }

    pub(crate) fn __repr__(&self) -> String {
        let layers: Vec<_> = self.inner.layers.iter().map(|l| format!("{:?}", l.name)).collect();
        format!(
            "PcbStackup([{}], total_thickness_m={:?})",
            layers.join(", "),
            self.inner.total_thickness_m()
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let (epsilon_r, loss_tangent) = (PyDict::new(m.py()), PyDict::new(m.py()));
    for preset in DielectricPreset::ALL {
        epsilon_r.set_item(preset.name(), short_f64(preset.epsilon_r()))?;
        loss_tangent.set_item(preset.name(), short_f64(preset.loss_tangent()))?;
    }
    m.add("DIELECTRIC_EPSILON_R", epsilon_r)?;
    m.add("DIELECTRIC_LOSS_TANGENT", loss_tangent)?;
    m.add("COPPER_CONDUCTIVITY_S_M", COPPER_CONDUCTIVITY_S_M)?;
    m.add("COPPER_OZ_M", CopperWeight::OneOz.thickness_m())?;
    m.add_class::<PyStackupLayer>()?;
    m.add_class::<PyDielectricSummary>()?;
    m.add_class::<PyPcbStackup>()?;
    Ok(())
}
