//! Sources, probes, lumped ports and far-field boxes declared on a [`DiscreteScene`] in index
//! space, and registered on the [`Simulation`] when the scene is baked.
//!
//! Each `add_*` on the scene returns a typed id. The same id then looks up the runtime handle on
//! the baked simulation:
//!
//! ```ignore
//! let port = scene.add_port(LumpedPortSpec::new("p1", Axis3D::Z, offset, size, 50.0))?;
//! let probe = scene.add_probe(ProbeSpec::point("ez", FieldComponent::Voltage(Axis3D::Z), at));
//! let mut sim = scene.bake_simulation(stream)?;
//! let p = sim.port(port).unwrap();
//! sim.update_source(p.source.unwrap(), p.source_value(1.0))?;
//! ```
//!
//! [`DiscreteScene`]: crate::DiscreteScene
//! [`Simulation`]: crate::Simulation

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    error::{FdtdError, FdtdResult},
    field_component::FieldComponent,
    lumped::LumpedElement,
    ntff::NtffProbeHandle,
    probes::{PortProbe, ProbeHandle, ProbeReduction, ProbeSpec},
    runner::{SourceHandle, SourceSpec},
};

macro_rules! scene_id {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub(crate) u32);

        impl $name {
            /// Position in the scene's list of this kind of feature.
            pub fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

scene_id!(
    /// A current source declared on a scene.
    SourceId
);
scene_id!(
    /// A probe declared on a scene.
    ProbeId
);
scene_id!(
    /// A lumped port declared on a scene.
    PortId
);
scene_id!(
    /// A far-field (NTFF) box declared on a scene.
    FarFieldId
);
scene_id!(
    /// A shape added to or removed from a [`ContinuousScene`](crate::ContinuousScene).
    ShapeId
);
scene_id!(
    /// A lumped R/L/C load declared on a [`ContinuousScene`](crate::ContinuousScene).
    LoadId
);
scene_id!(
    /// A transmission-line measurement plane (co-located V and I) declared on a scene.
    LinePortId
);

/// Any declaration in a [`ContinuousScene`](crate::ContinuousScene).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SceneId {
    Shape(ShapeId),
    Port(PortId),
    Load(LoadId),
    Source(SourceId),
    Probe(ProbeId),
    FarField(FarFieldId),
    LinePort(LinePortId),
}

macro_rules! scene_id_from {
    ($($variant:ident($ty:ty)),*) => {
        $(impl From<$ty> for SceneId {
            fn from(id: $ty) -> Self {
                Self::$variant(id)
            }
        })*
    };
}
scene_id_from!(
    Shape(ShapeId),
    Port(PortId),
    Load(LoadId),
    Source(SourceId),
    Probe(ProbeId),
    FarField(FarFieldId),
    LinePort(LinePortId)
);

impl std::fmt::Display for SceneId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, i) = match *self {
            Self::Shape(id) => ("shape", id.0),
            Self::Port(id) => ("port", id.0),
            Self::Load(id) => ("load", id.0),
            Self::Source(id) => ("source", id.0),
            Self::Probe(id) => ("probe", id.0),
            Self::FarField(id) => ("far field", id.0),
            Self::LinePort(id) => ("line port", id.0),
        };
        write!(f, "{kind} #{i}")
    }
}

/// A transmission-line measurement plane in index space: the voltage between two conductors
/// and the current around the signal conductor, co-located on node plane `plane_index` along
/// `axis`.
///
/// The voltage is the line voltage across the gap at the plane. The current is the circuital
/// edge current around the signal over the two edge layers either side of the plane, halved,
/// so it is centred on the same node plane as the voltage.
#[derive(Clone, Debug, PartialEq)]
pub struct LinePortSpec {
    pub label: String,
    /// The propagation axis.
    pub axis: Axis3D,
    pub plane_index: usize,
    /// `FieldComponent::Voltage` along the gap axis, reduced with `Sum`.
    pub voltage: ProbeSpec,
    /// `FieldComponent::EdgeCurrent(axis)` over two layers along `axis`, reduced with `Sum`.
    pub current: ProbeSpec,
}

pub(crate) fn next_id(len: usize) -> FdtdResult<u32> {
    u32::try_from(len).map_err(|_| FdtdError::InvalidGeometry("too many scene features".into()))
}

/// A probe plus the factor that turns its reduced raw value into physical units (for example
/// `1 / edge length` to read an edge voltage as an electric field).
#[derive(Clone, Debug, PartialEq)]
pub struct ScaledProbeSpec {
    pub spec: ProbeSpec,
    pub scale: f64,
}

impl From<ProbeSpec> for ScaledProbeSpec {
    fn from(spec: ProbeSpec) -> Self {
        Self { spec, scale: 1.0 }
    }
}

/// A registered probe and its scale.
#[derive(Clone, Debug)]
pub struct ScaledProbe {
    pub handle: ProbeHandle,
    pub scale: f64,
}

impl ScaledProbe {
    /// `(time, value)` samples from the probe's CPU history, scaled.
    pub fn history(&self) -> Vec<(f64, f64)> {
        self.handle
            .history()
            .iter()
            .map(|s| (s.time, f64::from(s.value) * self.scale))
            .collect()
    }
}

/// A lumped port on a block of edges along `direction`: a resistor of `impedance_ohms`, a
/// Norton current source on the same edges (if `driven`), and a voltage and a current probe.
///
/// The block is `size` edges from `offset`: `size[direction]` edges in series, and
/// `size[u] × size[v]` in parallel across it.
#[derive(Clone, Debug, PartialEq)]
pub struct LumpedPortSpec {
    pub label: String,
    pub direction: Axis3D,
    pub offset: Vector3<u32>,
    pub size: Vector3<u32>,
    pub impedance_ohms: f32,
    pub driven: bool,
}

impl LumpedPortSpec {
    /// A driven port.
    pub fn new(
        label: impl Into<String>,
        direction: Axis3D,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        impedance_ohms: f32,
    ) -> Self {
        Self {
            label: label.into(),
            direction,
            offset,
            size,
            impedance_ohms,
            driven: true,
        }
    }

    /// The port without its source: a matched termination that still measures V and I.
    pub fn passive(mut self) -> Self {
        self.driven = false;
        self
    }

    /// Edges in parallel across the port.
    pub fn parallel_edges(&self) -> u32 {
        let (u, v) = self.direction.curl_axes();
        self.size.get_axis(u) * self.size.get_axis(v)
    }

    pub fn validate(&self, grid_size: Vector3<usize>) -> FdtdResult<()> {
        self.resistor()
            .validate(grid_size)
            .map_err(|e| FdtdError::InvalidPort(format!("port '{}': {e}", self.label)))
    }

    /// The port's resistor, baked with the scene's other lumped elements.
    pub fn resistor(&self) -> LumpedElement {
        LumpedElement::resistor(self.direction, self.offset, self.size, self.impedance_ohms)
    }

    /// The Norton source on the port's edges, if driven.
    pub fn source(&self) -> Option<SourceSpec> {
        self.driven.then(|| {
            let label = format!("{}/source", self.label);
            SourceSpec::new(label, self.offset, self.size, self.direction, 0.0)
        })
    }

    /// Voltage across the port: the mean edge voltage times the edges in series.
    pub fn voltage_probe(&self) -> ScaledProbeSpec {
        ScaledProbeSpec {
            spec: ProbeSpec::box_probe(
                format!("{}/v", self.label),
                FieldComponent::Voltage(self.direction),
                self.offset,
                self.size,
                ProbeReduction::Mean,
            ),
            scale: f64::from(*self.size.get_axis(self.direction)),
        }
    }

    /// Current through the port: the circuital edge currents on the node plane in the middle
    /// of its series edges.
    pub fn current_probe(&self) -> ScaledProbeSpec {
        let d = self.direction;
        let mut offset = self.offset;
        let mut size = self.size;
        *offset.get_axis_mut(d) += self.size.get_axis(d) / 2;
        *size.get_axis_mut(d) = 1;
        ScaledProbeSpec {
            spec: ProbeSpec::box_probe(
                format!("{}/i", self.label),
                FieldComponent::EdgeCurrent(d),
                offset,
                size,
                ProbeReduction::Sum,
            ),
            scale: 1.0,
        }
    }
}

/// A registered lumped port.
#[derive(Clone, Debug)]
pub struct LumpedPortHandle {
    pub label: String,
    /// The Norton source, if the port is driven.
    pub source: Option<SourceHandle>,
    /// Voltage across the port along its direction.
    pub voltage: ScaledProbe,
    /// Current through the port along its direction.
    pub current: ScaledProbe,
    pub impedance_ohms: f64,
    /// Per-edge source value for one amp of total port current.
    pub source_per_amp: f64,
}

impl LumpedPortHandle {
    /// The source value for an open-circuit (Thévenin) voltage `v_open`: the Norton current
    /// `v_open / Z` spread over the port's parallel edges.
    pub fn source_value(&self, v_open: f64) -> f32 {
        (v_open / self.impedance_ohms * self.source_per_amp) as f32
    }

    /// `(V(t), I(t))` from the probes' CPU histories, truncated to the shorter of the two.
    pub fn extract_vi_from_history(&self) -> (Vec<f64>, Vec<f64>) {
        let v: Vec<f64> = self.voltage.history().into_iter().map(|(_, v)| v).collect();
        let i: Vec<f64> = self.current.history().into_iter().map(|(_, i)| i).collect();
        let n = v.len().min(i.len());
        (v[..n].to_vec(), i[..n].to_vec())
    }
}

/// Runtime handles for a baked scene's features, indexed by their ids.
#[derive(Default)]
pub(crate) struct SceneHandles {
    pub sources: Vec<SourceHandle>,
    pub probes: Vec<ScaledProbe>,
    pub ports: Vec<LumpedPortHandle>,
    pub far_fields: Vec<NtffProbeHandle>,
    pub line_ports: Vec<PortProbe>,
}
