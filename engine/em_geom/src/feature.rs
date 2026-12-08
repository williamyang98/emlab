//! Semantic features: ports, lumped loads, excitations, and observables declared on a
//! [`GeometryScene`] alongside its CSG ops.
//!
//! Features are solver-neutral. Each one says *what* it is (a 50 Ω port, a 1 pF capacitor, a
//! voltage measured along a path) and *where* it is, as a [`Locus`]. A locus may refer to
//! geometry ("between the top face of the ground plane and the bottom face of the trace"), so a
//! feature follows its ops when their dimensions change. Every feature gets an [`EntityId`] from
//! the scene's allocator, forces mesh anchors at its locus (tagged
//! [`AnchorSource::Feature`](crate::AnchorSource::Feature)), and resolves to grid indices through
//! [`GridMap::locus_box`](crate::GridMap::locus_box). Solver adapters lower features into their
//! own sources, loads, and probes.

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    error::{GeomError, GeomResult},
    grid_map::Side,
    id::{EntityId, Handle, OpHandle},
    primitive::Aabb,
    scene::GeometryScene,
};

/// A single physical coordinate along one axis, either absolute or taken from an op.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coord {
    /// An absolute coordinate in metres.
    Abs(f64),
    /// A face of an op's bounding box on the axis being resolved, plus an offset in metres.
    OpFace {
        op: OpHandle,
        side: Side,
        offset: f64,
    },
}

impl Coord {
    /// The `side` face of `op` on whichever axis this coordinate is used for.
    pub const fn face(op: OpHandle, side: Side) -> Self {
        Self::OpFace {
            op,
            side,
            offset: 0.0,
        }
    }

    /// The same coordinate shifted by `delta` metres.
    pub fn offset(self, delta: f64) -> Self {
        match self {
            Self::Abs(v) => Self::Abs(v + delta),
            Self::OpFace { op, side, offset } => Self::OpFace {
                op,
                side,
                offset: offset + delta,
            },
        }
    }

    fn resolve(&self, scene: &GeometryScene, axis: Axis3D) -> GeomResult<f64> {
        match *self {
            Self::Abs(v) => Ok(v),
            Self::OpFace { op, side, offset } => {
                let (lo, hi) = op_aabb(scene, op)?.axis_range(axis);
                Ok(match side {
                    Side::Neg => lo,
                    Side::Pos => hi,
                } + offset)
            }
        }
    }

    fn op(&self) -> Option<OpHandle> {
        match *self {
            Self::Abs(_) => None,
            Self::OpFace { op, .. } => Some(op),
        }
    }
}

impl From<f64> for Coord {
    fn from(v: f64) -> Self {
        Self::Abs(v)
    }
}

/// Where a locus lies along one axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Extent {
    /// A single coordinate (the locus is flat on this axis).
    At(Coord),
    /// Between two coordinates, in either order.
    Between(Coord, Coord),
    /// The full span of an op's bounding box.
    Op(OpHandle),
}

impl Extent {
    fn resolve(&self, scene: &GeometryScene, axis: Axis3D) -> GeomResult<(f64, f64)> {
        let (a, b) = match self {
            Self::At(c) => {
                let v = c.resolve(scene, axis)?;
                (v, v)
            }
            Self::Between(a, b) => (a.resolve(scene, axis)?, b.resolve(scene, axis)?),
            Self::Op(op) => op_aabb(scene, *op)?.axis_range(axis),
        };
        if !a.is_finite() || !b.is_finite() {
            return Err(GeomError::InvalidScene(format!(
                "{} extent resolves to non-finite [{a}, {b}]",
                axis.label()
            )));
        }
        Ok((a.min(b), a.max(b)))
    }

    fn ops(&self) -> impl Iterator<Item = OpHandle> {
        let (a, b) = match self {
            Self::At(c) => (c.op(), None),
            Self::Between(a, b) => (a.op(), b.op()),
            Self::Op(op) => (Some(*op), None),
        };
        a.into_iter().chain(b)
    }
}

/// A region of space built per axis, so each axis can refer to different geometry.
///
/// For example a microstrip feed gap: `x` at the trace's `-X` face, `y` across the trace, `z`
/// from the ground plane up to the trace:
///
/// ```ignore
/// Locus::new(
///     Extent::At(Coord::face(trace, Side::Neg)),
///     Extent::Op(trace),
///     Extent::Between(Coord::face(ground, Side::Pos), Coord::face(trace, Side::Neg)),
/// )
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Locus {
    pub x: Extent,
    pub y: Extent,
    pub z: Extent,
}

impl Locus {
    pub const fn new(x: Extent, y: Extent, z: Extent) -> Self {
        Self { x, y, z }
    }

    /// An op's bounding box.
    pub const fn op(op: OpHandle) -> Self {
        Self::new(Extent::Op(op), Extent::Op(op), Extent::Op(op))
    }

    /// One face of an op's bounding box, e.g. `(Axis3D::Z, Side::Pos)` for its top.
    pub fn op_face(op: OpHandle, axis: Axis3D, side: Side) -> Self {
        Self::op(op).with(axis, Extent::At(Coord::face(op, side)))
    }

    /// A fixed physical box.
    pub fn aabb(b: Aabb) -> Self {
        let e = |axis| {
            let (lo, hi) = b.axis_range(axis);
            Extent::Between(Coord::Abs(lo), Coord::Abs(hi))
        };
        Self::new(e(Axis3D::X), e(Axis3D::Y), e(Axis3D::Z))
    }

    /// A single physical point.
    pub fn point(p: Vector3<f64>) -> Self {
        Self::new(
            Extent::At(Coord::Abs(p.x)),
            Extent::At(Coord::Abs(p.y)),
            Extent::At(Coord::Abs(p.z)),
        )
    }

    /// This locus with `axis` replaced by `extent`.
    pub fn with(mut self, axis: Axis3D, extent: Extent) -> Self {
        *self.get_mut(axis) = extent;
        self
    }

    pub fn get(&self, axis: Axis3D) -> &Extent {
        match axis {
            Axis3D::X => &self.x,
            Axis3D::Y => &self.y,
            Axis3D::Z => &self.z,
        }
    }

    pub fn get_mut(&mut self, axis: Axis3D) -> &mut Extent {
        match axis {
            Axis3D::X => &mut self.x,
            Axis3D::Y => &mut self.y,
            Axis3D::Z => &mut self.z,
        }
    }

    /// The physical box this locus describes in `scene` (flat on `At` axes).
    pub fn resolve(&self, scene: &GeometryScene) -> GeomResult<Aabb> {
        let mut min = Vector3::new(0.0, 0.0, 0.0);
        let mut max = Vector3::new(0.0, 0.0, 0.0);
        for axis in Axis3D::ALL {
            let (lo, hi) = self.get(axis).resolve(scene, axis)?;
            *min.get_axis_mut(axis) = lo;
            *max.get_axis_mut(axis) = hi;
        }
        Ok(Aabb::new(min, max))
    }

    /// Every op this locus refers to.
    pub fn ops(&self) -> impl Iterator<Item = OpHandle> + '_ {
        Axis3D::ALL.into_iter().flat_map(|a| self.get(a).ops())
    }
}

fn op_aabb(scene: &GeometryScene, op: OpHandle) -> GeomResult<Aabb> {
    scene.op(op).map(|o| o.primitive().aabb()).ok_or_else(|| {
        GeomError::InvalidScene(format!("{} is not in this scene", scene.describe(op)))
    })
}

/// A lumped two-terminal port: the reference impedance for network extraction, optionally
/// driven. Its terminals are the two faces of `locus` along `direction`, and it measures the
/// voltage across them and the current through them.
#[derive(Clone, Debug, PartialEq)]
pub struct Port {
    pub label: String,
    pub locus: Locus,
    /// Direction of positive voltage and current, from the `-` terminal face to the `+` one.
    pub direction: Axis3D,
    /// Reference (and source) impedance in ohms.
    pub impedance_ohms: f64,
    /// `true` if this port is driven; `false` makes it a matched, passive termination.
    pub excited: bool,
}

impl Port {
    pub fn new(
        label: impl Into<String>,
        locus: Locus,
        direction: Axis3D,
        impedance_ohms: f64,
    ) -> Self {
        Self {
            label: label.into(),
            locus,
            direction,
            impedance_ohms,
            excited: true,
        }
    }

    /// A passive port (matched termination that still measures `V` and `I`).
    pub fn passive(mut self) -> Self {
        self.excited = false;
        self
    }
}

/// Parallel combination of a resistor, capacitor, and inductor (each optional, at least one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load {
    pub r_ohms: Option<f64>,
    pub c_farads: Option<f64>,
    pub l_henries: Option<f64>,
}

impl Load {
    pub const fn resistor(r_ohms: f64) -> Self {
        Self {
            r_ohms: Some(r_ohms),
            c_farads: None,
            l_henries: None,
        }
    }

    pub const fn capacitor(c_farads: f64) -> Self {
        Self {
            r_ohms: None,
            c_farads: Some(c_farads),
            l_henries: None,
        }
    }

    pub const fn inductor(l_henries: f64) -> Self {
        Self {
            r_ohms: None,
            c_farads: None,
            l_henries: Some(l_henries),
        }
    }

    pub const fn parallel(
        r_ohms: Option<f64>,
        c_farads: Option<f64>,
        l_henries: Option<f64>,
    ) -> Self {
        Self {
            r_ohms,
            c_farads,
            l_henries,
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.r_ohms.is_none() && self.c_farads.is_none() && self.l_henries.is_none() {
            return Err("needs at least one of R, C, or L".to_owned());
        }
        for (name, v) in [
            ("R", self.r_ohms),
            ("C", self.c_farads),
            ("L", self.l_henries),
        ] {
            if let Some(v) = v
                && (!v.is_finite() || v <= 0.0)
            {
                return Err(format!("{name} must be finite and > 0 (got {v})"));
            }
        }
        Ok(())
    }
}

/// A lumped R/C/L load across the two faces of `locus` along `direction`.
#[derive(Clone, Debug, PartialEq)]
pub struct LumpedLoad {
    pub label: String,
    pub locus: Locus,
    pub direction: Axis3D,
    pub load: Load,
}

impl LumpedLoad {
    pub fn new(label: impl Into<String>, locus: Locus, direction: Axis3D, load: Load) -> Self {
        Self {
            label: label.into(),
            locus,
            direction,
            load,
        }
    }
}

/// An ideal voltage source across the two faces of `locus` along `direction`. Its waveform is
/// supplied when the simulation runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Excitation {
    pub label: String,
    pub locus: Locus,
    pub direction: Axis3D,
}

impl Excitation {
    pub fn new(label: impl Into<String>, locus: Locus, direction: Axis3D) -> Self {
        Self {
            label: label.into(),
            locus,
            direction,
        }
    }
}

/// Field quantity for [`Observe::Field`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldQuantity {
    /// The electric field component along an axis.
    Electric(Axis3D),
    /// The magnetic field component along an axis.
    Magnetic(Axis3D),
}

/// How samples in a region are combined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reduction {
    Sum,
    Mean,
    MaxAbs,
    SumSquares,
}

/// What an [`Observable`] measures.
#[derive(Clone, Debug, PartialEq)]
pub enum Observe {
    /// A field component sampled over `region` and reduced. A point locus samples one location.
    Field {
        region: Locus,
        quantity: FieldQuantity,
        reduction: Reduction,
    },
    /// The voltage `∫E·dl` along `direction` across `path`. A path with extent across
    /// `direction` is averaged over its cross-section.
    Voltage { path: Locus, direction: Axis3D },
    /// The total current through `surface` (flat on `normal`), positive along `normal`.
    Current { surface: Locus, normal: Axis3D },
    /// Far-field radiation from equivalent currents on a closed box, at `freqs_hz`.
    FarField {
        surface: FarFieldSurface,
        freqs_hz: Vec<f64>,
    },
}

/// The closed surface a far-field transform integrates over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FarFieldSurface {
    /// A box described by a locus (must have thickness on every axis).
    Box(Locus),
    /// The grid interior shrunk by `cells` on every face.
    InsetFromBoundary { cells: usize },
}

/// A measurement recorded while the simulation runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Observable {
    pub label: String,
    pub observe: Observe,
}

impl Observable {
    pub fn new(label: impl Into<String>, observe: Observe) -> Self {
        Self {
            label: label.into(),
            observe,
        }
    }

    pub fn field(label: impl Into<String>, region: Locus, quantity: FieldQuantity) -> Self {
        Self::new(
            label,
            Observe::Field {
                region,
                quantity,
                reduction: Reduction::Mean,
            },
        )
    }

    pub fn voltage(label: impl Into<String>, path: Locus, direction: Axis3D) -> Self {
        Self::new(label, Observe::Voltage { path, direction })
    }

    pub fn current(label: impl Into<String>, surface: Locus, normal: Axis3D) -> Self {
        Self::new(label, Observe::Current { surface, normal })
    }

    pub fn far_field(
        label: impl Into<String>,
        surface: FarFieldSurface,
        freqs_hz: Vec<f64>,
    ) -> Self {
        Self::new(label, Observe::FarField { surface, freqs_hz })
    }

    /// The locus this observable samples, if it has one.
    pub fn locus(&self) -> Option<&Locus> {
        match &self.observe {
            Observe::Field { region, .. } => Some(region),
            Observe::Voltage { path, .. } => Some(path),
            Observe::Current { surface, .. } => Some(surface),
            Observe::FarField {
                surface: FarFieldSurface::Box(l),
                ..
            } => Some(l),
            Observe::FarField { .. } => None,
        }
    }
}

/// Any semantic feature stored in a scene.
#[derive(Clone, Debug, PartialEq)]
pub enum Feature {
    Port(Port),
    LumpedLoad(LumpedLoad),
    Excitation(Excitation),
    Observable(Observable),
}

impl Feature {
    pub fn label(&self) -> &str {
        match self {
            Self::Port(p) => &p.label,
            Self::LumpedLoad(l) => &l.label,
            Self::Excitation(e) => &e.label,
            Self::Observable(o) => &o.label,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Port(_) => "Port",
            Self::LumpedLoad(_) => "LumpedLoad",
            Self::Excitation(_) => "Excitation",
            Self::Observable(_) => "Observable",
        }
    }

    /// The locus of this feature, if it has one (inset far-field surfaces do not).
    pub fn locus(&self) -> Option<&Locus> {
        match self {
            Self::Port(p) => Some(&p.locus),
            Self::LumpedLoad(l) => Some(&l.locus),
            Self::Excitation(e) => Some(&e.locus),
            Self::Observable(o) => o.locus(),
        }
    }

    /// The axis the feature acts along, for two-terminal features.
    pub fn direction(&self) -> Option<Axis3D> {
        match self {
            Self::Port(p) => Some(p.direction),
            Self::LumpedLoad(l) => Some(l.direction),
            Self::Excitation(e) => Some(e.direction),
            Self::Observable(_) => None,
        }
    }

    /// Checks values and geometry references, and that two-terminal features and voltage paths
    /// have length along their direction, current surfaces are flat on their normal, and
    /// far-field boxes are closed.
    pub(crate) fn validate(&self, scene: &GeometryScene) -> Result<(), String> {
        if let Some(locus) = self.locus() {
            for op in locus.ops() {
                if scene.op(op).is_none() {
                    return Err(format!("refers to {} which is not in this scene", op.id()));
                }
            }
        }
        let resolved = match self.locus() {
            Some(l) => Some(l.resolve(scene).map_err(|e| e.to_string())?),
            None => None,
        };
        let thick = |axis: Axis3D| {
            resolved.is_some_and(|b| {
                let (lo, hi) = b.axis_range(axis);
                hi > lo
            })
        };
        if let Some(dir) = self.direction()
            && !thick(dir)
        {
            return Err(format!(
                "has zero length along its direction {}; its terminals coincide",
                dir.label()
            ));
        }
        match self {
            Self::Port(p) => {
                if !p.impedance_ohms.is_finite() || p.impedance_ohms <= 0.0 {
                    return Err(format!(
                        "impedance must be finite and > 0 (got {})",
                        p.impedance_ohms
                    ));
                }
            }
            Self::LumpedLoad(l) => l.load.validate()?,
            Self::Excitation(_) => {}
            Self::Observable(o) => match &o.observe {
                Observe::Field { .. } => {}
                Observe::Voltage { direction, .. } => {
                    if !thick(*direction) {
                        return Err(format!(
                            "voltage path has zero length along {}",
                            direction.label()
                        ));
                    }
                }
                Observe::Current { normal, .. } => {
                    if thick(*normal) {
                        return Err(format!(
                            "current surface must be flat on its normal {}",
                            normal.label()
                        ));
                    }
                }
                Observe::FarField { surface, freqs_hz } => {
                    if freqs_hz.is_empty() || freqs_hz.iter().any(|f| !f.is_finite() || *f <= 0.0) {
                        return Err(
                            "far-field frequencies must be non-empty, finite and > 0".to_owned()
                        );
                    }
                    if let FarFieldSurface::Box(_) = surface
                        && !Axis3D::ALL.into_iter().all(thick)
                    {
                        return Err("far-field box must have thickness on every axis".to_owned());
                    }
                }
            },
        }
        Ok(())
    }
}

/// A feature type that can be stored in a scene and addressed by a typed [`Handle`].
pub trait FeatureKind: Sized {
    fn wrap(self) -> Feature;
    fn get(feature: &Feature) -> Option<&Self>;
    fn get_mut(feature: &mut Feature) -> Option<&mut Self>;
}

macro_rules! feature_kind {
    ($($ty:ident),*) => {$(
        impl FeatureKind for $ty {
            fn wrap(self) -> Feature {
                Feature::$ty(self)
            }
            fn get(feature: &Feature) -> Option<&Self> {
                match feature {
                    Feature::$ty(v) => Some(v),
                    _ => None,
                }
            }
            fn get_mut(feature: &mut Feature) -> Option<&mut Self> {
                match feature {
                    Feature::$ty(v) => Some(v),
                    _ => None,
                }
            }
        }
    )*};
}
feature_kind!(Port, LumpedLoad, Excitation, Observable);

pub type PortHandle = Handle<Port>;
pub type LumpedLoadHandle = Handle<LumpedLoad>;
pub type ExcitationHandle = Handle<Excitation>;
pub type ObservableHandle = Handle<Observable>;

pub(crate) fn describe_feature(id: EntityId, f: &Feature) -> String {
    format!("{id} {} \"{}\"", f.kind_name(), f.label())
}
