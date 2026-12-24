//! [`ContinuousScene2d`]: a 2D electrostatic scene declared in metres, meshed by
//! [`Mesher2d::mesh`](crate::Mesher2d::mesh) into a [`DiscreteScene2d`](crate::DiscreteScene2d).
//!
//! Mirrors `ec_fdtd_3d::ContinuousScene`: shapes are painted in order (painter's algorithm),
//! later shapes overwrite earlier ones where they overlap, and `remove` carves regions back
//! to air / removes conductor membership.

mod material;
mod shape;

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

pub use material::{Material2d, MaterialId, MaterialVisual};
pub use shape::{Aabb2d, Shape2d};

use crate::{CoordSystem2d, ElectrostaticError};

/// Handle to a declared shape / CSG operation in [`ContinuousScene2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShapeId(pub u32);

impl ShapeId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Handle to an electrical net (equipotential conductor group) in [`ContinuousScene2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NetId(pub u32);

impl NetId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Any labelled declaration in a [`ContinuousScene2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SceneId {
    Shape(ShapeId),
    Net(NetId),
}

impl From<ShapeId> for SceneId {
    fn from(id: ShapeId) -> Self {
        Self::Shape(id)
    }
}

impl From<NetId> for SceneId {
    fn from(id: NetId) -> Self {
        Self::Net(id)
    }
}

impl fmt::Display for SceneId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(id) => write!(f, "shape #{}", id.0),
            Self::Net(id) => write!(f, "net #{}", id.0),
        }
    }
}

/// Target filter for [`CsgOp2d::Remove`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RemoveTarget {
    /// Only carve dielectric cells currently matching this material.
    Dielectric(MaterialId),
    /// Only remove conductor nodes currently belonging to this net.
    Net(NetId),
}

/// One painter's step in a [`ContinuousScene2d`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CsgOp2d {
    /// Paints dielectric `material` inside `shape`.
    AddDielectric {
        shape: Shape2d,
        material: MaterialId,
    },
    /// Assigns equipotential conductor `net` inside `shape` (or along a [`Shape2d::Segment`]).
    AddConductor { shape: Shape2d, net: NetId },
    /// Carves `shape` back to air / unforced space (or only matching `target` when `Some`).
    Remove {
        shape: Shape2d,
        target: Option<RemoveTarget>,
    },
}

impl CsgOp2d {
    #[inline]
    pub fn shape(&self) -> &Shape2d {
        match self {
            Self::AddDielectric { shape, .. }
            | Self::AddConductor { shape, .. }
            | Self::Remove { shape, .. } => shape,
        }
    }
}

/// A 2D electrostatic scene in metres: dielectric regions, named conductor nets, and CSG cutouts
/// in painter's order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContinuousScene2d {
    coord_system: CoordSystem2d,
    materials: Vec<Material2d>,
    nets: Vec<String>,
    ops: Vec<CsgOp2d>,
    labels: HashMap<SceneId, String>,
}

impl ContinuousScene2d {
    /// Empty scene filled with air (`MaterialId::AIR`) using `coord_system`.
    pub fn new(coord_system: CoordSystem2d) -> Self {
        Self {
            coord_system,
            materials: vec![Material2d::air()],
            nets: Vec::new(),
            ops: Vec::new(),
            labels: HashMap::new(),
        }
    }

    /// Empty Cartesian $(x, y)$ scene (infinite extrusion in $z$).
    pub fn cartesian() -> Self {
        Self::new(CoordSystem2d::Cartesian)
    }

    /// Empty axisymmetric cylindrical $(r, z)$ scene (revolved $2\pi$ around $r = 0$).
    pub fn cylindrical() -> Self {
        Self::new(CoordSystem2d::Cylindrical)
    }

    #[inline]
    pub fn coord_system(&self) -> CoordSystem2d {
        self.coord_system
    }

    /// Registers a new electrical net (e.g. `"gnd"`, `"sig_p"`, `"via"`) and returns its [`NetId`].
    pub fn add_net(&mut self, name: impl Into<String>) -> NetId {
        let name = name.into();
        let id = NetId(u32::try_from(self.nets.len()).expect("too many nets"));
        self.nets.push(name.clone());
        self.labels.insert(id.into(), name);
        id
    }

    /// Names of all declared nets, indexed by [`NetId`].
    #[inline]
    pub fn nets(&self) -> &[String] {
        &self.nets
    }

    /// Looks up a net's name.
    #[inline]
    pub fn net_name(&self, id: NetId) -> Option<&str> {
        self.nets.get(id.index()).map(String::as_str)
    }

    /// Looks up a net id by its exact name.
    pub fn net_by_name(&self, name: &str) -> Option<NetId> {
        self.nets
            .iter()
            .position(|n| n == name)
            .map(|i| NetId(i as u32))
    }

    fn material_id(&mut self, material: Material2d) -> MaterialId {
        if let Some(i) = self.materials.iter().position(|m| *m == material) {
            return MaterialId(i as u16);
        }
        let id = u16::try_from(self.materials.len()).expect("more than 65535 distinct materials");
        self.materials.push(material);
        MaterialId(id)
    }

    fn push_op(&mut self, op: CsgOp2d) -> ShapeId {
        let id = ShapeId(u32::try_from(self.ops.len()).expect("too many shapes"));
        self.ops.push(op);
        id
    }

    /// Paints dielectric `material` inside `shape`, overwriting earlier dielectrics where they
    /// overlap.
    pub fn add_dielectric(&mut self, material: Material2d, shape: Shape2d) -> ShapeId {
        let material = self.material_id(material);
        self.push_op(CsgOp2d::AddDielectric { shape, material })
    }

    /// Adds a conductor shape belonging to equipotential `net`. Multiple shapes may share a `net`.
    pub fn add_conductor(&mut self, net: NetId, shape: Shape2d) -> ShapeId {
        self.push_op(CsgOp2d::AddConductor { shape, net })
    }

    /// Carves `shape` back to air and removes any conductor net membership inside it.
    pub fn remove(&mut self, shape: Shape2d) -> ShapeId {
        self.push_op(CsgOp2d::Remove {
            shape,
            target: None,
        })
    }

    /// Carves `shape` back to air only where the current dielectric is `material`.
    pub fn remove_dielectric(&mut self, material: Material2d, shape: Shape2d) -> ShapeId {
        let id = self.material_id(material);
        self.push_op(CsgOp2d::Remove {
            shape,
            target: Some(RemoveTarget::Dielectric(id)),
        })
    }

    /// Removes conductor membership inside `shape` only where the current net is `net`
    /// (for example carving circular antipads out of a ground plane without touching a substrate).
    pub fn remove_conductor(&mut self, net: NetId, shape: Shape2d) -> ShapeId {
        self.push_op(CsgOp2d::Remove {
            shape,
            target: Some(RemoveTarget::Net(net)),
        })
    }

    /// Attaches a human-readable label to a shape or net.
    pub fn label(&mut self, id: impl Into<SceneId>, label: impl Into<String>) -> &mut Self {
        self.labels.insert(id.into(), label.into());
        self
    }

    pub fn label_of(&self, id: impl Into<SceneId>) -> Option<&str> {
        self.labels.get(&id.into()).map(String::as_str)
    }

    pub fn describe(&self, id: impl Into<SceneId>) -> String {
        let id = id.into();
        match self.labels.get(&id) {
            Some(label) => format!("{id} \"{label}\""),
            None => format!("{id}"),
        }
    }

    #[inline]
    pub fn materials(&self) -> &[Material2d] {
        &self.materials
    }

    #[inline]
    pub fn material(&self, id: MaterialId) -> Option<&Material2d> {
        self.materials.get(id.index())
    }

    #[inline]
    pub fn ops(&self) -> &[CsgOp2d] {
        &self.ops
    }

    #[inline]
    pub fn op(&self, id: ShapeId) -> Option<&CsgOp2d> {
        self.ops.get(id.index())
    }

    pub fn shapes(&self) -> impl ExactSizeIterator<Item = (ShapeId, &CsgOp2d)> + '_ {
        self.ops
            .iter()
            .enumerate()
            .map(|(i, op)| (ShapeId(i as u32), op))
    }

    /// Union of every shape's bounding box.
    pub fn bounds(&self) -> Result<Aabb2d, ElectrostaticError> {
        let mut iter = self.ops.iter().map(|op| op.shape().aabb());
        let first = iter
            .next()
            .ok_or_else(|| ElectrostaticError::InvalidScene("the scene has no shapes".to_owned()))?;
        Ok(iter.fold(first, Aabb2d::union))
    }

    /// Validates all materials, nets, shapes, and coordinate-system constraints.
    pub fn validate(&self) -> Result<(), ElectrostaticError> {
        for m in &self.materials {
            m.validate()?;
        }
        for (id, op) in self.shapes() {
            op.shape().validate().map_err(|e| {
                ElectrostaticError::InvalidScene(format!("{}: {e}", self.describe(id)))
            })?;
            match op {
                CsgOp2d::AddDielectric { shape, .. } if shape.is_segment() => {
                    return Err(ElectrostaticError::InvalidScene(format!(
                        "{}: dielectric shape cannot be a zero-thickness Segment",
                        self.describe(id)
                    )));
                }
                CsgOp2d::AddConductor { net, .. } if net.index() >= self.nets.len() => {
                    return Err(ElectrostaticError::InvalidScene(format!(
                        "{}: unknown net #{}",
                        self.describe(id),
                        net.0
                    )));
                }
                CsgOp2d::Remove {
                    target: Some(RemoveTarget::Net(net)),
                    ..
                } if net.index() >= self.nets.len() => {
                    return Err(ElectrostaticError::InvalidScene(format!(
                        "{}: unknown target net #{}",
                        self.describe(id),
                        net.0
                    )));
                }
                _ => {}
            }
            if self.coord_system == CoordSystem2d::Cylindrical && op.shape().aabb().min[0] < 0.0 {
                return Err(ElectrostaticError::InvalidScene(format!(
                    "{}: cylindrical scene requires r >= 0 (got r_min={})",
                    self.describe(id),
                    op.shape().aabb().min[0]
                )));
            }
        }
        Ok(())
    }

    /// Evaluates the dielectric [`MaterialId`] at point `p` in painter's order.
    ///
    /// Conductor operations and zero-thickness segments do not overwrite the underlying
    /// dielectric medium, so dielectric cells straddling a conductor boundary retain their
    /// true substrate/air $\varepsilon_r$.
    pub fn eval_dielectric(&self, p: [f64; 2]) -> MaterialId {
        let mut current = MaterialId::AIR;
        for op in &self.ops {
            match op {
                CsgOp2d::AddDielectric { shape, material } => {
                    if shape.contains_area(p, 0.0) {
                        current = *material;
                    }
                }
                CsgOp2d::Remove { shape, target } => {
                    let applies = match target {
                        None => true,
                        Some(RemoveTarget::Dielectric(mat)) => *mat == current,
                        Some(RemoveTarget::Net(_)) => false,
                    };
                    if applies && shape.contains_area(p, 0.0) {
                        current = MaterialId::AIR;
                    }
                }
                CsgOp2d::AddConductor { .. } => {}
            }
        }
        current
    }

    /// Evaluates which conductor [`NetId`] owns point `p` in painter's order.
    ///
    /// - Volumetric conductor shapes match when `sdf(p) <= node_tol`.
    /// - Zero-thickness [`Shape2d::Segment`] conductors match when distance `<= segment_tol`.
    /// - [`CsgOp2d::Remove`] carves out conductor ownership (using strict interior `sdf(p) < -node_tol`
    ///   for area cutouts when `node_tol > 0`, or `<= 0` when `node_tol == 0`, so antipad circles
    ///   cleanly open a gap around a barrel).
    pub fn eval_conductor(&self, p: [f64; 2], node_tol: f64, segment_tol: f64) -> Option<NetId> {
        let mut current: Option<NetId> = None;
        for op in &self.ops {
            match op {
                CsgOp2d::AddConductor { shape, net } => {
                    let hit = if shape.is_segment() {
                        shape.contains_segment(p, segment_tol)
                    } else {
                        shape.contains_area(p, node_tol)
                    };
                    if hit {
                        current = Some(*net);
                    }
                }
                CsgOp2d::Remove { shape, target } => {
                    let applies = match target {
                        None => current.is_some(),
                        Some(RemoveTarget::Net(net)) => current == Some(*net),
                        Some(RemoveTarget::Dielectric(_)) => false,
                    };
                    if applies {
                        let hit = if shape.is_segment() {
                            shape.contains_segment(p, segment_tol)
                        } else {
                            shape.sdf(p) < -node_tol
                        };
                        if hit {
                            current = None;
                        }
                    }
                }
                CsgOp2d::AddDielectric { .. } => {}
            }
        }
        current
    }
}
