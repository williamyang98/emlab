use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    error::{GeomError, GeomResult},
    feature::{Feature, FeatureKind, describe_feature},
    id::{EntityId, Handle, IdAllocator, OpHandle},
    material::{Material, MaterialId},
    primitive::{Aabb, Primitive, sheet_point_to_3d},
};

/// Optional per-primitive mesh sizing hints applied across the primitive's span on each axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrimitiveMeshHint {
    /// Minimum number of Yee grid cells across the primitive's AABB on each axis.
    pub min_cells: Vector3<Option<usize>>,
    /// Maximum allowed cell spacing (meters) across the primitive's AABB on each axis.
    pub max_step: Vector3<Option<f64>>,
}

impl Default for PrimitiveMeshHint {
    fn default() -> Self {
        Self {
            min_cells: Vector3::new(None, None, None),
            max_step: Vector3::new(None, None, None),
        }
    }
}

impl PrimitiveMeshHint {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_min_cells(mut self, axis: Axis3D, cells: usize) -> Self {
        *self.min_cells.get_axis_mut(axis) = Some(cells);
        self
    }

    pub fn with_max_step(mut self, axis: Axis3D, step: f64) -> Self {
        *self.max_step.get_axis_mut(axis) = Some(step);
        self
    }
}

/// One constructive or subtractive painter's-algorithm step in a [`GeometryScene`].
#[derive(Clone, Debug, PartialEq)]
pub enum CsgOp {
    /// Paints `material` wherever `primitive` is inside, overwriting earlier operations.
    Add {
        label: Option<String>,
        primitive: Primitive,
        material: MaterialId,
        mesh_hint: Option<PrimitiveMeshHint>,
    },
    /// Carves out `primitive`.
    /// - `target: None` resets to `MaterialId::AIR` (global subtract).
    /// - `target: Some(id)` only removes cells/sheets currently matching `id`.
    Subtract {
        label: Option<String>,
        primitive: Primitive,
        target: Option<MaterialId>,
        mesh_hint: Option<PrimitiveMeshHint>,
    },
}

impl CsgOp {
    pub fn primitive(&self) -> &Primitive {
        match self {
            Self::Add { primitive, .. } | Self::Subtract { primitive, .. } => primitive,
        }
    }

    pub fn mesh_hint(&self) -> Option<&PrimitiveMeshHint> {
        match self {
            Self::Add { mesh_hint, .. } | Self::Subtract { mesh_hint, .. } => mesh_hint.as_ref(),
        }
    }

    pub fn label(&self) -> Option<&str> {
        match self {
            Self::Add { label, .. } | Self::Subtract { label, .. } => label.as_deref(),
        }
    }
}

/// Pure-CPU 3D CSG scene defined as an ordered painter's stack of [`CsgOp`]s and a material table.
///
/// Every op gets a scene-wide [`EntityId`] when it is declared (returned as an [`OpHandle`]).
/// Ids are independent of painter order: reordering or removing ops never changes another op's
/// id, and ids are never reused. `ops()[i]` and `op_ids()[i]` always describe the same op, and
/// GPU packing ([`crate::pack_csg_ops`]) keeps the same index order.
#[derive(Clone, Debug)]
pub struct GeometryScene {
    materials: Vec<Material>,
    ops: Vec<CsgOp>,
    op_ids: Vec<EntityId>,
    features: Vec<Feature>,
    feature_ids: Vec<EntityId>,
    ids: IdAllocator,
    domain_bounds: Option<Aabb>,
}

impl Default for GeometryScene {
    fn default() -> Self {
        Self::new()
    }
}

impl GeometryScene {
    /// Creates an empty scene with `MaterialId::AIR` (`0`) pre-registered as the background medium.
    pub fn new() -> Self {
        Self {
            materials: vec![Material::air()],
            ops: Vec::new(),
            op_ids: Vec::new(),
            features: Vec::new(),
            feature_ids: Vec::new(),
            ids: IdAllocator::default(),
            domain_bounds: None,
        }
    }

    /// Registers a new material and returns its [`MaterialId`].
    pub fn add_material(&mut self, material: Material) -> GeomResult<MaterialId> {
        material.validate()?;
        let idx = self.materials.len();
        if idx > u16::MAX as usize {
            return Err(GeomError::InvalidMaterial(
                "Maximum number of materials (65535) exceeded".to_owned(),
            ));
        }
        self.materials.push(material);
        Ok(MaterialId(idx as u16))
    }

    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    pub fn material(&self, id: MaterialId) -> Option<&Material> {
        self.materials.get(id.index())
    }

    /// Ops in painter's order.
    pub fn ops(&self) -> &[CsgOp] {
        &self.ops
    }

    /// Entity ids of the ops, index-aligned with [`ops`](Self::ops).
    pub fn op_ids(&self) -> &[EntityId] {
        &self.op_ids
    }

    /// `(id, op)` pairs in painter's order.
    pub fn entries(&self) -> impl ExactSizeIterator<Item = (EntityId, &CsgOp)> + '_ {
        self.op_ids.iter().copied().zip(self.ops.iter())
    }

    /// Current painter's-order index of the op with `id`, if it is in this scene.
    pub fn op_index(&self, id: impl Into<EntityId>) -> Option<usize> {
        let id = id.into();
        self.op_ids.iter().position(|&x| x == id)
    }

    pub fn op(&self, handle: OpHandle) -> Option<&CsgOp> {
        self.op_index(handle).map(|i| &self.ops[i])
    }

    /// Mutable access to an op, e.g. to tweak its primitive or material in place. Its id and
    /// painter's position are unchanged.
    pub fn op_mut(&mut self, handle: OpHandle) -> Option<&mut CsgOp> {
        self.op_index(handle).map(|i| &mut self.ops[i])
    }

    /// Removes an op and returns it. Its id is retired and never reissued.
    pub fn remove(&mut self, handle: OpHandle) -> Option<CsgOp> {
        let i = self.op_index(handle)?;
        self.op_ids.remove(i);
        Some(self.ops.remove(i))
    }

    /// Moves an op to painter's position `index` (clamped to the end). Returns `false` if the
    /// handle is not in this scene.
    pub fn move_to(&mut self, handle: OpHandle, index: usize) -> bool {
        let Some(i) = self.op_index(handle) else {
            return false;
        };
        let op = self.ops.remove(i);
        let id = self.op_ids.remove(i);
        let index = index.min(self.ops.len());
        self.ops.insert(index, op);
        self.op_ids.insert(index, id);
        true
    }

    /// Human-readable reference for logs and errors: `#12 "substrate"` when labeled, otherwise
    /// `#12 Add Box` / `#12 Subtract Sphere`; `#14 Port "port1"` for features; or
    /// `#12 (not in scene)`.
    pub fn describe(&self, id: impl Into<EntityId>) -> String {
        let id = id.into();
        if let Some(i) = self.op_index(id) {
            describe_op(id, &self.ops[i])
        } else if let Some(i) = self.feature_index(id) {
            describe_feature(id, &self.features[i])
        } else {
            format!("{id} (not in scene)")
        }
    }

    /// Adds a semantic feature (port, load, excitation, or observable) and returns its typed
    /// handle. Its id comes from the same allocator as the ops.
    pub fn add_feature<T: FeatureKind>(&mut self, feature: T) -> Handle<T> {
        let id = self.ids.alloc();
        self.features.push(feature.wrap());
        self.feature_ids.push(id);
        Handle::new(id)
    }

    /// Features in declaration order.
    pub fn features(&self) -> &[Feature] {
        &self.features
    }

    /// Entity ids of the features, index-aligned with [`features`](Self::features).
    pub fn feature_ids(&self) -> &[EntityId] {
        &self.feature_ids
    }

    /// `(id, feature)` pairs in declaration order.
    pub fn feature_entries(&self) -> impl ExactSizeIterator<Item = (EntityId, &Feature)> + '_ {
        self.feature_ids.iter().copied().zip(self.features.iter())
    }

    fn feature_index(&self, id: EntityId) -> Option<usize> {
        self.feature_ids.iter().position(|&f| f == id)
    }

    /// Any feature by id.
    pub fn feature(&self, id: impl Into<EntityId>) -> Option<&Feature> {
        self.feature_index(id.into()).map(|i| &self.features[i])
    }

    /// A feature by typed handle.
    pub fn get<T: FeatureKind>(&self, handle: Handle<T>) -> Option<&T> {
        self.feature(handle).and_then(T::get)
    }

    /// Mutable access to a feature by typed handle.
    pub fn get_mut<T: FeatureKind>(&mut self, handle: Handle<T>) -> Option<&mut T> {
        let i = self.feature_index(handle.id())?;
        T::get_mut(&mut self.features[i])
    }

    /// Removes a feature. Its id is retired and never reissued.
    pub fn remove_feature<T: FeatureKind>(&mut self, handle: Handle<T>) -> Option<Feature> {
        let i = self.feature_index(handle.id())?;
        self.feature_ids.remove(i);
        Some(self.features.remove(i))
    }

    pub fn set_domain_bounds(&mut self, bounds: Aabb) -> GeomResult<()> {
        bounds.validate()?;
        self.domain_bounds = Some(bounds);
        Ok(())
    }

    pub fn domain_bounds(&self) -> Option<Aabb> {
        self.domain_bounds
    }

    pub fn add(&mut self, primitive: Primitive, material: MaterialId) -> OpHandle {
        self.push_op(CsgOp::Add {
            label: None,
            primitive,
            material,
            mesh_hint: None,
        })
    }

    pub fn add_labeled(
        &mut self,
        label: impl Into<String>,
        primitive: Primitive,
        material: MaterialId,
        mesh_hint: Option<PrimitiveMeshHint>,
    ) -> OpHandle {
        self.push_op(CsgOp::Add {
            label: Some(label.into()),
            primitive,
            material,
            mesh_hint,
        })
    }

    pub fn subtract(&mut self, primitive: Primitive) -> OpHandle {
        self.push_op(CsgOp::Subtract {
            label: None,
            primitive,
            target: None,
            mesh_hint: None,
        })
    }

    pub fn subtract_from(&mut self, primitive: Primitive, target: MaterialId) -> OpHandle {
        self.push_op(CsgOp::Subtract {
            label: None,
            primitive,
            target: Some(target),
            mesh_hint: None,
        })
    }

    /// Appends `op` to the end of the painter's stack and returns its handle.
    pub fn push_op(&mut self, op: CsgOp) -> OpHandle {
        let id = self.ids.alloc();
        self.ops.push(op);
        self.op_ids.push(id);
        OpHandle::new(id)
    }

    /// Returns the explicit `domain_bounds` if set, otherwise the union of all operations' AABBs.
    pub fn effective_bounds(&self) -> GeomResult<Aabb> {
        if let Some(bounds) = self.domain_bounds {
            return Ok(bounds);
        }
        let mut iter = self.ops.iter().map(|op| op.primitive().aabb());
        let first = iter.next().ok_or_else(|| {
            GeomError::InvalidScene(
                "Scene has no primitives and no explicit domain_bounds".to_owned(),
            )
        })?;
        Ok(iter.fold(first, Aabb::union))
    }

    /// Validates all materials, primitives, material references, and domain bounds.
    pub fn validate(&self) -> GeomResult<()> {
        if self.materials.is_empty() {
            return Err(GeomError::InvalidScene(
                "Material table must contain at least MaterialId::AIR".to_owned(),
            ));
        }
        for mat in &self.materials {
            mat.validate()?;
        }
        if let Some(bounds) = self.domain_bounds {
            bounds.validate()?;
        }
        for (id, op) in self.entries() {
            let who = || describe_op(id, op);
            op.primitive().validate().map_err(|e| match e {
                GeomError::InvalidPrimitive(msg) => {
                    GeomError::InvalidPrimitive(format!("Op {}: {msg}", who()))
                }
                other => other,
            })?;
            match op {
                CsgOp::Add { material, .. } => {
                    if self.material(*material).is_none() {
                        return Err(GeomError::InvalidScene(format!(
                            "Op {} references unknown material {:?}",
                            who(),
                            material
                        )));
                    }
                }
                CsgOp::Subtract {
                    target: Some(mat), ..
                } => {
                    if self.material(*mat).is_none() {
                        return Err(GeomError::InvalidScene(format!(
                            "Op {} subtract target references unknown material {:?}",
                            who(),
                            mat
                        )));
                    }
                }
                CsgOp::Subtract { target: None, .. } => {}
            }
            if let Some(hint) = op.mesh_hint() {
                for axis in Axis3D::ALL {
                    if let Some(n) = *hint.min_cells.get_axis(axis)
                        && n == 0
                    {
                        return Err(GeomError::InvalidMeshConfig(format!(
                            "Op {} min_cells on axis {} must be >= 1",
                            who(),
                            axis.label()
                        )));
                    }
                    if let Some(s) = *hint.max_step.get_axis(axis)
                        && (!s.is_finite() || s <= 0.0)
                    {
                        return Err(GeomError::InvalidMeshConfig(format!(
                            "Op {} max_step on axis {} must be finite and > 0 (got {s})",
                            who(),
                            axis.label()
                        )));
                    }
                }
            }
        }
        for (id, feature) in self.feature_entries() {
            feature.validate(self).map_err(|msg| {
                GeomError::InvalidScene(format!("Feature {}: {msg}", describe_feature(id, feature)))
            })?;
        }
        Ok(())
    }

    /// Evaluates the painter's stack at a 3D point `p` for volumetric materials (`Sheet` ops are
    /// ignored for volumetric fill).
    pub fn eval_volume_material(&self, p: Vector3<f64>) -> MaterialId {
        self.eval_volume(p).0
    }

    /// Like [`eval_volume_material`](Self::eval_volume_material), also returning the id of the
    /// op that last changed the point (the `Add` that painted it, or the `Subtract` that carved
    /// it back to air). `None` means no op ever touched the point.
    pub fn eval_volume(&self, p: Vector3<f64>) -> (MaterialId, Option<EntityId>) {
        let mut current = MaterialId::AIR;
        let mut owner = None;
        for (id, op) in self.entries() {
            match op {
                CsgOp::Add {
                    primitive,
                    material,
                    ..
                } => {
                    if !primitive.is_sheet() && primitive.contains_volume(p) {
                        current = *material;
                        owner = Some(id);
                    }
                }
                CsgOp::Subtract {
                    primitive, target, ..
                } => {
                    if !primitive.is_sheet()
                        && target.is_none_or(|t| t == current)
                        && primitive.contains_volume(p)
                    {
                        current = MaterialId::AIR;
                        owner = Some(id);
                    }
                }
            }
        }
        (current, owner)
    }

    /// Evaluates zero-thickness sheets on plane `normal = plane_coord` at tangential coordinates
    /// `(u, v)`. A later `Subtract` (either a matching 2D `Sheet` or a 3D volumetric primitive
    /// containing the point on that plane) carves away the sheet.
    pub fn eval_sheet_material(
        &self,
        normal: Axis3D,
        plane_coord: f64,
        u: f64,
        v: f64,
        tol: f64,
    ) -> Option<MaterialId> {
        self.eval_sheet(normal, plane_coord, u, v, tol).0
    }

    /// Like [`eval_sheet_material`](Self::eval_sheet_material), also returning the id of the op
    /// that last changed the sheet state at that point (the `Add` that placed the sheet, or the
    /// `Subtract` that carved it away).
    pub fn eval_sheet(
        &self,
        normal: Axis3D,
        plane_coord: f64,
        u: f64,
        v: f64,
        tol: f64,
    ) -> (Option<MaterialId>, Option<EntityId>) {
        let mut current: Option<MaterialId> = None;
        let mut owner = None;
        let p3 = sheet_point_to_3d(normal, plane_coord, u, v);
        for (id, op) in self.entries() {
            match op {
                CsgOp::Add {
                    primitive,
                    material,
                    ..
                } => {
                    if primitive.contains_sheet_point(normal, plane_coord, u, v, tol) {
                        current = Some(*material);
                        owner = Some(id);
                    }
                }
                CsgOp::Subtract {
                    primitive, target, ..
                } => {
                    let matches_target = match (current, target) {
                        (Some(cur), Some(t)) => cur == *t,
                        (Some(_), None) => true,
                        (None, _) => false,
                    };
                    if matches_target {
                        let hit = if primitive.is_sheet() {
                            primitive.contains_sheet_point(normal, plane_coord, u, v, tol)
                        } else {
                            primitive.contains_volume(p3)
                        };
                        if hit {
                            current = None;
                            owner = Some(id);
                        }
                    }
                }
            }
        }
        (current, owner)
    }
}

fn prim_kind_name(p: &Primitive) -> &'static str {
    match p {
        Primitive::Box { .. } => "Box",
        Primitive::Sheet { .. } => "Sheet",
        Primitive::Cylinder { .. } => "Cylinder",
        Primitive::Sphere { .. } => "Sphere",
        Primitive::Frustum { .. } => "Frustum",
        Primitive::Transformed { inner, .. } => prim_kind_name(inner),
    }
}

fn describe_op(id: EntityId, op: &CsgOp) -> String {
    match op.label() {
        Some(label) => format!("{id} \"{label}\""),
        None => {
            let kind = match op {
                CsgOp::Add { .. } => "Add",
                CsgOp::Subtract { .. } => "Subtract",
            };
            format!("{id} {kind} {}", prim_kind_name(op.primitive()))
        }
    }
}
