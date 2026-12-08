use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    error::{GeomError, GeomResult},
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
#[derive(Clone, Debug)]
pub struct GeometryScene {
    materials: Vec<Material>,
    ops: Vec<CsgOp>,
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

    pub fn ops(&self) -> &[CsgOp] {
        &self.ops
    }

    pub fn set_domain_bounds(&mut self, bounds: Aabb) -> GeomResult<()> {
        bounds.validate()?;
        self.domain_bounds = Some(bounds);
        Ok(())
    }

    pub fn domain_bounds(&self) -> Option<Aabb> {
        self.domain_bounds
    }

    pub fn add(&mut self, primitive: Primitive, material: MaterialId) -> &mut Self {
        self.ops.push(CsgOp::Add {
            label: None,
            primitive,
            material,
            mesh_hint: None,
        });
        self
    }

    pub fn add_labeled(
        &mut self,
        label: impl Into<String>,
        primitive: Primitive,
        material: MaterialId,
        mesh_hint: Option<PrimitiveMeshHint>,
    ) -> &mut Self {
        self.ops.push(CsgOp::Add {
            label: Some(label.into()),
            primitive,
            material,
            mesh_hint,
        });
        self
    }

    pub fn subtract(&mut self, primitive: Primitive) -> &mut Self {
        self.ops.push(CsgOp::Subtract {
            label: None,
            primitive,
            target: None,
            mesh_hint: None,
        });
        self
    }

    pub fn subtract_from(&mut self, primitive: Primitive, target: MaterialId) -> &mut Self {
        self.ops.push(CsgOp::Subtract {
            label: None,
            primitive,
            target: Some(target),
            mesh_hint: None,
        });
        self
    }

    pub fn push_op(&mut self, op: CsgOp) -> &mut Self {
        self.ops.push(op);
        self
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
        for (idx, op) in self.ops.iter().enumerate() {
            op.primitive().validate()?;
            match op {
                CsgOp::Add { material, .. } => {
                    if self.material(*material).is_none() {
                        return Err(GeomError::InvalidScene(format!(
                            "Op {idx} references unknown material {:?}",
                            material
                        )));
                    }
                }
                CsgOp::Subtract {
                    target: Some(mat), ..
                } => {
                    if self.material(*mat).is_none() {
                        return Err(GeomError::InvalidScene(format!(
                            "Op {idx} subtract target references unknown material {:?}",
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
                            "Op {idx} min_cells on axis {} must be >= 1",
                            axis.label()
                        )));
                    }
                    if let Some(s) = *hint.max_step.get_axis(axis)
                        && (!s.is_finite() || s <= 0.0)
                    {
                        return Err(GeomError::InvalidMeshConfig(format!(
                            "Op {idx} max_step on axis {} must be finite and > 0 (got {s})",
                            axis.label()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates the painter's stack at a 3D point `p` for volumetric materials (`Sheet` ops are
    /// ignored for volumetric fill).
    pub fn eval_volume_material(&self, p: Vector3<f64>) -> MaterialId {
        let mut current = MaterialId::AIR;
        for op in &self.ops {
            match op {
                CsgOp::Add {
                    primitive,
                    material,
                    ..
                } => {
                    if !primitive.is_sheet() && primitive.contains_volume(p) {
                        current = *material;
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
                    }
                }
            }
        }
        current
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
        let mut current: Option<MaterialId> = None;
        let p3 = sheet_point_to_3d(normal, plane_coord, u, v);
        for op in &self.ops {
            match op {
                CsgOp::Add {
                    primitive,
                    material,
                    ..
                } => {
                    if primitive.contains_sheet_point(normal, plane_coord, u, v, tol) {
                        current = Some(*material);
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
                        }
                    }
                }
            }
        }
        current
    }
}
