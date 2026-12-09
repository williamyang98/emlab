//! Scenarios declared as a [`ContinuousScene`] on their own uniform grid.
//!
//! The validation scenarios are specified in cells (trace widths, substrate heights, margins), and
//! their analytic checks assume an exact uniform grid. [`UniformScene`] lets them declare their
//! geometry and excitation as shapes and regions in metres, placed on the lines of that grid, and
//! discretises them onto it with [`Mesher::mesh_onto`], so the result matches the old hand-indexed
//! arrays bit for bit while the scene stays inspectable (`MeshReport`, the geometry page).

use std::ops::Range;

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, Material, MeshGrid, MeshReport, Mesher, Shape,
    cpml::PmlConfig, mesher::FaceSpec,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

/// A [`ContinuousScene`] on a uniform grid from the origin, with the scenario's own PML.
pub struct UniformScene {
    pub scene: ContinuousScene,
    pub grid: MeshGrid,
    /// Applied as is after meshing (it carries settings such as `epsilon_r_eff` that the grid's
    /// boundary cells do not).
    pub pml: PmlConfig,
    pub courant_number: Option<f64>,
}

impl UniformScene {
    /// `size` cells of `cell` metres per axis, with `pml.thickness` boundary cells on each face.
    pub fn new(size: Vector3<usize>, cell: Vector3<f32>, pml: PmlConfig) -> Result<Self, String> {
        let t = pml.thickness;
        let boundary = FaceSpec::new(
            Vector3::new(t.x.neg, t.y.neg, t.z.neg),
            Vector3::new(t.x.pos, t.y.pos, t.z.pos),
        );
        let grid = MeshGrid::uniform(
            Vector3::new(0.0, 0.0, 0.0),
            cell.map(f64::from),
            size,
            boundary,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            scene: ContinuousScene::new(),
            grid,
            pml,
            courant_number: None,
        })
    }

    /// Cubic cells of `dx` metres.
    pub fn cubic(size: Vector3<usize>, dx: f32, pml: PmlConfig) -> Result<Self, String> {
        Self::new(size, Vector3::new(dx, dx, dx), pml)
    }

    /// Coordinate of grid line `i` on `axis`.
    pub fn at(&self, axis: Axis3D, i: usize) -> f64 {
        self.grid.lines.get_axis(axis)[i]
    }

    fn corner(&self, n: [usize; 3]) -> Vector3<f64> {
        Vector3::new(
            self.at(Axis3D::X, n[0]),
            self.at(Axis3D::Y, n[1]),
            self.at(Axis3D::Z, n[2]),
        )
    }

    /// The box spanning nodes `lo..=hi`.
    pub fn nodes(&self, lo: [usize; 3], hi: [usize; 3]) -> Aabb {
        Aabb::new(self.corner(lo), self.corner(hi))
    }

    /// The solid covering cells `x × y × z`.
    pub fn cells(&self, x: Range<usize>, y: Range<usize>, z: Range<usize>) -> Shape {
        let b = self.nodes([x.start, y.start, z.start], [x.end, y.end, z.end]);
        Shape::cuboid(b.min.into(), b.max.into())
    }

    /// The `z`-normal sheet on node plane `k` covering cells `x × y`.
    pub fn sheet_xy(&self, k: usize, x: Range<usize>, y: Range<usize>) -> Shape {
        let at = |a, i| self.at(a, i);
        Shape::sheet_xy(
            at(Axis3D::Z, k),
            (at(Axis3D::X, x.start), at(Axis3D::X, x.end)),
            (at(Axis3D::Y, y.start), at(Axis3D::Y, y.end)),
        )
    }

    /// The region whose edges along `direction` are the block at `offset` of `size` (the
    /// convention of `SourceSpec` and `LumpedElement`: cells along `direction`, nodes across).
    pub fn edge_region(
        &self,
        direction: Axis3D,
        offset: [usize; 3],
        size: [usize; 3],
    ) -> Result<Aabb, String> {
        if size.contains(&0) {
            return Err(format!(
                "edge block size must be >= 1 on every axis (got {size:?})"
            ));
        }
        let hi = std::array::from_fn(|i| {
            if i == direction as usize {
                offset[i] + size[i]
            } else {
                offset[i] + size[i] - 1
            }
        });
        Ok(self.nodes(offset, hi))
    }

    /// Discretises the scene onto its grid and applies the scenario's PML and Courant number.
    pub fn mesh(&self) -> Result<(DiscreteScene, MeshReport), String> {
        // Only sampling and the Courant number apply when meshing onto a given grid.
        let mut mesher = Mesher::new(1.0);
        if let Some(c) = self.courant_number {
            mesher = mesher.courant_number(c);
        }
        let (mut d, report) = mesher
            .mesh_onto(&self.scene, self.grid.clone())
            .map_err(|e| e.to_string())?;
        d.pml = self.pml.clone();
        Ok((d, report))
    }
}

/// A conductor of finite conductivity (volumetric copper-like metal).
pub fn conductor(sigma: f32) -> Material {
    Material::dielectric("Conductor", 1.0, sigma, 1.0, [0.85, 0.55, 0.2, 1.0])
}

/// A lossless substrate of relative permittivity `epsilon_r`.
pub fn substrate(epsilon_r: f32) -> Material {
    Material::dielectric("Substrate", epsilon_r, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
}
