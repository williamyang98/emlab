//! Where the layered 3D scene places grid cells in world space.
//!
//! Field data is indexed by cell, but a graded mesh has cells of different sizes. A
//! [`WorldFrame`] says how the [`crate::layers::SceneComposer`] layers turn cell indices into
//! world positions, so field volumes, slices, overlays, and the analytical geometry line up.

use std::sync::Arc;

use cgmath::{InnerSpace, Matrix4, Vector3};
use ec_fdtd_3d::grid::FieldData;

use crate::{
    camera::{Camera3D, PhysicalView, physical_extent_and_scale, view_proj_from_basis},
    overlays::VolumeProjection3D,
};

/// The grid lines of a mesh in metres, `n + 1` per axis for `n` cells.
#[derive(Clone, Debug, PartialEq)]
pub struct GridLines {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
}

impl GridLines {
    pub fn axis(&self, axis: usize) -> &[f32] {
        match axis {
            0 => &self.x,
            1 => &self.y,
            _ => &self.z,
        }
    }

    /// Maps a fractional node index on `axis` (node `i` at line `i`) to metres, linearly inside
    /// a cell and extrapolated with the end cells' widths outside the grid.
    pub fn coord(&self, axis: usize, index: f32) -> f32 {
        let lines = self.axis(axis);
        match lines.len() {
            0 => index,
            1 => lines[0] + index,
            n => {
                let cell = (index.floor() as isize).clamp(0, n as isize - 2) as usize;
                let (a, b) = (lines[cell], lines[cell + 1]);
                a + (index - cell as f32) * (b - a)
            }
        }
    }
}

/// How layers turn cell indices into world positions.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum WorldFrame {
    /// Every cell is a unit cube: cell `i` spans `[i, i + 1]`. The camera orbits in cell units.
    #[default]
    Cells,
    /// Cells sit between their grid lines in metres, so graded meshes keep their true
    /// proportions. The camera orbits the domain's normalised physical frame (longest side 10,
    /// see [`Camera3D::physical_view`]), the frame the geometry layers use.
    Metres(Arc<GridLines>),
}

impl WorldFrame {
    /// The metres frame of `data`'s grid lines.
    pub fn metres(data: &FieldData) -> Self {
        Self::Metres(Arc::new(GridLines {
            x: data.x_lines_cpu.clone(),
            y: data.y_lines_cpu.clone(),
            z: data.z_lines_cpu.clone(),
        }))
    }

    pub fn is_metres(&self) -> bool {
        matches!(self, Self::Metres(_))
    }

    pub fn lines(&self) -> Option<&GridLines> {
        match self {
            Self::Cells => None,
            Self::Metres(lines) => Some(lines),
        }
    }

    /// The world position of node `(0, 0, 0)`. A simulation's grid lines start at zero, while a
    /// mesh report keeps the declared scene's coordinates, so geometry drawn in this frame is
    /// shifted by the difference (see [`crate::geometry_inspector`]).
    pub fn origin(&self) -> Vector3<f32> {
        match self {
            Self::Cells => Vector3::new(0.0, 0.0, 0.0),
            Self::Metres(lines) => Vector3::new(lines.x[0], lines.y[0], lines.z[0]),
        }
    }

    /// The world box of a grid of `grid_size` cells.
    pub fn bounds(&self, grid_size: Vector3<usize>) -> (Vector3<f32>, Vector3<f32>) {
        let n = Vector3::new(grid_size.x as f32, grid_size.y as f32, grid_size.z as f32);
        match self {
            Self::Cells => (Vector3::new(0.0, 0.0, 0.0), n),
            Self::Metres(lines) => (
                Vector3::new(
                    lines.coord(0, 0.0),
                    lines.coord(1, 0.0),
                    lines.coord(2, 0.0),
                ),
                Vector3::new(
                    lines.coord(0, n.x),
                    lines.coord(1, n.y),
                    lines.coord(2, n.z),
                ),
            ),
        }
    }

    /// The world position of a fractional node index (node `(i, j, k)` at the corner of cell
    /// `(i, j, k)`).
    pub fn to_world(&self, index: Vector3<f32>) -> Vector3<f32> {
        match self {
            Self::Cells => index,
            Self::Metres(lines) => Vector3::new(
                lines.coord(0, index.x),
                lines.coord(1, index.y),
                lines.coord(2, index.z),
            ),
        }
    }

    /// World units per camera unit (`1` in cells; metres per normalised unit in metres).
    pub fn camera_scale(&self, grid_size: Vector3<usize>) -> f32 {
        match self {
            Self::Cells => 1.0,
            Self::Metres(_) => {
                let (lo, hi) = self.bounds(grid_size);
                1.0 / physical_extent_and_scale(lo, hi).1
            }
        }
    }

    /// The typical cell size in world units (`1` in cells), for scale-aware clip planes.
    pub fn cell_scale(&self, grid_size: Vector3<usize>) -> f32 {
        match self {
            Self::Cells => 1.0,
            Self::Metres(_) => {
                let (lo, hi) = self.bounds(grid_size);
                let n = grid_size.x.max(grid_size.y).max(grid_size.z).max(1) as f32;
                let size = hi - lo;
                size.x.max(size.y).max(size.z).max(1e-12) / n
            }
        }
    }

    /// `(position, forward, right, up)` of `camera` in world units.
    pub fn basis(
        &self,
        camera: &Camera3D,
        grid_size: Vector3<usize>,
    ) -> (Vector3<f32>, Vector3<f32>, Vector3<f32>, Vector3<f32>) {
        let s = camera.safe_axis_scale();
        match self {
            Self::Cells => camera.basis(),
            Self::Metres(_) => {
                let (lo, hi) = self.bounds(grid_size);
                let s_lo = Vector3::new(lo.x * s[0], lo.y * s[1], lo.z * s[2]);
                let s_hi = Vector3::new(hi.x * s[0], hi.y * s[1], hi.z * s[2]);
                camera.basis_physical(s_lo, s_hi)
            }
        }
    }

    /// The camera as a physical pinhole view, in the metres frame only.
    pub fn physical_view(
        &self,
        camera: &Camera3D,
        grid_size: Vector3<usize>,
        aspect: f32,
    ) -> Option<PhysicalView> {
        self.is_metres().then(|| {
            let (lo, hi) = self.bounds(grid_size);
            camera.physical_view(lo, hi, aspect)
        })
    }

    /// A WebGPU view-projection matrix for `camera` with clip planes in world units.
    pub fn view_proj(
        &self,
        camera: &Camera3D,
        grid_size: Vector3<usize>,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Matrix4<f32> {
        let (position, forward, right, up) = self.basis(camera, grid_size);
        let vp = view_proj_from_basis(
            position,
            forward,
            right,
            up,
            camera.fov_rad(),
            aspect,
            near..far,
        );
        let s = camera.safe_axis_scale();
        vp * Matrix4::from_nonuniform_scale(s[0], s[1], s[2])
    }

    /// Frames a grid of `grid_size` cells while keeping `yaw`, `pitch`, and `fov_deg`.
    pub fn fit_camera(&self, camera: &mut Camera3D, grid_size: Vector3<usize>) {
        let s = camera.safe_axis_scale();
        match self {
            Self::Cells => camera.fit_in_place(grid_size),
            Self::Metres(_) => {
                let (lo, hi) = self.bounds(grid_size);
                let s_lo = Vector3::new(lo.x * s[0], lo.y * s[1], lo.z * s[2]);
                let s_hi = Vector3::new(hi.x * s[0], hi.y * s[1], hi.z * s[2]);
                let fit = Camera3D::fit_to_physical_bounds(s_lo, s_hi);
                camera.target = fit.target;
                camera.distance = fit.distance;
            }
        }
    }

    /// Points `camera` at a world box (metres or cells), close enough that it fills the view.
    pub fn focus_camera(
        &self,
        camera: &mut Camera3D,
        grid_size: Vector3<usize>,
        lo: Vector3<f32>,
        hi: Vector3<f32>,
    ) {
        let s = camera.safe_axis_scale();
        let scale_v = |v: Vector3<f32>| Vector3::new(v.x * s[0], v.y * s[1], v.z * s[2]);
        let (b_lo, b_hi) = self.bounds(grid_size);
        let s_blo = scale_v(b_lo);
        let s_bhi = scale_v(b_hi);
        let to_camera = match self {
            Self::Cells => 1.0,
            Self::Metres(_) => crate::camera::physical_extent_and_scale(s_blo, s_bhi).1,
        };
        let s_lo = scale_v(lo);
        let s_hi = scale_v(hi);
        let center = ((s_lo + s_hi) * 0.5 - s_blo) * to_camera;
        let extent = (s_hi - s_lo) * to_camera;
        camera.target = [center.x, center.y, center.z];
        camera.distance = (extent.magnitude() * 1.8).clamp(0.8, 1e5);
    }

    /// An egui projection of `camera` onto `rect` that maps cell indices through this frame.
    pub fn overlay_projection(
        &self,
        camera: &Camera3D,
        grid_size: Vector3<usize>,
        rect: egui::Rect,
    ) -> VolumeProjection3D {
        let (position, forward, right, up) = self.basis(camera, grid_size);
        VolumeProjection3D {
            rect,
            position,
            forward,
            right,
            up,
            aspect_ratio: (rect.width() / rect.height().max(1.0)).max(1e-3),
            tan_half_fov: (0.5 * camera.fov_rad()).tan(),
            frame: self.clone(),
            axis_scale: camera.safe_axis_scale(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graded() -> WorldFrame {
        WorldFrame::Metres(Arc::new(GridLines {
            x: vec![0.0, 1.0, 3.0, 7.0],
            y: vec![-1.0, 1.0],
            z: vec![2.0, 2.5, 3.0],
        }))
    }

    #[test]
    fn cells_are_the_identity() {
        let f = WorldFrame::Cells;
        let p = Vector3::new(1.5, 2.0, -0.5);
        assert_eq!(f.to_world(p), p);
        assert_eq!(
            f.bounds(Vector3::new(3, 1, 2)).1,
            Vector3::new(3.0, 1.0, 2.0)
        );
        assert_eq!(f.camera_scale(Vector3::new(3, 1, 2)), 1.0);
    }

    #[test]
    fn metres_follow_the_graded_lines() {
        let f = graded();
        let size = Vector3::new(3, 1, 2);
        assert_eq!(
            f.bounds(size),
            (Vector3::new(0.0, -1.0, 2.0), Vector3::new(7.0, 1.0, 3.0))
        );
        // Inside a cell: linear between its lines.
        assert_eq!(
            f.to_world(Vector3::new(1.5, 0.5, 1.0)),
            Vector3::new(2.0, 0.0, 2.5)
        );
        assert_eq!(f.to_world(Vector3::new(2.25, 0.0, 2.0)).x, 4.0);
        // Outside: the end cell's width.
        assert_eq!(
            f.to_world(Vector3::new(-1.0, 2.0, 3.0)),
            Vector3::new(-1.0, 3.0, 3.5)
        );
        // The longest side (x, 7 m) maps to 10 camera units.
        assert!((f.camera_scale(size) - 0.7).abs() < 1e-6);
    }

    #[test]
    fn fitting_and_focusing_frame_the_box() {
        let f = graded();
        let size = Vector3::new(3, 1, 2);
        let mut cam = Camera3D::default();
        f.fit_camera(&mut cam, size);
        let (lo, hi) = f.bounds(size);
        let (pos, forward, _, _) = f.basis(&cam, size);
        let center = (lo + hi) * 0.5;
        // The camera looks at the box centre from outside it.
        assert!((center - pos).normalize().dot(forward) > 0.999);
        assert!((center - pos).magnitude() > (hi - lo).magnitude() * 0.5);

        f.focus_camera(
            &mut cam,
            size,
            Vector3::new(1.0, -1.0, 2.0),
            Vector3::new(3.0, 1.0, 3.0),
        );
        let (pos, forward, _, _) = f.basis(&cam, size);
        let target = Vector3::new(2.0, 0.0, 2.5);
        assert!((target - pos).normalize().dot(forward) > 0.999);
    }
}
