use serde::{Deserialize, Serialize};

use crate::ElectrostaticError;

/// One of the two axes of a 2D grid (`X`/`R` or `Y`/`Z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis2d {
    /// First axis (`x` in Cartesian, `r` in Cylindrical).
    X,
    /// Second axis (`y` in Cartesian, `z` in Cylindrical).
    Y,
}

impl Axis2d {
    pub const ALL: [Self; 2] = [Self::X, Self::Y];

    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
        }
    }
}

/// A value per outer edge of a 2D domain (`-X`, `+X`, `-Y`, `+Y`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EdgeSpec<T> {
    pub neg_x: T,
    pub pos_x: T,
    pub neg_y: T,
    pub pos_y: T,
}

impl<T: Copy> EdgeSpec<T> {
    pub const fn uniform(v: T) -> Self {
        Self {
            neg_x: v,
            pos_x: v,
            neg_y: v,
            pos_y: v,
        }
    }

    pub const fn new(neg_x: T, pos_x: T, neg_y: T, pos_y: T) -> Self {
        Self {
            neg_x,
            pos_x,
            neg_y,
            pos_y,
        }
    }

    pub const fn axis(&self, axis: Axis2d) -> (T, T) {
        match axis {
            Axis2d::X => (self.neg_x, self.pos_x),
            Axis2d::Y => (self.neg_y, self.pos_y),
        }
    }

    pub fn set_axis(&mut self, axis: Axis2d, neg: T, pos: T) {
        match axis {
            Axis2d::X => {
                self.neg_x = neg;
                self.pos_x = pos;
            }
            Axis2d::Y => {
                self.neg_y = neg;
                self.pos_y = pos;
            }
        }
    }
}

/// Coordinate system / symmetry of a 2D electrostatic domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoordSystem2d {
    /// Planar $(x, y)$ cross-section infinitely extruded along $z$.
    ///
    /// Charges are per unit length ($\mathrm{C/m}$), capacitances in $\mathrm{F/m}$,
    /// and energies in $\mathrm{J/m}$.
    #[default]
    Cartesian,
    /// Axisymmetric $(r, z)$ cross-section revolved $2\pi$ around $r = 0$ (requires $r_{\min} \ge 0$).
    ///
    /// Charges are total 3D charges ($\mathrm{C}$), capacitances in $\mathrm{F}$,
    /// and energies in $\mathrm{J}$.
    Cylindrical,
}

/// A rectilinear 2D grid of `nx * ny` cells with `(nx + 1) * (ny + 1)` voltage nodes.
///
/// Cell `(i, j)` spans `[x_coords[i], x_coords[i + 1]] x [y_coords[j], y_coords[j + 1]]`
/// with widths `dx[i]` and `dy[j]`. Nodes are stored in row-major order (`x` fastest):
/// `m = i + j * (nx + 1)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grid2d {
    origin: [f64; 2],
    dx: Vec<f64>,
    dy: Vec<f64>,
    x_coords: Vec<f64>,
    y_coords: Vec<f64>,
}

impl Grid2d {
    /// Creates a uniform grid starting at `(0, 0)` with `nx * ny` cells of size `dx` by `dy` (metres).
    pub fn uniform(nx: usize, ny: usize, dx: f64, dy: f64) -> Result<Self, ElectrostaticError> {
        Self::uniform_at([0.0, 0.0], nx, ny, dx, dy)
    }

    /// Creates a uniform grid starting at `origin` with `nx * ny` cells of size `dx` by `dy` (metres).
    pub fn uniform_at(
        origin: [f64; 2],
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
    ) -> Result<Self, ElectrostaticError> {
        if nx == 0 || ny == 0 {
            return Err(ElectrostaticError::EmptyGrid { nx, ny });
        }
        Self::graded_at(origin, vec![dx; nx], vec![dy; ny])
    }

    /// Creates a non-uniform (graded) grid starting at `(0, 0)` from per-cell widths `dx` and `dy`.
    pub fn graded(dx: Vec<f64>, dy: Vec<f64>) -> Result<Self, ElectrostaticError> {
        Self::graded_at([0.0, 0.0], dx, dy)
    }

    /// Creates a non-uniform (graded) grid starting at `origin` from per-cell widths `dx` and `dy`.
    pub fn graded_at(
        origin: [f64; 2],
        dx: Vec<f64>,
        dy: Vec<f64>,
    ) -> Result<Self, ElectrostaticError> {
        if !origin[0].is_finite() || !origin[1].is_finite() {
            return Err(ElectrostaticError::InvalidOrigin {
                x: origin[0],
                y: origin[1],
            });
        }
        let nx = dx.len();
        let ny = dy.len();
        if nx == 0 || ny == 0 {
            return Err(ElectrostaticError::EmptyGrid { nx, ny });
        }
        for (index, &value) in dx.iter().enumerate() {
            if !value.is_finite() || value <= 0.0 {
                return Err(ElectrostaticError::InvalidSpacing {
                    axis: "x",
                    index,
                    value,
                });
            }
        }
        for (index, &value) in dy.iter().enumerate() {
            if !value.is_finite() || value <= 0.0 {
                return Err(ElectrostaticError::InvalidSpacing {
                    axis: "y",
                    index,
                    value,
                });
            }
        }

        let mut x_coords = Vec::with_capacity(nx + 1);
        x_coords.push(origin[0]);
        for &d in &dx {
            x_coords.push(x_coords.last().copied().unwrap_or(origin[0]) + d);
        }

        let mut y_coords = Vec::with_capacity(ny + 1);
        y_coords.push(origin[1]);
        for &d in &dy {
            y_coords.push(y_coords.last().copied().unwrap_or(origin[1]) + d);
        }

        Ok(Self {
            origin,
            dx,
            dy,
            x_coords,
            y_coords,
        })
    }

    /// World-space origin `(x_0, y_0)` of node `(0, 0)`.
    #[inline]
    pub fn origin(&self) -> [f64; 2] {
        self.origin
    }

    /// Number of cells along x (`N_x`).
    #[inline]
    pub fn nx(&self) -> usize {
        self.dx.len()
    }

    /// Number of cells along y (`N_y`).
    #[inline]
    pub fn ny(&self) -> usize {
        self.dy.len()
    }

    /// Number of voltage nodes along x (`M_x = N_x + 1`).
    #[inline]
    pub fn mx(&self) -> usize {
        self.nx() + 1
    }

    /// Number of voltage nodes along y (`M_y = N_y + 1`).
    #[inline]
    pub fn my(&self) -> usize {
        self.ny() + 1
    }

    /// Total number of cells (`N_x * N_y`).
    #[inline]
    pub fn num_cells(&self) -> usize {
        self.nx() * self.ny()
    }

    /// Total number of voltage nodes (`(N_x + 1) * (N_y + 1)`).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.mx() * self.my()
    }

    /// Per-cell x spacings (`\Delta x^{i+1/2}`).
    #[inline]
    pub fn dx(&self) -> &[f64] {
        &self.dx
    }

    /// Per-cell y spacings (`\Delta y^{j+1/2}`).
    #[inline]
    pub fn dy(&self) -> &[f64] {
        &self.dy
    }

    /// Physical x coordinates of all `M_x` vertical grid lines.
    #[inline]
    pub fn x_lines(&self) -> &[f64] {
        &self.x_coords
    }

    /// Physical y coordinates of all `M_y` horizontal grid lines.
    #[inline]
    pub fn y_lines(&self) -> &[f64] {
        &self.y_coords
    }

    /// Physical x coordinate of node column `i` (`0 <= i <= N_x`).
    #[inline]
    pub fn node_x(&self, i: usize) -> f64 {
        self.x_coords[i]
    }

    /// Physical y coordinate of node row `j` (`0 <= j <= N_y`).
    #[inline]
    pub fn node_y(&self, j: usize) -> f64 {
        self.y_coords[j]
    }

    /// Physical centre coordinate of cell `(i, j)`.
    #[inline]
    pub fn cell_center(&self, i: usize, j: usize) -> [f64; 2] {
        [
            0.5 * (self.x_coords[i] + self.x_coords[i + 1]),
            0.5 * (self.y_coords[j] + self.y_coords[j + 1]),
        ]
    }

    /// Total domain width along x.
    #[inline]
    pub fn width(&self) -> f64 {
        self.x_coords.last().copied().unwrap_or(self.origin[0]) - self.origin[0]
    }

    /// Total domain height along y.
    #[inline]
    pub fn height(&self) -> f64 {
        self.y_coords.last().copied().unwrap_or(self.origin[1]) - self.origin[1]
    }

    /// Flattened row-major node index `m = i + j * (N_x + 1)`.
    #[inline]
    pub fn node_index(&self, i: usize, j: usize) -> usize {
        debug_assert!(i < self.mx() && j < self.my());
        i + j * self.mx()
    }

    /// Flattened row-major cell index `c = i + j * N_x`.
    #[inline]
    pub fn cell_index(&self, i: usize, j: usize) -> usize {
        debug_assert!(i < self.nx() && j < self.ny());
        i + j * self.nx()
    }

    /// Returns `true` if node `(i, j)` lies on the outer perimeter of the grid.
    #[inline]
    pub fn is_perimeter_node(&self, i: usize, j: usize) -> bool {
        i == 0 || i == self.nx() || j == 0 || j == self.ny()
    }
}
