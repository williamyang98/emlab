use crate::ElectrostaticError;

/// A rectilinear 2D grid of `nx * ny` cells with `(nx + 1) * (ny + 1)` voltage nodes.
///
/// Cell `(i, j)` spans `[x_coords[i], x_coords[i + 1]] x [y_coords[j], y_coords[j + 1]]`
/// with widths `dx[i]` and `dy[j]`. Nodes are stored in row-major order (`x` fastest):
/// `m = i + j * (nx + 1)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid2d {
    dx: Vec<f64>,
    dy: Vec<f64>,
    x_coords: Vec<f64>,
    y_coords: Vec<f64>,
}

impl Grid2d {
    /// Creates a uniform grid with `nx * ny` cells of size `dx` by `dy` (metres).
    pub fn uniform(nx: usize, ny: usize, dx: f64, dy: f64) -> Result<Self, ElectrostaticError> {
        if nx == 0 || ny == 0 {
            return Err(ElectrostaticError::EmptyGrid { nx, ny });
        }
        Self::graded(vec![dx; nx], vec![dy; ny])
    }

    /// Creates a non-uniform (graded) grid from per-cell widths `dx` and heights `dy` (metres).
    pub fn graded(dx: Vec<f64>, dy: Vec<f64>) -> Result<Self, ElectrostaticError> {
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
        x_coords.push(0.0);
        for &d in &dx {
            x_coords.push(x_coords.last().copied().unwrap_or(0.0) + d);
        }

        let mut y_coords = Vec::with_capacity(ny + 1);
        y_coords.push(0.0);
        for &d in &dy {
            y_coords.push(y_coords.last().copied().unwrap_or(0.0) + d);
        }

        Ok(Self {
            dx,
            dy,
            x_coords,
            y_coords,
        })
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

    /// Total domain width along x.
    #[inline]
    pub fn width(&self) -> f64 {
        *self.x_coords.last().unwrap_or(&0.0)
    }

    /// Total domain height along y.
    #[inline]
    pub fn height(&self) -> f64 {
        *self.y_coords.last().unwrap_or(&0.0)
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
