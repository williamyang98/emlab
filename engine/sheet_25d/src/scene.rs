//! What is solved: sheets on a grid, and what touches them.

use crate::SheetError;

/// Nodes in a uniform grid, which all sheets share. Each stands for the square of one cell around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    /// Where the first node is (metres).
    pub origin: [f64; 2],
    /// From each node to the next (metres).
    pub cell_m: f64,
    pub nx: usize,
    pub ny: usize,
}

impl Grid {
    /// The smallest one whose cells cover the rectangle from `min` to `max`.
    pub fn over(min: [f64; 2], max: [f64; 2], cell_m: f64) -> Self {
        let count = |k: usize| (((max[k] - min[k]) / cell_m - 1e-6).ceil() as usize).max(1);
        let (nx, ny) = (count(0), count(1));
        let start = |k: usize, n: usize| 0.5 * (min[k] + max[k] - (n - 1) as f64 * cell_m);
        Self { origin: [start(0, nx), start(1, ny)], cell_m, nx, ny }
    }

    pub fn nodes(&self) -> usize {
        self.nx * self.ny
    }

    /// Row by row.
    pub fn index(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    pub fn x(&self, i: usize) -> f64 {
        self.origin[0] + i as f64 * self.cell_m
    }

    pub fn y(&self, j: usize) -> f64 {
        self.origin[1] + j as f64 * self.cell_m
    }

    /// Where the node with this [`Self::index`] is (metres).
    pub fn position(&self, node: usize) -> [f64; 2] {
        [self.x(node % self.nx), self.y(node / self.nx)]
    }

    /// The node that is closest to `p`.
    pub fn nearest(&self, p: [f64; 2]) -> usize {
        let along = |k: usize, n: usize| (((p[k] - self.origin[k]) / self.cell_m).round().max(0.0) as usize).min(n - 1);
        self.index(along(0, self.nx), along(1, self.ny))
    }

    /// The nodes in the rectangle from `min` to `max`.
    pub(crate) fn within(&self, min: [f64; 2], max: [f64; 2]) -> impl Iterator<Item = usize> + use<> {
        let range = |k: usize, n: usize| {
            let at = |p: f64| (p - self.origin[k]) / self.cell_m;
            at(min[k]).ceil().max(0.0) as usize..((at(max[k]).floor() + 1.0).max(0.0) as usize).min(n)
        };
        let (columns, rows, nx) = (range(0, self.nx), range(1, self.ny), self.nx);
        rows.flat_map(move |j| columns.clone().map(move |i| j * nx + i))
    }
}

/// The conductance from each node to the next in x and in y, by [`Grid::index`]. The last of a row or column is unused.
///
/// For a sheet with conductance $G$ per square, it is $G$ times how much of the line between the two cells is open.
/// Measured exactly, a uniform flow along a strip is exact too, at any angle and for any width. A gap in a sheet has to be
/// wider than 1.42 cells, or it may be bridged.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sheet {
    pub to_next_x: Vec<f64>,
    pub to_next_y: Vec<f64>,
}

/// Where a post touches a sheet.
#[derive(Clone, Copy)]
pub enum Footprint<'a> {
    /// A round one, which may be smaller than a cell: what flows into it spreads out from its rim.
    Disc { center: [f64; 2], radius_m: f64 },
    /// Any shape within a rectangle, by whether a point is in it.
    Area { min: [f64; 2], max: [f64; 2], contains: &'a dyn Fn([f64; 2]) -> bool },
}

#[derive(Clone, Copy)]
pub struct Contact<'a> {
    pub sheet: usize,
    pub footprint: Footprint<'a>,
}

/// Something with one potential. Two that touch the same node are the same.
#[derive(Clone, Default)]
pub struct Post<'a> {
    pub contacts: Vec<Contact<'a>>,
}

/// From one post to another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostLink {
    pub posts: [usize; 2],
    pub conductance: f64,
}

/// From each node of a sheet to the one above it on another, such as heat through a dielectric.
#[derive(Clone, Debug, PartialEq)]
pub struct Between {
    pub sheets: [usize; 2],
    pub conductance: Vec<f64>,
}

/// From each node of a sheet to the surroundings, whose potential is 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Leak {
    pub sheet: usize,
    pub conductance: Vec<f64>,
}

#[derive(Clone)]
pub struct Scene<'a> {
    pub grid: Grid,
    pub sheets: Vec<Sheet>,
    pub posts: Vec<Post<'a>>,
    pub links: Vec<PostLink>,
    pub between: Vec<Between>,
    pub leaks: Vec<Leak>,
}

impl Scene<'_> {
    pub fn validate(&self) -> Result<(), SheetError> {
        let fail = |reason: String| Err(SheetError::InvalidScene(reason));
        let Grid { origin, cell_m, nx, ny } = self.grid;
        if !(cell_m.is_finite() && cell_m > 0.0 && origin.iter().all(|x| x.is_finite()) && nx > 0 && ny > 0) {
            return fail(format!("a grid can't have {nx} x {ny} nodes with {cell_m} m between them"));
        }
        let nodes = self.grid.nodes();
        if nodes.checked_mul(self.sheets.len()).is_none_or(|all| all >= u32::MAX as usize) {
            return fail(format!("{} sheets with {nodes} nodes are too many", self.sheets.len()));
        }
        let each_node = (self.sheets.iter().flat_map(|sheet| [&sheet.to_next_x, &sheet.to_next_y]))
            .chain(self.between.iter().map(|between| &between.conductance))
            .chain(self.leaks.iter().map(|leak| &leak.conductance));
        for conductances in each_node {
            if conductances.len() != nodes {
                return fail(format!("there are {} conductances for {nodes} nodes", conductances.len()));
            }
            if let Some(bad) = conductances.iter().find(|g| !(g.is_finite() && **g >= 0.0)) {
                return fail(format!("a conductance can't be {bad}"));
            }
        }
        if let Some(bad) = self.links.iter().find(|link| !(link.conductance.is_finite() && link.conductance > 0.0)) {
            return fail(format!("the conductance between two posts can't be {}", bad.conductance));
        }
        let sheets = (self.posts.iter().flat_map(|post| post.contacts.iter().map(|contact| contact.sheet)))
            .chain(self.between.iter().flat_map(|between| between.sheets))
            .chain(self.leaks.iter().map(|leak| leak.sheet));
        if let Some(sheet) = sheets.into_iter().find(|&sheet| sheet >= self.sheets.len()) {
            return fail(format!("there is no sheet {sheet}"));
        }
        if let Some(post) = self.links.iter().flat_map(|link| link.posts).find(|&post| post >= self.posts.len()) {
            return fail(format!("there is no post {post}"));
        }
        Ok(())
    }
}
