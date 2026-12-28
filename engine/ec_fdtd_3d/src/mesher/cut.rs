//! Finds how much of each edge and face near round and slanted copper is outside of it, see [`crate::cut_copper`].
//!
//! Round shapes, polygons, tracks and boxes that are turned cut cells, and holes of these shapes, except for sides that
//! are on a grid line ([`Cutting`]). Upright boxes and sheets end on grid lines, or are placed next to them on purpose
//! (the thirds rule, @pitfall(PIT-007)), and stay as they are.

use std::collections::{BTreeSet, HashMap, HashSet};

use cgmath::{InnerSpace, Vector3};
use gpu_common::primitives::{Axis3D, HasAxis3D};

use super::{
    Mesher,
    grid::MeshGrid,
    outline::Cutting,
    rasterise::{CellProps, Placed, Volume, interior_bounds, is_pec, onto_interior},
    report::SheetPlane,
};
use crate::{
    cut_copper::{CutCopper, CutEdge, CutFace, MIN_FREE_EDGE, flatten},
    features::ShapeId,
    scene::{Aabb, ContinuousScene, MaterialId, Shape, sheet_tangential_axes},
};

type At = Vector3<usize>;

/// How far to the side of a grid line to look (m). A corner where a surface touches a line belongs to the copper,
/// on whichever side of the line that is.
const BESIDE_M: f64 = 2.0e-9;
/// How far from the ends of an edge to look, in cells.
const NEAR_END: f64 = 1.0e-3;

/// How far to the side of an edge to look for the direction of a surface, in cells.
const BESIDE_EDGE: f64 = 0.02;

/// Points per cell and axis for the materials around copper.
const SAMPLES: usize = 4;

/// A point near copper.
#[derive(Clone, Copy)]
struct Place {
    exact: Vector3<f64>,
    /// Of the cell that it is seen from. It says whether the point is in a shape that follows the grid, as that was
    /// moved to the grid or put next to it.
    middle: Vector3<f64>,
}

struct Cutter<'a> {
    scene: &'a ContinuousScene,
    grid: &'a MeshGrid,
    sheets: &'a [SheetPlane],
    sheet_tolerance: f64,
    inner: Aabb,
    shapes: Vec<Placed<'a>>,
    /// How each of the shapes cuts cells, if it does.
    cutting: Vec<Option<Cutting>>,
    /// Whether each cell is copper by its middle, as solid copper is made elsewhere.
    copper: ndarray::Array3<bool>,
    /// The cells that a surface goes through.
    cells: BTreeSet<[usize; 3]>,
    edges: Vector3<HashMap<[usize; 3], f64>>,
    /// Of the surface at the edges that are partly free, if the scene needs it.
    normals: Vector3<HashMap<[usize; 3], Vector3<f64>>>,
    nodes: HashMap<[usize; 3], bool>,
}

/// The cut edges and faces of `scene`. The cells among them that `volume` has as copper get the material around it, as
/// a part of them is free.
pub(super) fn cut_copper(
    scene: &ContinuousScene,
    grid: &MeshGrid,
    volume: &mut Volume,
    sheets: &[SheetPlane],
    mesher: &Mesher,
) -> CutCopper {
    gpu_common::profile_scope!("Mesher::cut_copper");
    let mut cutter = Cutter {
        scene,
        grid,
        sheets,
        sheet_tolerance: mesher.sheet_tolerance,
        inner: interior_bounds(grid),
        shapes: Placed::all_of(scene),
        cutting: scene.shapes().map(|(_, op)| Cutting::new(op.shape(), grid, mesher)).collect(),
        copper: volume.materials.mapv(|m| is_pec(scene, MaterialId(m))),
        cells: BTreeSet::new(),
        edges: Vector3::from_axes(|_| HashMap::new()),
        normals: Vector3::from_axes(|_| HashMap::new()),
        nodes: HashMap::new(),
    };
    cutter.find_cells();
    if cutter.cells.is_empty() {
        return CutCopper::default();
    }
    cutter.measure();
    let as_steps = cutter.unresolved();
    cutter.keep_copper(&as_steps);
    cutter.fill_around(volume);
    cutter.finish()
}

fn key(at: At) -> [usize; 3] {
    [at.x, at.y, at.z]
}

fn moved(mut at: At, axis: Axis3D, by: usize) -> At {
    *at.get_axis_mut(axis) += by;
    at
}

/// The four edges of a cell along `axis`.
fn edges_of(cell: At, axis: Axis3D) -> [At; 4] {
    let (u, v) = axis.curl_axes();
    [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(du, dv)| moved(moved(cell, u, du), v, dv))
}

fn nodes_of(cell: At) -> [At; 8] {
    std::array::from_fn(|n| cell + Vector3::new(n & 1, n >> 1 & 1, n >> 2))
}

/// The cells that meet at grid line `line`, of `count`.
fn beside(line: usize, count: usize) -> impl Iterator<Item = usize> {
    line.saturating_sub(1)..(line + 1).min(count)
}

impl<'a> Cutter<'a> {
    fn width(&self, axis: Axis3D, cell: usize) -> f64 {
        self.grid.spacing.get_axis(axis)[cell]
    }

    /// The cells along `axis` that reach from `lo` to `hi`, or almost.
    fn cells_between(&self, axis: Axis3D, lo: f64, hi: f64) -> std::ops::Range<usize> {
        // The PML continues what is at the face of the domain, so its cells are where that face is
        let (first, last) = self.inner.axis_range(axis);
        let lines = self.grid.lines.get_axis(axis);
        let is_near = |i: usize| {
            let (start, width) = (lines[i], self.width(axis, i));
            let reach = 0.25 * width;
            start.clamp(first, last) - reach <= hi && (start + width).clamp(first, last) + reach >= lo
        };
        let mut near = (0..*self.grid.size.get_axis(axis)).filter(|&i| is_near(i));
        let Some(start) = near.next() else { return 0..0 };
        start..near.next_back().unwrap_or(start) + 1
    }

    fn middle_and_half(&self, axis: Axis3D, i: usize) -> [f64; 2] {
        let (lo, hi) = self.inner.axis_range(axis);
        [self.grid.cell_center(axis, i).clamp(lo, hi), 0.5 * self.width(axis, i)]
    }

    fn find_cells(&mut self) {
        let mut cells = BTreeSet::new();
        for (placed, cutting) in self.shapes.iter().zip(&self.cutting) {
            let Some(cutting) = cutting else { continue };
            let bounds = placed.op.shape().aabb();
            let along = |a: Axis3D| {
                let (lo, hi) = bounds.axis_range(a);
                self.cells_between(a, lo, hi)
            };
            if let (Some(sides), Some(straight)) = (&cutting.sides, cutting.straight) {
                let (u, v) = sheet_tangential_axes(straight);
                let levels = along(straight);
                for side in sides {
                    let [lo, hi] = side.bounds();
                    let across_u = self.cells_between(u, lo[0], hi[0]);
                    for j in self.cells_between(v, lo[1], hi[1]) {
                        let [at_v, half_v] = self.middle_and_half(v, j);
                        for i in across_u.clone() {
                            let [at_u, half_u] = self.middle_and_half(u, i);
                            if !side.is_near([at_u, at_v], half_u.hypot(half_v)) {
                                continue;
                            }
                            cells.extend(levels.clone().map(|k| {
                                let mut at = Vector3::new(k, k, k);
                                (*at.get_axis_mut(u), *at.get_axis_mut(v)) = (i, j);
                                key(at)
                            }));
                        }
                    }
                }
                continue;
            }
            for z in along(Axis3D::Z) {
                for y in along(Axis3D::Y) {
                    for x in along(Axis3D::X) {
                        let at = Vector3::new(x, y, z);
                        let [middle, half] =
                            [0, 1].map(|n| Vector3::from_axes(|a| self.middle_and_half(a, *at.get_axis(a))[n]));
                        if cutting.is_near(middle, half) {
                            cells.insert(key(at));
                        }
                    }
                }
            }
        }
        self.cells = cells;
    }

    /// Those of `shapes` that can hold a point of the cells at `cell` along `axis`, or of the ones next to them.
    fn near_along<'s>(&self, shapes: &[&'s Placed<'a>], axis: Axis3D, cell: usize) -> Vec<&'s Placed<'a>> {
        let (first, last) = self.inner.axis_range(axis);
        let start = self.grid.lines.get_axis(axis)[cell];
        let before = cell.checked_sub(1).map_or(0.0, |b| self.width(axis, b));
        let after = if cell + 1 < *self.grid.size.get_axis(axis) { self.width(axis, cell + 1) } else { 0.0 };
        let (lo, hi) = (start - before, start + self.width(axis, cell) + after);
        let range = (lo.clamp(first, last), hi.clamp(first, last));
        shapes.iter().copied().filter(|shape| shape.reaches(axis, range)).collect()
    }

    /// Calls `visit` for each cell with the shapes that can hold a point of it or of its neighbours.
    fn visit_cells(&self, mut visit: impl FnMut(At, &[&Placed])) {
        let all: Vec<&Placed> = self.shapes.iter().collect();
        let (mut in_x, mut in_y) = ((usize::MAX, Vec::new()), (usize::MAX, Vec::new()));
        // They are in order of x, then y
        for &[x, y, z] in &self.cells {
            if in_x.0 != x {
                in_x = (x, self.near_along(&all, Axis3D::X, x));
                in_y.0 = usize::MAX;
            }
            if in_y.0 != y {
                in_y = (y, self.near_along(&in_x.1, Axis3D::Y, y));
            }
            visit(Vector3::new(x, y, z), &self.near_along(&in_y.1, Axis3D::Z, z));
        }
    }

    /// The place `exact`, seen from `cell`.
    fn place(&self, exact: Vector3<f64>, cell: At) -> Place {
        let middle = Vector3::from_axes(|a| self.grid.cell_center(a, *cell.get_axis(a)));
        Place { exact: onto_interior(&self.inner, exact), middle: onto_interior(&self.inner, middle) }
    }

    fn material_at(&self, near: &[&Placed], place: Place) -> MaterialId {
        let shapes = near.iter().map(|s| (s.id, s.op));
        let holds = |id: ShapeId, shape: &Shape| match &self.cutting[id.index()] {
            Some(cutting) => cutting.holds(place.exact, place.middle),
            None => shape.contains_volume(place.middle),
        };
        ContinuousScene::eval_volume_of(shapes, holds).0
    }

    fn in_sheet(&self, near: &[&Placed], plane: &SheetPlane, place: Place) -> bool {
        let normal = plane.normal;
        let (u, v) = sheet_tangential_axes(normal);
        let coord = self.grid.lines.get_axis(normal)[plane.plane_index];
        let shapes = near.iter().map(|s| (s.id, s.op));
        let reaches = |id: ShapeId, shape: &Shape| match &self.cutting[id.index()] {
            Some(cutting) => {
                cutting.reaches_sheet((normal, coord), place.exact, place.middle, self.sheet_tolerance)
            }
            None => {
                let at = [*place.middle.get_axis(u), *place.middle.get_axis(v)];
                shape.reaches_sheet((normal, coord), at, self.sheet_tolerance)
            }
        };
        let (material, _) = ContinuousScene::eval_sheet_of(shapes, reaches);
        material.is_some_and(|m| is_pec(self.scene, m))
    }

    /// The cells that have the edge along `axis` at `at`, or with `None` the corner.
    fn around(&self, axis: Option<Axis3D>, at: At) -> Vec<At> {
        let range = Vector3::from_axes(|a| {
            let i = *at.get_axis(a);
            if axis == Some(a) { i..i + 1 } else { i.saturating_sub(1)..(i + 1).min(*self.grid.size.get_axis(a)) }
        });
        let mut cells = Vec::with_capacity(8);
        for z in range.z {
            for y in range.y.clone() {
                cells.extend(range.x.clone().map(|x| Vector3::new(x, y, z)));
            }
        }
        cells
    }

    /// Whether `exact`, on an edge along `axis` or with `None` on a corner, is in copper of any of the `cells` there.
    fn in_copper(
        &self,
        near: &[&Placed],
        axis: Option<Axis3D>,
        cells: &[At],
        sheets: &[&SheetPlane],
        exact: Vector3<f64>,
    ) -> bool {
        cells.iter().any(|&cell| {
            let beside = Vector3::from_axes(|a| {
                let (at, middle) = (*exact.get_axis(a), self.grid.cell_center(a, *cell.get_axis(a)));
                if axis == Some(a) { at } else { at + BESIDE_M.copysign(middle - at) }
            });
            let place = self.place(beside, cell);
            is_pec(self.scene, self.material_at(near, place))
                || sheets.iter().any(|sheet| self.in_sheet(near, sheet, place))
        })
    }

    /// The sheets that the edge along `axis` at `at` lies on, or with `None` the corner.
    fn sheets_at(&self, axis: Option<Axis3D>, at: At) -> Vec<&SheetPlane> {
        self.sheets.iter().filter(|s| axis != Some(s.normal) && s.plane_index == *at.get_axis(s.normal)).collect()
    }

    fn corner(&self, at: At) -> Vector3<f64> {
        Vector3::from_axes(|a| self.grid.lines.get_axis(a)[*at.get_axis(a)])
    }

    /// The part of the edge along `axis` at `at` that is outside of all copper.
    fn free_part(&self, near: &[&Placed], axis: Axis3D, at: At) -> f64 {
        let (cells, sheets) = (self.around(Some(axis), at), self.sheets_at(Some(axis), at));
        let (start, width) = (self.corner(at), self.width(axis, *at.get_axis(axis)));
        let in_copper = |t: f64| {
            let mut exact = start;
            *exact.get_axis_mut(axis) += t * width;
            self.in_copper(near, Some(axis), &cells, &sheets, exact)
        };
        // Where it goes in or out of the copper, between points close enough to find what is worth finding
        let mut free = 0.0;
        let mut from = (0.0, in_copper(NEAR_END));
        for t in [0.25, 0.5, 0.75, 1.0] {
            let to = (t, in_copper(f64::min(t, 1.0 - NEAR_END)));
            let mut change = if from.1 { to.0 } else { from.0 };
            if from.1 != to.1 {
                let (mut lo, mut hi) = (from.0, to.0);
                for _ in 0..12 {
                    let middle = 0.5 * (lo + hi);
                    if in_copper(middle) == from.1 { lo = middle } else { hi = middle }
                }
                change = 0.5 * (lo + hi);
            }
            free += match (from.1, to.1) {
                (false, false) => to.0 - from.0,
                (false, true) => change - from.0,
                (true, false) => to.0 - change,
                (true, true) => 0.0,
            };
            from = to;
        }
        let least = f64::from(MIN_FREE_EDGE);
        if free <= 0.0 { 0.0 } else if free > 1.0 - least { 1.0 } else { free.max(least) }
    }

    /// Which way the surface faces where it cuts the edge along `axis` at `at`, away from the copper. `None` if it isn't
    /// cut just once.
    fn normal(&self, near: &[&Placed], axis: Axis3D, at: At) -> Option<Vector3<f64>> {
        let (all, sheets) = (self.around(Some(axis), at), self.sheets_at(Some(axis), at));
        let (start, width) = (self.corner(at), self.width(axis, *at.get_axis(axis)));
        // Where it is cut, and whether the start is copper
        let cut = |aside: Option<(Axis3D, f64)>| {
            let is_there = |cell: &At| {
                aside.is_none_or(|(a, by)| (*cell.get_axis(a) == *at.get_axis(a)) == (by > 0.0))
            };
            let cells: Vec<At> = all.iter().copied().filter(is_there).collect();
            let mut from = start;
            if let Some((a, by)) = aside {
                *from.get_axis_mut(a) += by;
            }
            let in_copper = |t: f64| {
                let mut exact = from;
                *exact.get_axis_mut(axis) += t * width;
                self.in_copper(near, Some(axis), &cells, &sheets, exact)
            };
            let (mut lo, mut hi) = (NEAR_END, 1.0 - NEAR_END);
            let is_first = in_copper(lo);
            if is_first == in_copper(hi) {
                return None;
            }
            for _ in 0..24 {
                let middle = 0.5 * (lo + hi);
                if in_copper(middle) == is_first { lo = middle } else { hi = middle }
            }
            Some((0.5 * (lo + hi) * width, is_first))
        };
        let (here, is_first) = cut(None)?;
        let outwards = if is_first { 1.0 } else { -1.0 };
        let normal = Vector3::from_axes(|a| {
            if a == axis {
                return outwards;
            }
            // Beyond a corner of the copper there may be nothing on one side
            let line = *at.get_axis(a);
            let cells = [line.checked_sub(1), Some(line).filter(|&cell| cell < *self.grid.size.get_axis(a))];
            let slopes = cells.into_iter().zip([-1.0, 1.0]).filter_map(|(cell, side)| {
                let by = side * BESIDE_EDGE * self.width(a, cell?);
                let (there, still_first) = cut(Some((a, by)))?;
                (still_first == is_first).then_some((there - here) / by)
            });
            let slopes: Vec<f64> = slopes.collect();
            let mean = slopes.iter().sum::<f64>() / slopes.len().max(1) as f64;
            -outwards * mean
        });
        Some(normal.normalize())
    }

    fn node_in_copper(&self, near: &[&Placed], at: At) -> bool {
        self.in_copper(near, None, &self.around(None, at), &self.sheets_at(None, at), self.corner(at))
    }

    /// Looks at every edge and corner of the cells.
    fn measure(&mut self) {
        let mut edges = Vector3::from_axes(|_| HashMap::new());
        let mut normals = Vector3::from_axes(|_| HashMap::new());
        let mut nodes = HashMap::new();
        self.visit_cells(|cell, near| {
            for axis in Axis3D::ALL {
                for at in edges_of(cell, axis) {
                    edges.get_axis_mut(axis).entry(key(at)).or_insert_with(|| {
                        let free = self.free_part(near, axis, at);
                        if self.scene.copper_surface.is_some() && free > 0.0 && free < 1.0 {
                            normals.get_axis_mut(axis).extend(self.normal(near, axis, at).map(|n| (key(at), n)));
                        }
                        free
                    });
                }
            }
            for at in nodes_of(cell) {
                nodes.entry(key(at)).or_insert_with(|| self.node_in_copper(near, at));
            }
        });
        self.edges = edges;
        self.normals = normals;
        self.nodes = nodes;
    }

    fn is_copper(&self, cell: At) -> bool {
        self.copper[[cell.z, cell.y, cell.x]]
    }

    /// Whether the corners of `nodes` that are in copper hang together by edges between them that are.
    fn hangs_together(&self, nodes: &[At]) -> bool {
        let mut left: Vec<At> = nodes.iter().copied().filter(|at| self.nodes[&key(*at)]).collect();
        let Some(first) = left.pop() else { return false };
        let mut reached = vec![first];
        while let Some(from) = reached.pop() {
            left.retain(|&to| {
                let joined = Axis3D::ALL.iter().any(|&a| {
                    let (lo, hi) = if from.get_axis(a) < to.get_axis(a) { (from, to) } else { (to, from) };
                    moved(lo, a, 1) == hi && self.edges.get_axis(a).get(&key(lo)) == Some(&0.0)
                });
                if joined {
                    reached.push(to);
                }
                !joined
            });
        }
        left.is_empty()
    }

    /// Copper cells whose copper is too thin for the corners of the grid to carry a current along it. They stay whole.
    fn unresolved(&self) -> Unresolved {
        let mut found = Unresolved::default();
        for &cell in &self.cells {
            let at = Vector3::from(cell);
            if !self.is_copper(at) {
                continue;
            }
            if !self.hangs_together(&nodes_of(at)) {
                found.cells.insert(cell);
            }
            for a in Axis3D::ALL {
                let next = moved(at, a, 1);
                if *next.get_axis(a) < *self.grid.size.get_axis(a) && self.is_copper(next) {
                    let (u, v) = a.curl_axes();
                    let shared = [next, moved(next, u, 1), moved(next, v, 1), moved(moved(next, u, 1), v, 1)];
                    if !shared.iter().any(|at| self.nodes[&key(*at)]) {
                        found.cells.extend([cell, key(next)]);
                    }
                }
            }
        }
        for (p, plane) in self.sheets.iter().enumerate() {
            let (u, v) = sheet_tangential_axes(plane.normal);
            for iv in 0..plane.nv {
                for iu in 0..plane.nu {
                    if !self.sheet_is_copper(plane, iu, iv) || !self.sheet_is_cut(plane, iu, iv) {
                        continue;
                    }
                    let at = self.sheet_cell(plane, iu, iv);
                    let corners = [at, moved(at, u, 1), moved(at, v, 1), moved(moved(at, u, 1), v, 1)];
                    if !self.hangs_together(&corners) {
                        found.sheet_cells.insert((p, iu, iv));
                    }
                    let [_, after_u, after_v, last] = corners;
                    for (next, shared) in [((iu + 1, iv), [after_u, last]), ((iu, iv + 1), [after_v, last])] {
                        let inside = next.0 < plane.nu && next.1 < plane.nv;
                        if inside
                            && self.sheet_is_copper(plane, next.0, next.1)
                            && !shared.iter().any(|at| self.nodes[&key(*at)])
                        {
                            found.sheet_cells.extend([(p, iu, iv), (p, next.0, next.1)]);
                        }
                    }
                }
            }
        }
        found
    }

    fn sheet_cell(&self, plane: &SheetPlane, iu: usize, iv: usize) -> At {
        let (u, v) = sheet_tangential_axes(plane.normal);
        let mut at = Vector3::new(0, 0, 0);
        *at.get_axis_mut(plane.normal) = plane.plane_index;
        *at.get_axis_mut(u) = iu;
        *at.get_axis_mut(v) = iv;
        at
    }

    fn sheet_is_copper(&self, plane: &SheetPlane, iu: usize, iv: usize) -> bool {
        plane.get(iu, iv).is_some_and(|m| is_pec(self.scene, m))
    }

    /// Whether the cell above or below the sheet is one with a surface through it.
    fn sheet_is_cut(&self, plane: &SheetPlane, iu: usize, iv: usize) -> bool {
        let count = *self.grid.size.get_axis(plane.normal);
        beside(plane.plane_index, count).any(|n| {
            let mut at = self.sheet_cell(plane, iu, iv);
            *at.get_axis_mut(plane.normal) = n;
            self.cells.contains(&key(at))
        })
    }

    /// Makes the edges and corners of all copper that isn't cut copper again: what is further inside, and
    /// `as_steps`. Edges that aren't near any and are all free need no mention.
    fn keep_copper(&mut self, as_steps: &Unresolved) {
        let whole = |cell: At| {
            self.is_copper(cell) && (!self.cells.contains(&key(cell)) || as_steps.cells.contains(&key(cell)))
        };
        let whole_sheet = |p: usize, iu: usize, iv: usize| {
            let plane = &self.sheets[p];
            self.sheet_is_copper(plane, iu, iv)
                && (!self.sheet_is_cut(plane, iu, iv) || as_steps.sheet_cells.contains(&(p, iu, iv)))
        };
        let sheets_around = |axis: Option<Axis3D>, at: At| {
            let mut found = Vec::new();
            for (p, plane) in self.sheets.iter().enumerate() {
                if axis == Some(plane.normal) || plane.plane_index != *at.get_axis(plane.normal) {
                    continue;
                }
                let (u, v) = sheet_tangential_axes(plane.normal);
                for cell in self.around(axis, at) {
                    found.push((p, *cell.get_axis(u), *cell.get_axis(v)));
                }
            }
            found
        };
        let mut edges = self.edges.clone();
        for axis in Axis3D::ALL {
            edges.get_axis_mut(axis).retain(|&at, free| {
                let at = Vector3::from(at);
                let (cells, sheets) = (self.around(Some(axis), at), sheets_around(Some(axis), at));
                if cells.iter().any(|&c| whole(c)) || sheets.iter().any(|&(p, iu, iv)| whole_sheet(p, iu, iv)) {
                    *free = 0.0;
                }
                let is_stepped = cells.iter().any(|&c| self.is_copper(c))
                    || sheets.iter().any(|&(p, iu, iv)| self.sheet_is_copper(&self.sheets[p], iu, iv));
                *free < 1.0 || is_stepped
            });
        }
        let mut nodes = self.nodes.clone();
        for (&at, copper) in &mut nodes {
            let at = Vector3::from(at);
            *copper |= self.around(None, at).into_iter().any(whole)
                || sheets_around(None, at).into_iter().any(|(p, iu, iv)| whole_sheet(p, iu, iv));
        }
        self.edges = edges;
        self.nodes = nodes;
    }

    /// Gives copper cells with a free part the mean of the materials in that part. If it is too small to find any, they
    /// get what their neighbours have.
    fn fill_around(&self, volume: &mut Volume) {
        let mut without = Vec::new();
        let mean = |found: &[CellProps]| CellProps::mean(found.iter().map(|&props| (props, 1)));
        let mut filled: HashMap<[usize; 3], CellProps> = HashMap::new();
        self.visit_cells(|at, near| {
            let is_mixed = volume.mixed_cells.contains_key(&[at.z, at.y, at.x]);
            if !self.is_copper(at) && !is_mixed {
                return;
            }
            let mut found = Vec::with_capacity(SAMPLES.pow(3));
            for n in 0..SAMPLES.pow(3) {
                let part = Vector3::new(n % SAMPLES, n / SAMPLES % SAMPLES, n / (SAMPLES * SAMPLES));
                let p = Vector3::from_axes(|a| {
                    let i = *at.get_axis(a);
                    let t = (*part.get_axis(a) as f64 + 0.5) / SAMPLES as f64;
                    self.grid.lines.get_axis(a)[i] + t * self.width(a, i)
                });
                let material = self.material_at(near, self.place(p, at));
                if !is_pec(self.scene, material) {
                    found.push(CellProps::of(self.scene, material));
                }
            }
            if found.is_empty() {
                without.push(at);
            } else {
                filled.insert(key(at), mean(&found));
            }
        });
        for at in without {
            let mut found = Vec::new();
            for a in Axis3D::ALL {
                for i in [at.get_axis(a).checked_sub(1), Some(at.get_axis(a) + 1)].into_iter().flatten() {
                    let mut next = at;
                    *next.get_axis_mut(a) = i;
                    if i >= *self.grid.size.get_axis(a) {
                        continue;
                    }
                    if let Some(&props) = filled.get(&key(next)) {
                        found.push(props);
                    } else if !self.is_copper(next) {
                        let material = MaterialId(volume.materials[[next.z, next.y, next.x]]);
                        found.push(CellProps::of(self.scene, material));
                    }
                }
            }
            if !found.is_empty() {
                volume.set_cell([at.z, at.y, at.x], mean(&found));
            }
        }
        for ([i, j, k], materials) in filled {
            volume.set_cell([k, j, i], materials);
        }
    }

    fn finish(&self) -> CutCopper {
        let mut out = CutCopper::default();
        for axis in Axis3D::ALL {
            let shape = axis.edge_shape(self.grid.size);
            let edges = out.edges.get_axis_mut(axis);
            let normals = self.normals.get_axis(axis);
            edges.extend(self.edges.get_axis(axis).iter().map(|(&at, &free)| CutEdge {
                edge_idx: flatten(shape, Vector3::from(at)),
                free: free as f32,
                normal: normals.get(&at).map_or(Vector3::new(0.0, 0.0, 0.0), |n| n.map(|v| v as f32)),
            }));
            edges.sort_by_key(|edge| edge.edge_idx);

            let shape = axis.face_shape(self.grid.size);
            let faces = out.faces.get_axis_mut(axis);
            for &cell in &self.cells {
                for side in 0..2 {
                    let at = moved(Vector3::from(cell), axis, side);
                    let free = self.free_area(axis, at);
                    // One without a free edge has no field, and is left as it is
                    if free > 0.0 && free < 1.0 {
                        faces.push(CutFace { face_idx: flatten(shape, at), free: free as f32 });
                    }
                }
            }
            faces.sort_by_key(|face| face.face_idx);
            faces.dedup_by_key(|face| face.face_idx);
        }
        out
    }

    /// The part of a face that is outside of copper, with a straight cut from edge to edge. Its size only has to agree
    /// with the free parts of its edges: the speed of a wave along a wire is right only if both are cut alike.
    fn free_area(&self, normal: Axis3D, at: At) -> f64 {
        let (u, v) = normal.curl_axes();
        let edge = |axis: Axis3D, at: At| self.edges.get_axis(axis).get(&key(at)).copied().unwrap_or(1.0);
        let node = |du: usize, dv: usize| self.nodes[&key(moved(moved(at, u, du), v, dv))];
        let along_u = [edge(u, at), edge(u, moved(at, v, 1))];
        let along_v = [edge(v, at), edge(v, moved(at, u, 1))];
        // A corner, whether it is in copper, and the free parts of its two edges
        let corners = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(du, dv)| (node(du, dv), along_u[dv], along_v[du]));
        let [low, right, up, far] = corners.map(|(copper, ..)| copper);
        if along_u.iter().chain(&along_v).all(|&free| free == 0.0) {
            return 0.0;
        }
        let in_copper = corners.iter().filter(|corner| corner.0).count();
        match in_copper {
            0 => 1.0,
            // The cut goes across, from one edge to the opposite one
            2 if low == right => 0.5 * (along_v[0] + along_v[1]),
            2 if low == up => 0.5 * (along_u[0] + along_u[1]),
            1 | 2 => {
                debug_assert!(in_copper == 1 || low == far);
                1.0 - corners.iter().filter(|c| c.0).map(|(_, fu, fv)| 0.5 * (1.0 - fu) * (1.0 - fv)).sum::<f64>()
            }
            3 => corners.iter().filter(|c| !c.0).map(|(_, fu, fv)| 0.5 * fu * fv).sum(),
            // Only a gap between two pieces of copper is free
            _ => 0.25 * (along_u.iter().sum::<f64>() + along_v.iter().sum::<f64>()),
        }
    }
}

/// What stays copper as a whole.
#[derive(Default)]
struct Unresolved {
    cells: HashSet<[usize; 3]>,
    /// Index of the plane, and the cell on it.
    sheet_cells: HashSet<(usize, usize, usize)>,
}
