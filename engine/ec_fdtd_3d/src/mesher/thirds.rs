//! The thirds rule (@pitfall(PIT-007)): where the straight edges of the final PEC outline are,
//! and how wide each edge's straddling cell can be.
//!
//! 1. **Edges.** On every plane that holds PEC sheets, the faces of boxes and sheets reaching the
//!    plane are candidate edges. A candidate is an edge where the plane is metal on one side and
//!    not on the other, in some row between the faces across it ([`metal_on_plane`]: a PEC sheet,
//!    or solid PEC just above or below). So a slot cut by a removal has edges; the seam between
//!    two touching sheets does not, nor does a trace's end under a solid pad.
//! 2. **Pins.** An edge on a line that must stay ([`fixed_coords`]: a flat face of a solid such
//!    as a substrate or a via, of a removal that cuts one, or of a sheet the rule does not handle)
//!    keeps a plain grid line, since a straddling cell around it cannot exist. So does an edge
//!    with metal on both sides in different rows, and one whose outer line would leave the
//!    domain.
//! 3. **Width.** The straddling cell starts at `thirds_edge` (default: a sixth of the metal's
//!    width, at most half the local cell limit), never wider than the local cell limit or 3/4
//!    of the metal's width. It shrinks so that it contains no fixed grid line, and so that it
//!    meets a neighbouring edge's straddling cell no further than its outer line. Soft lines
//!    (feature faces, curved shapes' bounding faces) within one cell width of it are dropped.
//! 4. **Refit.** Grading can still split a straddling cell (next to a short interval, say).
//!    [`refit`] shrinks each split one by a fifth and the axis is graded again; an edge whose
//!    cell would fall below an eighth of its first width keeps a plain line instead.

use gpu_common::primitives::Axis3D;

use super::{C0, Limit, Mesher, grid::AnchorSource};
use crate::scene::{Aabb, ContinuousScene, CsgOp, MaterialId, MaterialKind, Shape};

/// How many times an axis is graded again before still-split cells give up: enough for a cell
/// to shrink by a fifth at a time to its floor (`0.8^10 < 1/8`).
pub(super) const MAX_REFITS: usize = 12;

/// A straight edge of the PEC outline on one axis, and the grid lines it asks for.
#[derive(Clone, Debug)]
pub(super) struct ThirdsEdge {
    pub coord: f64,
    /// `+1` when the metal lies above `coord`, `-1` when below.
    pub side: f64,
    /// Width of the straddling cell, or `None` for a plain line on the edge.
    pub delta: Option<f64>,
    /// Narrowest straddling cell worth keeping.
    pub floor: f64,
    pub sources: Vec<AnchorSource>,
}

impl ThirdsEdge {
    /// The straddling cell's two faces, 2/3 of `delta` outside the metal and 1/3 inside, or the
    /// edge itself.
    pub fn lines(&self) -> Vec<f64> {
        match self.delta {
            Some(d) if self.side > 0.0 => vec![self.coord - 2.0 / 3.0 * d, self.coord + d / 3.0],
            Some(d) => vec![self.coord - d / 3.0, self.coord + 2.0 / 3.0 * d],
            None => vec![self.coord],
        }
    }
}

fn is_pec(scene: &ContinuousScene, m: Option<MaterialId>) -> bool {
    m.and_then(|id| scene.material(id))
        .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
}

/// Shapes whose faces are straight lines on every plane: boxes and sheets.
pub(super) fn straight(shape: &Shape) -> bool {
    matches!(shape, Shape::Box { .. } | Shape::Sheet { .. })
}

/// Whether the plane `normal = coord` is metal at tangential `(u, v)`: a PEC sheet there, or
/// solid PEC within `step` above or below it (a pad on a trace's end, say), and the shape that
/// placed the sheet material there.
pub(super) fn metal_on_plane(
    scene: &ContinuousScene,
    normal: Axis3D,
    coord: f64,
    (u, v): (f64, f64),
    sheet_tol: f64,
    step: f64,
) -> (bool, Option<crate::features::ShapeId>) {
    let (sheet, owner) = scene.eval_sheet(normal, coord, u, v, sheet_tol);
    let solid = [-step, step].into_iter().any(|dn| {
        let p = crate::scene::sheet_point_to_3d(normal, coord + dn, u, v);
        is_pec(scene, Some(scene.eval_volume(p).0))
    });
    (is_pec(scene, sheet) || solid, owner)
}

/// The grid lines op `index` asks for on `axis` under the thirds rule, each with `true` when it
/// stays wherever the rule's edges go (hard) and `false` when a straddling cell may drop it
/// (soft). PEC sheets' in-plane edges come from the outline instead, so they ask for none. Flat
/// faces of boxes, sheets and the caps of cylinders and frustums are hard, unless they belong to
/// a removal that cuts only sheets; the bounding faces of curved shapes are soft, since they are
/// not faces at all.
pub(super) fn anchor_roles(
    scene: &ContinuousScene,
    index: usize,
    axis: Axis3D,
) -> Vec<(f64, bool)> {
    let op = &scene.ops()[index];
    if replaces_anchors(scene, index, axis) {
        return Vec::new();
    }
    let shape = op.shape();
    let flat = match shape {
        Shape::Box { .. } | Shape::Sheet { .. } => true,
        Shape::Cylinder { axis: a, .. }
        | Shape::Frustum { axis: a, .. }
        | Shape::Extruded2d { axis: a, .. }
        | Shape::Sheet2d { normal: a, .. } => *a == axis,
        Shape::Sphere { .. } | Shape::Transformed { .. } => false,
    };
    let hard = flat && (matches!(op, CsgOp::Add { .. }) || pins(scene, index));
    let mut coords = Vec::new();
    shape.collect_anchors(axis, &mut coords);
    coords.into_iter().map(|x| (x, hard)).collect()
}

fn overlaps(a: Aabb, b: Aabb) -> bool {
    Axis3D::ALL.into_iter().all(|axis| {
        let (a0, a1) = a.axis_range(axis);
        let (b0, b1) = b.axis_range(axis);
        a0.max(b0) < a1.min(b1)
    })
}

/// `true` when op `index`'s faces must stay grid lines under the thirds rule: a solid, or a
/// removal that cuts into one. Its faces pin any outline edge on them.
pub(super) fn pins(scene: &ContinuousScene, index: usize) -> bool {
    let ops = scene.ops();
    match &ops[index] {
        CsgOp::Add { shape, .. } => !shape.is_sheet(),
        CsgOp::Remove { shape, target, .. } => {
            !shape.is_sheet()
                && ops[..index].iter().any(|op| match op {
                    CsgOp::Add { shape: s, material } => {
                        !s.is_sheet()
                            && target.is_none_or(|t| t == *material)
                            && overlaps(s.aabb(), shape.aabb())
                    }
                    CsgOp::Remove { .. } => false,
                })
        }
    }
}

/// Shape faces on `axis` that stay grid lines under the thirds rule wherever its edges go (the
/// hard [`anchor_roles`]). An outline edge on one keeps a plain line.
pub(super) fn fixed_coords(scene: &ContinuousScene, axis: Axis3D) -> Vec<f64> {
    (0..scene.ops().len())
        .flat_map(|i| anchor_roles(scene, i, axis))
        .filter_map(|(x, hard)| hard.then_some(x))
        .collect()
}

/// `true` when the thirds rule replaces op `index`'s own anchors on `axis`: a PEC sheet's
/// in-plane edges come from the outline instead.
pub(super) fn replaces_anchors(scene: &ContinuousScene, index: usize, axis: Axis3D) -> bool {
    match &scene.ops()[index] {
        CsgOp::Add { shape, material } => shape
            .sheet_plane()
            .is_some_and(|(normal, _)| normal != axis && is_pec(scene, Some(*material))),
        _ => false,
    }
}

/// See [`outline_edges`].
type OutlineEdge = (f64, f64, Vec<AnchorSource>, Vec<usize>);

fn sort_dedup(v: &mut Vec<f64>, tol: f64) {
    v.sort_by(f64::total_cmp);
    v.dedup_by(|a, b| (*a - *b).abs() <= tol);
}

/// Edges of the PEC outline crossing `axis`, sorted: `(coord, side, sources, planes)` with `side`
/// `+1` (metal above), `-1` (below) or `0` (both, in different rows), and `planes` the sheet planes
/// (numbered in scene order) the edge lies on.
pub(super) fn outline_edges(
    scene: &ContinuousScene,
    axis: Axis3D,
    tol: f64,
    sheet_tol: f64,
) -> Vec<OutlineEdge> {
    let mut planes: Vec<(Axis3D, f64)> = Vec::new();
    for op in scene.ops() {
        if let CsgOp::Add { shape, material } = op
            && let Some((normal, coord)) = shape.sheet_plane()
            && normal != axis
            && is_pec(scene, Some(*material))
            && !planes
                .iter()
                .any(|&(n, c)| n == normal && (c - coord).abs() <= sheet_tol)
        {
            planes.push((normal, coord));
        }
    }

    // Removals carve a sheet only where a point lies inside them by more than the sheet
    // tolerance, so probes step further than that.
    let step = 4.0 * sheet_tol + tol;
    let mut found: Vec<OutlineEdge> = Vec::new();
    for (plane, (normal, coord)) in planes.into_iter().enumerate() {
        let across = Axis3D::ALL
            .into_iter()
            .find(|&a| a != axis && a != normal)
            .expect("three axes");
        let (u_ax, _) = crate::scene::sheet_tangential_axes(normal);
        // Edges lie on faces of boxes and sheets reaching the plane; every shape reaching it
        // (a round pad, say) splits the rows they are probed in.
        let (mut along_c, mut across_c) = (Vec::new(), Vec::new());
        for op in scene.ops() {
            let shape = op.shape();
            let (lo, hi) = shape.aabb().axis_range(normal);
            if coord >= lo - sheet_tol && coord <= hi + sheet_tol {
                if straight(shape) {
                    shape.collect_anchors(axis, &mut along_c);
                }
                shape.collect_anchors(across, &mut across_c);
            }
        }
        sort_dedup(&mut along_c, tol);
        sort_dedup(&mut across_c, tol);
        let sample = |t: f64, w: f64| {
            let uv = if axis == u_ax { (t, w) } else { (w, t) };
            metal_on_plane(scene, normal, coord, uv, sheet_tol, step)
        };
        for &e in &along_c {
            for row in across_c.windows(2) {
                // A curved shape (a round clearance, say) can cross `e` inside a row, so probe a
                // quarter, half and three quarters along it and skip the row unless all three
                // agree: there the change in metal comes from the curve, not an edge on `e`.
                let at = |f: f64| {
                    let w = row[0] + f * (row[1] - row[0]);
                    (sample(e - step, w), sample(e + step, w))
                };
                let ((b, below_owner), (a, above_owner)) = at(0.5);
                if a == b
                    || [0.25, 0.75].into_iter().any(|f| {
                        let ((b2, _), (a2, _)) = at(f);
                        (b2, a2) != (b, a)
                    })
                {
                    continue;
                }
                let side = if a { 1.0 } else { -1.0 };
                let sources = [below_owner, above_owner]
                    .into_iter()
                    .flatten()
                    .map(AnchorSource::from);
                match found.iter_mut().find(|f| (f.0 - e).abs() <= tol) {
                    Some(f) => {
                        if f.1 != side {
                            f.1 = 0.0;
                        }
                        f.2.extend(sources);
                        if !f.3.contains(&plane) {
                            f.3.push(plane);
                        }
                    }
                    None => found.push((e, side, sources.collect(), vec![plane])),
                }
            }
        }
    }
    for f in &mut found {
        f.2.sort_unstable();
        f.2.dedup();
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found
}

impl Mesher {
    /// The thirds-rule edges on `axis`, with first straddling widths that fit between `fixed`
    /// (the grid lines that stay wherever the edges go) and each other.
    pub(super) fn thirds_edges(
        &self,
        scene: &ContinuousScene,
        axis: Axis3D,
        domain: Aabb,
        fixed: &[f64],
    ) -> Vec<ThirdsEdge> {
        let tol = self.snap_on(axis);
        let raw = outline_edges(scene, axis, tol, self.sheet_tolerance);
        let (d_lo, d_hi) = domain.axis_range(axis);

        // First pass: each edge's target width, or a plain line.
        let mut edges: Vec<ThirdsEdge> = raw
            .iter()
            .map(|(coord, side, sources, on_planes)| {
                let (e, side) = (*coord, *side);
                let plain = |floor: f64| ThirdsEdge {
                    coord: e,
                    side,
                    delta: None,
                    floor,
                    sources: sources.clone(),
                };
                if side == 0.0 || fixed.iter().any(|x| (x - e).abs() <= tol) {
                    return plain(0.0);
                }
                // The metal's width: to the next edge on the metal side on one of its own sheet
                // planes (an edge on another plane bounds other metal), or the domain's end.
                let room_in = if side > 0.0 { d_hi - e } else { e - d_lo };
                let width = raw
                    .iter()
                    .filter(|o| o.3.iter().any(|p| on_planes.contains(p)))
                    .map(|o| (o.0 - e) * side)
                    .filter(|&d| d > tol)
                    .fold(room_in, f64::min);
                let local = self.straddle_limit(scene, axis, e);
                let target = match self.thirds_edge {
                    Some(t) => t.min(local),
                    None => (width / 6.0).min(0.5 * local),
                };
                // Narrower than the snap tolerance, the cell would merge other anchors into it.
                let floor = (target / 8.0).max(self.min_cell).max(tol);
                let room_out = if side > 0.0 { e - d_lo } else { d_hi - e };
                if room_out <= 2.0 / 3.0 * target + tol {
                    return plain(floor);
                }
                ThirdsEdge {
                    delta: Some(target.min(0.75 * width)),
                    ..plain(floor)
                }
            })
            .collect();

        // Second pass: no fixed line strictly inside a straddling cell, and neighbouring
        // straddling cells meet no further than their outer lines.
        let snapshot = edges.clone();
        for edge in &mut edges {
            let Some(mut delta) = edge.delta else {
                continue;
            };
            let e = edge.coord;
            // How far the cell reaches past `e` towards a point at signed distance `d`.
            let reach = |d: f64| {
                if d * edge.side > 0.0 {
                    1.0 / 3.0
                } else {
                    2.0 / 3.0
                }
            };
            for &x in fixed {
                let d = x - e;
                if d.abs() > tol {
                    delta = delta.min(d.abs() / reach(d));
                }
            }
            for other in &snapshot {
                let d = other.coord - e;
                if d.abs() <= tol {
                    continue;
                }
                let theirs = match other.delta {
                    None => 0.0,
                    // `other` reaches 1/3 towards `e` when its metal faces `e`.
                    Some(_) if -d * other.side > 0.0 => 1.0 / 3.0,
                    Some(_) => 2.0 / 3.0,
                };
                delta = delta.min(d.abs() / (reach(d) + theirs));
            }
            edge.delta = (delta >= edge.floor).then_some(delta);
        }
        edges
    }

    /// The widest cell the generator allows around an edge at `e` on `axis`: the wavelength
    /// rule with every shape near `e`, refinements there, and `max_cell`.
    fn straddle_limit(&self, scene: &ContinuousScene, axis: Axis3D, e: f64) -> f64 {
        let window = 0.5 * self.free_space_step();
        let near = |lo: f64, hi: f64| lo <= e + window && hi >= e - window;
        let mut n_max = 1.0f64;
        for op in scene.ops() {
            let (lo, hi) = op.shape().aabb().axis_range(axis);
            if let CsgOp::Add { material, .. } = op
                && near(lo, hi)
                && let Some(m) = scene.material(*material)
            {
                n_max = n_max.max(m.kind.refractive_index());
            }
        }
        let mut limit = C0 / (self.f_max_hz * n_max * self.cells_per_wavelength);
        if let Some(cap) = self.max_cell {
            limit = limit.min(cap);
        }
        for r in self.refinements.iter().filter(|r| r.axis == axis) {
            let (lo, hi) = self.region_range(scene, r.region, axis);
            if hi - lo > self.snap_on(axis) && near(lo, hi) {
                limit = limit.min(match r.limit {
                    Limit::MaxStep(s) => s,
                    Limit::MinCells(n) => (hi - lo) / n as f64,
                });
            }
        }
        limit.max(self.min_cell)
    }
}

/// Shrinks every straddling cell that grading split across more than one cell of `lines` by a
/// fifth, or to a plain line below its floor or when `give_up`. Returns `true` if any edge
/// changed, so the axis must be graded again.
pub(super) fn refit(edges: &mut [ThirdsEdge], lines: &[f64], tol: f64, give_up: bool) -> bool {
    let index = |x: f64| {
        let i = lines.partition_point(|&l| l < x - tol);
        (i < lines.len() && (lines[i] - x).abs() <= tol).then_some(i)
    };
    let mut changed = false;
    for edge in edges.iter_mut() {
        let Some(delta) = edge.delta else {
            continue;
        };
        let l = edge.lines();
        let (Some(a), Some(b)) = (index(l[0]), index(l[1])) else {
            edge.delta = None;
            changed = true;
            continue;
        };
        if b - a <= 1 {
            continue;
        }
        changed = true;
        let next = 0.8 * delta;
        edge.delta = (!give_up && next >= edge.floor).then_some(next);
    }
    changed
}
