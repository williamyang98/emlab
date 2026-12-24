//! Pure-Rust ear-clipping triangulator for concave 2D copper pour polygons (including KiCad's
//! keyhole-cut `G36`/`G37` region polygons).

/// Triangulates a polygon ring that may have notches, into its vertices and three indices for each triangle.
///
/// The ring may touch itself, as KiCad's pours do where a cut of no width links a hole to the edge. Repeated
/// vertices are left out, and either winding gives counter-clockwise triangles.
pub fn triangulate_ring(raw: &[[f64; 2]]) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(raw.len());
    for &p in raw {
        if pts.last().is_none_or(|&q| dist_sq(p, q) > 1e-18) {
            pts.push(p);
        }
    }
    while pts.len() > 1 && dist_sq(pts[0], pts[pts.len() - 1]) <= 1e-18 {
        pts.pop();
    }
    if pts.len() < 3 || !pts.iter().flatten().all(|v| v.is_finite()) {
        return (pts, Vec::new());
    }
    if signed_area2(&pts) < 0.0 {
        pts.reverse();
    }
    let tris = Ears::new(&pts).clip();
    (pts, tris)
}

/// A place in whole units of [`UNITS_PER_M`], so that no test is off by rounding.
type Place = [i64; 2];

/// KiCad's and most Gerber files' nanometres are whole numbers of units too.
const UNITS_PER_M: f64 = 1e9 * 64.0;

/// Far beyond any board. Products of two distances still fit.
const MAX_PLACE: f64 = (1_u64 << 60) as f64;

/// Twice the area of a triangle, positive if it is counter-clockwise.
fn turn(a: Place, b: Place, c: Place) -> i128 {
    let d = |p: Place, k: usize| i128::from(p[k]) - i128::from(a[k]);
    d(b, 0) * d(c, 1) - d(b, 1) * d(c, 0)
}

/// Whether part of the line from `p` to `q` is inside a counter-clockwise triangle. Touching its sides isn't.
fn line_enters([p, q]: [Place; 2], [a, b, c]: [Place; 3]) -> bool {
    let is_beyond = |from: Place, to: Place| turn(from, to, p) <= 0 && turn(from, to, q) <= 0;
    if is_beyond(a, b) || is_beyond(b, c) || is_beyond(c, a) {
        return false;
    }
    let sides = [a, b, c].map(|corner| turn(p, q, corner));
    sides.iter().any(|s| *s > 0) && sides.iter().any(|s| *s < 0)
}

/// Whether `p` is on the line from `a` to `b`, but not at its ends.
fn is_between(p: Place, a: Place, b: Place) -> bool {
    let is_in_bounds = (0..2).all(|k| p[k] >= a[k].min(b[k]) && p[k] <= a[k].max(b[k]));
    is_in_bounds && p != a && p != b && turn(a, b, p) == 0
}

/// Clips ears off a ring until nothing is left. An ear is a corner whose triangle no line of the ring enters.
struct Ears {
    places: Vec<Place>,
    /// The vertices before and after each one that is left.
    prev: Vec<usize>,
    next: Vec<usize>,
    grid: LineGrid,
}

impl Ears {
    fn new(pts: &[[f64; 2]]) -> Self {
        let n = pts.len();
        let places: Vec<Place> = pts.iter().map(|p| p.map(|v| (v * UNITS_PER_M).round().clamp(-MAX_PLACE, MAX_PLACE) as i64)).collect();
        let mut grid = LineGrid::new(&places);
        for i in 0..n {
            grid.add(i, (i + 1) % n, &places);
        }
        Self {
            prev: (0..n).map(|i| (i + n - 1) % n).collect(),
            next: (0..n).map(|i| (i + 1) % n).collect(),
            places,
            grid,
        }
    }

    fn turn_at(&self, i: usize) -> i128 {
        turn(self.places[self.prev[i]], self.places[i], self.places[self.next[i]])
    }

    /// Whether a corner without an area is the tip of a line that goes back over itself.
    fn turns_back(&self, i: usize) -> bool {
        let [a, b, c] = [self.prev[i], i, self.next[i]].map(|k| self.places[k]);
        let along = |k: usize| i128::from(b[k] - a[k]) * i128::from(c[k] - b[k]);
        along(0) + along(1) <= 0
    }

    /// With `is_picky`, the new side that the ear leaves mustn't go through another corner either.
    fn is_ear(&self, i: usize, is_picky: bool) -> bool {
        let corners = [self.prev[i], i, self.next[i]];
        let triangle = corners.map(|k| self.places[k]);
        let (low, high) = bounds(&triangle);
        !self.grid.lines_near(low, high).any(|(from, to)| {
            // Lines that are gone stay in the grid
            let is_side = from == corners[0] || from == i;
            !is_side
                && self.next[from] == to
                && (line_enters([self.places[from], self.places[to]], triangle)
                    || is_picky && is_between(self.places[from], triangle[2], triangle[0]))
        })
    }

    fn remove(&mut self, i: usize) {
        let (before, after) = (self.prev[i], self.next[i]);
        self.next[before] = after;
        self.prev[after] = before;
        self.next[i] = usize::MAX;
        self.grid.add(before, after, &self.places);
    }

    fn clip(mut self) -> Vec<[usize; 3]> {
        let mut tris = Vec::with_capacity(self.places.len().saturating_sub(2));
        let (mut left, mut at, mut misses) = (self.places.len(), 0, 0);
        while left > 2 {
            let mut area = self.turn_at(at);
            // Corners in the middle of a longer side can leave hairline gaps, so only if there is no other way
            let is_picky = misses < left;
            let mut is_clipped = match area.signum() {
                0 => !is_picky || self.turns_back(at),
                1 => self.is_ear(at, is_picky),
                _ => false,
            };
            if !is_clipped && misses >= 2 * left {
                // The ring crosses itself, so the smallest corner goes, whatever it covers
                let ring = std::iter::successors(Some(at), |&i| Some(self.next[i])).take(left);
                at = ring.min_by_key(|&i| self.turn_at(i).unsigned_abs()).unwrap_or(at);
                area = self.turn_at(at);
                is_clipped = true;
            }
            if !is_clipped {
                at = self.next[at];
                misses += 1;
                continue;
            }
            let (before, after) = (self.prev[at], self.next[at]);
            if area > 0 {
                tris.push([before, at, after]);
            }
            self.remove(at);
            left -= 1;
            misses = 0;
            // On the other side of the new line, so that triangles don't all fan out from one corner
            at = self.next[after];
        }
        tris
    }
}

fn bounds(places: &[Place]) -> (Place, Place) {
    places.iter().fold(([i64::MAX; 2], [i64::MIN; 2]), |(low, high), p| {
        ([0, 1].map(|k| low[k].min(p[k])), [0, 1].map(|k| high[k].max(p[k])))
    })
}

/// The lines of a ring by where they are, to find those near a triangle.
struct LineGrid {
    low: Place,
    cell: [i64; 2],
    size: usize,
    cells: Vec<Vec<(usize, usize)>>,
}

impl LineGrid {
    fn new(places: &[Place]) -> Self {
        let (low, high) = bounds(places);
        let size = ((places.len() as f64 / 4.0).sqrt() as usize).clamp(1, 256);
        let cell = [0, 1].map(|k| high[k].saturating_sub(low[k]) / size as i64 + 1);
        Self { low, cell, size, cells: vec![Vec::new(); size * size] }
    }

    fn cell_of(&self, value: i64, axis: usize) -> usize {
        (((value.saturating_sub(self.low[axis])) / self.cell[axis]) as usize).min(self.size - 1)
    }

    /// Adds the line to all cells that it goes through.
    fn add(&mut self, from: usize, to: usize, places: &[Place]) {
        let (mut a, mut b) = (places[from], places[to]);
        if a[1] > b[1] {
            (a, b) = (b, a);
        }
        let x_at = |y: i64| {
            let part = (y - a[1]) as f64 / (b[1] - a[1]) as f64;
            a[0].saturating_add(((b[0] - a[0]) as f64 * part) as i64)
        };
        for row in self.cell_of(a[1], 1)..=self.cell_of(b[1], 1) {
            let bottom = self.low[1] + row as i64 * self.cell[1];
            let (y0, y1) = (bottom.max(a[1]), (bottom + self.cell[1]).min(b[1]));
            let ends = if a[1] == b[1] { [a[0], b[0]] } else { [x_at(y0), x_at(y1)] };
            // One more for the rounding
            let first = self.cell_of((ends[0].min(ends[1]) - 1).max(self.low[0]), 0);
            for column in first..=self.cell_of(ends[0].max(ends[1]) + 1, 0) {
                self.cells[row * self.size + column].push((from, to));
            }
        }
    }

    fn lines_near(&self, low: Place, high: Place) -> impl Iterator<Item = (usize, usize)> + '_ {
        let [columns, rows] = [0, 1].map(|k| self.cell_of(low[k], k)..=self.cell_of(high[k], k));
        rows.flat_map(move |row| columns.clone().flat_map(move |column| &self.cells[row * self.size + column])).copied()
    }
}

/// Triangulates a polygon with holes inside it, like [`triangulate_ring`].
///
/// A cut along a bridge joins each hole to the outline. A hole that has no way to the outline, as it isn't
/// inside, is left out.
pub fn triangulate_polygon(outer: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
    let mut ring = outer.to_vec();
    if signed_area2(&ring) < 0.0 {
        ring.reverse();
    }
    let mut holes: Vec<Vec<[f64; 2]>> = holes.iter().filter(|hole| hole.len() >= 3).cloned().collect();
    for hole in &mut holes {
        if signed_area2(hole) > 0.0 {
            hole.reverse();
        }
        // Each hole starts at its rightmost corner
        let right = (0..hole.len()).max_by(|&a, &b| hole[a][0].total_cmp(&hole[b][0])).unwrap_or(0);
        hole.rotate_left(right);
    }
    // From the right, so that no other hole is in the way of a bridge that goes right
    holes.sort_by(|a, b| b[0][0].total_cmp(&a[0][0]));
    for hole in holes {
        if let Some(at) = bridge_to_ring(&ring, hole[0]) {
            let back = [hole[0], ring[at]];
            ring.splice(at + 1..at + 1, hole.into_iter().chain(back));
        }
    }
    triangulate_ring(&ring)
}

/// The nearest corner of a counter-clockwise ring that is right of `from`, a point inside, and that a straight
/// line gets to without crossing the ring.
fn bridge_to_ring(ring: &[[f64; 2]], from: [f64; 2]) -> Option<usize> {
    let n = ring.len();
    let mut corners: Vec<usize> = (0..n).filter(|&i| ring[i][0] > from[0]).collect();
    corners.sort_by(|&a, &b| dist_sq(ring[a], from).total_cmp(&dist_sq(ring[b], from)));
    corners.into_iter().find(|&i| {
        let (before, corner, after) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        // Earlier bridges have the same corner twice, with the inside on another side
        let (is_left_of_before, is_left_of_after) =
            (cross(before, corner, from) > 0.0, cross(corner, after, from) > 0.0);
        let faces_inside = if cross(before, corner, after) > 0.0 {
            is_left_of_before && is_left_of_after
        } else {
            is_left_of_before || is_left_of_after
        };
        let crosses = |a: [f64; 2], b: [f64; 2]| {
            cross(from, corner, a) * cross(from, corner, b) < 0.0 && cross(a, b, from) * cross(a, b, corner) < 0.0
        };
        faces_inside && !(0..n).any(|k| crosses(ring[k], ring[(k + 1) % n]))
    })
}

/// Signed area of a 2D polygon ring (positive for CCW, negative for CW).
pub fn polygon_signed_area(pts: &[[f64; 2]]) -> f64 {
    0.5 * signed_area2(pts)
}

fn signed_area2(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum
}

#[inline]
fn dist_sq(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

#[inline]
fn cross(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point_strictly_in_triangle(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
        cross(a, b, p) > 1e-14 && cross(b, c, p) > 1e-14 && cross(c, a, p) > 1e-14
    }

    fn area(pts: &[[f64; 2]], tris: &[[usize; 3]]) -> f64 {
        tris.iter().map(|&[i, j, k]| 0.5 * cross(pts[i], pts[j], pts[k]).abs()).sum()
    }

    #[test]
    fn rings_that_no_board_has_dont_hang_or_overflow() {
        let mut state = 1_u64;
        let mut random = |size: f64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f64 / f64::from(1_u32 << 31) - 0.5) * size
        };
        for size in [1e-9, 0.1, 1e300] {
            let ring: Vec<[f64; 2]> = (0..300).map(|_| [random(size), random(size)]).collect();
            let (pts, tris) = triangulate_ring(&ring);
            assert!(tris.iter().flatten().all(|&i| i < pts.len()));
        }
        assert!(triangulate_ring(&[[0.0, 0.0], [f64::NAN, 1.0], [1.0, f64::INFINITY]]).1.is_empty());
    }

    #[test]
    fn holes_are_left_open() {
        let circle = |x: f64, y: f64, n: usize| -> Vec<[f64; 2]> {
            let at = |i: usize| (std::f64::consts::TAU * i as f64 / n as f64).sin_cos();
            (0..n).map(|i| [(x + 0.4 * at(i).1) * 1e-3, (y + 0.4 * at(i).0) * 1e-3]).collect()
        };
        // With a notch between the holes, whose corners are in line with them
        let mut outer = [[0.0, 0.0], [6.0, 0.0], [6.0, 5.0], [3.5, 5.0], [3.5, 2.0], [2.5, 2.0], [2.5, 5.0], [0.0, 5.0]]
            .map(|p| p.map(|v| v * 1e-3))
            .to_vec();
        let mut holes: Vec<Vec<[f64; 2]>> = [0.5, 1.5, 4.0, 5.0]
            .iter()
            .flat_map(|&x| [0.5, 1.5, 3.0, 4.0].map(|y| circle(x, y, if y > 2.0 { 4 } else { 24 })))
            .collect();
        for _ in 0..2 {
            let (pts, tris) = triangulate_polygon(&outer, &holes);
            let expected = polygon_signed_area(&outer).abs() - holes.iter().map(|h| polygon_signed_area(h).abs()).sum::<f64>();
            assert!((area(&pts, &tris) / expected - 1.0).abs() < 1e-9, "{} {expected}", area(&pts, &tris));
            for hole in &holes {
                let n = hole.len() as f64;
                let center = [0, 1].map(|k| hole.iter().map(|p| p[k]).sum::<f64>() / n);
                let covers = |t: &[usize; 3]| point_strictly_in_triangle(center, pts[t[0]], pts[t[1]], pts[t[2]]);
                assert!(!tris.iter().any(covers), "{center:?}");
            }
            // Either winding
            outer.reverse();
            holes.iter_mut().step_by(2).for_each(|hole| hole.reverse());
        }
        let outside = vec![circle(9.0, 9.0, 8)];
        let (pts, tris) = triangulate_polygon(&outer, &outside);
        assert!((area(&pts, &tris) - polygon_signed_area(&outer).abs()).abs() < 1e-15);
    }

    #[test]
    fn triangulates_concave_l_polygon_preserving_exact_area() {
        let l_shape = vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        let (pts, tris) = triangulate_ring(&l_shape);
        assert_eq!(tris.len(), 4);
        let tri_area: f64 = tris
            .iter()
            .map(|&[i, j, k]| 0.5 * cross(pts[i], pts[j], pts[k]).abs())
            .sum();
        assert!((tri_area - 3.0).abs() < 1e-9, "got area {tri_area}");
    }
}
