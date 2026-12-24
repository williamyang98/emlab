//! Pure-Rust ear-clipping triangulator for concave 2D copper pour polygons (including KiCad's
//! keyhole-cut `G36`/`G37` region polygons).

/// Triangulates a simple (possibly concave or keyhole-bridged) 2D polygon ring into triangle
/// index triples referencing a cleaned vertex list `(vertices, triangles)`.
///
/// Handles duplicate consecutive vertices, collinear runs, reversed (CW) winding, and KiCad's
/// coincident-edge keyhole bridges without dropping triangles.
pub fn triangulate_ring(raw: &[[f64; 2]]) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
    // 1. Remove consecutive duplicate vertices.
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(raw.len());
    for &p in raw {
        if pts
            .last()
            .is_none_or(|&q| (p[0] - q[0]).hypot(p[1] - q[1]) > 1e-9)
        {
            pts.push(p);
        }
    }
    if pts.len() >= 2
        && (pts[0][0] - pts[pts.len() - 1][0]).hypot(pts[0][1] - pts[pts.len() - 1][1]) <= 1e-9
    {
        pts.pop();
    }
    if pts.len() < 3 {
        return (pts, Vec::new());
    }

    // 2. Ensure counter-clockwise winding.
    let area2 = signed_area2(&pts);
    if area2.abs() <= 1e-18 {
        return (pts, Vec::new());
    }
    if area2 < 0.0 {
        pts.reverse();
    }

    // 3. Ear-clipping loop with strict pass followed by collinear/sliver fallback.
    let mut indices: Vec<usize> = (0..pts.len()).collect();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(pts.len().saturating_sub(2));

    let mut i = 0usize;
    let mut no_progress = 0usize;
    while indices.len() > 3 {
        let n = indices.len();
        let pos = i % n;
        let prev = indices[(pos + n - 1) % n];
        let curr = indices[pos];
        let next = indices[(pos + 1) % n];

        // Collapse zero-area backtracks (e.g. keyhole bridge tips where prev == next).
        if dist_sq(pts[prev], pts[next]) <= 1e-18 {
            indices.remove(pos);
            no_progress = 0;
            i = pos.saturating_sub(1);
            continue;
        }

        if is_ear(prev, curr, next, &indices, &pts, false) {
            tris.push([prev, curr, next]);
            indices.remove(pos);
            no_progress = 0;
            i = pos.saturating_sub(1);
            continue;
        }

        i = (pos + 1) % n;
        no_progress += 1;

        if no_progress >= n {
            // Relaxed pass: clip any collinear/sliver or bridge-touching ear so we never stall.
            let mut clipped = false;
            for k in 0..n {
                let p = indices[(k + n - 1) % n];
                let c = indices[k];
                let nx = indices[(k + 1) % n];
                if is_ear(p, c, nx, &indices, &pts, true) {
                    if cross(pts[p], pts[c], pts[nx]) > 1e-18 {
                        tris.push([p, c, nx]);
                    }
                    indices.remove(k);
                    i = k.saturating_sub(1);
                    no_progress = 0;
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                // Final fallback: remove the smallest-area non-reflex vertex to break deadlock.
                if let Some((k, p, c, nx)) = (0..n)
                    .map(|k| {
                        let p = indices[(k + n - 1) % n];
                        let c = indices[k];
                        let nx = indices[(k + 1) % n];
                        (k, p, c, nx, cross(pts[p], pts[c], pts[nx]))
                    })
                    .filter(|t| t.4 >= -1e-14)
                    .min_by(|a, b| a.4.total_cmp(&b.4))
                    .map(|(k, p, c, nx, _)| (k, p, c, nx))
                {
                    if cross(pts[p], pts[c], pts[nx]) > 1e-18 {
                        tris.push([p, c, nx]);
                    }
                    indices.remove(k);
                    i = k.saturating_sub(1);
                    no_progress = 0;
                } else {
                    break;
                }
            }
        }
    }
    if indices.len() == 3 && cross(pts[indices[0]], pts[indices[1]], pts[indices[2]]) > 1e-18 {
        tris.push([indices[0], indices[1], indices[2]]);
    }

    (pts, tris)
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

fn is_ear(
    prev: usize,
    curr: usize,
    next: usize,
    ring: &[usize],
    pts: &[[f64; 2]],
    relaxed: bool,
) -> bool {
    let a = pts[prev];
    let b = pts[curr];
    let c = pts[next];
    let area = cross(a, b, c);
    if relaxed {
        if area < -1e-15 {
            return false;
        }
    } else if area <= 1e-16 {
        return false;
    }

    // Bounding box of triangle (a, b, c) for fast rejection.
    let min_x = a[0].min(b[0]).min(c[0]) - 1e-12;
    let max_x = a[0].max(b[0]).max(c[0]) + 1e-12;
    let min_y = a[1].min(b[1]).min(c[1]) - 1e-12;
    let max_y = a[1].max(b[1]).max(c[1]) + 1e-12;

    for &idx in ring {
        if idx == prev || idx == curr || idx == next {
            continue;
        }
        let p = pts[idx];
        if p[0] < min_x || p[0] > max_x || p[1] < min_y || p[1] > max_y {
            continue;
        }
        // Coincident vertex (e.g. opposite side of a keyhole bridge) is not strictly inside.
        if dist_sq(p, a) <= 1e-18 || dist_sq(p, b) <= 1e-18 || dist_sq(p, c) <= 1e-18 {
            continue;
        }
        if relaxed {
            if point_strictly_in_triangle(p, a, b, c) {
                return false;
            }
        } else if point_in_triangle_or_diagonal(p, a, b, c) {
            return false;
        }
    }
    true
}

#[inline]
fn point_in_triangle_or_diagonal(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    c1 >= -1e-15 && c2 >= -1e-15 && c3 >= -1e-15
}

#[inline]
fn point_strictly_in_triangle(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    c1 > 1e-14 && c2 > 1e-14 && c3 > 1e-14
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(pts: &[[f64; 2]], tris: &[[usize; 3]]) -> f64 {
        tris.iter().map(|&[i, j, k]| 0.5 * cross(pts[i], pts[j], pts[k]).abs()).sum()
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
