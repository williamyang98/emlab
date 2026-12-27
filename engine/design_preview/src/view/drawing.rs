//! Dimensions drawn as an engineering drawing: when the camera looks (nearly) straight along an
//! axis of the board, extension lines carry each dimension out of the picture to its own row below
//! it or column beside it, with the stackup's heights chained up the left side.

use cgmath::{Matrix4, Vector3, Vector4};
use egui::{Align2, Color32, FontId, Galley, Painter, Pos2, Rect, Shape, Stroke, pos2, vec2};
use pcb_stackup::LengthUnit;
use std::sync::Arc;

use super::{OrbitCamera, mesh::CpuMesh, spotlight::Shown};
use crate::{Axis, Edited, Measure, Part, Preview, PreviewDimension, Size, StackRole};

/// The view counts as looking along an axis within this angle of it.
const SNAP_DEG: f32 = 15.0;
const ROW: f32 = 18.0;
const GAP: f32 = 10.0;
pub const TOP: f32 = 38.0;
const ARROW: f32 = 5.0;

fn font() -> FontId {
    FontId::proportional(11.0)
}

/// The axis the camera looks along, if it is within [`SNAP_DEG`] of one.
pub fn snapped_axis(camera: &OrbitCamera) -> Option<Axis> {
    let eye = camera.eye_direction();
    let cos = SNAP_DEG.to_radians().cos();
    [(Axis::X, eye.x), (Axis::Y, eye.y), (Axis::Z, eye.z)]
        .into_iter()
        .find(|(_, e)| e.abs() >= cos)
        .map(|(a, _)| a)
}

fn unit_vector(axis: Axis) -> Vector3<f64> {
    let mut v = Vector3::new(0.0, 0.0, 0.0);
    v[axis.index()] = 1.0;
    v
}

/// Where the dimensions go, and the room they need round the picture.
pub struct Plan {
    /// The board axis across the screen.
    across: Axis,
    /// Indices into the dimensions: rows below, nearest first.
    rows: Vec<usize>,
    /// Columns on the left, nearest first; or the stackup chain, as one column.
    left: Vec<usize>,
    chain: bool,
    /// Columns on the right, nearest first.
    right: Vec<usize>,
    margins: [f32; 3],
    texts: Vec<Arc<Galley>>,
}

impl Plan {
    /// The picture's rect inside `rect`.
    pub fn inner(&self, rect: Rect) -> Rect {
        let [left, right, bottom] = self.margins;
        let r = Rect::from_min_max(
            pos2(rect.left() + left, rect.top() + TOP),
            pos2(rect.right() - right, rect.bottom() - bottom),
        );
        if r.width() < 40.0 || r.height() < 40.0 { rect } else { r }
    }
}

fn text<S: Size>(dim: &PreviewDimension<S>, unit: LengthUnit, numeric: bool) -> String {
    if numeric { unit.format(dim.value_m) } else { dim.dimension.symbol() }
}

/// Plans the drawing of the dimensions `shown` for `camera`, or `None` when it doesn't look
/// along an axis.
pub fn plan<E: Edited>(
    camera: &OrbitCamera,
    dims: &[PreviewDimension<E::Size>],
    painter: &Painter,
    unit: LengthUnit,
    numeric: bool,
    color: Color32,
    shown: Shown<E>,
) -> Option<Plan> {
    let eye = snapped_axis(camera)?;
    // Of the other two axes, the one that runs more across the screen.
    let vp = camera.view_proj(1.0);
    let screen = |a: Axis| {
        let v = vp * unit_vector(a).cast::<f32>().unwrap().extend(0.0);
        (v.x.abs(), v.y.abs())
    };
    let others: Vec<Axis> = [Axis::X, Axis::Y, Axis::Z].into_iter().filter(|&a| a != eye).collect();
    let (across, up) = if screen(others[0]).0 >= screen(others[1]).0 {
        (others[0], others[1])
    } else {
        (others[1], others[0])
    };

    let texts: Vec<_> = dims
        .iter()
        .map(|d| painter.layout_no_wrap(text(d, unit, numeric), font(), color))
        .collect();
    let width = |ks: &[usize]| ks.iter().map(|&k| texts[k].size().x).fold(0.0, f32::max);
    let by_value = |mut ks: Vec<usize>| {
        ks.sort_by(|&a, &b| dims[a].value_m.total_cmp(&dims[b].value_m));
        ks
    };
    let (mut rows, mut left, mut right) = (Vec::new(), Vec::new(), Vec::new());
    for (k, d) in dims.iter().enumerate().filter(|(_, d)| shown.dimension(d)) {
        match d.measure {
            Measure::Diameter => rows.push(k),
            Measure::Along(a) if a == across => rows.push(k),
            Measure::Along(a) if a == up && d.dimension.stack_role().is_some() => left.push(k),
            Measure::Along(a) if a == up && up == Axis::Z => right.push(k),
            Measure::Along(a) if a == up => left.push(k),
            _ => {}
        }
    }
    let chain = up == Axis::Z;
    let rows = by_value(rows);
    let right = by_value(right);
    let left = if chain {
        // Top down.
        let mut l = left;
        l.sort_by(|&a, &b| dims[b].from.z.total_cmp(&dims[a].from.z).then(dims[b].to.z.total_cmp(&dims[a].to.z)));
        l
    } else {
        by_value(left)
    };
    let column = |ks: &[usize]| ks.iter().map(|&k| texts[k].size().x + 2.0 * GAP).sum::<f32>();
    let left_margin = if left.is_empty() {
        GAP
    } else if chain {
        width(&left) + 3.0 * GAP
    } else {
        column(&left) + GAP
    };
    let right_margin = if right.is_empty() { GAP } else { column(&right) + GAP };
    let bottom = if rows.is_empty() { GAP } else { rows.len() as f32 * ROW + GAP };
    Some(Plan {
        across,
        rows,
        left,
        chain,
        right,
        margins: [left_margin, right_margin, bottom],
        texts,
    })
}

/// Draws the planned dimensions round `inner`, the rect the picture was drawn in with
/// `view_proj`. Returns the rects the texts took, and the texts.
#[allow(clippy::too_many_arguments)]
pub fn draw<P: Part, S: Size, N>(
    plan: &Plan,
    painter: &Painter,
    preview: &Preview<P, S, N>,
    mesh: &CpuMesh,
    inner: Rect,
    view_proj: Matrix4<f32>,
    color: Color32,
    background: Color32,
) -> (Vec<Rect>, Vec<String>) {
    let screen = |p: Vector3<f64>| {
        let c: Vector4<f32> = view_proj * mesh.to_model(p).extend(1.0);
        pos2(inner.center().x + 0.5 * c.x / c.w * inner.width(), inner.center().y - 0.5 * c.y / c.w * inner.height())
    };
    let dims = &preview.dimensions;
    let line = Stroke::new(1.0, color);
    let witness = Stroke::new(1.0, color.gamma_multiply(0.55));
    let mut taken = Vec::new();
    let mut drawn = Vec::new();
    let mut put = |painter: &Painter, galley: &Arc<Galley>, at: Pos2, align: Align2, taken: &mut Vec<Rect>| {
        let r = align.anchor_size(at, galley.size()).expand(1.0);
        painter.rect_filled(r, 2.0, background);
        painter.galley(r.min + vec2(1.0, 1.0), galley.clone(), color);
        taken.push(r);
        drawn.push(galley.text().to_owned());
    };
    let dashed = |painter: &Painter, a: Pos2, b: Pos2| {
        if a.distance(b) > 1.0 {
            painter.extend(Shape::dashed_line(&[a, b], witness, 3.0, 2.5));
        }
    };
    let within = |v: f32, lo: f32, hi: f32| v >= lo - 1.0 && v <= hi + 1.0;

    // The board's outline on screen.
    let b = &preview.bounds;
    let corners: Vec<Pos2> = (0..8)
        .map(|i| {
            screen(Vector3::new(
                if i & 1 == 0 { b.min.x } else { b.max.x },
                if i & 2 == 0 { b.min.y } else { b.max.y },
                if i & 4 == 0 { b.min.z } else { b.max.z },
            ))
        })
        .collect();
    let board_left = corners.iter().map(|p| p.x).fold(f32::INFINITY, f32::min).max(inner.left());
    let board_right = corners.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max).min(inner.right());
    let board_bottom = corners.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max).min(inner.bottom());

    // Rows below: extension lines down from each end.
    for (row, &k) in plan.rows.iter().enumerate() {
        let d = &dims[k];
        let (a, b) = match d.measure {
            Measure::Diameter => {
                let c = 0.5 * (d.from + d.to);
                let r = 0.5 * d.value_m * unit_vector(plan.across);
                (c - r, c + r)
            }
            Measure::Along(_) | Measure::Straight => (d.from, d.to),
        };
        let (pa, pb) = (screen(a), screen(b));
        if !within(pa.x, inner.left(), inner.right()) || !within(pb.x, inner.left(), inner.right()) {
            continue;
        }
        let y = board_bottom + GAP + (row as f32 + 0.5) * ROW;
        for p in [pa, pb] {
            dashed(painter, pos2(p.x, p.y.min(board_bottom) + 2.0), pos2(p.x, y + 4.0));
        }
        let (x0, x1) = (pa.x.min(pb.x), pa.x.max(pb.x));
        let galley = &plan.texts[k];
        let fits = galley.size().x + 4.0 * ARROW < x1 - x0;
        arrows(painter, pos2(x0, y), pos2(x1, y), line, fits);
        if fits {
            put(painter, galley, pos2(0.5 * (x0 + x1), y), Align2::CENTER_CENTER, &mut taken);
        } else {
            put(painter, galley, pos2(x1 + 2.0 * ARROW + 4.0, y), Align2::LEFT_CENTER, &mut taken);
        }
    }

    // The stackup chained up the left, top down, texts pushed apart where layers are thin.
    if plan.chain && !plan.left.is_empty() {
        let x = board_left - GAP;
        let half_sheet = 0.5 * mesh.sheet_m;
        let mut spans: Vec<(usize, f64, f64)> = plan
            .left
            .iter()
            .map(|&k| {
                let d = &dims[k];
                let (lo, hi) = (d.from.z.min(d.to.z), d.from.z.max(d.to.z));
                if hi - lo < 1e-15 { (k, lo - half_sheet, hi + half_sheet) } else { (k, lo, hi) }
            })
            .collect();
        // A dielectric ends where the copper sheets beside it begin.
        let sheets: Vec<(f64, f64)> = spans
            .iter()
            .filter(|(k, ..)| dims[*k].dimension.stack_role() == Some(StackRole::Copper))
            .map(|&(_, lo, hi)| (lo, hi))
            .collect();
        for (k, lo, hi) in &mut spans {
            if dims[*k].dimension.stack_role() == Some(StackRole::Dielectric) {
                for &(s0, s1) in &sheets {
                    if *lo >= s0 - 1e-15 && *lo <= s1 {
                        *lo = s1;
                    }
                    if *hi >= s0 && *hi <= s1 + 1e-15 {
                        *hi = s0;
                    }
                }
            }
        }
        let at_z = |z: f64| screen(Vector3::new(b.min.x, b.min.y, z)).y;
        let top = spans.iter().map(|s| at_z(s.2)).fold(f32::INFINITY, f32::min);
        let bottom = spans.iter().map(|s| at_z(s.1)).fold(f32::NEG_INFINITY, f32::max);
        painter.line_segment([pos2(x, top), pos2(x, bottom)], line);
        let mut next_free = f32::NEG_INFINITY;
        for &(k, lo, hi) in &spans {
            let (ya, yb) = (at_z(hi), at_z(lo));
            for y in [ya, yb] {
                painter.line_segment([pos2(x - 3.0, y), pos2(x + 3.0, y)], line);
                dashed(painter, pos2(x + 4.0, y), pos2(board_left, y));
            }
            if yb - ya >= 3.0 * ARROW {
                arrows(painter, pos2(x, ya), pos2(x, yb), line, true);
            }
            let galley = &plan.texts[k];
            let h = galley.size().y + 2.0;
            let mid = 0.5 * (ya + yb);
            let y = mid.max(next_free + 0.5 * h);
            next_free = y + 0.5 * h;
            let tx = x - ARROW - 4.0;
            if (y - mid).abs() > 1.5 {
                painter.line_segment([pos2(tx, y), pos2(x, mid)], witness);
            }
            put(painter, galley, pos2(tx, y), Align2::RIGHT_CENTER, &mut taken);
        }
    }

    // Other columns: extension lines out sideways from each end.
    let mut columns = |ks: &[usize], to_left: bool, start: f32| {
        let mut x = start;
        for &k in ks {
            let d = &dims[k];
            let galley = &plan.texts[k];
            let w = galley.size().x + 2.0 * GAP;
            let col = if to_left { x - GAP } else { x + GAP };
            x += if to_left { -w } else { w };
            let (pa, pb) = (screen(d.from), screen(d.to));
            if !within(pa.y, inner.top(), inner.bottom()) || !within(pb.y, inner.top(), inner.bottom()) {
                continue;
            }
            for p in [pa, pb] {
                let edge = if to_left { p.x.max(inner.left()) - 2.0 } else { p.x.min(inner.right()) + 2.0 };
                dashed(painter, pos2(edge, p.y), pos2(if to_left { col - 4.0 } else { col + 4.0 }, p.y));
            }
            let (y0, y1) = (pa.y.min(pb.y), pa.y.max(pb.y));
            let fits = y1 - y0 >= 3.0 * ARROW;
            arrows(painter, pos2(col, y0), pos2(col, y1), line, fits);
            let (at, align) = if to_left {
                (pos2(col - 4.0, 0.5 * (y0 + y1)), Align2::RIGHT_CENTER)
            } else {
                (pos2(col + 4.0, 0.5 * (y0 + y1)), Align2::LEFT_CENTER)
            };
            put(painter, galley, at, align, &mut taken);
        }
    };
    if !plan.chain {
        columns(&plan.left, true, board_left);
    }
    columns(&plan.right, false, board_right);
    (taken, drawn)
}

/// A dimension line from `a` to `b` with filled arrowheads: inside, pointing out to the ends,
/// or outside pointing in when there's no room.
fn arrows(painter: &Painter, a: Pos2, b: Pos2, stroke: Stroke, inside: bool) {
    let d = (b - a).normalized();
    let n = vec2(-d.y, d.x);
    let head = |tip: Pos2, dir: egui::Vec2| {
        Shape::convex_polygon(
            vec![tip, tip - ARROW * dir + 0.45 * ARROW * n, tip - ARROW * dir - 0.45 * ARROW * n],
            stroke.color,
            Stroke::NONE,
        )
    };
    if inside {
        painter.line_segment([a, b], stroke);
        painter.add(head(a, -d));
        painter.add(head(b, d));
    } else {
        painter.line_segment([a - 2.0 * ARROW * d, b + 2.0 * ARROW * d], stroke);
        painter.add(head(a, d));
        painter.add(head(b, -d));
    }
}
