//! Aperture macros (`%AM...*%`): the pads of a Gerber file that aren't a plain circle, rectangle or obround.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::geometry::{CopperShape, hypot2, sample_arc_points};

/// Rounding of the positions in a file (metres).
const ROUNDING_M: f64 = 1e-8;
/// Brackets inside each other in one expression.
const MAX_DEPTH: usize = 32;

/// The shapes that the macro with this `body` makes around the origin, or why it can't be read.
///
/// KiCad's rounded and rotated pads become a single [`CopperShape::RoundedRect`] again.
pub(crate) fn evaluate(body: &str, params: &[f64], unit_scale_m: f64) -> Result<Vec<CopperShape>, String> {
    let mut variables = params.to_vec();
    let mut shapes: Vec<CopperShape> = Vec::new();
    for statement in body.split('*') {
        let statement: String = statement.chars().filter(|c| !c.is_whitespace()).collect();
        // A `0` starts a comment
        if statement.is_empty() || statement.starts_with('0') {
            continue;
        }
        if let Some((name, value)) = statement.strip_prefix('$').and_then(|s| s.split_once('=')) {
            let index = name.parse::<usize>().ok().filter(|n| (1..=1000).contains(n));
            let index = index.ok_or_else(|| format!("unreadable variable '${name}'"))?;
            let value = expression(value, &variables)?;
            if variables.len() < index {
                variables.resize(index, 0.0);
            }
            variables[index - 1] = value;
            continue;
        }
        let mut values = statement.split(',').map(|text| expression(text, &variables));
        let code = values.next().unwrap_or(Ok(0.0))?;
        let values = Values { values: values.collect::<Result<_, _>>()?, unit_scale_m };
        // Thermals are the only ones without an exposure
        let is_dark = code == 7.0 || values.number(0)? != 0.0;
        let made = primitive(code, &values)?;
        if is_dark {
            shapes.extend(made);
        } else {
            for hole in &made {
                cut(&mut shapes, hole)?;
            }
        }
    }
    let mut shapes = merge_rounded(&shapes).map_or(shapes, |merged| vec![merged]);
    shapes.retain(has_area);
    Ok(shapes)
}

/// The numbers of one primitive, after its code.
struct Values {
    values: Vec<f64>,
    unit_scale_m: f64,
}

impl Values {
    fn number(&self, i: usize) -> Result<f64, String> {
        self.values.get(i).copied().ok_or_else(|| "a shape in the macro lacks a number".into())
    }

    fn length(&self, i: usize) -> Result<f64, String> {
        Ok(self.number(i)? * self.unit_scale_m)
    }

    fn point(&self, i: usize) -> Result<[f64; 2], String> {
        Ok([self.length(i)?, self.length(i + 1)?])
    }

    /// The rotation at the end, which some files leave out.
    fn rotation_rad(&self, i: usize) -> f64 {
        self.values.get(i).map_or(0.0, |degrees| degrees.to_radians())
    }

    fn corners(&self, i: usize) -> Result<usize, String> {
        let n = self.number(i)?.round();
        // Each has two coordinates, except in a regular polygon, which has 12 at most
        let most = (self.values.len() / 2).max(12) as f64;
        if (3.0..=most).contains(&n) { Ok(n as usize) } else { Err("unsupported number of corners".into()) }
    }
}

fn primitive(code: f64, v: &Values) -> Result<Vec<CopperShape>, String> {
    let shape = match code as i64 {
        1 => CopperShape::Circle {
            center: rotated(v.point(2)?, v.rotation_rad(4)),
            radius_m: 0.5 * v.length(1)?,
        },
        2 | 20 => {
            let rotation = v.rotation_rad(6);
            let (a, b) = (rotated(v.point(2)?, rotation), rotated(v.point(4)?, rotation));
            let along = [b[0] - a[0], b[1] - a[1]];
            let length_m = hypot2(along[0], along[1]);
            rounded_rect(middle(a, b), [length_m, v.length(1)?], 0.0, along[1].atan2(along[0]))
        }
        21 => {
            let rotation = v.rotation_rad(5);
            rounded_rect(rotated(v.point(3)?, rotation), v.point(1)?, 0.0, rotation)
        }
        22 => {
            let (size, corner, rotation) = (v.point(1)?, v.point(3)?, v.rotation_rad(5));
            let center = [corner[0] + 0.5 * size[0], corner[1] + 0.5 * size[1]];
            rounded_rect(rotated(center, rotation), size, 0.0, rotation)
        }
        4 => {
            // The first corner is given again at the end
            let n = v.corners(1)?;
            let rotation = v.rotation_rad(2 + 2 * (n + 1));
            let corner = |k: usize| Ok(rotated(v.point(2 + 2 * k)?, rotation));
            CopperShape::Polygon { outer: (0..n).map(corner).collect::<Result<_, String>>()?, holes: Vec::new() }
        }
        5 => {
            let (n, center, rotation) = (v.corners(1)?, v.point(2)?, v.rotation_rad(5));
            let radius_m = 0.5 * v.length(4)?;
            let corner = |k: usize| {
                let (sin, cos) = (TAU * k as f64 / n as f64).sin_cos();
                rotated([center[0] + radius_m * cos, center[1] + radius_m * sin], rotation)
            };
            CopperShape::Polygon { outer: (0..n).map(corner).collect(), holes: Vec::new() }
        }
        7 => return thermal(v),
        _ => return Err(format!("the macro has a shape of type {code}")),
    };
    Ok(vec![shape])
}

/// A ring with four gaps, as the four parts that are left.
fn thermal(v: &Values) -> Result<Vec<CopperShape>, String> {
    let (center, rotation) = (v.point(0)?, v.rotation_rad(5));
    let (outer_m, inner_m, half_gap_m) = (0.5 * v.length(2)?, 0.5 * v.length(3)?, 0.5 * v.length(4)?);
    if !(outer_m > inner_m && inner_m >= 0.0 && half_gap_m >= 0.0) {
        return Err("the macro has a thermal with unreadable sizes".into());
    }
    // From where a circle leaves the gap on one side, to where it enters the next. The gaps may meet
    // outside of the inner circle
    let arc = |radius_m: f64| {
        let start = (half_gap_m / radius_m).asin();
        if start < 0.25 * PI {
            sample_arc_points([0.0; 2], radius_m, start, FRAC_PI_2 - 2.0 * start)
        } else {
            vec![[half_gap_m; 2]]
        }
    };
    if half_gap_m * 2.0_f64.sqrt() >= outer_m {
        return Ok(Vec::new());
    }
    let mut quarter = arc(outer_m);
    if inner_m > half_gap_m {
        quarter.extend(arc(inner_m).into_iter().rev());
    } else {
        quarter.push([half_gap_m; 2]);
    }
    let part = |k: usize| CopperShape::Polygon {
        outer: quarter
            .iter()
            .map(|&p| rotated(p, k as f64 * FRAC_PI_2))
            .map(|p| rotated([p[0] + center[0], p[1] + center[1]], rotation))
            .collect(),
        holes: Vec::new(),
    };
    Ok((0..4).map(part).collect())
}

/// Cuts `hole` out of the shapes so far.
fn cut(shapes: &mut [CopperShape], hole: &CopperShape) -> Result<(), String> {
    if !has_area(hole) {
        return Ok(());
    }
    let ring = ring_of(hole);
    let (low, high) = hole.aabb();
    for shape in shapes.iter_mut().filter(|shape| has_area(shape)) {
        let (min, max) = shape.aabb();
        if (0..2).any(|k| low[k] >= max[k] || high[k] <= min[k]) {
            continue;
        }
        if !ring.iter().all(|&p| shape.contains_point(p)) {
            return Err("the macro has a cut-out that isn't inside one shape".into());
        }
        let outer = ring_of(shape);
        let mut holes = match shape {
            CopperShape::Polygon { holes, .. } => std::mem::take(holes),
            _ => Vec::new(),
        };
        holes.push(ring.clone());
        *shape = CopperShape::Polygon { outer, holes };
    }
    Ok(())
}

/// The outer edge of a shape that a primitive makes.
fn ring_of(shape: &CopperShape) -> Vec<[f64; 2]> {
    match shape {
        CopperShape::Circle { center, radius_m } => {
            let mut points = sample_arc_points(*center, *radius_m, 0.0, TAU);
            points.pop();
            points
        }
        CopperShape::RoundedRect { center, width_m, height_m, rotation_rad, .. } => {
            let (x, y) = (0.5 * width_m, 0.5 * height_m);
            [[-x, -y], [x, -y], [x, y], [-x, y]]
                .map(|p| rotated(p, *rotation_rad))
                .map(|p| [center[0] + p[0], center[1] + p[1]])
                .to_vec()
        }
        CopperShape::Polygon { outer, .. } => outer.clone(),
        CopperShape::Segment { .. } | CopperShape::Arc { .. } => Vec::new(),
    }
}

/// False only for a shape without any width. One with a negative size is an error in the file.
fn has_area(shape: &CopperShape) -> bool {
    match shape {
        CopperShape::Circle { radius_m, .. } => *radius_m != 0.0,
        CopperShape::RoundedRect { width_m, height_m, .. } => *width_m != 0.0 && *height_m != 0.0,
        CopperShape::Polygon { outer, .. } => {
            let (min, max) = shape.aabb();
            outer.len() >= 3 && max[0] - min[0] > ROUNDING_M && max[1] - min[1] > ROUNDING_M
        }
        CopperShape::Segment { .. } | CopperShape::Arc { .. } => true,
    }
}

/// The rounded rectangle that these shapes make together: a rectangle with a circle on each corner and a
/// line along each edge (KiCad's `RoundRect`), or a line with a circle on each end (its `HorizOval`).
fn merge_rounded(shapes: &[CopperShape]) -> Option<CopperShape> {
    let mut circles: Vec<([f64; 2], f64)> = Vec::new();
    let mut lines: Vec<&CopperShape> = Vec::new();
    let mut body = None;
    for shape in shapes {
        match shape {
            CopperShape::Circle { center, radius_m } => circles.push((*center, *radius_m)),
            CopperShape::RoundedRect { .. } => lines.push(shape),
            CopperShape::Polygon { outer, holes } if body.is_none() && holes.is_empty() => body = Some(outer),
            _ => return None,
        }
    }
    let radius_m = circles.first()?.1;
    if radius_m < 0.0 {
        return None;
    }
    let is_near = |p: [f64; 2], q: [f64; 2]| hypot2(p[0] - q[0], p[1] - q[1]) <= ROUNDING_M;
    let has_circle =
        |p: [f64; 2]| circles.iter().any(|&(c, r)| is_near(c, p) && (r - radius_m).abs() <= ROUNDING_M);

    let merged = match body {
        Some(outer) => {
            let &[a, b, c, d] = outer.as_slice() else { return None };
            let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
            let (width_m, height_m) = (hypot2(u[0], u[1]), hypot2(v[0], v[1]));
            let is_square = (u[0] * v[0] + u[1] * v[1]).abs() <= ROUNDING_M * width_m.max(height_m);
            let is_rect = is_square && is_near(d, [a[0] + v[0], a[1] + v[1]]);
            if !is_rect || lines.len() != 4 || circles.len() != 4 || ![a, b, c, d].into_iter().all(has_circle) {
                return None;
            }
            // Of a pad that is as round as it is wide, one edge has no length
            let angle = if width_m > ROUNDING_M { u[1].atan2(u[0]) } else { v[1].atan2(v[0]) - FRAC_PI_2 };
            let size = [width_m + 2.0 * radius_m, height_m + 2.0 * radius_m];
            rounded_rect(middle(a, c), size, radius_m, angle)
        }
        None => {
            let (&[line], &[(a, _), (b, _)]) = (lines.as_slice(), circles.as_slice()) else { return None };
            if !has_circle(a) || !has_circle(b) {
                return None;
            }
            let along = [b[0] - a[0], b[1] - a[1]];
            let size = [hypot2(along[0], along[1]) + 2.0 * radius_m, 2.0 * radius_m];
            let merged = rounded_rect(middle(a, b), size, radius_m, along[1].atan2(along[0]));
            // The line has to be as wide as the circles, and go from one to the other
            let area = |shape: &CopperShape| match shape {
                CopperShape::RoundedRect { width_m, height_m, .. } => width_m * height_m,
                _ => 0.0,
            };
            let expected = hypot2(along[0], along[1]) * 2.0 * radius_m;
            if (area(line) - expected).abs() > ROUNDING_M * size[0] {
                return None;
            }
            merged
        }
    };
    let is_inside = |p: [f64; 2]| merged.distance_to_point(p) <= 2.0 * ROUNDING_M;
    lines.iter().all(|line| ring_of(line).into_iter().all(is_inside)).then_some(merged)
}

/// A rectangle turned by `rotation_rad`, which is 0 if its edges end up along the axes.
fn rounded_rect(center: [f64; 2], size: [f64; 2], corner_radius_m: f64, rotation_rad: f64) -> CopperShape {
    let quarters = (rotation_rad / FRAC_PI_2).round();
    let rest = rotation_rad - quarters * FRAC_PI_2;
    let [width_m, height_m] = if quarters.rem_euclid(2.0) == 1.0 { [size[1], size[0]] } else { size };
    let rotation_rad = if rest.abs() < 1e-6 { 0.0 } else { rest };
    CopperShape::RoundedRect { center, width_m, height_m, corner_radius_m, rotation_rad }
}

fn rotated(p: [f64; 2], angle_rad: f64) -> [f64; 2] {
    let (sin, cos) = angle_rad.sin_cos();
    [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos]
}

fn middle(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]
}

/// The value of an expression such as `$1+$1x0.5`.
fn expression(text: &str, variables: &[f64]) -> Result<f64, String> {
    let error = || format!("unreadable expression '{}' in the macro", text.chars().take(30).collect::<String>());
    let mut rest = text;
    let value = sum(&mut rest, variables, 0).filter(|v| v.is_finite()).ok_or_else(error)?;
    if rest.is_empty() { Ok(value) } else { Err(error()) }
}

fn take(rest: &mut &str, symbols: &[char]) -> Option<char> {
    let c = rest.chars().next().filter(|c| symbols.contains(c))?;
    *rest = &rest[c.len_utf8()..];
    Some(c)
}

fn sum(rest: &mut &str, variables: &[f64], depth: usize) -> Option<f64> {
    let mut value = product(rest, variables, depth)?;
    while let Some(sign) = take(rest, &['+', '-']) {
        let next = product(rest, variables, depth)?;
        value += if sign == '+' { next } else { -next };
    }
    Some(value)
}

fn product(rest: &mut &str, variables: &[f64], depth: usize) -> Option<f64> {
    let mut value = factor(rest, variables, depth)?;
    while let Some(sign) = take(rest, &['x', 'X', '/']) {
        let next = factor(rest, variables, depth)?;
        value = if sign == '/' { value / next } else { value * next };
    }
    Some(value)
}

fn factor(rest: &mut &str, variables: &[f64], depth: usize) -> Option<f64> {
    let mut sign = 1.0;
    while let Some(c) = take(rest, &['+', '-']) {
        if c == '-' {
            sign = -sign;
        }
    }
    if take(rest, &['(']).is_some() {
        let value = (depth < MAX_DEPTH).then(|| sum(rest, variables, depth + 1))??;
        return take(rest, &[')']).map(|_| sign * value);
    }
    let is_variable = take(rest, &['$']).is_some();
    let length = rest.bytes().take_while(|b| b.is_ascii_digit() || (*b == b'.' && !is_variable)).count();
    let (digits, after) = rest.split_at(length);
    *rest = after;
    if is_variable {
        // One that isn't given is 0
        let index = digits.parse::<usize>().ok()?.checked_sub(1)?;
        Some(sign * variables.get(index).copied().unwrap_or(0.0))
    } else {
        Some(sign * digits.parse::<f64>().ok()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MM: f64 = 1e-3;
    // As KiCad writes them
    const ROUND_RECT: &str = "0 Rectangle with rounded corners*0 $1 Rounding radius*\
        4,1,4,$2,$3,$4,$5,$6,$7,$8,$9,$2,$3,0*\
        1,1,$1+$1,$2,$3*1,1,$1+$1,$4,$5*1,1,$1+$1,$6,$7*1,1,$1+$1,$8,$9*\
        20,1,$1+$1,$2,$3,$4,$5,0*20,1,$1+$1,$4,$5,$6,$7,0*\
        20,1,$1+$1,$6,$7,$8,$9,0*20,1,$1+$1,$8,$9,$2,$3,0*";
    const HORIZ_OVAL: &str = "0 Thick line with rounded ends*\
        20,1,$1,$2,$3,$4,$5,0*1,1,$1,$2,$3*1,1,$1,$4,$5*";

    /// The one rounded rectangle that a macro makes: width, height, corner radius (mm) and rotation (degrees).
    fn rect(body: &str, params: &[f64]) -> [f64; 4] {
        let shapes = evaluate(body, params, MM).unwrap();
        let [CopperShape::RoundedRect { width_m, height_m, corner_radius_m, rotation_rad, center }] =
            shapes.as_slice()
        else {
            panic!("expected one rounded rectangle, got {shapes:?}");
        };
        assert!(hypot2(center[0], center[1]) < 1e-9);
        [width_m / MM, height_m / MM, corner_radius_m / MM, rotation_rad.to_degrees()]
    }

    fn assert_near(actual: [f64; 4], expected: [f64; 4]) {
        assert!(actual.iter().zip(expected).all(|(a, e)| (a - e).abs() < 1e-3), "{actual:?} != {expected:?}");
    }

    /// The parameters of a KiCad `RoundRect` of 1.0 × 0.4 mm with 0.1 mm corners.
    fn round_rect_at(degrees: f64) -> Vec<f64> {
        let corners = [[0.4, 0.1], [-0.4, 0.1], [-0.4, -0.1], [0.4, -0.1]];
        let turned = corners.into_iter().flat_map(|p| rotated(p, degrees.to_radians()));
        // Rounded as in a file
        std::iter::once(0.1).chain(turned.map(|v| (v * 1e6).round() / 1e6)).collect()
    }

    #[test]
    fn kicad_pads_become_one_shape_with_their_rotation() {
        assert_near(rect(ROUND_RECT, &round_rect_at(0.0)), [1.0, 0.4, 0.1, 0.0]);
        assert_near(rect(ROUND_RECT, &round_rect_at(90.0)), [0.4, 1.0, 0.1, 0.0]);
        assert_near(rect(ROUND_RECT, &round_rect_at(30.0)), [1.0, 0.4, 0.1, 30.0]);
        // As round as it is wide
        let oval = [0.2, 0.3, 0.0, -0.3, 0.0, -0.3, 0.0, 0.3, 0.0];
        assert_near(rect(ROUND_RECT, &oval), [1.0, 0.4, 0.2, 0.0]);

        assert_near(rect("21,1,$1,$2,0,0,$3*", &[1.0, 0.3, 30.0]), [1.0, 0.3, 0.0, 30.0]);
        assert_near(rect("21,1,$1,$2,0,0,$3*", &[1.0, 0.3, 270.0]), [0.3, 1.0, 0.0, 0.0]);
        let [x, y] = rotated([0.3, 0.0], 30.0_f64.to_radians());
        assert_near(rect(HORIZ_OVAL, &[0.4, -x, -y, x, y]), [1.0, 0.4, 0.2, 30.0]);
    }

    #[test]
    fn outlines_keep_their_corners_and_turn() {
        // The only parameter is the angle, not a size
        let corner = "4,1,3,0,0,2,0,0,1,0,0,$1*";
        let shapes = evaluate(corner, &[90.0], MM).unwrap();
        let [CopperShape::Polygon { outer, holes }] = shapes.as_slice() else { panic!("{shapes:?}") };
        assert!(holes.is_empty());
        for (p, expected) in outer.iter().zip([[0.0, 0.0], [0.0, 2.0], [-1.0, 0.0]]) {
            assert!(hypot2(p[0] / MM - expected[0], p[1] / MM - expected[1]) < 1e-9, "{outer:?}");
        }
    }

    #[test]
    fn cut_outs_are_holes() {
        let ring = evaluate("1,1,$1,0,0*1,0,$1x(1-0.5),0,0*", &[2.0], MM).unwrap();
        let [shape] = ring.as_slice() else { panic!("{ring:?}") };
        assert!(!shape.contains_point([0.0; 2]) && shape.contains_point([0.75 * MM, 0.0]));

        let thermal = evaluate("7,0,0,2,1,0.2,45*", &[], MM).unwrap();
        assert_eq!(thermal.len(), 4);
        let is_copper = |degrees: f64| {
            let p = rotated([0.75 * MM, 0.0], degrees.to_radians());
            thermal.iter().any(|shape| shape.contains_point(p))
        };
        assert!(is_copper(0.0) && is_copper(90.0) && !is_copper(45.0) && !is_copper(135.0));
    }

    #[test]
    fn what_cannot_be_read_is_an_error() {
        for (body, reason) in [
            ("6,0,0,5,0.5,0.5,2,0.1,6,0*", "type 6"),
            ("1,1*", "lacks a number"),
            ("1,1,1/0,0,0*", "unreadable expression '1/0'"),
            ("1,1,(2,0,0*", "unreadable expression '(2'"),
            ("4,1,900,0,0*", "number of corners"),
            ("1,1,1,0,0*1,0,1,0.5,0*", "cut-out"),
        ] {
            let error = evaluate(body, &[], MM).expect_err(body);
            assert!(error.contains(reason), "{body}: {error}");
        }
        assert!(evaluate(&format!("1,1,{}1", "(".repeat(100_000)), &[], MM).is_err());
    }
}
