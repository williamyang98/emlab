// @design(pcb_visualisation)
//! Cropped 3D FDTD board-subsection builder: lowers a [`PcbBoard`] crop window into an
//! [`ec_fdtd_3d::ContinuousScene`] using [`Shape::Extruded2d`] / [`Shape::Sheet2d`] alongside
//! 3D [`Shape::Cylinder`] via barrels and dielectric [`Shape::Box`] slabs.

use ec_fdtd_3d::{Aabb, ContinuousScene, Material, PortId, Profile2d, Shape, ShapeMeta, ShapeRole};
use gpu_common::primitives::Axis3D;
use pcb_stackup::{DielectricKind, StackupLayerKind};

use crate::{
    FeatureRole, PcbBoard, PcbImportError,
    geometry::{CopperShape, Polarity},
    path::{TracePath, TracePathItem},
};

/// KiCad-inspired default RGBA colour palette for PCB copper layers (by copper-layer index).
fn kicad_layer_color(cu_idx: usize, total_cu: usize) -> [f32; 4] {
    if cu_idx == 0 {
        [0.84, 0.23, 0.22, 1.0] // F.Cu: red
    } else if cu_idx + 1 == total_cu {
        [0.24, 0.50, 0.88, 1.0] // B.Cu: blue
    } else {
        const INNER: [[f32; 4]; 4] = [
            [0.22, 0.72, 0.42, 1.0], // In1: green
            [0.68, 0.36, 0.84, 1.0], // In2: purple
            [0.88, 0.55, 0.20, 1.0], // In3: orange
            [0.20, 0.74, 0.78, 1.0], // In4: cyan
        ];
        INNER[(cu_idx - 1) % INNER.len()]
    }
}

const VIA_GOLD_COLOR: [f32; 4] = [0.92, 0.74, 0.22, 1.0];

/// Optional lumped port to place inside a cropped 3D FDTD board subsection.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardFdtdPort {
    /// Human-readable label (e.g. `"P1"`).
    pub label: String,
    /// Board-space `(x, y)` centre of the port in metres.
    pub xy_m: [f64; 2],
    /// Copper layer name the signal trace lies on (e.g. `"F_Cu"`).
    pub signal_layer: String,
    /// Copper layer name of the reference ground plane (e.g. `"B_Cu"` or `"In1_Cu"`).
    pub reference_layer: String,
    /// Port footprint width in metres (in-plane tangential extent across the trace).
    pub width_m: f64,
    /// Port reference impedance in ohms (e.g. `50.0`).
    pub impedance_ohms: f64,
    /// Whether this port is driven (`true`) or passive load (`false`).
    pub driven: bool,
}

/// Crop window and lowering options for [`build_fdtd_scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoardCrop3d {
    /// Board-space X crop interval `[x_min, x_max]` in metres.
    pub x_range_m: (f64, f64),
    /// Board-space Y crop interval `[y_min, y_max]` in metres.
    pub y_range_m: (f64, f64),
    /// When `true`, planar copper layers are emitted as zero-thickness [`Shape::Sheet2d`] on their
    /// Z-plane (fast coarse FDTD meshing); when `false`, copper layers are extruded to their true
    /// thickness via [`Shape::Extruded2d`]. Via barrels are always 3D [`Shape::Cylinder`]s.
    pub copper_as_sheets: bool,
    /// Include dielectric core / prepreg slabs from the board stackup.
    pub include_dielectrics: bool,
    /// Include outer solder-mask dielectric layers from the board stackup.
    pub include_solder_mask: bool,
    /// Lumped ports to place inside the cropped subsection.
    pub ports: Vec<BoardFdtdPort>,
}

impl BoardCrop3d {
    /// Builds a crop covering the full board bounding box.
    pub fn full_board(board: &PcbBoard) -> Result<Self, PcbImportError> {
        let (lo, hi) = board.bounds_m().ok_or_else(|| {
            PcbImportError::InvalidBoard("board has no geometry to compute bounds".to_owned())
        })?;
        Ok(Self {
            x_range_m: (lo[0], hi[0]),
            y_range_m: (lo[1], hi[1]),
            copper_as_sheets: true,
            include_dielectrics: true,
            include_solder_mask: false,
            ports: Vec::new(),
        })
    }

    /// Builds a crop tightly framing a [`TracePath`] plus `margin_m` on all four sides in XY.
    pub fn around_path(path: &TracePath, margin_m: f64) -> Result<Self, PcbImportError> {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for item in &path.items {
            match item {
                TracePathItem::Span(s) => {
                    for &p in &s.points {
                        lo[0] = lo[0].min(p[0]);
                        lo[1] = lo[1].min(p[1]);
                        hi[0] = hi[0].max(p[0]);
                        hi[1] = hi[1].max(p[1]);
                    }
                }
                TracePathItem::ViaJump(v) => {
                    lo[0] = lo[0].min(v.center[0]);
                    lo[1] = lo[1].min(v.center[1]);
                    hi[0] = hi[0].max(v.center[0]);
                    hi[1] = hi[1].max(v.center[1]);
                }
            }
        }
        if !lo[0].is_finite() {
            return Err(PcbImportError::Fdtd3d(
                "cannot crop around an empty TracePath".to_owned(),
            ));
        }
        let m = margin_m.max(0.0);
        Ok(Self {
            x_range_m: (lo[0] - m, hi[0] + m),
            y_range_m: (lo[1] - m, hi[1] + m),
            copper_as_sheets: true,
            include_dielectrics: true,
            include_solder_mask: false,
            ports: Vec::new(),
        })
    }
}

/// Output of [`build_fdtd_scene`]: the ready-to-mesh [`ContinuousScene`] plus coordinate mapping.
#[derive(Clone, Debug)]
pub struct BoardFdtdScene {
    /// Continuous 3D FDTD scene in local crop coordinates (`x ∈ [0, lx]`, `y ∈ [0, ly]`, `z ∈ [0, lz]`).
    pub scene: ContinuousScene,
    /// Board-space `[x0, y0]` corresponding to local `(0, 0)` in metres.
    pub origin_xy_m: [f64; 2],
    /// Local scene dimensions `[lx, ly, lz]` in metres.
    pub size_m: [f64; 3],
    /// Number of copper feature operations emitted into `scene`.
    pub copper_op_count: usize,
    /// Number of PTH via barrel cylinders emitted into `scene`.
    pub via_count: usize,
    /// Port IDs added to `scene`, in the same order as `crop.ports`.
    pub port_ids: Vec<PortId>,
}

/// Lowers a cropped subsection of `board` into an [`ec_fdtd_3d::ContinuousScene`].
///
/// Coordinates are shifted so the crop's bottom-left corner `(x_range_m.0, y_range_m.0)` maps to
/// local `(0, 0)` and the bottom of the board stackup lies at `z = 0`.
pub fn build_fdtd_scene(
    board: &PcbBoard,
    crop: &BoardCrop3d,
) -> Result<BoardFdtdScene, PcbImportError> {
    board.validate()?;
    let (x0, x1) = crop.x_range_m;
    let (y0, y1) = crop.y_range_m;
    if !x0.is_finite() || !x1.is_finite() || !y0.is_finite() || !y1.is_finite() || x0 >= x1 || y0 >= y1 {
        return Err(PcbImportError::Fdtd3d(format!(
            "invalid crop window x={x0}..{x1}, y={y0}..{y1}"
        )));
    }
    let lx = x1 - x0;
    let ly = y1 - y0;
    let z_spans = board.stackup.z_spans_from_bottom();
    let total_z = board.stackup.total_thickness_m();
    if total_z <= 0.0 {
        return Err(PcbImportError::Fdtd3d(
            "board stackup has zero total thickness".to_owned(),
        ));
    }

    let mut scene = ContinuousScene::new();
    let pec = Material::pec();

    // 1. Dielectric stackup slabs across the crop window.
    for (row_idx, layer) in board.stackup.layers.iter().enumerate() {
        let (z_lo, z_hi) = z_spans[row_idx];
        if z_hi <= z_lo {
            continue;
        }
        let (emit, color) = match layer.kind {
            StackupLayerKind::Dielectric {
                kind: DielectricKind::SolderMask,
                ..
            } => (crop.include_solder_mask, [0.10, 0.42, 0.22, 0.35]),
            StackupLayerKind::Dielectric { .. } => {
                (crop.include_dielectrics, [0.16, 0.45, 0.24, 0.45])
            }
            StackupLayerKind::Copper { .. } => (false, [0.0; 4]),
        };
        if !emit {
            continue;
        }
        let eps = layer.epsilon_r().unwrap_or(4.2).max(1.0);
        let mat = Material::dielectric(&layer.name, eps, 0.0, 1.0, color);
        let id = scene.add(mat, Shape::cuboid([0.0, 0.0, z_lo], [lx, ly, z_hi]));
        scene.label(id, &layer.name);
        scene.set_meta(
            id,
            ShapeMeta {
                net: None,
                layer: Some(layer.name.clone()),
                role: ShapeRole::Dielectric,
                color: Some(color),
            },
        );
    }

    // Helper: pick the dielectric resin material adjacent to a copper row (for Clear antipad fills
    // when copper is extruded as solid volume).
    let adjacent_resin = |row_idx: usize| -> Material {
        let mut eps = None;
        if row_idx > 0
            && board.stackup.layers[row_idx - 1].is_dielectric()
            && let Some(er) = board.stackup.layers[row_idx - 1].epsilon_r()
        {
            eps = Some(er);
        }
        if eps.is_none()
            && row_idx + 1 < board.stackup.layers.len()
            && board.stackup.layers[row_idx + 1].is_dielectric()
            && let Some(er) = board.stackup.layers[row_idx + 1].epsilon_r()
        {
            eps = Some(er);
        }
        match eps {
            Some(er) if er > 1.0 => {
                Material::dielectric("Resin", er, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
            }
            _ => Material::air(),
        }
    };

    // 2. Copper layers in Gerber painter's order (Dark adds PEC, Clear carves PEC).
    let mut copper_op_count = 0usize;
    let crop_lo = [x0, y0];
    let crop_hi = [x1, y1];

    let total_cu = board.layers.len();
    for (cu_idx, layer) in board.layers.iter().enumerate() {
        let (z_lo, z_hi) = z_spans[layer.stackup_row];
        let z_mid = 0.5 * (z_lo + z_hi);
        let resin = adjacent_resin(layer.stackup_row);
        let layer_col = kicad_layer_color(cu_idx, total_cu);

        for feat in &layer.features {
            let (flo, fhi) = feat.shape.aabb();
            if fhi[0] < crop_lo[0]
                || flo[0] > crop_hi[0]
                || fhi[1] < crop_lo[1]
                || flo[1] > crop_hi[1]
            {
                continue;
            }

            let (shapes, hole_shapes) = copper_shape_to_fdtd(
                &feat.shape,
                [x0, y0],
                [lx, ly],
                crop.copper_as_sheets,
                (z_lo, z_hi),
                z_mid,
            );
            let role = match feat.role {
                FeatureRole::Trace => ShapeRole::Trace,
                FeatureRole::Pad => ShapeRole::Pad,
                FeatureRole::Pour => ShapeRole::Pour,
                FeatureRole::Unknown => ShapeRole::Other,
            };
            for shape in shapes {
                match feat.polarity {
                    Polarity::Dark => {
                        let id = scene.add(pec.clone(), shape);
                        scene.set_meta(
                            id,
                            ShapeMeta {
                                net: feat.net.clone(),
                                layer: Some(layer.name.clone()),
                                role,
                                color: Some(layer_col),
                            },
                        );
                    }
                    Polarity::Clear => {
                        if crop.copper_as_sheets {
                            scene.remove_from(pec.clone(), shape);
                        } else {
                            scene.replace(pec.clone(), resin.clone(), shape);
                        }
                    }
                }
                copper_op_count += 1;
            }
            // Polygon interior holes carve copper when the outer ring is Dark.
            if feat.polarity == Polarity::Dark {
                for hole in hole_shapes {
                    if crop.copper_as_sheets {
                        scene.remove_from(pec.clone(), hole);
                    } else {
                        scene.replace(pec.clone(), resin.clone(), hole);
                    }
                    copper_op_count += 1;
                }
            }
        }
    }

    // 3. Plated through-hole (PTH) via barrels & non-plated (NPTH) drill holes.
    let mut via_count = 0usize;
    for drill in &board.drills {
        let r = 0.5 * drill.drill_diameter_m;
        if drill.center[0] + r < x0
            || drill.center[0] - r > x1
            || drill.center[1] + r < y0
            || drill.center[1] - r > y1
        {
            continue;
        }
        let (z_lo, z_hi) = drill_z_span(board, drill, &z_spans, crop.copper_as_sheets);
        if z_hi <= z_lo || r <= 0.0 {
            continue;
        }
        let cx = drill.center[0] - x0;
        let cy = drill.center[1] - y0;
        let cyl = Shape::cylinder(Axis3D::Z, [cx, cy, 0.5 * (z_lo + z_hi)], r, z_hi - z_lo);
        if drill.plated {
            let id = scene.add(pec.clone(), cyl);
            if let Some(net) = &drill.net {
                scene.label(id, format!("Via ({net})"));
            }
            scene.set_meta(
                id,
                ShapeMeta {
                    net: drill.net.clone(),
                    layer: Some("Vias".to_owned()),
                    role: ShapeRole::Via,
                    color: Some(VIA_GOLD_COLOR),
                },
            );
            via_count += 1;
        } else {
            scene.remove(cyl);
        }
    }

    // 4. Optional lumped ports bridging signal copper to reference ground plane.
    let mut port_ids = Vec::with_capacity(crop.ports.len());
    for port in &crop.ports {
        let sig_row = board
            .layers
            .iter()
            .find(|l| l.name == port.signal_layer)
            .ok_or_else(|| {
                PcbImportError::Fdtd3d(format!(
                    "port '{}' references unknown signal layer '{}'",
                    port.label, port.signal_layer
                ))
            })?
            .stackup_row;
        let ref_row = board
            .layers
            .iter()
            .find(|l| l.name == port.reference_layer)
            .ok_or_else(|| {
                PcbImportError::Fdtd3d(format!(
                    "port '{}' references unknown reference layer '{}'",
                    port.label, port.reference_layer
                ))
            })?
            .stackup_row;
        let (s_lo, s_hi) = z_spans[sig_row];
        let (r_lo, r_hi) = z_spans[ref_row];
        let (z_port_lo, z_port_hi) = if crop.copper_as_sheets {
            let zs = 0.5 * (s_lo + s_hi);
            let zr = 0.5 * (r_lo + r_hi);
            (zs.min(zr), zs.max(zr))
        } else if s_lo >= r_hi {
            (r_hi, s_lo)
        } else {
            (s_hi, r_lo)
        };
        if z_port_hi <= z_port_lo {
            return Err(PcbImportError::Fdtd3d(format!(
                "port '{}' signal layer '{}' and reference layer '{}' overlap in Z",
                port.label, port.signal_layer, port.reference_layer
            )));
        }
        let px = port.xy_m[0] - x0;
        let py = port.xy_m[1] - y0;
        let hw = 0.5 * port.width_m.max(1e-6);
        let region = Aabb::cuboid([px - hw, py - hw, z_port_lo], [px + hw, py + hw, z_port_hi]);
        let pid = if port.driven {
            scene.add_port(region, Axis3D::Z, port.impedance_ohms)
        } else {
            scene.add_passive_port(region, Axis3D::Z, port.impedance_ohms)
        };
        scene.label(pid, &port.label);
        port_ids.push(pid);
    }

    // Clip every shape outside the crop box by validating the scene.
    scene
        .validate()
        .map_err(|e| PcbImportError::Fdtd3d(e.to_string()))?;

    Ok(BoardFdtdScene {
        scene,
        origin_xy_m: [x0, y0],
        size_m: [lx, ly, total_z],
        copper_op_count,
        via_count,
        port_ids,
    })
}

fn drill_z_span(
    board: &PcbBoard,
    drill: &crate::DrillHole,
    z_spans: &[(f64, f64)],
    copper_as_sheets: bool,
) -> (f64, f64) {
    // `drill.start_layer` and `drill.end_layer` are stackup row indices (`0..z_spans.len()`).
    let span_for = |row_idx: usize| {
        z_spans
            .get(row_idx)
            .copied()
            .unwrap_or((0.0, board.stackup.total_thickness_m()))
    };
    let (s0, s1) = span_for(drill.start_layer);
    let (e0, e1) = span_for(drill.end_layer);
    if copper_as_sheets {
        let zm0 = 0.5 * (s0 + s1);
        let zm1 = 0.5 * (e0 + e1);
        (zm0.min(zm1), zm0.max(zm1))
    } else {
        (s0.min(e0), s1.max(e1))
    }
}

fn copper_shape_to_fdtd(
    shape: &CopperShape,
    origin: [f64; 2],
    crop_size: [f64; 2],
    as_sheet: bool,
    z_range: (f64, f64),
    z_mid: f64,
) -> (Vec<Shape>, Vec<Shape>) {
    let shift = |p: [f64; 2]| [p[0] - origin[0], p[1] - origin[1]];
    let wrap = |profile: Profile2d| {
        if as_sheet {
            Shape::sheet2d_xy(z_mid, profile)
        } else {
            Shape::extruded_xy(z_range, profile)
        }
    };

    match shape {
        CopperShape::Segment { a, b, width_m } => {
            let r = 0.5 * *width_m;
            if r <= 0.0 {
                return (Vec::new(), Vec::new());
            }
            let Some((ca, cb)) = clip_segment_to_rect(shift(*a), shift(*b), crop_size, r) else {
                return (Vec::new(), Vec::new());
            };
            (
                vec![wrap(Profile2d::Capsule {
                    a: ca,
                    b: cb,
                    radius: r,
                })],
                Vec::new(),
            )
        }
        CopperShape::Arc {
            center,
            radius_m,
            start_rad,
            sweep_rad,
            width_m,
        } => {
            let r = 0.5 * *width_m;
            if r <= 0.0 || *radius_m <= 0.0 {
                return (Vec::new(), Vec::new());
            }
            let steps = ((sweep_rad.abs() / (std::f64::consts::PI / 8.0)).ceil() as usize).clamp(2, 32);
            let mut out = Vec::with_capacity(steps);
            for i in 0..steps {
                let t0 = i as f64 / steps as f64;
                let t1 = (i + 1) as f64 / steps as f64;
                let a0 = start_rad + t0 * sweep_rad;
                let a1 = start_rad + t1 * sweep_rad;
                let p0 = [
                    center[0] + radius_m * a0.cos() - origin[0],
                    center[1] + radius_m * a0.sin() - origin[1],
                ];
                let p1 = [
                    center[0] + radius_m * a1.cos() - origin[0],
                    center[1] + radius_m * a1.sin() - origin[1],
                ];
                out.push(wrap(Profile2d::Capsule {
                    a: p0,
                    b: p1,
                    radius: r,
                }));
            }
            (out, Vec::new())
        }
        CopperShape::Circle { center, radius_m } => {
            if *radius_m <= 0.0 {
                return (Vec::new(), Vec::new());
            }
            let c = shift(*center);
            let s = if as_sheet {
                Shape::sheet2d_xy(
                    z_mid,
                    Profile2d::Capsule {
                        a: c,
                        b: c,
                        radius: *radius_m,
                    },
                )
            } else {
                Shape::cylinder(
                    Axis3D::Z,
                    [c[0], c[1], z_mid],
                    *radius_m,
                    z_range.1 - z_range.0,
                )
            };
            (vec![s], Vec::new())
        }
        CopperShape::RoundedRect {
            center,
            width_m,
            height_m,
            corner_radius_m,
            rotation_rad,
        } => {
            if *width_m <= 0.0 || *height_m <= 0.0 {
                return (Vec::new(), Vec::new());
            }
            let c = shift(*center);
            let hw = 0.5 * *width_m;
            let hh = 0.5 * *height_m;
            let cr = corner_radius_m.clamp(0.0, hw.min(hh));
            if rotation_rad.abs() <= 1e-9 {
                (
                    vec![wrap(Profile2d::RoundedRect {
                        center: c,
                        half_u: hw,
                        half_v: hh,
                        corner_radius: cr,
                    })],
                    Vec::new(),
                )
            } else {
                // Sample rotated rounded rectangle into a closed 2D polygon.
                let (sn, cs) = rotation_rad.sin_cos();
                let mut verts = Vec::with_capacity(20);
                let corners = [
                    (hw - cr, hh - cr, 0.0),
                    (-(hw - cr), hh - cr, std::f64::consts::FRAC_PI_2),
                    (-(hw - cr), -(hh - cr), std::f64::consts::PI),
                    (hw - cr, -(hh - cr), 3.0 * std::f64::consts::FRAC_PI_2),
                ];
                let segs = if cr > 1e-9 { 4 } else { 1 };
                for (cx, cy, a0) in corners {
                    for i in 0..=segs {
                        let a = a0 + std::f64::consts::FRAC_PI_2 * (i as f64 / segs as f64);
                        let lx = cx + cr * a.cos();
                        let ly = cy + cr * a.sin();
                        verts.push([c[0] + cs * lx - sn * ly, c[1] + sn * lx + cs * ly]);
                    }
                }
                (vec![wrap(Profile2d::Polygon { vertices: verts })], Vec::new())
            }
        }
        CopperShape::Polygon { outer, holes } => {
            if outer.len() < 3 {
                return (Vec::new(), Vec::new());
            }
            let shifted_outer: Vec<[f64; 2]> = outer.iter().map(|&p| shift(p)).collect();
            let clipped_outer = clip_polygon_to_rect(&shifted_outer, crop_size);
            if clipped_outer.len() < 3 {
                return (Vec::new(), Vec::new());
            }
            let hole_shapes = holes
                .iter()
                .filter_map(|h| {
                    let v: Vec<[f64; 2]> = h.iter().map(|&p| shift(p)).collect();
                    let clipped = clip_polygon_to_rect(&v, crop_size);
                    (clipped.len() >= 3).then(|| wrap(Profile2d::Polygon { vertices: clipped }))
                })
                .collect();
            (
                vec![wrap(Profile2d::Polygon {
                    vertices: clipped_outer,
                })],
                hole_shapes,
            )
        }
    }
}

/// Clips a 2D line segment `(a, b)` against `[0, size[0]] × [0, size[1]]` (expanded by `pad` so
/// trace end-caps near the crop boundary remain intact) using Liang-Barsky.
fn clip_segment_to_rect(
    a: [f64; 2],
    b: [f64; 2],
    size: [f64; 2],
    pad: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let checks = [
        (-dx, a[0] + pad),
        (dx, size[0] + pad - a[0]),
        (-dy, a[1] + pad),
        (dy, size[1] + pad - a[1]),
    ];
    for (p, q) in checks {
        if p.abs() <= 1e-18 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return None;
                }
                t1 = t1.min(r);
            }
        }
    }
    Some((
        [a[0] + t0 * dx, a[1] + t0 * dy],
        [a[0] + t1 * dx, a[1] + t1 * dy],
    ))
}

/// Clips a closed 2D polygon against `[0, size[0]] × [0, size[1]]` via Sutherland-Hodgman.
fn clip_polygon_to_rect(poly: &[[f64; 2]], size: [f64; 2]) -> Vec<[f64; 2]> {
    let clip_half_plane = |input: Vec<[f64; 2]>, inside: &dyn Fn([f64; 2]) -> bool, intersect: &dyn Fn([f64; 2], [f64; 2]) -> [f64; 2]| -> Vec<[f64; 2]> {
        if input.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(input.len() + 4);
        let mut prev = *input.last().unwrap();
        let mut prev_in = inside(prev);
        for &curr in &input {
            let curr_in = inside(curr);
            if curr_in {
                if !prev_in {
                    out.push(intersect(prev, curr));
                }
                out.push(curr);
            } else if prev_in {
                out.push(intersect(prev, curr));
            }
            prev = curr;
            prev_in = curr_in;
        }
        out
    };

    let mut pts = poly.to_vec();
    // x >= 0
    pts = clip_half_plane(pts, &|p| p[0] >= 0.0, &|a, b| {
        let t = (0.0 - a[0]) / (b[0] - a[0]);
        [0.0, a[1] + t * (b[1] - a[1])]
    });
    // x <= lx
    pts = clip_half_plane(pts, &|p| p[0] <= size[0], &|a, b| {
        let t = (size[0] - a[0]) / (b[0] - a[0]);
        [size[0], a[1] + t * (b[1] - a[1])]
    });
    // y >= 0
    pts = clip_half_plane(pts, &|p| p[1] >= 0.0, &|a, b| {
        let t = (0.0 - a[1]) / (b[1] - a[1]);
        [a[0] + t * (b[0] - a[0]), 0.0]
    });
    // y <= ly
    pts = clip_half_plane(pts, &|p| p[1] <= size[1], &|a, b| {
        let t = (size[1] - a[1]) / (b[1] - a[1]);
        [a[0] + t * (b[0] - a[0]), size[1]]
    });
    pts
}
