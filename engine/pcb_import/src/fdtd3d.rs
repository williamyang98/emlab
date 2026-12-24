// @design(pcb_visualisation)
//! Cropped 3D FDTD board-subsection builder: lowers a [`PcbBoard`] crop window into an
//! [`ec_fdtd_3d::ContinuousScene`] using [`Shape::Extruded2d`] / [`Shape::Sheet2d`] alongside
//! 3D [`Shape::Cylinder`] via barrels and dielectric [`Shape::Box`] slabs.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use ec_fdtd_3d::{Aabb, ContinuousScene, Material, PortId, Profile2d, Shape, ShapeMeta, ShapeRole};
use gpu_common::primitives::Axis3D;
use pcb_stackup::{DielectricAppearance, DielectricKind, PcbTheme, StackupLayerKind};

use crate::{
    FeatureRole, PcbBoard, PcbImportError,
    geometry::{CopperShape, Polarity},
    path::{TracePath, TracePathItem},
};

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
    /// The way the trace runs at the port. Along `x` or `y`, the port is a flat sheet across the trace.
    /// `None`, or any other way, makes it a block as long as it is wide, inside the trace's outline.
    pub direction: Option<[f64; 2]>,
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
    /// When `true`, copper layers are zero-thickness [`Shape::Sheet2d`]s and the dielectrics between
    /// them keep their thickness, so the board is thinner by its copper. That is fast to mesh, but reads
    /// a narrow trace's impedance too high. When `false`, copper has its true thickness
    /// ([`Shape::Extruded2d`]). Via barrels are always 3D [`Shape::Cylinder`]s.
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
    let mut stackup = board.stackup.clone();
    if crop.copper_as_sheets {
        stackup.set_all_copper_thickness_m(0.0);
    }
    let z_spans = stackup.z_spans_from_bottom();
    let filled_spans = stackup.filled_z_spans_from_bottom();
    let total_z = stackup.total_thickness_m();
    if total_z <= 0.0 {
        return Err(PcbImportError::Fdtd3d(
            "board stackup has zero total thickness".to_owned(),
        ));
    }

    let mut scene = ContinuousScene::new();
    let pec = Material::pec();

    // 1. Dielectric stackup slabs across the crop window, also beside the copper.
    let mut dielectrics: Vec<Option<Material>> = vec![None; stackup.layers.len()];
    let pal = PcbTheme::default().palette();
    let mut diel_stripe = 0usize;
    for (row_idx, layer) in stackup.layers.iter().enumerate() {
        let (z_lo, z_hi) = filled_spans[row_idx];
        if z_hi <= z_lo {
            continue;
        }
        let (emit, color) = match &layer.kind {
            StackupLayerKind::Dielectric { kind, material, .. } => {
                let emit = if *kind == DielectricKind::SolderMask {
                    crop.include_solder_mask
                } else {
                    crop.include_dielectrics
                };
                let app = DielectricAppearance::classify(
                    *kind,
                    material,
                    &layer.name,
                    diel_stripe,
                    false,
                );
                if *kind == DielectricKind::Dielectric {
                    diel_stripe += 1;
                }
                (emit, pal.dielectric_rgba_scaled(app, 1.45))
            }
            StackupLayerKind::Copper { .. } => (false, [0.0; 4]),
        };
        if !emit {
            continue;
        }
        let eps = layer.epsilon_r().unwrap_or(4.2).max(1.0);
        let mat = Material::dielectric(&layer.name, eps, 0.0, 1.0, color);
        dielectrics[row_idx] = Some(mat.clone());
        let id = scene.add(mat, Shape::cuboid([0.0, 0.0, z_lo], [lx, ly, z_hi]));
        scene.label(id, &layer.name);
        scene.set_meta(
            id,
            ShapeMeta {
                net: None,
                layer: Some(layer.name.clone()),
                layer_index: None,
                role: ShapeRole::Dielectric,
                depth_priority: None,
                color: None,
            },
        );
    }

    // What flows into the holes of solid copper: a dielectric, or air.
    let cut_copper = |scene: &mut ContinuousScene, row_idx: usize, shape: Shape| {
        let fill = stackup.copper_fill_index(row_idx).and_then(|i| dielectrics[i].clone());
        match fill.filter(|_| !crop.copper_as_sheets) {
            Some(fill) => scene.replace(Material::pec(), fill, shape),
            None => scene.remove_from(Material::pec(), shape),
        };
    };

    // 2. Copper layers in Gerber painter's order (Dark adds PEC, Clear carves PEC).
    let mut copper_op_count = 0usize;
    let crop_lo = [x0, y0];
    let crop_hi = [x1, y1];

    for (cu_idx, layer) in board.layers.iter().enumerate() {
        let (z_lo, z_hi) = z_spans[layer.stackup_row];
        let z_mid = 0.5 * (z_lo + z_hi);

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
                                layer_index: Some(cu_idx as u16),
                                role,
                                depth_priority: None,
                                color: None,
                            },
                        );
                    }
                    Polarity::Clear => {
                        cut_copper(&mut scene, layer.stackup_row, shape);
                    }
                }
                copper_op_count += 1;
            }
            // Polygon interior holes carve copper when the outer ring is Dark.
            if feat.polarity == Polarity::Dark {
                for hole in hole_shapes {
                    cut_copper(&mut scene, layer.stackup_row, hole);
                    copper_op_count += 1;
                }
            }
        }
    }

    // 3. Plated through-hole (PTH) via barrels & non-plated (NPTH) drill holes.
    let mut via_count = 0usize;
    for drill in &board.drills {
        let r = 0.5 * drill.drill_diameter_m;
        let (min, max) = drill.shape().aabb();
        if max[0] < x0 || min[0] > x1 || max[1] < y0 || min[1] > y1 {
            continue;
        }
        let (z_lo, z_hi) = drill_z_span(drill, &z_spans, total_z);
        if z_hi <= z_lo || r <= 0.0 {
            continue;
        }
        let cx = drill.center[0] - x0;
        let cy = drill.center[1] - y0;
        let is_inside = cx >= r && cy >= r && cx + r <= lx && cy + r <= ly;
        let cyl = if is_inside && drill.slot_half_m.is_none() {
            Shape::cylinder(Axis3D::Z, [cx, cy, 0.5 * (z_lo + z_hi)], r, z_hi - z_lo)
        } else {
            let [a, b] = drill.ends().map(|[x, y]| [x - x0, y - y0]);
            let round = Profile2d::Capsule { a, b, radius: r };
            let Some(part) = clip_profile(round, [lx, ly]) else { continue };
            Shape::extruded_xy((z_lo, z_hi), part)
        };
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
                    layer_index: None,
                    role: ShapeRole::Via,
                    depth_priority: None,
                    color: None,
                },
            );
            via_count += 1;
        } else {
            scene.remove(cyl);
        }
    }

    // 4. Cut-outs in the board take away all layers, and half of a hole on their edge.
    for cutout in &board.cutouts {
        let vertices = cutout.iter().map(|p| [p[0] - x0, p[1] - y0]).collect();
        let Some(part) = clip_profile(Profile2d::Polygon { vertices }, [lx, ly]) else { continue };
        if crop.copper_as_sheets {
            // A solid leaves a sheet that only touches it, as on the outer layers
            let mut planes: Vec<f64> = board.layers.iter().map(|l| z_spans[l.stackup_row].0).collect();
            planes.dedup();
            for z in planes {
                scene.remove(Shape::sheet2d_xy(z, part.clone()));
            }
        }
        scene.remove(Shape::extruded_xy((0.0, total_z), part));
    }

    // 5. Optional lumped ports bridging signal copper to reference ground plane.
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
        let half = match port.direction {
            Some([_, dy]) if dy.abs() < 1e-3 => [0.0, hw],
            Some([dx, _]) if dx.abs() < 1e-3 => [hw, 0.0],
            Some(_) => [hw * FRAC_1_SQRT_2; 2],
            None => [hw; 2],
        };
        let region = Aabb::cuboid(
            [px - half[0], py - half[1], z_port_lo],
            [px + half[0], py + half[1], z_port_hi],
        );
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
    drill: &crate::DrillHole,
    z_spans: &[(f64, f64)],
    total_z: f64,
) -> (f64, f64) {
    // `drill.start_layer` and `drill.end_layer` are stackup row indices (`0..z_spans.len()`).
    let span_for = |row_idx: usize| {
        z_spans
            .get(row_idx)
            .copied()
            .unwrap_or((0.0, total_z))
    };
    let (s0, s1) = span_for(drill.start_layer);
    let (e0, e1) = span_for(drill.end_layer);
    (s0.min(e0), s1.max(e1))
}

/// `shape` as parts of a layer in crop coordinates, and the holes to cut out of it again. Nothing reaches
/// beyond the crop: copper that its edge cuts through goes on into the absorbing boundary there.
fn copper_shape_to_fdtd(
    shape: &CopperShape,
    origin: [f64; 2],
    crop_size: [f64; 2],
    as_sheet: bool,
    z_range: (f64, f64),
    z_mid: f64,
) -> (Vec<Shape>, Vec<Shape>) {
    let shift = |p: [f64; 2]| [p[0] - origin[0], p[1] - origin[1]];
    let place = |profile: Profile2d| {
        let profile = clip_profile(profile, crop_size)?;
        Some(if as_sheet { Shape::sheet2d_xy(z_mid, profile) } else { Shape::extruded_xy(z_range, profile) })
    };
    let ring = |points: &[[f64; 2]]| {
        place(Profile2d::Polygon { vertices: points.iter().map(|&p| shift(p)).collect() })
    };
    let capsule = |a: [f64; 2], b: [f64; 2], radius: f64| {
        (radius > 0.0).then(|| place(Profile2d::Capsule { a: shift(a), b: shift(b), radius })).flatten()
    };
    let parts: Vec<Shape> = match shape {
        CopperShape::Segment { a, b, width_m } => capsule(*a, *b, 0.5 * width_m).into_iter().collect(),
        CopperShape::Circle { center, radius_m } => capsule(*center, *center, *radius_m).into_iter().collect(),
        CopperShape::Arc { center, radius_m, start_rad, sweep_rad, width_m } => {
            let steps = ((sweep_rad.abs() / (PI / 8.0)).ceil() as usize).clamp(2, 32);
            let at = |i: usize| {
                let (sin, cos) = (start_rad + sweep_rad * i as f64 / steps as f64).sin_cos();
                [center[0] + radius_m * cos, center[1] + radius_m * sin]
            };
            (0..steps).filter_map(|i| capsule(at(i), at(i + 1), 0.5 * width_m)).collect()
        }
        CopperShape::RoundedRect { width_m, height_m, .. } if *width_m <= 0.0 || *height_m <= 0.0 => Vec::new(),
        CopperShape::RoundedRect { center, width_m, height_m, corner_radius_m, rotation_rad } => {
            let (half_u, half_v) = (0.5 * width_m, 0.5 * height_m);
            let corner_radius = corner_radius_m.clamp(0.0, half_u.min(half_v));
            let upright = Profile2d::RoundedRect { center: [0.0; 2], half_u, half_v, corner_radius };
            let profile = if rotation_rad.abs() <= 1e-9 {
                Profile2d::RoundedRect { center: shift(*center), half_u, half_v, corner_radius }
            } else {
                let (sin, cos) = rotation_rad.sin_cos();
                let [cx, cy] = shift(*center);
                let turned = |[x, y]: [f64; 2]| [cx + cos * x - sin * y, cy + sin * x + cos * y];
                Profile2d::Polygon { vertices: outline(&upright).into_iter().map(turned).collect() }
            };
            place(profile).into_iter().collect()
        }
        CopperShape::Polygon { outer, holes } => {
            return (ring(outer).into_iter().collect(), holes.iter().filter_map(|hole| ring(hole)).collect());
        }
    };
    (parts, Vec::new())
}

/// The part of `profile` inside `[0, size[0]] × [0, size[1]]`.
fn clip_profile(profile: Profile2d, size: [f64; 2]) -> Option<Profile2d> {
    let points = outline(&profile);
    let is_inside = |p: &[f64; 2]| (0..2).all(|i| (0.0..=size[i]).contains(&p[i]));
    if points.len() >= 3 && points.iter().all(is_inside) {
        return Some(profile);
    }
    let vertices = clip_polygon_to_rect(&points, size);
    (vertices.len() >= 3).then_some(Profile2d::Polygon { vertices })
}

/// The corners of `profile`. Round ends are polygons that are a hair larger, never smaller.
fn outline(profile: &Profile2d) -> Vec<[f64; 2]> {
    /// Sides of a quarter circle.
    const SIDES: usize = 6;
    // A quarter circle or more, from angle `from` on
    let arc = |center: [f64; 2], radius: f64, from: f64, quarters: usize| {
        let step = FRAC_PI_2 / SIDES as f64;
        let radius = radius / (0.5 * step).cos();
        let n = if radius > 0.0 { quarters * SIDES } else { 1 };
        (0..n).map(move |i| {
            let (sin, cos) = (from + step * (i as f64 + 0.5)).sin_cos();
            [center[0] + radius * cos, center[1] + radius * sin]
        })
    };
    match profile {
        Profile2d::Polygon { vertices } => vertices.clone(),
        Profile2d::Capsule { a, b, radius } => {
            let along = (b[1] - a[1]).atan2(b[0] - a[0]);
            arc(*b, *radius, along - FRAC_PI_2, 2).chain(arc(*a, *radius, along + FRAC_PI_2, 2)).collect()
        }
        Profile2d::RoundedRect { center, half_u, half_v, corner_radius } => {
            let (u, v) = (half_u - corner_radius, half_v - corner_radius);
            let corners = [(u, v), (-u, v), (-u, -v), (u, -v)].into_iter().enumerate();
            corners
                .flat_map(|(i, (x, y))| {
                    arc([center[0] + x, center[1] + y], *corner_radius, i as f64 * FRAC_PI_2, 1)
                })
                .collect()
        }
    }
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
