//! Pure-Rust Gerber RS-274X / X2 parser into [`CopperFeature`]s.
//!
//! Supports:
//! - Format specifications (`%FSLA...*%` / `%FSTA...*%`, absolute & incremental),
//! - Units (`%MOMM*%`, `%MOIN*%`),
//! - Polarity (`%LPD*%`, `%LPC*%`),
//! - Standard apertures (`C`, `R`, `O`, `P`) and aperture macros (`%AM...*%`),
//! - Linear (`G01`) and circular arc (`G02`/`G03`, `G74`/`G75`) interpolation,
//! - Polygon region fills (`G36`/`G37`),
//! - Gerber X2 file (`%TF.FileFunction*%`), aperture (`%TA.AperFunction*%`), and object
//!   (`%TO.N*%`, `%TO.C*%`, `%TO.P*%`, `%TD*%`) attributes.
//!
//! Anything else that changes the copper gives a warning.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

use crate::{
    aperture_macro,
    error::{PcbImportError, checked_length},
    geometry::{CopperFeature, CopperShape, FeatureRole, Polarity, hypot2, point_in_ring, ring_edge_dist, sample_arc_points},
};

/// Parsed Gerber X2 `%TF.FileFunction*%` classification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GerberFileFunction {
    Copper { layer_num: usize, side: String },
    Profile,
    SolderMask { side: String },
    PlatedDrill { from_layer: usize, to_layer: usize },
    NonPlatedDrill { from_layer: usize, to_layer: usize },
    Other(String),
}

/// Output of parsing one Gerber RS-274X / X2 file.
#[derive(Clone, Debug)]
pub struct ParsedGerber {
    pub file_function: Option<GerberFileFunction>,
    pub features: Vec<CopperFeature>,
    segments: Vec<([f64; 2], [f64; 2])>,
    pub warnings: Vec<String>,
}

impl ParsedGerber {
    /// The shape that the lines and arcs of this file make, for a file that holds the board outline.
    pub fn outline(&self) -> Outline {
        outline_of(&self.segments)
    }
}

/// The shape of a board.
#[derive(Clone, Debug, Default)]
pub struct Outline {
    /// The edge of the board. Empty if there is none.
    pub ring: Vec<[f64; 2]>,
    /// Rings inside it where there is no board.
    pub cutouts: Vec<Vec<[f64; 2]>>,
    /// What is wrong with the lines, or left out.
    pub warnings: Vec<String>,
}

/// The rings that lines make when they are joined end to end. The largest is the edge of the board, and those
/// inside it are cut-outs.
pub(crate) fn outline_of(lines: &[([f64; 2], [f64; 2])]) -> Outline {
    let size = |ring: &[[f64; 2]]| {
        let (min, max) = CopperShape::Polygon { outer: ring.to_vec(), holes: Vec::new() }.aabb();
        (max[0] - min[0]) * (max[1] - min[1])
    };
    let mut rings = chain_rings(lines);
    rings.retain(|(ring, _)| ring.len() >= 3 && size(ring) > 0.0);
    let Some(largest) = (0..rings.len()).max_by(|&a, &b| size(&rings[a].0).total_cmp(&size(&rings[b].0)))
    else {
        return Outline::default();
    };
    let (ring, is_closed) = rings.swap_remove(largest);
    let mut warnings = Vec::new();
    if !is_closed {
        warnings.push("the board outline has a gap, which was closed with a straight line".into());
    }
    // Larger ones first, as a ring inside a cut-out is not one more
    rings.sort_by(|(a, _), (b, _)| size(b).total_cmp(&size(a)));
    let is_on_edge = |p, outer: &[[f64; 2]]| ring_edge_dist(p, outer) <= JOIN_M;
    let is_within = |inner: &[[f64; 2]], outer: &[[f64; 2]]| inner.iter().all(|&p| is_on_edge(p, outer) || point_in_ring(p, outer));
    let mut cutouts: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut left_out = 0;
    for (other, is_closed) in rings {
        // One that was drawn twice isn't a cut-out
        let is_edge = other.iter().all(|&p| is_on_edge(p, &ring));
        if is_closed && !is_edge && is_within(&other, &ring) && !cutouts.iter().any(|cutout| is_within(&other, cutout)) {
            cutouts.push(other);
        } else {
            left_out += 1;
        }
    }
    if left_out > 0 {
        warnings.push(format!("rings in the outline that are open, or not cut-outs of one board, are left out: {left_out}"));
    }
    Outline { ring, cutouts, warnings }
}

#[derive(Clone, Debug)]
enum ApertureDef {
    Circle {
        diameter_m: f64,
    },
    Rect {
        width_m: f64,
        height_m: f64,
    },
    Obround {
        width_m: f64,
        height_m: f64,
    },
    RegularPolygon {
        outer_diameter_m: f64,
        vertices: usize,
        rotation_deg: f64,
    },
    /// The shapes of an aperture macro, around the origin.
    Macro {
        shapes: Vec<CopperShape>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterpMode {
    Linear,
    CwArc,
    CcwArc,
}

#[derive(Clone, Copy, Debug)]
struct CoordFormat {
    leading_zeros_omitted: bool,
    incremental: bool,
    int_x: u32,
    dec_x: u32,
    int_y: u32,
    dec_y: u32,
}

impl Default for CoordFormat {
    fn default() -> Self {
        Self {
            leading_zeros_omitted: true,
            incremental: false,
            int_x: 4,
            dec_x: 6,
            int_y: 4,
            dec_y: 6,
        }
    }
}

/// Parses a Gerber RS-274X / X2 document from text.
pub fn parse_gerber(input: &str) -> Result<ParsedGerber, PcbImportError> {
    let mut format = CoordFormat::default();
    let mut unit_scale_m = 1e-3; // default mm
    let mut polarity = Polarity::Dark;
    let mut interp = InterpMode::Linear;
    let mut multi_quadrant = true;
    let mut in_region = false;
    let mut region_ring: Vec<[f64; 2]> = Vec::new();
    let mut cur = [0.0_f64, 0.0_f64];
    let mut current_d_code: Option<u32> = None;

    let mut apertures: HashMap<u32, (ApertureDef, FeatureRole)> = HashMap::new();
    let mut macro_names: HashMap<String, String> = HashMap::new();
    let mut pending_aper_role = FeatureRole::Unknown;

    // As in the file, and for the copper that follows
    let mut net_attribute: Option<String> = None;
    let mut current_net: Option<String> = None;
    let mut current_refdes: Option<String> = None;
    let mut current_pin: Option<String> = None;

    let mut file_function: Option<GerberFileFunction> = None;
    let mut features: Vec<CopperFeature> = Vec::new();
    let mut outline_segments: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    // Tokenise into extended commands (`%...%`) and normal word commands (`...*`).
    let tokens = tokenize_gerber(input);
    for token in tokens {
        match token {
            GerberToken::Extended(ext) => {
                let s = ext.trim();
                if let Some(rest) = s.strip_prefix("FS") {
                    parse_fs(rest, &mut format)?;
                } else if s.starts_with("MOMM") {
                    unit_scale_m = 1e-3;
                } else if s.starts_with("MOIN") {
                    unit_scale_m = 0.0254;
                } else if s.starts_with("LPD") {
                    polarity = Polarity::Dark;
                } else if s.starts_with("LPC") {
                    polarity = Polarity::Clear;
                } else if let Some(rest) = s.strip_prefix("AM") {
                    if let Some((name, body)) = rest.split_once('*') {
                        macro_names.insert(name.trim().to_owned(), body.to_owned());
                    }
                } else if let Some(rest) = s.strip_prefix("AD") {
                    match parse_ad(rest, unit_scale_m, &macro_names)? {
                        Ok((code, def)) => {
                            apertures.insert(code, (def, pending_aper_role));
                        }
                        Err(reason) => warnings.push(format!(
                            "pads with the aperture '{}' are left out: {reason}",
                            excerpt(rest.trim_end_matches('*'))
                        )),
                    }
                } else if let Some(what) = unsupported_command(s) {
                    if !warnings.iter().any(|w| w == what) {
                        warnings.push(what.to_owned());
                    }
                } else if let Some(rest) = s.strip_prefix("TF.") {
                    if let Some(ff) = parse_file_function(rest) {
                        file_function = Some(ff);
                    }
                } else if let Some(rest) = s.strip_prefix("TA.AperFunction,") {
                    pending_aper_role = parse_aper_role(rest.trim_end_matches('*'));
                } else if let Some(rest) = s.strip_prefix("TO.N,") {
                    let net = rest.trim_end_matches('*').trim();
                    net_attribute = (!net.is_empty()).then(|| unescape(net));
                } else if let Some(rest) = s.strip_prefix("TO.C,") {
                    let c = rest.trim_end_matches('*').trim();
                    current_refdes = (!c.is_empty()).then(|| unescape(c));
                } else if let Some(rest) = s.strip_prefix("TO.P,") {
                    let p = rest.trim_end_matches('*').trim();
                    let mut parts = p.split(',');
                    if let (Some(r), Some(pin)) = (parts.next(), parts.next()) {
                        current_refdes = Some(unescape(r.trim()));
                        current_pin = Some(unescape(pin.trim()));
                    }
                } else if let Some(rest) = s.strip_prefix("TD") {
                    let attr = rest.trim_end_matches('*').trim();
                    if attr.is_empty() {
                        net_attribute = None;
                        current_refdes = None;
                        current_pin = None;
                        pending_aper_role = FeatureRole::Unknown;
                    } else if attr == ".N" {
                        net_attribute = None;
                    } else if attr == ".C" {
                        current_refdes = None;
                    } else if attr == ".P" {
                        current_pin = None;
                    } else if attr == ".AperFunction" {
                        pending_aper_role = FeatureRole::Unknown;
                    }
                }
                // KiCad gives all pads without a net the same one. On inner layers it doesn't say which pin they are,
                // so they get the net of what they are connected to
                current_net = net_attribute.clone().filter(|net| net != "N/C").or_else(|| {
                    net_attribute.as_ref()?;
                    Some(format!("unconnected-({}-Pad{})", current_refdes.as_ref()?, current_pin.as_ref()?))
                });
            }
            GerberToken::Word(word) => {
                let w = word.trim();
                if w.is_empty() || w.starts_with("G04") || w == "M02" || w == "M00" {
                    continue;
                }
                let mut rest = w;
                // Handle leading G-codes (a block can contain e.g. `G01X100Y200D01`).
                while let Some(after_g) = rest.strip_prefix('G') {
                    let digits_len = after_g
                        .bytes()
                        .take_while(|b| b.is_ascii_digit())
                        .count();
                    if digits_len == 0 {
                        break;
                    }
                    let g_num: u32 = after_g[..digits_len].parse().unwrap_or(999);
                    rest = &after_g[digits_len..];
                    match g_num {
                        1 => interp = InterpMode::Linear,
                        2 => interp = InterpMode::CwArc,
                        3 => interp = InterpMode::CcwArc,
                        36 => {
                            in_region = true;
                            region_ring.clear();
                        }
                        37 => {
                            flush_region(
                                &mut region_ring,
                                polarity,
                                &current_net,
                                &current_refdes,
                                &current_pin,
                                &mut features,
                            );
                            in_region = false;
                        }
                        70 => unit_scale_m = 0.0254,
                        71 => unit_scale_m = 1e-3,
                        74 => multi_quadrant = false,
                        75 => multi_quadrant = true,
                        _ => {}
                    }
                }

                // Parse X, Y, I, J, D words.
                let words = parse_xyijd(rest, &format, unit_scale_m)?;
                let (nx, ny, ni, nj, d_code) = (words.x, words.y, words.i, words.j, words.d);
                if let Some(d) = d_code
                    && d >= 10
                {
                    current_d_code = Some(d);
                    continue;
                }

                let next = [
                    match nx {
                        Some(v) if format.incremental => cur[0] + v,
                        Some(v) => v,
                        None => cur[0],
                    },
                    match ny {
                        Some(v) if format.incremental => cur[1] + v,
                        Some(v) => v,
                        None => cur[1],
                    },
                ];
                let d_op = d_code.unwrap_or(if nx.is_some() || ny.is_some() { 1 } else { 0 });

                match d_op {
                    1 => {
                        // Draw / interpolate
                        if in_region {
                            if region_ring.is_empty() {
                                region_ring.push(cur);
                            }
                            if interp == InterpMode::Linear {
                                region_ring.push(next);
                            } else if let Some((c, r, start, sweep)) =
                                resolve_arc(cur, next, ni, nj, interp, multi_quadrant)
                            {
                                let pts = sample_arc_points(c, r, start, sweep);
                                region_ring.extend(pts.into_iter().skip(1));
                            } else {
                                region_ring.push(next);
                            }
                        } else {
                            let (width_m, role) = current_d_code
                                .and_then(|code| apertures.get(&code))
                                .map(|(def, role)| {
                                    let w = aperture_stroke_width(def);
                                    let r = if *role == FeatureRole::Unknown {
                                        FeatureRole::Trace
                                    } else {
                                        *role
                                    };
                                    (w, r)
                                })
                                .unwrap_or((0.15e-3, FeatureRole::Trace));

                            if interp == InterpMode::Linear {
                                if hypot2(next[0] - cur[0], next[1] - cur[1]) > 1e-10 {
                                    outline_segments.push((cur, next));
                                    features.push(CopperFeature {
                                        shape: CopperShape::Segment {
                                            a: cur,
                                            b: next,
                                            width_m,
                                        },
                                        polarity,
                                        net: current_net.clone(),
                                        refdes: current_refdes.clone(),
                                        pin: current_pin.clone(),
                                        role,
                                    });
                                }
                            } else if let Some((c, r, start, sweep)) =
                                resolve_arc(cur, next, ni, nj, interp, multi_quadrant)
                            {
                                let pts = sample_arc_points(c, r, start, sweep);
                                for seg in pts.windows(2) {
                                    outline_segments.push((seg[0], seg[1]));
                                }
                                features.push(CopperFeature {
                                    shape: CopperShape::Arc {
                                        center: c,
                                        radius_m: r,
                                        start_rad: start,
                                        sweep_rad: sweep,
                                        width_m,
                                    },
                                    polarity,
                                    net: current_net.clone(),
                                    refdes: current_refdes.clone(),
                                    pin: current_pin.clone(),
                                    role,
                                });
                            }
                        }
                        cur = next;
                    }
                    2 => {
                        // Move without drawing
                        if in_region && region_ring.len() >= 3 {
                            flush_region(
                                &mut region_ring,
                                polarity,
                                &current_net,
                                &current_refdes,
                                &current_pin,
                                &mut features,
                            );
                        }
                        cur = next;
                        if in_region {
                            region_ring.push(cur);
                        }
                    }
                    3 => {
                        // Flash aperture at `next`
                        cur = next;
                        if let Some((def, aper_role)) =
                            current_d_code.and_then(|code| apertures.get(&code))
                        {
                            let role = if *aper_role == FeatureRole::Unknown {
                                FeatureRole::Pad
                            } else {
                                *aper_role
                            };
                            features.extend(aperture_to_shapes(def, cur).into_iter().map(|shape| CopperFeature {
                                shape,
                                polarity,
                                net: current_net.clone(),
                                refdes: current_refdes.clone(),
                                pin: current_pin.clone(),
                                role,
                            }));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(ParsedGerber {
        file_function,
        features,
        segments: outline_segments,
        warnings,
    })
}

enum GerberToken<'a> {
    Extended(&'a str),
    Word(&'a str),
}

fn tokenize_gerber(input: &str) -> Vec<GerberToken<'_>> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            let start = i + 1;
            i = start;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.push(GerberToken::Extended(&input[start..i]));
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b'*' && bytes[i] != b'%' {
                i += 1;
            }
            out.push(GerberToken::Word(&input[start..i]));
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
            }
        }
    }
    out
}

fn parse_fs(s: &str, fmt: &mut CoordFormat) -> Result<(), PcbImportError> {
    let s = s.trim_end_matches('*');
    let error = || PcbImportError::Unreadable(format!("unreadable coordinate format '%FS{s}%'"));
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match c {
            'L' => fmt.leading_zeros_omitted = true,
            'T' => fmt.leading_zeros_omitted = false,
            'A' => fmt.incremental = false,
            'I' => fmt.incremental = true,
            'X' | 'Y' => {
                let mut digit = || chars.next().and_then(|c| c.to_digit(10)).ok_or_else(error);
                let (int, dec) = (digit()?, digit()?);
                if c == 'X' {
                    (fmt.int_x, fmt.dec_x) = (int, dec);
                } else {
                    (fmt.int_y, fmt.dec_y) = (int, dec);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// What is wrong with the copper after a command that isn't supported.
fn unsupported_command(s: &str) -> Option<&'static str> {
    let s = s.trim_end_matches('*');
    let value = |prefix: &str| s.strip_prefix(prefix).map(str::trim);
    let is_number = |text: &str, expected: f64| text.parse::<f64>().is_ok_and(|v| v == expected);
    if let Some(repeat) = value("SR") {
        let counts = repeat.split(['X', 'Y', 'I', 'J']).skip(1).take(2);
        (!repeat.is_empty() && counts.clone().any(|n| !is_number(n, 1.0)))
            .then_some("copper that is repeated in steps (%SR) is only there once")
    } else if value("AB").is_some_and(|code| !code.is_empty()) {
        Some("blocks of copper (%AB) are not supported, so copper is missing or in the wrong place")
    } else if value("LM").is_some_and(|mirror| mirror != "N") {
        Some("mirrored pads (%LM) are not mirrored")
    } else if value("LR").is_some_and(|degrees| !is_number(degrees, 0.0)) {
        Some("rotated pads (%LR) are not rotated")
    } else if value("LS").is_some_and(|scale| !is_number(scale, 1.0)) {
        Some("scaled pads (%LS) are not scaled")
    } else {
        None
    }
}

/// The number and shape of an aperture, or why its pads can't be made.
fn parse_ad(
    s: &str,
    unit_scale_m: f64,
    macros: &HashMap<String, String>,
) -> Result<Result<(u32, ApertureDef), String>, PcbImportError> {
    let s = s.trim_end_matches('*');
    let error = |what: &str| PcbImportError::Unreadable(format!("{what} in aperture '%AD{s}%'"));
    let Some(rest) = s.strip_prefix('D') else {
        return Ok(Err("it has no number".into()));
    };
    let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    let Ok(code) = rest[..digits].parse::<u32>() else {
        return Ok(Err("it has no number".into()));
    };
    let spec = &rest[digits..];
    let (kind, params_str) = spec.split_once(',').unwrap_or((spec, ""));
    let params: Vec<f64> = params_str
        .split('X')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let value = p.trim().parse::<f64>().ok().filter(|v| v.is_finite());
            value.ok_or_else(|| error("unreadable number"))
        })
        .collect::<Result<_, _>>()?;

    let def = match kind.trim() {
        "C" => ApertureDef::Circle {
            diameter_m: params.first().copied().unwrap_or(0.2) * unit_scale_m,
        },
        "R" => ApertureDef::Rect {
            width_m: params.first().copied().unwrap_or(0.2) * unit_scale_m,
            height_m: params.get(1).copied().unwrap_or(0.2) * unit_scale_m,
        },
        "O" => ApertureDef::Obround {
            width_m: params.first().copied().unwrap_or(0.2) * unit_scale_m,
            height_m: params.get(1).copied().unwrap_or(0.2) * unit_scale_m,
        },
        "P" => {
            let vertices = params.get(1).copied().unwrap_or(6.0).round();
            // The range that the format allows
            if !(3.0..=12.0).contains(&vertices) {
                return Err(error("unsupported number of corners"));
            }
            ApertureDef::RegularPolygon {
                outer_diameter_m: params.first().copied().unwrap_or(0.2) * unit_scale_m,
                vertices: vertices as usize,
                rotation_deg: params.get(2).copied().unwrap_or(0.0),
            }
        }
        name => {
            let Some(body) = macros.get(name) else {
                return Ok(Err("its shape isn't defined".into()));
            };
            match aperture_macro::evaluate(body, &params, unit_scale_m) {
                Ok(shapes) => ApertureDef::Macro { shapes },
                Err(reason) => return Ok(Err(reason)),
            }
        }
    };
    for shape in aperture_to_shapes(&def, [0.0; 2]) {
        if !shape.has_valid_size() {
            return Err(error("negative size"));
        }
        let (min, max) = shape.aabb();
        if [min, max].as_flattened().iter().any(|&v| checked_length(v, "").is_err()) {
            return Err(error("size too large"));
        }
    }
    Ok(Ok((code, def)))
}

fn aperture_stroke_width(def: &ApertureDef) -> f64 {
    match def {
        ApertureDef::Circle { diameter_m } => *diameter_m,
        ApertureDef::Rect { width_m, height_m }
        | ApertureDef::Obround { width_m, height_m } => width_m.min(*height_m),
        ApertureDef::RegularPolygon {
            outer_diameter_m, ..
        } => *outer_diameter_m,
        // The format doesn't allow lines with these
        ApertureDef::Macro { shapes } => shapes
            .iter()
            .map(|shape| {
                let (min, max) = shape.aabb();
                (max[0] - min[0]).min(max[1] - min[1])
            })
            .fold(0.0, f64::max),
    }
}

fn aperture_to_shapes(def: &ApertureDef, center: [f64; 2]) -> Vec<CopperShape> {
    let shape = match def {
        ApertureDef::Circle { diameter_m } => CopperShape::Circle { center, radius_m: 0.5 * diameter_m },
        ApertureDef::Rect { width_m, height_m } => CopperShape::RoundedRect {
            center,
            width_m: *width_m,
            height_m: *height_m,
            corner_radius_m: 0.0,
            rotation_rad: 0.0,
        },
        ApertureDef::Obround { width_m, height_m } => CopperShape::RoundedRect {
            center,
            width_m: *width_m,
            height_m: *height_m,
            corner_radius_m: 0.5 * width_m.min(*height_m),
            rotation_rad: 0.0,
        },
        ApertureDef::RegularPolygon {
            outer_diameter_m,
            vertices,
            rotation_deg,
        } => {
            let r = 0.5 * outer_diameter_m;
            let base = rotation_deg.to_radians();
            let outer = (0..*vertices)
                .map(|k| {
                    let ang = base + TAU * (k as f64 / *vertices as f64);
                    [center[0] + r * ang.cos(), center[1] + r * ang.sin()]
                })
                .collect();
            CopperShape::Polygon { outer, holes: Vec::new() }
        }
        ApertureDef::Macro { shapes } => return shapes.iter().map(|shape| shape.moved_by(center)).collect(),
    };
    vec![shape]
}

/// The layer function that a Gerber file gives, even if the rest of it can't be read.
pub(crate) fn find_file_function(input: &str) -> Option<GerberFileFunction> {
    let (_, rest) = input.split_once("%TF.FileFunction,")?;
    let value = rest.split(['*', '%']).next()?;
    parse_file_function(&format!("FileFunction,{value}"))
}

pub(crate) fn parse_file_function(rest: &str) -> Option<GerberFileFunction> {
    let rest = rest.trim_end_matches('*');
    let body = rest.strip_prefix("FileFunction,")?;
    let parts: Vec<&str> = body.split(',').map(str::trim).collect();
    match parts.first().copied()? {
        "Copper" => {
            let l_num = parts
                .get(1)
                .and_then(|s| s.strip_prefix('L'))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            let side = parts.get(2).copied().unwrap_or("Inr").to_owned();
            Some(GerberFileFunction::Copper {
                layer_num: l_num,
                side,
            })
        }
        "Profile" => Some(GerberFileFunction::Profile),
        "Soldermask" | "SolderMask" => Some(GerberFileFunction::SolderMask {
            side: parts.get(1).copied().unwrap_or("Top").to_owned(),
        }),
        "Plated" => {
            let from = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
            let to = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
            Some(GerberFileFunction::PlatedDrill {
                from_layer: from,
                to_layer: to,
            })
        }
        "NonPlated" => {
            let from = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
            let to = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
            Some(GerberFileFunction::NonPlatedDrill {
                from_layer: from,
                to_layer: to,
            })
        }
        other => Some(GerberFileFunction::Other(other.to_owned())),
    }
}

/// Text of an attribute, where `\u005C` stands for the character with that code. KiCad writes the `/`
/// inside a name as `{slash}`.
fn unescape(text: &str) -> String {
    let text = text.replace("{slash}", "/");
    let mut parts = text.split("\\u");
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let code = part.get(..4).and_then(|hex| u32::from_str_radix(hex, 16).ok());
        match code.and_then(char::from_u32) {
            Some(c) => {
                out.push(c);
                out.push_str(&part[4..]);
            }
            None => {
                out.push_str("\\u");
                out.push_str(part);
            }
        }
    }
    out
}

fn parse_aper_role(s: &str) -> FeatureRole {
    let first = s.split(',').next().unwrap_or("").trim();
    match first {
        "Conductor" | "NonConductor" => FeatureRole::Trace,
        "ViaPad" | "ComponentPad" | "SMDPad" | "BGAPad" | "ConnectorPad" | "HeatsinkPad"
        | "TestPad" | "CastellatedPad" | "FiducialPad" | "WasherPad" => FeatureRole::Pad,
        "AntiPad" | "Thermal" | "Profile" => FeatureRole::Pour,
        _ => FeatureRole::Unknown,
    }
}

#[derive(Default)]
struct WordValues {
    x: Option<f64>,
    y: Option<f64>,
    i: Option<f64>,
    j: Option<f64>,
    d: Option<u32>,
}

fn parse_xyijd(s: &str, fmt: &CoordFormat, unit_scale_m: f64) -> Result<WordValues, PcbImportError> {
    let mut out = WordValues::default();

    // Without this, the byte positions below could be inside a character
    if let Some(c) = s.chars().find(|c| !c.is_ascii()) {
        return Err(PcbImportError::Unreadable(format!("unexpected character '{c}' in '{}'", excerpt(s))));
    }
    let bytes = s.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() {
        let tag = bytes[idx];
        idx += 1;
        let start = idx;
        while idx < bytes.len()
            && (bytes[idx].is_ascii_digit()
                || bytes[idx] == b'+'
                || bytes[idx] == b'-'
                || bytes[idx] == b'.')
        {
            idx += 1;
        }
        let num_str = &s[start..idx];
        if num_str.is_empty() {
            continue;
        }
        let error = || PcbImportError::Unreadable(format!("unreadable number '{num_str}' in '{}'", excerpt(s)));
        let coord = |int_digits, dec_digits| {
            parse_gerber_coord(num_str, int_digits, dec_digits, fmt.leading_zeros_omitted)
                .ok_or_else(error)
                .and_then(|v| checked_length(v * unit_scale_m, num_str))
                .map(Some)
        };
        match tag {
            b'X' => out.x = coord(fmt.int_x, fmt.dec_x)?,
            b'Y' => out.y = coord(fmt.int_y, fmt.dec_y)?,
            b'I' => out.i = coord(fmt.int_x, fmt.dec_x)?,
            b'J' => out.j = coord(fmt.int_y, fmt.dec_y)?,
            b'D' => out.d = Some(num_str.parse::<u32>().map_err(|_| error())?),
            _ => {}
        }
    }
    Ok(out)
}

/// The start of `s`, short enough for a message.
fn excerpt(s: &str) -> String {
    const MAX_CHARS: usize = 40;
    let mut out: String = s.chars().take(MAX_CHARS).collect();
    if s.chars().nth(MAX_CHARS).is_some() {
        out.push('…');
    }
    out
}

fn parse_gerber_coord(s: &str, int_digits: u32, dec_digits: u32, leading_omitted: bool) -> Option<f64> {
    if s.contains('.') {
        return s.parse::<f64>().ok();
    }
    let (neg, digits) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let val = if leading_omitted {
        let raw: f64 = digits.parse().ok()?;
        raw / 10_f64.powi(dec_digits as i32)
    } else {
        let total = (int_digits + dec_digits) as usize;
        let mut padded = digits.to_owned();
        while padded.len() < total {
            padded.push('0');
        }
        let raw: f64 = padded.parse().ok()?;
        raw / 10_f64.powi(dec_digits as i32)
    };
    Some(if neg { -val } else { val })
}

fn resolve_arc(
    start: [f64; 2],
    end: [f64; 2],
    ni: Option<f64>,
    nj: Option<f64>,
    mode: InterpMode,
    multi_quadrant: bool,
) -> Option<([f64; 2], f64, f64, f64)> {
    let i = ni.unwrap_or(0.0);
    let j = nj.unwrap_or(0.0);
    let center = if multi_quadrant {
        [start[0] + i, start[1] + j]
    } else {
        // Single-quadrant: choose sign of (i, j) whose centre is equidistant from start & end.
        let mut best_c = [start[0] + i, start[1] + j];
        let mut best_err = f64::INFINITY;
        for (si, sj) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let c = [start[0] + si * i.abs(), start[1] + sj * j.abs()];
            let r1 = hypot2(start[0] - c[0], start[1] - c[1]);
            let r2 = hypot2(end[0] - c[0], end[1] - c[1]);
            let err = (r1 - r2).abs();
            if err < best_err {
                best_err = err;
                best_c = c;
            }
        }
        best_c
    };
    let r = hypot2(start[0] - center[0], start[1] - center[1]);
    if r <= 1e-12 {
        return None;
    }
    let a0 = (start[1] - center[1]).atan2(start[0] - center[0]);
    let a1 = (end[1] - center[1]).atan2(end[0] - center[0]);
    let mut sweep = a1 - a0;
    match mode {
        InterpMode::CcwArc => {
            while sweep <= 0.0 {
                sweep += TAU;
            }
            if !multi_quadrant && sweep > PI + 1e-6 {
                sweep -= TAU;
            }
        }
        InterpMode::CwArc => {
            while sweep >= 0.0 {
                sweep -= TAU;
            }
            if !multi_quadrant && sweep < -PI - 1e-6 {
                sweep += TAU;
            }
        }
        InterpMode::Linear => return None,
    }
    Some((center, r, a0, sweep))
}

fn flush_region(
    ring: &mut Vec<[f64; 2]>,
    polarity: Polarity,
    net: &Option<String>,
    refdes: &Option<String>,
    pin: &Option<String>,
    features: &mut Vec<CopperFeature>,
) {
    if ring.len() >= 2
        && hypot2(
            ring[0][0] - ring[ring.len() - 1][0],
            ring[0][1] - ring[ring.len() - 1][1],
        ) <= 1e-9
    {
        ring.pop();
    }
    if ring.len() >= 3 {
        let outer = std::mem::take(ring);
        // Tiny G36/G37 regions on a non-GND signal net (e.g. KiCad pad teardrops) are part of
        // the trace rather than a ground pour.
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in &outer {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
        let bbox_area = (max_x - min_x) * (max_y - min_y);
        let is_gnd = net
            .as_deref()
            .is_some_and(|n| n.eq_ignore_ascii_case("GND") || n.to_ascii_uppercase().contains("GND"));
        let role = if !is_gnd && net.is_some() && bbox_area < 2.0e-6 {
            FeatureRole::Trace
        } else {
            FeatureRole::Pour
        };
        features.push(CopperFeature {
            shape: CopperShape::Polygon {
                outer,
                holes: Vec::new(),
            },
            polarity,
            net: net.clone(),
            refdes: refdes.clone(),
            pin: pin.clone(),
            role,
        });
    } else {
        ring.clear();
    }
}

/// How far apart the ends of two lines of an outline can be when they are meant to meet.
const JOIN_M: f64 = 0.05e-3;

/// Joins the lines of an outline end to end. Each ring is given with whether it closes.
fn chain_rings(segments: &[([f64; 2], [f64; 2])]) -> Vec<(Vec<[f64; 2]>, bool)> {
    let distance = |p: [f64; 2], q: [f64; 2]| hypot2(p[0] - q[0], p[1] - q[1]);
    let mut left: Vec<([f64; 2], [f64; 2])> = segments.to_vec();
    let mut rings = Vec::new();
    while let Some((start, mut tip)) = left.pop() {
        let mut ring = vec![start, tip];
        let mut is_closed = false;
        let mut is_turned = false;
        loop {
            // The nearest line, as those of a small arc are shorter than the gap that is allowed
            let ends = left.iter().enumerate().flat_map(|(i, &(a, b))| [(i, a, b), (i, b, a)]);
            let nearest = ends
                .map(|(i, near, far)| (distance(near, tip), i, far))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .filter(|(gap, ..)| *gap <= JOIN_M);
            let to_start = distance(tip, ring[0]);
            if ring.len() > 3 && to_start <= JOIN_M && nearest.is_none_or(|(gap, ..)| to_start <= gap) {
                ring.pop();
                is_closed = true;
                break;
            }
            if let Some((_, i, far)) = nearest {
                left.swap_remove(i);
                ring.push(far);
                tip = far;
            } else if is_turned {
                break;
            } else {
                // It may go on from where it started
                ring.reverse();
                tip = start;
                is_turned = true;
            }
        }
        rings.push((ring, is_closed));
    }
    rings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gerber_x2_trace_pad_and_region_with_clear_antipad() {
        let gbr = r#"
%TF.FileFunction,Copper,L1,Top*%
%FSLAX46Y46*%
%MOMM*%
%TA.AperFunction,Conductor*%
%ADD10C,0.340000*%
%TA.AperFunction,ViaPad*%
%ADD11C,0.600000*%
%TD*%
%LPD*%
%TO.N,SIG1*%
D10*
X0Y0D02*
X10000000Y0D01*
D11*
X10000000Y0D03*
%TD*%
%TO.N,GND*%
G36*
X-2000000Y-2000000D02*
X12000000Y-2000000D01*
X12000000Y2000000D01*
X-2000000Y2000000D01*
X-2000000Y-2000000D01*
G37*
%LPC*%
%ADD12C,1.100000*%
D12*
X10000000Y0D03*
M02*
"#;
        let parsed = parse_gerber(gbr).expect("parse gerber");
        assert_eq!(
            parsed.file_function,
            Some(GerberFileFunction::Copper {
                layer_num: 1,
                side: "Top".into()
            })
        );
        assert_eq!(parsed.features.len(), 4);
        assert_eq!(parsed.features[0].net.as_deref(), Some("SIG1"));
        assert_eq!(parsed.features[0].role, FeatureRole::Trace);
        assert_eq!(parsed.features[1].role, FeatureRole::Pad);
        assert_eq!(parsed.features[2].role, FeatureRole::Pour);
        assert_eq!(parsed.features[3].polarity, Polarity::Clear);
    }
}
