//! Pure-Rust Gerber RS-274X / X2 parser into [`CopperFeature`]s.
//!
//! Supports:
//! - Format specifications (`%FSLA...*%` / `%FSTA...*%`, absolute & incremental),
//! - Units (`%MOMM*%`, `%MOIN*%`),
//! - Polarity (`%LPD*%`, `%LPC*%`),
//! - Standard apertures (`C`, `R`, `O`, `P`) and KiCad `RoundRect` / macro fallbacks (`%AM...*%`),
//! - Linear (`G01`) and circular arc (`G02`/`G03`, `G74`/`G75`) interpolation,
//! - Polygon region fills (`G36`/`G37`),
//! - Gerber X2 file (`%TF.FileFunction*%`), aperture (`%TA.AperFunction*%`), and object
//!   (`%TO.N*%`, `%TO.C*%`, `%TO.P*%`, `%TD*%`) attributes.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

use crate::{
    error::{PcbImportError, checked_length},
    geometry::{CopperFeature, CopperShape, FeatureRole, Polarity, hypot2, sample_arc_points},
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
    /// The polygon that the lines and arcs of this file make, for a file that holds the board outline.
    pub fn outline(&self) -> Vec<[f64; 2]> {
        chain_outline_polygon(&self.segments)
    }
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
    RoundedRect {
        width_m: f64,
        height_m: f64,
        corner_radius_m: f64,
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
                    if let Some((code, def)) = parse_ad(rest, unit_scale_m, &macro_names)? {
                        apertures.insert(code, (def, pending_aper_role));
                    } else {
                        warnings.push(format!("unsupported aperture definition: %{s}%"));
                    }
                } else if let Some(rest) = s.strip_prefix("TF.") {
                    if let Some(ff) = parse_file_function(rest) {
                        file_function = Some(ff);
                    }
                } else if let Some(rest) = s.strip_prefix("TA.AperFunction,") {
                    pending_aper_role = parse_aper_role(rest.trim_end_matches('*'));
                } else if let Some(rest) = s.strip_prefix("TO.N,") {
                    let net = rest.trim_end_matches('*').trim();
                    current_net = (!net.is_empty()).then(|| unescape(net));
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
                        current_net = None;
                        current_refdes = None;
                        current_pin = None;
                        pending_aper_role = FeatureRole::Unknown;
                    } else if attr == ".N" {
                        current_net = None;
                    } else if attr == ".C" {
                        current_refdes = None;
                    } else if attr == ".P" {
                        current_pin = None;
                    } else if attr == ".AperFunction" {
                        pending_aper_role = FeatureRole::Unknown;
                    }
                }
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
                            features.push(CopperFeature {
                                shape: aperture_to_shape(def, cur),
                                polarity,
                                net: current_net.clone(),
                                refdes: current_refdes.clone(),
                                pin: current_pin.clone(),
                                role,
                            });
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

fn parse_ad(
    s: &str,
    unit_scale_m: f64,
    macros: &HashMap<String, String>,
) -> Result<Option<(u32, ApertureDef)>, PcbImportError> {
    let s = s.trim_end_matches('*');
    let error = |what: &str| PcbImportError::Unreadable(format!("{what} in aperture '%AD{s}%'"));
    let Some(rest) = s.strip_prefix('D') else {
        return Ok(None);
    };
    let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    let Ok(code) = rest[..digits].parse::<u32>() else {
        return Ok(None);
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
        name if name.starts_with("RoundRect") || macros.contains_key(name) => {
            // KiCad exports rounded-rectangle pads via `%AMRoundRect...*` with parameters
            // `(corner_radius, x1, y1, x2, y2, ...)` or bounding extents.
            if params.len() >= 3 && name.starts_with("RoundRect") {
                let r = params[0] * unit_scale_m;
                let xs = params[1..].iter().step_by(2).copied();
                let ys = params[2..].iter().step_by(2).copied();
                let (min_x, max_x) = xs.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                    (a.min(v), b.max(v))
                });
                let (min_y, max_y) = ys.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                    (a.min(v), b.max(v))
                });
                let w = ((max_x - min_x) * unit_scale_m + 2.0 * r).max(2.0 * r);
                let h = ((max_y - min_y) * unit_scale_m + 2.0 * r).max(2.0 * r);
                ApertureDef::RoundedRect {
                    width_m: w,
                    height_m: h,
                    corner_radius_m: r,
                }
            } else {
                // Fallback for generic aperture macros: bounding circle from first positive param.
                let d = params
                    .iter()
                    .copied()
                    .find(|&v| v > 0.0)
                    .unwrap_or(0.2)
                    * unit_scale_m;
                ApertureDef::Circle { diameter_m: d }
            }
        }
        _ => return Ok(None),
    };
    let sizes = match def {
        ApertureDef::Circle { diameter_m } => [diameter_m, 0.0, 0.0],
        ApertureDef::Rect { width_m, height_m } | ApertureDef::Obround { width_m, height_m } => {
            [width_m, height_m, 0.0]
        }
        ApertureDef::RoundedRect { width_m, height_m, corner_radius_m } => {
            [width_m, height_m, corner_radius_m]
        }
        ApertureDef::RegularPolygon { outer_diameter_m, .. } => [outer_diameter_m, 0.0, 0.0],
    };
    for size in sizes {
        if checked_length(size, "").is_err() {
            return Err(error("size too large"));
        }
        if size < 0.0 {
            return Err(error("negative size"));
        }
    }
    Ok(Some((code, def)))
}

fn aperture_stroke_width(def: &ApertureDef) -> f64 {
    match def {
        ApertureDef::Circle { diameter_m } => *diameter_m,
        ApertureDef::Rect { width_m, height_m }
        | ApertureDef::Obround { width_m, height_m }
        | ApertureDef::RoundedRect {
            width_m, height_m, ..
        } => width_m.min(*height_m),
        ApertureDef::RegularPolygon {
            outer_diameter_m, ..
        } => *outer_diameter_m,
    }
}

fn aperture_to_shape(def: &ApertureDef, center: [f64; 2]) -> CopperShape {
    match def {
        ApertureDef::Circle { diameter_m } => CopperShape::Circle {
            center,
            radius_m: 0.5 * diameter_m,
        },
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
        ApertureDef::RoundedRect {
            width_m,
            height_m,
            corner_radius_m,
        } => CopperShape::RoundedRect {
            center,
            width_m: *width_m,
            height_m: *height_m,
            corner_radius_m: *corner_radius_m,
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
            CopperShape::Polygon {
                outer,
                holes: Vec::new(),
            }
        }
    }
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

fn chain_outline_polygon(segments: &[([f64; 2], [f64; 2])]) -> Vec<[f64; 2]> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut used = vec![false; segments.len()];
    let mut poly = vec![segments[0].0, segments[0].1];
    used[0] = true;
    let tol = 0.05e-3;
    for _ in 1..segments.len() {
        let tip = *poly.last().unwrap();
        let mut found = None;
        for (idx, &(a, b)) in segments.iter().enumerate() {
            if used[idx] {
                continue;
            }
            if hypot2(a[0] - tip[0], a[1] - tip[1]) <= tol {
                found = Some((idx, b));
                break;
            }
            if hypot2(b[0] - tip[0], b[1] - tip[1]) <= tol {
                found = Some((idx, a));
                break;
            }
        }
        match found {
            Some((idx, next)) => {
                used[idx] = true;
                poly.push(next);
            }
            None => break,
        }
    }
    if poly.len() >= 2
        && hypot2(
            poly[0][0] - poly[poly.len() - 1][0],
            poly[0][1] - poly[poly.len() - 1][1],
        ) <= tol
    {
        poly.pop();
    }
    poly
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
