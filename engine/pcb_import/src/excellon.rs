//! Pure-Rust Excellon NC drill file (`.drl` / `.xln`) parser.
//!
//! Supports metric/inch units, KiCad X2 metadata comments (`; #@! TF.FileFunction,...`),
//! explicit-decimal and integer coordinates (TZ/LZ), tool changes, and `G85` slots.

use std::collections::HashMap;

use crate::error::{PcbImportError, checked_length};

/// One drilled hole hit from an Excellon file.
#[derive(Clone, Debug, PartialEq)]
pub struct DrillHit {
    pub center: [f64; 2],
    pub diameter_m: f64,
}

/// Output of parsing one Excellon NC drill file.
#[derive(Clone, Debug)]
pub struct ParsedDrillFile {
    /// `Some(true)` for PTH, `Some(false)` for NPTH, `None` when not specified in metadata.
    pub plated: Option<bool>,
    /// Optional 1-based copper layer span `(from_layer, to_layer)` from KiCad X2 comments.
    pub layer_span: Option<(usize, usize)>,
    pub hits: Vec<DrillHit>,
}

/// Parses an Excellon NC drill file from text.
pub fn parse_excellon(input: &str) -> Result<ParsedDrillFile, PcbImportError> {
    let mut unit_scale_m = 1e-3; // default metric (mm)
    let mut trailing_zeros = true; // default TZ when omitted
    let mut dec_digits: i32 = 3; // mm default 000.000; inch default 00.0000 (4)

    let mut tools: HashMap<u32, f64> = HashMap::new();
    let mut current_tool: Option<u32> = None;
    let mut plated: Option<bool> = None;
    let mut layer_span: Option<(usize, usize)> = None;
    let mut hits: Vec<DrillHit> = Vec::new();
    let mut cur = [0.0_f64, 0.0_f64];

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        // KiCad embeds X2 attributes in comments: `; #@! TF.FileFunction,Plated,1,4,PTH`
        if let Some(comment) = line.strip_prefix(';') {
            if let Some(idx) = comment.find("TF.FileFunction,") {
                let parts: Vec<&str> = comment[idx + "TF.FileFunction,".len()..]
                    .split(',')
                    .map(str::trim)
                    .collect();
                match parts.first().copied() {
                    Some("Plated") => {
                        plated = Some(true);
                        if let (Some(a), Some(b)) = (
                            parts.get(1).and_then(|s| s.parse().ok()),
                            parts.get(2).and_then(|s| s.parse().ok()),
                        ) {
                            layer_span = Some((a, b));
                        }
                    }
                    Some("NonPlated") => {
                        plated = Some(false);
                        if let (Some(a), Some(b)) = (
                            parts.get(1).and_then(|s| s.parse().ok()),
                            parts.get(2).and_then(|s| s.parse().ok()),
                        ) {
                            layer_span = Some((a, b));
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        let upper = line.to_ascii_uppercase();
        if upper.starts_with("METRIC") {
            unit_scale_m = 1e-3;
            dec_digits = 3;
            if upper.contains("LZ") {
                trailing_zeros = false;
            } else if upper.contains("TZ") {
                trailing_zeros = true;
            }
            if let Some(fmt_part) = upper.split(',').find(|p| p.contains('.'))
                && let Some((_, frac)) = fmt_part.split_once('.')
            {
                dec_digits = frac.len() as i32;
            }
            continue;
        }
        if upper.starts_with("INCH") {
            unit_scale_m = 0.0254;
            dec_digits = 4;
            if upper.contains("LZ") {
                trailing_zeros = false;
            } else if upper.contains("TZ") {
                trailing_zeros = true;
            }
            continue;
        }
        if upper == "M48" || upper == "%" || upper == "M95" || upper == "M30" || upper == "G05"
            || upper == "G90" || upper.starts_with("FMAT")
        {
            continue;
        }

        // Tool definition: `T1C0.300` or `T01F00S00C0.3`
        if let Some(rest) = upper.strip_prefix('T') {
            let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits > 0
                && let Ok(tool_id) = rest[..digits].parse::<u32>()
            {
                let after = &rest[digits..];
                if let Some(c_pos) = after.find('C') {
                    let diam_str: String = after[c_pos + 1..]
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '.')
                        .collect();
                    let diam = diam_str.parse::<f64>().ok().filter(|&d| d > 0.0).ok_or_else(|| {
                        PcbImportError::Unreadable(format!("tool T{tool_id} has no valid diameter"))
                    })?;
                    tools.insert(tool_id, checked_length(diam * unit_scale_m, &diam_str)?);
                } else {
                    current_tool = if tool_id == 0 { None } else { Some(tool_id) };
                }
                continue;
            }
        }

        // Drill hit or routed slot (`X...Y...` or `X...Y...G85X...Y...`)
        if upper.contains('X') || upper.contains('Y') {
            let Some(diam) = current_tool.and_then(|t| tools.get(&t).copied()) else {
                continue;
            };
            let (first_part, slot_part) = upper
                .split_once("G85")
                .map_or((upper.as_str(), None), |(a, b)| (a, Some(b)));
            let (x1, y1) = parse_excellon_xy(first_part, dec_digits, trailing_zeros, unit_scale_m)?;
            let p1 = [x1.unwrap_or(cur[0]), y1.unwrap_or(cur[1])];
            cur = p1;
            if let Some(second) = slot_part {
                let (x2, y2) = parse_excellon_xy(second, dec_digits, trailing_zeros, unit_scale_m)?;
                let p2 = [x2.unwrap_or(cur[0]), y2.unwrap_or(cur[1])];
                cur = p2;
                hits.push(DrillHit {
                    center: [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])],
                    diameter_m: diam,
                });
            } else {
                hits.push(DrillHit {
                    center: p1,
                    diameter_m: diam,
                });
            }
        }
    }

    Ok(ParsedDrillFile {
        plated,
        layer_span,
        hits,
    })
}

fn parse_excellon_xy(
    s: &str,
    dec_digits: i32,
    trailing_zeros: bool,
    unit_scale_m: f64,
) -> Result<(Option<f64>, Option<f64>), PcbImportError> {
    let mut x = None;
    let mut y = None;
    // Without this, the byte positions below could be inside a character
    if let Some(c) = s.chars().find(|c| !c.is_ascii()) {
        return Err(PcbImportError::Unreadable(format!("unexpected character '{c}' in a drill position")));
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let tag = bytes[i];
        if tag != b'X' && tag != b'Y' {
            i += 1;
            continue;
        }
        i += 1;
        let start = i;
        while i < bytes.len()
            && (bytes[i].is_ascii_digit()
                || bytes[i] == b'+'
                || bytes[i] == b'-'
                || bytes[i] == b'.')
        {
            i += 1;
        }
        let num = &s[start..i];
        if num.is_empty() {
            continue;
        }
        let val = if num.contains('.') {
            num.parse::<f64>().ok()
        } else if trailing_zeros {
            num.parse::<f64>()
                .ok()
                .map(|v| v / 10_f64.powi(dec_digits))
        } else {
            // LZ: pad trailing zeros to 6 digits (3.3 mm or 2.4 inch)
            let (neg, digits) = num
                .strip_prefix('-')
                .map_or((false, num.trim_start_matches('+')), |r| (true, r));
            let mut padded = digits.to_owned();
            while padded.len() < 6 {
                padded.push('0');
            }
            padded.parse::<f64>().ok().map(|v| {
                let s = v / 10_f64.powi(dec_digits);
                if neg { -s } else { s }
            })
        };
        let val = val.ok_or_else(|| {
            PcbImportError::Unreadable(format!("unreadable number '{num}' in a drill position"))
        })?;
        let val = checked_length(val * unit_scale_m, num)?;
        if tag == b'X' {
            x = Some(val);
        } else {
            y = Some(val);
        }
    }
    Ok((x, y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_kicad_metric_excellon_with_x2_comment() {
        let drl = r#"
M48
; #@! TF.FileFunction,Plated,1,4,PTH
FMAT,2
METRIC
T1C0.300
T2C0.250
%
G90
G05
T1
X12.000Y2.000
X12.000Y2.850
T2
X10.000Y0.400
M30
"#;
        let parsed = parse_excellon(drl).expect("parse excellon");
        assert_eq!(parsed.plated, Some(true));
        assert_eq!(parsed.layer_span, Some((1, 4)));
        assert_eq!(parsed.hits.len(), 3);
        assert!((parsed.hits[0].diameter_m - 0.30e-3).abs() < 1e-9);
        assert!((parsed.hits[0].center[0] - 12e-3).abs() < 1e-9);
        assert!((parsed.hits[2].diameter_m - 0.25e-3).abs() < 1e-9);
    }
}
