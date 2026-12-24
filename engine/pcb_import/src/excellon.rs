//! Pure-Rust Excellon NC drill file (`.drl` / `.xln`) parser.
//!
//! Supports metric/inch units, KiCad X2 metadata comments (`; #@! TF.FileFunction,...`),
//! explicit-decimal and integer coordinates (TZ/LZ), tool changes, and slots, drilled (`G85`) or routed
//! (`M15`/`M16`).

use std::collections::{BTreeMap, HashMap};

use crate::error::{PcbImportError, checked_length};

/// One drilled hole hit from an Excellon file.
#[derive(Clone, Debug, PartialEq)]
pub struct DrillHit {
    /// The middle of it.
    pub center: [f64; 2],
    pub diameter_m: f64,
    /// For a slot, how far its rounded ends are from the middle: they are at `center` ± this (metres).
    pub slot_half_m: Option<[f64; 2]>,
    /// Whether its tool is for plated holes, in a file that has both kinds.
    pub plated: Option<bool>,
}

/// Output of parsing one Excellon NC drill file.
#[derive(Clone, Debug)]
pub struct ParsedDrillFile {
    /// `Some(true)` for PTH, `Some(false)` for NPTH, `None` when not specified in metadata.
    pub plated: Option<bool>,
    /// Optional 1-based copper layer span `(from_layer, to_layer)` from KiCad X2 comments.
    pub layer_span: Option<(usize, usize)>,
    pub hits: Vec<DrillHit>,
    /// Tools without a size, and how many holes each of them has. These are not in `hits`.
    pub sizeless: Vec<(u32, usize)>,
    pub warnings: Vec<String>,
}

/// Parses an Excellon NC drill file from text.
pub fn parse_excellon(input: &str) -> Result<ParsedDrillFile, PcbImportError> {
    let mut unit_scale_m = 1e-3; // default metric (mm)
    let mut trailing_zeros = true; // default TZ when omitted
    let mut dec_digits: i32 = 3; // mm default 000.000; inch default 00.0000 (4)

    // Diameter, and whether its holes are plated
    let mut tools: HashMap<u32, (f64, Option<bool>)> = HashMap::new();
    let mut tool_plated: Option<bool> = None;
    let mut current_tool: Option<u32> = None;
    let mut plated: Option<bool> = None;
    let mut layer_span: Option<(usize, usize)> = None;
    let mut hits: Vec<DrillHit> = Vec::new();
    let mut sizeless: BTreeMap<u32, usize> = BTreeMap::new();
    let mut warnings: Vec<String> = Vec::new();
    // While routing, positions are where the tool moves to, and it cuts only while it is down
    let mut is_routing = false;
    let mut is_down = false;
    let mut is_arc = false;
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
                let kind = parts.first().copied().unwrap_or_default();
                if matches!(kind, "Plated" | "NonPlated" | "MixedPlating") {
                    plated = is_plated(kind);
                    let layer = |i: usize| parts.get(i).and_then(|s| s.parse().ok());
                    layer_span = layer(1).zip(layer(2)).or(layer_span);
                }
            } else if let Some(idx) = comment.find("TA.AperFunction,") {
                let kind = comment[idx + "TA.AperFunction,".len()..].split(',').next().unwrap_or_default();
                tool_plated = is_plated(kind.trim());
            } else if comment.contains("#@! TD") {
                tool_plated = None;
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
        if upper == "M48" || upper == "%" || upper == "M95" || upper == "M30" || upper == "G90"
            || upper.starts_with("FMAT")
        {
            continue;
        }
        match upper.as_str() {
            "M15" => {
                is_down = true;
                continue;
            }
            "M16" | "M17" => {
                is_down = false;
                continue;
            }
            _ => {}
        }
        if let Some(rest) = upper.strip_prefix('G') {
            let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            match rest[..digits].parse::<u32>() {
                Ok(0) => (is_routing, is_down, is_arc) = (true, false, false),
                Ok(1) => is_arc = false,
                Ok(2 | 3) => is_arc = true,
                Ok(5 | 81) => (is_routing, is_down) = (false, false),
                _ => {}
            }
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
                    let diam = diam_str.parse::<f64>().map_err(|_| {
                        PcbImportError::Unreadable(format!("tool T{tool_id} has no valid diameter"))
                    })?;
                    let diam = checked_length(diam * unit_scale_m, &diam_str)?;
                    tools.insert(tool_id, (diam, tool_plated));
                } else {
                    current_tool = if tool_id == 0 { None } else { Some(tool_id) };
                }
                continue;
            }
        }

        // A hole (`X...Y...`), a slot (`X...Y...G85X...Y...`), or a move of the router
        if upper.contains('X') || upper.contains('Y') {
            let tool = current_tool.and_then(|t| Some((t, *tools.get(&t)?)));
            let Some((tool_id, (diameter_m, plated))) = tool else {
                continue;
            };
            let from = cur;
            let mut position = |text: &str| -> Result<[f64; 2], PcbImportError> {
                let (x, y) = parse_excellon_xy(text, dec_digits, trailing_zeros, unit_scale_m)?;
                cur = [x.unwrap_or(cur[0]), y.unwrap_or(cur[1])];
                Ok(cur)
            };
            let (a, b) = match upper.split_once("G85") {
                Some((first, second)) => (position(first)?, position(second)?),
                None => {
                    let to = position(&upper)?;
                    (if is_routing { from } else { to }, to)
                }
            };
            if is_routing && !is_down {
                continue;
            }
            if is_routing && is_arc {
                let warning = "curved slots are left out";
                if !warnings.iter().any(|w| w == warning) {
                    warnings.push(warning.into());
                }
                continue;
            }
            if diameter_m == 0.0 {
                *sizeless.entry(tool_id).or_default() += 1;
                continue;
            }
            hits.push(DrillHit {
                center: [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])],
                diameter_m,
                slot_half_m: (a != b).then(|| [0.5 * (b[0] - a[0]), 0.5 * (b[1] - a[1])]),
                plated,
            });
        }
    }

    Ok(ParsedDrillFile {
        plated,
        layer_span,
        hits,
        sizeless: sizeless.into_iter().collect(),
        warnings,
    })
}

/// What the first word of a KiCad attribute says about the plating.
fn is_plated(kind: &str) -> Option<bool> {
    match kind {
        "Plated" => Some(true),
        "NonPlated" => Some(false),
        _ => None,
    }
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

    #[test]
    fn a_file_with_both_kinds_of_holes_keeps_them_apart() {
        let drl = "M48\n; #@! TF.FileFunction,MixedPlating,1,4\nMETRIC\n\
            ; #@! TA.AperFunction,Plated,PTH,ViaDrill\nT1C0.3\n\
            ; #@! TA.AperFunction,NonPlated,NPTH,ComponentDrill\nT2C2.5\n; #@! TD\nT3C1.0\n%\n\
            T1\nX1.0Y1.0\nT2\nX2.0Y1.0\nT3\nX3.0Y1.0\nM30\n";
        let parsed = parse_excellon(drl).unwrap();
        assert_eq!((parsed.plated, parsed.layer_span), (None, Some((1, 4))));
        let plated: Vec<_> = parsed.hits.iter().map(|hit| hit.plated).collect();
        assert_eq!(plated, [Some(true), Some(false), None]);
    }

    #[test]
    fn drilled_and_routed_slots_are_the_same() {
        // Both are followed by a round hole
        for slot in ["X1.0Y1.0G85X3.0Y1.0", "G00X1.0Y1.0\nM15\nG01X3.0Y1.0\nM16\nG05"] {
            let drl = format!("M48\nMETRIC\nT1C0.6\n%\nG90\nG05\nT1\n{slot}\nX5.0Y1.0\nM30\n");
            let hits = parse_excellon(&drl).unwrap().hits;
            let [slot, hole] = hits.as_slice() else { panic!("{hits:?}") };
            let half = slot.slot_half_m.expect("a slot");
            let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
            assert!(near(slot.center[0], 2e-3) && near(slot.center[1], 1e-3), "{slot:?}");
            assert!(near(half[0].abs(), 1e-3) && near(half[1], 0.0) && near(slot.diameter_m, 0.6e-3), "{slot:?}");
            assert!(near(hole.center[0], 5e-3) && hole.slot_half_m.is_none(), "{hole:?}");
        }
        let curved = "M48\nMETRIC\nT1C0.6\n%\nT1\nG00X1.0Y1.0\nM15\nG02X3.0Y1.0A1.0\nM16\nG05\nM30\n";
        let parsed = parse_excellon(curved).unwrap();
        assert!(parsed.hits.is_empty() && parsed.warnings.len() == 1);
    }
}
