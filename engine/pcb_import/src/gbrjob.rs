//! Ucamco `.gbrjob` parser and multi-file Gerber + Excellon bundle loader into [`PcbBoard`].
//!
//! Works both from an in-memory file map ([`load_gerber_bundle`], WASM-safe and test-friendly)
//! and from a directory on disk ([`load_gerber_dir`]).

use std::collections::HashMap;
use std::path::Path;

use pcb_stackup::{CopperContent, DielectricKind, PcbStackup, StackupLayer, StackupLayerKind};
use serde::{Deserialize, Deserializer};

use crate::{
    board::{CopperLayer, DrillHole, PcbBoard, SourceFileInfo},
    connectivity::infer_missing_nets,
    error::PcbImportError,
    excellon::parse_excellon,
    gerber::{GerberFileFunction, parse_gerber},
};

/// Minimal subset of the Ucamco Gerber Job File (`.gbrjob`) JSON schema needed for stackup and
/// layer-file mapping.
#[derive(Clone, Debug, Deserialize)]
struct GbrJobFile {
    #[serde(rename = "GeneralSpecs", default)]
    general_specs: Option<GbrJobGeneralSpecs>,
    #[serde(rename = "FilesAttributes", default)]
    files_attributes: Vec<GbrJobFileAttr>,
    #[serde(rename = "MaterialStackup", default)]
    material_stackup: Vec<GbrJobMaterialLayer>,
}

#[derive(Clone, Debug, Deserialize)]
struct GbrJobGeneralSpecs {
    #[serde(rename = "ProjectId", default)]
    project_id: Option<GbrJobProjectId>,
}

#[derive(Clone, Debug, Deserialize)]
struct GbrJobProjectId {
    #[serde(rename = "Name", default)]
    name: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct GbrJobFileAttr {
    #[serde(rename = "Path")]
    path: String,
    #[serde(rename = "FileFunction", default)]
    file_function: Option<String>,
}

/// Deserialises a JSON number OR a quoted numeric string (KiCad `.gbrjob` writes
/// `"DielectricConstant": "4.5"` as a string).
fn deserialize_opt_f64<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum NumOrStr {
        Num(f64),
        Str(String),
    }
    let opt = Option::<NumOrStr>::deserialize(deserializer)?;
    Ok(match opt {
        Some(NumOrStr::Num(v)) => Some(v),
        Some(NumOrStr::Str(s)) => s.trim().parse::<f64>().ok(),
        None => None,
    })
}

#[derive(Clone, Debug, Deserialize)]
struct GbrJobMaterialLayer {
    #[serde(rename = "Type")]
    layer_type: String,
    #[serde(rename = "Name", default)]
    name: Option<String>,
    #[serde(rename = "Thickness", default, deserialize_with = "deserialize_opt_f64")]
    thickness_mm: Option<f64>,
    #[serde(rename = "Material", default)]
    material: Option<String>,
    #[serde(
        rename = "DielectricConstant",
        default,
        deserialize_with = "deserialize_opt_f64"
    )]
    dielectric_constant: Option<f64>,
}

/// Parsed contents of a Ucamco `.gbrjob` file.
#[derive(Clone, Debug)]
pub struct ParsedGbrJob {
    pub project_name: Option<String>,
    pub stackup: Option<PcbStackup>,
    pub file_functions: HashMap<String, String>,
}

/// Parses a Ucamco `.gbrjob` JSON document into [`ParsedGbrJob`].
pub fn parse_gbrjob(json: &str) -> Result<ParsedGbrJob, PcbImportError> {
    let job: GbrJobFile = serde_json::from_str(json)?;
    let project_name = job
        .general_specs
        .and_then(|g| g.project_id)
        .and_then(|p| p.name);

    let mut file_map = HashMap::new();
    for attr in job.files_attributes {
        if let Some(ff) = attr.file_function {
            file_map.insert(attr.path.to_ascii_lowercase(), ff);
        }
    }

    let mut stack_layers: Vec<StackupLayer> = Vec::new();
    let copper_count = job
        .material_stackup
        .iter()
        .filter(|m| m.layer_type.eq_ignore_ascii_case("Copper"))
        .count();
    let mut cu_idx = 0usize;

    for m in &job.material_stackup {
        let ty = m.layer_type.to_ascii_lowercase();
        let name = m
            .name
            .clone()
            .unwrap_or_else(|| m.layer_type.clone());
        match ty.as_str() {
            "copper" => {
                cu_idx += 1;
                let t_m = m.thickness_mm.unwrap_or(0.035) * 1e-3;
                // Surface layers default to Signal; inner layers default to Ground plane unless
                // overridden (can be adjusted in PcbStackup later).
                let is_surface = cu_idx == 1 || cu_idx == copper_count;
                let layer = if is_surface {
                    StackupLayer::signal(name, t_m)
                } else {
                    StackupLayer::plane(name, t_m)
                };
                stack_layers.push(layer);
            }
            "dielectric" => {
                let t_m = m.thickness_mm.unwrap_or(0.2) * 1e-3;
                let er = m.dielectric_constant.unwrap_or(4.4) as f32;
                let mat = m.material.clone().unwrap_or_else(|| "FR-4".into());
                stack_layers.push(StackupLayer::dielectric(
                    name,
                    mat,
                    t_m,
                    er,
                    DielectricKind::Dielectric,
                ));
            }
            "soldermask" | "solder mask" => {
                if let Some(t_mm) = m.thickness_mm
                    && t_mm > 0.0
                {
                    let er = m.dielectric_constant.unwrap_or(3.5) as f32;
                    stack_layers.push(StackupLayer::dielectric(
                        name,
                        "Solder Mask",
                        t_mm * 1e-3,
                        er,
                        DielectricKind::SolderMask,
                    ));
                }
            }
            _ => {}
        }
    }

    let stackup = (!stack_layers.is_empty()).then_some(PcbStackup {
        layers: stack_layers,
    });
    Ok(ParsedGbrJob {
        project_name,
        stackup,
        file_functions: file_map,
    })
}

/// Loads a complete [`PcbBoard`] from an in-memory slice of `(filename, text_contents)` pairs
/// (Gerber copper/profile files, Excellon `.drl`/`.xln` files, and optional `.gbrjob` JSON).
///
/// Works identically on native, WASM, and Python without requiring disk access.
pub fn load_gerber_bundle(
    files: &[(&str, &str)],
    stackup_override: Option<PcbStackup>,
) -> Result<PcbBoard, PcbImportError> {
    let mut board_name = "imported_gerber_board".to_owned();
    let mut job_stackup: Option<PcbStackup> = None;
    let mut job_file_funcs: HashMap<String, String> = HashMap::new();
    let mut source_files: Vec<SourceFileInfo> = Vec::new();
    let mut import_warnings: Vec<String> = Vec::new();

    // 1. Parse `.gbrjob` if present.
    for &(fname, content) in files {
        if fname.to_ascii_lowercase().ends_with(".gbrjob") {
            let parsed_job = parse_gbrjob(content)?;
            if let Some(n) = parsed_job.project_name {
                board_name = n;
            }
            let n_layers = parsed_job.stackup.as_ref().map_or(0, |s| s.layers.len());
            source_files.push(SourceFileInfo {
                filename: fname.to_owned(),
                role: "Job Stackup (.gbrjob)".into(),
                item_count: n_layers,
            });
            job_stackup = parsed_job.stackup;
            job_file_funcs = parsed_job.file_functions;
            break;
        }
    }

    // 2. Parse all Gerber & Excellon files.
    let mut parsed_copper: Vec<(usize, String, Vec<crate::geometry::CopperFeature>)> = Vec::new();
    let mut outline: Vec<[f64; 2]> = Vec::new();
    let mut drill_files: Vec<(String, crate::excellon::ParsedDrillFile)> = Vec::new();

    for &(fname, content) in files {
        let lower = fname.to_ascii_lowercase();
        let base = Path::new(fname)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(fname)
            .to_ascii_lowercase();
        if lower.ends_with(".gbrjob") || lower.ends_with(".json") {
            continue;
        }
        if lower.ends_with(".drl") || lower.ends_with(".xln") || lower.ends_with(".exc") {
            let parsed = parse_excellon(content)?;
            let is_pth = parsed.plated.unwrap_or_else(|| !base.contains("npth"));
            let span_str = parsed
                .layer_span
                .map_or(String::new(), |(a, b)| format!(" (L{a}..L{b})"));
            source_files.push(SourceFileInfo {
                filename: fname.to_owned(),
                role: format!("{}{span_str}", if is_pth { "PTH Drill" } else { "NPTH Drill" }),
                item_count: parsed.hits.len(),
            });
            drill_files.push((base, parsed));
            continue;
        }
        let parsed = parse_gerber(content)?;
        for w in &parsed.warnings {
            import_warnings.push(format!("{fname}: {w}"));
        }
        let ff = parsed
            .file_function
            .clone()
            .or_else(|| job_file_funcs.get(&base).and_then(|s| classify_ff_str(s)))
            .or_else(|| classify_filename(&base));

        match ff {
            Some(GerberFileFunction::Copper { layer_num, side }) => {
                let layer_name = copper_layer_name(layer_num, &base);
                source_files.push(SourceFileInfo {
                    filename: fname.to_owned(),
                    role: format!("Copper {layer_name} (L{layer_num}, {side})"),
                    item_count: parsed.features.len(),
                });
                parsed_copper.push((layer_num, layer_name, parsed.features));
            }
            Some(GerberFileFunction::Profile) if !parsed.outline.is_empty() => {
                source_files.push(SourceFileInfo {
                    filename: fname.to_owned(),
                    role: "Board Outline (Profile)".into(),
                    item_count: parsed.outline.len(),
                });
                outline = parsed.outline;
            }
            Some(other) => {
                source_files.push(SourceFileInfo {
                    filename: fname.to_owned(),
                    role: format!("Ignored ({other:?})"),
                    item_count: parsed.features.len(),
                });
            }
            None => {
                import_warnings.push(format!("{fname}: unrecognised Gerber layer function"));
            }
        }
    }

    if parsed_copper.is_empty() {
        return Err(PcbImportError::InvalidBoard(
            "no copper Gerber layers found in bundle".into(),
        ));
    }
    parsed_copper.sort_by_key(|(num, _, _)| *num);

    // 3. Resolve stackup (explicit override > .gbrjob > default 2/4-layer stackup).
    let mut stackup = stackup_override
        .or(job_stackup)
        .unwrap_or_else(|| default_stackup_for_copper_count(parsed_copper.len()));

    let copper_rows: Vec<usize> = stackup
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.is_copper().then_some(i))
        .collect();
    if copper_rows.len() < parsed_copper.len() {
        return Err(PcbImportError::InvalidBoard(format!(
            "stackup has {} copper rows but bundle contains {} copper Gerber files",
            copper_rows.len(),
            parsed_copper.len()
        )));
    }

    let layers: Vec<CopperLayer> = parsed_copper
        .into_iter()
        .enumerate()
        .map(|(idx, (_, name, features))| {
            let row = copper_rows[idx];
            // Refine stackup copper content from the actual Gerber features (e.g. a 2-layer
            // coplanar board has both signal traces and GND pours on F.Cu and B.Cu).
            let has_trace = features
                .iter()
                .any(|f| f.role == crate::geometry::FeatureRole::Trace);
            let has_pour = features
                .iter()
                .any(|f| f.role == crate::geometry::FeatureRole::Pour);
            if let StackupLayerKind::Copper { content, .. } = &mut stackup.layers[row].kind {
                *content = match (has_trace, has_pour) {
                    (true, true) => CopperContent::SIGNAL_AND_GROUND,
                    (true, false) => CopperContent::SIGNAL,
                    (false, true) => CopperContent::GROUND,
                    (false, false) => *content,
                };
            }
            CopperLayer {
                name,
                stackup_row: row,
                features,
            }
        })
        .collect();

    // 4. Map drill hits onto copper stackup rows.
    let top_row = *copper_rows.first().unwrap();
    let bot_row = *copper_rows.last().unwrap();
    let mut drills = Vec::new();
    for (fname, df) in drill_files {
        let plated = df.plated.unwrap_or_else(|| !fname.contains("npth"));
        let (start_layer, end_layer) = match df.layer_span {
            Some((a, b)) => {
                let sa = copper_rows.get(a.saturating_sub(1)).copied().unwrap_or(top_row);
                let sb = copper_rows.get(b.saturating_sub(1)).copied().unwrap_or(bot_row);
                (sa.min(sb), sa.max(sb))
            }
            None => (top_row, bot_row),
        };
        for hit in df.hits {
            drills.push(DrillHole {
                center: hit.center,
                drill_diameter_m: hit.diameter_m,
                pad_diameter_m: None,
                plated,
                start_layer,
                end_layer,
                backdrill_to_layer: None,
                net: None,
            });
        }
    }

    let mut board = PcbBoard {
        name: board_name,
        stackup,
        outline,
        layers,
        drills,
        ports: Vec::new(),
        origin_offset_m: [0.0, 0.0],
        source_files,
        import_warnings,
    };
    infer_missing_nets(&mut board);
    board.validate()?;
    Ok(board)
}

/// Loads all Gerber, Excellon, and `.gbrjob` files from a directory on disk into a [`PcbBoard`].
pub fn load_gerber_dir(
    dir: &Path,
    stackup_override: Option<PcbStackup>,
) -> Result<PcbBoard, PcbImportError> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| PcbImportError::InvalidBoard(format!("failed to read {}: {e}", dir.display())))?;
    let mut owned: Vec<(String, String)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let is_supported = lower.ends_with(".gbr")
            || lower.ends_with(".gbrjob")
            || lower.ends_with(".drl")
            || lower.ends_with(".xln")
            || lower.ends_with(".gtl")
            || lower.ends_with(".gbl")
            || lower.ends_with(".gko")
            || lower.ends_with(".gm1")
            || (lower.contains(".g")
                && lower
                    .rsplit_once('.')
                    .is_some_and(|(_, ext)| ext.starts_with('g') && ext.len() <= 3));
        if !is_supported {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(&path) {
            owned.push((name.to_owned(), text));
        }
    }
    let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    load_gerber_bundle(&refs, stackup_override)
}

fn classify_ff_str(s: &str) -> Option<GerberFileFunction> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    match parts.first().copied()? {
        "Copper" => {
            let layer_num = parts
                .get(1)
                .and_then(|p| p.strip_prefix('L'))
                .and_then(|p| p.parse().ok())
                .unwrap_or(1);
            let side = parts.get(2).copied().unwrap_or("Inr").to_owned();
            Some(GerberFileFunction::Copper { layer_num, side })
        }
        "Profile" => Some(GerberFileFunction::Profile),
        _ => None,
    }
}

fn classify_filename(lower: &str) -> Option<GerberFileFunction> {
    if lower.contains("edge_cuts") || lower.ends_with(".gko") || lower.ends_with(".gm1") {
        return Some(GerberFileFunction::Profile);
    }
    if lower.contains("f_cu") || lower.contains("f.cu") || lower.ends_with(".gtl") {
        return Some(GerberFileFunction::Copper {
            layer_num: 1,
            side: "Top".into(),
        });
    }
    if lower.contains("b_cu") || lower.contains("b.cu") || lower.ends_with(".gbl") {
        return Some(GerberFileFunction::Copper {
            layer_num: 99,
            side: "Bot".into(),
        });
    }
    // Inner layers: `in1_cu`, `in2_cu`, `.g1`, `.g2`, `.gl2`, etc.
    for k in 1..=16usize {
        if lower.contains(&format!("in{k}_cu"))
            || lower.contains(&format!("in{k}.cu"))
            || lower.ends_with(&format!(".g{k}"))
            || lower.ends_with(&format!(".g{}l", k + 1))
        {
            return Some(GerberFileFunction::Copper {
                layer_num: k + 1,
                side: "Inr".into(),
            });
        }
    }
    None
}

fn copper_layer_name(layer_num: usize, lower_filename: &str) -> String {
    if lower_filename.contains("f_cu") || lower_filename.ends_with(".gtl") {
        "F.Cu".into()
    } else if lower_filename.contains("b_cu") || lower_filename.ends_with(".gbl") {
        "B.Cu".into()
    } else {
        format!("L{layer_num}")
    }
}

fn default_stackup_for_copper_count(n_copper: usize) -> PcbStackup {
    if n_copper <= 2 {
        PcbStackup::microstrip_2layer(0.8e-3, 4.4, 35e-6, None)
    } else {
        PcbStackup::standard_4layer(0.2e-3, 4.4, 1.2e-3, 4.4, 35e-6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CrossSectionConfig, analyze_trace_single_ended};

    fn synthetic_4layer_gerber_bundle(include_x2_nets: bool) -> Vec<(&'static str, String)> {
        let gbrjob = r#"{
  "GeneralSpecs": { "ProjectId": { "Name": "kicad_4layer_via_test" } },
  "FilesAttributes": [
    { "Path": "board-F_Cu.gbr", "FileFunction": "Copper,L1,Top" },
    { "Path": "board-In1_Cu.gbr", "FileFunction": "Copper,L2,Inr" },
    { "Path": "board-In2_Cu.gbr", "FileFunction": "Copper,L3,Inr" },
    { "Path": "board-B_Cu.gbr", "FileFunction": "Copper,L4,Bot" },
    { "Path": "board-Edge_Cuts.gbr", "FileFunction": "Profile" }
  ],
  "MaterialStackup": [
    { "Type": "Copper", "Name": "F.Cu", "Thickness": 0.035 },
    { "Type": "Dielectric", "Name": "Prepreg 1", "Thickness": 0.2, "Material": "FR-4", "DielectricConstant": 4.4 },
    { "Type": "Copper", "Name": "In1.Cu", "Thickness": 0.035 },
    { "Type": "Dielectric", "Name": "Core", "Thickness": 1.2, "Material": "FR-4", "DielectricConstant": 4.4 },
    { "Type": "Copper", "Name": "In2.Cu", "Thickness": 0.035 },
    { "Type": "Dielectric", "Name": "Prepreg 2", "Thickness": 0.2, "Material": "FR-4", "DielectricConstant": 4.4 },
    { "Type": "Copper", "Name": "B.Cu", "Thickness": 0.035 }
  ]
}"#;
        let sig_attr = if include_x2_nets { "%TO.N,SIG_NET*%\n" } else { "" };
        let gnd_attr = if include_x2_nets { "%TO.N,GND*%\n" } else { "" };
        let clear_attr = if include_x2_nets { "%TD*%\n" } else { "" };

        let f_cu = format!(
            "%TF.FileFunction,Copper,L1,Top*%\n%FSLAX46Y46*%\n%MOMM*%\n%ADD10C,0.340000*%\n%ADD11C,0.600000*%\n%LPD*%\n{sig_attr}D10*\nX0Y0D02*\nX10000000Y0D01*\nD11*\nX10000000Y0D03*\n{clear_attr}M02*\n"
        );
        let plane = |l_num: usize| {
            format!(
                "%TF.FileFunction,Copper,L{l_num},Inr*%\n%FSLAX46Y46*%\n%MOMM*%\n%LPD*%\n{gnd_attr}G36*\nX-4000000Y-4000000D02*\nX22000000Y-4000000D01*\nX22000000Y4000000D01*\nX-4000000Y4000000D01*\nX-4000000Y-4000000D01*\nG37*\n{clear_attr}%LPC*%\n%ADD12C,1.100000*%\nD12*\nX10000000Y0D03*\nM02*\n"
            )
        };
        let b_cu = format!(
            "%TF.FileFunction,Copper,L4,Bot*%\n%FSLAX46Y46*%\n%MOMM*%\n%ADD10C,0.340000*%\n%ADD11C,0.600000*%\n%LPD*%\n{sig_attr}D11*\nX10000000Y0D03*\nD10*\nX10000000Y0D02*\nX18000000Y0D01*\n{clear_attr}M02*\n"
        );
        let edge = "%TF.FileFunction,Profile,NP*%\n%FSLAX46Y46*%\n%MOMM*%\n%ADD10C,0.100000*%\nD10*\nX-4000000Y-4000000D02*\nX22000000Y-4000000D01*\nX22000000Y4000000D01*\nX-4000000Y4000000D01*\nX-4000000Y-4000000D01*\nM02*\n".to_owned();
        let drl = "M48\n; #@! TF.FileFunction,Plated,1,4,PTH\nMETRIC\nT1C0.300\n%\nT1\nX10.000Y0.000\nX10.000Y0.850\nX10.000Y-0.850\nM30\n".to_owned();

        vec![
            ("board-job.gbrjob", gbrjob.to_owned()),
            ("board-F_Cu.gbr", f_cu),
            ("board-In1_Cu.gbr", plane(2)),
            ("board-In2_Cu.gbr", plane(3)),
            ("board-B_Cu.gbr", b_cu),
            ("board-Edge_Cuts.gbr", edge),
            ("board-PTH.drl", drl),
        ]
    }

    #[test]
    fn loads_and_analyzes_gerber_x2_bundle_with_via_jump() {
        let owned = synthetic_4layer_gerber_bundle(true);
        let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let board = load_gerber_bundle(&refs, None).expect("load gerber bundle");
        assert_eq!(board.name, "kicad_4layer_via_test");
        assert_eq!(board.layers.len(), 4);
        assert_eq!(board.drills.len(), 3);
        assert_eq!(board.outline.len(), 4);

        let res = analyze_trace_single_ended(&board, "SIG_NET", &CrossSectionConfig::default())
            .expect("analyze SIG_NET");
        assert_eq!(res.via_jumps.len(), 1);
        assert_eq!(res.via_jumps[0].return_via_count, 2);
        assert!((res.via_jumps[0].antipad_radius_m - 0.55e-3).abs() < 1e-5);
        let z0 = res.samples[0].z0_ohms.unwrap();
        assert!((46.0..=55.0).contains(&z0), "expected ~50 ohm, got {z0:.2}");
    }

    #[test]
    fn connectivity_scanner_infers_nets_on_plain_rs274x_without_x2() {
        let owned = synthetic_4layer_gerber_bundle(false);
        let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let board = load_gerber_bundle(&refs, None).expect("load plain rs274x");
        let nets = board.net_names();
        assert!(nets.iter().any(|n| n == "GND"), "expected GND in {nets:?}");
        let sig_net = nets
            .iter()
            .find(|n| n.starts_with("NET_"))
            .expect("expected inferred NET_1")
            .clone();

        let res = analyze_trace_single_ended(&board, &sig_net, &CrossSectionConfig::default())
            .expect("analyze inferred net");
        assert_eq!(res.via_jumps.len(), 1);
        assert_eq!(res.via_jumps[0].return_via_count, 2);
    }
}
