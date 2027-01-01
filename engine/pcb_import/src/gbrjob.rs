//! Ucamco `.gbrjob` parser and multi-file Gerber + Excellon bundle loader into [`PcbBoard`].
//!
//! Works both from an in-memory file map ([`load_gerber_bundle`], WASM-safe and test-friendly)
//! and from a directory on disk ([`load_gerber_dir`]).

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use pcb_stackup::{DielectricKind, PcbStackup, StackupLayer};
use serde::{Deserialize, Deserializer};

use crate::{
    board::{
        CopperLayer, DrillHole, ImportProblem, MissingPart, PcbBoard, SourceFileInfo, check_stackup, set_copper_content,
    },
    connectivity::infer_missing_nets,
    error::PcbImportError,
    excellon::{DrillHit, ParsedDrillFile, parse_excellon},
    geometry::CopperFeature,
    kicad::load_kicad_pcb,
    gerber::{GerberFileFunction, Outline, find_file_function, parse_file_function, parse_gerber},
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
    #[serde(rename = "LossTangent", default, deserialize_with = "deserialize_opt_f64")]
    loss_tangent: Option<f64>,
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
                ).with_loss_tangent(m.loss_tangent.map(|tan| tan as f32)));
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
                    ).with_loss_tangent(m.loss_tangent.map(|tan| tan as f32)));
                }
            }
            _ => {}
        }
    }

    let stackup = (!stack_layers.is_empty()).then_some(PcbStackup {
        layers: stack_layers,
    });
    if let Some(stackup) = &stackup {
        check_stackup(stackup)?;
    }
    Ok(ParsedGbrJob {
        project_name,
        stackup,
        file_functions: file_map,
    })
}

/// Loads a complete [`PcbBoard`] from an in-memory slice of `(filename, text_contents)` pairs
/// (Gerber copper/profile files, Excellon `.drl`/`.xln` files, and optional `.gbrjob` JSON).
///
/// Files of any other type are skipped, and listed in [`PcbBoard::source_files`]. A file whose name
/// says that it belongs to the board, but which can't be read as such, is an error.
///
/// Works identically on native, WASM, and Python without requiring disk access.
pub fn load_gerber_bundle(
    files: &[(&str, &str)],
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    let sources: Vec<Source> =
        files.iter().map(|&(name, text)| Source { name, text: Ok(text.into()) }).collect();
    load_sources(&sources, stackup_override, bad_files)
}

/// What to do with a file that belongs to the board, but can't be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadFiles {
    /// Fail with the reason.
    Reject,
    /// Import the rest, and list the file in [`PcbBoard::import_problems`]. A board needs at least one
    /// copper layer that can be read. No part of a bad file is used: a position in it may depend on the
    /// one before, so that the copper after an unreadable line could be in the wrong place.
    LeaveOut,
}

/// One file, with its text or why the file couldn't be opened.
struct Source<'a> {
    name: &'a str,
    text: Result<Cow<'a, str>, String>,
}

impl Source<'_> {
    fn text(&self) -> Result<&str, PcbImportError> {
        match &self.text {
            Ok(text) => Ok(text),
            Err(e) => Err(PcbImportError::Unreadable(format!("can't be opened: {e}"))),
        }
    }
}

/// A copper file, or the place of one that couldn't be read.
struct ParsedCopper {
    layer_num: usize,
    name: String,
    /// What was wrong with this file, or that it is missing.
    features: Result<Vec<CopperFeature>, (String, String)>,
}

fn base_name(path: &str) -> String {
    path.rsplit(['/', '\\']).next().unwrap_or(path).to_ascii_lowercase()
}

fn load_sources(
    files: &[Source],
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    // A folder on Linux lists its files in any order, and the board has to be the same each time
    let mut sorted: Vec<&Source> = files.iter().collect();
    sorted.sort_by_key(|file| file.name);
    let files = sorted.as_slice();

    let mut board_name = "imported_gerber_board".to_owned();
    let mut job_stackup: Option<PcbStackup> = None;
    let mut job_file: Option<&str> = None;
    let mut job_file_funcs: HashMap<String, String> = HashMap::new();
    let mut source_files: Vec<SourceFileInfo> = Vec::new();
    let mut import_warnings: Vec<String> = Vec::new();
    let mut problems: Vec<ImportProblem> = Vec::new();
    let has_override = stackup_override.is_some();

    // 1. Parse `.gbrjob` if present.
    for source in files.iter().filter(|f| f.name.to_ascii_lowercase().ends_with(".gbrjob")) {
        let fname = source.name;
        let parsed_job = match source.text().and_then(parse_gbrjob) {
            Ok(job) => job,
            Err(e) if bad_files == BadFiles::Reject => return Err(e.in_file(fname)),
            Err(e) if has_override => {
                import_warnings.push(format!("{fname}: {e}"));
                continue;
            }
            Err(e) => {
                problems.push(problem(fname, e, MissingPart::Stackup));
                continue;
            }
        };
        if let Some(n) = parsed_job.project_name {
            board_name = n;
        }
        let n_layers = parsed_job.stackup.as_ref().map_or(0, |s| s.layers.len());
        source_files.push(SourceFileInfo {
            filename: fname.to_owned(),
            role: "Job Stackup (.gbrjob)".into(),
            item_count: n_layers,
        });
        job_file = Some(fname);
        job_stackup = parsed_job.stackup;
        job_file_funcs = parsed_job
            .file_functions
            .into_iter()
            .map(|(path, function)| (base_name(&path), function))
            .collect();
        break;
    }
    if job_stackup.is_some() {
        // A second job file had what a damaged one lacked
        problems.clear();
    } else if !has_override && problems.is_empty() {
        problems.push(ImportProblem {
            file: job_file.map(str::to_owned),
            reason: match job_file {
                Some(_) => "it has no stackup".into(),
                None => "There is no job file (.gbrjob)".into(),
            },
            missing: MissingPart::Stackup,
        });
    }

    // 2. Parse all Gerber & Excellon files.
    let mut parsed_copper: Vec<ParsedCopper> = Vec::new();
    let mut outline = Outline::default();
    let mut drill_files: Vec<(String, ParsedDrillFile)> = Vec::new();
    let mut skipped = 0;

    for source in files {
        let fname = source.name;
        let base = base_name(fname);
        if base.ends_with(".gbrjob") {
            continue;
        }
        let is_named_drill =
            base.ends_with(".drl") || base.ends_with(".xln") || base.ends_with(".exc");
        let is_named_gerber = has_gerber_extension(&base) || job_file_funcs.contains_key(&base);
        let content = source.text.as_deref().unwrap_or("");
        let is_drill = is_named_drill || content.trim_start().starts_with("M48");
        if !is_drill && !is_named_gerber && !has_gerber_content(content) {
            skipped += 1;
            source_files.push(SourceFileInfo {
                filename: fname.to_owned(),
                role: "Skipped, not a board file".into(),
                item_count: 0,
            });
            continue;
        }
        if is_drill {
            let parsed = source.text().and_then(|text| {
                if has_drill_content(text) {
                    parse_excellon(text)
                } else {
                    Err(PcbImportError::Unreadable("this is not a drill file".into()))
                }
            });
            let parsed = match parsed {
                Ok(parsed) => parsed,
                Err(e) if bad_files == BadFiles::Reject => return Err(e.in_file(fname)),
                Err(e) => {
                    problems.push(problem(fname, e, MissingPart::Drills));
                    continue;
                }
            };
            for (tool, holes) in &parsed.sizeless {
                let missing = MissingPart::SomeDrills;
                let error = PcbImportError::Unreadable(format!(
                    "tool T{tool} has no valid diameter, so its {holes} holes are left out"
                ));
                if bad_files == BadFiles::Reject {
                    return Err(error.in_file(fname));
                }
                problems.push(problem(fname, error, missing));
            }
            import_warnings.extend(parsed.warnings.iter().map(|w| format!("{fname}: {w}")));
            // KiCad names both the file and its tools after them
            if base.contains("backdrill") || content.to_ascii_lowercase().contains("backdrill") {
                import_warnings.push(format!(
                    "{fname}: backdrills are read as holes of their own, so the vias keep their whole stubs. A KiCad \
                     board has them on its vias"
                ));
            }
            let is_plated = |hit: &DrillHit| is_plated(&base, &parsed, hit);
            let kind = match (parsed.hits.iter().any(is_plated), parsed.hits.iter().all(is_plated)) {
                (true, false) => "PTH and NPTH Drill",
                (_, true) if parsed.plated != Some(false) => "PTH Drill",
                _ => "NPTH Drill",
            };
            let span_str = parsed
                .layer_span
                .map_or(String::new(), |(a, b)| format!(" (L{a}..L{b})"));
            source_files.push(SourceFileInfo {
                filename: fname.to_owned(),
                role: format!("{kind}{span_str}"),
                item_count: parsed.hits.len(),
            });
            drill_files.push((base, parsed));
            continue;
        }
        let parsed = source.text().and_then(|text| {
            if has_gerber_content(text) {
                parse_gerber(text)
            } else {
                Err(PcbImportError::Unreadable("this is not a Gerber file".into()))
            }
        });
        let parsed = match parsed {
            Ok(parsed) => parsed,
            Err(e) if bad_files == BadFiles::Reject => return Err(e.in_file(fname)),
            Err(e) => {
                let function = find_file_function(content)
                    .or_else(|| {
                        let function = job_file_funcs.get(&base)?;
                        parse_file_function(&format!("FileFunction,{function}"))
                    })
                    .or_else(|| classify_filename(&base));
                match function {
                    Some(GerberFileFunction::Copper { layer_num, .. }) => {
                        parsed_copper.push(ParsedCopper {
                            layer_num,
                            name: copper_layer_name(layer_num, &base),
                            features: Err((fname.to_owned(), e.to_string())),
                        });
                    }
                    Some(GerberFileFunction::Profile) => {
                        problems.push(problem(fname, e, MissingPart::Outline));
                    }
                    // Not used by the board in any case, such as a solder mask
                    Some(_) => import_warnings.push(format!("{fname}: {e}")),
                    None if is_fabrication_layer(&base) => {
                        import_warnings.push(format!("{fname}: {e}"));
                    }
                    None => problems.push(problem(fname, e, MissingPart::Unknown)),
                }
                continue;
            }
        };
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
                parsed_copper.push(ParsedCopper {
                    layer_num,
                    name: layer_name,
                    features: Ok(parsed.features),
                });
            }
            Some(GerberFileFunction::Profile) => {
                outline = parsed.outline();
                import_warnings.extend(outline.warnings.iter().map(|w| format!("{fname}: {w}")));
                source_files.push(SourceFileInfo {
                    filename: fname.to_owned(),
                    role: "Board Outline (Profile)".into(),
                    item_count: outline.ring.len(),
                });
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

    if !parsed_copper.iter().any(|c| c.features.is_ok()) {
        let first_bad = parsed_copper.into_iter().find_map(|c| c.features.err());
        let first_bad = first_bad.or_else(|| {
            problems.into_iter().find_map(|p| Some((p.file?, p.reason)))
        });
        if let Some((file, reason)) = first_bad {
            return Err(PcbImportError::File { file, reason });
        }
        return Err(match files {
            [file] if skipped == 1 => {
                let reason = "this is not a KiCad board, or a Gerber, drill or job file";
                PcbImportError::Unreadable(reason.into()).in_file(file.name)
            }
            _ if skipped == files.len() => PcbImportError::Unreadable(
                "none of the files is a KiCad board, or a Gerber, drill or job file".into(),
            ),
            _ => PcbImportError::Unreadable("none of the files is a Gerber copper layer".into()),
        });
    }
    if bad_files == BadFiles::LeaveOut {
        // Without its place, the layers below a missing one would move up by a stackup row
        let given: Vec<String> = files.iter().map(|f| base_name(f.name)).collect();
        for (base, function) in job_file_funcs.iter().filter(|(base, _)| !given.contains(base)) {
            if let Some(GerberFileFunction::Copper { layer_num, .. }) = classify_ff_str(function) {
                let reason = "the job file lists it, but it is not among the files";
                parsed_copper.push(ParsedCopper {
                    layer_num,
                    name: copper_layer_name(layer_num, base),
                    features: Err((base.clone(), reason.into())),
                });
            }
        }
    }
    parsed_copper.sort_by_key(|c| c.layer_num);

    // 3. Resolve stackup (explicit override > .gbrjob > default stackup).
    if let Some(job) = &job_stackup
        && !has_override
        && bad_files == BadFiles::LeaveOut
    {
        let n_rows = job.layers.iter().filter(|l| l.is_copper()).count();
        if n_rows < parsed_copper.len() {
            problems.push(ImportProblem {
                file: job_file.map(str::to_owned),
                reason: format!(
                    "its stackup has {n_rows} copper layers, but there are {} copper files",
                    parsed_copper.len()
                ),
                missing: MissingPart::Stackup,
            });
            job_stackup = None;
        }
    }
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
        .map(|(idx, ParsedCopper { name, features, .. })| {
            let row = copper_rows[idx];
            let features = features.unwrap_or_else(|(file, reason)| {
                problems.push(ImportProblem {
                    file: Some(file),
                    reason,
                    missing: MissingPart::CopperLayer { stackup_row: row },
                });
                Vec::new()
            });
            let layer = CopperLayer { name, stackup_row: row, features };
            // A layer can have both, such as traces with ground poured round them
            set_copper_content(&mut stackup, &layer);
            layer
        })
        .collect();

    // 4. Map drill hits onto copper stackup rows.
    let top_row = *copper_rows.first().unwrap();
    let bot_row = *copper_rows.last().unwrap();
    let mut drills = Vec::new();
    for (fname, df) in drill_files {
        let (start_layer, end_layer) = match df.layer_span {
            Some((a, b)) => {
                let sa = copper_rows.get(a.saturating_sub(1)).copied().unwrap_or(top_row);
                let sb = copper_rows.get(b.saturating_sub(1)).copied().unwrap_or(bot_row);
                (sa.min(sb), sa.max(sb))
            }
            None => (top_row, bot_row),
        };
        for hit in &df.hits {
            drills.push(DrillHole {
                center: hit.center,
                drill_diameter_m: hit.diameter_m,
                slot_half_m: hit.slot_half_m,
                pad_diameter_m: None,
                plated: is_plated(&fname, &df, hit),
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
        outline: outline.ring,
        cutouts: outline.cutouts,
        layers,
        drills,
        ports: Vec::new(),
        origin_offset_m: [0.0, 0.0],
        source_files,
        import_warnings,
        import_problems: problems,
        parts_below: BTreeSet::new(),
    };
    infer_missing_nets(&mut board);
    board.validate()?;
    Ok(board)
}

/// Whether a hole is plated, from its tool, its file, or else the name of the file.
fn is_plated(lower_name: &str, file: &ParsedDrillFile, hit: &DrillHit) -> bool {
    hit.plated.or(file.plated).unwrap_or_else(|| !lower_name.contains("npth"))
}

fn problem(file: &str, error: PcbImportError, missing: MissingPart) -> ImportProblem {
    ImportProblem { file: Some(file.to_owned()), reason: error.to_string(), missing }
}

/// A file that someone picked: its name, and its contents or why it couldn't be opened.
pub type PickedFile = (String, Result<Vec<u8>, String>);

/// Loads a board from picked files: a JSON manifest on its own, a KiCad board, or a bundle as in
/// [`load_gerber_bundle`].
pub fn load_board_files(
    files: &[PickedFile],
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    // Lossy, as comments may be in an older encoding. Anywhere else, the parsers reject the
    // replacement character
    let sources: Vec<Source> = files
        .iter()
        .map(|(name, bytes)| Source {
            name,
            text: bytes.as_ref().map(|b| String::from_utf8_lossy(b)).map_err(Clone::clone),
        })
        .collect();
    if let [source] = sources.as_slice()
        && source.name.to_ascii_lowercase().ends_with(".json")
    {
        return source.text().and_then(PcbBoard::from_json).map_err(|e| e.in_file(source.name));
    }
    let is_board = |s: &&Source| s.name.to_ascii_lowercase().ends_with(".kicad_pcb");
    match sources.iter().filter(is_board).collect::<Vec<_>>()[..] {
        [] => load_sources(&sources, stackup_override, bad_files),
        [source] => {
            let text = source.text().map_err(|e| e.in_file(source.name))?;
            let mut board = load_kicad_pcb(source.name, text, stackup_override, bad_files)?;
            // It has all that the others could add
            for other in sources.iter().filter(|s| !is_board(s)) {
                board.source_files.push(SourceFileInfo {
                    filename: other.name.to_owned(),
                    role: "Skipped, as there is a KiCad board".into(),
                    item_count: 0,
                });
            }
            Ok(board)
        }
        [first, second, ..] => Err(PcbImportError::Unreadable(format!(
            "there are several KiCad boards, such as {} and {}: open one of them",
            first.name, second.name
        ))),
    }
}

/// Loads the KiCad board in a folder, or else its Gerber files as in [`load_gerber_dir`].
pub fn load_board_dir(
    dir: &Path,
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    let paths = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|entry| entry.path());
    let boards: Vec<PickedFile> = paths
        .filter(|path| path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("kicad_pcb")))
        .filter_map(|path| Some((path.file_name()?.to_str()?.to_owned(), std::fs::read(&path).map_err(|e| e.to_string()))))
        // A copy that KiCad saves while the board is being edited
        .filter(|(name, _)| !name.starts_with("_autosave-"))
        .collect();
    if boards.is_empty() {
        return load_gerber_dir(dir, stackup_override, bad_files);
    }
    load_board_files(&boards, stackup_override, bad_files)
}

/// Loads all Gerber, Excellon, and `.gbrjob` files from a directory on disk into a [`PcbBoard`].
pub fn load_gerber_dir(
    dir: &Path,
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| PcbImportError::Unreadable(format!("can't open the folder {}: {e}", dir.display())))?;
    let mut files: Vec<PickedFile> = Vec::new();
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
        files.push((name.to_owned(), std::fs::read(&path).map_err(|e| e.to_string())));
    }
    if files.is_empty() {
        return Err(PcbImportError::Unreadable(format!(
            "no Gerber, drill or job files in {}",
            dir.display()
        )));
    }
    load_board_files(&files, stackup_override, bad_files)
}

/// Whether a file with this name can only be a Gerber file.
fn has_gerber_extension(lower: &str) -> bool {
    let Some((_, ext)) = lower.rsplit_once('.') else {
        return false;
    };
    // Inner layers are `.g2`, `.g2l` or `.gl2`
    let inner = ext.strip_prefix("gl").or_else(|| ext.strip_prefix('g'));
    let inner = inner.map(|n| n.strip_suffix('l').unwrap_or(n));
    matches!(ext, "gbr" | "ger" | "gtl" | "gbl" | "gko" | "gm1" | "gts" | "gbs" | "gto" | "gbo")
        || inner.is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether this is a layer that the board doesn't use, such as a solder mask or the silkscreen.
fn is_fabrication_layer(lower: &str) -> bool {
    let ext = lower.rsplit_once('.').map_or("", |(_, ext)| ext);
    matches!(ext, "gts" | "gbs" | "gto" | "gbo" | "gtp" | "gbp")
        || ["mask", "paste", "silk", "courtyard", "_fab", "adhes"].iter().any(|s| lower.contains(s))
}

/// Whether the text has the commands that a Gerber file starts with.
fn has_gerber_content(content: &str) -> bool {
    !content.contains('\0') && ["%FS", "%MO", "%AD"].iter().any(|c| content.contains(c))
}

/// Whether the text has the header of a drill file, or picks a tool.
fn has_drill_content(content: &str) -> bool {
    !content.contains('\0')
        && content.lines().map(str::trim).any(|line| {
            line == "M48"
                || line
                    .strip_prefix('T')
                    .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
        })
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
    } else if n_copper <= 4 {
        PcbStackup::standard_4layer(0.2e-3, 4.4, 1.2e-3, 4.4, 35e-6)
    } else {
        let mut layers = Vec::with_capacity(2 * n_copper - 1);
        for idx in 0..n_copper {
            let name = format!("L{}", idx + 1);
            if idx == 0 || idx == n_copper - 1 {
                layers.push(StackupLayer::signal(name, 35e-6));
            } else {
                layers.push(StackupLayer::plane(name, 35e-6));
            }
            if idx + 1 < n_copper {
                let name = format!("Dielectric {}", idx + 1);
                let kind = DielectricKind::Dielectric;
                layers.push(StackupLayer::dielectric(name, "FR-4", 0.2e-3, 4.4, kind));
            }
        }
        PcbStackup { layers }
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
        let board = load_gerber_bundle(&refs, None, BadFiles::Reject).expect("load gerber bundle");
        assert_eq!(board.name, "kicad_4layer_via_test");
        assert_eq!(board.layers.len(), 4);
        assert_eq!(board.drills.len(), 3);
        assert_eq!(board.outline.len(), 4);

        let res = analyze_trace_single_ended(&board, "SIG_NET", &CrossSectionConfig::default())
            .expect("analyze SIG_NET");
        assert_eq!(res.via_jumps.len(), 1);
        assert_eq!(res.via_jumps[0].return_via_count, 2);
        assert!((res.via_jumps[0].antipad_diameter_m - 1.1e-3).abs() < 2e-5);
        let z0 = res.samples[0].z0_ohms.unwrap();
        assert!((46.0..=55.0).contains(&z0), "expected ~50 ohm, got {z0:.2}");
    }

    #[test]
    fn connectivity_scanner_infers_nets_on_plain_rs274x_without_x2() {
        let owned = synthetic_4layer_gerber_bundle(false);
        let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let board = load_gerber_bundle(&refs, None, BadFiles::Reject).expect("load plain rs274x");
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
