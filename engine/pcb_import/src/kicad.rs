//! KiCad board files (`.kicad_pcb`) into a [`PcbBoard`].
//!
//! The `kicad-pcb` crate reads the file, and nothing outside this module uses it. What it leaves out, such as the
//! stackup and backdrills, comes from its tree of the file.
//!
//! KiCad's y axis points down, and its lengths are whole nanometres. Boards get the coordinates that KiCad's own Gerber
//! files have, where y points up.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use kicad_pcb::{
    dump::{PadKind, PadShape, Point, Polygon},
    geom,
    model::{Board, Footprint, Geom, Graphic, Pad, Zone, is_copper},
    sexpr::{Atom, Kind, List, Node},
};
use pcb_stackup::{DielectricKind, PcbStackup, StackupLayer};

use crate::{
    board::{CopperLayer, DrillHole, ImportProblem, MissingPart, PcbBoard, SourceFileInfo, set_copper_content},
    connectivity::infer_missing_nets,
    error::{PcbImportError, checked_length},
    gbrjob::BadFiles,
    geometry::{CopperFeature, CopperShape, FeatureRole, Polarity, sample_arc_points},
    gerber::outline_of,
};

/// Drills below this are written as 0 to a drill file, and can't be made.
const MIN_DRILL_NM: i64 = 1_000;

/// Loads a board from the text of a `.kicad_pcb` file of KiCad 6 or newer. Older ones may work.
///
/// The fills of the zones are used as they were saved. Text on copper layers is left out.
pub fn load_kicad_pcb(
    file_name: &str,
    text: &str,
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    load(file_name, text, stackup_override, bad_files).map_err(|e| e.in_file(file_name))
}

fn load(
    file_name: &str,
    text: &str,
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    check_nesting(text)?;
    if !text.trim_start().starts_with("(kicad_pcb") {
        return Err(PcbImportError::Unreadable("this is not a KiCad board".into()));
    }
    let board = kicad_pcb::read_board_str(text, file_name, None)
        .map_err(|e| PcbImportError::Unreadable(format!("this board can't be read: {e}")))?;

    let mut names: Vec<String> = board.layers.iter().map(|l| l.name.clone()).filter(|n| is_copper(n)).collect();
    names.sort_by_key(|name| layer_order(name));
    names.dedup();
    if names.is_empty() {
        return Err(PcbImportError::Unreadable("this board has no copper layers".into()));
    }

    let mut problems = Vec::new();
    let mut problem = |reason: String, missing| {
        problems.push(ImportProblem { file: Some(file_name.to_owned()), reason, missing });
    };
    let mut stackup = match stackup_override {
        Some(stackup) => stackup,
        None => stackup_of(&board, &names).unwrap_or_else(|| {
            problem("it has no stackup for its copper layers".into(), MissingPart::Stackup);
            default_stackup(&names, metres(board.thickness))
        }),
    };
    let rows: Vec<usize> = (0..stackup.layers.len()).filter(|&row| stackup.layers[row].is_copper()).collect();
    if rows.len() < names.len() {
        return Err(PcbImportError::InvalidBoard(format!(
            "the stackup has {} copper rows, but the board has {} copper layers",
            rows.len(),
            names.len()
        )));
    }

    let mut import = Import::new(&board, &names, &rows);
    import.zones();
    import.graphics();
    import.tracks();
    import.vias();
    import.pads();

    if import.sizeless_drills > 0 {
        let reason = format!("holes without a valid diameter are left out: {}", import.sizeless_drills);
        if bad_files == BadFiles::Reject {
            return Err(PcbImportError::Unreadable(reason));
        }
        problem(reason, MissingPart::SomeDrills);
    }
    if import.unfilled_zones > 0 {
        let reason = format!("zones that are not filled: {}", import.unfilled_zones);
        problem(reason, MissingPart::Pours);
    }
    let mut warnings = Vec::new();
    if import.texts > 0 {
        warnings.push(format!("{file_name}: text on copper layers is left out: {}", import.texts));
    }
    let outline = outline_of(&outline_lines(&board));
    warnings.extend(outline.warnings.iter().map(|w| format!("{file_name}: {w}")));
    if outline.ring.is_empty() {
        problem("it has no board outline".into(), MissingPart::Outline);
    }

    let layers: Vec<CopperLayer> = import
        .layers
        .into_iter()
        .zip(&names)
        .zip(&rows)
        .map(|((features, name), &stackup_row)| CopperLayer { name: name.clone(), stackup_row, features })
        .collect();
    for corner in layers.iter().flat_map(|l| &l.features).map(|f| f.shape.aabb()).flat_map(|(min, max)| [min, max]) {
        for value in corner {
            checked_length(value, &format!("{value} m"))?;
        }
    }
    for layer in &layers {
        set_copper_content(&mut stackup, layer);
    }
    let version = board.version.map_or(String::new(), |v| format!(" (version {v})"));
    let mut board = PcbBoard {
        name: file_name.rsplit_once('.').map_or(file_name, |(stem, _)| stem).to_owned(),
        stackup,
        outline: outline.ring,
        cutouts: outline.cutouts,
        source_files: vec![SourceFileInfo {
            filename: file_name.to_owned(),
            role: format!("KiCad Board{version}"),
            item_count: layers.iter().map(|l| l.features.len()).sum::<usize>() + import.drills.len(),
        }],
        layers,
        drills: import.drills,
        ports: Vec::new(),
        origin_offset_m: [0.0, 0.0],
        import_warnings: warnings,
        import_problems: problems,
        parts_below: board.footprints.iter().filter(|part| part.back && !part.reference.is_empty()).map(|part| part.reference.clone()).collect(),
    };
    infer_missing_nets(&mut board);
    board.validate()?;
    Ok(board)
}

/// Rejects lists inside lists beyond what a board has, as the crate follows them by recursion.
fn check_nesting(text: &str) -> Result<(), PcbImportError> {
    const MAX_DEPTH: usize = 100;
    let (mut depth, mut is_quoted, mut is_escaped) = (0_usize, false, false);
    for byte in text.bytes() {
        match byte {
            _ if is_escaped => is_escaped = false,
            b'\\' if is_quoted => is_escaped = true,
            b'"' => is_quoted = !is_quoted,
            b'(' if !is_quoted => depth += 1,
            b')' if !is_quoted => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth > MAX_DEPTH {
            return Err(PcbImportError::Unreadable("it has too many lists inside each other".into()));
        }
    }
    Ok(())
}

/// Sorts copper layers from top to bottom.
fn layer_order(name: &str) -> usize {
    match name {
        "F.Cu" => 0,
        "B.Cu" => usize::MAX,
        _ => name.trim_start_matches("In").trim_end_matches(".Cu").parse().unwrap_or(usize::MAX - 1),
    }
}

fn metres(nm: i64) -> f64 {
    nm as f64 * 1e-9
}

fn position(p: Point) -> [f64; 2] {
    [metres(p[0]), -metres(p[1])]
}

fn polygon_shape(polygon: &Polygon) -> CopperShape {
    let ring = |points: &Vec<Point>| points.iter().map(|&p| position(p)).collect();
    CopperShape::Polygon { outer: ring(&polygon.outer), holes: polygon.holes.iter().map(ring).collect() }
}

/// The stroke through three points: an arc, or a straight line if they are in line.
fn arc_shape([start, mid, end]: [Point; 3], width_m: f64) -> CopperShape {
    let [a, m, b] = [start, mid, end].map(position);
    let is_circle = start == end && start != mid;
    let circle = if is_circle {
        let center = [0.5 * (a[0] + m[0]), 0.5 * (a[1] + m[1])];
        Some((center, (a[0] - center[0]).hypot(a[1] - center[1])))
    } else {
        geom::circle_through(geom::fp(start), geom::fp(mid), geom::fp(end))
            .map(|([x, y], radius)| ([x * 1e-9, -y * 1e-9], radius * 1e-9))
    };
    let Some((center, radius_m)) = circle else {
        return CopperShape::Segment { a, b, width_m };
    };
    let angle = |p: [f64; 2]| (p[1] - center[1]).atan2(p[0] - center[0]);
    let start_rad = angle(a);
    let turn = |p| (angle(p) - start_rad).rem_euclid(TAU);
    let sweep_rad = match turn(b) {
        _ if is_circle => TAU,
        sweep if turn(m) <= sweep => sweep,
        sweep => sweep - TAU,
    };
    CopperShape::Arc { center, radius_m, start_rad, sweep_rad, width_m }
}

/// Net names are saved with some characters as words, such as `{slash}`.
fn net_name(net: Option<&str>) -> Option<String> {
    const WORDS: [(&str, &str); 14] = [
        ("{slash}", "/"),
        ("{backslash}", "\\"),
        ("{dblquote}", "\""),
        ("{quote}", "'"),
        ("{lt}", "<"),
        ("{gt}", ">"),
        ("{bar}", "|"),
        ("{comma}", ","),
        ("{colon}", ":"),
        ("{space}", " "),
        ("{dollar}", "$"),
        ("{tab}", "\t"),
        ("{return}", "\n"),
        ("{brace}", "{"),
    ];
    let mut name = net.filter(|n| !n.is_empty())?.to_owned();
    if name.contains('{') {
        for (word, character) in WORDS {
            name = name.replace(word, character);
        }
    }
    Some(name)
}

/// The number after `head` in a list's items.
fn number(items: &[Node], head: &str) -> Option<f64> {
    child(items, head)?.arg(0)?.as_f64()
}

fn child<'a>(items: &'a [Node], head: &str) -> Option<&'a List> {
    items.iter().filter_map(Node::as_list).find(|l| l.head() == Some(head))
}

/// Whether the list has an option such as `(remove_unused_layers yes)`, which older files write without the `yes`.
fn has_option(list: &List, head: &str) -> bool {
    list.child(head).is_some_and(|l| l.arg(0).is_none_or(|a| a.raw != "no"))
}

fn texts(list: Option<&List>) -> Vec<String> {
    list.map_or_else(Vec::new, |l| l.args().iter().filter_map(Node::as_atom).map(Atom::text).collect())
}

/// The stackup in the file, if it has these copper layers.
fn stackup_of(board: &Board, names: &[String]) -> Option<PcbStackup> {
    let stackup = board.doc.root()?.child("setup")?.child("stackup")?;
    let mut layers = Vec::new();
    for layer in stackup.children("layer") {
        let name = layer.arg(0)?.text();
        let thickness_m = |items: &[Node]| number(items, "thickness").map(|mm| mm * 1e-3);
        // KiCad saves one that wasn't set as 0
        let loss_tangent = |items: &[Node]| number(items, "loss_tangent").filter(|tan| *tan != 0.0).map(|tan| tan as f32);
        if is_copper(&name) {
            layers.push(StackupLayer::signal(name, thickness_m(&layer.items).unwrap_or(35e-6)));
        } else if name.ends_with(".Mask") {
            let thickness_m = thickness_m(&layer.items).unwrap_or(10e-6);
            if thickness_m > 0.0 {
                let mask = solder_mask(name, thickness_m, number(&layer.items, "epsilon_r"));
                layers.push(mask.with_loss_tangent(loss_tangent(&layer.items)));
            }
        } else if name.starts_with("dielectric") {
            // One dielectric can be made of several sheets
            let is_next = |n: &Node| matches!(&n.kind, Kind::Atom(a) if a.raw == "addsublayer");
            let sheets: Vec<&[Node]> = layer.items.split(is_next).collect();
            for (i, sheet) in sheets.iter().enumerate() {
                let name = if sheets.len() > 1 { format!("{name} ({})", i + 1) } else { name.clone() };
                let material = child(sheet, "material").and_then(|m| m.arg(0)).map_or("FR4".into(), Atom::text);
                let epsilon_r = number(sheet, "epsilon_r").unwrap_or(4.5) as f32;
                let kind = DielectricKind::Dielectric;
                let row = StackupLayer::dielectric(name, material, thickness_m(sheet)?, epsilon_r, kind);
                layers.push(row.with_loss_tangent(loss_tangent(sheet)));
            }
        }
    }
    let copper = layers.iter().filter(|l| l.is_copper()).map(|l| &l.name);
    copper.eq(names).then_some(PcbStackup { layers })
}

fn solder_mask(name: impl Into<String>, thickness_m: f64, epsilon_r: Option<f64>) -> StackupLayer {
    let epsilon_r = epsilon_r.unwrap_or(3.3) as f32;
    StackupLayer::dielectric(name, "Solder Mask", thickness_m, epsilon_r, DielectricKind::SolderMask)
}

/// The stackup that KiCad starts with: equal dielectrics that make up the thickness of the board.
fn default_stackup(names: &[String], thickness_m: f64) -> PcbStackup {
    const COPPER_M: f64 = 35e-6;
    const MASK_M: f64 = 10e-6;
    let gaps = names.len().saturating_sub(1).max(1);
    let dielectric_m = (thickness_m - 2.0 * MASK_M - names.len() as f64 * COPPER_M) / gaps as f64;
    let dielectric_m = if dielectric_m > 0.0 { dielectric_m } else { 0.2e-3 };
    let mut layers = vec![solder_mask("F.Mask", MASK_M, None)];
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            let (name, kind) = (format!("dielectric {i}"), DielectricKind::Dielectric);
            layers.push(StackupLayer::dielectric(name, "FR4", dielectric_m, 4.5, kind));
        }
        layers.push(StackupLayer::signal(name, COPPER_M));
    }
    layers.push(solder_mask("B.Mask", MASK_M, None));
    PcbStackup { layers }
}

/// The straight pieces of all lines on `Edge.Cuts`.
fn outline_lines(board: &Board) -> Vec<([f64; 2], [f64; 2])> {
    let own = board.graphics.iter().map(|g| (g, None));
    let in_footprints = board.footprints.iter().flat_map(|f| f.graphics.iter().map(move |g| (g, Some(f))));
    let mut lines = Vec::new();
    for (graphic, footprint) in own.chain(in_footprints).filter(|(g, _)| g.layer == "Edge.Cuts") {
        for shape in graphic_shapes(graphic, footprint, true) {
            match shape {
                CopperShape::Segment { a, b, .. } => lines.push((a, b)),
                CopperShape::Arc { center, radius_m, start_rad, sweep_rad, .. } => {
                    let points = sample_arc_points(center, radius_m, start_rad, sweep_rad);
                    lines.extend(points.windows(2).map(|w| (w[0], w[1])));
                }
                _ => {}
            }
        }
    }
    lines
}

/// What a drawing covers, or with `is_outline` only the lines round it. Empty for text.
fn graphic_shapes(graphic: &Graphic, footprint: Option<&Footprint>, is_outline: bool) -> Vec<CopperShape> {
    let place = |p: Point| footprint.map_or(p, |f| geom::fp_to_board(f, p));
    let is_filled = graphic.filled.unwrap_or(false) && !is_outline;
    let width_m = match graphic.width.unwrap_or(0) {
        // What KiCad draws for a line without a width
        width if width <= 0 && !is_filled => 0.1e-3,
        width => metres(width.max(0)),
    };
    match graphic.geom {
        _ if is_text(graphic) => Vec::new(),
        Geom::Line { start, end } => {
            vec![CopperShape::Segment { a: position(place(start)), b: position(place(end)), width_m }]
        }
        Geom::Arc { start, mid, end } => vec![arc_shape([start, mid, end].map(place), width_m)],
        Geom::Circle { center, end } => {
            let [c, e] = [center, end].map(|p| position(place(p)));
            let radius_m = (e[0] - c[0]).hypot(e[1] - c[1]);
            if is_filled {
                vec![CopperShape::Circle { center: c, radius_m: radius_m + 0.5 * width_m }]
            } else {
                vec![CopperShape::Arc { center: c, radius_m, start_rad: 0.0, sweep_rad: TAU, width_m }]
            }
        }
        _ => {
            let Some(edge) = geom::edge(graphic, &place) else {
                return Vec::new();
            };
            let is_closed = matches!(edge, geom::Edge::Closed(_));
            let points = thinned(edge.points());
            let mut shapes = Vec::new();
            if width_m > 0.0 {
                let ends = points.iter().zip(points.iter().cycle().skip(1));
                let count = if is_closed { points.len() } else { points.len().saturating_sub(1) };
                shapes.extend(ends.take(count).map(|(&a, &b)| CopperShape::Segment { a, b, width_m }));
            }
            if is_filled && points.len() >= 3 {
                shapes.push(CopperShape::Polygon { outer: points, holes: Vec::new() });
            }
            shapes
        }
    }
}

/// Points of the crate in metres, without those that are within 1 µm of the line past them. It has hundreds on a
/// small arc.
fn thinned(points: Vec<geom::P>) -> Vec<[f64; 2]> {
    const TOLERANCE_NM: f64 = 1_000.0;
    let is_near = |a: geom::P, b: geom::P, p: geom::P| {
        crate::geometry::point_to_segment_dist(p, a, b) <= TOLERANCE_NM
    };
    let mut kept: Vec<usize> = Vec::new();
    for i in 0..points.len() {
        // The last point that was kept is dropped again if the line may go on past it
        if let [.., before, last] = kept[..]
            && (before + 1..i).all(|k| is_near(points[before], points[i], points[k]))
        {
            debug_assert!(last < i);
            kept.pop();
        }
        kept.push(i);
    }
    kept.into_iter().map(|i| [points[i][0] * 1e-9, -points[i][1] * 1e-9]).collect()
}

fn is_text(graphic: &Graphic) -> bool {
    let is_text = matches!(graphic.geom, Geom::Text { .. } | Geom::Other(_));
    is_text || graphic.head.ends_with("text_box") || graphic.head == "dimension"
}

/// The layers that a backdrill cuts, and how far the barrel still goes.
struct Backdrills {
    cut: HashSet<usize>,
    top: usize,
    bottom: usize,
    /// The last layer that the barrel still connects, if it is drilled out from one side.
    stop: Option<usize>,
}

type ViaPad = (usize, usize, [f64; 2], f64);

/// The features and holes of a board, by copper layer from the top.
struct Import<'a> {
    board: &'a Board,
    root: Option<&'a List>,
    names: &'a [String],
    rows: &'a [usize],
    index: HashMap<&'a str, usize>,
    /// Where the tracks of a net end on a layer.
    track_ends: HashMap<(&'a str, usize), Vec<[f64; 2]>>,
    /// The first and last layer, place and radius of the vias of a net.
    vias: HashMap<&'a str, Vec<ViaPad>>,
    layers: Vec<Vec<CopperFeature>>,
    drills: Vec<DrillHole>,
    sizeless_drills: usize,
    unfilled_zones: usize,
    texts: usize,
}

impl<'a> Import<'a> {
    fn new(board: &'a Board, names: &'a [String], rows: &'a [usize]) -> Self {
        let index: HashMap<&str, usize> = names.iter().enumerate().map(|(i, name)| (&**name, i)).collect();
        let mut track_ends: HashMap<_, Vec<_>> = HashMap::new();
        let tracks = board.tracks.iter().map(|t| (&t.net, &t.layer, t.start, t.end));
        let arcs = board.arcs.iter().map(|t| (&t.net, &t.layer, t.start, t.end));
        for (net, layer, start, end) in tracks.chain(arcs) {
            if let (Some(net), Some(&layer)) = (net, index.get(&**layer)) {
                track_ends.entry((&**net, layer)).or_default().extend([start, end].map(position));
            }
        }
        let mut vias: HashMap<_, Vec<ViaPad>> = HashMap::new();
        for via in &board.vias {
            let ends = [0, 1].map(|i| index.get(&*via.layers[i]).copied());
            if let (Some(net), [Some(a), Some(b)]) = (&via.net, ends) {
                let pad = (a.min(b), a.max(b), position(via.position), 0.5 * metres(via.diameter));
                vias.entry(&**net).or_default().push(pad);
            }
        }
        Self {
            board,
            root: board.doc.root(),
            names,
            rows,
            index,
            track_ends,
            vias,
            layers: vec![Vec::new(); names.len()],
            drills: Vec::new(),
            sizeless_drills: 0,
            unfilled_zones: 0,
            texts: 0,
        }
    }

    /// The list that an object of the board was read from.
    fn source(&self, node: Option<usize>) -> Option<&'a List> {
        self.root?.items.get(node?)?.as_list()
    }

    fn push(&mut self, layer: usize, shape: CopperShape, net: Option<&str>, role: FeatureRole) {
        let polarity = Polarity::Dark;
        let feature = CopperFeature { shape, polarity, net: net_name(net), refdes: None, pin: None, role };
        self.layers[layer].push(feature);
    }

    fn zones(&mut self) {
        for zone in self.board.zones.iter().filter(|z| z.keepout.is_none()) {
            let is_on_copper = zone.layers.iter().any(|l| is_copper(l));
            if is_on_copper && zone.filled.is_empty() && !self.is_marked_filled(zone) {
                self.unfilled_zones += 1;
            }
            for (layer, fills) in &zone.filled {
                let Some(&layer) = self.index.get(&**layer) else {
                    continue;
                };
                let ring = |fill| geom::pts_points(fill).into_iter().map(geom::ip).collect();
                let mut fills: Vec<Polygon> =
                    fills.iter().map(|fill| Polygon { outer: ring(fill), holes: Vec::new() }).collect();
                if zone.stroked_fill {
                    fills = geom::inflate_round(&fills, zone.min_thickness.unwrap_or(0) as f64 / 2.0);
                }
                for fill in fills.iter().filter(|f| f.outer.len() >= 3) {
                    self.push(layer, polygon_shape(fill), zone.net.as_deref(), FeatureRole::Pour);
                }
            }
        }
    }

    /// Whether KiCad has filled the zone, even if no copper was left of it.
    fn is_marked_filled(&self, zone: &Zone) -> bool {
        let fill = self.source(zone.node).and_then(|l| l.child("fill")).and_then(|f| f.arg(0));
        fill.is_some_and(|a| a.raw == "yes")
    }

    fn graphics(&mut self) {
        let board = self.board;
        for graphic in &board.graphics {
            // Older files have the number of the net here
            let net = self.source(graphic.node).and_then(|l| l.child("net")).and_then(|n| n.arg(0));
            let net = net.filter(|n| n.is_quoted()).map(Atom::text);
            self.graphic(graphic, None, net.as_deref());
        }
        for footprint in &board.footprints {
            for graphic in &footprint.graphics {
                self.graphic(graphic, Some(footprint), None);
            }
        }
    }

    fn graphic(&mut self, graphic: &Graphic, footprint: Option<&Footprint>, net: Option<&str>) {
        let Some(&layer) = self.index.get(&*graphic.layer) else {
            return;
        };
        if is_text(graphic) {
            self.texts += 1;
        }
        for shape in graphic_shapes(graphic, footprint, false) {
            let is_line = matches!(shape, CopperShape::Segment { .. } | CopperShape::Arc { .. });
            self.push(layer, shape, net, if is_line { FeatureRole::Trace } else { FeatureRole::Pour });
        }
    }

    fn tracks(&mut self) {
        for track in &self.board.tracks {
            if let Some(&layer) = self.index.get(&*track.layer) {
                let [a, b] = [track.start, track.end].map(position);
                let shape = CopperShape::Segment { a, b, width_m: metres(track.width) };
                self.push(layer, shape, track.net.as_deref(), FeatureRole::Trace);
            }
        }
        for arc in &self.board.arcs {
            if let Some(&layer) = self.index.get(&*arc.layer) {
                let shape = arc_shape([arc.start, arc.mid, arc.end], metres(arc.width));
                self.push(layer, shape, arc.net.as_deref(), FeatureRole::Trace);
            }
        }
    }

    fn vias(&mut self) {
        for via in &self.board.vias {
            let [Some(&a), Some(&b)] = [&via.layers[0], &via.layers[1]].map(|l| self.index.get(&**l)) else {
                continue;
            };
            let (top, bottom) = (a.min(b), a.max(b));
            let source = self.source(via.node);
            let backdrills = self.backdrills(source, top, bottom);
            let center = position(via.position);
            for layer in top..=bottom {
                let diameter = source.and_then(|s| self.via_diameter(s, layer)).unwrap_or(via.diameter);
                let shape = CopperShape::Circle { center, radius_m: 0.5 * metres(diameter) };
                let is_end = layer == top || layer == bottom;
                let has_pad = source.is_none_or(|s| {
                    let is_kept = is_end && has_option(s, "keep_end_layers");
                    if has_option(s, "start_end_only") {
                        is_end
                    } else {
                        !has_option(s, "remove_unused_layers")
                            || is_kept
                            || texts(s.child("zone_layer_connections")).contains(&self.names[layer])
                            || self.is_connected(via.net.as_deref(), layer, center, &shape)
                    }
                });
                if has_pad && (is_end || !backdrills.cut.contains(&layer)) {
                    self.push(layer, shape, via.net.as_deref(), FeatureRole::Pad);
                }
            }
            self.drill(center, [via.drill; 2], 0.0, via.net.as_deref(), true, &backdrills);
        }
    }

    /// The size of a via's pad on this layer, if it isn't the same on all.
    fn via_diameter(&self, via: &List, layer: usize) -> Option<i64> {
        let padstack = via.child("padstack")?;
        let name = match layer {
            _ if texts(padstack.child("mode")) == ["custom"] => &*self.names[layer],
            0 => return None,
            _ if layer + 1 == self.names.len() => "B.Cu",
            _ => "Inner",
        };
        let on_layer = padstack.children("layer").find(|l| l.arg(0).is_some_and(|a| a.text() == name))?;
        on_layer.child("size")?.arg(0)?.as_nm()
    }

    /// Whether a track of the net ends on the pad at `center`, or another via of the net overlaps it. KiCad keeps such
    /// a pad when it removes the unused ones.
    fn is_connected(&self, net: Option<&str>, layer: usize, center: [f64; 2], shape: &CopperShape) -> bool {
        // Vias side by side touch, but that doesn't count
        const OVERLAP_M: f64 = 1e-9;
        let Some(net) = net else {
            return false;
        };
        let ends = self.track_ends.get(&(net, layer));
        let vias = self.vias.get(net);
        ends.is_some_and(|ends| ends.iter().any(|&p| shape.contains_point(p)))
            || vias.is_some_and(|vias| {
                vias.iter().any(|&(top, bottom, p, radius_m)| {
                    (top..=bottom).contains(&layer)
                        && p != center
                        && shape.distance_to_point(p) < radius_m - OVERLAP_M
                })
            })
    }

    /// The backdrills of a hole from layer `top` to `bottom`.
    fn backdrills(&self, source: Option<&List>, top: usize, bottom: usize) -> Backdrills {
        let mut backdrills = Backdrills { cut: HashSet::new(), top, bottom, stop: None };
        let mut stops = [None; 2];
        for list in ["backdrill", "secondary_drill", "tertiary_drill"].iter().filter_map(|h| source?.child(h)) {
            let ends = texts(list.child("layers"));
            let [Some(&from), Some(&to)] = [0, 1].map(|i| self.index.get(&**ends.get(i)?)) else {
                continue;
            };
            backdrills.cut.extend(from.min(to)..=from.max(to));
            // KiCad gives the last layer that is cut, so the barrel ends one before it
            if from == top && to < bottom {
                stops[0] = Some(to + 1);
            } else if from == bottom && to > top {
                stops[1] = Some(to - 1);
            }
        }
        backdrills.stop = match stops {
            // A board has room for one of them, and a barrel that starts lower conducts the same
            [Some(from_top), Some(from_bottom)] => {
                backdrills.top = from_top.min(from_bottom);
                Some(from_bottom)
            }
            [one, other] => one.or(other),
        };
        backdrills
    }

    /// Adds a hole of this width and height, turned by `rotation` degrees.
    fn drill(
        &mut self,
        center: [f64; 2],
        [width, height]: [i64; 2],
        rotation: f64,
        net: Option<&str>,
        plated: bool,
        backdrills: &Backdrills,
    ) {
        let narrow = width.min(height);
        if narrow < MIN_DRILL_NM {
            self.sizeless_drills += 1;
            return;
        }
        let slot_half_m = (width != height).then(|| {
            let half = [(width - narrow) / 2, (height - narrow) / 2].map(|v| v as f64);
            let [x, y] = geom::rotate(half, rotation);
            [x * 1e-9, -y * 1e-9]
        });
        self.drills.push(DrillHole {
            center,
            drill_diameter_m: metres(narrow),
            slot_half_m,
            pad_diameter_m: None,
            plated,
            start_layer: self.rows[backdrills.top],
            end_layer: self.rows[backdrills.bottom],
            backdrill_to_layer: backdrills.stop.map(|layer| self.rows[layer]),
            net: net_name(net),
        });
    }

    fn pads(&mut self) {
        let bottom = self.names.len() - 1;
        for footprint in &self.board.footprints {
            let source = self.source(footprint.node);
            for pad in &footprint.pads {
                let source = source.and_then(|s| s.items.get(pad.node?)?.as_list());
                let backdrills = self.backdrills(source, 0, bottom);
                let center = position(geom::pad_position(footprint, pad));
                let net = pad.net.as_deref().filter(|_| pad.kind != PadKind::NpThruHole);
                for layer in 0..self.names.len() {
                    let is_end = layer == 0 || layer == bottom;
                    if !is_on_layer(pad, &self.names[layer]) || (!is_end && backdrills.cut.contains(&layer)) {
                        continue;
                    }
                    let shapes = pad_shapes(footprint, pad, &self.names[layer]);
                    let has_copper = if pad.kind == PadKind::NpThruHole {
                        !is_all_hole(pad)
                    } else {
                        !pad.remove_unused_layers
                            || (pad.keep_end_layers && is_end)
                            || pad.zone_layers.contains(&self.names[layer])
                            || shapes.iter().any(|shape| self.is_connected(net, layer, center, shape))
                    };
                    for shape in shapes.into_iter().filter(|_| has_copper) {
                        self.push(layer, shape, net, FeatureRole::Pad);
                        if let Some(feature) = self.layers[layer].last_mut() {
                            feature.refdes = Some(footprint.reference.clone()).filter(|r| !r.is_empty());
                            feature.pin = Some(pad.number.clone()).filter(|p| !p.is_empty());
                        }
                    }
                }
                let plated = match pad.kind {
                    PadKind::ThruHole => true,
                    PadKind::NpThruHole => false,
                    PadKind::Smd | PadKind::Connect => continue,
                };
                let size = pad.drill.as_ref().map_or([0, 0], |d| d.size);
                self.drill(center, size, pad.rotation, net, plated, &backdrills);
            }
        }
    }
}

fn is_on_layer(pad: &Pad, layer: &str) -> bool {
    pad.layers.iter().any(|l| match l.as_str() {
        "*.Cu" => true,
        "F&B.Cu" => layer == "F.Cu" || layer == "B.Cu",
        name => name == layer,
    })
}

/// Whether nothing is left of the pad of an unplated hole.
fn is_all_hole(pad: &Pad) -> bool {
    let is_same_shape = |oblong: bool| match pad.shape {
        PadShape::Circle => !oblong,
        PadShape::Oval => oblong || pad.size[0] == pad.size[1],
        _ => false,
    };
    let is_centred = pad.offset.is_none_or(|o| o == [0, 0]);
    pad.drill.as_ref().is_some_and(|drill| {
        is_centred && is_same_shape(drill.oblong) && drill.size[0] >= pad.size[0] && drill.size[1] >= pad.size[1]
    })
}

/// The copper of a pad on this layer.
fn pad_shapes(footprint: &Footprint, pad: &Pad, layer: &str) -> Vec<CopperShape> {
    let [width, height] = pad.size;
    let round_m = 0.5 * metres(width.min(height));
    let corner_radius_m = match pad.shape {
        PadShape::Circle | PadShape::Oval => Some(round_m),
        PadShape::Rect => Some(0.0),
        PadShape::Roundrect => Some(2.0 * round_m * pad.roundrect_ratio.unwrap_or(0.25).clamp(0.0, 0.5)),
        PadShape::Trapezoid | PadShape::ChamferedRect | PadShape::Custom => None,
    };
    if let Some(corner_radius_m) = corner_radius_m.filter(|_| pad.padstack.is_empty()) {
        let [x, y] = geom::rotate(geom::fp(pad.offset.unwrap_or_default()), pad.rotation);
        let [cx, cy] = position(geom::pad_position(footprint, pad));
        let center = [cx + x * 1e-9, cy - y * 1e-9];
        if pad.shape == PadShape::Circle || (pad.shape == PadShape::Oval && width == height) {
            return vec![CopperShape::Circle { center, radius_m: 0.5 * metres(width) }];
        }
        return vec![CopperShape::RoundedRect {
            center,
            width_m: metres(width),
            height_m: metres(height),
            corner_radius_m,
            rotation_rad: pad.rotation.to_radians(),
        }];
    }
    let ring = |points: &Vec<Point>| thinned(points.iter().map(|&p| geom::fp(p)).collect());
    geom::pad_polygons(footprint, pad, layer)
        .iter()
        .map(|p| CopperShape::Polygon { outer: ring(&p.outer), holes: p.holes.iter().map(ring).collect() })
        .filter(|shape| matches!(shape, CopperShape::Polygon { outer, .. } if outer.len() >= 3))
        .collect()
}
