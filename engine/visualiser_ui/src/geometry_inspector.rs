// @design(pcb_visualisation)
//! Geometry inspector for the layered 3D scene ([`crate::scene_viewport::SceneViewport`]).
//!
//! Given the declared [`ContinuousScene`] behind a simulation and the mesh it was baked from, it
//! drives the composer's geometry layers ([`SceneLayer::Geometry`], [`SceneLayer::Mesh`],
//! [`SceneLayer::Gizmos`]) and explains the meshing: picking in the 3D view, the painter's list of
//! shapes, what each feature snapped to, per-cell materials and solver values, every grid line
//! and what placed it, grading rulers, and the equivalent circuit's R, C, and L.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cgmath::{InnerSpace, Vector3};
use ec_fdtd_3d::{
    Aabb, CircuitArrays, CircuitQuantity, CircuitSlice, ContinuousScene, DiscreteScene, FieldData,
    MaterialKind, MeshReport, OPEN_RESISTANCE, PendingCircuit, SceneId, Shape, ShapeId, ShapeRole,
    Simulation, format_circuit_value,
    mesher::AnchorSource,
    scene::{CsgOp, MaterialId},
};
use gpu_common::{
    GpuContext,
    primitives::{Axis3D, HasAxis3D},
};
use pcb_stackup::{PcbPalette, PcbTheme};

use crate::{
    camera::PhysicalView,
    gizmos::{GizmoList, Rgba},
    layers::{SceneComposer, SceneLayer, pack_rgba8},
    scene_pack::{GpuMaterialVisual, OP_FLAG_HIDDEN, OP_FLAG_HIGHLIGHT, pack_materials},
    scene_viewport::SceneCanvas,
    ui::theme::{Tone, ViewportPalette, icon_text, icons, legible},
};

mod inspect;
mod search;

use inspect::{
    CellHit, CellQuantity, InspectItem, ItemKind, LineKind, MeshLine, SceneInspector, Stage,
    cell_quantity, describe_source, entity_anchors, mesh_lines, pick_cell, solid_range,
};

/// Non-zero sentinel with alpha = 0 for hiding an owned zero-thickness PEC sheet face in
/// `shader_yee_dda.wgsl` (0 means "unset, fall back to `pec_color`").
const PEC_SHEET_HIDDEN: u32 = 0x0000_0001;

/// Canonical display order for semantic shape roles.
pub(crate) const ALL_SHAPE_ROLES: [ShapeRole; 6] = [
    ShapeRole::Trace,
    ShapeRole::Pad,
    ShapeRole::Pour,
    ShapeRole::Via,
    ShapeRole::Dielectric,
    ShapeRole::Other,
];

/// A simulation's declared scene and the mesh it was baked from.
pub struct SceneGeometry {
    pub scene: ContinuousScene,
    pub discrete: DiscreteScene,
    pub report: MeshReport,
}

impl SceneGeometry {
    /// Checks that this mesh is the grid `fields` lives on: same cell counts and the same cell
    /// sizes on every axis (to 1 part in 10^4), so the layers line up with the fields.
    pub fn check_matches(&self, fields: &FieldData) -> Result<(), String> {
        let grid = &self.report.grid;
        if grid.size != fields.grid_size {
            return Err(format!(
                "the mesh is {}x{}x{} cells but the simulation is {}x{}x{}",
                grid.size.x,
                grid.size.y,
                grid.size.z,
                fields.grid_size.x,
                fields.grid_size.y,
                fields.grid_size.z
            ));
        }
        let lines = [
            &fields.x_lines_cpu,
            &fields.y_lines_cpu,
            &fields.z_lines_cpu,
        ];
        for (axis, (spacing, lines)) in ["x", "y", "z"].into_iter().zip(
            [&grid.spacing.x, &grid.spacing.y, &grid.spacing.z]
                .into_iter()
                .zip(lines),
        ) {
            for (i, (&d, w)) in spacing.iter().zip(lines.windows(2)).enumerate() {
                let sim_d = f64::from(w[1] - w[0]);
                if (sim_d - d).abs() > 1e-4 * d.abs().max(sim_d.abs()) {
                    return Err(format!(
                        "{axis} cell {i} is {:.4} mm in the mesh but {:.4} mm in the simulation",
                        d * 1e3,
                        sim_d * 1e3
                    ));
                }
            }
        }
        Ok(())
    }
}

/// What the inspector draws, as its "Display & cutaway" panel sets it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InspectorDisplay {
    pub dielectrics: bool,
    pub conductors: bool,
    pub feature_gizmos: bool,
    pub lowered_items: bool,
    pub labels: bool,
    /// Grading rulers along the domain edges.
    pub rulers: bool,
    /// Outlines of the padded domain and the PML.
    pub domain_boxes: bool,
}

impl Default for InspectorDisplay {
    fn default() -> Self {
        Self {
            dielectrics: true,
            conductors: true,
            feature_gizmos: true,
            lowered_items: true,
            labels: true,
            rulers: true,
            domain_boxes: true,
        }
    }
}

/// Which geometry layers are drawn, which decides what a click in the 3D view picks, and where
/// the composer's frame starts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GeometryViews {
    /// The declared shapes ([`SceneLayer::Geometry`]): clicks pick shapes.
    pub analytical: bool,
    /// The meshed cells ([`SceneLayer::Mesh`]): clicks pick a cell's owner, hovering inspects it.
    pub mesh: bool,
    /// The composer frame's [`crate::frame::WorldFrame::origin`].
    pub frame_origin: [f32; 3],
}

impl GeometryViews {
    pub fn of(composer: &SceneComposer) -> Self {
        let origin = composer.frame.origin();
        let mut views = Self {
            frame_origin: [origin.x, origin.y, origin.z],
            ..Self::default()
        };
        for layer in &composer.layers {
            match layer {
                SceneLayer::Geometry(l) => views.analytical |= l.visible && l.opacity > 0.0,
                SceneLayer::Mesh(l) => views.mesh |= l.visible && l.opacity > 0.0,
                _ => {}
            }
        }
        views
    }
}

struct GridSummary {
    size: Vector3<usize>,
    total_cells: usize,
    min_spacing_mm: Vector3<f64>,
    max_spacing_mm: Vector3<f64>,
    max_ratio: Vector3<f64>,
    dt_ps: f64,
    pec_sheet_count: usize,
}

#[derive(Clone, Debug)]
struct PainterOpItem {
    /// Shape id; UI state follows the id across scene changes.
    id: ShapeId,
    label: String,
    is_add: bool,
    color: [f32; 4],
    aabb: Aabb,
    visible: bool,
    opacity: f32,
}

#[derive(Clone, Copy, Debug)]
struct MaterialMeta {
    is_air: bool,
    is_conductor: bool,
}

const GIZMO_SELECTED: Rgba = [1.0, 0.86, 0.2, 1.0];
const GIZMO_HOVERED: Rgba = [1.0, 0.86, 0.2, 0.55];
const GIZMO_FEATURE_SELECTED: Rgba = [1.0, 1.0, 1.0, 1.0];
const GIZMO_PEC_SHEET: Rgba = [1.0, 0.55, 0.15, 0.95];
const GIZMO_LUMPED: Rgba = [0.95, 0.3, 0.95, 1.0];

/// The mesher's default grading limit, the top of the rulers' colour scale.
const DEFAULT_RATIO_LIMIT: f64 = 1.3;

fn feature_color(kind: ItemKind) -> Rgba {
    match kind {
        ItemKind::Port => [0.25, 0.9, 1.0, 0.95],
        ItemKind::Load => [1.0, 0.62, 0.25, 0.95],
        ItemKind::Source => [1.0, 0.35, 0.35, 0.95],
        _ => [0.55, 1.0, 0.45, 0.8],
    }
}

/// What the mesh layer colours cells by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorBy {
    Material,
    /// PCB layer colour (e.g. KiCad red/blue/green copper + gold vias).
    Layer,
    /// Electrical netlist colour (`GND`, `/D+`, `/D-`, ...).
    Net,
    /// The op that painted each cell.
    Owner,
    /// A per-cell solver quantity on a colour scale.
    Quantity(CellQuantity),
}

impl ColorBy {
    const ALL: [Self; 8] = [
        Self::Material,
        Self::Layer,
        Self::Net,
        Self::Owner,
        Self::Quantity(CellQuantity::EpsilonR),
        Self::Quantity(CellQuantity::SigmaK),
        Self::Quantity(CellQuantity::MuR),
        Self::Quantity(CellQuantity::DominantFraction),
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Material => "Material",
            Self::Layer => "PCB Layer",
            Self::Net => "Netlist",
            Self::Owner => "Owning op",
            Self::Quantity(CellQuantity::DominantFraction) => "Mixed cells (dominant fraction)",
            Self::Quantity(q) => q.label(),
        }
    }
}

/// Which equivalent-circuit elements to show, and where.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CircuitView {
    quantity: CircuitQuantity,
    /// Edge direction (R, C) or face normal (L).
    axis: Axis3D,
    /// Slicing plane normal and index.
    normal: Axis3D,
    plane: usize,
    /// Draw the slice's elements in 3D, coloured by value.
    show_slice_glyphs: bool,
    /// Draw the 12 edges and 6 faces of the inspected cell, coloured by value.
    show_cell_glyphs: bool,
}

impl Default for CircuitView {
    fn default() -> Self {
        Self {
            quantity: CircuitQuantity::Capacitance,
            axis: Axis3D::Z,
            normal: Axis3D::Y,
            plane: 0,
            show_slice_glyphs: true,
            show_cell_glyphs: true,
        }
    }
}

/// Equivalent-circuit state: a bake in flight, or its arrays for one scene generation.
#[derive(Default)]
struct CircuitState {
    /// The simulation is kept alive until its readbacks land.
    pending: Option<(Simulation, PendingCircuit, u64)>,
    arrays: Option<(CircuitArrays, u64)>,
    error: Option<String>,
    /// Cached heatmap texture and what it shows.
    texture: Option<(egui::TextureHandle, CircuitView, u64)>,
}

/// Elements counted as "no value" on log colour scales: open or shorted resistors.
fn circuit_scalable(q: CircuitQuantity, v: f32) -> bool {
    v > 0.0 && !(q == CircuitQuantity::Resistance && v >= OPEN_RESISTANCE)
}

/// `(min, max)` of `log10` of the slice's scalable values.
fn slice_log_range(slice: &CircuitSlice) -> Option<(f32, f32)> {
    slice
        .values
        .iter()
        .filter(|&&v| circuit_scalable(slice.quantity, v))
        .map(|v| v.log10())
        .fold(None, |acc, v| match acc {
            None => Some((v, v)),
            Some((lo, hi)) => Some((lo.min(v), hi.max(v))),
        })
}

/// Colour of a circuit value on the slice's log scale; open resistors dark, shorts gold.
fn circuit_color(q: CircuitQuantity, v: f32, range: Option<(f32, f32)>) -> Rgba {
    if q == CircuitQuantity::Resistance {
        if v >= OPEN_RESISTANCE {
            return [0.18, 0.19, 0.22, 1.0];
        }
        if v <= 0.0 {
            return [1.0, 0.82, 0.3, 1.0];
        }
    }
    let Some((lo, hi)) = range else {
        return colormap(0.5);
    };
    let t = if hi - lo > 1e-6 {
        (v.max(1e-30).log10() - lo) / (hi - lo)
    } else {
        0.5
    };
    colormap(t)
}

/// Key for the legend shown over the 3D view in a colour-by mode.
#[derive(Clone, Debug, PartialEq)]
enum Legend {
    /// A colour scale from `lo` to `hi` (in `log10` units when `log`).
    Scale {
        title: &'static str,
        lo: f32,
        hi: f32,
        log: bool,
    },
    /// Discrete entries (owning ops).
    Swatches(Vec<(String, Rgba)>),
}

/// A perceptually ordered scale (viridis stops), `t` in `[0, 1]`.
fn colormap(t: f32) -> Rgba {
    const STOPS: [[f32; 3]; 5] = [
        [0.267, 0.005, 0.329],
        [0.229, 0.322, 0.546],
        [0.128, 0.567, 0.551],
        [0.369, 0.789, 0.383],
        [0.993, 0.906, 0.144],
    ];
    let x = t.clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let i = (x.floor() as usize).min(STOPS.len() - 2);
    let f = x - i as f32;
    let (a, b) = (STOPS[i], STOPS[i + 1]);
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        1.0,
    ]
}

/// A stable, well-spread colour per declaration (golden-ratio hues).
fn entity_color(id: impl Into<SceneId>) -> Rgba {
    let n = match id.into() {
        SceneId::Shape(i) => i.index(),
        SceneId::Port(i) => 1000 + i.index(),
        SceneId::Load(i) => 2000 + i.index(),
        SceneId::Source(i) => 3000 + i.index(),
        SceneId::Probe(i) => 4000 + i.index(),
        SceneId::FarField(i) => 5000 + i.index(),
        SceneId::LinePort(i) => 6000 + i.index(),
    };
    let h = ((n + 1) as f32 * 0.618_034).fract() * 6.0;
    let (s, v) = (0.62, 0.95);
    let c = v * s;
    let x = c * (1.0 - ((h % 2.0) - 1.0).abs());
    let (r, g, b) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    [r + m, g + m, b + m, 1.0]
}

fn named_palette_color(pal: &PcbPalette, name: &str) -> Rgba {
    if let Some(idx) = PcbPalette::layer_index_from_name(name) {
        return pal.copper_rgba(idx, false);
    }
    let mut hash: u32 = 2_166_136_261;
    for b in name.bytes() {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(16_777_619);
    }
    pal.copper_rgba(hash as usize, false)
}

fn net_palette_color(pal: &PcbPalette, net: &str) -> Rgba {
    if net.eq_ignore_ascii_case("GND")
        || net.eq_ignore_ascii_case("PGND")
        || net.eq_ignore_ascii_case("AGND")
    {
        return [0.22, 0.68, 0.42, 1.0];
    }
    let mut hash: u32 = 2_166_136_261;
    for b in net.bytes() {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(16_777_619);
    }
    pal.net_rgba(hash as usize)
}

fn rgba_to_color32(c: Rgba) -> egui::Color32 {
    let [r, g, b, a] = c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8);
    egui::Color32::from_rgba_unmultiplied(r, g, b, a)
}

const SIGMA_FLOOR: f32 = 1e-3;

const AXIS_COLORS: [Rgba; 3] = [
    [1.0, 0.35, 0.35, 0.7],
    [0.4, 1.0, 0.45, 0.7],
    [0.4, 0.6, 1.0, 0.7],
];
const PML_COLOR: Rgba = [0.7, 0.45, 1.0, 0.6];

fn lerp_rgba(a: Rgba, b: Rgba, t: f32) -> Rgba {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// Green at a ratio of 1, through yellow, to red at `max_ratio`.
fn grading_heat(ratio: f64, max_ratio: f64) -> Rgba {
    let t = ((ratio - 1.0) / (max_ratio - 1.0).max(1e-6)) as f32;
    let (green, yellow, red) = (
        [0.3, 0.85, 0.4, 0.95],
        [1.0, 0.85, 0.2, 0.95],
        [1.0, 0.25, 0.2, 0.95],
    );
    if t < 0.5 {
        lerp_rgba(green, yellow, t * 2.0)
    } else {
        lerp_rgba(yellow, red, t * 2.0 - 1.0)
    }
}

/// Tick colour for a line: by its strongest source (feature, op, override, domain), grey fill.
fn line_color(line: &MeshLine) -> Rgba {
    match line.kind {
        LineKind::Boundary => PML_COLOR,
        LineKind::Fill => [0.6, 0.62, 0.66, 0.7],
        LineKind::Anchor => {
            let has = |f: fn(&AnchorSource) -> bool| line.sources.iter().any(f);
            if has(|s| matches!(s, AnchorSource::Declared(id) if !matches!(id, SceneId::Shape(_))))
            {
                feature_color(ItemKind::Port)
            } else if has(|s| matches!(s, AnchorSource::Declared(SceneId::Shape(_)))) {
                [1.0, 1.0, 1.0, 1.0]
            } else if has(|s| matches!(s, AnchorSource::Refinement(_))) {
                [0.95, 0.5, 1.0, 1.0]
            } else {
                [0.75, 0.75, 0.75, 1.0]
            }
        }
    }
}

fn kind_label(line: &MeshLine) -> &'static str {
    match line.kind {
        LineKind::Anchor => "anchor",
        LineKind::Fill => "fill",
        LineKind::Boundary => "PML",
    }
}

/// Painter's position of `id`, if it names a shape.
fn shape_index(id: SceneId) -> Option<usize> {
    match id {
        SceneId::Shape(s) => Some(s.index()),
        _ => None,
    }
}

fn v32(v: Vector3<f64>) -> Vector3<f32> {
    Vector3::new(v.x as f32, v.y as f32, v.z as f32)
}

fn v64(v: Vector3<f32>) -> Vector3<f64> {
    Vector3::new(v.x as f64, v.y as f64, v.z as f64)
}

/// The item's box, plus an arrow along its acting direction (box centre of the low face to
/// the high face) for two-terminal items.
fn push_item_gizmo(list: &mut GizmoList, item: &InspectItem, color: Rgba, width: f32) {
    let (lo, hi) = (v32(item.aabb.min), v32(item.aabb.max));
    list.aabb(lo, hi, color, width);
    if let Some(axis) = item.direction {
        let c = (lo + hi) * 0.5;
        let a = axis as usize;
        let (mut from, mut to) = (c, c);
        from[a] = lo[a];
        to[a] = hi[a];
        if to[a] > from[a] {
            list.arrow(from, to, 0.3, color, width);
        }
    }
}

/// Entry and exit distances of a ray through a box (`None` if it misses).
fn ray_box(
    o: Vector3<f64>,
    d: Vector3<f64>,
    lo: Vector3<f64>,
    hi: Vector3<f64>,
) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0f64, f64::INFINITY);
    for a in 0..3 {
        if d[a].abs() < 1e-300 {
            if o[a] < lo[a] || o[a] > hi[a] {
                return None;
            }
            continue;
        }
        let (u, v) = ((lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]);
        t0 = t0.max(u.min(v));
        t1 = t1.min(u.max(v));
    }
    (t0 <= t1).then_some((t0, t1))
}

fn prim_short_name(p: &Shape) -> &'static str {
    match p {
        Shape::Box { .. } => "Box",
        Shape::Sheet { .. } => "Sheet",
        Shape::Cylinder { .. } => "Cylinder",
        Shape::Sphere { .. } => "Sphere",
        Shape::Frustum { .. } => "Frustum",
        Shape::Extruded2d { .. } => "Extruded 2D",
        Shape::Sheet2d { .. } => "2D Sheet",
        Shape::Transformed { .. } => "Transformed",
    }
}

/// Inspector state for one [`SceneGeometry`] at a time, plus its panel, picking, and the layer
/// parameters it pushes into a [`SceneComposer`].
pub struct GeometryInspector {
    geometry: Option<Arc<SceneGeometry>>,
    /// Bumped whenever the geometry changes.
    generation: u64,
    /// For baking the equivalent circuit.
    gpu: Option<GpuContext>,
    show_dielectrics: bool,
    show_conductors: bool,
    dielectric_opacity: f32,
    base_materials: Vec<GpuMaterialVisual>,
    material_meta: Vec<MaterialMeta>,
    painter_ops: Vec<PainterOpItem>,
    selected_op: Option<usize>,
    hovered_op: Option<usize>,
    solo_op: Option<usize>,
    /// Optional PCB net, layer, role, or tag/label highlight (from `ContinuousScene::meta`).
    highlighted_net: Option<String>,
    highlighted_layer: Option<String>,
    highlighted_role: Option<ShapeRole>,
    highlighted_tag: Option<String>,
    /// Layers and roles explicitly hidden across both Analytical Geometry and Meshed Yee Grid.
    hidden_layers: HashSet<String>,
    hidden_roles: HashSet<ShapeRole>,
    /// Per-layer and per-role opacity multipliers in `(0, 1]` (absent means `1.0`).
    layer_opacity: HashMap<String, f32>,
    role_opacity: HashMap<ShapeRole, f32>,
    /// Shared PCB colour theme (`KiCad`, `Altium`, `Copper`) used by `Layer` and `Net` views.
    pcb_theme: PcbTheme,
    /// Cutaway box as fractions of the grid, applied to both geometry layers.
    clip_min: [f32; 3],
    clip_max: [f32; 3],
    summary: Option<GridSummary>,
    /// The mesher's warnings for this scene.
    warnings: Vec<String>,
    inspector: SceneInspector,
    /// The selected entity (op or feature), shared by the 3D view, the painter's list, and the
    /// panel. `selected_op` mirrors it for ops.
    selected: Option<SceneId>,
    /// The mesh cell last hovered in the 3D view.
    hovered_cell: Option<CellHit>,
    show_feature_gizmos: bool,
    show_lowered_gizmos: bool,
    /// Grading rulers along the domain edges (cells coloured by grading ratio, ticks by source).
    show_rulers: bool,
    /// Outlines of the padded domain and the extruded PML.
    show_domain_boxes: bool,
    /// Text labels for features and the selection.
    show_labels: bool,
    /// Mirrors the `Labels` layer's visibility (`overlay.visible && overlay.visibility.labels`),
    /// synced each frame in [`Self::sync_composer`].
    labels_layer_visible: bool,
    /// Every grid line per axis, cached per geometry.
    mesh_lines: [Vec<MeshLine>; 3],
    /// The grading ratio the rulers show red at.
    ratio_limit: f64,
    /// Axis shown in the mesh-line table.
    mesh_axis: Axis3D,
    /// A grid line picked in the mesh-line table, drawn as a plane.
    selected_line: Option<(Axis3D, usize)>,
    color_by: ColorBy,
    /// Per-cell colours for `color_by` (empty in material mode) and the legend.
    cell_colors: Vec<u32>,
    legend: Option<Legend>,
    /// What `cell_colors` was computed for: mode, generation, material-visual hash.
    cell_colors_key: Option<(ColorBy, u64, u64)>,
    /// Whether `cell_colors` still has to be pushed to the mesh layer.
    cell_colors_pending: bool,
    circuit: CircuitState,
    circuit_view: CircuitView,
    /// Re-bake the equivalent circuit whenever the geometry changes.
    circuit_auto_bake: bool,
    /// A camera focus requested from the painter's list, applied at the next sync.
    focus: Option<Aabb>,
    /// Persistent state for the Right-Dock `Search & Filter` panel.
    search_state: search::SearchPanelState,
}

impl Default for GeometryInspector {
    fn default() -> Self {
        Self {
            geometry: None,
            generation: 0,
            gpu: None,
            show_dielectrics: true,
            show_conductors: true,
            dielectric_opacity: 0.45,
            base_materials: Vec::new(),
            material_meta: Vec::new(),
            painter_ops: Vec::new(),
            selected_op: None,
            hovered_op: None,
            solo_op: None,
            highlighted_net: None,
            highlighted_layer: None,
            highlighted_role: None,
            highlighted_tag: None,
            hidden_layers: HashSet::new(),
            hidden_roles: HashSet::new(),
            layer_opacity: HashMap::new(),
            role_opacity: HashMap::new(),
            pcb_theme: PcbTheme::default(),
            clip_min: [0.0, 0.0, 0.0],
            clip_max: [1.0, 1.0, 1.0],
            summary: None,
            warnings: Vec::new(),
            inspector: SceneInspector::default(),
            selected: None,
            hovered_cell: None,
            show_feature_gizmos: true,
            show_lowered_gizmos: false,
            show_rulers: true,
            show_domain_boxes: true,
            show_labels: true,
            labels_layer_visible: true,
            mesh_lines: [Vec::new(), Vec::new(), Vec::new()],
            ratio_limit: DEFAULT_RATIO_LIMIT,
            mesh_axis: Axis3D::Z,
            selected_line: None,
            color_by: ColorBy::Material,
            cell_colors: Vec::new(),
            legend: None,
            cell_colors_key: None,
            cell_colors_pending: false,
            circuit: CircuitState::default(),
            circuit_view: CircuitView::default(),
            circuit_auto_bake: false,
            focus: None,
            search_state: search::SearchPanelState::default(),
        }
    }
}

impl GeometryInspector {
    /// Enables baking the equivalent circuit on `gpu`.
    pub fn set_gpu(&mut self, gpu: GpuContext) {
        self.gpu = Some(gpu);
    }

    pub fn display(&self) -> InspectorDisplay {
        InspectorDisplay {
            dielectrics: self.show_dielectrics,
            conductors: self.show_conductors,
            feature_gizmos: self.show_feature_gizmos,
            lowered_items: self.show_lowered_gizmos,
            labels: self.show_labels,
            rulers: self.show_rulers,
            domain_boxes: self.show_domain_boxes,
        }
    }

    pub fn set_display(&mut self, display: InspectorDisplay) {
        self.show_dielectrics = display.dielectrics;
        self.show_conductors = display.conductors;
        self.show_feature_gizmos = display.feature_gizmos;
        self.show_lowered_gizmos = display.lowered_items;
        self.show_labels = display.labels;
        self.show_rulers = display.rulers;
        self.show_domain_boxes = display.domain_boxes;
    }

    pub fn geometry(&self) -> Option<&Arc<SceneGeometry>> {
        self.geometry.as_ref()
    }

    fn scene(&self) -> Option<&ContinuousScene> {
        self.geometry.as_deref().map(|g| &g.scene)
    }

    fn report(&self) -> Option<&MeshReport> {
        self.geometry.as_deref().map(|g| &g.report)
    }

    fn discrete(&self) -> Option<&DiscreteScene> {
        self.geometry.as_deref().map(|g| &g.discrete)
    }

    /// Inspects `geometry` (`None` clears). Returns whether it changed; per-shape toggles and
    /// the selection survive if the new scene still has them.
    pub fn set_geometry(&mut self, geometry: Option<Arc<SceneGeometry>>) -> bool {
        let same = match (&self.geometry, &geometry) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if same {
            return false;
        }
        self.geometry = geometry;
        self.generation += 1;
        self.hovered_cell = None;
        self.hovered_op = None;
        self.cell_colors_key = None;
        self.circuit.texture = None;
        let Some(g) = self.geometry.clone() else {
            self.summary = None;
            self.warnings.clear();
            self.painter_ops.clear();
            self.base_materials.clear();
            self.material_meta.clear();
            self.inspector = SceneInspector::default();
            self.mesh_lines = [Vec::new(), Vec::new(), Vec::new()];
            self.select(None);
            self.selected_line = None;
            return true;
        };
        self.load(&g);
        if self.circuit_auto_bake {
            self.start_circuit_bake();
        }
        true
    }

    fn load(&mut self, g: &SceneGeometry) {
        let (scene, discrete, report) = (&g.scene, &g.discrete, &g.report);
        self.warnings = report.warnings.clone();
        let grid = &report.grid;
        let min_sp = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min) * 1e3;
        let max_sp = |v: &[f64]| v.iter().copied().fold(0.0f64, f64::max) * 1e3;
        let sz = grid.size;
        self.summary = Some(GridSummary {
            size: sz,
            total_cells: sz.x * sz.y * sz.z,
            min_spacing_mm: Vector3::new(
                min_sp(&grid.spacing.x),
                min_sp(&grid.spacing.y),
                min_sp(&grid.spacing.z),
            ),
            max_spacing_mm: Vector3::new(
                max_sp(&grid.spacing.x),
                max_sp(&grid.spacing.y),
                max_sp(&grid.spacing.z),
            ),
            max_ratio: Vector3::new(
                grid.max_ratio_on_axis(Axis3D::X),
                grid.max_ratio_on_axis(Axis3D::Y),
                grid.max_ratio_on_axis(Axis3D::Z),
            ),
            dt_ps: discrete.dt * 1e12,
            pec_sheet_count: discrete.pec_sheets.len(),
        });

        self.base_materials = pack_materials(scene);
        self.material_meta = scene
            .materials()
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                let is_air = idx == MaterialId::AIR.0 as usize;
                let is_conductor = match m.kind {
                    MaterialKind::Pec => true,
                    MaterialKind::Dielectric { sigma_k, .. } => sigma_k > 1e3,
                };
                MaterialMeta {
                    is_air,
                    is_conductor,
                }
            })
            .collect();

        // Index-based solo only survives if the painter's order is unchanged; per-op visibility
        // and opacity follow the entity id.
        let preserve_op_ui = self.painter_ops.iter().map(|o| o.id).eq(scene.shape_ids());
        let old_ui: HashMap<ShapeId, (bool, f32)> = self
            .painter_ops
            .iter()
            .map(|o| (o.id, (o.visible, o.opacity)))
            .collect();
        self.painter_ops = scene
            .shape_ids()
            .zip(scene.ops())
            .map(|(id, op)| {
                let label = scene.label_of(id).map(str::to_owned);
                let (is_add, color, default_label) = match op {
                    CsgOp::Add { shape, material } => {
                        let mat = scene.material(*material);
                        let col = mat.map_or([0.7, 0.7, 0.7, 1.0], |m| m.visual.color);
                        let name = label.unwrap_or_else(|| {
                            format!(
                                "{} ({})",
                                prim_short_name(shape),
                                mat.map_or("Mat", |m| m.name.as_str())
                            )
                        });
                        (true, col, name)
                    }
                    CsgOp::Remove { shape, target, .. } => {
                        let name = label.unwrap_or_else(|| {
                            if let Some(t) = target {
                                let t_name = scene.material(*t).map_or("Mat", |m| m.name.as_str());
                                format!("{} (from {t_name})", prim_short_name(shape))
                            } else {
                                format!("{} (all)", prim_short_name(shape))
                            }
                        });
                        (false, [0.95, 0.35, 0.35, 1.0], name)
                    }
                };
                let (visible, opacity) = old_ui.get(&id).copied().unwrap_or((true, 1.0));
                PainterOpItem {
                    id,
                    label: default_label,
                    is_add,
                    color,
                    aabb: op.shape().aabb(),
                    visible,
                    opacity,
                }
            })
            .collect();
        if !preserve_op_ui {
            self.solo_op = None;
            self.highlighted_net = None;
            self.highlighted_layer = None;
            self.highlighted_role = None;
            self.highlighted_tag = None;
            self.hidden_layers.clear();
            self.hidden_roles.clear();
            self.layer_opacity.clear();
            self.role_opacity.clear();
            if !scene.layer_names().is_empty() || !scene.net_names().is_empty() {
                self.color_by = ColorBy::Layer;
            }
        }
        // Selection is by entity id: it survives as long as the entity still exists.
        if self.selected.is_some_and(|id| !scene.contains(id)) {
            self.selected = None;
        }
        self.selected_op = self.selected.and_then(shape_index);

        self.inspector = SceneInspector::new(scene, Some((discrete, report)));
        self.mesh_lines = Axis3D::ALL.map(|axis| mesh_lines(&report.grid, axis));
        if self
            .selected_line
            .is_some_and(|(axis, i)| i >= self.mesh_lines[axis as usize].len())
        {
            self.selected_line = None;
        }
    }

    /// Selects an entity (or clears the selection) everywhere.
    fn select(&mut self, id: Option<SceneId>) {
        self.selected = id;
        self.selected_op = id.and_then(shape_index);
    }

    /// Scene coordinates minus frame coordinates. The inspector works in the declared scene's
    /// coordinates, while the composer's metres frame follows the simulation's grid lines, which
    /// start at zero where the mesh's (padding and PML included) usually start below it.
    fn scene_offset(&self, frame_origin: Vector3<f32>) -> Vector3<f32> {
        self.report()
            .map_or(frame_origin, |r| v32(r.grid.bounds().min))
            - frame_origin
    }

    /// The cutaway box in metres.
    fn clip_box(&self) -> Option<(Vector3<f64>, Vector3<f64>)> {
        let bounds = self.report()?.grid.bounds();
        let size = bounds.max - bounds.min;
        let at = |f: [f32; 3]| {
            Vector3::new(
                bounds.min.x + size.x * f[0] as f64,
                bounds.min.y + size.y * f[1] as f64,
                bounds.min.z + size.z * f[2] as f64,
            )
        };
        Some((at(self.clip_min), at(self.clip_max)))
    }

    fn role_pick_priority(role: ShapeRole) -> u8 {
        match role {
            ShapeRole::Via => 5,
            ShapeRole::Pad => 4,
            ShapeRole::Trace => 3,
            ShapeRole::Pour => 2,
            ShapeRole::Other => 1,
            ShapeRole::Dielectric => 0,
        }
    }

    fn op_drawn(&self, scene: &ContinuousScene, id: SceneId) -> bool {
        let drawn_in_list = self.painter_ops.iter().enumerate().any(|(idx, o)| {
            SceneId::from(o.id) == id
                && o.visible
                && !self.solo_op.is_some_and(|s| s != idx && o.is_add)
        });
        if !drawn_in_list {
            return false;
        }
        if let SceneId::Shape(sid) = id {
            if self.is_shape_hidden_by_filter(scene, sid)
                || self.shape_filter_opacity(scene, sid) <= 0.01
            {
                return false;
            }
            if let Some(CsgOp::Add { material, .. }) = scene.ops().get(sid.index())
                && let Some(meta) = self.material_meta.get(material.0 as usize)
                && !meta.is_air
            {
                if meta.is_conductor && !self.show_conductors {
                    return false;
                }
                if !meta.is_conductor && !self.show_dielectrics {
                    return false;
                }
            }
        }
        true
    }

    /// The entity under `pos`: visible Ports & Probes win over overlapping geometry, and
    /// coplanar/overlapping geometry hits break ties by [`ShapeRole`] priority
    /// (`Via > Pad > Trace > Pour > Other > Dielectric`), all restricted to the cutaway and
    /// active visibility filters.
    fn pick_at(
        &self,
        views: GeometryViews,
        view: &PhysicalView,
        rect: egui::Rect,
        pos: egui::Pos2,
    ) -> Option<SceneId> {
        let scene = self.scene()?;
        let (o, d) = view.ray_at(rect, pos);
        let (o, d) = (v64(o), v64(d));
        let (clip_lo, clip_hi) = self.clip_box()?;
        let (t_in, t_out) = ray_box(o, d, clip_lo, clip_hi)?;
        let diag = (clip_hi - clip_lo).magnitude();
        let tol = diag * 1.5e-3;
        let in_clip = |t: f64| t >= t_in - tol && t <= t_out + tol;
        let hits = self.inspector.pick(scene, o, d, tol);
        let feature = hits
            .iter()
            .find(|h| {
                in_clip(h.t)
                    && self.show_feature_gizmos
                    && self
                        .inspector
                        .items_for(h.id)
                        .any(|i| i.stage == Stage::Feature)
            })
            .map(|h| h.id);
        if let Some(f) = feature {
            return Some(f);
        }
        if views.analytical {
            let mut best: Option<(SceneId, f64, u8)> = None;
            let mut t_min = f64::INFINITY;
            for h in &hits {
                if !in_clip(h.t)
                    || h.kind != ItemKind::AddOp
                    || !self.op_drawn(scene, h.id)
                {
                    continue;
                }
                if h.t < t_min {
                    t_min = h.t;
                }
            }
            if t_min.is_finite() {
                for h in &hits {
                    if !in_clip(h.t)
                        || h.kind != ItemKind::AddOp
                        || h.t > t_min + 2.0 * tol
                        || !self.op_drawn(scene, h.id)
                    {
                        continue;
                    }
                    let prio = match h.id {
                        SceneId::Shape(sid) => {
                            let role = scene.meta(sid).map_or(ShapeRole::Other, |m| m.role);
                            Self::role_pick_priority(role)
                        }
                        _ => 0,
                    };
                    let replace = match best {
                        None => true,
                        Some((_, bt, bp)) => prio > bp || (prio == bp && h.t < bt),
                    };
                    if replace {
                        best = Some((h.id, h.t, prio));
                    }
                }
            }
            best.map(|(id, _, _)| id)
        } else if views.mesh {
            let start = o + d * t_in;
            pick_cell(self.report()?, start, d)
                .filter(|c| in_clip(t_in + c.t))
                .and_then(|c| {
                    let owner = c.owner?;
                    let id = SceneId::from(owner);
                    self.op_drawn(scene, id).then_some(id)
                })
        } else {
            None
        }
    }

    /// Applies the 3D viewport progressive click-selection state machine:
    ///
    /// - Empty space (`None`) → defocus (clear selection & highlights).
    /// - Port / Probe / Feature → select directly (toggles off if already selected).
    /// - Netted shape → Level 1: Net → Level 2: Net + Role → Level 3: Specific Shape → Defocus.
    /// - Un-netted shape → toggle shape selection directly.
    fn apply_viewport_click(&mut self, hit: Option<SceneId>) {
        let Some(id) = hit else {
            self.select(None);
            self.clear_highlights();
            return;
        };
        let SceneId::Shape(sid) = id else {
            // Port, LinePort, Probe, Source, Load, or FarField: select directly.
            let same = self.selected == Some(id);
            self.clear_highlights();
            self.select((!same).then_some(id));
            return;
        };

        let meta_info = self.scene().and_then(|s| {
            let m = s.meta(sid)?;
            Some((m.net.clone(), m.role))
        });

        match meta_info {
            Some((Some(net), role)) => {
                if self.selected == Some(id) {
                    // Already focused on this specific shape → defocus.
                    self.select(None);
                    self.clear_highlights();
                } else if self.highlighted_net.as_deref() == Some(net.as_str())
                    && self.highlighted_role == Some(role)
                {
                    // Level 3: narrow from Net + Role to this specific shape.
                    self.clear_highlights();
                    self.select(Some(id));
                } else if self.highlighted_net.as_deref() == Some(net.as_str()) {
                    // Level 2: narrow from Net to Net + Role.
                    self.select(None);
                    self.highlighted_role = Some(role);
                } else {
                    // Level 1: select the whole Net.
                    self.select(None);
                    self.clear_highlights();
                    self.highlighted_net = Some(net);
                }
            }
            _ => {
                // Un-netted shape (e.g. dielectric or non-PCB geometry): toggle directly.
                let same = self.selected == Some(id);
                self.clear_highlights();
                self.select((!same).then_some(id));
            }
        }
    }

    fn cell_at(&self, view: &PhysicalView, rect: egui::Rect, pos: egui::Pos2) -> Option<CellHit> {
        let report = self.report()?;
        let (o, d) = view.ray_at(rect, pos);
        let (o, d) = (v64(o), v64(d));
        let (clip_lo, clip_hi) = self.clip_box()?;
        let (t_in, t_out) = ray_box(o, d, clip_lo, clip_hi)?;
        let mut hit = pick_cell(report, o + d * t_in, d)?;
        hit.t += t_in;
        (hit.t <= t_out).then_some(hit)
    }

    /// Handles a click (select) and hover (inspect a cell, mesh view) on the 3D canvas, and
    /// paints the labels and the colour legend over it.
    pub fn on_canvas(&mut self, ui: &egui::Ui, canvas: &SceneCanvas, views: GeometryViews) {
        let Some(mut view) = canvas.view else {
            return;
        };
        if self.geometry.is_none() {
            return;
        }
        // Rays and projections in scene coordinates.
        view.position += self.scene_offset(views.frame_origin.into());
        let rect = canvas.rect;
        if !canvas.triad_hovered
            && canvas.response.clicked()
            && let Some(pos) = canvas.response.interact_pointer_pos()
        {
            let id = self.pick_at(views, &view, rect, pos);
            self.apply_viewport_click(id);
        }
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.select(None);
            self.clear_highlights();
        }
        // The last cell hovered stays inspected (and outlined) until another is hovered, so the
        // panel's links to it remain clickable.
        if views.mesh
            && let Some(pos) = canvas.response.hover_pos()
            && let Some(cell) = self.cell_at(&view, rect, pos)
        {
            self.hovered_cell = Some(cell);
        }
        if self.show_labels && self.labels_layer_visible {
            self.draw_labels(ui, &view, rect);
        }
        if views.mesh {
            self.draw_legend(ui, rect);
        }
    }

    /// Feature labels (and the selection's) projected onto the view; drawn on top, no depth.
    fn draw_labels(&self, ui: &egui::Ui, view: &PhysicalView, rect: egui::Rect) {
        let painter = ui.painter().with_clip_rect(rect);
        let vp = ViewportPalette::of_ui(ui);
        let label = |item: &InspectItem, color: Rgba, strong: bool| {
            let top = Vector3::new(
                (item.aabb.min.x + item.aabb.max.x) * 0.5,
                (item.aabb.min.y + item.aabb.max.y) * 0.5,
                item.aabb.max.z,
            );
            let Some(pos) = view.project_to_rect(rect, v32(top)) else {
                return;
            };
            if !rect.contains(pos) {
                return;
            }
            let [r, g, b, _] = vp.ink(color).map(|c| (c * 255.0) as u8);
            let text = item
                .label
                .split_once(" \"")
                .map_or(item.label.as_str(), |(_, rest)| rest.trim_end_matches('"'));
            let font = egui::FontId::proportional(if strong { 13.0 } else { 11.0 });
            let galley =
                painter.layout_no_wrap(text.to_owned(), font, egui::Color32::from_rgb(r, g, b));
            let at = pos + egui::vec2(6.0, -galley.size().y - 2.0);
            painter.rect_filled(
                egui::Rect::from_min_size(at, galley.size()).expand(2.0),
                3.0,
                vp.plate,
            );
            painter.galley(at, galley, vp.text);
        };
        if self.show_feature_gizmos {
            for item in self
                .inspector
                .items
                .iter()
                .filter(|i| i.stage == Stage::Feature)
            {
                let strong = self.selected == Some(item.id);
                label(item, feature_color(item.kind), strong);
            }
        }
        if let Some(id) = self.selected
            && let Some(item) = self.inspector.items_for(id).find(|i| i.stage == Stage::Csg)
        {
            label(item, GIZMO_SELECTED, true);
        }
    }

    /// Full grid box and the PML-free interior box, in metres.
    fn domain_boxes(&self) -> Option<(Aabb, Aabb)> {
        let grid = &self.report()?.grid;
        Some((grid.bounds(), grid.aabb(&grid.interior())))
    }

    /// The rectangle of grid line `coord` on `axis`, spanning `area` on the other two axes.
    fn plane_gizmo(
        list: &mut GizmoList,
        axis: Axis3D,
        coord: f64,
        area: &Aabb,
        color: Rgba,
        width: f32,
    ) {
        let (mut lo, mut hi) = (v32(area.min), v32(area.max));
        *lo.get_axis_mut(axis) = coord as f32;
        *hi.get_axis_mut(axis) = coord as f32;
        list.aabb(lo, hi, color, width);
    }

    /// Grading rulers on the three domain edges through the grid's min corner: each cell a
    /// segment coloured by its grading ratio (PML cells violet), each line a tick coloured by
    /// what placed it (anchors long, fill short).
    fn push_rulers(&self, list: &mut GizmoList, bounds: &Aabb) {
        let origin = v32(bounds.min);
        let diag = v32(bounds.max - bounds.min).magnitude();
        for axis in Axis3D::ALL {
            let lines = &self.mesh_lines[axis as usize];
            // Ticks point away from the domain along the next axis.
            let tick_axis = match axis {
                Axis3D::X => Axis3D::Y,
                Axis3D::Y => Axis3D::X,
                Axis3D::Z => Axis3D::X,
            };
            let mut tick_dir = Vector3::new(0.0f32, 0.0, 0.0);
            *tick_dir.get_axis_mut(tick_axis) = -1.0;
            let at = |c: f64| {
                let mut p = origin;
                *p.get_axis_mut(axis) = c as f32;
                p
            };
            for pair in lines.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                let color = if a.kind == LineKind::Boundary || b.kind == LineKind::Boundary {
                    PML_COLOR
                } else {
                    grading_heat(a.ratio().max(b.ratio()), self.ratio_limit)
                };
                list.line(at(a.coord), at(b.coord), color, 4.0);
            }
            for line in lines {
                let len = match line.kind {
                    LineKind::Anchor => 0.035,
                    LineKind::Fill => 0.015,
                    LineKind::Boundary => 0.01,
                } * diag;
                let p = at(line.coord);
                list.line(p, p + tick_dir * len, line_color(line), 1.5);
            }
        }
    }

    /// This frame's gizmos: the domain and rulers, every feature (thin), the selection and what
    /// it lowered into (thick), the op hovered in the painter's list, circuit glyphs, and the
    /// inspected cell.
    fn build_gizmos(&self) -> GizmoList {
        let mut list = GizmoList::default();
        if let Some((full, interior)) = self.domain_boxes() {
            if self.show_domain_boxes {
                list.aabb(
                    v32(interior.min),
                    v32(interior.max),
                    [0.75, 0.78, 0.85, 0.5],
                    1.0,
                );
                if full != interior {
                    list.aabb(v32(full.min), v32(full.max), PML_COLOR, 1.0);
                }
            }
            if self.show_rulers {
                self.push_rulers(&mut list, &full);
            }
            // Anchor planes the selection placed, and a line picked in the mesh table.
            if let (Some(id), Some(r)) = (self.selected, self.report()) {
                for (axis, anchor) in entity_anchors(&r.grid, id) {
                    Self::plane_gizmo(
                        &mut list,
                        axis,
                        anchor.coord,
                        &interior,
                        AXIS_COLORS[axis as usize],
                        1.0,
                    );
                }
            }
            if self.circuit_arrays().is_some() {
                if self.circuit_view.show_slice_glyphs {
                    self.push_slice_glyphs(&mut list);
                }
                if self.circuit_view.show_cell_glyphs {
                    self.push_cell_glyphs(&mut list);
                }
            }
            if let Some((axis, i)) = self.selected_line
                && let Some(line) = self.mesh_lines[axis as usize].get(i)
            {
                let mut color = AXIS_COLORS[axis as usize];
                color[3] = 1.0;
                Self::plane_gizmo(&mut list, axis, line.coord, &full, color, 2.5);
            }
        }
        if self.show_feature_gizmos {
            for item in self
                .inspector
                .items
                .iter()
                .filter(|i| i.stage == Stage::Feature)
            {
                push_item_gizmo(&mut list, item, feature_color(item.kind), 1.5);
            }
        }
        if let Some(id) = self
            .hovered_op
            .and_then(|i| self.painter_ops.get(i))
            .map(|o| SceneId::from(o.id))
            && Some(id) != self.selected
        {
            for item in self
                .inspector
                .items_for(id)
                .filter(|i| i.stage == Stage::Csg)
            {
                push_item_gizmo(&mut list, item, GIZMO_HOVERED, 1.5);
            }
        }
        if let Some(id) = self.selected {
            for item in self.inspector.items_for(id) {
                match (item.stage, item.kind) {
                    (Stage::Csg, _) => push_item_gizmo(&mut list, item, GIZMO_SELECTED, 2.5),
                    (Stage::Feature, _) => {
                        push_item_gizmo(&mut list, item, GIZMO_FEATURE_SELECTED, 3.0)
                    }
                    (Stage::Lowered, ItemKind::PecSheet { .. }) if self.show_lowered_gizmos => {
                        push_item_gizmo(&mut list, item, GIZMO_PEC_SHEET, 2.0)
                    }
                    (Stage::Lowered, _) if self.show_lowered_gizmos => {
                        push_item_gizmo(&mut list, item, GIZMO_LUMPED, 2.0)
                    }
                    _ => {}
                }
            }
        }
        if let Some(cell) = self.hovered_cell
            && let Some(r) = self.report()
        {
            let lines = &r.grid.lines;
            let lo = Vector3::new(
                lines.x[cell.cell.x],
                lines.y[cell.cell.y],
                lines.z[cell.cell.z],
            );
            let hi = Vector3::new(
                lines.x[cell.cell.x + 1],
                lines.y[cell.cell.y + 1],
                lines.z[cell.cell.z + 1],
            );
            list.aabb(v32(lo), v32(hi), [1.0, 1.0, 1.0, 0.9], 1.5);
        }
        list
    }

    /// Per-axis table of grid lines: position, adjacent cell widths, grading ratio, and what
    /// placed each line. Anchors of the selected entity are highlighted; clicking a row draws
    /// that grid plane.
    fn mesh_lines_ui(&mut self, ui: &mut egui::Ui) {
        let Some(geometry) = self.geometry.clone() else {
            return;
        };
        let scene = &geometry.scene;
        egui::CollapsingHeader::new("Mesh lines")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for axis in Axis3D::ALL {
                        ui.selectable_value(&mut self.mesh_axis, axis, axis.label());
                    }
                    if self.selected_line.is_some()
                        && ui
                            .small_button(icon_text(icons::ICON_CLOSE, "Clear plane"))
                            .clicked()
                    {
                        self.selected_line = None;
                    }
                });
                let axis = self.mesh_axis;
                let lines = &self.mesh_lines[axis as usize];
                let count = |k: LineKind| lines.iter().filter(|l| l.kind == k).count();
                let max_ratio = lines
                    .iter()
                    .filter(|l| l.kind != LineKind::Boundary)
                    .map(MeshLine::ratio)
                    .fold(1.0, f64::max);
                ui.label(
                    egui::RichText::new(format!(
                        "{} lines: {} anchors, {} fill, {} PML; max ratio {max_ratio:.3}",
                        lines.len(),
                        count(LineKind::Anchor),
                        count(LineKind::Fill),
                        count(LineKind::Boundary),
                    ))
                    .small(),
                );
                let selected_source = self.selected.map(AnchorSource::Declared);
                let from_selection =
                    |l: &MeshLine| selected_source.is_some_and(|s| l.sources.contains(&s));
                ui.label(
                    egui::RichText::new("   #   pos (mm)  below/above (µm)  ratio  why")
                        .monospace()
                        .small()
                        .weak(),
                );
                let row_h = ui.text_style_height(&egui::TextStyle::Small) + 2.0;
                let mut clicked = None;
                egui::ScrollArea::vertical()
                    .id_salt("mesh_lines_table")
                    .max_height(220.0)
                    .show_rows(ui, row_h, lines.len(), |ui, range| {
                        for line in &lines[range] {
                            let um = |w: Option<f64>| {
                                w.map_or("     -".to_owned(), |w| format!("{:>6.1}", w * 1e6))
                            };
                            let text = format!(
                                "{:>4} {:>9.4} {}/{} {:>6.3} {}",
                                line.index,
                                line.coord * 1e3,
                                um(line.cell_below),
                                um(line.cell_above),
                                line.ratio(),
                                kind_label(line),
                            );
                            let [r, g, b, _] = if from_selection(line) {
                                GIZMO_SELECTED
                            } else {
                                line_color(line)
                            }
                            .map(|c| (c * 255.0) as u8);
                            let rich = egui::RichText::new(text)
                                .monospace()
                                .small()
                                .color(legible(ui, egui::Color32::from_rgb(r, g, b)));
                            let selected = self.selected_line == Some((axis, line.index));
                            let mut resp = ui.selectable_label(selected, rich);
                            if !line.sources.is_empty() {
                                let why: Vec<String> = line
                                    .sources
                                    .iter()
                                    .map(|&src| describe_source(scene, src))
                                    .collect();
                                resp = resp.on_hover_text(why.join("\n"));
                            }
                            if resp.clicked() {
                                clicked = Some((!selected).then_some((axis, line.index)));
                            }
                        }
                    });
                if let Some(line) = clicked {
                    self.selected_line = line;
                }
            });
    }

    /// Features, the inspected cell, mesh lines, the equivalent circuit, and the selection's
    /// meshing trace.
    fn inspector_ui(&mut self, ui: &mut egui::Ui) {
        let Some(geometry) = self.geometry.clone() else {
            return;
        };
        let (scene, d, r) = (&geometry.scene, &geometry.discrete, &geometry.report);
        let mut select: Option<Option<SceneId>> = None;
        let mut clear_cell = false;

        egui::CollapsingHeader::new("Features")
            .default_open(true)
            .show(ui, |ui| {
                if scene.feature_ids().next().is_none() {
                    ui.label(egui::RichText::new("(none in this scene)").weak());
                }
                for id in scene.feature_ids() {
                    let selected = self.selected == Some(id);
                    if ui.selectable_label(selected, scene.describe(id)).clicked() {
                        select = Some(if selected { None } else { Some(id) });
                    }
                }
            });

        if let Some(cell) = self.hovered_cell {
            egui::CollapsingHeader::new("Inspected cell")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Last hovered with the mesh shown").small());
                        if ui
                            .small_button(icon_text(icons::ICON_CLOSE, "Clear"))
                            .clicked()
                        {
                            clear_cell = true;
                        }
                    });
                    let [i, j, k] = [cell.cell.x, cell.cell.y, cell.cell.z];
                    let lines = &r.grid.lines;
                    ui.monospace(format!("cell ({i}, {j}, {k})"));
                    ui.monospace(format!(
                        "x {:.3}..{:.3} mm\ny {:.3}..{:.3} mm\nz {:.3}..{:.3} mm",
                        lines.x[i] * 1e3,
                        lines.x[i + 1] * 1e3,
                        lines.y[j] * 1e3,
                        lines.y[j + 1] * 1e3,
                        lines.z[k] * 1e3,
                        lines.z[k + 1] * 1e3,
                    ));
                    let mat_name =
                        |m: MaterialId| scene.material(m).map_or("?", |m| m.name.as_str());
                    let composition = r.cell_composition(cell.cell);
                    if composition.len() > 1 {
                        let parts: Vec<String> = composition
                            .iter()
                            .map(|&(m, f)| format!("{} {:.0}%", mat_name(m), f * 100.0))
                            .collect();
                        ui.monospace(format!("mixed: {}", parts.join(" · ")));
                        ui.monospace(format!("dominant {}", mat_name(cell.material)));
                    } else {
                        ui.monospace(format!("material {}", mat_name(cell.material)));
                    }
                    ui.monospace(format!(
                        "eps_r {:.3}  sigma {:.3e}  mu_r {:.3}",
                        d.epsilon_r[[k, j, i]],
                        d.sigma_k[[k, j, i]],
                        d.mu_r[[k, j, i]],
                    ));
                    if let Some(owner) = cell.owner {
                        ui.horizontal(|ui| {
                            ui.monospace("owner");
                            if ui.link(scene.describe(owner)).clicked() {
                                select = Some(Some(owner.into()));
                            }
                        });
                    }
                    // Why the cell has this size: its six bounding grid lines.
                    ui.label(egui::RichText::new("Bounded by").small().strong());
                    for axis in Axis3D::ALL {
                        let lo = *cell.cell.get_axis(axis);
                        for idx in [lo, lo + 1] {
                            let Some(line) = self.mesh_lines[axis as usize].get(idx) else {
                                continue;
                            };
                            let why = if line.sources.is_empty() {
                                kind_label(line).to_owned()
                            } else {
                                line.sources
                                    .iter()
                                    .map(|&src| describe_source(scene, src))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            };
                            let text = format!(
                                "{}[{idx}] {:.3} mm  {why}",
                                axis.label(),
                                line.coord * 1e3
                            );
                            if ui
                                .add(
                                    egui::Label::new(egui::RichText::new(text).monospace().small())
                                        .sense(egui::Sense::click()),
                                )
                                .on_hover_text("Click to show this grid plane")
                                .clicked()
                            {
                                self.selected_line = Some((axis, idx));
                                self.mesh_axis = axis;
                            }
                        }
                    }
                });
        }

        if clear_cell {
            self.hovered_cell = None;
        }
        self.mesh_lines_ui(ui);
        self.circuit_ui(ui);

        if let Some(id) = self.selected {
            egui::CollapsingHeader::new("Selection")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(scene.describe(id)).small().strong());
                        if ui
                            .small_button(icon_text(icons::ICON_CLOSE, "Clear"))
                            .clicked()
                        {
                            select = Some(None);
                        }
                    });
                    egui::ScrollArea::horizontal()
                        .id_salt("inspector_explain")
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(r.trace(id).map_or_else(
                                        || format!("{id}: not meshed"),
                                        |t| t.to_string(),
                                    ))
                                    .monospace()
                                    .small(),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );
                        });
                });
        }

        if let Some(sel) = select {
            self.select(sel);
        }
    }

    /// Bakes the meshed scene on the UI's GPU and starts reading back every R, C, and L.
    fn start_circuit_bake(&mut self) {
        let (Some(discrete), Some(gpu)) = (self.discrete(), &self.gpu) else {
            return;
        };
        let started = discrete
            .bake_simulation(gpu.stream(Some("geometry_circuit_bake")))
            .and_then(|sim| PendingCircuit::start(&sim).map(|p| (sim, p)));
        match started {
            Ok((sim, pending)) => {
                self.circuit.pending = Some((sim, pending, self.generation));
                self.circuit.error = None;
            }
            Err(err) => self.circuit.error = Some(err.to_string()),
        }
    }

    /// Polls an in-flight bake; requests a repaint while waiting.
    fn poll_circuit(&mut self, ctx: &egui::Context) {
        let Some((sim, pending, generation)) = &mut self.circuit.pending else {
            return;
        };
        sim.context().poll_once();
        match pending.try_take() {
            Ok(Some(arrays)) => {
                let generation = *generation;
                self.circuit.pending = None;
                self.circuit.arrays = Some((arrays, generation));
                self.circuit.texture = None;
            }
            Ok(None) => ctx.request_repaint(),
            Err(err) => {
                self.circuit.pending = None;
                self.circuit.error = Some(err.to_string());
            }
        }
    }

    /// The circuit arrays, if they belong to the current geometry.
    fn circuit_arrays(&self) -> Option<&CircuitArrays> {
        self.circuit
            .arrays
            .as_ref()
            .filter(|(_, g)| *g == self.generation && self.geometry.is_some())
            .map(|(a, _)| a)
    }

    fn circuit_slice(&self) -> Option<CircuitSlice> {
        let v = self.circuit_view;
        Some(
            self.circuit_arrays()?
                .slice(v.quantity, v.axis, v.normal, v.plane),
        )
    }

    /// World-space glyph for an element: an edge's own segment, or a short segment through a
    /// face centre along its normal (the face's magnetic current direction).
    fn element_glyph(
        &self,
        faces: bool,
        axis: Axis3D,
        idx: Vector3<usize>,
    ) -> Option<(Vector3<f32>, Vector3<f32>)> {
        let lines = &self.report()?.grid.lines;
        let node = |a: Axis3D| lines.get_axis(a).get(*idx.get_axis(a)).copied();
        let mut p = Vector3::new(node(Axis3D::X)?, node(Axis3D::Y)?, node(Axis3D::Z)?);
        if !faces {
            let mut q = p;
            *q.get_axis_mut(axis) = lines.get_axis(axis).get(*idx.get_axis(axis) + 1).copied()?;
            return Some((v32(p), v32(q)));
        }
        let (u, w) = axis.curl_axes();
        let mut half = f64::INFINITY;
        for a in [u, w] {
            let i = *idx.get_axis(a);
            let (lo, hi) = (lines.get_axis(a)[i], *lines.get_axis(a).get(i + 1)?);
            *p.get_axis_mut(a) = 0.5 * (lo + hi);
            half = half.min(0.3 * (hi - lo));
        }
        let mut e = Vector3::new(0.0, 0.0, 0.0);
        *e.get_axis_mut(axis) = half;
        Some((v32(p - e), v32(p + e)))
    }

    /// The slice's elements in 3D, coloured by value (capped to keep the gizmo list small).
    fn push_slice_glyphs(&self, list: &mut GizmoList) {
        let Some(slice) = self.circuit_slice() else {
            return;
        };
        let range = slice_log_range(&slice);
        let faces = slice.quantity.on_faces();
        let (rows, cols) = slice.values.dim();
        let step = ((rows * cols) as f64 / 40_000.0).sqrt().ceil().max(1.0) as usize;
        for r in (0..rows).step_by(step) {
            for c in (0..cols).step_by(step) {
                let mut idx = Vector3::new(0, 0, 0);
                *idx.get_axis_mut(slice.normal) = slice.plane;
                *idx.get_axis_mut(slice.row_axis) = r;
                *idx.get_axis_mut(slice.col_axis) = c;
                let v = slice.values[[r, c]];
                if let Some((a, b)) = self.element_glyph(faces, slice.axis, idx) {
                    list.line(a, b, circuit_color(slice.quantity, v, range), 2.0);
                }
            }
        }
    }

    /// The inspected cell's 12 edges (R or C) or 6 faces (L), coloured on the slice's scale.
    fn push_cell_glyphs(&self, list: &mut GizmoList) {
        let (Some(cell), Some(arrays)) = (self.hovered_cell, self.circuit_arrays()) else {
            return;
        };
        let q = self.circuit_view.quantity;
        let range = self.circuit_slice().as_ref().and_then(slice_log_range);
        let cc = arrays.cell(cell.cell);
        let elements = if q.on_faces() { &cc.faces } else { &cc.edges };
        for e in elements {
            let v = match q {
                CircuitQuantity::Resistance => e.resistance,
                CircuitQuantity::Capacitance => e.capacitance,
                CircuitQuantity::Inductance => e.inductance,
            };
            if let (Some(v), Some((a, b))) = (v, self.element_glyph(q.on_faces(), e.axis, e.index))
            {
                list.line(a, b, circuit_color(q, v, range), 4.0);
            }
        }
    }

    /// The circuit section: bake status, family and slice pickers, a heatmap of the slice with
    /// hover readout, and the inspected cell's 18 element values.
    fn circuit_ui(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Equivalent circuit")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let busy = self.circuit.pending.is_some();
                    let enabled = self.gpu.is_some() && self.geometry.is_some() && !busy;
                    if ui
                        .add_enabled(enabled, egui::Button::new("Bake & read back"))
                        .on_hover_text(
                            "Bakes the meshed scene on the GPU and reads back every edge R/C and \
                             face L the solver uses (PEC and lumped overrides included)",
                        )
                        .clicked()
                    {
                        self.start_circuit_bake();
                    }
                    crate::ui::checkbox(ui, &mut self.circuit_auto_bake, "Auto")
                        .on_hover_text("Bake again whenever the scenario changes");
                    if busy {
                        ui.spinner();
                    }
                });
                if let Some(err) = &self.circuit.error {
                    ui.colored_label(Tone::Fail.in_ui(ui), err);
                }
                if self.circuit.arrays.is_some() && self.circuit_arrays().is_none() {
                    ui.label(
                        egui::RichText::new("Stale: the scene changed since the bake.")
                            .small()
                            .weak(),
                    );
                }
                let Some(size) = self.circuit_arrays().map(|a| a.size) else {
                    return;
                };

                let v = &mut self.circuit_view;
                ui.horizontal(|ui| {
                    for q in CircuitQuantity::ALL {
                        ui.selectable_value(&mut v.quantity, q, q.label());
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(if v.quantity.on_faces() {
                        "normal"
                    } else {
                        "along"
                    });
                    for a in Axis3D::ALL {
                        ui.selectable_value(&mut v.axis, a, a.label());
                    }
                    ui.separator();
                    ui.label("slice ⊥");
                    for a in Axis3D::ALL {
                        ui.selectable_value(&mut v.normal, a, a.label());
                    }
                });
                let extent = *v.quantity.shape(v.axis, size).get_axis(v.normal);
                v.plane = v.plane.min(extent.saturating_sub(1));
                ui.add(crate::ui::slider(&mut v.plane, 0..=extent.saturating_sub(1)).text("plane"));
                ui.horizontal(|ui| {
                    crate::ui::checkbox(ui, &mut v.show_slice_glyphs, "Slice in 3D");
                    crate::ui::checkbox(ui, &mut v.show_cell_glyphs, "Cell glyphs");
                });

                let Some(slice) = self.circuit_slice() else {
                    return;
                };
                let range = slice_log_range(&slice);
                let view = self.circuit_view;
                let stale = self
                    .circuit
                    .texture
                    .as_ref()
                    .is_none_or(|(_, v, g)| *v != view || *g != self.generation);
                if stale {
                    let (rows, cols) = slice.values.dim();
                    // Row 0 at the bottom, so +row points up like the 3D axes.
                    let pixels = (0..rows)
                        .rev()
                        .flat_map(|r| (0..cols).map(move |c| (r, c)))
                        .map(|(r, c)| {
                            rgba_to_color32(circuit_color(
                                slice.quantity,
                                slice.values[[r, c]],
                                range,
                            ))
                        })
                        .collect();
                    let image = egui::ColorImage::new([cols, rows], pixels);
                    let tex = ui.ctx().load_texture(
                        "geometry_circuit_slice",
                        image,
                        egui::TextureOptions::NEAREST,
                    );
                    self.circuit.texture = Some((tex, view, self.generation));
                }
                let Some((tex, _, _)) = &self.circuit.texture else {
                    return;
                };
                let (rows, cols) = slice.values.dim();
                let width = ui.available_width().min(280.0);
                let height = (width * rows as f32 / cols.max(1) as f32).min(260.0);
                let resp = ui.add(
                    egui::Image::new((tex.id(), egui::vec2(width, height)))
                        .sense(egui::Sense::hover()),
                );
                if let Some(pos) = resp.hover_pos() {
                    let u = ((pos.x - resp.rect.left()) / resp.rect.width() * cols as f32) as usize;
                    let w =
                        ((resp.rect.bottom() - pos.y) / resp.rect.height() * rows as f32) as usize;
                    let (r, c) = (w.min(rows - 1), u.min(cols - 1));
                    let value = slice.values[[r, c]];
                    resp.on_hover_text(format!(
                        "{}{}[{} = {r}, {} = {c}]: {}",
                        match slice.quantity {
                            CircuitQuantity::Resistance => "R",
                            CircuitQuantity::Capacitance => "C",
                            CircuitQuantity::Inductance => "L",
                        },
                        slice.axis.label().to_lowercase(),
                        slice.row_axis.label(),
                        slice.col_axis.label(),
                        format_circuit_value(slice.quantity, value),
                    ));
                }
                let fmt = |x: f32| format_circuit_value(slice.quantity, 10f32.powf(x));
                ui.label(
                    egui::RichText::new(match range {
                        Some((lo, hi)) => format!(
                            "{} x {} ({} down, {} across); log scale {} .. {}",
                            rows,
                            cols,
                            slice.row_axis.label(),
                            slice.col_axis.label(),
                            fmt(lo),
                            fmt(hi)
                        ),
                        None => format!("{rows} x {cols}: no finite values"),
                    })
                    .small(),
                );

                if let (Some(cell), Some(arrays)) = (self.hovered_cell, self.circuit_arrays()) {
                    ui.label(egui::RichText::new("Inspected cell").small().strong());
                    let cc = arrays.cell(cell.cell);
                    for e in &cc.edges {
                        let idx = e.index;
                        ui.monospace(
                            egui::RichText::new(format!(
                                "{}-edge ({}, {}, {})  R {}  C {}",
                                e.axis.label(),
                                idx.x,
                                idx.y,
                                idx.z,
                                format_circuit_value(
                                    CircuitQuantity::Resistance,
                                    e.resistance.unwrap_or(f32::NAN)
                                ),
                                format_circuit_value(
                                    CircuitQuantity::Capacitance,
                                    e.capacitance.unwrap_or(f32::NAN)
                                ),
                            ))
                            .small(),
                        );
                    }
                    for f in &cc.faces {
                        let idx = f.index;
                        ui.monospace(
                            egui::RichText::new(format!(
                                "{}-face ({}, {}, {})  L {}",
                                f.axis.label(),
                                idx.x,
                                idx.y,
                                idx.z,
                                format_circuit_value(
                                    CircuitQuantity::Inductance,
                                    f.inductance.unwrap_or(f32::NAN)
                                ),
                            ))
                            .small(),
                        );
                    }
                }
            });
    }

    /// Returns the active PCB colour theme used by `Layer` and `Net` colouring modes.
    pub fn pcb_theme(&self) -> PcbTheme {
        self.pcb_theme
    }

    /// Switches the active PCB colour theme live (re-evaluates colours on the next frame with
    /// zero re-meshing or CSG geometry rebuild).
    pub fn set_pcb_theme(&mut self, theme: PcbTheme) {
        if self.pcb_theme != theme {
            self.pcb_theme = theme;
            self.cell_colors_key = None;
        }
    }

    /// Resolves the semantic RGB override (`[r, g, b, 1.0]`) for `id` under the current
    /// `color_by` mode (`Layer` or `Net`), or `None` when material colour should be used.
    fn semantic_shape_color(&self, scene: &ContinuousScene, id: ShapeId) -> Option<Rgba> {
        let meta = scene.meta(id)?;
        let pal = self.pcb_theme.palette();
        match self.color_by {
            ColorBy::Layer => {
                if let Some(c) = meta.color {
                    return Some(c);
                }
                match meta.role {
                    ec_fdtd_3d::ShapeRole::Dielectric => None,
                    ec_fdtd_3d::ShapeRole::Via => Some(pal.via_rgba()),
                    ec_fdtd_3d::ShapeRole::Pour
                    | ec_fdtd_3d::ShapeRole::Trace
                    | ec_fdtd_3d::ShapeRole::Pad
                    | ec_fdtd_3d::ShapeRole::Other => {
                        let is_pour = meta.role == ec_fdtd_3d::ShapeRole::Pour;
                        let layer_idx = meta.layer_index.map(usize::from).or_else(|| {
                            meta.layer
                                .as_deref()
                                .and_then(PcbPalette::layer_index_from_name)
                        });
                        if let Some(idx) = layer_idx {
                            Some(pal.copper_rgba(idx, is_pour))
                        } else {
                            meta.layer
                                .as_deref()
                                .map(|name| named_palette_color(pal, name))
                        }
                    }
                }
            }
            ColorBy::Net => {
                if meta.role == ec_fdtd_3d::ShapeRole::Dielectric {
                    return None;
                }
                meta.net.as_deref().map(|n| net_palette_color(pal, n))
            }
            _ => None,
        }
    }

    /// Whether any highlight filter (net, layer, role, or tag/label) is currently active.
    pub fn has_highlight_filter(&self) -> bool {
        self.highlighted_net.is_some()
            || self.highlighted_layer.is_some()
            || self.highlighted_role.is_some()
            || self.highlighted_tag.is_some()
    }

    /// Whether any per-layer or per-role visibility or opacity override is currently active.
    pub fn has_visibility_or_opacity_filter(&self) -> bool {
        !self.hidden_layers.is_empty()
            || !self.hidden_roles.is_empty()
            || !self.layer_opacity.is_empty()
            || !self.role_opacity.is_empty()
    }

    /// Clears all highlight filters (net, layer, role, tag).
    pub fn clear_highlights(&mut self) {
        self.highlighted_net = None;
        self.highlighted_layer = None;
        self.highlighted_role = None;
        self.highlighted_tag = None;
    }

    /// Clears all per-layer and per-role visibility and opacity overrides.
    pub fn clear_visibility_filters(&mut self) {
        self.hidden_layers.clear();
        self.hidden_roles.clear();
        self.layer_opacity.clear();
        self.role_opacity.clear();
    }

    /// Whether `id` is hidden by a per-layer or per-role visibility filter.
    fn is_shape_hidden_by_filter(&self, scene: &ContinuousScene, id: ShapeId) -> bool {
        let Some(meta) = scene.meta(id) else {
            return self.hidden_roles.contains(&ShapeRole::Other);
        };
        if self.hidden_roles.contains(&meta.role) {
            return true;
        }
        if let Some(layer) = meta.layer.as_deref()
            && self.hidden_layers.contains(layer)
        {
            return true;
        }
        false
    }

    /// Combined per-layer and per-role opacity multiplier in `[0.0, 1.0]` for `id`.
    fn shape_filter_opacity(&self, scene: &ContinuousScene, id: ShapeId) -> f32 {
        let Some(meta) = scene.meta(id) else {
            return self
                .role_opacity
                .get(&ShapeRole::Other)
                .copied()
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
        };
        let layer_a = meta
            .layer
            .as_deref()
            .and_then(|l| self.layer_opacity.get(l).copied())
            .unwrap_or(1.0);
        let role_a = self.role_opacity.get(&meta.role).copied().unwrap_or(1.0);
        (layer_a * role_a).clamp(0.0, 1.0)
    }

    /// Whether `id` matches the active net/layer/role/tag highlight filter (returns `true` if no
    /// filter is active).
    fn matches_highlight_filter(&self, scene: &ContinuousScene, id: ShapeId) -> bool {
        let meta = scene.meta(id);
        let net_ok = self
            .highlighted_net
            .as_deref()
            .is_none_or(|n| meta.and_then(|m| m.net.as_deref()) == Some(n));
        let layer_ok = self
            .highlighted_layer
            .as_deref()
            .is_none_or(|l| meta.and_then(|m| m.layer.as_deref()) == Some(l));
        let role_ok = self
            .highlighted_role
            .is_none_or(|r| meta.map_or(ShapeRole::Other, |m| m.role) == r);
        let tag_ok = self.highlighted_tag.as_deref().is_none_or(|q| {
            let needle = q.to_ascii_lowercase();
            scene
                .label_of(id)
                .is_some_and(|lbl| lbl.to_ascii_lowercase().contains(&needle))
        });
        net_ok && layer_ok && role_ok && tag_ok
    }

    /// Roles present among `Add` shapes in `scene`, in canonical display order.
    fn present_roles(scene: &ContinuousScene) -> Vec<ShapeRole> {
        let mut seen = HashSet::new();
        for (id, op) in scene.shape_ids().zip(scene.ops().iter()) {
            if matches!(op, CsgOp::Add { .. }) {
                let role = scene.meta(id).map_or(ShapeRole::Other, |m| m.role);
                seen.insert(role);
            }
        }
        ALL_SHAPE_ROLES
            .into_iter()
            .filter(|r| seen.contains(r))
            .collect()
    }

    /// Display colour swatch for a PCB layer name under the active theme.
    fn layer_swatch_color(&self, scene: &ContinuousScene, layer: &str) -> Rgba {
        let pal = self.pcb_theme.palette();
        scene
            .shape_ids()
            .find_map(|id| {
                let m = scene.meta(id)?;
                if m.layer.as_deref() != Some(layer) || m.role == ShapeRole::Pour {
                    return None;
                }
                self.semantic_shape_color(scene, id)
            })
            .or_else(|| {
                scene.shape_ids().find_map(|id| {
                    let m = scene.meta(id)?;
                    (m.layer.as_deref() == Some(layer))
                        .then(|| self.semantic_shape_color(scene, id))
                        .flatten()
                })
            })
            .unwrap_or_else(|| named_palette_color(pal, layer))
    }

    /// Per-cell colours for the current `color_by` mode (alpha from the material, so the
    /// dielectric opacity slider still applies), plus the legend. Empty in material mode when no
    /// highlight or layer/role filter is active.
    fn compute_cell_colors(&self) -> (Vec<u32>, Option<Legend>) {
        let Some(g) = self.geometry.as_deref() else {
            return (Vec::new(), None);
        };
        let (scene, d, raster) = (&g.scene, &g.discrete, &g.report);
        let visuals = self.effective_material_visuals();
        let alpha = |m: u16| visuals.get(m as usize).map_or(1.0, |v| v.color[3]);
        let mat_color = |m: u16| {
            visuals
                .get(m as usize)
                .map_or([0.5, 0.5, 0.5, 1.0], |v| v.color)
        };
        let pack = |m: u16, mut col: Rgba| {
            if m == MaterialId::AIR.0 {
                return 0;
            }
            col[3] = alpha(m).max(1.0 / 255.0);
            pack_rgba8(col)
        };
        let has_highlight = self.has_highlight_filter();
        let has_vis_filter = self.has_visibility_or_opacity_filter();
        let needs_cell_colors = has_highlight || has_vis_filter;

        match self.color_by {
            ColorBy::Material if !needs_cell_colors => (Vec::new(), None),
            ColorBy::Material | ColorBy::Layer | ColorBy::Net => {
                let n = raster.cell_materials.len();
                let mut colors = vec![0u32; 2 * n];
                let dim_col = [0.32, 0.34, 0.38, 0.35];
                let hl_col = [1.0, 0.86, 0.24, 1.0];

                // 1. Volumetric cells (0..N)
                for (i, (&m, owner)) in raster
                    .cell_materials
                    .iter()
                    .zip(raster.cell_owner.iter())
                    .enumerate()
                {
                    if m == MaterialId::AIR.0 {
                        continue;
                    }
                    if owner.is_some_and(|id| self.is_shape_hidden_by_filter(scene, id)) {
                        continue;
                    }
                    let filter_a = owner.map_or(1.0, |id| self.shape_filter_opacity(scene, id));
                    if filter_a <= 0.01 {
                        continue;
                    }
                    let base = owner
                        .and_then(|id| self.semantic_shape_color(scene, id))
                        .unwrap_or_else(|| mat_color(m));
                    let mut col = if has_highlight {
                        if owner.is_some_and(|id| self.matches_highlight_filter(scene, id)) {
                            hl_col
                        } else {
                            let is_cond = self
                                .material_meta
                                .get(m as usize)
                                .is_some_and(|mm| mm.is_conductor);
                            if is_cond { dim_col } else { base }
                        }
                    } else {
                        base
                    };
                    let base_a = if !has_highlight || col != dim_col {
                        alpha(m)
                    } else {
                        col[3]
                    };
                    col[3] = (base_a * filter_a).max(1.0 / 255.0);
                    colors[i] = pack_rgba8(col);
                }

                // 2. Zero-thickness PEC sheet faces (N..2*N)
                let sz = raster.grid.size;
                let stride_z = sz.x * sz.y;
                for plane in &raster.sheet_planes {
                    let p_idx = plane.plane_index;
                    let in_bounds = match plane.normal {
                        Axis3D::X => p_idx < sz.x,
                        Axis3D::Y => p_idx < sz.y,
                        Axis3D::Z => p_idx < sz.z,
                    };
                    if !in_bounds {
                        continue;
                    }
                    for iv in 0..plane.nv {
                        for iu in 0..plane.nu {
                            let Some(owner) = plane.owner(iu, iv) else {
                                continue;
                            };
                            let Some(m) = plane.get(iu, iv) else {
                                continue;
                            };
                            if m == MaterialId::AIR {
                                continue;
                            }
                            let (ix, iy, iz) = match plane.normal {
                                Axis3D::X => (p_idx, iu, iv),
                                Axis3D::Y => (iu, p_idx, iv),
                                Axis3D::Z => (iu, iv, p_idx),
                            };
                            if ix >= sz.x || iy >= sz.y || iz >= sz.z {
                                continue;
                            }
                            let cell_idx = iz * stride_z + iy * sz.x + ix;
                            let filter_a = self.shape_filter_opacity(scene, owner);
                            if self.is_shape_hidden_by_filter(scene, owner) || filter_a <= 0.01 {
                                colors[n + cell_idx] = PEC_SHEET_HIDDEN;
                                continue;
                            }
                            let base = self
                                .semantic_shape_color(scene, owner)
                                .unwrap_or([0.85, 0.65, 0.30, 1.0]);
                            let col = if has_highlight {
                                if self.matches_highlight_filter(scene, owner) {
                                    [hl_col[0], hl_col[1], hl_col[2], filter_a.max(1.0 / 255.0)]
                                } else {
                                    [
                                        base[0] * 0.35,
                                        base[1] * 0.35,
                                        base[2] * 0.35,
                                        (0.25 * filter_a).max(1.0 / 255.0),
                                    ]
                                }
                            } else {
                                [base[0], base[1], base[2], filter_a.max(1.0 / 255.0)]
                            };
                            colors[n + cell_idx] = pack_rgba8(col);
                        }
                    }
                }

                let pal = self.pcb_theme.palette();
                let legend = match self.color_by {
                    ColorBy::Layer => {
                        let swatches: Vec<(String, Rgba)> = scene
                            .layer_names()
                            .into_iter()
                            .map(|layer| {
                                let col = scene
                                    .shape_ids()
                                    .find_map(|id| {
                                        let m = scene.meta(id)?;
                                        if m.layer.as_deref() != Some(layer.as_str()) {
                                            return None;
                                        }
                                        // Prefer trace/pad swatch over darkened pour when both exist.
                                        if m.role == ec_fdtd_3d::ShapeRole::Pour {
                                            return None;
                                        }
                                        self.semantic_shape_color(scene, id)
                                    })
                                    .or_else(|| {
                                        scene.shape_ids().find_map(|id| {
                                            let m = scene.meta(id)?;
                                            (m.layer.as_deref() == Some(layer.as_str()))
                                                .then(|| self.semantic_shape_color(scene, id))
                                                .flatten()
                                        })
                                    })
                                    .unwrap_or_else(|| named_palette_color(pal, &layer));
                                (layer, col)
                            })
                            .collect();
                        (!swatches.is_empty()).then_some(Legend::Swatches(swatches))
                    }
                    ColorBy::Net => {
                        let swatches: Vec<(String, Rgba)> = scene
                            .net_names()
                            .into_iter()
                            .map(|net| {
                                let col = net_palette_color(pal, &net);
                                (net, col)
                            })
                            .collect();
                        (!swatches.is_empty()).then_some(Legend::Swatches(swatches))
                    }
                    _ => None,
                };
                (colors, legend)
            }
            ColorBy::Owner => {
                let colors = raster
                    .cell_materials
                    .iter()
                    .zip(raster.cell_owner.iter())
                    .map(|(&m, owner)| pack(m, owner.map_or([0.5, 0.5, 0.5, 1.0], entity_color)))
                    .collect();
                let mut counts = vec![0usize; scene.ops().len()];
                for id in raster.cell_owner.iter().flatten() {
                    counts[id.index()] += 1;
                }
                let swatches = scene
                    .shape_ids()
                    .zip(counts)
                    .filter(|&(_, n)| n > 0)
                    .map(|(id, n)| {
                        (
                            format!("{} ({n} cells)", scene.describe(id)),
                            entity_color(id),
                        )
                    })
                    .collect();
                (colors, Some(Legend::Swatches(swatches)))
            }
            ColorBy::Quantity(q) => {
                let values = cell_quantity(d, raster, q);
                let log = q == CellQuantity::SigmaK;
                let f = |v: f32| if log { v.max(SIGMA_FLOOR).log10() } else { v };
                let (lo, hi) =
                    solid_range(raster, &values).map_or((0.0, 1.0), |(a, b)| (f(a), f(b)));
                let span = hi - lo;
                let colors = raster
                    .cell_materials
                    .iter()
                    .zip(values.iter())
                    .map(|(&m, &v)| {
                        let t = if span > 1e-9 { (f(v) - lo) / span } else { 0.5 };
                        pack(m, colormap(t))
                    })
                    .collect();
                let title = ColorBy::Quantity(q).label();
                (colors, Some(Legend::Scale { title, lo, hi, log }))
            }
        }
    }

    /// Recomputes the cell colours if the mode, geometry, or material visuals changed.
    fn refresh_cell_colors(&mut self) {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for v in self.effective_material_visuals() {
            v.color.map(f32::to_bits).hash(&mut h);
            v.visible.hash(&mut h);
        }
        self.highlighted_net.hash(&mut h);
        self.highlighted_layer.hash(&mut h);
        self.highlighted_role.hash(&mut h);
        self.highlighted_tag.hash(&mut h);
        let mut hidden_layers: Vec<&str> = self.hidden_layers.iter().map(String::as_str).collect();
        hidden_layers.sort_unstable();
        hidden_layers.hash(&mut h);
        for role in ALL_SHAPE_ROLES {
            self.hidden_roles.contains(&role).hash(&mut h);
            self.role_opacity
                .get(&role)
                .map(|v| v.to_bits())
                .hash(&mut h);
        }
        let mut layer_opacities: Vec<(&str, u32)> = self
            .layer_opacity
            .iter()
            .map(|(k, v)| (k.as_str(), v.to_bits()))
            .collect();
        layer_opacities.sort_unstable();
        layer_opacities.hash(&mut h);
        let key = (self.color_by, self.generation, h.finish());
        if self.cell_colors_key != Some(key) {
            let (colors, legend) = self.compute_cell_colors();
            self.cell_colors = colors;
            self.legend = legend;
            self.cell_colors_key = Some(key);
            self.cell_colors_pending = true;
        }
    }

    /// The legend for the active colour-by mode, bottom-left of the 3D view.
    fn draw_legend(&self, ui: &egui::Ui, rect: egui::Rect) {
        let Some(legend) = &self.legend else {
            return;
        };
        let painter = ui.painter().with_clip_rect(rect);
        let font = egui::FontId::proportional(11.0);
        let vp = ViewportPalette::of_ui(ui);
        let text_color = vp.text;
        let pad = 8.0;
        match legend {
            Legend::Scale { title, lo, hi, log } => {
                let (w, h) = (180.0, 12.0);
                let bar = egui::Rect::from_min_size(
                    rect.left_bottom() + egui::vec2(pad + 6.0, -pad - 6.0 - h - 14.0),
                    egui::vec2(w, h),
                );
                painter.rect_filled(
                    bar.expand2(egui::vec2(6.0, 22.0))
                        .translate(egui::vec2(0.0, -4.0)),
                    4.0,
                    vp.plate,
                );
                let n = 48;
                for s in 0..n {
                    let x0 = bar.left() + w * s as f32 / n as f32;
                    let strip = egui::Rect::from_min_max(
                        egui::pos2(x0, bar.top()),
                        egui::pos2(x0 + w / n as f32 + 0.5, bar.bottom()),
                    );
                    painter.rect_filled(
                        strip,
                        0.0,
                        rgba_to_color32(colormap((s as f32 + 0.5) / n as f32)),
                    );
                }
                let fmt = |v: f32| {
                    if *log {
                        format!("{:.1e}", 10f32.powf(v))
                    } else {
                        format!("{v:.3}")
                    }
                };
                painter.text(
                    bar.left_top() - egui::vec2(0.0, 3.0),
                    egui::Align2::LEFT_BOTTOM,
                    *title,
                    font.clone(),
                    text_color,
                );
                painter.text(
                    bar.left_bottom() + egui::vec2(0.0, 2.0),
                    egui::Align2::LEFT_TOP,
                    fmt(*lo),
                    font.clone(),
                    text_color,
                );
                painter.text(
                    bar.right_bottom() + egui::vec2(0.0, 2.0),
                    egui::Align2::RIGHT_TOP,
                    fmt(*hi),
                    font,
                    text_color,
                );
            }
            Legend::Swatches(entries) => {
                let row = 15.0;
                let shown = entries.len().min(10);
                let height = row * shown as f32 + 6.0;
                let top_left = rect.left_bottom() + egui::vec2(pad, -pad - height);
                painter.rect_filled(
                    egui::Rect::from_min_size(top_left, egui::vec2(230.0, height)),
                    4.0,
                    vp.plate,
                );
                for (r, (label, color)) in entries.iter().take(shown).enumerate() {
                    let y = top_left.y + 3.0 + row * r as f32;
                    painter.rect_filled(
                        egui::Rect::from_min_size(
                            egui::pos2(top_left.x + 6.0, y + 2.0),
                            egui::vec2(10.0, 10.0),
                        ),
                        2.0,
                        rgba_to_color32(*color),
                    );
                    painter.text(
                        egui::pos2(top_left.x + 22.0, y),
                        egui::Align2::LEFT_TOP,
                        label,
                        font.clone(),
                        text_color,
                    );
                }
            }
        }
    }

    fn effective_material_visuals(&self) -> Vec<GpuMaterialVisual> {
        self.base_materials
            .iter()
            .zip(self.material_meta.iter())
            .map(|(base, meta)| {
                let mut v = *base;
                if meta.is_air {
                    return v;
                }
                if meta.is_conductor {
                    v.visible = u32::from(self.show_conductors);
                } else {
                    v.visible = u32::from(self.show_dielectrics);
                    v.color[3] = self.dielectric_opacity.clamp(0.05, 1.0);
                }
                v
            })
            .collect()
    }

    fn effective_op_overrides(&self) -> Vec<(f32, u32, [f32; 4])> {
        let scene = self.scene();
        let has_highlight = self.has_highlight_filter();
        self.painter_ops
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let hidden_by_solo = self.solo_op.is_some_and(|s| s != idx && item.is_add);
                let hidden_by_filter = item.is_add
                    && scene.is_some_and(|s| self.is_shape_hidden_by_filter(s, item.id));
                let filter_opacity = if item.is_add {
                    scene.map_or(1.0, |s| self.shape_filter_opacity(s, item.id))
                } else {
                    1.0
                };
                let mut flags = 0u32;
                if !item.visible || hidden_by_solo || hidden_by_filter || filter_opacity <= 0.01 {
                    flags |= OP_FLAG_HIDDEN;
                }
                let matches_filter = has_highlight
                    && item.is_add
                    && scene.is_some_and(|s| self.matches_highlight_filter(s, item.id));

                if self.hovered_op == Some(idx) || self.selected_op == Some(idx) || matches_filter {
                    flags |= OP_FLAG_HIGHLIGHT;
                }
                let base_opacity = item.opacity * filter_opacity;
                let opacity = if has_highlight && item.is_add && !matches_filter {
                    (base_opacity * 0.16).min(0.20)
                } else {
                    base_opacity
                };
                let color_override = if item.is_add
                    && let Some(s) = scene
                    && let Some(c) = self.semantic_shape_color(s, item.id)
                {
                    [c[0], c[1], c[2], 1.0]
                } else {
                    [0.0; 4]
                };
                (opacity, flags, color_override)
            })
            .collect()
    }

    /// Pushes this frame's materials, cutaway, cell colours, and gizmos into the composer's
    /// geometry layers, and applies a pending camera focus.
    pub fn sync_composer(&mut self, composer: &mut SceneComposer) {
        self.refresh_cell_colors();
        let push_cell_colors = std::mem::take(&mut self.cell_colors_pending);
        let visuals = self.effective_material_visuals();
        let overrides = self.effective_op_overrides();
        let offset = self.scene_offset(composer.frame.origin());
        let mut gizmos = self.build_gizmos().segments;
        for seg in &mut gizmos {
            for i in 0..3 {
                seg.a[i] -= offset[i];
                seg.b[i] -= offset[i];
            }
        }
        let mut gizmos = Some(gizmos);
        let pec_alpha = if self.show_conductors { 1.0 } else { 0.0 };
        for layer in &mut composer.layers {
            match layer {
                SceneLayer::Geometry(l) => {
                    l.clip_min = self.clip_min;
                    l.clip_max = self.clip_max;
                    l.set_material_visuals(&visuals);
                    l.set_op_overrides(&overrides);
                }
                SceneLayer::Mesh(l) => {
                    l.clip_min = self.clip_min;
                    l.clip_max = self.clip_max;
                    l.pec_color[3] = pec_alpha;
                    l.set_material_visuals(&visuals);
                    if push_cell_colors {
                        let colors = (!self.cell_colors.is_empty())
                            .then_some(self.cell_colors.as_slice());
                        l.set_cell_colors(colors);
                    }
                }
                SceneLayer::Overlay(o) => {
                    self.labels_layer_visible = o.visible && o.visibility.labels;
                    o.suppress_declared_features = self.geometry.is_some();
                }
                SceneLayer::Gizmos(l) => l.segments = gizmos.take().unwrap_or_default(),
                _ => {}
            }
        }
        if let Some(aabb) = self.focus.take()
            && let Some(report) = self.report()
        {
            let grid_size = report.grid.size;
            let camera = &mut composer.camera;
            composer.frame.focus_camera(
                camera,
                grid_size,
                v32(aabb.min) - offset,
                v32(aabb.max) - offset,
            );
        }
    }

    /// Marks the cell colours for pushing again (after the composer reloaded its geometry).
    pub fn repush_cell_colors(&mut self) {
        self.cell_colors_pending = true;
    }

    /// Backwards-compatible wrapper around [`Self::mesh_panel_ui`] with no overlay metadata.
    pub fn ui(&mut self, ui: &mut egui::Ui, composer: &mut SceneComposer) {
        self.mesh_panel_ui(ui, composer, None, 0);
    }

    /// The Mesh & diagnostics panel: grid summary, display & cutaway controls, colour-by,
    /// grading rulers, mesh lines, equivalent circuit, inspected cell, and painter's list.
    pub fn mesh_panel_ui(
        &mut self,
        ui: &mut egui::Ui,
        composer: &mut SceneComposer,
        overlay: Option<&crate::overlays::SceneOverlay>,
        current_step: usize,
    ) {
        self.set_pcb_theme(pcb_stackup::ui::active_pcb_theme(ui.ctx()));
        self.poll_circuit(ui.ctx());
        if self.geometry.is_none() {
            if let Some(ov) = overlay {
                crate::ui::chrome::card(ui, Some("Simulation grid"), |ui| {
                    crate::ui::info::sim_setup_grid(
                        ui,
                        "workbench:mesh_setup_grid",
                        ov,
                        current_step,
                    );
                });
                ui.add_space(4.0);
            }
            ui.label(
                egui::RichText::new(
                    "This scenario is built cell by cell, so it has no declared scene to inspect.",
                )
                .weak(),
            );
            return;
        }

        ui.horizontal_wrapped(|ui| {
            for layer in &mut composer.layers {
                if matches!(
                    layer,
                    SceneLayer::Geometry(_) | SceneLayer::Mesh(_) | SceneLayer::Gizmos(_)
                ) {
                    let mut visible = layer.visible();
                    if crate::ui::checkbox(ui, &mut visible, layer.name()).changed() {
                        layer.set_visible(visible);
                    }
                }
            }
        });
        ui.label(
            egui::RichText::new(
                "Click in the 3D view to select. With the mesh shown, hover to inspect a cell.",
            )
            .small()
            .weak(),
        );

        if let Some(s) = &self.summary {
            egui::CollapsingHeader::new("Yee grid")
                .default_open(true)
                .show(ui, |ui| {
                    for warn in &self.warnings {
                        ui.colored_label(
                            Tone::Warn.in_ui(ui),
                            icon_text(icons::ICON_WARNING, warn),
                        );
                    }
                    ui.label(format!(
                        "Cells: {} × {} × {} ({})",
                        s.size.x, s.size.y, s.size.z, s.total_cells
                    ));
                    for (axis, i) in [("dx", 0), ("dy", 1), ("dz", 2)] {
                        ui.label(format!(
                            "{axis}: {:.3}..{:.3} mm (max r = {:.2})",
                            s.min_spacing_mm[i], s.max_spacing_mm[i], s.max_ratio[i]
                        ));
                    }
                    ui.label(format!(
                        "CFL dt: {:.3} ps | PEC sheets: {}",
                        s.dt_ps, s.pec_sheet_count
                    ));
                });
        }

        egui::CollapsingHeader::new("Display & cutaway")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    crate::ui::checkbox(ui, &mut self.show_dielectrics, "Dielectrics");
                    crate::ui::checkbox(ui, &mut self.show_conductors, "Conductors / PEC");
                });
                if self.show_dielectrics {
                    ui.add(
                        crate::ui::slider(&mut self.dielectric_opacity, 0.05..=1.0)
                            .text("Dielectric opacity")
                            .fixed_decimals(2),
                    );
                }
                ui.horizontal_wrapped(|ui| {
                    crate::ui::checkbox(ui, &mut self.show_feature_gizmos, "Feature gizmos");
                    crate::ui::checkbox(ui, &mut self.show_lowered_gizmos, "Lowered items");
                    crate::ui::checkbox(ui, &mut self.show_labels, "Labels");
                    crate::ui::checkbox(ui, &mut self.show_rulers, "Grading rulers")
                        .on_hover_text(
                            "Cells along the domain edges coloured by grading ratio (green 1 → \
                             red at the limit, violet PML); ticks per grid line, long for anchors \
                             (white op, cyan feature, pink override)",
                        );
                    crate::ui::checkbox(ui, &mut self.show_domain_boxes, "Domain / PML");
                });
                if self.show_rulers {
                    ui.add(
                        crate::ui::slider(&mut self.ratio_limit, 1.05..=2.0)
                            .text("Ratio limit")
                            .fixed_decimals(2),
                    )
                    .on_hover_text("The grading ratio the rulers show red at");
                }
                ui.horizontal(|ui| {
                    ui.label("Colour by");
                    egui::ComboBox::from_id_salt("geom_color_by")
                        .selected_text(self.color_by.label())
                        .show_ui(ui, |ui| {
                            for mode in ColorBy::ALL {
                                ui.selectable_value(&mut self.color_by, mode, mode.label());
                            }
                        });
                })
                .response
                .on_hover_text(
                    "Material, PCB Layer, and Netlist apply to both Analytical Geometry and \
                     Meshed Yee Grid. εr/σ/μr and mixed cells apply to the Mesh layer.",
                );
                for (axis_i, label) in [(0, "Clip X"), (1, "Clip Y"), (2, "Clip Z")] {
                    ui.horizontal(|ui| {
                        ui.label(label);
                        ui.add(
                            crate::ui::slider(&mut self.clip_min[axis_i], 0.0..=0.95)
                                .max_decimals(2)
                                .show_value(false),
                        );
                        ui.add(
                            crate::ui::slider(&mut self.clip_max[axis_i], 0.05..=1.0)
                                .max_decimals(2)
                                .show_value(false),
                        );
                        if self.clip_min[axis_i] >= self.clip_max[axis_i] {
                            self.clip_min[axis_i] = (self.clip_max[axis_i] - 0.05).max(0.0);
                        }
                    });
                }
                if ui
                    .small_button(icon_text(icons::ICON_RESTART_ALT, "Reset cutaway"))
                    .clicked()
                {
                    self.clip_min = [0.0, 0.0, 0.0];
                    self.clip_max = [1.0, 1.0, 1.0];
                }
            });

        egui::CollapsingHeader::new("Painter's list (CSG ops)")
            .default_open(true)
            .show(ui, |ui| self.painter_list_ui(ui));

        self.inspector_ui(ui);
    }

    fn painter_list_ui(&mut self, ui: &mut egui::Ui) {
        self.hovered_op = None;
        for idx in 0..self.painter_ops.len() {
            let is_selected = self.selected_op == Some(idx);
            let is_solo = self.solo_op == Some(idx);
            let item_color = self.painter_ops[idx].color;
            let is_add = self.painter_ops[idx].is_add;
            let item_aabb = self.painter_ops[idx].aabb;
            let id = SceneId::from(self.painter_ops[idx].id);

            let mut is_clicked = false;
            let mut is_hovered = false;
            let mut is_focused = false;
            let mut is_solo_view = false;

            let responses = egui::Sides::new().shrink_left().show(
                ui,
                |ui| ui.horizontal(|ui| {
                    crate::ui::checkbox(ui, &mut self.painter_ops[idx].visible, "");
                    let badge = if is_add { "+" } else { "-" };
                    ui.colored_label(rgba_to_color32(item_color), badge);
                    let label = ui
                        .selectable_label(is_selected, format!("{id} {}", self.painter_ops[idx].label))
                        .on_hover_text(format!("{id}, painter position {idx}"));
                    if label.clicked() {
                        is_clicked = true;
                    }
                    if label.hovered() {
                        is_hovered = true;
                    }
                }),
                |ui| ui.horizontal(|ui| {
                    if ui
                        .small_button(icons::ICON_VISIBILITY)
                        .on_hover_text("Focus camera on this primitive")
                        .clicked()
                    {
                        is_focused = true;
                    }
                    if is_add {
                        let solo_btn = ui
                            .selectable_label(is_solo, icons::ICON_CROP_FREE)
                            .on_hover_text("Solo / isolate this primitive");
                        if solo_btn.clicked() {
                            is_solo_view = true;
                        }
                    }
                }),
            );

            if is_clicked {
                self.select((!is_selected).then_some(id));
            }

            if is_hovered {
                self.hovered_op = Some(idx);
            }

            if is_focused {
                self.focus = Some(item_aabb);
                self.select(Some(id));
            }

            if is_solo_view {
                self.solo_op = if is_solo { None } else { Some(idx) };
            }

            let responses = [responses.0, responses.1];
            if responses.iter().any(|res| res.response.hovered()) {
                self.hovered_op = Some(idx);
            }

            if is_selected && is_add {
                ui.indent(format!("op_opacity_{idx}"), |ui| {
                    ui.add(
                        crate::ui::slider(&mut self.painter_ops[idx].opacity, 0.0..=1.0)
                            .text("Op opacity")
                            .fixed_decimals(2),
                    );
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use ec_fdtd_scenarios::ScenarioId;

    use super::*;
    use crate::camera::Camera3D;

    /// The inspector loaded with a scenario's declared scene.
    fn inspect(id: ScenarioId) -> GeometryInspector {
        let (scene, discrete, report) = id
            .default_config()
            .compile_scene()
            .expect("a declared scenario")
            .unwrap();
        let mut inspector = GeometryInspector::default();
        assert!(inspector.set_geometry(Some(Arc::new(SceneGeometry {
            scene,
            discrete,
            report,
        }))));
        inspector
    }

    /// A view of the whole grid, as the scene viewport frames it.
    fn fitted_view(inspector: &GeometryInspector, aspect: f32) -> PhysicalView {
        let bounds = inspector.report().unwrap().grid.bounds();
        let (lo, hi) = (v32(bounds.min), v32(bounds.max));
        Camera3D::fit_to_physical_bounds(lo, hi).physical_view(lo, hi, aspect)
    }

    #[test]
    fn declared_scenarios_are_inspectable() {
        for id in [
            ScenarioId::Microstrip50OhmFr4,
            ScenarioId::DiffPair100OhmFr4,
            ScenarioId::PatchAntenna10Ghz,
        ] {
            let mut inspector = inspect(id);
            // Only selection gizmos below.
            inspector.show_rulers = false;
            inspector.show_domain_boxes = false;
            let scene = inspector.scene().unwrap();
            let n_features = scene.feature_ids().count();
            let feature_items = inspector
                .inspector
                .items
                .iter()
                .filter(|i| i.stage == Stage::Feature)
                .count();
            assert_eq!(feature_items, n_features, "{id:?}");
            assert!(n_features > 0, "{id:?}: expected features");

            // Every selectable declaration has a trace and gizmos.
            let ids: Vec<SceneId> = scene
                .shape_ids()
                .map(SceneId::from)
                .chain(scene.feature_ids())
                .collect();
            for sid in ids {
                assert!(
                    inspector.report().unwrap().trace(sid).is_some(),
                    "{id:?}: {sid}"
                );
                inspector.select(Some(sid));
                assert!(
                    !inspector.build_gizmos().is_empty(),
                    "{id:?}: no gizmos for {sid}"
                );
            }
        }
    }

    #[test]
    fn the_same_geometry_is_not_reloaded_and_none_clears() {
        let mut inspector = inspect(ScenarioId::Microstrip50OhmFr4);
        let geometry = inspector.geometry().cloned();
        let generation = inspector.generation;
        assert!(!inspector.set_geometry(geometry));
        assert_eq!(inspector.generation, generation);
        assert!(inspector.set_geometry(None));
        assert!(inspector.build_gizmos().is_empty());
        assert!(inspector.painter_ops.is_empty());
    }

    #[test]
    fn rulers_cover_every_line_and_selection_adds_anchor_planes() {
        let mut inspector = inspect(ScenarioId::DiffPair100OhmFr4);
        let grid = inspector.report().unwrap().grid.clone();
        for axis in Axis3D::ALL {
            assert_eq!(
                inspector.mesh_lines[axis as usize].len(),
                grid.lines.get_axis(axis).len()
            );
        }

        inspector.show_domain_boxes = false;
        inspector.show_feature_gizmos = false;
        let rulers = inspector.build_gizmos().segments.len();
        // One segment per cell plus one tick per line, on each axis.
        let expected: usize = inspector.mesh_lines.iter().map(|l| 2 * l.len() - 1).sum();
        assert_eq!(rulers, expected);

        // The shape anchoring the most planes (a trace: its sheet or slab and four edges).
        let trace = inspector
            .scene()
            .unwrap()
            .shape_ids()
            .map(SceneId::from)
            .max_by_key(|&id| entity_anchors(&grid, id).len())
            .unwrap();
        inspector.select(Some(trace));
        inspector.show_lowered_gizmos = false;
        let with_sel = inspector.build_gizmos().segments.len();
        let planes = entity_anchors(&grid, trace).len();
        assert!(
            planes >= 5,
            "a trace anchors its plane and four edges: {planes}"
        );
        // Selection box (12 edges, or 4 when flat) + 4 edges per anchor plane.
        assert!(
            with_sel >= rulers + 4 + 4 * planes,
            "{with_sel} vs {rulers} + planes {planes}"
        );

        inspector.selected_line = Some((Axis3D::Z, 3));
        assert_eq!(inspector.build_gizmos().segments.len(), with_sel + 4);
    }

    #[test]
    fn colour_by_modes_cover_solid_cells_and_cache() {
        let mut inspector = inspect(ScenarioId::Microstrip50OhmFr4);
        let raster = inspector.report().unwrap();
        let n = raster.cell_materials.len();
        let solid: Vec<bool> = raster.cell_materials.iter().map(|&m| m != 0).collect();

        inspector.refresh_cell_colors();
        assert!(inspector.cell_colors.is_empty() && inspector.legend.is_none());
        assert!(std::mem::take(&mut inspector.cell_colors_pending));

        for mode in ColorBy::ALL.into_iter().skip(1) {
            inspector.color_by = mode;
            inspector.refresh_cell_colors();
            assert!(
                std::mem::take(&mut inspector.cell_colors_pending),
                "{mode:?}"
            );
            let expected_len = match mode {
                ColorBy::Layer | ColorBy::Net => 2 * n,
                _ => n,
            };
            assert_eq!(inspector.cell_colors.len(), expected_len, "{mode:?}");
            for (&c, &is_solid) in inspector.cell_colors[..n].iter().zip(&solid) {
                assert_eq!(c != 0, is_solid, "{mode:?}: air cells are uncoloured");
            }
            match (&inspector.legend, mode) {
                (Some(Legend::Swatches(entries)), ColorBy::Owner) => {
                    assert!(
                        entries.iter().any(|(l, _)| l.contains("\"substrate\"")),
                        "{entries:?}"
                    );
                    assert!(entries.len() >= 2, "{entries:?}");
                }
                (None | Some(Legend::Swatches(_)), ColorBy::Layer | ColorBy::Net) => {}
                (Some(Legend::Scale { lo, hi, log, .. }), ColorBy::Quantity(q)) => {
                    assert!(lo <= hi, "{mode:?}");
                    assert_eq!(*log, q == CellQuantity::SigmaK);
                }
                other => panic!("{mode:?}: unexpected legend {other:?}"),
            }
            // Unchanged inputs: no recompute, nothing to push.
            inspector.refresh_cell_colors();
            assert!(!inspector.cell_colors_pending, "{mode:?}");
        }
        // Changing dielectric opacity changes the colours' alpha.
        inspector.dielectric_opacity = 0.9;
        inspector.refresh_cell_colors();
        assert!(inspector.cell_colors_pending);
        // New geometry invalidates them too.
        inspector.cell_colors_pending = false;
        let other = inspect(ScenarioId::Microstrip33OhmFr4);
        inspector.set_geometry(other.geometry().cloned());
        inspector.refresh_cell_colors();
        assert!(inspector.cell_colors_pending);
    }

    #[test]
    fn clicking_the_view_centre_picks_something() {
        let mut inspector = inspect(ScenarioId::PatchAntenna10Ghz);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0));
        let view = fitted_view(&inspector, 400.0 / 300.0);
        for views in [
            GeometryViews {
                analytical: true,
                ..GeometryViews::default()
            },
            GeometryViews {
                mesh: true,
                ..GeometryViews::default()
            },
        ] {
            let id = inspector.pick_at(views, &view, rect, rect.center());
            assert!(id.is_some(), "{views:?}: nothing under the view centre");
        }
        inspector.hovered_cell = inspector.cell_at(&view, rect, rect.center());
        assert!(inspector.hovered_cell.is_some());
    }

    #[test]
    fn picking_through_the_simulation_frame_matches_the_scene_frame() {
        let mut inspector = inspect(ScenarioId::PatchAntenna10Ghz);
        let g = inspector.geometry().cloned().unwrap();
        let composer = simulation_composer(&g);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0));
        let aspect = 400.0 / 300.0;
        // The same camera as the canvas reports it (frame coordinates), and in scene coordinates.
        let mut views = GeometryViews::of(&composer);
        views.analytical = true;
        let (lo, hi) = composer.frame.bounds(g.report.grid.size);
        let frame_view = composer.camera.physical_view(lo, hi, aspect);
        let bounds = g.report.grid.bounds();
        let scene_view = composer
            .camera
            .physical_view(v32(bounds.min), v32(bounds.max), aspect);
        let mut converted = frame_view;
        converted.position += inspector.scene_offset(views.frame_origin.into());
        assert!((converted.position - scene_view.position).magnitude() < 1e-6);

        let mut hits = 0;
        for (u, v) in [(0.5, 0.5), (0.4, 0.45), (0.6, 0.55), (0.5, 0.4)] {
            let pos = rect.lerp_inside(egui::vec2(u, v));
            let picked = inspector.pick_at(views, &converted, rect, pos);
            assert_eq!(
                picked,
                inspector.pick_at(views, &scene_view, rect, pos),
                "{u}, {v}"
            );
            hits += usize::from(picked.is_some());
        }
        assert!(hits > 0);
        inspector.hovered_cell = inspector.cell_at(&converted, rect, rect.center());
        assert!(inspector.hovered_cell.is_some());
    }

    /// Synthetic arrays: value = 1 + linear element index, so every element is distinct.
    fn synthetic_circuit(size: Vector3<usize>) -> CircuitArrays {
        let fam = |q: CircuitQuantity| {
            Axis3D::ALL.map(|a| {
                let s = q.shape(a, size);
                ndarray::Array3::from_shape_fn((s.z, s.y, s.x), |(k, j, i)| {
                    1.0 + (i + s.x * (j + s.y * k)) as f32
                })
            })
        };
        CircuitArrays {
            size,
            resistance: fam(CircuitQuantity::Resistance),
            capacitance: fam(CircuitQuantity::Capacitance),
            inductance: fam(CircuitQuantity::Inductance),
        }
    }

    #[test]
    fn circuit_colours_flag_open_and_shorted_resistors() {
        let r = CircuitQuantity::Resistance;
        let range = Some((0.0, 2.0));
        assert_eq!(
            circuit_color(r, OPEN_RESISTANCE, range),
            [0.18, 0.19, 0.22, 1.0]
        );
        assert_eq!(circuit_color(r, 0.0, range), [1.0, 0.82, 0.3, 1.0]);
        assert_eq!(circuit_color(r, 1.0, range), colormap(0.0));
        assert_eq!(circuit_color(r, 100.0, range), colormap(1.0));
        assert_eq!(
            circuit_color(CircuitQuantity::Capacitance, 10.0, range),
            colormap(0.5)
        );
        assert!(!circuit_scalable(r, OPEN_RESISTANCE) && !circuit_scalable(r, 0.0));
        assert!(circuit_scalable(CircuitQuantity::Inductance, 1e-12));
    }

    #[test]
    fn circuit_glyphs_follow_the_slice_and_the_inspected_cell() {
        let mut inspector = inspect(ScenarioId::Microstrip50OhmFr4);
        let size = inspector.discrete().unwrap().size;
        inspector.circuit.arrays = Some((synthetic_circuit(size), inspector.generation));
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0));
        let view = fitted_view(&inspector, 400.0 / 300.0);
        inspector.hovered_cell = inspector.cell_at(&view, rect, rect.center());
        assert!(inspector.hovered_cell.is_some());
        let lines = inspector.report().unwrap().grid.lines.clone();
        let on_line = |a: Axis3D, x: f32| {
            lines
                .get_axis(a)
                .iter()
                .any(|&l| (l as f32 - x).abs() <= 1e-6 * (1.0 + x.abs()))
        };

        for (q, per_cell) in [
            (CircuitQuantity::Capacitance, 12),
            (CircuitQuantity::Inductance, 6),
        ] {
            inspector.circuit_view = CircuitView {
                quantity: q,
                ..CircuitView::default()
            };
            let slice = inspector.circuit_slice().unwrap();
            let (rows, cols) = slice.values.dim();
            let step = ((rows * cols) as f64 / 40_000.0).sqrt().ceil().max(1.0) as usize;
            let expected = rows.div_ceil(step) * cols.div_ceil(step);

            let mut list = GizmoList::default();
            inspector.push_slice_glyphs(&mut list);
            assert_eq!(list.segments.len(), expected, "{q:?}");
            // Edges run node to node along their axis; face glyphs are centred on their node
            // plane along the normal and lie between nodes across it.
            let a = slice.axis as usize;
            for seg in &list.segments {
                assert!(
                    seg.b[a] > seg.a[a],
                    "{q:?}: glyph not along {:?}",
                    slice.axis
                );
                for other in Axis3D::ALL.into_iter().filter(|&o| o != slice.axis) {
                    let o = other as usize;
                    assert_eq!(seg.a[o], seg.b[o]);
                    assert_eq!(on_line(other, seg.a[o]), !q.on_faces(), "{q:?} {other:?}");
                }
                if q.on_faces() {
                    assert!(on_line(slice.axis, 0.5 * (seg.a[a] + seg.b[a])));
                } else {
                    assert!(on_line(slice.axis, seg.a[a]) && on_line(slice.axis, seg.b[a]));
                }
            }

            let mut list = GizmoList::default();
            inspector.push_cell_glyphs(&mut list);
            assert_eq!(list.segments.len(), per_cell, "{q:?}");
        }

        // New geometry makes the arrays stale: no glyphs until the next bake.
        let other = inspect(ScenarioId::Microstrip33OhmFr4);
        inspector.set_geometry(other.geometry().cloned());
        assert!(inspector.circuit_arrays().is_none() && inspector.circuit_slice().is_none());
        let mut list = GizmoList::default();
        inspector.push_slice_glyphs(&mut list);
        inspector.push_cell_glyphs(&mut list);
        assert!(list.is_empty());
    }

    /// A composer in the metres frame of the simulation baked from `g`, whose grid lines start
    /// at zero (the mesh report's start where the scene's padding and PML do).
    fn simulation_composer(g: &SceneGeometry) -> SceneComposer {
        let rebased = |lines: &[f64]| lines.iter().map(|&v| (v - lines[0]) as f32).collect();
        let lines = &g.report.grid.lines;
        let mut composer = SceneComposer::with_geometry();
        composer.frame = crate::frame::WorldFrame::Metres(Arc::new(crate::frame::GridLines {
            x: rebased(&lines.x),
            y: rebased(&lines.y),
            z: rebased(&lines.z),
        }));
        composer.set_geometry(Some((&g.scene, &g.discrete, &g.report)));
        let mut camera = composer.camera;
        composer.frame.fit_camera(&mut camera, g.report.grid.size);
        composer.camera = camera;
        composer
    }

    #[test]
    fn sync_pushes_gizmos_and_focus_into_the_composer() {
        let mut inspector = inspect(ScenarioId::Microstrip50OhmFr4);
        let g = inspector.geometry().cloned().unwrap();
        assert!(
            g.report.grid.bounds().min.x < -1e-4,
            "the mesh starts below the scene origin, so frames differ"
        );
        let mut composer = simulation_composer(&g);
        inspector.sync_composer(&mut composer);
        let segments = composer
            .layers
            .iter()
            .find_map(|l| match l {
                SceneLayer::Gizmos(l) => Some(l.segments.clone()),
                _ => None,
            })
            .unwrap();
        assert!(!segments.is_empty());
        // The domain box spans the frame from its origin (ruler ticks stick out below it, so
        // check the far corner).
        let size = v32(g.report.grid.bounds().max - g.report.grid.bounds().min);
        for i in 0..3 {
            let hi = segments
                .iter()
                .flat_map(|s| [s.a[i], s.b[i]])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (hi - size[i]).abs() < 1e-6 * (1.0 + size[i]),
                "axis {i}: {hi} vs {}",
                size[i]
            );
        }

        let before = composer.camera;
        inspector.focus = Some(inspector.painter_ops[0].aabb);
        inspector.sync_composer(&mut composer);
        assert_ne!(composer.camera.target, before.target);
        assert!(inspector.focus.is_none());
    }

    #[test]
    fn layer_and_role_filters_apply_to_both_csg_and_yee_mesh() {
        let mut scene = ContinuousScene::new();
        let fr4 = ec_fdtd_3d::Material::dielectric("FR4", 4.2, 0.0, 1.0, [0.3, 0.6, 0.3, 1.0]);

        let sub = scene.add(fr4, Shape::cuboid([0.0, 0.0, 0.0], [4e-3, 4e-3, 1e-3]));
        scene.label(sub, "substrate");
        scene.set_meta(
            sub,
            ec_fdtd_3d::ShapeMeta {
                role: ShapeRole::Dielectric,
                ..Default::default()
            },
        );

        let trace = scene.add(
            ec_fdtd_3d::Material::pec(),
            Shape::sheet_xy(1e-3, (0.5e-3, 3.5e-3), (1.5e-3, 2.5e-3)),
        );
        scene.label(trace, "sig_trace");
        scene.set_meta(
            trace,
            ec_fdtd_3d::ShapeMeta {
                layer: Some("F.Cu".to_owned()),
                net: Some("SIG".to_owned()),
                role: ShapeRole::Trace,
                ..Default::default()
            },
        );

        let gnd = scene.add(
            ec_fdtd_3d::Material::pec(),
            Shape::sheet_xy(0.0, (0.0, 4e-3), (0.0, 4e-3)),
        );
        scene.label(gnd, "gnd_pour");
        scene.set_meta(
            gnd,
            ec_fdtd_3d::ShapeMeta {
                layer: Some("B.Cu".to_owned()),
                net: Some("GND".to_owned()),
                role: ShapeRole::Pour,
                ..Default::default()
            },
        );

        let (discrete, report) = ec_fdtd_3d::Mesher::new(20e9)
            .padding(1e-3)
            .mesh(&scene)
            .unwrap();
        let mut inspector = GeometryInspector::default();
        inspector.set_geometry(Some(Arc::new(SceneGeometry {
            scene,
            discrete,
            report,
        })));
        let n = inspector.report().unwrap().cell_materials.len();

        // 1. Hiding layer "F.Cu" hides `trace` in CSG overrides and marks its PEC faces hidden.
        inspector.hidden_layers.insert("F.Cu".to_owned());
        let overrides = inspector.effective_op_overrides();
        assert_ne!(overrides[trace.index()].1 & OP_FLAG_HIDDEN, 0);
        assert_eq!(overrides[gnd.index()].1 & OP_FLAG_HIDDEN, 0);
        inspector.refresh_cell_colors();
        assert!(
            inspector.cell_colors[n..].contains(&PEC_SHEET_HIDDEN),
            "hidden PEC sheet layer should emit PEC_SHEET_HIDDEN sentinel"
        );
        inspector.clear_visibility_filters();

        // 2. Role opacity scales both CSG opacity and Yee mesh alpha.
        inspector.role_opacity.insert(ShapeRole::Dielectric, 0.25);
        let overrides = inspector.effective_op_overrides();
        assert!((overrides[sub.index()].0 - 0.25).abs() < 1e-5);
        inspector.refresh_cell_colors();
        assert!(inspector.cell_colors_pending);
        inspector.clear_visibility_filters();

        // 3. Role and tag highlighting match the expected shapes in CSG overrides.
        inspector.highlighted_role = Some(ShapeRole::Trace);
        let overrides = inspector.effective_op_overrides();
        assert_ne!(overrides[trace.index()].1 & OP_FLAG_HIGHLIGHT, 0);
        assert_eq!(overrides[gnd.index()].1 & OP_FLAG_HIGHLIGHT, 0);

        inspector.clear_highlights();
        inspector.highlighted_tag = Some("gnd".to_owned());
        let overrides = inspector.effective_op_overrides();
        assert_ne!(overrides[gnd.index()].1 & OP_FLAG_HIGHLIGHT, 0);
        assert_eq!(overrides[trace.index()].1 & OP_FLAG_HIGHLIGHT, 0);
    }

    #[test]
    fn viewport_click_drills_down_net_role_shape_and_ports_win() {
        let mut scene = ContinuousScene::new();
        let fr4 = ec_fdtd_3d::Material::dielectric("FR4", 4.2, 0.0, 1.0, [0.3, 0.6, 0.3, 1.0]);
        let sub = scene.add(fr4, Shape::cuboid([0.0, 0.0, 0.0], [4e-3, 4e-3, 1e-3]));
        scene.set_meta(
            sub,
            ec_fdtd_3d::ShapeMeta {
                role: ShapeRole::Dielectric,
                ..Default::default()
            },
        );
        let trace = scene.add(
            ec_fdtd_3d::Material::pec(),
            Shape::sheet_xy(1e-3, (0.5e-3, 3.5e-3), (1.5e-3, 2.5e-3)),
        );
        scene.set_meta(
            trace,
            ec_fdtd_3d::ShapeMeta {
                layer: Some("F.Cu".to_owned()),
                net: Some("SIG".to_owned()),
                role: ShapeRole::Trace,
                ..Default::default()
            },
        );
        let port = scene.add_port(
            ec_fdtd_3d::Aabb::new([0.5e-3, 1.5e-3, 0.0].into(), [0.6e-3, 2.5e-3, 1e-3].into()),
            Axis3D::Z,
            50.0,
        );

        let (discrete, report) = ec_fdtd_3d::Mesher::new(20e9)
            .padding(1e-3)
            .mesh(&scene)
            .unwrap();
        let mut inspector = GeometryInspector::default();
        inspector.set_geometry(Some(Arc::new(SceneGeometry {
            scene,
            discrete,
            report,
        })));

        // Level 1: 1st click on netted shape selects its net.
        inspector.apply_viewport_click(Some(SceneId::from(trace)));
        assert_eq!(inspector.highlighted_net.as_deref(), Some("SIG"));
        assert_eq!(inspector.highlighted_role, None);
        assert_eq!(inspector.selected, None);

        // Level 2: 2nd click on same net narrows to Net + Role.
        inspector.apply_viewport_click(Some(SceneId::from(trace)));
        assert_eq!(inspector.highlighted_net.as_deref(), Some("SIG"));
        assert_eq!(inspector.highlighted_role, Some(ShapeRole::Trace));
        assert_eq!(inspector.selected, None);

        // Level 3: 3rd click on same Net + Role selects that specific shape.
        inspector.apply_viewport_click(Some(SceneId::from(trace)));
        assert_eq!(inspector.selected, Some(SceneId::from(trace)));
        assert_eq!(inspector.highlighted_net, None);
        assert_eq!(inspector.highlighted_role, None);

        // 4th click on already-selected shape defocuses.
        inspector.apply_viewport_click(Some(SceneId::from(trace)));
        assert_eq!(inspector.selected, None);
        assert!(!inspector.has_highlight_filter());

        // Clicking a Port selects it directly and clears any active net highlight.
        inspector.apply_viewport_click(Some(SceneId::from(trace)));
        assert_eq!(inspector.highlighted_net.as_deref(), Some("SIG"));
        inspector.apply_viewport_click(Some(SceneId::from(port)));
        assert_eq!(inspector.selected, Some(SceneId::from(port)));
        assert_eq!(inspector.highlighted_net, None);

        // Clicking empty space defocuses.
        inspector.apply_viewport_click(None);
        assert_eq!(inspector.selected, None);
        assert!(!inspector.has_highlight_filter());
    }
}
