//! Interactive 3D CSG geometry, automatic graded Yee-grid mesher, and GPU visualiser page.
//!
//! Renders both the analytical CSG input (`CsgGeomLayer`) and the exact rasterised non-uniform
//! Yee grid (`YeeGridLayer`) side-by-side or toggled using a shared physical `Camera3D`.
//! All `wgpu` handles live in `egui_wgpu::Renderer::callback_resources` (@pitfall(PIT-005)).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use cgmath::{Deg, InnerSpace, Quaternion, Rotation3, Vector3};
use ec_fdtd_3d::Simulation;
use ec_fdtd_geom::{
    CellHit, CellQuantity, CircuitArrays, CircuitQuantity, CircuitSlice, CompileConfig,
    CompiledScene, OPEN_RESISTANCE, PendingCircuit, format_circuit_value, InspectItem, ItemKind, LineKind, MeshLine,
    RasteriseConfig, SceneInspector, Stage, cell_composition, cell_quantity, describe_source,
    entity_anchors, mesh_lines, pick_cell, solid_range,
};
use em_geom::{
    Aabb, AnchorSource, AxisIntervalOverride, Coord, CsgOp, EntityId, Extent, FaceSpec, FarFieldSurface,
    GeometryScene, GpuMaterialVisual, Load, Locus, LumpedLoad, Material, MaterialId, MaterialKind,
    MeshConfig, MeshDiagnostics, OP_FLAG_HIDDEN, OP_FLAG_HIGHLIGHT, Observable, Port, Primitive,
    PrimitiveMeshHint, RasterConfig, Side, ThirdsRuleConfig, pack_materials,
};
use gpu_common::{
    GpuContext, PollMode,
    primitives::{Axis3D, HasAxis3D},
};
use visualiser_ui::{
    camera::{Camera3D, PhysicalView, physical_extent_and_scale},
    gizmos::{GizmoList, GizmoStyle, Rgba, ShaderGizmoLines, ViewTarget},
    layers::{CsgGeomLayer, YeeGridLayer, pack_rgba8},
    shaders::{shader_gizmo_lines::GizmoSegment, shader_scene_blit::ShaderSceneBlit},
};

static NEXT_GEOM_VIEWPORT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryPreset {
    InsetPatchAntenna,
    DifferentialMicrostrip,
    CoaxialViaTransition,
    CsgBooleanShowcase,
}

impl GeometryPreset {
    pub const ALL: &'static [Self] = &[
        Self::InsetPatchAntenna,
        Self::DifferentialMicrostrip,
        Self::CoaxialViaTransition,
        Self::CsgBooleanShowcase,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::InsetPatchAntenna => "Inset-Fed Patch Antenna",
            Self::DifferentialMicrostrip => "Differential Microstrip Pair",
            Self::CoaxialViaTransition => "Coaxial Via Transition",
            Self::CsgBooleanShowcase => "CSG Boolean Showcase",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewMode {
    SideBySide,
    AnalyticalCsg,
    YeeGridDda,
}

impl ViewMode {
    const fn label(self) -> &'static str {
        match self {
            Self::SideBySide => "Side-by-Side",
            Self::AnalyticalCsg => "Analytical CSG",
            Self::YeeGridDda => "Yee Grid (DDA)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderSlot {
    Csg,
    Yee,
}

impl RenderSlot {
    const fn index(self) -> usize {
        match self {
            Self::Csg => 0,
            Self::Yee => 1,
        }
    }
}

/// One slot's offscreen colour + depth target, its blit bind group, and its gizmo renderer.
struct SlotTarget {
    target: Option<ViewTarget>,
    blit_group: Option<wgpu::BindGroup>,
    gizmos: ShaderGizmoLines,
}

struct GeometryViewportEntry {
    csg_layer: CsgGeomLayer,
    yee_layer: YeeGridLayer,
    target_format: wgpu::TextureFormat,
    blit: ShaderSceneBlit,
    slots: [SlotTarget; 2],
    /// World-space gizmos drawn into both views this frame (set by the page each frame).
    gizmo_segments: Vec<GizmoSegment>,
    gizmo_style: GizmoStyle,
    background: [f32; 4],
}

#[derive(Default)]
struct GeometryViewportResources {
    entries: HashMap<u64, GeometryViewportEntry>,
}

/// Plain `Copy + Send + Sync` callback payload (@pitfall(PIT-005)).
#[derive(Clone, Copy)]
struct GeometryPaintCallback {
    viewport_id: u64,
    slot: RenderSlot,
    aspect: f32,
    /// Physical pixel size of the viewport rect (offscreen target size).
    size_px: [u32; 2],
}

impl egui_wgpu::CallbackTrait for GeometryPaintCallback {
    /// Renders the slot offscreen: the raymarched layer writes colour and surface depth, then
    /// gizmos are depth-tested against it (hidden parts drawn dimmed). `paint` blits the result.
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(entry) = callback_resources
            .get_mut::<GeometryViewportResources>()
            .and_then(|res| res.entries.get_mut(&self.viewport_id))
        else {
            return Vec::new();
        };
        let format = entry.target_format;
        let (draw_csg, draw_yee, view) = match self.slot {
            RenderSlot::Csg => (
                entry
                    .csg_layer
                    .prepare_draw_depth(device, queue, format, self.aspect),
                None,
                entry.csg_layer.physical_view(self.aspect),
            ),
            RenderSlot::Yee => (
                None,
                entry
                    .yee_layer
                    .prepare_draw_depth(device, queue, format, self.aspect),
                entry.yee_layer.physical_view(self.aspect),
            ),
        };
        let slot = &mut entry.slots[self.slot.index()];
        if ViewTarget::ensure(&mut slot.target, device, self.size_px, format) {
            slot.blit_group = slot
                .target
                .as_ref()
                .map(|t| entry.blit.create_bind_group(&t.color_view));
        }
        slot.gizmos.prepare(
            queue,
            &view,
            self.size_px,
            &entry.gizmo_segments,
            entry.gizmo_style,
        );
        let Some(target) = slot.target.as_ref() else {
            return Vec::new();
        };
        let [r, g, b, a] = entry.background.map(f64::from);
        let mut pass = target.begin_pass(egui_encoder, wgpu::Color { r, g, b, a });
        if let Some(draw) = &draw_csg {
            draw.draw(&mut pass);
        }
        if let Some(draw) = &draw_yee {
            draw.draw(&mut pass);
        }
        slot.gizmos.draw(&mut pass);
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(res) = callback_resources.get::<GeometryViewportResources>()
            && let Some(entry) = res.entries.get(&self.viewport_id)
            && let Some(group) = &entry.slots[self.slot.index()].blit_group
        {
            entry.blit.draw(render_pass, group);
        }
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
    /// Scene entity id of the op; UI state follows the id across scene rebuilds.
    id: EntityId,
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

fn feature_color(kind: ItemKind) -> Rgba {
    match kind {
        ItemKind::Port => [0.25, 0.9, 1.0, 0.95],
        ItemKind::Load => [1.0, 0.62, 0.25, 0.95],
        ItemKind::Excitation => [1.0, 0.35, 0.35, 0.95],
        _ => [0.55, 1.0, 0.45, 0.8],
    }
}

/// What the Yee view colours cells by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorBy {
    Material,
    /// The op that painted each cell.
    Owner,
    /// A per-cell solver quantity on a colour scale.
    Quantity(CellQuantity),
}

impl ColorBy {
    const ALL: [Self; 6] = [
        Self::Material,
        Self::Owner,
        Self::Quantity(CellQuantity::EpsilonR),
        Self::Quantity(CellQuantity::SigmaK),
        Self::Quantity(CellQuantity::MuR),
        Self::Quantity(CellQuantity::DominantFraction),
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Material => "Material",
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

/// Key for the legend shown over the Yee view in a colour-by mode.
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

/// A stable, well-spread colour per entity (golden-ratio hues).
fn entity_color(id: EntityId) -> Rgba {
    let h = (id.get() as f32 * 0.618_034).fract() * 6.0;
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

/// Green at a ratio of 1, through yellow, to red at the configured maximum.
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
            if has(|s| matches!(s, AnchorSource::Feature(_))) {
                feature_color(ItemKind::Port)
            } else if has(|s| matches!(s, AnchorSource::Op(_))) {
                [1.0, 1.0, 1.0, 1.0]
            } else if has(|s| matches!(s, AnchorSource::Override(_))) {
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
fn ray_box(o: Vector3<f64>, d: Vector3<f64>, lo: Vector3<f64>, hi: Vector3<f64>) -> Option<(f64, f64)> {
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

fn prim_short_name(p: &Primitive) -> &'static str {
    match p {
        Primitive::Box { .. } => "Box",
        Primitive::Sheet { .. } => "Sheet",
        Primitive::Cylinder { .. } => "Cylinder",
        Primitive::Sphere { .. } => "Sphere",
        Primitive::Frustum { .. } => "Frustum",
        Primitive::Transformed { .. } => "Transformed",
    }
}

/// Host-agnostic interactive 3D geometry & Yee-grid mesher page.
pub struct GeometryPage {
    viewport_id: u64,
    preset: GeometryPreset,
    view_mode: ViewMode,
    camera: Camera3D,
    scene_bounds: (Vector3<f32>, Vector3<f32>),
    f_min_ghz: f64,
    f_max_ghz: f64,
    cells_per_wavelength: f64,
    max_grading_ratio: f64,
    feature_min_cells: usize,
    subcell_samples: usize,
    padding_mm: f64,
    auto_pml_quarter_wave: bool,
    pml_cells: usize,
    thirds_rule_enabled: bool,
    show_gridlines: bool,
    gridline_width: f32,
    show_dielectrics: bool,
    show_conductors: bool,
    dielectric_opacity: f32,
    base_materials: Vec<GpuMaterialVisual>,
    material_meta: Vec<MaterialMeta>,
    painter_ops: Vec<PainterOpItem>,
    selected_op: Option<usize>,
    hovered_op: Option<usize>,
    solo_op: Option<usize>,
    clip_min: [f32; 3],
    clip_max: [f32; 3],
    dirty: bool,
    fit_camera_next: bool,
    summary: Option<GridSummary>,
    diagnostics: MeshDiagnostics,
    last_error: Option<String>,
    /// The built scene and its compilation, kept for picking and the inspector.
    scene: Option<GeometryScene>,
    compiled: Option<CompiledScene>,
    inspector: SceneInspector,
    /// The selected entity (op or feature), shared by both views, the painter's list, and the
    /// inspector. `selected_op` mirrors it for ops.
    selected: Option<EntityId>,
    /// The raster cell under the cursor in the Yee view.
    hovered_cell: Option<CellHit>,
    show_feature_gizmos: bool,
    show_lowered_gizmos: bool,
    xray_alpha: f32,
    /// Grading rulers along the domain edges (cells coloured by grading ratio, ticks by source).
    show_rulers: bool,
    /// Outlines of the padded domain and the extruded PML.
    show_domain_boxes: bool,
    /// Text labels for features and the selection.
    show_labels: bool,
    /// Every grid line per axis, cached at rebuild.
    mesh_lines: [Vec<MeshLine>; 3],
    max_grading_ratio_cfg: f64,
    /// Axis shown in the Inspector's mesh-line table.
    mesh_axis: Axis3D,
    /// A grid line picked in the mesh-line table, drawn as a plane.
    selected_line: Option<(Axis3D, usize)>,
    color_by: ColorBy,
    /// Per-cell colours for `color_by` (empty in material mode) and the legend.
    cell_colors: Vec<u32>,
    legend: Option<Legend>,
    /// What `cell_colors` was computed for: mode, scene generation, material-visual hash.
    cell_colors_key: Option<(ColorBy, u64, u64)>,
    /// Whether `cell_colors` still has to be pushed to the Yee layer.
    cell_colors_pending: bool,
    /// Bumped on every rebuild.
    scene_generation: u64,
    circuit: CircuitState,
    circuit_view: CircuitView,
    /// Re-bake the equivalent circuit after every rebuild.
    circuit_auto_bake: bool,
}

impl GeometryPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Result<Self, String> {
        let viewport_id = NEXT_GEOM_VIEWPORT_ID.fetch_add(1, Ordering::Relaxed);
        let target_format = render_state.target_format;

        {
            let mut renderer = render_state.renderer.write();
            let resources = renderer
                .callback_resources
                .entry::<GeometryViewportResources>()
                .or_insert_with(GeometryViewportResources::default);
            let mut csg_layer = CsgGeomLayer::default();
            csg_layer.clear_color = None; // egui paints background; shader fills opaquely
            let mut yee_layer = YeeGridLayer::default();
            yee_layer.clear_color = None;
            let device = &render_state.device;
            let slot = || SlotTarget {
                target: None,
                blit_group: None,
                gizmos: ShaderGizmoLines::new(device.clone(), target_format),
            };
            resources.entries.insert(
                viewport_id,
                GeometryViewportEntry {
                    csg_layer,
                    yee_layer,
                    target_format,
                    blit: ShaderSceneBlit::new(device.clone(), target_format),
                    slots: [slot(), slot()],
                    gizmo_segments: Vec::new(),
                    gizmo_style: GizmoStyle::default(),
                    background: [0.0, 0.0, 0.0, 1.0],
                },
            );
        }

        let mut page = Self::unrendered(viewport_id);
        page.rebuild_scene(Some(render_state));
        Ok(page)
    }

    /// Page state with no GPU resources registered (the scene is built on first `ui`).
    fn unrendered(viewport_id: u64) -> Self {
Self {
        viewport_id,
        preset: GeometryPreset::InsetPatchAntenna,
        view_mode: ViewMode::SideBySide,
        camera: Camera3D::default(),
        scene_bounds: (Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 1.0, 1.0)),
        f_min_ghz: 5.0,
        f_max_ghz: 10.0,
        cells_per_wavelength: 15.0,
        max_grading_ratio: 1.25,
        feature_min_cells: 4,
        subcell_samples: 1,
        padding_mm: 3.0,
        auto_pml_quarter_wave: false,
        pml_cells: 4,
        thirds_rule_enabled: true,
        show_gridlines: true,
        gridline_width: 0.045,
        show_dielectrics: true,
        show_conductors: true,
        dielectric_opacity: 0.45,
        base_materials: Vec::new(),
        material_meta: Vec::new(),
        painter_ops: Vec::new(),
        selected_op: None,
        hovered_op: None,
        solo_op: None,
        clip_min: [0.0, 0.0, 0.0],
        clip_max: [1.0, 1.0, 1.0],
        dirty: true,
        fit_camera_next: true,
        summary: None,
        diagnostics: MeshDiagnostics::default(),
        last_error: None,
        scene: None,
        compiled: None,
        inspector: SceneInspector::default(),
        selected: None,
        hovered_cell: None,
        show_feature_gizmos: true,
        show_lowered_gizmos: true,
        xray_alpha: 0.3,
        show_rulers: true,
        show_domain_boxes: true,
        show_labels: true,
        mesh_lines: [Vec::new(), Vec::new(), Vec::new()],
        max_grading_ratio_cfg: 1.25,
        mesh_axis: Axis3D::Z,
        selected_line: None,
        color_by: ColorBy::Material,
        cell_colors: Vec::new(),
        legend: None,
        cell_colors_key: None,
        cell_colors_pending: false,
        scene_generation: 0,
        circuit: CircuitState::default(),
        circuit_view: CircuitView::default(),
        circuit_auto_bake: true,
    }
    }

    fn build_preset_scene(&self) -> (GeometryScene, Vec<AxisIntervalOverride>) {
        let mut scene = GeometryScene::new();
        let mut overrides = Vec::new();
        let n_feat = self.feature_min_cells.max(1);

        match self.preset {
            GeometryPreset::InsetPatchAntenna => {
                let rogers = scene.add_material(Material::rogers_ro4350b()).unwrap();
                let pec = scene.add_material(Material::pec()).unwrap();

                // 20 mm x 20 mm x 0.8 mm substrate
                scene.add_labeled(
                    "substrate",
                    Primitive::cuboid([0.0, 0.0, 0.0], [20e-3, 20e-3, 0.8e-3]),
                    rogers,
                    Some(PrimitiveMeshHint::new().with_min_cells(Axis3D::Z, n_feat)),
                );
                // Bottom ground plane
                let ground = scene.add(Primitive::sheet_xy(0.0, (0.0, 20e-3), (0.0, 20e-3)), pec);
                // Top patch [5..15mm, 6..16mm]
                scene.add(Primitive::sheet_xy(0.8e-3, (5e-3, 15e-3), (6e-3, 16e-3)), pec);
                // Scoped subtract: two inset notches on either side of the 1.8 mm feedline
                scene.subtract_from(
                    Primitive::cuboid([8.1e-3, 6e-3, 0.6e-3], [9.1e-3, 9.2e-3, 1.0e-3]),
                    pec,
                );
                scene.subtract_from(
                    Primitive::cuboid([10.9e-3, 6e-3, 0.6e-3], [11.9e-3, 9.2e-3, 1.0e-3]),
                    pec,
                );
                // Microstrip feedline [9.1..10.9mm, 0..9.2mm]
                let feed =
                    scene.add(Primitive::sheet_xy(0.8e-3, (9.1e-3, 10.9e-3), (0.0, 9.2e-3)), pec);
                // Excited 50 Ω port at the feedline's open end, ground to trace.
                scene.add_feature(Port::new(
                    "feed",
                    Locus::new(
                        Extent::Op(feed),
                        Extent::At(Coord::face(feed, Side::Neg)),
                        Extent::Between(Coord::face(ground, Side::Pos), Coord::face(feed, Side::Neg)),
                    ),
                    Axis3D::Z,
                    50.0,
                ));
                // Radiation pattern from a Huygens box just inside the PML.
                scene.add_feature(Observable::far_field(
                    "pattern",
                    FarFieldSurface::InsetFromBoundary { cells: 2 },
                    vec![7.5e9],
                ));
                overrides.push(AxisIntervalOverride::min_cells(
                    Axis3D::X,
                    9.1e-3,
                    10.9e-3,
                    n_feat,
                ));
            }
            GeometryPreset::DifferentialMicrostrip => {
                let fr4 = scene.add_material(Material::fr4()).unwrap();
                let pec = scene.add_material(Material::pec()).unwrap();

                // 16 mm x 24 mm x 1.2 mm FR-4 board
                scene.add_labeled(
                    "substrate",
                    Primitive::cuboid([0.0, 0.0, 0.0], [16e-3, 24e-3, 1.2e-3]),
                    fr4,
                    Some(PrimitiveMeshHint::new().with_min_cells(Axis3D::Z, n_feat)),
                );
                let ground = scene.add(Primitive::sheet_xy(0.0, (0.0, 16e-3), (0.0, 24e-3)), pec);
                // Two 1.6 mm traces separated by a 0.8 mm gap
                let p = scene.add(Primitive::sheet_xy(1.2e-3, (6.0e-3, 7.6e-3), (0.0, 24e-3)), pec);
                let n = scene.add(Primitive::sheet_xy(1.2e-3, (8.4e-3, 10.0e-3), (0.0, 24e-3)), pec);
                // A port at the near end of each trace and a 50 Ω termination at the far end.
                for (name, trace) in [("p", p), ("n", n)] {
                    let gap = |side| {
                        Locus::new(
                            Extent::Op(trace),
                            Extent::At(Coord::face(trace, side)),
                            Extent::Between(
                                Coord::face(ground, Side::Pos),
                                Coord::face(trace, Side::Neg),
                            ),
                        )
                    };
                    scene.add_feature(Port::new(
                        format!("port_{name}"),
                        gap(Side::Neg),
                        Axis3D::Z,
                        50.0,
                    ));
                    scene.add_feature(LumpedLoad::new(
                        format!("term_{name}"),
                        gap(Side::Pos),
                        Axis3D::Z,
                        Load::resistor(50.0),
                    ));
                }
                // Differential voltage across the gap, midway along the pair.
                scene.add_feature(Observable::voltage(
                    "v_diff",
                    Locus::new(
                        Extent::Between(Coord::face(p, Side::Pos), Coord::face(n, Side::Neg)),
                        Extent::At(Coord::Abs(12e-3)),
                        Extent::At(Coord::face(p, Side::Pos)),
                    ),
                    Axis3D::X,
                ));
                overrides.push(AxisIntervalOverride::min_cells(
                    Axis3D::X,
                    6.0e-3,
                    7.6e-3,
                    n_feat,
                ));
                overrides.push(AxisIntervalOverride::min_cells(
                    Axis3D::X,
                    7.6e-3,
                    8.4e-3,
                    (n_feat / 2).max(2),
                ));
                overrides.push(AxisIntervalOverride::min_cells(
                    Axis3D::X,
                    8.4e-3,
                    10.0e-3,
                    n_feat,
                ));
            }
            GeometryPreset::CoaxialViaTransition => {
                let fr4 = scene.add_material(Material::fr4()).unwrap();
                let copper = scene.add_material(Material::copper()).unwrap();
                let pec = scene.add_material(Material::pec()).unwrap();

                scene.add_labeled(
                    "substrate",
                    Primitive::cuboid([0.0, 0.0, 0.0], [12e-3, 12e-3, 1.6e-3]),
                    fr4,
                    Some(PrimitiveMeshHint::new().with_min_cells(Axis3D::Z, n_feat)),
                );
                // Ground plane at z = 0 with circular antipad cutout around via
                scene.add(Primitive::sheet_xy(0.0, (0.0, 12e-3), (0.0, 12e-3)), pec);
                scene.subtract_from(
                    Primitive::cylinder(Axis3D::Z, [6e-3, 6e-3, 0.0], 1.8e-3, 0.6e-3),
                    pec,
                );
                // Through-hole copper via barrel + top trace
                scene.add_labeled(
                    "via",
                    Primitive::cylinder(Axis3D::Z, [6e-3, 6e-3, 0.8e-3], 0.7e-3, 2.2e-3),
                    copper,
                    Some(
                        PrimitiveMeshHint::new()
                            .with_min_cells(Axis3D::X, n_feat)
                            .with_min_cells(Axis3D::Y, n_feat),
                    ),
                );
                scene.add(Primitive::sheet_xy(1.6e-3, (5.2e-3, 6.8e-3), (6.0e-3, 12e-3)), pec);
            }
            GeometryPreset::CsgBooleanShowcase => {
                let diel = scene
                    .add_material(Material::dielectric(
                        "Dielectric",
                        4.2,
                        0.0,
                        1.0,
                        [0.25, 0.62, 0.85, 0.55],
                    ))
                    .unwrap();
                let copper = scene.add_material(Material::copper()).unwrap();

                // Base dielectric block with a sphere carved out of one corner
                scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [12e-3, 12e-3, 12e-3]), diel);
                scene.subtract(Primitive::sphere([12e-3, 12e-3, 12e-3], 6.5e-3));
                // Rotated copper bar + conical frustum
                let rot = Quaternion::from_angle_z(Deg(35.0));
                scene.add(
                    Primitive::cuboid([-4.5e-3, -1.2e-3, -1.2e-3], [4.5e-3, 1.2e-3, 1.2e-3])
                        .transformed([6e-3, 6e-3, 6e-3], rot),
                    copper,
                );
                scene.add(
                    Primitive::frustum(Axis3D::Z, [3.5e-3, 3.5e-3, 13.5e-3], 2.2e-3, 0.6e-3, 3.0e-3),
                    copper,
                );
            }
        }

        (scene, overrides)
    }

    fn rebuild_scene(&mut self, render_state: Option<&egui_wgpu::RenderState>) {
        self.dirty = false;
        let (scene, overrides) = self.build_preset_scene();

        let mut cfg = MeshConfig::for_max_frequency(self.f_max_ghz * 1e9);
        cfg.policy.f_min_hz = Some((self.f_min_ghz.min(self.f_max_ghz)) * 1e9);
        cfg.policy.cells_per_wavelength = self.cells_per_wavelength;
        cfg.grid.max_grading_ratio = self.max_grading_ratio;
        cfg.grid.padding = FaceSpec::uniform(self.padding_mm * 1e-3);
        cfg.policy.auto_pml_quarter_wave_padding = self.auto_pml_quarter_wave;
        cfg.policy.pml_cells = FaceSpec::uniform(self.pml_cells);
        cfg.policy.thirds_rule = ThirdsRuleConfig {
            enabled: self.thirds_rule_enabled,
            edge_resolution: None,
        };
        cfg.grid.overrides = overrides;
        self.diagnostics = cfg.diagnostics();

        let raster_cfg = RasteriseConfig {
            raster: RasterConfig {
                subcell_samples: self.subcell_samples,
                ..RasterConfig::default()
            },
            ..RasteriseConfig::default()
        };

        let compile_cfg = CompileConfig {
            raster: raster_cfg,
            courant_number: 0.98,
            ..CompileConfig::default()
        };
        let compiled = match CompiledScene::compile(&scene, &cfg, &compile_cfg) {
            Ok(c) => c,
            Err(err) => {
                self.last_error = Some(err.to_string());
                return;
            }
        };
        let raster = &compiled.raster;
        let dt_ps = compiled.setup.dt * 1e12;

        let min_sp = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min) * 1e3;
        let max_sp = |v: &[f64]| v.iter().copied().fold(0.0f64, f64::max) * 1e3;
        let sz = raster.grid().size;
        self.summary = Some(GridSummary {
            size: sz,
            total_cells: sz.x * sz.y * sz.z,
            min_spacing_mm: Vector3::new(
                min_sp(&raster.grid().spacing.x),
                min_sp(&raster.grid().spacing.y),
                min_sp(&raster.grid().spacing.z),
            ),
            max_spacing_mm: Vector3::new(
                max_sp(&raster.grid().spacing.x),
                max_sp(&raster.grid().spacing.y),
                max_sp(&raster.grid().spacing.z),
            ),
            max_ratio: Vector3::new(
                raster.grid().max_ratio_on_axis(Axis3D::X),
                raster.grid().max_ratio_on_axis(Axis3D::Y),
                raster.grid().max_ratio_on_axis(Axis3D::Z),
            ),
            dt_ps,
            pec_sheet_count: raster.pec_sheets.len(),
        });
        self.last_error = None;

        let bounds = raster.grid().bounds();
        let bmin = Vector3::new(bounds.min.x as f32, bounds.min.y as f32, bounds.min.z as f32);
        let bmax = Vector3::new(bounds.max.x as f32, bounds.max.y as f32, bounds.max.z as f32);
        self.scene_bounds = (bmin, bmax);

        // Refresh material metadata and painter's op list (preserving per-op toggles if same count).
        self.base_materials = pack_materials(&scene);
        self.material_meta = scene
            .materials()
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                let is_air = idx == MaterialId::AIR.index();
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

        // Index-based selection only survives if the painter's order is unchanged; per-op
        // visibility and opacity follow the entity id.
        let preserve_op_ui = self
            .painter_ops
            .iter()
            .map(|o| o.id)
            .eq(scene.op_ids().iter().copied());
        let old_ui: std::collections::HashMap<EntityId, (bool, f32)> = self
            .painter_ops
            .iter()
            .map(|o| (o.id, (o.visible, o.opacity)))
            .collect();
        let new_ops: Vec<PainterOpItem> = scene
            .entries()
            .map(|(id, op)| {
                let (is_add, color, default_label) = match op {
                    CsgOp::Add {
                        label,
                        primitive,
                        material,
                        ..
                    } => {
                        let mat = scene.material(*material);
                        let col = mat.map_or([0.7, 0.7, 0.7, 1.0], |m| m.visual.color);
                        let name = label.clone().unwrap_or_else(|| {
                            format!(
                                "{} ({})",
                                prim_short_name(primitive),
                                mat.map_or("Mat", |m| m.name.as_str())
                            )
                        });
                        (true, col, name)
                    }
                    CsgOp::Subtract {
                        label,
                        primitive,
                        target,
                        ..
                    } => {
                        let name = label.clone().unwrap_or_else(|| {
                            if let Some(t) = target {
                                let t_name = scene.material(*t).map_or("Mat", |m| m.name.as_str());
                                format!("{} (from {t_name})", prim_short_name(primitive))
                            } else {
                                format!("{} (all)", prim_short_name(primitive))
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
                    aabb: op.primitive().aabb(),
                    visible,
                    opacity,
                }
            })
            .collect();
        self.painter_ops = new_ops;
        if !preserve_op_ui {
            self.solo_op = None;
        }
        // Selection is by entity id: it survives rebuilds as long as the entity still exists.
        if self
            .selected
            .is_some_and(|id| scene.op_index(id).is_none() && scene.feature(id).is_none())
        {
            self.selected = None;
        }
        self.selected_op = self.selected.and_then(|id| scene.op_index(id));
        self.hovered_cell = None;

        if self.fit_camera_next {
            self.camera = Camera3D::fit_to_physical_bounds(bmin, bmax);
            self.fit_camera_next = false;
        }

        if let Some(rs) = render_state {
            let mut renderer = rs.renderer.write();
            if let Some(res) = renderer.callback_resources.get_mut::<GeometryViewportResources>()
                && let Some(entry) = res.entries.get_mut(&self.viewport_id)
            {
                entry.csg_layer.set_scene(&scene, bmin, bmax, false);
                entry.yee_layer.set_raster(&scene, raster, false);
            }
        }
        self.inspector = SceneInspector::new(&scene, Some(&compiled));
        self.mesh_lines = Axis3D::ALL.map(|axis| mesh_lines(compiled.grid(), axis));
        // `set_raster` dropped the layer's cell colours; recompute and push them.
        self.scene_generation += 1;
        self.max_grading_ratio_cfg = self.max_grading_ratio;
        if self
            .selected_line
            .is_some_and(|(axis, i)| i >= self.mesh_lines[axis as usize].len())
        {
            self.selected_line = None;
        }
        self.scene = Some(scene);
        self.compiled = Some(compiled);
    }

    /// Selects an entity (or clears the selection) everywhere.
    fn select(&mut self, id: Option<EntityId>) {
        self.selected = id;
        self.selected_op = id.and_then(|id| self.scene.as_ref()?.op_index(id));
    }

    fn physical_view(&self, aspect: f32) -> PhysicalView {
        self.camera
            .physical_view(self.scene_bounds.0, self.scene_bounds.1, aspect)
    }

    /// The cutaway box in physical coordinates.
    fn clip_box(&self) -> (Vector3<f64>, Vector3<f64>) {
        let (bmin, bmax) = (v64(self.scene_bounds.0), v64(self.scene_bounds.1));
        let size = bmax - bmin;
        let at = |f: [f32; 3]| {
            Vector3::new(
                bmin.x + size.x * f[0] as f64,
                bmin.y + size.y * f[1] as f64,
                bmin.z + size.z * f[2] as f64,
            )
        };
        (at(self.clip_min), at(self.clip_max))
    }

    fn op_drawn(&self, id: EntityId) -> bool {
        self.painter_ops.iter().enumerate().any(|(idx, o)| {
            o.id == id && o.visible && !self.solo_op.is_some_and(|s| s != idx && o.is_add)
        })
    }

    /// The entity under `pos` in a view: the nearest drawn op or feature in the CSG view, the
    /// nearest feature or raster cell owner in the Yee view; both restricted to the cutaway.
    fn pick_at(&self, slot: RenderSlot, view: &PhysicalView, rect: egui::Rect, pos: egui::Pos2) -> Option<EntityId> {
        let scene = self.scene.as_ref()?;
        let (o, d) = view.ray_at(rect, pos);
        let (o, d) = (v64(o), v64(d));
        let (clip_lo, clip_hi) = self.clip_box();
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
                    && self.inspector.items_for(h.id).any(|i| i.stage == Stage::Feature)
            })
            .map(|h| (h.id, h.t));
        let geometry = match slot {
            RenderSlot::Csg => hits
                .iter()
                .find(|h| {
                    in_clip(h.t) && matches!(h.kind, ItemKind::AddOp | ItemKind::SubtractOp) && self.op_drawn(h.id)
                })
                .map(|h| (h.id, h.t)),
            RenderSlot::Yee => {
                let raster = &self.compiled.as_ref()?.raster.raster;
                let start = o + d * t_in;
                pick_cell(raster, start, d)
                    .filter(|c| in_clip(t_in + c.t))
                    .and_then(|c| Some((c.owner?, t_in + c.t)))
            }
        };
        // Features sit inside geometry (ports in substrate), so prefer them unless the
        // geometry hit is clearly in front.
        match (feature, geometry) {
            (Some(f), Some(g)) if g.1 + 4.0 * tol < f.1 => Some(g.0),
            (Some(f), _) => Some(f.0),
            (None, g) => g.map(|g| g.0),
        }
    }

    fn cell_at(&self, view: &PhysicalView, rect: egui::Rect, pos: egui::Pos2) -> Option<CellHit> {
        let raster = &self.compiled.as_ref()?.raster.raster;
        let (o, d) = view.ray_at(rect, pos);
        let (o, d) = (v64(o), v64(d));
        let (clip_lo, clip_hi) = self.clip_box();
        let (t_in, t_out) = ray_box(o, d, clip_lo, clip_hi)?;
        let mut hit = pick_cell(raster, o + d * t_in, d)?;
        hit.t += t_in;
        (hit.t <= t_out).then_some(hit)
    }

    /// Feature labels (and the selection's) projected onto the view; drawn on top, no depth.
    fn draw_labels(&self, ui: &egui::Ui, view: &PhysicalView, rect: egui::Rect) {
        let painter = ui.painter().with_clip_rect(rect);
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
            let [r, g, b, _] = color.map(|c| (c * 255.0) as u8);
            let text = item
                .label
                .split_once(' ')
                .map_or(item.label.as_str(), |(_, rest)| rest);
            let font = egui::FontId::proportional(if strong { 13.0 } else { 11.0 });
            let galley = painter.layout_no_wrap(text.to_owned(), font, egui::Color32::from_rgb(r, g, b));
            let at = pos + egui::vec2(6.0, -galley.size().y - 2.0);
            painter.rect_filled(
                egui::Rect::from_min_size(at, galley.size()).expand(2.0),
                3.0,
                egui::Color32::from_black_alpha(150),
            );
            painter.galley(at, galley, egui::Color32::WHITE);
        };
        if self.show_feature_gizmos {
            for item in self.inspector.items.iter().filter(|i| i.stage == Stage::Feature) {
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

    /// This frame's gizmos: every feature (thin), the selection and what it lowered into
    /// (thick), and the op hovered in the painter's list.
    /// Full grid box and the PML-free interior box, in metres.
    fn domain_boxes(&self) -> Option<(Aabb, Aabb)> {
        let grid = self.compiled.as_ref()?.grid();
        let map = grid.map();
        Some((grid.bounds(), map.aabb(&map.interior())))
    }

    /// The rectangle of grid line `coord` on `axis`, spanning `area` on the other two axes.
    fn plane_gizmo(list: &mut GizmoList, axis: Axis3D, coord: f64, area: &Aabb, color: Rgba, width: f32) {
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
                    grading_heat(a.ratio().max(b.ratio()), self.max_grading_ratio_cfg)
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

    fn build_gizmos(&self) -> GizmoList {
        let mut list = GizmoList::default();
        if let Some((full, interior)) = self.domain_boxes() {
            if self.show_domain_boxes {
                list.aabb(v32(interior.min), v32(interior.max), [0.75, 0.78, 0.85, 0.5], 1.0);
                if full != interior {
                    list.aabb(v32(full.min), v32(full.max), PML_COLOR, 1.0);
                }
            }
            if self.show_rulers {
                self.push_rulers(&mut list, &full);
            }
            // Anchor planes the selection placed, and a line picked in the mesh table.
            if let (Some(id), Some(c)) = (self.selected, &self.compiled) {
                for (axis, anchor) in entity_anchors(c.grid(), id) {
                    Self::plane_gizmo(&mut list, axis, anchor.coord, &interior, AXIS_COLORS[axis as usize], 1.0);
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
            for item in self.inspector.items.iter().filter(|i| i.stage == Stage::Feature) {
                push_item_gizmo(&mut list, item, feature_color(item.kind), 1.5);
            }
        }
        if let Some(id) = self.hovered_op.and_then(|i| self.painter_ops.get(i)).map(|o| o.id)
            && Some(id) != self.selected
        {
            for item in self.inspector.items_for(id).filter(|i| i.stage == Stage::Csg) {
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
            && let Some(c) = self.compiled.as_ref()
        {
            let lines = &c.grid().lines;
            let lo = Vector3::new(lines.x[cell.cell.x], lines.y[cell.cell.y], lines.z[cell.cell.z]);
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
        let Some(scene) = &self.scene else {
            return;
        };
        egui::CollapsingHeader::new("Mesh lines")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for axis in Axis3D::ALL {
                        ui.selectable_value(&mut self.mesh_axis, axis, axis.label());
                    }
                    if self.selected_line.is_some() && ui.small_button("Clear plane").clicked() {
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
                        "{} lines: {} anchors, {} fill, {} PML; max ratio {max_ratio:.3} (limit {:.2})",
                        lines.len(),
                        count(LineKind::Anchor),
                        count(LineKind::Fill),
                        count(LineKind::Boundary),
                        self.max_grading_ratio_cfg,
                    ))
                    .small(),
                );
                let selected_sources = self
                    .selected
                    .map(|id| [AnchorSource::Op(id), AnchorSource::Feature(id)]);
                let from_selection = |l: &MeshLine| {
                    selected_sources.is_some_and(|s| l.sources.iter().any(|x| s.contains(x)))
                };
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
                                .color(egui::Color32::from_rgb(r, g, b));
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
        ui.separator();
    }

    fn inspector_ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        ui.heading("Inspector");
        ui.label(
            egui::RichText::new("Click in a view to select; hover the Yee view to inspect a cell.")
                .small()
                .weak(),
        );
        ui.separator();

        let mut select: Option<Option<EntityId>> = None;
        let mut clear_cell = false;
        if let Some(scene) = &self.scene {
            ui.strong("Features");
            if scene.feature_ids().is_empty() {
                ui.label(egui::RichText::new("(none in this preset)").weak());
            }
            for (id, feature) in scene.feature_entries() {
                let selected = self.selected == Some(id);
                let text = format!("{id} {} \"{}\"", feature.kind_name(), feature.label());
                if ui.selectable_label(selected, text).clicked() {
                    select = Some(if selected { None } else { Some(id) });
                }
            }
            ui.separator();
        }

        if let Some(cell) = self.hovered_cell
            && let (Some(scene), Some(c)) = (&self.scene, &self.compiled)
        {
            ui.horizontal(|ui| {
                ui.strong("Cell (last hovered in Yee view)");
                if ui.small_button("Clear").clicked() {
                    clear_cell = true;
                }
            });
            let [i, j, k] = [cell.cell.x, cell.cell.y, cell.cell.z];
            let lines = &c.grid().lines;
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
            let mat_name = |m: MaterialId| scene.material(m).map_or("?", |m| m.name.as_str());
            let composition = cell_composition(&c.raster.raster, cell.cell);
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
                c.setup.epsilon_r[[k, j, i]],
                c.setup.sigma_k[[k, j, i]],
                c.setup.mu_r[[k, j, i]],
            ));
            if let Some(owner) = cell.owner {
                ui.horizontal(|ui| {
                    ui.monospace("owner");
                    if ui.link(scene.describe(owner)).clicked() {
                        select = Some(Some(owner));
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
                        .add(egui::Label::new(egui::RichText::new(text).monospace().small())
                            .sense(egui::Sense::click()))
                        .on_hover_text("Click to show this grid plane")
                        .clicked()
                    {
                        self.selected_line = Some((axis, idx));
                        self.mesh_axis = axis;
                    }
                }
            }
            ui.separator();
        }

        if clear_cell {
            self.hovered_cell = None;
        }
        self.mesh_lines_ui(ui);
        self.circuit_ui(ui, render_state);

        if let (Some(id), Some(c)) = (self.selected, &self.compiled) {
            ui.horizontal(|ui| {
                ui.strong("Selection");
                if ui.small_button("Clear").clicked() {
                    select = Some(None);
                }
            });
            egui::ScrollArea::vertical()
                .id_salt("inspector_explain")
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(egui::RichText::new(c.explain(id)).monospace().small())
                            .wrap_mode(egui::TextWrapMode::Extend),
                    );
                });
        }

        if let Some(sel) = select {
            self.select(sel);
        }
    }

    fn focus_on_aabb(&mut self, aabb: Aabb) {
        let (bmin, bmax) = self.scene_bounds;
        let (_, scale) = physical_extent_and_scale(bmin, bmax);
        let center_phys = aabb.center();
        let size_phys = aabb.size();
        let center_norm = (Vector3::new(
            center_phys.x as f32,
            center_phys.y as f32,
            center_phys.z as f32,
        ) - bmin)
            * scale;
        let extent_norm =
            Vector3::new(size_phys.x as f32, size_phys.y as f32, size_phys.z as f32) * scale;
        self.camera.target = [center_norm.x, center_norm.y, center_norm.z];
        self.camera.distance = (extent_norm.magnitude() * 1.8).clamp(0.8, 30.0);
    }

    /// Bakes the compiled setup on the UI's GPU and starts reading back every R, C, and L.
    fn start_circuit_bake(&mut self, render_state: &egui_wgpu::RenderState) {
        let Some(c) = &self.compiled else {
            return;
        };
        let ctx = GpuContext::from_device_queue(
            render_state.device.clone(),
            render_state.queue.clone(),
            PollMode::Manual,
        );
        let started = c
            .setup
            .bake_simulation(ctx.stream(Some("geometry_circuit_bake")))
            .map_err(ec_fdtd_geom::FdtdGeomError::from)
            .and_then(|sim| PendingCircuit::start(&sim).map(|p| (sim, p)));
        match started {
            Ok((sim, pending)) => {
                self.circuit.pending = Some((sim, pending, self.scene_generation));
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

    /// The circuit arrays, if they belong to the current scene.
    fn circuit_arrays(&self) -> Option<&CircuitArrays> {
        self.circuit
            .arrays
            .as_ref()
            .filter(|(_, g)| *g == self.scene_generation)
            .map(|(a, _)| a)
    }

    fn circuit_slice(&self) -> Option<CircuitSlice> {
        let v = self.circuit_view;
        Some(self.circuit_arrays()?.slice(v.quantity, v.axis, v.normal, v.plane))
    }

    /// World-space glyph for an element: an edge's own segment, or a short segment through a
    /// face centre along its normal (the face's magnetic current direction).
    fn element_glyph(&self, faces: bool, axis: Axis3D, idx: Vector3<usize>) -> Option<(Vector3<f32>, Vector3<f32>)> {
        let grid = self.compiled.as_ref()?.grid();
        let lines = &grid.lines;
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
            if let (Some(v), Some((a, b))) = (v, self.element_glyph(q.on_faces(), e.axis, e.index)) {
                list.line(a, b, circuit_color(q, v, range), 4.0);
            }
        }
    }

    /// The circuit section of the Inspector: bake status, family and slice pickers, a heatmap
    /// of the slice with hover readout, and the inspected cell's 18 element values.
    fn circuit_ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        egui::CollapsingHeader::new("Equivalent circuit")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let busy = self.circuit.pending.is_some();
                    let enabled = render_state.is_some() && self.compiled.is_some() && !busy;
                    if ui
                        .add_enabled(enabled, egui::Button::new("Bake & read back"))
                        .on_hover_text(
                            "Bakes the compiled Setup on the GPU and reads back every edge R/C \
                             and face L the solver will use (PEC and lumped overrides included)",
                        )
                        .clicked()
                        && let Some(rs) = render_state
                    {
                        self.start_circuit_bake(rs);
                    }
                    ui.checkbox(&mut self.circuit_auto_bake, "Auto");
                    if busy {
                        ui.spinner();
                    }
                });
                if let Some(err) = &self.circuit.error {
                    ui.colored_label(egui::Color32::LIGHT_RED, err);
                }
                if self.circuit.arrays.is_some() && self.circuit_arrays().is_none() {
                    ui.label(egui::RichText::new("Stale: the scene changed since the bake.").small().weak());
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
                    ui.label(if v.quantity.on_faces() { "normal" } else { "along" });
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
                ui.add(egui::Slider::new(&mut v.plane, 0..=extent.saturating_sub(1)).text("plane"));
                ui.horizontal(|ui| {
                    ui.checkbox(&mut v.show_slice_glyphs, "Slice in 3D");
                    ui.checkbox(&mut v.show_cell_glyphs, "Cell glyphs");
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
                    .is_none_or(|(_, v, g)| *v != view || *g != self.scene_generation);
                if stale {
                    let (rows, cols) = slice.values.dim();
                    // Row 0 at the bottom, so +row points up like the 3D axes.
                    let pixels = (0..rows)
                        .rev()
                        .flat_map(|r| (0..cols).map(move |c| (r, c)))
                        .map(|(r, c)| rgba_to_color32(circuit_color(slice.quantity, slice.values[[r, c]], range)))
                        .collect();
                    let image = egui::ColorImage::new([cols, rows], pixels);
                    let tex = ui.ctx().load_texture("geometry_circuit_slice", image, egui::TextureOptions::NEAREST);
                    self.circuit.texture = Some((tex, view, self.scene_generation));
                }
                let Some((tex, _, _)) = &self.circuit.texture else {
                    return;
                };
                let (rows, cols) = slice.values.dim();
                let width = ui.available_width().min(280.0);
                let height = (width * rows as f32 / cols.max(1) as f32).min(260.0);
                let resp = ui.add(
                    egui::Image::new((tex.id(), egui::vec2(width, height))).sense(egui::Sense::hover()),
                );
                if let Some(pos) = resp.hover_pos() {
                    let u = ((pos.x - resp.rect.left()) / resp.rect.width() * cols as f32) as usize;
                    let w = ((resp.rect.bottom() - pos.y) / resp.rect.height() * rows as f32) as usize;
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
                            rows, cols, slice.row_axis.label(), slice.col_axis.label(), fmt(lo), fmt(hi)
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
                                format_circuit_value(CircuitQuantity::Resistance, e.resistance.unwrap_or(f32::NAN)),
                                format_circuit_value(CircuitQuantity::Capacitance, e.capacitance.unwrap_or(f32::NAN)),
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
                                format_circuit_value(CircuitQuantity::Inductance, f.inductance.unwrap_or(f32::NAN)),
                            ))
                            .small(),
                        );
                    }
                }
            });
        ui.separator();
    }

    /// Per-cell colours for the current `color_by` mode (alpha from the material, so the
    /// dielectric opacity slider still applies), plus the legend. Empty in material mode.
    fn compute_cell_colors(&self) -> (Vec<u32>, Option<Legend>) {
        let (Some(c), Some(scene)) = (&self.compiled, &self.scene) else {
            return (Vec::new(), None);
        };
        let raster = &c.raster.raster;
        let visuals = self.effective_material_visuals();
        let alpha = |m: u16| visuals.get(m as usize).map_or(1.0, |v| v.color[3]);
        let pack = |m: u16, mut col: Rgba| {
            if m == MaterialId::AIR.0 {
                return 0;
            }
            col[3] = alpha(m).max(1.0 / 255.0);
            pack_rgba8(col)
        };
        match self.color_by {
            ColorBy::Material => (Vec::new(), None),
            ColorBy::Owner => {
                let colors = raster
                    .cell_materials
                    .iter()
                    .zip(raster.cell_owner.iter())
                    .map(|(&m, owner)| pack(m, owner.map_or([0.5, 0.5, 0.5, 1.0], entity_color)))
                    .collect();
                let swatches = raster
                    .owned_cell_counts()
                    .into_iter()
                    .filter(|(_, n)| n.volume > 0)
                    .map(|(id, n)| (format!("{} ({} cells)", scene.describe(id), n.volume), entity_color(id)))
                    .collect();
                (colors, Some(Legend::Swatches(swatches)))
            }
            ColorBy::Quantity(q) => {
                let values = cell_quantity(c, q);
                let log = q == CellQuantity::SigmaK;
                let f = |v: f32| if log { v.max(SIGMA_FLOOR).log10() } else { v };
                let (lo, hi) = solid_range(raster, &values).map_or((0.0, 1.0), |(a, b)| (f(a), f(b)));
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

    /// Recomputes the cell colours if the mode, scene, or material visuals changed.
    fn refresh_cell_colors(&mut self) {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for v in self.effective_material_visuals() {
            v.color.map(f32::to_bits).hash(&mut h);
            v.visible.hash(&mut h);
        }
        let key = (self.color_by, self.scene_generation, h.finish());
        if self.cell_colors_key != Some(key) {
            let (colors, legend) = self.compute_cell_colors();
            self.cell_colors = colors;
            self.legend = legend;
            self.cell_colors_key = Some(key);
            self.cell_colors_pending = true;
        }
    }

    /// The legend for the active colour-by mode, bottom-left of the Yee view.
    fn draw_legend(&self, ui: &egui::Ui, rect: egui::Rect) {
        let Some(legend) = &self.legend else {
            return;
        };
        let painter = ui.painter().with_clip_rect(rect);
        let font = egui::FontId::proportional(11.0);
        let text_color = egui::Color32::from_gray(235);
        let pad = 8.0;
        match legend {
            Legend::Scale { title, lo, hi, log } => {
                let (w, h) = (180.0, 12.0);
                let bar = egui::Rect::from_min_size(
                    rect.left_bottom() + egui::vec2(pad + 6.0, -pad - 6.0 - h - 14.0),
                    egui::vec2(w, h),
                );
                painter.rect_filled(bar.expand2(egui::vec2(6.0, 22.0)).translate(egui::vec2(0.0, -4.0)), 4.0, egui::Color32::from_black_alpha(160));
                let n = 48;
                for s in 0..n {
                    let x0 = bar.left() + w * s as f32 / n as f32;
                    let strip = egui::Rect::from_min_max(
                        egui::pos2(x0, bar.top()),
                        egui::pos2(x0 + w / n as f32 + 0.5, bar.bottom()),
                    );
                    painter.rect_filled(strip, 0.0, rgba_to_color32(colormap((s as f32 + 0.5) / n as f32)));
                }
                let fmt = |v: f32| {
                    if *log {
                        format!("{:.1e}", 10f32.powf(v))
                    } else {
                        format!("{v:.3}")
                    }
                };
                painter.text(bar.left_top() - egui::vec2(0.0, 3.0), egui::Align2::LEFT_BOTTOM, *title, font.clone(), text_color);
                painter.text(bar.left_bottom() + egui::vec2(0.0, 2.0), egui::Align2::LEFT_TOP, fmt(*lo), font.clone(), text_color);
                painter.text(bar.right_bottom() + egui::vec2(0.0, 2.0), egui::Align2::RIGHT_TOP, fmt(*hi), font, text_color);
            }
            Legend::Swatches(entries) => {
                let row = 15.0;
                let shown = entries.len().min(10);
                let height = row * shown as f32 + 6.0;
                let top_left = rect.left_bottom() + egui::vec2(pad, -pad - height);
                painter.rect_filled(
                    egui::Rect::from_min_size(top_left, egui::vec2(230.0, height)),
                    4.0,
                    egui::Color32::from_black_alpha(160),
                );
                for (r, (label, color)) in entries.iter().take(shown).enumerate() {
                    let y = top_left.y + 3.0 + row * r as f32;
                    painter.rect_filled(
                        egui::Rect::from_min_size(egui::pos2(top_left.x + 6.0, y + 2.0), egui::vec2(10.0, 10.0)),
                        2.0,
                        rgba_to_color32(*color),
                    );
                    painter.text(egui::pos2(top_left.x + 22.0, y), egui::Align2::LEFT_TOP, label, font.clone(), text_color);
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

    fn effective_op_overrides(&self) -> Vec<(f32, u32)> {
        self.painter_ops
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let hidden_by_solo = self.solo_op.is_some_and(|s| s != idx && item.is_add);
                let mut flags = 0u32;
                if !item.visible || hidden_by_solo {
                    flags |= OP_FLAG_HIDDEN;
                }
                if self.hovered_op == Some(idx) || self.selected_op == Some(idx) {
                    flags |= OP_FLAG_HIGHLIGHT;
                }
                (item.opacity, flags)
            })
            .collect()
    }

    fn sync_layer_params(
        &self,
        render_state: Option<&egui_wgpu::RenderState>,
        bg: [f32; 4],
        gizmos: GizmoList,
        push_cell_colors: bool,
    ) {
        let mat_visuals = self.effective_material_visuals();
        let op_overrides = self.effective_op_overrides();
        let pec_alpha = if self.show_conductors { 1.0 } else { 0.0 };

        if let Some(rs) = render_state {
            let mut renderer = rs.renderer.write();
            if let Some(res) = renderer.callback_resources.get_mut::<GeometryViewportResources>()
                && let Some(entry) = res.entries.get_mut(&self.viewport_id)
            {
                entry.csg_layer.camera = self.camera;
                entry.csg_layer.clip_min = self.clip_min;
                entry.csg_layer.clip_max = self.clip_max;
                entry.csg_layer.background = bg;
                entry.csg_layer.clear_color = Some(bg);
                entry.csg_layer.set_material_visuals(&mat_visuals);
                entry.csg_layer.set_op_overrides(&op_overrides);

                entry.yee_layer.camera = self.camera;
                entry.yee_layer.clip_min = self.clip_min;
                entry.yee_layer.clip_max = self.clip_max;
                entry.yee_layer.show_gridlines = self.show_gridlines;
                entry.yee_layer.gridline_width = self.gridline_width;
                entry.yee_layer.background = bg;
                entry.yee_layer.clear_color = Some(bg);
                entry.yee_layer.pec_color[3] = pec_alpha;
                entry.yee_layer.set_material_visuals(&mat_visuals);
                if push_cell_colors {
                    let colors = (self.color_by != ColorBy::Material)
                        .then_some(self.cell_colors.as_slice());
                    entry.yee_layer.set_cell_colors(colors);
                }

                entry.background = bg;
                entry.gizmo_segments = gizmos.segments;
                entry.gizmo_style = GizmoStyle {
                    xray_alpha: self.xray_alpha,
                    ..GizmoStyle::default()
                };
            }
        }
    }

    fn draw_viewport(&mut self, ui: &mut egui::Ui, title: &str, slot: RenderSlot, size: egui::Vec2) {
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());

        // Interactive orbit + zoom shared across both viewports.
        if response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            self.camera.yaw -= delta.x * 0.01;
            self.camera.pitch = (self.camera.pitch + delta.y * 0.01)
                .clamp(-std::f32::consts::FRAC_PI_2 + 0.01, std::f32::consts::FRAC_PI_2 - 0.01);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                let factor = (-scroll * 0.0025).exp();
                self.camera.distance = (self.camera.distance * factor).clamp(0.5, 200.0);
            }
        }

        let aspect = (rect.width() / rect.height().max(1.0)).max(1e-3);
        let view = self.physical_view(aspect);
        if response.clicked()
            && let Some(pos) = response.interact_pointer_pos()
        {
            let id = self.pick_at(slot, &view, rect, pos);
            self.select(id);
        }
        // The last cell hovered in the Yee view stays inspected (and outlined) until another is
        // hovered, so the Inspector's links to it remain clickable.
        if slot == RenderSlot::Yee
            && let Some(pos) = response.hover_pos()
            && let Some(cell) = self.cell_at(&view, rect, pos)
        {
            self.hovered_cell = Some(cell);
        }

        let ppp = ui.ctx().pixels_per_point();
        let size_px = [
            (rect.width() * ppp).round().max(1.0) as u32,
            (rect.height() * ppp).round().max(1.0) as u32,
        ];
        let cb = egui_wgpu::Callback::new_paint_callback(
            rect,
            GeometryPaintCallback {
                viewport_id: self.viewport_id,
                slot,
                aspect,
                size_px,
            },
        );
        ui.painter().add(cb);

        if self.show_labels {
            self.draw_labels(ui, &view, rect);
        }
        if slot == RenderSlot::Yee {
            self.draw_legend(ui, rect);
        }

        // Subtle corner label overlay.
        let badge_pos = rect.left_top() + egui::vec2(10.0, 8.0);
        ui.painter().text(
            badge_pos,
            egui::Align2::LEFT_TOP,
            title,
            egui::FontId::proportional(13.0),
            egui::Color32::from_rgba_unmultiplied(235, 240, 250, 220),
        );
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        egui::Panel::left("geometry_controls_panel")
            .resizable(true)
            .default_size(290.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Geometry & Mesher");
                    ui.separator();

                    // Preset selector
                    ui.label("Preset Scene");
                    egui::ComboBox::from_id_salt("geom_preset_combo")
                        .selected_text(self.preset.label())
                        .width(ui.available_width())
                        .show_ui(ui, |ui| {
                            for &preset in GeometryPreset::ALL {
                                if ui
                                    .selectable_value(&mut self.preset, preset, preset.label())
                                    .changed()
                                {
                                    self.dirty = true;
                                    self.fit_camera_next = true;
                                }
                            }
                        });

                    ui.add_space(6.0);
                    ui.label("View Mode");
                    ui.horizontal_wrapped(|ui| {
                        for mode in [
                            ViewMode::SideBySide,
                            ViewMode::AnalyticalCsg,
                            ViewMode::YeeGridDda,
                        ] {
                            ui.selectable_value(&mut self.view_mode, mode, mode.label());
                        }
                    });

                    ui.separator();
                    ui.strong("Auto-Mesher Parameters");

                    let mut changed = false;
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.f_max_ghz, 1.0..=30.0)
                                .text("f_max (GHz)")
                                .fixed_decimals(1),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.cells_per_wavelength, 6.0..=30.0)
                                .text("Cells / λ")
                                .fixed_decimals(0),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.max_grading_ratio, 1.05..=2.0)
                                .text("Max Ratio")
                                .fixed_decimals(2),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.feature_min_cells, 1..=12)
                                .text("Edge min cells"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.padding_mm, 0.5..=15.0)
                                .text("Padding (mm)")
                                .fixed_decimals(1),
                        )
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut self.pml_cells, 0..=10).text("PML cells"))
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.subcell_samples, 1..=3)
                                .text("Subcell N"),
                        )
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.thirds_rule_enabled, "Thirds Rule (2D metal edges)")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.auto_pml_quarter_wave, "Auto λ_max/4 PML clearance")
                        .changed();
                    if self.auto_pml_quarter_wave {
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.f_min_ghz, 0.5..=self.f_max_ghz)
                                    .text("f_min (GHz)")
                                    .fixed_decimals(1),
                            )
                            .changed();
                    }

                    if changed {
                        self.dirty = true;
                    }

                    ui.separator();
                    ui.strong("Visualisation & Cutaway");
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.show_dielectrics, "Dielectrics");
                        ui.checkbox(&mut self.show_conductors, "Conductors / PEC");
                    });
                    if self.show_dielectrics {
                        ui.add(
                            egui::Slider::new(&mut self.dielectric_opacity, 0.05..=1.0)
                                .text("Dielectric opacity")
                                .fixed_decimals(2),
                        );
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut self.show_feature_gizmos, "Feature gizmos");
                        ui.checkbox(&mut self.show_lowered_gizmos, "Lowered items");
                        ui.checkbox(&mut self.show_labels, "Labels");
                        ui.checkbox(&mut self.show_rulers, "Grading rulers")
                            .on_hover_text(
                                "Cells along the domain edges coloured by grading ratio \
                                 (green 1 → red at Max Ratio, violet PML); ticks per grid line, \
                                 long for anchors (white op, cyan feature, pink override)",
                            );
                        ui.checkbox(&mut self.show_domain_boxes, "Domain / PML");
                    });
                    ui.add(
                        egui::Slider::new(&mut self.xray_alpha, 0.0..=1.0)
                            .text("Gizmo X-ray")
                            .fixed_decimals(2),
                    )
                    .on_hover_text("Opacity of gizmo parts hidden behind geometry");
                    ui.horizontal(|ui| {
                        ui.label("Colour cells by");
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
                        "Yee view only. εr/σ/μr are the solver's subcell-averaged values (σ on a \
                         log scale); mixed cells shows how much of each cell its dominant \
                         material covers.",
                    );
                    ui.checkbox(&mut self.show_gridlines, "Show Yee Gridlines");
                    if self.show_gridlines {
                        ui.add(
                            egui::Slider::new(&mut self.gridline_width, 0.01..=0.15)
                                .text("Line width"),
                        );
                    }

                    for (axis_i, label) in [(0, "Clip X"), (1, "Clip Y"), (2, "Clip Z")] {
                        ui.horizontal(|ui| {
                            ui.label(label);
                            ui.add(
                                egui::Slider::new(&mut self.clip_min[axis_i], 0.0..=0.95)
                                    .max_decimals(2)
                                    .show_value(false),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.clip_max[axis_i], 0.05..=1.0)
                                    .max_decimals(2)
                                    .show_value(false),
                            );
                            if self.clip_min[axis_i] >= self.clip_max[axis_i] {
                                self.clip_min[axis_i] = (self.clip_max[axis_i] - 0.05).max(0.0);
                            }
                        });
                    }

                    ui.horizontal(|ui| {
                        if ui.button("Iso").clicked() {
                            self.camera.set_preset_iso();
                        }
                        if ui.button("XY").clicked() {
                            self.camera.set_preset_top_z();
                        }
                        if ui.button("XZ").clicked() {
                            self.camera.set_preset_xz();
                        }
                        if ui.button("YZ").clicked() {
                            self.camera.set_preset_yz();
                        }
                        if ui.button("Reset").clicked() {
                            self.clip_min = [0.0, 0.0, 0.0];
                            self.clip_max = [1.0, 1.0, 1.0];
                            self.fit_camera_next = true;
                            self.dirty = true;
                        }
                    });

                    ui.separator();
                    ui.strong("Painter's List (CSG Ops)");
                    self.hovered_op = None;
                    let mut focus_target: Option<Aabb> = None;
                    for idx in 0..self.painter_ops.len() {
                        let is_selected = self.selected_op == Some(idx);
                        let is_solo = self.solo_op == Some(idx);
                        let item_color = self.painter_ops[idx].color;
                        let is_add = self.painter_ops[idx].is_add;
                        let item_aabb = self.painter_ops[idx].aabb;

                        let row_resp = ui.horizontal(|ui| {
                            ui.checkbox(&mut self.painter_ops[idx].visible, "");
                            let badge = if is_add { "+" } else { "-" };
                            let swatch = egui::Color32::from_rgb(
                                (item_color[0] * 255.0) as u8,
                                (item_color[1] * 255.0) as u8,
                                (item_color[2] * 255.0) as u8,
                            );
                            ui.colored_label(swatch, badge);
                            let lbl = ui
                                .selectable_label(
                                    is_selected,
                                    format!(
                                        "{} {}",
                                        self.painter_ops[idx].id, self.painter_ops[idx].label
                                    ),
                                )
                                .on_hover_text(format!(
                                    "Entity {}, painter position {idx}",
                                    self.painter_ops[idx].id
                                ));
                            if lbl.clicked() {
                                let id = self.painter_ops[idx].id;
                                self.select((!is_selected).then_some(id));
                            }
                            if lbl.hovered() {
                                self.hovered_op = Some(idx);
                            }
                            if ui
                                .small_button("◎")
                                .on_hover_text("Focus camera on this primitive")
                                .clicked()
                            {
                                focus_target = Some(item_aabb);
                                self.select(Some(self.painter_ops[idx].id));
                            }
                            if is_add {
                                let solo_btn = ui
                                    .selectable_label(is_solo, "S")
                                    .on_hover_text("Solo / isolate this primitive");
                                if solo_btn.clicked() {
                                    self.solo_op = if is_solo { None } else { Some(idx) };
                                }
                            }
                        });
                        if row_resp.response.hovered() {
                            self.hovered_op = Some(idx);
                        }
                        if is_selected && is_add {
                            ui.indent(format!("op_opacity_{idx}"), |ui| {
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.painter_ops[idx].opacity,
                                        0.0..=1.0,
                                    )
                                    .text("Op opacity")
                                    .fixed_decimals(2),
                                );
                            });
                        }
                    }
                    if let Some(aabb) = focus_target {
                        self.focus_on_aabb(aabb);
                    }

                    ui.separator();
                    ui.strong("Generated Yee Grid");
                    if let Some(ref err) = self.last_error {
                        ui.colored_label(egui::Color32::LIGHT_RED, err);
                    }
                    for warn in &self.diagnostics.warnings {
                        ui.colored_label(egui::Color32::from_rgb(235, 185, 75), format!("⚠ {warn}"));
                    }
                    if let Some(ref s) = self.summary {
                        ui.label(format!(
                            "Cells: {} × {} × {} ({})",
                            s.size.x, s.size.y, s.size.z, s.total_cells
                        ));
                        ui.label(format!(
                            "dx: {:.3}..{:.3} mm (max r = {:.2})",
                            s.min_spacing_mm.x, s.max_spacing_mm.x, s.max_ratio.x
                        ));
                        ui.label(format!(
                            "dy: {:.3}..{:.3} mm (max r = {:.2})",
                            s.min_spacing_mm.y, s.max_spacing_mm.y, s.max_ratio.y
                        ));
                        ui.label(format!(
                            "dz: {:.3}..{:.3} mm (max r = {:.2})",
                            s.min_spacing_mm.z, s.max_spacing_mm.z, s.max_ratio.z
                        ));
                        ui.label(format!(
                            "CFL dt: {:.3} ps | PEC sheets: {}",
                            s.dt_ps, s.pec_sheet_count
                        ));
                    }
                });
            });

        if self.dirty {
            self.rebuild_scene(render_state);
            if self.circuit_auto_bake
                && let Some(rs) = render_state
            {
                self.start_circuit_bake(rs);
            }
        }
        self.poll_circuit(ui.ctx());

        let dark_bg = if ui.visuals().dark_mode {
            [0.06, 0.08, 0.11, 1.0]
        } else {
            [0.92, 0.94, 0.96, 1.0]
        };

        egui::Panel::right("geometry_inspector_panel")
            .resizable(true)
            .default_size(300.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("geometry_inspector_scroll")
                    .show(ui, |ui| self.inspector_ui(ui, render_state));
            });

        egui::CentralPanel::default().show(ui, |ui| {
            let avail = ui.available_size();
            match self.view_mode {
                ViewMode::SideBySide => {
                    let gap = 6.0;
                    let half_w = ((avail.x - gap) * 0.5).max(64.0);
                    let h = avail.y.max(64.0);
                    ui.horizontal(|ui| {
                        self.draw_viewport(
                            ui,
                            "Analytical CSG (Raymarched)",
                            RenderSlot::Csg,
                            egui::vec2(half_w, h),
                        );
                        ui.add_space(gap);
                        self.draw_viewport(
                            ui,
                            "Rasterised Yee Grid (Non-Uniform DDA)",
                            RenderSlot::Yee,
                            egui::vec2(half_w, h),
                        );
                    });
                }
                ViewMode::AnalyticalCsg => {
                    self.draw_viewport(
                        ui,
                        "Analytical CSG (Raymarched)",
                        RenderSlot::Csg,
                        avail.max(egui::vec2(64.0, 64.0)),
                    );
                }
                ViewMode::YeeGridDda => {
                    self.draw_viewport(
                        ui,
                        "Rasterised Yee Grid (Non-Uniform DDA)",
                        RenderSlot::Yee,
                        avail.max(egui::vec2(64.0, 64.0)),
                    );
                }
            }
        });

        // Push updated camera/clip/gridline settings and gizmos to GPU layer state before
        // prepare() runs.
        let gizmos = self.build_gizmos();
        self.refresh_cell_colors();
        let push_cell_colors = std::mem::take(&mut self.cell_colors_pending);
        self.sync_layer_params(render_state, dark_bg, gizmos, push_cell_colors);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_compiles_and_is_inspectable() {
        for &preset in GeometryPreset::ALL {
            let mut page = GeometryPage::unrendered(0);
            page.preset = preset;
            page.rebuild_scene(None);
            // Only selection gizmos below.
            page.show_rulers = false;
            page.show_domain_boxes = false;
            let name = preset.label();
            assert!(page.last_error.is_none(), "{name}: {:?}", page.last_error);
            let scene = page.scene.as_ref().unwrap();
            let n_features = scene.feature_ids().len();
            let feature_items = page
                .inspector
                .items
                .iter()
                .filter(|i| i.stage == Stage::Feature)
                .count();
            assert_eq!(feature_items, n_features, "{name}");
            if matches!(
                preset,
                GeometryPreset::InsetPatchAntenna | GeometryPreset::DifferentialMicrostrip
            ) {
                assert!(n_features > 0, "{name}: expected features");
            }

            // Every selectable entity has an explanation and gizmos.
            let ids: Vec<EntityId> =
                scene.op_ids().iter().chain(scene.feature_ids()).copied().collect();
            for id in ids {
                let c = page.compiled.as_ref().unwrap();
                assert!(!c.explain(id).is_empty(), "{name}: {id}");
                page.select(Some(id));
                assert!(!page.build_gizmos().is_empty(), "{name}: no gizmos for {id}");
            }
        }
    }

    #[test]
    fn rulers_cover_every_line_and_selection_adds_anchor_planes() {
        let mut page = GeometryPage::unrendered(0);
        page.preset = GeometryPreset::DifferentialMicrostrip;
        page.rebuild_scene(None);
        let c = page.compiled.as_ref().unwrap();
        for axis in Axis3D::ALL {
            assert_eq!(
                page.mesh_lines[axis as usize].len(),
                c.grid().lines.get_axis(axis).len()
            );
        }

        page.show_domain_boxes = false;
        page.show_feature_gizmos = false;
        let rulers = page.build_gizmos().segments.len();
        // One segment per cell plus one tick per line, on each axis.
        let expected: usize = page.mesh_lines.iter().map(|l| 2 * l.len() - 1).sum();
        assert_eq!(rulers, expected);

        let trace = page.scene.as_ref().unwrap().op_ids()[2];
        page.select(Some(trace));
        page.show_lowered_gizmos = false;
        let with_sel = page.build_gizmos().segments.len();
        let planes = entity_anchors(page.compiled.as_ref().unwrap().grid(), trace).len();
        assert!(planes >= 5, "a trace sheet anchors its plane and four edges: {planes}");
        // Selection box (12 edges, flat in z: 4) + 4 edges per anchor plane.
        assert!(with_sel >= rulers + 4 + 4 * planes, "{with_sel} vs {rulers} + planes {planes}");

        page.selected_line = Some((Axis3D::Z, 3));
        assert_eq!(page.build_gizmos().segments.len(), with_sel + 4);
    }

    #[test]
    fn colour_by_modes_cover_solid_cells_and_cache() {
        let mut page = GeometryPage::unrendered(0);
        page.preset = GeometryPreset::CoaxialViaTransition;
        page.rebuild_scene(None);
        let raster = &page.compiled.as_ref().unwrap().raster.raster;
        let n = raster.cell_materials.len();
        let solid: Vec<bool> = raster.cell_materials.iter().map(|&m| m != 0).collect();

        page.refresh_cell_colors();
        assert!(page.cell_colors.is_empty() && page.legend.is_none());
        assert!(std::mem::take(&mut page.cell_colors_pending));

        for mode in ColorBy::ALL.into_iter().skip(1) {
            page.color_by = mode;
            page.refresh_cell_colors();
            assert!(std::mem::take(&mut page.cell_colors_pending), "{mode:?}");
            assert_eq!(page.cell_colors.len(), n, "{mode:?}");
            for (&c, &is_solid) in page.cell_colors.iter().zip(&solid) {
                assert_eq!(c != 0, is_solid, "{mode:?}: air cells are uncoloured");
            }
            match (&page.legend, mode) {
                (Some(Legend::Swatches(entries)), ColorBy::Owner) => {
                    assert!(entries.iter().any(|(l, _)| l.contains("\"substrate\"")), "{entries:?}");
                    assert!(entries.iter().any(|(l, _)| l.contains("\"via\"")), "{entries:?}");
                }
                (Some(Legend::Scale { lo, hi, log, .. }), ColorBy::Quantity(q)) => {
                    assert!(lo <= hi, "{mode:?}");
                    assert_eq!(*log, q == CellQuantity::SigmaK);
                }
                other => panic!("{mode:?}: unexpected legend {other:?}"),
            }
            // Unchanged inputs: no recompute, nothing to push.
            page.refresh_cell_colors();
            assert!(!page.cell_colors_pending, "{mode:?}");
        }
        // Changing dielectric opacity changes the colours' alpha.
        page.dielectric_opacity = 0.9;
        page.refresh_cell_colors();
        assert!(page.cell_colors_pending);
        // A rebuild invalidates them too.
        page.cell_colors_pending = false;
        page.rebuild_scene(None);
        page.refresh_cell_colors();
        assert!(page.cell_colors_pending);
    }

    #[test]
    fn clicking_the_view_centre_picks_something() {
        let mut page = GeometryPage::unrendered(0);
        page.rebuild_scene(None);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0));
        let view = page.physical_view(400.0 / 300.0);
        for slot in [RenderSlot::Csg, RenderSlot::Yee] {
            let id = page.pick_at(slot, &view, rect, rect.center());
            assert!(id.is_some(), "{slot:?}: nothing under the view centre");
        }
        page.hovered_cell = page.cell_at(&view, rect, rect.center());
        assert!(page.hovered_cell.is_some());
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
        assert_eq!(circuit_color(r, OPEN_RESISTANCE, range), [0.18, 0.19, 0.22, 1.0]);
        assert_eq!(circuit_color(r, 0.0, range), [1.0, 0.82, 0.3, 1.0]);
        assert_eq!(circuit_color(r, 1.0, range), colormap(0.0));
        assert_eq!(circuit_color(r, 100.0, range), colormap(1.0));
        assert_eq!(circuit_color(CircuitQuantity::Capacitance, 10.0, range), colormap(0.5));
        assert!(!circuit_scalable(r, OPEN_RESISTANCE) && !circuit_scalable(r, 0.0));
        assert!(circuit_scalable(CircuitQuantity::Inductance, 1e-12));
    }

    #[test]
    fn circuit_glyphs_follow_the_slice_and_the_inspected_cell() {
        let mut page = GeometryPage::unrendered(0);
        page.rebuild_scene(None);
        let size = page.compiled.as_ref().unwrap().setup.size;
        page.circuit.arrays = Some((synthetic_circuit(size), page.scene_generation));
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0));
        let view = page.physical_view(400.0 / 300.0);
        page.hovered_cell = page.cell_at(&view, rect, rect.center());
        assert!(page.hovered_cell.is_some());
        let lines = page.compiled.as_ref().unwrap().grid().lines.clone();
        let on_line = |a: Axis3D, x: f32| {
            lines.get_axis(a).iter().any(|&l| (l as f32 - x).abs() <= 1e-6 * (1.0 + x.abs()))
        };

        for (q, per_cell) in [(CircuitQuantity::Capacitance, 12), (CircuitQuantity::Inductance, 6)] {
            page.circuit_view = CircuitView { quantity: q, ..CircuitView::default() };
            let slice = page.circuit_slice().unwrap();
            let (rows, cols) = slice.values.dim();
            let step = ((rows * cols) as f64 / 40_000.0).sqrt().ceil().max(1.0) as usize;
            let expected = rows.div_ceil(step) * cols.div_ceil(step);

            let mut list = GizmoList::default();
            page.push_slice_glyphs(&mut list);
            assert_eq!(list.segments.len(), expected, "{q:?}");
            // Edges run node to node along their axis; face glyphs are centred on their node
            // plane along the normal and lie between nodes across it.
            let a = slice.axis as usize;
            for seg in &list.segments {
                assert!(seg.b[a] > seg.a[a], "{q:?}: glyph not along {:?}", slice.axis);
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
            page.push_cell_glyphs(&mut list);
            assert_eq!(list.segments.len(), per_cell, "{q:?}");
        }

        // A rebuild makes the arrays stale: no glyphs until the next bake.
        page.rebuild_scene(None);
        assert!(page.circuit_arrays().is_none() && page.circuit_slice().is_none());
        let mut list = GizmoList::default();
        page.push_slice_glyphs(&mut list);
        page.push_cell_glyphs(&mut list);
        assert!(list.is_empty());
    }
}
