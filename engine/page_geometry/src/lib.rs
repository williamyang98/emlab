//! Interactive 3D CSG geometry, automatic graded Yee-grid mesher, and GPU visualiser page.
//!
//! Renders both the analytical CSG input (`CsgGeomLayer`) and the exact rasterised non-uniform
//! Yee grid (`YeeGridLayer`) side-by-side or toggled using a shared physical `Camera3D`.
//! All `wgpu` handles live in `egui_wgpu::Renderer::callback_resources` (@pitfall(PIT-005)).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use cgmath::{Deg, InnerSpace, Quaternion, Rotation3, Vector3};
use ec_fdtd_geom::{RasteriseConfig, RasterisedScene};
use em_geom::{
    Aabb, AxisIntervalOverride, CsgOp, EntityId, FaceSpec, GeometryScene, GpuMaterialVisual, Material,
    MaterialId, MaterialKind, MeshConfig, MeshDiagnostics, OP_FLAG_HIDDEN, OP_FLAG_HIGHLIGHT,
    Primitive, PrimitiveMeshHint, RasterConfig, ThirdsRuleConfig, pack_materials,
};
use gpu_common::primitives::Axis3D;
use visualiser_ui::{
    camera::{Camera3D, physical_extent_and_scale},
    layers::{CsgGeomLayer, YeeGridLayer},
    shaders::{shader_csg_raymarch::PreparedCsgDraw, shader_yee_dda::PreparedYeeDdaDraw},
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

struct GeometryViewportEntry {
    csg_layer: CsgGeomLayer,
    yee_layer: YeeGridLayer,
    prepared_csg: Option<PreparedCsgDraw>,
    prepared_yee: Option<PreparedYeeDdaDraw>,
    target_format: wgpu::TextureFormat,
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
}

impl egui_wgpu::CallbackTrait for GeometryPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = callback_resources.get_mut::<GeometryViewportResources>()
            && let Some(entry) = res.entries.get_mut(&self.viewport_id)
        {
            match self.slot {
                RenderSlot::Csg => {
                    entry.prepared_csg = entry.csg_layer.prepare_draw(
                        device,
                        queue,
                        entry.target_format,
                        self.aspect,
                    );
                }
                RenderSlot::Yee => {
                    entry.prepared_yee = entry.yee_layer.prepare_draw(
                        device,
                        queue,
                        entry.target_format,
                        self.aspect,
                    );
                }
            }
        }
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
        {
            match self.slot {
                RenderSlot::Csg => {
                    if let Some(ref draw) = entry.prepared_csg {
                        draw.draw(render_pass);
                    }
                }
                RenderSlot::Yee => {
                    if let Some(ref draw) = entry.prepared_yee {
                        draw.draw(render_pass);
                    }
                }
            }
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
            resources.entries.insert(
                viewport_id,
                GeometryViewportEntry {
                    csg_layer,
                    yee_layer,
                    prepared_csg: None,
                    prepared_yee: None,
                    target_format,
                },
            );
        }

        let mut page = Self {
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
        };
        page.rebuild_scene(Some(render_state));
        Ok(page)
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
                scene.add(Primitive::sheet_xy(0.0, (0.0, 20e-3), (0.0, 20e-3)), pec);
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
                scene.add(Primitive::sheet_xy(0.8e-3, (9.1e-3, 10.9e-3), (0.0, 9.2e-3)), pec);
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
                scene.add(Primitive::sheet_xy(0.0, (0.0, 16e-3), (0.0, 24e-3)), pec);
                // Two 1.6 mm traces separated by a 0.8 mm gap
                scene.add(Primitive::sheet_xy(1.2e-3, (6.0e-3, 7.6e-3), (0.0, 24e-3)), pec);
                scene.add(Primitive::sheet_xy(1.2e-3, (8.4e-3, 10.0e-3), (0.0, 24e-3)), pec);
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

        let raster = match RasterisedScene::build(&scene, &cfg, &raster_cfg) {
            Ok(r) => r,
            Err(err) => {
                self.last_error = Some(err.to_string());
                return;
            }
        };

        let dt_ps = match raster.to_setup(0.98) {
            Ok(setup) => setup.dt * 1e12,
            Err(err) => {
                self.last_error = Some(err.to_string());
                return;
            }
        };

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
            self.selected_op = None;
            self.solo_op = None;
        }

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
                entry.yee_layer.set_raster(&scene, &raster, false);
            }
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

    fn sync_layer_params(&self, render_state: Option<&egui_wgpu::RenderState>, bg: [f32; 4]) {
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
        let cb = egui_wgpu::Callback::new_paint_callback(
            rect,
            GeometryPaintCallback {
                viewport_id: self.viewport_id,
                slot,
                aspect,
            },
        );
        ui.painter().add(cb);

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
                                self.selected_op = if is_selected { None } else { Some(idx) };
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
                                self.selected_op = Some(idx);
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
        }

        let dark_bg = if ui.visuals().dark_mode {
            [0.06, 0.08, 0.11, 1.0]
        } else {
            [0.92, 0.94, 0.96, 1.0]
        };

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

        // Push updated camera/clip/gridline settings to GPU layer state before prepare() runs.
        self.sync_layer_params(render_state, dark_bg);
    }
}
