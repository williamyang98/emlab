use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use cgmath::{Vector2, Vector3};
use ec_fdtd_3d::{
    grid::Grid,
    shaders::{
        shader_render_component::{
            ColourMode, Params as ParamsComponents, PreparedDraw, ShaderRenderComponent,
        },
        shader_render_edge_current::{Params as ParamsEdgeCurrent, ShaderRenderEdgeCurrent},
    },
};
use egui::Vec2;
use egui_extras::Size;
use gpu_common::{
    camera_2d::Camera2D,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref, NdGpuArray},
    primitives::{Axis3D, HasAxis3D, Topology3D},
};

use crate::{
    offscreen::SliceCameraConfig,
    overlays::{OverlayVisibility, SceneOverlay, SliceProjection2D, paint_2d_overlays},
};

static NEXT_GRID_VIEWER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct CellComponents {
    pub epsilon_r: NdGpuArray<f32, 3>,
    pub sigma_k: NdGpuArray<f32, 3>,
    pub mu_r: NdGpuArray<f32, 3>,
}

#[derive(Clone)]
pub struct GridComponents {
    pub grid_size: Vector3<usize>,
    pub physical_min: Vector2<f32>,
    pub physical_extent: Vector2<f32>,
    pub x_lines_cpu: Vec<f32>,
    pub y_lines_cpu: Vec<f32>,
    pub grid_lines: Vector3<NdGpuArray<f32, 1>>,
    pub voltage: Vector3<NdGpuArray<f32, 3>>,
    pub current: Vector3<NdGpuArray<f32, 3>>,
    pub cell: CellComponents,
}

impl<'a> From<&'a Grid> for GridComponents {
    fn from(grid: &'a Grid) -> Self {
        let x_lines_cpu = grid.grid_lines.x.cpu.to_vec();
        let y_lines_cpu = grid.grid_lines.y.cpu.to_vec();
        let x_min = x_lines_cpu[0];
        let x_max = x_lines_cpu[grid.size.x];
        let y_min = y_lines_cpu[0];
        let y_max = y_lines_cpu[grid.size.y];
        let width = (x_max - x_min).abs();
        let height = (y_max - y_min).abs();
        let (physical_min, physical_extent) = if width > 0.0 && height > 0.0 {
            (Vector2::new(x_min, y_min), Vector2::new(width, height))
        } else {
            (
                Vector2::new(0.0, 0.0),
                Vector2::new(grid.size.x.max(1) as f32, grid.size.y.max(1) as f32),
            )
        };
        Self {
            grid_size: grid.size,
            physical_min,
            physical_extent,
            x_lines_cpu,
            y_lines_cpu,
            grid_lines: grid.grid_lines.as_vec_ref().map(|x| x.clone()),
            voltage: grid.voltage.as_vec_ref().map(|x| x.clone()),
            current: grid.current.as_vec_ref().map(|x| x.clone()),
            cell: CellComponents {
                epsilon_r: grid.epsilon_r.gpu.clone(),
                sigma_k: grid.sigma_k.gpu.clone(),
                mu_r: grid.mu_r.gpu.clone(),
            },
        }
    }
}

/// User-facing field quantity. The viewers convert this to a shader-facing
/// [`Topology3D`] plus the shader/buffer that knows how to obtain the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quantity {
    Voltage,
    FaceCurrent,
    EdgeCurrent,
    EpsilonR,
    SigmaK,
    MuR,
}

impl Quantity {
    pub const ALL: [Self; 6] = [
        Self::Voltage,
        Self::FaceCurrent,
        Self::EdgeCurrent,
        Self::EpsilonR,
        Self::SigmaK,
        Self::MuR,
    ];

    pub fn topology(self, axis: Axis3D) -> Topology3D {
        match self {
            Self::Voltage | Self::EdgeCurrent => axis.edge_topology(),
            Self::FaceCurrent => axis.face_topology(),
            Self::EpsilonR | Self::SigmaK | Self::MuR => Topology3D::Cell,
        }
    }

    pub fn uses_axis(self) -> bool {
        !matches!(self, Self::EpsilonR | Self::SigmaK | Self::MuR)
    }

    pub fn is_direct(self) -> bool {
        !matches!(self, Self::EdgeCurrent)
    }

    pub fn cell_array<'a>(self, components: &'a GridComponents) -> Option<&'a NdGpuArray<f32, 3>> {
        match self {
            Self::EpsilonR => Some(&components.cell.epsilon_r),
            Self::SigmaK => Some(&components.cell.sigma_k),
            Self::MuR => Some(&components.cell.mu_r),
            _ => None,
        }
    }

    /// Buffer for quantities that can be read directly by a topology shader.
    pub fn direct_data<'a>(
        self,
        components: &'a GridComponents,
        axis: Axis3D,
    ) -> Option<&'a NdGpuArray<f32, 3>> {
        match self {
            Self::Voltage => Some(components.voltage.get_axis(axis)),
            Self::FaceCurrent => Some(components.current.get_axis(axis)),
            Self::EpsilonR | Self::SigmaK | Self::MuR => self.cell_array(components),
            Self::EdgeCurrent => None,
        }
    }
}

struct GridSliceResourceEntry {
    shader_render_component: ShaderRenderComponent,
    shader_render_edge_current: ShaderRenderEdgeCurrent,
    params_components: GpuBufferBinding<ParamsComponents>,
    params_edge_current: GpuBufferBinding<ParamsEdgeCurrent>,
    camera_2d: Camera2D,
    components: Option<GridComponents>,
    prepared: Option<PreparedDraw>,
}

impl GridSliceResourceEntry {
    fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader_render_component = ShaderRenderComponent::new(device.clone(), target_format);
        let shader_render_edge_current =
            ShaderRenderEdgeCurrent::new(device.clone(), target_format);
        let uniform_usage_flags = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM;
        let params_components = GpuBufferBinding::new(
            device.clone(),
            Some("params_components:uniform"),
            Some(uniform_usage_flags),
            None,
        );
        let params_edge_current = GpuBufferBinding::new(
            device.clone(),
            Some("params_edge_current:uniform"),
            Some(uniform_usage_flags),
            None,
        );
        let camera_2d = Camera2D::new(device);
        Self {
            shader_render_component,
            shader_render_edge_current,
            params_components,
            params_edge_current,
            camera_2d,
            components: None,
            prepared: None,
        }
    }
}

#[derive(Default)]
struct GridSliceResources {
    entries: HashMap<u64, GridSliceResourceEntry>,
}

/// Plain `Send + Sync` paint payload passed to `egui_wgpu::Callback`.
///
/// All `wgpu` handles live inside `egui_wgpu::Renderer::callback_resources` so this callback
/// stays `Send + Sync` on both native and `wasm32`.
#[derive(Clone, Copy)]
struct GridSlicePaintCallback {
    viewer_id: u64,
    quantity: Quantity,
    axis_mode: Axis3D,
    z_slice: usize,
    scale: f32,
    clear_colour: wgpu::Color,
    mask_colour: wgpu::Color,
    camera_zoom: f32,
    camera_offset: [f32; 2],
    camera_aspect_ratio: f32,
}

impl egui_wgpu::CallbackTrait for GridSlicePaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(resources) = callback_resources.get_mut::<GridSliceResources>() else {
            return Vec::new();
        };
        let Some(entry) = resources.entries.get_mut(&self.viewer_id) else {
            return Vec::new();
        };
        let Some(components) = entry.components.as_ref() else {
            entry.prepared = None;
            return Vec::new();
        };

        entry.camera_2d.zoom = self.camera_zoom;
        entry.camera_2d.offset = Vector2::new(self.camera_offset[0], self.camera_offset[1]);
        entry.camera_2d.aspect_ratio = self.camera_aspect_ratio;

        let topology = self.quantity.topology(self.axis_mode);
        let prepared = match self.quantity {
            Quantity::Voltage | Quantity::FaceCurrent => {
                let data = self
                    .quantity
                    .direct_data(components, self.axis_mode)
                    .expect("voltage and face current have direct data");
                entry.shader_render_component.prepare_draw(
                    queue,
                    self.clear_colour,
                    self.mask_colour,
                    topology,
                    ColourMode::PositiveNegative,
                    &mut entry.params_components,
                    &mut entry.camera_2d,
                    &components.grid_lines.as_vec_ref(),
                    data,
                    self.z_slice,
                    self.scale,
                )
            }
            Quantity::EdgeCurrent => entry.shader_render_edge_current.prepare_draw(
                queue,
                self.clear_colour,
                self.mask_colour,
                topology,
                &mut entry.params_edge_current,
                &mut entry.camera_2d,
                &components.grid_lines.as_vec_ref(),
                &components.current.as_vec_ref(),
                self.z_slice,
                self.scale,
            ),
            Quantity::EpsilonR | Quantity::SigmaK | Quantity::MuR => {
                let data = self
                    .quantity
                    .cell_array(components)
                    .expect("cell quantities have a cell-centred buffer");
                entry.shader_render_component.prepare_draw(
                    queue,
                    self.clear_colour,
                    self.mask_colour,
                    topology,
                    ColourMode::PositiveNegative,
                    &mut entry.params_components,
                    &mut entry.camera_2d,
                    &components.grid_lines.as_vec_ref(),
                    data,
                    self.z_slice,
                    self.scale,
                )
            }
        };

        entry.prepared = Some(prepared);
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(resources) = callback_resources.get::<GridSliceResources>() else {
            return;
        };
        let Some(entry) = resources.entries.get(&self.viewer_id) else {
            return;
        };
        if let Some(prepared) = &entry.prepared {
            prepared.draw(render_pass);
        }
    }
}

/// 2D Z-slice FDTD viewer that draws directly into egui's own native render pass via
/// `egui_wgpu::Callback` at full viewport resolution (no intermediate fixed-size render texture).
pub struct GridViewer {
    viewer_id: u64,
    label: String,
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    camera_zoom: f32,
    camera_offset: Vector2<f32>,
    camera_aspect_ratio: f32,
    z_slice: usize,
    scale_db: f32,
    clear_colour: wgpu::Color,
    mask_colour: wgpu::Color,
    quantity: Quantity,
    axis_mode: Axis3D,
    components: Option<GridComponents>,
    components_dirty: bool,
    scene_overlay: Option<SceneOverlay>,
    overlay_visibility: OverlayVisibility,
}

impl GridViewer {
    pub fn new(device: wgpu::Device) -> Self {
        Self {
            viewer_id: NEXT_GRID_VIEWER_ID.fetch_add(1, Ordering::Relaxed),
            label: "grid_viewer".to_owned(),
            device,
            target_format: wgpu::TextureFormat::Bgra8Unorm,
            camera_zoom: 1.0,
            camera_offset: Vector2::new(0.0, 0.0),
            camera_aspect_ratio: 1.0,
            z_slice: 0,
            scale_db: 0.0,
            clear_colour: wgpu::Color::BLACK,
            mask_colour: wgpu::Color::WHITE,
            quantity: Quantity::Voltage,
            axis_mode: Axis3D::X,
            components: None,
            components_dirty: true,
            scene_overlay: None,
            overlay_visibility: OverlayVisibility::default(),
        }
    }

    pub fn set_scene_overlay(
        &mut self,
        overlay: Option<SceneOverlay>,
        visibility: OverlayVisibility,
    ) {
        self.scene_overlay = overlay;
        self.overlay_visibility = visibility;
    }

    pub fn set_components(&mut self, components: GridComponents) {
        self.fit_camera_to_components(&components);
        self.z_slice = self.z_slice.min(components.grid_size.z.saturating_sub(1));
        self.components = Some(components);
        self.components_dirty = true;
    }

    pub fn set_view_to_grid(&mut self, grid: &Grid) {
        self.set_components(grid.into());
    }

    fn fit_camera_to_components(&mut self, components: &GridComponents) {
        let max_extent = components
            .physical_extent
            .x
            .max(components.physical_extent.y)
            .max(1e-9);
        self.camera_zoom = 2.0 / max_extent;
        self.camera_offset.x = -(components.physical_min.x + 0.5 * components.physical_extent.x);
        self.camera_offset.y = -(components.physical_min.y + 0.5 * components.physical_extent.y);
    }

    pub fn set_quantity(&mut self, quantity: Quantity) {
        self.quantity = quantity;
    }

    pub fn set_axis_mode(&mut self, axis_mode: Axis3D) {
        self.axis_mode = axis_mode;
    }

    /// Applies a programmatic [`SliceCameraConfig`] directly to this live 2D viewer.
    pub fn apply_camera_config(&mut self, cfg: &SliceCameraConfig) {
        self.quantity = cfg.quantity;
        self.axis_mode = cfg.axis;
        self.scale_db = cfg.scale_db;
        self.set_z_slice(cfg.z_slice);
        if let Some(zoom) = cfg.zoom {
            self.camera_zoom = zoom.max(1e-6);
        } else if let Some(c) = &self.components {
            let max_extent = c.physical_extent.x.max(c.physical_extent.y).max(1e-9);
            self.camera_zoom = 2.0 / max_extent;
        }
        if let Some(off) = cfg.offset {
            self.camera_offset = Vector2::new(off[0], off[1]);
        } else if let Some(c) = &self.components {
            self.camera_offset = Vector2::new(
                -(c.physical_min.x + 0.5 * c.physical_extent.x),
                -(c.physical_min.y + 0.5 * c.physical_extent.y),
            );
        }
        self.clear_colour = wgpu::Color {
            r: cfg.background[0] as f64,
            g: cfg.background[1] as f64,
            b: cfg.background[2] as f64,
            a: cfg.background[3] as f64,
        };
        self.mask_colour = wgpu::Color {
            r: cfg.mask_colour[0] as f64,
            g: cfg.mask_colour[1] as f64,
            b: cfg.mask_colour[2] as f64,
            a: cfg.mask_colour[3] as f64,
        };
    }

    pub fn set_z_slice(&mut self, z_slice: usize) {
        let max_z = self
            .components
            .as_ref()
            .map(|c| c.grid_size.z.saturating_sub(1))
            .unwrap_or(0);
        self.z_slice = z_slice.min(max_z);
    }

    pub fn z_slice(&self) -> usize {
        self.z_slice
    }

    pub fn camera_zoom(&self) -> f32 {
        self.camera_zoom
    }

    pub fn camera_aspect_ratio(&self) -> f32 {
        self.camera_aspect_ratio
    }

    pub fn on_egui_init(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        target_format: wgpu::TextureFormat,
    ) {
        self.target_format = target_format;
        let resources = renderer
            .callback_resources
            .entry::<GridSliceResources>()
            .or_insert_with(GridSliceResources::default);
        let entry = resources
            .entries
            .entry(self.viewer_id)
            .or_insert_with(|| GridSliceResourceEntry::new(self.device.clone(), target_format));
        entry.shader_render_component.set_target_format(target_format);
        entry
            .shader_render_edge_current
            .set_target_format(target_format);
        entry.components = self.components.clone();
        entry.prepared = None;
        self.components_dirty = false;
    }

    /// Synchronizes any updated grid buffers into `renderer.callback_resources` before
    /// `renderer.update_buffers(...)` invokes the paint callback.
    pub fn sync_renderer(&mut self, renderer: &mut egui_wgpu::Renderer) {
        if !self.components_dirty {
            return;
        }
        let resources = renderer
            .callback_resources
            .entry::<GridSliceResources>()
            .or_insert_with(GridSliceResources::default);
        let entry = resources
            .entries
            .entry(self.viewer_id)
            .or_insert_with(|| {
                GridSliceResourceEntry::new(self.device.clone(), self.target_format)
            });
        entry.components = self.components.clone();
        entry.prepared = None;
        self.components_dirty = false;
    }

    pub fn on_command_encoder(
        &mut self,
        _command_encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        self.sync_renderer(renderer);
    }

    pub fn render(&mut self, ui: &mut egui::Ui) {
        let left_width: f32 = 170.0;
        egui_extras::StripBuilder::new(ui)
            .size(Size::exact(left_width))
            .size(Size::remainder())
            .horizontal(|mut strip| {
                strip.cell(|ui| {
                    self.render_controls(ui);
                });
                strip.cell(|ui| {
                    self.render_viewer(ui);
                });
            });
    }

    fn render_controls(&mut self, ui: &mut egui::Ui) {
        let max_z_slice = self
            .components
            .as_ref()
            .map(|c| c.grid_size.z.saturating_sub(1))
            .unwrap_or(0);

        egui::Grid::new(format!("{}:dropdowns", self.label))
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Quantity");
                egui::ComboBox::from_id_salt(format!("{}:quantity:combo_box", self.label))
                    .selected_text(format!("{:?}", self.quantity))
                    .show_ui(ui, |ui| {
                        for quantity in Quantity::ALL {
                            ui.selectable_value(
                                &mut self.quantity,
                                quantity,
                                format!("{:?}", quantity),
                            );
                        }
                    });
                ui.end_row();

                ui.label("Axis");
                ui.add_enabled_ui(self.quantity.uses_axis(), |ui| {
                    egui::ComboBox::from_id_salt(format!("{}:axis:combo_box", self.label))
                        .selected_text(format!("{:?}", self.axis_mode))
                        .show_ui(ui, |ui| {
                            for axis in [Axis3D::X, Axis3D::Y, Axis3D::Z] {
                                ui.selectable_value(
                                    &mut self.axis_mode,
                                    axis,
                                    format!("{:?}", axis),
                                );
                            }
                        });
                });
                ui.end_row();

                const MAX_SCALE_DB: f32 = 100.0;
                ui.label("Scale (dB)");
                ui.add(egui::Slider::new(
                    &mut self.scale_db,
                    -MAX_SCALE_DB..=MAX_SCALE_DB,
                ));
                ui.end_row();

                ui.label("Z slice");
                ui.add(egui::Slider::new(&mut self.z_slice, 0..=max_z_slice));
                ui.end_row();

                let (max_extent, max_offset) = self
                    .components
                    .as_ref()
                    .map(|c| {
                        let extent = c.physical_extent;
                        (extent.x.max(extent.y).max(1e-9), extent)
                    })
                    .unwrap_or((1.0, Vector2::new(1.0, 1.0)));

                let min_zoom = 0.2 / max_extent;
                let max_zoom = 40.0 / max_extent;
                ui.label("Camera zoom");
                ui.add(
                    egui::Slider::new(&mut self.camera_zoom, min_zoom..=max_zoom)
                        .logarithmic(true),
                );
                ui.end_row();

                ui.label("Camera offset x");
                ui.add(egui::Slider::new(
                    &mut self.camera_offset.x,
                    -max_offset.x..=max_offset.x,
                ));
                ui.end_row();

                ui.label("Camera offset y");
                ui.add(egui::Slider::new(
                    &mut self.camera_offset.y,
                    -max_offset.y..=max_offset.y,
                ));
                ui.end_row();
            });

        ui.separator();
        ui.label("Drag: pan  ·  Scroll: zoom");
        if ui.button("Reset view").clicked()
            && let Some(components) = self.components.clone()
        {
            self.fit_camera_to_components(&components);
            ui.ctx().request_repaint();
        }
    }

    fn render_viewer(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();
        let desired = Vec2::new(available.x.max(1.0), available.y.max(1.0));
        let (rect, response) = ui.allocate_exact_size(desired, egui::Sense::click_and_drag());

        let width = rect.width().max(1.0);
        let height = rect.height().max(1.0);
        self.camera_aspect_ratio = width / height;

        let max_extent = self
            .components
            .as_ref()
            .map(|c| c.physical_extent.x.max(c.physical_extent.y).max(1e-9))
            .unwrap_or(1.0);
        let min_zoom = (0.05 / max_extent).min(1e-3);

        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta);
            let zoom = ui.input(|i| i.zoom_delta());
            if scroll.y != 0.0 {
                let scale = 1.0 + scroll.y * 1e-2;
                self.camera_zoom = (self.camera_zoom * scale).max(min_zoom);
                ui.ctx().request_repaint();
            }
            if zoom != 1.0 {
                self.camera_zoom = (self.camera_zoom * zoom).max(min_zoom);
                ui.ctx().request_repaint();
            }
        }
        if response.dragged() {
            let delta = response.drag_delta();
            let delta = Vector2 {
                x: delta.x / height,
                y: -delta.y / height,
            };
            let scale = 2.0 / self.camera_zoom.max(min_zoom);
            self.camera_offset += scale * delta;
            ui.ctx().request_repaint();
        }

        let clear_color32 = egui::Color32::from_rgba_unmultiplied(
            (self.clear_colour.r * 255.0).clamp(0.0, 255.0) as u8,
            (self.clear_colour.g * 255.0).clamp(0.0, 255.0) as u8,
            (self.clear_colour.b * 255.0).clamp(0.0, 255.0) as u8,
            255,
        );
        ui.painter().rect_filled(rect, 0.0, clear_color32);

        if let Some(components) = &self.components {
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                rect,
                GridSlicePaintCallback {
                    viewer_id: self.viewer_id,
                    quantity: self.quantity,
                    axis_mode: self.axis_mode,
                    z_slice: self.z_slice,
                    scale: 10.0_f32.powf(self.scale_db / 20.0),
                    clear_colour: self.clear_colour,
                    mask_colour: self.mask_colour,
                    camera_zoom: self.camera_zoom,
                    camera_offset: [self.camera_offset.x, self.camera_offset.y],
                    camera_aspect_ratio: self.camera_aspect_ratio,
                },
            ));
            if let Some(overlay) = &self.scene_overlay {
                let proj = SliceProjection2D {
                    rect,
                    zoom: self.camera_zoom,
                    offset: self.camera_offset,
                    aspect_ratio: self.camera_aspect_ratio,
                    z_slice: self.z_slice,
                    x_lines: &components.x_lines_cpu,
                    y_lines: &components.y_lines_cpu,
                };
                paint_2d_overlays(ui.painter(), &proj, overlay, self.overlay_visibility);
            }
        }

        ui.painter().rect_stroke(
            rect,
            0.0,
            egui::Stroke::new(1.0, egui::Color32::from_gray(80)),
            egui::StrokeKind::Inside,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantity_maps_to_shader_topology() {
        let topology = |quantity: Quantity, axis: Axis3D| quantity.topology(axis);

        assert_eq!(topology(Quantity::Voltage, Axis3D::X), Topology3D::EdgeX);
        assert_eq!(topology(Quantity::Voltage, Axis3D::Y), Topology3D::EdgeY);
        assert_eq!(topology(Quantity::Voltage, Axis3D::Z), Topology3D::EdgeZ);
        assert_eq!(topology(Quantity::FaceCurrent, Axis3D::X), Topology3D::FaceX);
        assert_eq!(topology(Quantity::FaceCurrent, Axis3D::Y), Topology3D::FaceY);
        assert_eq!(topology(Quantity::FaceCurrent, Axis3D::Z), Topology3D::FaceZ);
        assert_eq!(topology(Quantity::EdgeCurrent, Axis3D::X), Topology3D::EdgeX);
        assert_eq!(topology(Quantity::EdgeCurrent, Axis3D::Y), Topology3D::EdgeY);
        assert_eq!(topology(Quantity::EdgeCurrent, Axis3D::Z), Topology3D::EdgeZ);
        assert_eq!(topology(Quantity::EpsilonR, Axis3D::Z), Topology3D::Cell);
        assert_eq!(topology(Quantity::SigmaK, Axis3D::X), Topology3D::Cell);
        assert_eq!(topology(Quantity::MuR, Axis3D::Y), Topology3D::Cell);

        assert!(Quantity::Voltage.uses_axis());
        assert!(!Quantity::MuR.uses_axis());
        assert!(!Quantity::EdgeCurrent.is_direct());
        assert!(Quantity::EpsilonR.is_direct());
    }
}
