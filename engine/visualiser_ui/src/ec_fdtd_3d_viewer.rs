use cgmath::{Vector2, Vector3};
use ec_fdtd_3d::{grid::Grid, shaders::{
    shader_render_component::{ColourMode, Params as ParamsComponents, ShaderRenderComponent},
    shader_render_edge_current::{Params as ParamsEdgeCurrent, ShaderRenderEdgeCurrent},
}};
use egui::Vec2;
use egui_extras::Size;
use gpu_common::{
    camera_2d::Camera2D,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref, NdGpuArray},
    primitives::{Axis3D, HasAxis3D, Topology3D},
};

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
    pub grid_lines: Vector3<NdGpuArray<f32, 1>>,
    pub voltage: Vector3<NdGpuArray<f32, 3>>,
    pub current: Vector3<NdGpuArray<f32, 3>>,
    pub cell: CellComponents,
}

impl<'a> From<&'a Grid> for GridComponents {
    fn from(grid: &'a Grid) -> Self {
        let x_min = grid.grid_lines.x.cpu[0];
        let x_max = grid.grid_lines.x.cpu[grid.size.x];
        let y_min = grid.grid_lines.y.cpu[0];
        let y_max = grid.grid_lines.y.cpu[grid.size.y];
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
            grid_size: grid.size.clone(),
            physical_min,
            physical_extent,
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

pub struct GridViewer {
    label: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    _render_texture: wgpu::Texture,
    render_texture_view: wgpu::TextureView,
    render_texture_size: Vector2<u32>,
    _render_texture_format: wgpu::TextureFormat,
    render_texture_egui_id: Option<egui::TextureId>,
    shader_render_component: ShaderRenderComponent,
    shader_render_edge_current: ShaderRenderEdgeCurrent,
    params_components: GpuBufferBinding<ParamsComponents>,
    params_edge_current: GpuBufferBinding<ParamsEdgeCurrent>,
    camera_2d: Camera2D,
    z_slice: usize,
    scale_db: f32,
    clear_colour: wgpu::Color,
    mask_colour: wgpu::Color,
    quantity: Quantity,
    axis_mode: Axis3D,
    components: Option<GridComponents>,
}

impl GridViewer {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, size: Vector2<u32>) -> Self {
        let label = "grid_viewer".to_owned();
        let render_texture_format = wgpu::TextureFormat::Rgba8Unorm;
        let render_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{}:texture", label)),
            size: wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: render_texture_format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let render_texture_view = render_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(&format!("{}:texture_view", label)),
            ..Default::default()
        });

        let shader_render_component = ShaderRenderComponent::new(device.clone(), render_texture_format);
        let shader_render_edge_current = ShaderRenderEdgeCurrent::new(device.clone(), render_texture_format);
        let uniform_usage_flags = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM;
        let params_components = GpuBufferBinding::new(device.clone(), Some("params_components:uniform"), Some(uniform_usage_flags), None);
        let params_edge_current = GpuBufferBinding::new(device.clone(), Some("params_edge_current:uniform"), Some(uniform_usage_flags), None);
        let camera_2d = Camera2D::new(device.clone());
        Self {
            label,
            device,
            queue,
            render_texture_size: size,
            _render_texture_format: render_texture_format,
            _render_texture: render_texture,
            render_texture_view,
            render_texture_egui_id: None,
            shader_render_component,
            shader_render_edge_current,
            params_components,
            params_edge_current,
            camera_2d,
            z_slice: 0,
            scale_db: 0.0,
            clear_colour: wgpu::Color::BLACK,
            mask_colour: wgpu::Color::WHITE,
            quantity: Quantity::Voltage,
            axis_mode: Axis3D::X,
            components: None,
        }
    }

    pub fn set_view_to_grid(&mut self, grid: &Grid) {
        let components: GridComponents = grid.into();
        let max_extent = components.physical_extent.x.max(components.physical_extent.y).max(1e-9);
        self.camera_2d.zoom = 2.0 / max_extent;
        self.camera_2d.offset.x = -(components.physical_min.x + 0.5 * components.physical_extent.x);
        self.camera_2d.offset.y = -(components.physical_min.y + 0.5 * components.physical_extent.y);
        self.z_slice = self.z_slice.min(grid.size.z.saturating_sub(1));
        self.components = Some(components);
    }

    pub fn set_z_slice(&mut self, z_slice: usize) {
        let max_z = self.components.as_ref().map(|c| c.grid_size.z.saturating_sub(1)).unwrap_or(0);
        self.z_slice = z_slice.min(max_z);
    }

    pub fn z_slice(&self) -> usize {
        self.z_slice
    }

    pub fn camera_zoom(&self) -> f32 {
        self.camera_2d.zoom
    }

    pub fn on_egui_init(&mut self, renderer: &mut egui_wgpu::Renderer) {
        let render_texture_egui_id = renderer.register_native_texture(&self.device, &self.render_texture_view, wgpu::FilterMode::Nearest);
        self.render_texture_egui_id = Some(render_texture_egui_id);
    }

    pub fn render(&mut self, ui: &mut egui::Ui) {
        let left_width: f32 = 150.0;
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
        let max_z_slice = match self.components.as_ref() {
            Some(components) => components.grid_size.z-1,
            None => 0,
        };

        egui::Grid::new(format!("{}:dropdowns", self.label))
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Quantity");
                egui::ComboBox::from_id_salt(format!("{}:quantity:combo_box", self.label))
                    .selected_text(format!("{:?}", self.quantity))
                    .show_ui(ui, |ui| {
                        for quantity in Quantity::ALL {
                            ui.selectable_value(&mut self.quantity, quantity, format!("{:?}", quantity));
                        }
                    });
                ui.end_row();

                ui.label("Axis");
                ui.add_enabled_ui(self.quantity.uses_axis(), |ui| {
                    egui::ComboBox::from_id_salt(format!("{}:axis:combo_box", self.label))
                        .selected_text(format!("{:?}", self.axis_mode))
                        .show_ui(ui, |ui| {
                            for axis in [Axis3D::X, Axis3D::Y, Axis3D::Z] {
                                ui.selectable_value(&mut self.axis_mode, axis, format!("{:?}", axis));
                            }
                        });
                });
                ui.end_row();

                const MAX_SCALE_DB: f32 = 100.0;
                ui.label("Scale (dB)");
                ui.add(egui::Slider::new(&mut self.scale_db, -MAX_SCALE_DB..=MAX_SCALE_DB));
                ui.end_row();
 
                ui.label("Z slice");
                ui.add(egui::Slider::new(&mut self.z_slice, 0..=max_z_slice));
                ui.end_row();

                let (max_extent, max_offset) = self.components
                    .as_ref()
                    .map(|c| {
                        let extent = c.physical_extent;
                        (extent.x.max(extent.y).max(1e-9), extent)
                    })
                    .unwrap_or((1.0, Vector2::new(1.0, 1.0)));

                let min_zoom = 0.2 / max_extent;
                let max_zoom = 40.0 / max_extent;
                ui.label("Camera zoom");
                ui.add(egui::Slider::new(&mut self.camera_2d.zoom, min_zoom..=max_zoom).logarithmic(true));
                ui.end_row();

                ui.label("Camera offset x");
                ui.add(egui::Slider::new(&mut self.camera_2d.offset.x, -max_offset.x..=max_offset.x));
                ui.end_row();

                ui.label("Camera offset y");
                ui.add(egui::Slider::new(&mut self.camera_2d.offset.y, -max_offset.y..=max_offset.y));
                ui.end_row();
            });
    }

    fn render_viewer(&mut self, ui: &mut egui::Ui) {
        egui::Frame::new()
            .fill(egui::Color32::WHITE)
            .stroke(egui::Stroke::new(1.0, egui::Color32::BLACK))
            .show(ui, |ui| {
                let ratio = self.render_texture_size.x as f32 / self.render_texture_size.y as f32;
                let mut width = ui.available_width();
                let mut height = width / ratio;
                if height > ui.available_height() {
                    height = ui.available_height();
                    width = height * ratio;
                }
                let inner_response = ui.allocate_ui(Vec2::new(width, height), |ui| {
                    ui.image(egui::ImageSource::Texture(egui::load::SizedTexture {
                        id: self.render_texture_egui_id.expect("egui texture should have been assigned on init"),
                        size: egui::Vec2 { x: width, y: height },
                    }))
                });
                let response = inner_response.inner;
                let response = response.interact(egui::Sense::click_and_drag());

                self.camera_2d.aspect_ratio = ratio;
                const MIN_ZOOM: f32 = 1e-3;
                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta);
                    let zoom = ui.input(|i| i.zoom_delta());
                    if scroll.y != 0.0 { // wheel/trackpad scroll
                        let scale = 1.0 + scroll.y as f32 * 1e-2;
                        self.camera_2d.zoom = (self.camera_2d.zoom*scale).max(MIN_ZOOM);
                    }
                    if zoom != 1.0 { // pinch-zoom or ctrl+scroll
                        let scale = zoom;
                        self.camera_2d.zoom = (self.camera_2d.zoom*scale).max(MIN_ZOOM);
                    }
                }
                if response.dragged() {
                    let delta = response.drag_delta();
                    let delta = Vector2 {
                        x: delta.x as f32 / height as f32,
                        y: -delta.y as f32 / height as f32,
                    };
                    let scale = 2.0/self.camera_2d.zoom.max(MIN_ZOOM);
                    self.camera_2d.offset += scale*delta;
                }
            });
    }

    pub fn on_command_encoder(&mut self, command_encoder: &mut wgpu::CommandEncoder, renderer: &mut egui_wgpu::Renderer) {
        let components = match self.components.as_ref() {
            Some(components) => components,
            None => return,
        };
        let scale = (10.0 as f32).powf(self.scale_db/20.0);
        let topology = self.quantity.topology(self.axis_mode);
        match self.quantity {
            Quantity::Voltage | Quantity::FaceCurrent => {
                let data = self
                    .quantity
                    .direct_data(components, self.axis_mode)
                    .expect("voltage and face current have direct data");
                self.shader_render_component.create_pass(
                    command_encoder,
                    &self.queue,
                    &self.render_texture_view,
                    self.clear_colour,
                    self.mask_colour,
                    topology,
                    ColourMode::PositiveNegative,
                    &mut self.params_components,
                    &mut self.camera_2d,
                    &components.grid_lines.as_vec_ref(),
                    data,
                    self.z_slice,
                    scale,
                );
            },
            Quantity::EdgeCurrent => {
                self.shader_render_edge_current.create_pass(
                    command_encoder,
                    &self.queue,
                    &self.render_texture_view,
                    self.clear_colour,
                    self.mask_colour,
                    topology,
                    &mut self.params_edge_current,
                    &mut self.camera_2d,
                    &components.grid_lines.as_vec_ref(),
                    &components.current.as_vec_ref(),
                    self.z_slice,
                    scale,
                );
            },
            Quantity::EpsilonR | Quantity::SigmaK | Quantity::MuR => {
                let data = self
                    .quantity
                    .cell_array(components)
                    .expect("cell quantities have a cell-centred buffer");
                self.shader_render_component.create_pass(
                    command_encoder,
                    &self.queue,
                    &self.render_texture_view,
                    self.clear_colour,
                    self.mask_colour,
                    topology,
                    ColourMode::PositiveNegative,
                    &mut self.params_components,
                    &mut self.camera_2d,
                    &components.grid_lines.as_vec_ref(),
                    data,
                    self.z_slice,
                    scale,
                );
            },
        }

        renderer.update_egui_texture_from_wgpu_texture(
            &self.device,
            &self.render_texture_view,
            wgpu::FilterMode::Linear,
            self.render_texture_egui_id.expect("egui texture should have been assigned on init"),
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
        assert!(Quantity::EdgeCurrent.is_direct() == false);
        assert!(Quantity::EpsilonR.is_direct());
    }
}
