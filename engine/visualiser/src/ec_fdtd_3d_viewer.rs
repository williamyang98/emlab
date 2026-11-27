use cgmath::{Vector2, Vector3};
use ec_fdtd_3d::{grid::Grid, shaders::{
    shader_render_component::{ColourMode, ComponentMode, Params as ParamsComponents, ShaderRenderComponent},
    shader_render_edge_current::{Params as ParamsEdgeCurrent, ShaderRenderEdgeCurrent},
}};
use egui::Vec2;
use egui_extras::Size;
use gpu_common::{
    camera_2d::Camera2D,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref, NdGpuArray},
    primitives::{Axis3D, HasAxis3D},
};

#[derive(Clone)]
pub struct GridComponents {
    pub grid_size: Vector3<usize>,
    pub grid_lines: Vector3<NdGpuArray<f32, 1>>,
    pub voltage: Vector3<NdGpuArray<f32, 3>>,
    pub current: Vector3<NdGpuArray<f32, 3>>,
}

impl<'a> From<&'a Grid> for GridComponents {
    fn from(grid: &'a Grid) -> Self {
        Self {
            grid_size: grid.size.clone(),
            grid_lines: grid.grid_lines.as_vec_ref().map(|x| x.clone()),
            voltage: grid.voltage.as_vec_ref().map(|x| x.clone()),
            current: grid.current.as_vec_ref().map(|x| x.clone()),
        } 
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewMode {
    Voltage, 
    FaceCurrent,
    EdgeCurrent,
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
    view_mode: ViewMode,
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
            view_mode: ViewMode::Voltage,
            axis_mode: Axis3D::X,
            components: None,
        }
    }

    pub fn set_view_to_grid(&mut self, grid: &Grid) {
        self.components = Some(grid.into());
        let max_size = [grid.size.x, grid.size.y].iter().copied().max().unwrap() as f32;
        self.camera_2d.zoom = 2.0/max_size;
        self.camera_2d.offset.x = (grid.size.x as f32) * -0.5;
        self.camera_2d.offset.y = (grid.size.y as f32) * -0.5;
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
                ui.label("Component mode");
                egui::ComboBox::from_id_salt(format!("{}:component_mode:combo_box", self.label))
                    .selected_text(format!("{:?}", self.view_mode))
                    .show_ui(ui, |ui| {
                        for mode in [
                            ViewMode::Voltage,
                            ViewMode::EdgeCurrent,
                            ViewMode::FaceCurrent,
                        ] {
                            ui.selectable_value(&mut self.view_mode, mode,  format!("{:?}", mode));
                        }
                    });
                ui.end_row();

                ui.label("Axis");
                egui::ComboBox::from_id_salt(format!("{}:axis:combo_box", self.label))
                    .selected_text(format!("{:?}", self.axis_mode))
                    .show_ui(ui, |ui| {
                        for mode in [
                            Axis3D::X,
                            Axis3D::Y,
                            Axis3D::Z,
                        ] {
                            ui.selectable_value(&mut self.axis_mode, mode,  format!("{:?}", mode));
                        }
                    });
                ui.end_row();

                const MAX_SCALE_DB: f32 = 100.0;
                ui.label("Scale (dB)");
                ui.add(egui::Slider::new(&mut self.scale_db, -MAX_SCALE_DB..=MAX_SCALE_DB));
                ui.end_row();
 
                ui.label("Z slice");
                ui.add(egui::Slider::new(&mut self.z_slice, 0..=max_z_slice));
                ui.end_row();

                ui.label("Camera zoom");
                ui.add(egui::Slider::new(&mut self.camera_2d.zoom, 0.0..=100.0));
                ui.end_row();

                let max_offset = self.components
                    .as_ref()
                    .map(|c| c.grid_size)
                    .unwrap_or(Vector3::new(0, 0, 0))
                    .map(|c| c as f32);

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
        match self.view_mode {
            ViewMode::Voltage => {
                let data = components.voltage.get_axis(self.axis_mode);
                let component_mode = match self.axis_mode {
                    Axis3D::X => ComponentMode::EdgeX,
                    Axis3D::Y => ComponentMode::EdgeY,
                    Axis3D::Z => ComponentMode::EdgeZ,
                };
                self.shader_render_component.create_pass(
                    command_encoder,
                    &self.queue,
                    &self.render_texture_view,
                    self.clear_colour,
                    self.mask_colour,
                    component_mode,
                    ColourMode::PositiveNegative,
                    &mut self.params_components,
                    &mut self.camera_2d,
                    &components.grid_lines.as_vec_ref(),
                    data,
                    self.z_slice,
                    scale,
                );
            },
            ViewMode::FaceCurrent => {
                let data = components.current.get_axis(self.axis_mode);
                let component_mode = match self.axis_mode {
                    Axis3D::X => ComponentMode::FaceX,
                    Axis3D::Y => ComponentMode::FaceY,
                    Axis3D::Z => ComponentMode::FaceZ,
                };
                self.shader_render_component.create_pass(
                    command_encoder,
                    &self.queue,
                    &self.render_texture_view,
                    self.clear_colour,
                    self.mask_colour,
                    component_mode,
                    ColourMode::PositiveNegative,
                    &mut self.params_components,
                    &mut self.camera_2d,
                    &components.grid_lines.as_vec_ref(),
                    data,
                    self.z_slice,
                    scale,
                );
            },
            ViewMode::EdgeCurrent => {
                self.shader_render_edge_current.create_pass(
                    command_encoder,
                    &self.queue,
                    &self.render_texture_view,
                    self.clear_colour,
                    self.mask_colour,
                    self.axis_mode,
                    &mut self.params_edge_current,
                    &mut self.camera_2d,
                    &components.grid_lines.as_vec_ref(),
                    &components.current.as_vec_ref(),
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
