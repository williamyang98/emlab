use cgmath::{InnerSpace, Vector2, Vector3};
use ec_fdtd_3d::grid::Grid;
use gpu_common::{
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref},
    primitives::{Axis3D, RGBA},
};

use crate::ec_fdtd_3d_viewer::{GridComponents, Quantity};
use ec_fdtd_3d::shaders::{
    compute_copy_to_texture_3d_edge::{ComputeCopyToTexture3DEdge, Params as ComputeEdgeParams},
    compute_copy_to_texture_3d_volume::{
        ComputeCopyToTexture3DVolume, Params as ComputeVolumeParams,
    },
    shader_volume_render::{Params as RenderParams, RenderSettings, ShaderVolumeRender},
};

struct OrbitCamera {
    target: Vector3<f32>,
    yaw: f32,
    pitch: f32,
    distance: f32,
    field_of_view: f32,
    aspect_ratio: f32,
}

impl OrbitCamera {
    fn fit_to_extent(&mut self, extent: Vector3<f32>) {
        self.target = extent * 0.5;
        self.distance = (extent.magnitude() * 1.4).max(1.0);
    }

    /// Returns `(position, forward, right, up)` in grid/world space.
    fn basis(&self) -> (Vector3<f32>, Vector3<f32>, Vector3<f32>, Vector3<f32>) {
        let horizontal = self.pitch.cos();
        let offset = Vector3::new(
            self.distance * horizontal * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * horizontal * self.yaw.cos(),
        );
        let position = self.target + offset;
        let forward = (self.target - position).normalize();
        let world_up = Vector3::unit_y();
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        (position, forward, right, up)
    }
}

/// Egui widget for rendering the whole 3D FDTD volume with an orbit camera.
pub struct VolumeViewer {
    label: String,
    device: wgpu::Device,
    queue: wgpu::Queue,

    _render_texture: wgpu::Texture,
    render_texture_view: wgpu::TextureView,
    render_texture_size: Vector2<u32>,
    render_texture_egui_id: Option<egui::TextureId>,

    volume_texture: Option<wgpu::Texture>,
    volume_texture_view: Option<wgpu::TextureView>,
    volume_shape: Vector3<usize>,

    compute_volume_params: GpuBufferBinding<ComputeVolumeParams>,
    compute_edge_params: GpuBufferBinding<ComputeEdgeParams>,
    render_params: GpuBufferBinding<RenderParams>,

    shader_copy_volume: ComputeCopyToTexture3DVolume,
    shader_copy_edge: ComputeCopyToTexture3DEdge,
    shader_render_volume: ShaderVolumeRender,

    camera: OrbitCamera,
    quantity: Quantity,
    axis_mode: Axis3D,
    scale_db: f32,
    density: f32,
    max_steps: usize,
    clip_min: Vector3<f32>,
    clip_max: Vector3<f32>,
    show_bounds: bool,
    background: RGBA<f32>,

    components: Option<GridComponents>,
}

impl VolumeViewer {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, size: Vector2<u32>) -> Self {
        let label = "volume_viewer".to_owned();
        let render_format = wgpu::TextureFormat::Rgba8Unorm;
        let render_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{label}:texture")),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: render_format,
            usage: wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let render_texture_view = render_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let compute_volume_params = GpuBufferBinding::new(
            device.clone(),
            Some(&format!("{label}:compute_volume_params")),
            Some(uniform_usage),
            None,
        );
        let compute_edge_params = GpuBufferBinding::new(
            device.clone(),
            Some(&format!("{label}:compute_edge_params")),
            Some(uniform_usage),
            None,
        );
        let render_params = GpuBufferBinding::new(
            device.clone(),
            Some(&format!("{label}:render_params")),
            Some(uniform_usage),
            None,
        );

        let shader_copy_volume = ComputeCopyToTexture3DVolume::new(device.clone());
        let shader_copy_edge = ComputeCopyToTexture3DEdge::new(device.clone());
        let shader_render_volume = ShaderVolumeRender::new(device.clone(), render_format);

        Self {
            label,
            device,
            queue,
            _render_texture: render_texture,
            render_texture_view,
            render_texture_size: size,
            render_texture_egui_id: None,
            volume_texture: None,
            volume_texture_view: None,
            volume_shape: Vector3::new(0, 0, 0),
            compute_volume_params,
            compute_edge_params,
            render_params,
            shader_copy_volume,
            shader_copy_edge,
            shader_render_volume,
            camera: OrbitCamera {
                target: Vector3::new(0.0, 0.0, 0.0),
                yaw: 0.7,
                pitch: 0.45,
                distance: 10.0,
                field_of_view: 50_f32.to_radians(),
                aspect_ratio: size.x as f32 / size.y as f32,
            },
            quantity: Quantity::Voltage,
            axis_mode: Axis3D::Z,
            scale_db: 0.0,
            density: 0.1,
            max_steps: 1024,
            clip_min: Vector3::new(0.0, 0.0, 0.0),
            clip_max: Vector3::new(1.0, 1.0, 1.0),
            show_bounds: true,
            background: RGBA {
                r: 0.02,
                g: 0.03,
                b: 0.06,
                a: 1.0,
            },
            components: None,
        }
    }

    pub fn set_view_to_grid(&mut self, grid: &Grid) {
        self.components = Some(grid.into());
        let extent = Vector3::new(
            grid.size.x as f32,
            grid.size.y as f32,
            grid.size.z as f32,
        );
        self.camera.fit_to_extent(extent);
        self.clip_min = Vector3::new(0.0, 0.0, 0.0);
        self.clip_max = Vector3::new(1.0, 1.0, 1.0);
        // A DDA ray crosses at most nx + ny + nz cells; add margin for
        // corner ties and clipped entry faces.
        self.max_steps = (grid.size.x + grid.size.y + grid.size.z + 8).clamp(64, 4096);

        let shape = Vector3::new(grid.size.x, grid.size.y, grid.size.z);
        if shape != self.volume_shape || self.volume_texture.is_none() {
            self.create_volume_texture(shape);
        }
    }

    pub fn set_quantity(&mut self, quantity: Quantity) {
        self.quantity = quantity;
    }

    pub fn set_axis_mode(&mut self, axis_mode: Axis3D) {
        self.axis_mode = axis_mode;
    }

    pub fn background(&self) -> RGBA<f32> {
        self.background
    }

    pub fn render_texture(&self) -> &wgpu::Texture {
        &self._render_texture
    }

    fn create_volume_texture(&mut self, shape: Vector3<usize>) {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{}:volume_texture", self.label)),
            size: wgpu::Extent3d {
                width: shape.x as u32,
                height: shape.y as u32,
                depth_or_array_layers: shape.z as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(&format!("{}:volume_texture_view", self.label)),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        self.volume_texture = Some(texture);
        self.volume_texture_view = Some(view);
        self.volume_shape = shape;
    }

    pub fn on_egui_init(&mut self, renderer: &mut egui_wgpu::Renderer) {
        let texture_id = renderer.register_native_texture(
            &self.device,
            &self.render_texture_view,
            wgpu::FilterMode::Linear,
        );
        self.render_texture_egui_id = Some(texture_id);
    }

    pub fn render(&mut self, ui: &mut egui::Ui) {
        egui_extras::StripBuilder::new(ui)
            .size(egui_extras::Size::exact(180.0))
            .size(egui_extras::Size::remainder())
            .horizontal(|mut strip| {
                strip.cell(|ui| self.render_controls(ui));
                strip.cell(|ui| self.render_viewer(ui));
            });
    }

    fn render_controls(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new(format!("{}:controls", self.label))
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Quantity");
                egui::ComboBox::from_id_salt(format!("{}:quantity", self.label))
                    .selected_text(format!("{:?}", self.quantity))
                    .show_ui(ui, |ui| {
                        for quantity in Quantity::ALL {
                            ui.selectable_value(&mut self.quantity, quantity, format!("{:?}", quantity));
                        }
                    });
                ui.end_row();

                ui.label("Axis");
                ui.add_enabled_ui(self.quantity.uses_axis(), |ui| {
                    egui::ComboBox::from_id_salt(format!("{}:axis", self.label))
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

                ui.label("Density");
                ui.add(egui::Slider::new(&mut self.density, 0.001..=1.0).logarithmic(true));
                ui.end_row();

                ui.label("Max cell steps");
                ui.add(egui::Slider::new(&mut self.max_steps, 64..=4096).logarithmic(true));
                ui.end_row();

                ui.label("FOV (deg)");
                let mut fov_degrees = self.camera.field_of_view.to_degrees();
                if ui.add(egui::Slider::new(&mut fov_degrees, 20.0..=100.0)).changed() {
                    self.camera.field_of_view = fov_degrees.to_radians();
                }
                ui.end_row();

                ui.label("Clip x min");
                ui.add(egui::Slider::new(&mut self.clip_min.x, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip x max");
                ui.add(egui::Slider::new(&mut self.clip_max.x, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip y min");
                ui.add(egui::Slider::new(&mut self.clip_min.y, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip y max");
                ui.add(egui::Slider::new(&mut self.clip_max.y, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip z min");
                ui.add(egui::Slider::new(&mut self.clip_min.z, 0.0..=1.0));
                ui.end_row();
                ui.label("Clip z max");
                ui.add(egui::Slider::new(&mut self.clip_max.z, 0.0..=1.0));
                ui.end_row();

                ui.label("Show bounds");
                ui.checkbox(&mut self.show_bounds, "");
                ui.end_row();
            });

        ui.separator();
        ui.label("Drag: orbit  ·  Scroll: zoom");
        ui.label(format!(
            "Yaw {:.0}°  Pitch {:.0}°  Distance {:.1}",
            self.camera.yaw.to_degrees(),
            self.camera.pitch.to_degrees(),
            self.camera.distance,
        ));
        if ui.button("Reset view").clicked() {
            let extent = Vector3::new(
                self.volume_shape.x as f32,
                self.volume_shape.y as f32,
                self.volume_shape.z as f32,
            );
            self.camera.yaw = 0.7;
            self.camera.pitch = 0.45;
            self.camera.fit_to_extent(extent);
        }
    }

    fn render_viewer(&mut self, ui: &mut egui::Ui) {
        egui::Frame::new()
            .fill(egui::Color32::from_rgb(
                (self.background.r * 255.0) as u8,
                (self.background.g * 255.0) as u8,
                (self.background.b * 255.0) as u8,
            ))
            .stroke(egui::Stroke::new(1.0, egui::Color32::from_gray(80)))
            .show(ui, |ui| {
                let ratio = self.render_texture_size.x as f32 / self.render_texture_size.y as f32;
                let mut width = ui.available_width();
                let mut height = width / ratio;
                if height > ui.available_height() {
                    height = ui.available_height();
                    width = height * ratio;
                }
                let inner_response = ui.allocate_ui(egui::Vec2::new(width, height), |ui| {
                    ui.image(egui::ImageSource::Texture(egui::load::SizedTexture {
                        id: self
                            .render_texture_egui_id
                            .expect("egui texture should have been assigned on init"),
                        size: egui::Vec2 { x: width, y: height },
                    }))
                });
                let response = inner_response.inner.interact(egui::Sense::click_and_drag());

                self.camera.aspect_ratio = ratio;
                if response.hovered() {
                    let scroll = ui.input(|input| input.smooth_scroll_delta.y);
                    let zoom = ui.input(|input| input.zoom_delta());
                    if scroll != 0.0 || zoom != 1.0 {
                        let factor = if scroll != 0.0 { 1.0 + scroll * 1e-2 } else { zoom };
                        self.camera.distance = (self.camera.distance / factor).clamp(0.1, 1e5);
                        ui.ctx().request_repaint();
                    }
                }
                if response.dragged() {
                    let delta = response.drag_delta();
                    self.camera.yaw -= delta.x * 0.005;
                    self.camera.pitch = (self.camera.pitch + delta.y * 0.005)
                        .clamp(-1.55, 1.55);
                    ui.ctx().request_repaint();
                }
            });
    }

    pub fn on_command_encoder(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        let components = match self.components.as_ref() {
            Some(components) => components,
            None => return,
        };
        let volume_view = match self.volume_texture_view.as_ref() {
            Some(volume_view) => volume_view,
            None => return,
        };

        let grid_size = [
            components.grid_size.x,
            components.grid_size.y,
            components.grid_size.z,
        ];
        let scale = 10.0_f32.powf(self.scale_db / 20.0);
        let quantity = self.quantity;
        let axis = self.axis_mode;
        let topology = quantity.topology(axis);

        // Step 1: project the selected field into the 3D texture.
        if quantity.is_direct() {
            let data = quantity
                .direct_data(components, axis)
                .expect("quantity should use the direct component shader");
            self.shader_copy_volume.create_pass(
                command_encoder,
                &self.queue,
                volume_view,
                topology,
                &mut self.compute_volume_params,
                grid_size,
                data,
                scale,
            );
        } else {
            self.shader_copy_edge.create_pass(
                command_encoder,
                &self.queue,
                volume_view,
                topology,
                &mut self.compute_edge_params,
                grid_size,
                &components.current.as_vec_ref(),
                scale,
            );
        }

        // Step 2: ray march the texture into the image shown by egui.
        let (position, forward, right, up) = self.camera.basis();
        let settings = RenderSettings {
            camera_position: position,
            camera_forward: forward,
            camera_right: right,
            camera_up: up,
            field_of_view: self.camera.field_of_view,
            aspect_ratio: self.camera.aspect_ratio,
            render_size: self.render_texture_size,
            grid_size: Vector3::new(grid_size[0], grid_size[1], grid_size[2]),
            max_steps: self.max_steps,
            density: self.density,
            clip_min: self.clip_min,
            clip_max: self.clip_max,
            show_bounds: self.show_bounds,
            background: self.background,
        };
        self.shader_render_volume.create_pass(
            command_encoder,
            &self.queue,
            &self.render_texture_view,
            volume_view,
            &mut self.render_params,
            settings,
        );

        renderer.update_egui_texture_from_wgpu_texture(
            &self.device,
            &self.render_texture_view,
            wgpu::FilterMode::Linear,
            self.render_texture_egui_id
                .expect("egui texture should have been assigned on init"),
        );
    }
}

