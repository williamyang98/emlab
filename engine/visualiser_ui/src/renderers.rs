//! Stream-ordered GPU field renderers ([`VolumeRenderer`] and [`SliceRenderer`]) implementing
//! [`ec_fdtd_3d::FieldRenderShader`].
//!
//! Both renderers lazily allocate and cache their own GPU pipelines, uniform buffers, and
//! intermediate 3D textures on first use, and compose directly with
//! [`ec_fdtd_3d::simulation::Simulation::render`] and [`ec_fdtd_3d::grid::FieldData::render`]:
//!
//! ```ignore
//! let target = RenderTarget::rgba8(&ctx, 640, 480)?;
//! let mut volume = VolumeRenderer::new(VolumeCameraConfig::default());
//! sim.step();
//! sim.render(&mut volume, &target)?;
//! let img = target.read_to_cpu(&sim.stream())?.await?;
//! ```

use cgmath::{InnerSpace, Vector2, Vector3};
use ec_fdtd_3d::{FdtdResult, FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::{
    GpuStream,
    camera_2d::Camera2D,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref},
    primitives::{Axis3D, RGBA},
};

use crate::{
    ec_fdtd_3d_viewer::Quantity,
    shaders::{
        compute_copy_to_texture_3d_edge::{
            ComputeCopyToTexture3DEdge, Params as ComputeEdgeParams,
        },
        compute_copy_to_texture_3d_volume::{
            ComputeCopyToTexture3DVolume, Params as ComputeVolumeParams,
        },
        shader_render_component::{
            ColourMode, Params as ParamsComponents, ShaderRenderComponent,
        },
        shader_render_edge_current::{Params as ParamsEdgeCurrent, ShaderRenderEdgeCurrent},
        shader_volume_render::{Params as VolumeRenderParams, RenderSettings, ShaderVolumeRender},
    },
};

/// Full programmable configuration for 3D ray-marched volume rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeCameraConfig {
    pub quantity: Quantity,
    pub axis: Axis3D,
    pub scale_db: f32,
    pub density: f32,
    pub max_steps: Option<usize>,
    /// Azimuth orbit angle in radians around the Y axis.
    pub yaw: f32,
    /// Elevation orbit angle in radians (clamped internally to `[-1.55, 1.55]`).
    pub pitch: f32,
    /// Orbit distance in grid-cell units (`None` auto-fits `1.4 * |grid_size|`).
    pub distance: Option<f32>,
    /// Look-at target in grid-cell coordinates (`None` centers at `0.5 * grid_size`).
    pub target: Option<[f32; 3]>,
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
    /// Normalized `[0..1]` lower clip bounds along `(x, y, z)`.
    pub clip_min: [f32; 3],
    /// Normalized `[0..1]` upper clip bounds along `(x, y, z)`.
    pub clip_max: [f32; 3],
    pub show_bounds: bool,
    pub background: [f32; 4],
}

impl Default for VolumeCameraConfig {
    fn default() -> Self {
        Self {
            quantity: Quantity::Voltage,
            axis: Axis3D::Z,
            scale_db: 0.0,
            density: 0.08,
            max_steps: None,
            yaw: 0.7,
            pitch: 0.45,
            distance: None,
            target: None,
            fov_deg: 45.0,
            clip_min: [0.0, 0.0, 0.0],
            clip_max: [1.0, 1.0, 1.0],
            show_bounds: true,
            background: [0.02, 0.03, 0.06, 1.0],
        }
    }
}

impl VolumeCameraConfig {
    /// Returns the default auto-fitted `(target, distance)` in grid-cell units for `grid_size`.
    pub fn default_fit(grid_size: Vector3<usize>) -> ([f32; 3], f32) {
        let extent = Vector3::new(grid_size.x as f32, grid_size.y as f32, grid_size.z as f32);
        let t = extent * 0.5;
        let dist = (extent.magnitude() * 1.4).max(1.0);
        ([t.x, t.y, t.z], dist)
    }

    pub fn resolved_basis(
        &self,
        grid_size: Vector3<usize>,
    ) -> (Vector3<f32>, Vector3<f32>, Vector3<f32>, Vector3<f32>) {
        let (default_target, default_dist) = Self::default_fit(grid_size);
        let t = self.target.unwrap_or(default_target);
        let target = Vector3::new(t[0], t[1], t[2]);
        let distance = self.distance.unwrap_or(default_dist).clamp(0.1, 1e5);
        let pitch = self.pitch.clamp(-1.55, 1.55);
        let horizontal = pitch.cos();
        let offset = Vector3::new(
            distance * horizontal * self.yaw.sin(),
            distance * pitch.sin(),
            distance * horizontal * self.yaw.cos(),
        );
        let position = target + offset;
        let forward = (target - position).normalize();
        let world_up = Vector3::unit_y();
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        (position, forward, right, up)
    }
}

/// Full programmable configuration for 2D Z-slice rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct SliceCameraConfig {
    pub quantity: Quantity,
    pub axis: Axis3D,
    pub z_slice: usize,
    pub scale_db: f32,
    /// Camera zoom in `1 / physical_meters` (`None` auto-fits `2.0 / max(extent_x, extent_y)`).
    pub zoom: Option<f32>,
    /// Camera offset in physical meters (`None` centers on grid physical midpoint).
    pub offset: Option<[f32; 2]>,
    pub background: [f32; 4],
    pub mask_colour: [f32; 4],
}

impl Default for SliceCameraConfig {
    fn default() -> Self {
        Self {
            quantity: Quantity::Voltage,
            axis: Axis3D::Z,
            z_slice: 0,
            scale_db: 0.0,
            zoom: None,
            offset: None,
            background: [0.02, 0.03, 0.06, 1.0],
            mask_colour: [0.18, 0.2, 0.24, 1.0],
        }
    }
}

struct VolumeGpuCache {
    target_format: wgpu::TextureFormat,
    volume_texture: Option<wgpu::Texture>,
    volume_texture_view: Option<wgpu::TextureView>,
    volume_shape: Vector3<usize>,
    compute_volume_params: GpuBufferBinding<ComputeVolumeParams>,
    compute_edge_params: GpuBufferBinding<ComputeEdgeParams>,
    volume_render_params: GpuBufferBinding<VolumeRenderParams>,
    shader_copy_volume: ComputeCopyToTexture3DVolume,
    shader_copy_edge: ComputeCopyToTexture3DEdge,
    shader_render_volume: ShaderVolumeRender,
}

impl VolumeGpuCache {
    fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            target_format,
            volume_texture: None,
            volume_texture_view: None,
            volume_shape: Vector3::new(0, 0, 0),
            compute_volume_params: GpuBufferBinding::new(
                device.clone(),
                Some("volume_renderer:compute_volume_params"),
                Some(uniform_usage),
                None,
            ),
            compute_edge_params: GpuBufferBinding::new(
                device.clone(),
                Some("volume_renderer:compute_edge_params"),
                Some(uniform_usage),
                None,
            ),
            volume_render_params: GpuBufferBinding::new(
                device.clone(),
                Some("volume_renderer:volume_render_params"),
                Some(uniform_usage),
                None,
            ),
            shader_copy_volume: ComputeCopyToTexture3DVolume::new(device.clone()),
            shader_copy_edge: ComputeCopyToTexture3DEdge::new(device.clone()),
            shader_render_volume: ShaderVolumeRender::new(device, target_format),
        }
    }

    fn ensure_target_format(&mut self, format: wgpu::TextureFormat) {
        if self.target_format != format {
            self.shader_render_volume.set_target_format(format);
            self.target_format = format;
        }
    }

    fn ensure_volume_texture(&mut self, device: &wgpu::Device, shape: Vector3<usize>) {
        if shape == self.volume_shape && self.volume_texture.is_some() {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("volume_renderer:volume_texture"),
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
            label: Some("volume_renderer:volume_texture_view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        self.volume_texture = Some(texture);
        self.volume_texture_view = Some(view);
        self.volume_shape = shape;
    }
}

/// 3D ray-marched volume renderer implementing [`FieldRenderShader`].
///
/// Owns its [`VolumeCameraConfig`] and lazily caches its GPU compute/render pipelines, uniform
/// buffers, and intermediate 3D `Rgba16Float` volume texture across frames.
#[derive(Default)]
pub struct VolumeRenderer {
    pub config: VolumeCameraConfig,
    gpu: Option<VolumeGpuCache>,
}

impl VolumeRenderer {
    pub fn new(config: VolumeCameraConfig) -> Self {
        Self { config, gpu: None }
    }

    pub fn with_config(&mut self, config: VolumeCameraConfig) -> &mut Self {
        self.config = config;
        self
    }
}

impl FieldRenderShader for VolumeRenderer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        let gpu = self
            .gpu
            .get_or_insert_with(|| VolumeGpuCache::new(stream.device().clone(), spec.format));
        gpu.ensure_target_format(spec.format);

        let shape = field_data.grid_size;
        gpu.ensure_volume_texture(stream.device(), shape);

        let volume_view = gpu.volume_texture_view.as_ref().unwrap();
        let grid_size = [shape.x, shape.y, shape.z];
        let cfg = &self.config;
        let topology = cfg.quantity.topology(cfg.axis);
        let scale = 10.0_f32.powf(cfg.scale_db / 20.0);

        if cfg.quantity.is_direct() {
            let data = cfg
                .quantity
                .direct_data(field_data, cfg.axis)
                .expect("direct quantity has buffer");
            gpu.shader_copy_volume.encode_pass(
                stream,
                volume_view,
                topology,
                &mut gpu.compute_volume_params,
                grid_size,
                data,
                scale,
            );
        } else {
            gpu.shader_copy_edge.encode_pass(
                stream,
                volume_view,
                topology,
                &mut gpu.compute_edge_params,
                grid_size,
                &field_data.current.as_vec_ref(),
                scale,
            );
        }

        let (position, forward, right, up) = cfg.resolved_basis(shape);
        let max_steps = cfg
            .max_steps
            .unwrap_or_else(|| (shape.x + shape.y + shape.z + 8).clamp(64, 4096));
        let bg = RGBA {
            r: cfg.background[0],
            g: cfg.background[1],
            b: cfg.background[2],
            a: cfg.background[3],
        };
        let (vp_w, vp_h) = (spec.width.max(1), spec.height.max(1));
        let settings = RenderSettings {
            camera_position: position,
            camera_forward: forward,
            camera_right: right,
            camera_up: up,
            field_of_view: cfg.fov_deg.clamp(10.0, 140.0).to_radians(),
            aspect_ratio: (vp_w as f32) / (vp_h as f32),
            grid_size: shape,
            max_steps,
            density: cfg.density.clamp(1e-4, 2.0),
            clip_min: Vector3::new(cfg.clip_min[0], cfg.clip_min[1], cfg.clip_min[2]),
            clip_max: Vector3::new(cfg.clip_max[0], cfg.clip_max[1], cfg.clip_max[2]),
            show_bounds: cfg.show_bounds,
            background: bg,
            opacity: 1.0,
            transparent_background: false,
        };
        let prepared = gpu.shader_render_volume.prepare_draw_stream(
            stream,
            volume_view,
            &mut gpu.volume_render_params,
            settings,
        );

        let clear = wgpu::Color {
            r: cfg.background[0] as f64,
            g: cfg.background[1] as f64,
            b: cfg.background[2] as f64,
            a: cfg.background[3] as f64,
        };
        stream.with_encoder(|encoder| {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("volume_renderer:pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            prepared.draw(&mut render_pass);
        });
        Ok(())
    }
}

struct SliceGpuCache {
    target_format: wgpu::TextureFormat,
    params_components: GpuBufferBinding<ParamsComponents>,
    params_edge_current: GpuBufferBinding<ParamsEdgeCurrent>,
    shader_render_component: ShaderRenderComponent,
    shader_render_edge_current: ShaderRenderEdgeCurrent,
    camera_2d: Camera2D,
}

impl SliceGpuCache {
    fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            target_format,
            params_components: GpuBufferBinding::new(
                device.clone(),
                Some("slice_renderer:params_components"),
                Some(uniform_usage),
                None,
            ),
            params_edge_current: GpuBufferBinding::new(
                device.clone(),
                Some("slice_renderer:params_edge_current"),
                Some(uniform_usage),
                None,
            ),
            shader_render_component: ShaderRenderComponent::new(device.clone(), target_format),
            shader_render_edge_current: ShaderRenderEdgeCurrent::new(device.clone(), target_format),
            camera_2d: Camera2D::new(device),
        }
    }

    fn ensure_target_format(&mut self, format: wgpu::TextureFormat) {
        if self.target_format != format {
            self.shader_render_component.set_target_format(format);
            self.shader_render_edge_current.set_target_format(format);
            self.target_format = format;
        }
    }
}

/// 2D Z-slice field renderer implementing [`FieldRenderShader`].
///
/// Owns its [`SliceCameraConfig`] and lazily caches its GPU render pipelines, uniform buffers,
/// and 2D camera buffer across frames.
#[derive(Default)]
pub struct SliceRenderer {
    pub config: SliceCameraConfig,
    gpu: Option<SliceGpuCache>,
}

impl SliceRenderer {
    pub fn new(config: SliceCameraConfig) -> Self {
        Self { config, gpu: None }
    }

    pub fn with_config(&mut self, config: SliceCameraConfig) -> &mut Self {
        self.config = config;
        self
    }
}

impl FieldRenderShader for SliceRenderer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        let gpu = self
            .gpu
            .get_or_insert_with(|| SliceGpuCache::new(stream.device().clone(), spec.format));
        gpu.ensure_target_format(spec.format);

        let cfg = &self.config;
        let max_extent = field_data
            .physical_extent
            .x
            .max(field_data.physical_extent.y)
            .max(1e-9);
        let zoom = cfg.zoom.unwrap_or(2.0 / max_extent);
        let default_offset = [
            -(field_data.physical_min.x + 0.5 * field_data.physical_extent.x),
            -(field_data.physical_min.y + 0.5 * field_data.physical_extent.y),
        ];
        let offset = cfg.offset.unwrap_or(default_offset);

        let (vp_w, vp_h) = (spec.width.max(1), spec.height.max(1));
        gpu.camera_2d.zoom = zoom;
        gpu.camera_2d.offset = Vector2::new(offset[0], offset[1]);
        gpu.camera_2d.aspect_ratio = (vp_w as f32) / (vp_h as f32);

        let z_slice = cfg
            .z_slice
            .min(field_data.grid_size.z.saturating_sub(1));
        let scale = 10.0_f32.powf(cfg.scale_db / 20.0);
        let topology = cfg.quantity.topology(cfg.axis);
        let clear_colour = wgpu::Color {
            r: cfg.background[0] as f64,
            g: cfg.background[1] as f64,
            b: cfg.background[2] as f64,
            a: cfg.background[3] as f64,
        };
        let mask_colour = wgpu::Color {
            r: cfg.mask_colour[0] as f64,
            g: cfg.mask_colour[1] as f64,
            b: cfg.mask_colour[2] as f64,
            a: cfg.mask_colour[3] as f64,
        };

        let prepared = match cfg.quantity {
            Quantity::Voltage | Quantity::FaceCurrent => {
                let data = cfg
                    .quantity
                    .direct_data(field_data, cfg.axis)
                    .expect("voltage and face current have direct data");
                gpu.shader_render_component.prepare_draw_stream(
                    stream,
                    clear_colour,
                    mask_colour,
                    topology,
                    ColourMode::PositiveNegative,
                    &mut gpu.params_components,
                    &mut gpu.camera_2d,
                    &field_data.grid_lines.as_vec_ref(),
                    data,
                    z_slice,
                    scale,
                )
            }
            Quantity::EdgeCurrent => gpu.shader_render_edge_current.prepare_draw_stream(
                stream,
                clear_colour,
                mask_colour,
                topology,
                &mut gpu.params_edge_current,
                &mut gpu.camera_2d,
                &field_data.grid_lines.as_vec_ref(),
                &field_data.current.as_vec_ref(),
                z_slice,
                scale,
            ),
            Quantity::EpsilonR | Quantity::SigmaK | Quantity::MuR => {
                let data = cfg
                    .quantity
                    .cell_array(field_data)
                    .expect("cell quantities have cell buffer");
                gpu.shader_render_component.prepare_draw_stream(
                    stream,
                    clear_colour,
                    mask_colour,
                    topology,
                    ColourMode::PositiveNegative,
                    &mut gpu.params_components,
                    &mut gpu.camera_2d,
                    &field_data.grid_lines.as_vec_ref(),
                    data,
                    z_slice,
                    scale,
                )
            }
        };

        stream.with_encoder(|encoder| {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("slice_renderer:pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_colour),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            prepared.draw(&mut render_pass);
        });
        Ok(())
    }
}
