//! Headless offscreen GPU renderer for 3D volume ray-marching and 2D Z-slice inspection.
//!
//! Reuses the exact `ec_fdtd_3d` WGSL shaders used by [`crate::volume_viewer::VolumeViewer`]
//! and [`crate::ec_fdtd_3d_viewer::GridViewer`], rendering into a cached `Rgba8Unorm` offscreen
//! texture with a reusable `MAP_READ` staging buffer pool for zero-allocation, non-blocking
//! (`PendingImageReadback`) frame streaming and headless video export.

use cgmath::{InnerSpace, Vector2, Vector3};
use ec_fdtd_3d::{
    grid::{FieldView, Grid},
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
use gpu_common::{
    GpuContext, GpuError, GpuReadback, GpuStream, PollMode, ReadbackDecoder,
    camera_2d::Camera2D,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref},
    primitives::{Axis3D, RGBA},
};
use ndarray::Array3;

use crate::ec_fdtd_3d_viewer::Quantity;

const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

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

/// Decodes a row-padded 2D `Rgba8Unorm` staging buffer into a tight `(height, width, 4)` `u8` array.
#[derive(Clone, Copy, Debug)]
pub struct RgbaImageDecoder {
    pub width: usize,
    pub height: usize,
    pub padded_bytes_per_row: usize,
}

impl ReadbackDecoder for RgbaImageDecoder {
    type Output = Array3<u8>;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let unpadded_bpr = self.width * 4;
        let expected_len = self.padded_bytes_per_row * self.height;
        if mapped.len() < expected_len {
            return Err(GpuError::Validation(format!(
                "Mapped RGBA buffer length {} < expected padded size {expected_len}",
                mapped.len()
            )));
        }
        let mut rgba = vec![0u8; unpadded_bpr * self.height];
        for row in 0..self.height {
            let src_start = row * self.padded_bytes_per_row;
            let dst_start = row * unpadded_bpr;
            rgba[dst_start..dst_start + unpadded_bpr]
                .copy_from_slice(&mapped[src_start..src_start + unpadded_bpr]);
        }
        Array3::from_shape_vec((self.height, self.width, 4), rgba)
            .map_err(|err| GpuError::Validation(format!("RGBA frame shape mismatch: {err}")))
    }
}

/// Non-blocking in-flight GPU-to-CPU RGBA frame readback started by [`OffscreenRenderer`].
///
/// Backed by [`GpuReadback`] and [`gpu_common::StagingPool`], supporting non-blocking
/// [`GpuReadback::try_take`], zero-spin `.await`, [`GpuReadback::on_ready`], and native
/// `SubmissionIndex`-scoped [`GpuReadback::wait_blocking`].
pub type PendingImageReadback = GpuReadback<Array3<u8>>;

/// Reusable headless GPU renderer for 3D volume ray-marching and 2D slice visualization.
///
/// Supports both zero-copy rendering directly into any caller-supplied `wgpu::TextureView`
/// ([`Self::encode_volume_to_texture`], [`Self::encode_slice_to_texture`]) and stream-composable
/// offscreen rendering with pooled CPU readbacks ([`Self::encode_render_volume`],
/// [`Self::encode_render_slice`]).
pub struct OffscreenRenderer {
    ctx: GpuContext,
    target_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    // 3D volume resources
    volume_texture: Option<wgpu::Texture>,
    volume_texture_view: Option<wgpu::TextureView>,
    volume_shape: Vector3<usize>,
    compute_volume_params: GpuBufferBinding<ComputeVolumeParams>,
    compute_edge_params: GpuBufferBinding<ComputeEdgeParams>,
    volume_render_params: GpuBufferBinding<VolumeRenderParams>,
    shader_copy_volume: ComputeCopyToTexture3DVolume,
    shader_copy_edge: ComputeCopyToTexture3DEdge,
    shader_render_volume: ShaderVolumeRender,
    // 2D slice resources
    params_components: GpuBufferBinding<ParamsComponents>,
    params_edge_current: GpuBufferBinding<ParamsEdgeCurrent>,
    shader_render_component: ShaderRenderComponent,
    shader_render_edge_current: ShaderRenderEdgeCurrent,
    camera_2d: Camera2D,
}

fn padded_bpr(width: u32) -> u32 {
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded.div_ceil(align) * align
}

fn create_color_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen_renderer:color_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

impl OffscreenRenderer {
    /// Creates an `OffscreenRenderer` sharing `ctx`'s pooled staging buffers and completion poller,
    /// targeting a custom `target_format` (e.g. `Rgba8Unorm` or a canvas `Bgra8Unorm`).
    pub fn with_format(
        ctx: GpuContext,
        width: u32,
        height: u32,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "OffscreenRenderer dimensions must be > 0 (got {width}x{height})"
            ));
        }
        let device = ctx.device.clone();
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let (color_texture, color_view) = create_color_target(&device, width, height, target_format);

        Ok(Self {
            compute_volume_params: GpuBufferBinding::new(
                device.clone(),
                Some("offscreen:compute_volume_params"),
                Some(uniform_usage),
                None,
            ),
            compute_edge_params: GpuBufferBinding::new(
                device.clone(),
                Some("offscreen:compute_edge_params"),
                Some(uniform_usage),
                None,
            ),
            volume_render_params: GpuBufferBinding::new(
                device.clone(),
                Some("offscreen:volume_render_params"),
                Some(uniform_usage),
                None,
            ),
            shader_copy_volume: ComputeCopyToTexture3DVolume::new(device.clone()),
            shader_copy_edge: ComputeCopyToTexture3DEdge::new(device.clone()),
            shader_render_volume: ShaderVolumeRender::new(device.clone(), target_format),
            params_components: GpuBufferBinding::new(
                device.clone(),
                Some("offscreen:params_components"),
                Some(uniform_usage),
                None,
            ),
            params_edge_current: GpuBufferBinding::new(
                device.clone(),
                Some("offscreen:params_edge_current"),
                Some(uniform_usage),
                None,
            ),
            shader_render_component: ShaderRenderComponent::new(device.clone(), target_format),
            shader_render_edge_current: ShaderRenderEdgeCurrent::new(device.clone(), target_format),
            camera_2d: Camera2D::new(device),
            ctx,
            target_format,
            width,
            height,
            padded_bytes_per_row: padded_bpr(width),
            color_texture,
            color_view,
            volume_texture: None,
            volume_texture_view: None,
            volume_shape: Vector3::new(0, 0, 0),
        })
    }

    /// Creates an `Rgba8Unorm` `OffscreenRenderer` sharing `ctx`'s pooled staging buffers.
    pub fn with_context(ctx: GpuContext, width: u32, height: u32) -> Result<Self, String> {
        Self::with_format(ctx, width, height, TARGET_FORMAT)
    }

    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        Self::with_context(ctx, width, height)
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.ctx.device
    }

    pub fn color_texture(&self) -> &wgpu::Texture {
        &self.color_texture
    }

    pub fn color_view(&self) -> &wgpu::TextureView {
        &self.color_view
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "OffscreenRenderer dimensions must be > 0 (got {width}x{height})"
            ));
        }
        if width == self.width && height == self.height {
            return Ok(());
        }
        let (tex, view) = create_color_target(&self.ctx.device, width, height, self.target_format);
        self.width = width;
        self.height = height;
        self.padded_bytes_per_row = padded_bpr(width);
        self.color_texture = tex;
        self.color_view = view;
        Ok(())
    }

    fn ensure_volume_texture(&mut self, shape: Vector3<usize>) {
        if shape == self.volume_shape && self.volume_texture.is_some() {
            return;
        }
        let texture = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen:volume_texture"),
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
            label: Some("offscreen:volume_texture_view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        self.volume_texture = Some(texture);
        self.volume_texture_view = Some(view);
        self.volume_shape = shape;
    }

    /// Encodes a zero-copy 3D volume ray-march render from a detached [`FieldView`] directly into
    /// `target` (e.g. a browser `<canvas>` swapchain texture or offscreen texture) on `stream`
    /// without borrowing `Grid` or `Simulation` and without CPU readback.
    ///
    /// Uniforms are staged in stream order so multiple cameras can be encoded onto one [`GpuStream`].
    pub fn encode_volume_view_to_texture(
        &mut self,
        stream: &mut GpuStream,
        view: &FieldView,
        cfg: &VolumeCameraConfig,
        target: &wgpu::TextureView,
        viewport: (u32, u32),
    ) {
        let shape = view.grid_size;
        self.ensure_volume_texture(shape);

        let volume_view = self.volume_texture_view.as_ref().unwrap();
        let grid_size = [shape.x, shape.y, shape.z];
        let topology = cfg.quantity.topology(cfg.axis);
        let scale = 10.0_f32.powf(cfg.scale_db / 20.0);

        if cfg.quantity.is_direct() {
            let data = cfg
                .quantity
                .direct_data(view, cfg.axis)
                .expect("direct quantity has buffer");
            self.shader_copy_volume.encode_pass(
                stream,
                volume_view,
                topology,
                &mut self.compute_volume_params,
                grid_size,
                data,
                scale,
            );
        } else {
            self.shader_copy_edge.encode_pass(
                stream,
                volume_view,
                topology,
                &mut self.compute_edge_params,
                grid_size,
                &view.current.as_vec_ref(),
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
        let (vp_w, vp_h) = (viewport.0.max(1), viewport.1.max(1));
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
        };
        let prepared = self.shader_render_volume.prepare_draw_stream(
            stream,
            volume_view,
            &mut self.volume_render_params,
            settings,
        );

        {
            let mut render_pass = stream
                .encoder()
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("offscreen:volume_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: cfg.background[0] as f64,
                                g: cfg.background[1] as f64,
                                b: cfg.background[2] as f64,
                                a: cfg.background[3] as f64,
                            }),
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
        }
    }

    /// Encodes a zero-copy 3D volume ray-march render directly into `target` on `stream` without
    /// CPU readback.
    pub fn encode_volume_to_texture(
        &mut self,
        stream: &mut GpuStream,
        grid: &Grid,
        cfg: &VolumeCameraConfig,
        target: &wgpu::TextureView,
        viewport: (u32, u32),
    ) {
        let view = grid.field_view();
        self.encode_volume_view_to_texture(stream, &view, cfg, target, viewport);
    }

    /// Encodes a zero-copy 2D Z-slice render from a detached [`FieldView`] directly into `target`
    /// on `stream` without borrowing `Grid` or `Simulation` and without CPU readback.
    pub fn encode_slice_view_to_texture(
        &mut self,
        stream: &mut GpuStream,
        view: &FieldView,
        cfg: &SliceCameraConfig,
        target: &wgpu::TextureView,
        viewport: (u32, u32),
    ) {
        let max_extent = view
            .physical_extent
            .x
            .max(view.physical_extent.y)
            .max(1e-9);
        let zoom = cfg.zoom.unwrap_or(2.0 / max_extent);
        let default_offset = [
            -(view.physical_min.x + 0.5 * view.physical_extent.x),
            -(view.physical_min.y + 0.5 * view.physical_extent.y),
        ];
        let offset = cfg.offset.unwrap_or(default_offset);

        let (vp_w, vp_h) = (viewport.0.max(1), viewport.1.max(1));
        self.camera_2d.zoom = zoom;
        self.camera_2d.offset = Vector2::new(offset[0], offset[1]);
        self.camera_2d.aspect_ratio = (vp_w as f32) / (vp_h as f32);

        let z_slice = cfg.z_slice.min(view.grid_size.z.saturating_sub(1));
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
                    .direct_data(view, cfg.axis)
                    .expect("voltage and face current have direct data");
                self.shader_render_component.prepare_draw_stream(
                    stream,
                    clear_colour,
                    mask_colour,
                    topology,
                    ColourMode::PositiveNegative,
                    &mut self.params_components,
                    &mut self.camera_2d,
                    &view.grid_lines.as_vec_ref(),
                    data,
                    z_slice,
                    scale,
                )
            }
            Quantity::EdgeCurrent => self.shader_render_edge_current.prepare_draw_stream(
                stream,
                clear_colour,
                mask_colour,
                topology,
                &mut self.params_edge_current,
                &mut self.camera_2d,
                &view.grid_lines.as_vec_ref(),
                &view.current.as_vec_ref(),
                z_slice,
                scale,
            ),
            Quantity::EpsilonR | Quantity::SigmaK | Quantity::MuR => {
                let data = cfg
                    .quantity
                    .cell_array(view)
                    .expect("cell quantities have cell buffer");
                self.shader_render_component.prepare_draw_stream(
                    stream,
                    clear_colour,
                    mask_colour,
                    topology,
                    ColourMode::PositiveNegative,
                    &mut self.params_components,
                    &mut self.camera_2d,
                    &view.grid_lines.as_vec_ref(),
                    data,
                    z_slice,
                    scale,
                )
            }
        };

        {
            let mut render_pass = stream
                .encoder()
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("offscreen:slice_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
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
        }
    }

    /// Encodes a zero-copy 2D Z-slice render directly into `target` on `stream` without CPU
    /// readback.
    pub fn encode_slice_to_texture(
        &mut self,
        stream: &mut GpuStream,
        grid: &Grid,
        cfg: &SliceCameraConfig,
        target: &wgpu::TextureView,
        viewport: (u32, u32),
    ) {
        let view = grid.field_view();
        self.encode_slice_view_to_texture(stream, &view, cfg, target, viewport);
    }

    fn enqueue_color_readback(&self, stream: &mut GpuStream) -> PendingImageReadback {
        stream
            .read_texture_2d(
                &self.color_texture,
                self.width,
                self.height,
                self.padded_bytes_per_row,
                RgbaImageDecoder {
                    width: self.width as usize,
                    height: self.height as usize,
                    padded_bytes_per_row: self.padded_bytes_per_row as usize,
                },
            )
            .expect("OffscreenRenderer color texture readback must be valid")
    }

    /// Encodes a 3D volume render from a detached [`FieldView`] into the internal offscreen RGBA
    /// target and queues a pooled [`PendingImageReadback`] on `stream` without submitting.
    pub fn encode_render_volume_view(
        &mut self,
        stream: &mut GpuStream,
        view: &FieldView,
        cfg: &VolumeCameraConfig,
    ) -> PendingImageReadback {
        let target = self.color_view.clone();
        let vp = (self.width, self.height);
        self.encode_volume_view_to_texture(stream, view, cfg, &target, vp);
        self.enqueue_color_readback(stream)
    }

    /// Encodes a 2D Z-slice render from a detached [`FieldView`] into the internal offscreen RGBA
    /// target and queues a pooled [`PendingImageReadback`] on `stream` without submitting.
    pub fn encode_render_slice_view(
        &mut self,
        stream: &mut GpuStream,
        view: &FieldView,
        cfg: &SliceCameraConfig,
    ) -> PendingImageReadback {
        let target = self.color_view.clone();
        let vp = (self.width, self.height);
        self.encode_slice_view_to_texture(stream, view, cfg, &target, vp);
        self.enqueue_color_readback(stream)
    }

    /// Encodes a 3D volume render into the internal offscreen RGBA target and queues a pooled
    /// [`PendingImageReadback`] on `stream` without submitting.
    pub fn encode_render_volume(
        &mut self,
        stream: &mut GpuStream,
        grid: &Grid,
        cfg: &VolumeCameraConfig,
    ) -> PendingImageReadback {
        let view = grid.field_view();
        self.encode_render_volume_view(stream, &view, cfg)
    }

    /// Encodes a 2D Z-slice render into the internal offscreen RGBA target and queues a pooled
    /// [`PendingImageReadback`] on `stream` without submitting.
    pub fn encode_render_slice(
        &mut self,
        stream: &mut GpuStream,
        grid: &Grid,
        cfg: &SliceCameraConfig,
    ) -> PendingImageReadback {
        let view = grid.field_view();
        self.encode_render_slice_view(stream, &view, cfg)
    }

    /// Starts a non-blocking 3D volume ray-march render from a detached [`FieldView`].
    pub fn begin_render_volume_view(
        &mut self,
        view: &FieldView,
        cfg: &VolumeCameraConfig,
    ) -> PendingImageReadback {
        let mut stream = self.ctx.stream(Some("offscreen:render_volume"));
        let rb = self.encode_render_volume_view(&mut stream, view, cfg);
        stream.submit();
        rb
    }

    /// Starts a non-blocking 2D Z-slice render from a detached [`FieldView`].
    pub fn begin_render_slice_view(
        &mut self,
        view: &FieldView,
        cfg: &SliceCameraConfig,
    ) -> PendingImageReadback {
        let mut stream = self.ctx.stream(Some("offscreen:render_slice"));
        let rb = self.encode_render_slice_view(&mut stream, view, cfg);
        stream.submit();
        rb
    }

    /// Starts a non-blocking 3D volume ray-march render into the offscreen RGBA target.
    pub fn begin_render_volume(
        &mut self,
        grid: &Grid,
        cfg: &VolumeCameraConfig,
    ) -> PendingImageReadback {
        let view = grid.field_view();
        self.begin_render_volume_view(&view, cfg)
    }

    /// Starts a non-blocking 2D Z-slice render into the offscreen RGBA target.
    pub fn begin_render_slice(
        &mut self,
        grid: &Grid,
        cfg: &SliceCameraConfig,
    ) -> PendingImageReadback {
        let view = grid.field_view();
        self.begin_render_slice_view(&view, cfg)
    }

    /// Synchronously renders one 3D volume frame to an `(height, width, 4)` `u8` RGBA array.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_volume(&mut self, grid: &Grid, cfg: &VolumeCameraConfig) -> Array3<u8> {
        self.begin_render_volume(grid, cfg)
            .wait_blocking()
            .expect("OffscreenRenderer volume readback failed")
    }

    /// Synchronously renders one 2D Z-slice frame to an `(height, width, 4)` `u8` RGBA array.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_slice(&mut self, grid: &Grid, cfg: &SliceCameraConfig) -> Array3<u8> {
        self.begin_render_slice(grid, cfg)
            .wait_blocking()
            .expect("OffscreenRenderer slice readback failed")
    }
}
