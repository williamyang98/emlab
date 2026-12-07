//! Composable 3D radiation lobe layer implementing [`ec_fdtd_3d::FieldRenderShader`].
//!
//! Renders a full-sphere `(theta, phi)` far-field directivity grid into an internal hardware
//! `Depth32Float` offscreen target (preventing backface self-overlap artifacts), then composites
//! onto `target_view` with premultiplied alpha at `self.opacity`.

use bytemuck::{Pod, Zeroable};
use cgmath::{InnerSpace, Matrix4, Vector3};
use ec_fdtd_3d::{FdtdResult, FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::GpuStream;
use wgpu::util::DeviceExt;

use crate::{
    camera::Camera3D,
    lobe_viewer::{LobeScaleMode, RadiationPattern3DData},
};

const LOBE_SHADER_WGSL: &str = include_str!("../../shaders/shader_radiation_lobe.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LobeVertex {
    position: [f32; 3],
    normal: [f32; 3],
    dbi: f32,
    norm_val: f32,
}

impl LobeVertex {
    const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32,
        3 => Float32,
    ];

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRS,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LobeUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    light_dir: [f32; 4],
    db_params: [f32; 4],
    light_params: [f32; 4],
}

fn build_lobe_mesh(
    pattern: &RadiationPattern3DData,
    scale_mode: LobeScaleMode,
    dynamic_range_db: f64,
) -> (Vec<LobeVertex>, Vec<u32>, f64, f64, f64) {
    let nt = pattern.n_theta;
    let np = pattern.n_phi;
    if nt < 2 || np < 3 || pattern.directivity_dbi.len() < nt * np {
        return (Vec::new(), Vec::new(), -30.0, 10.0, 0.0);
    }

    let mut d_max = f64::NEG_INFINITY;
    for &v in &pattern.directivity_dbi[..(nt * np)] {
        if v.is_finite() && v > d_max {
            d_max = v;
        }
    }
    if !d_max.is_finite() {
        return (Vec::new(), Vec::new(), -30.0, 10.0, 0.0);
    }

    let ceil_db = d_max;
    let floor_db = ceil_db - dynamic_range_db.max(5.0);
    let span_db = (ceil_db - floor_db).max(1.0);

    let mut positions = Vec::with_capacity(nt * np);
    let mut r_hats = Vec::with_capacity(nt * np);
    let mut dbis = Vec::with_capacity(nt * np);
    let mut norms = Vec::with_capacity(nt * np);

    for it in 0..nt {
        let th = pattern
            .theta_rad
            .get(it)
            .copied()
            .unwrap_or_else(|| std::f64::consts::PI * (it as f64) / ((nt - 1) as f64));
        let (st, ct) = th.sin_cos();
        for ip in 0..np {
            let ph = pattern
                .phi_rad
                .get(ip)
                .copied()
                .unwrap_or_else(|| 2.0 * std::f64::consts::PI * (ip as f64) / ((np - 1) as f64));
            let (sp, cp) = ph.sin_cos();
            let dbi = pattern.directivity_dbi[it * np + ip];
            let dbi_clean = if dbi.is_finite() { dbi } else { floor_db };

            let norm_color = ((dbi_clean - floor_db) / span_db).clamp(0.0, 1.0) as f32;
            let r = match scale_mode {
                LobeScaleMode::Decibel => norm_color,
                LobeScaleMode::LinearPower => {
                    10.0f64.powf((dbi_clean - d_max) / 10.0).clamp(0.0, 1.0) as f32
                }
            };

            let r_hat = Vector3::new((st * cp) as f32, (st * sp) as f32, ct as f32);
            positions.push(r_hat * r);
            r_hats.push(r_hat);
            dbis.push(dbi_clean as f32);
            norms.push(norm_color);
        }
    }

    let mut indices = Vec::with_capacity((nt - 1) * (np - 1) * 6);
    let mut normal_accum = vec![Vector3::new(0.0f32, 0.0, 0.0); nt * np];

    for it in 0..(nt - 1) {
        for ip in 0..(np - 1) {
            let i00 = it * np + ip;
            let i10 = (it + 1) * np + ip;
            let i01 = it * np + (ip + 1);
            let i11 = (it + 1) * np + (ip + 1);

            for [a, b, c] in [[i00, i10, i11], [i00, i11, i01]] {
                let face_n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
                if face_n.magnitude2() > 1e-14 {
                    normal_accum[a] += face_n;
                    normal_accum[b] += face_n;
                    normal_accum[c] += face_n;
                }
                indices.push(a as u32);
                indices.push(b as u32);
                indices.push(c as u32);
            }
        }
    }

    for it in 0..nt {
        let a = it * np;
        let b = it * np + (np - 1);
        let avg = normal_accum[a] + normal_accum[b];
        normal_accum[a] = avg;
        normal_accum[b] = avg;
    }

    for pole_row in [0usize, nt - 1] {
        let mut sum = Vector3::new(0.0f32, 0.0, 0.0);
        for ip in 0..(np - 1) {
            sum += normal_accum[pole_row * np + ip];
        }
        if sum.magnitude2() > 1e-12 {
            for ip in 0..np {
                normal_accum[pole_row * np + ip] = sum;
            }
        }
    }

    let vertices = (0..(nt * np))
        .map(|i| {
            let n = if normal_accum[i].magnitude2() > 1e-12 {
                normal_accum[i].normalize()
            } else {
                r_hats[i]
            };
            LobeVertex {
                position: [positions[i].x, positions[i].y, positions[i].z],
                normal: [n.x, n.y, n.z],
                dbi: dbis[i],
                norm_val: norms[i],
            }
        })
        .collect();

    (vertices, indices, floor_db, ceil_db, d_max)
}

struct Lobe3DGpu {
    device: wgpu::Device,
    target_format: wgpu::TextureFormat,
    lobe_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    offscreen_size: [u32; 2],
    color_texture: Option<wgpu::Texture>,
    color_view: Option<wgpu::TextureView>,
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    blit_bind_group: Option<wgpu::BindGroup>,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
    uploaded_version: u64,
}

impl Lobe3DGpu {
    fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lobe_3d_layer:shader"),
            source: wgpu::ShaderSource::Wgsl(LOBE_SHADER_WGSL.into()),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lobe_3d_layer:uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("lobe_3d_layer:blit_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let (lobe_pipeline, blit_pipeline) =
            Self::create_pipelines(&device, &shader, &uniform_bgl, &blit_bind_group_layout, target_format);

        let init_uniforms = LobeUniforms::zeroed();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lobe_3d_layer:uniforms"),
            contents: bytemuck::bytes_of(&init_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lobe_3d_layer:uniform_bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lobe_3d_layer:blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            device,
            target_format,
            lobe_pipeline,
            blit_pipeline,
            uniform_buffer,
            uniform_bind_group,
            blit_bind_group_layout,
            blit_sampler,
            offscreen_size: [0, 0],
            color_texture: None,
            color_view: None,
            depth_texture: None,
            depth_view: None,
            blit_bind_group: None,
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
            uploaded_version: 0,
        }
    }

    fn create_pipelines(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        uniform_bgl: &wgpu::BindGroupLayout,
        blit_bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
    ) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
        let lobe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lobe_3d_layer:lobe_layout"),
            bind_group_layouts: &[Some(uniform_bgl)],
            immediate_size: 0,
        });
        let lobe_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lobe_3d_layer:lobe_pipeline"),
            layout: Some(&lobe_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_lobe"),
                buffers: &[Some(LobeVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_lobe"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lobe_3d_layer:blit_layout"),
            bind_group_layouts: &[Some(blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lobe_3d_layer:blit_pipeline"),
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        (lobe_pipeline, blit_pipeline)
    }

    fn ensure_target_format(&mut self, format: wgpu::TextureFormat) {
        if self.target_format != format {
            *self = Self::new(self.device.clone(), format);
        }
    }

    fn ensure_offscreen_targets(&mut self, width: u32, height: u32) {
        let w = width.clamp(16, 4096);
        let h = height.clamp(16, 4096);
        if self.offscreen_size == [w, h] && self.color_view.is_some() && self.depth_view.is_some() {
            return;
        }
        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lobe_3d_layer:offscreen_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lobe_3d_layer:offscreen_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lobe_3d_layer:blit_bg"),
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
            ],
        });

        self.color_texture = Some(color_tex);
        self.color_view = Some(color_view);
        self.depth_texture = Some(depth_tex);
        self.depth_view = Some(depth_view);
        self.blit_bind_group = Some(blit_bg);
        self.offscreen_size = [w, h];
    }

    fn upload_mesh(&mut self, vertices: &[LobeVertex], indices: &[u32], version: u64) {
        if self.uploaded_version == version {
            return;
        }
        if vertices.is_empty() || indices.is_empty() {
            self.vertex_buffer = None;
            self.index_buffer = None;
            self.index_count = 0;
            self.uploaded_version = version;
            return;
        }
        self.vertex_buffer = Some(self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("lobe_3d_layer:vb"),
                contents: bytemuck::cast_slice(vertices),
                usage: wgpu::BufferUsages::VERTEX,
            },
        ));
        self.index_buffer = Some(self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("lobe_3d_layer:ib"),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::INDEX,
            },
        ));
        self.index_count = indices.len() as u32;
        self.uploaded_version = version;
    }
}

/// Layer 3: Hardware-depth-buffered 3D far-field radiation lobe implementing [`FieldRenderShader`].
pub struct Lobe3DLayer {
    pub visible: bool,
    pub opacity: f32,
    pub clear_color: Option<[f32; 4]>,
    pub camera: Camera3D,
    pub scale_mode: LobeScaleMode,
    pub dynamic_range_db: f64,
    pub size_scale: f32,
    pub show_contours: bool,
    pub contour_step_db: f32,
    pattern: Option<RadiationPattern3DData>,
    mesh_vertices: Vec<LobeVertex>,
    mesh_indices: Vec<u32>,
    floor_db: f64,
    ceil_db: f64,
    peak_dbi: f64,
    mesh_version: u64,
    mesh_dirty: bool,
    last_scale_mode: LobeScaleMode,
    last_dynamic_range_db: f64,
    gpu: Option<Lobe3DGpu>,
}

impl Default for Lobe3DLayer {
    fn default() -> Self {
        Self {
            visible: true,
            opacity: 0.60,
            clear_color: None,
            camera: Camera3D::default(),
            scale_mode: LobeScaleMode::Decibel,
            dynamic_range_db: 35.0,
            size_scale: 0.90,
            show_contours: true,
            contour_step_db: 3.0,
            pattern: None,
            mesh_vertices: Vec::new(),
            mesh_indices: Vec::new(),
            floor_db: -30.0,
            ceil_db: 10.0,
            peak_dbi: 0.0,
            mesh_version: 1,
            mesh_dirty: true,
            last_scale_mode: LobeScaleMode::Decibel,
            last_dynamic_range_db: 35.0,
            gpu: None,
        }
    }
}

impl Lobe3DLayer {
    pub fn set_pattern(&mut self, pattern: Option<RadiationPattern3DData>) {
        if self.pattern != pattern {
            self.pattern = pattern;
            self.mesh_dirty = true;
        }
    }

    pub fn pattern(&self) -> Option<&RadiationPattern3DData> {
        self.pattern.as_ref()
    }

    pub fn has_pattern(&self) -> bool {
        self.pattern.is_some()
    }

    /// Returns `(floor_db, ceil_db, peak_dbi)` for HUD colorbar display when a pattern is loaded.
    pub fn colorbar_range(&self) -> Option<(f64, f64, f64)> {
        self.pattern
            .as_ref()
            .map(|_| (self.floor_db, self.ceil_db, self.peak_dbi))
    }

    fn rebuild_mesh_if_needed(&mut self) {
        if self.scale_mode != self.last_scale_mode
            || (self.dynamic_range_db - self.last_dynamic_range_db).abs() > 1e-6
        {
            self.last_scale_mode = self.scale_mode;
            self.last_dynamic_range_db = self.dynamic_range_db;
            self.mesh_dirty = true;
        }
        if !self.mesh_dirty {
            return;
        }
        self.mesh_dirty = false;
        self.mesh_version = self.mesh_version.wrapping_add(1).max(1);
        if let Some(pat) = &self.pattern {
            let (verts, idxs, floor_db, ceil_db, d_max) =
                build_lobe_mesh(pat, self.scale_mode, self.dynamic_range_db);
            self.mesh_vertices = verts;
            self.mesh_indices = idxs;
            self.floor_db = floor_db;
            self.ceil_db = ceil_db;
            self.peak_dbi = d_max;
        } else {
            self.mesh_vertices.clear();
            self.mesh_indices.clear();
        }
    }
}

impl FieldRenderShader for Lobe3DLayer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        if !self.visible || self.opacity <= 1e-4 {
            return Ok(());
        }
        self.rebuild_mesh_if_needed();
        if self.mesh_indices.is_empty() {
            if let Some(c) = self.clear_color {
                stream.with_encoder(|encoder| {
                    let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("lobe_3d_layer:clear_only"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: c[0] as f64,
                                    g: c[1] as f64,
                                    b: c[2] as f64,
                                    a: c[3] as f64,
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
                });
            }
            return Ok(());
        }

        let device = stream.device().clone();
        let gpu = self
            .gpu
            .get_or_insert_with(|| Lobe3DGpu::new(device.clone(), spec.format));
        gpu.ensure_target_format(spec.format);
        gpu.ensure_offscreen_targets(spec.width, spec.height);
        gpu.upload_mesh(&self.mesh_vertices, &self.mesh_indices, self.mesh_version);

        let shape = field_data.grid_size;
        let center = Vector3::new(
            shape.x as f32 * 0.5,
            shape.y as f32 * 0.5,
            shape.z as f32 * 0.5,
        );
        let min_dim = (shape.x.min(shape.y).min(shape.z) as f32).max(1.0);
        let radius = (self.size_scale * 0.5 * min_dim).max(1e-3);

        let (cam_pos, _, _, _) = self.camera.basis();
        let dist = (cam_pos - center).magnitude().max(radius);
        let near = (dist * 0.01).max(0.05);
        let far = (dist + radius * 4.0).max(near + 10.0);
        let aspect = (spec.width.max(1) as f32) / (spec.height.max(1) as f32);

        let vp = self.camera.view_proj(aspect, near, far);
        let model = Matrix4::from_translation(center) * Matrix4::from_scale(radius);
        let mvp = vp * model;

        let cam_local = (cam_pos - center) / radius;
        let light_dir = (cam_local + Vector3::new(0.8, 0.5, 1.5)).normalize();

        let uniforms = LobeUniforms {
            view_proj: mvp.into(),
            camera_pos: [cam_local.x, cam_local.y, cam_local.z, 1.0],
            light_dir: [light_dir.x, light_dir.y, light_dir.z, 0.0],
            db_params: [
                self.floor_db as f32,
                self.ceil_db as f32,
                self.contour_step_db,
                if self.show_contours { 1.0 } else { 0.0 },
            ],
            light_params: [0.34, 0.72, 0.24, self.opacity.clamp(0.0, 1.0)],
        };
        stream.queue().write_buffer(&gpu.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let load_op = match self.clear_color {
            Some(c) => wgpu::LoadOp::Clear(wgpu::Color {
                r: c[0] as f64,
                g: c[1] as f64,
                b: c[2] as f64,
                a: c[3] as f64,
            }),
            None => wgpu::LoadOp::Load,
        };

        let (Some(color_view), Some(depth_view), Some(blit_bg)) =
            (&gpu.color_view, &gpu.depth_view, &gpu.blit_bind_group)
        else {
            return Ok(());
        };

        stream.with_encoder(|encoder| {
            // Pass 1: depth-buffered offscreen mesh render onto transparent background
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lobe_3d_layer:offscreen"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if gpu.index_count > 0
                    && let (Some(vb), Some(ib)) = (&gpu.vertex_buffer, &gpu.index_buffer)
                {
                    pass.set_pipeline(&gpu.lobe_pipeline);
                    pass.set_bind_group(0, &gpu.uniform_bind_group, &[]);
                    pass.set_vertex_buffer(0, vb.slice(..));
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..gpu.index_count, 0, 0..1);
                }
            }

            // Pass 2: premultiplied-alpha composite onto target_view
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lobe_3d_layer:composite"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&gpu.blit_pipeline);
                pass.set_bind_group(0, blit_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        });
        Ok(())
    }
}
