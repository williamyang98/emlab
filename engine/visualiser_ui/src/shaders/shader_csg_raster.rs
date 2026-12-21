// @bindings(wgpu) shader_csg_raster
//! Hybrid CSG rasterizer: tessellates `GpuCsgOp` primitives (`Box`, `Sheet`, `Cylinder`, `Sphere`,
//! `Frustum`) once on the CPU and evaluates boolean `OP_SUBTRACT` cuts per fragment against each
//! primitive's AABB-culled cut list. Subtract primitives also emit inverted-winding cut-wall
//! geometry so carved holes have watertight inner walls.

use std::borrow::Cow;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::GpuBufferBinding,
    primitives::Vec4f,
};

use crate::scene_pack::{
    GpuCsgOp, OP_ADD, OP_SUBTRACT, PRIM_BOX, PRIM_CYLINDER, PRIM_FRUSTUM, PRIM_SHEET, PRIM_SPHERE,
    TARGET_ALL,
};

/// Camera, clipping, and appearance parameters for [`ShaderCsgRaster`].
#[derive(Clone, Copy, Debug)]
pub struct CsgRenderSettings {
    pub camera_position: Vector3<f32>,
    pub camera_forward: Vector3<f32>,
    pub camera_right: Vector3<f32>,
    pub camera_up: Vector3<f32>,
    pub field_of_view: f32,
    pub aspect_ratio: f32,
    pub bounds_min: Vector3<f32>,
    pub bounds_max: Vector3<f32>,
    pub clip_min: Vector3<f32>,
    pub clip_max: Vector3<f32>,
    pub op_count: u32,
    pub material_count: u32,
    pub opacity: f32,
    pub depth_near: f32,
    pub depth_far: f32,
}

const CYLINDER_SEGMENTS: u32 = 28;
const SPHERE_LON: u32 = 20;
const SPHERE_LAT: u32 = 12;

const ROLE_ADD: u32 = 0;
const ROLE_SUB_WALL: u32 = 1;
const ROLE_SUB_GHOST: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RasterParams {
    pub camera_position: Vec4f,
    pub camera_forward: Vec4f,
    pub camera_right: Vec4f,
    pub camera_up: Vec4f,
    /// `(tan_half_fov, aspect_ratio, near, far)`.
    pub projection: Vec4f,
    pub clip_lo: Vec4f,
    pub clip_hi: Vec4f,
    /// `(op_count, material_count, 0, 0)`.
    pub counts: [u32; 4],
    /// `(opacity, ambient, diffuse, specular)`.
    pub lighting: Vec4f,
    /// `(sheet_half_thickness, eps, 0, 0)`.
    pub geom: Vec4f,
}

const _: () = assert!(std::mem::size_of::<RasterParams>() == 160);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CsgVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub op_index: u32,
    pub list_offset: u32,
    pub list_count: u32,
    pub role: u32,
}

impl CsgVertex {
    const ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Uint32,
        3 => Uint32,
        4 => Uint32,
        5 => Uint32,
    ];

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRS,
        }
    }
}

/// CPU-side tessellated mesh + AABB-culled cut lists for a packed `GpuCsgOp` slice.
#[derive(Clone, Debug, Default)]
pub struct CsgRasterMesh {
    pub vertices: Vec<CsgVertex>,
    pub indices: Vec<u32>,
    pub cut_lists: Vec<u32>,
}

fn local_half_extents(op: &GpuCsgOp, sheet_half: f32) -> [f32; 3] {
    match op.prim_kind {
        PRIM_BOX => [op.params[0].abs(), op.params[1].abs(), op.params[2].abs()],
        PRIM_SHEET => [op.params[0].abs(), op.params[1].abs(), sheet_half],
        PRIM_CYLINDER => [op.params[0].abs(), op.params[0].abs(), op.params[1].abs()],
        PRIM_SPHERE => {
            let r = op.params[0].abs();
            [r, r, r]
        }
        PRIM_FRUSTUM => {
            let r = op.params[0].abs().max(op.params[1].abs());
            [r, r, op.params[2].abs()]
        }
        _ => [0.0; 3],
    }
}

/// Transform local point `pl` to world space using `R = (R^T)^T` where `inv_rot_row{0,1,2}` are
/// rows of `R^T` (hence columns of `R`).
#[inline]
fn local_to_world_dir(op: &GpuCsgOp, v: [f32; 3]) -> [f32; 3] {
    let c0 = op.inv_rot_row0;
    let c1 = op.inv_rot_row1;
    let c2 = op.inv_rot_row2;
    [
        c0[0] * v[0] + c1[0] * v[1] + c2[0] * v[2],
        c0[1] * v[0] + c1[1] * v[1] + c2[1] * v[2],
        c0[2] * v[0] + c1[2] * v[1] + c2[2] * v[2],
    ]
}

#[inline]
fn local_to_world_pos(op: &GpuCsgOp, p: [f32; 3]) -> [f32; 3] {
    let d = local_to_world_dir(op, p);
    [op.origin[0] + d[0], op.origin[1] + d[1], op.origin[2] + d[2]]
}

fn op_world_aabb(op: &GpuCsgOp, sheet_half: f32) -> ([f32; 3], [f32; 3]) {
    let h = local_half_extents(op, sheet_half);
    let c0 = op.inv_rot_row0;
    let c1 = op.inv_rot_row1;
    let c2 = op.inv_rot_row2;
    let ex = c0[0].abs() * h[0] + c1[0].abs() * h[1] + c2[0].abs() * h[2];
    let ey = c0[1].abs() * h[0] + c1[1].abs() * h[1] + c2[1].abs() * h[2];
    let ez = c0[2].abs() * h[0] + c1[2].abs() * h[1] + c2[2].abs() * h[2];
    let o = op.origin;
    ([o[0] - ex, o[1] - ey, o[2] - ez], [o[0] + ex, o[1] + ey, o[2] + ez])
}

#[inline]
fn aabbs_overlap(a: ([f32; 3], [f32; 3]), b: ([f32; 3], [f32; 3]), pad: f32) -> bool {
    a.0[0] <= b.1[0] + pad
        && a.1[0] + pad >= b.0[0]
        && a.0[1] <= b.1[1] + pad
        && a.1[1] + pad >= b.0[1]
        && a.0[2] <= b.1[2] + pad
        && a.1[2] + pad >= b.0[2]
}

struct EmitCtx<'a> {
    op: &'a GpuCsgOp,
    op_index: u32,
    list_offset: u32,
    list_count: u32,
    role: u32,
    invert: bool,
    vertices: &'a mut Vec<CsgVertex>,
    indices: &'a mut Vec<u32>,
}

impl EmitCtx<'_> {
    fn push_vert(&mut self, local_p: [f32; 3], local_n: [f32; 3]) -> u32 {
        let idx = self.vertices.len() as u32;
        let position = local_to_world_pos(self.op, local_p);
        let mut normal = local_to_world_dir(self.op, local_n);
        if self.invert {
            normal = [-normal[0], -normal[1], -normal[2]];
        }
        self.vertices.push(CsgVertex {
            position,
            normal,
            op_index: self.op_index,
            list_offset: self.list_offset,
            list_count: self.list_count,
            role: self.role,
        });
        idx
    }

    fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        if self.invert {
            self.indices.extend_from_slice(&[a, c, b]);
        } else {
            self.indices.extend_from_slice(&[a, b, c]);
        }
    }

    fn emit_box(&mut self, hx: f32, hy: f32, hz: f32) {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [1.0, 0.0, 0.0],
                [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [-hx, hy, -hz],
                    [-hx, -hy, -hz],
                    [-hx, -hy, hz],
                    [-hx, hy, hz],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [-hx, -hy, -hz],
                    [hx, -hy, -hz],
                    [hx, -hy, hz],
                    [-hx, -hy, hz],
                ],
            ),
            (
                [0.0, 0.0, 1.0],
                [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
            ),
            (
                [0.0, 0.0, -1.0],
                [
                    [-hx, hy, -hz],
                    [hx, hy, -hz],
                    [hx, -hy, -hz],
                    [-hx, -hy, -hz],
                ],
            ),
        ];
        for (n, corners) in faces {
            let v0 = self.push_vert(corners[0], n);
            let v1 = self.push_vert(corners[1], n);
            let v2 = self.push_vert(corners[2], n);
            let v3 = self.push_vert(corners[3], n);
            self.push_tri(v0, v1, v2);
            self.push_tri(v0, v2, v3);
        }
    }

    fn emit_frustum(&mut self, r_bot: f32, r_top: f32, half_h: f32) {
        let segs = CYLINDER_SEGMENTS;
        let dr = r_bot - r_top;
        let h_full = (2.0 * half_h).max(1e-12);
        let slope_len = (dr * dr + h_full * h_full).sqrt();
        let nr = h_full / slope_len;
        let nz = dr / slope_len;

        // Side wall
        let base_side = self.vertices.len() as u32;
        for s in 0..segs {
            let a = TAU * (s as f32) / (segs as f32);
            let (sn, cs) = a.sin_cos();
            let n = [cs * nr, sn * nr, nz];
            self.push_vert([r_bot * cs, r_bot * sn, -half_h], n);
            self.push_vert([r_top * cs, r_top * sn, half_h], n);
        }
        for s in 0..segs {
            let next = (s + 1) % segs;
            let b0 = base_side + 2 * s;
            let t0 = b0 + 1;
            let b1 = base_side + 2 * next;
            let t1 = b1 + 1;
            self.push_tri(b0, b1, t1);
            self.push_tri(b0, t1, t0);
        }

        // Top cap (+Z)
        if r_top > 1e-12 {
            let c = self.push_vert([0.0, 0.0, half_h], [0.0, 0.0, 1.0]);
            let ring = self.vertices.len() as u32;
            for s in 0..segs {
                let a = TAU * (s as f32) / (segs as f32);
                let (sn, cs) = a.sin_cos();
                self.push_vert([r_top * cs, r_top * sn, half_h], [0.0, 0.0, 1.0]);
            }
            for s in 0..segs {
                let next = (s + 1) % segs;
                self.push_tri(c, ring + s, ring + next);
            }
        }

        // Bottom cap (-Z)
        if r_bot > 1e-12 {
            let c = self.push_vert([0.0, 0.0, -half_h], [0.0, 0.0, -1.0]);
            let ring = self.vertices.len() as u32;
            for s in 0..segs {
                let a = TAU * (s as f32) / (segs as f32);
                let (sn, cs) = a.sin_cos();
                self.push_vert([r_bot * cs, r_bot * sn, -half_h], [0.0, 0.0, -1.0]);
            }
            for s in 0..segs {
                let next = (s + 1) % segs;
                self.push_tri(c, ring + next, ring + s);
            }
        }
    }

    fn emit_sphere(&mut self, r: f32) {
        let base = self.vertices.len() as u32;
        for lat in 0..=SPHERE_LAT {
            let theta = PI * (lat as f32) / (SPHERE_LAT as f32);
            let (st, ct) = theta.sin_cos();
            for lon in 0..=SPHERE_LON {
                let phi = TAU * (lon as f32) / (SPHERE_LON as f32);
                let (sp, cp) = phi.sin_cos();
                let n = [st * cp, st * sp, ct];
                self.push_vert([r * n[0], r * n[1], r * n[2]], n);
            }
        }
        let stride = SPHERE_LON + 1;
        for lat in 0..SPHERE_LAT {
            for lon in 0..SPHERE_LON {
                let a = base + lat * stride + lon;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                self.push_tri(a, c, d);
                self.push_tri(a, d, b);
            }
        }
    }

    fn emit_prim(&mut self, sheet_half: f32) {
        match self.op.prim_kind {
            PRIM_BOX => self.emit_box(self.op.params[0], self.op.params[1], self.op.params[2]),
            PRIM_SHEET => self.emit_box(self.op.params[0], self.op.params[1], sheet_half),
            PRIM_CYLINDER => self.emit_frustum(self.op.params[0], self.op.params[0], self.op.params[1]),
            PRIM_SPHERE => self.emit_sphere(self.op.params[0]),
            PRIM_FRUSTUM => self.emit_frustum(self.op.params[0], self.op.params[1], self.op.params[2]),
            _ => {}
        }
    }
}

/// Tessellates all `ops` into a single vertex/index buffer + AABB-culled `cut_lists` buffer.
pub fn build_csg_raster_mesh(
    ops: &[GpuCsgOp],
    bounds_min: Vector3<f32>,
    bounds_max: Vector3<f32>,
) -> CsgRasterMesh {
    let extent = (bounds_max.x - bounds_min.x)
        .max(bounds_max.y - bounds_min.y)
        .max(bounds_max.z - bounds_min.z)
        .max(1e-6);
    let sheet_half = (extent * 0.0025).max(1e-6);
    let pad = extent * 1e-4;

    let aabbs: Vec<([f32; 3], [f32; 3])> = ops.iter().map(|op| op_world_aabb(op, sheet_half)).collect();

    let mut mesh = CsgRasterMesh::default();

    for (idx, op) in ops.iter().enumerate() {
        if op.op_kind == OP_ADD {
            let list_offset = mesh.cut_lists.len() as u32;
            for (j, later) in ops.iter().enumerate().skip(idx + 1) {
                if later.op_kind == OP_SUBTRACT
                    && (later.target_material_id == TARGET_ALL
                        || later.target_material_id == op.material_id)
                    && aabbs_overlap(aabbs[idx], aabbs[j], pad)
                {
                    mesh.cut_lists.push(j as u32);
                }
            }
            let list_count = mesh.cut_lists.len() as u32 - list_offset;
            let mut ctx = EmitCtx {
                op,
                op_index: idx as u32,
                list_offset,
                list_count,
                role: ROLE_ADD,
                invert: false,
                vertices: &mut mesh.vertices,
                indices: &mut mesh.indices,
            };
            ctx.emit_prim(sheet_half);
        } else if op.op_kind == OP_SUBTRACT {
            // Collect earlier matching OP_ADD solids + later overlapping OP_SUBTRACT overrides.
            let list_offset = mesh.cut_lists.len() as u32;
            let mut has_target = false;
            for (i, earlier) in ops.iter().enumerate().take(idx) {
                if earlier.op_kind == OP_ADD
                    && (op.target_material_id == TARGET_ALL
                        || op.target_material_id == earlier.material_id)
                    && aabbs_overlap(aabbs[idx], aabbs[i], pad)
                {
                    mesh.cut_lists.push(i as u32);
                    has_target = true;
                }
            }
            for (k, later) in ops.iter().enumerate().skip(idx + 1) {
                if later.op_kind == OP_SUBTRACT && aabbs_overlap(aabbs[idx], aabbs[k], pad) {
                    mesh.cut_lists.push(k as u32);
                }
            }
            let list_count = mesh.cut_lists.len() as u32 - list_offset;

            // 1. Inverted-winding inner cut wall (only emitted if it overlaps at least one target).
            if has_target {
                let mut ctx = EmitCtx {
                    op,
                    op_index: idx as u32,
                    list_offset,
                    list_count,
                    role: ROLE_SUB_WALL,
                    invert: true,
                    vertices: &mut mesh.vertices,
                    indices: &mut mesh.indices,
                };
                ctx.emit_prim(sheet_half);
            }

            // 2. Outward-winding ghost cutter (only visible when OP_FLAG_HIGHLIGHT is active).
            let mut ghost_ctx = EmitCtx {
                op,
                op_index: idx as u32,
                list_offset: 0,
                list_count: 0,
                role: ROLE_SUB_GHOST,
                invert: false,
                vertices: &mut mesh.vertices,
                indices: &mut mesh.indices,
            };
            ghost_ctx.emit_prim(sheet_half);
        }
    }

    mesh
}

/// Pre-bound draw state for recording a hybrid CSG raster draw inside an active `wgpu::RenderPass`
/// that has a `VIEW_DEPTH_FORMAT` depth attachment.
pub struct PreparedCsgRasterDraw {
    pub opaque_pipeline: Arc<wgpu::RenderPipeline>,
    pub trans_pipeline: Arc<wgpu::RenderPipeline>,
    pub bind_group: wgpu::BindGroup,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
}

impl PreparedCsgRasterDraw {
    pub fn draw(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        if self.index_count == 0 {
            return;
        }
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);

        // Pass 1: opaque solids + watertight inner cut walls (writes depth).
        render_pass.set_pipeline(&self.opaque_pipeline);
        render_pass.draw_indexed(0..self.index_count, 0, 0..1);

        // Pass 2: translucent dielectrics + highlighted subtract ghosts (depth-tested, no write).
        render_pass.set_pipeline(&self.trans_pipeline);
        render_pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

pub struct ShaderCsgRaster {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub opaque_pipeline: Arc<wgpu::RenderPipeline>,
    pub trans_pipeline: Arc<wgpu::RenderPipeline>,
    pub target_format: wgpu::TextureFormat,
}

impl ShaderCsgRaster {
    pub fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let label = "shader_csg_raster";
        let shader_source = Cow::from(include_str!("../../shaders/shader_csg_raster.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                layout_storage(1, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(2, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(3, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let opaque_pipeline = Arc::new(Self::create_pipeline(
            &device,
            &pipeline_layout,
            &shader_module,
            label,
            target_format,
            true,
        ));
        let trans_pipeline = Arc::new(Self::create_pipeline(
            &device,
            &pipeline_layout,
            &shader_module,
            label,
            target_format,
            false,
        ));
        Self {
            device,
            label: label.to_owned(),
            shader_module,
            bind_group_layout,
            pipeline_layout,
            opaque_pipeline,
            trans_pipeline,
            target_format,
        }
    }

    fn create_pipeline(
        device: &wgpu::Device,
        pipeline_layout: &wgpu::PipelineLayout,
        shader_module: &wgpu::ShaderModule,
        label: &str,
        target_format: wgpu::TextureFormat,
        opaque: bool,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!(
                "{label}:pipeline:{}",
                if opaque { "opaque" } else { "trans" }
            )),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(CsgVertex::layout())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: super::VIEW_DEPTH_FORMAT,
                depth_write_enabled: Some(opaque),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: shader_module,
                entry_point: Some(if opaque { "fs_opaque" } else { "fs_translucent" }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn set_target_format(&mut self, target_format: wgpu::TextureFormat) {
        if self.target_format != target_format {
            self.opaque_pipeline = Arc::new(Self::create_pipeline(
                &self.device,
                &self.pipeline_layout,
                &self.shader_module,
                &self.label,
                target_format,
                true,
            ));
            self.trans_pipeline = Arc::new(Self::create_pipeline(
                &self.device,
                &self.pipeline_layout,
                &self.shader_module,
                &self.label,
                target_format,
                false,
            ));
            self.target_format = target_format;
        }
    }

    pub fn write_params(params: &mut GpuBufferBinding<RasterParams>, settings: &CsgRenderSettings) {
        let extent = (settings.bounds_max.x - settings.bounds_min.x)
            .max(settings.bounds_max.y - settings.bounds_min.y)
            .max(settings.bounds_max.z - settings.bounds_min.z)
            .max(1e-6);
        let sheet_half = (extent * 0.0025).max(1e-6);
        let eps = (extent * 2e-5).max(1e-9);
        let bsize = settings.bounds_max - settings.bounds_min;
        let clip_lo = Vector3::new(
            settings.bounds_min.x + settings.clip_min.x.clamp(0.0, 1.0) * bsize.x,
            settings.bounds_min.y + settings.clip_min.y.clamp(0.0, 1.0) * bsize.y,
            settings.bounds_min.z + settings.clip_min.z.clamp(0.0, 1.0) * bsize.z,
        );
        let clip_hi = Vector3::new(
            settings.bounds_min.x + settings.clip_max.x.clamp(0.0, 1.0) * bsize.x,
            settings.bounds_min.y + settings.clip_max.y.clamp(0.0, 1.0) * bsize.y,
            settings.bounds_min.z + settings.clip_max.z.clamp(0.0, 1.0) * bsize.z,
        );
        let tan_half_fov = (0.5 * settings.field_of_view.clamp(0.1, 2.8)).tan();
        let v4 = |x, y, z, w| Vec4f { x, y, z, w };
        params.cpu = RasterParams {
            camera_position: v4(
                settings.camera_position.x,
                settings.camera_position.y,
                settings.camera_position.z,
                0.0,
            ),
            camera_forward: v4(
                settings.camera_forward.x,
                settings.camera_forward.y,
                settings.camera_forward.z,
                0.0,
            ),
            camera_right: v4(
                settings.camera_right.x,
                settings.camera_right.y,
                settings.camera_right.z,
                0.0,
            ),
            camera_up: v4(
                settings.camera_up.x,
                settings.camera_up.y,
                settings.camera_up.z,
                0.0,
            ),
            projection: v4(
                tan_half_fov,
                settings.aspect_ratio.max(1e-3),
                settings.depth_near,
                settings.depth_far,
            ),
            clip_lo: v4(clip_lo.x, clip_lo.y, clip_lo.z, 0.0),
            clip_hi: v4(clip_hi.x, clip_hi.y, clip_hi.z, 0.0),
            counts: [settings.op_count, settings.material_count, 0, 0],
            lighting: v4(settings.opacity.clamp(0.0, 1.0), 0.30, 0.65, 0.35),
            geom: v4(sheet_half, eps, 0.0, 0.0),
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &self,
        params: &GpuBufferBinding<RasterParams>,
        ops_buffer: &wgpu::Buffer,
        materials_buffer: &wgpu::Buffer,
        cut_lists_buffer: &wgpu::Buffer,
        vertex_buffer: &wgpu::Buffer,
        index_buffer: &wgpu::Buffer,
        index_count: u32,
    ) -> PreparedCsgRasterDraw {
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, ops_buffer),
                bind_gpu_buffer(2, materials_buffer),
                bind_gpu_buffer(3, cut_lists_buffer),
            ],
        });
        PreparedCsgRasterDraw {
            opaque_pipeline: Arc::clone(&self.opaque_pipeline),
            trans_pipeline: Arc::clone(&self.trans_pipeline),
            bind_group,
            vertex_buffer: vertex_buffer.clone(),
            index_buffer: index_buffer.clone(),
            index_count,
        }
    }
}
