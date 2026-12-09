//! Composable 3D radiation lobe layer implementing [`ec_fdtd_3d::FieldRenderShader`].
//!
//! Renders a full-sphere `(theta, phi)` far-field directivity grid via
//! [`crate::shaders::shader_radiation_lobe::ShaderRadiationLobe`] into an internal hardware
//! `Depth32Float` offscreen target, then composites onto `target_view` with premultiplied alpha.

use cgmath::{InnerSpace, Matrix4, Vector3};
use ec_fdtd_3d::{FdtdResult, FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::GpuStream;

use crate::{
    camera::Camera3D,
    frame::WorldFrame,
    lobe_viewer::{LobeScaleMode, RadiationPattern3DData, build_lobe_mesh},
    shaders::shader_radiation_lobe::{LobeUniforms, LobeVertex, ShaderRadiationLobe},
};

/// Layer 3: Hardware-depth-buffered 3D far-field radiation lobe implementing [`FieldRenderShader`].
pub struct Lobe3DLayer {
    pub visible: bool,
    pub opacity: f32,
    pub clear_color: Option<[f32; 4]>,
    pub camera: Camera3D,
    /// Where cells sit in the camera's world (synced by [`super::SceneComposer`]).
    pub frame: WorldFrame,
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
    gpu: Option<ShaderRadiationLobe>,
}

impl Default for Lobe3DLayer {
    fn default() -> Self {
        Self {
            visible: true,
            opacity: 0.60,
            clear_color: None,
            camera: Camera3D::default(),
            frame: WorldFrame::Cells,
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
            self.rebuild_mesh_if_needed();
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
            .get_or_insert_with(|| ShaderRadiationLobe::new(device.clone(), spec.format));
        gpu.ensure_target_format(spec.format);
        gpu.ensure_offscreen_targets(spec.width, spec.height);
        gpu.upload_mesh(&self.mesh_vertices, &self.mesh_indices, self.mesh_version);

        let shape = field_data.grid_size;
        // The pattern origin is a cell index; the lobe is sized to the domain in world units
        // (`unit` is 1 in cells).
        let center = self.frame.to_world(match self.pattern.as_ref().and_then(|p| p.origin) {
            Some([ox, oy, oz]) => Vector3::new(ox, oy, oz),
            None => Vector3::new(
                shape.x as f32 * 0.5,
                shape.y as f32 * 0.5,
                shape.z as f32 * 0.5,
            ),
        });
        let (lo, hi) = self.frame.bounds(shape);
        let size = hi - lo;
        let unit = self.frame.cell_scale(shape);
        let ref_dim = (size.x * size.y * size.z).cbrt().max(unit);
        let radius = (self.size_scale * 0.42 * ref_dim).max(1e-3 * unit);

        let (cam_pos, _, _, _) = self.frame.basis(&self.camera, shape);
        let dist = (cam_pos - center).magnitude().max(radius);
        let near = (dist * 0.01).max(0.05 * unit);
        let far = (dist + radius * 4.0).max(near + 10.0 * unit);
        let aspect = (spec.width.max(1) as f32) / (spec.height.max(1) as f32);

        let vp = self.frame.view_proj(&self.camera, shape, aspect, near, far);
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
        gpu.write_uniforms(stream.queue(), &uniforms);

        let load_op = match self.clear_color {
            Some(c) => wgpu::LoadOp::Clear(wgpu::Color {
                r: c[0] as f64,
                g: c[1] as f64,
                b: c[2] as f64,
                a: c[3] as f64,
            }),
            None => wgpu::LoadOp::Load,
        };

        stream.with_encoder(|encoder| {
            gpu.encode_offscreen_pass(encoder, wgpu::Color::TRANSPARENT);
            gpu.encode_blit_pass(encoder, target_view, load_op);
        });
        Ok(())
    }
}
