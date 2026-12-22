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
    report::RadiationPattern3D,
    shaders::shader_radiation_lobe::{LobeUniforms, LobeVertex, ShaderRadiationLobe},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LobeScaleMode {
    /// Radial distance linear in dBi from `floor_db` to `ceil_db`.
    Decibel,
    /// Radial distance proportional to normalized linear power `10^((dBi - d_max)/10)`.
    LinearPower,
}

/// Builds a smooth triangle mesh with averaged seam/pole normals from a `(n_theta × n_phi)`
/// directivity grid. Returns `(vertices, indices, floor_db, ceil_db, d_max)`.
pub(crate) fn build_lobe_mesh(
    pattern: &RadiationPattern3D,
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

            let tris = [[i00, i10, i11], [i00, i11, i01]];
            for [a, b, c] in tris {
                let pa = positions[a];
                let pb = positions[b];
                let pc = positions[c];
                let face_n = (pb - pa).cross(pc - pa);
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

    // Stitch normals across the phi = 0 / 2*pi seam
    for it in 0..nt {
        let a = it * np;
        let b = it * np + (np - 1);
        let avg = normal_accum[a] + normal_accum[b];
        normal_accum[a] = avg;
        normal_accum[b] = avg;
    }

    // Stitch normals at the north (theta = 0) and south (theta = pi) poles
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

    let vertices: Vec<LobeVertex> = (0..(nt * np))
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
    pattern: Option<RadiationPattern3D>,
    mesh_vertices: Vec<LobeVertex>,
    mesh_indices: Vec<u32>,
    floor_db: f64,
    ceil_db: f64,
    peak_dbi: f64,
    mesh_version: u64,
    mesh_dirty: bool,
    last_scale_mode: LobeScaleMode,
    last_dynamic_range_db: f64,
    pub sample_count: u32,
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
            sample_count: 1,
            gpu: None,
        }
    }
}

impl Lobe3DLayer {
    pub fn set_pattern(&mut self, pattern: Option<RadiationPattern3D>) {
        if self.pattern != pattern {
            self.pattern = pattern;
            self.mesh_dirty = true;
            self.rebuild_mesh_if_needed();
        }
    }

    pub fn pattern(&self) -> Option<&RadiationPattern3D> {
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
        let gpu = self.gpu.get_or_insert_with(|| {
            ShaderRadiationLobe::new_with_samples(device.clone(), spec.format, self.sample_count)
        });
        gpu.ensure_target_and_samples(spec.format, self.sample_count);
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

#[cfg(test)]
mod tests {
    use cgmath::Vector4;

    use super::*;

    fn synthetic_dipole_pattern(n_theta: usize, n_phi: usize) -> RadiationPattern3D {
        let mut theta_rad = Vec::with_capacity(n_theta);
        let mut phi_rad = Vec::with_capacity(n_phi);
        let mut directivity_dbi = Vec::with_capacity(n_theta * n_phi);
        for it in 0..n_theta {
            theta_rad.push(std::f64::consts::PI * (it as f64) / ((n_theta - 1) as f64));
        }
        for ip in 0..n_phi {
            phi_rad.push(2.0 * std::f64::consts::PI * (ip as f64) / ((n_phi - 1) as f64));
        }
        for &th in &theta_rad {
            let pat = (th.cos().max(0.0)).powi(2).max(1e-4);
            let dbi = 7.0 + 10.0 * pat.log10();
            for _ in &phi_rad {
                directivity_dbi.push(dbi);
            }
        }
        RadiationPattern3D {
            title: "Synthetic Broadside Lobe".to_owned(),
            freq_hz: 10.0e9,
            n_theta,
            n_phi,
            theta_rad,
            phi_rad,
            directivity_dbi,
            radiated_power_w: 1.0e-3,
            origin: None,
        }
    }

    #[test]
    fn build_lobe_mesh_produces_valid_seam_stitched_geometry() {
        let pat = synthetic_dipole_pattern(19, 37);
        let (verts, indices, floor_db, ceil_db, d_max) =
            build_lobe_mesh(&pat, LobeScaleMode::Decibel, 35.0);
        assert_eq!(verts.len(), 19 * 37);
        assert_eq!(indices.len(), 18 * 36 * 6);
        assert!((d_max - 7.0).abs() < 1e-6);
        assert!((ceil_db - 7.0).abs() < 1e-6);
        assert!((floor_db - (-28.0)).abs() < 1e-6);

        for v in &verts {
            let n_len = (v.normal[0] * v.normal[0]
                + v.normal[1] * v.normal[1]
                + v.normal[2] * v.normal[2])
                .sqrt();
            assert!((n_len - 1.0).abs() < 1e-3, "non-unit normal: {n_len}");
            assert!(v.position.iter().all(|c| c.is_finite()));
        }

        for it in 0..19 {
            let a = verts[it * 37].normal;
            let b = verts[it * 37 + 36].normal;
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn gpu_lobe_shader_pipeline_compiles_and_renders_offscreen() {
        let (device, queue) = pollster::block_on(gpu_common::tests::get_test_harness());

        let pat = synthetic_dipole_pattern(19, 37);
        let (verts, idxs, floor_db, ceil_db, _) =
            build_lobe_mesh(&pat, LobeScaleMode::Decibel, 35.0);

        let mut entry = ShaderRadiationLobe::new(device.clone(), wgpu::TextureFormat::Rgba8Unorm);
        entry.ensure_offscreen_targets(128, 128);
        entry.upload_mesh(&verts, &idxs, 1);

        let eye = Vector3::new(2.2, 1.7, 1.3);
        let forward = (-eye).normalize();
        let right = forward.cross(Vector3::unit_z()).normalize();
        let up = right.cross(forward).normalize();
        let vp = crate::camera::view_proj_from_basis(
            eye,
            forward,
            right,
            up,
            38.0f32.to_radians(),
            1.0,
            0.05..50.0,
        );
        let uniforms = LobeUniforms {
            view_proj: vp.into(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            light_dir: [0.5, 0.5, 0.7, 0.0],
            db_params: [floor_db as f32, ceil_db as f32, 3.0, 1.0],
            light_params: [0.34, 0.72, 0.24, 1.0],
        };
        entry.write_uniforms(&queue, &uniforms);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lobe_test_encoder"),
        });
        entry.encode_offscreen_pass(&mut encoder, wgpu::Color::BLACK);
        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }

    #[test]
    fn volume_basis_projection_matches_raymarcher_ndc() {
        let pos = Vector3::new(40.0, 25.0, 60.0);
        let target = Vector3::new(20.0, 20.0, 15.0);
        let forward = (target - pos).normalize();
        let right = forward.cross(Vector3::unit_y()).normalize();
        let up = right.cross(forward).normalize();
        let fov = 50.0f32.to_radians();
        let aspect = 1.6f32;

        let vp =
            crate::camera::view_proj_from_basis(pos, forward, right, up, fov, aspect, 0.5..500.0);
        let p = Vector3::new(26.0, 17.0, 21.0);
        let clip = vp * Vector4::new(p.x, p.y, p.z, 1.0);
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let ndc_z = clip.z / clip.w;

        let d = p - pos;
        let z_cam = d.dot(forward);
        let tan_half = (0.5 * fov).tan();
        let expected_x = d.dot(right) / (z_cam * aspect * tan_half);
        let expected_y = d.dot(up) / (z_cam * tan_half);

        assert!((ndc_x - expected_x).abs() < 1e-5);
        assert!((ndc_y - expected_y).abs() < 1e-5);
        assert!((0.0..=1.0).contains(&ndc_z));
    }
}
