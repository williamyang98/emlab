//! Shared lightweight 3D viewport primitives reused across `visualiser_ui`, `via_design`, and
//! `pcb_import`:
//!
//! - [`draw_axis_triad`]: clickable spinning X/Y/Z orientation triad overlay that works with any
//!   3D camera (Y-up or Z-up, perspective or orthographic) via its `(right, up, forward)` basis.
//! - [`OrbitCamera3d`]: Z-up perspective orbit/pan/zoom camera with view presets and WebGPU
//!   projection helpers.
//! - [`MsaaBlitPipeline`] and [`MsaaOffscreenTarget`]: 4× MSAA `Rgba8Unorm` + `Depth32Float`
//!   offscreen render target and fullscreen-triangle blit pipeline for `egui_wgpu` paint callbacks.
//!
//! @design(pcb_visualisation#three-3d-viewers)

use cgmath::{Deg, InnerSpace, Matrix4, Point3, Vector3, perspective};
use egui::{Color32, FontId, Pos2, Rect, Response, Stroke, Ui};
use gpu_common::memory::TrackedDevice as _;

use crate::ui::ViewportPalette;

/// Offscreen colour format used by [`MsaaOffscreenTarget`].
pub const MSAA_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Offscreen depth format used by [`MsaaOffscreenTarget`].
pub const MSAA_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// MSAA sample count used by [`MsaaOffscreenTarget`].
pub const MSAA_SAMPLES: u32 = 4;

const BLIT_WGSL: &str = r"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct Out { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: Out;
    o.pos = vec4(p[i], 0.0, 1.0);
    o.uv = vec2(0.5 * (p[i].x + 1.0), 0.5 * (1.0 - p[i].y));
    return o;
}
@fragment fn fs(o: Out) -> @location(0) vec4<f32> { return textureSample(src, smp, o.uv); }
";

/// Signed world axis selectable from [`draw_axis_triad`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriadAxis {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

/// Interaction result from [`draw_axis_triad`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AxisTriadOutcome {
    /// True while the pointer is inside the triad backdrop disk or over an axis ball.
    /// Callers should suppress 3D scene picking / clicking underneath when this is true.
    pub hovered: bool,
    /// Set on the frame the user clicks one of the 6 axis balls.
    pub clicked: Option<TriadAxis>,
}

/// Draws a clickable spinning 3D X/Y/Z axis triad in the top-right corner of `rect`.
///
/// `right`, `up`, and `forward` are the camera's orthonormal world-space basis vectors (where
/// `forward` points from the camera towards the target). Works identically for Y-up, Z-up,
/// perspective, and orthographic cameras.
pub fn draw_axis_triad(
    ui: &mut Ui,
    rect: Rect,
    right: Vector3<f32>,
    up: Vector3<f32>,
    forward: Vector3<f32>,
) -> AxisTriadOutcome {
    let triad_r = 32.0_f32;
    let disk_r = triad_r + 8.0;
    let center = Pos2::new(rect.right() - triad_r - 14.0, rect.top() + triad_r + 14.0);
    let painter = ui.painter_at(rect);

    let pal = ViewportPalette::of_ui(ui);
    // The negative half of an axis stands back
    let faint = |color: Color32| color.lerp_to_gamma(pal.canvas(), 0.35);
    painter.circle_filled(center, disk_r, pal.plate);
    painter.circle_stroke(center, disk_r, Stroke::new(1.0, pal.plate_border));

    struct AxisSpec {
        axis: TriadAxis,
        dir: Vector3<f32>,
        label: &'static str,
        color: Color32,
        positive: bool,
    }

    let axes = [
        AxisSpec {
            axis: TriadAxis::PosX,
            dir: Vector3::unit_x(),
            label: "X",
            color: pal.axis_x,
            positive: true,
        },
        AxisSpec {
            axis: TriadAxis::NegX,
            dir: -Vector3::unit_x(),
            label: "-X",
            color: faint(pal.axis_x),
            positive: false,
        },
        AxisSpec {
            axis: TriadAxis::PosY,
            dir: Vector3::unit_y(),
            label: "Y",
            color: pal.axis_y,
            positive: true,
        },
        AxisSpec {
            axis: TriadAxis::NegY,
            dir: -Vector3::unit_y(),
            label: "-Y",
            color: faint(pal.axis_y),
            positive: false,
        },
        AxisSpec {
            axis: TriadAxis::PosZ,
            dir: Vector3::unit_z(),
            label: "Z",
            color: pal.axis_z,
            positive: true,
        },
        AxisSpec {
            axis: TriadAxis::NegZ,
            dir: -Vector3::unit_z(),
            label: "-Z",
            color: faint(pal.axis_z),
            positive: false,
        },
    ];

    struct ProjAxis {
        axis: TriadAxis,
        tip: Pos2,
        depth: f32,
        label: &'static str,
        color: Color32,
        positive: bool,
    }

    let mut projected: Vec<ProjAxis> = axes
        .into_iter()
        .map(|spec| {
            let sx = spec.dir.dot(right);
            let sy = spec.dir.dot(up);
            // Larger depth = closer to camera (opposite of view forward).
            let depth = -spec.dir.dot(forward);
            let tip = Pos2::new(center.x + sx * triad_r, center.y - sy * triad_r);
            ProjAxis {
                axis: spec.axis,
                tip,
                depth,
                label: spec.label,
                color: spec.color,
                positive: spec.positive,
            }
        })
        .collect();

    // Sort back-to-front so nearer axes paint on top and win click hits.
    projected.sort_by(|a, b| a.depth.total_cmp(&b.depth));

    let pointer_pos = ui.input(|i| i.pointer.hover_pos());
    let primary_clicked = ui.input(|i| i.pointer.primary_clicked());

    let hovered_idx = pointer_pos.and_then(|p| {
        projected
            .iter()
            .enumerate()
            .rev()
            .find(|(_, ax)| {
                let ball_r = if ax.positive { 8.5 } else { 5.5 };
                p.distance(ax.tip) <= ball_r + 3.0
            })
            .map(|(idx, _)| idx)
    });

    let mut clicked = None;
    for (idx, ax) in projected.iter().enumerate() {
        let ball_r = if ax.positive { 8.5 } else { 5.5 };
        let hovered = hovered_idx == Some(idx);
        if ax.positive {
            painter.line_segment([center, ax.tip], Stroke::new(2.0, ax.color));
        } else {
            painter.line_segment(
                [center, ax.tip],
                Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(ax.color.r(), ax.color.g(), ax.color.b(), 110),
                ),
            );
        }
        painter.circle_filled(ax.tip, ball_r, ax.color);
        if hovered {
            painter.circle_stroke(ax.tip, ball_r + 1.5, Stroke::new(1.5, Color32::WHITE));
        }
        if ax.positive || hovered {
            painter.text(
                ax.tip,
                egui::Align2::CENTER_CENTER,
                ax.label,
                FontId::proportional(9.5),
                Color32::WHITE,
            );
        }
        if hovered && primary_clicked {
            clicked = Some(ax.axis);
        }
    }

    let hovered = hovered_idx.is_some() || pointer_pos.is_some_and(|p| p.distance(center) <= disk_r + 2.0);
    AxisTriadOutcome { hovered, clicked }
}

/// Z-up perspective orbit/pan/zoom camera used by PCB and CAD-style 3D previews.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitCamera3d {
    /// Azimuth around `+Z` (radians; `0` looks from `-Y` towards `+Y`).
    pub yaw_rad: f32,
    /// Elevation above the XY plane (radians; `+π/2` looks straight down from `+Z`).
    pub pitch_rad: f32,
    /// Camera distance as a multiple of the scene bounding radius.
    pub distance_factor: f32,
    /// Target offset in centred world coordinates.
    pub pan: [f32; 3],
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
}

impl Default for OrbitCamera3d {
    fn default() -> Self {
        Self {
            yaw_rad: -0.58,
            pitch_rad: 0.62,
            distance_factor: 2.35,
            pan: [0.0; 3],
            fov_deg: 38.0,
        }
    }
}

impl OrbitCamera3d {
    /// Limits of `distance_factor`. The closest shows a trace of a few millimetres on a large board.
    pub const CLOSEST: f32 = 0.05;
    pub const FURTHEST: f32 = 10.0;

    pub fn set_iso(&mut self) {
        self.yaw_rad = -0.58;
        self.pitch_rad = 0.62;
        self.distance_factor = 2.35;
        self.pan = [0.0; 3];
    }

    pub fn set_top(&mut self) {
        self.yaw_rad = 0.0;
        self.pitch_rad = 1.54;
        self.distance_factor = 2.2;
        self.pan = [0.0; 3];
    }

    pub fn set_bottom(&mut self) {
        self.yaw_rad = 0.0;
        self.pitch_rad = -1.54;
        self.distance_factor = 2.2;
        self.pan = [0.0; 3];
    }

    pub fn set_front(&mut self) {
        self.yaw_rad = 0.0;
        self.pitch_rad = 0.06;
        self.distance_factor = 2.3;
        self.pan = [0.0; 3];
    }

    pub fn set_side(&mut self) {
        self.yaw_rad = std::f32::consts::FRAC_PI_2;
        self.pitch_rad = 0.06;
        self.distance_factor = 2.3;
        self.pan = [0.0; 3];
    }

    /// Snaps the camera to look from the given positive or negative world axis towards the origin.
    pub fn snap_to_axis(&mut self, axis: TriadAxis) {
        match axis {
            TriadAxis::PosX => {
                self.yaw_rad = std::f32::consts::FRAC_PI_2;
                self.pitch_rad = 0.02;
            }
            TriadAxis::NegX => {
                self.yaw_rad = -std::f32::consts::FRAC_PI_2;
                self.pitch_rad = 0.02;
            }
            TriadAxis::PosY => {
                self.yaw_rad = std::f32::consts::PI;
                self.pitch_rad = 0.02;
            }
            TriadAxis::NegY => {
                self.yaw_rad = 0.0;
                self.pitch_rad = 0.02;
            }
            TriadAxis::PosZ => {
                self.yaw_rad = 0.0;
                self.pitch_rad = 1.54;
            }
            TriadAxis::NegZ => {
                self.yaw_rad = 0.0;
                self.pitch_rad = -1.54;
            }
        }
        self.pan = [0.0; 3];
    }

    /// Applies mouse orbit (primary drag), pan (secondary/middle drag or Shift+drag), and scroll
    /// zoom from `resp`.
    pub fn handle_input(&mut self, ui: &Ui, resp: &Response, radius_m: f32) {
        if resp.dragged() {
            let d = resp.drag_delta();
            let shift = ui.input(|i| i.modifiers.shift);
            if resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle)
                || shift
            {
                let pan_scale = radius_m * self.distance_factor * 0.002;
                let (sy, cy) = self.yaw_rad.sin_cos();
                let right = [cy, sy, 0.0];
                self.pan[0] -= d.x * pan_scale * right[0];
                self.pan[1] -= d.x * pan_scale * right[1];
                self.pan[2] += d.y * pan_scale;
            } else {
                self.yaw_rad -= d.x * 0.007;
                self.pitch_rad = (self.pitch_rad + d.y * 0.007).clamp(-1.54, 1.54);
            }
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                let factor = (1.0 - scroll * 0.002).clamp(0.6, 1.5);
                self.distance_factor = (self.distance_factor * factor).clamp(Self::CLOSEST, Self::FURTHEST);
            }
        }
    }

    /// Returns `(eye, forward, right, up)` in world coordinates for a scene of `radius_m`.
    pub fn basis(&self, radius_m: f32) -> (Point3<f32>, Vector3<f32>, Vector3<f32>, Vector3<f32>) {
        let dist = radius_m.max(1e-3) * self.distance_factor;
        let (sp, cp) = self.pitch_rad.sin_cos();
        let (sy, cy) = self.yaw_rad.sin_cos();
        let target = Point3::new(self.pan[0], self.pan[1], self.pan[2]);
        let eye = Point3::new(
            target.x + dist * cp * sy,
            target.y - dist * cp * cy,
            target.z + dist * sp,
        );
        let forward = (target - eye).normalize();
        let right = forward.cross(Vector3::unit_z()).normalize();
        let up = right.cross(forward).normalize();
        (eye, forward, right, up)
    }

    /// Returns the `(near, far)` clip planes used by [`Self::view_proj`] for `radius_m`.
    ///
    /// @design(pcb_visualisation#tight-near-plane-translucent-hardware-bias)
    pub fn depth_range(&self, radius_m: f32) -> (f32, f32) {
        let radius = radius_m.max(1e-3);
        let dist = radius * self.distance_factor;
        let near = (dist * 0.05).max(1e-4);
        let far = dist * 8.0 + radius * 4.0;
        (near, far)
    }

    /// Builds a WebGPU (`z` in `[0, 1]`) view-projection matrix for `radius_m` and `aspect`.
    pub fn view_proj(&self, radius_m: f32, aspect: f32) -> Matrix4<f32> {
        let radius = radius_m.max(1e-3);
        let (eye, _, _, _) = self.basis(radius);
        let target = Point3::new(self.pan[0], self.pan[1], self.pan[2]);
        let view = Matrix4::look_at_rh(eye, target, Vector3::unit_z());
        let (near, far) = self.depth_range(radius);
        let proj = gl_to_wgpu_clip() * perspective(Deg(self.fov_deg), aspect, near, far);
        proj * view
    }

    /// Soft key-light direction slightly above and to the right of the camera.
    pub fn key_light_dir(&self) -> [f32; 4] {
        let (sp, cp) = self.pitch_rad.sin_cos();
        [
            cp * (self.yaw_rad + 0.5).sin(),
            -cp * (self.yaw_rad + 0.5).cos(),
            (sp + 0.65).clamp(-1.0, 1.0),
            0.0,
        ]
    }
}

/// Converts OpenGL `[-1, 1]` clip-space Z to WebGPU `[0, 1]` clip-space Z.
pub fn gl_to_wgpu_clip() -> Matrix4<f32> {
    Matrix4::new(
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.5, 0.0, //
        0.0, 0.0, 0.5, 1.0, //
    )
}

/// Fullscreen-triangle blit pipeline and sampler for copying an offscreen [`MsaaOffscreenTarget`]
/// into an `egui_wgpu` render pass.
pub struct MsaaBlitPipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl MsaaBlitPipeline {
    /// Creates the blit pipeline targeting `target_format` (egui's swapchain format).
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat, label: &str) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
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
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            pipeline,
            layout,
            sampler,
        }
    }

    /// Creates a new [`MsaaOffscreenTarget`] of `size` pixels bound to this blit pipeline.
    pub fn create_target(
        &self,
        device: &wgpu::Device,
        size: [u32; 2],
        label: &str,
    ) -> MsaaOffscreenTarget {
        let extent = wgpu::Extent3d {
            width: size[0].max(1),
            height: size[1].max(1),
            depth_or_array_layers: 1,
        };
        let make = |usage, format, samples, suffix| {
            let full_label = format!("{label}:{suffix}");
            device
                .tracked_texture(&wgpu::TextureDescriptor {
                    label: Some(&full_label),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let msaa = make(
            wgpu::TextureUsages::RENDER_ATTACHMENT,
            MSAA_COLOR_FORMAT,
            MSAA_SAMPLES,
            "msaa",
        );
        let depth = make(
            wgpu::TextureUsages::RENDER_ATTACHMENT,
            MSAA_DEPTH_FORMAT,
            MSAA_SAMPLES,
            "depth",
        );
        let resolved = make(
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            MSAA_COLOR_FORMAT,
            1,
            "resolved",
        );
        let blit_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolved),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        MsaaOffscreenTarget {
            size: [extent.width, extent.height],
            msaa,
            depth,
            resolved,
            blit_bind,
        }
    }

    /// Blits `target`'s resolved colour texture into `pass`.
    pub fn blit(&self, pass: &mut wgpu::RenderPass<'_>, target: &MsaaOffscreenTarget) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &target.blit_bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Offscreen 4× MSAA colour + `Depth32Float` target with its resolved texture and blit bind group.
pub struct MsaaOffscreenTarget {
    pub size: [u32; 2],
    pub msaa: wgpu::TextureView,
    pub depth: wgpu::TextureView,
    pub resolved: wgpu::TextureView,
    blit_bind: wgpu::BindGroup,
}
