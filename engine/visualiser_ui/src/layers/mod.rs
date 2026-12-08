//! Photoshop-style composable render layers and [`SceneComposer`].
//!
//! Every layer ([`VolumeLayer`], [`Slice3DLayer`], [`Lobe3DLayer`], [`OverlayLayer`]) as well as
//! [`SceneComposer`] itself implements [`ec_fdtd_3d::FieldRenderShader`], so users can either:
//! - Render layers sequentially via `sim.render(&mut layer1, &target)?; sim.render(&mut layer2, &target)?;`, or
//! - Render an entire reorderable stack in one call via `sim.render(&mut composer, &target)?;`.

pub mod csg_geom;
pub mod lobe_3d;
pub mod overlay;
pub mod slice_3d;
pub mod volume;
pub mod yee_grid;

pub use csg_geom::CsgGeomLayer;
pub use lobe_3d::Lobe3DLayer;
pub use overlay::OverlayLayer;
pub use slice_3d::Slice3DLayer;
pub use volume::VolumeLayer;
pub use yee_grid::{YeeGridLayer, pack_rgba8};

use cgmath::Vector3;
use ec_fdtd_3d::{FdtdResult, FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::GpuStream;

use crate::{
    camera::Camera3D,
    lobe_viewer::RadiationPattern3DData,
    overlays::{OverlayVisibility, SceneOverlay},
};

/// One layer in a [`SceneComposer`] stack.
pub enum SceneLayer {
    Volume(VolumeLayer),
    Slice3D(Slice3DLayer),
    Lobe3D(Lobe3DLayer),
    Overlay(OverlayLayer),
}

impl SceneLayer {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Volume(_) => "3D Volume",
            Self::Slice3D(_) => "2D X-Ray Slice",
            Self::Lobe3D(_) => "3D Radiation Lobe",
            Self::Overlay(_) => "Geometry & Labels",
        }
    }

    pub fn visible(&self) -> bool {
        match self {
            Self::Volume(l) => l.visible,
            Self::Slice3D(l) => l.visible,
            Self::Lobe3D(l) => l.visible,
            Self::Overlay(l) => l.visible,
        }
    }

    pub fn set_visible(&mut self, visible: bool) {
        match self {
            Self::Volume(l) => l.visible = visible,
            Self::Slice3D(l) => l.visible = visible,
            Self::Lobe3D(l) => l.visible = visible,
            Self::Overlay(l) => l.visible = visible,
        }
    }

    pub fn opacity(&self) -> f32 {
        match self {
            Self::Volume(l) => l.opacity,
            Self::Slice3D(l) => l.opacity,
            Self::Lobe3D(l) => l.opacity,
            Self::Overlay(l) => l.opacity,
        }
    }

    pub fn set_opacity(&mut self, opacity: f32) {
        let a = opacity.clamp(0.0, 1.0);
        match self {
            Self::Volume(l) => l.opacity = a,
            Self::Slice3D(l) => l.opacity = a,
            Self::Lobe3D(l) => l.opacity = a,
            Self::Overlay(l) => l.opacity = a,
        }
    }

    pub fn set_camera(&mut self, camera: Camera3D) {
        match self {
            Self::Volume(l) => l.camera = camera,
            Self::Slice3D(l) => l.camera = camera,
            Self::Lobe3D(l) => l.camera = camera,
            Self::Overlay(l) => l.camera = camera,
        }
    }

    pub fn set_clear_color(&mut self, clear: Option<[f32; 4]>) {
        match self {
            Self::Volume(l) => l.clear_color = clear,
            Self::Slice3D(l) => l.clear_color = clear,
            Self::Lobe3D(l) => l.clear_color = clear,
            Self::Overlay(l) => l.clear_color = clear,
        }
    }
}

impl FieldRenderShader for SceneLayer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        match self {
            Self::Volume(l) => l.encode_render(stream, field_data, target_view, spec),
            Self::Slice3D(l) => l.encode_render(stream, field_data, target_view, spec),
            Self::Lobe3D(l) => l.encode_render(stream, field_data, target_view, spec),
            Self::Overlay(l) => l.encode_render(stream, field_data, target_view, spec),
        }
    }
}

/// Ordered stack of composable [`SceneLayer`]s sharing one [`Camera3D`] and background color.
///
/// Implements [`FieldRenderShader`], so it can be rendered directly with
/// `sim.render(&mut composer, &target)` (headless or interactive) in painter's order (index `0`
/// at the bottom, last index on top).
pub struct SceneComposer {
    pub camera: Camera3D,
    pub background: [f32; 4],
    pub layers: Vec<SceneLayer>,
}

impl Default for SceneComposer {
    fn default() -> Self {
        Self::default_3d()
    }
}

impl SceneComposer {
    /// Standard 4-layer 3D scene stack:
    /// 1. `3D Volume` (visible, opacity 1.0)
    /// 2. `2D X-Ray Slice` (hidden by default, opacity 0.75)
    /// 3. `3D Radiation Lobe` (visible when pattern available, opacity 0.60)
    /// 4. `Geometry & Labels` (visible, opacity 1.0)
    pub fn default_3d() -> Self {
        Self {
            camera: Camera3D::default(),
            background: [0.02, 0.03, 0.06, 1.0],
            layers: vec![
                SceneLayer::Volume(VolumeLayer::default()),
                SceneLayer::Slice3D(Slice3DLayer::default()),
                SceneLayer::Lobe3D(Lobe3DLayer::default()),
                SceneLayer::Overlay(OverlayLayer::default()),
            ],
        }
    }

    pub fn fit_camera_to_grid(&mut self, grid_size: Vector3<usize>) {
        self.camera.fit_in_place(grid_size);
        for layer in &mut self.layers {
            if let SceneLayer::Slice3D(s) = layer {
                s.slice_index = grid_size.z / 2;
            }
        }
    }

    pub fn set_suggested_z_slice(&mut self, z: usize) {
        for layer in &mut self.layers {
            if let SceneLayer::Slice3D(s) = layer {
                s.slice_index = z;
            }
        }
    }

    pub fn set_scene_overlay(
        &mut self,
        overlay: Option<SceneOverlay>,
        visibility: OverlayVisibility,
    ) {
        for layer in &mut self.layers {
            if let SceneLayer::Overlay(o) = layer {
                o.scene_overlay = overlay.clone();
                o.visibility = visibility;
            }
        }
    }

    pub fn set_radiation_pattern(&mut self, pattern: Option<RadiationPattern3DData>) {
        for layer in &mut self.layers {
            if let SceneLayer::Lobe3D(l) = layer {
                l.set_pattern(pattern.clone());
            }
        }
    }

    /// Moves layer `idx` one slot higher (drawn later / closer to top).
    pub fn move_layer_up(&mut self, idx: usize) -> Option<usize> {
        if idx + 1 < self.layers.len() {
            self.layers.swap(idx, idx + 1);
            Some(idx + 1)
        } else {
            None
        }
    }

    /// Moves layer `idx` one slot lower (drawn earlier / closer to background).
    pub fn move_layer_down(&mut self, idx: usize) -> Option<usize> {
        if idx > 0 && idx < self.layers.len() {
            self.layers.swap(idx, idx - 1);
            Some(idx - 1)
        } else {
            None
        }
    }

    /// Syncs the shared camera and lobe colorbar range across all layers before rendering.
    fn sync_layers(&mut self) {
        let mut lobe_colorbar = None;
        for layer in &self.layers {
            if let SceneLayer::Lobe3D(l) = layer
                && l.visible
                && l.opacity > 1e-3
                && l.has_pattern()
            {
                lobe_colorbar = l.colorbar_range();
            }
        }
        for layer in &mut self.layers {
            layer.set_camera(self.camera);
            layer.set_clear_color(None);
            if let SceneLayer::Overlay(o) = layer {
                o.lobe_colorbar = lobe_colorbar;
            }
        }
    }
}

impl FieldRenderShader for SceneComposer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        // Clear target_view once to scene background, then composite every visible layer on top
        // in painter's order (bottom -> top) using premultiplied alpha.
        let bg = self.background;
        stream.with_encoder(|encoder| {
            let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene_composer:clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg[0] as f64,
                            g: bg[1] as f64,
                            b: bg[2] as f64,
                            a: bg[3] as f64,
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

        self.sync_layers();
        for layer in &mut self.layers {
            layer.encode_render(stream, field_data, target_view, spec)?;
        }
        Ok(())
    }
}
