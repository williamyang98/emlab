//! Photoshop-style composable render layers and [`SceneComposer`].
//!
//! The field layers ([`VolumeLayer`], [`Slice3DLayer`], [`Lobe3DLayer`], [`OverlayLayer`]) as well
//! as [`SceneComposer`] itself implement [`ec_fdtd_3d::FieldRenderShader`], so users can either:
//! - Render layers sequentially via `sim.render(&mut layer1, &target)?; sim.render(&mut layer2, &target)?;`, or
//! - Render an entire reorderable stack in one call via `sim.render(&mut composer, &target)?;`.

pub mod csg_geom;
pub mod gizmo;
pub mod lobe_3d;
pub mod overlay;
pub mod slice_3d;
pub mod volume;
pub mod yee_grid;

pub use csg_geom::CsgGeomLayer;
pub use gizmo::GizmoLayer;
pub use lobe_3d::{Lobe3DLayer, LobeScaleMode};
pub use overlay::OverlayLayer;
pub use slice_3d::Slice3DLayer;
pub use volume::VolumeLayer;
pub use yee_grid::{YeeGridLayer, pack_rgba8};

use gpu_common::memory::TrackedDevice as _;
use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, FdtdResult, FieldRenderShader, MeshReport, TextureSpec,
    grid::FieldData,
};
use gpu_common::{
    GpuStream,
    ndgpuarray::NdGpuArray,
    primitives::{Axis3D, HasAxis3D, Topology3D},
};

/// User-facing field quantity. The layers convert this to a shader-facing [`Topology3D`] plus
/// the shader/buffer that knows how to obtain the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quantity {
    Voltage,
    FaceCurrent,
    EdgeCurrent,
    EpsilonR,
    SigmaK,
    MuR,
}

impl Quantity {
    pub const ALL: [Self; 6] = [
        Self::Voltage,
        Self::FaceCurrent,
        Self::EdgeCurrent,
        Self::EpsilonR,
        Self::SigmaK,
        Self::MuR,
    ];

    pub fn topology(self, axis: Axis3D) -> Topology3D {
        match self {
            Self::Voltage | Self::EdgeCurrent => axis.edge_topology(),
            Self::FaceCurrent => axis.face_topology(),
            Self::EpsilonR | Self::SigmaK | Self::MuR => Topology3D::Cell,
        }
    }

    pub fn uses_axis(self) -> bool {
        !matches!(self, Self::EpsilonR | Self::SigmaK | Self::MuR)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Voltage => "Voltage (E)",
            Self::FaceCurrent => "Face Current (H)",
            Self::EdgeCurrent => "Edge Current (J)",
            Self::EpsilonR => "Permittivity (εr)",
            Self::SigmaK => "Conductivity (σ)",
            Self::MuR => "Permeability (μr)",
        }
    }

    pub fn is_direct(self) -> bool {
        !matches!(self, Self::EdgeCurrent)
    }

    pub fn cell_array(self, data: &FieldData) -> Option<&NdGpuArray<f32, 3>> {
        match self {
            Self::EpsilonR => Some(data.materials.epsilon_r.on_gpu()),
            Self::SigmaK => Some(data.materials.sigma_k.on_gpu()),
            Self::MuR => Some(data.materials.mu_r.on_gpu()),
            _ => None,
        }
    }

    /// Buffer for quantities that can be read directly by a topology shader.
    pub fn direct_data(self, data: &FieldData, axis: Axis3D) -> Option<&NdGpuArray<f32, 3>> {
        match self {
            Self::Voltage => Some(data.voltage.get_axis(axis)),
            Self::FaceCurrent => Some(data.current.get_axis(axis)),
            Self::EpsilonR | Self::SigmaK | Self::MuR => self.cell_array(data),
            Self::EdgeCurrent => None,
        }
    }
}

use crate::{
    camera::Camera3D,
    frame::WorldFrame,
    overlays::{OverlayVisibility, SceneOverlay},
    report::RadiationPattern3D,
    scene_pack::grid_bounds_f32,
    shaders::VIEW_DEPTH_FORMAT,
    ui::theme::ViewportPalette,
};

/// One layer in a [`SceneComposer`] stack.
pub enum SceneLayer {
    Volume(VolumeLayer),
    Slice3D(Slice3DLayer),
    Lobe3D(Lobe3DLayer),
    Overlay(OverlayLayer),
    /// The declared scene, raymarched from its analytical shapes (metres frame only).
    Geometry(CsgGeomLayer),
    /// The meshed scene: the solver's cells, staircased, with PEC sheets (metres frame only).
    Mesh(YeeGridLayer),
    /// Inspector line gizmos, depth-tested against the geometry layers (metres frame only).
    Gizmos(GizmoLayer),
}

impl SceneLayer {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Volume(_) => "3D Volume",
            Self::Slice3D(_) => "2D X-Ray Slice",
            Self::Lobe3D(_) => "3D Radiation Lobe",
            Self::Overlay(_) => "Labels",
            Self::Geometry(_) => "Analytical Geometry",
            Self::Mesh(_) => "Meshed Yee Grid",
            Self::Gizmos(_) => "Inspector Gizmos",
        }
    }

    pub fn visible(&self) -> bool {
        match self {
            Self::Volume(l) => l.visible,
            Self::Slice3D(l) => l.visible,
            Self::Lobe3D(l) => l.visible,
            Self::Overlay(l) => l.visible,
            Self::Geometry(l) => l.visible,
            Self::Mesh(l) => l.visible,
            Self::Gizmos(l) => l.visible,
        }
    }

    pub fn set_visible(&mut self, visible: bool) {
        match self {
            Self::Volume(l) => l.visible = visible,
            Self::Slice3D(l) => l.visible = visible,
            Self::Lobe3D(l) => l.visible = visible,
            Self::Overlay(l) => l.visible = visible,
            Self::Geometry(l) => l.visible = visible,
            Self::Mesh(l) => l.visible = visible,
            Self::Gizmos(l) => l.visible = visible,
        }
    }

    pub fn opacity(&self) -> f32 {
        match self {
            Self::Volume(l) => l.opacity,
            Self::Slice3D(l) => l.opacity,
            Self::Lobe3D(l) => l.opacity,
            Self::Overlay(l) => l.opacity,
            Self::Geometry(l) => l.opacity,
            Self::Mesh(l) => l.opacity,
            Self::Gizmos(l) => l.opacity,
        }
    }

    pub fn set_opacity(&mut self, opacity: f32) {
        let a = opacity.clamp(0.0, 1.0);
        match self {
            Self::Volume(l) => l.opacity = a,
            Self::Slice3D(l) => l.opacity = a,
            Self::Lobe3D(l) => l.opacity = a,
            Self::Overlay(l) => l.opacity = a,
            Self::Geometry(l) => l.opacity = a,
            Self::Mesh(l) => l.opacity = a,
            Self::Gizmos(l) => l.opacity = a,
        }
    }

    pub fn set_camera(&mut self, camera: Camera3D) {
        match self {
            Self::Volume(l) => l.camera = camera,
            Self::Slice3D(l) => l.camera = camera,
            Self::Lobe3D(l) => l.camera = camera,
            Self::Overlay(l) => l.camera = camera,
            Self::Geometry(l) => l.camera = camera,
            Self::Mesh(l) => l.camera = camera,
            Self::Gizmos(l) => l.camera = camera,
        }
    }

    pub fn set_clear_color(&mut self, clear: Option<[f32; 4]>) {
        match self {
            Self::Volume(l) => l.clear_color = clear,
            Self::Slice3D(l) => l.clear_color = clear,
            Self::Lobe3D(l) => l.clear_color = clear,
            Self::Overlay(l) => l.clear_color = clear,
            Self::Geometry(l) => l.clear_color = clear,
            Self::Mesh(l) => l.clear_color = clear,
            Self::Gizmos(_) => {}
        }
    }

    /// Sets where cells sit in the camera's world. The geometry layers are always in metres.
    pub fn set_frame(&mut self, frame: &WorldFrame) {
        match self {
            Self::Volume(l) => l.frame = frame.clone(),
            Self::Slice3D(l) => l.frame = frame.clone(),
            Self::Lobe3D(l) => l.frame = frame.clone(),
            Self::Overlay(l) => l.frame = frame.clone(),
            Self::Gizmos(l) => l.frame = frame.clone(),
            Self::Geometry(_) | Self::Mesh(_) => {}
        }
    }

    pub fn set_sample_count(&mut self, sample_count: u32) {
        let count = sample_count.max(1);
        match self {
            Self::Volume(l) => l.sample_count = count,
            Self::Slice3D(l) => l.sample_count = count,
            Self::Lobe3D(l) => l.sample_count = count,
            Self::Overlay(l) => l.sample_count = count,
            Self::Geometry(l) => l.sample_count = count,
            Self::Mesh(l) => l.sample_count = count,
            Self::Gizmos(l) => l.sample_count = count,
        }
    }

    /// Whether the layer draws against the composer's depth buffer.
    fn uses_depth(&self) -> bool {
        matches!(self, Self::Geometry(_) | Self::Mesh(_) | Self::Gizmos(_))
    }
}

impl FieldRenderShader for SceneLayer {
    /// Renders the layer on its own. The depth-tested layers draw without depth here (gizmos
    /// not at all); [`SceneComposer`] gives them a shared depth buffer.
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
            Self::Geometry(l) => l.encode_render(stream, field_data, target_view, spec),
            Self::Mesh(l) => l.encode_render(stream, field_data, target_view, spec),
            Self::Gizmos(_) => Ok(()),
        }
    }
}

/// Ordered stack of composable [`SceneLayer`]s sharing one [`Camera3D`], [`WorldFrame`], and
/// background color.
///
/// Implements [`FieldRenderShader`], so it can be rendered directly with
/// `sim.render(&mut composer, &target)` (headless or interactive) in painter's order (index `0`
/// at the bottom, last index on top).
pub struct SceneComposer {
    pub camera: Camera3D,
    /// The scene's clear colour, also the volume's zero-field colour. Set by
    /// [`Self::set_viewport`]; a custom value set afterwards is kept.
    pub background: [f32; 4],
    /// Colours of the slice, HUD, overlay and gizmos, synced to every layer before rendering.
    pub viewport: ViewportPalette,
    pub layers: Vec<SceneLayer>,
    /// Where cells sit in the camera's world, shared by every layer. The geometry layers need
    /// [`WorldFrame::Metres`] to line up with the field layers.
    pub frame: WorldFrame,
    /// Multisample anti-aliasing sample count (`1` = off, `4` = 4× MSAA).
    ///
    /// @design(pcb_visualisation#msaa)
    pub sample_count: u32,
    /// Multisampled colour target resolved into `target_view` at the end of `encode_render`.
    msaa_color: Option<(wgpu::TextureView, [u32; 2], wgpu::TextureFormat, u32)>,
    /// Depth shared by the geometry and gizmo layers: `(texture view, size, sample_count)`.
    depth: Option<(wgpu::TextureView, [u32; 2], u32)>,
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
    /// 4. `Labels` (visible, opacity 1.0)
    pub fn default_3d() -> Self {
        Self {
            camera: Camera3D::default(),
            background: ViewportPalette::DARK.background,
            viewport: ViewportPalette::DARK,
            layers: vec![
                SceneLayer::Volume(VolumeLayer::default()),
                SceneLayer::Slice3D(Slice3DLayer::default()),
                SceneLayer::Lobe3D(Lobe3DLayer::default()),
                SceneLayer::Overlay(OverlayLayer::default()),
            ],
            frame: WorldFrame::Cells,
            sample_count: crate::viewport_3d::MSAA_SAMPLES,
            msaa_color: None,
            depth: None,
        }
    }

    /// The 4-layer stack of [`Self::default_3d`] with the scene's geometry under it and the
    /// inspector gizmos over it, for the metres frame:
    /// 1. `Analytical Geometry` (shown by default; draws nothing until a scene is set)
    /// 2. `Meshed Yee Grid` (hidden by default)
    /// 3. to 5. the field layers
    /// 6. `Inspector Gizmos`
    /// 7. `Labels`
    pub fn with_geometry() -> Self {
        let mut composer = Self::default_3d();
        let overlay = composer.layers.pop().expect("default_3d ends with the overlay");
        let geometry = CsgGeomLayer::default();
        let mut mesh = YeeGridLayer::default();
        mesh.visible = false;
        composer.layers.insert(0, SceneLayer::Geometry(geometry));
        composer.layers.insert(1, SceneLayer::Mesh(mesh));
        composer.layers.push(SceneLayer::Gizmos(GizmoLayer::default()));
        composer.layers.push(overlay);
        composer
    }

    /// Frames the grid in the current [`Self::frame`] and centres the slice.
    pub fn fit_camera_to_grid(&mut self, grid_size: Vector3<usize>) {
        self.frame.fit_camera(&mut self.camera, grid_size);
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

    /// Loads the declared scene and its meshing into the geometry layers (`None` clears them).
    /// Its grid must be the one the field data was baked from, so the layers line up.
    pub fn set_geometry(&mut self, geometry: Option<(&ContinuousScene, &DiscreteScene, &MeshReport)>) {
        for layer in &mut self.layers {
            match (layer, geometry) {
                (SceneLayer::Geometry(l), Some((scene, _, report))) => {
                    let (lo, hi) = grid_bounds_f32(report);
                    l.set_scene(scene, lo, hi, false);
                }
                (SceneLayer::Mesh(l), Some((scene, discrete, report))) => {
                    l.set_mesh(scene, discrete, report, false)
                }
                (SceneLayer::Geometry(l), None) => l.clear(),
                (SceneLayer::Mesh(l), None) => l.clear(),
                (SceneLayer::Gizmos(l), None) => l.segments.clear(),
                (SceneLayer::Overlay(o), g) => o.suppress_declared_features = g.is_some(),
                _ => {}
            }
        }
    }

    pub fn set_radiation_pattern(&mut self, pattern: Option<RadiationPattern3D>) {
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

    /// Switches the scene to `viewport`'s colours: its background, and (at the next render) the
    /// slice, HUD, overlay and gizmo colours of every layer. Cheap enough to call every frame;
    /// the interactive viewport calls it with the palette of egui's current theme.
    pub fn set_viewport(&mut self, viewport: &ViewportPalette) {
        if self.viewport != *viewport {
            self.viewport = *viewport;
            self.background = viewport.background;
        }
    }

    /// Syncs the shared camera, colours, sample count and lobe colorbar range across all layers
    /// before rendering.
    fn sync_layers(&mut self, sample_count: u32) {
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
            layer.set_frame(&self.frame);
            layer.set_sample_count(sample_count);
            match layer {
                // The volume fades zero field to the background it is composited over.
                SceneLayer::Volume(l) => l.background = self.background,
                SceneLayer::Slice3D(l) => l.viewport = self.viewport,
                SceneLayer::Overlay(o) => {
                    o.lobe_colorbar = lobe_colorbar;
                    o.viewport = self.viewport;
                }
                SceneLayer::Gizmos(g) => g.viewport = self.viewport,
                SceneLayer::Geometry(l) => l.background = self.background,
                SceneLayer::Mesh(l) => l.background = self.background,
                SceneLayer::Lobe3D(_) => {}
            }
        }
    }

    fn supports_msaa_resolve(format: wgpu::TextureFormat) -> bool {
        matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba8UnormSrgb
                | wgpu::TextureFormat::Bgra8Unorm
                | wgpu::TextureFormat::Bgra8UnormSrgb
                | wgpu::TextureFormat::Rgba16Float
        )
    }

    /// The multisampled colour view for `(size, format, sample_count)`, recreated on resize.
    fn msaa_color_view(
        &mut self,
        device: &wgpu::Device,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> wgpu::TextureView {
        if let Some((view, at, fmt, sc)) = &self.msaa_color
            && *at == size
            && *fmt == format
            && *sc == sample_count
        {
            return view.clone();
        }
        let texture = device.tracked_texture(&wgpu::TextureDescriptor {
            label: Some("scene_composer:msaa_color"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.msaa_color = Some((view.clone(), size, format, sample_count));
        view
    }

    /// The shared depth view for `(size, sample_count)`, recreated when size or sample count
    /// changes.
    fn depth_view(
        &mut self,
        device: &wgpu::Device,
        size: [u32; 2],
        sample_count: u32,
    ) -> wgpu::TextureView {
        if let Some((view, at, sc)) = &self.depth
            && *at == size
            && *sc == sample_count
        {
            return view.clone();
        }
        let texture = device.tracked_texture(&wgpu::TextureDescriptor {
            label: Some("scene_composer:depth"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: VIEW_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth = Some((view.clone(), size, sample_count));
        view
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
        // Clear the colour target once to scene background (and the shared depth, when a
        // depth-tested layer will draw), composite every visible layer on top in painter's order
        // (bottom -> top) using premultiplied alpha, then resolve MSAA into `target_view`.
        let bg = self.background;
        let size = [spec.width.max(1), spec.height.max(1)];
        let samples = if Self::supports_msaa_resolve(spec.format) {
            self.sample_count.max(1)
        } else {
            1
        };
        let msaa_view = (samples > 1)
            .then(|| self.msaa_color_view(stream.device(), size, spec.format, samples));
        let color_view = msaa_view.as_ref().unwrap_or(target_view);
        let needs_depth = self.frame.is_metres()
            && self.layers.iter().any(|l| l.uses_depth() && l.visible());
        let depth = needs_depth.then(|| self.depth_view(stream.device(), size, samples));
        stream.with_encoder(|encoder| {
            let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene_composer:clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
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
                depth_stencil_attachment: depth.as_ref().map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        });

        self.sync_layers(samples);
        let grid_size = field_data.grid_size;
        for layer in &mut self.layers {
            match (layer, &depth) {
                (SceneLayer::Geometry(l), Some(depth)) => {
                    l.encode_with_depth(stream, color_view, depth, spec)
                }
                (SceneLayer::Mesh(l), Some(depth)) => {
                    l.encode_with_depth(stream, color_view, depth, spec)
                }
                (SceneLayer::Gizmos(l), Some(depth)) => {
                    l.encode_with_depth(stream, grid_size, color_view, depth, spec)
                }
                // The geometry is in metres: it cannot line up with a cell-frame stack.
                (SceneLayer::Geometry(_) | SceneLayer::Mesh(_) | SceneLayer::Gizmos(_), None) => {}
                (layer, _) => layer.encode_render(stream, field_data, color_view, spec)?,
            }
        }

        if let Some(msaa) = &msaa_view {
            stream.with_encoder(|encoder| {
                let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("scene_composer:msaa_resolve"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: msaa,
                        resolve_target: Some(target_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Discard,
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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantity_maps_to_shader_topology() {
        let topology = |quantity: Quantity, axis: Axis3D| quantity.topology(axis);

        assert_eq!(topology(Quantity::Voltage, Axis3D::X), Topology3D::EdgeX);
        assert_eq!(topology(Quantity::Voltage, Axis3D::Y), Topology3D::EdgeY);
        assert_eq!(topology(Quantity::Voltage, Axis3D::Z), Topology3D::EdgeZ);
        assert_eq!(topology(Quantity::FaceCurrent, Axis3D::X), Topology3D::FaceX);
        assert_eq!(topology(Quantity::FaceCurrent, Axis3D::Y), Topology3D::FaceY);
        assert_eq!(topology(Quantity::FaceCurrent, Axis3D::Z), Topology3D::FaceZ);
        assert_eq!(topology(Quantity::EdgeCurrent, Axis3D::X), Topology3D::EdgeX);
        assert_eq!(topology(Quantity::EdgeCurrent, Axis3D::Y), Topology3D::EdgeY);
        assert_eq!(topology(Quantity::EdgeCurrent, Axis3D::Z), Topology3D::EdgeZ);
        assert_eq!(topology(Quantity::EpsilonR, Axis3D::Z), Topology3D::Cell);
        assert_eq!(topology(Quantity::SigmaK, Axis3D::X), Topology3D::Cell);
        assert_eq!(topology(Quantity::MuR, Axis3D::Y), Topology3D::Cell);

        assert!(Quantity::Voltage.uses_axis());
        assert!(!Quantity::MuR.uses_axis());
        assert!(!Quantity::EdgeCurrent.is_direct());
        assert!(Quantity::EpsilonR.is_direct());
    }
}
