//! [`Via3dPreview`]: the 3D preview of a via design, which draws [`ViaConfig::preview`] with a [`DesignPreview3d`].
//!
//! [`Via3dPreview::edit`] also lets the return vias be dragged round their ring.
//!
//! Call [`install`] once with egui's render state before showing a preview.

use std::ops::{Deref, DerefMut};

use cgmath::Vector3;
use design_preview::{DesignKind, ZStretch, view::Handle};
use egui::{Pos2, Ui, Vec2};
use pcb_stackup::LengthUnit;

pub use design_preview::{
    Edited, Features, PreviewView,
    view::{DesignPreview3d, OrbitCamera, PreviewSettings, forget, install, render_count},
};

use crate::{Annotation, Dimension, FeedEnd, Part, ViaConfig, ViaPreview, ring_drag::RingDrag};

/// What a preview of a via is made of.
pub struct ViaKind;

impl DesignKind for ViaKind {
    type Part = Part;
    type Size = Dimension;
    type Note = Annotation;
    type Edited = Editing;

    const VIEWS: &'static [PreviewView] = &[PreviewView::Iso, PreviewView::Top, PreviewView::Front, PreviewView::Side];
    const FOCUSES: &'static [(Features, &'static str)] = &[
        (Features::ALL, "All"),
        (Features::SIGNAL, "Signal"),
        (Features::GROUND, "Ground"),
        (Features::VIAS, "Vias"),
        (Features::FENCE, "Fence"),
    ];
}

/// The parameter being edited. A `layer` is its index in the stackup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Editing {
    /// A dielectric's height or constant.
    Dielectric { layer: usize },
    CopperThickness { layer: usize },
    TraceWidth { layer: usize },
    /// Between the traces of a pair.
    TraceGap { layer: usize },
    /// From the traces to the pour.
    PourGap { layer: usize },
    /// From the via's copper on a layer to the ground there.
    PadGap { layer: usize },
    ViaPitch,
    DrillDiameter,
    PadDiameter,
    AntipadDiameter,
    LayerAntipad { layer: usize },
    LayerPad { layer: usize },
    /// The stubs and backdrills.
    Backdrill,
    RingDistance,
    ReturnViaDiameter,
    /// The return vias' other settings.
    ReturnVias,
    Fence,
}

impl Edited for Editing {
    type Size = Dimension;

    fn view(self) -> PreviewView {
        match self {
            Self::Dielectric { .. } | Self::CopperThickness { .. } | Self::Backdrill => PreviewView::Front,
            _ => PreviewView::Top,
        }
    }

    fn features(self) -> Features {
        match self {
            Self::Dielectric { .. }
            | Self::CopperThickness { .. }
            | Self::PourGap { .. }
            | Self::PadGap { .. }
            | Self::LayerAntipad { .. }
            | Self::LayerPad { .. } => Features::ALL,
            Self::TraceWidth { .. } | Self::TraceGap { .. } => Features::SIGNAL,
            Self::ViaPitch
            | Self::DrillDiameter
            | Self::PadDiameter
            | Self::AntipadDiameter
            | Self::Backdrill => Features::SIGNAL_VIA,
            Self::RingDistance | Self::ReturnViaDiameter | Self::ReturnVias => Features::RETURN_VIAS,
            Self::Fence => Features::FENCE,
        }
    }

    fn layer(self) -> Option<usize> {
        match self {
            Self::Dielectric { layer }
            | Self::CopperThickness { layer }
            | Self::TraceWidth { layer }
            | Self::TraceGap { layer }
            | Self::PourGap { layer }
            | Self::PadGap { layer }
            | Self::LayerAntipad { layer }
            | Self::LayerPad { layer } => Some(layer),
            _ => None,
        }
    }

    /// The whole board for a layer of it.
    fn framed(self) -> Features {
        match self {
            Self::Dielectric { .. } | Self::CopperThickness { .. } => Features::ALL,
            Self::TraceWidth { .. } | Self::TraceGap { .. } | Self::PourGap { .. } => Features::SIGNAL,
            Self::Fence => Features::FENCE,
            _ => Features::VIAS,
        }
    }

    fn is_close_up(self) -> bool {
        matches!(
            self,
            Self::TraceWidth { .. } | Self::TraceGap { .. } | Self::PourGap { .. } | Self::PadGap { .. }
        )
    }

    fn shows(self, dim: &Dimension) -> bool {
        match self {
            Self::Dielectric { layer } => *dim == Dimension::DielectricHeight { layer },
            Self::CopperThickness { layer } => *dim == Dimension::CopperThickness { layer },
            Self::TraceWidth { layer } => {
                matches!(dim, Dimension::TraceWidth { layer: l, .. } if *l == layer)
            }
            Self::TraceGap { layer } => *dim == Dimension::TraceGap { layer },
            Self::PourGap { layer } => *dim == Dimension::PourGap { layer },
            Self::PadGap { layer } => *dim == Dimension::PadGap { layer },
            Self::LayerAntipad { layer } => *dim == Dimension::LayerAntipad { layer },
            Self::LayerPad { layer } => *dim == Dimension::LayerPad { layer },
            Self::ViaPitch => *dim == Dimension::ViaPitch,
            Self::DrillDiameter => *dim == Dimension::BarrelDiameter,
            Self::PadDiameter => *dim == Dimension::PadDiameter,
            Self::AntipadDiameter => *dim == Dimension::AntipadDiameter,
            Self::Backdrill => {
                matches!(dim, Dimension::StubLength { .. } | Dimension::BackdrillDepth { .. })
            }
            Self::RingDistance | Self::ReturnVias => *dim == Dimension::RingDiameter,
            Self::ReturnViaDiameter => *dim == Dimension::ReturnViaDiameter,
            Self::Fence => *dim == Dimension::FencePitch,
        }
    }
}

/// The design last drawn, with the trace widths in use (a 2D solve landing changes them).
type DesignKey = (ViaConfig, [Option<f64>; 2]);

/// A 3D preview of a via design. The camera, settings and the rest are those of the [`DesignPreview3d`] in it.
#[derive(Default)]
pub struct Via3dPreview {
    view: DesignPreview3d<ViaKind>,
    design: Option<DesignKey>,
    /// The return via being dragged.
    drag: Option<RingDrag>,
}

impl Deref for Via3dPreview {
    type Target = DesignPreview3d<ViaKind>;

    fn deref(&self) -> &Self::Target {
        &self.view
    }
}

impl DerefMut for Via3dPreview {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.view
    }
}

impl Via3dPreview {
    pub fn new() -> Self {
        Self::default()
    }

    /// See [`DesignPreview3d::thumbnail`].
    pub fn thumbnail() -> Self {
        Self { view: DesignPreview3d::thumbnail(), ..Self::default() }
    }

    /// The circles the return vias sit on, one per barrel, as points on the screen: those the last
    /// frame drew.
    pub fn drawn_rings(&self) -> &[Vec<Pos2>] {
        self.view.drawn_outlines()
    }

    /// Whether a return via is being dragged.
    pub fn is_dragging_via(&self) -> bool {
        self.view.is_dragging()
    }

    /// Draws `config` from now on. Cheap when nothing changed.
    pub fn set_config(&mut self, config: &ViaConfig) {
        let widths = [FeedEnd::Entry, FeedEnd::Exit].map(|end| config.trace_width_at(end).ok());
        let key = (config.clone(), widths);
        if self.design.as_ref() != Some(&key) {
            self.view.set_preview(config.preview(Some(ZStretch::default())));
            self.design = Some(key);
        }
    }

    /// Shows the preview `size` big, without editing: drag to orbit, scroll to zoom,
    /// double-click for the isometric view again.
    pub fn show(&mut self, ui: &mut Ui, size: Vec2, unit: LengthUnit) -> egui::Response {
        self.view.set_handles(Vec::new());
        self.view.show(ui, size, unit).0
    }

    /// [`Self::show`] for `config`, whose return vias can also be dragged round their ring.
    /// Returns whether `config` changed.
    pub fn edit(&mut self, ui: &mut Ui, config: &mut ViaConfig, size: Vec2, unit: LengthUnit) -> (egui::Response, bool) {
        self.set_config(config);
        self.view.set_handles(self.view.preview().map_or_else(|_| Vec::new(), |preview| ring_tops(config, preview)));
        let (response, dragged) = self.view.show(ui, size, unit);
        let Some(dragged) = dragged else {
            self.drag = self.drag.filter(|_| self.view.is_dragging());
            return (response, false);
        };
        let Some(drag) = self.drag.or_else(|| start_drag(config, dragged.handle)) else {
            return (response, false);
        };
        self.drag = Some(drag);
        let barrels = config.barrel_centres();
        let (cx, cy) = barrels[usize::from(drag.on_minus).min(barrels.len() - 1)];
        let mut deg = (dragged.to.y - cy).atan2(dragged.to.x - cx).to_degrees();
        if drag.on_minus {
            deg = -deg;
        }
        let changed = drag.apply(config, (deg * 2.0).round() / 2.0);
        if changed {
            self.set_config(config);
        }
        (response, changed)
    }
}

/// Takes hold of the return via `index`, counted on through the rings of both barrels.
fn start_drag(config: &ViaConfig, index: usize) -> Option<RingDrag> {
    let deg = config.return_via_angles_deg().ok().filter(|deg| !deg.is_empty())?;
    let on_minus = config.is_differential() && index >= deg.len();
    Some(RingDrag::start(&deg, index % deg.len(), on_minus))
}

/// Each return via's top centre, drawn, and its half width.
fn ring_tops(config: &ViaConfig, preview: &ViaPreview) -> Vec<Handle> {
    let (Some(spans), Some((a, _))) = (config.layer_z_spans(), config.return_via_span_indices()) else {
        return Vec::new();
    };
    let z = preview.z_map.map(spans[a].1);
    let reach_m = config.return_vias.via.half_width_m();
    let vias = config.return_via_positions().into_iter();
    vias.map(|(x, y)| Handle { at: Vector3::new(x, y, z), reach_m }).collect()
}

#[cfg(test)]
mod tests {
    use cgmath::InnerSpace as _;
    use design_preview::view::mesh::build_mesh;
    use pcb_stackup::PcbTheme;

    use super::*;

    #[test]
    fn every_preset_meshes_inside_the_unit_sphere_with_its_cuts() {
        for (name, cfg) in ViaConfig::presets() {
            let preview = cfg.preview(Some(ZStretch::default())).unwrap();
            let mesh = build_mesh(&preview, PcbTheme::default());
            assert!(!mesh.vertices.is_empty(), "{name}");
            assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()), "{name}");
            assert!(
                mesh.vertices.iter().all(|v| Vector3::from(v.position).magnitude() <= 1.0 + 1e-3),
                "{name}: outside the unit sphere"
            );
            // One see-through range per dielectric, plane and pour, so the via shows through them,
            // and every cut list names a real cut.
            let sheets = preview
                .parts(|p| matches!(p, Part::Dielectric { .. } | Part::Plane { .. } | Part::Pour { .. }))
                .count();
            assert_eq!(mesh.translucent.len(), sheets, "{name}");
            assert!(mesh.cut_lists.iter().all(|&c| (c as usize) < mesh.cuts.len()), "{name}");
            // The planes have their antipads to cut.
            assert!(mesh.vertices.iter().any(|v| v.cuts[1] > 0), "{name}");
        }
    }
}
