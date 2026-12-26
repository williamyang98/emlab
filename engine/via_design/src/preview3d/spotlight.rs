//! What the preview shows while a parameter of the design is being edited: the view that shows it
//! best, with the parts it belongs to solid and the rest faint, and only its own dimension. The
//! camera glides there and, once the edit ends, back to the view it left.

use std::f32::consts::TAU;

use egui::{Rect, lerp};

use super::{Features, OrbitCamera, PreviewView};
use crate::preview::{Annotation, Dimension, PreviewDimension};

/// How long the camera takes, in seconds.
const GLIDE_S: f64 = 0.25;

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

impl Editing {
    pub fn view(self) -> PreviewView {
        match self {
            Self::Dielectric { .. } | Self::CopperThickness { .. } | Self::Backdrill => PreviewView::Front,
            _ => PreviewView::Top,
        }
    }

    /// The features it belongs to, of one layer only with [`Self::layer`].
    pub fn features(self) -> Features {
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

    pub fn layer(self) -> Option<usize> {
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

    /// What to fit in the view: enough round the part to see it change. The whole board for a
    /// layer of it.
    pub(super) fn framed(self) -> Features {
        match self {
            Self::Dielectric { .. } | Self::CopperThickness { .. } => Features::ALL,
            Self::TraceWidth { .. } | Self::TraceGap { .. } | Self::PourGap { .. } => Features::SIGNAL,
            Self::Fence => Features::FENCE,
            _ => Features::VIAS,
        }
    }

    /// Small enough to look at from close by, rather than with the rest of its parts.
    pub(super) fn is_close_up(self) -> bool {
        matches!(
            self,
            Self::TraceWidth { .. } | Self::TraceGap { .. } | Self::PourGap { .. } | Self::PadGap { .. }
        )
    }

    /// Whether `dim` is the dimension it changes.
    pub fn shows(self, dim: &Dimension) -> bool {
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

    /// Whether `label` names the layer it is on.
    pub(super) fn shows_label(self, label: &Annotation) -> bool {
        match label {
            Annotation::CopperLayer { layer, .. } | Annotation::Dielectric { layer, .. } => {
                self.layer() == Some(*layer)
            }
            _ => false,
        }
    }
}

/// What is drawn as usual and what faint, and which dimensions and labels show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Shown {
    /// The features picked with the focus buttons.
    Focus(Features),
    Edit(Editing),
}

impl Shown {
    pub fn dimension(self, dim: &PreviewDimension) -> bool {
        match self {
            Self::Focus(features) => dim.features.intersects(features) && !dim.dimension.is_detail(),
            Self::Edit(editing) => editing.shows(&dim.dimension),
        }
    }
}

/// The camera on its way to [`Self::to`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Glide {
    pub from: OrbitCamera,
    /// Where the picture was in the widget, relative to its corner.
    pub from_inner: Rect,
    pub to: OrbitCamera,
    pub started: f64,
    /// How far it is, from 0 to 1, eased.
    pub progress: f32,
}

impl Glide {
    /// The camera at time `now`; exactly [`Self::to`] once it has arrived.
    pub fn at(&mut self, now: f64) -> OrbitCamera {
        let t = ((now - self.started) / GLIDE_S).clamp(0.0, 1.0) as f32;
        self.progress = t * t * (3.0 - 2.0 * t);
        if self.arrived() { self.to } else { blend(&self.from, &self.to, self.progress) }
    }

    pub fn arrived(&self) -> bool {
        self.progress >= 1.0
    }
}

fn blend(a: &OrbitCamera, b: &OrbitCamera, s: f32) -> OrbitCamera {
    // The short way round.
    let turn = (b.yaw - a.yaw + 0.5 * TAU).rem_euclid(TAU) - 0.5 * TAU;
    OrbitCamera {
        yaw: a.yaw + s * turn,
        pitch: lerp(a.pitch..=b.pitch, s),
        zoom: a.zoom * (b.zoom / a.zoom).powf(s),
        target: std::array::from_fn(|k| lerp(a.target[k]..=b.target[k], s)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_camera_turns_the_short_way_and_arrives_exactly() {
        let from = OrbitCamera { yaw: 3.0, pitch: 0.5, zoom: 1.0, target: [0.0; 3] };
        let to = OrbitCamera { yaw: -3.0, pitch: 1.5, zoom: 4.0, target: [0.2, 0.0, 0.0] };
        let mut glide = Glide { from, from_inner: Rect::ZERO, to, started: 10.0, progress: 0.0 };
        assert_eq!(glide.at(10.0), from);
        let half = glide.at(10.0 + 0.5 * GLIDE_S);
        assert!((half.yaw - std::f32::consts::PI).abs() < 1e-4, "{half:?}");
        assert!((half.zoom - 2.0).abs() < 1e-4 && (half.pitch - 1.0).abs() < 1e-4, "{half:?}");
        assert_eq!(glide.at(10.0 + GLIDE_S), to);
        assert!(glide.arrived());
    }
}
