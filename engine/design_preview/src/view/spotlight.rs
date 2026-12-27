//! What the preview shows while a parameter of the design is being edited: the view that shows it
//! best, with the parts it belongs to solid and the rest faint, and only its own dimension. The
//! camera glides there and, once the edit ends, back to the view it left.

use std::f32::consts::TAU;

use egui::{Rect, lerp};

use super::OrbitCamera;
use crate::{Edited, Features, Note, PreviewDimension, PreviewLabel, Size as _};

/// How long the camera takes, in seconds.
const GLIDE_S: f64 = 0.25;

/// What is drawn as usual and what faint, and which dimensions and labels show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Shown<E> {
    /// The features picked with the focus buttons.
    Focus(Features),
    Edit(E),
}

impl<E: Edited> Shown<E> {
    pub fn dimension(self, dim: &PreviewDimension<E::Size>) -> bool {
        match self {
            Self::Focus(features) => dim.features.intersects(features) && !dim.dimension.is_detail(),
            Self::Edit(editing) => editing.shows(&dim.dimension),
        }
    }

    /// While a parameter is edited, only the name of the layer that it is on.
    pub fn label<N: Note>(self, label: &PreviewLabel<N>) -> bool {
        match self {
            Self::Focus(features) => label.features.intersects(features),
            Self::Edit(editing) => {
                label.annotation.layer_name().is_some_and(|name| editing.layer() == Some(name.layer()))
            }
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
