//! [`RingDrag`]: moving a return via round its ring by hand, as the 3D preview's drag does.

use crate::{RingAngles, ViaConfig};

/// A return via being dragged: its index in the `+` ring (or the only one), whether the pointer
/// holds its `−` mirror image instead, and, when the ring is mirrored, the via that mirrors it
/// (or that it sits on the trace axis, its own mirror image).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RingDrag {
    index: usize,
    pub(crate) on_minus: bool,
    partner: Option<usize>,
    on_axis: bool,
}

impl RingDrag {
    pub(crate) fn start(deg: &[f64], index: usize, on_minus: bool) -> Self {
        let wrap = |a: f64| (a + 180.0).rem_euclid(360.0) - 180.0;
        let a = deg[index];
        Self {
            index,
            on_minus,
            partner: (0..deg.len()).find(|&j| j != index && wrap(deg[j] + a).abs() < 0.75),
            on_axis: wrap(a).abs() < 0.75 || wrap(a - 180.0).abs() < 0.75,
        }
    }

    /// Moves the via to `deg` (and its mirror image), switching the ring to manual placement.
    pub(crate) fn apply(self, config: &mut ViaConfig, deg: f64) -> bool {
        let placed = config.return_via_angles_deg();
        let mirror = !config.is_differential()
            && config.return_vias.as_ref().is_some_and(|r| r.mirror);
        let Some(ring) = &mut config.return_vias else {
            return false;
        };
        if let RingAngles::Auto { .. } = ring.angles {
            let Ok(placed) = placed else {
                return false;
            };
            ring.angles = RingAngles::Explicit(placed);
        }
        let RingAngles::Explicit(angles) = &mut ring.angles else {
            return false;
        };
        let Some(slot) = angles.get(self.index).copied() else {
            return false;
        };
        let mut new = deg.rem_euclid(360.0);
        if mirror && self.on_axis {
            // Its own mirror image: it may only swap sides along the trace axis.
            new = if (new - 180.0).abs() < 90.0 { 180.0 } else { 0.0 };
        }
        if (new - slot.rem_euclid(360.0)).abs() < 1e-9 {
            return false;
        }
        angles[self.index] = new;
        if mirror && let Some(j) = self.partner {
            angles[j] = (360.0 - new).rem_euclid(360.0);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReturnViaRing;

    fn through_ring(angles: RingAngles, mirror: bool) -> ViaConfig {
        ViaConfig {
            return_vias: Some(ReturnViaRing {
                angles,
                mirror,
                ..ReturnViaRing::default()
            }),
            ..ViaConfig::coax_4layer_default()
        }
    }

    fn angles(config: &ViaConfig) -> Vec<f64> {
        match &config.return_vias.as_ref().unwrap().angles {
            RingAngles::Explicit(deg) => deg.clone(),
            RingAngles::Auto { .. } => panic!("still auto"),
        }
    }

    #[test]
    fn dragging_an_auto_via_switches_to_manual_and_moves_its_mirror() {
        let mut config = through_ring(RingAngles::Auto { count: 4 }, true);
        let placed = config.return_via_angles_deg().unwrap();
        let i = placed.iter().position(|&a| a > 0.0 && a < 90.0).unwrap();
        let drag = RingDrag::start(&placed, i, false);
        assert!(drag.partner.is_some() && !drag.on_axis);
        assert!(drag.apply(&mut config, 70.0));
        let deg = angles(&config);
        assert_eq!(deg[i], 70.0);
        assert_eq!(deg[drag.partner.unwrap()], 290.0);
        config.validate().unwrap();

        // Without mirroring only the dragged via moves.
        let mut free = through_ring(RingAngles::Explicit(deg.clone()), false);
        assert!(RingDrag::start(&deg, i, false).apply(&mut free, 60.0));
        let moved = angles(&free);
        assert_eq!(moved[i], 60.0);
        assert_eq!(moved[drag.partner.unwrap()], 290.0);
    }

    #[test]
    fn a_via_on_the_trace_axis_stays_on_it_and_a_bad_spot_is_flagged() {
        let mut config = through_ring(RingAngles::Explicit(vec![90.0, 270.0, 180.0]), true);
        // The via at 180° sits on the entry trace: only it is flagged, and validation fails.
        let problems = config.return_via_problems();
        assert!(problems[0].is_none() && problems[1].is_none());
        assert!(problems[2].as_deref().is_some_and(|p| p.contains("entry trace")), "{problems:?}");
        assert!(config.validate().is_err());

        // Mirrored and its own mirror image, it can only jump to the other end of the axis.
        let drag = RingDrag::start(&angles(&config), 2, false);
        assert!(drag.on_axis);
        assert!(drag.apply(&mut config, 20.0));
        assert_eq!(angles(&config)[2], 0.0);

        // Dragging onto the other via flags the overlap.
        let mut overlap = through_ring(RingAngles::Explicit(vec![90.0, 270.0]), false);
        RingDrag::start(&[90.0, 270.0], 1, false).apply(&mut overlap, 92.0);
        assert!(overlap.return_via_problems()[1].as_deref().is_some_and(|p| p.contains("overlaps")));
    }

    #[test]
    fn dragging_the_minus_ring_moves_the_plus_via_it_mirrors() {
        let mut config = ViaConfig::diff_coax_4layer_default();
        let placed = config.return_via_angles_deg().unwrap();
        let drag = RingDrag::start(&placed, 1, true);
        // The pointer at -80° round the − barrel puts the + via at 80°.
        assert!(drag.apply(&mut config, 80.0));
        assert_eq!(angles(&config)[1], 80.0);
        let pos = config.return_via_positions_rel();
        let n = pos.len() / 2;
        assert!((pos[1].1 + pos[n + 1].1).abs() < 1e-12);
    }

    #[test]
    fn auto_placement_follows_config_changes() {
        let mut config = through_ring(RingAngles::Auto { count: 4 }, true);
        let before = config.return_via_angles_deg().unwrap();
        assert_eq!(before, config.return_via_angles_deg().unwrap());
        // A wider trace narrows the free arcs, so the remembered placement must not be reused.
        config.trace_width = crate::TraceWidth::FixedM(1.2e-3);
        let after = config.return_via_angles_deg().unwrap();
        assert_ne!(before, after);
    }
}
