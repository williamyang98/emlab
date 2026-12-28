//! What hatched planes add to the results of a cross-section, which has solid ones.

use electrostatic_2d::{TemParameters, TemResults2d};
use pcb_stackup::StackupLayerKind;
use planar_mom::{HatchEffect, HatchPicturesJob, PlanarHatch, PlanarLayer, PlanarLine, PlanarMode, Strip};

use crate::{HatchAngle, Line2d, PlaneHatch};

fn planar_hatch(hatch: PlaneHatch, thickness_m: f64) -> PlanarHatch {
    PlanarHatch {
        bar_m: hatch.bar_m,
        gap_m: hatch.gap_m,
        is_diagonal: hatch.angle == HatchAngle::Diagonal,
        shift_m: hatch.shift_m,
        thickness_m,
    }
}

impl Line2d {
    /// The line for [`planar_mom`], or `None` if all of its planes are solid. It has the whole board, as the field goes
    /// through a hatched plane to what is behind it.
    pub fn planar(&self) -> Result<Option<PlanarLine>, String> {
        if !self.is_hatched() {
            return Ok(None);
        }
        let layers = self.stackup.layers.iter().enumerate().rev().filter_map(|(i, layer)| {
            if layer.is_plane() {
                let hatched = |hatch| PlanarLayer::HatchedPlane(planar_hatch(hatch, layer.thickness_m));
                return Some(self.hatch_of(i).map_or(PlanarLayer::SolidPlane, hatched));
            }
            match layer.kind {
                StackupLayerKind::Dielectric { .. } => Some(PlanarLayer::Dielectric {
                    thickness_m: layer.thickness_m,
                    epsilon_r: layer.epsilon_r().map_or(1.0, f64::from),
                }),
                // Other signal layers are empty
                _ => (i == self.signal_layer_index).then_some(PlanarLayer::Strips),
            }
        });
        // Floods go on to the ends
        let copper = self.layer_copper(&self.signal_rows(&self.levels()?)?, f64::INFINITY);
        // Halfway up the sides
        let strip = |y_m: [f64; 2], lean: [f64; 2], is_signal| Strip {
            y_m: [y_m[0] + 0.5 * lean[0], y_m[1] - 0.5 * lean[1]],
            is_signal,
        };
        let mut strips: Vec<Strip> =
            copper.iter().map(|piece| strip(piece.x, piece.lean, piece.signal.is_some())).collect();
        strips.sort_by(|a, b| a.y_m[0].total_cmp(&b.y_m[0]));
        let strip_thickness_m = self.stackup.layers[self.signal_layer_index].thickness_m;
        Ok(Some(PlanarLine {
            layers: layers.collect(),
            strips,
            plane_strips_m: self.plane_strips_m().map_or(Vec::new(), Vec::from),
            strip_thickness_m,
            cell_m: None,
            width_m: None,
        }))
    }

    /// Solves the line again to see the charge and the current on its copper from above. `None` if all of its planes are
    /// solid, as nothing changes along the line then.
    pub fn hatch_pictures(&self, mode: PlanarMode) -> Result<Option<HatchPicturesJob>, String> {
        if mode == PlanarMode::Even && !self.is_coupled() {
            return Err("only a pair has an even mode".to_owned());
        }
        Ok(self.planar()?.map(|line| HatchPicturesJob { line, mode }))
    }
}

/// `tem` of a line with solid planes, with what `effect` says the hatches change.
pub fn tem_with_hatches(tem: &TemParameters, effect: &HatchEffect) -> Result<TemParameters, String> {
    let factors = |mode: planar_mom::ModeFactors| [mode.capacitance, mode.inductance];
    let odd = factors(effect.signal);
    match (tem.len(), effect.even) {
        (1, None) => Ok(tem.with_modes_scaled(odd, odd)),
        (2, Some(even)) => Ok(tem.with_modes_scaled(odd, factors(even))),
        _ => Err("the cross-section and the hatched planes must be of the same line: a single trace or a pair".to_owned()),
    }
}

/// `results` of a line with solid planes, with what `effect` says the hatches change. The fields stay those of solid
/// planes, and so does the loss tangent.
pub fn with_hatches(results: TemResults2d, effect: &HatchEffect) -> Result<TemResults2d, String> {
    Ok(TemResults2d {
        tem: tem_with_hatches(&results.tem, effect)?,
        squares_per_m: effect.squares_per_m(results.squares_per_m),
        solve_s: results.solve_s + effect.solve_s,
        ..results
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CoplanarGuard, GuardStitchingVias, LineConfig, LinePreset, TraceEtch};

    #[test]
    fn the_whole_board_and_all_copper_are_there() {
        let hatch = PlaneHatch { shift_m: 0.0, ..PlaneHatch::default() };
        let mut line = Line2d(LineConfig::from_preset(LinePreset::StriplineSingle));
        assert_eq!(line.planar(), Ok(None));
        line.hatch_above = Some(hatch);
        line.coplanar_guard = Some(CoplanarGuard { gap_m: 0.2e-3, guard_width_m: None, stitching: None });
        let planar = line.planar().unwrap().unwrap();
        assert!(planar.validate().is_ok() && planar.is_hatched());
        let last = planar.layers.iter().rposition(|layer| !matches!(layer, PlanarLayer::Dielectric { .. })).unwrap();
        assert!(matches!(planar.layers[last], PlanarLayer::HatchedPlane(_)), "above is last: {:?}", planar.layers);
        assert!(planar.layers.contains(&PlanarLayer::SolidPlane) && planar.layers.contains(&PlanarLayer::Strips));
        let [left, trace, right] = planar.strips[..] else { panic!("{:?}", planar.strips) };
        assert!(trace.is_signal && !left.is_signal && left.y_m[0] == f64::NEG_INFINITY && right.y_m[1] == f64::INFINITY);
        assert!((right.y_m[0] - trace.y_m[1]) >= 0.2e-3 - 1e-12 && trace.y_m[1] == -trace.y_m[0]);
        assert!(planar.plane_strips_m.is_empty());
    }

    /// The vias are linked by ground that starts where the guards do, and that lowers the impedance.
    #[test]
    fn vias_of_guards_add_ground_to_a_hatched_plane() {
        let mut line = Line2d(LineConfig::from_preset(LinePreset::MicrostripSingle));
        line.trace_etch = TraceEtch::AngleDeg(90.0);
        let guard = CoplanarGuard { gap_m: 0.2e-3, guard_width_m: Some(0.5e-3), stitching: None };
        line.coplanar_guard = Some(guard);
        let mut with_vias = line.clone();
        with_vias.coplanar_guard = Some(CoplanarGuard { stitching: Some(GuardStitchingVias::fitting(Some(0.5e-3))), ..guard });
        assert!(line.is_same_in_2d(&with_vias), "nothing changes with solid planes");
        let hatch = Some(PlaneHatch { gap_m: 0.6e-3, ..PlaneHatch::default() });
        (line.hatch_below, with_vias.hatch_below) = (hatch, hatch);
        assert!(!line.is_same_in_2d(&with_vias));
        let planar = with_vias.planar().unwrap().unwrap();
        let [left, _, right] = planar.strips[..] else { panic!("{:?}", planar.strips) };
        let ends = planar.plane_strips_m.iter().flatten().zip(left.y_m.iter().chain(&right.y_m));
        assert!(planar.plane_strips_m.len() == 2 && ends.into_iter().all(|(a, b)| (a - b).abs() < 1e-12), "{planar:?}");
        let [without, with] = [&line, &with_vias].map(|line| line.solve().unwrap().modes().single.unwrap().z0_ohms);
        assert!(with < 0.998 * without, "{with} and {without}");
        // How far they are apart doesn't matter in 2D
        let mut sparse = with_vias.clone();
        sparse.coplanar_guard.as_mut().unwrap().stitching.as_mut().unwrap().pitch_m *= 2.0;
        assert!(sparse.is_same_in_2d(&with_vias));
    }

    /// Architecture, rule 3: a shortcut only combines public steps.
    #[test]
    fn the_steps_by_hand_give_the_same_as_solve() {
        for preset in [LinePreset::MicrostripSingle, LinePreset::MicrostripDifferential] {
            let solid = Line2d(LineConfig::from_preset(preset));
            let line = Line2d(LineConfig { hatch_below: Some(PlaneHatch::default()), ..solid.0.clone() });
            let effect = line.planar().unwrap().unwrap().hatch_effect().unwrap();
            let by_hand = with_hatches(solid.solve().unwrap(), &effect).unwrap();
            let solved = line.solve().unwrap();
            assert_eq!(by_hand.modes(), solved.modes());
            assert_eq!(by_hand.squares_per_m, solved.squares_per_m);

            // Another board from above goes in instead of the one of the line
            let finer = PlanarLine { cell_m: Some(0.02e-3), ..line.planar().unwrap().unwrap() };
            let finer = line.prepare_with(line.mesh().unwrap(), Some(finer)).unwrap().run().unwrap();
            assert_ne!(finer.modes(), solved.modes());
            let no_hatch = line.prepare_with(line.mesh().unwrap(), None).unwrap().run().unwrap();
            assert_eq!(no_hatch.modes(), solid.solve().unwrap().modes());
        }
        let hatch_below = Some(PlaneHatch::default());
        let [single, pair] = [LinePreset::MicrostripSingle, LinePreset::MicrostripDifferential]
            .map(|preset| Line2d(LineConfig { hatch_below, ..LineConfig::from_preset(preset) }));
        let mixed = pair.prepare_with(pair.mesh().unwrap(), single.planar().unwrap()).unwrap().run();
        assert!(mixed.is_err_and(|e| e.to_string().contains("same line")));
    }

    #[test]
    fn a_hatched_line_has_pictures_from_above() {
        let mut line = Line2d(LineConfig::from_preset(LinePreset::MicrostripSingle));
        assert_eq!(line.hatch_pictures(PlanarMode::Signal), Ok(None));
        assert!(line.hatch_pictures(PlanarMode::Even).is_err());
        let solid = line.solve().unwrap().modes().single.unwrap();
        line.hatch_below = Some(PlaneHatch::default());
        let hatched = line.solve().unwrap().modes().single.unwrap();
        let factors = line.hatch_pictures(PlanarMode::Signal).unwrap().unwrap().execute().unwrap().factors();
        assert!((solid.z0_ohms * factors.impedance() / hatched.z0_ohms - 1.0).abs() < 1e-5);
    }

    /// Hatches change what comes out, but not the picture of the cross-section.
    #[test]
    fn a_hatch_raises_the_impedance_of_every_mode() {
        for preset in [LinePreset::MicrostripSingle, LinePreset::MicrostripDifferential, LinePreset::StriplineSingle] {
            let mut line = Line2d(LineConfig::from_preset(preset));
            let solid = line.solve().unwrap();
            line.hatch_below = Some(PlaneHatch::default());
            let hatched = line.solve().unwrap();
            let [a, b] = [&solid, &hatched].map(TemResults2d::modes);
            for (a, b) in [(a.single, b.single), (a.odd, b.odd), (a.even, b.even)] {
                let Some((a, b)) = a.zip(b) else { continue };
                assert!(b.z0_ohms > a.z0_ohms && b.z0_ohms < 1.2 * a.z0_ohms, "{preset:?}: {a:?}, {b:?}");
            }
            assert_eq!(solid.solutions[0].1.voltages(), hatched.solutions[0].1.voltages());
            let [smooth, barred] = [&solid, &hatched].map(|results| results.squares_per_m.unwrap());
            assert!(1.02 * smooth < barred && barred < 1.4 * smooth, "{preset:?}: {smooth} and {barred} squares");
            // The product of both gives the speed of the wave, so they have to go together
            let (c, l) = (hatched.tem.capacitance.get(0, 0), hatched.tem.inductance(0, 0));
            if let Some(single) = b.single {
                assert!((l / c - single.z0_ohms.powi(2)).abs() < 1e-6 * l / c, "{single:?}");
            }
        }
    }
}
