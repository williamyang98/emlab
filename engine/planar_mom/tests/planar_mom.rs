//! The planar solver, against what is known exactly, a formula, and a solver that works another way.

use planar_mom::{HatchEffect, PlanarHatch, PlanarLayer, PlanarLine, Strip};
use rf_math::C0_SI;

const MM: f64 = 1e-3;
const H: f64 = 0.2 * MM;
const COPPER: f64 = 0.035 * MM;

fn core(epsilon_r: f64) -> PlanarLayer {
    PlanarLayer::Dielectric { thickness_m: H, epsilon_r }
}

fn hatch(bar_mm: f64, gap_mm: f64, is_diagonal: bool, shift_mm: f64) -> PlanarLayer {
    let [bar_m, gap_m, shift_m] = [bar_mm, gap_mm, shift_mm].map(|mm| mm * MM);
    PlanarLayer::HatchedPlane(PlanarHatch { bar_m, gap_m, is_diagonal, shift_m, thickness_m: COPPER })
}

fn strip(from_mm: f64, to_mm: f64, is_signal: bool) -> Strip {
    Strip { y_m: [from_mm * MM, to_mm * MM], is_signal }
}

fn single(width_mm: f64) -> Vec<Strip> {
    vec![strip(-0.5 * width_mm, 0.5 * width_mm, true)]
}

fn pair(width_mm: f64, gap_mm: f64) -> Vec<Strip> {
    let (inner, outer) = (0.5 * gap_mm, 0.5 * gap_mm + width_mm);
    vec![strip(-outer, -inner, true), strip(inner, outer, true)]
}

fn microstrip(plane: PlanarLayer, epsilon_r: f64, strips: Vec<Strip>) -> PlanarLine {
    PlanarLine { layers: vec![plane, core(epsilon_r), PlanarLayer::Strips], strips, plane_strips_m: vec![], strip_thickness_m: COPPER, cell_m: None, width_m: None }
}

fn stripline(below: PlanarLayer, above: PlanarLayer, strips: Vec<Strip>) -> PlanarLine {
    let layers = vec![below, core(4.4), PlanarLayer::Strips, core(4.4), above];
    PlanarLine { layers, strips, plane_strips_m: vec![], strip_thickness_m: COPPER, cell_m: None, width_m: None }
}

fn effect(line: &PlanarLine) -> HatchEffect {
    let effect = line.hatch_effect().unwrap();
    println!("{:.0} ms, {effect:?}", 1e3 * effect.solve_s);
    effect
}

fn is_near(a: f64, b: f64, tolerance: f64) -> bool {
    (a / b - 1.0).abs() <= tolerance
}

/// The two come from different solves, and only agree if both are right.
#[test]
fn waves_go_at_the_speed_of_light_without_a_dielectric() {
    let lines = [
        microstrip(PlanarLayer::SolidPlane, 1.0, single(0.36)),
        microstrip(PlanarLayer::SolidPlane, 1.0, pair(0.25, 0.2)),
        // Its gaps end at guards, of which one side is a flood
        microstrip(PlanarLayer::SolidPlane, 1.0, vec![
            strip(-0.8, -0.35, false),
            strip(-0.15, 0.15, true),
            strip(0.35, f64::INFINITY, false),
        ]),
    ];
    for line in lines {
        let matrices = line.matrices().unwrap();
        let count = matrices.capacitance.len();
        for i in 0..count {
            for j in 0..count {
                let product: f64 = (0..count).map(|m| matrices.capacitance[i][m] * matrices.inductance[m][j]).sum();
                let expected = f64::from(u8::from(i == j));
                assert!((C0_SI * C0_SI * product - expected).abs() < 0.004, "[{i}][{j}]: {}", C0_SI * C0_SI * product);
            }
        }
    }
}

#[test]
fn a_solid_plane_agrees_with_the_formula() {
    let matrices = microstrip(PlanarLayer::SolidPlane, 4.4, single(0.36)).matrices().unwrap();
    let (c, l) = (matrices.capacitance[0][0], matrices.inductance[0][0]);
    let formula = rf_math::microstrip_hammerstad_jensen(0.36 * MM, H, 4.4, 0.0).unwrap();
    let (z0, eps_eff) = ((l / c).sqrt(), C0_SI * C0_SI * l * c);
    assert!(is_near(z0, formula.z0_ohms, 0.01), "{z0} and {}", formula.z0_ohms);
    assert!(is_near(eps_eff, formula.eps_eff, 0.01), "{eps_eff} and {}", formula.eps_eff);
}

/// The references are from finite differences in the whole volume, with cells of 0.05 and 0.025 mm that line up with all
/// copper, and extrapolated to none: `web_app/docs/validation/lines.md`.
#[test]
fn the_capacitance_agrees_with_finite_differences_in_the_volume() {
    let over_bar = hatch(0.2, 0.6, false, 0.0);
    let over_gap = hatch(0.2, 0.6, false, 0.4);
    for (plane, strips, signal, even) in [
        (over_bar, single(0.4), 0.8801, None),
        (over_bar, pair(0.2, 0.2), 0.8883, Some(0.8295)),
        (over_gap, pair(0.2, 0.2), 0.9401, Some(0.8030)),
    ] {
        let effect = effect(&PlanarLine { width_m: Some(4.8 * MM), ..microstrip(plane, 4.4, strips) });
        assert!(is_near(effect.signal.capacitance, signal, 0.005), "{effect:?}, not {signal}");
        if let (Some(solved), Some(even)) = (effect.even, even) {
            assert!(is_near(solved.capacitance, even, 0.005), "{effect:?}, not {even}");
        }
    }
}

/// The references are how fast the inductance grows when all copper recedes, from finite differences in the whole volume
/// with bars of real copper: `web_app/docs/validation/lines.md`. A hatch without thickness loses a little more, as its
/// copper has no sides that the current can spread over.
#[test]
fn the_copper_loss_agrees_with_thick_bars_in_the_volume() {
    for (bar_mm, gap_mm, shift_mm, thickness_mm, expected) in [
        (0.2, 0.6, 0.0, 0.035, 1.174),
        (0.2, 0.6, 0.4, 0.035, 1.229),
        (0.2, 0.6, 0.0, 0.018, 1.188),
        (0.2, 0.6, 0.4, 0.018, 1.265),
        (0.1, 0.3, 0.0, 0.035, 1.193),
        (0.1, 0.3, 0.2, 0.018, 1.266),
        (0.3, 0.3, 0.0, 0.035, 1.065),
        (0.3, 0.3, 0.3, 0.035, 1.108),
    ] {
        let PlanarLayer::HatchedPlane(mut pattern) = hatch(bar_mm, gap_mm, false, shift_mm) else { unreachable!() };
        pattern.thickness_m = thickness_mm * MM;
        let line = microstrip(PlanarLayer::HatchedPlane(pattern), 1.0, single(0.34));
        let loss = effect(&PlanarLine { strip_thickness_m: thickness_mm * MM, ..line }).copper_loss.unwrap();
        assert!((0.99..1.07).contains(&(loss / expected)), "{bar_mm} and {gap_mm} mm: {loss}, not {expected}");
    }
}

#[test]
fn copper_without_thickness_has_no_loss() {
    let line = microstrip(hatch(0.2, 0.6, true, 0.0), 4.4, single(0.34));
    let without = effect(&PlanarLine { strip_thickness_m: 0.0, ..line.clone() });
    assert_eq!((without.copper_loss, without.signal), (None, effect(&line).signal));
}

#[test]
fn more_cells_and_more_room_change_little() {
    let guarded = vec![strip(-0.8, -0.3, false), strip(-0.15, 0.15, true), strip(0.3, 0.8, false)];
    let lines = [
        microstrip(hatch(0.2, 0.6, true, 0.28), 4.4, single(0.34)),
        microstrip(hatch(0.1, 0.3, true, 0.0), 4.4, pair(0.25, 0.2)),
        microstrip(hatch(0.2, 0.6, true, 0.0), 4.4, guarded),
        stripline(hatch(0.2, 0.6, true, 0.0), hatch(0.2, 0.6, true, 0.0), single(0.17)),
    ];
    for line in lines {
        let coarse = effect(&line);
        let fine = effect(&PlanarLine { cell_m: Some(0.017 * MM), ..line.clone() });
        let wide = effect(&PlanarLine { width_m: Some(18.0 * MM), cell_m: Some(0.05 * MM), ..line });
        for (other, what) in [(fine, "fine"), (wide, "wide")] {
            let near = |a: planar_mom::ModeFactors, b: planar_mom::ModeFactors| is_near(a.impedance(), b.impedance(), 0.006);
            assert!(near(coarse.signal, other.signal), "{what}: {coarse:?}, {other:?}");
            assert!(is_near(coarse.copper_loss.unwrap(), other.copper_loss.unwrap(), 0.012), "{what}: {coarse:?}, {other:?}");
            assert!(coarse.even.zip(other.even).is_none_or(|(a, b)| near(a, b)), "{what}: {coarse:?}, {other:?}");
        }
    }
}

/// A search for a size needs that. The cells are five times as large as these steps, of which each changes the
/// impedance itself by about 1 %.
#[test]
fn the_effect_changes_smoothly_with_a_size() {
    let at = |width_mm: f64| {
        let line = microstrip(hatch(0.2, 0.6, true, 0.0), 4.4, single(width_mm));
        PlanarLine { width_m: Some(6.0 * MM), cell_m: Some(0.05 * MM), ..line }.hatch_effect().unwrap().signal.impedance()
    };
    let values: Vec<f64> = (0..=20).map(|i| at(0.3 + 0.01 * f64::from(i))).collect();
    let steps: Vec<f64> = values.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let mean = steps.iter().sum::<f64>() / steps.len() as f64;
    assert!(steps.iter().all(|step| *step > 0.0 && (step - mean).abs() < 0.0008), "{values:?}");
}

#[test]
fn it_does_not_matter_which_side_is_hatched() {
    let pattern = hatch(0.2, 0.6, true, 0.1);
    let below = effect(&stripline(pattern, PlanarLayer::SolidPlane, single(0.17))).signal;
    let above = effect(&stripline(PlanarLayer::SolidPlane, pattern, single(0.17))).signal;
    assert!(is_near(below.impedance(), above.impedance(), 1e-4) && is_near(below.eps_eff(), above.eps_eff(), 1e-4));
    let [loss_below, loss_above] = [&stripline(pattern, PlanarLayer::SolidPlane, single(0.17)), &stripline(PlanarLayer::SolidPlane, pattern, single(0.17))]
        .map(|line| line.hatch_effect().unwrap().copper_loss.unwrap());
    assert!(is_near(loss_below, loss_above, 1e-4) && loss_below > 1.02, "{loss_below}, {loss_above}");
    let both = effect(&stripline(pattern, pattern, single(0.17))).signal;
    assert!(both.impedance() > below.impedance() + 0.05, "{both:?}");
}

#[test]
fn a_finer_hatch_is_closer_to_solid_and_a_solid_plane_behind_it_helps() {
    let coarse = microstrip(hatch(0.2, 0.6, true, 0.0), 4.4, single(0.34));
    let fine = microstrip(hatch(0.05, 0.15, true, 0.0), 4.4, single(0.34));
    let [with_coarse, with_fine] = [&coarse, &fine].map(|line| effect(line).signal.impedance());
    assert!(1.01 < with_fine && with_fine < 1.08 && with_coarse > 1.2, "{with_fine}, {with_coarse}");

    let mut backed = coarse;
    backed.layers.splice(0..0, [PlanarLayer::SolidPlane, core(4.4)]);
    let with_plane = effect(&backed).signal.impedance();
    assert!(1.02 < with_plane && with_plane < with_coarse - 0.05, "{with_plane}, {with_coarse}");
    // Nothing gets past that
    let behind = effect(&backed.clone()).signal;
    backed.layers.splice(0..0, [PlanarLayer::SolidPlane, core(9.0)]);
    assert_eq!(effect(&backed).signal, behind);
}

/// Straight copper over the hatch takes the openings below it away, and nothing else.
#[test]
fn strips_on_the_plane_close_the_openings_below_them() {
    for is_diagonal in [false, true] {
        let hatched = microstrip(hatch(0.2, 0.6, is_diagonal, 0.4), 4.4, single(0.3));
        let with = |strips: &[[f64; 2]]| {
            let plane_strips_m = strips.iter().map(|strip| strip.map(|y| y * MM)).collect();
            effect(&PlanarLine { plane_strips_m, width_m: Some(9.0 * MM), ..hatched.clone() })
        };
        let none = with(&[]);
        let of = |effect: &HatchEffect| [effect.signal.capacitance, effect.signal.inductance, effect.copper_loss.unwrap()];
        for (all, none) in of(&with(&[[-20.0, 20.0]])).into_iter().zip(of(&none)) {
            assert!(is_near(all, 1.0, 1e-3) && !is_near(none, 1.0, 0.05), "{all} is a solid plane, {none} isn't");
        }
        for (far, none) in of(&with(&[[-3.6, -3.1], [3.1, 3.6]])).into_iter().zip(of(&none)) {
            assert!(is_near(far, none, 0.004), "{far}, {none} without");
        }
        // The current goes back on them, and the charge of the trace ends there
        let near = with(&[[-0.8, -0.3], [0.3, 0.8]]).signal;
        assert!(near.capacitance > none.signal.capacitance && near.capacitance < 1.0);
        assert!(near.inductance < 0.985 * none.signal.inductance && near.inductance > 1.0, "{near:?}");
    }
}

#[test]
fn it_says_what_it_can_not_solve() {
    let good = microstrip(hatch(0.2, 0.6, true, 0.0), 4.4, single(0.34));
    let with = |change: fn(&mut PlanarLine)| {
        let mut line = good.clone();
        change(&mut line);
        line.hatch_effect().unwrap_err()
    };
    assert!(with(|line| line.layers.truncate(2)).contains("no layer with strips"));
    assert!(with(|line| line.layers.retain(|layer| !matches!(layer, PlanarLayer::HatchedPlane(_)))).contains("no plane"));
    assert!(with(|line| line.layers.retain(|layer| *layer != core(4.4))).contains("dielectric between"));
    assert!(with(|line| line.strips.clear()).contains("no trace"));
    assert!(with(|line| line.strips.push(strip(0.1, 0.5, false))).contains("not touch"));
    assert!(with(|line| line.layers[0] = hatch(0.0, 0.6, true, 0.0)).contains("wider than 0"));
    assert!(with(|line| line.layers.extend([core(4.4), hatch(0.2, 0.3, true, 0.0)])).contains("same angle"));
    assert!(with(|line| line.plane_strips_m = vec![[0.5 * MM, 0.5 * MM]]).contains("wider than 0"));
    assert!(with(|line| line.strip_thickness_m = -1.0).contains("thinner than 0"));
    assert!(with(|line| line.cell_m = Some(0.0)).contains("more than 0"));
}
