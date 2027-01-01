//! What the field at the surface of the copper says: what the copper loses, and what its thickness changes.
//!
//! **Loss.** The current of each face is the magnetic field along it. Its square, over all faces, is the loss per ohm of
//! a square of the surface.
//!
//! **Thickness.** The sheets are the faces of the copper that see each other, so that the heights are right. The other
//! face of each is then moved out by the thickness, and the field that was there is gone. To the first order, twice the
//! energy of that field is what the capacitance gains and the inductance loses.
//!
//! Both have the same problem at the edge of a sheet: the field grows with one over the root of the distance, and the
//! integral of its square with the logarithm, without an end. Copper with a thickness ends it. The result up to a
//! rectangular edge, with its side, is that of the sheet up to a small part of the thickness before its edge. How strong
//! the field is there follows from the capacitance or the inductance with the edges moved.
//!
//! @design(solver/planar_mom#the-thickness-of-the-copper)
//! @design(solver/planar_mom#the-loss-of-the-copper)

use std::f64::consts::{FRAC_1_PI, FRAC_1_SQRT_2, PI, SQRT_2};

use rf_math::{EPSILON_0_SI, MU_0_SI};
use serde::{Deserialize, Serialize};

use crate::{
    current::{Circuit, CurrentsOfMode, Flow},
    grid::Grid,
    line::{PlanarLine, Sheets},
    solve::{CHARGE_GROWS, CURRENT_GROWS, Charges, Convolver, copper_of, signals, volts_of},
};

/// Where the sum stops for the loss, in thicknesses of the copper: `1 / (4π e^π)`. It follows from the loss of a wide
/// strip by Wheeler's rule.
const LOSS_STOPS_BEFORE_EDGE: f64 = 1.0 / 290.8;
/// The same for what the thickness changes: `1 / (4π e)`. It follows from the usual formula for how much wider a strip
/// seems with a thickness, `t / π · (1 + ln(4π w / t))`.
const THICKNESS_STOPS_BEFORE_EDGE: f64 = 1.0 / 34.16;
/// How far before an edge the sum over the cells of the magnetic field stops, in cells. Found with a microstrip of very
/// thin copper, for which the solver with thick copper gives the loss.
const CELLS_STOP_BEFORE_EDGE: f64 = 0.349;
/// The same for the electric field, whose cells count as in [`electric_faces`] says. Found with traces in air over a
/// solid plane, where a thickness has to raise the capacitance as much as it lowers the inductance.
const CHARGED_CELLS_STOP_BEFORE_EDGE: f64 = 0.42;

/// What is summed up for one of the two fields.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum SurfacePart {
    /// Up to near the edges of all copper, in every mode.
    Faces,
    /// Half of what the edges on a sheet add.
    Edges { sheet: usize, is_outwards: bool, driven: Driven },
}

/// How the traces are driven while edges are moved.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum Driven {
    /// By its place in [`modes`].
    Mode(usize),
    /// Only the first trace of a pair whose other half is the mirror image. What it does to itself and to the other one
    /// gives both modes at once.
    OneTrace,
}

impl Driven {
    /// Something that is linear in how the traces are driven, from what it is in each mode. The second is for the mirror
    /// image, and empty without one.
    fn of_modes(self, modes: &[&[f64]]) -> [Vec<f64>; 2] {
        match self {
            Self::Mode(mode) => [modes[mode].to_vec(), Vec::new()],
            Self::OneTrace => {
                let half = |sign: f64| modes[1].iter().zip(modes[0]).map(|(even, odd)| 0.5 * (even + sign * odd)).collect();
                [half(1.0), half(-1.0)]
            }
        }
    }

    /// The energy in each mode, from that of what is driven with itself and with its mirror image.
    fn in_modes(self, [own, across]: [f64; 2]) -> [f64; 2] {
        match self {
            Self::Mode(0) => [own, 0.0],
            Self::Mode(_) => [0.0, own],
            Self::OneTrace => [2.0 * (own - across), 2.0 * (own + across)],
        }
    }
}

/// What the surface of the copper says about a mode.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct OnSurface {
    /// What the thickness adds to the capacitance (F/m), or takes from the inductance (H/m), if that is linear.
    pub change: f64,
    /// How many squares of the surface lie one after the other in a metre of the line, as in
    /// `electrostatic_2d::TemResults2d::squares_per_m`. Only the magnetic field has them.
    pub squares_per_m: f64,
}

impl std::ops::AddAssign for OnSurface {
    fn add_assign(&mut self, other: Self) {
        self.change += other.change;
        self.squares_per_m += other.squares_per_m;
    }
}

fn thickness_m(line: &PlanarLine, sheets: &Sheets, sheet: usize) -> f64 {
    sheets.hatches[sheet].map_or(line.strip_thickness_m, |hatch| hatch.thickness_m)
}

/// How the traces are driven in each mode, in volts and in amperes: a single one, or the odd and the even mode of a pair.
pub(crate) fn modes(line: &PlanarLine) -> Vec<Vec<f64>> {
    match signals(line).len() {
        1 => vec![vec![1.0]],
        2 => vec![vec![1.0, -1.0], vec![1.0, 1.0]],
        _ => Vec::new(),
    }
}

/// Whether the thickness of all copper is known. Without it, no loss is.
pub(crate) fn has_loss(line: &PlanarLine, sheets: &Sheets) -> bool {
    (0..sheets.hatches.len()).all(|sheet| thickness_m(line, sheets, sheet) > 0.0)
}

/// The parts for either field. There are none if no copper has a thickness.
pub(crate) fn surface_parts(line: &PlanarLine, sheets: &Sheets) -> Vec<SurfacePart> {
    let driven = match modes(line).len() {
        0 => return Vec::new(),
        2 if line.is_symmetric(sheets) => vec![Driven::OneTrace],
        modes => (0..modes).map(Driven::Mode).collect(),
    };
    let mut parts = Vec::new();
    for sheet in (0..sheets.hatches.len()).filter(|&sheet| thickness_m(line, sheets, sheet) > 0.0) {
        for is_outwards in [false, true] {
            parts.extend(driven.iter().map(|&driven| SurfacePart::Edges { sheet, is_outwards, driven }));
        }
    }
    if !parts.is_empty() {
        parts.push(SurfacePart::Faces);
    }
    parts
}

impl SurfacePart {
    /// What [`of_charge`] looks at, from the charge of each mode.
    pub fn of_charges(self, modes: &[Vec<f64>]) -> Vec<Vec<f64>> {
        match self {
            Self::Faces => modes.to_vec(),
            Self::Edges { driven, .. } => {
                let [own, _] = driven.of_modes(&modes.iter().map(Vec::as_slice).collect::<Vec<_>>());
                vec![own]
            }
        }
    }

    /// What [`of_current`] looks at, from the currents of each mode.
    pub fn of_currents(self, modes: &[CurrentsOfMode]) -> Vec<CurrentsOfMode> {
        match self {
            Self::Faces => {
                modes.iter().map(|mode| CurrentsOfMode { flow: mode.flow.clone(), ..CurrentsOfMode::default() }).collect()
            }
            Self::Edges { driven, .. } => {
                let from = |of: fn(&CurrentsOfMode) -> &[f64]| driven.of_modes(&modes.iter().map(of).collect::<Vec<_>>());
                let [amps, mirrored] = from(|mode| &mode.amps);
                let [unknowns, _] = from(|mode| &mode.unknowns);
                let own = CurrentsOfMode { amps, unknowns, flow: Flow::default() };
                vec![own, CurrentsOfMode { amps: mirrored, ..CurrentsOfMode::default() }]
            }
        }
    }
}

/// Edges of a sheet that are moved, to see what that changes.
struct Moved {
    /// Outwards, in cells.
    by: f64,
    /// What moving them by one metre changes, per change of the result.
    per_metre: f64,
}

impl Moved {
    /// Between both ends, the edge passes one row of cells.
    fn new(sheets: &Sheets, grid: &Grid, sheet: usize, is_outwards: bool) -> Self {
        let hatch = sheets.hatches[sheet];
        let cells = if hatch.is_some_and(|hatch| hatch.is_diagonal) { 0.5 * FRAC_1_SQRT_2 } else { 0.5 };
        let by = if is_outwards { cells } else { -cells };
        let cell_m = if hatch.is_some() { grid.side_m() } else { grid.cell_m()[1] };
        Self { by, per_metre: 1.0 / (2.0 * by * cell_m) }
    }
}

/// How much of the field at the inner face of a hatch is left over the thickness of its copper, on average for the energy.
/// In a square opening, the field fades as the slowest wave does that fits in: `e^(-π z / gap)` for the magnetic one, and
/// with `√2 π` for the electric one, which has to be 0 on all four sides. Copper can't take out more than is there.
fn left_in_openings(sheets: &Sheets, sheet: usize, thickness_m: f64, times: f64) -> f64 {
    sheets.hatches[sheet].map_or(1.0, |hatch| {
        let fades = 2.0 * times * PI * thickness_m / hatch.gap_m;
        if fades > 0.0 { -(-fades).exp_m1() / fades } else { 1.0 }
    })
}

/// A part of the charge, for each mode. `found` is from [`SurfacePart::of_charges`].
pub(crate) fn of_charge(
    part: SurfacePart,
    line: &PlanarLine,
    sheets: &Sheets,
    charges: &Charges,
    convolver: &mut Convolver,
    found: &[Vec<f64>],
) -> Result<[OnSurface; 2], String> {
    scope::scope!("planar::surface_charge");
    let grid = convolver.grid;
    let between = &sheets.between;
    let left = |sheet: usize| {
        let thickness_m = thickness_m(line, sheets, sheet);
        thickness_m * left_in_openings(sheets, sheet, thickness_m, SQRT_2)
    };
    let mut on_surface = [OnSurface::default(); 2];
    match part {
        SurfacePart::Faces => {
            let thick = (0..sheets.hatches.len()).filter(|&sheet| thickness_m(line, sheets, sheet) > 0.0);
            for (mode, charge) in on_surface.iter_mut().zip(found) {
                mode.change = EPSILON_0_SI * electric_faces(sheets, charges, convolver, charge, thick.clone(), left);
            }
        }
        SurfacePart::Edges { sheet, is_outwards, driven } => {
            let moved = Moved::new(sheets, &grid, sheet, is_outwards);
            let copper = copper_of(line, sheets, &grid, |at| CHARGE_GROWS + if at == sheet { moved.by } else { 0.0 });
            let modes = modes(line);
            let [volts, mirrored] = driven.of_modes(&modes.iter().map(Vec::as_slice).collect::<Vec<_>>());
            let mirrored = (!mirrored.is_empty()).then(|| volts_of(line, &mirrored));
            let energies = charges.energies_with(convolver, &copper, volts_of(line, &volts), mirrored, &found[0])?;
            let cells = CHARGED_CELLS_STOP_BEFORE_EDGE * grid.side_m();
            let from_stop = cells / (THICKNESS_STOPS_BEFORE_EDGE * thickness_m(line, sheets, sheet));
            // The field is the same on both sides of the edge, so more of the energy is where the permittivity is higher
            let side = between.permittivity_beside(sheet, sheets.grows_up(sheet)) / between.permittivity_at(sheet);
            let times = left(sheet) * 0.5 * FRAC_1_PI * moved.per_metre * side * from_stop.ln();
            for (mode, energy) in on_surface.iter_mut().zip(driven.in_modes(energies)) {
                mode.change = times * energy;
            }
        }
    }
    Ok(on_surface)
}

/// A part of the currents, for each mode. `found` is from [`SurfacePart::of_currents`].
pub(crate) fn of_current(
    part: SurfacePart,
    line: &PlanarLine,
    sheets: &Sheets,
    circuit: &Circuit,
    convolver: &mut Convolver,
    found: &[CurrentsOfMode],
) -> Result<[OnSurface; 2], String> {
    scope::scope!("planar::surface_current");
    let left = |sheet: usize| {
        let thickness_m = thickness_m(line, sheets, sheet);
        thickness_m * left_in_openings(sheets, sheet, thickness_m, 1.0)
    };
    let mut on_surface = [OnSurface::default(); 2];
    let (sheet, is_outwards, driven) = match part {
        SurfacePart::Faces => {
            for (mode, currents) in on_surface.iter_mut().zip(found) {
                let (on_solid, on_sheets) = magnetic_faces(circuit, convolver, &currents.flow);
                let moves = |(sheet, faces): (usize, &[f64; 2])| left(sheet) * faces[usize::from(sheets.grows_up(sheet))];
                mode.change = MU_0_SI * on_sheets.iter().enumerate().map(moves).sum::<f64>();
                mode.squares_per_m = on_solid + on_sheets.iter().flatten().sum::<f64>();
            }
            return Ok(on_surface);
        }
        SurfacePart::Edges { sheet, is_outwards, driven } => (sheet, is_outwards, driven),
    };
    let grid = convolver.grid;
    let moved = Moved::new(sheets, &grid, sheet, is_outwards);
    let copper = copper_of(line, sheets, &grid, |at| CURRENT_GROWS + if at == sheet { moved.by } else { 0.0 });
    let stops = CELLS_STOP_BEFORE_EDGE * grid.side_m() / thickness_m(line, sheets, sheet);
    let energies = circuit.energies_with(convolver, &copper, &found[0], &found[1].amps)?;
    for (mode, energy) in on_surface.iter_mut().zip(driven.in_modes(energies)) {
        // The inductance falls as an edge moves out
        let edges = -moved.per_metre * energy;
        mode.change = left(sheet) * 0.5 * FRAC_1_PI * edges * (stops / THICKNESS_STOPS_BEFORE_EDGE).ln();
        // On both faces
        mode.squares_per_m = FRAC_1_PI * edges / MU_0_SI * (stops / LOSS_STOPS_BEFORE_EDGE).ln();
    }
    Ok(on_surface)
}

/// The square of the electric field on the outer face of each of the `thick` sheets, times its permittivity and how far
/// `moves` that face, summed over a period and per metre of it. `charge` is per `ε0`.
fn electric_faces(
    sheets: &Sheets,
    charges: &Charges,
    convolver: &mut Convolver,
    charge: &[f64],
    thick: impl Iterator<Item = usize>,
    moves: impl Fn(usize) -> f64,
) -> f64 {
    let (grid, count) = (convolver.grid, sheets.hatches.len());
    let voltage = charges.voltage_spectra(convolver, charge);
    let mut on_face = vec![0.0; grid.cells()];
    let mut sum = 0.0;
    for sheet in thick {
        let is_above = sheets.grows_up(sheet);
        let next = if is_above { Some(sheet + 1).filter(|next| *next < count) } else { sheet.checked_sub(1) };
        convolver.inverse_of(&mut on_face, |i, k| {
            let (own, across) = sheets.between.on_side(k, sheet, is_above);
            own * voltage[sheet][i] - next.map_or(Default::default(), |next| across * voltage[next][i])
        });
        let share = &charges.share()[sheet * grid.cells()..][..grid.cells()];
        // At an edge, this mean of two measures depends the least on where in a cell it is. The first only has whole
        // cells, less the farther an edge is into the next one
        let counts = |cell: usize| {
            let (i, j) = (cell / grid.ny, cell % grid.ny);
            let along = [i.saturating_sub(1), (i + 1).min(grid.nx - 1)].map(|i| share[i * grid.ny + j]);
            let across = [j + grid.ny - 1, j + 1].map(|j| share[i * grid.ny + j % grid.ny]);
            let beside = along.into_iter().chain(across).fold(1.0, f64::min);
            let whole = if share[cell] >= 1.0 { beside } else { 0.0 };
            (4.0 * whole + 3.0 * share[cell] * 0.5 * (1.0 + beside)) / 7.0
        };
        let squares: f64 = on_face.iter().enumerate().map(|(cell, field)| counts(cell) * field * field).sum();
        sum += moves(sheet) * squares / sheets.between.permittivity_beside(sheet, is_above);
    }
    sum * grid.sum_to_per_metre()
}

/// The square of the magnetic field along the faces of the copper, summed over a period and per metre of it (1/m): on the
/// solid planes, and below and above each other sheet.
fn magnetic_faces(circuit: &Circuit, convolver: &mut Convolver, flow: &Flow) -> (f64, Vec<[f64; 2]>) {
    let (grid, copper) = (convolver.grid, &circuit.copper);
    let (cells, count) = (grid.cells(), copper.len());
    let [cell_x, cell_y] = grid.cell_m();
    let through = convolver.spectra_of(&flow.through);
    let mut potential = vec![0.0; cells];
    // The field on the face of `sheet` towards `next`, which is above or below it. Solid planes have no field through
    // them, so they only see that of the other sheet
    let mut on_face = |sheet: Option<usize>, next: Option<usize>, is_above: bool| {
        let Some((at, next_is_above)) = sheet.map(|at| (at, is_above)).or(next.map(|next| (next, !is_above))) else {
            return 0.0;
        };
        // Between the sheets the field is the slope of a potential, which the field through both sets
        convolver.inverse_of(&mut potential, |i, k| {
            if k == 0.0 {
                return Default::default();
            }
            let (own, across) = circuit.vacuum.on_side(k, at, next_is_above);
            let of_next = next.map_or(Default::default(), |next| through[next][i]);
            let of_sheet = sheet.map_or(Default::default(), |sheet| through[sheet][i]);
            (own * of_sheet - across * of_next) / (k * k)
        });
        // What the net currents make is the same everywhere
        let below = sheet.map_or_else(
            || if is_above { 0 } else { circuit.first + count },
            |sheet| circuit.first + sheet,
        );
        let passed = if is_above { below + 1 } else { below };
        let uniform = flow.net[..passed].iter().sum::<f64>() / grid.width_m * if is_above { 1.0 } else { -1.0 };
        let share = |cell: usize| sheet.map_or(1.0, |sheet| copper[sheet].share[cell]);
        // From one cell to the next. At an edge, the mean of two measures depends the least on where in a cell it is
        let counts = |a: f64, b: f64| 0.5 * (0.5 * (a + b) + a.min(b));
        let mut sum = 0.0;
        for cell in 0..cells {
            let (i, j) = (cell / grid.ny, cell % grid.ny);
            // Nothing changes from here to the other half of the period, which is the mirror image
            let along = (i + 1).min(grid.nx - 1) * grid.ny + j;
            let across = i * grid.ny + (j + 1) % grid.ny;
            let own = share(cell);
            let field_x = (potential[along] - potential[cell]) / cell_x;
            let field_y = (potential[across] - potential[cell]) / cell_y + uniform;
            sum += counts(own, share(along)) * field_x * field_x + counts(own, share(across)) * field_y * field_y;
        }
        sum * grid.sum_to_per_metre()
    };
    let [has_solid_below, has_solid_above] = circuit.vacuum.outside.each_ref().map(|(_, is_solid)| *is_solid);
    let mut on_solid = 0.0;
    if has_solid_below {
        on_solid += on_face(None, Some(0), true);
    }
    if has_solid_above {
        on_solid += on_face(None, Some(count - 1), false);
    }
    let on_sheet = |sheet: usize| {
        let below = on_face(Some(sheet), sheet.checked_sub(1), false);
        [below, on_face(Some(sheet), Some(sheet + 1).filter(|next| *next < count), true)]
    };
    (on_solid, (0..count).map(on_sheet).collect())
}

#[cfg(test)]
mod tests {
    use rf_math::C0_SI;

    use super::*;
    use crate::{PlanarLayer, Strip, solve::Solved, solve::solve};

    /// The references are from the solver with thick copper, `transmission_line_2d`, for 2 µm. The first one set
    /// `CELLS_STOP_BEFORE_EDGE`. Even that thin, the narrow trace loses 3 % less than a sheet, with any cells.
    #[test]
    fn the_loss_over_a_solid_plane_agrees_with_thin_copper() {
        let strip = |from: f64, to: f64, is_signal| Strip { y_m: [1e-3 * from, 1e-3 * to], is_signal };
        for (strips, expected) in [
            (vec![strip(-0.17, 0.17, true)], 3695.0),
            (vec![strip(-0.06, 0.06, true)], 8665.0),
            (vec![strip(-0.35, -0.1, true), strip(0.1, 0.35, true)], 9351.3),
            (
                vec![
                    strip(f64::NEG_INFINITY, -0.3, false),
                    strip(-0.15, 0.15, true),
                    strip(0.3, f64::INFINITY, false),
                ],
                4638.0,
            ),
        ] {
            let core = PlanarLayer::Dielectric { thickness_m: 0.2e-3, epsilon_r: 4.4 };
            let layers = vec![PlanarLayer::SolidPlane, core, PlanarLayer::Strips];
            let line = PlanarLine { layers, strips, plane_strips_m: vec![], strip_thickness_m: 2e-6, cell_m: None, width_m: None };
            let sheets = line.sheets().unwrap();
            let squares = solve(&line, &sheets, Grid::new(&line, &sheets)).unwrap().squares_per_m().unwrap();
            assert!((squares / expected - 1.0).abs() < 0.04, "{squares}, not {expected}");
        }
    }

    /// Without a dielectric waves go at the speed of light, whatever the thickness is. The charge and the current get it
    /// from different fields, and their edges are at different places in the cells.
    #[test]
    fn a_thickness_changes_the_charge_as_much_as_the_current() {
        let strip = |from: f64, to: f64| Strip { y_m: [1e-3 * from, 1e-3 * to], is_signal: true };
        for (cell_m, outer) in [(0.04e-3, 0.17), (0.04e-3, 0.18), (0.02e-3, 0.17), (0.02e-3, 0.176)] {
            for strips in [vec![strip(-outer, outer)], vec![strip(-0.1 - outer, -0.1), strip(0.1, 0.1 + outer)]] {
                let core = PlanarLayer::Dielectric { thickness_m: 0.2e-3, epsilon_r: 1.0 };
                let layers = vec![PlanarLayer::SolidPlane, core, PlanarLayer::Strips];
                let line = PlanarLine {
                    layers, strips, plane_strips_m: vec![], strip_thickness_m: 5e-6, cell_m: Some(cell_m), width_m: None,
                };
                let sheets = line.sheets().unwrap();
                let solved = solve(&line, &sheets, Grid::new(&line, &sheets)).unwrap();
                let flat = Solved { on_surface: Default::default(), ..solved.clone() };
                for (i, mode) in modes(&line).iter().enumerate() {
                    let [[capacitance, inductance], before] = [&solved, &flat].map(|solved| solved.of_mode(mode, i));
                    assert!(capacitance > 1.01 * before[0] && inductance < 0.99 * before[1], "nothing changed");
                    let light = (capacitance * inductance).sqrt() * C0_SI / mode.len() as f64;
                    assert!((light - 1.0).abs() < 0.004, "{light} with cells of {cell_m} for {:?}", line.strips);
                }
            }
        }
    }
}
