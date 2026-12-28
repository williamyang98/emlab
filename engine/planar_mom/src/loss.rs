//! The loss of the copper: what the current at the surface loses in a thin skin.
//!
//! The current of each face is the magnetic field along it. Its square, over all faces, is the loss per ohm of a square
//! of the surface. At the edge of a sheet without thickness that sum has no end: the current grows with one over the
//! root of the distance, and the integral of its square with the logarithm. Copper with a thickness ends it. The loss
//! up to a rectangular edge, with its side, is that of the sheet up to [`STOPS_BEFORE_EDGE`] from its edge.

use std::f64::consts::{FRAC_1_PI, FRAC_1_SQRT_2};

use rf_math::MU_0_SI;
use serde::{Deserialize, Serialize};

use crate::{
    current::{Circuit, Currents, Flow},
    line::{PlanarLine, Sheets},
    solve::{CURRENT_GROWS, Convolver, copper_of, signals},
};

/// In thicknesses of the copper: `1 / (4π e^π)`. It follows from the loss of a wide strip by Wheeler's rule.
const STOPS_BEFORE_EDGE: f64 = 1.0 / 290.8;
/// How far before an edge the sum over the cells stops, in cells. Found with a microstrip of very thin copper, for
/// which the solver with thick copper gives the loss.
const CELLS_STOP_BEFORE_EDGE: f64 = 0.349;

/// The loss is a sum of these. Each only needs the currents.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum LossPart {
    /// What both faces of all copper lose, up to near its edges.
    Faces,
    /// Half of what the edges on a sheet lose, which follows from the inductance with these edges moved.
    Edges { sheet: usize, is_outwards: bool },
}

fn thickness_m(line: &PlanarLine, sheets: &Sheets, sheet: usize) -> f64 {
    sheets.hatches[sheet].map_or(line.strip_thickness_m, |hatch| hatch.thickness_m)
}

/// The sum of these parts is how many squares of the surface lie one after the other in a metre of the line, as in
/// `electrostatic_2d::TemResults2d::squares_per_m`, for the currents of a single trace or the odd mode of a pair.
/// `None` if the thickness of some copper isn't known.
pub(crate) fn loss_parts(line: &PlanarLine, sheets: &Sheets) -> Option<Vec<LossPart>> {
    let count = sheets.hatches.len();
    if signals(line).len() > 2 || (0..count).any(|sheet| thickness_m(line, sheets, sheet) <= 0.0) {
        return None;
    }
    let edges = (0..count).flat_map(|sheet| [false, true].map(|is_outwards| LossPart::Edges { sheet, is_outwards }));
    Some([LossPart::Faces].into_iter().chain(edges).collect())
}

impl LossPart {
    /// In squares per metre, see [`loss_parts`].
    pub fn squares_per_m(
        self,
        line: &PlanarLine,
        sheets: &Sheets,
        circuit: &Circuit,
        convolver: &mut Convolver,
        currents: &Currents,
    ) -> Result<f64, String> {
        scope::scope!("planar::loss");
        let (sheet, is_outwards) = match self {
            Self::Faces => return Ok(on_faces(circuit, convolver, &currents.flow)),
            Self::Edges { sheet, is_outwards } => (sheet, is_outwards),
        };
        let grid = convolver.grid;
        // The inductance falls as an edge moves out, and by how much tells how strong the current is there. Between
        // both ends, the edge passes one row of cells
        let cells = if sheets.hatches[sheet].is_some_and(|hatch| hatch.is_diagonal) { 0.5 * FRAC_1_SQRT_2 } else { 0.5 };
        let by = if is_outwards { cells } else { -cells };
        let copper = copper_of(line, sheets, &grid, |at| CURRENT_GROWS + if at == sheet { by } else { 0.0 });
        let inductance = circuit.loop_inductance(convolver, &copper, currents)?;
        let cell_m = if sheets.hatches[sheet].is_some() { grid.side_m() } else { grid.cell_m()[1] };
        let edges = -inductance / (2.0 * by * cell_m * MU_0_SI);
        let from_stop = CELLS_STOP_BEFORE_EDGE * grid.side_m() / (STOPS_BEFORE_EDGE * thickness_m(line, sheets, sheet));
        Ok(FRAC_1_PI * edges * from_stop.ln())
    }

    /// `currents` with only what this part looks at, as they are sent to where it runs.
    pub fn needs(self, currents: &Currents) -> Currents {
        let Currents { inductance, amps, flow, unknowns } = currents;
        let (flow, unknowns) = match self {
            Self::Faces => (flow.clone(), Vec::new()),
            Self::Edges { .. } => (Flow::default(), unknowns.clone()),
        };
        Currents { inductance: inductance.clone(), amps: amps.clone(), flow, unknowns }
    }
}

/// The square of the magnetic field along both faces of all copper, summed over a period and per metre of it (1/m).
fn on_faces(circuit: &Circuit, convolver: &mut Convolver, flow: &Flow) -> f64 {
    let (grid, copper) = (convolver.grid, &circuit.copper);
    let (cells, count) = (grid.cells(), copper.len());
    let [cell_x, cell_y] = grid.cell_m();
    let through = convolver.spectra_of(&flow.through);
    let mut potential = vec![0.0; cells];
    let mut sum = 0.0;
    // The field on the face of `sheet` towards `next`, which is above or below it. Solid planes have no field through
    // them, so they only see that of the other sheet
    let mut add_face = |sheet: Option<usize>, next: Option<usize>, is_above: bool| {
        let Some((at, next_is_above)) = sheet.map(|at| (at, is_above)).or(next.map(|next| (next, !is_above))) else {
            return;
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
    };
    let [has_solid_below, has_solid_above] = circuit.vacuum.outside.each_ref().map(|(_, is_solid)| *is_solid);
    if has_solid_below {
        add_face(None, Some(0), true);
    }
    for sheet in 0..count {
        add_face(Some(sheet), sheet.checked_sub(1), false);
        add_face(Some(sheet), Some(sheet + 1).filter(|next| *next < count), true);
    }
    if has_solid_above {
        add_face(None, Some(count - 1), false);
    }
    sum * grid.sum_to_per_metre()
}

#[cfg(test)]
mod tests {
    use crate::{PlanarLayer, PlanarLine, Strip, grid::Grid, solve::solve};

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
            let squares = solve(&line, &sheets, Grid::new(&line, &sheets)).unwrap().squares_per_m.unwrap();
            assert!((squares / expected - 1.0).abs() < 0.04, "{squares}, not {expected}");
        }
    }
}
