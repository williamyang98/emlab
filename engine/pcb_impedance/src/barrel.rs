//! The capacitance of a plated hole that hangs on a trace: its barrel, its pads and the openings around it, all round,
//! solved together with [`electrostatic_2d`].
//!
//! Adding up a part for the barrel and one for each pad counts the field at the rims of the openings twice.
//!
//! @design(trace_impedance)

use electrostatic_2d::{Aabb2d, Axis2d, ContinuousScene2d, Material2d, Mesher2d, SceneSolver, Shape2d};
use pcb_features::{ReferenceNets, via::measure_ground_radius_m};
use pcb_import::{CopperFeature, DrillHole, FeatureRole, PcbBoard};

use crate::error::ImpedanceError;

/// The smallest gap between a pad and the ground beside it (metres).
const MIN_GAP_M: f64 = 0.05e-3;

/// What is round about a hole, with its heights from the bottom of the stackup (metres).
pub(crate) struct Barrel {
    radius_m: f64,
    z: [f64; 2],
    rows: Vec<Row>,
}

/// One row of the stackup.
struct Row {
    z: [f64; 2],
    /// `None` for the copper on the outside, with air around it.
    epsilon_r: Option<f64>,
    pad_radius_m: Option<f64>,
    /// Where the ground starts (metres).
    ground_radius_m: Option<f64>,
}

impl Barrel {
    pub fn measure(board: &PcbBoard, references: &ReferenceNets, net: &str, drill: &DrillHole) -> Self {
        let stackup = &board.stackup;
        let spans: Vec<[f64; 2]> = stackup.z_spans_from_bottom().into_iter().map(Into::into).collect();
        let max_epsilon_r = f64::from(stackup.max_epsilon_r());
        let radius_m = 0.5 * drill.drill_diameter_m;
        let is_pad = |feat: &&CopperFeature| {
            feat.role == FeatureRole::Pad && feat.net.as_deref() == Some(net) && feat.shape.contains_point(drill.center)
        };
        let n_rows = spans.len();
        let rows = spans.iter().enumerate().map(|(row, &z)| {
            let pads = board.layer_by_row(row).into_iter().flat_map(|layer| &layer.features).filter(is_pad);
            // Of a pad that isn't round, half of its mean width
            let radii = pads.map(|pad| {
                let (min, max) = pad.shape.aabb();
                0.25 * (max[0] - min[0] + max[1] - min[1])
            });
            let pad_radius_m = radii.reduce(f64::max).filter(|&pad_m| pad_m > radius_m);
            let ground_m = measure_ground_radius_m(board, drill.center, row, &[net], references);
            let closest_m = pad_radius_m.unwrap_or(radius_m) + MIN_GAP_M;
            let is_inside = row > 0 && row + 1 < n_rows;
            let epsilon_r = stackup.layer_epsilon_r(row).or(is_inside.then_some(max_epsilon_r));
            Row { z, epsilon_r, pad_radius_m, ground_radius_m: ground_m.map(|ground_m| ground_m.max(closest_m)) }
        });
        let rows = rows.collect();
        let (top, bottom) = (drill.start_layer.min(drill.end_layer), drill.start_layer.max(drill.end_layer));
        Self { radius_m, z: [spans[bottom][0], spans[top][1]], rows }
    }

    /// The capacitance (farads) of the part between two rows of the stackup, and of what goes on past the first and past
    /// the second, each with the pad there: `[past from, between, past to]`. All of it is past `to` if the two are the
    /// same.
    pub fn capacitances_f(&self, from: usize, to: usize) -> Result<[f64; 3], ImpedanceError> {
        scope::scope!("Barrel::capacitances_f");
        /// Of the board, past the opening that is furthest out (metres).
        const MARGIN_M: f64 = 1.5e-3;
        const FINE_M: f64 = 0.04e-3;
        const COARSE_M: f64 = 0.3e-3;
        let grounds = self.rows.iter().filter_map(|row| row.ground_radius_m);
        let Some(furthest_m) = grounds.reduce(f64::max) else { return Ok([0.0; 3]) };
        let wrong = |why: &dyn std::fmt::Display| ImpedanceError::Electrostatic(why.to_string());
        let end_m = furthest_m + MARGIN_M;
        let mut scene = ContinuousScene2d::cylindrical();
        let ground = scene.add_net("gnd");
        let signal = scene.add_net("via");
        for row in &self.rows {
            if let Some(epsilon_r) = row.epsilon_r {
                let material = Material2d::dielectric("board", epsilon_r, [0.3, 0.5, 0.3, 1.0]);
                scene.add_dielectric(material, Shape2d::rect([0.0, row.z[0]], [end_m, row.z[1]]));
            }
        }
        scene.add_conductor(signal, Shape2d::rect([0.0, self.z[0]], [self.radius_m, self.z[1]]));
        for row in &self.rows {
            if let Some(pad_m) = row.pad_radius_m {
                scene.add_conductor(signal, Shape2d::rect([self.radius_m, row.z[0]], [pad_m, row.z[1]]));
            }
            if let Some(ground_m) = row.ground_radius_m {
                scene.add_conductor(ground, Shape2d::rect([ground_m, row.z[0]], [end_m, row.z[1]]));
            }
        }
        let z_min = self.rows.iter().map(|row| row.z[0]).fold(f64::INFINITY, f64::min);
        let z_max = self.rows.iter().map(|row| row.z[1]).fold(f64::NEG_INFINITY, f64::max);
        let fine = Aabb2d::new([0.0, z_min], [furthest_m.min(self.radius_m + 1.0e-3), z_max]);
        let mesher = Mesher2d::new()
            .max_cell(COARSE_M)
            .padding_axis(Axis2d::X, 0.0, MARGIN_M)
            .padding_axis(Axis2d::Y, MARGIN_M, MARGIN_M)
            .refine(fine, FINE_M)
            .corner_cell(0.25 * FINE_M);
        let (discrete, _) = mesher.mesh(&scene).map_err(|e| wrong(&e))?;
        let solver = SceneSolver::new(discrete.clone()).map_err(|e| wrong(&e))?;
        let field = solver.solve_nets(&[(signal, 1.0)]).map_err(|e| wrong(&e))?;
        let heights = discrete.grid().y_lines();
        // With the thickness of its copper, a row belongs to the part past it
        let is_past = |z: f64, one: usize, other: usize| {
            if one < other { z >= self.rows[one].z[0] - 1e-9 } else { z <= self.rows[one].z[1] + 1e-9 }
        };
        let mut out = [0.0; 3];
        for &(i, j) in discrete.net_nodes(signal) {
            let z = heights[j];
            let part = if from == to || is_past(z, to, from) { 2 } else if is_past(z, from, to) { 0 } else { 1 };
            out[part] += field.node_charge(i, j);
        }
        Ok(out)
    }
}
