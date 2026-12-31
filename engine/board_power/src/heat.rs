//! Where the heat goes: along the copper and dielectric of each layer, through the board and its vias, and to the air.

use pcb_import::{CopperShape, PcbBoard};
use sheet_25d::{Between, Contact, Footprint, Grid, Leak, Mesh, Post, PostLink, Scene, Sheet, Solver};

use crate::{
    HeatConfig, PowerError,
    copper::{Barrel, IsInside, Pads, covered, distance_m, from_top, is_inside},
    electrical::Spot,
};

/// Where along each link the copper is measured. Gaps are often narrower than these cells, so one place would miss some.
const CUTS: [f64; 3] = [1.0 / 6.0, 0.5, 5.0 / 6.0];

pub(crate) struct Heat {
    pub mesh: Mesh,
    /// The layers of the board from the top: there is a sheet for each.
    pub order: Vec<usize>,
    /// Whether each node is on the board.
    pub is_board: Vec<bool>,
    conductances: Vec<f64>,
    solver: Solver,
}

impl Heat {
    pub fn new(board: &PcbBoard, config: &HeatConfig, plating_m: f64) -> Result<Self, PowerError> {
        scope::scope!("Heat::new");
        let order = from_top(board);
        let (min, max) =
            board.bounds_m().ok_or_else(|| PowerError::InvalidConfig("the board has no outline and no copper".into()))?;
        let grid = Grid::over(min, max, config.cell_m);
        let is_board: Vec<bool> = if board.outline.len() < 3 {
            vec![true; grid.nodes()]
        } else {
            let shape = CopperShape::Polygon { outer: board.outline.clone(), holes: board.cutouts.clone() };
            (0..grid.nodes()).map(|node| shape.contains_point(grid.position(node))).collect()
        };
        if !is_board.contains(&true) {
            return Err(PowerError::InvalidConfig("the cells for the temperature are larger than the board".into()));
        }

        let rows = &board.stackup.layers;
        let row_of = |at: usize| board.layers[order[at]].stackup_row;
        // The dielectric between two copper layers, or from one to the face of the board
        let dielectric_m = |from: usize, to: usize| -> f64 {
            rows[from..to].iter().filter(|row| row.is_dielectric()).map(|row| row.thickness_m).sum()
        };
        let sheets = (0..order.len()).map(|at| {
            let above = if at == 0 { dielectric_m(0, row_of(0)) } else { 0.5 * dielectric_m(row_of(at - 1), row_of(at)) };
            let below = match at + 1 {
                next if next < order.len() => 0.5 * dielectric_m(row_of(at), row_of(next)),
                _ => dielectric_m(row_of(at), rows.len()),
            };
            let through_dielectric = config.dielectric_w_mk[1] * (above + below + rows[row_of(at)].thickness_m);
            let through_copper = config.copper_w_mk * rows[row_of(at)].thickness_m;
            // The parts of a link are in series
            let mut resistances = [vec![0.0; grid.nodes()], vec![0.0; grid.nodes()]];
            for cut in CUTS {
                let shares = covered(&board.layers[order[at]], &grid, cut, 1, |_| Some(0));
                for (resistances, shares) in resistances.iter_mut().zip(&shares[0]) {
                    for (resistance, share) in resistances.iter_mut().zip(shares) {
                        *resistance += 1.0 / (CUTS.len() as f64 * (through_dielectric + share * through_copper));
                    }
                }
            }
            let [x, y] = resistances;
            let between_boards = |resistances: Vec<f64>, step: usize| {
                let is_inside = |node: usize| is_board[node] && is_board.get(node + step).is_some_and(|&is| is);
                (resistances.into_iter().enumerate()).map(|(node, r)| if is_inside(node) { 1.0 / r } else { 0.0 }).collect()
            };
            Sheet { to_next_x: between_boards(x, 1), to_next_y: between_boards(y, grid.nx) }
        });
        let sheets: Vec<Sheet> = sheets.collect();

        let area = grid.cell_m * grid.cell_m;
        let on_board = |conductance: f64| is_board.iter().map(|&is| if is { conductance } else { 0.0 }).collect();
        let between = (1..order.len()).map(|at| {
            let thickness = dielectric_m(row_of(at - 1), row_of(at)).max(1e-6);
            Between { sheets: [at - 1, at], conductance: on_board(config.dielectric_w_mk[0] * area / thickness) }
        });
        let faces = [(0, config.to_air_w_m2k[0]), (order.len() - 1, config.to_air_w_m2k[1])];
        let leaks = faces.map(|(sheet, to_air)| Leak { sheet, conductance: on_board(to_air * area) });

        let barrels = Barrel::all(board, &order, plating_m);
        let shapes: Vec<CopperShape> = barrels.iter().map(|barrel| board.drills[barrel.drill].shape()).collect();
        let slots: Vec<IsInside<'_>> = shapes.iter().map(is_inside).collect();
        let (mut posts, mut links) = (Vec::new(), Vec::new());
        for (index, barrel) in barrels.iter().enumerate() {
            let hole = &board.drills[barrel.drill];
            let footprint = if hole.slot_half_m.is_some() {
                let (min, max) = shapes[index].aabb();
                Footprint::Area { min, max, contains: &slots[index] }
            } else {
                Footprint::Disc { center: hole.center, radius_m: 0.5 * hole.drill_diameter_m }
            };
            for sheet in barrel.layers[0]..=barrel.layers[1] {
                posts.push(Post { contacts: vec![Contact { sheet, footprint }] });
                if sheet > barrel.layers[0] {
                    let length = distance_m(board, row_of(sheet - 1), row_of(sheet));
                    let conductance = config.copper_w_mk * barrel.section_m2 / length;
                    links.push(PostLink { posts: [posts.len() - 2, posts.len() - 1], conductance });
                }
            }
        }

        let scene = Scene { grid, sheets, posts, links, between: between.collect(), leaks: leaks.into() };
        let mesh = Mesh::new(&scene)?;
        let conductances: Vec<f64> = mesh.links.iter().map(|link| link.conductance).collect();
        let solver = Solver::new(&mesh, &conductances, &[], &[])?;
        Ok(Self { mesh, order, is_board, conductances, solver })
    }

    /// The node on the board that is closest to `p`.
    fn node_at(&self, p: [f64; 2]) -> usize {
        let nearest = self.mesh.grid.nearest(p);
        if self.is_board[nearest] {
            return nearest;
        }
        let distance = |node: usize| {
            let q = self.mesh.grid.position(node);
            (p[0] - q[0]).hypot(p[1] - q[1])
        };
        let on_board = (0..self.is_board.len()).filter(|&node| self.is_board[node]);
        on_board.min_by(|&a, &b| distance(a).total_cmp(&distance(b))).unwrap_or(nearest)
    }

    fn unknown_at(&self, spot: Spot) -> usize {
        self.mesh.at_node(spot.layer, self.node_at(spot.position)).expect("every node on the board has a leak or a layer below") as usize
    }

    pub fn no_sources(&self) -> Vec<f64> {
        vec![0.0; self.mesh.unknowns()]
    }

    pub fn add(&self, sources: &mut [f64], spot: Spot, power_w: f64) {
        sources[self.unknown_at(spot)] += power_w;
    }

    /// Spreads the power over the pads of a part.
    pub fn add_to_pads(&self, sources: &mut [f64], pads: &Pads, power_w: f64) {
        let grid = &self.mesh.grid;
        let mut unknowns = Vec::new();
        for (layer, shape) in &pads.shapes {
            let layer = self.order.iter().position(|other| other == layer).unwrap_or(0);
            let (min, max) = shape.aabb();
            let inside: Vec<usize> = (0..grid.nodes())
                .filter(|&node| {
                    let p = grid.position(node);
                    self.is_board[node] && (0..2).all(|k| (min[k]..=max[k]).contains(&p[k])) && shape.contains_point(p)
                })
                .filter_map(|node| self.mesh.at_node(layer, node))
                .map(|unknown| unknown as usize)
                .collect();
            if inside.is_empty() {
                let position = [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])];
                unknowns.push(self.unknown_at(Spot { layer, position }));
            }
            unknowns.extend(inside);
        }
        for &unknown in &unknowns {
            sources[unknown] += power_w / unknowns.len() as f64;
        }
    }

    /// How much warmer than the air each unknown is (K).
    pub fn solve(&self, sources: &[f64]) -> Result<Vec<f64>, PowerError> {
        Ok(self.solver.solve(&self.mesh, &self.conductances, &[], sources)?)
    }

    pub fn rise_at(&self, rises: &[f64], spot: Spot) -> f64 {
        rises[self.unknown_at(spot)]
    }
}
