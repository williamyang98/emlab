//! The board as sheets that current flows in, and the solution as currents and voltages.

use std::collections::HashMap;

use pcb_import::{CopperShape, PcbBoard};
use sheet_25d::{Contact, Footprint, Grid, LinkPlace, Mesh, Post, PostLink, Scene, Sheet, SheetError, Solver};

use crate::{
    Drive, JoinedBy, PowerConfig, PowerError,
    copper::{Barrel, IsInside, Pads, covered, distance_m, from_top, is_inside},
};

/// Of copper, for each degree from 20 °C (1/K).
const RESISTANCE_PER_K: f64 = 0.00393;
const REFERENCE_C: f64 = 20.0;

/// How many times the resistance at 20 °C copper has at this temperature.
pub(crate) fn resistance_at(celsius: f64) -> f64 {
    1.0 + RESISTANCE_PER_K * (celsius - REFERENCE_C)
}

/// One layer of one net.
pub(crate) struct NetSheet {
    /// Index into [`PcbBoard::layers`].
    pub layer: usize,
    pub net: String,
    /// Of the copper at 20 °C (S).
    pub per_square_s: f64,
}

pub(crate) enum LinkKind {
    /// Of a barrel, and between which of the layers from the top it is.
    Barrel { barrel: usize, from: usize },
    /// Of [`PowerConfig::parts`].
    Part(usize),
}

/// Where the power of a link is lost, for the temperature.
#[derive(Clone, Copy)]
pub(crate) struct Spot {
    /// Place among the layers from the top.
    pub layer: usize,
    pub position: [f64; 2],
}

pub(crate) struct Electrical {
    pub mesh: Mesh,
    pub sheets: Vec<NetSheet>,
    pub barrels: Vec<Barrel>,
    pub link_kinds: Vec<LinkKind>,
    /// What each post is of.
    pub post_kinds: Vec<JoinedBy>,
    /// The post of each terminal.
    pub terminals: Vec<usize>,
    /// The net of each terminal.
    pub nets: Vec<String>,
    /// The ends of each of [`PowerConfig::parts`].
    pub part_pads: Vec<[Pads; 2]>,
    /// The layers of the board from the top.
    pub order: Vec<usize>,
    /// Of each link at 20 °C (S).
    cold: Vec<f64>,
    solver: Solver,
}

pub(crate) struct Solved {
    pub voltages: Vec<f64>,
    /// Of each link of the mesh, at its temperature (S).
    pub conductances: Vec<f64>,
}

impl Solved {
    /// From the first unknown of a link to the second (A).
    pub fn current(&self, mesh: &Mesh, link: usize) -> f64 {
        let [a, b] = mesh.links[link].unknowns.map(|unknown| self.voltages[unknown as usize]);
        let current = (a - b) * self.conductances[link];
        if current.is_finite() { current } else { 0.0 }
    }

    /// Lost in a link (W).
    pub fn power(&self, mesh: &Mesh, link: usize) -> f64 {
        self.current(mesh, link).powi(2) / self.conductances[link]
    }
}

impl Electrical {
    pub fn new(board: &PcbBoard, config: &PowerConfig) -> Result<Self, PowerError> {
        scope::scope!("Electrical::new");
        let order = from_top(board);
        let pads: Vec<Pads> =
            config.terminals.iter().map(|terminal| Pads::new(board, &terminal.place)).collect::<Result<_, _>>()?;
        let part_pads: Vec<[Pads; 2]> = (config.parts.iter())
            .map(|part| Ok([Pads::new(board, &part.ends[0])?, Pads::new(board, &part.ends[1])?]))
            .collect::<Result<_, PowerError>>()?;

        let net_of = |pads: &Pads| pads.net.clone().unwrap_or_default();
        let nets: Vec<String> = pads.iter().map(net_of).collect();
        let mut used: Vec<String> = nets.iter().cloned().chain(part_pads.iter().flatten().map(net_of)).collect();
        used.sort_unstable();
        used.dedup();
        let is_used = |net: &Option<String>| net.as_ref().is_some_and(|net| used.contains(net));
        let (mut min, mut max) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for feature in board.layers.iter().flat_map(|layer| &layer.features).filter(|feature| is_used(&feature.net)) {
            let (from, to) = feature.shape.aabb();
            for k in 0..2 {
                (min[k], max[k]) = (min[k].min(from[k]), max[k].max(to[k]));
            }
        }
        let grid = Grid::over(min, max, config.cell_m);

        let mut sheets = Vec::new();
        let mut conducting = Vec::new();
        // For each net, those of its sheets by layer
        let mut sheet_at: HashMap<(&str, usize), usize> = HashMap::new();
        for &layer in &order {
            let copper = &board.layers[layer];
            let row = &board.stackup.layers[copper.stackup_row];
            let per_square_s = f64::from(row.conductivity_s_m().unwrap_or(0.0)) * row.thickness_m;
            let index_of = |net: Option<&str>| used.iter().position(|used| Some(used.as_str()) == net);
            let shares = covered(copper, &grid, 0.5, used.len(), index_of);
            for (net, [x, y]) in used.iter().zip(shares) {
                if !copper.features.iter().any(|feature| feature.net.as_deref() == Some(net)) {
                    continue;
                }
                let scaled = |shares: Vec<f64>| shares.into_iter().map(|share| share * per_square_s).collect();
                sheet_at.insert((net, layer), sheets.len());
                conducting.push(Sheet { to_next_x: scaled(x), to_next_y: scaled(y) });
                sheets.push(NetSheet { layer, net: net.clone(), per_square_s });
            }
        }

        let all_pads: Vec<&Pads> = pads.iter().chain(part_pads.iter().flatten()).collect();
        let tests: Vec<Vec<IsInside<'_>>> =
            all_pads.iter().map(|pads| pads.shapes.iter().map(|(_, shape)| is_inside(shape)).collect()).collect();
        let mut posts: Vec<Post<'_>> = Vec::new();
        for (pads, tests) in all_pads.iter().zip(&tests) {
            let mut contacts = Vec::new();
            for ((layer, shape), contains) in pads.shapes.iter().zip(tests) {
                if let Some(&sheet) = pads.net.as_deref().and_then(|net| sheet_at.get(&(net, *layer))) {
                    let (min, max) = shape.aabb();
                    contacts.push(Contact { sheet, footprint: Footprint::Area { min, max, contains } });
                }
            }
            posts.push(Post { contacts });
        }

        let mut post_kinds: Vec<JoinedBy> = (0..pads.len()).map(JoinedBy::Terminal).collect();
        post_kinds.extend((0..config.parts.len()).flat_map(|part| [JoinedBy::Part(part); 2]));
        let mut links = Vec::new();
        let mut link_kinds = Vec::new();
        let count = pads.len();
        for (index, part) in config.parts.iter().enumerate() {
            let first = count + 2 * index;
            links.push(PostLink { posts: [first, first + 1], conductance: 1.0 / part.resistance_ohm });
            link_kinds.push(LinkKind::Part(index));
        }

        let barrels: Vec<Barrel> = (Barrel::all(board, &order, config.plating_m).into_iter())
            .filter(|barrel| is_used(&board.drills[barrel.drill].net))
            .collect();
        let shapes: Vec<CopperShape> = barrels.iter().map(|barrel| board.drills[barrel.drill].shape()).collect();
        let slots: Vec<IsInside<'_>> = shapes.iter().map(is_inside).collect();
        for (index, barrel) in barrels.iter().enumerate() {
            let hole = &board.drills[barrel.drill];
            let net = hole.net.as_deref().unwrap_or_default();
            let footprint = if hole.slot_half_m.is_some() {
                let (min, max) = shapes[index].aabb();
                Footprint::Area { min, max, contains: &slots[index] }
            } else {
                Footprint::Disc { center: hole.center, radius_m: 0.5 * hole.drill_diameter_m }
            };
            for at in barrel.layers[0]..=barrel.layers[1] {
                let sheet = sheet_at.get(&(net, order[at]));
                posts.push(Post { contacts: sheet.map(|&sheet| Contact { sheet, footprint }).into_iter().collect() });
                post_kinds.push(JoinedBy::Via(barrel.drill));
                if at == barrel.layers[0] {
                    continue;
                }
                let [upper, lower] = [order[at - 1], order[at]].map(|layer| board.layers[layer].stackup_row);
                let conductivity = f64::from(board.stackup.layers[upper].conductivity_s_m().unwrap_or(0.0));
                let conductance = conductivity * barrel.section_m2 / distance_m(board, upper, lower);
                links.push(PostLink { posts: [posts.len() - 2, posts.len() - 1], conductance });
                link_kinds.push(LinkKind::Barrel { barrel: index, from: at - 1 });
            }
        }

        let scene = Scene { grid, sheets: conducting, posts, links, between: Vec::new(), leaks: Vec::new() };
        let mesh = Mesh::new(&scene)?;
        let labels = (config.terminals.iter().map(|terminal| &terminal.place))
            .chain(config.parts.iter().flat_map(|part| &part.ends));
        for (post, place) in labels.enumerate() {
            if !mesh.touches(post).contains(&true) {
                return Err(PowerError::NotOnCopper(place.label()));
            }
        }

        // They borrow the pads
        drop(scene);
        drop(tests);

        let mut held: Vec<(u32, f64)> = Vec::new();
        let mut driven = Vec::new();
        for (post, terminal) in config.terminals.iter().enumerate() {
            let unknown = mesh.at_post(post);
            match terminal.drive {
                Drive::Current(_) => driven.push(unknown),
                Drive::Voltage(volts) => match held.iter().find(|(other, _)| *other == unknown) {
                    Some((_, other)) if *other != volts => {
                        let place = terminal.place.label();
                        return Err(PowerError::InvalidConfig(format!("'{place}' can't be at {volts} V and {other} V")));
                    }
                    Some(_) => {}
                    None => held.push((unknown, volts)),
                },
            }
        }
        let cold: Vec<f64> = mesh.links.iter().map(|link| link.conductance).collect();
        let held: Vec<u32> = held.into_iter().map(|(unknown, _)| unknown).collect();
        let solver = Solver::new(&mesh, &cold, &held, &driven)?;
        Ok(Self {
            mesh,
            sheets,
            barrels,
            link_kinds,
            post_kinds,
            terminals: (0..count).collect(),
            nets,
            part_pads,
            order,
            cold,
            solver,
        })
    }

    /// Where the two halves of the power of a link are lost. `None` for a part.
    pub fn spots(&self, board: &PcbBoard, link: usize) -> Option<[Spot; 2]> {
        match self.mesh.links[link].place {
            LinkPlace::Sheet { sheet, node, is_y } => {
                let layer = self.sheets[sheet as usize].layer;
                let layer = self.order.iter().position(|&other| other == layer)?;
                let next = node as usize + if is_y { self.mesh.grid.nx } else { 1 };
                Some([node as usize, next].map(|node| Spot { layer, position: self.mesh.grid.position(node) }))
            }
            LinkPlace::Posts(index) => match self.link_kinds[index as usize] {
                LinkKind::Barrel { barrel, from } => {
                    let position = board.drills[self.barrels[barrel].drill].center;
                    Some([from, from + 1].map(|layer| Spot { layer, position }))
                }
                LinkKind::Part(_) => None,
            },
            LinkPlace::Between { .. } => None,
        }
    }

    /// Solves with the copper at the temperature that `celsius` gives, or at 20 °C.
    pub fn solve(
        &mut self,
        board: &PcbBoard,
        config: &PowerConfig,
        celsius: Option<&dyn Fn(Spot) -> f64>,
    ) -> Result<Solved, PowerError> {
        let mut conductances = self.cold.clone();
        if let Some(celsius) = celsius {
            for (link, conductance) in conductances.iter_mut().enumerate() {
                if let Some([a, b]) = self.spots(board, link) {
                    *conductance /= resistance_at(0.5 * (celsius(a) + celsius(b)));
                }
            }
            self.solver.update(&self.mesh, &conductances)?;
        }
        let mut held: Vec<(u32, f64)> = Vec::new();
        let mut sources = vec![0.0; self.mesh.unknowns()];
        for (&post, terminal) in self.terminals.iter().zip(&config.terminals) {
            let unknown = self.mesh.at_post(post);
            match terminal.drive {
                Drive::Current(amps) => sources[unknown as usize] += amps,
                Drive::Voltage(volts) if held.iter().all(|(other, _)| *other != unknown) => held.push((unknown, volts)),
                Drive::Voltage(_) => {}
            }
        }
        let held: Vec<f64> = held.into_iter().map(|(_, volts)| volts).collect();
        let voltages = self.solver.solve(&self.mesh, &conductances, &held, &sources).map_err(|error| match error {
            SheetError::Unbalanced { unknown, excess } => {
                let post = self.terminals.iter().find(|&&post| self.mesh.at_post(post) == unknown);
                let terminal = post.map_or_else(String::new, |&post| config.terminals[post].place.label());
                PowerError::NoWayBack { terminal, excess_a: excess }
            }
            other => PowerError::Solver(other),
        })?;
        Ok(Solved { voltages, conductances })
    }
}
