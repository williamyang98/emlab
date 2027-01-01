//! Where the heat goes: along the copper and dielectric of each sheet, through the stack and its barrels, and to the air.
//!
//! @design(solver/electrothermal_25d#from-shapes-to-resistors)

use std::collections::HashMap;

use super::{barrels_on, coverage::{covered, of_cells}, footprint_of, grid_over, middle, stack::Stack};
use crate::{
    BarrelId, ContinuousScene25d, ElectrothermalError, HeatSheet, LayerId, MaterialId, Pads,
    network::{Between, Contact, Exposed, Grid, LinkPlace, Mesh, Network, Post, PostLink, Sheet},
};

/// Where along each link the copper is measured. Gaps are often narrower than these cells, so one place would miss some.
const CUTS: [f64; 3] = [1.0 / 6.0, 0.5, 5.0 / 6.0];
/// All sheets and what is between them, as a network that heat flows in.
///
/// It has a level of nodes at each sheet, and more within thick dielectrics, where heat spreads out on its way down.
#[derive(Clone, Debug)]
pub struct ThermalMesh {
    pub grid: Grid,
    /// The sheets from the top. Each has the dielectric next to it, unless that is thick.
    pub layers: Vec<LayerId>,
    /// The level of each sheet, from the top.
    level_of: Vec<usize>,
    /// Also those within dielectrics.
    pub levels: usize,
    /// By sheet, whether there is something at each node.
    pub(crate) is_there: Vec<Vec<bool>>,
    pub(crate) mesh: Mesh,
    /// The barrel that each post is a part of.
    post_barrels: Vec<BarrelId>,
    /// The unknowns that the power of each heat source, and of each end of each resistor, is shared out to.
    pub(crate) sources: Vec<Vec<u32>>,
    pub(crate) resistor_ends: Vec<[Vec<u32>; 2]>,
}

impl ThermalMesh {
    pub(super) fn new(scene: &ContinuousScene25d, cell_m: f64) -> Result<Self, ElectrothermalError> {
        scope::scope!("ThermalMesh::new");
        let layers: Vec<LayerId> = scene.sheets().map(|(id, _)| id).collect();
        let bounds = scene.outline.as_ref().map(|outline| outline.aabb()).or_else(|| scene.bounds_of(|_| true));
        let (min, max) = bounds.ok_or_else(|| ElectrothermalError::InvalidScene("there is no outline and no copper".into()))?;
        // With a dielectric, there is something everywhere. Without, only where there is copper
        let is_bare = scene.layers().iter().all(|layer| layer.fill == MaterialId::AIR);
        let stack = Stack::new(scene, &layers, (!is_bare).then_some(cell_m));
        let levels = &stack.levels;
        let grid = grid_over(min, max, cell_m, levels.len())?;
        let is_inside = |node: usize| scene.outline.as_ref().is_none_or(|outline| outline.contains_point(grid.position(node)));
        let is_inside: Vec<bool> = (0..grid.nodes()).map(is_inside).collect();
        if !is_inside.contains(&true) {
            return Err(ElectrothermalError::InvalidScene("the cells for the temperature are larger than what is there".into()));
        }

        let copper = |id: LayerId, at: f64| covered(&scene.layers()[id.index()].ops, &grid, at, 1, |_| Some(0)).remove(0);
        let sheet_at = |level: usize| levels[level].sheet.map(|sheet| layers[sheet]);
        let shares: Vec<Vec<f64>> = (0..levels.len())
            .map(|level| {
                let mut shares = match sheet_at(level).filter(|_| is_bare) {
                    Some(id) => of_cells(&scene.layers()[id.index()].ops, &grid),
                    None => vec![1.0; grid.nodes()],
                };
                shares.iter_mut().zip(&is_inside).filter(|(_, is_inside)| !**is_inside).for_each(|(share, _)| *share = 0.0);
                shares
            })
            .collect();
        let is_there: Vec<Vec<bool>> = shares.iter().map(|shares| shares.iter().map(|&share| share > 0.0).collect()).collect();

        let sheets = is_there.iter().enumerate().map(|(level, is_there)| {
            let fill_w_k = levels[level].along_w_k;
            let [x, y] = match sheet_at(level) {
                Some(id) => {
                    let layer = &scene.layers()[id.index()];
                    let copper_w_k = layer.conductor.map_or(0.0, |id| scene.material(id).heat_w_mk[1]) * layer.thickness_m;
                    // The parts of a link are in series
                    let mut resistances = [vec![0.0; grid.nodes()], vec![0.0; grid.nodes()]];
                    for cut in CUTS {
                        for (resistances, shares) in resistances.iter_mut().zip(copper(id, cut)) {
                            for (resistance, share) in resistances.iter_mut().zip(shares) {
                                *resistance += 1.0 / (CUTS.len() as f64 * (fill_w_k + share * copper_w_k));
                            }
                        }
                    }
                    resistances
                }
                None => [(); 2].map(|()| vec![1.0 / fill_w_k; grid.nodes()]),
            };
            let between = |resistances: Vec<f64>, step: usize| {
                let is_link = |node: usize| is_there[node] && is_there.get(node + step).is_some_and(|&is| is);
                (resistances.into_iter().enumerate()).map(|(node, r)| if is_link(node) { 1.0 / r } else { 0.0 }).collect()
            };
            Sheet { to_next_x: between(x, 1), to_next_y: between(y, grid.nx) }
        });
        let sheets = sheets.collect();

        let area = grid.cell_m * grid.cell_m;
        let between = (1..levels.len()).map(|at| {
            let conductance = area / stack.resistances[at - 1];
            let both = is_there[at - 1].iter().zip(&is_there[at]).map(|(&a, &b)| if a && b { conductance } else { 0.0 });
            Between { sheets: [at - 1, at], conductance: both.collect() }
        });
        let between = between.collect();
        // What the levels before it leave open. With a dielectric, that is nothing
        let exposed = [false, true].into_iter().flat_map(|is_bottom| {
            let mut open = vec![1.0; grid.nodes()];
            let mut order: Vec<usize> = (0..levels.len()).collect();
            if is_bottom {
                order.reverse();
            }
            let shares = &shares;
            let exposed: Vec<Exposed> = (order.into_iter())
                .map(|level| {
                    let taken = open.iter_mut().zip(&shares[level]).map(|(open, &share)| {
                        let own = f64::min(*open, share);
                        *open -= own;
                        own * area
                    });
                    Exposed { sheet: level, face: usize::from(is_bottom), area_m2: taken.collect() }
                })
                .collect();
            exposed
        });
        let exposed = exposed.collect();

        let level_of: Vec<usize> = (0..levels.len()).filter(|&level| levels[level].sheet.is_some()).collect();
        let (mut posts, mut links, mut post_barrels) = (Vec::new(), Vec::new(), Vec::new());
        for (id, [first, last]) in barrels_on(scene, &layers) {
            let barrel = &scene.barrels()[id.index()];
            for level in level_of[first]..=level_of[last] {
                posts.push(Post { contacts: vec![Contact { sheet: level, footprint: footprint_of(scene, id) }] });
                post_barrels.push(id);
                if level > level_of[first] {
                    let length = levels[level].depth_m - levels[level - 1].depth_m;
                    let conductance = scene.along(barrel).map(|(material, section)| material.heat_w_mk[0] * section).sum::<f64>() / length;
                    links.push(PostLink { posts: [posts.len() - 2, posts.len() - 1], conductance });
                }
            }
        }

        let mesh = Mesh::new(&Network { grid, sheets, posts, links, joins: Vec::new(), watched: 0, between, exposed });
        let mut is_there = is_there;
        let mut is_sheet = levels.iter().map(|level| level.sheet.is_some());
        is_there.retain(|_| is_sheet.next() == Some(true));
        let (levels, sources, resistor_ends) = (levels.len(), Vec::new(), Vec::new());
        let mut thermal = Self { grid, layers, level_of, levels, is_there, mesh, post_barrels, sources, resistor_ends };
        thermal.sources = scene.heat_sources().iter().map(|source| thermal.unknowns_on(&source.pads)).collect();
        let ends = scene.resistors().iter().map(|resistor| resistor.ends.each_ref().map(|end| thermal.unknowns_on(&end.pads)));
        thermal.resistor_ends = ends.collect();
        Ok(thermal)
    }

    /// How many nodes there are, and how many resistors between them. Most can be within dielectrics.
    pub fn size(&self) -> [usize; 2] {
        [self.mesh.unknowns(), self.mesh.links.len()]
    }

    /// The network as it is solved, for each of [`Self::layers`].
    pub fn sheets(&self) -> Vec<HeatSheet> {
        let nodes = self.grid.nodes();
        let mut resistances = vec![[(); 3].map(|()| vec![f32::NAN; nodes]); self.layers.len()];
        for link in &self.mesh.links {
            let (level, node, way) = match link.place {
                LinkPlace::Sheet { sheet, node, is_y } => (sheet, node, usize::from(is_y)),
                // The first of them is between the first two levels
                LinkPlace::Between { index, node } => (index, node, 2),
                LinkPlace::Posts(_) => continue,
            };
            let Ok(sheet) = self.level_of.binary_search(&(level as usize)) else { continue };
            resistances[sheet][way][node as usize] = (1.0 / link.conductance) as f32;
        }
        let mut barrel_of: HashMap<u32, BarrelId> = HashMap::new();
        for (post, &barrel) in self.post_barrels.iter().enumerate() {
            barrel_of.entry(self.mesh.at_post(post)).or_insert(barrel);
        }
        let sheet = |(index, (&layer, resistance_k_w)): (usize, (&LayerId, [Vec<f32>; 3]))| {
            let joined = |node: usize| Some((node as u32, *barrel_of.get(&self.unknown(index, node)?)?));
            HeatSheet {
                layer,
                grid: self.grid,
                is_there: self.is_there[index].clone(),
                resistance_k_w,
                joined: (0..nodes).filter_map(joined).collect(),
            }
        };
        self.layers.iter().zip(resistances).enumerate().map(sheet).collect()
    }

    /// Of a node of one of [`Self::layers`]. `None` if nothing is there.
    pub(crate) fn unknown(&self, sheet: usize, node: usize) -> Option<u32> {
        self.mesh.at_node(self.level_of[sheet], node)
    }

    /// Of the node one level below one of [`Self::layers`], where [`HeatSheet::resistance_k_w`] goes to. `None` if nothing
    /// is there.
    pub(crate) fn unknown_below(&self, sheet: usize, node: usize) -> Option<u32> {
        let level = self.level_of[sheet] + 1;
        if level < self.levels { self.mesh.at_node(level, node) } else { None }
    }

    /// Of the node with something at it that is closest to `p`, on one of [`Self::layers`]. `None` if that is empty.
    pub(crate) fn unknown_at(&self, sheet: usize, p: [f64; 2]) -> Option<u32> {
        let is_there = &self.is_there[sheet];
        let nearest = self.grid.nearest(p);
        let node = if is_there[nearest] {
            nearest
        } else {
            let distance = |node: usize| {
                let q = self.grid.position(node);
                (p[0] - q[0]).hypot(p[1] - q[1])
            };
            (0..is_there.len()).filter(|&node| is_there[node]).min_by(|&a, &b| distance(a).total_cmp(&distance(b)))?
        };
        self.unknown(sheet, node)
    }

    /// Those in the pads, or the closest to one that is smaller than a cell.
    fn unknowns_on(&self, pads: &Pads) -> Vec<u32> {
        let mut unknowns = Vec::new();
        for (layer, shape) in pads {
            let sheet = self.layers.partition_point(|other| other < layer);
            let (min, max) = shape.aabb();
            // The shape decides about those on its edge
            let margin = 1e-6 * self.grid.cell_m;
            let near = self.grid.within(min.map(|x| x - margin), max.map(|x| x + margin));
            let inside = near.filter(|&node| self.is_there[sheet][node] && shape.contains_point(self.grid.position(node)));
            let before = unknowns.len();
            unknowns.extend(inside.filter_map(|node| self.unknown(sheet, node)));
            if unknowns.len() == before {
                unknowns.extend(self.unknown_at(sheet, middle(shape)));
            }
        }
        unknowns
    }
}
