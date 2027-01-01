//! Where the heat goes: along the copper and dielectric of each sheet, through the stack and its barrels, and to the air.

use std::collections::HashMap;

use super::{barrels_on, coverage::{covered, of_cells}, footprint_of, grid_over, middle};
use crate::{
    BarrelId, ContinuousScene25d, ElectrothermalError, HeatSheet, Layer, LayerId, MaterialId, Pads,
    network::{Between, Contact, Exposed, Grid, LinkPlace, Mesh, Network, Post, PostLink, Sheet},
};

/// Where along each link the copper is measured. Gaps are often narrower than these cells, so one place would miss some.
const CUTS: [f64; 3] = [1.0 / 6.0, 0.5, 5.0 / 6.0];
/// Two sheets are never closer than this (metres), or there would be no limit to what flows between them.
const MIN_DISTANCE_M: f64 = 1e-6;

/// All sheets and what is between them, as a network that heat flows in.
#[derive(Clone, Debug)]
pub struct ThermalMesh {
    pub grid: Grid,
    /// The sheets from the top. The dielectrics are shared out to those next to them.
    pub layers: Vec<LayerId>,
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
        let grid = grid_over(min, max, cell_m, layers.len())?;
        let is_inside = |node: usize| scene.outline.as_ref().is_none_or(|outline| outline.contains_point(grid.position(node)));
        let is_inside: Vec<bool> = (0..grid.nodes()).map(is_inside).collect();
        if !is_inside.contains(&true) {
            return Err(ElectrothermalError::InvalidScene("the cells for the temperature are larger than what is there".into()));
        }

        // With a dielectric, there is something everywhere. Without, only where there is copper
        let is_bare = scene.layers().iter().all(|layer| layer.fill == MaterialId::AIR);
        let copper = |id: LayerId, at: f64| covered(&scene.layers()[id.index()].ops, &grid, at, 1, |_| Some(0)).remove(0);
        let shares: Vec<Vec<f64>> = (layers.iter())
            .map(|&id| {
                let mut shares = if is_bare { of_cells(&scene.layers()[id.index()].ops, &grid) } else { vec![1.0; grid.nodes()] };
                shares.iter_mut().zip(&is_inside).filter(|(_, is_inside)| !**is_inside).for_each(|(share, _)| *share = 0.0);
                shares
            })
            .collect();
        let is_there: Vec<Vec<bool>> = shares.iter().map(|shares| shares.iter().map(|&share| share > 0.0).collect()).collect();

        let sheets = layers.iter().zip(&is_there).enumerate().map(|(at, (&id, is_there))| {
            let layer = &scene.layers()[id.index()];
            let through_fill = along_fill(scene, &layers, at);
            let through_copper = layer.conductor.map_or(0.0, |id| scene.material(id).heat_w_mk[1]) * layer.thickness_m;
            // The parts of a link are in series
            let mut resistances = [vec![0.0; grid.nodes()], vec![0.0; grid.nodes()]];
            for cut in CUTS {
                for (resistances, shares) in resistances.iter_mut().zip(copper(id, cut)) {
                    for (resistance, share) in resistances.iter_mut().zip(shares) {
                        *resistance += 1.0 / (CUTS.len() as f64 * (through_fill + share * through_copper));
                    }
                }
            }
            let [x, y] = resistances;
            let between = |resistances: Vec<f64>, step: usize| {
                let is_link = |node: usize| is_there[node] && is_there.get(node + step).is_some_and(|&is| is);
                (resistances.into_iter().enumerate()).map(|(node, r)| if is_link(node) { 1.0 / r } else { 0.0 }).collect()
            };
            Sheet { to_next_x: between(x, 1), to_next_y: between(y, grid.nx) }
        });
        let sheets = sheets.collect();

        let area = grid.cell_m * grid.cell_m;
        let between = (1..layers.len()).map(|at| {
            let conductance = area / resistance_between(scene, layers[at - 1], layers[at]);
            let both = is_there[at - 1].iter().zip(&is_there[at]).map(|(&a, &b)| if a && b { conductance } else { 0.0 });
            Between { sheets: [at - 1, at], conductance: both.collect() }
        });
        let between = between.collect();
        // What the sheets before it leave open. With a dielectric, that is nothing
        let exposed = [false, true].into_iter().flat_map(|is_bottom| {
            let mut open = vec![1.0; grid.nodes()];
            let mut sheets: Vec<usize> = (0..layers.len()).collect();
            if is_bottom {
                sheets.reverse();
            }
            let shares = &shares;
            let exposed: Vec<Exposed> = (sheets.into_iter())
                .map(|sheet| {
                    let taken = open.iter_mut().zip(&shares[sheet]).map(|(open, &share)| {
                        let own = f64::min(*open, share);
                        *open -= own;
                        own * area
                    });
                    Exposed { sheet, face: usize::from(is_bottom), area_m2: taken.collect() }
                })
                .collect();
            exposed
        });
        let exposed = exposed.collect();

        let (mut posts, mut links, mut post_barrels) = (Vec::new(), Vec::new(), Vec::new());
        for (id, [first, last]) in barrels_on(scene, &layers) {
            let barrel = &scene.barrels()[id.index()];
            for sheet in first..=last {
                posts.push(Post { contacts: vec![Contact { sheet, footprint: footprint_of(scene, id) }] });
                post_barrels.push(id);
                if sheet > first {
                    let length = scene.distance_m(layers[sheet - 1], layers[sheet]);
                    let conductance = scene.material(barrel.material).heat_w_mk[0] * barrel.section_m2() / length;
                    links.push(PostLink { posts: [posts.len() - 2, posts.len() - 1], conductance });
                }
            }
        }

        let mesh = Mesh::new(&Network { grid, sheets, posts, links, joins: Vec::new(), watched: 0, between, exposed });
        let mut thermal = Self { grid, layers, is_there, mesh, post_barrels, sources: Vec::new(), resistor_ends: Vec::new() };
        thermal.sources = scene.heat_sources().iter().map(|source| thermal.unknowns_on(&source.pads)).collect();
        let ends = scene.resistors().iter().map(|resistor| resistor.ends.each_ref().map(|end| thermal.unknowns_on(&end.pads)));
        thermal.resistor_ends = ends.collect();
        Ok(thermal)
    }

    /// How many nodes there are, and how many resistors between them.
    pub fn size(&self) -> [usize; 2] {
        [self.mesh.unknowns(), self.mesh.links.len()]
    }

    /// The network as it is solved, for each of [`Self::layers`].
    pub fn sheets(&self) -> Vec<HeatSheet> {
        let nodes = self.grid.nodes();
        let mut resistances = vec![[(); 3].map(|()| vec![f32::NAN; nodes]); self.layers.len()];
        for link in &self.mesh.links {
            let (sheet, node, way) = match link.place {
                LinkPlace::Sheet { sheet, node, is_y } => (sheet, node, usize::from(is_y)),
                // The first of them is between the first two sheets
                LinkPlace::Between { index, node } => (index, node, 2),
                LinkPlace::Posts(_) => continue,
            };
            resistances[sheet as usize][way][node as usize] = (1.0 / link.conductance) as f32;
        }
        let mut barrel_of: HashMap<u32, BarrelId> = HashMap::new();
        for (post, &barrel) in self.post_barrels.iter().enumerate() {
            barrel_of.entry(self.mesh.at_post(post)).or_insert(barrel);
        }
        let sheet = |(index, (&layer, resistance_k_w)): (usize, (&LayerId, [Vec<f32>; 3]))| {
            let joined = |node: usize| Some((node as u32, *barrel_of.get(&self.mesh.at_node(index, node)?)?));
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
        self.mesh.at_node(sheet, node)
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
            unknowns.extend(inside.filter_map(|node| self.mesh.at_node(sheet, node)));
            if unknowns.len() == before {
                unknowns.extend(self.unknown_at(sheet, middle(shape)));
            }
        }
        unknowns
    }
}

fn is_dielectric(layer: &&Layer) -> bool {
    layer.conductor.is_none()
}

/// How well heat goes along what is not copper at one of the sheets, for a strip as wide as it is long (W/K). It has half
/// of the dielectric to the next sheet, or all up to the face.
fn along_fill(scene: &ContinuousScene25d, sheets: &[LayerId], at: usize) -> f64 {
    let all = scene.layers();
    let along = |layer: &Layer| scene.material(layer.fill).heat_w_mk[1] * layer.thickness_m;
    let dielectrics = |layers: &[Layer]| layers.iter().filter(is_dielectric).map(along).sum::<f64>();
    let own = sheets[at].index();
    let above = if at == 0 { dielectrics(&all[..own]) } else { 0.5 * dielectrics(&all[sheets[at - 1].index()..own]) };
    let below = match sheets.get(at + 1) {
        Some(next) => 0.5 * dielectrics(&all[own..next.index()]),
        None => dielectrics(&all[own..]),
    };
    above + below + along(&all[own])
}

/// Of a square metre of what is between two sheets (K m²/W).
fn resistance_between(scene: &ContinuousScene25d, upper: LayerId, lower: LayerId) -> f64 {
    let through = |layer: &Layer| scene.material(layer.fill).heat_w_mk[0];
    let layers = &scene.layers()[upper.index()..lower.index()];
    let sum: f64 = layers.iter().filter(is_dielectric).map(|layer| layer.thickness_m / through(layer)).sum();
    sum.max(MIN_DISTANCE_M / through(&layers[0]))
}
