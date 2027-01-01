//! The scene as sheets that current flows in.
//!
//! @design(solver/electrothermal_25d#from-shapes-to-resistors)

use std::collections::HashMap;

use super::{barrels_on, coverage::covered, footprint_of, grid_over};
use crate::{
    BarrelId, Contact, ContinuousScene25d, ElectrothermalError, JoinedBy, LayerId, NetId, PortId, ResistorId, Side,
    network::{self, Footprint, Grid, Mesh, Network, Post, PostLink, Sheet},
};

/// One net on one sheet.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetMesh {
    pub layer: LayerId,
    pub net: NetId,
    /// How much of the side between each cell and the next is copper, from 0 to 1: in x, and in y. The last of a row or a
    /// column has none.
    pub covered: [Vec<f64>; 2],
    /// At 20 °C (S/m).
    pub conductivity_s_m: f64,
    pub thickness_m: f64,
    pub(crate) resistance_per_k: f64,
}

impl SheetMesh {
    pub(crate) fn per_square_s(&self) -> f64 {
        self.conductivity_s_m * self.thickness_m
    }
}

/// What a conductance that isn't in a sheet is of.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LinkOf {
    /// Between two of the sheets from the top.
    Barrel { barrel: BarrelId, from: usize },
    Resistor(ResistorId),
}

/// All nets that have a port or a resistor, as resistors from cell to cell.
#[derive(Clone, Debug)]
pub struct ElectricalMesh {
    pub grid: Grid,
    pub sheets: Vec<SheetMesh>,
    pub(crate) mesh: Mesh,
    /// By [`PostLink`].
    pub(crate) link_ofs: Vec<LinkOf>,
    /// What each post is of. Those of the ports come first, in the order of [`Self::pins`].
    pub(crate) post_ofs: Vec<JoinedBy>,
    /// The contacts of all ports, where the last number is the place of a contact on its side.
    pub(crate) pins: Vec<(PortId, Side, usize)>,
    /// Those of a net that is here.
    pub(crate) barrels: Vec<BarrelId>,
}

impl ElectricalMesh {
    pub(super) fn new(scene: &ContinuousScene25d, cell_m: f64) -> Result<Option<Self>, ElectrothermalError> {
        scope::scope!("ElectricalMesh::new");
        let ends = || scene.resistors().iter().flat_map(|resistor| &resistor.ends);
        let contacts: Vec<&Contact> = scene.ports().iter().flat_map(|port| port.contacts()).chain(ends()).collect();
        let mut nets: Vec<NetId> = contacts.iter().map(|contact| contact.net).collect();
        nets.sort_unstable();
        nets.dedup();
        if nets.is_empty() {
            return Ok(None);
        }
        let index_of = |net: Option<NetId>| net.and_then(|net| nets.binary_search(&net).ok());
        let order: Vec<LayerId> = scene.sheets().map(|(id, _)| id).collect();
        let Some((min, max)) = scene.bounds_of(|net| index_of(net).is_some()) else {
            let names = scene.ports().iter().map(|port| &port.name);
            let first = names.chain(scene.resistors().iter().map(|resistor| &resistor.name)).next();
            return Err(ElectrothermalError::NotOnCopper(first.cloned().unwrap_or_default()));
        };
        let grid = grid_over(min, max, cell_m, order.len() * nets.len())?;

        let mut sheets = Vec::new();
        let mut sheet_at = HashMap::new();
        for (id, layer) in scene.sheets() {
            let Some(material) = layer.conductor.map(|id| scene.material(id)) else { continue };
            for (&net, covered) in nets.iter().zip(covered(&layer.ops, &grid, 0.5, nets.len(), index_of)) {
                let is_of_net = |op: &crate::SheetOp| matches!(op, crate::SheetOp::Add { net: Some(of), .. } if *of == net);
                if layer.ops.iter().any(is_of_net) {
                    sheet_at.insert((net, id), sheets.len());
                    sheets.push(SheetMesh {
                        layer: id,
                        net,
                        covered,
                        conductivity_s_m: material.conductivity_s_m,
                        thickness_m: layer.thickness_m,
                        resistance_per_k: material.resistance_per_k,
                    });
                }
            }
        }
        let conducting = sheets.iter().map(|sheet| {
            let [to_next_x, to_next_y] =
                [0, 1].map(|axis: usize| sheet.covered[axis].iter().map(|share| share * sheet.per_square_s()).collect());
            Sheet { to_next_x, to_next_y }
        });
        let conducting = conducting.collect();

        let on_sheet = |net: NetId, layer: LayerId, footprint: Footprint| {
            sheet_at.get(&(net, layer)).map(|&sheet| network::Contact { sheet, footprint })
        };
        let mut posts: Vec<Post> = Vec::new();
        for contact in &contacts {
            let pads = contact.pads.iter().filter_map(|(layer, shape)| on_sheet(contact.net, *layer, Footprint::Area(shape.clone())));
            posts.push(Post { contacts: pads.collect() });
        }
        let mut pins = Vec::new();
        for (index, port) in scene.ports().iter().enumerate() {
            let of_side = |side| (0..port.side(side).len()).map(move |contact| (PortId(index as u32), side, contact));
            pins.extend(Side::BOTH.into_iter().flat_map(of_side));
        }
        // The part joins the pins of a side
        let joins = (1..pins.len()).filter(|&k| pins[k].2 > 0).map(|k| [k - 1, k]).collect();
        let mut post_ofs: Vec<JoinedBy> = pins.iter().map(|&(port, side, _)| JoinedBy::Port(port, side)).collect();
        let (mut links, mut link_ofs) = (Vec::new(), Vec::new());
        for (index, resistor) in scene.resistors().iter().enumerate() {
            let (id, first) = (ResistorId(index as u32), post_ofs.len());
            post_ofs.extend([JoinedBy::Resistor(id); 2]);
            links.push(PostLink { posts: [first, first + 1], conductance: 1.0 / resistor.resistance_ohm });
            link_ofs.push(LinkOf::Resistor(id));
        }
        let mut barrels = Vec::new();
        for (id, [first, last]) in barrels_on(scene, &order) {
            let barrel = &scene.barrels()[id.index()];
            let Some(net) = barrel.net.filter(|&net| index_of(Some(net)).is_some()) else { continue };
            barrels.push(id);
            for at in first..=last {
                let contact = on_sheet(net, order[at], footprint_of(scene, id));
                posts.push(Post { contacts: contact.into_iter().collect() });
                post_ofs.push(JoinedBy::Barrel(id));
                if at > first {
                    let length = scene.distance_m(order[at - 1], order[at]);
                    let along = scene.along(barrel).map(|(material, section)| material.conductivity_s_m * section);
                    let conductance = along.sum::<f64>() / length;
                    links.push(PostLink { posts: [posts.len() - 2, posts.len() - 1], conductance });
                    link_ofs.push(LinkOf::Barrel { barrel: id, from: at - 1 });
                }
            }
        }

        let mesh = Mesh::new(&Network { grid, sheets: conducting, posts, links, joins, watched: pins.len(), between: vec![], exposed: vec![] });
        for (post, of) in post_ofs.iter().enumerate().take(contacts.len()) {
            if !mesh.touches(post).contains(&true) {
                let name = match of {
                    JoinedBy::Resistor(id) => scene.resistors()[id.index()].name.clone(),
                    JoinedBy::Port(id, _) => scene.ports()[id.index()].name.clone(),
                    JoinedBy::Barrel(_) => String::new(),
                };
                return Err(ElectrothermalError::NotOnCopper(name));
            }
        }
        Ok(Some(Self { grid, sheets, mesh, link_ofs, post_ofs, pins, barrels }))
    }

    /// How many nodes there are, and how many resistors between them.
    pub fn size(&self) -> [usize; 2] {
        [self.mesh.unknowns(), self.mesh.links.len()]
    }
}
