//! The board as a scene for the solver, which knows no boards.
//!
//! @design(analysis/board_power#how-it-is-solved)

use std::collections::BTreeSet;

use electrothermal_25d::{
    Barrel, BarrelId, Contact, ContinuousScene25d, Cooling, LayerId, Material25d, MaterialId, NetId, OperatingPoint, Pads,
    PlanarShape, SheetMap,
};
use pcb_import::{CopperFeature, DrillHole, PcbBoard, Polarity, geometry::sample_layer_point};

use crate::{LayerMap, Place, PowerConfig, PowerError, port};

/// A board and what is put on it, as the solver takes them. Both can be changed before they are solved.
///
/// A [`LayerId`] is the index of a row of the stackup. The ids of the ports and the resistors are the places in the lists of
/// the config.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardScene {
    pub scene: ContinuousScene25d,
    pub point: OperatingPoint,
    /// The index into [`PcbBoard::drills`] of each [`BarrelId`]. A barrel that is added to the scene later needs none.
    pub drills: Vec<usize>,
    /// For each port, the index of the one that feeds it. `None` if it is a supply, or only measures.
    pub fed_by: Vec<Option<usize>>,
}

impl BoardScene {
    pub fn new(board: &PcbBoard, config: &PowerConfig) -> Result<Self, PowerError> {
        scope::scope!("BoardScene::new");
        config.validate()?;
        let mut scene = ContinuousScene25d::new();
        // In the order of their names, which the results are in too
        let of_shapes = board.layers.iter().flat_map(|layer| &layer.features).map(|feature| &feature.net);
        let names: BTreeSet<&str> = of_shapes.chain(board.drills.iter().map(|hole| &hole.net)).flatten().map(String::as_str).collect();
        names.iter().for_each(|name| _ = scene.add_net(*name));
        let names: Vec<&str> = names.into_iter().collect();
        let net_of = |name: &str| names.binary_search(&name).ok().map(|index| NetId(index as u32));

        let coppers = add_layers(&mut scene, board, config);
        scene.outline = (board.outline.len() >= 3)
            .then(|| PlanarShape::Polygon { outer: board.outline.clone(), holes: board.cutouts.clone() });
        for layer in &board.layers {
            let id = LayerId(layer.stackup_row as u32);
            for feature in &layer.features {
                match feature.polarity {
                    Polarity::Dark => scene.add_shape(id, feature.net.as_deref().and_then(net_of), feature.shape.clone()),
                    Polarity::Clear => scene.remove_shape(id, feature.shape.clone()),
                }
            }
        }

        let mut drills = Vec::new();
        for (index, hole) in board.drills.iter().enumerate() {
            let Some([from, to]) = rows_reached(board, hole) else { continue };
            let Some(material) = coppers[from] else { continue };
            scene.add_barrel(Barrel {
                ends: hole.ends(),
                // That of the outside of the barrel
                diameter_m: hole.drill_diameter_m,
                wall_m: config.plating_m.min(0.5 * hole.drill_diameter_m),
                material,
                layers: [from, to].map(|row| LayerId(row as u32)),
                net: hole.net.as_deref().and_then(net_of),
            });
            drills.push(index);
        }

        let contact = |place: &Place| {
            let (net, pads) = pads_of(board, place);
            let net = net.and_then(|net| net_of(&net)).ok_or_else(|| PowerError::NotOnCopper(place.label()))?;
            Ok::<_, PowerError>(Contact { net, pads })
        };
        let fed_by = port::fed_by(board, config)?;
        let heat_of_loads = port::heat_of_loads(config, &fed_by);
        let mut point = OperatingPoint::default();
        for port in &config.ports {
            let side = |places: &[Place]| places.iter().map(contact).collect::<Result<Vec<_>, _>>();
            let id = scene.add_port(port.label(), side(&port.plus)?, side(&port.minus)?);
            point.drives.push((id, port.drive));
        }
        for part in &config.parts {
            let [a, b] = &part.ends;
            scene.add_resistor(format!("{} to {}", a.label(), b.label()), [contact(a)?, contact(b)?], part.resistance_ohm);
        }
        if let Some(heat) = &config.heat {
            for source in heat.sources.iter().chain(&heat_of_loads) {
                let (_, pads) = pads_of(board, &source.place);
                if pads.is_empty() {
                    return Err(PowerError::NotOnCopper(source.place.label()));
                }
                let id = scene.add_heat_source(source.place.label(), pads);
                point.heat_w.push((id, source.power_w));
            }
            point.cooling = Some(Cooling { ambient_c: heat.ambient_c, to_air_w_m2k: heat.to_air_w_m2k });
        }
        Ok(Self { scene, point, drills, fed_by })
    }

    pub(crate) fn net_name(&self, net: NetId) -> String {
        self.scene.nets()[net.index()].clone()
    }

    pub(crate) fn layer_map(&self, sheet: SheetMap) -> LayerMap {
        LayerMap { row: sheet.layer.index(), net: self.net_name(sheet.net), sheet }
    }

    /// What was drilled for a barrel, as the index into [`PcbBoard::drills`]. `None` if it was added to the scene.
    pub fn drill_of(&self, barrel: BarrelId) -> Option<usize> {
        self.drills.get(barrel.index()).copied()
    }
}

/// The rows of the stackup, and what the copper of each is made of.
fn add_layers(scene: &mut ContinuousScene25d, board: &PcbBoard, config: &PowerConfig) -> Vec<Option<MaterialId>> {
    let heat = config.heat.clone().unwrap_or_default();
    let [through, along] = heat.dielectric_w_mk;
    let dielectric = scene.add_material(Material25d::insulator("Dielectric", through, along));
    let has_shapes = |row: usize| board.layers.iter().any(|layer| layer.stackup_row == row);
    let mut coppers = Vec::new();
    for (index, row) in board.stackup.layers.iter().enumerate() {
        let conductivity = row.conductivity_s_m().filter(|_| has_shapes(index));
        coppers.push(conductivity.map(|conductivity| {
            scene.add_material(Material25d {
                name: format!("Copper of {}", row.name),
                conductivity_s_m: conductivity.into(),
                heat_w_mk: [heat.copper_w_mk; 2],
                ..Material25d::copper()
            })
        }));
        match coppers[index] {
            Some(copper) => scene.add_sheet(&row.name, copper, dielectric, row.thickness_m),
            None => scene.add_dielectric(&row.name, dielectric, row.thickness_m),
        };
    }
    coppers
}

/// The first and the last row with copper that a plated hole joins. `None` if it isn't a barrel in the scene.
pub fn rows_reached(board: &PcbBoard, hole: &DrillHole) -> Option<[usize; 2]> {
    let [mut top, mut bottom] = [hole.start_layer.min(hole.end_layer), hole.start_layer.max(hole.end_layer)];
    if let Some(stop) = hole.backdrill_to_layer {
        // The end that is drilled out is the one that is closer
        if stop.abs_diff(bottom) <= stop.abs_diff(top) { bottom = bottom.min(stop) } else { top = top.max(stop) }
    }
    let reached = || board.layers.iter().map(|layer| layer.stackup_row).filter(|row| (top..=bottom).contains(row));
    let rows = [reached().min()?, reached().max()?];
    (hole.plated && rows[0] < rows[1] && hole.drill_diameter_m > 0.0).then_some(rows)
}

/// The net that a place is on.
pub(crate) fn net_of_place(board: &PcbBoard, place: &Place) -> Option<String> {
    pads_of(board, place).0
}

/// The pads of a place, and the first net that they name.
fn pads_of(board: &PcbBoard, place: &Place) -> (Option<String>, Pads) {
    let of_features = |is_of_place: &dyn Fn(&CopperFeature) -> bool| {
        let (mut net, mut pads) = (None, Pads::new());
        for layer in &board.layers {
            for feature in layer.features.iter().filter(|f| f.polarity == Polarity::Dark && is_of_place(f)) {
                pads.push((LayerId(layer.stackup_row as u32), feature.shape.clone()));
                net = net.or_else(|| feature.net.clone());
            }
        }
        (net, pads)
    };
    match place {
        Place::Pin(name) => of_features(&|feature| {
            let (Some(refdes), Some(pin)) = (&feature.refdes, &feature.pin) else { return false };
            name.strip_prefix(refdes.as_str()).and_then(|rest| rest.strip_prefix('.')) == Some(pin.as_str())
        }),
        Place::Part(name) => of_features(&|feature| feature.refdes.as_ref() == Some(name) && feature.pin.is_some()),
        Place::Spot { position_m, row, diameter_m } => {
            let found = board.layer_by_row(*row).and_then(|layer| sample_layer_point(&layer.features, *position_m));
            let Some((net, _)) = found else { return (None, Pads::new()) };
            let pad = (LayerId(*row as u32), PlanarShape::circle(*position_m, 0.5 * diameter_m));
            (net.map(str::to_owned), vec![pad])
        }
    }
}
