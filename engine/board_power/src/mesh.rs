//! The resistors that a board would be solved as, to look at before anything is calculated.

use electrothermal_25d::Mesher25d;
use pcb_import::PcbBoard;
use serde::{Deserialize, Serialize};

use crate::{BoardScene, LayerMap, PowerConfig, PowerError, results::network_size};

/// In cells. Where copper meets at a sharp angle, some cells are always joined a little too early.
const SHORTEST_GAP: f64 = 2.5;

/// Where the cells are too large to show a gap within a net, so that current can cross it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gap {
    /// In the stackup.
    pub row: usize,
    pub net: String,
    pub position_m: [f64; 2],
    /// About how far along it the cells are joined (metres).
    pub length_m: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerMesh {
    /// As those of a result without any current, where all voltages are 0.
    pub layers: Vec<LayerMap>,
    /// The longest first. Those of a cell or two are left out.
    pub gaps: Vec<Gap>,
}

impl PowerMesh {
    /// How many nodes there are, and how many resistors between them on the layers.
    pub fn network_size(&self) -> [usize; 2] {
        network_size(&self.layers)
    }
}

/// Makes the mesh of all nets that the config puts something on. It solves nothing, so the currents and voltages in it don't
/// matter.
pub fn mesh(board: &PcbBoard, config: &PowerConfig) -> Result<PowerMesh, PowerError> {
    scope::scope!("board_power::mesh");
    let scene = BoardScene::new(board, config)?;
    let mesher = Mesher25d { heat_cell_m: None, ..config.mesher() };
    let layers = mesher.mesh(&scene.scene)?.sheets_at_rest().into_iter().map(|sheet| scene.layer_map(sheet)).collect();
    let gaps = mesher.bridged_gaps(&scene.scene)?.into_iter().filter(|gap| gap.length_m > SHORTEST_GAP * config.cell_m);
    let gaps = gaps.map(|gap| Gap {
        row: gap.layer.index(),
        net: scene.net_name(gap.net),
        position_m: gap.position_m,
        length_m: gap.length_m,
    });
    Ok(PowerMesh { layers, gaps: gaps.collect() })
}
