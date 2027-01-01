//! The resistors that a board would be solved as, to look at before anything is calculated.
//!
//! @design(analysis/board_power#the-mesh)

use electrothermal_25d::{DiscreteScene25d, HeatSheet, Mesher25d, ThermalMesh, Unknowns};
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

/// The heat network on one copper layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatLayer {
    /// In the stackup.
    pub row: usize,
    pub sheet: HeatSheet,
}

/// What the heat flows in: all of the board, with its dielectrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeatNetwork {
    /// From the top. Each has the dielectric next to it, unless that is thick.
    pub layers: Vec<HeatLayer>,
    /// How many nodes there are, and how many resistors between them, also within the dielectrics, through the board and in its vias.
    pub size: [usize; 2],
}

impl HeatNetwork {
    fn new(mesh: &ThermalMesh) -> Self {
        let layers = mesh.sheets().into_iter().map(|sheet| HeatLayer { row: sheet.layer.index(), sheet });
        Self { layers: layers.collect(), size: mesh.size() }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerMesh {
    /// As those of a result without any current, where all voltages are 0.
    pub layers: Vec<LayerMap>,
    /// The longest first. Those of a cell or two are left out.
    pub gaps: Vec<Gap>,
    /// `None` if the config leaves the heat out.
    pub heat: Option<HeatNetwork>,
    /// What a solver would have to find, which an automatic [`PowerConfig::method`] goes by.
    pub unknowns: Unknowns,
}

impl PowerMesh {
    /// What there is to see of `mesh`, which `mesher` made of `scene`.
    pub fn new(scene: &BoardScene, mesher: &Mesher25d, mesh: &DiscreteScene25d) -> Result<Self, PowerError> {
        let layers = mesh.sheets_at_rest().into_iter().map(|sheet| scene.layer_map(sheet)).collect();
        let heat = mesh.thermal.as_ref().map(HeatNetwork::new);
        let gaps = mesher.bridged_gaps(&scene.scene)?.into_iter().filter(|gap| gap.length_m > SHORTEST_GAP * mesher.current_cell_m);
        let gaps = gaps.map(|gap| Gap {
            row: gap.layer.index(),
            net: scene.net_name(gap.net),
            position_m: gap.position_m,
            length_m: gap.length_m,
        });
        Ok(Self { layers, gaps: gaps.collect(), heat, unknowns: mesh.unknowns(&scene.point) })
    }

    /// How many nodes there are, and how many resistors between them on the layers.
    pub fn network_size(&self) -> [usize; 2] {
        network_size(&self.layers)
    }
}

/// Makes the mesh of all nets that the config puts something on, and that of the board for the heat. It solves nothing, so
/// the currents and voltages in it don't matter.
///
/// It is the same as making the [`BoardScene`], meshing it with [`PowerConfig::mesher`], and giving both to
/// [`PowerMesh::new`].
pub fn mesh(board: &PcbBoard, config: &PowerConfig) -> Result<PowerMesh, PowerError> {
    scope::scope!("board_power::mesh");
    let scene = BoardScene::new(board, config)?;
    let mesher = config.mesher();
    let mesh = mesher.mesh(&scene.scene)?;
    PowerMesh::new(&scene, &mesher, &mesh)
}
