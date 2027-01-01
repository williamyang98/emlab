//! From shapes to the two networks that are solved.

mod coverage;
mod electrical;
mod gaps;
mod stack;
mod thermal;

pub use electrical::{ElectricalMesh, SheetMesh};
pub use gaps::BridgedGap;
pub use thermal::ThermalMesh;

pub(crate) use electrical::LinkOf;

use planar_shapes::PlanarShape;

use crate::{
    BarrelId, ContinuousScene25d, ElectrothermalError, LayerId,
    network::{Footprint, Grid},
};

/// How large the cells are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mesher25d {
    /// For the current (metres). Straight copper is exact at any width and angle. Within a net, a gap that is narrower than
    /// 1.42 cells may be bridged, see [`Self::bridged_gaps`].
    pub current_cell_m: f64,
    /// For the temperature (metres). They can be larger, but a trace that is narrower than one seems less warm than it is.
    /// `None` leaves the temperature out.
    pub heat_cell_m: Option<f64>,
}

impl Default for Mesher25d {
    fn default() -> Self {
        Self { current_cell_m: 0.1e-3, heat_cell_m: Some(0.2e-3) }
    }
}

impl Mesher25d {
    pub fn mesh(&self, scene: &ContinuousScene25d) -> Result<DiscreteScene25d, ElectrothermalError> {
        scope::scope!("Mesher25d::mesh");
        self.validate()?;
        scene.validate()?;
        Ok(DiscreteScene25d {
            electrical: ElectricalMesh::new(scene, self.current_cell_m)?,
            thermal: self.heat_cell_m.map(|cell_m| ThermalMesh::new(scene, cell_m)).transpose()?,
            scene: scene.clone(),
        })
    }

    /// Where current can cross a gap within a net, as the cells are too large to show it. The longest first. It takes longer
    /// than [`Self::mesh`], which doesn't need it.
    pub fn bridged_gaps(&self, scene: &ContinuousScene25d) -> Result<Vec<BridgedGap>, ElectrothermalError> {
        self.validate()?;
        scene.validate()?;
        gaps::find(scene, self.current_cell_m)
    }

    fn validate(&self) -> Result<(), ElectrothermalError> {
        let is_positive = |cell_m: f64| cell_m.is_finite() && cell_m > 0.0;
        if is_positive(self.current_cell_m) && self.heat_cell_m.is_none_or(is_positive) {
            return Ok(());
        }
        Err(ElectrothermalError::InvalidScene("the cells need a size".into()))
    }
}

/// A scene as networks of conductances, which can be looked at before anything is solved.
#[derive(Clone, Debug)]
pub struct DiscreteScene25d {
    /// `None` if no net has a port or a resistor.
    pub electrical: Option<ElectricalMesh>,
    /// `None` without [`Mesher25d::heat_cell_m`].
    pub thermal: Option<ThermalMesh>,
    pub(crate) scene: ContinuousScene25d,
}

impl DiscreteScene25d {
    /// What it was made from.
    pub fn scene(&self) -> &ContinuousScene25d {
        &self.scene
    }
}

/// A grid over the rectangle from `min` to `max`, for that many sheets or levels.
fn grid_over(min: [f64; 2], max: [f64; 2], cell_m: f64, sheets: usize) -> Result<Grid, ElectrothermalError> {
    let nodes = [0, 1].map(|k| ((max[k] - min[k]) / cell_m).ceil().max(1.0)).iter().product::<f64>() * sheets as f64;
    if nodes >= f64::from(u32::MAX) {
        return Err(ElectrothermalError::InvalidScene(format!("cells of {cell_m} m are too small: there would be {nodes:.1e}")));
    }
    Ok(Grid::over(min, max, cell_m))
}

/// The barrels, and the first and last of the sheets from the top that each reaches.
fn barrels_on(scene: &ContinuousScene25d, order: &[LayerId]) -> Vec<(BarrelId, [usize; 2])> {
    let place = |layer: LayerId| order.partition_point(|&other| other < layer);
    let barrels = scene.barrels().iter().enumerate();
    barrels.map(|(index, barrel)| (BarrelId(index as u32), barrel.layers.map(place))).collect()
}

fn footprint_of(scene: &ContinuousScene25d, barrel: BarrelId) -> Footprint {
    let barrel = &scene.barrels()[barrel.index()];
    if barrel.is_slot() {
        Footprint::Area(barrel.shape())
    } else {
        Footprint::Disc { center: barrel.ends[0], radius_m: 0.5 * barrel.diameter_m }
    }
}

fn middle(shape: &PlanarShape) -> [f64; 2] {
    let (min, max) = shape.aabb();
    [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])]
}
