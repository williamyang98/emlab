//! A board with one trace that a current heats, and what is measured on it.

use electrothermal_25d::{
    Contact, ContinuousScene25d, Cooling, Drive, ElectrothermalError, LayerId, Material25d, MaterialId, Mesher25d, NetId,
    OperatingPoint, PlanarShape, PortId, SceneSolver25d, Solution25d, Temperatures,
};
use job_pool::{Job, JobContext, JobError};
use serde::{Deserialize, Serialize};

pub(crate) const MM: f64 = 1e-3;
/// In mm.
pub(crate) const MIL: f64 = 0.0254;

/// The solver gives each sheet the dielectric next to it, in which heat spreads without going down first. With only the
/// sheets that have copper, a trace on a thick board would be too cool. So empty sheets cut the board into slices, which
/// are thin next to the trace, where heat spreads the most. These are their thicknesses, in parts.
const SLICES: [f64; 4] = [1.0, 2.0, 4.0, 8.0];
/// Too thin to matter.
const EMPTY_SHEET_M: f64 = 1e-6;

/// Lengths are in mm.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct TraceBoard {
    pub size: [f64; 2],
    /// Without the trace.
    pub thickness: f64,
    /// Through the board and along it (W/mK).
    pub laminate_w_mk: [f64; 2],
    pub resistivity_ohm_m: f64,
    pub resistance_per_k: f64,
    /// Of the trace.
    pub copper: f64,
    /// The trace is as far from the left edge as from the right one, and this far from the lower one.
    pub y: f64,
    pub length: f64,
    pub width: f64,
    /// Halfway down, instead of on the top. The two halves of the board are then mirrored, so only the lower one is solved,
    /// with half of the trace and half of the current. No heat crosses the cut.
    pub is_inside: bool,
    pub ends: Ends,
    pub tabs: Option<Tabs>,
    /// A sheet of copper over the whole board, this far below the trace or on the bottom.
    pub plane: Option<Plane>,
    /// The gap to another trace of the same size, which has no current.
    pub neighbour: Option<f64>,
    /// The cells for the current and for the heat.
    pub cells: [f64; 2],
}

/// Where the current gets in and out.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Ends {
    /// Of this diameter, around the ends of the trace.
    Round(f64),
    /// With sides of this length, beyond the ends of the trace.
    Square(f64),
}

/// Thin traces to the side, to measure the voltage between two places.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Tabs {
    pub distance: f64,
    pub width: f64,
    pub length: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Plane {
    pub copper: f64,
    /// Below the trace. `None` for the bottom.
    pub depth: Option<f64>,
}

/// What is done to a board.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Load {
    pub amps: f64,
    pub to_air_w_m2k: f64,
}

/// How much warmer than the air something gets (K).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Rise {
    /// Where the trace is hottest.
    pub peak: f64,
    /// From how much the resistance between the tabs goes up, as it is measured on a real board.
    pub between_tabs: Option<f64>,
    /// In the middle of the other trace.
    pub neighbour: Option<f64>,
    /// Below the middle of the trace.
    pub plane: Option<f64>,
}

/// Copper has its resistance at this temperature, so the air has it too.
const AMBIENT_C: f64 = 20.0;

struct Scene {
    scene: ContinuousScene25d,
    supply: PortId,
    between_tabs: Option<PortId>,
    trace: LayerId,
    plane: Option<LayerId>,
}

impl TraceBoard {
    fn material(&self) -> [Material25d; 2] {
        let copper = Material25d {
            conductivity_s_m: 1.0 / self.resistivity_ohm_m,
            resistance_per_k: self.resistance_per_k,
            ..Material25d::copper()
        };
        let [through, along] = self.laminate_w_mk;
        [copper, Material25d::insulator("laminate", through, along)]
    }

    /// Of the thickness of the board and of the trace, and of the current.
    fn solved_part(&self) -> f64 {
        if self.is_inside { 0.5 } else { 1.0 }
    }

    /// The dielectrics below the trace.
    fn slices_below(&self) -> Vec<f64> {
        let cut = |thickness: f64, parts: &[f64]| -> Vec<f64> {
            parts.iter().map(|part| thickness * part / parts.iter().sum::<f64>()).collect()
        };
        match self.plane {
            Some(Plane { depth: Some(depth), .. }) => [vec![depth], cut(self.thickness - depth, &SLICES[..3])].concat(),
            _ => cut(self.solved_part() * self.thickness, &SLICES),
        }
    }

    fn scene(&self) -> Scene {
        let mut scene = ContinuousScene25d::new();
        let [copper, laminate] = self.material().map(|material| scene.add_material(material));
        let below = self.slices_below();
        let fill = if self.is_inside { laminate } else { MaterialId::AIR };
        let trace = scene.add_sheet("trace", copper, fill, self.solved_part() * self.copper * MM);
        let plane_at = self.plane.map(|plane| if plane.depth.is_some() { 0 } else { below.len() - 1 });
        let mut plane_layer = None;
        for (index, &slice) in below.iter().enumerate() {
            scene.add_dielectric("laminate", laminate, slice * MM);
            match self.plane.filter(|_| plane_at == Some(index)) {
                Some(plane) => plane_layer = Some(scene.add_sheet("plane", copper, laminate, plane.copper * MM)),
                None => _ = scene.add_sheet("empty", copper, laminate, EMPTY_SHEET_M),
            }
        }

        let board = rect([0.0, 0.0], self.size);
        scene.outline = Some(board.clone());
        if let Some(plane) = plane_layer {
            scene.add_shape(plane, None, board);
        }
        let net = scene.add_net("trace");
        let [left, right] = self.ends_x();
        scene.add_shape(trace, net, rect([left, self.y - 0.5 * self.width], [right, self.y + 0.5 * self.width]));
        if let Some(gap) = self.neighbour {
            let from = self.y + 0.5 * self.width + gap;
            scene.add_shape(trace, None, rect([left, from], [right, from + self.width]));
        }

        let ends = match self.ends {
            Ends::Round(diameter) => {
                [left, right].map(|x| PlanarShape::circle([x * MM, self.y * MM], 0.5 * diameter * MM))
            }
            Ends::Square(side) => [left - side, right]
                .map(|x| rect([x, self.y - 0.5 * side], [x + side, self.y + 0.5 * side])),
        };
        for end in &ends {
            scene.add_shape(trace, net, end.clone());
        }
        let supply = add_port(&mut scene, "supply", trace, net, ends);
        let between_tabs = self.tabs.map(|tabs| {
            let center = 0.5 * self.size[0];
            let tab = |x: f64, from: f64| {
                let to = self.y + 0.5 * self.width + tabs.length;
                rect([x - 0.5 * tabs.width, from], [x + 0.5 * tabs.width, to])
            };
            let places = [-0.5, 0.5].map(|side| center + side * tabs.distance);
            for x in places {
                scene.add_shape(trace, net, tab(x, self.y));
            }
            // At their far ends, where no current flows
            let far = self.y + 0.5 * self.width + tabs.length - tabs.width;
            add_port(&mut scene, "tabs", trace, net, places.map(|x| tab(x, far)))
        });
        Scene { scene, supply, between_tabs, trace, plane: plane_layer }
    }

    fn ends_x(&self) -> [f64; 2] {
        [-0.5, 0.5].map(|side| 0.5 * self.size[0] + side * self.length)
    }

    /// For each of `loads`. `check` is called before each solve, and an error of it ends this.
    fn solve<E: From<ElectrothermalError>>(
        &self,
        loads: &[Load],
        check: impl Fn() -> Result<(), E>,
    ) -> Result<Vec<Rise>, E> {
        let Scene { scene, supply, between_tabs, trace, plane } = self.scene();
        let [current_cell, heat_cell] = self.cells;
        let mesher = Mesher25d { current_cell_m: current_cell * MM, heat_cell_m: Some(heat_cell * MM) };
        let mut solver = SceneSolver25d::new(mesher.mesh(&scene)?);
        // Without cooling, all of it is at 20 °C
        let cold_ohm = match between_tabs {
            Some(tabs) => {
                check()?;
                let drives = vec![(supply, Drive::Current(1.0))];
                let cold = solver.solve(&OperatingPoint { drives, ..OperatingPoint::default() })?;
                Some((tabs, cold.port(tabs).voltage_v))
            }
            None => None,
        };
        let middle = 0.5 * self.size[0];
        let to_top = if self.is_inside { 0.0 } else { 1.0 };
        let solve = |&Load { amps, to_air_w_m2k }: &Load| {
            check()?;
            let amps = self.solved_part() * amps;
            let warm = solver.solve(&OperatingPoint {
                drives: vec![(supply, Drive::Current(amps))],
                cooling: Some(Cooling { ambient_c: AMBIENT_C, to_air_w_m2k: [to_top * to_air_w_m2k, to_air_w_m2k] }),
                ..OperatingPoint::default()
            })?;
            let temperatures = settled(&warm)?;
            let at = |layer: LayerId, y: f64| rise_at(temperatures, layer, [middle, y]);
            Ok(Rise {
                peak: temperatures.hottest.celsius - AMBIENT_C,
                between_tabs: cold_ohm.map(|(tabs, cold_ohm)| {
                    let warm_ohm = warm.port(tabs).voltage_v / amps;
                    (warm_ohm / cold_ohm - 1.0) / self.resistance_per_k
                }),
                neighbour: self.neighbour.map(|gap| at(trace, self.y + self.width + gap)),
                plane: plane.map(|plane| at(plane, self.y)),
            })
        };
        loads.iter().map(solve).collect()
    }
}

fn rect(min: [f64; 2], max: [f64; 2]) -> PlanarShape {
    PlanarShape::rect(min.map(|mm| mm * MM), max.map(|mm| mm * MM))
}

fn add_port(
    scene: &mut ContinuousScene25d,
    name: &str,
    layer: LayerId,
    net: NetId,
    pads: [PlanarShape; 2],
) -> PortId {
    let [plus, minus] = pads.map(|pad| vec![Contact { net, pads: vec![(layer, pad)] }]);
    scene.add_port(name, plus, minus)
}

fn settled(solution: &Solution25d) -> Result<&Temperatures, ElectrothermalError> {
    let settled = solution.temperatures.as_ref().filter(|temperatures| temperatures.is_settled);
    settled.ok_or_else(|| ElectrothermalError::InvalidPoint("the trace gets warmer without end".into()))
}

/// `place` is in mm.
fn rise_at(temperatures: &Temperatures, layer: LayerId, place: [f64; 2]) -> f64 {
    let node = temperatures.grid.nearest(place.map(|mm| mm * MM));
    let of_layer = temperatures.celsius.iter().find(|(id, _)| *id == layer);
    of_layer.map_or(f64::NAN, |(_, celsius)| f64::from(celsius[node]) - AMBIENT_C)
}

/// Solves a board for several loads, on one thread.
#[derive(Serialize, Deserialize)]
pub(crate) struct HeatTrace {
    pub board: TraceBoard,
    pub loads: Vec<Load>,
}

impl Job for HeatTrace {
    const NAME: &'static str = "heat a trace of a test";
    type Output = Vec<Rise>;
    type Error = ElectrothermalError;

    fn run(self, context: &JobContext) -> Result<Vec<Rise>, JobError<ElectrothermalError>> {
        struct Ended(JobError<ElectrothermalError>);
        impl From<ElectrothermalError> for Ended {
            fn from(why: ElectrothermalError) -> Self {
                Self(JobError::Failed(why))
            }
        }
        self.board.solve(&self.loads, || context.check_stop().map_err(|why| Ended(why.into()))).map_err(|Ended(why)| why)
    }
}
