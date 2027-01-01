//! A board with one trace that a current heats, and what is measured on it.

use electrothermal_25d::{
    Contact, ContinuousScene25d, Cooling, Differences, Drive, ElectrothermalError, LayerId, Material25d, MaterialId, Mesher25d,
    Method, NetId, OperatingPoint, PlanarShape, PortId, SceneSolver25d, Solution25d, Temperatures,
};
use job_pool::{Job, JobContext, JobError};
use serde::{Deserialize, Serialize};

pub(crate) const MM: f64 = 1e-3;
/// In mm.
pub(crate) const MIL: f64 = 0.0254;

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
    pub place: Place,
    pub ends: Ends,
    pub tabs: Option<Tabs>,
    /// Sheets of copper over the whole board, from the top.
    pub planes: Vec<Plane>,
    /// The gap to another trace of the same size, which has no current.
    pub neighbour: Option<f64>,
    /// The cells for the current and for the heat.
    pub cells: [f64; 2],
}

/// How deep the trace is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Place {
    Top,
    /// Halfway down in a board without planes. The two halves of the board are mirrored, so only the lower one is solved,
    /// with half of the trace and half of the current. No heat crosses the cut.
    Middle,
    /// This far below the top.
    Inside(f64),
}

/// Where the current gets in and out.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Ends {
    /// Of this diameter, around the ends of the trace.
    Round(f64),
    /// With sides of this length, beyond the ends of the trace.
    Square(f64),
    /// Of this length, as wide as the trace and within it.
    Within(f64),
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
    /// Of the dielectric above it.
    pub depth: f64,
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
    /// Above or below the middle of the trace, on the first of the planes.
    pub plane: Option<f64>,
    /// How far the two methods are apart, if it was solved with both.
    pub between_methods: Option<BetweenMethods>,
}

/// One mesh, solved with each [`Method`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct BetweenMethods {
    /// Of the trace where it is hottest (K), for each of [`Method::ALL`].
    pub peaks: [f64; 2],
    /// Across the supply (V), for each of them.
    pub voltages: [f64; 2],
    /// Anywhere.
    pub differences: Differences,
    /// Of the networks for the current and for the heat.
    pub unknowns: [usize; 2],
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
        if self.place == Place::Middle { 0.5 } else { 1.0 }
    }

    fn scene(&self) -> Scene {
        let mut scene = ContinuousScene25d::new();
        let [copper, laminate] = self.material().map(|material| scene.add_material(material));
        let trace_depth = if let Place::Inside(depth) = self.place { depth } else { 0.0 };
        let mut sheets = vec![("trace", trace_depth, self.solved_part() * self.copper)];
        sheets.extend(self.planes.iter().map(|plane| ("plane", plane.depth, plane.copper)));
        sheets.sort_by(|(_, a, _), (_, b, _)| a.total_cmp(b));
        let thickness = self.solved_part() * self.thickness;
        let (mut trace, mut planes, mut above) = (LayerId(0), Vec::new(), 0.0);
        for (name, depth, thick) in sheets {
            if depth > above {
                scene.add_dielectric("laminate", laminate, (depth - above) * MM);
                above = depth;
            }
            let is_outside = self.place != Place::Middle && (depth == 0.0 || depth == thickness);
            let fill = if is_outside { MaterialId::AIR } else { laminate };
            let layer = scene.add_sheet(name, copper, fill, thick * MM);
            if name == "trace" { trace = layer } else { planes.push(layer) }
        }
        if thickness > above {
            scene.add_dielectric("laminate", laminate, (thickness - above) * MM);
        }

        let board = rect([0.0, 0.0], self.size);
        scene.outline = Some(board.clone());
        for &plane in &planes {
            scene.add_shape(plane, None, board.clone());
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
            Ends::Within(long) => [left, right - long]
                .map(|x| rect([x, self.y - 0.5 * self.width], [x + long, self.y + 0.5 * self.width])),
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
        Scene { scene, supply, between_tabs, trace, plane: planes.first().copied() }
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
        let mut solver = SceneSolver25d::new(self.mesher().mesh(&scene)?);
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
        let solve = |&load: &Load| {
            check()?;
            let warm = solver.solve(&self.warm(supply, load))?;
            let temperatures = settled(&warm)?;
            let at = |layer: LayerId, y: f64| rise_at(temperatures, layer, [middle, y]);
            Ok(Rise {
                peak: temperatures.hottest.celsius - AMBIENT_C,
                between_tabs: cold_ohm.map(|(tabs, cold_ohm)| {
                    let warm_ohm = warm.port(tabs).voltage_v / (self.solved_part() * load.amps);
                    (warm_ohm / cold_ohm - 1.0) / self.resistance_per_k
                }),
                neighbour: self.neighbour.map(|gap| at(trace, self.y + self.width + gap)),
                plane: plane.map(|plane| at(plane, self.y)),
                between_methods: None,
            })
        };
        loads.iter().map(solve).collect()
    }

    /// The same mesh with each [`Method`], which has to lead to the same.
    fn compare_methods<E: From<ElectrothermalError>>(&self, load: Load, check: impl Fn() -> Result<(), E>) -> Result<Rise, E> {
        let Scene { scene, supply, .. } = self.scene();
        let mesh = self.mesher().mesh(&scene)?;
        let point = self.warm(supply, load);
        let solve = |method: Method| {
            check()?;
            let solution = SceneSolver25d::new(mesh.clone()).with_method(method).solve(&point)?;
            settled(&solution)?;
            Ok::<_, E>(solution)
        };
        let [direct, multigrid] = Method::ALL;
        let solutions = [solve(direct)?, solve(multigrid)?];
        let [direct, multigrid] = &solutions;
        let differences = direct.differences(multigrid);
        let differences = differences.ok_or_else(|| ElectrothermalError::InvalidPoint("the solutions have other cells".into()))?;
        let peaks = solutions.each_ref().map(|of| of.temperatures.as_ref().map_or(f64::NAN, |of| of.hottest.celsius - AMBIENT_C));
        let voltages = solutions.each_ref().map(|of| of.port(supply).voltage_v);
        let unknowns = [direct.current_solved_by, direct.heat_solved_by].map(|by| by.map_or(0, |by| by.unknowns));
        let between_methods = Some(BetweenMethods { peaks, voltages, differences, unknowns });
        Ok(Rise { peak: peaks[0], between_tabs: None, neighbour: None, plane: None, between_methods })
    }

    fn mesher(&self) -> Mesher25d {
        let [current_cell, heat_cell] = self.cells;
        Mesher25d { current_cell_m: current_cell * MM, heat_cell_m: Some(heat_cell * MM) }
    }

    fn warm(&self, supply: PortId, Load { amps, to_air_w_m2k }: Load) -> OperatingPoint {
        let to_top = if self.place == Place::Middle { 0.0 } else { 1.0 };
        OperatingPoint {
            drives: vec![(supply, Drive::Current(self.solved_part() * amps))],
            cooling: Some(Cooling { ambient_c: AMBIENT_C, to_air_w_m2k: [to_top * to_air_w_m2k, to_air_w_m2k] }),
            ..OperatingPoint::default()
        }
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

/// Solves a board for several loads.
#[derive(Serialize, Deserialize)]
pub(crate) struct HeatTrace {
    pub board: TraceBoard,
    pub loads: Vec<Load>,
    /// Solves each with both methods, and fills in [`Rise::between_methods`] instead of what is measured on a board.
    pub compares_methods: bool,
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
        let check = || context.check_stop().map_err(|why| Ended(why.into()));
        let rises = if self.compares_methods {
            self.loads.iter().map(|&load| self.board.compare_methods(load, check)).collect()
        } else {
            self.board.solve(&self.loads, check)
        };
        rises.map_err(|Ended(why)| why)
    }
}
