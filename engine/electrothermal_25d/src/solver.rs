//! Current and temperature in turn, until they agree.
//!
//! @design(solver/electrothermal_25d#warm-copper)

use std::collections::HashMap;

use crate::{
    BarrelState, Cooling, DiscreteScene25d, Drive, ElectricalMesh, ElectrothermalError, Hottest, JoinedBy,
    MethodChoice, OperatingPoint, PortState, Resistors, SheetMap, Side, SideState, Solution25d, Stretch, Temperatures,
    ThermalMesh, Unknowns,
    mesher::LinkOf,
    network::{LinkPlace, Mesh, Order, Solver, count_unknowns},
    ports::{self, DrivenPort, PinOfPort},
};

/// The temperature has settled when no place changes by more than this (K).
const SETTLED_K: f64 = 0.05;
const MAX_ROUNDS: usize = 40;
/// Nothing survives this, so there is no use in going on (°C).
const GIVE_UP_C: f64 = 500.0;

/// A mesh with what it takes to solve its matrices, so that another operating point takes less time than the first.
pub struct SceneSolver25d {
    mesh: DiscreteScene25d,
    method: MethodChoice,
    /// For each link of the electrical mesh.
    heated: Vec<Heated>,
    electrical: Option<Electrical>,
    thermal: Option<Thermal>,
}

/// What the temperature does to a link, and what its power does to the temperature.
#[derive(Clone, Copy, Default)]
struct Heated {
    /// Where the two halves of its power are lost, as unknowns of the thermal mesh. `None` for a resistor, whose power is
    /// lost in its pads.
    ends: Option<[u32; 2]>,
    /// How much more it resists for each degree above 20 °C.
    per_k: f64,
}

struct Electrical {
    solver: Solver,
    /// The unknowns of the ports that are driven.
    driven: Vec<u32>,
    /// Whether its matrix is of everything at 20 °C.
    is_cold: bool,
}

struct Thermal {
    solver: Solver,
    to_air_w_m2k: [f64; 2],
}

/// The voltages, by unknown, and what they come from.
struct Flow {
    voltages: Vec<f64>,
    /// Of each link of the mesh, at its temperature (S).
    conductances: Vec<f64>,
    /// The current of each of [`OperatingPoint::drives`] (A).
    port_a: Vec<f64>,
}

impl Flow {
    /// From the first unknown of a link to the second (A).
    fn current(&self, mesh: &Mesh, link: usize) -> f64 {
        let [a, b] = mesh.links[link].unknowns.map(|unknown| self.voltages[unknown as usize]);
        let current = (a - b) * self.conductances[link];
        if current.is_finite() { current } else { 0.0 }
    }

    /// Lost in a link (W).
    fn power(&self, mesh: &Mesh, link: usize) -> f64 {
        self.current(mesh, link).powi(2) / self.conductances[link]
    }
}

/// How much warmer than the air each unknown of the thermal mesh is (K).
struct Rises {
    rises: Vec<f64>,
    rounds: usize,
    is_settled: bool,
}

impl DiscreteScene25d {
    /// The sheets with their resistors as they are without any current: all at 0 V and 20 °C. Copper that isn't connected to
    /// a port is there too.
    pub fn sheets_at_rest(&self) -> Vec<SheetMap> {
        let Some(electrical) = &self.electrical else { return Vec::new() };
        let conductances = electrical.mesh.links.iter().map(|link| link.conductance).collect();
        sheet_maps(&Flow { voltages: vec![0.0; electrical.mesh.unknowns()], conductances, port_a: vec![] }, electrical, None)
    }
}

/// The ports that `point` has a voltage or a current for, and the unknowns at their sides in order.
fn driven_ports(electrical: &ElectricalMesh, point: &OperatingPoint) -> (Vec<DrivenPort>, Vec<u32>) {
    let port = |&(id, drive): &(crate::PortId, Drive)| {
        let at = |side: Side| Some(electrical.mesh.at_post(electrical.pins.iter().position(|pin| *pin == (id, side, 0))?));
        Some(DrivenPort { id, plus: at(Side::Plus)?, minus: at(Side::Minus), drive })
    };
    let ports: Vec<DrivenPort> = point.drives.iter().filter_map(port).collect();
    let mut driven: Vec<u32> = ports.iter().flat_map(|port| [port.plus].into_iter().chain(port.minus)).collect();
    driven.sort_unstable();
    driven.dedup();
    (ports, driven)
}

/// From each unknown to the air (W/K).
fn leaks_to_air(mesh: &ThermalMesh, cooling: &Cooling) -> Vec<f64> {
    let [to_top, to_bottom] = cooling.to_air_w_m2k;
    mesh.mesh.exposed_m2.iter().map(|[top, bottom]| top * to_top + bottom * to_bottom).collect()
}

impl DiscreteScene25d {
    /// How many voltages and temperatures a solver would have to find, which the automatic [`MethodChoice`] goes by. It
    /// solves nothing. The values in `point` don't matter, only which ports have one and where the heat can leave.
    pub fn unknowns(&self, point: &OperatingPoint) -> Unknowns {
        scope::scope!("DiscreteScene25d::unknowns");
        let current = self.electrical.as_ref().map(|electrical| {
            let (_, driven) = driven_ports(electrical, point);
            count_unknowns(&electrical.mesh, &vec![0.0; electrical.mesh.unknowns()], &driven)
        });
        let heat = self.thermal.as_ref().zip(point.cooling.as_ref());
        let heat = heat.map(|(mesh, cooling)| count_unknowns(&mesh.mesh, &leaks_to_air(mesh, cooling), &[]));
        Unknowns { current: current.filter(|&count| count > 0), heat: heat.filter(|&count| count > 0) }
    }
}

impl SceneSolver25d {
    pub fn new(mesh: DiscreteScene25d) -> Self {
        scope::scope!("SceneSolver25d::new");
        let heated = mesh.electrical.as_ref().map_or_else(Vec::new, |electrical| heated(&mesh, electrical));
        Self { mesh, method: MethodChoice::default(), heated, electrical: None, thermal: None }
    }

    /// Solves with a [`Method`](crate::Method), or with what a [`MethodChoice`] leads to, which is automatic by default.
    pub fn with_method(self, method: impl Into<MethodChoice>) -> Self {
        Self { method: method.into(), electrical: None, thermal: None, ..self }
    }

    /// What was chosen. [`Solution25d::current_solved_by`] and [`Solution25d::heat_solved_by`] have what was used.
    pub fn method(&self) -> MethodChoice {
        self.method
    }

    pub fn mesh(&self) -> &DiscreteScene25d {
        &self.mesh
    }

    pub fn solve(&mut self, point: &OperatingPoint) -> Result<Solution25d, ElectrothermalError> {
        scope::scope!("SceneSolver25d::solve");
        self.validate(point)?;
        let flow = self.flow(point, None)?;
        let (flow, rises) = match &point.cooling {
            Some(cooling) => {
                let (flow, rises) = self.settle(point, cooling, flow)?;
                (flow, Some(rises))
            }
            None => (flow, None),
        };
        Ok(self.solution(point, flow.as_ref(), rises.as_ref()))
    }

    fn validate(&self, point: &OperatingPoint) -> Result<(), ElectrothermalError> {
        let check = |is_valid: bool, reason: &str| {
            if is_valid { Ok(()) } else { Err(ElectrothermalError::InvalidPoint(reason.to_owned())) }
        };
        let scene = self.mesh.scene();
        let is_finite = |(_, drive): &(_, Drive)| match drive {
            Drive::Voltage(value) | Drive::Current(value) => value.is_finite(),
        };
        check(point.drives.iter().all(is_finite), "voltages and currents have to be numbers")?;
        let mut ports: Vec<_> = point.drives.iter().map(|(id, _)| *id).collect();
        ports.sort_unstable();
        check(ports.last().is_none_or(|id| id.index() < scene.ports().len()), "it has a port that isn't in the scene")?;
        check(ports.windows(2).all(|pair| pair[0] != pair[1]), "a port can't have two voltages or currents")?;
        check(point.heat_w.iter().all(|(_, power)| power.is_finite()), "the power of a part has to be a number")?;
        check(
            point.heat_w.iter().all(|(id, _)| id.index() < scene.heat_sources().len()),
            "it has a heat source that isn't in the scene",
        )?;
        let Some(Cooling { ambient_c, to_air_w_m2k: [top, bottom] }) = point.cooling else { return Ok(()) };
        check(ambient_c.is_finite(), "the temperature of the air has to be a number")?;
        check(top >= 0.0 && bottom >= 0.0 && (top + bottom).is_finite() && top + bottom > 0.0, "heat has to get to the air")?;
        check(self.mesh.thermal.is_some(), "the mesh was made without cells for the temperature")
    }

    /// The voltages with the copper at the temperatures that `rises` gives, or at 20 °C. `None` if there is nothing that
    /// current flows in.
    fn flow(&mut self, point: &OperatingPoint, rises: Option<(f64, &[f64])>) -> Result<Option<Flow>, ElectrothermalError> {
        let Some(electrical) = &self.mesh.electrical else { return Ok(None) };
        let mesh = &electrical.mesh;
        let (ports, driven) = driven_ports(electrical, point);

        let mut conductances: Vec<f64> = mesh.links.iter().map(|link| link.conductance).collect();
        if let Some((ambient_c, rises)) = rises {
            for (conductance, heated) in conductances.iter_mut().zip(&self.heated) {
                if let Some(ends) = heated.ends {
                    let [a, b] = ends.map(|unknown| ambient_c + rises[unknown as usize]);
                    *conductance /= 1.0 + heated.per_k * (0.5 * (a + b) - 20.0);
                }
            }
        }
        let is_cold = rises.is_none();
        match &mut self.electrical {
            Some(last) if last.driven == driven => {
                if !(is_cold && last.is_cold) {
                    last.solver.update(mesh, &conductances)?;
                    last.is_cold = is_cold;
                }
            }
            last => {
                let solver = Solver::new(mesh, &conductances, vec![0.0; mesh.unknowns()], &driven, Order::MinimumDegree, self.method)?;
                *last = Some(Electrical { solver, driven, is_cold });
            }
        }
        let Some(Electrical { solver, .. }) = &mut self.electrical else { return Ok(None) };
        let scene = &self.mesh.scene;
        let name = |id: crate::PortId| scene.ports()[id.index()].name.clone();
        let (voltages, port_a) = ports::solve(mesh, solver, &ports, name)?;
        Ok(Some(Flow { voltages, conductances, port_a }))
    }

    fn settle(
        &mut self,
        point: &OperatingPoint,
        cooling: &Cooling,
        mut flow: Option<Flow>,
    ) -> Result<(Option<Flow>, Rises), ElectrothermalError> {
        let to_air = cooling.to_air_w_m2k;
        let Some(mesh) = &self.mesh.thermal else { return Err(ElectrothermalError::InvalidPoint("there is no mesh".into())) };
        if self.thermal.as_ref().is_none_or(|last| last.to_air_w_m2k != to_air) {
            let conductances: Vec<f64> = mesh.mesh.links.iter().map(|link| link.conductance).collect();
            let solver = Solver::new(&mesh.mesh, &conductances, leaks_to_air(mesh, cooling), &[], Order::ByPlace, self.method)?;
            self.thermal = Some(Thermal { solver, to_air_w_m2k: to_air });
        }
        let mut given = vec![0.0; mesh.mesh.unknowns()];
        for &(id, power) in &point.heat_w {
            share_out(&mut given, &mesh.sources[id.index()], power);
        }

        let mut rises = vec![0.0; given.len()];
        let (mut rounds, mut last_change) = (0, f64::INFINITY);
        loop {
            let mut sources = given.clone();
            if let (Some(flow), Some(electrical), Some(mesh)) = (&flow, &self.mesh.electrical, &self.mesh.thermal) {
                add_losses(&mut sources, flow, electrical, mesh, &self.heated);
            }
            let Some(thermal) = &mut self.thermal else { unreachable!("made above") };
            let next = thermal.solver.solve(&[sources])?.remove(0);
            let change = next.iter().zip(&rises).map(|(a, b)| (a - b).abs()).filter(|c| c.is_finite()).fold(0.0, f64::max);
            rises = next;
            // The first flow is that at 20 °C, so in other air it takes another round even if nothing gets warmer
            let is_as_warm = rounds > 0 || (cooling.ambient_c - 20.0).abs() < SETTLED_K;
            if (change < SETTLED_K && is_as_warm) || flow.is_none() {
                return Ok((flow, Rises { rises, rounds, is_settled: true }));
            }
            // Each round has to change less than the one before. The first starts with everything cold
            let is_growing = rounds > 1 && change >= last_change;
            let most = rises.iter().copied().filter(|rise| rise.is_finite()).fold(0.0, f64::max);
            if is_growing || rounds == MAX_ROUNDS || cooling.ambient_c + most > GIVE_UP_C {
                return Ok((flow, Rises { rises, rounds, is_settled: false }));
            }
            last_change = change;
            rounds += 1;
            flow = self.flow(point, Some((cooling.ambient_c, &rises)))?;
        }
    }

    fn solution(&self, point: &OperatingPoint, flow: Option<&Flow>, rises: Option<&Rises>) -> Solution25d {
        let scene = &self.mesh.scene;
        let mut solution = Solution25d {
            ports: Vec::new(),
            barrels: vec![None; scene.barrels().len()],
            resistor_current_a: vec![0.0; scene.resistors().len()],
            sheets: Vec::new(),
            sheets_w: 0.0,
            temperatures: None,
            current_solved_by: flow.and(self.electrical.as_ref()).and_then(|electrical| electrical.solver.solved_by()),
            heat_solved_by: rises.and(self.thermal.as_ref()).and_then(|thermal| thermal.solver.solved_by()),
        };
        let warmth = match (rises, &point.cooling, &self.mesh.thermal) {
            (Some(rises), Some(cooling), Some(mesh)) => Some(Warmth { rises, cooling, mesh }),
            _ => None,
        };
        if let (Some(flow), Some(electrical)) = (flow, &self.mesh.electrical) {
            self.add_currents(&mut solution, point, flow, electrical);
            self.add_barrel_temperatures(&mut solution, warmth.as_ref());
            solution.sheets = sheet_maps(flow, electrical, warmth.as_ref());
        }
        solution.temperatures = warmth.map(|warmth| warmth.temperatures());
        solution
    }

    fn add_currents(&self, solution: &mut Solution25d, point: &OperatingPoint, flow: &Flow, electrical: &ElectricalMesh) {
        let mesh = &electrical.mesh;
        let sheets: Vec<_> = self.mesh.scene.sheets().map(|(id, _)| id).collect();
        for id in &electrical.barrels {
            solution.barrels[id.index()] = Some(BarrelState::default());
        }
        for (index, link) in mesh.links.iter().enumerate() {
            let current = flow.current(mesh, index);
            let LinkPlace::Posts(of) = link.place else {
                solution.sheets_w += flow.power(mesh, index);
                continue;
            };
            match electrical.link_ofs[of as usize] {
                LinkOf::Barrel { barrel, from } => {
                    let layers = [sheets[from], sheets[from + 1]];
                    let stretch = Stretch { layers, resistance_ohm: 1.0 / flow.conductances[index], current_a: current };
                    solution.barrels[barrel.index()].get_or_insert_default().stretches.push(stretch);
                }
                LinkOf::Resistor(id) => solution.resistor_current_a[id.index()] = current,
            }
        }

        solution.ports = self.port_states(point, flow, electrical);
    }

    fn port_states(&self, point: &OperatingPoint, flow: &Flow, electrical: &ElectricalMesh) -> Vec<PortState> {
        let mesh = &electrical.mesh;
        // What flows from each pad into the copper around it
        let mut out_of_pads: HashMap<u32, f64> = HashMap::new();
        for end in &mesh.around {
            let current = flow.current(mesh, end.link as usize);
            *out_of_pads.entry(end.pad).or_default() += if end.end == 0 { current } else { -current };
        }
        let mut of_port = vec![None; self.mesh.scene.ports().len()];
        point.drives.iter().enumerate().for_each(|(index, (id, _))| of_port[id.index()] = Some(index));
        let pin = |(post, &(id, side, contact)): (usize, &(crate::PortId, Side, usize))| {
            Some(PinOfPort { port: of_port[id.index()]?, side: side as usize, contact, pad: mesh.pad_of(post) })
        };
        let pins: Vec<PinOfPort> = electrical.pins.iter().enumerate().filter_map(pin).collect();
        let of_side = |port: usize, side: usize| if side == Side::Plus as usize { flow.port_a[port] } else { -flow.port_a[port] };
        let pin_a = ports::pin_currents(&pins, of_side, |pad| out_of_pads.get(&pad).copied().unwrap_or_default());

        let state = |(index, port): (usize, &crate::Port)| {
            let sides = Side::BOTH.map(|side| {
                let first = electrical.pins.iter().position(|pin| *pin == (crate::PortId(index as u32), side, 0));
                let mut contacts_a = vec![0.0; port.side(side).len()];
                for (pin, amps) in pins.iter().zip(&pin_a) {
                    if Some(pin.port) == of_port[index] && pin.side == side as usize {
                        contacts_a[pin.contact] = *amps;
                    }
                }
                SideState { voltage_v: first.map_or(0.0, |post| flow.voltages[mesh.at_post(post) as usize]), contacts_a }
            });
            let [plus, minus] = sides;
            let current_a = of_port[index].map_or(0.0, |index| flow.port_a[index]);
            PortState { voltage_v: plus.voltage_v - minus.voltage_v, current_a, plus, minus }
        };
        self.mesh.scene.ports().iter().enumerate().map(state).collect()
    }

    fn add_barrel_temperatures(&self, solution: &mut Solution25d, warmth: Option<&Warmth<'_>>) {
        let Some(warmth) = warmth else { return };
        let scene = &self.mesh.scene;
        for (barrel, state) in scene.barrels().iter().zip(&mut solution.barrels) {
            let Some(state) = state else { continue };
            let reached = warmth.mesh.layers.iter().enumerate();
            let reached = reached.filter(|(_, layer)| (barrel.layers[0]..=barrel.layers[1]).contains(layer));
            state.celsius = reached.filter_map(|(sheet, _)| warmth.celsius_at(sheet, barrel.center())).reduce(f64::max);
        }
    }
}

/// The thermal mesh with its solution.
struct Warmth<'a> {
    rises: &'a Rises,
    cooling: &'a Cooling,
    mesh: &'a ThermalMesh,
}

impl Warmth<'_> {
    /// On one of the sheets from the top.
    fn celsius_at(&self, sheet: usize, p: [f64; 2]) -> Option<f64> {
        let unknown = self.mesh.unknown_at(sheet, p)?;
        Some(self.cooling.ambient_c + self.rises.rises[unknown as usize])
    }

    fn temperatures(&self) -> Temperatures {
        let Self { rises: Rises { rises, rounds, is_settled }, cooling, mesh } = self;
        let grid = mesh.grid;
        let mut hottest = Hottest { celsius: f64::NEG_INFINITY, position_m: [0.0; 2], layer: mesh.layers[0] };
        let maps = mesh.layers.iter().enumerate().map(|(sheet, &layer)| {
            let mut map = vec![f32::NAN; grid.nodes()];
            for node in (0..grid.nodes()).filter(|&node| mesh.is_there[sheet][node]) {
                let Some(unknown) = mesh.unknown(sheet, node) else { continue };
                let celsius = cooling.ambient_c + rises[unknown as usize];
                map[node] = celsius as f32;
                if celsius > hottest.celsius {
                    hottest = Hottest { celsius, position_m: grid.position(node), layer };
                }
            }
            (layer, map)
        });
        let celsius = maps.collect();
        let below = (0..mesh.layers.len()).map(|sheet| {
            let of = |node| mesh.unknown_below(sheet, node).map_or(f32::NAN, |unknown| (cooling.ambient_c + rises[unknown as usize]) as f32);
            let map: Vec<f32> = (0..grid.nodes()).map(of).collect();
            map.iter().any(|celsius| celsius.is_finite()).then_some(map)
        });
        let below = below.collect();
        let to_air = |face: usize| -> f64 {
            let all = mesh.mesh.exposed_m2.iter().zip(rises).filter(|(exposed, _)| exposed[face] > 0.0);
            all.map(|(exposed, rise)| exposed[face] * cooling.to_air_w_m2k[face] * rise).sum()
        };
        Temperatures { hottest, to_air_w: [to_air(0), to_air(1)], grid, celsius, below, rounds: *rounds, is_settled: *is_settled }
    }
}

fn share_out(sources: &mut [f64], unknowns: &[u32], power_w: f64) {
    for &unknown in unknowns {
        sources[unknown as usize] += power_w / unknowns.len() as f64;
    }
}

/// Puts what each link loses where it is lost.
fn add_losses(sources: &mut [f64], flow: &Flow, electrical: &ElectricalMesh, thermal: &ThermalMesh, heated: &[Heated]) {
    for (link, heated) in heated.iter().enumerate() {
        let power = flow.power(&electrical.mesh, link);
        if power == 0.0 {
            continue;
        }
        if let Some(ends) = heated.ends {
            ends.into_iter().for_each(|unknown| sources[unknown as usize] += 0.5 * power);
        } else if let LinkPlace::Posts(of) = electrical.mesh.links[link].place
            && let LinkOf::Resistor(id) = electrical.link_ofs[of as usize]
        {
            thermal.resistor_ends[id.index()].iter().for_each(|unknowns| share_out(sources, unknowns, 0.5 * power));
        }
    }
}

fn heated(mesh: &DiscreteScene25d, electrical: &ElectricalMesh) -> Vec<Heated> {
    let Some(thermal) = &mesh.thermal else { return vec![Heated::default(); electrical.mesh.links.len()] };
    let scene = mesh.scene();
    let heated = |place: LinkPlace| match place {
        LinkPlace::Sheet { sheet, node, is_y } => {
            let of = &electrical.sheets[sheet as usize];
            let sheet = thermal.layers.partition_point(|&layer| layer < of.layer);
            let next = node as usize + if is_y { electrical.grid.nx } else { 1 };
            let [a, b] = [node as usize, next].map(|node| thermal.unknown_at(sheet, electrical.grid.position(node)));
            Heated { ends: a.zip(b).map(|(a, b)| [a, b]), per_k: of.resistance_per_k }
        }
        LinkPlace::Posts(index) => match electrical.link_ofs[index as usize] {
            LinkOf::Barrel { barrel, from } => {
                let barrel = &scene.barrels()[barrel.index()];
                let [a, b] = [from, from + 1].map(|sheet| thermal.unknown_at(sheet, barrel.center()));
                // Side by side, each counts as much as it conducts
                let [all, per_k] = scene.along(barrel).fold([0.0; 2], |[all, per_k], (material, section)| {
                    let share = material.conductivity_s_m * section;
                    [all + share, per_k + share * material.resistance_per_k]
                });
                Heated { ends: a.zip(b).map(|(a, b)| [a, b]), per_k: if all > 0.0 { per_k / all } else { 0.0 } }
            }
            LinkOf::Resistor(_) => Heated::default(),
        },
        LinkPlace::Between { .. } => Heated::default(),
    };
    electrical.mesh.links.iter().map(|link| heated(link.place)).collect()
}

fn sheet_maps(flow: &Flow, electrical: &ElectricalMesh, warmth: Option<&Warmth<'_>>) -> Vec<SheetMap> {
    let (mesh, grid) = (&electrical.mesh, electrical.grid);
    let nodes = grid.nodes();
    let mut resistors: Vec<[Resistors; 2]> =
        electrical.sheets.iter().map(|_| [Resistors::none(nodes), Resistors::none(nodes)]).collect();
    for (index, link) in mesh.links.iter().enumerate() {
        let LinkPlace::Sheet { sheet, node, is_y } = link.place else { continue };
        if !flow.voltages[link.unknowns[0] as usize].is_finite() {
            continue;
        }
        let (sheet, node, axis) = (sheet as usize, node as usize, usize::from(is_y));
        let of = &mut resistors[sheet][axis];
        of.resistance_ohm[node] = (1.0 / flow.conductances[index]) as f32;
        of.current_a[node] = flow.current(mesh, index) as f32;
        of.covered[node] = (255.0 * electrical.sheets[sheet].covered[axis][node]).round().clamp(1.0, 255.0) as u8;
    }
    // A port is more than the barrels in its pad
    let mut of_unknown: HashMap<u32, JoinedBy> = HashMap::new();
    for (post, &of) in electrical.post_ofs.iter().enumerate() {
        of_unknown.entry(mesh.at_post(post)).or_insert(of);
    }

    let map = |(index, (sheet, resistors)): (usize, (&crate::SheetMesh, [Resistors; 2]))| {
        let unknowns: Vec<Option<u32>> = (0..nodes).map(|node| mesh.at_node(index, node)).collect();
        let voltages: Vec<f64> =
            unknowns.iter().map(|unknown| unknown.map_or(f64::NAN, |unknown| flow.voltages[unknown as usize])).collect();
        let joined: Vec<(u32, JoinedBy)> = (0..nodes)
            .filter(|&node| voltages[node].is_finite())
            .filter_map(|node| Some((node as u32, *of_unknown.get(&unknowns[node]?)?)))
            .collect();
        let on = warmth.map(|warmth| (warmth, warmth.mesh.layers.partition_point(|&layer| layer < sheet.layer)));
        let density = |(node, [x, y]): (usize, [f64; 2])| {
            if voltages[node].is_nan() {
                return f32::NAN;
            }
            let celsius = on.and_then(|(warmth, at)| warmth.celsius_at(at, grid.position(node)));
            let warmer = celsius.map_or(1.0, |celsius| 1.0 + sheet.resistance_per_k * (celsius - 20.0));
            (x.hypot(y) * sheet.conductivity_s_m / warmer) as f32
        };
        let gradient = mesh.gradient(index, &flow.voltages);
        let mut current_density_a_m2: Vec<f32> = gradient.into_iter().enumerate().map(density).collect();
        joined.iter().for_each(|&(node, _)| current_density_a_m2[node as usize] = f32::NAN);
        SheetMap {
            layer: sheet.layer,
            net: sheet.net,
            grid,
            voltage_v: voltages.iter().map(|&v| v as f32).collect(),
            current_density_a_m2,
            resistors,
            joined,
        }
    };
    electrical.sheets.iter().zip(resistors).enumerate().map(map).collect()
}
