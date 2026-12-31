//! [`Trace3dScene`]: a [`TraceSetup`] on its board for the 3D solver, and the TDR curve it measures, to check
//! the 2.5D profile with.
//!
//! @design(trace_impedance)

use std::{collections::HashSet, f64::consts::PI};

use ec_fdtd_3d::{
    Aabb, DiscreteScene, LumpedPortHandle, MeshReport, MeshSummary, Mesher, ShapeRole,
    cpml::PmlConfig,
    probes::ProbeHandle,
    pulsed_run::{PulsedRun, run_to_completion},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuContext, primitives::Axis3D};
use rf_math::{C0_SI, TdrProfile, recommended_gaussian_pulse};

use pcb_features::{PlaneGap, ReferenceNets, TraceFeatures, TracePathItem, TraceSetup, TraceSpan};
use pcb_import::{
    CopperFeature, CopperShape, DrillHole, FeatureRole, PcbBoard, Polarity,
    geometry::{hypot2, point_to_segment_dist, sample_layer_point},
};

use crate::{
    board_scene::{BoardCrop3d, BoardFdtdPort, BoardFdtdScene, build_fdtd_scene},
    error::Pcb3dError,
};

/// The spectrum of the pulse is this far down at the highest frequency (dB), as in the 2.5D profile.
const PULSE_ATTENUATION_DB: f64 = 20.0;
/// Middle of the pulse, in standard deviations from the start.
const PULSE_DELAY_SIGMAS: f64 = 4.0;
/// Cells through each dielectric.
const CELLS_PER_DIELECTRIC: usize = 8;

/// How to simulate a [`TraceSetup`] in 3D.
///
/// Of the tested nets, only what is between the ports stays: past them, the path would be a second line, and a pad
/// close to a port would load it. With [`TraceConfig::branches`], that is with the pads and branches there. Without it,
/// they are the bare traces with their vias.
///
/// [`TraceConfig::branches`]: pcb_features::TraceConfig::branches
#[derive(Clone, Debug, PartialEq)]
pub struct Trace3dConfig {
    /// Cell size at the traces, and at their branches if those count (metres).
    pub resolution_m: f64,
    /// Board around the traces and those branches on every side (metres).
    pub margin_m: f64,
    /// Air above and below the board (metres).
    pub air_margin_m: f64,
    /// Other signals stay if one of their traces comes this close to the tested ones (metres).
    pub neighbour_reach_m: f64,
}

impl Default for Trace3dConfig {
    fn default() -> Self {
        Self {
            resolution_m: 0.05e-3,
            margin_m: 4.0e-3,
            air_margin_m: 1.0e-3,
            neighbour_reach_m: 1.5e-3,
        }
    }
}

/// A [`TraceSetup`] with its surroundings, ready to mesh.
///
/// Planes and neighbouring traces that leave the crop go on into the absorbing boundary. A plane is
/// endless that way, and a trace matched. Nothing but copper on the board connects them.
#[derive(Clone, Debug)]
pub struct Trace3dScene {
    pub built: BoardFdtdScene,
    pub mesher: Mesher,
    /// Of the tested traces, one or two.
    n_leads: usize,
    port_ohms: f64,
    f_max_hz: f64,
    duration_s: f64,
}

impl Trace3dScene {
    pub fn new(board: &PcbBoard, setup: &TraceSetup, config: &Trace3dConfig) -> Result<Self, Pcb3dError> {
        let positive = [config.resolution_m, config.margin_m, config.air_margin_m];
        if !positive.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(Pcb3dError::Simulation("the resolution and margins must be above 0".into()));
        }
        let ports = setup.ports(board)?;
        let kept = kept_copper(board, setup, config)?;
        let mut crop = BoardCrop3d {
            copper_as_sheets: false,
            include_solder_mask: true,
            ..BoardCrop3d::around_path(&setup.paths[0], config.margin_m)?
        };
        for path in &setup.paths[1..] {
            let other = BoardCrop3d::around_path(path, config.margin_m)?;
            let join = |a: (f64, f64), b: (f64, f64)| (a.0.min(b.0), a.1.max(b.1));
            crop.x_range_m = join(crop.x_range_m, other.x_range_m);
            crop.y_range_m = join(crop.y_range_m, other.y_range_m);
        }
        // A branch that is cut off would go on into the absorbing boundary, instead of being open
        for [x, y] in setup.branch_pieces().flat_map(|piece| [piece.start, piece.end]) {
            let around = |range: (f64, f64), v: f64| (range.0.min(v - config.margin_m), range.1.max(v + config.margin_m));
            crop.x_range_m = around(crop.x_range_m, x);
            crop.y_range_m = around(crop.y_range_m, y);
        }
        let layer_name = |row: usize| board.layer_by_row(row).map(|layer| layer.name.clone()).unwrap_or_default();
        for (i, port) in ports.iter().enumerate() {
            for (net, lead) in setup.nets().iter().zip(&port.leads) {
                crop.ports.push(BoardFdtdPort {
                    label: format!("port {} {net}", i + 1),
                    xy_m: lead.position_m,
                    signal_layer: layer_name(port.layer),
                    reference_layer: layer_name(port.reference_layer),
                    width_m: lead.width_m,
                    direction: Some(port.direction),
                    impedance_ohms: setup.port_ohms / port.leads.len() as f64,
                    driven: i == 0,
                });
            }
        }
        let built = build_fdtd_scene(&kept, &crop)?;
        let length_m: f64 = setup.paths[0].total_planar_length_m
            + setup.via_jumps().count() as f64 * board.stackup.total_thickness_m();
        let slowest_m_s = C0_SI / f64::from(board.stackup.max_epsilon_r()).sqrt();
        let round_trip_s = 2.0 * length_m / slowest_m_s;
        let f_max_hz = setup.config.f_max_hz;
        let features = TraceFeatures::find(board, setup)?;
        Ok(Self {
            mesher: mesher(board, setup, &features.plane_gaps, config, &built),
            built,
            n_leads: setup.paths.len(),
            port_ohms: setup.port_ohms,
            f_max_hz,
            duration_s: round_trip_s + 4.0 * PULSE_DELAY_SIGMAS * pulse_sigma_s(f_max_hz),
        })
    }

    pub fn mesh(&self) -> Result<(DiscreteScene, MeshReport), Pcb3dError> {
        self.mesher.mesh(&self.built.scene).map_err(|e| Pcb3dError::Simulation(e.to_string()))
    }

    /// Puts the simulation on the GPU, without running it yet.
    pub fn simulation(&self, context: &GpuContext) -> Result<Trace3dSimulation, Pcb3dError> {
        let (discrete, report) = self.mesh()?;
        let stream = context.stream(Some("trace_3d"));
        let sim = discrete.bake_simulation(stream).map_err(|e| Pcb3dError::Simulation(e.to_string()))?;
        let ports: Option<Vec<LumpedPortHandle>> =
            self.built.port_ids.iter().map(|&id| sim.port(id).cloned()).collect();
        let ports = ports.ok_or_else(|| Pcb3dError::Simulation("a port wasn't baked".into()))?;
        let dt_s = sim.dt();
        let steps = (self.duration_s / dt_s).ceil() as usize;
        let pulse =
            recommended_gaussian_pulse(dt_s, self.f_max_hz, steps, 1.0, PULSE_ATTENUATION_DB, PULSE_DELAY_SIGMAS);
        let run = TraceRun {
            sources: ports.iter().filter_map(|port| port.source).collect(),
            n_leads: self.n_leads,
            port_ohms: self.port_ohms,
            pulse,
            pulse_delay_s: PULSE_DELAY_SIGMAS * pulse_sigma_s(self.f_max_hz),
            mesh: report.summary(dt_s),
            ports,
            f_max_hz: self.f_max_hz,
        };
        Ok(Trace3dSimulation { sim, run })
    }
}

fn pulse_sigma_s(f_max_hz: f64) -> f64 {
    (2.0 * (PULSE_ATTENUATION_DB / 20.0) * 10f64.ln()).sqrt() / (2.0 * PI * f_max_hz)
}

fn add_copper(kept: &mut PcbBoard, row: usize, copper: impl IntoIterator<Item = CopperFeature>) {
    if let Some(layer) = kept.layers.iter_mut().find(|layer| layer.stackup_row == row) {
        layer.features.extend(copper);
    }
}

/// `hole` with the pads of `net` that `board` has around it.
fn add_hole(kept: &mut PcbBoard, board: &PcbBoard, net: &str, hole: &DrillHole) {
    for layer in &board.layers {
        let is_pad = |feat: &&CopperFeature| {
            feat.net.as_deref() == Some(net)
                && !matches!(feat.role, FeatureRole::Trace | FeatureRole::Pour)
                && feat.shape.contains_point(hole.center)
        };
        add_copper(kept, layer.stackup_row, layer.features.iter().filter(is_pad).cloned());
    }
    kept.drills.push(hole.clone());
}

/// The board with the copper that matters to the tested traces.
fn kept_copper(board: &PcbBoard, setup: &TraceSetup, config: &Trace3dConfig) -> Result<PcbBoard, Pcb3dError> {
    let references = ReferenceNets::new(board, setup.config.reference_nets.as_deref());
    let tested = setup.nets();
    let as_built = setup.config.branches;
    let is_tested = |net: Option<&str>| net.is_some_and(|net| tested.iter().any(|name| name == net));
    let to_path_m = |p: [f64; 2]| {
        let strokes = setup.spans().flat_map(|span| span.points.windows(2));
        strokes.map(|s| point_to_segment_dist(p, s[0], s[1])).fold(f64::INFINITY, f64::min)
    };
    // Along the outline of the feature, closely enough to notice a trace that passes by
    let is_close = |feat: &CopperFeature| {
        let points: Vec<[f64; 2]> = match &feat.shape {
            CopperShape::Segment { a, b, .. } => {
                let steps = (hypot2(b[0] - a[0], b[1] - a[1]) / (0.5 * config.neighbour_reach_m)).ceil().max(1.0);
                (0..=steps as usize)
                    .map(|i| i as f64 / steps)
                    .map(|t| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
                    .collect()
            }
            shape => {
                let (min, max) = shape.aabb();
                vec![[0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])]]
            }
        };
        points.into_iter().any(|p| to_path_m(p) <= config.neighbour_reach_m)
    };
    let features = board.layers.iter().flat_map(|layer| &layer.features);
    let close: HashSet<&str> =
        features.filter(|feat| is_close(feat)).filter_map(|feat| feat.net.as_deref()).collect();
    let is_kept = |net: Option<&str>| match net {
        // What is between the ports is added below
        Some(_) if is_tested(net) => false,
        Some(name) => references.holds(name) || references.floats(name) || close.contains(name),
        None => true,
    };

    let mut kept = board.clone();
    for layer in &mut kept.layers {
        layer.features.retain(|feat| {
            let is_own_pour = as_built && feat.role == FeatureRole::Pour && is_tested(feat.net.as_deref());
            feat.polarity == Polarity::Clear || is_own_pour || is_kept(feat.net.as_deref())
        });
    }
    kept.drills.retain(|drill| !drill.plated || is_kept(drill.net.as_deref()));
    for path in &setup.paths {
        for item in &path.items {
            match item {
                TracePathItem::Span(span) => {
                    let strokes = span.points.windows(2).zip(&span.widths_m);
                    let copper = strokes.map(|(s, &width_m)| CopperFeature::trace_segment(s[0], s[1], width_m, &path.net));
                    add_copper(&mut kept, span.layer, copper);
                }
                TracePathItem::ViaJump(jump) => add_hole(&mut kept, board, &path.net, &jump.drill),
            }
        }
        if !as_built {
            continue;
        }
        // With the role that they have on the board
        let on_board = |row: usize, shape: &CopperShape| -> Vec<CopperFeature> {
            let features = board.layer_by_row(row).into_iter().flat_map(|layer| &layer.features);
            features.filter(|feat| feat.net.as_deref() == Some(&path.net) && feat.shape == *shape).cloned().collect()
        };
        for pad in path.pads_here() {
            add_copper(&mut kept, pad.layer, on_board(pad.layer, &pad.shape));
        }
        for piece in path.branches_here().flat_map(|branch| &branch.pieces) {
            for shape in piece.pads.iter().chain(piece.loads.iter().map(|load| &load.shape)) {
                add_copper(&mut kept, piece.layer, on_board(piece.layer, shape));
            }
            let stroke = |width_m| CopperFeature::trace_segment(piece.start, piece.end, width_m, &path.net);
            add_copper(&mut kept, piece.layer, piece.width_m.map(stroke));
        }
        // Also those that nothing goes on through
        let is_reached = |kept: &PcbBoard, hole: &DrillHole| {
            let copper = kept.layers.iter().flat_map(|layer| &layer.features);
            let mut own = copper.filter(|feat| feat.net.as_deref() == Some(&path.net) && feat.role != FeatureRole::Pour);
            own.any(|feat| feat.shape.contains_point(hole.center))
        };
        for hole in board.drills.iter().filter(|hole| hole.plated && hole.net.as_deref() == Some(&path.net)) {
            if !kept.drills.iter().any(|drill| drill.center == hole.center) && is_reached(&kept, hole) {
                add_hole(&mut kept, board, &path.net, hole);
            }
        }
    }
    Ok(kept)
}

/// Fine cells at the tested traces, with grid lines on their edges. The rest of the copper gets the grid
/// that comes out of that, or each pad and trace nearby would add lines right across the board.
/// Where `span` crosses the edge of a pour on another layer.
fn plane_edges(board: &PcbBoard, span: &TraceSpan, step_m: f64) -> impl Iterator<Item = [f64; 2]> {
    let planes: Vec<Vec<CopperFeature>> = board
        .layers
        .iter()
        .filter(|layer| layer.stackup_row != span.layer)
        .map(|layer| layer.features.clone())
        .collect();
    let span = span.clone();
    planes.into_iter().flat_map(move |features| {
        let has_plane = |s: f64| {
            let found = sample_layer_point(&features, span.sample_at(s).0);
            found.is_some_and(|(_, role)| role == FeatureRole::Pour)
        };
        let steps = (span.length_m / step_m).ceil().max(1.0) as usize;
        let mut edges = Vec::new();
        let mut before = has_plane(0.0);
        for k in 1..=steps {
            let [mut same, mut changed] = [k - 1, k].map(|k| span.length_m * k as f64 / steps as f64);
            let here = has_plane(changed);
            if here != before {
                for _ in 0..12 {
                    let half = 0.5 * (same + changed);
                    if has_plane(half) == before { same = half } else { changed = half }
                }
                edges.push(span.sample_at(changed).0);
            }
            before = here;
        }
        edges
    })
}

fn mesher(
    board: &PcbBoard,
    setup: &TraceSetup,
    gaps: &[PlaneGap],
    config: &Trace3dConfig,
    built: &BoardFdtdScene,
) -> Mesher {
    let res = config.resolution_m;
    let [lx, ly, _] = built.size_m;
    let local = |p: [f64; 2]| [p[0] - built.origin_xy_m[0], p[1] - built.origin_xy_m[1]];
    let slab = |z: (f64, f64)| Aabb::cuboid([0.0, 0.0, z.0], [lx, ly, z.1]);
    let mut mesher = Mesher::new(setup.config.f_max_hz)
        .pml(10)
        .pml_axis(Axis3D::Z, 8)
        .pml_through_axis(Axis3D::X, true, true)
        .pml_through_axis(Axis3D::Y, true, true)
        .padding_axis(Axis3D::Z, config.air_margin_m, config.air_margin_m)
        .pml_settings(PmlConfig {
            epsilon_r_eff: 0.5 * (board.stackup.max_epsilon_r() + 1.0),
            ..PmlConfig::default()
        });
    mesher.snap_tolerance = 0.3 * res;
    let thinnest = board.stackup.layers.iter().map(|layer| layer.thickness_m).filter(|&t| t > 0.0);
    mesher.snap_tolerance_z = Some(0.4 * thinnest.fold(res, f64::min));
    for (layer, &z) in board.stackup.layers.iter().zip(&board.stackup.z_spans_from_bottom()) {
        if z.1 > z.0 {
            let cells = if layer.is_copper() { 1 } else { CELLS_PER_DIELECTRIC };
            let max_step = (layer.thickness_m / cells as f64).max(0.5 * res);
            mesher = mesher.max_step(slab(z), Axis3D::Z, max_step);
        }
    }

    let mut fine = |min: [f64; 2], max: [f64; 2], axes: &[usize], cell_m: f64| {
        for &axis in axes {
            let size = [lx, ly][axis];
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            a[axis] = min[axis].clamp(0.0, size);
            b[axis] = max[axis].clamp(0.0, size);
            if b[axis] > a[axis] {
                let axis = [Axis3D::X, Axis3D::Y][axis];
                mesher = std::mem::replace(&mut mesher, Mesher::new(1.0)).max_step(Aabb::cuboid(a, b), axis, cell_m);
            }
        }
    };
    let reach = 3.0 * res;
    let on_path = setup.spans().flat_map(|span| {
        span.points.windows(2).zip(&span.widths_m).map(|(ends, &width_m)| ([ends[0], ends[1]], width_m))
    });
    // A branch resonates at its length, so it needs the same cells
    let on_branches = setup.branch_pieces().filter_map(|piece| Some(([piece.start, piece.end], piece.width_m?)));
    for (ends, width_m) in on_path.chain(on_branches) {
        let ([a, b], r) = (ends.map(local), 0.5 * width_m);
        let min = [a[0].min(b[0]), a[1].min(b[1])];
        let max = [a[0].max(b[0]), a[1].max(b[1])];
        let runs_along = [max[1] - min[1] < 1e-7, max[0] - min[0] < 1e-7];
        // Lines at both edges, if it runs along an axis
        if let Some(across) = (0..2).find(|&axis| runs_along[1 - axis]) {
            fine(min.map(|v| v - r), max.map(|v| v + r), &[across], res);
        }
        // Along it, only a slanted trace needs fine cells
        let axes: &[usize] = match runs_along {
            [true, false] => &[1],
            [false, true] => &[0],
            _ => &[0, 1],
        };
        fine(min.map(|v| v - r - reach), max.map(|v| v + r + reach), axes, res);
    }
    // In coarse cells, a pad grows until it touches the copper beside it
    let on_the_way = setup.branch_pieces().flat_map(|piece| &piece.loads).filter(|load| !load.is_teardrop);
    let at_ends = setup.branch_pieces().flat_map(|piece| &piece.pads);
    for pad in at_ends.chain(on_the_way.map(|load| &load.shape)) {
        let (min, max) = pad.aabb();
        let (min, max) = (local(min), local(max));
        fine(min.map(|v| v - 2.0 * reach), min, &[0, 1], res);
        fine(min, max, &[0, 1], res);
        fine(max, max.map(|v| v + 2.0 * reach), &[0, 1], res);
    }
    // Lines where a plane starts or ends along the way, or the length of a gap depends on the cells
    for span in setup.spans() {
        for p in plane_edges(board, span, res).map(local) {
            fine(p.map(|v| v - reach), p, &[0, 1], res);
            fine(p, p.map(|v| v + reach), &[0, 1], res);
        }
    }
    let drills = setup.via_jumps().map(|jump| &jump.drill);
    for drill in drills.chain(setup.branch_pieces().filter_map(|piece| piece.via.as_ref())) {
        let (c, r) = (local(drill.center), 1.5 * drill.drill_diameter_m);
        fine(c.map(|v| v - r), c, &[0, 1], res);
        fine(c, c.map(|v| v + r), &[0, 1], res);
    }
    // The return current goes round a gap, so its far edges matter as much as those under the trace
    for gap in gaps {
        let ends = gap.outermost(board).map(local);
        for (k, p) in ends.into_iter().enumerate() {
            let axis = k / 2;
            for (min, max) in [(p.map(|v| v - reach), p), (p, p.map(|v| v + reach))] {
                fine(min, max, &[axis], 2.0 * res);
            }
        }
        let [min, max] = [[ends[0][0], ends[2][1]], [ends[1][0], ends[3][1]]];
        fine(min, max, &[0, 1], 2.0 * res);
    }
    for (id, _) in built.scene.shapes() {
        if built.scene.meta(id).is_none_or(|meta| meta.role != ShapeRole::Dielectric) {
            mesher = mesher.unanchored(id);
        }
    }
    mesher
}

/// What drives and measures a [`Trace3dSimulation`].
struct TraceRun {
    /// Those of port 1, then those of port 2.
    ports: Vec<LumpedPortHandle>,
    sources: Vec<SourceHandle>,
    n_leads: usize,
    port_ohms: f64,
    pulse: Vec<f32>,
    pulse_delay_s: f64,
    mesh: MeshSummary,
    f_max_hz: f64,
}

impl PulsedRun for TraceRun {
    type Results = Trace3dResults;

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        let v_open = f64::from(self.pulse.get(step).copied().unwrap_or(0.0));
        self.ports[source_idx].source_value(if source_idx == 0 { v_open } else { -v_open })
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.ports[..self.n_leads].iter().map(|port| &port.voltage.handle).collect()
    }

    fn total_steps(&self) -> usize {
        self.pulse.len()
    }

    fn results(&self, _steps_completed: usize) -> Trace3dResults {
        let voltages: Vec<Vec<(f64, f64)>> =
            self.ports[..self.n_leads].iter().map(|port| port.voltage.history()).collect();
        let n = voltages.iter().map(Vec::len).min().unwrap_or(0).min(self.pulse.len());
        // Each lead sees half of its source, and a pair is driven by two in opposite directions
        let incident: Vec<f64> =
            self.pulse[..n].iter().map(|&v| 0.5 * self.n_leads as f64 * f64::from(v)).collect();
        let voltage = |k: usize| match voltages.as_slice() {
            [p, n] => p[k].1 - n[k].1,
            one => one[0][k].1,
        };
        let reflected: Vec<f64> = (0..n).map(|k| voltage(k) - incident[k]).collect();
        let tdr = TdrProfile::new(&incident, &reflected, self.mesh.dt_s, self.pulse_delay_s, self.port_ohms, &[]);
        Trace3dResults { tdr, f_max_hz: self.f_max_hz, mesh: self.mesh.clone() }
    }
}

/// A [`Trace3dScene`] on the GPU.
pub struct Trace3dSimulation {
    pub sim: Simulation,
    run: TraceRun,
}

impl Trace3dSimulation {
    pub fn mesh(&self) -> &MeshSummary {
        &self.run.mesh
    }

    pub fn total_steps(&self) -> usize {
        self.run.total_steps()
    }

    /// The simulation, and what drives and measures it, to step it without waiting.
    pub fn into_parts(self) -> (Simulation, impl PulsedRun<Results = Trace3dResults>) {
        (self.sim, self.run)
    }

    pub async fn run(mut self) -> Result<Trace3dResults, Pcb3dError> {
        run_to_completion(&self.run, &mut self.sim).await.map_err(Pcb3dError::Simulation)?;
        Ok(self.run.results(self.run.total_steps()))
    }
}

/// What a [`Trace3dSimulation`] measured.
#[derive(Clone, Debug)]
pub struct Trace3dResults {
    /// Seen from port 1.
    pub tdr: TdrProfile,
    /// The highest frequency in its pulse, [`TraceConfig::f_max_hz`](pcb_features::TraceConfig::f_max_hz).
    pub f_max_hz: f64,
    pub mesh: MeshSummary,
}

/// How far the calculated TDR curve of a trace is from its 3D simulation, see [`Trace3dResults::compare`].
#[derive(Clone, Debug, PartialEq)]
pub struct TdrDifference {
    /// Round-trip time from port 1 (seconds).
    pub time_s: Vec<f64>,
    pub profile_ohms: Vec<f64>,
    pub simulated_ohms: Vec<f64>,
}

impl TdrDifference {
    /// Compares `profile`, a calculated TDR curve, with `simulated`, that of a 3D simulation of the same [`TraceSetup`].
    /// Both have a pulse with frequencies up to `f_max_hz`. The ends are left out for as long as the step needs to rise there, since the ports only
    /// exist in 3D. Fails if nothing is left of a trace that short.
    pub fn new(profile: &TdrProfile, simulated: &TdrProfile, f_max_hz: f64) -> Result<Self, Pcb3dError> {
        let end_s = profile.overall.as_ref().map_or(0.0, |path| path.end_s);
        // The step is within 3% of its height by then
        let rise_s = 2.0 * pulse_sigma_s(f_max_hz);
        let mut out = Self { time_s: Vec::new(), profile_ohms: Vec::new(), simulated_ohms: Vec::new() };
        for (time_s, simulated) in simulated.samples().filter(|(t, _)| (rise_s..=end_s - rise_s).contains(t)) {
            let after = profile.time_s.partition_point(|&t| t <= time_s);
            if after == 0 || after >= profile.time_s.len() {
                continue;
            }
            let [t0, t1] = [profile.time_s[after - 1], profile.time_s[after]];
            let [z0, z1] = [profile.z_ohms[after - 1], profile.z_ohms[after]];
            out.time_s.push(time_s);
            out.profile_ohms.push(z0 + (z1 - z0) * (time_s - t0) / (t1 - t0));
            out.simulated_ohms.push(simulated);
        }
        if out.time_s.is_empty() {
            return Err(Pcb3dError::Simulation(format!(
                "the trace is too short to compare: a step takes {:.0} ps to its end and back, and {:.0} ps to rise",
                end_s * 1e12,
                2.0 * rise_s * 1e12
            )));
        }
        Ok(out)
    }

    /// The profile's error at each time, as a fraction of the simulated impedance.
    pub fn relative(&self) -> impl Iterator<Item = f64> + '_ {
        self.profile_ohms.iter().zip(&self.simulated_ohms).map(|(profile, simulated)| profile / simulated - 1.0)
    }

    /// The largest of [`Self::relative`], without its sign.
    pub fn worst(&self) -> f64 {
        self.relative().fold(0.0, |worst, error| worst.max(error.abs()))
    }
}

impl Trace3dResults {
    /// How far `profile` is from this, see [`TdrDifference::new`]. It is the TDR curve of the same [`TraceSetup`].
    pub fn compare(&self, profile: &TdrProfile) -> Result<TdrDifference, Pcb3dError> {
        TdrDifference::new(profile, &self.tdr, self.f_max_hz)
    }
}
