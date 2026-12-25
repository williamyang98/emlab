//! Shapes that have an exact formula, so that all of the difference is the solver's. Only that of
//! the coplanar line isn't quite.

use std::f64::consts::PI;

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, DiscreteScene2d, Grid2d, Material2d, MeshReport2d, Mesher2d, Shape2d,
    Solution2d, Solve2d, SolveJob, SolveOutput, TemResults2d, scene::NetId,
};
use rf_math::{
    LineMode, LineModes, coupled_stripline_cohn, disc_over_plane_capacitance_f, grounded_cpw_z0, offset_coax_z0,
    spheres_capacitance_f, stripline_cohn, two_layer_coax, wire_over_plane_z0,
};
use sim_report::{InfoRow, MetricCheck, Report};

use crate::{
    BuiltScenario2d, Scenario2dId, Scenario2dRun, ScenarioSolve,
    cases::{DIEL_COLOR, PTFE_COLOR, grid_info, rel_err_check},
};

/// An impedance and its effective εr that a line should have.
struct Expected {
    name: &'static str,
    mode: fn(&LineModes) -> Option<LineMode>,
    z0_ohms: f64,
    z0_tol_pct: f64,
    eps_eff: f64,
    eps_tol_pct: f64,
}

/// A line whose modes are compared with a formula. Its nets are `gnd` and the `signals`.
fn line(
    id: Scenario2dId,
    scene: ContinuousScene2d,
    mesher: &Mesher2d,
    signals: &[&str],
    formula: &'static str,
    expected: Vec<Expected>,
) -> Result<BuiltScenario2d, String> {
    let (discrete, mesh) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
    let solve = Solve2d::tem((scene.clone(), discrete.clone(), mesh.clone()), "gnd", signals)?.map(
        move |res: TemResults2d| {
            let modes = res.tem.modes();
            let mut metrics = Vec::new();
            let mut summary = Vec::new();
            for e in &expected {
                let mode = (e.mode)(&modes).ok_or_else(|| format!("{} is missing", e.name))?;
                metrics.push(rel_err_check(e.name, mode.z0_ohms, e.z0_ohms, "Ω", e.z0_tol_pct));
                let name = format!("Effective εr of {}", e.name);
                metrics.push(rel_err_check(&name, mode.eps_eff, e.eps_eff, "", e.eps_tol_pct));
                summary.push(format!("{} = {:.2} Ω (theory {:.2} Ω)", e.name, mode.z0_ohms, e.z0_ohms));
            }
            Ok(finish(id, res.scene, res.discrete, res.mesh, res.solutions, summary.join(", "), formula, metrics))
        },
    );
    Ok(BuiltScenario2d { id, scene, discrete, mesh, solve: ScenarioSolve::Fields(solve) })
}

/// Two conductors around an axis, whose capacitance is compared with a formula.
fn capacitor(
    id: Scenario2dId,
    scene: ContinuousScene2d,
    (discrete, mesh): (DiscreteScene2d, MeshReport2d),
    signal: NetId,
    formula: &'static str,
    expected_f: f64,
    tol_pct: f64,
) -> Result<BuiltScenario2d, String> {
    let job = SolveJob::SolveNets { scene: discrete.clone(), excitations: vec![vec![(signal, 1.0)]] };
    let meshed = (scene.clone(), discrete.clone(), mesh.clone());
    let solve = Solve2d::new(vec![job], move |outputs| {
        let Ok([SolveOutput::Solutions(mut solutions)]) = <[_; 1]>::try_from(outputs) else {
            return Err("unexpected solver output".to_owned());
        };
        let solution = solutions.pop().ok_or("missing solution")?;
        let (scene, discrete, mesh) = meshed;
        let c_ff = 1e15 * solution.conductor_charge(discrete.net_nodes(signal).iter().copied());
        let expected_ff = 1e15 * expected_f;
        let summary = format!("C = {c_ff:.1} fF (theory {expected_ff:.1} fF)");
        let metrics = vec![rel_err_check("Capacitance C", c_ff, expected_ff, "fF", tol_pct)];
        let solutions = vec![("Signal (+1 V)".to_owned(), solution)];
        Ok(finish(id, scene, discrete, mesh, solutions, summary, formula, metrics))
    });
    Ok(BuiltScenario2d { id, scene, discrete, mesh, solve: ScenarioSolve::Fields(solve) })
}

#[allow(clippy::too_many_arguments)]
fn finish(
    id: Scenario2dId,
    scene: ContinuousScene2d,
    discrete: DiscreteScene2d,
    mesh: MeshReport2d,
    solutions: Vec<(String, Solution2d)>,
    summary: String,
    formula: &'static str,
    metrics: Vec<MetricCheck>,
) -> Scenario2dRun {
    let mut info = grid_info(&discrete);
    info.push(InfoRow::new("Formula", formula));
    let report = Report { summary, info, metrics, ..Default::default() };
    Scenario2dRun { id, scene, discrete, mesh, solutions, report }
}

/// Cells grow slowly away from the copper. With the usual 1.3 times, that is most of the difference: 0.4 % instead of
/// 0.02 % for a wire over a plane.
fn mesher() -> Mesher2d {
    Mesher2d::new().max_ratio(1.1)
}

const WIRE_RADIUS_M: f64 = 0.5e-3;
/// Height of the wire's centre over the plane, and half the distance between two wires.
const WIRE_HEIGHT_M: f64 = 1.5e-3;
/// Air around the wires. The boundary cuts off the field beyond it: 20 heights make the impedance 0.14 % too high, 10
/// heights 0.8 %, and 5 heights 3 %.
const WIRE_AIR_M: f64 = 40.0 * WIRE_HEIGHT_M;

fn wire_mesher() -> Mesher2d {
    mesher().max_cell(0.1 * WIRE_AIR_M)
}

pub(crate) fn wire_over_plane(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");
    scene.add_conductor(gnd, Shape2d::segment([-WIRE_AIR_M, 0.0], [WIRE_AIR_M, 0.0]));
    let wire = scene.add_conductor(sig, Shape2d::circle([0.0, WIRE_HEIGHT_M], WIRE_RADIUS_M));
    let mesher = wire_mesher().padding_axis(Axis2d::Y, 0.0, WIRE_AIR_M).refine(wire, WIRE_RADIUS_M / 16.0);
    let expected = Expected {
        name: "Z0",
        mode: |m| m.single,
        z0_ohms: wire_over_plane_z0(WIRE_RADIUS_M, WIRE_HEIGHT_M, 1.0),
        z0_tol_pct: 0.05,
        eps_eff: 1.0,
        eps_tol_pct: 0.001,
    };
    line(id, scene, &mesher, &["sig"], "η₀ / 2π · acosh(h / a)", vec![expected])
}

pub(crate) fn two_wires(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let mut scene = ContinuousScene2d::cartesian();
    // There is no ground: the pair only has a differential mode
    scene.add_net("gnd");
    let mut mesher = wire_mesher().padding(WIRE_AIR_M);
    for (name, x) in [("sig_p", -WIRE_HEIGHT_M), ("sig_n", WIRE_HEIGHT_M)] {
        let net = scene.add_net(name);
        let wire = scene.add_conductor(net, Shape2d::circle([x, 0.0], WIRE_RADIUS_M));
        mesher = mesher.refine(wire, WIRE_RADIUS_M / 16.0);
    }
    let expected = Expected {
        name: "Z_diff",
        mode: LineModes::differential,
        // The plane halfway between them has no voltage, so each wire is one over a plane
        z0_ohms: 2.0 * wire_over_plane_z0(WIRE_RADIUS_M, WIRE_HEIGHT_M, 1.0),
        z0_tol_pct: 0.05,
        eps_eff: 1.0,
        eps_tol_pct: 0.001,
    };
    line(id, scene, &mesher, &["sig_p", "sig_n"], "η₀ / π · acosh(D / 2a)", vec![expected])
}

const COAX_INNER_M: f64 = 0.5e-3;
const COAX_OUTER_M: f64 = 1.8e-3;

/// A coaxial cable filled with `epsilon_r`, whose inner conductor is `offset_m` to the right.
fn coax(epsilon_r: f64, offset_m: f64) -> (ContinuousScene2d, Mesher2d) {
    let half = COAX_OUTER_M + 0.2e-3;
    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");
    let square = Shape2d::rect([-half, -half], [half, half]);
    scene.add_dielectric(Material2d::dielectric("filling", epsilon_r, PTFE_COLOR), square.clone());
    scene.add_conductor(gnd, square);
    scene.remove_conductor(gnd, Shape2d::circle([0.0, 0.0], COAX_OUTER_M));
    scene.add_conductor(sig, Shape2d::circle([offset_m, 0.0], COAX_INNER_M));
    (scene, mesher().max_cell(COAX_INNER_M / 16.0))
}

pub(crate) fn offset_coax(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let (eps_r, offset) = (2.25, 0.8e-3);
    let (scene, mesher) = coax(eps_r, offset);
    let expected = Expected {
        name: "Z0",
        mode: |m| m.single,
        z0_ohms: offset_coax_z0(COAX_INNER_M, COAX_OUTER_M, offset, eps_r),
        z0_tol_pct: 0.05,
        eps_eff: eps_r,
        eps_tol_pct: 0.001,
    };
    line(id, scene, &mesher, &["sig"], "η₀ / 2π√εᵣ · acosh((a² + b² − d²) / 2ab)", vec![expected])
}

pub(crate) fn layered_coax(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let (inner_eps, outer_eps, between) = (4.4, 1.0, 1.0e-3);
    let (mut scene, mesher) = coax(outer_eps, 0.0);
    scene.add_dielectric(
        Material2d::dielectric("inner layer", inner_eps, DIEL_COLOR),
        Shape2d::circle([0.0, 0.0], between),
    );
    let theory = two_layer_coax([COAX_INNER_M, between, COAX_OUTER_M], [inner_eps, outer_eps]);
    let expected = Expected {
        name: "Z0",
        mode: |m| m.single,
        z0_ohms: theory.z0_ohms,
        z0_tol_pct: 0.6,
        eps_eff: theory.eps_eff,
        eps_tol_pct: 1.2,
    };
    line(id, scene, &mesher, &["sig"], "C' = 2πε₀ / (ln(m / a) / ε₁ + ln(b / m) / ε₂)", vec![expected])
}

pub(crate) fn spheres(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let (inner, outer, eps_r) = (0.5e-3_f64, 1.5e-3_f64, 4.0);
    // Circles have to stay on one side of the axis, so these are polygons, whose corners would each get a grid line
    let arc = |radius: f64| -> Vec<[f64; 2]> {
        let corner = |k| {
            let angle = PI * f64::from(k) / 256.0;
            [radius * angle.sin(), radius * angle.cos()]
        };
        (0..=256).map(corner).collect()
    };
    let cell = inner / 16.0;
    let cells = (1.1 * outer / cell).ceil() as usize;
    let half = cells as f64 * cell;
    let grid = Grid2d::uniform_at([0.0, -half], cells, 2 * cells, cell, cell).map_err(|e| e.to_string())?;

    let mut scene = ContinuousScene2d::cylindrical();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");
    let around = Shape2d::rect([0.0, -half], [half, half]);
    scene.add_dielectric(Material2d::dielectric("filling", eps_r, DIEL_COLOR), around);
    // Removing a sphere from a block would leave its edge on the axis, which would be a grounded wire
    let block = [[0.0, -half], [half, -half], [half, half], [0.0, half]];
    scene.add_conductor(gnd, Shape2d::polygon([arc(outer), block.to_vec()].concat()));
    scene.add_conductor(sig, Shape2d::polygon(arc(inner)));
    let meshed = Mesher2d::new().mesh_onto(&scene, grid).map_err(|e| e.to_string())?;
    let expected = spheres_capacitance_f(inner, outer, eps_r);
    capacitor(id, scene, meshed, sig, "4πε₀εᵣ · ab / (b − a)", expected, 0.05)
}

pub(crate) fn disc_over_plane(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let (radius, height) = (1.0e-3, 0.1e-3);
    let air = 20.0 * radius;
    let mut scene = ContinuousScene2d::cylindrical();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");
    scene.add_conductor(gnd, Shape2d::segment([0.0, 0.0], [air, 0.0]));
    scene.add_conductor(sig, Shape2d::segment([0.0, height], [radius, height]));
    let gap = Aabb2d::new([0.0, 0.0], [1.2 * radius, 2.0 * height]);
    let mesher = mesher()
        .max_cell(0.1 * air)
        .padding_axis(Axis2d::Y, 0.0, air)
        .refine(gap, height / 8.0)
        .corner_cell(height / 64.0);
    let expected = disc_over_plane_capacitance_f(radius, height, 1.0);
    let meshed = mesher.mesh(&scene).map_err(|e| e.to_string())?;
    capacitor(id, scene, meshed, sig, "Love (1949)", expected, 0.2)
}

/// Traces without thickness between two planes, from the left edge to the width of each.
fn thin_stripline(traces: &[(&'static str, f64)], width: f64, spacing: f64, eps_r: f64) -> (ContinuousScene2d, Mesher2d) {
    let reach = traces.iter().map(|&(_, x)| (x.abs()).max((x + width).abs())).fold(0.0, f64::max) + 3.0 * spacing;
    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    scene.add_dielectric(
        Material2d::dielectric("board", eps_r, DIEL_COLOR),
        Shape2d::rect([-reach, 0.0], [reach, spacing]),
    );
    for y in [0.0, spacing] {
        scene.add_conductor(gnd, Shape2d::segment([-reach, y], [reach, y]));
    }
    let y = 0.5 * spacing;
    for &(name, x) in traces {
        let net = scene.add_net(name);
        scene.add_conductor(net, Shape2d::segment([x, y], [x + width, y]));
    }
    (scene, mesher().max_cell(spacing / 16.0).corner_cell(spacing / 500.0))
}

pub(crate) fn stripline(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let (width, spacing, eps_r) = (0.36e-3, 0.8e-3, 4.4);
    let (scene, mesher) = thin_stripline(&[("sig", -0.5 * width)], width, spacing, eps_r);
    let half = 0.5 * spacing;
    let expected = Expected {
        name: "Z0",
        mode: |m| m.single,
        z0_ohms: stripline_cohn(width, half, eps_r, half, eps_r, 0.0)?.z0_ohms,
        z0_tol_pct: 0.3,
        eps_eff: eps_r,
        eps_tol_pct: 0.001,
    };
    line(id, scene, &mesher, &["sig"], "Cohn (1954), without thickness", vec![expected])
}

pub(crate) fn stripline_pair(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let (width, gap, spacing, eps_r) = (0.28e-3, 0.2e-3, 0.8e-3, 4.4);
    let traces = [("sig_p", -0.5 * gap - width), ("sig_n", 0.5 * gap)];
    let (scene, mesher) = thin_stripline(&traces, width, spacing, eps_r);
    let theory = coupled_stripline_cohn(width, gap, spacing, eps_r, 0.0)?;
    let mode = |name, mode, z0_ohms| Expected {
        name,
        mode,
        z0_ohms,
        z0_tol_pct: 0.5,
        eps_eff: eps_r,
        eps_tol_pct: 0.001,
    };
    let expected = vec![
        mode("Z_diff", LineModes::differential, theory.z_diff_ohms),
        mode("Z_common", LineModes::common, theory.z_common_ohms),
    ];
    line(id, scene, &mesher, &["sig_p", "sig_n"], "Cohn (1955), without thickness", expected)
}

pub(crate) fn coplanar(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let (width, slot, height, eps_r) = (0.5e-3, 0.15e-3, 0.3e-3, 4.4);
    let reach = 20.0 * height;
    let edge = 0.5 * width + slot;
    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");
    scene.add_dielectric(
        Material2d::dielectric("board", eps_r, DIEL_COLOR),
        Shape2d::rect([-reach, 0.0], [reach, height]),
    );
    scene.add_conductor(gnd, Shape2d::segment([-reach, 0.0], [reach, 0.0]));
    scene.add_conductor(gnd, Shape2d::segment([-reach, height], [-edge, height]));
    scene.add_conductor(gnd, Shape2d::segment([edge, height], [reach, height]));
    scene.add_conductor(sig, Shape2d::segment([-0.5 * width, height], [0.5 * width, height]));
    let mesher = mesher()
        .max_cell(0.1 * reach)
        .padding_axis(Axis2d::Y, 0.0, reach)
        .refine(Aabb2d::new([-2.0 * edge, 0.0], [2.0 * edge, 2.0 * height]), height / 16.0)
        .corner_cell(slot / 200.0);
    let (z0_ohms, eps_eff) = grounded_cpw_z0(width, slot, height, eps_r)?;
    let expected =
        Expected { name: "Z0", mode: |m| m.single, z0_ohms, z0_tol_pct: 0.5, eps_eff, eps_tol_pct: 0.3 };
    line(id, scene, &mesher, &["sig"], "Wadell §3.4.3, without thickness", vec![expected])
}
