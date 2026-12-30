//! Implementations of all built-in 2D electrostatic validation & scaling scenarios.

use std::f64::consts::PI;

use electrostatic_2d::{
    Aabb2d, ContinuousScene2d, CoordSystem2d, EPSILON_0, Material2d, Mesher2d, OuterBoundary,
    Shape2d, Solve2d, SolveJob, SolveOutput, TemResults2d,
};
use rf_math::ETA_0_SI;
use sim_report::{InfoRow, MetricCheck, PlotData, PlotSeries, Report};
use transmission_line_2d::{Line2d, LineConfig, LinePreset};
use via_25d::{
    Via25dConfig, Via25dResults, ViaConfig, ViaPreset, s11_limit_ghz,
    slices::{mesh_side, mesh_top_antipad, mesh_top_core},
};

use crate::{BuiltScenario2d, Scenario2dId, Scenario2dRun, ScenarioSolve, exact};

pub(crate) const DIEL_COLOR: [f32; 4] = [0.24, 0.56, 0.38, 1.0];
pub(crate) const PTFE_COLOR: [f32; 4] = [0.85, 0.88, 0.92, 1.0];

pub(crate) fn build(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    match id {
        Scenario2dId::AnalyticalParallelPlate => build_parallel_plate(id),
        Scenario2dId::AnalyticalCoaxCartesian => build_coax_cartesian(id, 40e-6),
        Scenario2dId::AnalyticalCoaxCylindrical => build_coax_cylindrical(id),
        Scenario2dId::AnalyticalWireOverPlane => exact::wire_over_plane(id),
        Scenario2dId::AnalyticalTwoWires => exact::two_wires(id),
        Scenario2dId::AnalyticalOffsetCoax => exact::offset_coax(id),
        Scenario2dId::AnalyticalLayeredCoax => exact::layered_coax(id),
        Scenario2dId::AnalyticalSpheres => exact::spheres(id),
        Scenario2dId::AnalyticalDiscOverPlane => exact::disc_over_plane(id),
        Scenario2dId::AnalyticalStripline => exact::stripline(id),
        Scenario2dId::AnalyticalStriplinePair => exact::stripline_pair(id),
        Scenario2dId::AnalyticalCoplanar => exact::coplanar(id),
        Scenario2dId::LineMicrostripSingle => build_line_preset(id, LinePreset::MicrostripSingle),
        Scenario2dId::LineMicrostripDiff => {
            build_line_preset(id, LinePreset::MicrostripDifferential)
        }
        Scenario2dId::LineStriplineSingle => build_line_preset(id, LinePreset::StriplineSingle),
        Scenario2dId::LineStriplineDiff => build_line_preset(id, LinePreset::StriplineDifferential),
        Scenario2dId::LineMicrostripCpw => {
            build_line_preset(id, LinePreset::MicrostripCoplanarSingle)
        }
        Scenario2dId::LineStriplineBroadside => {
            build_line_preset(id, LinePreset::StriplineBroadsidePair)
        }
        Scenario2dId::ViaTopSingleCage => {
            build_via_top_core(id, Via25dConfig::from_via(ViaConfig::coax_4layer_default()))
        }
        Scenario2dId::ViaTopDiffCage => {
            build_via_top_core(id, Via25dConfig::from_via(ViaConfig::diff_coax_4layer_default()))
        }
        Scenario2dId::ViaTopSingleAntipad => {
            build_via_top_antipad(id, Via25dConfig::from_preset(ViaPreset::FourLayer))
        }
        Scenario2dId::ViaTopDiffAntipad => {
            build_via_top_antipad(id, Via25dConfig::from_preset(ViaPreset::FourLayerDifferential))
        }
        Scenario2dId::ViaSide3LayerFr4 => {
            build_via_side(id, Via25dConfig::from_preset(ViaPreset::FourLayer))
        }
        Scenario2dId::ViaSide4LayerFr4 => {
            build_via_side(id, Via25dConfig::from_preset(ViaPreset::SixLayerStub))
        }
        Scenario2dId::Via25dFourLayerSingle => build_via_25d(id, ViaPreset::FourLayer),
        Scenario2dId::Via25dFourLayerDiff => build_via_25d(id, ViaPreset::FourLayerDifferential),
        Scenario2dId::Via25dSixLayerStub => build_via_25d(id, ViaPreset::SixLayerStub),
        Scenario2dId::Via25dSixLayerBackdrilled => {
            build_via_25d(id, ViaPreset::SixLayerBackdrilled)
        }
        Scenario2dId::ScalingCoaxCoarse => build_coax_cartesian(id, 60e-6),
        Scenario2dId::ScalingCoaxMedium => build_coax_cartesian(id, 25e-6),
        Scenario2dId::ScalingCoaxFine => build_coax_cartesian(id, 12e-6),
        Scenario2dId::ScalingCoupledBus8 => build_coupled_bus_8(id),
    }
}

pub(crate) fn rel_err_check(
    name: &str,
    measured: f64,
    expected: f64,
    unit: &str,
    tol_pct: f64,
) -> MetricCheck {
    let err_pct = 100.0 * (measured - expected).abs() / expected.abs().max(1e-30);
    let passed = measured.is_finite() && err_pct <= tol_pct;
    MetricCheck::evaluated(
        name,
        format!("{measured:.3} {unit}"),
        format!("{expected:.3} {unit} (±{tol_pct}%)"),
        format!("{err_pct:.2}%"),
        passed,
    )
}

pub(crate) fn grid_info(discrete: &electrostatic_2d::DiscreteScene2d) -> Vec<InfoRow> {
    let g = discrete.grid();
    let coord = match discrete.coord_system() {
        CoordSystem2d::Cartesian => "Cartesian (x, y)",
        CoordSystem2d::Cylindrical => "Cylindrical (r, z)",
    };
    vec![
        InfoRow::new("Coordinates", coord),
        InfoRow::new("Grid cells", format!("{} × {}", g.nx(), g.ny())),
        InfoRow::new("Nodes (DOF)", format!("{}", g.num_nodes())),
    ]
}

// ---------------------------------------------------------------------------
// Analytical scenarios
// ---------------------------------------------------------------------------

fn build_parallel_plate(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let width = 20.0e-3;
    let gap = 2.0e-3;
    let eps_r = 4.0_f64;

    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");
    scene.add_dielectric(
        Material2d::dielectric("diel", eps_r, DIEL_COLOR),
        Shape2d::rect([0.0, 0.0], [width, gap]),
    );
    scene.add_conductor(gnd, Shape2d::segment([0.0, 0.0], [width, 0.0]));
    scene.add_conductor(sig, Shape2d::segment([0.0, gap], [width, gap]));

    let mesher = Mesher2d::new()
        .max_cell(0.2e-3)
        .outer_boundary(OuterBoundary::Neumann);
    let (discrete, mesh) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
    let expected_c_pf_m = 1e12 * EPSILON_0 * eps_r * width / gap;

    let solve_discrete = discrete.clone();
    let solve_scene = scene.clone();
    let solve_mesh = mesh.clone();
    let job = SolveJob::SolveNets {
        scene: discrete.clone(),
        excitations: vec![vec![(sig, 1.0)]],
    };
    let solve = Solve2d::new(vec![job], move |outputs| {
        let Ok([SolveOutput::Solutions(mut sols)]) =
            <[_; 1]>::try_from(outputs)
        else {
            return Err("unexpected solver output".to_owned());
        };
        let sol = sols.pop().ok_or("missing solution")?;
        let c_pf_m = 1e12 * sol.conductor_charge(solve_discrete.net_nodes(sig).iter().copied());
        let check = rel_err_check("Capacitance C'", c_pf_m, expected_c_pf_m, "pF/m", 0.5);
        let mut report = Report {
            summary: format!("C' = {c_pf_m:.2} pF/m (theory {expected_c_pf_m:.2} pF/m)"),
            info: grid_info(&solve_discrete),
            metrics: vec![check],
            ..Default::default()
        };
        report.info.push(InfoRow::new("Formula", "ε₀ εᵣ W / d"));
        Ok(Scenario2dRun {
            id,
            scene: solve_scene,
            discrete: solve_discrete,
            mesh: solve_mesh,
            solutions: vec![("Signal (+1 V)".to_owned(), sol)],
            report,
        })
    });

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Fields(solve),
    })
}

fn build_coax_cartesian(id: Scenario2dId, resolution_m: f64) -> Result<BuiltScenario2d, String> {
    let a = 0.5e-3;
    let b = 1.8e-3;
    let eps_r = 2.25_f64;
    let half = b + 0.3e-3;

    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");

    scene.add_dielectric(
        Material2d::dielectric("ptfe", eps_r, PTFE_COLOR),
        Shape2d::rect([-half, -half], [half, half]),
    );
    scene.add_conductor(gnd, Shape2d::rect([-half, -half], [half, half]));
    scene.remove_conductor(gnd, Shape2d::circle([0.0, 0.0], b));
    let inner = scene.add_conductor(sig, Shape2d::circle([0.0, 0.0], a));

    let mesher = Mesher2d::new()
        .max_cell(resolution_m * 3.0)
        .refine(Aabb2d::new([-b, -b], [b, b]), resolution_m)
        .refine(inner, resolution_m);
    let (discrete, mesh) = mesher.mesh(&scene).map_err(|e| e.to_string())?;

    let expected_z0 = (ETA_0_SI / (2.0 * PI * eps_r.sqrt())) * (b / a).ln();
    let expected_c_pf_m = 1e12 * 2.0 * PI * EPSILON_0 * eps_r / (b / a).ln();

    let solve = Solve2d::tem((scene.clone(), discrete.clone(), mesh.clone()), "gnd", &["sig"])?
        .map(move |res: TemResults2d| {
            let single = res.tem.modes().single.ok_or("missing single-ended mode")?;
            let c_pf_m = 1e12 * res.tem.capacitance.get(0, 0);
            let metrics = vec![
                rel_err_check("Impedance Z0", single.z0_ohms, expected_z0, "Ω", 3.0),
                rel_err_check("Capacitance C'", c_pf_m, expected_c_pf_m, "pF/m", 3.0),
                rel_err_check("Effective εr", single.eps_eff, eps_r, "", 1.0),
            ];
            let report = Report {
                summary: format!(
                    "Z0 = {:.2} Ω (theory {:.2} Ω), C' = {:.1} pF/m",
                    single.z0_ohms, expected_z0, c_pf_m
                ),
                info: grid_info(&res.discrete),
                metrics,
                ..Default::default()
            };
            Ok(Scenario2dRun {
                id,
                scene: res.scene,
                discrete: res.discrete,
                mesh: res.mesh,
                solutions: res.solutions,
                report,
            })
        });

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Fields(solve),
    })
}

fn build_coax_cylindrical(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let a = 0.5e-3;
    let b = 2.0e-3;
    let length = 10.0e-3;
    let eps_r = 4.0_f64;

    let mut scene = ContinuousScene2d::cylindrical();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");
    scene.add_dielectric(
        Material2d::dielectric("diel", eps_r, DIEL_COLOR),
        Shape2d::rect([0.0, 0.0], [b, length]),
    );
    scene.add_conductor(sig, Shape2d::rect([0.0, 0.0], [a, length]));
    scene.add_conductor(gnd, Shape2d::segment([b, 0.0], [b, length]));

    let mesher = Mesher2d::new()
        .max_cell(0.1e-3)
        .outer_boundary(OuterBoundary::Neumann);
    let (discrete, mesh) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
    let expected_c_pf = 1e12 * 2.0 * PI * EPSILON_0 * eps_r * length / (b / a).ln();

    let solve_discrete = discrete.clone();
    let solve_scene = scene.clone();
    let solve_mesh = mesh.clone();
    let job = SolveJob::SolveNets {
        scene: discrete.clone(),
        excitations: vec![vec![(sig, 1.0)]],
    };
    let solve = Solve2d::new(vec![job], move |outputs| {
        let Ok([SolveOutput::Solutions(mut sols)]) =
            <[_; 1]>::try_from(outputs)
        else {
            return Err("unexpected solver output".to_owned());
        };
        let sol = sols.pop().ok_or("missing solution")?;
        let c_pf = 1e12 * sol.conductor_charge(solve_discrete.net_nodes(sig).iter().copied());
        let report = Report {
            summary: format!("C = {c_pf:.3} pF (theory {expected_c_pf:.3} pF)"),
            info: grid_info(&solve_discrete),
            metrics: vec![rel_err_check("Capacitance C", c_pf, expected_c_pf, "pF", 1.5)],
            ..Default::default()
        };
        Ok(Scenario2dRun {
            id,
            scene: solve_scene,
            discrete: solve_discrete,
            mesh: solve_mesh,
            solutions: vec![("Inner (+1 V)".to_owned(), sol)],
            report,
        })
    });

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Fields(solve),
    })
}

// ---------------------------------------------------------------------------
// Presets of `transmission_line_2d`
// ---------------------------------------------------------------------------

fn build_line_preset(id: Scenario2dId, preset: LinePreset) -> Result<BuiltScenario2d, String> {
    let config = Line2d(LineConfig::from_preset(preset));
    let meshed = config.mesh()?;
    let (scene, discrete, mesh) = meshed.clone();
    let is_coupled = config.is_coupled();
    let expected_nom = if is_coupled { 100.0 } else { 50.0 };
    let analytics = config.analytics().transpose().ok().flatten();
    // The presets have etched copper, and microstrips have solder mask, which the formulas don't
    let limit_pct = match preset {
        LinePreset::StriplineSingle => 1.5,
        LinePreset::StriplineDifferential => 2.0,
        _ => 12.0,
    };

    let solve = config.prepare_meshed(meshed)?.map(move |res| {
        let res = res.cut;
        let modes = res.tem.modes();
        let mut metrics = Vec::new();
        let summary = if is_coupled {
            let z_diff = modes
                .differential()
                .map(|m| m.z0_ohms)
                .ok_or("missing odd mode")?;
            let target = analytics
                .as_ref()
                .and_then(|a| a.modes().differential().map(|m| m.z0_ohms))
                .unwrap_or(expected_nom);
            metrics.push(rel_err_check("Z_diff", z_diff, target, "Ω", limit_pct));
            if let Some(even) = modes.even {
                metrics.push(MetricCheck::evaluated(
                    "Z_even finite",
                    format!("{:.2} Ω", even.z0_ohms),
                    "> 0 Ω",
                    "ok",
                    even.z0_ohms.is_finite() && even.z0_ohms > 0.0,
                ));
            }
            format!("Z_diff = {z_diff:.2} Ω (ref {target:.2} Ω)")
        } else {
            let single = modes.single.ok_or("missing single-ended mode")?;
            let target = analytics
                .as_ref()
                .and_then(|a| a.modes().single.map(|s| s.z0_ohms))
                .unwrap_or(expected_nom);
            metrics.push(rel_err_check("Z0", single.z0_ohms, target, "Ω", limit_pct));
            metrics.push(MetricCheck::evaluated(
                "Effective εr",
                format!("{:.3}", single.eps_eff),
                "1.0 .. 5.0",
                "ok",
                single.eps_eff > 1.0 && single.eps_eff < 5.0,
            ));
            format!(
                "Z0 = {:.2} Ω (ref {:.2} Ω), ε_eff = {:.2}",
                single.z0_ohms, target, single.eps_eff
            )
        };

        let report = Report {
            summary,
            info: grid_info(&res.discrete),
            metrics,
            ..Default::default()
        };
        Ok(Scenario2dRun {
            id,
            scene: res.scene,
            discrete: res.discrete,
            mesh: res.mesh,
            solutions: res.solutions,
            report,
        })
    });

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Fields(solve),
    })
}

// ---------------------------------------------------------------------------
// Via 2.5D Top Core / Antipad presets
// ---------------------------------------------------------------------------

fn build_via_top_core(id: Scenario2dId, config: Via25dConfig) -> Result<BuiltScenario2d, String> {
    let meshed = mesh_top_core(&config)?;
    let (scene, discrete, mesh) = meshed.clone();
    let is_diff = config.via.is_differential();
    let ref_z = config.via.coax_z0_2d().and_then(Result::ok);
    let signals: &[&str] = if is_diff { &["sig_p", "sig_n"] } else { &["sig"] };

    let solve = Solve2d::tem(meshed, "gnd", signals)?.map(move |res: TemResults2d| {
        let modes = res.tem.modes();
        let mut metrics = Vec::new();
        let summary = if is_diff {
            let z_diff = modes
                .differential()
                .map(|m| m.z0_ohms)
                .ok_or("missing odd mode")?;
            if let Some(expected) = ref_z {
                metrics.push(rel_err_check("Z_diff", z_diff, expected, "Ω", 10.0));
                format!("Z_diff = {z_diff:.2} Ω (ref {expected:.2} Ω)")
            } else {
                metrics.push(MetricCheck::evaluated(
                    "Z_diff",
                    format!("{z_diff:.2} Ω"),
                    "40 .. 160 Ω",
                    "ok",
                    z_diff.is_finite() && (40.0..=160.0).contains(&z_diff),
                ));
                format!("Z_diff = {z_diff:.2} Ω")
            }
        } else {
            let single = modes.single.ok_or("missing single-ended mode")?;
            if let Some(expected) = ref_z {
                metrics.push(rel_err_check("Z0", single.z0_ohms, expected, "Ω", 10.0));
                format!("Z0 = {:.2} Ω (ref {expected:.2} Ω)", single.z0_ohms)
            } else {
                metrics.push(MetricCheck::evaluated(
                    "Z0",
                    format!("{:.2} Ω", single.z0_ohms),
                    "20 .. 100 Ω",
                    "ok",
                    single.z0_ohms.is_finite() && (20.0..=100.0).contains(&single.z0_ohms),
                ));
                format!("Z0 = {:.2} Ω", single.z0_ohms)
            }
        };

        let report = Report {
            summary,
            info: grid_info(&res.discrete),
            metrics,
            ..Default::default()
        };
        Ok(Scenario2dRun {
            id,
            scene: res.scene,
            discrete: res.discrete,
            mesh: res.mesh,
            solutions: res.solutions,
            report,
        })
    });

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Fields(solve),
    })
}

fn build_via_top_antipad(id: Scenario2dId, config: Via25dConfig) -> Result<BuiltScenario2d, String> {
    let meshed = mesh_top_antipad(&config)?;
    let (scene, discrete, mesh) = meshed.clone();
    let is_diff = config.via.is_differential();
    let er = f64::from(config.via.core_er());
    let ref_single = (!is_diff).then(|| {
        ETA_0_SI / (2.0 * PI * er.sqrt())
            * (config.via.antipad_radius_m() / config.via.barrel_radius_m()).ln()
    });
    let signals: &[&str] = if is_diff { &["sig_p", "sig_n"] } else { &["sig"] };

    let solve = Solve2d::tem(meshed, "gnd", signals)?.map(move |res: TemResults2d| {
        let modes = res.tem.modes();
        let mut metrics = Vec::new();
        let summary = if is_diff {
            let z_diff = modes
                .differential()
                .map(|m| m.z0_ohms)
                .ok_or("missing odd mode")?;
            metrics.push(MetricCheck::evaluated(
                "Z_diff",
                format!("{z_diff:.2} Ω"),
                "40 .. 160 Ω",
                "ok",
                z_diff.is_finite() && (40.0..=160.0).contains(&z_diff),
            ));
            format!("Z_diff = {z_diff:.2} Ω")
        } else {
            let single = modes.single.ok_or("missing single-ended mode")?;
            if let Some(expected) = ref_single {
                metrics.push(rel_err_check("Z0", single.z0_ohms, expected, "Ω", 10.0));
                format!("Z0 = {:.2} Ω (ref {expected:.2} Ω)", single.z0_ohms)
            } else {
                format!("Z0 = {:.2} Ω", single.z0_ohms)
            }
        };

        let report = Report {
            summary,
            info: grid_info(&res.discrete),
            metrics,
            ..Default::default()
        };
        Ok(Scenario2dRun {
            id,
            scene: res.scene,
            discrete: res.discrete,
            mesh: res.mesh,
            solutions: res.solutions,
            report,
        })
    });

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Fields(solve),
    })
}

// ---------------------------------------------------------------------------
// Via 2.5D axisymmetric side presets
// ---------------------------------------------------------------------------

fn build_via_side(id: Scenario2dId, config: Via25dConfig) -> Result<BuiltScenario2d, String> {
    let (scene, discrete, mesh, _geom) = mesh_side(&config, config.via.return_vias.distance_m)?;
    let via = scene.net_by_name("via").ok_or("missing 'via' net")?;
    let job = SolveJob::SolveNetsAndVacuum {
        scene: discrete.clone(),
        excitations: vec![vec![(via, 1.0)]],
    };
    let (scene_c, discrete_c, mesh_c) = (scene.clone(), discrete.clone(), mesh.clone());

    let solve = Solve2d::new(vec![job], move |outputs| {
        let Ok([SolveOutput::Solutions(solutions)]) = <[_; 1]>::try_from(outputs) else {
            return Err("unexpected solver output".to_owned());
        };
        let [dielectric, vacuum] = <[_; 2]>::try_from(solutions)
            .map_err(|_| "expected dielectric and vacuum solutions".to_owned())?;
        let nodes = || discrete_c.net_nodes(via).iter().copied();
        let c_f = dielectric.conductor_charge(nodes());
        let c0_f = vacuum.conductor_charge(nodes());
        let eps_eff = c_f / c0_f.max(1e-30);
        let c_ff = c_f * 1e15;
        let metrics = vec![
            MetricCheck::evaluated(
                "Via capacitance C",
                format!("{c_ff:.1} fF"),
                "50 .. 2000 fF",
                "ok",
                c_ff.is_finite() && (50.0..=2000.0).contains(&c_ff),
            ),
            MetricCheck::evaluated(
                "Effective εr",
                format!("{eps_eff:.2}"),
                "1.5 .. 5.5",
                "ok",
                eps_eff.is_finite() && (1.5..=5.5).contains(&eps_eff),
            ),
        ];
        let report = Report {
            summary: format!("C = {c_ff:.1} fF, ε_eff = {eps_eff:.2}"),
            info: grid_info(&discrete_c),
            metrics,
            ..Default::default()
        };
        Ok(Scenario2dRun {
            id,
            scene: scene_c,
            discrete: discrete_c,
            mesh: mesh_c,
            solutions: vec![("Via (+1 V)".to_owned(), dielectric)],
            report,
        })
    });

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Fields(solve),
    })
}

// ---------------------------------------------------------------------------
// End-to-end Via 2.5D hybrid solver scenarios (slices + ABCD + Z_pp + TDR)
// ---------------------------------------------------------------------------

fn build_via_25d(id: Scenario2dId, preset: ViaPreset) -> Result<BuiltScenario2d, String> {
    let config = Via25dConfig::from_preset(preset);
    let (scene, discrete, mesh, _geom) = mesh_side(&config, config.via.return_vias.distance_m)?;
    let target = config.via.port_ohms;
    let lim = s11_limit_ghz(&config.via);
    let has_stub = preset == ViaPreset::SixLayerStub;

    let (scene_c, discrete_c, mesh_c) = (scene.clone(), discrete.clone(), mesh.clone());
    let finish = move |res: Via25dResults| {
        let max_energy = res
            .sparams
            .s11
            .iter()
            .zip(&res.sparams.s21)
            .map(|(s11, s21)| s11.norm_sqr() + s21.norm_sqr())
            .fold(0.0_f64, f64::max);
        let entry_z = res.tdr.entry_trace_ohms.unwrap_or(f64::NAN);
        let exit_z = res.tdr.exit_trace_ohms.unwrap_or(f64::NAN);
        let tdr_min = res.tdr.z_min_ohms.unwrap_or(f64::NAN);
        let tdr_max = res.tdr.z_max_ohms.unwrap_or(f64::NAN);
        let worst_s11 = res.sparams.worst_s11_db_below(lim).unwrap_or(f64::NAN);
        let worst_s21 = res.sparams.worst_s21_db_below(lim).unwrap_or(f64::NAN);
        let exit_tol = if has_stub { 10.0 } else { 5.0 };

        let mut metrics = vec![
            MetricCheck::evaluated(
                "Passivity max(|S11|²+|S21|²)",
                format!("{max_energy:.6}"),
                "≤ 1.000000",
                "ok",
                max_energy.is_finite() && max_energy <= 1.0 + 1e-9,
            ),
            MetricCheck::evaluated(
                "Entry feed TDR",
                format!("{entry_z:.1} Ω"),
                format!("{target:.1} ± 5.0 Ω"),
                format!("{:+.1} Ω", entry_z - target),
                (entry_z - target).abs() <= 5.0,
            ),
            MetricCheck::evaluated(
                "Exit feed TDR",
                format!("{exit_z:.1} Ω"),
                format!("{target:.1} ± {exit_tol:.1} Ω"),
                format!("{:+.1} Ω", exit_z - target),
                (exit_z - target).abs() <= exit_tol,
            ),
        ];

        match preset {
            ViaPreset::FourLayer => {
                metrics.push(MetricCheck::evaluated(
                    "Via TDR range",
                    format!("{tdr_min:.1} / {tdr_max:.1} Ω"),
                    "35 .. 70 Ω",
                    "ok",
                    tdr_min >= 35.0 && tdr_max <= 70.0 && tdr_min < tdr_max,
                ));
                metrics.push(MetricCheck::evaluated(
                    format!("Worst |S21| (≤ {lim:.0} GHz)"),
                    format!("{worst_s21:.2} dB"),
                    "-5.0 .. 0.0 dB",
                    "ok",
                    (-5.0..=0.0).contains(&worst_s21),
                ));
            }
            ViaPreset::FourLayerDifferential => {
                metrics.push(MetricCheck::evaluated(
                    "Via TDR range",
                    format!("{tdr_min:.1} / {tdr_max:.1} Ω"),
                    "75 .. 115 Ω",
                    "ok",
                    tdr_min >= 75.0 && tdr_max <= 115.0 && tdr_min < tdr_max,
                ));
                metrics.push(MetricCheck::evaluated(
                    format!("Worst |Sdd21| (≤ {lim:.0} GHz)"),
                    format!("{worst_s21:.2} dB"),
                    "-1.3 .. -0.7 dB",
                    // Without the losses of the board it would be -0.07 dB
                    "ok",
                    (-1.3..=-0.7).contains(&worst_s21),
                ));
            }
            ViaPreset::SixLayerStub => {
                let min_s21_25 = res.sparams.worst_s21_db_below(25.0).unwrap_or(0.0);
                metrics.push(MetricCheck::evaluated(
                    "Stub notch |S21| (≤ 25 GHz)",
                    format!("{min_s21_25:.1} dB"),
                    "< -15.0 dB",
                    "ok",
                    min_s21_25 < -15.0,
                ));
                metrics.push(MetricCheck::evaluated(
                    "Capacitive stub TDR min",
                    format!("{tdr_min:.1} Ω"),
                    "< 35.0 Ω",
                    "ok",
                    tdr_min < 35.0,
                ));
            }
            ViaPreset::SixLayerBackdrilled => {
                metrics.push(MetricCheck::evaluated(
                    format!("Worst |S11| (≤ {lim:.0} GHz)"),
                    format!("{worst_s11:.1} dB"),
                    "< -10.0 dB",
                    "ok",
                    worst_s11 < -10.0,
                ));
                metrics.push(MetricCheck::evaluated(
                    format!("Worst |S21| (≤ {lim:.0} GHz)"),
                    format!("{worst_s21:.2} dB"),
                    "-2.1 .. -1.3 dB",
                    // Without the losses of the board it would be -0.47 dB
                    "ok",
                    (-2.1..=-1.3).contains(&worst_s21),
                ));
                metrics.push(MetricCheck::evaluated(
                    "Backdrilled TDR min",
                    format!("{tdr_min:.1} Ω"),
                    "> 38.0 Ω",
                    "ok",
                    tdr_min > 38.0,
                ));
            }
            _ => {}
        }

        let t_start = res.tdr.by_time_ps.first().map_or(0.0, |p| p[0]);
        let t_end = res.tdr.by_time_ps.last().map_or(100.0, |p| p[0]);
        let plots = vec![
            PlotData {
                title: "Synthetic TDR (2.5D)".to_owned(),
                x_label: "Round-trip time (ps)".to_owned(),
                y_label: "Impedance (Ω)".to_owned(),
                series: vec![
                    PlotSeries::solid("TDR (2.5D)", res.tdr.by_time_ps.clone()),
                    PlotSeries::dashed(
                        format!("Target ({target:.0} Ω)"),
                        vec![[t_start, target], [t_end, target]],
                    ),
                ],
            },
            PlotData {
                title: "S-Parameters (2.5D)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Magnitude (dB)".to_owned(),
                series: vec![
                    PlotSeries::solid("|S11| (dB)", res.sparams.s11_db()),
                    PlotSeries::solid("|S21| (dB)", res.sparams.s21_db()),
                ],
            },
        ];

        // Use the solved Side Axisymmetric slice for the 2D field viewport.
        let side_slice = res
            .slices
            .iter()
            .find(|s| s.name.starts_with("Side"))
            .or_else(|| res.slices.first());
        let (vis_scene, vis_discrete, vis_mesh, vis_solutions) = match side_slice {
            Some(s) => (
                s.scene.clone(),
                s.discrete.clone(),
                s.mesh.clone(),
                s.solutions.clone(),
            ),
            None => (scene_c, discrete_c, mesh_c, Vec::new()),
        };

        let report = Report {
            summary: format!(
                "TDR {tdr_min:.1}/{tdr_max:.1} Ω, S11 {worst_s11:.1} dB, S21 {worst_s21:.2} dB"
            ),
            info: grid_info(&vis_discrete),
            metrics,
            plots,
            ..Default::default()
        };

        Ok(Scenario2dRun {
            id,
            scene: vis_scene,
            discrete: vis_discrete,
            mesh: vis_mesh,
            solutions: vis_solutions,
            report,
        })
    };

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Via { config: Box::new(config), finish: Box::new(finish) },
    })
}

// ---------------------------------------------------------------------------
// Multi-conductor scaling stress test (8-conductor coupled bus)
// ---------------------------------------------------------------------------

fn build_coupled_bus_8(id: Scenario2dId) -> Result<BuiltScenario2d, String> {
    let n_traces = 8usize;
    let w = 0.20e-3;
    let pitch = 0.45e-3;
    let h = 0.20e-3;
    let t = 0.035e-3;
    let eps_r = 4.4_f64;
    let span = (n_traces as f64 - 1.0) * pitch + w;
    let half_x = 0.5 * span + 1.5e-3;
    let top_y = h + t + 1.5e-3;

    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    scene.add_dielectric(
        Material2d::dielectric("fr4", eps_r, DIEL_COLOR),
        Shape2d::rect([-half_x, 0.0], [half_x, h]),
    );
    scene.add_conductor(gnd, Shape2d::segment([-half_x, 0.0], [half_x, 0.0]));

    let mut trace_shapes = Vec::with_capacity(n_traces);
    let mut trace_nets = Vec::with_capacity(n_traces);
    let x_start = -0.5 * span;
    for k in 0..n_traces {
        let net = scene.add_net(format!("sig_{k}"));
        let x0 = x_start + k as f64 * pitch;
        let shape = scene.add_conductor(net, Shape2d::rect([x0, h], [x0 + w, h + t]));
        trace_nets.push(net);
        trace_shapes.push(shape);
    }

    let mut mesher = Mesher2d::new()
        .max_cell(200e-6)
        .padding_axis(electrostatic_2d::Axis2d::Y, 0.0, top_y - (h + t));
    for shape in trace_shapes {
        mesher = mesher.refine(shape, 25e-6);
    }
    let (discrete, mesh) = mesher.mesh(&scene).map_err(|e| e.to_string())?;

    let solve_scene = scene.clone();
    let solve_discrete = discrete.clone();
    let solve_mesh = mesh.clone();
    // Excite alternating traces for visualization while extracting the full 8×8 TEM matrices.
    let alternating: Vec<(electrostatic_2d::scene::NetId, f64)> = trace_nets
        .iter()
        .enumerate()
        .map(|(k, &net)| (net, if k % 2 == 0 { 0.5 } else { -0.5 }))
        .collect();
    let job = SolveJob::SolveTem {
        scene: discrete.clone(),
        reference: gnd,
        field_excitations: vec![alternating],
    };
    let solve = Solve2d::new(vec![job], move |outputs| {
        let Ok([SolveOutput::Tem { tem, solutions, .. }]) =
            <[_; 1]>::try_from(outputs)
        else {
            return Err("unexpected solver output".to_owned());
        };
        let n = tem.len();
        let mut max_asym = 0.0_f64;
        let mut diag_ok = n == n_traces;
        let mut off_diag_ok = true;
        let mut c_diag_sum = 0.0;
        for i in 0..n {
            let cii = tem.capacitance.get(i, i);
            c_diag_sum += cii;
            if !(cii.is_finite() && cii > 0.0) {
                diag_ok = false;
            }
            for j in 0..n {
                if i != j {
                    let cij = tem.capacitance.get(i, j);
                    let cji = tem.capacitance.get(j, i);
                    if cij > 1e-15 {
                        off_diag_ok = false;
                    }
                    let rel = (cij - cji).abs() / cii.abs().max(1e-30);
                    max_asym = max_asym.max(rel);
                }
            }
        }
        let mean_cii_pf_m = 1e12 * c_diag_sum / (n.max(1) as f64);
        let metrics = vec![
            MetricCheck::evaluated(
                "8×8 C_ii positive",
                format!("mean {mean_cii_pf_m:.1} pF/m"),
                "> 0 pF/m",
                "ok",
                diag_ok,
            ),
            MetricCheck::evaluated(
                "C matrix symmetry",
                format!("{:.2e}", max_asym),
                "< 1e-3",
                format!("{:.2e}", max_asym),
                max_asym < 1e-3,
            ),
            MetricCheck::evaluated(
                "Mutual C_ij <= 0",
                if off_diag_ok { "yes" } else { "no" },
                "yes",
                if off_diag_ok { "ok" } else { "positive off-diag" },
                off_diag_ok,
            ),
        ];
        let report = Report {
            summary: format!("8×8 bus: mean C_ii = {mean_cii_pf_m:.1} pF/m, asym = {max_asym:.1e}"),
            info: grid_info(&solve_discrete),
            metrics,
            ..Default::default()
        };
        let named = solutions
            .into_iter()
            .map(|s| ("Alternating (+0.5 V / -0.5 V)".to_owned(), s))
            .collect();
        Ok(Scenario2dRun {
            id,
            scene: solve_scene,
            discrete: solve_discrete,
            mesh: solve_mesh,
            solutions: named,
            report,
        })
    });

    Ok(BuiltScenario2d {
        id,
        scene,
        discrete,
        mesh,
        solve: ScenarioSolve::Fields(solve),
    })
}
