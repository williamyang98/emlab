//! Mesh convergence of microstrip characteristic impedance: one terminated line, declared once in
//! metres and excited by one pulse, meshed five ways (the scenarios' graded mesh, finer, coarser,
//! more aggressively graded, and uniform). At one resolution the grading must not change `Z0`;
//! across resolutions `Z0` must converge on Hammerstad-Jensen.
//!
//! The line is terminated in 50 ohm at both ends rather than run into the PML, so `V/I` at one
//! plane mixes forward and reflected waves whenever `Z0 != 50`. `Z0` is instead read from two
//! planes on the uniform section between the ends: for a symmetric reciprocal line,
//! `V1 = V2 cosh(gl) + Z0 I2 sinh(gl)` and `I1 = V2 sinh(gl) / Z0 + I2 cosh(gl)`, so
//! `Z0^2 = (V1^2 - V2^2) / (I1^2 - I2^2)` whatever the terminations.

use ec_fdtd_3d::{
    Aabb, ContinuousScene, LinePort, Material, Mesher, ProbeHandle, Shape, cpml::PmlConfig,
};
use ec_fdtd_scenarios::{
    line_mesh::{LineFeatures, line_mesher},
    materials::substrate,
    rf_math::{
        C0_SI, Complex64, compute_port_spectrum, median, microstrip_hammerstad_jensen,
        recommended_gaussian_pulse,
    },
};
use gpu_common::{primitives::Axis3D, tests::get_test_context};

const EPSILON_R: f32 = 4.4;
const H: f64 = 0.8e-3;
const W: f64 = 1.6e-3;
const SIDE: f64 = 4.0e-3;
const LAUNCH_X: f64 = 1.6e-3;
const PORT1_X: f64 = LAUNCH_X + 4.0e-3;
/// Port separation: the measured band sits where it is a quarter to three quarters of a
/// half wavelength, so the two planes see clearly different voltages.
const SEPARATION: f64 = 8.0e-3;
const PORT2_X: f64 = PORT1_X + SEPARATION;
const LOAD_X: f64 = PORT2_X + 4.0e-3;
const BOARD_X: f64 = LOAD_X + 2.0e-3;
const AIR_BELOW: f64 = 0.4e-3;
const AIR_ABOVE: f64 = 3.2e-3;
/// The pulse every mesh is driven with.
const F_MAX_HZ: f64 = 20e9;
/// Simulated time, long enough for the terminated line to ring down.
const DURATION_S: f64 = 1.2e-9;
const TERMINATION_OHMS: f32 = 50.0;

/// The line in metres: PEC ground and trace sheets (so the geometry cannot change with the
/// mesh), the substrate running into the `x` and `y` PML, a launch source with a parallel 50 ohm
/// source resistor, a 50 ohm load where the trace ends, and the two measurement planes.
struct Line {
    scene: ContinuousScene,
    launch: ec_fdtd_3d::SourceId,
    ports: [ec_fdtd_3d::LinePortId; 2],
}

fn line() -> Line {
    let ly = 2.0 * SIDE + W;
    let (y0, y1) = (SIDE, SIDE + W);
    let mut scene = ContinuousScene::new();
    scene.add(
        substrate(EPSILON_R),
        Shape::cuboid([0.0; 3], [BOARD_X, ly, H]),
    );
    let ground = scene.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, BOARD_X), (0.0, ly)),
    );
    let trace = scene.add(
        Material::pec(),
        Shape::sheet_xy(H, (LAUNCH_X, LOAD_X), (y0, y1)),
    );
    let gap = |x: f64| Aabb::cuboid([x, y0, 0.0], [x, y1, H]);
    let launch = scene.add_source(gap(LAUNCH_X), Axis3D::Z);
    scene.add_resistor(gap(LAUNCH_X), Axis3D::Z, TERMINATION_OHMS);
    scene.add_resistor(gap(LOAD_X), Axis3D::Z, TERMINATION_OHMS);
    let ports =
        [PORT1_X, PORT2_X].map(|x| scene.add_line_port(LinePort::new(Axis3D::X, x, trace, ground)));
    Line {
        scene,
        launch,
        ports,
    }
}

/// The scenarios' graded line mesh at `resolution` (cells at the trace, through the substrate,
/// and at both ends).
fn graded(resolution: f64) -> Mesher {
    let trace = [(SIDE, SIDE + W)];
    let features = LineFeatures {
        stack_z: (0.0, H),
        traces_y: &trace,
        along_x: &[LAUNCH_X, LOAD_X],
        reach_m: H,
    };
    line_mesher(F_MAX_HZ, EPSILON_R, resolution, &features)
}

/// PML, padding and absorber settings shared by every mesh.
fn boundaries(mesher: Mesher) -> Mesher {
    mesher
        .pml(10)
        .pml_axis(Axis3D::Z, 8)
        .padding_axis(Axis3D::Z, AIR_BELOW, AIR_ABOVE)
        .pml_settings(PmlConfig {
            epsilon_r_eff: 0.5 * (EPSILON_R + 1.0),
            ..PmlConfig::default()
        })
}

/// What one mesh measured.
struct Measured {
    label: &'static str,
    cells: usize,
    min_cell_um: f64,
    max_cell_um: f64,
    z0: f64,
}

/// Runs the line on `mesher`'s grid and reads `Z0` over the measured band.
async fn measure(label: &'static str, mesher: Mesher, eps_eff: f64) -> Measured {
    let ctx = get_test_context().await;
    let line = line();
    let (discrete, report) = boundaries(mesher)
        .mesh(&line.scene)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    let spacing = &report.grid.spacing;
    let all = spacing.x.iter().chain(&spacing.y).chain(&spacing.z);
    let (min_cell, max_cell) = all.fold((f64::INFINITY, 0.0f64), |(lo, hi), &d| {
        (lo.min(d), hi.max(d))
    });
    let size = report.grid.size;

    let mut sim = discrete
        .bake_simulation(ctx.stream(Some(label)))
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    let dt = sim.dt();
    let source = sim.source(line.launch).expect("launch baked");
    let ports = line
        .ports
        .map(|id| sim.line_port(id).expect("port baked").clone());
    let probes: Vec<ProbeHandle> = ports
        .iter()
        .flat_map(|p| [p.v_probe.clone(), p.i_probe.clone()])
        .collect();
    let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();

    let steps = (DURATION_S / dt).ceil() as usize;
    let pulse = recommended_gaussian_pulse(dt, F_MAX_HZ, steps, 1.0, 20.0, 5.0);
    for (n, &amplitude) in pulse.iter().enumerate() {
        sim.update_sources(&[(source, amplitude)]).unwrap();
        sim.step();
        drop(sim.sample_probes(&probe_refs).unwrap());
        if n % 256 == 255 {
            sim.flush();
        }
    }
    drop(sim.flush_probes(&probe_refs).unwrap());
    sim.flush();
    for p in &probes {
        p.read_history().await.unwrap();
    }

    let [(v1, i1), (v2, i2)] = ports.map(|p| p.extract_vi_from_history());
    // The line has rung down: whatever is left would alias into the spectrum.
    let peak = v1.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let tail = v1[v1.len() * 9 / 10..]
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(
        tail < 1e-2 * peak,
        "{label}: still ringing ({tail:.3e} of {peak:.3e})"
    );

    let (freqs, v1f, i1f) = compute_port_spectrum(&v1, &i1, dt, 1, 1 << 14);
    let (_, v2f, i2f) = compute_port_spectrum(&v2, &i2, dt, 1, 1 << 14);
    let beta_l = |f: f64| 2.0 * std::f64::consts::PI * f * eps_eff.sqrt() * SEPARATION / C0_SI;
    let z0: Vec<f64> = (0..freqs.len())
        .filter(|&k| {
            let f = freqs[k];
            (0.05 * F_MAX_HZ..=0.4 * F_MAX_HZ).contains(&f) && beta_l(f).sin().abs() >= 0.7
        })
        .map(|k| {
            let sq = |c: Complex64| c * c;
            ((sq(v1f[k]) - sq(v2f[k])) / (sq(i1f[k]) - sq(i2f[k])))
                .sqrt()
                .re
        })
        .collect();
    assert!(z0.len() >= 8, "{label}: only {} usable bins", z0.len());

    Measured {
        label,
        cells: size.x * size.y * size.z,
        min_cell_um: min_cell * 1e6,
        max_cell_um: max_cell * 1e6,
        z0: median(&z0),
    }
}

#[pollster::test]
async fn terminated_microstrip_z0_agrees_across_meshes_and_with_hammerstad_jensen() {
    let theory = microstrip_hammerstad_jensen(W, H, f64::from(EPSILON_R), 0.0).unwrap();
    let r = 0.2e-3;
    let meshes = [
        ("graded, 0.2 mm (scenarios)", graded(r)),
        ("graded, 0.1 mm (finer)", graded(0.5 * r)),
        ("graded, 0.4 mm (coarser)", graded(2.0 * r)),
        (
            "0.2 mm, ratio 2, 10 cells/wavelength (aggressive)",
            graded(r).max_ratio(2.0).cells_per_wavelength(10.0),
        ),
        (
            "uniform 0.2 mm in the substrate",
            Mesher::new(F_MAX_HZ).resolution(r),
        ),
    ];

    let mut results = Vec::with_capacity(meshes.len());
    for (label, mesher) in meshes {
        results.push(measure(label, mesher, theory.eps_eff).await);
    }

    println!(
        "Hammerstad-Jensen Z0 = {:.2} ohm (eps_eff {:.3})",
        theory.z0_ohms, theory.eps_eff
    );
    for m in &results {
        println!(
            "{:<52} {:>8} cells, {:>5.0}-{:>5.0} um: Z0 = {:6.2} ohm ({:+5.1}% vs theory)",
            m.label,
            m.cells,
            m.min_cell_um,
            m.max_cell_um,
            m.z0,
            100.0 * (m.z0 / theory.z0_ohms - 1.0),
        );
    }

    let theory_z0 = theory.z0_ohms;
    let off = |z0: f64| (z0 / theory_z0 - 1.0).abs();
    let [scenarios, finer, coarser, aggressive, uniform] = [0, 1, 2, 3, 4].map(|i| results[i].z0);

    // At one resolution the grading does not matter: graded, aggressively graded and uniform
    // meshes measure the same line.
    for (label, z0) in [("aggressive", aggressive), ("uniform", uniform)] {
        let spread = (z0 / scenarios - 1.0).abs();
        assert!(
            spread < 0.01,
            "{label}: Z0 {z0:.2} ohm is {:.2}% from the scenarios' mesh ({scenarios:.2} ohm) at the              same resolution",
            100.0 * spread
        );
    }

    // Refining the conductors converges on the analytic impedance.
    assert!(
        off(coarser) > off(scenarios) && off(scenarios) > off(finer),
        "Z0 should approach {theory_z0:.2} ohm as the resolution halves: 0.4 mm {coarser:.2},          0.2 mm {scenarios:.2}, 0.1 mm {finer:.2}"
    );
    assert!(
        off(scenarios) < 0.05 && off(finer) < 0.025,
        "0.2 mm {scenarios:.2} ohm and 0.1 mm {finer:.2} ohm vs {theory_z0:.2} ohm"
    );
    // First-order Richardson extrapolation of the two finest meshes to zero cell size.
    let extrapolated = 2.0 * finer - scenarios;
    println!("Extrapolated to zero cell size: Z0 = {extrapolated:.2} ohm");
    assert!(
        off(extrapolated) < 0.025,
        "extrapolated Z0 {extrapolated:.2} ohm vs Hammerstad-Jensen {theory_z0:.2} ohm"
    );
}
