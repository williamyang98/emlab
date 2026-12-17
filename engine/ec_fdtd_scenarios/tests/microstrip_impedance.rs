//! How microstrip impedance changes with trace width, and its dispersion (`catalog` checks each
//! microstrip scenario against theory).

use ec_fdtd_3d::simulation::Simulation;
use ec_fdtd_scenarios::{
    DecayRunConfig, Scenario, ScenarioId, StopRule,
    cases::microstrip_z0::{MicrostripSpec, MicrostripZ0},
    family::FamilyScenario,
    rf_math::median,
    run_scenario_until_decayed,
};
use gpu_common::{GpuStream, tests::get_test_context};

/// Runs `scenario` past its pulse until its domain energy decays as every microstrip Z0 scenario's
/// stop rule says, and flushes its probes.
async fn run_until_decayed(sim: &mut Simulation, scenario: &Line, name: &str) {
    let StopRule::EnergyDecay {
        decay_db,
        max_time_s,
    } = ScenarioId::Microstrip50OhmFr4.default_config().stop_rule()
    else {
        unreachable!("microstrip Z0 scenarios stop on energy decay")
    };
    let pulse_s = scenario.pulse_duration_s(sim.dt()).unwrap_or(0.0);
    let stop = run_scenario_until_decayed(
        sim,
        scenario,
        DecayRunConfig::after(pulse_s, decay_db, max_time_s),
    )
    .await;
    assert!(stop.converged, "[{name}] failed to decay: {stop:?}");
}

type Line = FamilyScenario<MicrostripZ0>;

fn build(stream: GpuStream, spec: MicrostripSpec) -> (Simulation, Line) {
    Line::build(spec, stream).expect("microstrip scenario build")
}

#[pollster::test]
async fn gpu_impedance_decreases_monotonically_with_trace_width_and_shows_dispersion() {
    let ctx = get_test_context().await;
    let widths_mm = [0.6, 1.4, 2.8];
    let mut measured_z0 = Vec::new();
    let mut fr4_50_eps_low = 0.0f64;
    let mut fr4_50_eps_high = 0.0f64;

    for w in widths_mm {
        let spec = MicrostripSpec::volumetric(format!("w={w} mm"), w * 1e-3, 0.8e-3, 4.4, 0.2e-3);
        let f_max = spec.f_max_hz;
        let (mut sim, scenario) = build(ctx.stream(Some("width_sweep")), spec);
        let dt = sim.dt();
        run_until_decayed(&mut sim, &scenario, &format!("w={w} mm")).await;
        let net = scenario.run().extract_network(dt, 4096);

        let low_z: Vec<f64> = net
            .freqs_hz
            .iter()
            .enumerate()
            .filter(|&(_, &f)| f >= 0.05 * f_max && f <= 0.20 * f_max)
            .map(|(k, _)| net.z0_port1[k].re)
            .collect();
        measured_z0.push(median(&low_z));

        if w == 1.4 {
            let low_eps: Vec<f64> = net
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(_, &f)| f >= 0.05 * f_max && f <= 0.20 * f_max)
                .map(|(k, _)| net.eps_eff[k])
                .collect();
            let high_eps: Vec<f64> = net
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(_, &f)| f >= 0.45 * f_max && f <= 0.65 * f_max)
                .map(|(k, _)| net.eps_eff[k])
                .collect();
            fr4_50_eps_low = median(&low_eps);
            fr4_50_eps_high = median(&high_eps);
        }
    }

    assert!(
        measured_z0[0] > measured_z0[1] && measured_z0[1] > measured_z0[2],
        "expected monotonic Z0 drop with width: {measured_z0:?}"
    );
    assert!(
        measured_z0[0] - measured_z0[2] > 30.0,
        "expected > 30 ohm Z0 span: {measured_z0:?}"
    );
    assert!(
        fr4_50_eps_high > fr4_50_eps_low && fr4_50_eps_high < 4.4,
        "expected physical FR-4 dispersion: low={fr4_50_eps_low:.3}, high={fr4_50_eps_high:.3}"
    );
}
