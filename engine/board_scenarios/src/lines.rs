//! The same line in 2D and 3D, for each of the built-in ones that 3D can do, and for hatched planes.

use line_design::{FR4_EPSILON_R, HatchAngle, LineConfig, LinePreset, LineTopology, PlaneHatch};
use pcb_stackup::PcbStackup;
use rf_math::LineMode;
use sim_report::{InfoRow, Report};
use transmission_line_2d::Line2d;
use transmission_line_3d::{Line3d, TransmissionLineSimulation};

use crate::{checks, running::Env};

/// Those that 3D can do. Mirrored broadside pairs are only for 2D.
pub(crate) const PRESETS: [LinePreset; 13] = [
    LinePreset::MicrostripSingle,
    LinePreset::MicrostripDifferential,
    LinePreset::MicrostripCoplanarSingle,
    LinePreset::MicrostripCoplanarDifferential,
    LinePreset::StriplineSingle,
    LinePreset::StriplineDifferential,
    LinePreset::StriplineCoplanarSingle,
    LinePreset::StriplineCoplanarDifferential,
    LinePreset::MicrostripBroadsidePair,
    LinePreset::MicrostripBroadsideCoplanarPair,
    LinePreset::StriplineBroadsidePair,
    LinePreset::StriplineBroadsideCoplanarPair,
    LinePreset::FlexDifferential,
];

pub(crate) fn slug(preset: LinePreset) -> &'static str {
    match preset {
        LinePreset::MicrostripSingle => "line_2d_3d/microstrip",
        LinePreset::MicrostripDifferential => "line_2d_3d/microstrip_pair",
        LinePreset::MicrostripCoplanarSingle => "line_2d_3d/microstrip_coplanar",
        LinePreset::MicrostripCoplanarDifferential => "line_2d_3d/microstrip_coplanar_pair",
        LinePreset::StriplineSingle => "line_2d_3d/stripline",
        LinePreset::StriplineDifferential => "line_2d_3d/stripline_pair",
        LinePreset::StriplineCoplanarSingle => "line_2d_3d/stripline_coplanar",
        LinePreset::StriplineCoplanarDifferential => "line_2d_3d/stripline_coplanar_pair",
        LinePreset::MicrostripBroadsidePair => "line_2d_3d/broadside",
        LinePreset::MicrostripBroadsideCoplanarPair => "line_2d_3d/broadside_coplanar",
        LinePreset::StriplineBroadsidePair => "line_2d_3d/stripline_broadside",
        LinePreset::StriplineBroadsideCoplanarPair => "line_2d_3d/stripline_broadside_coplanar",
        LinePreset::FlexDifferential => "line_2d_3d/flex_pair",
        _ => unreachable!("3D has no mirrored broadside traces"),
    }
}

pub(crate) fn title(preset: LinePreset) -> &'static str {
    match preset {
        LinePreset::MicrostripSingle => "Line in 2D and 3D, microstrip",
        LinePreset::MicrostripDifferential => "Line in 2D and 3D, microstrip pair",
        LinePreset::MicrostripCoplanarSingle => "Line in 2D and 3D, coplanar microstrip",
        LinePreset::MicrostripCoplanarDifferential => "Line in 2D and 3D, coplanar microstrip pair",
        LinePreset::StriplineSingle => "Line in 2D and 3D, stripline",
        LinePreset::StriplineDifferential => "Line in 2D and 3D, stripline pair",
        LinePreset::StriplineCoplanarSingle => "Line in 2D and 3D, coplanar stripline",
        LinePreset::StriplineCoplanarDifferential => "Line in 2D and 3D, coplanar stripline pair",
        LinePreset::MicrostripBroadsidePair => "Line in 2D and 3D, broadside pair",
        LinePreset::MicrostripBroadsideCoplanarPair => "Line in 2D and 3D, coplanar broadside pair",
        LinePreset::StriplineBroadsidePair => "Line in 2D and 3D, broadside stripline pair",
        LinePreset::StriplineBroadsideCoplanarPair => "Line in 2D and 3D, coplanar broadside stripline pair",
        LinePreset::FlexDifferential => "Line in 2D and 3D, pair on polyimide",
        _ => unreachable!("3D has no mirrored broadside traces"),
    }
}

/// These also compare the loss of the dielectrics and the copper, which takes 3D three times as long.
const WITH_LOSS: [LinePreset; 4] = [
    LinePreset::MicrostripSingle,
    LinePreset::MicrostripDifferential,
    LinePreset::StriplineSingle,
    LinePreset::FlexDifferential,
];

pub(crate) async fn compare(env: Env, preset: LinePreset) -> Result<Report, String> {
    let config = LineConfig::from_preset(preset);
    let results_2d = env.solve(Line2d(config.clone()).prepare()?).await?;
    let in_2d = results_2d.modes();

    // The impedance and the permittivity of a microstrip rise with frequency, and 2D is for low ones
    let mut line = Line3d(config);
    if !WITH_LOSS.contains(&preset) {
        line.stackup = line.stackup.clone().without_loss();
        line.copper_roughness_m = None;
    }
    let f_max_hz = 0.25 * line.run_settings().f_max_hz;
    line.settings_3d.f_max_hz = Some(f_max_hz);
    let results_3d = env
        .simulate(|ctx| Ok(TransmissionLineSimulation::from_config(ctx.stream(Some("line_3d")), line)?.0.into_parts()))
        .await?;
    let in_3d = results_3d.modes();

    let modes = [
        ("", in_2d.single, in_3d.single),
        (" of the differential mode", in_2d.differential(), in_3d.differential()),
        (" of the common mode", in_2d.common(), in_3d.common()),
    ];
    let mut report = Report {
        info: vec![InfoRow::new("Highest frequency in 3D", format!("{:.0} GHz", f_max_hz * 1e-9))],
        ..Report::default()
    };
    for (of_mode, in_2d, in_3d) in modes {
        let Some(in_2d) = in_2d else { continue };
        let in_3d = in_3d.ok_or("the 3D simulation has no impedance")?;
        let both = |of: fn(LineMode) -> f64| [of(in_3d), of(in_2d)];
        let z0 = both(|mode| mode.z0_ohms);
        if report.summary.is_empty() {
            report.summary = format!("{:.1} Ω in 2D, {:.1} Ω in 3D", z0[1], z0[0]);
        }
        report.metrics.push(checks::ratio(&format!("Z0{of_mode}, 3D to 2D"), z0, (1.0, "Ω"), 0.98..=1.02));
        let eps_eff = both(|mode| mode.eps_eff);
        let name = format!("Effective εr{of_mode}, 3D to 2D");
        report.metrics.push(checks::ratio(&name, eps_eff, (1.0, ""), 0.98..=1.02));
    }
    if WITH_LOSS.contains(&preset) {
        let in_3d = results_3d.median_loss_tangent.ok_or("the 3D simulation has no loss")?;
        // More of the field is in the board at high frequencies, and 2D is for low ones
        let both = [in_3d, results_2d.loss_tangent];
        report.metrics.push(checks::ratio("Loss tangent of the line, 3D to 2D", both, (1.0, ""), 0.97..=1.06));
        let in_3d = results_3d.median_squares_per_m.ok_or("the 3D simulation has no loss of the copper")?;
        let in_2d = results_2d.squares_per_m.ok_or("2D has no loss of the copper")?;
        let name = "Resistance of the copper, 3D to 2D";
        report.metrics.push(checks::ratio(name, [in_3d, in_2d], (1.0, "squares/m"), 0.92..=1.05));
    }
    Ok(report)
}

/// A stripline with one plane hatched: first the one that the ports measure from, then the other. In the middle between
/// the planes, both are the same line. And a small microstrip, where a hatch does the most.
pub(crate) async fn compare_hatched(env: Env) -> Result<Report, String> {
    let mut solid = LineConfig::from_preset(LinePreset::StriplineSingle);
    solid.stackup = solid.stackup.without_loss();
    solid.copper_roughness_m = None;
    let mut microstrip = LineConfig {
        stackup: PcbStackup::microstrip_2layer(0.2e-3, FR4_EPSILON_R, 0.018e-3, None),
        topology: LineTopology::SingleEnded { width_m: 0.34e-3 },
        copper_roughness_m: Some(0.0),
        ..LineConfig::default()
    };
    microstrip.settings_2d.resolution_m = 0.01e-3;
    microstrip.settings_3d.resolution_m = 0.04e-3;
    let hatch = Some(PlaneHatch { bar_m: 0.2e-3, gap_m: 0.6e-3, angle: HatchAngle::Diagonal, shift_m: 0.1e-3 });
    let [mut in_2d, mut modes] = [Vec::new(), Vec::new()];
    let [mut squares_2d, mut squares_3d] = [Vec::new(), Vec::new()];
    for line in [&solid, &microstrip] {
        for hatch_below in [None, hatch] {
            let solve = Line2d(LineConfig { hatch_below, ..line.clone() }).prepare()?;
            let results = env.solve(solve).await?;
            in_2d.push(results.modes().single.ok_or("2D has no impedance")?);
            squares_2d.push(results.squares_per_m.ok_or("2D has no loss of the copper")?);
        }
    }
    for line in [
        LineConfig { hatch_below: hatch, ..solid.clone() },
        LineConfig { hatch_above: hatch, ..solid.clone() },
        LineConfig { hatch_below: hatch, ..microstrip },
    ] {
        let results = env.simulate(|ctx| {
            let stream = ctx.stream(Some("line_3d_hatched"));
            Ok(TransmissionLineSimulation::from_config(stream, Line3d(line))?.0.into_parts())
        });
        let results = results.await?;
        modes.push(results.modes().single.ok_or("the 3D simulation has no impedance")?);
        squares_3d.push(results.median_squares_per_m.ok_or("the 3D simulation has no loss of the copper")?);
    }
    let [below, above, thin] = [modes[0], modes[1], modes[2]];
    let [solid_2d, stripline_2d, thin_solid_2d, thin_2d] = [in_2d[0], in_2d[1], in_2d[2], in_2d[3]];
    let er = f64::from(solid.stackup.max_epsilon_r());
    Ok(Report {
        summary: format!("{:.1} Ω, and {:.1} Ω with solid planes", stripline_2d.z0_ohms, solid_2d.z0_ohms),
        info: vec![InfoRow::new("Hatch", "Bars of 0.2 mm and gaps of 0.6 mm at 45°".to_owned())],
        metrics: vec![
            checks::ratio(
                "Z0, lower plane hatched to upper one",
                [below.z0_ohms, above.z0_ohms],
                (1.0, "Ω"),
                0.98..=1.02,
            ),
            checks::ratio("Effective εr to that of the board", [below.eps_eff, er], (1.0, ""), 0.98..=1.02),
            checks::ratio("Z0, 3D to 2D", [below.z0_ohms, stripline_2d.z0_ohms], (1.0, "Ω"), 0.98..=1.02),
            checks::ratio("Z0, hatched to solid in 2D", [stripline_2d.z0_ohms, solid_2d.z0_ohms], (1.0, "Ω"), 1.02..=1.08),
            checks::ratio("Microstrip: Z0, 3D to 2D", [thin.z0_ohms, thin_2d.z0_ohms], (1.0, "Ω"), 0.97..=1.02),
            checks::ratio("Microstrip: effective εr, 3D to 2D", [thin.eps_eff, thin_2d.eps_eff], (1.0, ""), 0.97..=1.03),
            checks::ratio(
                "Microstrip: Z0, hatched to solid in 2D",
                [thin_2d.z0_ohms, thin_solid_2d.z0_ohms],
                (1.0, "Ω"),
                1.15..=1.27,
            ),
            checks::ratio(
                "Microstrip: resistance of the copper, 3D to 2D",
                [squares_3d[2], squares_2d[3]],
                (1.0, "squares/m"),
                0.85..=1.10,
            ),
            checks::ratio(
                "Microstrip: resistance of the copper, hatched to solid in 2D",
                [squares_2d[3], squares_2d[2]],
                (1.0, "squares/m"),
                1.2..=1.4,
            ),
        ],
        ..Report::default()
    })
}
