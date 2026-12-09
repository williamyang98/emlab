//! The geometry-built microstrip (`MicrostripSpec::compile`) must reproduce the original
//! hand-indexed setup exactly: same grid, timestep, CPML, per-cell materials, PEC edges, lumped
//! elements, launch source, and port probes, for every preset.

use std::collections::BTreeSet;

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    lumped::PecSheet,
    probes::MicrostripPortSpec,
    runner::{DiscreteScene, SourceSpec},
};
use ec_fdtd_geom::LoweredFeature;
use ec_fdtd_scenarios::cases::microstrip_z0::MicrostripSpec;
use gpu_common::primitives::{Axis3D, HasAxis3D};
use ndarray::s;

/// The setup, launch source, and ports exactly as `MicrostripZ0Scenario::build` wrote them by
/// hand before it was ported to geometry.
fn hand_indexed(
    spec: &MicrostripSpec,
) -> (
    DiscreteScene,
    SourceSpec,
    MicrostripPortSpec,
    MicrostripPortSpec,
) {
    let size = spec.grid_size();
    let dx = spec.cell_size_m;

    let mut setup = DiscreteScene::uniform(size, Vector3::new(dx, dx, dx)).unwrap();
    let mut pml = PmlConfig::uniform(spec.pml_x_cells);
    pml.thickness.x = PmlFaceThickness::uniform(spec.pml_x_cells);
    pml.thickness.y = PmlFaceThickness::uniform(spec.pml_y_cells);
    pml.thickness.z = PmlFaceThickness::uniform(spec.pml_z_cells);
    setup.pml = pml;

    let gnd_z = spec.ground_z_range();
    let sub_z = spec.substrate_z_range();
    let tr_z = spec.trace_z_range();
    let tr_y = spec.trace_y_range();

    setup
        .epsilon_r
        .slice_mut(s![sub_z.clone(), .., ..])
        .fill(spec.epsilon_r);

    if spec.use_pec_sheets {
        setup
            .add_pec_sheet(PecSheet::xy(sub_z.start, 0..size.x, 0..size.y))
            .unwrap();
        setup
            .add_pec_sheet(PecSheet::xy(sub_z.end, 0..size.x, tr_y.clone()))
            .unwrap();
    } else {
        setup
            .sigma_k
            .slice_mut(s![gnd_z.clone(), .., ..])
            .fill(spec.conductor_sigma);
        setup
            .sigma_k
            .slice_mut(s![tr_z.clone(), tr_y.clone(), ..])
            .fill(spec.conductor_sigma);
    }

    let source = SourceSpec::new(
        "port1_launch",
        Vector3::new(
            spec.source_x() as u32,
            tr_y.start as u32,
            sub_z.start as u32,
        ),
        Vector3::new(
            1,
            (spec.trace_width_cells + 1) as u32,
            spec.substrate_height_cells as u32,
        ),
        Axis3D::Z,
        1.0,
    );

    let mut p1 = MicrostripPortSpec::new(
        "port1",
        spec.port1_x(),
        tr_y.clone(),
        sub_z.clone(),
        tr_z.end,
    );
    p1.loop_margin_y = spec.loop_margin_y;
    p1.loop_margin_z = spec.loop_margin_z;
    let mut p2 = MicrostripPortSpec::new("port2", spec.port2_x(), tr_y, sub_z, tr_z.end);
    p2.loop_margin_y = spec.loop_margin_y;
    p2.loop_margin_z = spec.loop_margin_z;

    (setup, source, p1, p2)
}

/// Every PEC sheet cell as `(normal, plane, u, v)`, so sheet lists that tile the same cells
/// with different rectangles compare equal.
fn sheet_cells(sheets: &[PecSheet]) -> BTreeSet<(u8, usize, usize, usize)> {
    let mut out = BTreeSet::new();
    for sh in sheets {
        for u in sh.u_range.clone() {
            for v in sh.v_range.clone() {
                out.insert((sh.normal as u8, sh.plane_index, u, v));
            }
        }
    }
    out
}

fn presets() -> Vec<MicrostripSpec> {
    vec![
        MicrostripSpec::fr4_low_z_33ohm(),
        MicrostripSpec::fr4_standard_50ohm(),
        MicrostripSpec::fr4_high_z_80ohm(),
        MicrostripSpec::rogers_50ohm_fine_scale(),
        MicrostripSpec::air_microstrip_coarse_scale(),
        MicrostripSpec::pec_sheet_50ohm_fr4(),
        MicrostripSpec::pec_sheet_high_z_85ohm_fr4(),
        // An odd trace width, so the trace is not centred on a whole cell.
        MicrostripSpec::volumetric("w=5", 5, 3, 0.2e-3, 4.4),
    ]
}

#[test]
fn geometry_built_microstrip_matches_hand_indexed_setup() {
    for spec in presets() {
        let name = &spec.label;
        let (expected, expected_source, expected_p1, expected_p2) = hand_indexed(&spec);
        let (geom, compiled) = spec.compile().unwrap();
        let got = &compiled.setup;

        assert_eq!(got.size, expected.size, "{name}: size");
        for axis in Axis3D::ALL {
            assert_eq!(
                got.grid_spacing.get_axis(axis),
                expected.grid_spacing.get_axis(axis),
                "{name}: spacing {axis:?}"
            );
            assert_eq!(
                got.grid_lines.get_axis(axis),
                expected.grid_lines.get_axis(axis),
                "{name}: lines {axis:?}"
            );
        }
        assert_eq!(
            got.courant_number, expected.courant_number,
            "{name}: courant"
        );
        assert_eq!(got.dt, expected.dt, "{name}: dt");
        assert_eq!(got.pml, expected.pml, "{name}: pml");
        assert_eq!(got.epsilon_r, expected.epsilon_r, "{name}: epsilon_r");
        assert_eq!(got.sigma_k, expected.sigma_k, "{name}: sigma_k");
        assert_eq!(got.mu_r, expected.mu_r, "{name}: mu_r");
        assert_eq!(
            sheet_cells(&got.pec_sheets),
            sheet_cells(&expected.pec_sheets),
            "{name}: PEC sheet cells"
        );
        assert_eq!(
            got.lumped_elements, expected.lumped_elements,
            "{name}: lumped"
        );

        // The launch source: identical except for its initial value, which the scenario
        // overwrites before the first step.
        let LoweredFeature::Excitation { source, .. } =
            &compiled.excitation(geom.launch).unwrap().lowered
        else {
            panic!("{name}: launch did not lower to an excitation");
        };
        assert_eq!(
            SourceSpec {
                value: expected_source.value,
                ..source.clone()
            },
            expected_source,
            "{name}: launch source"
        );

        let (p1, p2) = spec.port_specs(&geom).unwrap();
        assert_eq!(p1, expected_p1, "{name}: port 1");
        assert_eq!(p2, expected_p2, "{name}: port 2");
    }
}

#[test]
fn compiled_microstrip_explains_its_parts() {
    let spec = MicrostripSpec::pec_sheet_50ohm_fr4();
    let (geom, compiled) = spec.compile().unwrap();
    let trace = compiled.explain(geom.trace);
    assert!(trace.contains("\"trace\""), "{trace}");
    assert!(trace.contains("setup.pec_sheets"), "{trace}");
    let launch = compiled.explain(geom.launch);
    assert!(launch.contains("port1_launch"), "{launch}");
    let report = compiled.report();
    assert!(report.contains("\"substrate\""), "{report}");
}
