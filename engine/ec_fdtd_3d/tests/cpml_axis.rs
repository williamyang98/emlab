//! Regression tests verifying CPML absorption on a single-ended FR-4 microstrip transmission line
//! oriented along each Cartesian axis (`X`, `Y`, `Z`) for both DC-coupled Gaussian and zero-DC
//! bipolar excitation pulses.
//!
//! Guards against:
//! - Excessively large CFS `alpha_factor` turning CPML into a slow-wave reflector that lets fields
//!   linger at the boundary and shoot back into the interior as a permanent standing voltage.
//! - Any axis-specific CPML binding, indexing, or sign bug (`X`, `Y`, `Z` must behave identically).

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    grid::FR4_EPSILON_R,
    lumped::PecSheet,
    probes::{FieldComponent, ProbeSpec},
    runner::{CurrentSource, GpuCurrentSource, Setup},
    simulation::Simulation,
};
use gpu_common::{primitives::Axis3D, tests::get_test_harness};
use ndarray::s;

struct AxisLineRun {
    peak_int_v: f64,
    peak_int_i: f64,
    final_int_v_db: f64,
    final_int_i_db: f64,
    late_max_int_v_db: f64,
    final_all_v_db: f64,
    all_finite: bool,
}

async fn run_line_along_axis(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    axis: Axis3D,
    bipolar: bool,
    total_steps: usize,
) -> AxisLineRun {
    let (size, gnd_sheet, trace_sheet, sub_box, src_off, src_sz, src_dir) = match axis {
        Axis3D::X => (
            Vector3::new(64, 36, 28),
            PecSheet::xy(11, 0..64, 0..36),
            PecSheet::xy(15, 0..64, 16..20),
            s![11..15, .., ..],
            Vector3::new(32u32, 16, 11),
            Vector3::new(1u32, 5, 4),
            Axis3D::Z,
        ),
        Axis3D::Y => (
            Vector3::new(36, 64, 28),
            PecSheet::xy(11, 0..36, 0..64),
            PecSheet::xy(15, 16..20, 0..64),
            s![11..15, .., ..],
            Vector3::new(16u32, 32, 11),
            Vector3::new(5u32, 1, 4),
            Axis3D::Z,
        ),
        Axis3D::Z => (
            Vector3::new(28, 36, 64),
            PecSheet::yz(11, 0..36, 0..64),
            PecSheet::yz(15, 16..20, 0..64),
            s![.., .., 11..15],
            Vector3::new(11u32, 16, 32),
            Vector3::new(4u32, 5, 1),
            Axis3D::X,
        ),
    };

    let mut pml = PmlConfig::uniform(8);
    pml.epsilon_r_eff = 0.5 * (FR4_EPSILON_R + 1.0);

    let mut setup = Setup::new(device.clone(), size);
    setup
        .grid
        .init_uniform_empty(Vector3::new(0.2e-3, 0.2e-3, 0.2e-3));
    setup.grid.pml = pml;
    setup.grid.epsilon_r.cpu.slice_mut(sub_box).fill(FR4_EPSILON_R);
    setup.add_pec_sheet(gnd_sheet).unwrap();
    setup.add_pec_sheet(trace_sheet).unwrap();

    let mut src = GpuCurrentSource::new(device.clone(), Some("line_src"));
    src.cpu = CurrentSource {
        offset: src_off,
        size: src_sz,
        direction: src_dir,
        value: 0.0,
    };
    setup.sources.push(src);

    let mut sim = Simulation::new_baked(device.clone(), queue.clone(), setup);

    // Track total interior electric (Vx, Vy, Vz) and magnetic (Ix, Iy, Iz) energy plus full-domain E.
    let mut int_v_ids = Vec::with_capacity(3);
    let mut int_i_ids = Vec::with_capacity(3);
    let mut all_v_ids = Vec::with_capacity(3);
    for ax in Axis3D::ALL {
        int_v_ids.push(
            sim.add_probe(ProbeSpec::interior_energy(
                format!("int_v_{ax:?}"),
                FieldComponent::Voltage(ax),
                &sim.setup().grid,
            ))
            .unwrap(),
        );
        int_i_ids.push(
            sim.add_probe(ProbeSpec::interior_energy(
                format!("int_i_{ax:?}"),
                FieldComponent::Current(ax),
                &sim.setup().grid,
            ))
            .unwrap(),
        );
        all_v_ids.push(
            sim.add_probe(ProbeSpec::domain_energy(
                format!("all_v_{ax:?}"),
                FieldComponent::Voltage(ax),
                &sim.setup().grid,
            ))
            .unwrap(),
        );
    }

    let stride = 10usize;
    sim.run_with_generator(total_steps, 64, Some(stride), |step, _| {
        if step > 180 {
            return 0.0;
        }
        let arg = (step as f32 - 90.0) / 18.0;
        if bipolar {
            -arg * (-0.5 * arg * arg).exp()
        } else {
            (-0.5 * arg * arg).exp()
        }
    });

    let raw = sim.read_probes().await;
    let all_finite = raw.iter().all(|v| v.is_finite());

    let sum_cols = |row: usize, cols: &[usize]| -> f64 {
        cols.iter().map(|&c| raw[[row, c]] as f64).sum()
    };

    let n = raw.nrows();
    let mut peak_int_v = 1e-30f64;
    let mut peak_int_i = 1e-30f64;
    let mut peak_all_v = 1e-30f64;
    for r in 0..n {
        peak_int_v = peak_int_v.max(sum_cols(r, &int_v_ids));
        peak_int_i = peak_int_i.max(sum_cols(r, &int_i_ids));
        peak_all_v = peak_all_v.max(sum_cols(r, &all_v_ids));
    }

    // Check late-time window (second half of run, step >= total_steps / 2) to catch any CPML rebound.
    let late_start = n / 2;
    let mut late_max_int_v = 1e-30f64;
    for r in late_start..n {
        late_max_int_v = late_max_int_v.max(sum_cols(r, &int_v_ids));
    }

    let end = n - 1;
    let to_db = |val: f64, pk: f64| 10.0 * (val.max(1e-30) / pk).log10();

    AxisLineRun {
        peak_int_v,
        peak_int_i,
        final_int_v_db: to_db(sum_cols(end, &int_v_ids), peak_int_v),
        final_int_i_db: to_db(sum_cols(end, &int_i_ids), peak_int_i),
        late_max_int_v_db: to_db(late_max_int_v, peak_int_v),
        final_all_v_db: to_db(sum_cols(end, &all_v_ids), peak_all_v),
        all_finite,
    }
}

#[pollster::test]
async fn single_ended_transmission_line_cpml_decays_along_x_y_and_z() {
    let (device, queue) = get_test_harness().await;
    let total_steps = 2000usize;

    for (pulse_name, bipolar, min_int_decay_db, min_late_max_db, min_all_decay_db) in [
        ("gaussian_dc", false, -55.0, -45.0, -40.0),
        ("bipolar_zero_dc", true, -85.0, -70.0, -75.0),
    ] {
        let mut results = Vec::new();
        for axis in Axis3D::ALL {
            let res = run_line_along_axis(&device, &queue, axis, bipolar, total_steps).await;
            assert!(res.all_finite, "{pulse_name} axis {axis:?}: non-finite values");
            assert!(
                res.final_int_v_db < min_int_decay_db,
                "{pulse_name} axis {axis:?}: final interior E decay {:.1} dB did not reach < {min_int_decay_db:.1} dB",
                res.final_int_v_db
            );
            assert!(
                res.final_int_i_db < min_int_decay_db,
                "{pulse_name} axis {axis:?}: final interior H decay {:.1} dB did not reach < {min_int_decay_db:.1} dB",
                res.final_int_i_db
            );
            assert!(
                res.late_max_int_v_db < min_late_max_db,
                "{pulse_name} axis {axis:?}: CPML energy rebounded in second half (late max {:.1} dB >= {min_late_max_db:.1} dB)",
                res.late_max_int_v_db
            );
            assert!(
                res.final_all_v_db < min_all_decay_db,
                "{pulse_name} axis {axis:?}: residual energy lingered inside CPML slabs ({:.1} dB >= {min_all_decay_db:.1} dB)",
                res.final_all_v_db
            );
            results.push((axis, res));
        }

        // All three Cartesian orientations must agree closely in peak energy and CPML decay.
        let ref_res = &results[0].1;
        for &(axis, ref res) in &results[1..] {
            let peak_rel_diff =
                (res.peak_int_v - ref_res.peak_int_v).abs() / ref_res.peak_int_v.max(1e-30);
            assert!(
                peak_rel_diff < 1e-4,
                "{pulse_name} axis {axis:?} peak interior E mismatch vs X: rel_diff={peak_rel_diff:.3e}"
            );
            let peak_i_rel_diff =
                (res.peak_int_i - ref_res.peak_int_i).abs() / ref_res.peak_int_i.max(1e-30);
            assert!(
                peak_i_rel_diff < 1e-4,
                "{pulse_name} axis {axis:?} peak interior H mismatch vs X: rel_diff={peak_i_rel_diff:.3e}"
            );
            let decay_diff_db = (res.final_int_v_db - ref_res.final_int_v_db).abs();
            assert!(
                decay_diff_db < 0.5,
                "{pulse_name} axis {axis:?} CPML decay ({:.2} dB) diverged from X ({:.2} dB)",
                res.final_int_v_db,
                ref_res.final_int_v_db
            );
        }
    }
}
