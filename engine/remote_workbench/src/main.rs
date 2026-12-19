//! Standalone demo binary for `remote_workbench`.
//!
//! Builds a sample 3D FR-4 microstrip simulation with PEC sheets, a 50-ohm lumped load, a current
//! source, and labeled field probes, then steps it live inside [`RemoteWindow`] showcasing all
//! three standardised page tabs (`[Remote View, Workbench, Profiler]`).

use std::time::{Duration, Instant};

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    field_component::FieldComponent,
    grid::FR4_EPSILON_R,
    lumped::{LumpedElement, PecSheet},
    probes::ProbeSpec,
    runner::{DiscreteScene, SourceSpec},
};
use gpu_common::primitives::Axis3D;
use ndarray::s;
use remote_workbench::{
    LaunchOptions, RemoteWindow, init_wgpu_blocking,
    visualiser_ui::report::{
        DescriptionSection, InfoRow, PlotData, PlotSeries, Report, TableData,
    },
};

/// Counts memory by the scope that allocated it, for `mem_track::snapshot`.
#[global_allocator]
static ALLOCATOR: mem_track::TrackingAllocator = mem_track::TrackingAllocator::new();

fn main() -> anyhow::Result<()> {
    env_logger::init();
    let ctx = init_wgpu_blocking()?;

    let size = Vector3::new(96, 48, 20);
    let mut setup = DiscreteScene::uniform(size, Vector3::new(0.2e-3, 0.2e-3, 0.2e-3))
        .map_err(anyhow::Error::msg)?;
    let mut pml = PmlConfig::uniform(6);
    pml.thickness.z = PmlFaceThickness::uniform(4);
    setup.pml = pml;

    let z_gnd = 5;
    let z_sub_end = 9;
    let y0 = size.y / 2 - 2;
    let y1 = size.y / 2 + 2;
    setup
        .epsilon_r
        .slice_mut(s![z_gnd..z_sub_end, .., ..])
        .fill(FR4_EPSILON_R);
    setup
        .add_pec_sheet(PecSheet::xy(z_gnd, 0..size.x, 0..size.y))
        .map_err(anyhow::Error::msg)?;
    setup
        .add_pec_sheet(PecSheet::xy(z_sub_end, 8..size.x - 8, y0..y1))
        .map_err(anyhow::Error::msg)?;
    setup
        .add_lumped_element(LumpedElement::resistor(
            Axis3D::Z,
            Vector3::new((size.x - 10) as u32, y0 as u32, z_gnd as u32),
            Vector3::new(1, (y1 - y0) as u32, (z_sub_end - z_gnd) as u32),
            50.0,
        ))
        .map_err(anyhow::Error::msg)?;

    let mut sim = setup
        .bake_simulation(ctx.stream(Some("running_demo")))
        .map_err(anyhow::Error::msg)?;

    let launch_src = sim
        .add_source(SourceSpec::new(
            "launch",
            Vector3::new(10, y0 as u32, z_gnd as u32),
            Vector3::new(1, (y1 - y0) as u32, (z_sub_end - z_gnd) as u32),
            Axis3D::Z,
            1.0,
        ))
        .map_err(anyhow::Error::msg)?;

    let p1 = sim
        .add_probe(ProbeSpec::line_voltage(
            "port1_v",
            Axis3D::Z,
            Vector3::new(22, (y0 + y1) as u32 / 2, z_gnd as u32),
            (z_sub_end - z_gnd) as u32,
        ))
        .map_err(anyhow::Error::msg)?;
    let p2 = sim
        .add_probe(ProbeSpec::line_voltage(
            "port2_v",
            Axis3D::Z,
            Vector3::new((size.x - 20) as u32, (y0 + y1) as u32 / 2, z_gnd as u32),
            (z_sub_end - z_gnd) as u32,
        ))
        .map_err(anyhow::Error::msg)?;
    let p3 = sim
        .add_probe(ProbeSpec::point(
            "near_field",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(48, (y1 + 4) as u32, z_sub_end as u32),
        ))
        .map_err(anyhow::Error::msg)?;

    let options = LaunchOptions {
        window_title: "EC-FDTD Remote Workbench Demo".to_owned(),
        suggested_z_slice: Some(z_gnd + 2),
        ..Default::default()
    };
    let mut win = RemoteWindow::open(&ctx, &mut sim, options)?;

    let dt_ns = sim.dt() * 1e9;
    let mut excitation_pts: Vec<[f64; 2]> = Vec::new();
    let mut step_idx = 0usize;
    let mut last_step = Instant::now();
    let _profile = gpu_common::profiler::session("Remote Workbench Demo");
    while win.is_open() {
        if last_step.elapsed() >= Duration::from_millis(16) {
            last_step = Instant::now();
            for _ in 0..2 {
                let t = step_idx as f32;
                let val = (-(t - 24.0) / 6.0) * (-0.5 * ((t - 24.0) / 6.0).powi(2)).exp() * 2.0;
                let _ = sim.update_source(launch_src, val);
                sim.step();
                let _ = sim.sample_probes(&[&p1, &p2, &p3]);
                excitation_pts.push([step_idx as f64 * dt_ns, val as f64]);
                step_idx += 1;
            }
            sim.flush();

            if step_idx.is_multiple_of(8) {
                let peak_i = excitation_pts
                    .iter()
                    .map(|p| p[1].abs())
                    .fold(0.0_f64, f64::max);
                win.set_report(Report {
                    summary: "Live 50-ohm FR-4 microstrip trace driven by a Gaussian-derivative \
                              pulse with CPML boundaries."
                        .to_owned(),
                    descriptions: vec![DescriptionSection::new(
                        "Demo Notes",
                        "Switch to the Workbench tab to inspect the live 3D fields, slices, and \
                         probe/source/PEC/lumped overlays, or Profiler for CPU/GPU timings.",
                    )],
                    info: vec![
                        InfoRow::new("Steps", step_idx.to_string()),
                        InfoRow::new("Sim Time", format!("{:.3} ns", step_idx as f64 * dt_ns)),
                        InfoRow::new("Peak Launch Current", format!("{peak_i:.3} A")),
                    ],
                    tables: vec![TableData::new(
                        "Probes",
                        ["Name", "Type", "Location (cells)"],
                        [
                            ["port1_v", "Line Voltage (Z)", "(22, 24, 5..9)"],
                            ["port2_v", "Line Voltage (Z)", "(76, 24, 5..9)"],
                            ["near_field", "Point Voltage (Z)", "(48, 30, 9)"],
                        ],
                    )],
                    plots: vec![PlotData {
                        title: "Launch Excitation".to_owned(),
                        x_label: "t (ns)".to_owned(),
                        y_label: "I (A)".to_owned(),
                        series: vec![PlotSeries::solid("launch", excitation_pts.clone())],
                    }],
                    ..Report::default()
                });
            }

            if !win.poll(Some(&mut sim), Duration::ZERO, true)? {
                break;
            }
        } else if !win.poll(None, Duration::from_millis(4), false)? {
            break;
        }
    }
    Ok(())
}
