//! Editors for every scenario's parameters, applied by rebuilding the scenario.

use cgmath::Vector3;
use ec_fdtd_3d::cpml::{PmlConfig, PmlFaceThickness};
use ec_fdtd_scenarios::{
    LoadTerminationKind, ScenarioConfig,
    cases::{
        coax_via::CoaxViaSpec,
        coupled_microstrip::{CoupledExcitationMode, CoupledMicrostripSpec},
        cpml_line::{CpmlLinePulse, CpmlLineSpec},
        lumped_circuits::{LumpedLcSpec, LumpedRcSpec},
        lumped_load::LumpedLoadSpec,
        microstrip_z0::MicrostripSpec,
        patch_antenna::PatchAntennaSpec,
        phased_array::{ArrayTaper, PhasedArraySpec},
        planar_phased_array::PlanarPhasedArraySpec,
        slot_antenna::SlotAntennaSpec,
        stepped_sparams::SteppedMicrostripSpec,
        terminated_line::{LineMeshKind, TerminatedLineSpec},
    },
    setups::{DifferentialPairConfig, DipoleConfig, MicrostripBoard, SingleEndedPairConfig},
};
use gpu_common::primitives::Axis3D;
use visualiser_ui::ui;

pub(super) fn render_config_editor(ui: &mut egui::Ui, config: &mut ScenarioConfig) {
    match config {
        ScenarioConfig::Dipole(c) => render_dipole_editor(ui, c),
        ScenarioConfig::SingleEnded(c) => render_single_ended_editor(ui, c),
        ScenarioConfig::Differential(c) => render_differential_editor(ui, c),
        ScenarioConfig::CpmlLine(c) => render_cpml_line_editor(ui, c),
        ScenarioConfig::MicrostripZ0(c) => render_microstrip_spec_editor(ui, c),
        ScenarioConfig::CoupledMicrostrip(c) => render_coupled_microstrip_editor(ui, c),
        ScenarioConfig::SteppedImpedance(c) => render_stepped_spec_editor(ui, c),
        ScenarioConfig::LumpedLoad(c) => render_lumped_load_editor(ui, c),
        ScenarioConfig::LumpedRc(c) => render_lumped_rc_editor(ui, c),
        ScenarioConfig::LumpedLc(c) => render_lumped_lc_editor(ui, c),
        ScenarioConfig::PhasedArray(c) => render_phased_array_editor(ui, c),
        ScenarioConfig::PlanarPhasedArray(c) => render_planar_phased_array_editor(ui, c),
        ScenarioConfig::PatchAntenna(c) => render_patch_antenna_editor(ui, c),
        ScenarioConfig::SlotAntenna(c) => render_slot_antenna_editor(ui, c),
        ScenarioConfig::TerminatedLine(c) => render_terminated_line_editor(ui, c),
        ScenarioConfig::CoaxVia(c) => render_coax_via_editor(ui, c),
    }
}

fn render_coax_via_editor(ui: &mut egui::Ui, spec: &mut CoaxViaSpec) {
    egui::Grid::new("cfg:coax_via").num_columns(2).show(ui, |ui| {
        ui.label("Resolution (mm)");
        let mut r_mm = spec.resolution_m * 1e3;
        if ui
            .add(
                egui::DragValue::new(&mut r_mm)
                    .speed(0.005)
                    .range(0.02..=0.4),
            )
            .changed()
        {
            spec.resolution_m = r_mm * 1e-3;
        }
        ui.end_row();
    });
    ui.weak(format!(
        "Cells at the via, traces and ports: {:.1} across the Ø{:.1} mm barrel. Allowed via Z0 error at this resolution: ±{:.0}%.",
        spec.cells_across_barrel(),
        2e3 * CoaxViaSpec::BARREL_RADIUS_M,
        100.0 * spec.coax_z0_tolerance()
    ));
}

fn render_terminated_line_editor(ui: &mut egui::Ui, spec: &mut TerminatedLineSpec) {
    egui::Grid::new("cfg:terminated_line")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Mesh");
            egui::ComboBox::from_id_salt("cfg:terminated_line:mesh")
                .selected_text(spec.mesh.label())
                .show_ui(ui, |ui| {
                    for kind in LineMeshKind::ALL {
                        ui.selectable_value(&mut spec.mesh, kind, kind.label());
                    }
                });
            ui.end_row();

            ui.label("Resolution (mm)");
            let mut r_mm = spec.resolution_m * 1e3;
            if ui
                .add(
                    egui::DragValue::new(&mut r_mm)
                        .speed(0.01)
                        .range(0.05..=0.8),
                )
                .changed()
            {
                spec.resolution_m = r_mm * 1e-3;
            }
            ui.end_row();
        });
    ui.weak(format!(
        "FR-4 line, {:.1} mm trace on {:.1} mm substrate, 50 Ω at both ends. Allowed Z0 error at this resolution: ±{:.1}%.",
        TerminatedLineSpec::TRACE_WIDTH_M * 1e3,
        TerminatedLineSpec::SUBSTRATE_HEIGHT_M * 1e3,
        100.0 * spec.z0_tolerance()
    ));
}

fn render_slot_antenna_editor(ui: &mut egui::Ui, cfg: &mut SlotAntennaSpec) {
    egui::Grid::new("cfg:slot_antenna")
        .num_columns(2)
        .show(ui, |ui| {
            let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                ui.label(label);
                let mut v = *m * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut v).speed(0.1).range(range))
                    .changed()
                {
                    *m = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Slot Length (mm)", &mut cfg.slot_length_m, 5.0..=32.0);
            mm(ui, "Slot Width (mm)", &mut cfg.slot_width_m, 0.1..=3.0);
            mm(
                ui,
                "Plate Margin X (mm)",
                &mut cfg.plate_margin_x_m,
                2.0..=16.0,
            );
            mm(
                ui,
                "Plate Margin Y (mm)",
                &mut cfg.plate_margin_y_m,
                2.0..=16.0,
            );
            mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.1..=1.0);

            ui.label("Feed Z_ref (Ω)");
            ui.add(
                egui::DragValue::new(&mut cfg.z_ref_ohms)
                    .speed(10.0)
                    .range(50.0..=1000.0),
            );
            ui.end_row();

            run_time_ns(ui, &mut cfg.run_duration_s);
        });
}

fn render_patch_antenna_editor(ui: &mut egui::Ui, cfg: &mut PatchAntennaSpec) {
    egui::Grid::new("cfg:patch_antenna")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Substrate εr");
            ui.add(
                egui::DragValue::new(&mut cfg.epsilon_r)
                    .speed(0.05)
                    .range(1.0..=12.0),
            );
            ui.end_row();

            let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                ui.label(label);
                let mut v = *m * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut v).speed(0.05).range(range))
                    .changed()
                {
                    *m = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Patch Length (mm)", &mut cfg.patch_length_m, 3.0..=20.0);
            mm(ui, "Patch Width (mm)", &mut cfg.patch_width_m, 3.0..=25.0);
            mm(ui, "Inset Depth (mm)", &mut cfg.inset_length_m, 0.0..=6.0);
            mm(
                ui,
                "Substrate Height (mm)",
                &mut cfg.substrate_height_m,
                0.2..=3.0,
            );
            mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.1..=1.0);

            run_time_ns(ui, &mut cfg.run_duration_s);
        });
}

fn render_phased_array_editor(ui: &mut egui::Ui, cfg: &mut PhasedArraySpec) {
    egui::Grid::new("cfg:phased_array")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Elements (N)");
            ui.add(egui::DragValue::new(&mut cfg.num_elements).range(2..=12));
            ui.end_row();

            ui.label("Spacing (d / λ)");
            ui.add(
                egui::DragValue::new(&mut cfg.spacing_wavelengths)
                    .speed(0.05)
                    .range(0.15..=1.5),
            );
            ui.end_row();

            ui.label("Steer Angle θ₀ (deg)");
            if ui
                .add(
                    egui::DragValue::new(&mut cfg.steer_deg)
                        .speed(1.0)
                        .range(-90.0..=90.0),
                )
                .changed()
            {
                cfg.expected_main_deg = cfg.steer_deg;
            }
            ui.end_row();

            ui.label("Amplitude Taper");
            egui::ComboBox::from_id_salt("cfg:phased_array:taper")
                .selected_text(match cfg.taper {
                    ArrayTaper::Uniform => "Uniform",
                    ArrayTaper::Binomial => "Binomial",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut cfg.taper, ArrayTaper::Uniform, "Uniform");
                    ui.selectable_value(&mut cfg.taper, ArrayTaper::Binomial, "Binomial");
                });
            ui.end_row();

            ui.label("Cells / λ");
            ui.add(egui::DragValue::new(&mut cfg.cells_per_lambda).range(10..=30));
            ui.end_row();

            ui.label("Arc Radius (cells)");
            ui.add(egui::DragValue::new(&mut cfg.arc_radius_cells).range(32..=96));
            ui.end_row();
        });
}

fn render_cpml_line_editor(ui: &mut egui::Ui, cfg: &mut CpmlLineSpec) {
    egui::Grid::new("cfg:cpml_line")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Propagation Axis");
            egui::ComboBox::from_id_salt("cfg:cpml_line:axis")
                .selected_text(format!("{:?}", cfg.axis))
                .show_ui(ui, |ui| {
                    for axis in Axis3D::ALL {
                        ui.selectable_value(&mut cfg.axis, axis, format!("{axis:?}"));
                    }
                });
            ui.end_row();

            ui.label("Excitation Pulse");
            egui::ComboBox::from_id_salt("cfg:cpml_line:pulse")
                .selected_text(cfg.pulse.label())
                .show_ui(ui, |ui| {
                    for pulse in [CpmlLinePulse::GaussianDc, CpmlLinePulse::BipolarZeroDc] {
                        ui.selectable_value(&mut cfg.pulse, pulse, pulse.label());
                    }
                });
            ui.end_row();

            ui.label("CPML Thickness (cells)");
            ui.add(egui::DragValue::new(&mut cfg.pml_cells).range(2..=10));
            ui.end_row();

            ui.label("CPML alpha_factor");
            ui.add(
                egui::DragValue::new(&mut cfg.alpha_factor)
                    .speed(0.0001)
                    .fixed_decimals(4)
                    .range(0.0..=0.1),
            );
            ui.end_row();

            ui.label("Substrate eps_r");
            ui.add(
                egui::DragValue::new(&mut cfg.epsilon_r)
                    .speed(0.1)
                    .range(1.0..=16.0),
            );
            ui.end_row();

            ui.label("Stop Reflections");
            ui.add(
                egui::DragValue::new(&mut cfg.max_reflections)
                    .speed(0.25)
                    .range(0.5..=20.0),
            );
            ui.end_row();

            ui.label("Energy Spatial Stride");
            ui.add(egui::DragValue::new(&mut cfg.probe_spatial_stride).range(1..=4));
            ui.end_row();

            ui.label("Energy Sample Stride");
            ui.add(egui::DragValue::new(&mut cfg.probe_sample_stride).range(1..=32));
            ui.end_row();
        });
}

fn render_coupled_microstrip_editor(ui: &mut egui::Ui, cfg: &mut CoupledMicrostripSpec) {
    egui::Grid::new("cfg:coupled_microstrip")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Excitation Mode");
            egui::ComboBox::from_id_salt("cfg:coupled:mode")
                .selected_text(cfg.excitation_mode.label())
                .show_ui(ui, |ui| {
                    for mode in [
                        CoupledExcitationMode::SingleEndedModal,
                        CoupledExcitationMode::OddDifferential,
                        CoupledExcitationMode::EvenCommon,
                    ] {
                        ui.selectable_value(&mut cfg.excitation_mode, mode, mode.label());
                    }
                });
            ui.end_row();

            let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                ui.label(label);
                let mut v = *m * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut v).speed(0.01).range(range))
                    .changed()
                {
                    *m = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Trace Width (mm)", &mut cfg.trace_width_m, 0.05..=5.0);
            mm(ui, "Trace Gap S (mm)", &mut cfg.trace_gap_m, 0.05..=5.0);
            mm(
                ui,
                "Substrate Height h (mm)",
                &mut cfg.substrate_height_m,
                0.05..=5.0,
            );
            mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.02..=2.0);

            ui.label("Substrate eps_r");
            ui.add(
                egui::DragValue::new(&mut cfg.epsilon_r)
                    .speed(0.05)
                    .range(1.0..=16.0),
            );
            ui.end_row();

            ui.label("2D PEC Sheets (t = 0)");
            let mut pec = cfg.uses_pec_sheets();
            if ui.checkbox(&mut pec, "").changed() {
                cfg.set_pec_sheets(pec);
            }
            ui.end_row();

            ui.label("Stop Reflections");
            ui.add(
                egui::DragValue::new(&mut cfg.max_reflections)
                    .speed(0.1)
                    .range(0.5..=20.0),
            );
            ui.end_row();
        });
}

fn render_dipole_editor(ui: &mut egui::Ui, cfg: &mut DipoleConfig) {
    render_grid_size_spacing(ui, "dipole", &mut cfg.size, &mut cfg.cell_spacing, false);
    egui::Grid::new("cfg:dipole").num_columns(2).show(ui, |ui| {
        ui.label("Direction");
        egui::ComboBox::from_id_salt("cfg:dipole:dir")
            .selected_text(format!("{:?}", cfg.source_direction))
            .show_ui(ui, |ui| {
                for axis in Axis3D::ALL {
                    ui.selectable_value(&mut cfg.source_direction, axis, format!("{axis:?}"));
                }
            });
        ui.end_row();

        ui.label("Length (cells)");
        ui.add(egui::DragValue::new(&mut cfg.source_length).range(1..=128));
        ui.end_row();

        ui.label("Amplitude (A)");
        ui.add(egui::DragValue::new(&mut cfg.source_amplitude).speed(0.05));
        ui.end_row();
    });
    render_pml_editor(ui, "dipole", &mut cfg.pml);
}

fn render_single_ended_editor(ui: &mut egui::Ui, cfg: &mut SingleEndedPairConfig) {
    egui::Grid::new("cfg:se").num_columns(2).show(ui, |ui| {
        mm_row(ui, "Trace width (mm)", &mut cfg.trace_width_m, 0.05..=10.0);
        render_board_rows(ui, &mut cfg.board);
    });
}

fn render_differential_editor(ui: &mut egui::Ui, cfg: &mut DifferentialPairConfig) {
    egui::Grid::new("cfg:diff").num_columns(2).show(ui, |ui| {
        mm_row(ui, "Trace width (mm)", &mut cfg.trace_width_m, 0.05..=10.0);
        mm_row(ui, "Trace gap (mm)", &mut cfg.trace_gap_m, 0.05..=10.0);
        render_board_rows(ui, &mut cfg.board);
    });
}

/// A grid row editing a length in metres as millimetres.
fn mm_row(ui: &mut egui::Ui, label: &str, m: &mut f64, range: std::ops::RangeInclusive<f64>) {
    ui.label(label);
    let mut v = *m * 1e3;
    if ui
        .add(egui::DragValue::new(&mut v).speed(0.05).range(range))
        .changed()
    {
        *m = v * 1e-3;
    }
    ui.end_row();
}

/// A run's simulated time, edited in nanoseconds: the same physical time on any mesh.
fn run_time_ns(ui: &mut egui::Ui, seconds: &mut f64) {
    ui.label("Run Time (ns)");
    let mut ns = *seconds * 1e9;
    if ui
        .add(egui::DragValue::new(&mut ns).speed(0.01).range(0.2..=5.0))
        .changed()
    {
        *seconds = ns * 1e-9;
    }
    ui.end_row();
}

fn render_board_rows(ui: &mut egui::Ui, board: &mut MicrostripBoard) {
    mm_row(
        ui,
        "Substrate height (mm)",
        &mut board.substrate_height_m,
        0.05..=5.0,
    );
    mm_row(
        ui,
        "Metal thickness (mm)",
        &mut board.metal_thickness_m,
        0.01..=1.0,
    );
    mm_row(ui, "Board length (mm)", &mut board.length_m, 2.0..=100.0);
    mm_row(ui, "Board width (mm)", &mut board.width_m, 1.0..=50.0);
    mm_row(ui, "Resolution (mm)", &mut board.resolution_m, 0.02..=2.0);

    ui.label("Substrate eps_r");
    ui.add(
        egui::DragValue::new(&mut board.substrate_epsilon_r)
            .speed(0.1)
            .range(1.0..=50.0),
    );
    ui.end_row();

    ui.label("PML cells (x, y, z)");
    ui.horizontal(|ui| {
        for n in &mut board.pml_cells {
            ui.add(egui::DragValue::new(n).range(0..=32));
        }
    });
    ui.end_row();
}

fn render_microstrip_spec_editor(ui: &mut egui::Ui, spec: &mut MicrostripSpec) {
    egui::Grid::new("cfg:microstrip")
        .num_columns(2)
        .show(ui, |ui| {
            let mm = |ui: &mut egui::Ui, label: &str, metres: &mut f64, max_mm: f64| {
                ui.label(label);
                let mut v = *metres * 1e3;
                if ui
                    .add(
                        egui::DragValue::new(&mut v)
                            .speed(0.01)
                            .range(0.02..=max_mm),
                    )
                    .changed()
                {
                    *metres = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Trace width (mm)", &mut spec.trace_width_m, 20.0);
            mm(ui, "Sub height (mm)", &mut spec.substrate_height_m, 10.0);
            mm(ui, "Resolution (mm)", &mut spec.resolution_m, 5.0);

            ui.label("f_max (GHz)");
            let mut ghz = spec.f_max_hz * 1e-9;
            if ui
                .add(egui::DragValue::new(&mut ghz).speed(0.5).range(1.0..=200.0))
                .changed()
            {
                spec.f_max_hz = ghz * 1e9;
            }
            ui.end_row();

            ui.label("Substrate eps_r");
            ui.add(
                egui::DragValue::new(&mut spec.epsilon_r)
                    .speed(0.1)
                    .range(1.0..=30.0),
            );
            ui.end_row();

            ui.label("2D PEC sheet (t=0)");
            let mut sheets = spec.uses_pec_sheets();
            if ui.checkbox(&mut sheets, "").changed() {
                spec.set_pec_sheets(sheets);
            }
            ui.end_row();

            mm(ui, "Port spacing (mm)", &mut spec.port_separation_m, 40.0);
        });
}

fn render_stepped_spec_editor(ui: &mut egui::Ui, spec: &mut SteppedMicrostripSpec) {
    egui::Grid::new("cfg:stepped")
        .num_columns(2)
        .show(ui, |ui| {
            let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                ui.label(label);
                let mut v = *m * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut v).speed(0.05).range(range))
                    .changed()
                {
                    *m = v * 1e-3;
                }
                ui.end_row();
            };
            mm(ui, "Feed width (mm)", &mut spec.feed_width_m, 0.2..=5.0);
            mm(
                ui,
                "Section width (mm)",
                &mut spec.section_width_m,
                0.2..=8.0,
            );
            mm(
                ui,
                "Section length (mm)",
                &mut spec.section_length_m,
                1.0..=20.0,
            );
            mm(
                ui,
                "Sub height (mm)",
                &mut spec.substrate_height_m,
                0.2..=4.0,
            );
            mm(ui, "Resolution (mm)", &mut spec.resolution_m, 0.05..=1.0);

            ui.label("Substrate eps_r");
            ui.add(
                egui::DragValue::new(&mut spec.epsilon_r)
                    .speed(0.1)
                    .range(1.0..=30.0),
            );
            ui.end_row();
        });
}

fn render_lumped_load_editor(ui: &mut egui::Ui, spec: &mut LumpedLoadSpec) {
    egui::Grid::new("cfg:lumped_load")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Load type");
            let current_label = spec.load.label();
            egui::ComboBox::from_id_salt("cfg:lumped_load:kind")
                .selected_text(current_label)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            matches!(spec.load, LoadTerminationKind::Resistor(r) if (r - 50.0).abs() < 1.0),
                            "50 Ω Matched",
                        )
                        .clicked()
                    {
                        spec.load = LoadTerminationKind::Resistor(50.0);
                    }
                    if ui
                        .selectable_label(
                            matches!(spec.load, LoadTerminationKind::Resistor(r) if (r - 150.0).abs() < 1.0),
                            "150 Ω Mismatched",
                        )
                        .clicked()
                    {
                        spec.load = LoadTerminationKind::Resistor(150.0);
                    }
                    if ui
                        .selectable_label(
                            matches!(spec.load, LoadTerminationKind::PecShort),
                            "PEC Short",
                        )
                        .clicked()
                    {
                        spec.load = LoadTerminationKind::PecShort;
                    }
                    if ui
                        .selectable_label(
                            matches!(spec.load, LoadTerminationKind::InfiniteCpml),
                            "Infinite CPML Ref",
                        )
                        .clicked()
                    {
                        spec.load = LoadTerminationKind::InfiniteCpml;
                    }
                });
            ui.end_row();

            if let LoadTerminationKind::Resistor(ref mut r) = spec.load {
                ui.label("Load R (Ω)");
                ui.add(egui::DragValue::new(r).speed(1.0).range(1.0..=5000.0));
                ui.end_row();
            }

            ui.label("Source R (Ω)");
            ui.add(
                egui::DragValue::new(&mut spec.source_ohms)
                    .speed(1.0)
                    .range(1.0..=1000.0),
            );
            ui.end_row();

            ui.label("Trace width (mm)");
            let mut w_mm = spec.trace_width_m * 1e3;
            if ui
                .add(egui::DragValue::new(&mut w_mm).speed(0.05).range(0.4..=4.8))
                .changed()
            {
                spec.trace_width_m = w_mm * 1e-3;
            }
            ui.end_row();
        });
}

fn render_lumped_rc_editor(ui: &mut egui::Ui, spec: &mut LumpedRcSpec) {
    egui::Grid::new("cfg:rc").num_columns(2).show(ui, |ui| {
        ui.label("Resistance (Ω)");
        ui.add(
            egui::DragValue::new(&mut spec.r_ohms)
                .speed(1.0)
                .range(1.0..=10000.0),
        );
        ui.end_row();

        ui.label("Capacitance (pF)");
        let mut pf = spec.c_farads * 1e12;
        if ui
            .add(
                egui::DragValue::new(&mut pf)
                    .speed(0.1)
                    .range(0.05..=1000.0),
            )
            .changed()
        {
            spec.c_farads = pf * 1e-12;
        }
        ui.end_row();

        ui.label("Step Current (A)");
        ui.add(
            egui::DragValue::new(&mut spec.step_current_a)
                .speed(0.1)
                .range(0.01..=100.0),
        );
        ui.end_row();
    });
}

fn render_planar_phased_array_editor(ui: &mut egui::Ui, spec: &mut PlanarPhasedArraySpec) {
    egui::Grid::new("cfg:planar_array")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Array (Nx × Ny)");
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut spec.nx_elements)
                        .range(2..=6)
                        .prefix("x:"),
                );
                ui.add(
                    egui::DragValue::new(&mut spec.ny_elements)
                        .range(2..=6)
                        .prefix("y:"),
                );
            });
            ui.end_row();

            ui.label("Steer θ₀ (deg)");
            ui.add(ui::slider(&mut spec.steer_theta_deg, 0.0..=55.0).fixed_decimals(1));
            ui.end_row();

            ui.label("Steer φ₀ (deg)");
            ui.add(ui::slider(&mut spec.steer_phi_deg, -180.0..=180.0).fixed_decimals(1));
            ui.end_row();

            ui.label("Pitch d (λ)");
            ui.add(
                egui::DragValue::new(&mut spec.spacing_wavelengths)
                    .speed(0.05)
                    .range(0.35..=1.0),
            );
            ui.end_row();

            ui.label("Dielectric ε_r");
            ui.add(
                egui::DragValue::new(&mut spec.epsilon_r)
                    .speed(0.05)
                    .range(1.0..=12.0),
            );
            ui.end_row();

            ui.label("Taper");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut spec.taper, ArrayTaper::Uniform, "Uniform");
                ui.selectable_value(&mut spec.taper, ArrayTaper::Binomial, "Binomial");
            });
            ui.end_row();
        });
}

fn render_lumped_lc_editor(ui: &mut egui::Ui, spec: &mut LumpedLcSpec) {
    egui::Grid::new("cfg:lc").num_columns(2).show(ui, |ui| {
        ui.label("Inductance (nH)");
        let mut nh = spec.l_henries * 1e9;
        if ui
            .add(egui::DragValue::new(&mut nh).speed(0.1).range(0.1..=1000.0))
            .changed()
        {
            spec.l_henries = nh * 1e-9;
        }
        ui.end_row();

        ui.label("Capacitance (pF)");
        let mut pf = spec.c_farads * 1e12;
        if ui
            .add(egui::DragValue::new(&mut pf).speed(0.1).range(0.1..=1000.0))
            .changed()
        {
            spec.c_farads = pf * 1e-12;
        }
        ui.end_row();
    });
}

fn render_grid_size_spacing(
    ui: &mut egui::Ui,
    id: &str,
    size: &mut Vector3<usize>,
    spacing: &mut Vector3<f32>,
    edit_in_mm: bool,
) {
    egui::Grid::new(format!("cfg:{id}:grid"))
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Grid (Nx,Ny,Nz)");
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut size.x)
                        .range(12..=256)
                        .prefix("x:"),
                );
                ui.add(
                    egui::DragValue::new(&mut size.y)
                        .range(12..=256)
                        .prefix("y:"),
                );
                ui.add(
                    egui::DragValue::new(&mut size.z)
                        .range(12..=128)
                        .prefix("z:"),
                );
            });
            ui.end_row();

            if edit_in_mm {
                ui.label("Spacing (mm)");
                ui.horizontal(|ui| {
                    let mut x = spacing.x * 1e3;
                    let mut y = spacing.y * 1e3;
                    let mut z = spacing.z * 1e3;
                    if ui
                        .add(
                            egui::DragValue::new(&mut x)
                                .speed(0.01)
                                .range(0.01..=50.0)
                                .prefix("x:"),
                        )
                        .changed()
                    {
                        spacing.x = x * 1e-3;
                    }
                    if ui
                        .add(
                            egui::DragValue::new(&mut y)
                                .speed(0.01)
                                .range(0.01..=50.0)
                                .prefix("y:"),
                        )
                        .changed()
                    {
                        spacing.y = y * 1e-3;
                    }
                    if ui
                        .add(
                            egui::DragValue::new(&mut z)
                                .speed(0.01)
                                .range(0.01..=50.0)
                                .prefix("z:"),
                        )
                        .changed()
                    {
                        spacing.z = z * 1e-3;
                    }
                });
            } else {
                ui.label("Spacing (m)");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut spacing.x)
                            .speed(0.05)
                            .range(1e-3..=50.0)
                            .prefix("x:"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut spacing.y)
                            .speed(0.05)
                            .range(1e-3..=50.0)
                            .prefix("y:"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut spacing.z)
                            .speed(0.05)
                            .range(1e-3..=50.0)
                            .prefix("z:"),
                    );
                });
            }
            ui.end_row();
        });
}

fn render_pml_editor(ui: &mut egui::Ui, id: &str, pml: &mut PmlConfig) {
    let mut enabled = pml.is_enabled();
    if ui.checkbox(&mut enabled, "Enable CPML").changed() {
        *pml = if enabled {
            PmlConfig::uniform(8)
        } else {
            PmlConfig::disabled()
        };
    }
    if enabled {
        egui::Grid::new(format!("cfg:{id}:pml"))
            .num_columns(2)
            .show(ui, |ui| {
                let mut px = pml.thickness.x.neg;
                let mut py = pml.thickness.y.neg;
                let mut pz = pml.thickness.z.neg;
                ui.label("CPML cells");
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::DragValue::new(&mut px).range(0..=32).prefix("x:"))
                        .changed()
                    {
                        pml.thickness.x = PmlFaceThickness::uniform(px);
                    }
                    if ui
                        .add(egui::DragValue::new(&mut py).range(0..=32).prefix("y:"))
                        .changed()
                    {
                        pml.thickness.y = PmlFaceThickness::uniform(py);
                    }
                    if ui
                        .add(egui::DragValue::new(&mut pz).range(0..=32).prefix("z:"))
                        .changed()
                    {
                        pml.thickness.z = PmlFaceThickness::uniform(pz);
                    }
                });
                ui.end_row();
            });
    }
}
