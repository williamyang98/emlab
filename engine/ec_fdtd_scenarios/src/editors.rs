//! Editor widgets the families' parameter editors share (`ui` feature).

use cgmath::Vector3;
use ec_fdtd_3d::cpml::{PmlConfig, PmlFaceThickness};

use crate::setups::MicrostripBoard;

/// A grid row editing a length in metres as millimetres.
pub(crate) fn mm_row(ui: &mut egui::Ui, label: &str, m: &mut f64, range: std::ops::RangeInclusive<f64>) {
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
pub(crate) fn run_time_ns(ui: &mut egui::Ui, seconds: &mut f64) {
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

pub(crate) fn board_rows(ui: &mut egui::Ui, board: &mut MicrostripBoard) {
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

pub(crate) fn grid_size_spacing(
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

pub(crate) fn pml_editor(ui: &mut egui::Ui, id: &str, pml: &mut PmlConfig) {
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
