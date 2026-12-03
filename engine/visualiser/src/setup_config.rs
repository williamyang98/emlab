use std::f32::consts::TAU;
use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    runner::Setup,
    setups::{
        DifferentialPairConfig, DipoleConfig, SingleEndedPairConfig,
        create_differential_pair, create_dipole, create_single_ended_pair,
    },
};
use gpu_common::primitives::Axis3D;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SetupKind {
    Dipole,
    SingleEndedPair,
    DifferentialPair,
}

impl SetupKind {
    pub const ALL: [Self; 3] = [
        Self::Dipole,
        Self::SingleEndedPair,
        Self::DifferentialPair,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Dipole => "Dipole Antenna",
            Self::SingleEndedPair => "Single-Ended Pair",
            Self::DifferentialPair => "Differential Pair",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Dipole => "Centered free-space current source radiating in 3D.",
            Self::SingleEndedPair => "Single copper microstrip trace over FR-4 substrate and ground plane.",
            Self::DifferentialPair => "Coupled +/- copper microstrip pair driven out of phase over ground plane.",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExcitationKind {
    StepPulse,
    GaussianPulse,
    BipolarGaussian,
    Sine,
}

impl ExcitationKind {
    pub const ALL: [Self; 4] = [
        Self::StepPulse,
        Self::GaussianPulse,
        Self::BipolarGaussian,
        Self::Sine,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::StepPulse => "Step Pulse",
            Self::GaussianPulse => "Gaussian Pulse",
            Self::BipolarGaussian => "Bipolar Gaussian",
            Self::Sine => "Continuous Sine",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExcitationConfig {
    pub kind: ExcitationKind,
    pub duration_steps: usize,
    pub center_step: f32,
    pub spread_steps: f32,
    pub period_steps: f32,
}

impl Default for ExcitationConfig {
    fn default() -> Self {
        Self::for_setup(SetupKind::Dipole)
    }
}

impl ExcitationConfig {
    pub fn for_setup(kind: SetupKind) -> Self {
        match kind {
            SetupKind::Dipole => Self {
                kind: ExcitationKind::StepPulse,
                duration_steps: 128,
                center_step: 24.0,
                spread_steps: 6.0,
                period_steps: 32.0,
            },
            SetupKind::SingleEndedPair | SetupKind::DifferentialPair => Self {
                kind: ExcitationKind::BipolarGaussian,
                duration_steps: 64,
                center_step: 24.0,
                spread_steps: 6.0,
                period_steps: 32.0,
            },
        }
    }

    /// Evaluates the normalized waveform scale factor at the given FDTD step index.
    pub fn sample(&self, step: usize) -> f32 {
        let t = step as f32;
        match self.kind {
            ExcitationKind::StepPulse => {
                if step < self.duration_steps { 1.0 } else { 0.0 }
            }
            ExcitationKind::GaussianPulse => {
                let spread = self.spread_steps.max(0.5);
                let arg = (t - self.center_step) / spread;
                (-0.5 * arg * arg).exp()
            }
            ExcitationKind::BipolarGaussian => {
                let spread = self.spread_steps.max(0.5);
                let arg = (t - self.center_step) / spread;
                // Peak magnitude normalized to 1.0 (occurs at |arg| = 1).
                let norm = std::f32::consts::E.sqrt();
                -norm * arg * (-0.5 * arg * arg).exp()
            }
            ExcitationKind::Sine => {
                let period = self.period_steps.max(2.0);
                (TAU * t / period).sin()
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SetupPreset {
    Dipole(DipoleConfig),
    SingleEndedPair(SingleEndedPairConfig),
    DifferentialPair(DifferentialPairConfig),
}

impl SetupPreset {
    pub fn kind(&self) -> SetupKind {
        match self {
            Self::Dipole(_) => SetupKind::Dipole,
            Self::SingleEndedPair(_) => SetupKind::SingleEndedPair,
            Self::DifferentialPair(_) => SetupKind::DifferentialPair,
        }
    }

    pub fn size(&self) -> Vector3<usize> {
        match self {
            Self::Dipole(c) => c.size,
            Self::SingleEndedPair(c) => c.size,
            Self::DifferentialPair(c) => c.size,
        }
    }

    pub fn pml(&self) -> &PmlConfig {
        match self {
            Self::Dipole(c) => &c.pml,
            Self::SingleEndedPair(c) => &c.pml,
            Self::DifferentialPair(c) => &c.pml,
        }
    }

    pub fn pml_mut(&mut self) -> &mut PmlConfig {
        match self {
            Self::Dipole(c) => &mut c.pml,
            Self::SingleEndedPair(c) => &mut c.pml,
            Self::DifferentialPair(c) => &mut c.pml,
        }
    }

    pub fn suggested_z_slice(&self) -> usize {
        match self {
            Self::Dipole(c) => c.size.z / 2,
            Self::SingleEndedPair(c) => {
                let sub = c.substrate_z_range();
                (sub.start + sub.end) / 2
            }
            Self::DifferentialPair(c) => {
                let sub = c.substrate_z_range();
                (sub.start + sub.end) / 2
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Dipole(c) => validate_dipole(c),
            Self::SingleEndedPair(c) => validate_single_ended(c),
            Self::DifferentialPair(c) => validate_differential(c),
        }
    }

    pub fn build(&self, device: wgpu::Device) -> Result<Setup, String> {
        self.validate()?;
        Ok(match self {
            Self::Dipole(c) => create_dipole(device, c),
            Self::SingleEndedPair(c) => create_single_ended_pair(device, c),
            Self::DifferentialPair(c) => create_differential_pair(device, c),
        })
    }
}

fn validate_common(size: Vector3<usize>, spacing: Vector3<f32>, pml: &PmlConfig) -> Result<(), String> {
    if size.x < 4 || size.y < 4 || size.z < 4 {
        return Err("Grid dimensions (Nx, Ny, Nz) must each be at least 4.".to_owned());
    }
    if !spacing.x.is_finite() || spacing.x <= 0.0
        || !spacing.y.is_finite() || spacing.y <= 0.0
        || !spacing.z.is_finite() || spacing.z <= 0.0
    {
        return Err("Cell spacing (dx, dy, dz) must be finite and > 0.".to_owned());
    }
    if pml.thickness.x.neg + pml.thickness.x.pos >= size.x {
        return Err("X CPML thickness must leave at least 1 interior cell.".to_owned());
    }
    if pml.thickness.y.neg + pml.thickness.y.pos >= size.y {
        return Err("Y CPML thickness must leave at least 1 interior cell.".to_owned());
    }
    if pml.thickness.z.neg + pml.thickness.z.pos >= size.z {
        return Err("Z CPML thickness must leave at least 1 interior cell.".to_owned());
    }
    if pml.kappa_max < 1.0 || !pml.kappa_max.is_finite() {
        return Err("CPML kappa_max must be >= 1.0.".to_owned());
    }
    if pml.epsilon_r_eff <= 0.0 || !pml.epsilon_r_eff.is_finite() {
        return Err("CPML epsilon_r_eff must be > 0.".to_owned());
    }
    Ok(())
}

fn validate_dipole(c: &DipoleConfig) -> Result<(), String> {
    validate_common(c.size, c.cell_spacing, &c.pml)?;
    if c.source_length == 0 {
        return Err("Dipole source length must be >= 1.".to_owned());
    }
    let axis_len = match c.source_direction {
        Axis3D::X => c.size.x,
        Axis3D::Y => c.size.y,
        Axis3D::Z => c.size.z,
    };
    if c.source_length > axis_len {
        return Err(format!(
            "Dipole source length ({}) exceeds {:?} grid size ({axis_len}).",
            c.source_length, c.source_direction
        ));
    }
    Ok(())
}

fn validate_single_ended(c: &SingleEndedPairConfig) -> Result<(), String> {
    validate_common(c.size, c.cell_spacing, &c.pml)?;
    if c.metal_thickness == 0 || c.substrate_thickness == 0 || c.trace_width == 0 {
        return Err("Metal thickness, substrate thickness, and trace width must be >= 1.".to_owned());
    }
    if c.substrate_epsilon_r < 1.0 || !c.substrate_epsilon_r.is_finite() {
        return Err("Substrate epsilon_r must be >= 1.0.".to_owned());
    }
    if c.conductor_sigma <= 0.0 || !c.conductor_sigma.is_finite() {
        return Err("Conductor sigma must be > 0.".to_owned());
    }
    if c.trace_width > c.size.y {
        return Err("Trace width exceeds Ny.".to_owned());
    }
    let trace_z = c.trace_z_range();
    let z_interior_end = c.size.z.saturating_sub(c.pml.thickness.z.pos);
    if trace_z.end > z_interior_end {
        return Err(format!(
            "Vertical stack ends at z={} but +z PML starts at z={z_interior_end}.",
            trace_z.end
        ));
    }
    let trace_y = c.trace_y_range();
    let y_interior_end = c.size.y.saturating_sub(c.pml.thickness.y.pos);
    if trace_y.start < c.pml.thickness.y.neg || trace_y.end > y_interior_end {
        return Err(format!(
            "Trace Y range ({}..{}) overlaps Y CPML ({}..{y_interior_end}).",
            trace_y.start, trace_y.end, c.pml.thickness.y.neg
        ));
    }
    let x_interior_end = c.size.x.saturating_sub(c.pml.thickness.x.pos);
    if c.port_x() >= x_interior_end {
        return Err(format!(
            "Launch port x={} must be < +x PML start ({x_interior_end}).",
            c.port_x()
        ));
    }
    Ok(())
}

fn validate_differential(c: &DifferentialPairConfig) -> Result<(), String> {
    validate_common(c.size, c.cell_spacing, &c.pml)?;
    if c.metal_thickness == 0 || c.substrate_thickness == 0 || c.trace_width == 0 {
        return Err("Metal thickness, substrate thickness, and trace width must be >= 1.".to_owned());
    }
    if c.trace_gap == 0 {
        return Err("Trace gap must be >= 1 cell so traces stay separated.".to_owned());
    }
    if c.substrate_epsilon_r < 1.0 || !c.substrate_epsilon_r.is_finite() {
        return Err("Substrate epsilon_r must be >= 1.0.".to_owned());
    }
    if c.conductor_sigma <= 0.0 || !c.conductor_sigma.is_finite() {
        return Err("Conductor sigma must be > 0.".to_owned());
    }
    let pair_span = 2 * c.trace_width + c.trace_gap;
    if pair_span > c.size.y {
        return Err(format!("Pair span ({pair_span}) exceeds Ny ({}).", c.size.y));
    }
    let trace_z = c.trace_z_range();
    let z_interior_end = c.size.z.saturating_sub(c.pml.thickness.z.pos);
    if trace_z.end > z_interior_end {
        return Err(format!(
            "Vertical stack ends at z={} but +z PML starts at z={z_interior_end}.",
            trace_z.end
        ));
    }
    let neg_y = c.neg_trace_y_range();
    let pos_y = c.pos_trace_y_range();
    let y_interior_end = c.size.y.saturating_sub(c.pml.thickness.y.pos);
    if neg_y.start < c.pml.thickness.y.neg || pos_y.end > y_interior_end {
        return Err(format!(
            "Differential pair Y span ({}..{}) overlaps Y CPML ({}..{y_interior_end}).",
            neg_y.start, pos_y.end, c.pml.thickness.y.neg
        ));
    }
    let x_interior_end = c.size.x.saturating_sub(c.pml.thickness.x.pos);
    if c.port_x() >= x_interior_end {
        return Err(format!(
            "Launch port x={} must be < +x PML start ({x_interior_end}).",
            c.port_x()
        ));
    }
    Ok(())
}

/// Editable draft state for all setup presets and their excitation waveforms.
pub struct SetupEditor {
    pub selected: SetupKind,
    pub dipole: DipoleConfig,
    pub single_ended: SingleEndedPairConfig,
    pub differential: DifferentialPairConfig,
    pub pml_enabled: bool,
    pub dipole_excitation: ExcitationConfig,
    pub single_ended_excitation: ExcitationConfig,
    pub differential_excitation: ExcitationConfig,
    active_preset: SetupPreset,
    active_excitation: ExcitationConfig,
}

impl SetupEditor {
    pub fn new(initial_preset: SetupPreset, initial_excitation: ExcitationConfig) -> Self {
        let selected = initial_preset.kind();
        let pml_enabled = initial_preset.pml().is_enabled();
        let mut editor = Self {
            selected,
            dipole: DipoleConfig::default(),
            single_ended: SingleEndedPairConfig::default(),
            differential: DifferentialPairConfig::default(),
            pml_enabled,
            dipole_excitation: ExcitationConfig::for_setup(SetupKind::Dipole),
            single_ended_excitation: ExcitationConfig::for_setup(SetupKind::SingleEndedPair),
            differential_excitation: ExcitationConfig::for_setup(SetupKind::DifferentialPair),
            active_preset: initial_preset.clone(),
            active_excitation: initial_excitation,
        };
        match initial_preset {
            SetupPreset::Dipole(c) => {
                editor.dipole = c;
                editor.dipole_excitation = initial_excitation;
            }
            SetupPreset::SingleEndedPair(c) => {
                editor.single_ended = c;
                editor.single_ended_excitation = initial_excitation;
            }
            SetupPreset::DifferentialPair(c) => {
                editor.differential = c;
                editor.differential_excitation = initial_excitation;
            }
        }
        editor
    }

    pub fn select_kind(&mut self, kind: SetupKind) {
        self.selected = kind;
    }

    pub fn current_preset(&self) -> SetupPreset {
        let mut preset = match self.selected {
            SetupKind::Dipole => SetupPreset::Dipole(self.dipole.clone()),
            SetupKind::SingleEndedPair => SetupPreset::SingleEndedPair(self.single_ended.clone()),
            SetupKind::DifferentialPair => SetupPreset::DifferentialPair(self.differential.clone()),
        };
        if !self.pml_enabled {
            *preset.pml_mut() = PmlConfig::disabled();
        }
        preset
    }

    pub fn current_excitation(&self) -> ExcitationConfig {
        match self.selected {
            SetupKind::Dipole => self.dipole_excitation,
            SetupKind::SingleEndedPair => self.single_ended_excitation,
            SetupKind::DifferentialPair => self.differential_excitation,
        }
    }

    pub fn active_preset(&self) -> &SetupPreset {
        &self.active_preset
    }

    pub fn is_dirty(&self) -> bool {
        self.current_preset() != self.active_preset
            || self.current_excitation() != self.active_excitation
    }

    pub fn mark_applied(&mut self, preset: SetupPreset, excitation: ExcitationConfig) {
        self.active_preset = preset;
        self.active_excitation = excitation;
    }

    pub fn reset_selected_defaults(&mut self) {
        self.pml_enabled = true;
        match self.selected {
            SetupKind::Dipole => {
                self.dipole = DipoleConfig::default();
                self.dipole_excitation = ExcitationConfig::for_setup(SetupKind::Dipole);
            }
            SetupKind::SingleEndedPair => {
                self.single_ended = SingleEndedPairConfig::default();
                self.single_ended_excitation = ExcitationConfig::for_setup(SetupKind::SingleEndedPair);
            }
            SetupKind::DifferentialPair => {
                self.differential = DifferentialPairConfig::default();
                self.differential_excitation = ExcitationConfig::for_setup(SetupKind::DifferentialPair);
            }
        }
    }

    /// Renders the setup configuration panel. Returns `Some((preset, excitation))`
    /// when the user clicks "Bake & Load".
    pub fn render(&mut self, ui: &mut egui::Ui) -> Option<(SetupPreset, ExcitationConfig)> {
        let mut apply_request = None;

        ui.heading("Setup Configuration");
        ui.horizontal(|ui| {
            ui.label("Preset");
            egui::ComboBox::from_id_salt("setup_editor:preset")
                .selected_text(self.selected.label())
                .show_ui(ui, |ui| {
                    for kind in SetupKind::ALL {
                        ui.selectable_value(&mut self.selected, kind, kind.label());
                    }
                });
        });
        ui.small(self.selected.description());
        ui.separator();

        egui::ScrollArea::vertical().show(ui, |ui| {
            match self.selected {
                SetupKind::Dipole => {
                    render_grid_controls(ui, "dipole", &mut self.dipole.size, &mut self.dipole.cell_spacing, false);
                    ui.separator();
                    ui.strong("Dipole Source");
                    egui::Grid::new("setup_editor:dipole_params").num_columns(2).show(ui, |ui| {
                        ui.label("Direction");
                        egui::ComboBox::from_id_salt("setup_editor:dipole_dir")
                            .selected_text(format!("{:?}", self.dipole.source_direction))
                            .show_ui(ui, |ui| {
                                for axis in Axis3D::ALL {
                                    ui.selectable_value(&mut self.dipole.source_direction, axis, format!("{axis:?}"));
                                }
                            });
                        ui.end_row();

                        ui.label("Length (cells)");
                        ui.add(egui::DragValue::new(&mut self.dipole.source_length).range(1..=512));
                        ui.end_row();

                        ui.label("Amplitude (A)");
                        ui.add(egui::DragValue::new(&mut self.dipole.source_amplitude).speed(0.05));
                        ui.end_row();
                    });
                    ui.separator();
                    render_excitation_controls(ui, "dipole", &mut self.dipole_excitation);
                    ui.separator();
                    render_pml_controls(ui, "dipole", &mut self.pml_enabled, &mut self.dipole.pml);
                }
                SetupKind::SingleEndedPair => {
                    render_grid_controls(ui, "single_ended", &mut self.single_ended.size, &mut self.single_ended.cell_spacing, true);
                    ui.separator();
                    ui.strong("Microstrip Geometry & Materials");
                    egui::Grid::new("setup_editor:single_ended_params").num_columns(2).show(ui, |ui| {
                        ui.label("Trace width (cells)");
                        ui.add(egui::DragValue::new(&mut self.single_ended.trace_width).range(1..=128));
                        ui.end_row();

                        ui.label("Substrate height");
                        ui.add(egui::DragValue::new(&mut self.single_ended.substrate_thickness).range(1..=64));
                        ui.end_row();

                        ui.label("Metal thickness");
                        ui.add(egui::DragValue::new(&mut self.single_ended.metal_thickness).range(1..=16));
                        ui.end_row();

                        ui.label("Bottom air cells");
                        ui.add(egui::DragValue::new(&mut self.single_ended.bottom_air_cells).range(0..=32));
                        ui.end_row();

                        ui.label("Port margin X");
                        ui.add(egui::DragValue::new(&mut self.single_ended.port_margin_x).range(1..=64));
                        ui.end_row();

                        ui.label("Substrate eps_r");
                        ui.add(egui::DragValue::new(&mut self.single_ended.substrate_epsilon_r).speed(0.1).range(1.0..=50.0));
                        ui.end_row();

                        ui.label("Conductor sigma");
                        ui.add(egui::DragValue::new(&mut self.single_ended.conductor_sigma).speed(1e5).range(1.0..=1e9));
                        ui.end_row();

                        ui.label("Port amplitude (A)");
                        ui.add(egui::DragValue::new(&mut self.single_ended.source_amplitude).speed(0.05));
                        ui.end_row();
                    });
                    ui.separator();
                    render_excitation_controls(ui, "single_ended", &mut self.single_ended_excitation);
                    ui.separator();
                    render_pml_controls(ui, "single_ended", &mut self.pml_enabled, &mut self.single_ended.pml);
                }
                SetupKind::DifferentialPair => {
                    render_grid_controls(ui, "diff", &mut self.differential.size, &mut self.differential.cell_spacing, true);
                    ui.separator();
                    ui.strong("Differential Pair Geometry & Materials");
                    egui::Grid::new("setup_editor:diff_params").num_columns(2).show(ui, |ui| {
                        ui.label("Trace width (cells)");
                        ui.add(egui::DragValue::new(&mut self.differential.trace_width).range(1..=128));
                        ui.end_row();

                        ui.label("Trace gap (cells)");
                        ui.add(egui::DragValue::new(&mut self.differential.trace_gap).range(1..=128));
                        ui.end_row();

                        ui.label("Substrate height");
                        ui.add(egui::DragValue::new(&mut self.differential.substrate_thickness).range(1..=64));
                        ui.end_row();

                        ui.label("Metal thickness");
                        ui.add(egui::DragValue::new(&mut self.differential.metal_thickness).range(1..=16));
                        ui.end_row();

                        ui.label("Bottom air cells");
                        ui.add(egui::DragValue::new(&mut self.differential.bottom_air_cells).range(0..=32));
                        ui.end_row();

                        ui.label("Port margin X");
                        ui.add(egui::DragValue::new(&mut self.differential.port_margin_x).range(1..=64));
                        ui.end_row();

                        ui.label("Substrate eps_r");
                        ui.add(egui::DragValue::new(&mut self.differential.substrate_epsilon_r).speed(0.1).range(1.0..=50.0));
                        ui.end_row();

                        ui.label("Conductor sigma");
                        ui.add(egui::DragValue::new(&mut self.differential.conductor_sigma).speed(1e5).range(1.0..=1e9));
                        ui.end_row();

                        ui.label("Port amplitude (A)");
                        ui.add(egui::DragValue::new(&mut self.differential.source_amplitude).speed(0.05));
                        ui.end_row();
                    });
                    ui.separator();
                    render_excitation_controls(ui, "diff", &mut self.differential_excitation);
                    ui.separator();
                    render_pml_controls(ui, "diff", &mut self.pml_enabled, &mut self.differential.pml);
                }
            }
        });

        ui.separator();
        let preset = self.current_preset();
        let validation = preset.validate();
        if let Err(err) = &validation {
            ui.colored_label(egui::Color32::RED, err);
        } else if self.is_dirty() {
            ui.colored_label(egui::Color32::from_rgb(200, 140, 0), "Unbaked changes ready to apply.");
        }

        ui.horizontal(|ui| {
            let can_apply = validation.is_ok();
            if ui.add_enabled(can_apply, egui::Button::new("Bake & Load")).clicked() {
                apply_request = Some((preset, self.current_excitation()));
            }
            if ui.button("Reset Defaults").clicked() {
                self.reset_selected_defaults();
            }
        });

        apply_request
    }
}

fn render_grid_controls(
    ui: &mut egui::Ui,
    id: &str,
    size: &mut Vector3<usize>,
    spacing: &mut Vector3<f32>,
    edit_in_mm: bool,
) {
    ui.strong("Grid");
    egui::Grid::new(format!("setup_editor:{id}:grid")).num_columns(2).show(ui, |ui| {
        ui.label("Size (Nx, Ny, Nz)");
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut size.x).range(8..=512).prefix("x:"));
            ui.add(egui::DragValue::new(&mut size.y).range(8..=512).prefix("y:"));
            ui.add(egui::DragValue::new(&mut size.z).range(8..=256).prefix("z:"));
        });
        ui.end_row();

        if edit_in_mm {
            ui.label("Spacing (mm)");
            ui.horizontal(|ui| {
                let mut dx_mm = spacing.x * 1e3;
                let mut dy_mm = spacing.y * 1e3;
                let mut dz_mm = spacing.z * 1e3;
                if ui.add(egui::DragValue::new(&mut dx_mm).speed(0.01).range(0.005..=100.0).prefix("x:")).changed() {
                    spacing.x = dx_mm * 1e-3;
                }
                if ui.add(egui::DragValue::new(&mut dy_mm).speed(0.01).range(0.005..=100.0).prefix("y:")).changed() {
                    spacing.y = dy_mm * 1e-3;
                }
                if ui.add(egui::DragValue::new(&mut dz_mm).speed(0.01).range(0.005..=100.0).prefix("z:")).changed() {
                    spacing.z = dz_mm * 1e-3;
                }
            });
        } else {
            ui.label("Spacing (m)");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut spacing.x).speed(0.05).range(1e-4..=100.0).prefix("x:"));
                ui.add(egui::DragValue::new(&mut spacing.y).speed(0.05).range(1e-4..=100.0).prefix("y:"));
                ui.add(egui::DragValue::new(&mut spacing.z).speed(0.05).range(1e-4..=100.0).prefix("z:"));
            });
        }
        ui.end_row();
    });
}

fn render_excitation_controls(ui: &mut egui::Ui, id: &str, excitation: &mut ExcitationConfig) {
    ui.strong("Source Waveform");
    egui::Grid::new(format!("setup_editor:{id}:excitation")).num_columns(2).show(ui, |ui| {
        ui.label("Waveform");
        egui::ComboBox::from_id_salt(format!("setup_editor:{id}:waveform"))
            .selected_text(excitation.kind.label())
            .show_ui(ui, |ui| {
                for kind in ExcitationKind::ALL {
                    ui.selectable_value(&mut excitation.kind, kind, kind.label());
                }
            });
        ui.end_row();

        match excitation.kind {
            ExcitationKind::StepPulse => {
                ui.label("Duration (steps)");
                ui.add(egui::DragValue::new(&mut excitation.duration_steps).range(1..=10000));
                ui.end_row();
            }
            ExcitationKind::GaussianPulse | ExcitationKind::BipolarGaussian => {
                ui.label("Center (step)");
                ui.add(egui::DragValue::new(&mut excitation.center_step).speed(0.5).range(1.0..=2000.0));
                ui.end_row();
                ui.label("Spread (steps)");
                ui.add(egui::DragValue::new(&mut excitation.spread_steps).speed(0.2).range(1.0..=500.0));
                ui.end_row();
            }
            ExcitationKind::Sine => {
                ui.label("Period (steps)");
                ui.add(egui::DragValue::new(&mut excitation.period_steps).speed(0.5).range(4.0..=2000.0));
                ui.end_row();
            }
        }
    });
}

fn render_pml_controls(ui: &mut egui::Ui, id: &str, enabled: &mut bool, pml: &mut PmlConfig) {
    ui.checkbox(enabled, "Enable CPML Absorbing Boundary");
    ui.add_enabled_ui(*enabled, |ui| {
        egui::CollapsingHeader::new("CPML Parameters")
            .id_salt(format!("setup_editor:{id}:cpml"))
            .default_open(false)
            .show(ui, |ui| {
                egui::Grid::new(format!("setup_editor:{id}:cpml_grid")).num_columns(2).show(ui, |ui| {
                    let mut px = pml.thickness.x.neg;
                    let mut py = pml.thickness.y.neg;
                    let mut pz = pml.thickness.z.neg;
                    ui.label("Thickness (cells)");
                    ui.horizontal(|ui| {
                        if ui.add(egui::DragValue::new(&mut px).range(0..=64).prefix("x:")).changed() {
                            pml.thickness.x = PmlFaceThickness::uniform(px);
                        }
                        if ui.add(egui::DragValue::new(&mut py).range(0..=64).prefix("y:")).changed() {
                            pml.thickness.y = PmlFaceThickness::uniform(py);
                        }
                        if ui.add(egui::DragValue::new(&mut pz).range(0..=64).prefix("z:")).changed() {
                            pml.thickness.z = PmlFaceThickness::uniform(pz);
                        }
                    });
                    ui.end_row();

                    ui.label("Order (m)");
                    ui.add(egui::DragValue::new(&mut pml.polynomial_order).speed(0.1).range(1.0..=6.0));
                    ui.end_row();

                    ui.label("kappa_max");
                    ui.add(egui::DragValue::new(&mut pml.kappa_max).speed(0.1).range(1.0..=20.0));
                    ui.end_row();

                    ui.label("alpha_factor");
                    ui.add(egui::DragValue::new(&mut pml.alpha_factor).speed(0.005).range(0.0..=1.0));
                    ui.end_row();

                    ui.label("sigma_factor");
                    ui.add(egui::DragValue::new(&mut pml.sigma_factor).speed(0.05).range(0.1..=5.0));
                    ui.end_row();

                    ui.label("eps_r_eff");
                    ui.add(egui::DragValue::new(&mut pml.epsilon_r_eff).speed(0.1).range(1.0..=50.0));
                    ui.end_row();
                });
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_presets_are_valid() {
        assert!(SetupPreset::Dipole(DipoleConfig::default()).validate().is_ok());
        assert!(SetupPreset::SingleEndedPair(SingleEndedPairConfig::default()).validate().is_ok());
        assert!(SetupPreset::DifferentialPair(DifferentialPairConfig::default()).validate().is_ok());
    }

    #[test]
    fn validation_catches_invalid_configs() {
        let mut dipole = DipoleConfig::default();
        dipole.source_length = dipole.size.z + 1;
        assert!(SetupPreset::Dipole(dipole).validate().is_err());

        let mut single = SingleEndedPairConfig::default();
        single.substrate_thickness = 100;
        assert!(SetupPreset::SingleEndedPair(single).validate().is_err());

        let mut diff = DifferentialPairConfig::default();
        diff.trace_gap = 0;
        assert!(SetupPreset::DifferentialPair(diff).validate().is_err());

        let mut bad_pml = DipoleConfig::default();
        bad_pml.pml = PmlConfig::uniform(16);
        assert!(SetupPreset::Dipole(bad_pml).validate().is_err());
    }

    #[test]
    fn excitation_waveforms_behave_as_expected() {
        let step = ExcitationConfig {
            kind: ExcitationKind::StepPulse,
            duration_steps: 10,
            ..Default::default()
        };
        assert_eq!(step.sample(0), 1.0);
        assert_eq!(step.sample(9), 1.0);
        assert_eq!(step.sample(10), 0.0);

        let gauss = ExcitationConfig {
            kind: ExcitationKind::GaussianPulse,
            center_step: 10.0,
            spread_steps: 3.0,
            ..Default::default()
        };
        assert!((gauss.sample(10) - 1.0).abs() < 1e-6);
        assert!(gauss.sample(0) < gauss.sample(10));

        let bipolar = ExcitationConfig {
            kind: ExcitationKind::BipolarGaussian,
            center_step: 10.0,
            spread_steps: 3.0,
            ..Default::default()
        };
        assert!(bipolar.sample(10).abs() < 1e-6);
        assert!(bipolar.sample(7) > 0.99);
        assert!(bipolar.sample(13) < -0.99);

        let sine = ExcitationConfig {
            kind: ExcitationKind::Sine,
            period_steps: 16.0,
            ..Default::default()
        };
        assert!(sine.sample(0).abs() < 1e-6);
        assert!((sine.sample(4) - 1.0).abs() < 1e-6);
    }
}
