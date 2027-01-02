//! The Calculator: the antenna with its sizes, and what 3D gave for it.

use antenna_3d::{AntennaConfig, AntennaDesign as _, AntennaResults, InvertedFShape, SlotFeed};
use design_runs::{Fit, RUN_3D};
use egui::{DragValue, Ui};
use pcb_stackup::LengthUnit;
use rf_math::C0_SI;
use phased_array_3d::{PhasedArrayConfig, PhasedArrayResults};
use visualiser_ui::{
    plot_panel::{PolarPlotState, polar_chart},
    ui::{
        self, ComparedColumn, ComparedRow, LengthSetting, Mesher3dFields, Palette, Tone,
        cells::{self, Cells, copper_loss_fields},
        icon_text, icons,
        layer_table::size_unit_picker,
    },
};

use crate::{
    AntennaPage, SingleRun, Tab,
    array::steering_ui,
    design::{
        ARM_SIZES, ARRAY_BOARD_SIZES, ARRAY_PATCH_SIZES, AntennaKind, INVERTED_F_BOARD_SIZES, MEANDER_SIZES, PATCH_BOARD_SIZES,
        PATCH_SIZES, SLOT_BOARD_SIZES, SLOT_FEED_SIZES, SLOT_LAYER_SIZES, SLOT_SIZES, Setup, Size, tuned_symbol,
    },
    drawing::Drawing,
    plots,
};

const GHZ: f64 = 1e9;
const NS: f64 = 1e-9;

/// Fields for `sizes` of `design`. While it is impossible, those that could make it possible again alone are outlined.
fn sizes_ui<C: Clone>(
    ui: &mut Ui,
    cells: &mut Cells,
    unit: LengthUnit,
    sizes: &[Size<C>],
    design: &mut C,
    first: &C,
    problem_of: impl Fn(&C) -> Option<String>,
) {
    let problem = problem_of(design);
    for size in sizes {
        let is_culprit = problem.is_some() && {
            let mut other = design.clone();
            *(size.of)(&mut other) = *(size.of)(&mut first.clone());
            problem_of(&other).is_none()
        };
        let shown = problem.as_deref().filter(|_| is_culprit);
        let help = shown.map_or(size.help.to_owned(), |why| format!("{}\n\n{why}", size.help));
        let name = cells.name(size.label);
        cells.setting(ui, (size.label, size.symbol), &help, |ui| {
            let range = size.range_m.0..=size.range_m.1;
            cells::length(ui, unit, shown, (size.of)(design), range, &name).on_hover_text(&help);
        });
    }
}

fn number_ui(ui: &mut Ui, cells: &mut Cells, label: (&str, &str), help: &str, field: DragValue<'_>) -> bool {
    let name = cells.name(label.0);
    cells.setting(ui, label, help, |ui| cells::number(ui, field, &name).on_hover_text(help).changed())
}

fn permittivity_ui(ui: &mut Ui, cells: &mut Cells, epsilon_r: &mut f64) {
    let help = "How much the board slows the waves. More makes the antenna resonate lower.";
    number_ui(ui, cells, ("Permittivity", "εr"), help, DragValue::new(epsilon_r).speed(0.01).range(1.0..=15.0).max_decimals(3));
}

fn loss_tangent_ui(ui: &mut Ui, cells: &mut Cells, loss_tangent: &mut f64) {
    let help = "How much of the field the board turns into heat. FR4 has about 0.02, and boards for high frequencies 0.001 to 0.004.";
    let field = DragValue::new(loss_tangent).speed(0.0005).range(0.0..=0.1).max_decimals(4);
    number_ui(ui, cells, ("Loss tangent", "tan δ"), help, field);
}

/// The port, the pulse and the time of a run. Not for an array, which is driven at one frequency.
fn signal_panel(ui: &mut Ui, z_ref_ohms: &mut f64, f_max_hz: &mut f64, run_duration_s: &mut f64) {
    ui::foldable_panel(ui, "antenna:signal", "Signal", false, |ui| {
        let cells = &mut Cells::new(ui, "signal");
        let help = "Of the source, and what S11 refers to.";
        number_ui(ui, cells, ("Port", ""), help, DragValue::new(z_ref_ohms).speed(0.5).range(5.0..=300.0).suffix(" Ω"));
        let help = "Of the pulse. The cells in the air follow from it, and it must be well above the resonance.";
        let mut ghz = *f_max_hz / GHZ;
        let field = DragValue::new(&mut ghz).speed(0.05).range(0.5..=60.0).max_decimals(2).suffix(" GHz");
        if number_ui(ui, cells, ("Max frequency", ""), help, field) {
            *f_max_hz = ghz * GHZ;
        }
        let help = "How long is simulated. If it is too short, the antenna still rings at the end, and its band looks wider \
                    than it is.";
        let mut ns = *run_duration_s / NS;
        let field = DragValue::new(&mut ns).speed(0.02).range(0.1..=100.0).max_decimals(2).suffix(" ns");
        if number_ui(ui, cells, ("Run time", ""), help, field) {
            *run_duration_s = ns * NS;
        }
    });
}

fn air<'a>(label: &'static str, value_m: &'a mut f64) -> LengthSetting<'a> {
    let help = "Air between the board and the absorbing layer. A single antenna gets at least a quarter of a wavelength.";
    LengthSetting { label, help, value_m, range_m: 1.0e-3..=60.0e-3 }
}

fn mesher_fields<'a>(
    resolution_m: &'a mut f64,
    (finest_m, coarsest_m): (f64, f64),
    domain: Vec<LengthSetting<'a>>,
    pml_cells: &'a mut usize,
) -> Mesher3dFields<'a> {
    Mesher3dFields {
        resolution_m,
        resolution_range_m: finest_m..=coarsest_m,
        presets_m: &[],
        min_z_step_m: None,
        f_max_hz: None,
        domain,
        pml_cells: std::slice::from_mut(pml_cells),
    }
}

/// "0.0 dB" for "-0.0 dB".
fn unsigned_zero(text: String) -> String {
    let is_zero = !text.chars().any(|c| ('1'..='9').contains(&c));
    if is_zero { text.trim_start_matches(['-', '+']).to_owned() } else { text }
}

/// One number of the results: its label, help and value.
type Reading = (&'static str, &'static str, Option<String>);

fn single_readings(config: &AntennaConfig, results: Option<&AntennaResults>) -> Vec<Reading> {
    let resonance = results.and_then(AntennaResults::resonance);
    let far_field = results.and_then(|r| r.far_field.as_ref());
    let at_target = results.and_then(|r| r.match_at(config.target_hz()));
    let band = resonance.and_then(|r| r.band_hz);
    let beam = |width: Option<f64>| width.map_or("all round".to_owned(), |deg| format!("{deg:.0}°"));
    vec![
        ("Resonance", "Where S11 is lowest", resonance.map(|r| format!("{:.3} GHz", r.freq_hz / GHZ))),
        (
            "From the target",
            "How far the resonance is above or below the target",
            resonance.map(|r| unsigned_zero(format!("{:+.1} %", 100.0 * (r.freq_hz / config.target_hz() - 1.0)))),
        ),
        ("S11 at the target", "The part of the signal that comes back. Below −10 dB is a good match", at_target.map(|(db, _)| format!("{db:.1} dB"))),
        ("Impedance there", "At the port: the resistance and the reactance", at_target.map(|(_, z)| {
            format!("{:.0} {} {:.0}j Ω", z.re, if z.im < 0.0 { '−' } else { '+' }, z.im.abs())
        })),
        (
            "Matched band",
            "Where S11 is below −10 dB, around the resonance",
            band.map(|(from, to)| format!("{:.2} – {:.2} GHz", from / GHZ, to / GHZ)),
        ),
        (
            "Efficiency",
            "The part of the power it takes in that it radiates. The board and the copper turn the rest into heat",
            far_field.map(|f| format!("{:.0} %", 100.0 * f.efficiency())),
        ),
        (
            "Gain",
            "How strong the best direction is: the directivity, less what the board and the copper turn into heat",
            far_field.map(|f| unsigned_zero(format!("{:.1} dBi", f.gain_dbi()))),
        ),
        ("Directivity", "How much stronger the best direction is than the average of all", far_field.map(|f| format!("{:.1} dBi", f.peak_dbi()))),
        ("Front to back", "How much stronger it radiates above the board than below", far_field.map(|f| unsigned_zero(format!("{:.1} dB", f.front_to_back_db())))),
        ("Beam width", "Where it is at most 3 dB below the best direction, in the XZ and the YZ plane", far_field.map(|f| {
            let [xz, yz] = f.beamwidths_deg();
            format!("{} × {}", beam(xz), beam(yz))
        })),
    ]
}

/// What was asked for, if it was, and what 3D gave.
type ArrayReading = (&'static str, &'static str, [Option<String>; 2]);

fn array_readings(config: &PhasedArrayConfig, results: Option<&PhasedArrayResults>) -> Vec<ArrayReading> {
    let degrees = |deg: f64| format!("{deg:.1}°");
    // Straight up, every azimuth is the same
    let leans = config.steer_theta_deg >= 8.0;
    let phi = results.filter(|_| leans).map(|r| if r.phi_peak_deg > 180.0 { r.phi_peak_deg - 360.0 } else { r.phi_peak_deg });
    vec![
        (
            "Elevation of the beam",
            "How far it leans away from straight up",
            [Some(degrees(config.steer_theta_deg)), results.map(|r| degrees(r.theta_peak_deg))],
        ),
        (
            "Azimuth of the beam",
            "Where it leans to, seen from above",
            [leans.then(|| degrees(config.steer_phi_deg)), phi.map(degrees)],
        ),
        ("Directivity", "How much stronger the best direction is than the average of all", [None, results.map(|r| format!("{:.1} dBi", r.d_max_dbi))]),
        ("Front to back", "How much stronger it radiates above the board than below", [None, results.map(|r| unsigned_zero(format!("{:.1} dB", r.front_to_back_db)))]),
    ]
}

fn facts_ui(ui: &mut Ui, rows: &[(&str, String)]) {
    for (label, value) in rows {
        egui::Sides::new().show(ui, |ui| ui.strong(*label), |ui| ui.label(value));
        ui.add_space(2.0);
    }
}

impl AntennaPage {
    pub(crate) fn calculator_ui(&mut self, ui: &mut Ui) {
        ui::Split::designer_left("antenna:antenna").default_size(440.0).show(ui, |ui| {
            let height = ui.available_height();
            ui::panel_stack(ui, "antenna:antenna_scroll", |ui| self.antenna_panel(ui, height));
        });
        ui::Split::designer_right("antenna:results").default_size(360.0).show(ui, |ui| self.results_ui(ui));
        ui::main_area(ui, |ui| {
            ui::panel_stack(ui, "antenna:params_scroll", |ui| self.parameter_panels(ui));
        });
    }

    /// The kind of antenna, and its drawing.
    fn antenna_panel(&mut self, ui: &mut Ui, height: f32) {
        let top = ui.cursor().top();
        ui::title_bar(ui, "Antenna", |ui| ui::numbers_button(ui, &mut self.show_numbers));
        ui::panel_body(ui, |ui| {
            let current = Setup::all().into_iter().find(|setup| setup.is_of(&self.design)).map_or("Your own", |setup| setup.name);
            let draw = |ui: &Ui, rect: egui::Rect, setup: &Setup| {
                if let Some(drawing) = Drawing::of(&setup.design) {
                    drawing.thumbnail(ui, rect);
                }
            };
            if let Some(setup) = self.picker.show(ui, "antenna:setups", current, Setup::all, |setup| setup.name, draw) {
                setup.apply_to(&mut self.design);
            }
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for kind in AntennaKind::ALL {
                    ui.selectable_value(&mut self.design.kind, kind, kind.name()).on_hover_text(kind.about());
                }
            });
            ui.add_space(6.0);
            // An impossible one keeps the last drawing
            if let Some(drawing) = Drawing::of(&self.design) {
                self.drawing = Some(drawing);
            }
            let room = (height - (ui.cursor().top() - top) - 12.0).clamp(240.0, 560.0);
            match self.drawing.as_ref().filter(|drawing| drawing.kind == self.design.kind) {
                // As of the last frame: the fields come after the drawing
                Some(drawing) => drawing.ui(ui, room, self.unit, self.show_numbers, self.marked.as_deref()),
                None => drop(ui.weak("There is no drawing of an antenna that can't be made.")),
            }
        });
    }

    fn parameter_panels(&mut self, ui: &mut Ui) {
        self.marked = None;
        match self.design.kind {
            AntennaKind::Patch => self.patch_panels(ui),
            AntennaKind::InvertedF => self.inverted_f_panels(ui),
            AntennaKind::Slot => self.slot_panels(ui),
            AntennaKind::Array => self.array_panels(ui),
        }
    }

    /// Takes the field in use from a panel.
    fn mark(&mut self, mut cells: Cells, ui: &mut Ui) {
        cells.finish(ui);
        if let Some(symbol) = cells.marked() {
            self.marked = Some(symbol.to_owned());
        }
    }

    /// A panel of sizes. The first one of the page has the choice of their unit.
    fn sizes_panel(&mut self, ui: &mut Ui, title: &str, is_first: bool, add: impl FnOnce(&mut Self, &mut Ui) -> Cells) {
        ui::title_bar(ui, title, |ui| {
            if is_first {
                size_unit_picker(ui, &mut self.unit);
            }
        });
        ui::panel_body(ui, |ui| {
            let cells = add(self, ui);
            self.mark(cells, ui);
        });
    }

    fn patch_panels(&mut self, ui: &mut Ui) {
        let first = antenna_3d::PatchConfig::rogers_10ghz();
        let problem = |c: &antenna_3d::PatchConfig| c.validate().err();
        self.sizes_panel(ui, "Patch", true, |page, ui| {
            let mut cells = Cells::new(ui, "patch");
            sizes_ui(ui, &mut cells, page.unit, PATCH_SIZES, &mut page.design.patch, &first, problem);
            cells
        });
        self.sizes_panel(ui, "Board", false, |page, ui| {
            let mut cells = Cells::new(ui, "board");
            permittivity_ui(ui, &mut cells, &mut page.design.patch.epsilon_r);
            loss_tangent_ui(ui, &mut cells, &mut page.design.patch.loss_tangent);
            sizes_ui(ui, &mut cells, page.unit, PATCH_BOARD_SIZES, &mut page.design.patch, &first, problem);
            cells.end_row();
            copper_loss_fields(ui, &mut cells, &mut page.design.patch.copper_roughness_m);
            cells
        });
        let config = &mut self.design.patch;
        signal_panel(ui, &mut config.z_ref_ohms, &mut config.f_max_hz, &mut config.run_duration_s);
        self.mesher_panel(ui);
    }

    fn inverted_f_panels(&mut self, ui: &mut Ui) {
        let first = antenna_3d::InvertedFConfig::bluetooth();
        let problem = |c: &antenna_3d::InvertedFConfig| c.validate().err();
        self.sizes_panel(ui, "Inverted-F", true, |page, ui| {
            let mut cells = Cells::new(ui, "antenna");
            // Each shape as it is now, or else as it was before another one was picked
            let mut picked = page.design.inverted_f.shape;
            let (straight, meandered) = match picked {
                InvertedFShape::Straight(arm) => (arm, page.design.meandered_arm),
                InvertedFShape::Meandered(arm) => (page.design.straight_arm, arm),
                InvertedFShape::TiSwru120 => (page.design.straight_arm, page.design.meandered_arm),
            };
            let options = [
                (InvertedFShape::Straight(straight), "Straight".to_owned()),
                (InvertedFShape::Meandered(meandered), "Meandered".to_owned()),
                (InvertedFShape::TiSwru120, "SWRU120".to_owned()),
            ];
            let help = "A straight arm, or a folded one that takes less of the board. SWRU120 is the one for 2.4 GHz that \
                        Texas Instruments published, whose sizes are fixed.";
            if cells.choice(ui, "Shape", help, &mut picked, &options) {
                page.design.set_shape(picked);
            }
            let config = page.design.inverted_f.clone();
            let problem = |shape| antenna_3d::InvertedFConfig { shape, ..config.clone() }.validate().err();
            match &mut page.design.inverted_f.shape {
                InvertedFShape::Straight(arm) => {
                    cells.end_row();
                    let first = antenna_3d::StraightArm::bluetooth();
                    sizes_ui(ui, &mut cells, page.unit, ARM_SIZES, arm, &first, |arm| problem(InvertedFShape::Straight(*arm)));
                }
                InvertedFShape::Meandered(arm) => {
                    let help = "How often the arm goes down and up again. More folds make it longer, so it resonates lower.";
                    let field = DragValue::new(&mut arm.folds).speed(0.05).range(1..=antenna_3d::MAX_FOLDS);
                    number_ui(ui, &mut cells, ("Folds", "N"), help, field);
                    cells.end_row();
                    let first = antenna_3d::MeanderedArm::bluetooth();
                    sizes_ui(ui, &mut cells, page.unit, MEANDER_SIZES, arm, &first, |arm| problem(InvertedFShape::Meandered(*arm)));
                }
                InvertedFShape::TiSwru120 => {}
            }
            cells
        });
        self.sizes_panel(ui, "Board", false, |page, ui| {
            let mut cells = Cells::new(ui, "board");
            permittivity_ui(ui, &mut cells, &mut page.design.inverted_f.epsilon_r);
            loss_tangent_ui(ui, &mut cells, &mut page.design.inverted_f.loss_tangent);
            sizes_ui(ui, &mut cells, page.unit, INVERTED_F_BOARD_SIZES, &mut page.design.inverted_f, &first, problem);
            cells.end_row();
            copper_loss_fields(ui, &mut cells, &mut page.design.inverted_f.copper_roughness_m);
            cells
        });
        let config = &mut self.design.inverted_f;
        signal_panel(ui, &mut config.z_ref_ohms, &mut config.f_max_hz, &mut config.run_duration_s);
        self.mesher_panel(ui);
    }

    fn slot_panels(&mut self, ui: &mut Ui) {
        let first = antenna_3d::SlotConfig::bluetooth();
        let first_line = antenna_3d::SlotMicrostrip::bluetooth();
        let problem = |c: &antenna_3d::SlotConfig| c.validate().err();
        let problem_of_line = |slot: &antenna_3d::SlotConfig| {
            let slot = slot.clone();
            move |line: &antenna_3d::SlotMicrostrip| {
                antenna_3d::SlotConfig { feed: SlotFeed::Microstrip(*line), ..slot.clone() }.validate().err()
            }
        };
        self.sizes_panel(ui, "Slot", true, |page, ui| {
            let mut cells = Cells::new(ui, "slot");
            let slot = &mut page.design.slot;
            sizes_ui(ui, &mut cells, page.unit, SLOT_SIZES, slot, &first, problem);
            let problem = problem_of_line(slot);
            if let SlotFeed::Microstrip(line) = &mut slot.feed {
                sizes_ui(ui, &mut cells, page.unit, SLOT_FEED_SIZES, line, &first_line, problem);
            }
            cells
        });
        self.sizes_panel(ui, "Board", false, |page, ui| {
            let mut cells = Cells::new(ui, "board");
            let slot = &mut page.design.slot;
            let problem_of_line = problem_of_line(slot);
            if let SlotFeed::Microstrip(line) = &mut slot.feed {
                permittivity_ui(ui, &mut cells, &mut line.epsilon_r);
                loss_tangent_ui(ui, &mut cells, &mut line.loss_tangent);
                sizes_ui(ui, &mut cells, page.unit, SLOT_LAYER_SIZES, line, &first_line, problem_of_line);
            }
            sizes_ui(ui, &mut cells, page.unit, SLOT_BOARD_SIZES, slot, &first, problem);
            cells.end_row();
            copper_loss_fields(ui, &mut cells, &mut slot.copper_roughness_m);
            cells
        });
        let config = &mut self.design.slot;
        signal_panel(ui, &mut config.z_ref_ohms, &mut config.f_max_hz, &mut config.run_duration_s);
        self.mesher_panel(ui);
    }

    fn array_panels(&mut self, ui: &mut Ui) {
        let first = PhasedArrayConfig::broadside_4x4();
        let problem = |c: &PhasedArrayConfig| c.validate().err();
        ui::panel(ui, "Beam steering", |ui| steering_ui(ui, &mut self.design.array));
        self.sizes_panel(ui, "Patches", true, |page, ui| {
            let mut cells = Cells::new(ui, "patches");
            let array = &mut page.design.array;
            let help = "How many patches there are side by side along x. More make the beam narrower.";
            number_ui(ui, &mut cells, ("Along x", "Nx"), help, DragValue::new(&mut array.nx_elements).speed(0.05).range(1..=6));
            let help = "How many patches there are side by side along y.";
            number_ui(ui, &mut cells, ("Along y", "Ny"), help, DragValue::new(&mut array.ny_elements).speed(0.05).range(1..=6));
            let help = "From patch to patch, in wavelengths in air. Much more than 0.5 λ makes more than one beam.";
            let field = DragValue::new(&mut array.spacing_wavelengths).speed(0.005).range(0.2..=1.5).max_decimals(3).suffix(" λ");
            number_ui(ui, &mut cells, ("Spacing", "d"), help, field);
            sizes_ui(ui, &mut cells, page.unit, ARRAY_PATCH_SIZES, &mut page.design.array, &first, problem);
            cells
        });
        self.sizes_panel(ui, "Board", false, |page, ui| {
            let mut cells = Cells::new(ui, "board");
            permittivity_ui(ui, &mut cells, &mut page.design.array.epsilon_r);
            sizes_ui(ui, &mut cells, page.unit, ARRAY_BOARD_SIZES, &mut page.design.array, &first, problem);
            cells
        });
        self.mesher_panel(ui);
    }

    fn mesher_panel(&mut self, ui: &mut Ui) {
        let unit = self.unit;
        ui::foldable_panel(ui, "antenna:mesher", "3D Mesher", false, |ui| {
            let fields = match self.design.kind {
                AntennaKind::Patch => {
                    let c = &mut self.design.patch;
                    let domain = vec![
                        air("Air at the sides", &mut c.air_side_m),
                        air("Air above", &mut c.air_above_m),
                        air("Air below", &mut c.air_below_m),
                    ];
                    mesher_fields(&mut c.resolution_m, (0.1e-3, 2.0e-3), domain, &mut c.pml_cells)
                }
                AntennaKind::InvertedF => {
                    let c = &mut self.design.inverted_f;
                    let edge = LengthSetting {
                        label: "Cell at edges",
                        help: "Cells that hold an edge of the copper. They set the time step, so smaller is slower.",
                        value_m: &mut c.edge_cell_m,
                        range_m: 0.05e-3..=1.0e-3,
                    };
                    mesher_fields(&mut c.resolution_m, (0.2e-3, 3.0e-3), vec![edge], &mut c.pml_cells)
                }
                AntennaKind::Slot => {
                    let c = &mut self.design.slot;
                    mesher_fields(&mut c.resolution_m, (0.2e-3, 3.0e-3), Vec::new(), &mut c.pml_cells)
                }
                AntennaKind::Array => {
                    let c = &mut self.design.array;
                    let domain = vec![
                        air("Air at the sides", &mut c.air_side_m),
                        air("Air above", &mut c.air_above_m),
                        air("Air below", &mut c.air_below_m),
                    ];
                    mesher_fields(&mut c.resolution_m, (0.5e-3, 1.5e-3), domain, &mut c.pml_cells)
                }
            };
            ui::mesher_3d_form(ui, unit, fields, None);
            if let Some(profile_runs) = self.profile_runs_mut() {
                ui.add_space(4.0);
                ui.separator();
                let help = "Records how long each part of a run takes, for the Profiler tab.";
                ui::setting_row(ui, "Profile runs", help, |ui| ui::checkbox(ui, profile_runs, ""));
            }
        });
    }

    /// The numbers and their plot come first, so that only the facts below them need scrolling in a low window.
    fn results_ui(&mut self, ui: &mut Ui) {
        let column_height = ui.available_height();
        ui::panel_stack(ui, "antenna:results_scroll", |ui| {
            let top = ui.cursor().top();
            ui::title_bar(ui, "Results", |ui| {
                let (tone, text) = self.status().chip();
                ui::tone_chip(ui, tone, text);
            });
            ui::panel_body(ui, |ui| self.numbers_ui(ui));
            let room = column_height - (ui.cursor().top() - top);
            self.small_plot_ui(ui, room);
            ui::panel(ui, "Facts", |ui| self.facts_ui(ui));
        });
    }

    fn numbers_ui(&mut self, ui: &mut Ui) {
        let (label, help) = match self.design.kind {
            AntennaKind::Array => ("Frequency", "The one that all patches are driven at"),
            AntennaKind::InvertedF | AntennaKind::Slot => {
                ("Target frequency", "What the antenna is for. The highest frequency and the run time follow it")
            }
            AntennaKind::Patch => ("Target frequency", "What the antenna is for. Changing it needs no new run"),
        };
        let mut ghz = self.design.target_hz() / GHZ;
        let field = DragValue::new(&mut ghz).speed(0.01).range(0.3..=40.0).max_decimals(3).suffix(" GHz");
        if ui::number_row(ui, label, help, false, field).changed() {
            self.design.set_target_hz(ghz * GHZ);
        }
        ui.add_space(8.0);
        self.table_ui(ui);

        let fit = self.fit();
        if fit == Fit::Outdated
            && let Some(changes) = self.changes_since_3d()
        {
            ui.add_space(4.0);
            ui.colored_label(Tone::Warn.in_ui(ui), format!("3D is of the design before: {changes}"));
        }
        if let Some((tone, text)) = self.tuned_text() {
            ui.add_space(4.0);
            ui.colored_label(tone.in_ui(ui), text);
        }
        let was_too_short = self.single_run().is_some_and(|run| run.results.was_long_enough() == Some(false));
        if was_too_short && fit == Fit::Current {
            ui.add_space(4.0);
            let text = "The antenna still rang at the end of the run, so its band is narrower than it says here, and its \
                        efficiency higher.";
            ui.colored_label(Tone::Warn.in_ui(ui), icon_text(icons::ICON_WARNING, text));
            if ui.button("Double the run time").on_hover_text("For the next run").clicked() {
                self.design.double_run_time();
            }
        }
        let validation = self.design.validate();
        for why in [validation.as_ref().err().map(String::as_str), self.error_3d()].into_iter().flatten() {
            ui.add_space(4.0);
            ui.colored_label(Tone::Fail.in_ui(ui), why);
        }
        ui.add_space(8.0);
        self.run_buttons_ui(ui, &validation);
    }

    /// How the last tuning ended, until the next edit.
    fn tuned_text(&self) -> Option<(Tone, String)> {
        let outcome = self.tuner.outcome().filter(|outcome| AntennaKind::of(&outcome.config) == self.design.kind)?;
        let found = match &outcome.found {
            Err(why) => return Some((Tone::Fail, format!("The length couldn't be tuned: {why}"))),
            Ok(found) => found,
        };
        let (from, to) = (self.unit.format(found.from_m), self.unit.format(found.to_m));
        let symbol = tuned_symbol(&outcome.config);
        let change = if from == to { format!("{symbol} stays at {to}") } else { format!("{symbol} {from} → {to}") };
        let resonance = format!("{:.3} GHz", found.resonance_hz / GHZ);
        if found.is_reached {
            let runs = if found.runs == 1 { "1 run".to_owned() } else { format!("{} runs", found.runs) };
            return Some((Tone::Pass, format!("{change}: it resonates at {resonance}, after {runs}")));
        }
        let target = format!("{:.3} GHz", outcome.config.target_hz() / GHZ);
        let why = if found.is_out_of_reach {
            format!("The other sizes leave no room for a length that reaches {target}")
        } else {
            format!("This is the closest to {target} that was found")
        };
        Some((Tone::Warn, format!("{change}: it resonates at {resonance}. {why}")))
    }

    /// The button that changes the length for the target.
    fn tune_button_ui(&mut self, ui: &mut Ui, validation: &Result<(), String>) {
        let Some(config) = self.design.single() else { return };
        let cannot = match validation {
            Err(why) => Some(why.as_str()),
            Ok(()) if config.length_m().is_none() => Some("The sizes of this antenna are given. Pick another shape to tune it"),
            Ok(()) => None,
        };
        let what = match tuned_symbol(&config) {
            "L" => "length L".to_owned(),
            symbol => format!("length of the arm, by the depth {symbol} of its folds,"),
        };
        let help = format!(
            "Change the {what} until the antenna resonates at the target. All other sizes stay. It takes a few runs in 3D, and \
             an edit ends it."
        );
        let mut response = ui.add_enabled(cannot.is_none(), egui::Button::new("Tune length")).on_hover_text(help);
        if let Some(why) = cannot {
            response = response.on_disabled_hover_text(why);
        }
        if response.clicked() {
            self.tune();
            ui.ctx().request_repaint();
        }
    }

    fn table_ui(&self, ui: &mut Ui) {
        let color = ui::series(0, ui.visuals().dark_mode);
        let help = "A simulation of the fields. It only runs when you start it";
        if self.design.kind == AntennaKind::Array {
            let (config, results) = self.shown_array();
            // What is asked for is of the design, and the same as what is simulated, as steering needs no new run
            let columns = [
                ComparedColumn { title: "Asked", help: "What the beam is steered to", color: Palette::of_ui(ui).text, is_current: true },
                ComparedColumn { title: "3D", help, color, is_current: self.fit() != Fit::Outdated || self.is_going() },
            ];
            let rows = array_readings(config, results).into_iter().map(|(label, help, cells)| {
                // Nothing was asked for, so there is nothing to miss
                let [asked, simulated] = cells;
                ComparedRow { label: label.to_owned(), help, cells: vec![Some(asked.unwrap_or_default()), simulated] }
            });
            return ui::comparison_table(ui, 76.0, &columns, &rows.collect::<Vec<_>>());
        }
        let run = self.single_run();
        let Some(design) = self.design.single() else { return };
        let columns = [ComparedColumn { title: "3D", help, color, is_current: run.as_ref().is_none_or(|run| run.is_current) }];
        let rows = single_readings(&design, run.map(|run| run.results)).into_iter().map(|(label, help, value)| {
            ComparedRow { label: label.to_owned(), help, cells: vec![value] }
        });
        ui::comparison_table(ui, 112.0, &columns, &rows.collect::<Vec<_>>());
    }

    /// S11, or the elevation of an array.
    fn small_plot_ui(&mut self, ui: &mut Ui, room: f32) {
        let height = (room - 48.0).clamp(170.0, 300.0);
        let context = self.plot_context();
        let mut is_clicked = false;
        let mut title = |ui: &mut Ui, title: &str| is_clicked = ui::title_bar(ui, title, |ui| ui.button("Full plots").clicked());
        if self.design.kind == AntennaKind::Array {
            let (config, results) = self.shown_array();
            let [elevation, _] = plots::array_patterns(config, results);
            title(ui, "Elevation");
            ui::panel_body(ui, |ui| {
                let size = egui::vec2(ui.available_width(), height);
                ui.allocate_ui(size, |ui| polar_chart(ui, &elevation, &context, &PolarPlotState::default()));
            });
        } else if let Some(SingleRun { config, results, is_current }) = self.single_run() {
            title(ui, "S11");
            let pal = Palette::of_ui(ui);
            let color = if is_current { ui::series(0, ui.visuals().dark_mode) } else { pal.text_muted };
            ui::panel_body(ui, |ui| {
                plots::marked_plot_ui(ui, "antenna:small_s11", &plots::s11(&config, results), height, |_| color, &context);
            });
        }
        if is_clicked {
            self.show(Tab::Measurements);
        }
    }

    fn facts_ui(&self, ui: &mut Ui) {
        let (unit, design) = (self.unit, &self.design);
        match design.kind {
            AntennaKind::Patch => {
                let (length, width) = design.patch.ground_size_m();
                facts_ui(ui, &[
                    ("Resonance by formula", format!("{:.2} GHz", design.patch.estimated_resonance_hz() / GHZ)),
                    ("Efficiency by formula", format!("{:.0} %", 100.0 * design.patch.estimated_efficiency())),
                    ("Feed line by formula", format!("{:.1} Ω", design.patch.feed_z0_ohms())),
                    ("Board", format!("{} × {}", unit.format(length), unit.format(width))),
                ]);
            }
            AntennaKind::InvertedF => {
                let config = &design.inverted_f;
                facts_ui(ui, &[
                    ("Quarter of a wavelength", unit.format(0.25 * C0_SI / config.target_hz)),
                    ("Arm and height", unit.format(config.shape.arm_length_m() + config.shape.height_m())),
                    ("Board", format!("{} × {}", unit.format(config.board_width_m), unit.format(config.board_length_m()))),
                ]);
            }
            AntennaKind::Slot => {
                let (length, width) = design.slot.ground_size_m();
                let mut rows = vec![("Half a wavelength in air", unit.format(0.5 * C0_SI / design.slot.target_hz))];
                if let SlotFeed::Microstrip(line) = &design.slot.feed
                    && let Ok(feed) = line.feed_line()
                {
                    let quarter_m = 0.25 * feed.phase_velocity_m_s / design.slot.target_hz;
                    rows.push(("Quarter of one on the feed", unit.format(quarter_m)));
                    rows.push(("Feed line by formula", format!("{:.1} Ω", feed.z0_ohms)));
                }
                rows.push(("Board", format!("{} × {}", unit.format(length), unit.format(width))));
                facts_ui(ui, &rows);
            }
            AntennaKind::Array => {
                let (length, width) = design.array.ground_size_m();
                facts_ui(ui, &[
                    ("Wavelength in air", unit.format(C0_SI / design.array.freq_hz)),
                    ("Spacing", unit.format(design.array.spacing_m())),
                    ("Board", format!("{} × {}", unit.format(length), unit.format(width))),
                ]);
            }
        }
    }

    fn run_buttons_ui(&mut self, ui: &mut Ui, validation: &Result<(), String>) {
        let (going, fit) = (self.going_3d(), self.fit());
        let is_paused = going.is_some_and(|going| going.is_paused);
        let is_tuning = going.is_some_and(|going| going.is_optimiser);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
            if going.is_some() && ui::cancel_button(ui, if is_tuning { "Cancel tuning" } else { "Cancel 3D" }).clicked() {
                self.cancel_3d();
            }
            if going.is_none() || is_paused {
                let label = if is_paused && is_tuning { "Continue" } else if is_paused { "Continue 3D" } else { RUN_3D };
                let button = ui::filled_button(icon_text(icons::ICON_PLAY_ARROW, label));
                let help = "Simulate the design as it is now in 3D. It goes on while you look at other tabs.";
                let mut response = ui.add_enabled(validation.is_ok(), button).on_hover_text(help);
                if let Err(why) = validation {
                    response = response.on_disabled_hover_text(why);
                }
                if response.clicked() {
                    self.run_3d();
                    ui.ctx().request_repaint();
                }
            }
            if going.is_none() {
                self.tune_button_ui(ui, validation);
            }
            if fit == Fit::Outdated && going.is_none() {
                let hover = "Go back to the design that the 3D results are of";
                if ui.button("Restore design").on_hover_text(hover).clicked() {
                    self.restore_design();
                }
            }
        });
    }
}
