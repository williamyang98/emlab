//! Hatched planes: where their openings are, and how the hatch lines up with the ports.
//!
//! A port measures the voltage from the plane right below the middle of a trace, so there has to be copper. The hatch
//! slides along the line until a bar passes below the middle of the trace at the first port. The second port is where
//! that happens again after some whole periods, seen from the other side: the hatch between the ports is then the same
//! from both ends, which [`symmetric_section`](rf_math::TwoPortNetworkResult::as_symmetric_section) needs.
//!
//! @design(solver/transmission_line#hatched-planes-in-3d)

use design_preview::HoleGrid;
use ec_fdtd_3d::{ContinuousScene, Material, Shape, scene::Profile2d};
use gpu_common::primitives::Axis3D;
use line_design::{HatchAngle, PlaneHatch};
use rf_math::C0_SI;

use crate::{Line3d, RunSettings};

/// What the labels of the openings start with.
pub(crate) const OPENING_LABEL: &str = "hatch_opening";
/// The least of a hatch before the first port and after the second one, in periods. It is solid at the ends of the
/// board, as the absorbing layers continue what is there.
const PERIODS_AT_ENDS: f64 = 1.5;
/// The least between the ports, in periods.
const PERIODS_BETWEEN_PORTS: f64 = 1.5;
/// Solid copper at both ends of the line, in cells.
const SOLID_CELLS: f64 = 4.0;
/// Hatch beside the outermost trace, in pitches. The return current goes around the openings that are closest.
const PITCHES_BESIDE: f64 = 2.0;
/// Air outside of a hatched plane, in pitches. The field comes through the openings.
const PITCHES_OF_AIR: f64 = 1.5;
/// Cells across a bar or a gap, whichever is smaller.
const CELLS_ACROSS: f64 = 5.0;
/// Periods in the wavelength at the highest frequency that the results are of. A hatch only acts as a uniform plane
/// while it is much finer than the wave.
const PERIODS_PER_WAVELENGTH: f64 = 8.0;

/// The hatch of a line along it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Along {
    period_m: f64,
    pitch_m: f64,
    /// From a crossing of bars in the row beside the trace to where a bar passes below the trace. At most half a
    /// period.
    bar_from_crossing_m: f64,
}

impl Line3d {
    fn along_hatch(&self) -> Option<Along> {
        let any = self.hatch_below.or(self.hatch_above)?;
        let period_m = any.period_m();
        // The voltage is measured from the plane below. In a solid one, there is copper everywhere
        let bar_from_crossing_m = match self.hatch_below {
            Some(hatch) if hatch.angle == HatchAngle::Diagonal => {
                let to_side = match self.topology {
                    crate::LineTopology::SingleEnded { .. } => 0.0,
                    crate::LineTopology::DifferentialPair { width_m, gap_m } => 0.5 * (width_m + gap_m),
                };
                // Bars go as far along as across. They pass below both traces of a pair in the same place, as it is
                // centred
                let across = (hatch.shift_m + to_side).rem_euclid(period_m);
                across.min(period_m - across)
            }
            // The bars across the line pass below all of it
            _ => 0.0,
        };
        Some(Along { period_m, pitch_m: any.pitch_m(), bar_from_crossing_m })
    }

    /// Gives a hatched line the room, the frequencies and the ports that it needs. `run` is for solid planes, and what
    /// is set by hand stays, except that the distance of the ports goes up to the next one that fits the hatch.
    pub(crate) fn fit_run_to_hatch(&self, run: &mut RunSettings) {
        let Some(along) = self.along_hatch().filter(|along| along.period_m.is_finite() && along.pitch_m > 0.0) else {
            return;
        };
        let set = &self.settings_3d;
        let solid_m = SOLID_CELLS * set.resolution_m;
        let ends_m = PERIODS_AT_ENDS * along.period_m + solid_m;
        let guard_m = self.coplanar_guard.map_or(0.0, |guard| guard.gap_m + guard.guard_width_m.unwrap_or(0.0));
        let air_m = PITCHES_OF_AIR * along.pitch_m;
        let at_least = |value: &mut f64, own: Option<f64>, least: f64| {
            if own.is_none() {
                *value = value.max(least);
            }
        };
        at_least(&mut run.port1_from_launch_m, set.port1_from_launch_m, ends_m);
        at_least(&mut run.board_past_port2_m, set.board_past_port2_m, ends_m);
        at_least(&mut run.side_margin_m, set.side_margin_m, PITCHES_BESIDE * along.pitch_m - guard_m);
        if self.hatch_below.is_some() {
            at_least(&mut run.air_below_m, set.air_below_m, air_m);
        }
        if self.hatch_above.is_some() {
            at_least(&mut run.air_above_m, set.air_above_m, air_m);
        }
        if set.f_max_hz.is_none() {
            // The pulse has more than the results are of, so that it stays short
            run.f_max_hz = run.f_max_hz.min(3.0 * self.uniform_up_to_hz(along.period_m));
        }
        let beside = 2.0 * along.bar_from_crossing_m;
        let least = run.port_separation_m.max(PERIODS_BETWEEN_PORTS * along.period_m);
        let periods = ((least + beside) / along.period_m - 1e-6).ceil();
        run.port_separation_m = periods * along.period_m - beside;
    }

    fn uniform_up_to_hz(&self, period_m: f64) -> f64 {
        let er = f64::from(self.stackup.max_epsilon_r()).max(1.0);
        C0_SI / (PERIODS_PER_WAVELENGTH * period_m * er.sqrt())
    }

    /// The frequencies that the results of a hatched line are of: where the hatch is much finer than the wave, and the
    /// ports are less than half a wavelength apart. `None` for solid planes.
    pub fn hatch_band_hz(&self) -> Option<(f64, f64)> {
        let (along, run) = (self.along_hatch()?, self.run_settings());
        let er = f64::from(self.stackup.max_epsilon_r()).max(1.0);
        let half_wave_hz = C0_SI / (2.0 * run.port_separation_m * er.sqrt());
        let high = self.uniform_up_to_hz(along.period_m).min(0.75 * half_wave_hz).min(0.65 * run.f_max_hz);
        Some((0.15 * high, high))
    }

    /// The largest cells that still show the hatch (metres).
    pub(crate) fn hatch_step_m(&self) -> Option<f64> {
        let hatches = [self.hatch_below, self.hatch_above].into_iter().flatten();
        let smallest = hatches.map(|hatch| hatch.bar_m.min(hatch.gap_m)).reduce(f64::min)?;
        Some((smallest / CELLS_ACROSS).min(1.5 * self.settings_3d.resolution_m))
    }

    /// From where to where along the line a plane may be hatched.
    pub(crate) fn hatched_x_m(&self) -> (f64, f64) {
        let solid_m = SOLID_CELLS * self.settings_3d.resolution_m;
        (self.run_settings().launch_x_m + solid_m, self.board_length_m() - solid_m)
    }

    /// Cuts the openings of `hatch` into the plane that reaches over `z`, and links the vias of the guards on it. `fill`
    /// is what flows into the openings.
    pub(crate) fn cut_hatch(
        &self,
        scene: &mut ContinuousScene,
        name: &str,
        hatch: PlaneHatch,
        z: (f64, f64),
        fill: &Material,
    ) {
        let Some(along) = self.along_hatch() else { return };
        let (sig_y, board_y) = self.signal_y_spans();
        let middle = 0.5 * (sig_y[0].0 + sig_y[sig_y.len() - 1].1);
        let crossing = [self.port_x_m()[0] - along.bar_from_crossing_m, middle - hatch.shift_m];
        let strips = self.plane_strips_y();
        // Those that a strip covers all of would only add lines to the grid
        let is_covered = |opening: &Opening| {
            let (y0, y1) = opening.bounds()[1];
            strips.iter().flatten().any(|strip| strip.0 <= y0 && y1 <= strip.1)
        };
        let openings = openings(hatch, crossing, [self.hatched_x_m(), (0.0, board_y)]);
        for (i, opening) in openings.into_iter().filter(|opening| !is_covered(opening)).enumerate() {
            let id = scene.replace(Material::pec(), fill.clone(), opening.shape(z));
            scene.label(id, format!("{OPENING_LABEL}_{name}_{i}"));
        }
        for (side, y) in ["left", "right"].into_iter().zip(strips.into_iter().flatten()) {
            let id = scene.add(Material::pec(), strip(self.board_length_m(), y, z));
            scene.label(id, format!("{name}_via_strip_{side}"));
        }
    }

    /// From where to where across the board the ground reaches that links the vias of each guard on a hatched plane.
    pub(crate) fn plane_strips_y(&self) -> Option<[(f64, f64); 2]> {
        let strips = self.plane_strips_m()?;
        let middle = 0.5 * self.signal_y_spans().1;
        Some(strips.map(|[from, to]| (middle + from, middle + to)))
    }
}

/// `hatch` with a crossing of bars at `crossing`, to draw all of its openings at once.
pub(crate) fn hole_grid(hatch: PlaneHatch, crossing: [f64; 2]) -> HoleGrid {
    let angle = hatch.angle.degrees().to_radians();
    HoleGrid { crossing, pitch_m: hatch.pitch_m(), hole_m: hatch.gap_m, angle }
}

/// Copper all along a plane that reaches over `z` and is `length_m` long.
pub(crate) fn strip(length_m: f64, y: (f64, f64), z: (f64, f64)) -> Shape {
    if z.1 <= z.0 {
        Shape::sheet_xy(z.0, (0.0, length_m), y)
    } else {
        Shape::cuboid([0.0, y.0, z.0], [length_m, y.1, z.1])
    }
}

/// A square without copper.
#[derive(Clone, Copy, Debug)]
struct Opening {
    centre: [f64; 2],
    side_m: f64,
    angle: HatchAngle,
}

impl Opening {
    /// From the centre to the furthest point along each axis.
    fn reach_m(&self) -> f64 {
        match self.angle {
            HatchAngle::Straight => 0.5 * self.side_m,
            HatchAngle::Diagonal => 0.5 * self.side_m * std::f64::consts::SQRT_2,
        }
    }

    fn bounds(&self) -> [(f64, f64); 2] {
        self.centre.map(|at| (at - self.reach_m(), at + self.reach_m()))
    }

    /// Through a plane that reaches over `z`.
    fn shape(&self, z: (f64, f64)) -> Shape {
        let is_sheet = z.1 <= z.0;
        match (self.angle, is_sheet) {
            (HatchAngle::Straight, _) => {
                let [(x0, x1), (y0, y1)] = self.bounds();
                if is_sheet {
                    Shape::sheet_xy(z.0, (x0, x1), (y0, y1))
                } else {
                    Shape::cuboid([x0, y0, z.0], [x1, y1, z.1])
                }
            }
            (HatchAngle::Diagonal, true) => Shape::sheet2d_xy(z.0, self.profile()),
            (HatchAngle::Diagonal, false) => {
                Shape::Extruded2d { axis: Axis3D::Z, range: z, profile: self.profile() }
            }
        }
    }

    /// As a square on its corner.
    fn profile(&self) -> Profile2d {
        let ([x, y], r) = (self.centre, self.reach_m());
        Profile2d::Polygon { vertices: vec![[x + r, y], [x, y + r], [x - r, y], [x, y - r]] }
    }
}

/// The openings of `hatch` with a crossing of bars at `crossing` that fit into `area`.
fn openings(hatch: PlaneHatch, crossing: [f64; 2], area: [(f64, f64); 2]) -> Vec<Opening> {
    let pitch = hatch.pitch_m();
    let at = |i: i64, j: i64| {
        // The middle between bars `i` and `i + 1` of one set, and `j` and `j + 1` of the other
        let [u, v] = [i, j].map(|k| (k as f64 + 0.5) * pitch);
        let [dx, dy] = match hatch.angle {
            HatchAngle::Straight => [u, v],
            HatchAngle::Diagonal => [u - v, u + v].map(|d| d * std::f64::consts::FRAC_1_SQRT_2),
        };
        Opening { centre: [crossing[0] + dx, crossing[1] + dy], side_m: hatch.gap_m, angle: hatch.angle }
    };
    let reach = |axis: usize| (area[axis].0 - crossing[axis]).abs().max((area[axis].1 - crossing[axis]).abs());
    let most = (reach(0).hypot(reach(1)) / pitch).ceil() as i64 + 1;
    let fits = |opening: &Opening| {
        let bounds = opening.bounds();
        // Not up to the edge, which the absorbing layers continue
        (0..2).all(|axis| bounds[axis].0 > area[axis].0 + 1e-9 && bounds[axis].1 < area[axis].1 - 1e-9)
    };
    (-most..=most).flat_map(|i| (-most..=most).map(move |j| (i, j))).map(|(i, j)| at(i, j)).filter(fits).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CoplanarGuard, GuardStitchingVias, LineConfig, LinePreset};

    fn line(preset: LinePreset, angle: HatchAngle, shift_m: f64) -> Line3d {
        let hatch = PlaneHatch { bar_m: 0.2e-3, gap_m: 0.6e-3, angle, shift_m };
        let mut line = Line3d(LineConfig { hatch_below: Some(hatch), ..LineConfig::from_preset(preset) });
        line.fit_hatches();
        line
    }

    /// The openings of the plane below as built.
    fn built(line: &Line3d) -> Vec<Shape> {
        let scene = line.build().unwrap();
        let shapes = scene.shapes().filter(|(id, _)| scene.label_of(*id).is_some_and(|l| l.starts_with(OPENING_LABEL)));
        shapes.map(|(_, op)| op.shape().clone()).collect()
    }

    fn is_open(openings: &[Shape], x: f64, y: f64) -> bool {
        // Halfway through the copper of the plane, whose top is at 0
        openings.iter().any(|shape| shape.contains_volume(cgmath::Vector3::new(x, y, -0.01e-3)))
    }

    /// The grid that is drawn has the openings that are simulated.
    #[test]
    fn the_drawn_grid_has_the_same_openings() {
        let near_edge = |hatch: &PlaneHatch, d: f64| {
            let from_middle = (d.rem_euclid(hatch.pitch_m()) - 0.5 * hatch.pitch_m()).abs();
            (from_middle - 0.5 * hatch.gap_m).abs() < 1e-6
        };
        for angle in HatchAngle::ALL {
            let hatch = PlaneHatch { bar_m: 0.2e-3, gap_m: 0.6e-3, angle, shift_m: 0.0 };
            let crossing = [1.1e-3, 0.7e-3];
            let grid = hole_grid(hatch, crossing);
            let area = [(-1.0e-3, 5.0e-3), (-1.0e-3, 5.0e-3)];
            let shapes: Vec<_> = openings(hatch, crossing, area).iter().map(|o| o.shape((0.0, 1.0e-3))).collect();
            let mut holes = 0;
            for i in 0..60 {
                for j in 0..60 {
                    let (along, across) = (0.0613e-3 * f64::from(i) - 1.0e-3, 0.0597e-3 * f64::from(j) - 1.0e-3);
                    let [x, y] = grid.at(along, across);
                    let is_inside = [x, y].iter().all(|at| (0.0..4.0e-3).contains(at));
                    if !is_inside || near_edge(&hatch, along) || near_edge(&hatch, across) {
                        continue;
                    }
                    let is_open = shapes.iter().any(|s| s.contains_volume(cgmath::Vector3::new(x, y, 0.5e-3)));
                    assert_eq!(grid.is_hole(x, y), is_open, "{angle:?} at {x}, {y}");
                    holes += usize::from(is_open);
                }
            }
            assert!(holes > 300, "{angle:?}: {holes}");
        }
    }

    #[test]
    fn there_is_copper_below_every_trace_at_both_ports() {
        for preset in [LinePreset::MicrostripSingle, LinePreset::MicrostripDifferential, LinePreset::StriplineDifferential]
        {
            for angle in HatchAngle::ALL {
                for shift_m in [0.0, 0.05e-3, 0.17e-3, 0.283e-3, 0.4e-3, -0.3e-3, 2.0e-3] {
                    let line = line(preset, angle, shift_m);
                    let openings = built(&line);
                    assert!(openings.len() > 8, "{preset:?} {angle:?} {shift_m}: {}", openings.len());
                    let ports = line.port_x_m();
                    for x in ports {
                        for (y0, y1) in line.signal_y_spans().0 {
                            for dx in [-0.05e-3, 0.0, 0.05e-3] {
                                let y = 0.5 * (y0 + y1);
                                assert!(!is_open(&openings, x + dx, y), "{preset:?} {angle:?} {shift_m} at {x}");
                            }
                        }
                    }
                    // The same from both ends
                    let sum = ports[0] + ports[1];
                    let (y, width) = (line.signal_y_spans().0[0].0, line.signal_y_spans().1);
                    for i in 0..400 {
                        let x = ports[0] + (ports[1] - ports[0]) * f64::from(i) / 401.0;
                        for y in [y, 0.3 * width, 0.62 * width] {
                            let both = [x, sum - x].map(|x| is_open(&openings, x, y));
                            assert_eq!(both[0], both[1], "{preset:?} {angle:?} {shift_m} at {x}, {y}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_ends_are_solid_and_ports_set_by_hand_stay() {
        let mut line = line(LinePreset::MicrostripSingle, HatchAngle::Diagonal, 0.1e-3);
        let run = line.run_settings();
        let period = line.hatch_below.unwrap().period_m();
        for opening in built(&line) {
            let bounds = opening.aabb();
            assert!(bounds.min.x > run.launch_x_m && bounds.max.x < line.board_length_m());
        }
        // The same values set by hand give the same run
        let follows = line.clone();
        run.fix_in(&mut line.settings_3d);
        assert_eq!(line.run_settings(), run);
        assert!(line.runs_like(&follows));
        line.settings_3d.port_separation_m = Some(run.port_separation_m + 0.01e-3);
        let next = line.run_settings().port_separation_m;
        assert!((next - run.port_separation_m - period).abs() < 1e-9, "one period more");
        let (low, high) = line.hatch_band_hz().unwrap();
        assert!(low > 0.0 && high > 5.0 * low);
        line.hatch_below = None;
        assert_eq!(line.hatch_band_hz(), None);
    }

    /// The vias of guards land on copper, and the hatch below the trace is the same as without them.
    #[test]
    fn vias_of_guards_are_linked_and_leave_the_openings_below_the_trace() {
        for angle in HatchAngle::ALL {
            for thickness_m in [0.035e-3, 0.0] {
                // Over the openings, for the straight one
                let mut line = line(LinePreset::MicrostripSingle, angle, 0.4e-3);
                line.stackup.set_all_copper_thickness_m(thickness_m);
                line.settings_3d.resolution_m = 0.05e-3;
                let vias = GuardStitchingVias { pitch_m: 0.5e-3, via_radius_m: 0.1e-3, inset_from_edge_m: 0.25e-3 };
                let guard = CoplanarGuard { gap_m: 0.2e-3, guard_width_m: Some(0.5e-3), stitching: None };
                line.coplanar_guard = Some(guard);
                let copper = |line: &Line3d| {
                    let (scene, _, report) = line.mesh().unwrap();
                    let z = line.levels().unwrap().plane_below.unwrap();
                    let at_z = 0.5 * (z.0 + z.1);
                    let sheet = (thickness_m == 0.0).then(|| {
                        let index = report.grid.nearest_line(Axis3D::Z, at_z).0;
                        let mut planes = report.sheet_planes.iter();
                        planes.find(|plane| plane.normal == Axis3D::Z && plane.plane_index == index).unwrap().clone()
                    });
                    move |x: f64, y: f64| {
                        let at = cgmath::Vector3::new(x, y, at_z);
                        match &sheet {
                            Some(sheet) => {
                                let cell = report.grid.cell_at(at).unwrap();
                                sheet.get(cell.x, cell.y).is_some()
                            }
                            None => {
                                let material = scene.material(scene.eval_volume(at).0).unwrap();
                                material.kind == ec_fdtd_3d::scene::MaterialKind::Pec
                            }
                        }
                    }
                };
                let without = copper(&line);
                line.coplanar_guard = Some(CoplanarGuard { stitching: Some(vias), ..guard });
                let with = copper(&line);

                let (centres, radius) = line.guard_vias();
                assert!(centres.len() > 10);
                for [x, y] in centres {
                    for i in 0..16 {
                        let turn = f64::from(i) * std::f64::consts::TAU / 16.0;
                        assert!(with(x + 0.9 * radius * turn.cos(), y + 0.9 * radius * turn.sin()), "{angle:?}");
                    }
                }
                let ([port1, port2], (y0, y1)) = (line.port_x_m(), line.signal_y_spans().0[0]);
                let mut open = 0;
                for i in 0..200 {
                    let x = port1 + (port2 - port1) * f64::from(i) / 200.0;
                    for part in [0.1, 0.5, 0.9] {
                        let y = y0 + part * (y1 - y0);
                        // Without a thickness it is only known per cell, and the two lines have other cells
                        let is_same = thickness_m == 0.0 || with(x, y) == without(x, y);
                        assert!(is_same, "{angle:?} at {x}, {y}");
                        open += usize::from(!with(x, y));
                    }
                }
                assert!(open > 100, "{angle:?}: {open}");
            }
        }
    }

    #[test]
    fn a_hatch_of_sheets_is_cut_too() {
        for angle in HatchAngle::ALL {
            let mut line = line(LinePreset::MicrostripSingle, angle, 0.0);
            line.stackup.set_all_copper_thickness_m(0.0);
            line.settings_3d.resolution_m = 0.1e-3;
            let (scene, _, report) = line.mesh().unwrap();
            let openings = built(&line);
            assert!(openings.len() > 8 && openings.iter().all(Shape::is_sheet));
            let plane = report.sheet_planes.iter().find(|plane| {
                let z = report.grid.nearest_line(Axis3D::Z, 0.0).0;
                plane.normal == Axis3D::Z && plane.plane_index == z
            });
            let plane = plane.expect("the hatched plane");
            let has_copper = |at: cgmath::Vector3<f64>| {
                let cell = report.grid.cell_at(at).unwrap();
                plane.get(cell.x, cell.y).is_some()
            };
            let is_kept = |id| scene.label_of(id) == Some("ground_bottom");
            assert!(scene.shape_ids().any(is_kept));
            for opening in &openings {
                assert!(!has_copper(opening.aabb().center()), "{angle:?}");
            }
            let [port, _] = line.port_x_m();
            let (y0, y1) = line.signal_y_spans().0[0];
            assert!(has_copper(cgmath::Vector3::new(port, 0.5 * (y0 + y1), 0.0)), "{angle:?}");
        }
    }
}
