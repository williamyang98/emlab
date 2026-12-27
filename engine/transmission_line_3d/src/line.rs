//! [`Line3d`]: building and meshing a line, its launch and its ports.

use std::ops::{Deref, DerefMut};

use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, LinePort, Material, MeshReport, Mesher, Shape, ShapeId, cpml::PmlConfig,
    scene::Profile2d,
};
use gpu_common::primitives::Axis3D;
use line_design::{CoupledExcitationMode, LineConfig, LineLevels, LineTopology, Settings3d};
use pcb_stackup::{DielectricKind, StackupLayer, StackupLayerKind};
use rf_math::C0_SI;

use crate::{hatch::OPENING_LABEL, preview::LinePart};

/// Cells per wavelength at the pulse's highest frequency, away from the conductors.
pub const LINE_CELLS_PER_WAVELENGTH: f64 = 15.0;

/// From the launch to the first port, in heights of the trace above its plane, for a line that is open above.
/// The launch also excites fields that don't belong to the line. At 4 heights they still made the
/// effective permittivity 5% too high in air, and at 12 about 1%.
pub const LAUNCH_HEIGHTS: f64 = 12.0;
/// The same between two planes, in distances between the planes. The other fields fade much sooner there.
const LAUNCH_PLANE_SPACINGS: f64 = 2.0;

/// The highest frequency to excite on a line: where a wave in the dielectric is 8 times as long as the trace
/// is high above its plane. It doesn't depend on the cells, as finer cells would then measure something else:
/// the permittivity and the impedance of a line that is open above rise with frequency.
pub fn line_f_max_hz(height_m: f64, epsilon_r: f64) -> f64 {
    C0_SI / (8.0 * height_m * epsilon_r.max(1.0).sqrt())
}

fn dielectric_material(label: &str, epsilon_r: f32, kind: DielectricKind) -> Material {
    let color = match kind {
        DielectricKind::Dielectric => [0.16, 0.45, 0.24, 0.45],
        DielectricKind::SolderMask => [0.10, 0.52, 0.42, 0.35],
    };
    Material::dielectric(label, epsilon_r, 0.0, 1.0, color)
}

/// Every setting of a run that [`Settings3d`] can leave to the board and the cells.
///
/// The margins are a number of cells. The highest frequency and the distance from the launch to the first port come
/// from the board, so that finer cells measure the same thing. Only cells of more than half the height of the trace
/// lower the frequency, to keep 10 of them in a wavelength. A hatched plane needs more room and lower frequencies, and
/// the ports are where it has copper below the trace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunSettings {
    pub f_max_hz: f64,
    pub air_below_m: f64,
    pub air_above_m: f64,
    pub side_margin_m: f64,
    pub launch_x_m: f64,
    pub port1_from_launch_m: f64,
    pub port_separation_m: f64,
    pub board_past_port2_m: f64,
    pub loop_margin_across_m: f64,
    pub loop_margin_above_m: f64,
}

impl RunSettings {
    /// Keeps these values in `settings`, whatever the board and the cells become.
    pub fn fix_in(&self, settings: &mut Settings3d) {
        settings.f_max_hz = Some(self.f_max_hz);
        settings.air_below_m = Some(self.air_below_m);
        settings.air_above_m = Some(self.air_above_m);
        settings.side_margin_m = Some(self.side_margin_m);
        settings.launch_x_m = Some(self.launch_x_m);
        settings.port1_from_launch_m = Some(self.port1_from_launch_m);
        settings.port_separation_m = Some(self.port_separation_m);
        settings.board_past_port2_m = Some(self.board_past_port2_m);
        settings.loop_margin_across_m = Some(self.loop_margin_across_m);
        settings.loop_margin_above_m = Some(self.loop_margin_above_m);
    }
}

/// A [`LineConfig`] for the 3D solver, which uses its [`settings_3d`](LineConfig::settings_3d).
///
/// Broadside traces must be right above each other, with one trace per layer and the same board above and below them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line3d(pub LineConfig);

impl Deref for Line3d {
    type Target = LineConfig;

    fn deref(&self) -> &LineConfig {
        &self.0
    }
}

impl DerefMut for Line3d {
    fn deref_mut(&mut self) -> &mut LineConfig {
        &mut self.0
    }
}

/// A signal layer that carries copper.
pub(crate) struct CopperRow {
    /// Its index in the stackup.
    layer: usize,
    /// The side that was not etched, and is the widest.
    pub base: f64,
    pub top: f64,
    /// Whether it is the lower one of broadside traces, which is plated downwards.
    pub is_lower: bool,
    /// Index of the layer that covers the copper, if there is one.
    cover: Option<usize>,
    /// How far its copper is moved along `y` from where [`Line3d::signal_y_spans`] has it.
    shift_y: f64,
}

impl CopperRow {
    pub fn z(&self) -> (f64, f64) {
        (self.base.min(self.top), self.base.max(self.top))
    }

    /// The height `h` above the top, away from the base.
    fn beyond_top(&self, h: f64) -> f64 {
        self.top + if self.is_lower { -h } else { h }
    }

    /// Where copper over `span` of a board that is `board_y` wide is on this layer. A flood goes on to the edge.
    pub fn shifted(&self, span: (f64, f64), board_y: f64) -> (f64, f64) {
        let shifted = |y: f64| if y <= 0.0 || y >= board_y { y } else { (y + self.shift_y).clamp(0.0, board_y) };
        (shifted(span.0), shifted(span.1))
    }

    /// What the labels of its shapes end in.
    fn suffix(&self) -> &'static str {
        if self.is_lower { "_lower" } else { "" }
    }
}

/// The shapes that [`Line3d::add_board`] adds.
#[derive(Default)]
pub(crate) struct Board {
    /// What each of them is, in order.
    pub parts: Vec<(ShapeId, LinePart)>,
    /// From the upper layer to the lower one, and from left to right.
    traces: Vec<ShapeId>,
    plane_below: Option<ShapeId>,
    /// On each layer, from the top.
    left_guards: Vec<ShapeId>,
}

/// A source at the start of the line, from one conductor to the next.
pub(crate) struct Launch {
    pub label: String,
    region: Aabb,
    axis: Axis3D,
    /// The part of the pulse that it gets.
    pub weight: f32,
}

impl Line3d {
    /// Whether both give the same run. A value that follows the board is the same as that value set by hand. The label,
    /// losses and the settings of the 2D solver don't matter.
    pub fn runs_like(&self, other: &Self) -> bool {
        let resolved = |line: &Self| {
            let mut config = line.for_3d_only();
            line.run_settings().fix_in(&mut config.settings_3d);
            config
        };
        resolved(self) == resolved(other)
    }

    /// The settings of a run, with those that [`Settings3d`] leaves out.
    pub fn run_settings(&self) -> RunSettings {
        let set = &self.settings_3d;
        let r = set.resolution_m.max(1e-6);
        let er = f64::from(self.stackup.max_epsilon_r()).max(1.0);
        // While the board isn't valid yet, as if there were 4 cells below the trace
        let levels = self.levels().ok().filter(|z| self.broadside.is_some() || z.signal.0 > 0.0);
        let (height_m, launch_m) = match levels {
            Some(z) if self.broadside.is_some() => {
                let spaces = self.broadside_spaces(&z).unwrap_or([Some((0.0, 4.0 * r)), None, None]);
                let smallest = spaces.iter().flatten().map(|(lo, hi)| hi - lo).fold(f64::MAX, f64::min).max(r);
                let planes = z.plane_below.zip(z.plane_above).map(|(below, above)| above.0 - below.1);
                (smallest, planes.map_or(LAUNCH_HEIGHTS * smallest, |apart| LAUNCH_PLANE_SPACINGS * apart))
            }
            None => (4.0 * r, LAUNCH_HEIGHTS * 4.0 * r),
            Some(z) => match z.plane_above {
                Some((top, _)) => (z.signal.0.min((top - z.signal.1).max(r)), LAUNCH_PLANE_SPACINGS * top),
                None => (z.signal.0, LAUNCH_HEIGHTS * z.signal.0),
            },
        };
        let f_max_hz = line_f_max_hz(height_m, er).min(C0_SI / (10.0 * er.sqrt() * r));
        let mut run = RunSettings {
            f_max_hz: set.f_max_hz.unwrap_or(f_max_hz),
            port1_from_launch_m: set.port1_from_launch_m.unwrap_or(launch_m.max(14.0 * r)),
            air_below_m: set.air_below_m.unwrap_or(if self.plane_below_index().is_some() { 2.0 * r } else { 12.0 * r }),
            air_above_m: set.air_above_m.unwrap_or(if self.is_stripline() { 2.0 * r } else { 12.0 * r }),
            side_margin_m: set
                .side_margin_m
                .unwrap_or(if self.coplanar_guard.is_some() { 12.0 * r } else { 10.0 * r }),
            launch_x_m: set.launch_x_m.unwrap_or(4.0 * r),
            port_separation_m: set.port_separation_m.unwrap_or(20.0 * r),
            board_past_port2_m: set.board_past_port2_m.unwrap_or(12.0 * r),
            loop_margin_across_m: set.loop_margin_across_m.unwrap_or(2.0 * r),
            loop_margin_above_m: set.loop_margin_above_m.unwrap_or(2.0 * r),
        };
        self.fit_run_to_hatch(&mut run);
        run
    }

    /// Whether the line can be simulated in 3D.
    pub fn validate(&self) -> Result<(), String> {
        self.0.validate()?;
        if self.broadside.is_some() {
            self.validate_broadside()?;
        }
        let layers = self.signal_layers()?;
        let (upper, lower) = (layers[0], layers[layers.len() - 1]);
        let has_dielectric = |upper, lower| self.stackup.dielectric_between(upper, lower).is_some();
        if self.plane_below_index().is_some_and(|below| !has_dielectric(lower, below))
            || self.plane_above_index().is_some_and(|above| !has_dielectric(above, upper))
        {
            return Err("there must be a dielectric between the signal layer and each plane".to_owned());
        }
        self.settings_3d.validate()
    }

    /// The sum and the difference of two traces are only waves of their own if both traces see the same board.
    fn validate_broadside(&self) -> Result<(), String> {
        if self.has_pair_per_layer() || self.broadside.is_some_and(|b| b.offset_m != 0.0) {
            return Err("3D needs broadside traces right above each other, with one trace per layer. 2D solves \
                        mirrored and shifted ones"
                .to_owned());
        }
        let first = self.plane_above_index().map_or(0, |plane| plane + 1);
        let end = self.plane_below_index().unwrap_or(self.stackup.layers.len());
        let layers = &self.stackup.layers[first..end];
        let is_like = |a: &StackupLayer, b: &StackupLayer| {
            let er = [a, b].map(|layer| layer.epsilon_r().unwrap_or(0.0));
            (a.thickness_m - b.thickness_m).abs() < 1e-9 && (er[0] - er[1]).abs() < 1e-3
        };
        let is_symmetric = layers.iter().zip(layers.iter().rev()).all(|(a, b)| is_like(a, b));
        if !is_symmetric || self.plane_above_index().is_some() != self.plane_below_index().is_some() {
            return Err("3D needs the same layers above and below the middle of broadside traces. 2D solves other \
                        boards"
                .to_owned());
        }
        if !self.has_ground() && self.settings_3d.excitation == CoupledExcitationMode::EvenCommon {
            return Err("without a plane or guards, broadside traces have no common mode".to_owned());
        }
        Ok(())
    }

    /// The signal layers that carry copper, from the top.
    pub(crate) fn copper_rows(&self, z: &LineLevels) -> Result<Vec<CopperRow>, String> {
        let rows = self.signal_layers()?.into_iter().enumerate().map(|(i, layer)| {
            let (lo, hi) = z.layer_spans[layer];
            if i == 0 {
                CopperRow { layer, base: lo, top: hi, is_lower: false, cover: layer.checked_sub(1), shift_y: 0.0 }
            } else {
                // Plated onto the other side of the core
                let cover = Some(layer + 1).filter(|&i| i < self.stackup.layers.len());
                let shift_y = self.broadside.map_or(0.0, |broadside| broadside.offset_m);
                CopperRow { layer, base: hi, top: lo, is_lower: true, cover, shift_y }
            }
        });
        Ok(rows.collect())
    }

    /// Whether the voltage of the upper of two broadside traces is measured from the lower one. With guards but no
    /// planes, each is measured from the guard on its own layer: between vias, the guards of the two layers have
    /// slightly different voltages, which would look like a common mode.
    pub(crate) fn is_upper_measured_from_lower(&self) -> bool {
        self.broadside.is_some() && (self.plane_below_index().is_some() || !self.has_ground())
    }

    /// The heights between broadside traces, below the lower one and above the upper one, up to the plane there.
    fn broadside_spaces(&self, z: &LineLevels) -> Result<[Option<(f64, f64)>; 3], String> {
        let rows = self.copper_rows(z)?;
        let [upper, lower] = [&rows[0], rows.last().unwrap_or(&rows[0])].map(CopperRow::z);
        let below = z.plane_below.map(|plane| (plane.1, lower.0));
        let above = z.plane_above.map(|plane| (upper.1, plane.0));
        Ok([Some((lower.1, upper.0)), below, above])
    }

    /// Every source of the line. Together they put the voltages of the excited mode on the traces, and none between two
    /// planes, which would start a wave between those.
    pub(crate) fn launches(&self) -> Result<Vec<Launch>, String> {
        let (z, run) = (self.levels()?, self.run_settings());
        let (sig_y, _) = self.signal_y_spans();
        let x = run.launch_x_m;
        let mut out = Vec::new();
        let mut add = |label: String, axis: Axis3D, y: (f64, f64), z: (f64, f64), weight: f32| {
            out.push(Launch { label, region: Aabb::cuboid([x, y.0, z.0], [x, y.1, z.1]), axis, weight });
        };
        let [volts_a, volts_b] = match self.settings_3d.excitation {
            _ if !self.has_ground() => [1.0f32, -1.0],
            CoupledExcitationMode::SingleEndedModal => [1.0, 0.0],
            CoupledExcitationMode::OddDifferential => [1.0, -1.0],
            CoupledExcitationMode::EvenCommon => [1.0, 1.0],
        };
        if self.broadside.is_some() {
            let spaces = self.broadside_spaces(&z)?;
            let [between, below, above] = spaces;
            // The same voltage over a wider space is a weaker field
            let shortest = spaces.iter().flatten().map(|(lo, hi)| hi - lo).fold(f64::MAX, f64::min);
            let weight = |volts: f32, (lo, hi): (f64, f64)| volts * (shortest / (hi - lo)) as f32;
            let named = [
                ("launch_between", between, volts_a - volts_b),
                ("launch_b_bottom", below, volts_b),
                ("launch_a_top", above, -volts_a),
            ];
            for (label, space, volts) in named {
                if let Some(space) = space {
                    add(label.to_owned(), Axis3D::Z, sig_y[0], space, weight(volts, space));
                }
            }
            if let (None, Some([left, right])) = (below, self.guard_y_spans()) {
                for (row, (name, volts)) in self.copper_rows(&z)?.iter().zip([("a", volts_a), ("b", volts_b)]) {
                    let gaps = [("left", (left.1, sig_y[0].0), volts), ("right", (sig_y[0].1, right.0), -volts)];
                    for (side, gap, volts) in gaps {
                        add(format!("launch_{name}_{side}"), Axis3D::Y, gap, row.z(), weight(volts, gap));
                    }
                }
            }
            return Ok(out);
        }
        let (below_w, above_w) = match self.stripline_heights_m() {
            None => (1.0, 0.0),
            Some((below_m, above_m)) => {
                let sum = below_m + above_m;
                ((above_m / sum) as f32, -(below_m / sum) as f32)
            }
        };
        let pair = [("launch_a", volts_a), ("launch_b", volts_b)];
        let named = if self.is_coupled() { pair.to_vec() } else { vec![("launch", 1.0)] };
        for ((prefix, volts), &y) in named.into_iter().zip(&sig_y) {
            add(format!("{prefix}_bottom"), Axis3D::Z, y, (0.0, z.signal.0), volts * below_w);
            if let Some(plane) = z.plane_above {
                add(format!("{prefix}_top"), Axis3D::Z, y, (z.signal.1, plane.0), volts * above_w);
            }
        }
        Ok(out)
    }

    /// Where the wave is measured, along the line (metres).
    pub fn port_x_m(&self) -> [f64; 2] {
        let run = self.run_settings();
        let port1 = run.launch_x_m + run.port1_from_launch_m;
        [port1, port1 + run.port_separation_m]
    }

    pub fn board_length_m(&self) -> f64 {
        self.port_x_m()[1] + self.run_settings().board_past_port2_m
    }

    /// From the source to the end of the board (metres).
    pub fn line_length_m(&self) -> f64 {
        let run = self.run_settings();
        run.port1_from_launch_m + run.port_separation_m + run.board_past_port2_m
    }

    /// `y` spans of the bottom of the signal trace(s), and total board width along `y`.
    pub fn signal_y_spans(&self) -> (Vec<(f64, f64)>, f64) {
        let guard_pad = match self.coplanar_guard {
            Some(g) => g.gap_m + g.guard_width_m.unwrap_or(0.0),
            None => 0.0,
        };
        let left_margin = self.run_settings().side_margin_m + guard_pad;
        match self.topology {
            LineTopology::SingleEnded { width_m } => {
                let y0 = left_margin;
                let y1 = y0 + width_m;
                (vec![(y0, y1)], y1 + left_margin)
            }
            LineTopology::DifferentialPair { width_m, gap_m } => {
                let a0 = left_margin;
                let a1 = a0 + width_m;
                let b0 = a1 + gap_m;
                let b1 = b0 + width_m;
                (vec![(a0, a1), (b0, b1)], b1 + left_margin)
            }
        }
    }

    /// `y` spans of the bottom of the left (`-y`) and right (`+y`) coplanar guard traces, when configured.
    pub fn guard_y_spans(&self) -> Option<[(f64, f64); 2]> {
        let guard = self.coplanar_guard?;
        let (sig, board_y) = self.signal_y_spans();
        let sig_min = sig.first()?.0;
        let sig_max = sig.last()?.1;
        let left_hi = sig_min - guard.gap_m;
        let right_lo = sig_max + guard.gap_m;
        let (left_lo, right_hi) = match guard.guard_width_m {
            Some(w) => (left_hi - w, right_lo + w),
            None => (0.0, board_y),
        };
        Some([(left_lo, left_hi), (right_lo, right_hi)])
    }

    /// Where the vias of the guards are, as `[x, y]`, and their radius. Empty without vias.
    pub(crate) fn guard_vias(&self) -> (Vec<[f64; 2]>, f64) {
        let (Some(vias), Some([left_y, right_y])) =
            (self.coplanar_guard.and_then(|guard| guard.stitching), self.guard_y_spans())
        else {
            return (Vec::new(), 0.0);
        };
        let sides = [left_y.1 - vias.inset_from_edge_m, right_y.0 + vias.inset_from_edge_m];
        let mut centres = Vec::new();
        let mut x = self.run_settings().launch_x_m + 0.5 * vias.pitch_m;
        while x < self.board_length_m() - vias.via_radius_m {
            centres.extend(sides.map(|y| [x, y]));
            x += vias.pitch_m;
        }
        (centres, vias.via_radius_m)
    }

    /// What flows into the openings of the plane `idx`: the material on its far side from the traces.
    fn hatch_fill(&self, idx: usize, is_below: bool) -> Material {
        let beyond = if is_below { Some(idx + 1) } else { idx.checked_sub(1) };
        match beyond.and_then(|i| self.stackup.layers.get(i)).map(|layer| &layer.kind) {
            Some(StackupLayerKind::Dielectric { material, epsilon_r, kind, .. }) => {
                dielectric_material(material, *epsilon_r, *kind)
            }
            _ => Material::air(),
        }
    }

    /// The line, its launch and its ports as a [`ContinuousScene`] in metres. All copper is a perfect conductor, as only
    /// that can have slanted sides, see [`Mesher::cut_copper`]. Its conductivity doesn't matter in 3D.
    ///
    /// Stable feature labels:
    /// - Single-ended: `"port1"`, `"port2"`, `"launch_bottom"` (and `"launch_top"` for stripline)
    /// - Hatched planes: `"hatch_opening_ground_bottom_0"` and so on
    /// - Differential: `"port1_a"`, `"port1_b"`, `"port2_a"`, `"port2_b"`,
    ///   `"launch_a_bottom"`, `"launch_b_bottom"` (and `"launch_a_top"`, `"launch_b_top"` for stripline)
    /// - Broadside, where `a` is the upper trace: `"launch_between"`, and one to each plane or guard. The ports of `a`
    ///   measure from the lower trace, or from its guard if there are no planes. Those of `b` measure from ground, and
    ///   are only there with ground.
    pub fn build(&self) -> Result<ContinuousScene, String> {
        gpu_common::profile_scope!("Line3d::build");
        self.validate()?;
        let mut scene = ContinuousScene::new();
        let board = self.add_board(&mut scene)?;
        self.add_ports(&mut scene, &board)?;
        Ok(scene)
    }

    /// The dielectrics and all copper. Also for lines that can't be simulated in 3D, which [`Self::validate`] refuses.
    pub(crate) fn add_board(&self, scene: &mut ContinuousScene) -> Result<Board, String> {
        let mut board = Board::default();
        let (sig_y, board_y) = self.signal_y_spans();
        let board_x = self.board_length_m();
        let z = self.levels()?;
        let rows = self.copper_rows(&z)?;
        let sig_t = self.signal_thickness_m();
        let lean = self.side_lean_m();
        // Copper with its base over `span`, or what covers it by `wider` on each side. The end of the board stays
        // upright.
        let etched = |(y0, y1): (f64, f64), row: &CopperRow, wider: f64| {
            let (y0, y1) = ((y0 - wider).max(0.0), (y1 + wider).min(board_y));
            let (z0, z1) = (row.base, row.beyond_top(wider));
            if lean == 0.0 {
                return Shape::cuboid([0.0, y0, z0.min(z1)], [board_x, y1, z0.max(z1)]);
            }
            let top = (if y0 > 0.0 { y0 + lean } else { y0 }, if y1 < board_y { y1 - lean } else { y1 });
            let vertices = vec![[y0, z0], [y1, z0], [top.1, z1], [top.0, z1]];
            Shape::Extruded2d { axis: Axis3D::X, range: (0.0, board_x), profile: Profile2d::Polygon { vertices } }
        };

        // Count dielectric layers between signal and bottom ground for stable "substrate" label
        let single_sub_idx = {
            let layers = self.signal_layers()?;
            // Between broadside traces, or below the others
            let end = if layers.len() > 1 { Some(layers[1]) } else { z.plane_below_idx };
            let indices: Vec<usize> = ((layers[0] + 1)..end.ok_or("the line has no plane below it")?)
                .filter(|&i| self.stackup.layers[i].is_dielectric())
                .collect();
            (indices.len() == 1).then_some(indices[0])
        };

        // 1. All dielectric layers in the stackup
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Dielectric {
                material,
                epsilon_r,
                kind,
                ..
            } = &layer.kind
            {
                let (mut z0, mut z1) = z.layer_spans[idx];
                let mask_m = z1 - z0;
                let covered = rows.iter().find(|row| row.cover == Some(idx));
                let is_mask = *kind == DielectricKind::SolderMask;
                if let Some(row) = covered {
                    // Also beside the copper, or painted onto it
                    let end = row.base + (row.beyond_top(mask_m) - row.top);
                    (z0, z1) = if is_mask {
                        (row.base.min(end), row.base.max(end))
                    } else {
                        (z0.min(row.base), z1.max(row.base))
                    };
                }
                if z1 <= z0 {
                    continue;
                }
                let material = dielectric_material(material, *epsilon_r, *kind);
                if let Some(row) = covered.filter(|_| is_mask && sig_t > 0.0) {
                    // As thick over the copper and on its sides as on the bare board
                    let guards = self.guard_y_spans().into_iter().flatten();
                    for (i, span) in sig_y.iter().copied().chain(guards).enumerate() {
                        let id = scene.add(material.clone(), etched(row.shifted(span, board_y), row, mask_m));
                        scene.label(id, format!("coverlay_hood{}_{i}", row.suffix()));
                        board.parts.push((id, LinePart::Dielectric { layer: idx, solder_mask: true }));
                    }
                }
                let id = scene.add(material, Shape::cuboid([0.0, 0.0, z0], [board_x, board_y, z1]));
                let label = if Some(idx) == single_sub_idx {
                    "substrate".to_owned()
                } else if let Some(row) = covered.filter(|_| is_mask) {
                    format!("coverlay{}", row.suffix())
                } else {
                    format!("dielectric_{idx}")
                };
                scene.label(id, label);
                board.parts.push((id, LinePart::Dielectric { layer: idx, solder_mask: is_mask }));
            }
        }

        // 2. All reference ground planes in the stackup
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            if layer.is_plane() {
                let (z0, z1) = z.layer_spans[idx];
                let shape = if layer.thickness_m == 0.0 {
                    Shape::sheet_xy(z0, (0.0, board_x), (0.0, board_y))
                } else {
                    Shape::cuboid([0.0, 0.0, z0], [board_x, board_y, z1])
                };
                let id = scene.add(Material::pec(), shape);
                let is_below = Some(idx) == z.plane_below_idx;
                let name = if is_below {
                    board.plane_below = Some(id);
                    "ground_bottom".to_owned()
                } else if Some(idx) == z.plane_above_idx {
                    "ground_top".to_owned()
                } else {
                    format!("ground_plane_{idx}")
                };
                if let Some(hatch) = self.hatch_of(idx) {
                    self.cut_hatch(scene, &name, hatch, (z0, z1), &self.hatch_fill(idx, is_below));
                }
                scene.label(id, name);
                board.parts.push((id, LinePart::Plane { layer: idx }));
            }
        }

        // 3. Signal trace(s) on their signal layers
        let add_strip = |scene: &mut ContinuousScene, row: &CopperRow, (y0, y1): (f64, f64), name: &str| -> ShapeId {
            let shape = if sig_t == 0.0 {
                Shape::sheet_xy(row.base, (0.0, board_x), (y0, y1))
            } else {
                etched((y0, y1), row, 0.0)
            };
            let id = scene.add(Material::pec(), shape);
            scene.label(id, name);
            id
        };

        for row in &rows {
            for (i, &y) in sig_y.iter().enumerate() {
                // Below each trace of broadside pairs is one of the other polarity
                let is_positive = (i == 0) != row.is_lower;
                let name = match (self.is_coupled(), is_positive) {
                    (false, _) => "trace",
                    (true, true) => "trace_a",
                    (true, false) => "trace_b",
                };
                let id = add_strip(scene, row, row.shifted(y, board_y), name);
                board.traces.push(id);
                board.parts.push((id, LinePart::Trace { layer: row.layer }));
            }
        }

        // 4. Optional coplanar guard traces & ground stitching vias
        // On each layer, from the top
        if let (Some(guard), Some([left_y, right_y])) = (self.coplanar_guard, self.guard_y_spans())
        {
            for row in &rows {
                let [left, right] = [("left", left_y), ("right", right_y)].map(|(side, y)| {
                    add_strip(scene, row, row.shifted(y, board_y), &format!("guard_{side}{}", row.suffix()))
                });
                board.left_guards.push(left);
                board.parts.extend([left, right].map(|id| (id, LinePart::Guard { layer: row.layer })));
            }
            if let Some(vias) = guard.stitching {
                let z_via_lo = z.plane_below.map_or(rows[rows.len() - 1].base, |(_, top)| top);
                let z_via_hi = z.plane_above.map(|(bottom, _)| bottom).unwrap_or(z.signal.0);
                let via_h = z_via_hi - z_via_lo;
                let via_zc = 0.5 * (z_via_lo + z_via_hi);
                for (i, [x, y]) in self.guard_vias().0.into_iter().enumerate() {
                    let id = scene.add(
                        Material::pec(),
                        Shape::cylinder(Axis3D::Z, [x, y, via_zc], vias.via_radius_m, via_h),
                    );
                    let side = if i.is_multiple_of(2) { "left" } else { "right" };
                    scene.label(id, format!("guard_via_{side}_{}", i / 2));
                    board.parts.push((id, LinePart::GuardVia));
                }
            }
        }
        Ok(board)
    }

    /// The sources, and what measures the wave.
    fn add_ports(&self, scene: &mut ContinuousScene, board: &Board) -> Result<(), String> {
        let (z, run) = (self.levels()?, self.run_settings());
        let rows = self.copper_rows(&z)?;

        // 5. Launch source(s)
        for launch in self.launches()? {
            let id = scene.add_source(launch.region, launch.axis);
            scene.label(id, launch.label);
        }

        // 6. Two measurement planes (`LinePort`s) along `x`
        let mut margin_across = run.loop_margin_across_m;
        if let LineTopology::DifferentialPair { gap_m, .. } = self.topology {
            margin_across = margin_across.min(0.45 * gap_m);
        }
        if let Some(guard) = self.coplanar_guard {
            margin_across = margin_across.min(0.45 * guard.gap_m);
        }
        let mut margin_above = match z.plane_above.map(|(bottom, _)| bottom) {
            None => run.loop_margin_above_m,
            Some(z_top_lo) => run.loop_margin_above_m.min(0.6 * (z_top_lo - z.signal.1)),
        };

        // A trace, what its voltage is measured from, and the suffix of its label
        let mut ports: Vec<(ShapeId, ShapeId, &str)> = Vec::new();
        match (board.traces.as_slice(), board.plane_below) {
            (&[upper, lower], ground) if self.broadside.is_some() => {
                // Less than half of the way to the other trace
                margin_above = margin_above.min(0.45 * (rows[0].base - rows[1].base));
                if self.is_upper_measured_from_lower() {
                    ports.push((upper, lower, "_a"));
                    ports.extend(ground.map(|ground| (lower, ground, "_b")));
                } else {
                    // The loops are now higher than wide
                    let either = margin_across.min(margin_above);
                    (margin_across, margin_above) = (either, either);
                    for ((trace, name), &guard) in [(upper, "_a"), (lower, "_b")].into_iter().zip(&board.left_guards) {
                        ports.push((trace, guard, name));
                    }
                }
            }
            (&[a, b], Some(ground)) => ports.extend([(a, ground, "_a"), (b, ground, "_b")]),
            (&[trace], Some(ground)) => ports.push((trace, ground, "")),
            _ => return Err("the line has no plane below it".to_owned()),
        }
        for (plane, x) in [1, 2].into_iter().zip(self.port_x_m()) {
            for &(signal, reference, suffix) in &ports {
                let port = LinePort::new(Axis3D::X, x, signal, reference).margins(margin_across, margin_above);
                let id = scene.add_line_port(port);
                scene.label(id, format!("port{plane}{suffix}"));
            }
        }
        Ok(())
    }

    /// Configures a graded [`Mesher`] matched to this transmission line's cross-section and
    /// frequency band.
    pub fn mesher(&self) -> Result<Mesher, String> {
        self.validate()?;

        let r = self.settings_3d.resolution_m;
        let er_max = self.stackup.max_epsilon_r();
        let n = f64::from(er_max).max(1.0).sqrt();
        let run = self.run_settings();
        let at_resolution = C0_SI / (run.f_max_hz * n * r);
        let (sig_y, board_y) = self.signal_y_spans();
        let z = self.levels()?;
        let rows = self.copper_rows(&z)?;
        let lowest = rows[rows.len() - 1].z().0;
        let reach = match z.plane_above.map(|(bottom, _)| bottom) {
            _ if self.broadside.is_some() => {
                let spaces = self.broadside_spaces(&z)?.into_iter().flatten();
                spaces.map(|(lo, hi)| hi - lo).fold(f64::MAX, f64::min).max(r)
            }
            None => z.signal.0.max(r),
            Some(z_top_lo) => z.signal.0.min((z_top_lo - z.signal.1).max(r)).max(r),
        };
        let z_lo = z.plane_below.map_or(z.board.0.min(lowest) - reach, |(bottom, _)| bottom);
        let z_hi = z.plane_above.map(|(_, top)| top).unwrap_or(z.board.1.max(z.signal.1) + reach);

        let span = |axis: Axis3D, (lo, hi): (f64, f64)| {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            a[axis as usize] = lo;
            b[axis as usize] = hi;
            Aabb::cuboid(a, b)
        };

        let mut mesher = Mesher::new(run.f_max_hz)
            .cells_per_wavelength(LINE_CELLS_PER_WAVELENGTH.min(at_resolution))
            .max_step(span(Axis3D::Z, (z_lo, z_hi)), Axis3D::Z, r)
            .thirds_rule(true)
            .pml_through_axis(Axis3D::X, true, true)
            .pml_through_axis(Axis3D::Y, true, true);

        for &(y0, y1) in &sig_y {
            mesher = mesher.max_step(span(Axis3D::Y, (y0 - reach, y1 + reach)), Axis3D::Y, r);
        }
        if let Some([left_y, right_y]) = self.guard_y_spans() {
            mesher = mesher
                .max_step(span(Axis3D::Y, (left_y.1 - reach, left_y.1 + reach)), Axis3D::Y, r)
                .max_step(span(Axis3D::Y, (right_y.0 - reach, right_y.0 + reach)), Axis3D::Y, r);
        }
        mesher = mesher.max_step(
            span(Axis3D::X, (run.launch_x_m - reach, run.launch_x_m + reach)),
            Axis3D::X,
            r,
        );
        if self.side_lean_m() > 0.0 {
            mesher = self.cut_edges(mesher, &sig_y, &rows)?;
        }
        if let Some(step) = self.hatch_step_m() {
            mesher = mesher
                .max_step(span(Axis3D::X, self.hatched_x_m()), Axis3D::X, step)
                .max_step(span(Axis3D::Y, (0.0, board_y)), Axis3D::Y, step);
            // Openings at 45° cut through cells. Lines at their corners would only make some of those thin
            let scene = self.build()?;
            for (id, op) in scene.shapes() {
                let is_slanted = matches!(op.shape(), Shape::Extruded2d { .. } | Shape::Sheet2d { .. });
                if is_slanted && scene.label_of(id).is_some_and(|label| label.starts_with(OPENING_LABEL)) {
                    mesher = mesher.unanchored(id);
                }
            }
        }
        if self.coplanar_guard.and_then(|g| g.stitching).is_some() {
            mesher.snap_tolerance = 0.4 * r;
            // Both faces of the copper stay, however coarse the cells are
            let thinnest = self.stackup.layers.iter().map(|layer| layer.thickness_m).filter(|&t| t > 0.0);
            mesher.snap_tolerance_z = Some(0.4 * thinnest.fold(r, f64::min));
        }

        let pml_er_eff = if let Some(d_below) = self
            .stackup
            .dielectric_between(self.signal_layer_index, z.plane_below_idx.unwrap_or(self.signal_layer_index))
        {
            if let Some(p_top) = z.plane_above_idx {
                let er_top = self
                    .stackup
                    .dielectric_between(p_top, self.signal_layer_index)
                    .map_or(d_below.effective_er, |d| d.effective_er);
                (0.5 * (d_below.effective_er + er_top)) as f32
            } else {
                (0.5 * (d_below.effective_er + 1.0)) as f32
            }
        } else {
            0.5 * (er_max + 1.0)
        };

        Ok(mesher
            .pml_axis(Axis3D::X, self.settings_3d.pml_cells[0])
            .pml_axis(Axis3D::Y, self.settings_3d.pml_cells[1])
            .pml_axis(Axis3D::Z, self.settings_3d.pml_cells[2])
            .padding_axis(Axis3D::Z, run.air_below_m, run.air_above_m)
            .pml_settings(PmlConfig {
                epsilon_r_eff: pml_er_eff,
                ..PmlConfig::default()
            }))
    }

    /// Puts the bottom edges of etched copper a third of a cell from a grid line inside of it. On a line, an edge acts as
    /// if the copper were wider (@pitfall(PIT-007)). The mesher does that by itself for sheets. Copper that cuts cells may
    /// also end inside of them, but its bounding box would ask for lines at its edges.
    fn cut_edges(&self, mut mesher: Mesher, sig_y: &[(f64, f64)], rows: &[CopperRow]) -> Result<Mesher, String> {
        let scene = self.build()?;
        for (id, op) in scene.shapes() {
            if matches!(op.shape(), Shape::Extruded2d { .. }) {
                mesher = mesher.unanchored(id);
            }
        }
        let r = self.settings_3d.resolution_m;
        let board_y = self.signal_y_spans().1;
        let guards = self.guard_y_spans().into_iter().flatten();
        let copper: Vec<(f64, f64)> = sig_y.iter().copied().chain(guards).collect();
        let mut lines = |axis: Axis3D, lo: f64, hi: f64, step: f64| {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            (a[axis as usize], b[axis as usize]) = (lo, hi);
            mesher = std::mem::replace(&mut mesher, Mesher::new(1.0)).max_step(Aabb::cuboid(a, b), axis, step);
        };
        for &(y0, y1) in &copper {
            // To the copper on the other side of a gap
            let others = copper.iter().flat_map(|&(a, b)| [a - y1, y0 - b]);
            let gap = others.filter(|&gap| gap > 0.0).fold(f64::MAX, f64::min);
            let cell = r.min(0.5 * (y1 - y0)).min(0.5 * gap);
            for (edge, inwards) in [(y0, 1.0), (y1, -1.0)] {
                if edge > 0.0 && edge < board_y {
                    let ends = [edge + inwards * cell / 3.0, edge - inwards * cell * 2.0 / 3.0];
                    lines(Axis3D::Y, ends[0].min(ends[1]), ends[0].max(ends[1]), cell);
                }
            }
        }
        // Its flat sides keep their lines, and so does the solder mask on top
        for row in rows {
            let (lo, hi) = row.z();
            lines(Axis3D::Z, lo, hi, r);
            if let Some(cover) = row.cover.map(|i| &self.stackup.layers[i])
                && matches!(cover.kind, StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, .. })
            {
                let end = row.beyond_top(cover.thickness_m);
                lines(Axis3D::Z, row.top.min(end), row.top.max(end), r);
            }
        }
        Ok(mesher)
    }

    /// [`Self::build`] and [`Self::mesher`] in one.
    pub fn mesh(&self) -> Result<(ContinuousScene, DiscreteScene, MeshReport), String> {
        gpu_common::profile_scope!("Line3d::mesh");
        let scene = self.build()?;
        let mesher = self.mesher()?;
        let (discrete, report) = mesher.mesh(&scene)?;
        Ok((scene, discrete, report))
    }
}
