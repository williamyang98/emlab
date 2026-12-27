//! [`Line3d`]: building and meshing a line, its launch and its ports.

use std::ops::{Deref, DerefMut};

use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, LinePort, Material, MeshReport, Mesher, Shape, ShapeId, cpml::PmlConfig,
    scene::Profile2d,
};
use gpu_common::primitives::Axis3D;
use line_design::{LineConfig, LineLevels, LineTopology, Settings2d, Settings3d};
use pcb_stackup::{DielectricKind, StackupLayerKind};
use rf_math::C0_SI;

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
/// lower the frequency, to keep 10 of them in a wavelength.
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
/// Etched copper gets straight sides, where its slope is halfway up: each trace has the mean of its top and bottom
/// width.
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

impl Line3d {
    /// Whether both give the same run. A value that follows the board is the same as that value set by hand, and the
    /// settings of the 2D solver don't matter.
    pub fn runs_like(&self, other: &Self) -> bool {
        let resolved = |line: &Self| {
            let mut config = LineConfig { settings_2d: Settings2d::default(), ..line.0.clone() };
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
        let (height_m, launch_m) = match self.levels().ok().filter(|z| z.signal.0 > 0.0) {
            None => (4.0 * r, LAUNCH_HEIGHTS * 4.0 * r),
            Some(z) => match z.plane_above {
                Some((top, _)) => (z.signal.0.min((top - z.signal.1).max(r)), LAUNCH_PLANE_SPACINGS * top),
                None => (z.signal.0, LAUNCH_HEIGHTS * z.signal.0),
            },
        };
        let f_max_hz = line_f_max_hz(height_m, er).min(C0_SI / (10.0 * er.sqrt() * r));
        RunSettings {
            f_max_hz: set.f_max_hz.unwrap_or(f_max_hz),
            port1_from_launch_m: set.port1_from_launch_m.unwrap_or(launch_m.max(14.0 * r)),
            air_below_m: set.air_below_m.unwrap_or(2.0 * r),
            air_above_m: set.air_above_m.unwrap_or(if self.is_stripline() { 2.0 * r } else { 12.0 * r }),
            side_margin_m: set
                .side_margin_m
                .unwrap_or(if self.coplanar_guard.is_some() { 12.0 * r } else { 10.0 * r }),
            launch_x_m: set.launch_x_m.unwrap_or(4.0 * r),
            port_separation_m: set.port_separation_m.unwrap_or(20.0 * r),
            board_past_port2_m: set.board_past_port2_m.unwrap_or(12.0 * r),
            loop_margin_across_m: set.loop_margin_across_m.unwrap_or(2.0 * r),
            loop_margin_above_m: set.loop_margin_above_m.unwrap_or(2.0 * r),
        }
    }

    /// Whether the line can be simulated in 3D. That needs copper on one layer.
    pub fn validate(&self) -> Result<(), String> {
        self.0.validate()?;
        if self.broadside.is_some() {
            return Err("the 3D solver can't do broadside traces yet".to_owned());
        }
        let signal = self.signal_layer_index;
        let has_dielectric = |upper, lower| self.stackup.dielectric_between(upper, lower).is_some();
        if self.plane_below_index().is_some_and(|below| !has_dielectric(signal, below))
            || self.plane_above_index().is_some_and(|above| !has_dielectric(above, signal))
        {
            return Err("there must be a dielectric between the signal layer and each plane".to_owned());
        }
        self.settings_3d.validate()
    }

    /// The heights of the layers, and the index of the plane below the traces.
    fn levels_above_plane(&self) -> Result<(LineLevels, usize), String> {
        let levels = self.levels()?;
        let plane_below = levels.plane_below_idx.ok_or("the line has no plane below it")?;
        Ok((levels, plane_below))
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

    /// The line, its launch and its ports as a [`ContinuousScene`] in metres. All copper is a perfect conductor, as only
    /// that can have slanted sides, see [`Mesher::cut_copper`]. Its conductivity doesn't matter in 3D.
    ///
    /// Stable feature labels:
    /// - Single-ended: `"port1"`, `"port2"`, `"launch_bottom"` (and `"launch_top"` for stripline)
    /// - Differential: `"port1_a"`, `"port1_b"`, `"port2_a"`, `"port2_b"`,
    ///   `"launch_a_bottom"`, `"launch_b_bottom"` (and `"launch_a_top"`, `"launch_b_top"` for stripline)
    pub fn build(&self) -> Result<ContinuousScene, String> {
        gpu_common::profile_scope!("Line3d::build");
        self.validate()?;

        let (sig_y, board_y) = self.signal_y_spans();
        let board_x = self.board_length_m();
        let run = self.run_settings();
        let (z, plane_below_idx) = self.levels_above_plane()?;
        let sig_t = self.signal_thickness_m();
        let lean = self.side_lean_m();
        // Copper with the bottom `span`, or what covers it by `wider` on each side. The end of the board stays upright.
        let etched = |(y0, y1): (f64, f64), (z0, z1): (f64, f64), wider: f64| {
            let (y0, y1) = ((y0 - wider).max(0.0), (y1 + wider).min(board_y));
            if lean == 0.0 {
                return Shape::cuboid([0.0, y0, z0], [board_x, y1, z1]);
            }
            let top = (if y0 > 0.0 { y0 + lean } else { y0 }, if y1 < board_y { y1 - lean } else { y1 });
            let vertices = vec![[y0, z0], [y1, z0], [top.1, z1], [top.0, z1]];
            Shape::Extruded2d { axis: Axis3D::X, range: (0.0, board_x), profile: Profile2d::Polygon { vertices } }
        };

        let mut scene = ContinuousScene::new();

        // Count dielectric layers between signal and bottom ground for stable "substrate" label
        let single_sub_idx = {
            let indices: Vec<usize> = ((self.signal_layer_index + 1)..plane_below_idx)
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
                if idx + 1 == self.signal_layer_index {
                    // Also beside the copper, which is painted on top
                    z0 = z.signal.0;
                    if *kind == DielectricKind::SolderMask {
                        z1 = z0 + mask_m;
                    }
                }
                if z1 <= z0 {
                    continue;
                }
                let material = dielectric_material(material, *epsilon_r, *kind);
                if *kind == DielectricKind::SolderMask && idx + 1 == self.signal_layer_index && sig_t > 0.0 {
                    // As thick over the copper and on its sides as on the bare board
                    let guards = self.guard_y_spans().into_iter().flatten();
                    for (i, span) in sig_y.iter().copied().chain(guards).enumerate() {
                        let hood = etched(span, (z0, z.signal.1 + mask_m), mask_m);
                        let id = scene.add(material.clone(), hood);
                        scene.label(id, format!("coverlay_hood_{i}"));
                    }
                }
                let id = scene.add(material, Shape::cuboid([0.0, 0.0, z0], [board_x, board_y, z1]));
                let label = if Some(idx) == single_sub_idx {
                    "substrate".to_owned()
                } else if *kind == DielectricKind::SolderMask && idx < self.signal_layer_index {
                    "coverlay".to_owned()
                } else {
                    format!("dielectric_{idx}")
                };
                scene.label(id, label);
            }
        }

        // 2. All reference ground planes in the stackup
        let mut ground_bottom_id: Option<ShapeId> = None;
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            if layer.is_plane() {
                let (z0, z1) = z.layer_spans[idx];
                let shape = if layer.thickness_m == 0.0 {
                    Shape::sheet_xy(z0, (0.0, board_x), (0.0, board_y))
                } else {
                    Shape::cuboid([0.0, 0.0, z0], [board_x, board_y, z1])
                };
                let id = scene.add(Material::pec(), shape);
                let name = if idx == plane_below_idx {
                    ground_bottom_id = Some(id);
                    "ground_bottom".to_owned()
                } else if Some(idx) == z.plane_above_idx {
                    "ground_top".to_owned()
                } else {
                    format!("ground_plane_{idx}")
                };
                scene.label(id, name);
            }
        }
        let ground_bottom =
            ground_bottom_id.ok_or_else(|| "missing ground_bottom shape".to_owned())?;

        // 3. Signal trace(s) on the active signal layer
        let add_strip = |scene: &mut ContinuousScene, (y0, y1): (f64, f64), name: &str| -> ShapeId {
            let shape = if sig_t == 0.0 {
                Shape::sheet_xy(z.signal.0, (0.0, board_x), (y0, y1))
            } else {
                etched((y0, y1), z.signal, 0.0)
            };
            let id = scene.add(Material::pec(), shape);
            scene.label(id, name);
            id
        };

        let trace_ids: Vec<ShapeId> = match self.topology {
            LineTopology::SingleEnded { .. } => {
                vec![add_strip(&mut scene, sig_y[0], "trace")]
            }
            LineTopology::DifferentialPair { .. } => {
                vec![
                    add_strip(&mut scene, sig_y[0], "trace_a"),
                    add_strip(&mut scene, sig_y[1], "trace_b"),
                ]
            }
        };

        // 4. Optional coplanar guard traces & ground stitching vias
        if let (Some(guard), Some([left_y, right_y])) = (self.coplanar_guard, self.guard_y_spans())
        {
            add_strip(&mut scene, left_y, "guard_left");
            add_strip(&mut scene, right_y, "guard_right");
            if let Some(vias) = guard.stitching {
                let y_left = left_y.1 - vias.inset_from_edge_m;
                let y_right = right_y.0 + vias.inset_from_edge_m;
                let z_via_lo = z.layer_spans[plane_below_idx].1;
                let z_via_hi = z.plane_above.map(|(bottom, _)| bottom).unwrap_or(z.signal.0);
                let via_h = z_via_hi - z_via_lo;
                let via_zc = 0.5 * (z_via_lo + z_via_hi);
                let mut x = run.launch_x_m + 0.5 * vias.pitch_m;
                let mut idx = 0usize;
                while x < board_x - vias.via_radius_m {
                    for (side, y) in [("left", y_left), ("right", y_right)] {
                        let id = scene.add(
                            Material::pec(),
                            Shape::cylinder(Axis3D::Z, [x, y, via_zc], vias.via_radius_m, via_h),
                        );
                        scene.label(id, format!("guard_via_{side}_{idx}"));
                    }
                    x += vias.pitch_m;
                    idx += 1;
                }
            }
        }

        // 5. Launch source(s)
        let add_launch = |scene: &mut ContinuousScene, (y0, y1): (f64, f64), prefix: &str| {
            let bot_src = scene.add_source(
                Aabb::cuboid([run.launch_x_m, y0, 0.0], [run.launch_x_m, y1, z.signal.0]),
                Axis3D::Z,
            );
            scene.label(bot_src, format!("{prefix}_bottom"));
            if let Some(z_top_lo) = z.plane_above.map(|(bottom, _)| bottom) {
                let top_src = scene.add_source(
                    Aabb::cuboid(
                        [run.launch_x_m, y0, z.signal.1],
                        [run.launch_x_m, y1, z_top_lo],
                    ),
                    Axis3D::Z,
                );
                scene.label(top_src, format!("{prefix}_top"));
            }
        };

        match self.topology {
            LineTopology::SingleEnded { .. } => {
                add_launch(&mut scene, sig_y[0], "launch");
            }
            LineTopology::DifferentialPair { .. } => {
                add_launch(&mut scene, sig_y[0], "launch_a");
                add_launch(&mut scene, sig_y[1], "launch_b");
            }
        }

        // 6. Two measurement planes (`LinePort`s) along `x`
        let mut margin_across = run.loop_margin_across_m;
        if let LineTopology::DifferentialPair { gap_m, .. } = self.topology {
            margin_across = margin_across.min(0.45 * gap_m);
        }
        if let Some(guard) = self.coplanar_guard {
            margin_across = margin_across.min(0.45 * guard.gap_m);
        }
        let margin_above = match z.plane_above.map(|(bottom, _)| bottom) {
            None => run.loop_margin_above_m,
            Some(z_top_lo) => run.loop_margin_above_m.min(0.6 * (z_top_lo - z.signal.1)),
        };

        let [x1, x2] = self.port_x_m();
        match self.topology {
            LineTopology::SingleEnded { .. } => {
                let p1 = scene.add_line_port(
                    LinePort::new(Axis3D::X, x1, trace_ids[0], ground_bottom)
                        .margins(margin_across, margin_above),
                );
                scene.label(p1, "port1");
                let p2 = scene.add_line_port(
                    LinePort::new(Axis3D::X, x2, trace_ids[0], ground_bottom)
                        .margins(margin_across, margin_above),
                );
                scene.label(p2, "port2");
            }
            LineTopology::DifferentialPair { .. } => {
                for (plane_idx, x) in [(1, x1), (2, x2)] {
                    let pa = scene.add_line_port(
                        LinePort::new(Axis3D::X, x, trace_ids[0], ground_bottom)
                            .margins(margin_across, margin_above),
                    );
                    scene.label(pa, format!("port{plane_idx}_a"));
                    let pb = scene.add_line_port(
                        LinePort::new(Axis3D::X, x, trace_ids[1], ground_bottom)
                            .margins(margin_across, margin_above),
                    );
                    scene.label(pb, format!("port{plane_idx}_b"));
                }
            }
        }

        Ok(scene)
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
        let (sig_y, _) = self.signal_y_spans();
        let (z, plane_below_idx) = self.levels_above_plane()?;
        let reach = match z.plane_above.map(|(bottom, _)| bottom) {
            None => z.signal.0.max(r),
            Some(z_top_lo) => z.signal.0.min((z_top_lo - z.signal.1).max(r)).max(r),
        };
        let z_lo = z.layer_spans[plane_below_idx].0;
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
            mesher = self.cut_edges(mesher, &sig_y, z.signal)?;
        }
        if self.coplanar_guard.and_then(|g| g.stitching).is_some() {
            mesher.snap_tolerance = 0.4 * r;
            // Both faces of the copper stay, however coarse the cells are
            let thinnest = self.stackup.layers.iter().map(|layer| layer.thickness_m).filter(|&t| t > 0.0);
            mesher.snap_tolerance_z = Some(0.4 * thinnest.fold(r, f64::min));
        }

        let pml_er_eff = if let Some(d_below) = self
            .stackup
            .dielectric_between(self.signal_layer_index, plane_below_idx)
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
    fn cut_edges(&self, mut mesher: Mesher, sig_y: &[(f64, f64)], signal: (f64, f64)) -> Result<Mesher, String> {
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
        lines(Axis3D::Z, signal.0, signal.1, r);
        if let Some(above) = self.signal_layer_index.checked_sub(1).map(|i| &self.stackup.layers[i])
            && matches!(above.kind, StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, .. })
        {
            lines(Axis3D::Z, signal.1, signal.1 + above.thickness_m, r);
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
