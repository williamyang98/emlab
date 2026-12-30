//! [`Line2d`]: building, meshing and solving the cross-section of a line.

use std::ops::{Deref, DerefMut};

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, DiscreteScene2d, Material2d, MeshReport2d, Meshed2d, Mesher2d, Shape2d, Solve2d,
};
use line_design::{CoplanarGuard, LineConfig, LineLevels, LineTopology};
use pcb_stackup::{DielectricKind, StackupLayer, StackupLayerKind};
use planar_mom::PlanarLine;

use crate::hatched::{LineResults2d, with_hatches};

/// A [`LineConfig`] for the 2D solver, which uses its [`settings_2d`](LineConfig::settings_2d).
///
/// Guards are held at ground, as if stitched to the plane below all along the line. The cross-section always has solid
/// planes. What the openings of hatched ones change comes on top of its results, see [`Self::planar`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line2d(pub LineConfig);

impl Deref for Line2d {
    type Target = LineConfig;

    fn deref(&self) -> &LineConfig {
        &self.0
    }
}

impl DerefMut for Line2d {
    fn deref_mut(&mut self) -> &mut LineConfig {
        &mut self.0
    }
}

/// A signal layer that carries copper.
pub(crate) struct SignalRow {
    /// Index in the stackup.
    layer: usize,
    /// The side of the copper that was not etched, and is the widest.
    y_base: f64,
    y_top: f64,
    /// Index of the layer that covers the copper, if there is one.
    cover: Option<usize>,
}

impl SignalRow {
    fn thickness_m(&self) -> f64 {
        (self.y_top - self.y_base).abs()
    }

    /// The height `h` above the base, in the direction in which the copper was plated.
    fn y_at(&self, h: f64) -> f64 {
        self.y_base + if self.y_top < self.y_base { -h } else { h }
    }
}

/// One piece of copper on a signal layer: a trace or a guard.
pub(crate) struct LayerCopper {
    name: String,
    /// Which of the line's [`SignalRow`]s it is on.
    row: usize,
    /// Index of its signal net, or `None` for a guard.
    pub signal: Option<usize>,
    /// Left and right edge at the bottom of the copper.
    pub x: [f64; 2],
    /// How far the left and right side lean inwards from the bottom of the copper to its top.
    pub lean: [f64; 2],
}

impl LayerCopper {
    /// The cross-section on `row`: a sheet if that has no thickness.
    fn shape(&self, row: &SignalRow) -> Shape2d {
        let [x0, x1] = self.x;
        if row.thickness_m() <= 1e-12 {
            Shape2d::segment([x0, row.y_base], [x1, row.y_base])
        } else {
            Self::sloped(self.x, [x0 + self.lean[0], x1 - self.lean[1]], row.y_base, row.y_top)
        }
    }

    /// The solder mask over the copper: `h` thick on top and, measured along the board, on the
    /// sides, which keep the copper's slope. It ends at `±x_max`.
    fn mask_shape(&self, row: &SignalRow, h: f64, x_max: f64) -> Shape2d {
        let t = row.thickness_m();
        let bottom = [self.x[0] - h, self.x[1] + h];
        // Never narrower than the top of the copper, however flat the slope
        let lean = self.lean.map(|l| (l * (t + h) / t).min(l + h));
        let top = [bottom[0] + lean[0], bottom[1] - lean[1]];
        let clip = |x: [f64; 2]| x.map(|x| x.clamp(-x_max, x_max));
        Self::sloped(clip(bottom), clip(top), row.y_base, row.y_at(t + h))
    }

    fn sloped(bottom: [f64; 2], top: [f64; 2], y_base: f64, y_top: f64) -> Shape2d {
        if bottom == top {
            let (y_lo, y_hi) = (y_base.min(y_top), y_base.max(y_top));
            return Shape2d::rect([bottom[0], y_lo], [bottom[1], y_hi]);
        }
        Shape2d::polygon(vec![
            [bottom[0], y_base],
            [bottom[1], y_base],
            [top[1], y_top],
            [top[0], y_top],
        ])
    }
}

fn dielectric_material(layer: &StackupLayer, kind: DielectricKind, stripe_idx: usize) -> Material2d {
    let color = match kind {
        DielectricKind::Dielectric if stripe_idx.is_multiple_of(2) => [0.16, 0.45, 0.24, 0.55],
        DielectricKind::Dielectric => [0.22, 0.54, 0.30, 0.50],
        DielectricKind::SolderMask => [0.10, 0.52, 0.42, 0.45],
    };
    Material2d::dielectric(&layer.name, layer.epsilon_r().map_or(1.0, f64::from), color)
        .with_loss_tangent(layer.loss_tangent().map_or(0.0, f64::from))
}

impl Line2d {
    /// Whether the line can be solved in 2D.
    pub fn validate(&self) -> Result<(), String> {
        // Guards are ground all along the line here, with or without vias. Those only matter on a hatched plane
        let mut line = self.0.clone();
        if let Some(guard) = &mut line.coplanar_guard
            && !self.is_hatched()
        {
            guard.stitching = None;
        }
        line.validate()?;
        if let Some(planar) = self.planar()? {
            planar.validate()?;
        }
        self.settings_2d.validate()?;
        let is_flood = self.coplanar_guard.is_some_and(|guard| guard.guard_width_m.is_none());
        let thickness = |layer: usize| self.stackup.layers[layer].thickness_m;
        let thickest = self.signal_layers()?.into_iter().map(thickness).fold(0.0, f64::max);
        let lean = self.side_lean_at_m(thickest);
        if is_flood && lean > 0.0 && self.settings_2d.side_margin_m <= lean {
            return Err("side_margin_m must be wider than the slope of the guards".to_owned());
        }
        Ok(())
    }

    /// The signal layers that carry copper, from the top.
    pub(crate) fn signal_rows(&self, levels: &LineLevels) -> Result<Vec<SignalRow>, String> {
        let rows = self.signal_layers()?.into_iter().enumerate().map(|(i, layer)| {
            let (y_lo, y_hi) = levels.layer_spans[layer];
            if i == 0 {
                SignalRow { layer, y_base: y_lo, y_top: y_hi, cover: layer.checked_sub(1) }
            } else {
                // Plated onto the other side of the core
                let cover = Some(layer + 1).filter(|&idx| idx < self.stackup.layers.len());
                SignalRow { layer, y_base: y_hi, y_top: y_lo, cover }
            }
        });
        Ok(rows.collect())
    }

    /// The traces and guards on `rows`, in a model that reaches to `±board_half_x`.
    pub(crate) fn layer_copper(&self, rows: &[SignalRow], board_half_x: f64) -> Vec<LayerCopper> {
        let offset = self.broadside.map_or(0.0, |b| b.offset_m);
        let mut copper = Vec::new();
        for (row, signal_row) in rows.iter().enumerate() {
            let lean = self.side_lean_at_m(signal_row.thickness_m());
            let is_lower = row > 0;
            let shift = match (self.broadside, is_lower) {
                (None, _) => 0.0,
                (Some(_), false) => -0.5 * offset,
                (Some(_), true) => 0.5 * offset,
            };
            let name = |name: &str| format!("{name}{}", if is_lower { "_lower" } else { "" });
            let mut trace = |signal: usize, x_center: f64, width_m: f64| {
                let x_center = x_center + shift;
                copper.push(LayerCopper {
                    name: name(match signal {
                        _ if !self.is_coupled() => "trace",
                        0 => "trace_p",
                        _ => "trace_n",
                    }),
                    row,
                    signal: Some(signal),
                    x: [x_center - 0.5 * width_m, x_center + 0.5 * width_m],
                    lean: [lean; 2],
                });
            };
            let signal_half = match self.topology {
                LineTopology::SingleEnded { width_m } => {
                    trace(row, 0.0, width_m);
                    0.5 * width_m
                }
                LineTopology::DifferentialPair { width_m, gap_m } => {
                    let xc = 0.5 * (gap_m + width_m);
                    trace(row, -xc, width_m);
                    trace(1 - row, xc, width_m);
                    0.5 * gap_m + width_m
                }
            };
            let Some(guard) = self.coplanar_guard else { continue };
            for (side, side_name) in [(-1.0, "guard_left"), (1.0, "guard_right")] {
                let inner = shift + side * (signal_half + guard.gap_m);
                // A flood goes on past the model, so it has no outer side that could lean
                let (outer, outer_lean) = match guard.guard_width_m {
                    Some(w) => (inner + side * w, lean),
                    None => (side * board_half_x, 0.0),
                };
                if side * (outer - inner) <= 0.0 {
                    continue;
                }
                let (x, lean) = if side < 0.0 {
                    ([outer, inner], [outer_lean, lean])
                } else {
                    ([inner, outer], [lean, outer_lean])
                };
                copper.push(LayerCopper { name: name(side_name), row, signal: None, x, lean });
            }
        }
        copper
    }

    /// Half-width of the active conductor ensemble (signal traces + optional guards).
    fn conductor_half_width(&self) -> f64 {
        let shift = self.broadside.map_or(0.0, |b| 0.5 * b.offset_m.abs());
        let sig_half = shift + match self.topology {
            LineTopology::SingleEnded { width_m } => 0.5 * width_m,
            LineTopology::DifferentialPair { width_m, gap_m } => 0.5 * gap_m + width_m,
        };
        match self.coplanar_guard {
            Some(CoplanarGuard {
                gap_m,
                guard_width_m: Some(gw),
                ..
            }) => sig_half + gap_m + gw,
            Some(CoplanarGuard {
                gap_m,
                guard_width_m: None,
                ..
            }) => sig_half + gap_m,
            None => sig_half,
        }
    }

    /// Builds the 2D Cartesian [`ContinuousScene2d`] in metres.
    pub fn build(&self) -> Result<ContinuousScene2d, String> {
        self.validate()?;
        let levels = self.levels()?;

        let board_half_x = self.conductor_half_width() + self.settings_2d.side_margin_m;
        let rows = self.signal_rows(&levels)?;
        let copper = self.layer_copper(&rows, board_half_x);
        let mut scene = ContinuousScene2d::cartesian();

        let gnd = scene.add_net("gnd");
        let sig_nets = if self.is_coupled() {
            vec![scene.add_net("sig_p"), scene.add_net("sig_n")]
        } else {
            vec![scene.add_net("sig")]
        };

        // 1. Dielectric layers across the board width (including prepreg/resin filling buried
        //    copper signal layers when a dielectric layer lies directly on the copper,
        //    and conformal soldermask draping over surface signal traces and guards).
        let mut diel_stripe = 0usize;
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Dielectric { kind, .. } = layer.kind {
                let (mut y0, mut y1) = levels.layer_spans[idx];
                let covered = rows
                    .iter()
                    .position(|row| row.cover == Some(idx) && row.thickness_m() > 1e-12);
                let stripe = diel_stripe;
                if kind == DielectricKind::Dielectric {
                    diel_stripe += 1;
                }
                if let Some(row_idx) = covered
                    && kind == DielectricKind::SolderMask
                {
                    let row = &rows[row_idx];
                    let h_mask = (y1 - y0).max(0.0);
                    let mat = dielectric_material(layer, kind, stripe);
                    // Base coat on bare substrate outside/between traces
                    if h_mask > 0.0 {
                        let y_coat = row.y_at(h_mask);
                        let shape = Shape2d::rect(
                            [-board_half_x, row.y_base.min(y_coat)],
                            [board_half_x, row.y_base.max(y_coat)],
                        );
                        let id = scene.add_dielectric(mat.clone(), shape);
                        scene.label(id, layer.name.clone());
                    }
                    // The coat over each trace and guard
                    for piece in copper.iter().filter(|piece| piece.row == row_idx) {
                        let shape = piece.mask_shape(row, h_mask, board_half_x);
                        let id = scene.add_dielectric(mat.clone(), shape);
                        let part = if piece.signal.is_none() { "guard_hood" } else { "hood" };
                        scene.label(id, format!("{}_{part}", layer.name));
                    }
                    continue;
                }

                if let Some(row_idx) = covered {
                    // Fills the space around the copper
                    y0 = y0.min(rows[row_idx].y_base);
                    y1 = y1.max(rows[row_idx].y_base);
                }
                if y1 > y0 {
                    let mat = dielectric_material(layer, kind, stripe);
                    let id = scene.add_dielectric(
                        mat,
                        Shape2d::rect([-board_half_x, y0], [board_half_x, y1]),
                    );
                    scene.label(id, layer.name.clone());
                }
            }
        }

        // 2. Reference ground planes (bottom and optional top)
        for &plane_idx in &[levels.plane_below_idx, levels.plane_above_idx] {
            if let Some(idx) = plane_idx {
                let (y0, y1) = levels.layer_spans[idx];
                let shape = if (y1 - y0).abs() <= 1e-12 {
                    Shape2d::segment([-board_half_x, y0], [board_half_x, y0])
                } else {
                    Shape2d::rect([-board_half_x, y0], [board_half_x, y1])
                };
                let id = scene.add_conductor(gnd, shape);
                scene.label(id, format!("L{idx} {}", self.stackup.layers[idx].name));
            }
        }

        // 3. Signal trace(s) and coplanar guards on their signal layers
        for piece in &copper {
            let net = piece.signal.map_or(gnd, |signal| sig_nets[signal]);
            let id = scene.add_conductor(net, piece.shape(&rows[piece.row]));
            scene.label(id, piece.name.clone());
        }

        Ok(scene)
    }

    /// The graded [`Mesher2d`] for [`Self::build`]'s scene.
    pub fn mesher(&self) -> Result<Mesher2d, String> {
        self.validate()?;
        let levels = self.levels()?;
        let settings = &self.settings_2d;
        let fine_half_x = self.conductor_half_width()
            + match self.coplanar_guard {
                Some(g) => g.gap_m,
                None => 0.5 * self.conductor_half_width().max(settings.resolution_m * 4.0),
            };
        let rows = self.signal_rows(&levels)?;
        let lowest = &rows[rows.len() - 1];
        // The field reaches about as far into open air as it does to the other conductor
        let reach = (levels.signal.0 - levels.plane_below.map(|(_, top)| top).unwrap_or(lowest.y_base))
            .max(4.0 * settings.resolution_m);
        let fine_y_lo = levels.plane_below.map(|(_, top)| top).unwrap_or(lowest.y_top - reach);
        let fine_y_hi = levels.plane_above.map(|(bottom, _)| bottom).unwrap_or(levels.signal.1 + reach);

        let fine_box = Aabb2d::new(
            [-fine_half_x, fine_y_lo],
            [fine_half_x, fine_y_hi],
        );

        let mut mesher = Mesher2d::new()
            .max_cell(settings.max_cell_m)
            .max_ratio(settings.max_ratio)
            .padding_axis(Axis2d::X, 0.0, 0.0)
            .padding_axis(Axis2d::Y, settings.air_below_m, settings.air_above_m)
            .refine(fine_box, settings.resolution_m)
            .corner_cell(settings.resolution_m / 8.0);

        // At least two cells across thin copper
        for row in rows.iter().filter(|row| row.thickness_m() > 1e-12) {
            let (y_lo, y_hi) = levels.layer_spans[row.layer];
            let cu_box =
                Aabb2d::new([-fine_half_x, y_lo], [fine_half_x, y_hi]);
            mesher = mesher.min_cells(cu_box, Axis2d::Y, 2);
        }

        Ok(mesher)
    }

    /// [`Self::build`] and [`Self::mesher`] in one.
    pub fn mesh(&self) -> Result<(ContinuousScene2d, DiscreteScene2d, MeshReport2d), String> {
        let scene = self.build()?;
        let mesher = self.mesher()?;
        let (discrete, report) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
        Ok((scene, discrete, report))
    }

    /// Meshes the cross-section. Then `run` or `start` the solve.
    pub fn prepare(&self) -> Result<Solve2d<LineResults2d>, String> {
        self.prepare_meshed(self.mesh()?)
    }

    /// [`Self::prepare`] for a cross-section that is already meshed, such as the one this line builds with more shapes
    /// added to it. It must have the nets of [`Self::build`]. What hatched planes change is that of [`Self::planar`], so
    /// it doesn't know such shapes.
    pub fn prepare_meshed(&self, meshed: Meshed2d) -> Result<Solve2d<LineResults2d>, String> {
        self.prepare_with(meshed, self.planar()?)
    }

    /// [`Self::prepare_meshed`] with another line from above than [`Self::planar`], such as one with smaller cells, or
    /// `None` to leave the planes solid. The same as [`with_hatches`] with its effect.
    pub fn prepare_with(&self, meshed: Meshed2d, planar: Option<PlanarLine>) -> Result<Solve2d<LineResults2d>, String> {
        let signals: &[&str] = if self.is_coupled() { &["sig_p", "sig_n"] } else { &["sig"] };
        let solve = Solve2d::tem(meshed, "gnd", signals)?;
        Ok(match planar {
            None => solve.map(|cut| Ok(LineResults2d { cut, hatch: None })),
            Some(planar) => solve.with_work(
                planar,
                |line| line.hatch_effect(),
                PlanarLine::start,
                with_hatches,
            ),
        })
    }

    /// Meshes and solves the line on this thread.
    pub fn solve(&self) -> Result<LineResults2d, String> {
        self.prepare()?.run()
    }
}
