//! [`Mesher::check`]: measures a meshed grid against the PIT-007 rules its mesher has enabled
//! (@pitfall(PIT-007)).
//!
//! [`Mesher::guideline_warnings`] asks whether the *settings* meet PIT-007 (for example at least
//! 10 cells per wavelength). This module asks whether the *grid* delivers what the settings
//! promise. It looks only at the scene, the settings and the finished grid, never at the
//! generator's anchors, so it can judge the generator.
//!
//! | Rule | Checked | What must hold on the grid |
//! |---|---|---|
//! | [`Rule::CellSize`] | always | each cell `<= lambda_min / cells_per_wavelength`, with the highest refractive index of any material in its slab |
//! | [`Rule::Grading`] | always | neighbouring cells within `max_ratio` (within 2 for `max_ratio(1.0)`, which only promises uniform cells per anchor interval) |
//! | [`Rule::PmlClearance`] | `quarter_wave_padding`, `pml_through` | `lambda_max / 4` between the scene's bounds and every PML face that asks for it, and the scene reaching every PML face declared `pml_through` |
//! | [`Rule::ThirdsRule`] | `thirds_rule` | at every straight edge of the final PEC outline on each sheet plane (edges of boxes and sheets, where solid PEC does not continue the metal, except on the domain's edge or on a line that must stay, such as a solid's flat face), the cell straddling the edge lies 1/3 inside the metal, and the rasterised metal ends on its inner line |

use std::fmt;

use gpu_common::primitives::{Axis3D, HasAxis3D};
use ndarray::{Array3, Axis as ArrayAxis};

use super::{C0, FaceSpec, MeshGrid, MeshReport, Mesher, report::SheetPlane, thirds};
use crate::scene::{ContinuousScene, MaterialId, MaterialKind, sheet_tangential_axes};

/// Relative slack on every comparison: grid lines are sums of cell widths and carry rounding.
const REL_TOL: f64 = 1e-6;

/// A PIT-007 rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Rule {
    /// Cells no wider than the local shortest wavelength over `cells_per_wavelength`.
    CellSize,
    /// Neighbouring cells within `max_ratio`.
    Grading,
    /// A quarter of the longest wavelength between the structure and each PML face.
    PmlClearance,
    /// The 1/3 inside, 2/3 outside split at metal edges.
    ThirdsRule,
}

impl Rule {
    pub fn label(self) -> &'static str {
        match self {
            Self::CellSize => "cell size",
            Self::Grading => "grading",
            Self::PmlClearance => "PML clearance",
            Self::ThirdsRule => "thirds rule",
        }
    }
}

/// One place where a grid breaks a rule.
#[derive(Clone, Debug, PartialEq)]
pub struct Violation {
    pub rule: Rule,
    /// The axis and coordinate (metres) it is at, or `None` for a problem with the settings.
    pub at: Option<(Axis3D, f64)>,
    pub message: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.at {
            Some((axis, c)) => write!(
                f,
                "{} at {} = {:.4} mm: {}",
                self.rule.label(),
                axis.label(),
                c * 1e3,
                self.message
            ),
            None => write!(f, "{}: {}", self.rule.label(), self.message),
        }
    }
}

/// Index of `axis` in a `[nz, ny, nx]` array.
fn array_axis(axis: Axis3D) -> ArrayAxis {
    ArrayAxis(match axis {
        Axis3D::X => 2,
        Axis3D::Y => 1,
        Axis3D::Z => 0,
    })
}

impl Mesher {
    /// Every place where `report`'s grid, meshed from `scene` with these settings (by
    /// [`mesh`](Self::mesh) or [`mesh_onto`](Self::mesh_onto)), breaks a PIT-007 rule this mesher
    /// has enabled. Empty when the grid delivers what the settings promise.
    pub fn check(&self, scene: &ContinuousScene, report: &MeshReport) -> Vec<Violation> {
        let m = self.resolved(scene);
        let mut out = Vec::new();
        m.check_cell_size(scene, report, &mut out);
        m.check_grading(&report.grid, &mut out);
        let any = |f: FaceSpec<bool>| Axis3D::ALL.into_iter().any(|a| f.axis(a).0 || f.axis(a).1);
        if any(m.quarter_wave_padding) || any(m.pml_through) {
            m.check_clearance(scene, &report.grid, &mut out);
        }
        if m.thirds_rule {
            m.check_thirds(scene, report, &mut out);
        }
        out
    }

    fn check_cell_size(
        &self,
        scene: &ContinuousScene,
        report: &MeshReport,
        out: &mut Vec<Violation>,
    ) {
        let index = |id: MaterialId| {
            scene
                .material(id)
                .map_or(1.0, |m| m.kind.refractive_index())
        };
        // The highest refractive index of any material sampled in each cell.
        let mut n_cell: Array3<f64> = report.cell_materials.mapv(|m| index(MaterialId(m)));
        for (&[k, j, i], mix) in &report.mixed_cells {
            let n = &mut n_cell[[k, j, i]];
            *n = mix.iter().map(|&(m, _)| index(m)).fold(*n, f64::max);
        }

        let grid = &report.grid;
        for axis in Axis3D::ALL {
            let widths = grid.spacing.get_axis(axis);
            for (idx, slab) in n_cell.axis_iter(array_axis(axis)).enumerate() {
                let n = slab.iter().copied().fold(1.0, f64::max);
                let limit = C0 / (self.f_max_hz * n * self.cells_per_wavelength);
                let w = widths[idx];
                if w > limit * (1.0 + REL_TOL) {
                    out.push(Violation {
                        rule: Rule::CellSize,
                        at: Some((axis, grid.cell_center(axis, idx))),
                        message: format!(
                            "cell {idx} is {:.4} mm wide; refractive index {n:.3} allows \
                             {:.4} mm ({:.1} cells per wavelength at {:.3} GHz)",
                            w * 1e3,
                            limit * 1e3,
                            self.cells_per_wavelength,
                            self.f_max_hz * 1e-9
                        ),
                    });
                }
            }
        }
    }

    fn check_grading(&self, grid: &MeshGrid, out: &mut Vec<Violation>) {
        // `max_ratio(1)` promises uniform cells within each anchor interval only; between
        // intervals PIT-007's ceiling of 2 applies.
        let limit = if self.max_ratio <= 1.0 + 1e-9 {
            2.0
        } else {
            self.max_ratio
        };
        for axis in Axis3D::ALL {
            let widths = grid.spacing.get_axis(axis);
            for (i, w) in widths.windows(2).enumerate() {
                let ratio = w[0].max(w[1]) / w[0].min(w[1]);
                if ratio > limit * (1.0 + REL_TOL) {
                    out.push(Violation {
                        rule: Rule::Grading,
                        at: Some((axis, grid.lines.get_axis(axis)[i + 1])),
                        message: format!(
                            "cells {i} and {} are {:.4} mm and {:.4} mm wide, ratio {ratio:.3} \
                             above {limit:.3}",
                            i + 1,
                            w[0] * 1e3,
                            w[1] * 1e3
                        ),
                    });
                }
            }
        }
    }

    /// Quarter-wave clearance on every PML face that asks for it, and the scene reaching every
    /// PML face declared `pml_through`.
    fn check_clearance(&self, scene: &ContinuousScene, grid: &MeshGrid, out: &mut Vec<Violation>) {
        let Ok(bounds) = scene.bounds() else {
            return;
        };
        let mut missing_f_min = false;
        for axis in Axis3D::ALL {
            let tol = grid.tolerance().max(self.snap_on(axis));
            let lines = grid.lines.get_axis(axis);
            let n = *grid.size.get_axis(axis);
            let (pml_neg, pml_pos) = grid.boundary_cells.axis(axis);
            let (lo, hi) = bounds.axis_range(axis);
            let (q_neg, q_pos) = self.quarter_wave_padding.axis(axis);
            let (t_neg, t_pos) = self.pml_through.axis(axis);
            let faces = [
                (
                    "-",
                    pml_neg,
                    q_neg,
                    t_neg,
                    lines[pml_neg],
                    lo - lines[pml_neg],
                ),
                (
                    "+",
                    pml_pos,
                    q_pos,
                    t_pos,
                    lines[n - pml_pos],
                    lines[n - pml_pos] - hi,
                ),
            ];
            for (sign, cells, quarter, through, face, gap) in faces {
                if cells == 0 {
                    continue;
                }
                let name = format!("{sign}{}", axis.label());
                if through {
                    if gap > tol {
                        out.push(Violation {
                            rule: Rule::PmlClearance,
                            at: Some((axis, face)),
                            message: format!(
                                "the {name} PML is declared pml_through, but the scene stops \
                                 {:.4} mm short of it",
                                gap * 1e3
                            ),
                        });
                    }
                    continue;
                }
                if !quarter {
                    continue;
                }
                let Some(f_min) = self.f_min_hz else {
                    missing_f_min = true;
                    continue;
                };
                let qwave = C0 / (4.0 * f_min);
                if gap < qwave * (1.0 - REL_TOL) {
                    out.push(Violation {
                        rule: Rule::PmlClearance,
                        at: Some((axis, face)),
                        message: format!(
                            "the {name} PML is {:.4} mm from the scene; lambda/4 at {:.3} GHz is \
                             {:.4} mm",
                            gap * 1e3,
                            f_min * 1e-9,
                            qwave * 1e3
                        ),
                    });
                }
            }
        }
        if missing_f_min {
            out.push(Violation {
                rule: Rule::PmlClearance,
                at: None,
                message: "quarter-wave padding is on but no min_frequency is set, so it does \
                          nothing"
                    .to_owned(),
            });
        }
    }

    fn check_thirds(&self, scene: &ContinuousScene, report: &MeshReport, out: &mut Vec<Violation>) {
        let grid = &report.grid;
        let tol = grid.tolerance();
        // Edges closer than 2/3 of the widest straddling cell the mesher may choose to the
        // domain's edge are exempt: their outer line would fall outside.
        let widest = self
            .thirds_edge
            .unwrap_or(0.5 * self.free_space_step())
            .max(self.min_cell);
        // Removals carve a sheet only where a point lies inside them by more than the sheet
        // tolerance, so edge probes step further than that.
        let step = 4.0 * self.sheet_tolerance + tol;
        let is_pec = |m: Option<MaterialId>| {
            m.and_then(|id| scene.material(id))
                .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
        };
        let inner = grid.interior();

        for plane in &report.sheet_planes {
            let normal = plane.normal;
            let coord = grid.lines.get_axis(normal)[plane.plane_index];
            let (u_ax, v_ax) = sheet_tangential_axes(normal);
            for (along, across) in [(u_ax, v_ax), (v_ax, u_ax)] {
                // Candidate edges: faces along `along` of every box and sheet that reaches the
                // plane (curved shapes have no straight edges).
                let mut candidates = Vec::new();
                for op in scene.ops() {
                    let shape = op.shape();
                    let (n_lo, n_hi) = shape.aabb().axis_range(normal);
                    if thirds::straight(shape)
                        && coord >= n_lo - self.sheet_tolerance
                        && coord <= n_hi + self.sheet_tolerance
                    {
                        shape.collect_anchors(along, &mut candidates);
                    }
                }
                candidates.sort_by(f64::total_cmp);
                candidates.dedup_by(|a, b| (*a - *b).abs() <= tol);
                // Edges on a line that must stay (a solid's face, say) keep a plain line.
                let pinned = thirds::fixed_coords(scene, along);
                let pin_tol = tol.max(self.snap_on(along));

                let lines = grid.lines.get_axis(along);
                let (d_lo, d_hi) = (
                    lines[*inner.lo.get_axis(along)],
                    lines[*inner.hi.get_axis(along)],
                );
                // A PEC sheet, or solid PEC just above or below the plane: where a pad covers a
                // trace's end, the metal goes on and there is no edge.
                let metal_at = |t: f64, w: f64| {
                    let uv = if along == u_ax { (t, w) } else { (w, t) };
                    thirds::metal_on_plane(scene, normal, coord, uv, self.sheet_tolerance, step).0
                };
                for e in candidates {
                    if e <= d_lo + tol
                        || e >= d_hi - tol
                        || pinned.iter().any(|p| (p - e).abs() <= pin_tol)
                    {
                        continue;
                    }
                    // The first row where `e` is a metal edge, and which side the metal is on
                    // (+1 above `e`). A seam between two metal sheets is not an edge. A row
                    // counts only if a quarter, half and three quarters across it agree: where
                    // they differ, a curved shape crosses `e` there and the change is its own.
                    let across_lines = grid.lines.get_axis(across);
                    let edge = inner.cell_range(across).find_map(|row| {
                        let (w0, w1) = (across_lines[row], across_lines[row + 1]);
                        let probe = |f: f64| {
                            let w = w0 + f * (w1 - w0);
                            (metal_at(e - step, w), metal_at(e + step, w))
                        };
                        let mid = probe(0.5);
                        if probe(0.25) != mid || probe(0.75) != mid {
                            return None;
                        }
                        match mid {
                            (false, true) => Some((1.0, row)),
                            (true, false) => Some((-1.0, row)),
                            _ => None,
                        }
                    });
                    let Some((side, row)) = edge else {
                        continue;
                    };
                    let room = if side > 0.0 { e - d_lo } else { d_hi - e };
                    if room <= (2.0 / 3.0) * widest + tol {
                        continue;
                    }
                    let edge = MetalEdge {
                        plane,
                        along,
                        is_u: along == u_ax,
                        coord: e,
                        side,
                        row,
                    };
                    if let Some(message) = edge.check(grid, tol, &is_pec) {
                        out.push(Violation {
                            rule: Rule::ThirdsRule,
                            at: Some((along, e)),
                            message: format!(
                                "{message} (sheet plane {} = {:.4} mm)",
                                normal.label(),
                                coord * 1e3
                            ),
                        });
                    }
                }
            }
        }
    }
}

/// A straight edge of the PEC outline on one sheet plane.
struct MetalEdge<'a> {
    plane: &'a SheetPlane,
    /// The axis the edge is crossed along.
    along: Axis3D,
    /// `along` is the plane's `u` axis.
    is_u: bool,
    coord: f64,
    /// `+1` when the metal lies above `coord` on `along`, `-1` when below.
    side: f64,
    /// A cell row across the edge where it exists.
    row: usize,
}

impl MetalEdge<'_> {
    /// Why the grid breaks the thirds rule at this edge, or `None`.
    fn check(
        &self,
        grid: &MeshGrid,
        tol: f64,
        is_pec: &impl Fn(Option<MaterialId>) -> bool,
    ) -> Option<String> {
        let lines = grid.lines.get_axis(self.along);
        let e = self.coord;
        if grid.nearest_line(self.along, e).1.abs() <= tol {
            return Some("a grid line lies on the edge".to_owned());
        }
        // The cell straddling the edge: lines[cell] < e < lines[cell + 1].
        let cell = lines.partition_point(|&l| l < e) - 1;
        let width = lines[cell + 1] - lines[cell];
        let inside = if self.side > 0.0 {
            lines[cell + 1] - e
        } else {
            e - lines[cell]
        };
        let fraction = inside / width;
        if (fraction - 1.0 / 3.0).abs() > REL_TOL {
            return Some(format!(
                "the straddling cell ({:.4} mm) lies {:.1}% inside the metal, not 33.3%",
                width * 1e3,
                fraction * 100.0
            ));
        }
        let metal = |c: usize| {
            let (iu, iv) = if self.is_u {
                (c, self.row)
            } else {
                (self.row, c)
            };
            is_pec(self.plane.get(iu, iv))
        };
        // The next cell on the metal side, if the grid has one.
        let next = if self.side > 0.0 {
            Some(cell + 1).filter(|&c| c < lines.len() - 1)
        } else {
            cell.checked_sub(1)
        };
        if metal(cell) || !next.is_some_and(metal) {
            return Some(
                "the rasterised metal does not end on the straddling cell's inner line".to_owned(),
            );
        }
        None
    }
}
