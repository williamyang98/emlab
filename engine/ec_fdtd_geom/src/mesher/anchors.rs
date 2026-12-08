use gpu_common::primitives::Axis3D;

use crate::{
    error::{GeomError, GeomResult},
    material::MaterialKind,
    mesher::MeshConfig,
    primitive::{Aabb, Primitive, sheet_tangential_axes},
    scene::{CsgOp, GeometryScene},
};

/// Collects, clamps, sorts, and deduplicates anchor coordinates along `axis`.
///
/// Always preserves the exact padded domain endpoints `domain_lo` and `domain_hi` so every
/// Cartesian corner/edge of every primitive inside the domain lies on a Yee grid corner/edge.
///
/// When `thirds_rule.enabled` is `true`, interior tangential edges of zero-thickness 2D PEC
/// sheets (`Primitive::Sheet` + `MaterialKind::Pec`) are anchored with a straddling cell placed
/// 1/3 inside and 2/3 outside the metal edge (@pitfall(PIT-007)).
pub(crate) fn collect_axis_anchors(
    scene: &GeometryScene,
    axis: Axis3D,
    padded_domain: Aabb,
    override_coords: &[f64],
    config: &MeshConfig,
) -> GeomResult<Vec<f64>> {
    let snap_tolerance = config.snap_tolerance;
    let min_cell_size = config.min_cell_size;
    let wavelength_step = config.free_space_max_step();
    let thirds_rule = config.thirds_rule;
    let (domain_lo, domain_hi) = padded_domain.axis_range(axis);
    if !domain_lo.is_finite() || !domain_hi.is_finite() || domain_hi - domain_lo <= snap_tolerance {
        return Err(GeomError::MeshingFailed {
            axis: axis.label(),
            message: format!(
                "Padded domain extent [{domain_lo}, {domain_hi}] is zero or smaller than snap_tolerance ({snap_tolerance}); add padding or explicit domain_bounds"
            ),
        });
    }

    let mut raw = Vec::with_capacity(scene.ops().len() * 4 + override_coords.len() + 2);
    raw.push(domain_lo);
    raw.push(domain_hi);

    for op in scene.ops() {
        if thirds_rule.enabled
            && let CsgOp::Add {
                primitive:
                    Primitive::Sheet {
                        normal,
                        coord,
                        u_range,
                        v_range,
                    },
                material,
                ..
            } = op
            && scene
                .material(*material)
                .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
        {
            let (u_ax, v_ax) = sheet_tangential_axes(*normal);
            if axis == *normal {
                raw.push(*coord);
            } else if axis == u_ax || axis == v_ax {
                let (lo, hi) = if axis == u_ax { *u_range } else { *v_range };
                let span = hi - lo;
                let auto_delta = (span / 6.0).min(wavelength_step * 0.5);
                let delta_e = thirds_rule
                    .edge_resolution
                    .unwrap_or(auto_delta)
                    .min(span * 0.75)
                    .max(min_cell_size);

                // @pitfall(PIT-007): Thirds Rule — place grid lines 2/3 outside and 1/3 inside
                // interior 2D metal edges so Yee cell-center rasterisation starts/ends 1/3 inside.
                let lo_out = lo - (2.0 / 3.0) * delta_e;
                let lo_in = lo + (1.0 / 3.0) * delta_e;
                if lo_out > domain_lo + snap_tolerance {
                    raw.push(lo_out);
                    raw.push(lo_in);
                } else {
                    raw.push(lo);
                }

                let hi_in = hi - (1.0 / 3.0) * delta_e;
                let hi_out = hi + (2.0 / 3.0) * delta_e;
                if hi_out < domain_hi - snap_tolerance {
                    raw.push(hi_in);
                    raw.push(hi_out);
                } else {
                    raw.push(hi);
                }
            }
            continue;
        }
        op.primitive().collect_anchors(axis, &mut raw);
    }
    raw.extend_from_slice(override_coords);

    // Keep only finite anchors inside `[domain_lo, domain_hi]`.
    raw.retain(|&x| {
        x.is_finite() && x >= domain_lo - snap_tolerance && x <= domain_hi + snap_tolerance
    });
    raw.sort_by(|a, b| a.total_cmp(b));

    // Merge anchors within `snap_tolerance`, preserving exact `domain_lo` and `domain_hi`.
    let mut merged: Vec<f64> = Vec::with_capacity(raw.len());
    merged.push(domain_lo);

    for x in raw {
        if x <= domain_lo + snap_tolerance {
            continue;
        }
        if x >= domain_hi - snap_tolerance {
            continue;
        }
        let prev = *merged.last().expect("merged starts with domain_lo");
        if (x - prev).abs() > snap_tolerance {
            merged.push(x);
        }
    }

    merged.push(domain_hi);
    Ok(merged)
}
