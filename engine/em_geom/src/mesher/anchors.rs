use gpu_common::primitives::Axis3D;

use crate::{
    error::{GeomError, GeomResult},
    mesher::{GridConfig, MeshPolicy},
    primitive::Aabb,
    scene::GeometryScene,
};

/// Collects, clamps, sorts, and deduplicates anchor coordinates along `axis`.
///
/// Always preserves the exact padded domain endpoints `domain_lo` and `domain_hi` so every
/// Cartesian corner/edge of every primitive inside the domain lies on a grid corner/edge.
///
/// Each op's anchors come from [`MeshPolicy::op_anchors`] when the policy handles that op (for
/// example the time-domain Thirds Rule at 2D metal edges), otherwise from the primitive itself.
pub(crate) fn collect_axis_anchors<P: MeshPolicy + ?Sized>(
    scene: &GeometryScene,
    axis: Axis3D,
    padded_domain: Aabb,
    override_coords: &[f64],
    grid: &GridConfig,
    policy: &P,
) -> GeomResult<Vec<f64>> {
    let snap_tolerance = grid.snap_tolerance;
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
        if !policy.op_anchors(scene, op, axis, padded_domain, grid, &mut raw) {
            op.primitive().collect_anchors(axis, &mut raw);
        }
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
