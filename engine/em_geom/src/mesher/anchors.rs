use gpu_common::primitives::Axis3D;

use crate::{
    error::{GeomError, GeomResult},
    id::EntityId,
    mesher::{GridConfig, MeshPolicy},
    primitive::Aabb,
    scene::GeometryScene,
};

/// What caused a grid anchor (a grid line the mesher was forced to place) to exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AnchorSource {
    /// An end of the padded domain.
    DomainBoundary,
    /// A feature of a CSG op (a primitive face, or a policy anchor such as a Thirds Rule line).
    Op(EntityId),
    /// An endpoint of `GridConfig::overrides[index]`.
    Override(usize),
    /// A face of a semantic feature's locus (port, load, excitation, or observable).
    Feature(EntityId),
}

/// One anchor line on one axis of a [`crate::GradedGrid3D`], with every source that requested
/// it. Sources whose coordinates merged within `snap_tolerance` share one anchor.
#[derive(Clone, Debug, PartialEq)]
pub struct GridAnchor {
    /// Coordinate of the anchor (equal to `lines[axis][line_index]` up to rounding of the
    /// cumulative sum).
    pub coord: f64,
    /// Index into `GradedGrid3D::lines[axis]` (boundary cells included).
    pub line_index: usize,
    /// Sorted, deduplicated sources.
    pub sources: Vec<AnchorSource>,
}

/// Anchors along one axis after merging: coordinates plus their (sorted, unique) sources.
pub(crate) struct AxisAnchors {
    pub coords: Vec<f64>,
    pub sources: Vec<Vec<AnchorSource>>,
}

/// Collects, clamps, sorts, and deduplicates anchor coordinates along `axis`, recording which
/// entity requested each one.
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
    overrides: &[(f64, AnchorSource)],
    grid: &GridConfig,
    policy: &P,
) -> GeomResult<AxisAnchors> {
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

    let mut coords = Vec::with_capacity(scene.ops().len() * 4 + overrides.len() + 2);
    let mut tags = Vec::with_capacity(coords.capacity());
    coords.push(domain_lo);
    coords.push(domain_hi);
    tags.push(AnchorSource::DomainBoundary);
    tags.push(AnchorSource::DomainBoundary);

    for (id, op) in scene.entries() {
        if !policy.op_anchors(scene, op, axis, padded_domain, grid, &mut coords) {
            op.primitive().collect_anchors(axis, &mut coords);
        }
        tags.resize(coords.len(), AnchorSource::Op(id));
    }
    // Feature loci. `scene.validate()` has already checked that they resolve.
    for (id, feature) in scene.feature_entries() {
        if let Some(Ok(b)) = feature.locus().map(|l| l.resolve(scene)) {
            let (lo, hi) = b.axis_range(axis);
            coords.push(lo);
            tags.push(AnchorSource::Feature(id));
            if hi > lo {
                coords.push(hi);
                tags.push(AnchorSource::Feature(id));
            }
        }
    }
    for &(x, src) in overrides {
        coords.push(x);
        tags.push(src);
    }

    // Keep only finite anchors inside `[domain_lo, domain_hi]`. The sort is stable and keys on
    // the coordinate alone, so the merged coordinates do not depend on the sources.
    let mut raw: Vec<(f64, AnchorSource)> = coords
        .into_iter()
        .zip(tags)
        .filter(|&(x, _)| {
            x.is_finite() && x >= domain_lo - snap_tolerance && x <= domain_hi + snap_tolerance
        })
        .collect();
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Merge anchors within `snap_tolerance`, preserving exact `domain_lo` and `domain_hi`. A
    // dropped anchor's source joins the anchor that absorbed it.
    let mut merged: Vec<f64> = Vec::with_capacity(raw.len());
    let mut sources: Vec<Vec<AnchorSource>> = Vec::with_capacity(raw.len());
    let mut hi_sources = Vec::new();
    merged.push(domain_lo);
    sources.push(Vec::new());

    for (x, src) in raw {
        if x <= domain_lo + snap_tolerance {
            sources[0].push(src);
            continue;
        }
        if x >= domain_hi - snap_tolerance {
            hi_sources.push(src);
            continue;
        }
        let prev = *merged.last().expect("merged starts with domain_lo");
        if (x - prev).abs() > snap_tolerance {
            merged.push(x);
            sources.push(vec![src]);
        } else {
            sources.last_mut().expect("parallel to merged").push(src);
        }
    }

    merged.push(domain_hi);
    sources.push(hi_sources);
    for s in &mut sources {
        s.sort_unstable();
        s.dedup();
    }
    Ok(AxisAnchors {
        coords: merged,
        sources,
    })
}
