//! Overlay elements grouped by the declaration that made them.
//!
//! A meshed scene turns one declared shape into many grid elements: a cylinder of PEC becomes a
//! box of shorted edges per row of its cross-section, a ground plane with an antipad becomes the
//! rectangles that tile around the hole. The [`MeshReport`] records which declaration made each
//! one, so the overlay can show the cylinder as one item with one outline and one label, and its
//! elements only when it is picked.

use std::collections::BTreeMap;

use super::{LumpedOverlay, PecOverlay, SceneOverlay};
use ec_fdtd_3d::{ContinuousScene, MeshReport, SceneId, scene::sheet_tangential_axes};

/// Every PEC sheet and lumped element one declaration produced.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayGroup {
    pub index: usize,
    pub id: SceneId,
    /// The declaration's label, or e.g. `shape #9` without one.
    pub label: String,
    /// "PEC sheet" for sheets, otherwise the first element's kind.
    pub kind_label: String,
    /// Indices into [`SceneOverlay::pec_sheets`].
    pub pec_sheets: Vec<usize>,
    /// Indices into [`SceneOverlay::lumped_elements`].
    pub lumped: Vec<usize>,
    /// Node box covering every member: nodes `offset..=offset + size` (`0` on a flat axis).
    pub offset: [usize; 3],
    pub size: [usize; 3],
}

impl OverlayGroup {
    /// How many elements the group holds.
    pub fn len(&self) -> usize {
        self.pec_sheets.len() + self.lumped.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// e.g. `barrel · PEC ×27`.
    pub fn tag(&self) -> String {
        format!("{} · {} ×{}", self.label, self.kind_label, self.len())
    }
}

/// Node box of a sheet: flat on its normal, its cell ranges across.
fn sheet_nodes(p: &PecOverlay) -> ([usize; 3], [usize; 3]) {
    let (u, v) = sheet_tangential_axes(p.normal);
    let (mut lo, mut hi) = ([0; 3], [0; 3]);
    lo[p.normal as usize] = p.plane_index;
    hi[p.normal as usize] = p.plane_index;
    lo[u as usize] = p.u_range.start;
    hi[u as usize] = p.u_range.end;
    lo[v as usize] = p.v_range.start;
    hi[v as usize] = p.v_range.end;
    (lo, hi)
}

/// Node box of a lumped element: its edges span `size` cells along its direction and `size - 1`
/// across it (they sit on nodes there).
fn element_nodes(e: &LumpedOverlay) -> ([usize; 3], [usize; 3]) {
    let mut hi = e.offset;
    for (a, h) in hi.iter_mut().enumerate() {
        let along = a == e.direction as usize;
        *h += if along {
            e.size[a]
        } else {
            e.size[a].saturating_sub(1)
        };
    }
    (e.offset, hi)
}

impl SceneOverlay {
    /// Groups the PEC sheets and lumped elements by the declaration behind each, from the mesh
    /// `report` of `scene`. A declaration that made two or more elements becomes one
    /// [`OverlayGroup`]; the rest stay as they are. Leaves the overlay ungrouped when its element
    /// lists do not line up with the report (a different mesh). Lumped elements past the report's
    /// own (the ports, which the bake appends) are never grouped.
    pub fn group_by_declaration(&mut self, scene: &ContinuousScene, report: &MeshReport) {
        self.groups.clear();
        for p in &mut self.pec_sheets {
            p.group = None;
        }
        for e in &mut self.lumped_elements {
            e.group = None;
        }
        if self.pec_sheets.len() != report.pec_sheet_sources.len()
            || self.lumped_elements.len() < report.lumped_sources.len()
        {
            return;
        }

        let mut members: BTreeMap<SceneId, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
        for (i, sources) in report.pec_sheet_sources.iter().enumerate() {
            if let Some(&id) = sources.first() {
                members.entry(SceneId::Shape(id)).or_default().0.push(i);
            }
        }
        for (i, sources) in report.lumped_sources.iter().enumerate() {
            if let Some(&id) = sources.first() {
                members.entry(id).or_default().1.push(i);
            }
        }

        for (id, (sheets, lumped)) in members {
            if sheets.len() + lumped.len() < 2 {
                continue;
            }
            let index = self.groups.len();
            let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
            let mut grow = |(a, b): ([usize; 3], [usize; 3])| {
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
            };
            for &i in &sheets {
                let p = &mut self.pec_sheets[i];
                p.group = Some(index);
                grow(sheet_nodes(p));
            }
            for &i in &lumped {
                let e = &mut self.lumped_elements[i];
                e.group = Some(index);
                grow(element_nodes(e));
            }
            let kind_label = match lumped.first() {
                Some(&i) => self.lumped_elements[i].kind_label.clone(),
                None => "PEC sheet".to_owned(),
            };
            let label = scene
                .label_of(id)
                .map_or_else(|| id.to_string(), str::to_owned);
            self.groups.push(OverlayGroup {
                index,
                id,
                label,
                kind_label,
                pec_sheets: sheets,
                lumped,
                offset: lo,
                size: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
            });
        }
    }
}
