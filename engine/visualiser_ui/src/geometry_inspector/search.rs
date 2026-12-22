// @design(pcb_visualisation)
//! Unified Right-Dock `Search & Filter` panel for the 3D workbench.
//!
//! Searches **Ports & Probes** whether or not a [`ContinuousScene`] is attached, and adds
//! **Nets**, **Layers**, **Roles**, and **Shapes** filtering/highlighting when a declared scene
//! is present.

use std::collections::HashSet;

use ec_fdtd_3d::{
    Aabb, ContinuousScene, LumpedKind, Measure, SceneId, ShapeRole, scene::CsgOp,
};

use super::{GeometryInspector, rgba_to_color32};
use crate::{
    overlays::{OverlayHighlight, OverlayVisibility, SceneOverlay},
    ui::{
        chrome::{card, section_header},
        theme::{Tone, icon_text, icons, tone_text},
    },
};

/// Quick-filter category chip in the Search panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SearchFilterChip {
    #[default]
    All,
    PortsAndProbes,
    Lumped,
    Nets,
    Layers,
    Roles,
}

impl SearchFilterChip {
    const ALL: [Self; 6] = [
        Self::All,
        Self::PortsAndProbes,
        Self::Lumped,
        Self::Nets,
        Self::Layers,
        Self::Roles,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::PortsAndProbes => "Ports & Probes",
            Self::Lumped => "Lumped",
            Self::Nets => "Nets",
            Self::Layers => "Layers",
            Self::Roles => "Roles",
        }
    }
}

/// Persistent UI state for the Right-Dock `Search` panel.
#[derive(Clone, Debug, Default)]
pub(crate) struct SearchPanelState {
    pub query: String,
    pub chip: SearchFilterChip,
}

/// Parsed search query supporting optional structured prefixes (`net:`, `layer:`, `role:`,
/// `type:`) alongside case-insensitive free-text terms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ParsedQuery {
    pub net: Option<String>,
    pub layer: Option<String>,
    pub role: Option<String>,
    pub kind: Option<String>,
    pub terms: Vec<String>,
}

impl ParsedQuery {
    pub(crate) fn parse(raw: &str) -> Self {
        let mut out = Self::default();
        for token in raw.split_whitespace() {
            let lower = token.to_ascii_lowercase();
            if let Some(v) = lower.strip_prefix("net:") {
                if !v.is_empty() {
                    out.net = Some(v.to_owned());
                }
            } else if let Some(v) = lower.strip_prefix("layer:") {
                if !v.is_empty() {
                    out.layer = Some(v.to_owned());
                }
            } else if let Some(v) = lower.strip_prefix("role:") {
                if !v.is_empty() {
                    out.role = Some(v.to_owned());
                }
            } else if let Some(v) = lower.strip_prefix("type:") {
                if !v.is_empty() {
                    out.kind = Some(v.to_owned());
                }
            } else if !lower.is_empty() {
                out.terms.push(lower);
            }
        }
        out
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.net.is_none()
            && self.layer.is_none()
            && self.role.is_none()
            && self.kind.is_none()
            && self.terms.is_empty()
    }

    fn matches_terms(&self, haystack: &str) -> bool {
        if self.terms.is_empty() {
            return true;
        }
        let h = haystack.to_ascii_lowercase();
        self.terms.iter().all(|t| h.contains(t.as_str()))
    }

    fn matches_net(&self, net: &str) -> bool {
        if self.layer.is_some() || self.role.is_some() || self.kind.is_some() {
            return false;
        }
        let lower = net.to_ascii_lowercase();
        self.net.as_deref().is_none_or(|q| lower.contains(q)) && self.matches_terms(&lower)
    }

    fn matches_layer(&self, layer: &str) -> bool {
        if self.net.is_some() || self.role.is_some() || self.kind.is_some() {
            return false;
        }
        let lower = layer.to_ascii_lowercase();
        self.layer.as_deref().is_none_or(|q| lower.contains(q)) && self.matches_terms(&lower)
    }

    fn matches_role(&self, role: ShapeRole) -> bool {
        if self.net.is_some() || self.layer.is_some() || self.kind.is_some() {
            return false;
        }
        let lower = role.label().to_ascii_lowercase();
        self.role.as_deref().is_none_or(|q| lower.contains(q)) && self.matches_terms(&lower)
    }

    fn matches_port_or_probe(&self, kind_badge: &str, text: &str) -> bool {
        if self.net.is_some() || self.layer.is_some() || self.role.is_some() {
            return false;
        }
        let kb = kind_badge.to_ascii_lowercase();
        if let Some(k) = self.kind.as_deref()
            && !kb.contains(k)
        {
            return false;
        }
        let combined = format!("{kb} {text}");
        self.matches_terms(&combined)
    }

    fn matches_lumped(&self, kind_badge: &str, text: &str) -> bool {
        if self.net.is_some() || self.layer.is_some() || self.role.is_some() {
            return false;
        }
        let kb = kind_badge.to_ascii_lowercase();
        if let Some(k) = self.kind.as_deref() {
            let kind_ok = "load".contains(k)
                || "lumped".contains(k)
                || kb.contains(k)
                || text.to_ascii_lowercase().contains(k);
            if !kind_ok {
                return false;
            }
        }
        let combined = format!("load lumped {kb} {text}");
        self.matches_terms(&combined)
    }

    fn matches_shape(
        &self,
        label: &str,
        net: Option<&str>,
        layer: Option<&str>,
        role: ShapeRole,
    ) -> bool {
        if let Some(k) = self.kind.as_deref()
            && !"shape".contains(k)
        {
            return false;
        }
        if let Some(n) = self.net.as_deref()
            && !net.is_some_and(|v| v.to_ascii_lowercase().contains(n))
        {
            return false;
        }
        if let Some(l) = self.layer.as_deref()
            && !layer.is_some_and(|v| v.to_ascii_lowercase().contains(l))
        {
            return false;
        }
        if let Some(r) = self.role.as_deref()
            && !role.label().to_ascii_lowercase().contains(r)
        {
            return false;
        }
        let combined = format!(
            "{label} {} {} {}",
            net.unwrap_or(""),
            layer.unwrap_or(""),
            role.label()
        );
        self.matches_terms(&combined)
    }
}

/// One unified row in the **Ports & Probes** section (works with or without a `ContinuousScene`).
struct PortProbeRow {
    badge: &'static str,
    tone: Tone,
    label: String,
    detail: String,
    scene_id: Option<SceneId>,
    overlay_hl: Option<OverlayHighlight>,
    aabb: Option<Aabb>,
}

fn feature_badge_and_tone(id: SceneId) -> (&'static str, Tone) {
    match id {
        SceneId::Port(_) | SceneId::LinePort(_) => ("Port", Tone::Active),
        SceneId::Source(_) => ("Src", Tone::Warn),
        SceneId::Probe(_) => ("Probe", Tone::Pass),
        SceneId::FarField(_) => ("NTFF", Tone::Neutral),
        SceneId::Load(_) => ("Load", Tone::Neutral),
        SceneId::Shape(_) => ("Shape", Tone::Neutral),
    }
}

fn format_si_trim(val: f64, unit: &str) -> String {
    let abs = val.abs();
    let (scaled, prefix) = if abs >= 1e6 {
        (val * 1e-6, "M")
    } else if abs >= 1e3 {
        (val * 1e-3, "k")
    } else if abs >= 1.0 || abs == 0.0 {
        (val, "")
    } else if abs >= 1e-3 {
        (val * 1e3, "m")
    } else if abs >= 1e-6 {
        (val * 1e6, "µ")
    } else if abs >= 1e-9 {
        (val * 1e9, "n")
    } else if abs >= 1e-12 {
        (val * 1e12, "p")
    } else {
        (val * 1e15, "f")
    };
    let s = if (scaled - scaled.round()).abs() < 1e-2 {
        format!("{:.0}", scaled)
    } else {
        format!("{:.2}", scaled)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    };
    format!("{s} {prefix}{unit}")
}

fn format_lumped_kind(kind: LumpedKind) -> (&'static str, String) {
    match kind {
        LumpedKind::Resistor(r) => ("R", format_si_trim(f64::from(r), "Ω")),
        LumpedKind::Capacitor(c) => ("C", format_si_trim(f64::from(c), "F")),
        LumpedKind::Inductor(l) => ("L", format_si_trim(f64::from(l), "H")),
        LumpedKind::Pec => ("PEC", "PEC".to_owned()),
        LumpedKind::ParallelRlc { .. } => ("RLC", "Parallel RLC".to_owned()),
    }
}

fn format_measure(m: Measure) -> String {
    match m {
        Measure::Electric(ax, red) => format!("Near-field E{ax:?} ({red:?})"),
        Measure::Magnetic(ax, red) => format!("Near-field H{ax:?} ({red:?})"),
        Measure::Voltage(ax) => format!("Voltage V{ax:?}"),
        Measure::Current(ax) => format!("Current I{ax:?}"),
    }
}

/// One clickable lowered solver primitive belonging to a selected `Port` or `LinePort`.
#[derive(Clone, Debug)]
struct LoweredSubElement {
    label: String,
    highlight: OverlayHighlight,
    aabb: Option<Aabb>,
}

fn cell_box_aabb(
    report: &ec_fdtd_3d::MeshReport,
    offset: [usize; 3],
    size: [usize; 3],
) -> Option<Aabb> {
    let lines = &report.grid.lines;
    let x0 = *lines.x.get(offset[0])?;
    let y0 = *lines.y.get(offset[1])?;
    let z0 = *lines.z.get(offset[2])?;
    let x1 = *lines.x.get((offset[0] + size[0]).min(lines.x.len() - 1))?;
    let y1 = *lines.y.get((offset[1] + size[1]).min(lines.y.len() - 1))?;
    let z1 = *lines.z.get((offset[2] + size[2]).min(lines.z.len() - 1))?;
    Some(Aabb::new([x0, y0, z0].into(), [x1, y1, z1].into()))
}

fn collect_port_lowered_overlays(
    discrete: &ec_fdtd_3d::DiscreteScene,
    report: &ec_fdtd_3d::MeshReport,
    overlay: &SceneOverlay,
    id: SceneId,
) -> Vec<LoweredSubElement> {
    let mut out = Vec::new();
    match id {
        SceneId::Port(pid) => {
            let Some(spec) = discrete.ports.get(pid.index()) else {
                return out;
            };
            let off = [
                spec.offset.x as usize,
                spec.offset.y as usize,
                spec.offset.z as usize,
            ];
            let sz = [
                spec.size.x as usize,
                spec.size.y as usize,
                spec.size.z as usize,
            ];
            if spec.driven
                && let Some(src) = overlay
                    .sources
                    .iter()
                    .find(|s| s.offset == off && s.size == sz && s.direction == spec.direction)
            {
                out.push(LoweredSubElement {
                    label: format!("Source ({:?})", src.direction),
                    highlight: OverlayHighlight::Source(src.index),
                    aabb: cell_box_aabb(report, src.offset, src.size),
                });
            }
            if let Some(lmp) = overlay
                .lumped_elements
                .iter()
                .find(|e| e.offset == off && e.size == sz && e.direction == spec.direction)
            {
                out.push(LoweredSubElement {
                    label: format!("Resistor ({})", lmp.kind_label),
                    highlight: OverlayHighlight::Lumped(lmp.index),
                    aabb: cell_box_aabb(report, lmp.offset, lmp.size),
                });
            }
            let v_name = spec.voltage_probe().spec.label;
            if let Some(vp) = overlay.probes.iter().find(|p| p.label == v_name) {
                out.push(LoweredSubElement {
                    label: format!("V probe ({})", vp.field_short()),
                    highlight: OverlayHighlight::Probe(vp.id),
                    aabb: cell_box_aabb(report, vp.offset, vp.size),
                });
            }
            let i_name = spec.current_probe().spec.label;
            if let Some(ip) = overlay.probes.iter().find(|p| p.label == i_name) {
                out.push(LoweredSubElement {
                    label: format!("I probe ({})", ip.field_short()),
                    highlight: OverlayHighlight::Probe(ip.id),
                    aabb: cell_box_aabb(report, ip.offset, ip.size),
                });
            }
        }
        SceneId::LinePort(lpid) => {
            let Some(spec) = discrete.line_ports.get(lpid.index()) else {
                return out;
            };
            if let Some(vp) = overlay.probes.iter().find(|p| p.label == spec.voltage.label) {
                out.push(LoweredSubElement {
                    label: format!("V gap probe ({})", vp.field_short()),
                    highlight: OverlayHighlight::Probe(vp.id),
                    aabb: cell_box_aabb(report, vp.offset, vp.size),
                });
            }
            if let Some(ip) = overlay.probes.iter().find(|p| p.label == spec.current.label) {
                out.push(LoweredSubElement {
                    label: format!("I loop probe ({})", ip.field_short()),
                    highlight: OverlayHighlight::Probe(ip.id),
                    aabb: cell_box_aabb(report, ip.offset, ip.size),
                });
            }
        }
        _ => {}
    }
    out
}

fn collect_ports_and_probes(
    scene: Option<&ContinuousScene>,
    overlay: Option<&SceneOverlay>,
) -> Vec<PortProbeRow> {
    let mut rows = Vec::new();
    if let Some(scene) = scene {
        for id in scene.feature_ids() {
            // Standalone lumped RLC elements live in their own `Lumped` section.
            if matches!(id, SceneId::Load(_)) {
                continue;
            }
            let (badge, tone) = feature_badge_and_tone(id);
            let label = scene
                .label_of(id)
                .map_or_else(|| scene.describe(id), ToOwned::to_owned);
            let detail = match id {
                SceneId::Port(p) => scene
                    .ports
                    .get(p.index())
                    .map(|p| {
                        let mode = if p.driven { "driven" } else { "passive" };
                        format!("{} · {mode}", format_si_trim(p.impedance_ohms, "Ω"))
                    })
                    .unwrap_or_default(),
                SceneId::LinePort(lp) => scene
                    .line_ports
                    .get(lp.index())
                    .map(|p| format!("line {:?} @ {:.2} mm", p.axis, p.at * 1e3))
                    .unwrap_or_default(),
                SceneId::Source(s) => scene
                    .sources
                    .get(s.index())
                    .map(|s| format!("excitation · {:?}", s.direction))
                    .unwrap_or_else(|| "excitation".to_owned()),
                SceneId::Probe(p) => scene
                    .probes
                    .get(p.index())
                    .map(|p| format_measure(p.measure))
                    .unwrap_or_else(|| "field probe".to_owned()),
                SceneId::FarField(ff) => scene
                    .far_fields
                    .get(ff.index())
                    .map(|ff| format!("Huygens · {} freqs", ff.freqs_hz.len()))
                    .unwrap_or_else(|| "far-field box".to_owned()),
                SceneId::Load(_) | SceneId::Shape(_) => String::new(),
            };
            rows.push(PortProbeRow {
                badge,
                tone,
                label,
                detail,
                scene_id: Some(id),
                overlay_hl: None,
                aabb: scene.bounds_of(id),
            });
        }
        // If the scene had no declared features (e.g. direct overlay sources/probes), fall through
        // to overlay items below so Ports & Probes is never unexpectedly empty.
        if !rows.is_empty() {
            return rows;
        }
    }

    if let Some(ov) = overlay {
        for src in &ov.sources {
            rows.push(PortProbeRow {
                badge: "Src",
                tone: Tone::Warn,
                label: format!("Source #{} ({:?})", src.index, src.direction),
                detail: format!(
                    "({},{},{}) {}×{}×{}",
                    src.offset[0],
                    src.offset[1],
                    src.offset[2],
                    src.size[0],
                    src.size[1],
                    src.size[2]
                ),
                scene_id: None,
                overlay_hl: Some(OverlayHighlight::Source(src.index)),
                aabb: None,
            });
        }
        for probe in &ov.probes {
            rows.push(PortProbeRow {
                badge: "Probe",
                tone: Tone::Pass,
                label: if probe.label.is_empty() {
                    format!("Probe #{}", probe.id)
                } else {
                    probe.label.clone()
                },
                detail: format!("{} · {}", probe.field_short(), probe.reduction_short()),
                scene_id: None,
                overlay_hl: Some(OverlayHighlight::Probe(probe.id)),
                aabb: None,
            });
        }
        for ntff in &ov.ntff_probes {
            rows.push(PortProbeRow {
                badge: "NTFF",
                tone: Tone::Neutral,
                label: if ntff.label.is_empty() {
                    format!("NTFF #{}", ntff.index)
                } else {
                    ntff.label.clone()
                },
                detail: format!("{} freqs", ntff.num_freqs),
                scene_id: None,
                overlay_hl: Some(OverlayHighlight::Ntff(ntff.index)),
                aabb: None,
            });
        }
    }
    rows
}

/// Collects standalone lumped RLC elements (from `ContinuousScene::loads`, or ungrouped
/// `SceneOverlay::lumped_elements` when no declared scene is attached).
fn collect_lumped_elements(
    scene: Option<&ContinuousScene>,
    overlay: Option<&SceneOverlay>,
) -> Vec<PortProbeRow> {
    let mut rows = Vec::new();
    if let Some(scene) = scene {
        for id in scene.feature_ids() {
            let SceneId::Load(lid) = id else {
                continue;
            };
            let Some(load) = scene.loads.get(lid.index()) else {
                continue;
            };
            let (badge, val) = format_lumped_kind(load.kind);
            let label = scene
                .label_of(id)
                .map_or_else(|| scene.describe(id), ToOwned::to_owned);
            rows.push(PortProbeRow {
                badge,
                tone: Tone::Warn,
                label,
                detail: format!("{val} · {:?}", load.direction),
                scene_id: Some(id),
                overlay_hl: None,
                aabb: Some(load.region),
            });
        }
        return rows;
    }
    if let Some(ov) = overlay {
        for elem in &ov.lumped_elements {
            if elem.group.is_some() {
                continue;
            }
            rows.push(PortProbeRow {
                badge: "RLC",
                tone: Tone::Warn,
                label: format!("Lumped #{}", elem.index),
                detail: format!("{} · {:?}", elem.kind_label, elem.direction),
                scene_id: None,
                overlay_hl: Some(OverlayHighlight::Lumped(elem.index)),
                aabb: None,
            });
        }
    }
    rows
}

fn net_bounds(scene: &ContinuousScene, net: &str) -> Option<Aabb> {
    let mut bounds: Option<Aabb> = None;
    for (id, op) in scene.shape_ids().zip(scene.ops().iter()) {
        if !matches!(op, CsgOp::Add { .. }) {
            continue;
        }
        if scene.meta(id).and_then(|m| m.net.as_deref()) == Some(net) {
            let b = op.shape().aabb();
            bounds = Some(bounds.map_or(b, |acc| acc.union(b)));
        }
    }
    bounds
}

fn net_shape_count(scene: &ContinuousScene, net: &str) -> usize {
    scene
        .shape_ids()
        .zip(scene.ops().iter())
        .filter(|&(id, op)| {
            matches!(op, CsgOp::Add { .. })
                && scene.meta(id).and_then(|m| m.net.as_deref()) == Some(net)
        })
        .count()
}

impl GeometryInspector {
    /// Unified Right-Dock `Search & Filter` panel.
    ///
    /// Always searches **Ports & Probes** (from either the declared [`ContinuousScene`] or the
    /// live [`SceneOverlay`]), and adds **Nets**, **Layers**, **Roles**, and **Shapes** controls
    /// when a declared scene is attached.
    pub fn search_panel_ui(
        &mut self,
        ui: &mut egui::Ui,
        overlay: Option<&SceneOverlay>,
        overlay_vis: &mut OverlayVisibility,
    ) {
        self.set_pcb_theme(pcb_stackup::ui::active_pcb_theme(ui.ctx()));

        let geometry = self.geometry.clone();
        let scene = geometry.as_ref().map(|g| &g.scene);
        let has_scene = scene.is_some();

        // 1. Sticky search bar + filter chips
        // Use `Sides::shrink_left` so the clear button is measured first and the `TextEdit`
        // never requests more than the remaining panel width (preventing SidePanel runaway growth).
        let has_query = !self.search_state.query.is_empty();
        let mut clear_query = false;
        egui::Sides::new().shrink_left().show(
            ui,
            |ui| {
                let w = (ui.available_width() - 2.0).max(40.0);
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.search_state.query)
                        .desired_width(w)
                        .clip_text(true)
                        .hint_text("Search nets, layers, roles, ports…"),
                );
                resp.on_hover_text(
                    "Filter by text or structured tokens: net:, layer:, role:, type: (port, src, probe, ntff, shape)",
                );
            },
            |ui| {
                if has_query
                    && ui
                        .small_button(icons::ICON_CLOSE)
                        .on_hover_text("Clear search")
                        .clicked()
                {
                    clear_query = true;
                }
            },
        );
        if clear_query {
            self.search_state.query.clear();
        }

        let all_lumped = collect_lumped_elements(scene, overlay);
        let has_lumped = !all_lumped.is_empty();

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for chip in SearchFilterChip::ALL {
                let enabled = match chip {
                    SearchFilterChip::All | SearchFilterChip::PortsAndProbes => true,
                    SearchFilterChip::Lumped => has_lumped,
                    SearchFilterChip::Nets | SearchFilterChip::Layers | SearchFilterChip::Roles => {
                        has_scene
                    }
                };
                if !enabled {
                    continue;
                }
                let active = self.search_state.chip == chip;
                if ui.selectable_label(active, chip.label()).clicked() {
                    self.search_state.chip = chip;
                }
            }
        });

        let has_any_hl = self.has_highlight_filter() || overlay_vis.highlighted.is_some();
        let has_any_vis = self.has_visibility_or_opacity_filter();
        if has_any_hl || has_any_vis {
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                if has_any_hl
                    && ui
                        .small_button(icon_text(icons::ICON_CLOSE, "Clear highlight"))
                        .clicked()
                {
                    self.clear_highlights();
                    overlay_vis.highlighted = None;
                }
                if has_any_vis
                    && ui
                        .small_button(icon_text(icons::ICON_RESTART_ALT, "Reset visibility"))
                        .clicked()
                {
                    self.clear_visibility_filters();
                }
            });
        }

        ui.separator();

        let parsed = ParsedQuery::parse(&self.search_state.query);
        let chip = self.search_state.chip;
        let show_ports = matches!(
            chip,
            SearchFilterChip::All | SearchFilterChip::PortsAndProbes
        );
        let show_lumped = has_lumped && matches!(chip, SearchFilterChip::All | SearchFilterChip::Lumped);
        let show_nets = has_scene && matches!(chip, SearchFilterChip::All | SearchFilterChip::Nets);
        let show_layers =
            has_scene && matches!(chip, SearchFilterChip::All | SearchFilterChip::Layers);
        let show_roles =
            has_scene && matches!(chip, SearchFilterChip::All | SearchFilterChip::Roles);
        let show_shapes = has_scene && chip == SearchFilterChip::All && !parsed.is_empty();

        // 2. Scrollable results list
        egui::ScrollArea::vertical()
            .id_salt("visualiser:search_panel_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let mut any_section_shown = false;

                // --- Ports & Probes (always searchable, with or without ContinuousScene) ---
                if show_ports {
                    let rows: Vec<PortProbeRow> = collect_ports_and_probes(scene, overlay)
                        .into_iter()
                        .filter(|r| {
                            let text = format!("{} {}", r.label, r.detail);
                            parsed.matches_port_or_probe(r.badge, &text)
                        })
                        .collect();
                    if !rows.is_empty() || chip == SearchFilterChip::PortsAndProbes {
                        any_section_shown = true;
                        section_header(ui, &format!("Ports & Probes ({})", rows.len()));
                        if rows.is_empty() {
                            ui.weak("No matching ports or probes.");
                        }
                        for row in &rows {
                            let selected = row
                                .scene_id
                                .is_some_and(|id| self.selected == Some(id))
                                || row
                                    .overlay_hl
                                    .is_some_and(|hl| overlay_vis.highlighted == Some(hl));
                            ui.horizontal(|ui| {
                                ui.label(
                                    tone_text(ui, row.tone, row.badge).small().strong(),
                                );
                                let text = if row.detail.is_empty() {
                                    row.label.clone()
                                } else {
                                    format!("{}  {}", row.label, row.detail)
                                };
                                if ui.selectable_label(selected, text).clicked() {
                                    if let Some(id) = row.scene_id {
                                        self.select((!selected).then_some(id));
                                        overlay_vis.highlighted = None;
                                    } else if let Some(hl) = row.overlay_hl {
                                        overlay_vis.highlighted = (!selected).then_some(hl);
                                    }
                                }
                                if let Some(aabb) = row.aabb {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .small_button(icons::ICON_VISIBILITY)
                                                .on_hover_text("Focus camera")
                                                .clicked()
                                            {
                                                self.focus = Some(aabb);
                                                if let Some(id) = row.scene_id {
                                                    self.select(Some(id));
                                                }
                                            }
                                        },
                                    );
                                }
                            });
                        }
                        ui.add_space(6.0);
                    }
                }

                // --- Lumped RLC components (standalone loads, separate from single-net shapes) ---
                if show_lumped {
                    let rows: Vec<&PortProbeRow> = all_lumped
                        .iter()
                        .filter(|r| {
                            let text = format!("{} {}", r.label, r.detail);
                            parsed.matches_lumped(r.badge, &text)
                        })
                        .collect();
                    if !rows.is_empty() || chip == SearchFilterChip::Lumped {
                        any_section_shown = true;
                        section_header(ui, &format!("Lumped ({})", rows.len()));
                        if rows.is_empty() {
                            ui.weak("No matching lumped elements.");
                        }
                        for row in &rows {
                            let selected = row
                                .scene_id
                                .is_some_and(|id| self.selected == Some(id))
                                || row
                                    .overlay_hl
                                    .is_some_and(|hl| overlay_vis.highlighted == Some(hl));
                            ui.horizontal(|ui| {
                                ui.label(tone_text(ui, row.tone, row.badge).small().strong());
                                let text = format!("{}  {}", row.label, row.detail);
                                if ui.selectable_label(selected, text).clicked() {
                                    if let Some(id) = row.scene_id {
                                        self.clear_highlights();
                                        self.select((!selected).then_some(id));
                                        overlay_vis.highlighted = None;
                                    } else if let Some(hl) = row.overlay_hl {
                                        overlay_vis.highlighted = (!selected).then_some(hl);
                                    }
                                }
                                if let Some(aabb) = row.aabb {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .small_button(icons::ICON_VISIBILITY)
                                                .on_hover_text("Focus camera")
                                                .clicked()
                                            {
                                                self.focus = Some(aabb);
                                                if let Some(id) = row.scene_id {
                                                    self.clear_highlights();
                                                    self.select(Some(id));
                                                }
                                            }
                                        },
                                    );
                                }
                            });
                        }
                        ui.add_space(6.0);
                    }
                }

                // --- Nets ---
                if show_nets && let Some(scene) = scene {
                    let nets: Vec<String> = scene
                        .net_names()
                        .into_iter()
                        .filter(|n| parsed.matches_net(n))
                        .collect();
                    if !nets.is_empty() || chip == SearchFilterChip::Nets {
                        any_section_shown = true;
                        section_header(ui, &format!("Nets ({})", nets.len()));
                        if nets.is_empty() {
                            ui.weak("No matching nets.");
                        }
                        let pal = self.pcb_theme.palette();
                        for net in &nets {
                            let active = self.highlighted_net.as_deref() == Some(net.as_str());
                            let swatch = super::net_palette_color(pal, net);
                            let count = net_shape_count(scene, net);
                            ui.horizontal(|ui| {
                                ui.colored_label(rgba_to_color32(swatch), "■");
                                if ui
                                    .selectable_label(active, format!("{net} ({count})"))
                                    .clicked()
                                {
                                    self.highlighted_net =
                                        if active { None } else { Some(net.clone()) };
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button(icons::ICON_VISIBILITY)
                                            .on_hover_text("Focus camera on net")
                                            .clicked()
                                            && let Some(b) = net_bounds(scene, net)
                                        {
                                            self.focus = Some(b);
                                            self.highlighted_net = Some(net.clone());
                                        }
                                    },
                                );
                            });
                        }
                        ui.add_space(6.0);
                    }
                }

                // --- Layers ---
                if show_layers && let Some(scene) = scene {
                    let layers: Vec<String> = scene
                        .layer_names()
                        .into_iter()
                        .filter(|l| parsed.matches_layer(l))
                        .collect();
                    if !layers.is_empty() || chip == SearchFilterChip::Layers {
                        any_section_shown = true;
                        section_header(ui, &format!("Layers ({})", layers.len()));
                        if layers.is_empty() {
                            ui.weak("No matching layers.");
                        }
                        for layer in &layers {
                            let swatch = self.layer_swatch_color(scene, layer);
                            let mut visible = !self.hidden_layers.contains(layer);
                            let mut alpha =
                                self.layer_opacity.get(layer).copied().unwrap_or(1.0);
                            let active =
                                self.highlighted_layer.as_deref() == Some(layer.as_str());
                            ui.horizontal(|ui| {
                                if crate::ui::checkbox(ui, &mut visible, "").changed() {
                                    if visible {
                                        self.hidden_layers.remove(layer);
                                    } else {
                                        self.hidden_layers.insert(layer.clone());
                                    }
                                }
                                ui.colored_label(rgba_to_color32(swatch), "■");
                                if ui.selectable_label(active, layer).clicked() {
                                    self.highlighted_layer =
                                        if active { None } else { Some(layer.clone()) };
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let prev = ui.spacing().slider_width;
                                        ui.spacing_mut().slider_width = 56.0;
                                        let resp = ui.add_enabled(
                                            visible,
                                            crate::ui::slider(&mut alpha, 0.05..=1.0)
                                                .show_value(false),
                                        );
                                        ui.spacing_mut().slider_width = prev;
                                        if resp.changed() {
                                            if alpha >= 0.995 {
                                                self.layer_opacity.remove(layer);
                                            } else {
                                                self.layer_opacity.insert(layer.clone(), alpha);
                                            }
                                        }
                                    },
                                );
                            });
                        }
                        ui.add_space(6.0);
                    }
                }

                // --- Roles ---
                if show_roles && let Some(scene) = scene {
                    let roles: Vec<ShapeRole> = Self::present_roles(scene)
                        .into_iter()
                        .filter(|&r| parsed.matches_role(r))
                        .collect();
                    if !roles.is_empty() || chip == SearchFilterChip::Roles {
                        any_section_shown = true;
                        section_header(ui, &format!("Roles ({})", roles.len()));
                        if roles.is_empty() {
                            ui.weak("No matching roles.");
                        }
                        for role in &roles {
                            let mut visible = !self.hidden_roles.contains(role);
                            let mut alpha = self.role_opacity.get(role).copied().unwrap_or(1.0);
                            let active = self.highlighted_role == Some(*role);
                            ui.horizontal(|ui| {
                                if crate::ui::checkbox(ui, &mut visible, "").changed() {
                                    if visible {
                                        self.hidden_roles.remove(role);
                                    } else {
                                        self.hidden_roles.insert(*role);
                                    }
                                }
                                if ui.selectable_label(active, role.label()).clicked() {
                                    self.highlighted_role =
                                        if active { None } else { Some(*role) };
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let prev = ui.spacing().slider_width;
                                        ui.spacing_mut().slider_width = 56.0;
                                        let resp = ui.add_enabled(
                                            visible,
                                            crate::ui::slider(&mut alpha, 0.05..=1.0)
                                                .show_value(false),
                                        );
                                        ui.spacing_mut().slider_width = prev;
                                        if resp.changed() {
                                            if alpha >= 0.995 {
                                                self.role_opacity.remove(role);
                                            } else {
                                                self.role_opacity.insert(*role, alpha);
                                            }
                                        }
                                    },
                                );
                            });
                        }
                        ui.add_space(6.0);
                    }
                }

                // --- Matching Shapes / Tags (when searching) ---
                if show_shapes && let Some(scene) = scene {
                    let matches: Vec<(usize, SceneId, String, Aabb)> = self
                        .painter_ops
                        .iter()
                        .enumerate()
                        .filter(|(_, item)| {
                            let meta = scene.meta(item.id);
                            let role = meta.map_or(ShapeRole::Other, |m| m.role);
                            let net = meta.and_then(|m| m.net.as_deref());
                            let layer = meta.and_then(|m| m.layer.as_deref());
                            let label = scene.label_of(item.id).unwrap_or(item.label.as_str());
                            parsed.matches_shape(label, net, layer, role)
                        })
                        .map(|(idx, item)| {
                            (idx, SceneId::from(item.id), item.label.clone(), item.aabb)
                        })
                        .collect();

                    if !matches.is_empty() {
                        any_section_shown = true;
                        ui.horizontal(|ui| {
                            section_header(ui, &format!("Shapes ({})", matches.len()));
                            if !parsed.terms.is_empty() {
                                let tag_query = parsed.terms.join(" ");
                                let tag_active =
                                    self.highlighted_tag.as_deref() == Some(tag_query.as_str());
                                if ui
                                    .selectable_label(tag_active, "Highlight tags")
                                    .on_hover_text(
                                        "Highlight all shapes whose label matches the search text",
                                    )
                                    .clicked()
                                {
                                    self.highlighted_tag =
                                        if tag_active { None } else { Some(tag_query) };
                                }
                            }
                        });
                        for &(idx, id, ref label, aabb) in matches.iter().take(64) {
                            let selected = self.selected == Some(id);
                            ui.horizontal(|ui| {
                                let resp = ui.selectable_label(selected, format!("{id} {label}"));
                                if resp.clicked() {
                                    self.select((!selected).then_some(id));
                                }
                                if resp.hovered() {
                                    self.hovered_op = Some(idx);
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button(icons::ICON_VISIBILITY)
                                            .on_hover_text("Focus camera")
                                            .clicked()
                                        {
                                            self.focus = Some(aabb);
                                            self.select(Some(id));
                                        }
                                    },
                                );
                            });
                        }
                        if matches.len() > 64 {
                            ui.weak(format!("… and {} more shapes", matches.len() - 64));
                        }
                        ui.add_space(6.0);
                    }
                }

                if !any_section_shown {
                    ui.weak("No matching items.");
                }

                // 3. Selected Entity card
                self.selected_entity_card(ui, geometry.as_deref(), overlay, overlay_vis);
            });
    }

    fn selected_entity_card(
        &mut self,
        ui: &mut egui::Ui,
        geometry: Option<&super::SceneGeometry>,
        overlay: Option<&SceneOverlay>,
        overlay_vis: &mut OverlayVisibility,
    ) {
        let scene = geometry.map(|g| &g.scene);
        if let (Some(id), Some(scene)) = (self.selected, scene) {
            ui.add_space(4.0);
            card(ui, Some("Selected entity"), |ui| {
                ui.strong(scene.describe(id));
                match id {
                    SceneId::Shape(sid) => {
                        if let Some(meta) = scene.meta(sid) {
                            let mut parts = vec![format!("Role: {}", meta.role.label())];
                            if let Some(layer) = meta.layer.as_deref() {
                                parts.push(format!("Layer: {layer}"));
                            }
                            if let Some(net) = meta.net.as_deref() {
                                parts.push(format!("Net: {net}"));
                            }
                            ui.label(egui::RichText::new(parts.join(" · ")).small());
                        }
                    }
                    SceneId::Port(pid) => {
                        if let Some(p) = scene.ports.get(pid.index()) {
                            let z0 = format_si_trim(p.impedance_ohms, "Ω");
                            let mode = if p.driven { "driven" } else { "passive" };
                            ui.label(
                                egui::RichText::new(format!("Port · {z0} · {mode} · {:?}", p.direction))
                                    .small(),
                            );
                        }
                    }
                    SceneId::LinePort(lpid) => {
                        if let Some(lp) = scene.line_ports.get(lpid.index()) {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Line port · {:?} @ {:.2} mm",
                                    lp.axis,
                                    lp.at * 1e3
                                ))
                                .small(),
                            );
                        }
                    }
                    SceneId::Load(lid) => {
                        if let Some(load) = scene.loads.get(lid.index()) {
                            let (badge, val) = format_lumped_kind(load.kind);
                            ui.label(
                                egui::RichText::new(format!(
                                    "Lumped ({badge}) · {val} · {:?}",
                                    load.direction
                                ))
                                .small(),
                            );
                        }
                    }
                    SceneId::Probe(pid) => {
                        if let Some(pr) = scene.probes.get(pid.index()) {
                            ui.label(
                                egui::RichText::new(format!("Probe · {}", format_measure(pr.measure)))
                                    .small(),
                            );
                        }
                    }
                    SceneId::FarField(ffid) => {
                        if let Some(ff) = scene.far_fields.get(ffid.index()) {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Huygens NTFF box · {} freqs",
                                    ff.freqs_hz.len()
                                ))
                                .small(),
                            );
                        }
                    }
                    SceneId::Source(sid) => {
                        if let Some(src) = scene.sources.get(sid.index()) {
                            ui.label(
                                egui::RichText::new(format!("Current source · {:?}", src.direction))
                                    .small(),
                            );
                        }
                    }
                }
                // Interactive lowered sub-elements for Ports and LinePorts (click to highlight & focus).
                if matches!(id, SceneId::Port(_) | SceneId::LinePort(_))
                    && let (Some(g), Some(ov)) = (geometry, overlay)
                {
                    let subs = collect_port_lowered_overlays(&g.discrete, &g.report, ov, id);
                    if !subs.is_empty() {
                        ui.add_space(2.0);
                        ui.label(egui::RichText::new("Lowered elements (click to highlight):").small().weak());
                        ui.horizontal_wrapped(|ui| {
                            for sub in &subs {
                                let active = overlay_vis.highlighted == Some(sub.highlight);
                                if ui.selectable_label(active, &sub.label).clicked() {
                                    if active {
                                        overlay_vis.highlighted = None;
                                    } else {
                                        overlay_vis.highlighted = Some(sub.highlight);
                                        if let Some(b) = sub.aabb {
                                            self.focus = Some(b);
                                        }
                                    }
                                }
                            }
                        });
                    }
                }
                if let Some(aabb) = scene.bounds_of(id) {
                    let d = aabb.max - aabb.min;
                    ui.monospace(
                        egui::RichText::new(format!(
                            "Size: {:.3} × {:.3} × {:.3} mm",
                            d.x * 1e3,
                            d.y * 1e3,
                            d.z * 1e3
                        ))
                        .small(),
                    );
                    ui.horizontal(|ui| {
                        if ui
                            .small_button(icon_text(icons::ICON_VISIBILITY, "Focus"))
                            .clicked()
                        {
                            self.focus = Some(aabb);
                        }
                        if ui
                            .small_button(icon_text(icons::ICON_CLOSE, "Clear"))
                            .clicked()
                        {
                            self.select(None);
                        }
                    });
                } else if ui
                    .small_button(icon_text(icons::ICON_CLOSE, "Clear"))
                    .clicked()
                {
                    self.select(None);
                }
            });
            return;
        }

        if let (Some(net), Some(scene)) = (self.highlighted_net.clone(), scene) {
            let role_filter = self.highlighted_role;
            let mut count = 0usize;
            let mut bounds: Option<Aabb> = None;
            for (id, op) in scene.shape_ids().zip(scene.ops().iter()) {
                if !matches!(op, CsgOp::Add { .. }) {
                    continue;
                }
                let Some(meta) = scene.meta(id) else {
                    continue;
                };
                if meta.net.as_deref() != Some(net.as_str()) {
                    continue;
                }
                if role_filter.is_some_and(|r| meta.role != r) {
                    continue;
                }
                count += 1;
                let b = op.shape().aabb();
                bounds = Some(bounds.map_or(b, |acc| acc.union(b)));
            }
            ui.add_space(4.0);
            let title = if role_filter.is_some() {
                "Selected net & role"
            } else {
                "Selected net"
            };
            card(ui, Some(title), |ui| {
                let heading = match role_filter {
                    Some(r) => format!("{net} · {} ({count})", r.label()),
                    None => format!("{net} ({count} shapes)"),
                };
                ui.strong(heading);
                if let Some(aabb) = bounds {
                    let d = aabb.max - aabb.min;
                    ui.monospace(
                        egui::RichText::new(format!(
                            "Span: {:.3} × {:.3} × {:.3} mm",
                            d.x * 1e3,
                            d.y * 1e3,
                            d.z * 1e3
                        ))
                        .small(),
                    );
                }
                let hint = if role_filter.is_some() {
                    "Click a matching shape again to select it individually, or Esc to defocus."
                } else {
                    "Click a shape on this net again to narrow by role, or Esc to defocus."
                };
                ui.label(egui::RichText::new(hint).small().weak());
                ui.horizontal(|ui| {
                    if let Some(aabb) = bounds
                        && ui
                            .small_button(icon_text(icons::ICON_VISIBILITY, "Focus"))
                            .clicked()
                    {
                        self.focus = Some(aabb);
                    }
                    if ui
                        .small_button(icon_text(icons::ICON_CLOSE, "Clear"))
                        .clicked()
                    {
                        self.clear_highlights();
                    }
                });
            });
            return;
        }

        if let (Some(hl), Some(ov)) = (overlay_vis.highlighted, overlay) {
            ui.add_space(4.0);
            card(ui, Some("Selected overlay"), |ui| {
                let desc = match hl {
                    OverlayHighlight::Source(i) => ov
                        .sources
                        .iter()
                        .find(|s| s.index == i)
                        .map(|s| {
                            format!(
                                "Source #{} ({:?}) at ({},{},{})",
                                s.index, s.direction, s.offset[0], s.offset[1], s.offset[2]
                            )
                        })
                        .unwrap_or_else(|| format!("Source #{i}")),
                    OverlayHighlight::Probe(i) => ov
                        .probes
                        .iter()
                        .find(|p| p.id == i)
                        .map(|p| {
                            format!(
                                "{} ({} · {})",
                                if p.label.is_empty() {
                                    format!("Probe #{}", p.id)
                                } else {
                                    p.label.clone()
                                },
                                p.field_short(),
                                p.reduction_short()
                            )
                        })
                        .unwrap_or_else(|| format!("Probe #{i}")),
                    OverlayHighlight::Ntff(i) => ov
                        .ntff_probes
                        .iter()
                        .find(|n| n.index == i)
                        .map(|n| format!("NTFF #{} ({} freqs)", n.index, n.num_freqs))
                        .unwrap_or_else(|| format!("NTFF #{i}")),
                    OverlayHighlight::PecSheet(i) => format!("PEC Sheet #{i}"),
                    OverlayHighlight::Lumped(i) => format!("Lumped Element #{i}"),
                    OverlayHighlight::Group(i) => format!("Declaration Group #{i}"),
                };
                ui.label(desc);
                if ui
                    .small_button(icon_text(icons::ICON_CLOSE, "Clear"))
                    .clicked()
                {
                    overlay_vis.highlighted = None;
                }
            });
        }
    }

    /// Helper used by tests to verify every unique role present in `scene`.
    #[allow(dead_code)]
    pub(crate) fn unique_roles(scene: &ContinuousScene) -> HashSet<ShapeRole> {
        Self::present_roles(scene).into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlays::{PmlOverlay, ProbeOverlay, SimulationMetadata, SourceOverlay};
    use cgmath::Vector3;
    use ec_fdtd_3d::{field_component::FieldComponent, probes::ProbeReduction};
    use gpu_common::primitives::Axis3D;

    #[test]
    fn parsed_query_handles_structured_tokens_and_free_text() {
        let q = ParsedQuery::parse("net:gnd layer:F.Cu role:pour via");
        assert_eq!(q.net.as_deref(), Some("gnd"));
        assert_eq!(q.layer.as_deref(), Some("f.cu"));
        assert_eq!(q.role.as_deref(), Some("pour"));
        assert_eq!(q.terms, vec!["via"]);

        assert!(q.matches_shape("via_pour", Some("GND"), Some("F.Cu"), ShapeRole::Pour));
        assert!(!q.matches_shape("via_pour", Some("SIG"), Some("F.Cu"), ShapeRole::Pour));
        assert!(!q.matches_shape("via_pour", Some("GND"), Some("B.Cu"), ShapeRole::Pour));
        assert!(!q.matches_shape("via_pour", Some("GND"), Some("F.Cu"), ShapeRole::Trace));

        let q_port = ParsedQuery::parse("type:probe v_out");
        assert!(q_port.matches_port_or_probe("Probe", "v_out Vx · sum"));
        assert!(!q_port.matches_port_or_probe("Src", "v_out"));
    }

    #[test]
    fn ports_and_probes_are_searchable_without_continuous_scene() {
        let overlay = SceneOverlay {
            metadata: SimulationMetadata {
                grid_size: Vector3::new(10, 10, 10),
                physical_min: [0.0; 3],
                physical_extent: [1e-3; 3],
                is_uniform: true,
                cell_spacing_min: [1e-4; 3],
                cell_spacing_max: [1e-4; 3],
                dt: 1e-13,
                recorded_probe_samples: 0,
            },
            pml: PmlOverlay {
                enabled: false,
                x_neg: 0,
                x_pos: 0,
                y_neg: 0,
                y_pos: 0,
                z_neg: 0,
                z_pos: 0,
                kappa_max: 1.0,
                epsilon_r_eff: 1.0,
            },
            probes: vec![ProbeOverlay {
                id: 0,
                label: "port1_v".to_owned(),
                field: FieldComponent::Voltage(Axis3D::Z),
                offset: [2, 2, 2],
                size: [1, 1, 1],
                reduction: ProbeReduction::Sum,
            }],
            ntff_probes: vec![],
            sources: vec![SourceOverlay {
                index: 0,
                direction: Axis3D::Z,
                offset: [1, 1, 1],
                size: [1, 1, 1],
                value: 1.0,
            }],
            pec_sheets: vec![],
            lumped_elements: vec![],
            groups: vec![],
        };

        let rows = collect_ports_and_probes(None, Some(&overlay));
        assert_eq!(rows.len(), 2);
        let q = ParsedQuery::parse("port1");
        let matched: Vec<_> = rows
            .iter()
            .filter(|r| q.matches_port_or_probe(r.badge, &format!("{} {}", r.label, r.detail)))
            .collect();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].overlay_hl, Some(OverlayHighlight::Probe(0)));
    }

    #[test]
    fn search_bar_does_not_grow_right_side_panel_horizontally() {
        let ctx = egui::Context::default();
        let mut inspector = GeometryInspector::default();
        inspector.search_state.query = "net:gnd layer:F.Cu port1".to_owned();
        let mut vis = OverlayVisibility::default();
        let mut widths = Vec::new();

        for _ in 0..8 {
            let mut panel_w = 0.0f32;
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                let resp = egui::Panel::right("test_search_panel")
                    .default_size(260.0)
                    .resizable(true)
                    .show(ui, |ui| {
                        inspector.search_panel_ui(ui, None, &mut vis);
                    });
                panel_w = resp.response.rect.width();
            });
            output.textures_delta.clear();
            widths.push(panel_w);
        }
        assert!(
            (widths.last().unwrap() - widths[1]).abs() < 1.0,
            "right panel width grew across frames: {widths:?}"
        );
    }

    #[test]
    fn port_lowered_sub_elements_resolve_source_resistor_and_vi_probes() {
        let mut scene = ContinuousScene::new();
        let fr4 = ec_fdtd_3d::Material::dielectric("FR4", 4.2, 0.0, 1.0, [0.3, 0.6, 0.3, 1.0]);
        scene.add(fr4, ec_fdtd_3d::Shape::cuboid([0.0; 3], [4e-3, 4e-3, 1e-3]));
        let port_id = scene.add_port(
            Aabb::new([1.5e-3, 1.5e-3, 0.0].into(), [2.5e-3, 2.5e-3, 1e-3].into()),
            Axis3D::Z,
            50.0,
        );
        scene.label(port_id, "p1");
        let (discrete, report) = ec_fdtd_3d::Mesher::new(20e9)
            .padding(1e-3)
            .mesh(&scene)
            .unwrap();
        let mut overlay = SceneOverlay::from_setup(&discrete);
        let spec = &discrete.ports[0];
        let off = [
            spec.offset.x as usize,
            spec.offset.y as usize,
            spec.offset.z as usize,
        ];
        let sz = [
            spec.size.x as usize,
            spec.size.y as usize,
            spec.size.z as usize,
        ];
        overlay.sources.push(SourceOverlay {
            index: 0,
            direction: spec.direction,
            offset: off,
            size: sz,
            value: 1.0,
        });
        overlay.lumped_elements.push(crate::overlays::LumpedOverlay {
            index: 0,
            direction: spec.direction,
            offset: off,
            size: sz,
            kind_label: "50 Ω".to_owned(),
            group: None,
        });
        let vp = spec.voltage_probe().spec;
        let ip = spec.current_probe().spec;
        overlay.probes.push(ProbeOverlay {
            id: 0,
            label: vp.label,
            field: vp.field,
            offset: [vp.offset.x as usize, vp.offset.y as usize, vp.offset.z as usize],
            size: [vp.size.x as usize, vp.size.y as usize, vp.size.z as usize],
            reduction: vp.reduction,
        });
        overlay.probes.push(ProbeOverlay {
            id: 1,
            label: ip.label,
            field: ip.field,
            offset: [ip.offset.x as usize, ip.offset.y as usize, ip.offset.z as usize],
            size: [ip.size.x as usize, ip.size.y as usize, ip.size.z as usize],
            reduction: ip.reduction,
        });
        let subs =
            collect_port_lowered_overlays(&discrete, &report, &overlay, SceneId::from(port_id));
        assert_eq!(subs.len(), 4, "expected Source, Resistor, V probe, I probe: {subs:?}");
        assert!(subs.iter().any(|s| matches!(s.highlight, OverlayHighlight::Source(_))));
        assert!(subs.iter().any(|s| matches!(s.highlight, OverlayHighlight::Lumped(_))));
        assert_eq!(
            subs.iter()
                .filter(|s| matches!(s.highlight, OverlayHighlight::Probe(_)))
                .count(),
            2
        );
        assert!(subs.iter().all(|s| s.aabb.is_some()));
    }
}
