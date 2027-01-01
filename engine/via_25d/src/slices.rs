//! Inspectable 2D electrostatic cross-section builders for [`Via25dConfig`]:
//! - **Top Core (X–Y)**: Cartesian slice across signal barrel(s) and actual return vias.
//! - **Top Antipad (X–Y)**: Cartesian slice of the plane next to the entry trace, with its antipads.
//! - **Top Pad Mutual (X–Y)**: Cartesian slice across differential pads (for pad-to-pad mutual C).
//! - **Side Axisymmetric (R–Z)**: Cylindrical slice of the full stackup (pads, antipads, NFPs,
//!   backdrills, stubs, coplanar pour, and equivalent return boundary).
//!
//! @design(solver/via_25d#what-is-solved-and-what-is-reused)

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, DiscreteScene2d, Material2d, MeshReport2d, Meshed2d,
    Mesher2d, Shape2d, SolveJob, SolveOutput,
};
use pcb_stackup::{DielectricKind, StackupLayer, StackupLayerKind};
use via_design::{FeedEnd, ViaConfig, ViaShape, ViaTopology};

use crate::Via25dConfig;

/// True physical `z` spans for every layer in `via.stackup.layers`, shifted so the bottom of the
/// lowest copper layer sits at `z = 0.0` (without FDTD copper-thickness flooring).
pub fn physical_layer_z_spans(via: &ViaConfig) -> Option<Vec<(f64, f64)>> {
    let cu = via.copper_indices();
    let last_cu = *cu.last()?;
    let raw = via.stackup.z_spans_from_bottom();
    let z_ref = raw[last_cu].0;
    Some(raw.into_iter().map(|(a, b)| (a - z_ref, b - z_ref)).collect())
}

/// For each copper layer from the top down, its row and the heights `[low, high]` whose charge on the barrel
/// counts as that of the layer: up to half-way to the next copper, and without end at the top and bottom.
/// `spans` is from [`physical_layer_z_spans`].
pub fn layer_z_bins(via: &ViaConfig, spans: &[(f64, f64)]) -> Vec<(usize, [f64; 2])> {
    let copper = via.copper_indices();
    let mut high = f64::INFINITY;
    let mut bins = Vec::with_capacity(copper.len());
    for (i, &layer) in copper.iter().enumerate() {
        let low = copper.get(i + 1).map_or(f64::NEG_INFINITY, |&next| 0.5 * (spans[layer].0 + spans[next].1));
        bins.push((layer, [low, high]));
        high = low;
    }
    bins
}

/// Signal barrel centres in local `(x, y)` metres relative to the via centre.
/// Matches [`ViaConfig::return_via_positions_rel`]: differential barrels lie along `Y` at `(0, ±pitch/2)`.
pub fn local_barrel_centres(via: &ViaConfig) -> Vec<(f64, f64)> {
    match via.topology {
        ViaTopology::SingleEnded => vec![(0.0, 0.0)],
        ViaTopology::Differential { via_pitch_m, .. } => {
            let half = 0.5 * via_pitch_m;
            vec![(0.0, half), (0.0, -half)]
        }
    }
}

fn dielectric_material_2d(layer: &StackupLayer, kind: DielectricKind, stripe_idx: usize) -> Material2d {
    let color = match kind {
        DielectricKind::Dielectric if stripe_idx.is_multiple_of(2) => [0.16, 0.45, 0.24, 0.55],
        DielectricKind::Dielectric => [0.22, 0.54, 0.30, 0.50],
        DielectricKind::SolderMask => [0.08, 0.48, 0.20, 0.50],
    };
    Material2d::dielectric(&layer.name, layer.epsilon_r().map_or(1.0, f64::from), color)
        .with_loss_tangent(layer.loss_tangent().map_or(0.0, f64::from))
}

fn add_signal_nets(scene: &mut ContinuousScene2d, via: &ViaConfig) -> Vec<electrostatic_2d::NetId> {
    if via.is_differential() {
        vec![scene.add_net("sig_p"), scene.add_net("sig_n")]
    } else {
        vec![scene.add_net("sig")]
    }
}

fn signal_net_label(via: &ViaConfig, idx: usize) -> String {
    if via.is_differential() {
        if idx == 0 {
            "signal_via_p".to_owned()
        } else {
            "signal_via_n".to_owned()
        }
    } else {
        "signal_via".to_owned()
    }
}

/// Feature half-extents `(hx, hy)` covering barrels and return vias in local `(x, y)`.
fn top_core_extents(via: &ViaConfig) -> (f64, f64) {
    let rb = via.barrel_radius_m();
    let rr = via.return_vias.via.reach_m();
    let mut hx = rb;
    let mut hy = 0.5 * via.via_pitch_m().unwrap_or(0.0) + rb;
    for (rx, ry) in via.return_via_positions_rel() {
        hx = hx.max(rx.abs() + rr);
        hy = hy.max(ry.abs() + rr);
    }
    (hx, hy)
}

/// Builds the Cartesian `(x, y)` core cross-section with the signal barrel(s) and actual return
/// vias (round or square, at their exact angles) in a uniform dielectric of permittivity `er`.
pub fn build_top_core_scene(
    via: &ViaConfig,
    er: f64,
    outer_margin_m: f64,
) -> Result<ContinuousScene2d, String> {
    let (feat_hx, feat_hy) = top_core_extents(via);
    let dom_hx = feat_hx + outer_margin_m;
    let dom_hy = feat_hy + outer_margin_m;
    let rb = via.barrel_radius_m();

    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let sig_nets = add_signal_nets(&mut scene, via);

    let diel_mat = Material2d::dielectric("Core Dielectric", er, [0.16, 0.48, 0.24, 0.50]);
    let diel_id = scene.add_dielectric(diel_mat, Shape2d::rect([-dom_hx, -dom_hy], [dom_hx, dom_hy]));
    scene.label(diel_id, "core_dielectric");

    let rods = via.return_via_positions_rel();
    if rods.is_empty() {
        // Far outer reference perimeter so `solve_tem` has a well-posed `gnd` net
        for (a, b, name) in [
            ([-dom_hx, -dom_hy], [dom_hx, -dom_hy], "far_gnd_bot"),
            ([-dom_hx, dom_hy], [dom_hx, dom_hy], "far_gnd_top"),
            ([-dom_hx, -dom_hy], [-dom_hx, dom_hy], "far_gnd_left"),
            ([dom_hx, -dom_hy], [dom_hx, dom_hy], "far_gnd_right"),
        ] {
            let id = scene.add_conductor(gnd, Shape2d::segment(a, b));
            scene.label(id, name);
        }
    } else {
        let spec = via.return_vias.via;
        for (k, (rx, ry)) in rods.into_iter().enumerate() {
            let shape = match spec.shape {
                ViaShape::Round => Shape2d::circle([rx, ry], spec.radius_m()),
                ViaShape::Square => {
                    let s = spec.half_width_m();
                    Shape2d::rect([rx - s, ry - s], [rx + s, ry + s])
                }
            };
            let id = scene.add_conductor(gnd, shape);
            scene.label(id, format!("return_via_{k}"));
        }
    }

    for (i, (&(bx, by), &net)) in local_barrel_centres(via).iter().zip(&sig_nets).enumerate() {
        let id = scene.add_conductor(net, Shape2d::circle([bx, by], rb));
        scene.label(id, signal_net_label(via, i));
    }

    Ok(scene)
}

/// Graded 2D mesher for [`build_top_core_scene`].
pub fn top_core_mesher(config: &Via25dConfig) -> Result<Mesher2d, String> {
    let (feat_hx, feat_hy) = top_core_extents(&config.via);
    let pad = (0.25 * feat_hx.max(feat_hy)).max(4.0 * config.resolution_2d_m);
    let fine_box = Aabb2d::new(
        [-(feat_hx + pad), -(feat_hy + pad)],
        [feat_hx + pad, feat_hy + pad],
    );
    Ok(Mesher2d::new()
        .max_cell(config.max_cell_2d_m)
        .max_ratio(config.max_ratio_2d)
        .padding_axis(Axis2d::X, 0.0, 0.0)
        .padding_axis(Axis2d::Y, 0.0, 0.0)
        .refine(fine_box, config.resolution_2d_m))
}

/// Meshes the Cartesian top core cross-section.
pub fn mesh_top_core(config: &Via25dConfig) -> Result<Meshed2d, String> {
    let er = f64::from(config.via.core_er());
    let margin = if config.via.return_via_positions_rel().is_empty() {
        10.0e-3
    } else {
        (1.5 * config.via.return_vias.outer_radius_m()).max(1.5e-3)
    };
    let scene = build_top_core_scene(&config.via, er, margin)?;
    let mesher = top_core_mesher(config)?;
    let (discrete, report) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
    Ok((scene, discrete, report))
}

/// Builds the Cartesian `(x, y)` slice of a solid ground plane with the openings of the via: a circle of radius `ra`
/// round each barrel, which may overlap, or with `is_slot` one slot round both that is as wide.
pub fn build_top_antipad_scene(
    via: &ViaConfig,
    ra: f64,
    is_slot: bool,
    outer_margin_m: f64,
) -> Result<ContinuousScene2d, String> {
    let er = f64::from(via.core_er());
    let rb = via.barrel_radius_m();
    let half_p = 0.5 * via.via_pitch_m().unwrap_or(0.0);
    let dom_hx = ra + outer_margin_m;
    let dom_hy = half_p + ra + outer_margin_m;

    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let sig_nets = add_signal_nets(&mut scene, via);

    let diel_mat = Material2d::dielectric("Plane Dielectric", er, [0.16, 0.48, 0.24, 0.50]);
    let diel_id = scene.add_dielectric(diel_mat, Shape2d::rect([-dom_hx, -dom_hy], [dom_hx, dom_hy]));
    scene.label(diel_id, "plane_dielectric");

    let plane_id = scene.add_conductor(gnd, Shape2d::rect([-dom_hx, -dom_hy], [dom_hx, dom_hy]));
    scene.label(plane_id, "ground_plane");

    let barrels = local_barrel_centres(via);
    for (i, &(bx, by)) in barrels.iter().enumerate() {
        let cut_id = scene.remove_conductor(gnd, Shape2d::circle([bx, by], ra));
        scene.label(cut_id, format!("antipad_{i}"));
    }
    if is_slot {
        let cut_id = scene.remove_conductor(gnd, Shape2d::rect([-ra, -half_p], [ra, half_p]));
        scene.label(cut_id, "antipad_slot");
    }
    for (i, (&(bx, by), &net)) in barrels.iter().zip(&sig_nets).enumerate() {
        let id = scene.add_conductor(net, Shape2d::circle([bx, by], rb));
        scene.label(id, signal_net_label(via, i));
    }

    Ok(scene)
}

/// Meshes the plane beside the entry trace from above, see [`build_top_antipad_scene`].
pub fn mesh_top_antipad(config: &Via25dConfig) -> Result<Meshed2d, String> {
    let (via, end) = (&config.via, FeedEnd::Entry);
    mesh_antipad(config, via.antipad_radius_beside(end), via.has_slot_beside(end))
}

/// Meshes a slot of a pair from above: that of the plane beside the entry trace, or else of the first layer with one.
pub fn mesh_top_slot(config: &Via25dConfig) -> Result<Meshed2d, String> {
    let via = &config.via;
    let beside = via.plane_beside(FeedEnd::Entry).filter(|&layer| via.has_slot_at(layer));
    let layer = beside.or_else(|| via.slot_layers().first().copied()).ok_or("the via has no slot")?;
    mesh_antipad(config, via.antipad_radius_at(layer), true)
}

fn mesh_antipad(config: &Via25dConfig, ra: f64, is_slot: bool) -> Result<Meshed2d, String> {
    let half_p = 0.5 * config.via.via_pitch_m().unwrap_or(0.0);
    let margin = (0.6 * ra).max(0.6e-3);
    let scene = build_top_antipad_scene(&config.via, ra, is_slot, margin)?;
    let pad = (0.25 * (half_p + ra)).max(4.0 * config.resolution_2d_m);
    let fine_box = Aabb2d::new(
        [-(ra + pad), -(half_p + ra + pad)],
        [ra + pad, half_p + ra + pad],
    );
    let mesher = Mesher2d::new()
        .max_cell(config.max_cell_2d_m)
        .max_ratio(config.max_ratio_2d)
        .padding_axis(Axis2d::X, 0.0, 0.0)
        .padding_axis(Axis2d::Y, 0.0, 0.0)
        .refine(fine_box, config.resolution_2d_m);
    let (discrete, report) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
    Ok((scene, discrete, report))
}

/// `config` with round antipads that hold as much charge as its slots, seen from above. Only for the cut along a barrel
/// and what comes from it: that cut is the same all the way round, so it can't have a slot.
///
/// The view from above takes a plane for endlessly thick, so its capacitance itself isn't that of the via. But both
/// shapes are wrong in the same way, and the sizes that match fit those that match in 3D.
///
/// @design(solver/via_25d#a-slot-round-both-vias)
pub(crate) fn with_round_antipads(config: &Via25dConfig) -> Result<Via25dConfig, String> {
    let mut round = config.clone();
    round.via.clear_slots();
    let mut known: Vec<(f64, f64)> = Vec::new();
    for layer in config.via.slot_layers() {
        let slot_m = config.via.antipad_diameter_at(layer);
        let round_m = match known.iter().find(|(slot, _)| *slot == slot_m) {
            Some(&(_, round_m)) => round_m,
            None => {
                let round_m = matching_round_antipad(config, slot_m)?;
                known.push((slot_m, round_m));
                round_m
            }
        };
        round.via.edit_layer(layer, |own| own.antipad_diameter_m = Some(round_m));
    }
    Ok(round)
}

/// Diameter of the circles that hold as much charge as a slot of width `slot_m`.
fn matching_round_antipad(config: &Via25dConfig, slot_m: f64) -> Result<f64, String> {
    // 1 / C is close to a line over ln(diameter), as it is for a coaxial line
    let inverse = |is_slot: bool, ln_d: f64| Ok::<_, String>(1.0 / antipad_charge(config, 0.5 * ln_d.exp(), is_slot)?);
    let start = slot_m.ln();
    let wanted = inverse(true, start)?;
    let mut last = (start, inverse(false, start)?);
    // A slot is never like circles that are smaller. Most are like some that are up to 10 % larger.
    let mut ln_d = start + 0.05;
    for _ in 0..3 {
        let now = (ln_d, inverse(false, ln_d)?);
        let slope = (now.1 - last.1) / (now.0 - last.0);
        if !(slope.is_finite() && slope > 0.0) {
            break;
        }
        let next = (now.0 + (wanted - now.1) / slope).clamp(start, start + 0.5);
        last = now;
        ln_d = next;
        if (next - now.0).abs() < 1e-3 {
            break;
        }
    }
    Ok(ln_d.exp())
}

/// Charge on the `+` barrel of a pair at ±1 V, from above and per metre of a plane with openings of radius `ra`.
fn antipad_charge(config: &Via25dConfig, ra: f64, is_slot: bool) -> Result<f64, String> {
    let (scene, discrete, _) = mesh_antipad(config, ra, is_slot)?;
    let net = |name| scene.net_by_name(name).ok_or("the antipads of a pair have two barrels");
    let (plus, minus) = (net("sig_p")?, net("sig_n")?);
    let excitations = vec![vec![(plus, 1.0), (minus, -1.0)]];
    let SolveOutput::Solutions(solutions) = (SolveJob::SolveNets { scene: discrete.clone(), excitations }).execute()?
    else {
        return Err("the antipads gave something other than fields".to_owned());
    };
    let field = solutions.first().ok_or("the antipads gave no field")?;
    Ok(field.conductor_charge(discrete.net_nodes(plus).iter().copied()))
}

/// Geometry summary of the axisymmetric side `(r, z)` model, needed to de-embed excess
/// discontinuity capacitances cleanly without double-counting the uniform barrel capacitance.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SideModelGeometry {
    /// Physical `(z0, z1)` for every layer in `via.stackup.layers`.
    pub layer_spans: Vec<(f64, f64)>,
    /// Physical `(z_lo, z_hi)` of the plated signal barrel (after drill span and backdrills).
    pub barrel_z: (f64, f64),
    /// Physical `(z_lo, z_hi)` of the equivalent grounded return cylinder, if present.
    pub return_cyl_z: Option<(f64, f64)>,
    /// Inner radius of the equivalent grounded return cylinder (metres).
    pub return_cyl_r_m: f64,
    /// Outer radial extent of the modelled planes/board (metres).
    pub board_radius_m: f64,
}

/// Computes the physical barrel `z` span (respecting `drill`, `backdrill_top`, `backdrill_bottom`)
/// using true stackup layer spans.
pub fn physical_barrel_z_range(
    via: &ViaConfig,
    spans: &[(f64, f64)],
) -> Option<(f64, f64)> {
    let (drill_top, drill_bottom) = via.drill_indices()?;
    let mut hi = spans[drill_top].1;
    let mut lo = spans[drill_bottom].0;
    if let Some(bd) = via.backdrill_top
        && let Some(entry_idx) = via.entry_signal_idx()
    {
        hi = (spans[entry_idx].1 + bd.residual_stub_m).min(hi);
    }
    if let Some(bd) = via.backdrill_bottom
        && let Some(exit_idx) = via.exit_signal_idx()
    {
        lo = (spans[exit_idx].0 - bd.residual_stub_m).max(lo);
    }
    Some((lo, hi))
}

/// Builds the axisymmetric cylindrical `(r, z)` cross-section of a single signal barrel through
/// `via.stackup`, including pads, NFPs, plane antipads, coplanar ground pour rings, backdrill air
/// cavities, and an equivalent grounded return cylinder at `return_cyl_r_m`. Every antipad is round here.
pub fn build_side_scene(
    via: &ViaConfig,
    return_cyl_r_m: f64,
) -> Result<(ContinuousScene2d, SideModelGeometry), String> {
    let spans = physical_layer_z_spans(via).ok_or("via stackup has no copper layers")?;
    let cu_indices = via.copper_indices();
    let first_cu = *cu_indices.first().ok_or("no copper layers")?;
    let last_cu = *cu_indices.last().ok_or("no copper layers")?;
    let (drill_top, drill_bottom) = via
        .drill_indices()
        .ok_or("invalid drill span")?;
    let (barrel_lo, barrel_hi) = physical_barrel_z_range(via, &spans)
        .ok_or("invalid barrel z range")?;

    let r_barrel = via.barrel_radius_m();
    let r_antipad = via.max_antipad_radius_m();
    let r_backdrill_max = [via.backdrill_top, via.backdrill_bottom]
        .into_iter()
        .flatten()
        .map(|bd| bd.radius_m())
        .fold(0.0_f64, f64::max);

    // A pour that starts further out is behind the cylinder, and doesn't move it
    let min_cyl_r = r_antipad
        .max(r_backdrill_max)
        .max(via.max_pad_radius_m())
        + 0.15e-3;
    let r_cyl = return_cyl_r_m.max(min_cyl_r);
    let r_board = (r_cyl + 0.6e-3).max(2.0 * r_antipad);

    let mut scene = ContinuousScene2d::cylindrical();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("via");

    // 1. Dielectric and surface soldermask layers across [0, r_board]
    let mut diel_stripe = 0usize;
    for (idx, layer) in via.stackup.layers.iter().enumerate() {
        let StackupLayerKind::Dielectric { kind, .. } = layer.kind else {
            continue;
        };
        let (mut z0, mut z1) = spans[idx];
        if kind == DielectricKind::SolderMask && idx == 0 && idx + 1 == first_cu {
            z0 = spans[first_cu].0;
        } else if kind == DielectricKind::SolderMask
            && idx + 1 == via.stackup.layers.len()
            && idx == last_cu + 1
        {
            z1 = spans[last_cu].1;
        } else {
            if idx > 0 && via.stackup.layers[idx - 1].is_copper() && (idx - 1) > first_cu {
                z1 = spans[idx - 1].1;
            }
            if idx + 1 < via.stackup.layers.len()
                && via.stackup.layers[idx + 1].is_copper()
                && (idx + 1) < last_cu
            {
                z0 = spans[idx + 1].0;
            }
        }
        let stripe = diel_stripe;
        if kind == DielectricKind::Dielectric {
            diel_stripe += 1;
        }
        if z1 > z0 {
            let mat = dielectric_material_2d(layer, kind, stripe);
            let id = scene.add_dielectric(mat, Shape2d::rect([0.0, z0], [r_board, z1]));
            scene.label(id, format!("L{idx}_{}", layer.name));
        }
    }

    // 2. Backdrill air cavities (overwrite substrate with air er = 1.0)
    let board_top = spans.iter().map(|s| s.1).fold(f64::NEG_INFINITY, f64::max);
    let board_bot = spans.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
    let air_mat = Material2d::dielectric("Backdrill Air", 1.0, [0.75, 0.85, 0.95, 0.35]);
    for (bd, z0, z1, name) in [
        (via.backdrill_top, barrel_hi, board_top, "backdrill_top"),
        (via.backdrill_bottom, board_bot, barrel_lo, "backdrill_bottom"),
    ] {
        if let Some(bd) = bd
            && z1 > z0
        {
            let r_bd = bd.radius_m();
            let id = scene.add_dielectric(air_mat.clone(), Shape2d::rect([0.0, z0], [r_bd, z1]));
            scene.label(id, name);
        }
    }

    // Helper: add a copper horizontal band (thick rect or zero-thickness sheet segment)
    let add_copper_band = |scene: &mut ContinuousScene2d,
                           net: electrostatic_2d::NetId,
                           r0: f64,
                           r1: f64,
                           (z0, z1): (f64, f64),
                           label: String| {
        if r1 <= r0 + 1e-12 {
            return;
        }
        let shape = if z1 - z0 > 1e-12 {
            Shape2d::rect([r0, z0], [r1, z1])
        } else {
            Shape2d::segment([r0, z0], [r1, z0])
        };
        let id = scene.add_conductor(net, shape);
        scene.label(id, label);
    };

    // 3. Solid signal barrel [0, r_barrel] x [barrel_lo, barrel_hi]
    let barrel_id = scene.add_conductor(sig, Shape2d::rect([0.0, barrel_lo], [r_barrel, barrel_hi]));
    scene.label(barrel_id, "via_barrel");

    // 4. Per-copper-layer pads, ground planes (outside antipad), and coplanar ground pour rings
    let poured = via.pour_layer_indices();

    for &layer_idx in &cu_indices {
        let (z0, z1) = spans[layer_idx];
        let layer = &via.stackup.layers[layer_idx];
        let in_drill = (drill_top..=drill_bottom).contains(&layer_idx);
        let r_pad = via.pad_radius_at(layer_idx);
        if r_pad > r_barrel && via.has_pad(layer_idx) {
            add_copper_band(&mut scene, sig, r_barrel, r_pad, (z0, z1), format!("pad_L{layer_idx}"));
        }

        if layer.is_signal() {
            if poured.contains(&layer_idx) {
                let r_start = if in_drill {
                    via.antipad_radius_at(layer_idx).max(r_backdrill_max)
                } else {
                    0.0
                };
                add_copper_band(
                    &mut scene,
                    gnd,
                    r_start,
                    r_board,
                    (z0, z1),
                    format!("pour_L{layer_idx}"),
                );
            }
        } else if layer.is_plane() {
            let r_start = if in_drill {
                via.antipad_radius_at(layer_idx).max(r_backdrill_max)
            } else {
                0.0
            };
            add_copper_band(
                &mut scene,
                gnd,
                r_start,
                r_board,
                (z0, z1),
                format!("plane_L{layer_idx}"),
            );
        }
    }

    // 5. Equivalent grounded return cylinder spanning the return vias' z-range
    let return_cyl_z = via.return_via_span_indices().map(|(a, b)| {
        let (z_lo, z_hi) = (spans[b].0, spans[a].1);
        let id = scene.add_conductor(gnd, Shape2d::segment([r_cyl, z_lo], [r_cyl, z_hi]));
        scene.label(id, "return_via_cyl");
        (z_lo, z_hi)
    });

    let geom = SideModelGeometry {
        layer_spans: spans,
        barrel_z: (barrel_lo, barrel_hi),
        return_cyl_z,
        return_cyl_r_m: r_cyl,
        board_radius_m: r_board,
    };
    Ok((scene, geom))
}

/// Meshes the axisymmetric cylindrical `(r, z)` side cross-section.
pub fn mesh_side(
    config: &Via25dConfig,
    return_cyl_r_m: f64,
) -> Result<(ContinuousScene2d, DiscreteScene2d, MeshReport2d, SideModelGeometry), String> {
    let (scene, geom) = build_side_scene(&config.via, return_cyl_r_m)?;
    let z_lo = geom.layer_spans.last().map_or(0.0, |s| s.0);
    let z_hi = geom.layer_spans.first().map_or(geom.barrel_z.1, |s| s.1);
    let fine_r = (geom.return_cyl_r_m * 1.15).min(geom.board_radius_m);
    let air_v = (0.5 * (z_hi - z_lo)).clamp(0.4e-3, 1.5e-3);
    let air_r = 0.5e-3;

    let mesher = Mesher2d::new()
        .max_cell(config.max_cell_2d_m)
        .max_ratio(config.max_ratio_2d)
        .padding_axis(Axis2d::X, 0.0, air_r)
        .padding_axis(Axis2d::Y, air_v, air_v)
        .refine(Aabb2d::new([0.0, z_lo], [fine_r, z_hi]), config.resolution_2d_m)
        .corner_cell(config.resolution_2d_m / 6.0);

    let (discrete, report) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
    Ok((scene, discrete, report, geom))
}
