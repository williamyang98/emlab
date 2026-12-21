//! Full-path trace impedance profiling (2D cross-sections + 2.5D via-jump ABCD cascade + TDR).

use std::f64::consts::PI;

use rf_math::{
    C0_SI, Complex64, TdrProfile, TdrSection, irfft_real, recommended_gaussian_pulse, rfft_real,
    rfftfreq, tdr_distance_m,
};
use via_25d::{Abcd, Via25dConfig, ViaNetworkModel, run_sync as run_via_25d};
use via_design::{
    GroundViaSpec, ReturnViaRing, RingAngles, TraceWidth, ViaConfig, ViaShape, ViaSpan, ViaTopology,
};

use crate::{
    board::PcbBoard,
    error::PcbImportError,
    geometry::hypot2,
    path::{TracePathItem, TraceSpan, ViaJump, extract_trace_path, find_return_vias},
    slicer::{CrossSectionConfig, SignalNets, SliceCache, SliceResult, solve_cross_section},
};

/// Summary of one via jump detected and solved along a traced path.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaJumpResult {
    /// Distance along the path where this via jump occurs (metres).
    pub distance_m: f64,
    /// Via centre `(x, y)` (or midpoint of differential pair) in board coordinates (metres).
    pub center: [f64; 2],
    pub entry_layer: usize,
    pub exit_layer: usize,
    pub drill_diameter_m: f64,
    pub pad_diameter_m: f64,
    pub antipad_radius_m: f64,
    pub return_via_count: usize,
    /// Core impedance (`Z0` or `Z_diff`) predicted by `via_25d` (ohms).
    pub core_z_ohms: f64,
    /// Differential via pitch (metres), if differential.
    pub via_pitch_m: Option<f64>,
}

/// Complete output of profiling a single-ended or differential trace (with any via jumps) on a
/// [`PcbBoard`].
#[derive(Clone, Debug)]
pub struct TraceProfileResults {
    pub net_names: Vec<String>,
    pub is_differential: bool,
    pub target_z0_ohms: f64,
    pub total_length_m: f64,
    /// Spatial 2D cross-section impedance samples along every trace span.
    pub samples: Vec<SliceResult>,
    /// Solved 2.5D via jumps along the path.
    pub via_jumps: Vec<ViaJumpResult>,
    /// Broadband frequency grid (Hz) for `s11` and `s21`.
    pub freqs_hz: Vec<f64>,
    pub s11: Vec<Complex64>,
    pub s21: Vec<Complex64>,
    /// Synthesized Gaussian-pulse TDR profile along the full cascaded path.
    pub tdr: TdrProfile,
    /// `(round_trip_time_ps, Z_ohms)` cropped to the active trace window.
    pub tdr_by_time_ps: Vec<[f64; 2]>,
    /// `(distance_mm, Z_ohms)` mapped along the path from Port 1.
    pub tdr_by_distance_mm: Vec<[f64; 2]>,
    /// Honest modelling caveats collected from the path/via solvers.
    pub caveats: Vec<String>,
}

/// One element in the full-board trace + via ABCD cascade.
enum PathElement {
    Tline {
        z0_ohms: f64,
        vp_m_s: f64,
        length_m: f64,
    },
    Via(ViaNetworkModel),
}

impl PathElement {
    fn abcd(&self, freq_hz: f64) -> Abcd {
        match self {
            Self::Tline {
                z0_ohms,
                vp_m_s,
                length_m,
            } => Abcd::tline(*z0_ohms, *vp_m_s, *length_m, freq_hz),
            Self::Via(net) => net.via_only_abcd(freq_hz),
        }
    }
}

/// Profiles a single-ended net across all its trace spans and via jumps.
pub fn analyze_trace_single_ended(
    board: &PcbBoard,
    net: &str,
    config: &CrossSectionConfig,
) -> Result<TraceProfileResults, PcbImportError> {
    board.validate()?;
    let path = extract_trace_path(board, net, None, None)?;
    let target_z0 = config.target_z0_ohms.unwrap_or(50.0);

    let mut cache = SliceCache::new();
    let mut samples = Vec::new();
    let mut via_jumps = Vec::new();
    let mut elements = Vec::new();
    let mut tdr_sections = Vec::new();
    let mut caveats = Vec::new();
    let mut dist_m = 0.0;

    for item in &path.items {
        match item {
            TracePathItem::Span(span) => {
                sample_single_span(
                    board,
                    span,
                    net,
                    config,
                    &mut dist_m,
                    &mut cache,
                    &mut samples,
                    &mut elements,
                    &mut tdr_sections,
                )?;
            }
            TracePathItem::ViaJump(jump) => {
                let (vj, net_model, via_len, via_er, via_caveats) = solve_via_jump(
                    board,
                    jump,
                    None,
                    dist_m,
                    target_z0,
                    samples.last().map(|s| s.trace_width_m),
                    None,
                    config.f_max_hz,
                )?;
                via_jumps.push(vj);
                elements.push(PathElement::Via(net_model));
                tdr_sections.push(TdrSection::new("via", via_len, C0_SI / via_er.sqrt()));
                dist_m += via_len;
                caveats.extend(via_caveats);
            }
        }
    }

    synthesize_profile(
        vec![net.to_owned()],
        false,
        target_z0,
        dist_m,
        samples,
        via_jumps,
        &elements,
        &tdr_sections,
        config.f_max_hz,
        caveats,
    )
}

/// Profiles a coupled differential pair `(net_p, net_n)` across its trace spans and via jumps.
pub fn analyze_trace_differential(
    board: &PcbBoard,
    net_p: &str,
    net_n: &str,
    config: &CrossSectionConfig,
) -> Result<TraceProfileResults, PcbImportError> {
    board.validate()?;
    let path_p = extract_trace_path(board, net_p, None, None)?;
    let path_n = extract_trace_path(board, net_n, None, None)?;
    if path_p.items.len() != path_n.items.len() {
        return Err(PcbImportError::PathNotFound(format!(
            "differential nets '{net_p}' ({} items) and '{net_n}' ({} items) have mismatched topology",
            path_p.items.len(),
            path_n.items.len()
        )));
    }
    let target_z0 = config.target_z0_ohms.unwrap_or(100.0);

    let mut cache = SliceCache::new();
    let mut samples = Vec::new();
    let mut via_jumps = Vec::new();
    let mut elements = Vec::new();
    let mut tdr_sections = Vec::new();
    let mut caveats = Vec::new();
    let mut dist_m = 0.0;

    for (item_p, item_n) in path_p.items.iter().zip(&path_n.items) {
        match (item_p, item_n) {
            (TracePathItem::Span(sp), TracePathItem::Span(sn)) => {
                if sp.layer != sn.layer {
                    return Err(PcbImportError::PathNotFound(format!(
                        "differential pair spans are on different layers ({} vs {})",
                        sp.layer, sn.layer
                    )));
                }
                sample_diff_span(
                    board,
                    sp,
                    sn,
                    net_p,
                    net_n,
                    config,
                    &mut dist_m,
                    &mut cache,
                    &mut samples,
                    &mut elements,
                    &mut tdr_sections,
                )?;
            }
            (TracePathItem::ViaJump(jp), TracePathItem::ViaJump(jn)) => {
                let (vj, net_model, via_len, via_er, via_caveats) = solve_via_jump(
                    board,
                    jp,
                    Some(jn),
                    dist_m,
                    target_z0,
                    samples.last().map(|s| s.trace_width_m),
                    samples.last().and_then(|s| s.pair_gap_m),
                    config.f_max_hz,
                )?;
                via_jumps.push(vj);
                elements.push(PathElement::Via(net_model));
                tdr_sections.push(TdrSection::new("via", via_len, C0_SI / via_er.sqrt()));
                dist_m += via_len;
                caveats.extend(via_caveats);
            }
            _ => {
                return Err(PcbImportError::PathNotFound(
                    "differential pair paths do not align on span/via sequence".into(),
                ));
            }
        }
    }

    synthesize_profile(
        vec![net_p.to_owned(), net_n.to_owned()],
        true,
        target_z0,
        dist_m,
        samples,
        via_jumps,
        &elements,
        &tdr_sections,
        config.f_max_hz,
        caveats,
    )
}

#[allow(clippy::too_many_arguments)]
fn sample_single_span(
    board: &PcbBoard,
    span: &TraceSpan,
    net: &str,
    config: &CrossSectionConfig,
    dist_m: &mut f64,
    cache: &mut SliceCache,
    samples: &mut Vec<SliceResult>,
    elements: &mut Vec<PathElement>,
    tdr_sections: &mut Vec<TdrSection>,
) -> Result<(), PcbImportError> {
    let n_bins = ((span.length_m / config.sample_step_m.max(0.1e-3)).ceil() as usize).max(1);
    let ds = span.length_m / n_bins as f64;
    for k in 0..n_bins {
        let s_mid = (k as f64 + 0.5) * ds;
        let (pos, tan, _w) = span.sample_at(s_mid);
        let cut_dir = [-tan[1], tan[0]];
        let slice = solve_cross_section(
            board,
            *dist_m + s_mid,
            pos,
            cut_dir,
            span.layer,
            SignalNets::Single(net),
            config,
            Some(cache),
        )?;
        elements.push(PathElement::Tline {
            z0_ohms: slice.primary_z_ohms(),
            vp_m_s: slice.vp_m_s,
            length_m: ds,
        });
        tdr_sections.push(TdrSection::new("trace", ds, slice.vp_m_s));
        samples.push(slice);
    }
    *dist_m += span.length_m;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sample_diff_span(
    board: &PcbBoard,
    sp: &TraceSpan,
    sn: &TraceSpan,
    net_p: &str,
    net_n: &str,
    config: &CrossSectionConfig,
    dist_m: &mut f64,
    cache: &mut SliceCache,
    samples: &mut Vec<SliceResult>,
    elements: &mut Vec<PathElement>,
    tdr_sections: &mut Vec<TdrSection>,
) -> Result<(), PcbImportError> {
    let mean_len = 0.5 * (sp.length_m + sn.length_m);
    let n_bins = ((mean_len / config.sample_step_m.max(0.1e-3)).ceil() as usize).max(1);
    let ds = mean_len / n_bins as f64;
    for k in 0..n_bins {
        let frac = (k as f64 + 0.5) / n_bins as f64;
        let (p_pos, p_tan, _) = sp.sample_at(frac * sp.length_m);
        let (n_pos, _) = sn.closest_point(p_pos);
        let mid = [0.5 * (p_pos[0] + n_pos[0]), 0.5 * (p_pos[1] + n_pos[1])];
        // Cut direction: along p_pos - n_pos when separated, else perpendicular to tangent.
        let sep = [p_pos[0] - n_pos[0], p_pos[1] - n_pos[1]];
        let sep_len = hypot2(sep[0], sep[1]);
        let cut_dir = if sep_len > 1e-6 {
            [sep[0] / sep_len, sep[1] / sep_len]
        } else {
            [-p_tan[1], p_tan[0]]
        };
        let slice = solve_cross_section(
            board,
            *dist_m + (k as f64 + 0.5) * ds,
            mid,
            cut_dir,
            sp.layer,
            SignalNets::Differential {
                pos: net_p,
                neg: net_n,
            },
            config,
            Some(cache),
        )?;
        elements.push(PathElement::Tline {
            z0_ohms: slice.primary_z_ohms(),
            vp_m_s: slice.vp_m_s,
            length_m: ds,
        });
        tdr_sections.push(TdrSection::new("trace", ds, slice.vp_m_s));
        samples.push(slice);
    }
    *dist_m += mean_len;
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_via_jump(
    board: &PcbBoard,
    jump_p: &ViaJump,
    jump_n: Option<&ViaJump>,
    dist_m: f64,
    target_z0: f64,
    trace_width_m: Option<f64>,
    trace_gap_m: Option<f64>,
    f_max_hz: f64,
) -> Result<(ViaJumpResult, ViaNetworkModel, f64, f64, Vec<String>), PcbImportError> {
    let center = match jump_n {
        Some(jn) => [
            0.5 * (jump_p.center[0] + jn.center[0]),
            0.5 * (jump_p.center[1] + jn.center[1]),
        ],
        None => jump_p.center,
    };
    let via_pitch_m =
        jump_n.map(|jn| hypot2(jump_p.center[0] - jn.center[0], jump_p.center[1] - jn.center[1]));

    let drill_d = jump_p.drill.drill_diameter_m;
    let barrel_r = 0.5 * drill_d;
    let pad_d = jump_p
        .drill
        .pad_diameter_m
        .or_else(|| {
            board.measure_pad_diameter_m(
                jump_p.center,
                jump_p.entry_layer,
                jump_p.drill.net.as_deref(),
            )
        })
        .unwrap_or(drill_d + 0.25e-3)
        .max(drill_d + 0.10e-3);

    // Measure antipad radius on the planes spanned by the via.
    let plane_rows = board.stackup.plane_layer_indices();
    let measured_antipads: Vec<f64> = plane_rows
        .iter()
        .filter_map(|&row| board.measure_antipad_radius_m(jump_p.center, row))
        .collect();
    let antipad_r = measured_antipads
        .first()
        .copied()
        .unwrap_or((0.5 * pad_d + 0.20e-3).max(barrel_r + 0.25e-3));
    let exit_antipad_r = if measured_antipads.len() >= 2
        && (measured_antipads.last().unwrap() - antipad_r).abs() > 0.03e-3
    {
        measured_antipads.last().copied()
    } else {
        None
    };

    // Gather ground return vias near the signal via barrel(s) (measured to the nearest barrel).
    let ret_vias = find_return_vias(board, center, jump_p.drill.net.as_deref());
    let barrel_centers: Vec<[f64; 2]> = match jump_n {
        Some(jn) => vec![jump_p.center, jn.center],
        None => vec![jump_p.center],
    };
    let mut local_ret_dists: Vec<f64> = ret_vias
        .iter()
        .map(|p| {
            barrel_centers
                .iter()
                .map(|b| hypot2(p[0] - b[0], p[1] - b[1]))
                .fold(f64::INFINITY, f64::min)
        })
        .filter(|&d| d >= antipad_r + 0.05e-3 && d <= 2.5e-3)
        .collect();
    local_ret_dists.sort_by(|a, b| a.total_cmp(b));
    let ret_count = local_ret_dists.len();
    let mean_ring_r = if ret_count > 0 {
        // Use the closest ring of return vias (up to 6).
        let take = ret_count.min(6);
        local_ret_dists[..take].iter().sum::<f64>() / take as f64
    } else {
        antipad_r + 0.35e-3
    };

    let copper_rows: Vec<usize> = board
        .stackup
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.is_copper().then_some(i))
        .collect();
    let entry_cu = copper_rows
        .iter()
        .position(|&r| r == jump_p.entry_layer)
        .unwrap_or(0);
    let exit_cu = copper_rows
        .iter()
        .position(|&r| r == jump_p.exit_layer)
        .unwrap_or(copper_rows.len().saturating_sub(1));
    let (top_cu, bot_cu) = if entry_cu <= exit_cu {
        (entry_cu, exit_cu)
    } else {
        (exit_cu, entry_cu)
    };

    let per_barrel_ret = if via_pitch_m.is_some() {
        (ret_count / 2).clamp(1, 4)
    } else {
        ret_count.min(8)
    };
    let ring_r = mean_ring_r.max(antipad_r + 0.25e-3);
    let pitch = via_pitch_m.unwrap_or(0.0);
    let board_width_m = (pitch + 2.0 * ring_r + 4.0e-3).max(8.0e-3);
    let mut via_cfg = ViaConfig {
        stackup: board.stackup.clone(),
        entry_layer: top_cu,
        exit_layer: bot_cu,
        barrel_radius_m: barrel_r,
        pad_diameter_m: pad_d,
        antipad_radius_m: antipad_r.max(barrel_r + 0.10e-3),
        exit_antipad_radius_m: exit_antipad_r,
        port_ohms: target_z0,
        f_max_hz,
        board_width_m,
        return_vias: ReturnViaRing {
            radius_m: ring_r,
            via: GroundViaSpec {
                radius_m: 0.15e-3,
                shape: ViaShape::Round,
                span: ViaSpan::Through,
            },
            angles: RingAngles::Auto {
                count: per_barrel_ret,
            },
            mirror: true,
        },
        topology: match via_pitch_m {
            Some(pitch) => ViaTopology::Differential {
                via_pitch_m: pitch.max(pad_d + 0.10e-3),
                trace_gap_m: trace_gap_m.unwrap_or(0.18e-3).max(0.05e-3),
            },
            None => ViaTopology::SingleEnded,
        },
        ..Default::default()
    };
    if let Some(w) = trace_width_m {
        via_cfg.trace_width = TraceWidth::FixedM(w);
        via_cfg.exit_trace_width = Some(TraceWidth::FixedM(w));
    }

    let v25_cfg = Via25dConfig::from_via(via_cfg);
    let v25_res = run_via_25d(&v25_cfg).map_err(PcbImportError::Via25d)?;

    let z_spans = board.stackup.z_spans_from_bottom();
    let z_entry = 0.5 * (z_spans[jump_p.entry_layer].0 + z_spans[jump_p.entry_layer].1);
    let z_exit = 0.5 * (z_spans[jump_p.exit_layer].0 + z_spans[jump_p.exit_layer].1);
    let via_len = (z_entry - z_exit).abs().max(0.1e-3);

    let jump_res = ViaJumpResult {
        distance_m: dist_m,
        center,
        entry_layer: jump_p.entry_layer,
        exit_layer: jump_p.exit_layer,
        drill_diameter_m: drill_d,
        pad_diameter_m: pad_d,
        antipad_radius_m: antipad_r,
        return_via_count: ret_count,
        core_z_ohms: v25_res.network.core_z_ohms,
        via_pitch_m,
    };
    let core_er = v25_res.network.core_er;
    Ok((jump_res, v25_res.network, via_len, core_er, v25_res.caveats))
}

#[allow(clippy::too_many_arguments)]
fn synthesize_profile(
    net_names: Vec<String>,
    is_differential: bool,
    target_z0_ohms: f64,
    total_length_m: f64,
    samples: Vec<SliceResult>,
    via_jumps: Vec<ViaJumpResult>,
    elements: &[PathElement],
    tdr_sections: &[TdrSection],
    f_max_hz: f64,
    caveats: Vec<String>,
) -> Result<TraceProfileResults, PcbImportError> {
    let round_trip_s: f64 = tdr_sections
        .iter()
        .map(|s| 2.0 * s.length_m / s.velocity_m_s)
        .sum();
    let dt = (1.0 / (40.0 * f_max_hz)).min(0.25e-12);
    let min_duration = (round_trip_s + 0.6e-9).max(1.2e-9);
    let n_steps = ((min_duration / dt).ceil() as usize)
        .next_power_of_two()
        .clamp(4096, 32768);

    let atten_db = 20.0;
    let delay_sigmas = 4.0;
    let pulse_f32 = recommended_gaussian_pulse(dt, f_max_hz, n_steps, 1.0, atten_db, delay_sigmas);
    let ln_factor = (atten_db / 20.0) * 10.0f64.ln();
    let sigma_t = (2.0 * ln_factor).sqrt() / (2.0 * PI * f_max_hz);
    let pulse_delay_s = delay_sigmas * sigma_t;

    let inc_scale = if is_differential { 1.0 } else { 0.5 };
    let incident: Vec<f64> = pulse_f32
        .iter()
        .map(|&v| inc_scale * f64::from(v))
        .collect();

    let (nfft, a_spec) = rfft_real(&incident, n_steps);
    let freqs = rfftfreq(nfft, dt);
    let mut b1_spec = Vec::with_capacity(freqs.len());
    let mut sp_freqs_hz = Vec::new();
    let mut sp_s11 = Vec::new();
    let mut sp_s21 = Vec::new();

    for (k, &f) in freqs.iter().enumerate() {
        let mut abcd = Abcd::IDENTITY;
        for el in elements {
            abcd = abcd * el.abcd(f);
        }
        let (s11, s21) = abcd.to_sparams(target_z0_ohms);
        b1_spec.push(s11 * a_spec[k]);
        if (0.25e9..=f_max_hz).contains(&f) {
            sp_freqs_hz.push(f);
            sp_s11.push(s11);
            sp_s21.push(s21);
        }
    }

    let reflected = irfft_real(&b1_spec, nfft)[..n_steps].to_vec();
    let tdr = TdrProfile::new(
        &incident,
        &reflected,
        dt,
        pulse_delay_s,
        target_z0_ohms,
        tdr_sections,
    );

    let t_end_ps = round_trip_s * 1e12 + 80.0;
    let tdr_by_time_ps: Vec<[f64; 2]> = tdr
        .samples()
        .map(|(t, z)| [t * 1e12, z])
        .filter(|p| (-40.0..=t_end_ps).contains(&p[0]))
        .collect();
    let tdr_by_distance_mm: Vec<[f64; 2]> = tdr_by_time_ps
        .iter()
        .filter(|p| p[0] >= 0.0)
        .map(|&[tp, z]| [tdr_distance_m(tdr_sections, tp * 1e-12) * 1e3, z])
        .collect();

    Ok(TraceProfileResults {
        net_names,
        is_differential,
        target_z0_ohms,
        total_length_m,
        samples,
        via_jumps,
        freqs_hz: sp_freqs_hz,
        s11: sp_s11,
        s21: sp_s21,
        tdr,
        tdr_by_time_ps,
        tdr_by_distance_mm,
        caveats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_demo_single_ended_trace_with_cutout_and_via_jump() {
        let board = PcbBoard::demo_4layer_single_ended();
        let cfg = CrossSectionConfig::default();
        let res = analyze_trace_single_ended(&board, "SIG1", &cfg).expect("analyze SIG1");
        assert!(!res.samples.is_empty());
        assert_eq!(res.via_jumps.len(), 1);
        assert!((res.via_jumps[0].antipad_radius_m - 0.55e-3).abs() < 1e-5);
        assert_eq!(res.via_jumps[0].return_via_count, 2);

        let z_min = res
            .samples
            .iter()
            .map(SliceResult::primary_z_ohms)
            .fold(f64::INFINITY, f64::min);
        let z_max = res
            .samples
            .iter()
            .map(SliceResult::primary_z_ohms)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(z_min < 56.0, "expected ~50 ohm baseline, got {z_min:.2}");
        assert!(z_max > 80.0, "expected cutout spike > 80 ohm, got {z_max:.2}");
        assert!(!res.tdr_by_distance_mm.is_empty());
        assert!(!res.s11.is_empty());
    }

    #[test]
    fn profiles_demo_differential_pair_with_via_jump() {
        let board = PcbBoard::demo_4layer_differential();
        let cfg = CrossSectionConfig::default();
        let res = analyze_trace_differential(&board, "USB_DP", "USB_DN", &cfg)
            .expect("analyze diff pair");
        assert!(res.is_differential);
        assert_eq!(res.via_jumps.len(), 1);
        assert!((res.via_jumps[0].via_pitch_m.unwrap() - 0.80e-3).abs() < 1e-6);
        assert_eq!(res.via_jumps[0].return_via_count, 4);
        assert!(!res.tdr_by_distance_mm.is_empty());
    }
}
