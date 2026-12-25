//! What a design comes to, for the results column of a calculator.

use pcb_stackup::LengthUnit;

use crate::{FeedEnd, ViaConfig};

/// `(label, value)` rows with what the fields of `cfg` don't show directly.
pub fn geometry_rows(cfg: &ViaConfig, unit: LengthUnit) -> Vec<(String, String)> {
    let mut geometry = vec![(
        "Via Type".to_owned(),
        if cfg.is_differential() { "Differential" } else { "Single-Ended" }.to_owned(),
    )];
    geometry.push((
        "Drill".to_owned(),
        format!(
            "{} · L{} → L{}",
            cfg.via_kind().label(),
            cfg.copper_idx(cfg.entry_layer).unwrap_or(0),
            cfg.copper_idx(cfg.exit_layer).unwrap_or(0)
        ),
    ));
    if !cfg.pour_layer_indices().is_empty() {
        let pour = cfg.pour;
        geometry.push((
            "Ground Pour".to_owned(),
            // Short enough for the readout column; the gaps are in the pour's settings.
            match (pour.fence, cfg.fence_layout()) {
                    (Some(_), Ok(Some(l))) if l.vias().count() > 0 => format!(
                        "{} fence vias at {}",
                        l.vias().count(),
                        unit.format(l.pitch_m)
                    ),
                    (Some(_), Err(_)) => "fence settings invalid".to_owned(),
                    (Some(_), _) => "no room for a fence".to_owned(),
                    (None, _)
                        if cfg.return_via_span_indices().is_some_and(|(a, b)| {
                            cfg.pour_layer_indices().iter().any(|i| (a..=b).contains(i))
                        }) =>
                    {
                        "tied by the return vias".to_owned()
                    }
                    (None, _) => "floating".to_owned(),
                },
        ));
    }
    for stub in cfg.stubs() {
        geometry.push((
            format!("Stub ({})", stub.side.label()),
            format!(
                "{} · λ/4 ≈ {:.1} GHz",
                unit.format(stub.length_m),
                stub.quarter_wave_hz * 1e-9
            ),
        ));
    }
    match (
        cfg.trace_width_at(FeedEnd::Entry),
        cfg.trace_width_at(FeedEnd::Exit),
    ) {
        (Ok(a), Ok(b)) if (a - b).abs() > 1e-9 => {
            geometry.push((format!("Trace Width {}", cfg.trace_width_symbol(FeedEnd::Entry)), unit.format(a)));
            geometry.push((format!("Trace Width {}", cfg.trace_width_symbol(FeedEnd::Exit)), unit.format(b)));
        }
        (Ok(w), _) => geometry.push(("Trace Width".to_owned(), unit.format(w))),
        _ => {}
    }
    if cfg.is_differential() && let Ok(dx) = cfg.dogbone_dx_m() {
        geometry.push((
            "Dogbone Fanout".to_owned(),
            if dx > 1e-9 {
                format!("45° ({})", unit.format(dx))
            } else {
                "Straight".to_owned()
            },
        ));
    }
    let cutoff = cfg.core_cutoff_hz();
    geometry.push((
        "Core Cavity Cutoff".to_owned(),
        if cutoff.is_finite() {
            format!("{:.1} GHz", cutoff * 1e-9)
        } else {
            "none".to_owned()
        },
    ));
    geometry.push((
        "Mesh Density".to_owned(),
        format!("{:.1} cells / Ø", cfg.cells_across_barrel()),
    ));
    geometry
}
