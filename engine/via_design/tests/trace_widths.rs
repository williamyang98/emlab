//! The fields for the trace widths of both layers.
#![cfg(feature = "ui")]

use egui_kittest::{Harness, kittest::Queryable as _};
use pcb_stackup::LengthUnit;
use via_design::{FeedEnd, TraceWidth, ViaConfig, ViaPreset, ui::trace_widths_ui};

#[test]
fn trace_widths_are_set_apart_or_together() {
    let config = ViaConfig::from_preset(ViaPreset::FourLayerToInner);
    let mut h = Harness::builder().with_size([320.0, 240.0]).with_accessibility_check(false).build_ui_state(
        |ui, config: &mut ViaConfig| trace_widths_ui(ui, config, LengthUnit::Mm, &mut None),
        config.clone(),
    );
    h.run();
    let widths = |c: &ViaConfig| FeedEnd::ALL.map(|end| c.trace_width_at(end).unwrap());
    let start = widths(&config);
    assert!(start[1] < start[0], "the stripline is narrower: {start:?}");

    let pick = |h: &mut Harness<'_, ViaConfig>, from: &str, to: &str| {
        h.get_by_value(from).click();
        h.run();
        h.get_by_role_and_label(egui::accesskit::Role::Button, to).click();
        h.run();
    };
    // The preset solves each trace on its own layer.
    pick(&mut h, "Auto", "Same as W0");
    assert_eq!(h.state().exit_trace_width, Some(TraceWidth::SameAsEntry));
    assert_eq!(widths(h.state()), [start[0]; 2], "the very same width");
    pick(&mut h, "Same as W0", "Custom");
    assert_eq!(h.state().exit_trace_width, Some(TraceWidth::FixedM(start[0])));
    pick(&mut h, "Custom", "Auto");
    assert_eq!(h.state().exit_trace_width, Some(TraceWidth::AutoTargetOhms(50.0)));
    assert_eq!(widths(h.state()), start);

    // Fixing W0 leaves the exit on Auto, also when it had no setting of its own.
    h.state_mut().exit_trace_width = None;
    h.run();
    h.get_by_role_and_label(egui::accesskit::Role::CheckBox, "Auto").click();
    h.run();
    assert_eq!(h.state().trace_width, TraceWidth::FixedM(start[0]));
    assert_eq!(h.state().exit_trace_width, Some(TraceWidth::AutoTargetOhms(50.0)));
    assert_eq!(widths(h.state()), start);
    // "Same as W0" goes along with a changed W0.
    pick(&mut h, "Auto", "Same as W0");
    h.state_mut().trace_width = TraceWidth::FixedM(0.5e-3);
    assert_eq!(widths(h.state()), [0.5e-3; 2]);
}
