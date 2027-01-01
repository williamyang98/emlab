//! Words for what is only drawn, for those who can't see it: screen readers, tests and the assistant.
//!
//! @design(assistant#how-it-is-built)

use egui::{Response, Role, Ui, WidgetInfo};

/// Gives a view that a page draws by hand a name, and a description of what it `shows` at the moment: what it is of,
/// from where, and what is on or picked. Not what it looks like, or how to use it.
///
/// The name always stays the same. `shows` is only asked while something reads the page.
pub fn describe_view(ui: &Ui, response: &Response, name: &str, shows: impl FnOnce() -> String) {
    response.widget_info(|| WidgetInfo::labeled(Role::Image, ui.is_enabled(), name));
    // Asked outside of the closure of the node, as egui is locked in there
    if ui.ctx().accesskit_node_builder(response.id, |_| ()).is_some() {
        let shows = shows();
        ui.ctx().accesskit_node_builder(response.id, |node| node.set_description(shows));
    }
}
