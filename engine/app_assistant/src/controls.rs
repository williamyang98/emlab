//! The controls of the running app, by their place in the AccessKit tree.

use egui::{
    Context, Event, Response,
    accesskit::{Action, ActionData, ActionRequest, NodeId, TreeId},
};

/// What makes the app do something with a control, as a screen reader would.
pub(crate) fn act_on(target_node: NodeId, action: Action, data: Option<ActionData>) -> Event {
    Event::AccessKitActionRequest(ActionRequest {
        action,
        target_tree: TreeId::ROOT,
        target_node,
        data,
    })
}

/// The control of `node` as egui knows it, if it was drawn.
pub(crate) fn response(ctx: &Context, node: NodeId) -> Option<Response> {
    let id = ctx.viewport(|viewport| {
        let mut layers = viewport.this_pass.widgets.layers();
        layers.find_map(|(_, widgets)| {
            let mut ids = widgets.iter().map(|widget| widget.id);
            ids.find(|id| id.accesskit_id() == node)
        })
    })?;
    ctx.read_response(id)
}
