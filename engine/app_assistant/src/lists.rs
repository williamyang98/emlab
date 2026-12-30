//! What there is to choose from in a list that is closed. Only an open list has its entries, so it is opened, read and
//! closed again in passes that egui throws away. The user sees nothing of it, and no page has to do anything for it.

use std::collections::HashMap;

use egui::{Context, Id, Popup, Ui, accesskit::NodeId};

use crate::outline::plain;

/// It opens in the first pass, but is invisible, as egui only measures it. It can be read in the second. The third one
/// is for the user, without it.
const PASSES: usize = 3;

#[derive(Default)]
pub(crate) struct Lists {
    /// What is still to be read, the next one last.
    wanted: Vec<NodeId>,
    /// The popup of the list that is read in this frame.
    open: Option<Id>,
    /// egui complains if too many frames after each other throw passes away, so every other one does.
    has_rest: bool,
    found: HashMap<NodeId, Vec<String>>,
}

impl Lists {
    pub fn want(&mut self, lists: impl IntoIterator<Item = NodeId>) {
        self.wanted.extend(lists);
    }

    pub fn is_done(&self) -> bool {
        self.wanted.is_empty()
    }

    /// The entries of the lists that could be read. The others are given up.
    pub fn take(&mut self) -> HashMap<NodeId, Vec<String>> {
        self.wanted.clear();
        std::mem::take(&mut self.found)
    }
}

/// The id of a widget in the pass before, from the one that a screen reader knows.
fn widget_id(ctx: &Context, node: NodeId) -> Option<Id> {
    ctx.viewport(|viewport| {
        let mut widgets = viewport.prev_pass.widgets.layers();
        widgets.find_map(|(_, widgets)| {
            let mut ids = widgets.iter().map(|widget| widget.id);
            ids.find(|id| id.accesskit_id() == node)
        })
    })
}

/// The names of what can be picked in an open popup, from the top.
fn entries(ctx: &Context, popup: Id) -> Vec<String> {
    let ids: Vec<Id> = ctx.viewport(|viewport| {
        let layers = viewport.this_pass.widgets.layers();
        let layers = layers.filter(|(layer, _)| layer.id == popup);
        layers
            .flat_map(|(_, widgets)| widgets.iter().map(|widget| widget.id))
            .collect()
    });
    let name = |id: Id| {
        // Asking for a node that isn't there would make one
        if !ctx.has_accesskit_node(id) {
            return None;
        }
        let name = ctx.accesskit_node_builder(id, |node| {
            let label = node.label().filter(|_| !node.is_disabled());
            label.map(plain)
        });
        name.flatten().filter(|name| !name.is_empty())
    };
    ids.into_iter().filter_map(name).collect()
}

impl egui::Plugin for Lists {
    fn debug_name(&self) -> &'static str {
        "assistant_lists"
    }

    fn setup(&mut self, ctx: &Context) {
        ctx.options_mut(|options| {
            options.max_passes = options.max_passes.max(PASSES.try_into().expect("not zero"));
        });
    }

    fn on_begin_pass(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx();
        if ctx.current_pass_index() > 0 {
            return;
        }
        self.open = None;
        self.has_rest = !self.has_rest;
        // One that the user has open would close
        if self.has_rest || self.wanted.is_empty() || Popup::is_any_open(ctx) {
            return;
        }
        let list = self.wanted.last().and_then(|&list| widget_id(ctx, list));
        let Some(list) = list else {
            self.wanted.pop();
            return;
        };
        // As `egui::ComboBox` names it
        let popup = list.with("popup");
        Popup::open_id(ctx, popup);
        self.open = Some(popup);
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        let (ctx, Some(popup)) = (ui.ctx(), self.open) else {
            return;
        };
        match ctx.current_pass_index() {
            0 => ctx.request_discard("the assistant opens a list to read it"),
            1 => {
                if let Some(list) = self.wanted.pop() {
                    self.found.insert(list, entries(ctx, popup));
                }
                Popup::close_id(ctx, popup);
                ctx.request_discard("the assistant closes the list again");
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use egui::accesskit::Role;
    use egui_kittest::{Harness, kittest::Queryable as _};

    use super::*;

    #[test]
    fn a_closed_list_is_read_without_showing_it() {
        const COLOURS: [&str; 3] = ["Red", "Green", "Blue"];
        #[derive(Default)]
        struct State {
            text: String,
            list: Option<NodeId>,
            /// The passes in which the list was open, by their number in the frame.
            open_in: Vec<usize>,
        }
        let mut window = Harness::new_ui_state(
            |ui, state: &mut State| {
                let text = ui.text_edit_singleline(&mut state.text);
                text.accessible_name("Text");
                let list = egui::ComboBox::from_id_salt("colour").selected_text("Red");
                let list = list.show_ui(ui, |ui| {
                    state.open_in.push(ui.ctx().current_pass_index());
                    for colour in COLOURS {
                        ui.selectable_label(colour == "Red", colour).clicked();
                    }
                });
                state.list = Some(list.response.id.accesskit_id());
                list.response.accessible_name("Colour");
            },
            State::default(),
        );
        window.ctx.add_plugin(Lists::default());
        window.get_by_role(Role::TextInput).focus();
        window.run();
        let node = window.state().list.unwrap();
        let ctx = window.ctx.clone();
        let focus = ctx.memory(|memory| memory.focused());
        assert!(focus.is_some());

        ctx.with_plugin(|lists: &mut Lists| lists.want([node]));
        window.run_steps(4);
        let found = ctx.with_plugin(|lists: &mut Lists| (lists.is_done(), lists.take()));
        assert_eq!(
            found,
            Some((
                true,
                HashMap::from([(node, COLOURS.map(str::to_owned).to_vec())])
            ))
        );
        assert_eq!(
            window.state().open_in,
            [0, 1],
            "never in the pass that is shown"
        );
        assert!(window.query_by_label("Green").is_none());
        assert_eq!(
            ctx.memory(|memory| memory.focused()),
            focus,
            "the user can go on typing"
        );

        // The user's own list stays open
        window.get_by_role(Role::ComboBox).click();
        window.run();
        ctx.with_plugin(|lists: &mut Lists| lists.want([node]));
        window.run_steps(4);
        window.get_by_label("Green");
        assert_eq!(
            ctx.with_plugin(|lists: &mut Lists| lists.is_done()),
            Some(false)
        );
    }
}
