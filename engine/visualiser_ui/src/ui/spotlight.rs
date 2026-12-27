//! Which size of a design is in use, for the drawings and previews that mark it.

use egui::{Rect, Ui};

/// What a drawing or preview draws attention to: the size that is being edited or pointed at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spotlight<T> {
    /// That of the field being dragged or typed into. A 3D preview turns to it.
    pub editing: Option<T>,
    /// That of the control under the pointer, which is only marked.
    pub pointed: Option<T>,
}

impl<T> Default for Spotlight<T> {
    fn default() -> Self {
        Self { editing: None, pointed: None }
    }
}

impl<T> Spotlight<T> {
    /// What is being edited, or else pointed at.
    pub fn shown(&self) -> Option<&T> {
        self.editing.as_ref().or(self.pointed.as_ref())
    }

    /// Notes `what` while a control that `add_contents` adds is dragged, typed into or pointed at. The innermost of
    /// nested ones counts.
    pub fn watch<R>(&mut self, ui: &mut Ui, what: T, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
        let inner = ui.scope(add_contents);
        self.note(ui, inner.response.rect, what);
        inner.inner
    }

    /// Notes `what` while a control in `rect` is dragged or typed into, or while the pointer is in `rect`. Unless there
    /// is something already.
    pub fn note(&mut self, ui: &Ui, rect: Rect, what: T) {
        if is_held(ui, rect) {
            self.editing.get_or_insert(what);
        } else if ui.rect_contains_pointer(rect) {
            self.pointed.get_or_insert(what);
        }
    }

    /// Notes `what` while a control in `rect` is dragged or typed into, unless there is something already.
    pub fn hold(&mut self, ui: &Ui, rect: Rect, what: T) {
        if is_held(ui, rect) {
            self.editing.get_or_insert(what);
        }
    }
}

/// Whether a control in `rect` is dragged or typed into.
pub fn is_held(ui: &Ui, rect: Rect) -> bool {
    let ctx = ui.ctx();
    // A control that fills `rect` can be a little larger, as its edges are rounded to pixels
    let rect = rect.expand(1.0);
    // `Context::read_response` takes the focus from what was not clicked, such as a search box that a click opened
    let within = |id| {
        ctx.viewport(|viewport| {
            let widget = [&viewport.this_pass, &viewport.prev_pass].into_iter().find_map(|pass| pass.widgets.get(id));
            widget.is_some_and(|widget| rect.contains_rect(widget.rect))
        })
    };
    let held = [ctx.memory(|m| m.focused()), ctx.dragged_id()];
    held.into_iter().flatten().any(within)
}
