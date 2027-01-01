//! Copies of what the user has set on a page, to go back to later. A page says once what that is, so whatever wants to
//! undo something needs to know nothing of the page.
//!
//! To set the old numbers again isn't enough, as some follow others until somebody edits them, such as the width of the top
//! of a trace. Setting the old one would not make it follow again.
//!
//! @design(assistant#using-it)

use std::{any::Any, collections::HashMap, sync::Arc};

use egui::{Context, Id};

/// The state of the pages that were drawn, by the names that they gave it.
pub type Copies = HashMap<&'static str, Arc<dyn Any + Send + Sync>>;

/// What the pages are asked to do in the next pass.
#[derive(Clone, Default)]
struct Asked {
    is_copy_wanted: bool,
    copies: Copies,
    to_put_back: Copies,
}

fn asked_id() -> Id {
    Id::unique("kept_state")
}

fn with<R>(ctx: &Context, f: impl FnOnce(&mut Asked) -> R) -> R {
    ctx.data_mut(|data| f(data.get_temp_mut_or_default(asked_id())))
}

/// For a page, in every pass before it uses `state`: gives out a copy of it, or puts one back, if something wants that.
/// `name` is for this state alone.
pub fn keep_state<T: Clone + Send + Sync + 'static>(ctx: &Context, name: &'static str, state: &mut T) {
    let (is_copy_wanted, back) = with(ctx, |asked| (asked.is_copy_wanted, asked.to_put_back.remove(name)));
    if let Some(back) = back.as_deref().and_then(|back| back.downcast_ref::<T>()) {
        *state = back.clone();
    }
    if is_copy_wanted {
        let copy = Arc::new(state.clone());
        with(ctx, |asked| asked.copies.insert(name, copy));
    }
}

/// Asks the page that is drawn in the next pass for copies.
pub fn want_copies(ctx: &Context) {
    with(ctx, |asked| (asked.is_copy_wanted, asked.copies) = (true, Copies::new()));
}

/// The copies since [`want_copies`]. Empty if the page keeps nothing.
pub fn take_copies(ctx: &Context) -> Copies {
    with(ctx, |asked| {
        asked.is_copy_wanted = false;
        std::mem::take(&mut asked.copies)
    })
}

/// Puts `copies` back in the next pass in which their page is drawn.
pub fn put_back(ctx: &Context, copies: Copies) {
    with(ctx, |asked| asked.to_put_back = copies);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_is_made_when_it_is_wanted_and_goes_back_once() {
        let ctx = Context::default();
        let mut design = vec![1, 2];
        keep_state(&ctx, "design", &mut design);
        assert!(take_copies(&ctx).is_empty(), "nobody asked");
        want_copies(&ctx);
        keep_state(&ctx, "design", &mut design);
        let copies = take_copies(&ctx);
        design.push(3);
        keep_state(&ctx, "design", &mut design);
        assert_eq!((design.len(), copies.len()), (3, 1));
        put_back(&ctx, copies);
        keep_state(&ctx, "of another page", &mut 0.5);
        keep_state(&ctx, "design", &mut design);
        assert_eq!(design, [1, 2]);
        design.push(4);
        keep_state(&ctx, "design", &mut design);
        assert_eq!(design, [1, 2, 4], "only once");
    }
}
