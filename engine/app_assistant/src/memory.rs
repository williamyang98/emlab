//! Keeps agents apart that are connected at the same time. Each remembers what it saw itself, and the user only has the
//! guide or the proposal of one of them.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use egui::Context;
use serde_json::Value;

use crate::{
    assistant::Assistant,
    lead::Lead,
    link::{Reply, Who},
    offer::Offer,
    seen::Seen,
    server::Desk,
    tools::{Answer, Result},
    waiting::lock,
};

/// What one agent saw last. It stays when the agent leaves, for when it is back.
#[derive(Default)]
pub(crate) struct Memory {
    /// Empty if nobody said it.
    pub name: String,
    is_connected: AtomicBool,
    pub seen: Mutex<Option<Seen>>,
}

/// All agents since the app was started.
#[derive(Default)]
pub(crate) struct Memories {
    all: Vec<Arc<Memory>>,
    /// The agent whose guide or proposal the user has, or had last.
    holder: Option<Arc<Memory>>,
}

/// An [`Assistant`] for as long as an agent is connected.
struct Visit(Assistant);

impl Desk for Visit {
    fn call(&self, tool: &str, args: &Value) -> Reply {
        match self.0.call(tool, args) {
            Ok(Answer::Text(text)) => Reply::text(text),
            Ok(Answer::Picture(png)) => Reply { picture: Some(png.bytes), ..Reply::text("") },
            Err(text) => Reply::error(text),
        }
    }
}

impl Drop for Visit {
    fn drop(&mut self) {
        self.0.memory.is_connected.store(false, Ordering::SeqCst);
    }
}

impl Assistant {
    /// For an agent that has just connected. If one with this name was there before, it goes on with what that one saw.
    pub fn visit(&self, who: &Who) -> Box<dyn Desk> {
        let mut memories = lock(&self.memories);
        let take = |memory: &&Arc<Memory>| memory.name == who.name && !memory.is_connected.swap(true, Ordering::SeqCst);
        let memory = memories.all.iter().find(take).cloned().unwrap_or_else(|| {
            let new = Arc::new(Memory { name: who.name.clone(), is_connected: true.into(), ..Memory::default() });
            memories.all.push(Arc::clone(&new));
            new
        });
        drop(memories);
        let mut assistant = self.clone();
        assistant.memory = memory;
        Box::new(Visit(assistant))
    }

    /// Whether what the user has on a card, if anything, is from this agent.
    pub(crate) fn has_user(&self) -> bool {
        let memories = lock(&self.memories);
        memories.holder.as_ref().is_none_or(|holder| Arc::ptr_eq(holder, &self.memory))
    }

    /// An error if the user is busy with what another agent asked of them.
    pub(crate) fn check_user_is_free(&self) -> Result<()> {
        if self.has_user() {
            return Ok(());
        }
        let holder = lock(&self.memories).holder.clone();
        let holder = holder.filter(|holder| holder.is_connected.load(Ordering::SeqCst));
        let Some(holder) = holder.filter(|_| is_busy(&self.ctx)) else { return Ok(()) };
        Err(format!(
            "The user is busy with a card of another agent, \"{}\". Tell them yourself what to do, or try again when they are \
             done with it",
            holder.name
        ))
    }

    /// From now on, the card is that of this agent. What the user allowed another one doesn't go for it.
    pub(crate) fn take_user(&self) {
        let before = lock(&self.memories).holder.replace(Arc::clone(&self.memory));
        if before.is_some_and(|before| !Arc::ptr_eq(&before, &self.memory)) {
            self.ctx.with_plugin(Offer::forget);
            self.ctx.with_plugin(Lead::clear);
        }
    }

    /// Takes back what agents ask of the user, as nobody listens any more. What is applied stays, with its Undo.
    pub fn withdraw(&self) {
        self.ctx.with_plugin(Offer::withdraw);
        self.ctx.with_plugin(Lead::clear);
        self.ctx.request_repaint();
    }
}

fn is_busy(ctx: &Context) -> bool {
    let is_guided = |lead: &mut Lead| lead.is_busy();
    let is_asked = |offer: &mut Offer| offer.is_busy();
    ctx.with_plugin(is_guided) == Some(true) || ctx.with_plugin(is_asked) == Some(true)
}
