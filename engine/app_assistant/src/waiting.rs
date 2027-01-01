//! Waits for the user or a solver, and tells the model what is different then. It answers at once if that is already so.
//! It only tells what is finished, so a drag is one change, and the results fit it.

use std::{
    sync::{Mutex, MutexGuard, PoisonError},
    thread,
    time::{Duration, Instant},
};

use crate::{assistant::Assistant, lead::Lead, offer::Offer, tools::Result};

/// How long a call waits, unless the model asks for something else.
pub(crate) const WAIT: Duration = Duration::from_secs(30);
/// Many programs give up on a tool after a minute.
const LONGEST_WAIT_S: f64 = 50.0;
/// A value that changed less than this ago may still be typed or dragged.
const SETTLED_AFTER: Duration = Duration::from_secs(1);
/// Something that never stops changing is told anyway.
const TOLD_AFTER: Duration = Duration::from_secs(8);
/// Each look makes the app draw a frame.
const LOOK_EVERY: Duration = Duration::from_millis(200);

/// A panic elsewhere leaves nothing half done in these.
pub(crate) fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Assistant {
    /// Waits until the user has decided, and what they decided is done.
    pub(crate) fn wait_for_proposal(&self, longest: Duration) -> Result<String> {
        let start = Instant::now();
        let mut now = self.see()?;
        let before = lock(&self.memory.seen).get_or_insert_with(|| now.clone()).clone();
        let first = self.offer().map(|news| news.number);
        loop {
            // It is told here in full
            now.proposal = None;
            let offer = self.offer().filter(|news| Some(news.number) == first);
            let Some(news) = offer else {
                return Ok(now.with_solvers(
                    "Another proposal or guide took the place of this one".to_owned(),
                ));
            };
            let text = &news.text;
            if news.is_over {
                self.ctx.with_plugin(|offer: &mut Offer| offer.tell(&news));
                // With what the last change did
                now = self.see()?;
                let mut changes = now.changes_since(&before);
                changes.retain(|change| !news.follows.contains(change));
                let changes = now.text_after(&before, &changes, &news.follows);
                *lock(&self.memory.seen) = Some(now);
                return Ok(format!("{text}\n\n{changes}"));
            }
            if start.elapsed() >= longest {
                return Ok(
                    now.with_solvers(format!("Not yet: {text}. Call `wait_for` to go on waiting"))
                );
            }
            thread::sleep(LOOK_EVERY);
            now = self.see()?;
        }
    }

    /// Waits until the user is through the guide, has stopped it, or can't go on.
    pub(crate) fn wait_for_guide(&self, longest: Duration) -> Result<String> {
        let start = Instant::now();
        let mut now = self.see()?;
        let before = lock(&self.memory.seen).get_or_insert_with(|| now.clone()).clone();
        let first = self.lead().map(|(number, _)| number);
        let mut ended_at = None;
        loop {
            let now_s = self.ctx.input(|input| input.time);
            let has_news = |lead: &mut Lead| lead.has_news_of_trouble(now_s);
            let has_news = self.ctx.with_plugin(has_news).unwrap_or_default();
            // It is told here in full
            now.guide = None;
            let Some((_, guide)) = self.lead().filter(|(number, _)| Some(*number) == first) else {
                return Ok(
                    now.with_solvers("This guide is over, or another took its place".to_owned())
                );
            };
            if guide.end().is_some() {
                let ended_at = *ended_at.get_or_insert_with(Instant::now);
                if !now.is_catching_up() || ended_at.elapsed() >= TOLD_AFTER {
                    let changes = now.changes_since(&before);
                    let text = now.text_since(&before, &changes);
                    *lock(&self.memory.seen) = Some(now);
                    self.ctx.with_plugin(Lead::tell);
                    return Ok(format!("{}\n\n{text}", guide.text()));
                }
            } else if has_news {
                self.ctx.with_plugin(Lead::tell);
                let hint = match guide.node() {
                    Some(_) => String::new(),
                    None => self.hint(&now.page, &guide.step().0.control),
                };
                let text = format!(
                    "The guide can't go on. {}.{hint} Send better steps with `guide`, or tell the user what to do",
                    guide.text()
                );
                // Such as that the user opened another page
                let changes = now.changes_since(&before);
                if changes.is_empty() {
                    return Ok(now.with_solvers(text));
                }
                let changes = now.text_since(&before, &changes);
                *lock(&self.memory.seen) = Some(now);
                return Ok(format!("{text}\n\n{changes}"));
            } else if start.elapsed() >= longest {
                return Ok(now.with_solvers(format!(
                    "Not yet: {}. Call `wait_for` to go on waiting",
                    guide.text()
                )));
            }
            thread::sleep(LOOK_EVERY);
            now = self.see()?;
        }
    }

    pub(crate) fn wait_for(&self, solver: Option<&str>, seconds: Option<f64>) -> Result<String> {
        let start = Instant::now();
        let longest = seconds.map_or(WAIT, |s| {
            Duration::from_secs_f64(s.clamp(0.0, LONGEST_WAIT_S))
        });
        if solver.is_none() && self.offer().is_some() {
            return self.wait_for_proposal(longest);
        }
        if solver.is_none() && self.lead().is_some() {
            return self.wait_for_guide(longest);
        }
        let mut now = self.see()?;
        let before = lock(&self.memory.seen).get_or_insert_with(|| now.clone()).clone();
        if let Some(name) = solver
            && now.solver(name).is_none()
        {
            let names: Vec<String> = now
                .solvers
                .iter()
                .map(|solver| format!("\"{}\"", solver.name))
                .collect();
            return Err(if names.is_empty() {
                "The solvers of this page don't say how they are doing. Call `wait_for` without \
                 `solver`, or `look`"
                    .to_owned()
            } else {
                format!(
                    "There is no solver \"{name}\" on this page. There are: {}",
                    names.join(", ")
                )
            });
        }
        let mut was_running = false;
        let mut changes = now.changes_since(&before);
        let mut changed_at = Instant::now();
        // `None` while there is no change
        let mut first_change = (!changes.is_empty()).then_some(changed_at);
        loop {
            if solver.is_none() && now.proposal.is_some() {
                // The user pressed Undo
                return self.wait_for_proposal(longest.saturating_sub(start.elapsed()));
            }
            let is_over = start.elapsed() >= longest;
            let is_settled = changed_at.elapsed() >= SETTLED_AFTER
                && !now.is_catching_up()
                && !self.ctx.input(|input| input.pointer.any_down());
            let is_done = match solver {
                Some(name) => {
                    // It is gone if the user opened another page
                    let state = now.solver(name).map(|solver| &solver.state);
                    let is_running = state.is_some_and(|state| state.is_running());
                    let has_ended = was_running && !is_running;
                    was_running |= is_running;
                    has_ended || state.is_none_or(|state| state.is_settled())
                }
                None => {
                    let is_long_ago = first_change.is_some_and(|at| at.elapsed() >= TOLD_AFTER);
                    !changes.is_empty() && (is_settled || is_long_ago || is_over)
                }
            };
            if is_done {
                let text = now.text_since(&before, &changes);
                *lock(&self.memory.seen) = Some(now);
                return Ok(text);
            }
            if is_over {
                let what = match solver {
                    Some(name) => format!("{name} isn't finished"),
                    None => "the user has changed nothing".to_owned(),
                };
                return Ok(now.with_solvers(format!(
                    "Not yet: {what}. Call `wait_for` again to go on waiting"
                )));
            }
            thread::sleep(LOOK_EVERY);
            now = self.see()?;
            let new = now.changes_since(&before);
            if new != changes {
                (changes, changed_at) = (new, Instant::now());
                first_change = (!changes.is_empty()).then(|| first_change.unwrap_or(changed_at));
            }
        }
    }
}
