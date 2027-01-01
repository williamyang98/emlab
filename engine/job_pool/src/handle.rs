//! [`JobHandle`]: how a job's result gets to who asked for it.
//!
//! @design(web_workers#what-can-happen-to-a-job)

use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard, atomic::Ordering},
    task::{Context, Poll, Waker},
};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Condvar;

use crate::{Job, JobContext, JobError};

pub(crate) type JobResult<J> = Result<<J as Job>::Output, JobError<<J as Job>::Error>>;

enum State<J: Job> {
    Waiting { waker: Option<Waker>, on_done: Option<Box<dyn FnOnce() + Send>> },
    Done(JobResult<J>),
    Taken,
}

/// Where the pool puts the result, and the handle looks for it.
struct Slot<J: Job> {
    state: Mutex<State<J>>,
    #[cfg(not(target_arch = "wasm32"))]
    done: Condvar,
}

impl<J: Job> Slot<J> {
    fn lock(&self) -> MutexGuard<'_, State<J>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The first result counts.
    fn complete(&self, result: JobResult<J>) {
        let mut state = self.lock();
        if !matches!(*state, State::Waiting { .. }) {
            return;
        }
        let State::Waiting { waker, on_done } = std::mem::replace(&mut *state, State::Done(result)) else {
            return;
        };
        drop(state);
        #[cfg(not(target_arch = "wasm32"))]
        self.done.notify_all();
        if let Some(waker) = waker {
            waker.wake();
        }
        if let Some(on_done) = on_done {
            on_done();
        }
    }

    fn take(&self) -> Option<JobResult<J>> {
        let mut state = self.lock();
        match std::mem::replace(&mut *state, State::Taken) {
            State::Done(result) => Some(result),
            State::Taken => None,
            waiting @ State::Waiting { .. } => {
                *state = waiting;
                None
            }
        }
    }
}

/// The pool's end of a [`JobHandle`]. A job that is lost with it still gets a result, so that nobody waits forever.
pub(crate) struct Completer<J: Job> {
    slot: Arc<Slot<J>>,
    context: JobContext,
}

impl<J: Job> Completer<J> {
    pub fn complete(self, result: JobResult<J>) {
        self.slot.complete(result);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn context(&self) -> &JobContext {
        &self.context
    }
}

impl<J: Job> Drop for Completer<J> {
    fn drop(&mut self) {
        let is_stopped = self.context.check_stop().is_err();
        let why = if is_stopped { JobError::Stopped } else { JobError::Crashed("its worker was lost".to_owned()) };
        self.slot.complete(Err(why));
    }
}

/// A job that was submitted. Await it, ask it with [`Self::try_take`] now and then, or block with `wait`. Its result
/// is moved out, once. Dropping it stops the job.
#[must_use = "dropping it stops the job"]
pub struct JobHandle<J: Job> {
    slot: Arc<Slot<J>>,
    context: JobContext,
    /// Tells the pool that nobody needs the job any more.
    cancel: Option<Box<dyn FnOnce() + Send + Sync>>,
}

impl<J: Job> JobHandle<J> {
    /// `cancel` is called at most once, and not after the job is done.
    pub(crate) fn new(context: JobContext, cancel: impl FnOnce() + Send + Sync + 'static) -> (Self, Completer<J>) {
        let slot = Arc::new(Slot {
            state: Mutex::new(State::Waiting { waker: None, on_done: None }),
            #[cfg(not(target_arch = "wasm32"))]
            done: Condvar::new(),
        });
        let completer = Completer { slot: slot.clone(), context: context.clone() };
        (Self { slot, context, cancel: Some(Box::new(cancel)) }, completer)
    }

    /// Calls `f` once there is a result, such as to draw the next frame. On native, that is on the job's thread.
    pub fn on_done(self, f: impl FnOnce() + Send + 'static) -> Self {
        let mut state = self.slot.lock();
        if let State::Waiting { on_done, .. } = &mut *state {
            *on_done = Some(Box::new(f));
            drop(state);
        } else {
            drop(state);
            f();
        }
        self
    }

    /// The result, once it is there. Never again after that.
    pub fn try_take(&mut self) -> Option<JobResult<J>> {
        self.slot.take()
    }

    pub fn is_done(&self) -> bool {
        !matches!(*self.slot.lock(), State::Waiting { .. })
    }

    /// The result is [`JobError::Stopped`] from now on, unless it is there already.
    pub fn stop(&mut self) {
        if self.is_done() {
            return;
        }
        self.context.stop.store(true, Ordering::Relaxed);
        self.slot.complete(Err(JobError::Stopped));
        if let Some(cancel) = self.cancel.take() {
            cancel();
        }
    }

    /// Blocks until there is a result. The browser's page can't block, so it doesn't have this. A job gets an error,
    /// as it must not wait for another.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait(self) -> JobResult<J> {
        if crate::threads::is_worker() {
            return Err(JobError::Crashed("a job can't wait for another one".to_owned()));
        }
        let mut state = self.slot.lock();
        while matches!(*state, State::Waiting { .. }) {
            state = self.slot.done.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        drop(state);
        self.slot.take().unwrap_or(Err(JobError::Taken))
    }
}

impl<J: Job> Future for JobHandle<J> {
    type Output = JobResult<J>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.slot.lock();
        if let State::Waiting { waker, .. } = &mut *state {
            *waker = Some(cx.waker().clone());
            return Poll::Pending;
        }
        drop(state);
        Poll::Ready(self.slot.take().unwrap_or(Err(JobError::Taken)))
    }
}

impl<J: Job> Drop for JobHandle<J> {
    fn drop(&mut self) {
        let mut state = self.slot.lock();
        let before = std::mem::replace(&mut *state, State::Taken);
        drop(state);
        if matches!(before, State::Waiting { .. }) {
            self.context.stop.store(true, Ordering::Relaxed);
            if let Some(cancel) = self.cancel.take() {
                cancel();
            }
        }
    }
}
