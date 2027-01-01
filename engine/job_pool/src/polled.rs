//! [`Polled`]: awaiting something from a page that draws frames.
//!
//! @design(web_workers#work-in-stages)

use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll, Wake, Waker},
};

struct OnProgress<F>(Mutex<F>);

impl<F: Fn() + Send + 'static> Wake for OnProgress<F> {
    fn wake(self: Arc<Self>) {
        (*self.0.lock().unwrap_or_else(|e| e.into_inner()))();
    }
}

/// A future that moves on when it is asked for its result, such as in each frame. It can submit several jobs, and more
/// once those are done, which a job itself can't. Dropping it drops the future, and so stops its jobs.
#[must_use = "dropping it stops its jobs"]
pub struct Polled<T> {
    /// Until it is done.
    future: Option<Pin<Box<dyn Future<Output = T> + Send>>>,
    /// If it was done before anybody asked.
    result: Option<T>,
    waker: Waker,
}

impl<T> Polled<T> {
    /// Starts `future`. `on_progress` is called when [`Self::try_take`] can move on. On native, that is on the thread of
    /// a job.
    pub fn new(future: impl Future<Output = T> + Send + 'static, on_progress: impl Fn() + Send + 'static) -> Self {
        let waker = Waker::from(Arc::new(OnProgress(Mutex::new(on_progress))));
        let mut polled = Self { future: Some(Box::pin(future)), result: None, waker };
        polled.result = polled.try_take();
        if polled.result.is_some() {
            polled.waker.wake_by_ref();
        }
        polled
    }

    /// The result, once it is there. Never again after that. Never blocks.
    pub fn try_take(&mut self) -> Option<T> {
        if let Some(result) = self.result.take() {
            return Some(result);
        }
        let future = self.future.as_mut()?;
        let Poll::Ready(result) = future.as_mut().poll(&mut Context::from_waker(&self.waker)) else { return None };
        self.future = None;
        Some(result)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::mpsc;

    use serde::{Deserialize, Serialize};

    use super::*;
    use crate::{Job, JobContext, JobError, submit};

    #[derive(Serialize, Deserialize)]
    struct Double(u32);

    impl Job for Double {
        const NAME: &'static str = "double for a page";
        type Output = u32;
        type Error = String;

        fn run(self, _: &JobContext) -> Result<u32, JobError<String>> {
            Ok(2 * self.0)
        }
    }

    /// Only asks when it is told to, so a call that is missing would make this wait forever.
    #[test]
    fn it_moves_on_whenever_it_says_so() {
        let (tell, told) = mpsc::channel();
        let in_two_steps = async {
            let both = [3, 4].map(|x| submit(Double(x)));
            let mut sum = 0;
            for job in both {
                sum += job.await.unwrap();
            }
            submit(Double(sum)).await.unwrap()
        };
        let mut polled = Polled::new(in_two_steps, move || _ = tell.send(()));
        let result = loop {
            told.recv_timeout(std::time::Duration::from_secs(20)).expect("a call");
            if let Some(result) = polled.try_take() {
                break result;
            }
        };
        assert_eq!(result, 28);
        assert_eq!(polled.try_take(), None);
    }

    #[test]
    fn it_also_says_so_when_it_is_done_at_once() {
        let (tell, told) = mpsc::channel();
        let mut polled = Polled::new(async { 5 }, move || _ = tell.send(()));
        assert!(told.try_recv().is_ok());
        assert_eq!((polled.try_take(), polled.try_take()), (Some(5), None));
    }
}
