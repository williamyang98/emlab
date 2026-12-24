//! [`Kept`]: results that are kept, so that nothing is solved twice.

use std::{collections::BTreeMap, sync::Mutex};

/// Results by what they are the answer to, for every thread of the program. A Web Worker has its own.
pub(crate) struct Kept<T>(Mutex<BTreeMap<String, T>>);

impl<T: Clone> Kept<T> {
    /// Plenty for a session of edits. All are dropped then, as solving them again now and then is fine.
    const MOST: usize = 256;

    pub const fn new() -> Self {
        Self(Mutex::new(BTreeMap::new()))
    }

    pub fn get(&self, key: &str) -> Option<T> {
        self.0.lock().ok()?.get(key).cloned()
    }

    pub fn insert(&self, key: String, value: T) {
        if let Ok(mut kept) = self.0.lock() {
            if kept.len() >= Self::MOST {
                kept.clear();
            }
            kept.insert(key, value);
        }
    }

    pub fn clear(&self) {
        if let Ok(mut kept) = self.0.lock() {
            kept.clear();
        }
    }

    pub fn get_or_solve(&self, key: String, solve: impl FnOnce() -> T) -> T {
        self.get(&key).unwrap_or_else(|| {
            let value = solve();
            self.insert(key, value.clone());
            value
        })
    }
}
