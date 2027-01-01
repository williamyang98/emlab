//! [`Shared`]: data that many jobs need, such as a board. Each Web Worker gets it once.
//!
//! @design(web_workers#large-data)

use std::{
    any::Any,
    cell::RefCell,
    collections::BTreeMap,
    ops::Deref,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::DeserializeOwned, de::Error as _, ser::Error as _};

use crate::wire::{self, Encoded};

/// What can be [`Shared`]. In the browser, [`register_shared`] it at the start of the program.
pub trait SharedData: Serialize + DeserializeOwned + Send + Sync + 'static {
    /// Unique among all shared data.
    const NAME: &'static str;
}

/// Like an [`Arc`]. As part of a job it is sent as a number, and its data only once to each Web Worker. The worker
/// drops it after the last one here is gone.
pub struct Shared<T: SharedData>(Arc<Entry<T>>);

struct Entry<T> {
    id: u64,
    value: Arc<T>,
    /// Kept for the next worker.
    encoded: OnceLock<Result<Encoded, String>>,
}

pub(crate) trait AnyShared: Any + Send + Sync {
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    fn id(&self) -> u64;
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    fn kind(&self) -> &'static str;
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    fn encoded(&self) -> Result<&Encoded, String>;
}

impl<T: SharedData> AnyShared for Entry<T> {
    fn id(&self) -> u64 {
        self.id
    }

    fn kind(&self) -> &'static str {
        T::NAME
    }

    fn encoded(&self) -> Result<&Encoded, String> {
        self.encoded.get_or_init(|| wire::encode(&*self.value)).as_ref().map_err(Clone::clone)
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
/// Everything shared that is still in use, so that a number can be turned back into it.
static LIVE: Mutex<BTreeMap<u64, Weak<dyn AnyShared>>> = Mutex::new(BTreeMap::new());
type Keep = fn(u64, &[u8]) -> Result<Arc<dyn AnyShared>, String>;
static KINDS: Mutex<BTreeMap<&'static str, Keep>> = Mutex::new(BTreeMap::new());

thread_local! {
    /// The shared data in what is being encoded on this thread.
    static SEEN: RefCell<Vec<Arc<dyn AnyShared>>> = const { RefCell::new(Vec::new()) };
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Lets workers read `T`.
pub fn register_shared<T: SharedData>() {
    lock(&KINDS).insert(T::NAME, |id, bytes| {
        let value = wire::decode(bytes)?;
        Ok(Shared::<T>::with_id(id, Arc::new(value)).0)
    });
}

/// `f`, and the shared data that it encoded.
pub(crate) fn collect_seen<R>(f: impl FnOnce() -> R) -> (R, Vec<Arc<dyn AnyShared>>) {
    let outer = SEEN.take();
    let result = f();
    (result, SEEN.replace(outer))
}

/// What a worker does with shared data that it gets. It has to keep the result.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) fn receive(id: u64, kind: &str, bytes: &[u8]) -> Result<Arc<dyn AnyShared>, String> {
    let keep = lock(&KINDS).get(kind).copied();
    keep.ok_or_else(|| format!("shared data '{kind}' isn't registered"))?(id, bytes)
}

/// So that what a worker shares can't be taken for something of the page.
#[cfg(target_arch = "wasm32")]
pub(crate) fn count_from(id: u64) {
    NEXT_ID.store(id, Ordering::Relaxed);
}

impl<T: SharedData> Shared<T> {
    pub fn new(value: T) -> Self {
        Arc::new(value).into()
    }

    fn with_id(id: u64, value: Arc<T>) -> Self {
        let entry = Arc::new(Entry { id, value, encoded: OnceLock::new() });
        let weak: Weak<Entry<T>> = Arc::downgrade(&entry);
        lock(&LIVE).insert(id, weak);
        Self(entry)
    }

    pub fn as_arc(&self) -> &Arc<T> {
        &self.0.value
    }
}

impl<T: SharedData> From<Arc<T>> for Shared<T> {
    fn from(value: Arc<T>) -> Self {
        Self::with_id(NEXT_ID.fetch_add(1, Ordering::Relaxed), value)
    }
}

impl<T: SharedData> From<T> for Shared<T> {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: SharedData> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T: SharedData> Deref for Shared<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0.value
    }
}

impl<T: SharedData + std::fmt::Debug> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.value.fmt(f)
    }
}

impl<T> Drop for Entry<T> {
    fn drop(&mut self) {
        lock(&LIVE).remove(&self.id);
        #[cfg(target_arch = "wasm32")]
        crate::web::forget(self.id);
    }
}

impl<T: SharedData> Serialize for Shared<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let entry: Arc<dyn AnyShared> = self.0.clone();
        SEEN.try_with(|seen| seen.borrow_mut().push(entry)).map_err(S::Error::custom)?;
        self.0.id.serialize(serializer)
    }
}

impl<'de, T: SharedData> Deserialize<'de> for Shared<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let id = u64::deserialize(deserializer)?;
        let live = lock(&LIVE).get(&id).and_then(Weak::upgrade);
        let entry: Option<Arc<dyn Any + Send + Sync>> = live.map(|entry| entry as _);
        match entry.map(Arc::downcast::<Entry<T>>) {
            Some(Ok(entry)) => Ok(Self(entry)),
            _ => Err(D::Error::custom(format!("shared data '{}' number {id} isn't here", T::NAME))),
        }
    }
}
