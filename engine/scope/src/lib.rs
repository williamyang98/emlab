//! Named, nested scopes: what a thread is working on right now, and where in the source that began.
//!
//! [`Scope::enter`] opens a scope until its guard drops, and [`current`] says which one is open.
//! Trackers (CPU memory, GPU memory) read it to say who caused what they measured. [`timing`] records when each scope
//! began and ended.
//!
//! A [`ScopeId`] stands for a whole path, such as `via build > Simulation::new`, so the same scope
//! reached from two callers has two ids. [`info`] and [`path`] describe an id.
//!
//! [`current`] never allocates or locks, so a global allocator can call it. [`Scope::enter`] may
//! allocate the first time a thread reaches a path; that memory counts towards the enclosing scope.
//!
//! The current scope belongs to the thread. Held across an `.await`, a scope also covers whatever
//! else the executor runs on that thread meanwhile.

pub mod timing;

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    panic::Location,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

/// Number of distinct paths, including [`ScopeId::ROOT`]. Once they are used up, a new path counts
/// as its parent. Trackers can keep one fixed slot per [`ScopeId::index`].
pub const MAX_SCOPES: usize = 4096;

/// A path of nested scopes. Valid for the life of the process, and the same on every thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ScopeId(u32);

impl ScopeId {
    /// No scope open.
    pub const ROOT: Self = Self(0);

    /// Always below [`MAX_SCOPES`].
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The id with this [`Self::index`], if a scope has it.
    pub fn from_index(index: usize) -> Option<Self> {
        (index < count()).then_some(Self(index as u32))
    }
}

/// What a [`ScopeId`] stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeInfo {
    pub id: ScopeId,
    /// The scope this one was opened in; `None` only for [`ScopeId::ROOT`].
    pub parent: Option<ScopeId>,
    pub name: &'static str,
    /// Where the scope was opened; `None` only for [`ScopeId::ROOT`].
    pub location: Option<&'static Location<'static>>,
}

type Key = (ScopeId, &'static str, &'static Location<'static>);

#[derive(Default)]
struct Table {
    /// Every scope but the root: the one at position `i` has index `i + 1`.
    scopes: Vec<Key>,
    ids: HashMap<Key, ScopeId>,
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);

fn table() -> MutexGuard<'static, Option<Table>> {
    TABLE.lock().unwrap_or_else(|e| e.into_inner())
}

fn intern(key: Key) -> ScopeId {
    let mut table = table();
    let table = table.get_or_insert_default();
    if let Some(&id) = table.ids.get(&key) {
        return id;
    }
    let index = table.scopes.len() + 1;
    if index >= MAX_SCOPES {
        return key.0;
    }
    let id = ScopeId(index as u32);
    table.scopes.push(key);
    table.ids.insert(key, id);
    id
}

/// Number of scopes seen so far, including [`ScopeId::ROOT`].
pub fn count() -> usize {
    table().as_ref().map_or(0, |t| t.scopes.len()) + 1
}

pub fn info(id: ScopeId) -> ScopeInfo {
    let scope = id
        .index()
        .checked_sub(1)
        .and_then(|i| table().as_ref().map(|t| t.scopes[i]));
    match scope {
        Some((parent, name, location)) => ScopeInfo {
            id,
            parent: Some(parent),
            name,
            location: Some(location),
        },
        None => ScopeInfo {
            id,
            parent: None,
            name: "unscoped",
            location: None,
        },
    }
}

/// The names from the outermost scope to `id`, joined by ` > `.
pub fn path(id: ScopeId) -> String {
    let mut scope = info(id);
    let mut names = vec![scope.name];
    while let Some(parent) = scope.parent.filter(|&p| p != ScopeId::ROOT) {
        scope = info(parent);
        names.push(scope.name);
    }
    names.reverse();
    names.join(" > ")
}

/// A scope seen before on this thread, by address: cheaper to look up than the text it points to.
#[derive(PartialEq, Eq, Hash)]
struct CacheKey {
    parent: ScopeId,
    name: (usize, usize),
    location: usize,
}

struct OpenScope {
    /// Its guard holds the same.
    ticket: u64,
    id: ScopeId,
    name: &'static str,
    /// If it is timed.
    start_ns: Option<u64>,
}

struct ThreadScopes {
    ids: HashMap<CacheKey, ScopeId>,
    /// Innermost last.
    open: Vec<OpenScope>,
    /// Unique for the process, so a guard dropped on another thread closes nothing there.
    next_ticket: u64,
}

impl Default for ThreadScopes {
    fn default() -> Self {
        static NEXT_THREAD: AtomicU64 = AtomicU64::new(0);
        Self {
            ids: HashMap::new(),
            open: Vec::new(),
            next_ticket: NEXT_THREAD.fetch_add(1, Ordering::Relaxed) << 40,
        }
    }
}

thread_local! {
    // Apart from the rest, and without a destructor, so that an allocator can read it at any time.
    static CURRENT: Cell<ScopeId> = const { Cell::new(ScopeId::ROOT) };
    static THREAD: RefCell<ThreadScopes> = RefCell::default();
}

/// The innermost scope open on this thread. Never allocates or locks.
#[inline]
pub fn current() -> ScopeId {
    CURRENT.try_with(Cell::get).unwrap_or(ScopeId::ROOT)
}

/// Keeps a scope open on this thread until it is dropped.
///
/// Scopes may close in any order: closing an outer one first leaves the inner one current. Drop the
/// guard on the thread that made it: on another thread it does nothing, and the scope stays open.
#[must_use = "the scope ends when this guard is dropped"]
#[derive(Debug)]
pub struct Scope {
    ticket: Option<u64>,
}

impl Scope {
    /// Opens `name` inside the current scope, located at the caller. Timed while [`timing`] is on.
    #[track_caller]
    pub fn enter(name: &'static str) -> Self {
        Self::open(name, timing::is_enabled())
    }

    /// Like [`Self::enter`], but never timed: for memory only, such as that of the profiler itself.
    #[track_caller]
    pub fn enter_untimed(name: &'static str) -> Self {
        Self::open(name, false)
    }

    #[track_caller]
    fn open(name: &'static str, is_timed: bool) -> Self {
        let location = Location::caller();
        let parent = current();
        // `try_with`: a scope can open while the thread's locals are being torn down.
        let ticket = THREAD.try_with(|thread| {
            let mut thread = thread.borrow_mut();
            let thread = &mut *thread;
            let id = *thread
                .ids
                .entry(CacheKey {
                    parent,
                    name: (name.as_ptr() as usize, name.len()),
                    location: std::ptr::from_ref(location) as usize,
                })
                .or_insert_with(|| intern((parent, name, location)));
            let ticket = thread.next_ticket;
            thread.next_ticket += 1;
            thread.open.push(OpenScope { ticket, id, name, start_ns: is_timed.then(timing::now_ns) });
            CURRENT.set(id);
            ticket
        });
        Self {
            ticket: ticket.ok(),
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some(ticket) = self.ticket else {
            return;
        };
        let timed = THREAD.try_with(|thread| {
            let open = &mut thread.borrow_mut().open;
            let at = open.iter().rposition(|scope| scope.ticket == ticket);
            let closed = at.map(|at| (open.remove(at), at));
            CURRENT.set(open.last().map_or(ScopeId::ROOT, |scope| scope.id));
            let (closed, at) = closed?;
            let depth = open[..at].iter().filter(|scope| scope.start_ns.is_some()).count();
            Some((closed.name, depth as u16, closed.start_ns?))
        });
        // After the borrow, as this opens a scope of its own now and then
        if let Ok(Some((name, depth, start_ns))) = timed {
            timing::record(name, depth, start_ns);
        }
    }
}

/// Opens a [`Scope`] named `$name` (a `&'static str`) from here to the end of the enclosing block.
#[macro_export]
macro_rules! scope {
    ($name:expr) => {
        let _scope_guard = $crate::Scope::enter($name);
    };
}
