//! Stable entity identifiers shared by every stage of the geometry pipeline.
//!
//! Each [`crate::GeometryScene`] owns one allocator. Every entity it creates (today: CSG ops)
//! gets an [`EntityId`] that is never reused within that scene, survives reordering and removal
//! of other entities, and is carried through meshing ([`crate::AnchorSource`]), rasterisation
//! ([`crate::SceneRaster::cell_owner`]) and solver lowering, so any derived artifact can be traced
//! back to the declaration that produced it.

use std::{
    fmt,
    hash::{Hash, Hasher},
    marker::PhantomData,
    num::NonZeroU32,
};

use crate::scene::CsgOp;

/// Scene-wide identifier of one declared entity. Displays as `#<n>`.
///
/// Ids start at `1`, so `Option<EntityId>` is the same size as `EntityId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EntityId(NonZeroU32);

impl EntityId {
    /// The raw id value (`>= 1`).
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// Rebuilds an id from a raw value, e.g. one read back from a GPU buffer. Returns `None` for
    /// `0`.
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

impl fmt::Display for EntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// Typed handle to an entity of kind `T`, returned when the entity is declared. It is a thin
/// wrapper over [`EntityId`] that stops a handle to one kind of entity from being passed where
/// another kind is expected.
///
/// A handle is only meaningful for the scene (or clones of the scene) that issued it.
pub struct Handle<T> {
    id: EntityId,
    _kind: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    pub(crate) const fn new(id: EntityId) -> Self {
        Self {
            id,
            _kind: PhantomData,
        }
    }

    pub const fn id(self) -> EntityId {
        self.id
    }
}

// Manual impls so `Handle<T>` is `Copy`/`Eq`/`Hash` regardless of `T`.
impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Handle<T> {}
impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl<T> Eq for Handle<T> {}
impl<T> Hash for Handle<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}
impl<T> PartialOrd for Handle<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<T> Ord for Handle<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.id.cmp(&other.id)
    }
}
impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({})", self.id)
    }
}
impl<T> fmt::Display for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.id.fmt(f)
    }
}
impl<T> From<Handle<T>> for EntityId {
    fn from(h: Handle<T>) -> Self {
        h.id
    }
}

/// Handle to a CSG painter's op in a [`crate::GeometryScene`].
pub type OpHandle = Handle<CsgOp>;

/// Monotonic per-scene id allocator. Ids are never reused, even after removal.
#[derive(Clone, Debug)]
pub(crate) struct IdAllocator {
    next: u32,
}

impl Default for IdAllocator {
    fn default() -> Self {
        Self { next: 1 }
    }
}

impl IdAllocator {
    pub(crate) fn alloc(&mut self) -> EntityId {
        let id = EntityId(NonZeroU32::new(self.next).expect("ids start at 1"));
        self.next = self
            .next
            .checked_add(1)
            .expect("EntityId space (u32) exhausted");
        id
    }
}
