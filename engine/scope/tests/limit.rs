//! Alone in its binary, because it uses up every scope id.

use scope::{MAX_SCOPES, Scope, ScopeId, count, current};

#[test]
fn paths_beyond_the_limit_count_as_their_parent() {
    let mut open: Vec<_> = (0..MAX_SCOPES + 10)
        .map(|_| Scope::enter("recursive"))
        .collect();
    assert_eq!(count(), MAX_SCOPES);
    assert_eq!(current().index(), MAX_SCOPES - 1);
    while open.pop().is_some() {}
    assert_eq!(current(), ScopeId::ROOT);
}
