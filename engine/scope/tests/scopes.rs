use scope::{Scope, ScopeId, current, info, path, scope};

#[test]
fn nested_scopes_have_a_path_and_a_location() {
    assert_eq!(current(), ScopeId::ROOT);
    assert_eq!(path(ScopeId::ROOT), "unscoped");
    {
        scope!("outer");
        let outer = current();
        {
            scope!("inner");
            let line = line!() - 1;
            assert_eq!(path(current()), "outer > inner");
            let inner = info(current());
            assert_eq!(inner.parent, Some(outer));
            let location = inner.location.expect("a scope has a location");
            assert_eq!(location.line(), line);
            assert!(location.file().ends_with("scopes.rs"));
        }
        assert_eq!(current(), outer);
    }
    assert_eq!(current(), ScopeId::ROOT);
}

#[test]
fn an_id_stands_for_the_path_on_every_thread() {
    fn leaf() -> ScopeId {
        scope!("leaf");
        current()
    }
    fn in_a() -> ScopeId {
        scope!("a");
        leaf()
    }
    fn in_b() -> ScopeId {
        scope!("b");
        leaf()
    }
    assert_eq!(in_a(), in_a());
    assert_ne!(in_a(), in_b());
    assert_eq!(std::thread::spawn(in_a).join().unwrap(), in_a());
    assert_eq!(ScopeId::from_index(in_a().index()), Some(in_a()));
}

#[test]
fn a_new_thread_starts_unscoped() {
    scope!("spawner");
    assert_eq!(std::thread::spawn(current).join().unwrap(), ScopeId::ROOT);
}

#[test]
fn scopes_can_close_out_of_order() {
    let first = Scope::enter("first");
    let second = Scope::enter("second");
    let inner = current();
    drop(first);
    assert_eq!(current(), inner);
    drop(second);
    assert_eq!(current(), ScopeId::ROOT);
}

#[test]
fn a_guard_dropped_on_another_thread_closes_nothing_there() {
    let guard = Scope::enter("made elsewhere");
    std::thread::spawn(move || {
        scope!("here");
        let here = current();
        drop(guard);
        assert_eq!(current(), here);
    })
    .join()
    .unwrap();
}
