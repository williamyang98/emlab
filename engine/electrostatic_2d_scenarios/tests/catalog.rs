//! The names of the 2D scenarios. `test_catalog/tests/catalog.rs` runs them.

use electrostatic_2d_scenarios::Scenario2dId;

#[test]
fn slugs_are_unique_and_round_trip() {
    let mut seen = std::collections::HashSet::new();
    for &id in Scenario2dId::ALL {
        let slug = id.slug();
        assert!(seen.insert(slug), "duplicate slug: {slug}");
        assert_eq!(Scenario2dId::from_slug(slug), Some(id));
        assert_eq!(Scenario2dId::from_slug(&format!("2d/{slug}")), Some(id));
    }
}
