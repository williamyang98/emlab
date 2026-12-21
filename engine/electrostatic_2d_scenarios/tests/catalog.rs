//! Headless validation catalog for every built-in 2D electrostatic scenario.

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

#[test]
fn all_2d_scenarios_pass_validation() {
    for &id in Scenario2dId::ALL {
        let run = id
            .run_sync()
            .unwrap_or_else(|e| panic!("scenario '{}' failed to run: {e}", id.slug()));
        run.report.assert_all_passed(id.slug());
    }
}
