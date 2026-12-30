//! The 2.5D results, which follow the design. Draws nothing.

use design_runs::{Following, QuickSolver};
use via_25d::{RunningVia25d, Via25dConfig, Via25dResults};

/// The 2.5D solver.
pub struct Cuts;

pub type FollowingCuts = Following<Cuts>;

impl QuickSolver for Cuts {
    type Design = Via25dConfig;
    type Results = Via25dResults;
    type Running = RunningVia25d;

    const NAME: &'static str = "2.5D";

    fn start(design: &Via25dConfig, on_progress: impl Fn() + Clone + Send + 'static) -> Result<RunningVia25d, String> {
        design.start(on_progress)
    }

    fn poll(running: &mut RunningVia25d) -> Option<Result<Via25dResults, String>> {
        running.poll()
    }

    fn validate(design: &Via25dConfig) -> Result<(), String> {
        design.validate()
    }

    /// 2.5D doesn't use the settings of the 3D run.
    fn gives_the_same(a: &Via25dConfig, b: &Via25dConfig) -> bool {
        let a = Via25dConfig { via: a.via.with_3d_settings_of(&b.via), ..a.clone() };
        a == *b
    }

    fn session_name(design: &Via25dConfig) -> String {
        format!("Via 2.5D: {}", design.via.label())
    }
}

#[cfg(test)]
mod tests {
    use via_25d::run_sync;
    use via_design::{ViaConfig, ViaPreset};

    use super::*;

    /// The page keeps the 2.5D results when only these are changed.
    #[test]
    fn settings_of_the_3d_run_change_nothing_in_25d() {
        let mut design = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let other = ViaConfig {
            resolution_m: 0.05e-3,
            min_z_step_m: 0.031e-3,
            board_width_m: design.via.board_width_m + 1e-3,
            port_margin_m: design.via.port_margin_m + 0.3e-3,
            air_padding_m: design.via.air_padding_m + 0.5e-3,
            ..design.via.clone()
        };
        let before = run_sync(&design).unwrap();
        design.via = design.via.with_3d_settings_of(&other);
        assert_eq!(design.via, other);
        let after = run_sync(&design).unwrap();
        assert!(Cuts::gives_the_same(&before.config, &after.config) && before.config != after.config);
        assert_eq!(before.tdr, after.tdr);
        assert_eq!(before.sparams, after.sparams);
        assert_eq!(before.via_impedance, after.via_impedance);
    }
}
