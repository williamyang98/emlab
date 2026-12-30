//! The 2D results, which follow the design. Draws nothing.

use design_runs::QuickSolver;
use electrostatic_2d::RunningSolve2d;
use line_design::LineConfig;
use transmission_line_2d::{Line2d, LineResults2d};

/// The 2D solver.
pub struct Solver2d;

impl QuickSolver for Solver2d {
    type Design = LineConfig;
    type Results = LineResults2d;
    type Running = RunningSolve2d<LineResults2d>;

    const NAME: &'static str = "2D";

    fn start(
        design: &LineConfig,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) -> Result<Self::Running, String> {
        Ok(Line2d(design.clone()).prepare()?.start(on_progress))
    }

    fn poll(running: &mut Self::Running) -> Option<Result<LineResults2d, String>> {
        running.poll()
    }

    fn validate(design: &LineConfig) -> Result<(), String> {
        Line2d(design.clone()).validate()
    }

    fn gives_the_same(a: &LineConfig, b: &LineConfig) -> bool {
        a.is_same_in_2d(b)
    }

    fn session_name(design: &LineConfig) -> String {
        format!("Line 2D: {}", design.label)
    }
}
