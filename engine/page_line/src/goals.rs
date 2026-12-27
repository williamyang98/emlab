//! What each impedance, and what else a line has, should be.

use egui::DragValue;
use rf_math::LineTarget;

/// A target value for each [`LineTarget`]. The Calculator and the Curves share them.
#[derive(Default)]
pub struct Goals {
    /// Those that were set.
    set: Vec<(LineTarget, f64)>,
}

impl Goals {
    pub fn value(&self, target: LineTarget) -> f64 {
        let usual = match target {
            LineTarget::Z0 | LineTarget::Z0Odd => 50.0,
            LineTarget::ZDiff => 100.0,
            LineTarget::ZComm => 25.0,
            LineTarget::Z0Even => 60.0,
            LineTarget::CouplingK => 0.15,
            LineTarget::EpsEff => 3.2,
        };
        self.set.iter().find(|(of, _)| *of == target).map_or(usual, |&(_, value)| value)
    }

    pub fn value_mut(&mut self, target: LineTarget) -> &mut f64 {
        let i = self.set.iter().position(|(of, _)| *of == target).unwrap_or_else(|| {
            self.set.push((target, self.value(target)));
            self.set.len() - 1
        });
        &mut self.set[i].1
    }

    pub fn field(&mut self, target: LineTarget) -> DragValue<'_> {
        let number = DragValue::new(self.value_mut(target));
        match target {
            LineTarget::CouplingK => number.speed(0.005).range(0.001..=0.95).fixed_decimals(3),
            LineTarget::EpsEff => number.speed(0.01).range(1.0..=15.0).fixed_decimals(2),
            _ => number.speed(0.5).range(5.0..=400.0).max_decimals(1).suffix(" Ω"),
        }
    }
}
