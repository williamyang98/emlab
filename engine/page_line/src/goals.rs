//! What each impedance, and what else a line has, should be.

use egui::DragValue;
use line_design::LineConfig;
use rf_math::LineTarget;
use transmission_line_2d::LineNumbers;

/// A number that 2D gives, and a curve over one size can show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    Target(LineTarget),
    /// How much weaker a wave gets for each metre, at the frequency of the page.
    Loss,
}

impl From<LineTarget> for Shown {
    fn from(target: LineTarget) -> Self {
        Self::Target(target)
    }
}

impl Shown {
    /// What `line` has.
    pub fn all_of(line: &LineConfig) -> Vec<Self> {
        line.targets().into_iter().map(Self::Target).chain([Self::Loss]).collect()
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Target(target) => target.name(),
            Self::Loss => "Loss",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::Target(target) => target.unit(),
            Self::Loss => "dB/m",
        }
    }

    /// `numbers` are of a line with the materials of `line`.
    pub fn read(self, numbers: &LineNumbers, line: &LineConfig, loss_hz: f64) -> Option<f64> {
        match self {
            Self::Target(target) => target.read(&numbers.modes),
            Self::Loss => Some(numbers.loss(line)?.db_per_m(loss_hz).total()),
        }
    }
}

/// A target value for each number. The Calculator and the Measurements share them.
#[derive(Clone, Default)]
pub struct Goals {
    /// Those that were set.
    set: Vec<(Shown, f64)>,
}

impl Goals {
    pub fn value(&self, of: impl Into<Shown>) -> f64 {
        let of = of.into();
        let usual = match of {
            Shown::Target(LineTarget::Z0 | LineTarget::Z0Odd) => 50.0,
            Shown::Target(LineTarget::ZDiff) => 100.0,
            Shown::Target(LineTarget::ZComm) => 25.0,
            Shown::Target(LineTarget::Z0Even) => 60.0,
            Shown::Target(LineTarget::CouplingK) => 0.15,
            Shown::Target(LineTarget::EpsEff) => 3.2,
            Shown::Loss => 40.0,
        };
        self.set.iter().find(|(other, _)| *other == of).map_or(usual, |&(_, value)| value)
    }

    pub fn value_mut(&mut self, of: impl Into<Shown>) -> &mut f64 {
        let of = of.into();
        let i = self.set.iter().position(|(other, _)| *other == of).unwrap_or_else(|| {
            self.set.push((of, self.value(of)));
            self.set.len() - 1
        });
        &mut self.set[i].1
    }

    pub fn field(&mut self, of: impl Into<Shown>) -> DragValue<'_> {
        let of = of.into();
        let number = DragValue::new(self.value_mut(of));
        match of {
            Shown::Target(LineTarget::CouplingK) => number.speed(0.005).range(0.001..=0.95).fixed_decimals(3),
            Shown::Target(LineTarget::EpsEff) => number.speed(0.01).range(1.0..=15.0).fixed_decimals(2),
            Shown::Target(_) => number.speed(0.5).range(5.0..=400.0).max_decimals(1).suffix(" Ω"),
            Shown::Loss => number.speed(0.2).range(0.01..=1000.0).max_decimals(2).suffix(" dB/m"),
        }
    }
}
