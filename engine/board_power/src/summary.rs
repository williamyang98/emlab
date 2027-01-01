//! What a result adds up to: where the power goes, and what each net does on each layer.

use crate::{LayerMap, PowerConfig, PowerResults};

/// Of the copper, the part that may carry more than [`CopperUse::density_a_m2`]. At sharp corners it has no limit.
const ABOVE_DENSITY: f64 = 0.002;

/// Where the power comes from and where it goes (W). What doesn't add up is the error of the solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerBalance {
    /// Into the board, from the supplies.
    pub given_w: f64,
    /// Out of it again, to the loads.
    pub taken_w: f64,
    /// In the copper, the vias and the series parts.
    pub lost_w: f64,
    /// What heats the board: all that is lost, and what the loads and other parts give off.
    pub heat_w: f64,
    /// From both sides of the board. `None` without [`PowerConfig::heat`].
    pub to_air_w: Option<f64>,
}

impl PowerBalance {
    /// What is missing of the power, as a part of what was given.
    pub fn power_error(&self) -> f64 {
        (self.given_w - self.taken_w - self.lost_w) / self.given_w
    }

    /// What is missing of the heat, as a part of all of it.
    pub fn heat_error(&self) -> Option<f64> {
        self.to_air_w.map(|to_air_w| (self.heat_w - to_air_w) / self.heat_w)
    }
}

/// What one net does on one layer.
#[derive(Clone, Debug, PartialEq)]
pub struct CopperUse {
    pub net: String,
    /// In the stackup.
    pub row: usize,
    /// What is lost in it.
    pub power_w: f64,
    /// The lowest and the highest.
    pub voltage_v: [f64; 2],
    /// Nearly all of it stays below this (A/m²).
    pub density_a_m2: f64,
}

impl CopperUse {
    fn of(layer: &LayerMap) -> Self {
        let sheet = &layer.sheet;
        let power = sheet.resistors.iter().flat_map(|of| of.current_a.iter().zip(&of.resistance_ohm));
        let power = power.map(|(&amps, &ohms)| f64::from(amps).powi(2) * f64::from(ohms));
        let volts = sheet.voltage_v.iter().filter(|volts| volts.is_finite()).map(|&volts| f64::from(volts));
        let voltage_v = volts.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], v| [low.min(v), high.max(v)]);
        let mut densities: Vec<f32> = sheet.current_density_a_m2.iter().copied().filter(|density| density.is_finite()).collect();
        let rank = ((1.0 - ABOVE_DENSITY) * densities.len() as f64) as usize;
        let density = match densities.len() {
            0 => 0.0,
            count => *densities.select_nth_unstable_by(rank.min(count - 1), f32::total_cmp).1,
        };
        Self {
            net: layer.net.clone(),
            row: layer.row,
            power_w: power.filter(|power| power.is_finite()).sum(),
            voltage_v,
            density_a_m2: density.into(),
        }
    }
}

impl PowerResults {
    /// `config` has to be that of the result.
    pub fn balance(&self, config: &PowerConfig) -> PowerBalance {
        let of_ports = || self.ports.iter().map(|port| port.voltage_v * port.current_a);
        let lost_w = self.total_w();
        let of_loads: f64 = self.ports.iter().map(|port| port.heat_w).sum();
        let of_sources: f64 = config.heat.iter().flat_map(|heat| &heat.sources).map(|source| source.power_w).sum();
        PowerBalance {
            given_w: of_ports().filter(|power| *power > 0.0).sum(),
            taken_w: -of_ports().filter(|power| *power < 0.0).sum::<f64>(),
            lost_w,
            heat_w: lost_w + of_loads + of_sources,
            to_air_w: self.heat.as_ref().map(|heat| heat.to_air_w.iter().sum()),
        }
    }

    /// For each of [`Self::layers`]. It looks at every cell.
    pub fn copper_use(&self) -> Vec<CopperUse> {
        scope::scope!("PowerResults::copper_use");
        self.layers.iter().map(CopperUse::of).collect()
    }
}
