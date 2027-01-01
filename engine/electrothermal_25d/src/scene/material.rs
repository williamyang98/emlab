use serde::{Deserialize, Serialize};

const REFERENCE_C: f64 = 20.0;

/// How well something conducts current and heat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material25d {
    pub name: String,
    /// At 20 °C (S/m). 0 for an insulator.
    pub conductivity_s_m: f64,
    /// How much more it resists for each degree above 20 °C, as a part of its resistance there (1/K).
    pub resistance_per_k: f64,
    /// For heat (W/mK): through the layers, and along them.
    pub heat_w_mk: [f64; 2],
}

impl Material25d {
    pub fn copper() -> Self {
        Self { name: "Copper".into(), conductivity_s_m: 5.8e7, resistance_per_k: 0.00393, heat_w_mk: [385.0; 2] }
    }

    /// Solder without lead, as SAC305: 13.2 µΩ·cm and 58.7 W/mK.
    pub fn solder() -> Self {
        Self { name: "Solder".into(), conductivity_s_m: 7.6e6, resistance_per_k: 0.0045, heat_w_mk: [58.7; 2] }
    }

    /// Of which the pins of many connectors are made. Copper conducts more than three times as well, and steel about half as
    /// well.
    pub fn brass() -> Self {
        Self { name: "Brass".into(), conductivity_s_m: 1.6e7, resistance_per_k: 0.0015, heat_w_mk: [120.0; 2] }
    }

    pub fn insulator(name: impl Into<String>, through_w_mk: f64, along_w_mk: f64) -> Self {
        Self { name: name.into(), conductivity_s_m: 0.0, resistance_per_k: 0.0, heat_w_mk: [through_w_mk, along_w_mk] }
    }

    /// Conducts heat better along the board, where the glass fibres help. Both are from table A-3 of IPC-2152, which
    /// measured them for its charts.
    ///
    /// Laminates differ. Another measurement has 0.8 W/mK along a board of 1.6 mm ([J. E. Graebner,
    /// 1995](https://www.electronics-cooling.com/1995/10/thermal-conductivity-of-printed-wiring-boards/)), with which a
    /// narrow trace without copper around it gets about a fifth less warm.
    pub fn fr4() -> Self {
        Self::insulator("FR4", 0.30, 0.49)
    }

    /// Standing still, as in a gap that is too thin for it to move.
    pub fn air() -> Self {
        Self::insulator("Air", 0.026, 0.026)
    }

    /// How many times its resistance at 20 °C it has at this temperature.
    pub fn resistance_at(&self, celsius: f64) -> f64 {
        1.0 + self.resistance_per_k * (celsius - REFERENCE_C)
    }
}
