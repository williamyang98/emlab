//! [`AntennaRunSettings`]: what a run has to know about an antenna, besides its scene.

use crate::checks::all_positive;

/// How an antenna is driven, and where its results are looked for. The rest is in the scene: S11 is relative to the
/// resistance of the source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AntennaRunSettings {
    /// The highest frequency of the pulse. The mesh should be made for it too.
    pub f_max_hz: f64,
    /// The simulated time that a run covers (seconds). If it is too short, the antenna still rings at the end.
    pub run_duration_s: f64,
    /// The frequencies S11 is given for.
    pub band_hz: (f64, f64),
    /// Where the resonance is looked for, which can leave out other modes of the antenna.
    pub resonance_range_hz: (f64, f64),
    /// About where it should resonate. It sets how close together the frequencies are, and the far field is that of the
    /// nearest frequency if no resonance is found.
    pub expected_resonance_hz: f64,
}

impl AntennaRunSettings {
    pub fn validate(&self) -> Result<(), String> {
        all_positive(&[
            ("The highest frequency", self.f_max_hz),
            ("The run time", self.run_duration_s),
            ("The start of the band", self.band_hz.0),
            ("The end of the band", self.band_hz.1),
            ("The start of the resonance range", self.resonance_range_hz.0),
            ("The end of the resonance range", self.resonance_range_hz.1),
            ("The expected resonance", self.expected_resonance_hz),
        ])?;
        for (name, (lowest, highest)) in [("band", self.band_hz), ("resonance range", self.resonance_range_hz)] {
            if lowest >= highest {
                return Err(format!("The {name} must end above its start"));
            }
        }
        if self.band_hz.1 > self.f_max_hz {
            return Err(format!("The band must end below the highest frequency of {:.1} GHz", 1e-9 * self.f_max_hz));
        }
        Ok(())
    }
}
