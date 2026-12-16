//! Time-domain reflectometry (TDR): the impedance along a path, seen from the port at its start.

/// Time-domain reflectometry: the impedance a step launched from a `z_ref_ohms` port sees,
/// from the incident and reflected voltage waves the port recorded for any pulse `a(t)`.
///
/// The reflected step is `rho(t) = sum_{s <= t} b(s) / sum_s a(s)` (the response to the running
/// integral of the pulse, a step with the pulse's rise time), and
/// `Z(t) = z_ref (1 + rho) / (1 - rho)`. `rho` is clamped to `±0.999` so shorts and opens stay
/// finite. Returns `(rho, Z)`.
pub fn tdr_step_impedance(
    incident: &[f64],
    reflected: &[f64],
    z_ref_ohms: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = incident.len().min(reflected.len());
    let step: f64 = incident[..n].iter().sum();
    if n == 0 || step.abs() < f64::MIN_POSITIVE {
        return (Vec::new(), Vec::new());
    }
    let mut acc = 0.0f64;
    let rho: Vec<f64> = reflected[..n]
        .iter()
        .map(|&b| {
            acc += b;
            (acc / step).clamp(-0.999, 0.999)
        })
        .collect();
    let z = rho
        .iter()
        .map(|&r| z_ref_ohms * (1.0 + r) / (1.0 - r))
        .collect();
    (rho, z)
}

/// One uniform stretch of the path that a reflectometer looks down.
#[derive(Clone, Debug, PartialEq)]
pub struct TdrSection {
    pub name: String,
    pub length_m: f64,
    /// Phase velocity along the section.
    pub velocity_m_s: f64,
}

impl TdrSection {
    pub fn new(name: impl Into<String>, length_m: f64, velocity_m_s: f64) -> Self {
        Self {
            name: name.into(),
            length_m,
            velocity_m_s,
        }
    }

    /// Time to the end of the section and back.
    pub fn round_trip_s(&self) -> f64 {
        2.0 * self.length_m / self.velocity_m_s
    }
}

/// Where along `path` a step is reflected that returns `round_trip_s` after it left the port.
/// 0 before that, and past the end at the last section's velocity.
pub fn tdr_distance_m(path: &[TdrSection], round_trip_s: f64) -> f64 {
    let Some(last) = path.last() else {
        return 0.0;
    };
    let (mut t, mut d) = (round_trip_s.max(0.0), 0.0);
    for section in path {
        let dt = section.round_trip_s();
        if t <= dt {
            return d + 0.5 * t * section.velocity_m_s;
        }
        t -= dt;
        d += section.length_m;
    }
    d + 0.5 * t * last.velocity_m_s
}

/// The impedance a TDR trace shows over one section of the path.
#[derive(Clone, Debug, PartialEq)]
pub struct TdrRegion {
    pub name: String,
    /// Round-trip times to both ends of the section.
    pub start_s: f64,
    pub end_s: f64,
    /// Distances from the port to both ends of the section.
    pub start_m: f64,
    pub end_m: f64,
    pub samples: usize,
    pub min_ohms: f64,
    pub mean_ohms: f64,
    pub max_ohms: f64,
    pub std_ohms: f64,
}

/// A TDR trace with, if the path is known, its distance axis and the impedance of each section.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TdrProfile {
    /// Round-trip time of each sample: 0 when the step leaves the port.
    pub time_s: Vec<f64>,
    /// Distance along the path of each sample ([`tdr_distance_m`]), or empty without a path.
    pub distance_m: Vec<f64>,
    /// Reflection coefficient of the step.
    pub rho: Vec<f64>,
    pub z_ohms: Vec<f64>,
    /// One per section of the path, without those that end before a sample falls in them.
    pub regions: Vec<TdrRegion>,
    /// The whole path.
    pub overall: Option<TdrRegion>,
}

impl TdrProfile {
    /// Reads the trace ([`tdr_step_impedance`]) from the waves a port recorded every `dt_s` for a
    /// pulse whose centre left it at `t0_s`, which is when the step it stands for is half way up.
    pub fn new(
        incident: &[f64],
        reflected: &[f64],
        dt_s: f64,
        t0_s: f64,
        z_ref_ohms: f64,
        path: &[TdrSection],
    ) -> Self {
        let (rho, z_ohms) = tdr_step_impedance(incident, reflected, z_ref_ohms);
        let time_s: Vec<f64> = (0..rho.len()).map(|k| k as f64 * dt_s - t0_s).collect();
        let distance_m = match path {
            [] => Vec::new(),
            path => time_s.iter().map(|&t| tdr_distance_m(path, t)).collect(),
        };
        let mut profile = Self {
            time_s,
            distance_m,
            rho,
            z_ohms,
            regions: Vec::new(),
            overall: None,
        };
        let (mut t, mut d) = (0.0, 0.0);
        for section in path {
            let (t1, d1) = (t + section.round_trip_s(), d + section.length_m);
            let region = profile.region(&section.name, (t, t1), (d, d1));
            profile.regions.extend(region);
            (t, d) = (t1, d1);
        }
        if !path.is_empty() {
            profile.overall = profile.region("Entire path", (0.0, t), (0.0, d));
        }
        profile
    }

    /// Statistics of the trace between two round-trip times, or `None` without a sample there.
    fn region(
        &self,
        name: &str,
        (start_s, end_s): (f64, f64),
        (start_m, end_m): (f64, f64),
    ) -> Option<TdrRegion> {
        let z: Vec<f64> = self
            .samples()
            .filter(|&(t, z)| (start_s..=end_s).contains(&t) && z.is_finite())
            .map(|(_, z)| z)
            .collect();
        if z.is_empty() {
            return None;
        }
        let n = z.len() as f64;
        let mean = z.iter().sum::<f64>() / n;
        let variance = z.iter().map(|z| (z - mean).powi(2)).sum::<f64>() / n;
        Some(TdrRegion {
            name: name.to_owned(),
            start_s,
            end_s,
            start_m,
            end_m,
            samples: z.len(),
            min_ohms: z.iter().copied().fold(f64::INFINITY, f64::min),
            mean_ohms: mean,
            max_ohms: z.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            std_ohms: variance.sqrt(),
        })
    }

    /// `(round_trip_s, Z_ohms)` of each sample.
    pub fn samples(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.time_s.iter().copied().zip(self.z_ohms.iter().copied())
    }

    /// Median impedance from one round-trip time up to another.
    pub fn median_ohms(&self, start_s: f64, end_s: f64) -> Option<f64> {
        let z: Vec<f64> = self
            .samples()
            .filter(|(t, _)| (start_s..end_s).contains(t))
            .map(|(_, z)| z)
            .collect();
        (!z.is_empty()).then(|| crate::median(&z))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stepped_line_reads_its_impedances_at_their_distances() {
        // 50 ohm for 20 mm, then 75 ohm at half the speed for 10 mm, ended in 75 ohm.
        let path = [
            TdrSection::new("feed", 20e-3, 2e8),
            TdrSection::new("load", 10e-3, 1e8),
        ];
        let (dt, t0, sigma) = (1e-12, 60e-12, 8e-12);
        let pulse = |t: f64| (-0.5 * ((t - t0) / sigma).powi(2)).exp();
        let time: Vec<f64> = (0..600).map(|k| k as f64 * dt).collect();
        let incident: Vec<f64> = time.iter().map(|&t| pulse(t)).collect();
        let reflected: Vec<f64> = time.iter().map(|&t| 0.2 * pulse(t - 200e-12)).collect();

        let tdr = TdrProfile::new(&incident, &reflected, dt, t0, 50.0, &path);
        assert_eq!(tdr.regions.len(), 2);
        let (feed, load) = (&tdr.regions[0], &tdr.regions[1]);
        assert_eq!((feed.name.as_str(), load.name.as_str()), ("feed", "load"));
        assert!((feed.end_s - 200e-12).abs() < 1e-18 && (load.end_s - 400e-12).abs() < 1e-18);
        assert!((load.start_m - 20e-3).abs() < 1e-12 && (load.end_m - 30e-3).abs() < 1e-12);
        assert!((feed.min_ohms - 50.0).abs() < 1e-6);
        assert!((load.max_ohms - 75.0).abs() < 1e-6);
        // The step is half way up at the change of impedance.
        let edge = tdr
            .time_s
            .iter()
            .position(|&t| t >= 200e-12 - 1e-15)
            .unwrap();
        assert!((tdr.rho[edge] - 0.1).abs() < 0.01, "{}", tdr.rho[edge]);
        assert!((tdr.distance_m[edge] - 20e-3).abs() < 1e-9);
        assert!((tdr.median_ohms(250e-12, 400e-12).unwrap() - 75.0).abs() < 1e-6);
        let overall = tdr.overall.unwrap();
        assert_eq!((overall.start_s, overall.end_m), (0.0, load.end_m));
        assert!((overall.max_ohms - 75.0).abs() < 1e-6);
    }

    #[test]
    fn distance_starts_at_the_port_and_continues_past_the_path() {
        let path = [
            TdrSection::new("a", 10e-3, 2e8),
            TdrSection::new("b", 10e-3, 1e8),
        ];
        assert_eq!(tdr_distance_m(&path, -1e-9), 0.0);
        assert!((tdr_distance_m(&path, 50e-12) - 5e-3).abs() < 1e-12);
        assert!((tdr_distance_m(&path, 200e-12) - 15e-3).abs() < 1e-12);
        assert!((tdr_distance_m(&path, 400e-12) - 25e-3).abs() < 1e-12);
        assert_eq!(tdr_distance_m(&[], 1e-9), 0.0);
    }

    #[test]
    fn region_statistics_cover_only_their_samples() {
        let tdr = TdrProfile {
            time_s: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            z_ohms: vec![50.0, 48.0, 52.0, 46.0, 54.0, 99.0],
            ..TdrProfile::default()
        };
        let r = tdr.region("core", (1.0, 4.0), (0.5, 2.0)).unwrap();
        assert_eq!(
            (r.samples, r.min_ohms, r.mean_ohms, r.max_ohms),
            (4, 46.0, 50.0, 54.0)
        );
        assert!((r.std_ohms - 10.0f64.sqrt()).abs() < 1e-12);
        assert!(tdr.region("empty", (6.0, 9.0), (0.0, 1.0)).is_none());
    }

    #[test]
    fn without_a_path_there_is_only_the_trace() {
        let tdr = TdrProfile::new(&[0.0, 1.0, 0.0], &[0.0; 3], 1e-12, 1e-12, 50.0, &[]);
        assert_eq!(tdr.z_ohms, vec![50.0; 3]);
        assert!(tdr.distance_m.is_empty() && tdr.regions.is_empty() && tdr.overall.is_none());
        assert_eq!(
            TdrProfile::new(&[], &[], 1e-12, 0.0, 50.0, &[]),
            TdrProfile::default()
        );
    }
}
