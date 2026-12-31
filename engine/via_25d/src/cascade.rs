//! 2-port ABCD microwave network cascade and synthetic Gaussian-pulse TDR / S-parameter
//! synthesis for a PCB via transition.
//!
//! Design overview: @design(via_25d_solver).

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::ops::Mul;

use electrostatic_2d::{DiscreteScene2d, EPSILON_0, Solution2d};
use pcb_stackup::{StackupLayer, StackupLayerKind};
use rf_math::{
    C0_SI, Complex64, CopperSurface, MU_0_SI, TdrProfile, irfft_real, loss_factors, loss_shape,
    recommended_gaussian_pulse, rfft_real, rfftfreq,
};
use via_design::{
    FeedEnd, FeedSolution, PortVoltages, SParamResult, TdrResult, ViaConfig, ViaImpedanceResult,
};

use crate::{
    config::Via25dConfig,
    parallel_plate::ParallelPlateCavity,
    slices::{SideModelGeometry, layer_z_bins, local_barrel_centres},
};

/// What a TDR pulse does to a 2-port, and the 2-port's S-parameters in the band of the pulse.
#[derive(Clone, Debug)]
pub struct PulseResponse {
    /// Time step of the waves (seconds).
    pub dt_s: f64,
    /// When the middle of the pulse is launched (seconds).
    pub pulse_delay_s: f64,
    pub incident: Vec<f64>,
    pub reflected: Vec<f64>,
    pub transmitted: Vec<f64>,
    /// From 0.25 GHz to the pulse's bandwidth.
    pub freqs_hz: Vec<f64>,
    pub s11: Vec<Complex64>,
    pub s21: Vec<Complex64>,
}

impl PulseResponse {
    /// Launches the pulse of `via_3d`, which is 20 dB down at `f_max_hz`, into the 2-port whose
    /// `(S11, S21)` is `sparams_at` a frequency. The waves last `min_duration_s` or longer.
    pub fn new(
        sparams_at: impl Fn(f64) -> (Complex64, Complex64),
        is_differential: bool,
        f_max_hz: f64,
        min_duration_s: f64,
    ) -> Self {
        let dt_s = (1.0 / (40.0 * f_max_hz)).min(0.25e-12);
        let n_steps =
            ((min_duration_s / dt_s).ceil() as usize).next_power_of_two().clamp(4096, 32768);

        let atten_db = 20.0;
        let delay_sigmas = 4.0;
        let pulse =
            recommended_gaussian_pulse(dt_s, f_max_hz, n_steps, 1.0, atten_db, delay_sigmas);
        let ln_factor = (atten_db / 20.0) * 10.0f64.ln();
        let sigma_t = (2.0 * ln_factor).sqrt() / (2.0 * PI * f_max_hz);

        let inc_scale = if is_differential { 1.0 } else { 0.5 };
        let incident: Vec<f64> = pulse.iter().map(|&v| inc_scale * f64::from(v)).collect();

        let (nfft, spectrum) = rfft_real(&incident, n_steps);
        let bins = rfftfreq(nfft, dt_s);
        let mut reflected = Vec::with_capacity(bins.len());
        let mut transmitted = Vec::with_capacity(bins.len());
        let (mut freqs_hz, mut s11, mut s21) = (Vec::new(), Vec::new(), Vec::new());
        for (&f, a) in bins.iter().zip(&spectrum) {
            let (s11_f, s21_f) = sparams_at(f);
            reflected.push(s11_f * a);
            transmitted.push(s21_f * a);
            if (0.25e9..=f_max_hz).contains(&f) {
                freqs_hz.push(f);
                s11.push(s11_f);
                s21.push(s21_f);
            }
        }
        let in_time = |spectrum: &[Complex64]| irfft_real(spectrum, nfft)[..n_steps].to_vec();
        Self {
            dt_s,
            pulse_delay_s: delay_sigmas * sigma_t,
            incident,
            reflected: in_time(&reflected),
            transmitted: in_time(&transmitted),
            freqs_hz,
            s11,
            s21,
        }
    }
}

/// 2×2 complex ABCD (chain / transfer) matrix for a 2-port microwave element.
#[derive(Clone, Copy, Debug)]
pub struct Abcd {
    pub a: Complex64,
    pub b: Complex64,
    pub c: Complex64,
    pub d: Complex64,
}

impl Abcd {
    pub const IDENTITY: Self = Self {
        a: Complex64::new(1.0, 0.0),
        b: Complex64::new(0.0, 0.0),
        c: Complex64::new(0.0, 0.0),
        d: Complex64::new(1.0, 0.0),
    };

    /// Lossless transmission line section of characteristic impedance `z0_ohms`, phase velocity
    /// `vp_m_s`, and physical length `length_m` at frequency `freq_hz`.
    #[inline]
    pub fn tline(z0_ohms: f64, vp_m_s: f64, length_m: f64, freq_hz: f64) -> Self {
        if length_m <= 0.0 || !z0_ohms.is_finite() || z0_ohms <= 0.0 {
            return Self::IDENTITY;
        }
        let theta = 2.0 * PI * freq_hz * length_m / vp_m_s;
        let (s, c) = theta.sin_cos();
        Self {
            a: Complex64::new(c, 0.0),
            b: Complex64::new(0.0, z0_ohms * s),
            c: Complex64::new(0.0, s / z0_ohms),
            d: Complex64::new(c, 0.0),
        }
    }

    /// [`Self::tline`] through dielectrics that have `loss_tangent` as a whole. `z0_ohms` and `vp_m_s` are those without
    /// loss, for the permittivity at [`rf_math::dielectric::LOSS_REFERENCE_HZ`].
    pub fn tline_with_loss(z0_ohms: f64, vp_m_s: f64, length_m: f64, loss_tangent: f64, freq_hz: f64) -> Self {
        Self::tline_with_losses(z0_ohms, vp_m_s, length_m, loss_tangent, Complex64::ZERO, freq_hz)
    }

    /// [`Self::tline_with_loss`] with copper that has `copper_ohms_per_m` in series, at this frequency. The imaginary
    /// part is the field inside the copper.
    pub fn tline_with_losses(
        z0_ohms: f64,
        vp_m_s: f64,
        length_m: f64,
        loss_tangent: f64,
        copper_ohms_per_m: Complex64,
        freq_hz: f64,
    ) -> Self {
        let is_perfect = loss_tangent <= 0.0 && copper_ohms_per_m == Complex64::ZERO;
        if is_perfect || freq_hz <= 0.0 || length_m <= 0.0 || !z0_ohms.is_finite() || z0_ohms <= 0.0 {
            return Self::tline(z0_ohms, vp_m_s, length_m, freq_hz);
        }
        let radians_per_m = 2.0 * PI * freq_hz / vp_m_s;
        let [l, c] = loss_factors(z0_ohms * radians_per_m, loss_tangent, copper_ohms_per_m, freq_hz);
        let theta = l * c * (radians_per_m * length_m);
        let z = z0_ohms * l / c;
        let (cos, j_sin) = (theta.cos(), Complex64::i() * theta.sin());
        Self { a: cos, b: z * j_sin, c: j_sin / z, d: cos }
    }

    /// Shunt admittance `y` (Siemens).
    #[inline]
    pub fn shunt_y(y: Complex64) -> Self {
        Self {
            a: Complex64::new(1.0, 0.0),
            b: Complex64::new(0.0, 0.0),
            c: y,
            d: Complex64::new(1.0, 0.0),
        }
    }

    /// Shunt capacitance `c_f` (Farads) at frequency `freq_hz`.
    #[inline]
    pub fn shunt_c(c_f: f64, freq_hz: f64) -> Self {
        Self::shunt_y(Complex64::new(0.0, 2.0 * PI * freq_hz * c_f))
    }

    /// [`Self::shunt_c`] in dielectrics that have `loss_tangent` as a whole.
    #[inline]
    pub fn shunt_c_with_loss(c_f: f64, loss_tangent: f64, freq_hz: f64) -> Self {
        if loss_tangent <= 0.0 {
            return Self::shunt_c(c_f, freq_hz);
        }
        let c = c_f * (1.0 + loss_tangent * loss_shape(freq_hz));
        Self::shunt_y(Complex64::i() * (2.0 * PI * freq_hz) * c)
    }

    /// Series impedance `z` (Ohms).
    #[inline]
    pub fn series_z(z: Complex64) -> Self {
        Self {
            a: Complex64::new(1.0, 0.0),
            b: z,
            c: Complex64::new(0.0, 0.0),
            d: Complex64::new(1.0, 0.0),
        }
    }

    /// Series inductance `l_h` (Henries) at frequency `freq_hz`.
    #[inline]
    pub fn series_l(l_h: f64, freq_hz: f64) -> Self {
        Self::series_z(Complex64::new(0.0, 2.0 * PI * freq_hz * l_h))
    }

    /// Input admittance looking into port 1 when port 2 is open-circuited (`I_2 = 0`): `Y = C / A`.
    #[inline]
    pub fn open_input_admittance(self) -> Complex64 {
        if self.a.norm_sqr() < 1e-30 {
            Complex64::new(0.0, 1e12)
        } else {
            self.c / self.a
        }
    }

    /// Converts this 2-port ABCD matrix into `(S11, S21)` referenced to `z_port` (Ohms).
    #[inline]
    pub fn to_sparams(self, z_port: f64) -> (Complex64, Complex64) {
        let denom = self.a + self.b / z_port + self.c * z_port + self.d;
        let s11 = (self.a + self.b / z_port - self.c * z_port - self.d) / denom;
        let s21 = Complex64::new(2.0, 0.0) / denom;
        (s11, s21)
    }
}

impl Mul for Abcd {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.b * rhs.c,
            b: self.a * rhs.b + self.b * rhs.d,
            c: self.c * rhs.a + self.d * rhs.c,
            d: self.c * rhs.b + self.d * rhs.d,
        }
    }
}

/// One element along a vertical barrel or stub cascade. Impedances, speeds and capacitances are those without loss, and a
/// `loss_tangent` is that of the element as a whole.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CascadeElement {
    /// Vertical barrel transmission line through a dielectric layer.
    BarrelLine {
        layer_idx: usize,
        length_m: f64,
        z0_ohms: f64,
        vp_m_s: f64,
        loss_tangent: f64,
    },
    /// Vertical barrel section bounded by two solid ground planes, combining the 2D TEM
    /// propagation delay with frequency-dependent radial parallel-plate impedance
    /// $\Delta Z_{\text{pp}}(f) = Z_{\text{pp}}(f) - j\omega L_{\text{pp},0}$. The loss tangent only counts for the line.
    ParallelPlateBarrel {
        layer_idx: usize,
        length_m: f64,
        z0_ohms: f64,
        vp_m_s: f64,
        loss_tangent: f64,
        cavity: ParallelPlateCavity,
    },
    /// Excess shunt discontinuity capacitance (pad, antipad rim, NFP, or stub tip).
    ShuntCap {
        layer_idx: usize,
        capacitance_f: f64,
        loss_tangent: f64,
    },
    /// Small series transition inductance (horizontal trace to vertical barrel bend).
    SeriesInd { inductance_h: f64 },
}

impl CascadeElement {
    fn abcd(&self, freq_hz: f64) -> Abcd {
        match self {
            &Self::BarrelLine {
                length_m,
                z0_ohms,
                vp_m_s,
                loss_tangent,
                ..
            } => Abcd::tline_with_loss(z0_ohms, vp_m_s, length_m, loss_tangent, freq_hz),
            Self::ParallelPlateBarrel {
                length_m,
                z0_ohms,
                vp_m_s,
                loss_tangent,
                cavity,
                ..
            } => {
                // Distributed 2D TEM barrel (preserving exact vertical propagation delay through
                // thick cores) sandwiching the causal excess parallel-plate waveguide impedance
                // ΔZ_pp(f) = Z_pp(f) - jω L_pp,0 (which vanishes at DC and adds radial radiation
                // loss Re[Z_pp(f)] >= 0 when return vias are sparse).
                let half = Abcd::tline_with_loss(*z0_ohms, *vp_m_s, 0.5 * *length_m, *loss_tangent, freq_hz);
                let dz = cavity.excess_impedance(freq_hz);
                half * Abcd::series_z(dz) * half
            }
            &Self::ShuntCap { capacitance_f, loss_tangent, .. } => {
                Abcd::shunt_c_with_loss(capacitance_f, loss_tangent, freq_hz)
            }
            &Self::SeriesInd { inductance_h } => Abcd::series_l(inductance_h, freq_hz),
        }
    }

    /// Also without what leaks out between two planes.
    fn without_loss(self) -> Self {
        match self {
            Self::BarrelLine { layer_idx, length_m, z0_ohms, vp_m_s, .. }
            | Self::ParallelPlateBarrel { layer_idx, length_m, z0_ohms, vp_m_s, .. } => {
                Self::BarrelLine { layer_idx, length_m, z0_ohms, vp_m_s, loss_tangent: 0.0 }
            }
            Self::ShuntCap { layer_idx, capacitance_f, .. } => {
                Self::ShuntCap { layer_idx, capacitance_f, loss_tangent: 0.0 }
            }
            Self::SeriesInd { .. } => self,
        }
    }
}

/// The copper of a trace, whose loss is from the skin effect.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceCopper {
    pub conductivity_s_m: f64,
    /// Rz of its surface, 0 if it is smooth.
    pub roughness_m: f64,
    /// See [`FeedSolution::squares_per_m`].
    pub squares_per_m: f64,
}

impl TraceCopper {
    /// `None` for copper without loss.
    fn of(via: &ViaConfig, end: FeedEnd, solution: &FeedSolution) -> Option<Self> {
        let CopperSurface { conductivity_s_m, roughness_m } = via.copper_surface(end)?;
        Some(Self { conductivity_s_m, roughness_m, squares_per_m: solution.squares_per_m })
    }

    /// Series impedance of a metre: its resistance, and `jω` times the inductance inside the copper.
    pub fn ohms_per_m(&self, freq_hz: f64) -> Complex64 {
        let &Self { conductivity_s_m, roughness_m, squares_per_m } = self;
        CopperSurface { conductivity_s_m, roughness_m }.impedance_ohms(freq_hz) * squares_per_m
    }
}

/// Feed trace segment connecting a port to the via transition.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeedSegment {
    /// Without loss, like the speed.
    pub z0_ohms: f64,
    pub vp_m_s: f64,
    pub length_m: f64,
    /// Of the trace as a whole.
    pub loss_tangent: f64,
    /// `None` for copper without loss.
    pub copper: Option<TraceCopper>,
}

impl FeedSegment {
    pub fn abcd(&self, freq_hz: f64) -> Abcd {
        let copper = self.copper.map_or(Complex64::ZERO, |copper| copper.ohms_per_m(freq_hz));
        Abcd::tline_with_losses(self.z0_ohms, self.vp_m_s, self.length_m, self.loss_tangent, copper, freq_hz)
    }

    fn without_loss(self) -> Self {
        Self { loss_tangent: 0.0, copper: None, ..self }
    }
}

/// Open-ended vertical stub hanging off the entry or exit junction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StubCascade {
    /// Ordered from the junction outward to the open tip.
    pub elements: Vec<CascadeElement>,
    pub total_length_m: f64,
}

impl StubCascade {
    /// Evaluates the shunt input admittance `Y_stub(f)` looking from the junction into the open stub.
    pub fn input_admittance(&self, freq_hz: f64) -> Complex64 {
        let mut m = Abcd::IDENTITY;
        for el in &self.elements {
            m = m * el.abcd(freq_hz);
        }
        m.open_input_admittance()
    }

    /// The capacitance at low frequency (farads). Without loss, which makes every permittivity a little higher there.
    pub fn capacitance_f(&self) -> f64 {
        const LOW_HZ: f64 = 1.0e6;
        self.clone().without_loss().input_admittance(LOW_HZ).im / (2.0 * PI * LOW_HZ)
    }

    fn without_loss(mut self) -> Self {
        self.elements = self.elements.into_iter().map(CascadeElement::without_loss).collect();
        self
    }
}

/// Complete inspectable 2.5D equivalent microwave network extracted from the 2D electrostatic slices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaNetworkModel {
    pub port_ohms: f64,
    pub is_differential: bool,
    /// Where the current turns at the entry and the exit.
    pub bends: [Option<BendInductance>; 2],
    pub entry_feed: FeedSegment,
    pub exit_feed: FeedSegment,
    /// Characteristic impedance (`Z0` or `Z_diff`) of the vertical core in `core_er`. For a single via, no more than that
    /// between two planes that no return via joins.
    pub core_z_ohms: f64,
    pub core_er: f64,
    /// Ordered elements along the main signal path between `entry_feed` and `exit_feed`.
    pub main_path: Vec<CascadeElement>,
    /// Open stub above `entry_layer`, if present.
    pub top_stub: Option<StubCascade>,
    /// Open stub below `exit_layer`, if present.
    pub bottom_stub: Option<StubCascade>,
    /// What the side solve gives for each copper layer, between the two sides of a pair if it is one.
    pub layer_caps: Vec<LayerCapacitance>,
}

/// What the side solve gives for one copper layer (farads).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerCapacitance {
    /// Row of the stackup.
    pub layer: usize,
    /// All the charge on the barrel and its pads, up to half-way to the next copper layers.
    pub charge_f: f64,
    /// What a barrel without pads and planes has there. The lines of the barrel have it already.
    pub barrel_f: f64,
    /// [`Self::excess_f`] of a material with the loss tangent on top of each permittivity, less that without. 0 or more.
    pub excess_loss_f: f64,
}

impl LayerCapacitance {
    /// What the pads and planes add.
    pub fn excess_f(&self) -> f64 {
        (self.charge_f - self.barrel_f).max(0.0)
    }

    /// The loss tangent of the pads and planes as a whole.
    pub fn loss_tangent(&self) -> f64 {
        let excess_f = self.excess_f();
        if excess_f > 0.0 { self.excess_loss_f / excess_f } else { 0.0 }
    }

    fn scaled(self, by: f64) -> Self {
        Self {
            charge_f: self.charge_f * by,
            barrel_f: self.barrel_f * by,
            excess_loss_f: self.excess_loss_f * by,
            ..self
        }
    }
}

impl ViaNetworkModel {
    /// Evaluates the 2-port ABCD matrix of the via transition itself (stubs + main barrel path),
    /// excluding `entry_feed` and `exit_feed`. Useful when embedding a via jump inside a longer
    /// multi-segment PCB trace cascade.
    pub fn via_only_abcd(&self, freq_hz: f64) -> Abcd {
        let mut m = Abcd::IDENTITY;
        if let Some(stub) = &self.top_stub {
            m = m * Abcd::shunt_y(stub.input_admittance(freq_hz));
        }
        for el in &self.main_path {
            m = m * el.abcd(freq_hz);
        }
        if let Some(stub) = &self.bottom_stub {
            m = m * Abcd::shunt_y(stub.input_admittance(freq_hz));
        }
        m
    }

    /// Series inductance and shunt capacitance of the via transition itself (henries and farads), with everything
    /// that [`Self::via_only_abcd`] has. A via is short, so `sqrt(L / C)` is about the impedance that a signal
    /// sees in it: at 3 GHz, a line of that impedance reflects like the full cascade to within 0.012 on all built-in
    /// vias. With [`Self::core_z_ohms`], which leaves out the pads and planes, it is up to 0.24 off. Without loss, which
    /// makes every permittivity a little higher at low frequency.
    pub fn inductance_and_capacitance(&self) -> [f64; 2] {
        const LOW_HZ: f64 = 1.0e7;
        let m = self.clone().without_loss().via_only_abcd(LOW_HZ);
        [m.b, m.c].map(|value| value.im / (2.0 * PI * LOW_HZ))
    }

    /// This circuit with every loss tangent at 0 and perfect copper.
    fn without_loss(mut self) -> Self {
        self.entry_feed = self.entry_feed.without_loss();
        self.exit_feed = self.exit_feed.without_loss();
        self.main_path = self.main_path.into_iter().map(CascadeElement::without_loss).collect();
        self.top_stub = self.top_stub.map(StubCascade::without_loss);
        self.bottom_stub = self.bottom_stub.map(StubCascade::without_loss);
        self
    }

    /// Evaluates the full 2-port ABCD matrix from Port 1 to Port 2 at `freq_hz`.
    pub fn abcd(&self, freq_hz: f64) -> Abcd {
        self.entry_feed.abcd(freq_hz) * self.via_only_abcd(freq_hz) * self.exit_feed.abcd(freq_hz)
    }

    /// Evaluates `(S11, S21)` at `freq_hz`.
    pub fn sparams_at(&self, freq_hz: f64) -> (Complex64, Complex64) {
        self.abcd(freq_hz).to_sparams(self.port_ohms)
    }

    /// Synthesizes S-parameters, time-domain port waveforms, and TDR using the same Gaussian
    /// launch pulse bandwidth (`via.f_max_hz`) as `via_3d`.
    pub fn synthesize(
        &self,
        via: &ViaConfig,
    ) -> Result<(PortVoltages, TdrResult, SParamResult, Option<ViaImpedanceResult>), String> {
        gpu_common::profile_scope!("ViaNetworkModel::synthesize");
        let path = via.tdr_path()?;
        let transitions = via.transitions()?;
        let round_trip_total_s = transitions.last().map_or(0.5e-9, |m| m.round_trip_s);
        let PulseResponse {
            dt_s: dt,
            pulse_delay_s,
            incident,
            reflected,
            transmitted: v2,
            freqs_hz,
            s11,
            s21,
        } = PulseResponse::new(
            |f| self.sparams_at(f),
            self.is_differential,
            via.f_max_hz,
            (round_trip_total_s + 0.6e-9).max(via.duration_s),
        );
        let n_steps = incident.len();

        let v1: Vec<f64> = incident
            .iter()
            .zip(&reflected)
            .map(|(&inc, &refl)| inc + refl)
            .collect();
        let i1: Vec<f64> = incident
            .iter()
            .zip(&reflected)
            .map(|(&inc, &refl)| (inc - refl) / self.port_ohms)
            .collect();
        let i2: Vec<f64> = v2.iter().map(|&v| v / self.port_ohms).collect();
        let t_ps = |k: usize| (k as f64 * dt - pulse_delay_s) * 1e12;
        let time_ps: Vec<f64> = (0..n_steps).map(t_ps).collect();

        let port_voltages = PortVoltages {
            time_ps,
            v1,
            i1,
            v2,
            i2,
            incident,
            reflected,
        };

        let profile = TdrProfile::new(
            &port_voltages.incident,
            &port_voltages.reflected,
            dt,
            pulse_delay_s,
            self.port_ohms,
            &path,
        );
        let tdr = TdrResult::from_profile(
            via,
            profile,
            &path,
            transitions,
            t_ps(n_steps.saturating_sub(1)),
            Some(self.entry_feed.z0_ohms),
        );

        let sparams = SParamResult {
            freqs_ghz: freqs_hz.iter().map(|f| f * 1e-9).collect(),
            s11,
            s21,
            port_ohms: self.port_ohms,
        };

        let core_cutoff_hz = via.core_cutoff_hz();
        let via_impedance = via.core_planes().map(|_| {
            let max_f_ghz = (0.85 * core_cutoff_hz).min(via.f_max_hz) * 1e-9;
            let curve_ghz_ohms: Vec<[f64; 2]> = sparams
                .freqs_ghz
                .iter()
                .filter(|&&f| f <= max_f_ghz)
                .map(|&f| [f, self.core_z_ohms])
                .collect();
            ViaImpedanceResult {
                curve_ghz_ohms,
                median_z0_ohms: Some(self.core_z_ohms),
                theory_2d_ohms: via.coax_z0_2d().and_then(Result::ok),
                theory_closed_form_ohms: via.coax_z0_closed_form().and_then(Result::ok),
                core_cutoff_hz,
            }
        });

        Ok((port_voltages, tdr, sparams, via_impedance))
    }
}

fn loss_tangent_of(layer: &StackupLayer) -> f64 {
    layer.loss_tangent().map_or(0.0, f64::from)
}

/// Integrates the solved axisymmetric charge `Q(z)` per copper-layer z-band and subtracts the
/// analytical uniform cylindrical coaxial capacitance `C'_cyl(er) * dz` so each copper layer gets
/// its pure excess discontinuity capacitance `ΔC_k >= 0` (single-barrel to ground, in Farads).
///
/// `lost_charge` is from [`electrostatic_2d::SceneSolver::lost_charge`], and gives the loss of each layer in the same way.
pub fn extract_layer_capacitances(
    via: &ViaConfig,
    geom: &SideModelGeometry,
    discrete: &DiscreteScene2d,
    solution: &Solution2d,
    lost_charge: &[f64],
    via_net: electrostatic_2d::NetId,
) -> Vec<LayerCapacitance> {
    let spans = &geom.layer_spans;
    let bins = layer_z_bins(via, spans);

    // Assign each via node's charge to its copper layer's z-bin.
    let y_nodes = discrete.grid().y_lines();
    let mut bin_c = vec![0.0_f64; bins.len()];
    let mut bin_loss = vec![0.0_f64; bins.len()];
    for &(i, j) in discrete.net_nodes(via_net) {
        let z = y_nodes[j];
        // The first copper layer from the top whose lower boundary is below z
        let ord = bins.iter().position(|(_, [z_lo, _])| z >= *z_lo).unwrap_or(bins.len() - 1);
        bin_c[ord] += solution.node_charge(i, j);
        bin_loss[ord] += lost_charge.get(discrete.grid().node_index(i, j)).copied().unwrap_or(0.0);
    }

    // Analytical uniform coaxial capacitance per metre for the equivalent return cylinder:
    //   C'_cyl(er) = 2 * pi * eps_0 * er / ln(r_cyl / r_barrel)
    let ln_ratio = (geom.return_cyl_r_m / via.barrel_radius_m()).max(1.01).ln();
    let c_per_m = |er: f64| 2.0 * PI * EPSILON_0 * er / ln_ratio;

    let (barrel_lo, barrel_hi) = geom.barrel_z;
    let (cyl_lo, cyl_hi) = geom.return_cyl_z.unwrap_or((barrel_lo, barrel_hi));

    // Integrate baseline coaxial capacitance over each copper layer's z-bin, restricted to the
    // vertical overlap of barrel and return cylinder.
    let mut out = Vec::with_capacity(bins.len());
    for (ord, &(layer_idx, [z_lo, z_hi])) in bins.iter().enumerate() {
        let mut baseline = 0.0_f64;
        let mut baseline_loss = 0.0_f64;
        for (idx, layer) in via.stackup.layers.iter().enumerate() {
            let StackupLayerKind::Dielectric { epsilon_r, .. } = layer.kind else {
                continue;
            };
            let (lz0, lz1) = spans[idx];
            let a = lz0.max(z_lo).max(barrel_lo).max(cyl_lo);
            let b = lz1.min(z_hi).min(barrel_hi).min(cyl_hi);
            if b > a {
                let farads = c_per_m(f64::from(epsilon_r)) * (b - a);
                baseline += farads;
                baseline_loss += loss_tangent_of(layer) * farads;
            }
        }
        out.push(LayerCapacitance {
            layer: layer_idx,
            charge_f: bin_c[ord],
            barrel_f: baseline,
            excess_loss_f: (bin_loss[ord] - baseline_loss).max(0.0),
        });
    }
    out
}

/// Small series inductance where the current turns from a trace into the barrel, across the pad and the rim of the
/// antipad, and what it is worked out from.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BendInductance {
    /// From the trace to its plane, but at most the radius of the pad.
    pub height_m: f64,
    pub pad_radius_m: f64,
    /// Of a round antipad: for a slot, the one that is like it.
    pub antipad_radius_m: f64,
    /// Of both sides together for a pair.
    pub henries: f64,
}

impl BendInductance {
    /// `None` if the trace has no plane. Takes the antipads for round.
    pub fn of(via: &ViaConfig, end: FeedEnd) -> Option<Self> {
        let height_m = via.feed(end)?.height_m().min(via.pad_radius_beside(end));
        let pad_radius_m = via.pad_radius_beside(end).max(via.barrel_radius_m());
        let antipad_radius_m = via.antipad_radius_beside(end);
        let shape = 1.0 + (antipad_radius_m / pad_radius_m).max(1.0).ln();
        // Only a quarter, as the bend is a fraction of the height of a via
        let one_side = 0.25 * (MU_0_SI / (2.0 * PI)) * height_m * shape;
        let henries = if via.is_differential() { 2.0 * one_side } else { one_side };
        Some(Self { height_m, pad_radius_m, antipad_radius_m, henries })
    }
}

/// Where the return current of a single via is at most, outside of the planes, in radii of the antipad. It is on the plane
/// that the trace goes over, whose edge is at 1. From 1 to 3, the TDR curves of 13 vias without return vias are 2.2 to
/// 2.3 % from 3D (RMS). With 2.5, those that have return vias close by stay the same.
const RETURN_ON_PLANE: f64 = 2.5;

/// Impedance and speed of a line with the capacitance of this one, but another inductance per metre.
fn with_inductance(z0_ohms: f64, vp_m_s: f64, henries_per_m: f64) -> [f64; 2] {
    let farads_per_m = 1.0 / (z0_ohms * vp_m_s);
    [(henries_per_m / farads_per_m).sqrt(), 1.0 / (henries_per_m * farads_per_m).sqrt()]
}

/// Builds a [`ViaNetworkModel`] from solved 2D feeds, Top Core impedance, and Side excess
/// capacitances.
pub fn build_network_model(
    config: &Via25dConfig,
    geom: &SideModelGeometry,
    [entry_feed_sol, exit_feed_sol]: [FeedSolution; 2],
    core_z_ohms: f64,
    core_er: f64,
    single_barrel_caps: &[LayerCapacitance],
    bends: [Option<BendInductance>; 2],
) -> Result<ViaNetworkModel, String> {
    let via = &config.via;
    let entry_idx = via.entry_signal_idx().ok_or("no entry signal layer")?;
    let exit_idx = via.exit_signal_idx().ok_or("no exit signal layer")?;
    let spans = &geom.layer_spans;
    let (barrel_lo, barrel_hi) = geom.barrel_z;

    let is_diff = via.is_differential();
    // Single-ended: shunt C = ΔC_gnd. Differential: two barrels in series -> ΔC_diff = ΔC_gnd / 2.
    let cap_scale = if is_diff { 0.5 } else { 1.0 };
    let layer_caps: Vec<LayerCapacitance> = single_barrel_caps.iter().map(|cap| cap.scaled(cap_scale)).collect();
    let shunt_cap = |layer_idx: usize| {
        let cap = layer_caps.iter().find(|cap| cap.layer == layer_idx);
        CascadeElement::ShuntCap {
            layer_idx,
            capacitance_f: cap.map_or(0.0, LayerCapacitance::excess_f),
            loss_tangent: cap.map_or(0.0, LayerCapacitance::loss_tangent),
        }
    };

    // Scale core TEM impedance to any dielectric permittivity `er` along the barrel.
    let z_in_er = |er: f64| core_z_ohms * (core_er / er).sqrt();
    let vp_in_er = |er: f64| C0_SI / er.sqrt();

    // Feed trace lengths (matching `ViaConfig::tdr_path` total feed + dogbone length up to pad).
    let dogbone_in = via.dogbone_dx_at(FeedEnd::Entry)?;
    let dogbone_out = via.dogbone_dx_at(FeedEnd::Exit)?;
    let entry_len = (via.entry_length_m + dogbone_in * (2f64.sqrt() - 1.0)).max(0.0);
    let exit_len = (via.exit_length_m + dogbone_out * (2f64.sqrt() - 1.0)).max(0.0);

    let [l_in, l_out] = bends.map(|bend| bend.map_or(0.0, |bend| bend.henries));

    // Build main path from `entry_idx` down to `exit_idx`.
    let mut main_path = Vec::new();
    main_path.push(shunt_cap(entry_idx));
    if l_in > 0.0 {
        main_path.push(CascadeElement::SeriesInd { inductance_h: l_in });
    }

    // Identify whether a dielectric layer sits between two solid ground planes (a parallel-plate
    // cavity), and which return vias span both bounding planes.
    // Differential pairs carry zero net monopole current so their radial parallel-plate excitation
    // is dipole-suppressed; keep the exact 2D TEM differential BarrelLine for them.
    let plane_indices: Vec<usize> = (0..via.stackup.layers.len())
        .filter(|&i| via.stackup.layers[i].is_plane())
        .collect();
    let signal_pos = local_barrel_centres(via);
    let ret_pos = via.return_via_positions_rel();
    let ret_span = via.return_via_span_indices();
    let open_cavity = |height_m: f64, er: f64| {
        // The frequency only says how much of the wave is in the line, and hardly changes the curve. With a quarter of the
        // band, two return vias 1.2 mm away still keep their own inductance.
        ParallelPlateCavity::without_return_vias(height_m, er, via.barrel_radius_m(), 0.25 * via.f_max_hz)
    };
    let make_barrel_el = |layer_idx: usize, length_m: f64, er: f64| -> CascadeElement {
        let (z0_ohms, vp_m_s) = (z_in_er(er), vp_in_er(er));
        let loss_tangent = loss_tangent_of(&via.stackup.layers[layer_idx]);
        let line = |[z0_ohms, vp_m_s]: [f64; 2]| {
            CascadeElement::BarrelLine { layer_idx, length_m, z0_ohms, vp_m_s, loss_tangent }
        };
        if is_diff {
            return line([z0_ohms, vp_m_s]);
        }
        let above = plane_indices.iter().rev().copied().find(|&plane| plane < layer_idx);
        let below = plane_indices.iter().copied().find(|&plane| plane > layer_idx);
        let (Some(top), Some(bottom)) = (above, below) else {
            // Between a trace and its plane. The current returns on that plane, and not in the return vias
            let end = if above.is_none() { FeedEnd::Entry } else { FeedEnd::Exit };
            let furthest = RETURN_ON_PLANE * via.antipad_radius_beside(end) / via.barrel_radius_m();
            let most_h_per_m = MU_0_SI / (2.0 * PI) * furthest.max(1.0).ln();
            return line(if z0_ohms / vp_m_s > most_h_per_m && most_h_per_m > 0.0 {
                with_inductance(z0_ohms, vp_m_s, most_h_per_m)
            } else {
                [z0_ohms, vp_m_s]
            });
        };
        let ([z0_ohms, vp_m_s], cavity) = if config.no_return_vias {
            let cavity = open_cavity(length_m, er);
            (with_inductance(z0_ohms, vp_m_s, cavity.dc_inductance_h / length_m), cavity)
        } else if ret_span.is_some_and(|(a, b)| a <= top && b >= bottom) && !ret_pos.is_empty() {
            let (barrel_m, return_m) = (via.barrel_radius_m(), via.return_vias.via.radius_m());
            let most_h = open_cavity(length_m, er).dc_inductance_h;
            let cavity =
                ParallelPlateCavity::new(length_m, er, barrel_m, signal_pos.clone(), ret_pos.clone(), return_m);
            if cavity.dc_inductance_h > most_h {
                // More of the current is in the wave than in the return vias
                (with_inductance(z0_ohms, vp_m_s, most_h / length_m), cavity.with_inductance_at_most(most_h))
            } else {
                ([z0_ohms, vp_m_s], cavity)
            }
        } else {
            return line([z0_ohms, vp_m_s]);
        };
        CascadeElement::ParallelPlateBarrel { layer_idx, length_m, z0_ohms, vp_m_s, loss_tangent, cavity }
    };

    for idx in (entry_idx + 1)..exit_idx {
        let layer = &via.stackup.layers[idx];
        match layer.kind {
            StackupLayerKind::Dielectric { epsilon_r, .. } => {
                let (z0, z1) = spans[idx];
                let len = (z1 - z0).max(0.0);
                if len > 0.0 {
                    main_path.push(make_barrel_el(idx, len, f64::from(epsilon_r)));
                }
            }
            StackupLayerKind::Copper { .. } => {
                main_path.push(shunt_cap(idx));
            }
        }
    }

    if l_out > 0.0 {
        main_path.push(CascadeElement::SeriesInd { inductance_h: l_out });
    }
    main_path.push(shunt_cap(exit_idx));

    // Build top stub (above `entry_idx`, from junction upward to `barrel_hi`).
    let entry_top_z = spans[entry_idx].1;
    let top_stub = if barrel_hi > entry_top_z + 1e-9 {
        let mut elements = Vec::new();
        let mut total_len = 0.0;
        for idx in (0..entry_idx).rev() {
            let layer = &via.stackup.layers[idx];
            let (z0, z1) = spans[idx];
            if z0 >= barrel_hi - 1e-12 {
                continue;
            }
            match layer.kind {
                StackupLayerKind::Dielectric { epsilon_r, .. } => {
                    let seg_lo = z0.max(entry_top_z);
                    let seg_hi = z1.min(barrel_hi);
                    let len = (seg_hi - seg_lo).max(0.0);
                    if len > 0.0 {
                        let er = f64::from(epsilon_r);
                        total_len += len;
                        elements.push(CascadeElement::BarrelLine {
                            layer_idx: idx,
                            length_m: len,
                            z0_ohms: z_in_er(er),
                            vp_m_s: vp_in_er(er),
                            loss_tangent: loss_tangent_of(layer),
                        });
                    }
                }
                StackupLayerKind::Copper { .. } => {
                    elements.push(shunt_cap(idx));
                }
            }
        }
        (!elements.is_empty()).then_some(StubCascade {
            elements,
            total_length_m: total_len,
        })
    } else {
        None
    };

    // Build bottom stub (below `exit_idx`, from junction downward to `barrel_lo`).
    let exit_bot_z = spans[exit_idx].0;
    let bottom_stub = if barrel_lo < exit_bot_z - 1e-9 {
        let mut elements = Vec::new();
        let mut total_len = 0.0;
        for idx in (exit_idx + 1)..via.stackup.layers.len() {
            let layer = &via.stackup.layers[idx];
            let (z0, z1) = spans[idx];
            if z1 <= barrel_lo + 1e-12 {
                continue;
            }
            match layer.kind {
                StackupLayerKind::Dielectric { epsilon_r, .. } => {
                    let seg_hi = z1.min(exit_bot_z);
                    let seg_lo = z0.max(barrel_lo);
                    let len = (seg_hi - seg_lo).max(0.0);
                    if len > 0.0 {
                        let er = f64::from(epsilon_r);
                        total_len += len;
                        elements.push(CascadeElement::BarrelLine {
                            layer_idx: idx,
                            length_m: len,
                            z0_ohms: z_in_er(er),
                            vp_m_s: vp_in_er(er),
                            loss_tangent: loss_tangent_of(layer),
                        });
                    }
                }
                StackupLayerKind::Copper { .. } => {
                    elements.push(shunt_cap(idx));
                }
            }
        }
        (!elements.is_empty()).then_some(StubCascade {
            elements,
            total_length_m: total_len,
        })
    } else {
        None
    };

    let open_z_ohms = with_inductance(core_z_ohms, vp_in_er(core_er), open_cavity(1.0, core_er).dc_inductance_h)[0];
    let core_z_ohms = match (is_diff, config.no_return_vias) {
        (true, _) => core_z_ohms,
        (false, true) => open_z_ohms,
        (false, false) => core_z_ohms.min(open_z_ohms),
    };

    Ok(ViaNetworkModel {
        port_ohms: via.port_ohms,
        is_differential: is_diff,
        entry_feed: FeedSegment {
            z0_ohms: entry_feed_sol.z_ohms,
            vp_m_s: entry_feed_sol.phase_velocity_m_s(),
            length_m: entry_len,
            loss_tangent: entry_feed_sol.loss_tangent,
            copper: TraceCopper::of(via, FeedEnd::Entry, &entry_feed_sol),
        },
        exit_feed: FeedSegment {
            z0_ohms: exit_feed_sol.z_ohms,
            vp_m_s: exit_feed_sol.phase_velocity_m_s(),
            length_m: exit_len,
            loss_tangent: exit_feed_sol.loss_tangent,
            copper: TraceCopper::of(via, FeedEnd::Exit, &exit_feed_sol),
        },
        core_z_ohms,
        core_er,
        bends,
        main_path,
        top_stub,
        bottom_stub,
        layer_caps,
    })
}
