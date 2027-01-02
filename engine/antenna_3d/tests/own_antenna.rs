//! An antenna that this crate doesn't know: it is drawn here, and run and measured like the others.

use antenna_3d::{
    AntennaDesign, AntennaRunSettings, AntennaSimulation, FAR_FIELD_LABEL, PORT_LABEL, PatchConfig, simulate_antenna,
};
use ec_fdtd_3d::{Aabb, ContinuousScene, FarFieldRegion, Material, Mesher, Shape};
use gpu_common::{primitives::Axis3D, tests::get_test_context};

const C0: f64 = 299_792_458.0;

/// A strip in air with a port in its middle, along `x`.
struct Dipole {
    length_m: f64,
}

impl Dipole {
    const WIDTH_M: f64 = 1.0e-3;
    const GAP_M: f64 = 1.0e-3;

    /// Of half a wavelength. The ends make a real dipole a little longer than it is.
    fn half_wave_hz(&self) -> f64 {
        C0 / (2.0 * self.length_m)
    }
}

impl AntennaDesign for Dipole {
    fn validate(&self) -> Result<(), String> {
        if self.length_m > 10.0 * Self::GAP_M { Ok(()) } else { Err("The dipole is too short".to_owned()) }
    }

    fn build(&self) -> Result<ContinuousScene, String> {
        self.validate()?;
        let (end, gap, side) = (0.5 * self.length_m, 0.5 * Self::GAP_M, 0.5 * Self::WIDTH_M);
        let mut scene = ContinuousScene::new();
        scene.add(Material::pec(), Shape::sheet_xy(0.0, (-end, -gap), (-side, side)));
        scene.add(Material::pec(), Shape::sheet_xy(0.0, (gap, end), (-side, side)));
        let port = scene.add_port(Aabb::cuboid([-gap, -side, 0.0], [gap, side, 0.0]), Axis3D::X, 73.0);
        scene.label(port, PORT_LABEL);
        let freqs = (0..17).map(|i| (0.8 + 0.02 * f64::from(i)) * self.half_wave_hz()).collect();
        let far_field = scene.add_far_field(FarFieldRegion::Inset(2), freqs);
        scene.label(far_field, FAR_FIELD_LABEL);
        Ok(scene)
    }

    fn mesher(&self) -> Mesher {
        Mesher::new(1.6 * self.half_wave_hz())
            .min_frequency(0.8 * self.half_wave_hz())
            .resolution(1.0e-3)
            .pml(8)
            .quarter_wave_padding(true)
            .thirds_rule(true)
    }

    fn run_settings(&self) -> AntennaRunSettings {
        let half_wave = self.half_wave_hz();
        AntennaRunSettings {
            f_max_hz: 1.6 * half_wave,
            run_duration_s: 12.0 / half_wave,
            band_hz: (0.6 * half_wave, 1.4 * half_wave),
            resonance_range_hz: (0.6 * half_wave, 1.4 * half_wave),
            expected_resonance_hz: 0.95 * half_wave,
        }
    }
}

/// Textbooks give a thin one 73 Ω and 2.15 dBi, and a resonance a few percent below half a wavelength.
#[pollster::test]
async fn gpu_an_antenna_of_ones_own_is_measured_without_a_config() {
    let ctx = get_test_context().await;
    let dipole = Dipole { length_m: 60.0e-3 };
    let results = simulate_antenna(&ctx, &dipole).await.unwrap();
    let (resonance, far_field) = (results.resonance().unwrap(), results.far_field.as_ref().unwrap());
    let (at_half_wave, z) = (resonance.freq_hz / dipole.half_wave_hz(), results.match_at(resonance.freq_hz).unwrap().1);
    println!(
        "{at_half_wave:.3} of half a wave, {z:.1} Ω, {:.2} dBi, {:.3} radiated, drift {:?}",
        far_field.peak_dbi(), far_field.efficiency(), results.s11_drift
    );
    assert_eq!((results.was_long_enough(), results.z_ref_ohms), (Some(true), 73.0));
    assert!((0.90..0.98).contains(&at_half_wave));
    assert!((60.0..80.0).contains(&z.re) && z.im.abs() < 10.0, "{z}");
    assert!((far_field.peak_dbi() - 2.15).abs() < 0.15 && (far_field.efficiency() - 1.0).abs() < 0.01);
    assert_eq!(dipole.plane_names()[0], "XZ plane (φ=0°/180°)");
}

#[pollster::test]
async fn gpu_a_scene_that_cant_be_measured_is_refused_with_a_reason() {
    let ctx = get_test_context().await;
    let patch = PatchConfig::rogers_10ghz();
    let (scene, discrete, report) = patch.mesh().unwrap();
    let why = |settings, scene: &ContinuousScene| {
        AntennaSimulation::from_meshed(ctx.stream(None), settings, scene, discrete.clone(), &report).err().unwrap()
    };
    let error = why(patch.run_settings(), &ContinuousScene::new());
    assert!(error.contains(FAR_FIELD_LABEL), "{error}");

    let good = patch.run_settings();
    for (bad, part) in [
        (AntennaRunSettings { run_duration_s: f64::NAN, ..good }, "run time"),
        (AntennaRunSettings { band_hz: (good.band_hz.1, good.band_hz.0), ..good }, "band"),
        (AntennaRunSettings { f_max_hz: good.expected_resonance_hz, ..good }, "highest frequency"),
    ] {
        let error = why(bad, &scene);
        assert!(error.contains(part), "{error}");
    }
}
