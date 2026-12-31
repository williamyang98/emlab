//! Simulates the traces again whose 3D curves are saved, and compares the two, or saves the new curves if `SAVE_3D` is
//! set: see [`board_scenarios::traces`].

use board_scenarios::traces::{Fingerprint, SavedCurve, TraceCase};
use gpu_common::tests::get_test_context;

async fn simulate_again(case: TraceCase) {
    let built = case.build().unwrap();
    let scene = built.scene().unwrap();
    let context = get_test_context().await;
    let tdr = scene.simulation(&context).unwrap().run().await.unwrap().tdr;
    let mut z_ohms = Vec::new();
    for (time_s, z) in tdr.samples() {
        if time_s * 1e12 >= z_ohms.len() as f64 * SavedCurve::STEP_PS {
            z_ohms.push((z * 100.0).round() / 100.0);
        }
    }
    if std::env::var_os("SAVE_3D").is_some() {
        let saved = SavedCurve {
            config: format!("{:?}", built.config),
            range_mm: built.setup.config.range_m.map(|range| range.map(|m| m * 1e3)),
            port_ohms: built.setup.port_ohms,
            fingerprint: Fingerprint::new(&scene),
            step_ps: SavedCurve::STEP_PS,
            z_ohms,
        };
        std::fs::write(case.file(), serde_json::to_string(&saved).unwrap() + "\n").unwrap();
        return;
    }
    let saved = case.saved().unwrap();
    for (i, (now, old)) in z_ohms.iter().zip(&saved.z_ohms).enumerate() {
        assert!((now / old - 1.0).abs() < 0.01, "'{}' at {i} ps: {now} was {old}", case.name());
    }
}

macro_rules! simulate_again {
    ($($test:ident: $case:ident;)*) => {$(
        #[pollster::test]
        #[ignore = "slow: up to 5 minutes"]
        async fn $test() {
            simulate_again(TraceCase::$case).await;
        }
    )*};
}

simulate_again! {
    gpu_line: Line;
    gpu_plane_gap: PlaneGap;
    gpu_gap_with_vias: GapWithVias;
    gpu_pair_over_gap: PairOverGap;
    gpu_open_stub: OpenStub;
    gpu_usb: Usb;
    gpu_usb_as_built: UsbAsBuilt;
    gpu_ethernet: Ethernet;
    gpu_ethernet_as_built: EthernetAsBuilt;
    gpu_supply_via: SupplyVia;
    gpu_short_branch: ShortBranch;
    gpu_branch_via: BranchVia;
}
