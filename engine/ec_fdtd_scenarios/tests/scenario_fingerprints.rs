//! Pins exactly what every built-in scenario bakes: grid size, `dt`, PML, PEC sheet cells, lumped
//! elements, sources, NTFF boxes, the probe count, and every edge R/C and face L read back from
//! the GPU (which covers ε, σ and μ after the bake). Refactors of how a scenario builds its scene
//! must leave these hashes unchanged; a change that is *meant* to alter a scenario re-runs with
//! `--nocapture` and updates `EXPECTED`.

use std::collections::BTreeSet;

use ec_fdtd_3d::{CircuitQuantity, PendingCircuit, SourceSpec};
use ec_fdtd_scenarios::ScenarioId;
use gpu_common::primitives::Axis3D;

/// FNV-1a over everything fed to it.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= x as u64;
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
        self.bytes(&[0xff]);
    }
}

fn fingerprint(id: ScenarioId) -> u64 {
    pollster::block_on(async {
        let ctx = gpu_common::tests::get_test_context().await;
        let built = id
            .default_config()
            .build_on_stream(ctx.stream(Some("scenario_fingerprint")))
            .unwrap_or_else(|e| panic!("{id:?}: {e}"));
        let sim = &built.sim;
        let mut h = Fnv::new();
        h.str(&format!(
            "{:?} {:?} {:?}",
            sim.size(),
            sim.dt().to_bits(),
            sim.pml()
        ));

        // PEC sheets by the cells they cover, so equal coverage hashes equal.
        let mut cells = BTreeSet::new();
        for sh in sim.pec_sheets() {
            for u in sh.u_range.clone() {
                for v in sh.v_range.clone() {
                    cells.insert((sh.normal as u8, sh.plane_index, u, v));
                }
            }
        }
        h.str(&format!("{cells:?}"));
        let mut lumped: Vec<String> = sim
            .lumped_elements()
            .iter()
            .map(|e| format!("{e:?}"))
            .collect();
        lumped.sort();
        h.str(&format!("{lumped:?}"));
        // Sources in order (scenarios index them); initial values are overwritten every step.
        for s in sim.source_specs() {
            h.str(&format!("{:?}", SourceSpec { value: 0.0, ..s }));
        }
        h.str(&format!(
            "{:?} {}",
            sim.ntff_probe_specs(),
            sim.num_probes()
        ));

        let circuit = PendingCircuit::start(sim).unwrap().wait().await.unwrap();
        for q in [
            CircuitQuantity::Resistance,
            CircuitQuantity::Capacitance,
            CircuitQuantity::Inductance,
        ] {
            for axis in Axis3D::ALL {
                for v in circuit.array(q, axis).iter() {
                    h.bytes(&v.to_bits().to_le_bytes());
                }
            }
        }
        h.0
    })
}

const EXPECTED: &[(ScenarioId, u64)] = &[
    (ScenarioId::Dipole, 0x476cc46009060af5),
    (ScenarioId::SingleEndedMicrostrip, 0x2c0c95b74be38322),
    (ScenarioId::DifferentialPair, 0x2ecbae4a0690d010),
    (ScenarioId::CpmlLineX, 0x56ecfd9ab4d25016),
    (ScenarioId::CpmlLineY, 0xacce6ee883f4c38e),
    (ScenarioId::CpmlLineZ, 0x42b81b3a5b15a7e0),
    (ScenarioId::Microstrip50OhmFr4, 0xd68dd271fd2cb1a2),
    (ScenarioId::Microstrip33OhmFr4, 0x97c011d5f38f029b),
    (ScenarioId::Microstrip80OhmFr4, 0x1b007f2160d5e3a5),
    (ScenarioId::MicrostripRogers50Ohm, 0xf0938a13e61f03d6),
    (ScenarioId::MicrostripAir, 0x0342bf3b531a2c2b),
    (ScenarioId::PecSheet50OhmFr4, 0xfcb8944e9eaca47a),
    (ScenarioId::PecSheet85OhmFr4, 0x464224f0411a0c92),
    (ScenarioId::DiffPair100OhmFr4, 0x3b04b82f513753fb),
    (ScenarioId::DiffPair85OhmTightFr4, 0xdc6ff3d1d2735d5f),
    (ScenarioId::DiffPair120OhmLooseFr4, 0xd4b4bad7e906d889),
    (ScenarioId::DiffPair100OhmOddMode, 0x3b04b82f513753fb),
    (ScenarioId::SteppedImpedanceSParams, 0xc94a3f318358da8a),
    (ScenarioId::LumpedLoad50Ohm, 0xff3f850381a1d5f4),
    (ScenarioId::LumpedLoad150Ohm, 0x0d36e7759dcd415b),
    (ScenarioId::LumpedLoadPecShort, 0x3138e60aedda9165),
    (ScenarioId::LumpedRcStep, 0xe8b3229e42b5f4a7),
    (ScenarioId::LumpedLcResonator, 0x4970e846d0346e43),
    (ScenarioId::PhasedArrayBroadside, 0xc0ecc0202928b348),
    (ScenarioId::PhasedArraySteered30, 0xc0ecc0202928b348),
    (ScenarioId::PhasedArrayEndFire, 0x015582df5d1fe13d),
    (ScenarioId::PhasedArrayBinomial, 0xc0ecc0202928b348),
    (ScenarioId::PhasedArrayGratingLobe, 0x01533aadd5277e47),
    (ScenarioId::PlanarArrayBroadside, 0xe2b2e6df08dd2dd9),
    (ScenarioId::PlanarArraySteered30x45, 0xe2b2e6df08dd2dd9),
    (ScenarioId::PatchAntenna10Ghz, 0xd12560a2c7fe182b),
    (ScenarioId::SlotAntenna10Ghz, 0x0bbacd9cd7c0f09b),
];

#[test]
fn every_scenario_bakes_what_it_did() {
    let mut failures = Vec::new();
    for id in ScenarioId::ALL {
        let got = fingerprint(id);
        println!("        (ScenarioId::{id:?}, {got:#018x}),");
        match EXPECTED.iter().find(|(e, _)| *e == id) {
            Some(&(_, want)) if want == got => {}
            Some(&(_, want)) => failures.push(format!("{id:?}: {got:#018x} != {want:#018x}")),
            None => failures.push(format!("{id:?}: no expected hash")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
