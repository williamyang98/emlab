//! What a part of a via's circuit is called, and how its value was worked out, for whoever looks at it. Also the field
//! across a trace, which a solve of a via doesn't keep.
//!
//! @design(via_25d_solver)

use electrostatic_2d::{RunningSolve2d, Solve2d};
use pcb_stackup::{LengthUnit, StackupLayerKind};
use via_design::{FeedEnd, ViaConfig};

use crate::{
    circuit::{ViaPart, ViaPartKind},
    results::{SolvedSlice2d, Via25dResults},
};

/// How the value of a [`ViaPart`] was worked out.
#[derive(Clone, Debug, PartialEq)]
pub struct PartWorking {
    /// What goes into it, each with its value.
    pub inputs: Vec<(String, String)>,
    /// How they make up the value.
    pub how: &'static str,
}

fn femtofarads(farads: f64) -> String {
    format!("{:.1} fF", farads * 1e15)
}

fn ohms(z_ohms: f64) -> String {
    format!("{z_ohms:.1} Ω")
}

fn picoseconds(seconds: f64) -> String {
    format!("{:.1} ps", seconds * 1e12)
}

impl ViaPart {
    /// Such as "Pad L0". Copper has the number of its row in the stackup, like the sizes of the via.
    pub fn title(&self, via: &ViaConfig) -> String {
        let layer = self.layer;
        let is_plane = via.stackup.layers.get(layer).is_some_and(|l| l.is_plane());
        match self.kind {
            ViaPartKind::Trace { end: FeedEnd::Entry, .. } => "In trace".to_owned(),
            ViaPartKind::Trace { end: FeedEnd::Exit, .. } => "Out trace".to_owned(),
            ViaPartKind::Pad { .. } if is_plane => format!("Plane L{layer}"),
            ViaPartKind::Pad { .. } => format!("Pad L{layer}"),
            ViaPartKind::Bend { .. } => format!("Bend L{layer}"),
            ViaPartKind::Barrel { .. } => format!("Barrel L{layer}"),
            ViaPartKind::Stub { .. } => format!("Stub L{layer}"),
            ViaPartKind::Coupling { .. } => format!("Coupling L{layer}"),
        }
    }

    /// Its impedance, capacitance or inductance, with the unit.
    pub fn value(&self) -> String {
        match self.kind {
            ViaPartKind::Trace { z0_ohms, .. } | ViaPartKind::Barrel { z0_ohms, .. } => ohms(z0_ohms),
            ViaPartKind::Pad { farads, .. } | ViaPartKind::Stub { farads, .. } | ViaPartKind::Coupling { farads } => {
                femtofarads(farads)
            }
            ViaPartKind::Bend { henries } => format!("{:.1} pH", henries * 1e12),
        }
    }

    /// The number in [`Self::value`], in SI units.
    fn number(&self) -> f64 {
        match self.kind {
            ViaPartKind::Trace { z0_ohms, .. } | ViaPartKind::Barrel { z0_ohms, .. } => z0_ohms,
            ViaPartKind::Pad { farads, .. }
            | ViaPartKind::Stub { farads, .. }
            | ViaPartKind::Coupling { farads } => farads,
            ViaPartKind::Bend { henries } => henries,
        }
    }

    /// How `after` differs from this part, such as "+3.1 fF". A line that only gets longer says by how much.
    pub fn change_to(&self, after: &Self, unit: LengthUnit) -> String {
        let change = after.number() - self.number();
        // Not "-0.0" for a little less
        let signed = |value: f64, unit: &str| match format!("{value:+.1}").as_str() {
            "+0.0" | "-0.0" => format!("0.0 {unit}"),
            number => format!("{number} {unit}").replace('-', "−"),
        };
        match self.kind {
            ViaPartKind::Trace { .. } | ViaPartKind::Barrel { .. } => {
                let longer_m = after.length_m - self.length_m;
                if change.abs() < 0.05 && longer_m.abs() > 1e-9 {
                    let sign = if longer_m > 0.0 { "+" } else { "−" };
                    return format!("{sign}{}", unit.format(longer_m.abs()));
                }
                signed(change, "Ω")
            }
            ViaPartKind::Bend { .. } => signed(change * 1e12, "pH"),
            _ => signed(change * 1e15, "fF"),
        }
    }
}

impl Via25dResults {
    /// [`crate::ViaNetworkModel::circuit`] of this via.
    pub fn circuit(&self) -> Vec<ViaPart> {
        self.network.circuit(&self.config.via)
    }

    /// The width of the trace at `end`, which the results are of.
    pub fn trace_width_m(&self, end: FeedEnd) -> f64 {
        match end {
            FeedEnd::Entry => self.entry_feed.width_m,
            FeedEnd::Exit => self.exit_feed.width_m,
        }
    }

    /// Whether a piece of barrel has less inductance than the field from above says. Then the signal is faster than the
    /// dielectric allows a plain line.
    fn returns_closer(&self, layer: usize, vp_m_s: f64) -> bool {
        let layer = self.config.via.stackup.layers.get(layer).map(|layer| &layer.kind);
        matches!(layer, Some(StackupLayerKind::Dielectric { epsilon_r, .. })
            if vp_m_s * f64::from(*epsilon_r).sqrt() > (1.0 + 1e-6) * rf_math::C0_SI)
    }

    /// How the value of `part` was worked out, which is one of [`Self::circuit`].
    pub fn working(&self, part: &ViaPart, unit: LengthUnit) -> PartWorking {
        let via = &self.config.via;
        let row = |name: &str, value: String| (name.to_owned(), value);
        let er_of = |vp_m_s: f64| (rf_math::C0_SI / vp_m_s).powi(2);
        let is_pair = via.is_differential();
        let line = |vp_m_s: f64| [
            row("Length", unit.format(part.length_m)),
            row("Delay", picoseconds(part.length_m / vp_m_s)),
        ];
        match &part.kind {
            &ViaPartKind::Trace { end, z0_ohms, vp_m_s } => {
                let mut inputs = vec![(
                    format!("Width {}", via.trace_width_symbol(end)),
                    unit.format(self.trace_width_m(end)),
                )];
                if let Some(gap_m) = via.trace_gap_at(end) {
                    inputs.push((format!("Gap {}", via.trace_gap_symbol(end)), unit.format(gap_m)));
                }
                inputs.push(row("Capacitance", format!("{:.1} fF/mm", 1e12 / (z0_ohms * vp_m_s))));
                inputs.push(row("Speed", format!("{:.1} mm/ns, ε_eff {:.2}", vp_m_s * 1e-6, er_of(vp_m_s))));
                inputs.extend(line(vp_m_s));
                PartWorking { inputs, how: "1 / (capacitance × speed), both from the field across the trace." }
            }
            &ViaPartKind::Pad { charge_f, barrel_f, .. } => PartWorking {
                inputs: vec![
                    row("All the charge", femtofarads(charge_f)),
                    row("Of a plain barrel", format!("−{}", femtofarads(barrel_f))),
                ],
                how: if is_pair {
                    "What the copper at the marked heights adds to the barrel. A pair has half of what one barrel has."
                } else {
                    "What the copper at the marked heights adds to the barrel, from its charge at 1 V."
                },
            },
            ViaPartKind::Bend { .. } => {
                let end = if part.layer == via.exit_layer { FeedEnd::Exit } else { FeedEnd::Entry };
                let inputs = self.network.bends[usize::from(end == FeedEnd::Exit)].map_or_else(Vec::new, |bend| {
                    vec![
                        row("Height h", unit.format(bend.height_m)),
                        row("Pad Dp", unit.format(2.0 * bend.pad_radius_m)),
                        row(
                            if via.has_slot_beside(end) { "Slot, as a round Da" } else { "Antipad Da" },
                            unit.format(2.0 * bend.antipad_radius_m),
                        ),
                    ]
                });
                PartWorking {
                    inputs,
                    how: if is_pair {
                        "µ₀ h / 4π × (1 + ln(Da / Dp)), for both sides. A formula, so it has no field."
                    } else {
                        "µ₀ h / 8π × (1 + ln(Da / Dp)). A formula, so it has no field."
                    },
                }
            }
            &ViaPartKind::Barrel { z0_ohms, vp_m_s, has_leak } if self.returns_closer(part.layer, vp_m_s) => {
                let mut inputs = vec![
                    row("Capacitance", format!("{:.1} fF/mm", 1e12 / (z0_ohms * vp_m_s))),
                    row("Inductance", format!("{:.1} pH/mm", 1e9 * z0_ohms / vp_m_s)),
                ];
                inputs.extend(line(vp_m_s));
                PartWorking {
                    inputs,
                    how: if has_leak {
                        "√(inductance / capacitance). The capacitance is from the field from above. The return vias are \
                         missing or far away, so the inductance is that of the wave that runs outwards between the two \
                         planes, in the middle of the band."
                    } else {
                        "√(inductance / capacitance). The capacitance is from the field from above. The current returns \
                         on the plane that the trace goes over, which is closer than the return vias."
                    },
                }
            }
            &ViaPartKind::Barrel { vp_m_s, has_leak, .. } => {
                let net = &self.network;
                let mut inputs = vec![
                    row("From above", format!("{} at εr {:.2}", ohms(net.core_z_ohms), net.core_er)),
                    row("This dielectric", format!("εr {:.2}", er_of(vp_m_s))),
                ];
                inputs.extend(line(vp_m_s));
                PartWorking {
                    inputs,
                    how: if has_leak {
                        "The field from above, scaled to this εr. Some of the signal leaks out between the two planes."
                    } else {
                        "The field from above, scaled to this εr."
                    },
                }
            }
            ViaPartKind::Stub { parts, .. } => {
                let of_part = |inner: &ViaPart| match inner.kind {
                    ViaPartKind::Barrel { z0_ohms, vp_m_s, .. } => inner.length_m / (z0_ohms * vp_m_s),
                    _ => inner.number(),
                };
                let mut inputs: Vec<_> =
                    parts.iter().map(|inner| (inner.title(via), femtofarads(of_part(inner)))).collect();
                inputs.push(row("Length", unit.format(part.length_m)));
                PartWorking { inputs, how: "The sum at low frequency. The model has each as a line or a capacitor." }
            }
            ViaPartKind::Coupling { .. } => {
                PartWorking { inputs: Vec::new(), how: "Between the two sides of the pair." }
            }
        }
    }
}

/// The field across a trace that is being solved. Dropping it stops it.
pub type RunningTraceField = RunningSolve2d<SolvedSlice2d>;

/// Prepares the field across the trace of `via` at `end`, which is `width_m` wide. Then `run` it, or `start` it in the
/// background. A trace with its plane above it is solved turned over, and the name says so.
pub fn trace_field(via: &ViaConfig, end: FeedEnd, width_m: f64) -> Result<Solve2d<SolvedSlice2d>, String> {
    let mut name = match end {
        FeedEnd::Entry => "In trace".to_owned(),
        FeedEnd::Exit => "Out trace".to_owned(),
    };
    if via.is_feed_turned_over(end) {
        name.push_str(" (turned over)");
    }
    let solve = via.feed_line_2d(end, width_m)?.prepare()?;
    Ok(solve.map(move |tem| {
        let tem = tem.cut;
        Ok(SolvedSlice2d { name, scene: tem.scene, discrete: tem.discrete, mesh: tem.mesh, solutions: tem.solutions })
    }))
}

#[cfg(test)]
mod tests {
    use via_design::ViaPreset;

    use super::*;
    use crate::{Via25dConfig, run_sync};

    /// What is shown adds up to the value that the circuit has.
    #[test]
    fn the_working_of_each_part_gives_its_value() {
        std::thread::scope(|scope| {
            for preset in ViaPreset::ALL {
                scope.spawn(move || check_working(preset));
            }
        });
    }

    fn check_working(preset: ViaPreset) {
        let results = run_sync(&Via25dConfig::from_preset(preset)).unwrap();
        let via = &results.config.via;
        let circuit = results.circuit();
        let mut titles: Vec<String> = circuit.iter().map(|part| part.title(via)).collect();
        for part in &circuit {
            let what = format!("{preset:?} {}", part.title(via));
            let working = results.working(part, LengthUnit::Mm);
            assert!(!working.inputs.is_empty(), "{what}");
            let number = |name: &str| -> f64 {
                let (_, text) = working.inputs.iter().find(|(n, _)| n.starts_with(name)).expect(name);
                text.replace('−', "-").split(' ').next().unwrap().parse().unwrap()
            };
            let value: f64 = part.value().split(' ').next().unwrap().parse().unwrap();
            let (got, error) = match &part.kind {
                ViaPartKind::Trace { .. } => (1e6 / (number("Capacitance") * number("Speed")), 0.2),
                ViaPartKind::Pad { farads, .. } if *farads == 0.0 => continue,
                ViaPartKind::Pad { .. } => (number("All") + number("Of a plain"), 0.16),
                ViaPartKind::Bend { .. } => {
                    let shape = 1.0 + (number("Antipad") / number("Pad")).max(1.0).ln();
                    let sides = if via.is_differential() { 2.0 } else { 1.0 };
                    // µ₀ / 8π is 50 pH per mm
                    (sides * 50.0 * number("Height") * shape, 0.6)
                }
                ViaPartKind::Barrel { .. } if working.inputs[0].0 == "Capacitance" => {
                    ((1e3 * number("Inductance") / number("Capacitance")).sqrt(), 0.11)
                }
                ViaPartKind::Barrel { vp_m_s, .. } => {
                    let er = (rf_math::C0_SI / vp_m_s).powi(2);
                    (number("From above") * (results.network.core_er / er).sqrt(), 0.11)
                }
                ViaPartKind::Stub { parts, .. } => {
                    let sum = working.inputs[..parts.len()].iter();
                    let sum = sum.map(|(_, text)| text.split(' ').next().unwrap().parse::<f64>().unwrap());
                    (sum.sum(), 0.05 * parts.len() as f64 + 0.1)
                }
                ViaPartKind::Coupling { .. } => unreachable!("2.5D leaves it out"),
            };
            assert!((got - value).abs() < error, "{what}: {got} from {working:?}, not {value}");
        }
        titles.sort();
        titles.dedup();
        assert_eq!(titles.len(), circuit.len(), "{preset:?}: each has a name of its own");
    }

    #[test]
    fn the_field_of_a_trace_is_the_one_that_its_impedance_is_from() {
        let results = run_sync(&Via25dConfig::from_preset(ViaPreset::FourLayer)).unwrap();
        let via = &results.config.via;
        let names = FeedEnd::ALL.map(|end| {
            let field = trace_field(via, end, results.trace_width_m(end)).unwrap().run().unwrap();
            let trace = field.scene.net_by_name("sig").unwrap();
            let (_, solution) = &field.solutions[0];
            // Charge at 1 V, per metre
            let farads_per_m = solution.conductor_charge(field.discrete.net_nodes(trace).iter().copied());
            let circuit = results.circuit();
            let part = if end == FeedEnd::Entry { circuit.first() } else { circuit.last() };
            let ViaPartKind::Trace { z0_ohms, vp_m_s, .. } = part.unwrap().kind else { panic!("{circuit:?}") };
            assert!((farads_per_m * z0_ohms * vp_m_s - 1.0).abs() < 1e-3, "{end:?}: {farads_per_m}");
            field.name
        });
        assert_eq!(names, ["In trace", "Out trace (turned over)"]);
    }

    #[test]
    fn a_change_says_what_changed() {
        let line = |z0_ohms: f64, length_m: f64| ViaPart {
            kind: ViaPartKind::Barrel { z0_ohms, vp_m_s: 1.4e8, has_leak: false },
            layer: 1,
            length_m,
            z_m: None,
        };
        let change = |after: ViaPart| line(70.0, 0.2e-3).change_to(&after, LengthUnit::Mm);
        assert_eq!(change(line(68.5, 0.2e-3)), "−1.5 Ω");
        assert_eq!(change(line(70.0, 0.22e-3)), "+0.020 mm");
        assert_eq!(change(line(69.99, 0.2e-3)), "0.0 Ω");
    }
}
