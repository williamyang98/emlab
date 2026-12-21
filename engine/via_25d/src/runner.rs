//! Solving a [`Via25dConfig`] synchronously (`run_sync`) or in the background (`prepare()?.start(...)`).
//!
//! Design overview: @design(via_25d_solver).

use std::f64::consts::PI;

use electrostatic_2d::{
    EPSILON_0, ProfiledSolveOutput, Solve2d, SolveJob, SolveOutput, TemResults2d,
};
use via_design::{FeedEnd, ViaConfig};

use crate::{
    Via25dConfig,
    cascade::{build_network_model, extract_side_excess_capacitances},
    results::{SolvedSlice2d, Via25dResults},
    slices::{mesh_side, mesh_top_antipad, mesh_top_core},
};

/// Estimates the equivalent coaxial return radius `r_cyl` for the axisymmetric side solve from
/// `via.coax_z0_2d()` (fast BEM) or falls back to `via.return_vias.radius_m`.
fn initial_return_cyl_r(via: &ViaConfig) -> f64 {
    if let Some(Ok(z_bem)) = via.coax_z0_2d() {
        let er = f64::from(via.core_er());
        // Single-ended: Z0 = (eta0 / (2*pi*sqrt(er))) * ln(r_eq / r_b)
        // Differential: Z_odd = Z_diff / 2
        let z_single = if via.is_differential() {
            0.5 * z_bem
        } else {
            z_bem
        };
        let c_per_m = er.sqrt() / (rf_math::C0_SI * z_single);
        let ln_r = (2.0 * PI * EPSILON_0 * er / c_per_m).clamp(0.1, 4.0);
        let r_eq = via.barrel_radius_m * ln_r.exp();
        if r_eq.is_finite() && r_eq > via.barrel_radius_m {
            return r_eq;
        }
    }
    via.return_vias.radius_m
}

/// Honest physics caveats where the v1 2.5D cascaded model can diverge from full 3D FDTD.
fn build_caveats(via: &ViaConfig) -> Vec<String> {
    let mut caveats = Vec::new();
    let n_planes = via
        .stackup
        .layers
        .iter()
        .filter(|l| l.is_plane())
        .count();
    let n_ret = via.return_via_positions_rel().len();
    if n_planes == 0 {
        caveats.push(
            "2-layer board without internal ground planes: return current loops through the \
             coplanar pour and return vias; verify full 3D coupling in Via 3D."
                .to_owned(),
        );
    } else if n_ret <= 2 {
        caveats.push(format!(
            "Only {n_ret} return via(s): radial parallel-plate radiation is modelled (open-plane \
             Z_pp), but finite board-edge cavity resonances are omitted; verify in Via 3D."
        ));
    }
    if via.f_max_hz > via.core_cutoff_hz() && via.core_cutoff_hz().is_finite() {
        caveats.push(format!(
            "f_max ({:.1} GHz) exceeds the core parallel-plate cutoff ({:.1} GHz); above cutoff, \
             plane cavity modes dominate in 3D.",
            via.f_max_hz * 1e-9,
            via.core_cutoff_hz() * 1e-9
        ));
    }
    caveats
}

impl Via25dConfig {
    /// Meshes the 2D electrostatic cross-sections (Top Core, Side Axisymmetric, and optional Top
    /// Antipad) and returns a composable [`Solve2d`] that can be run synchronously or on background
    /// worker threads.
    pub fn prepare(&self) -> Result<Solve2d<Via25dResults>, String> {
        self.validate()?;
        let via = &self.via;

        // Solve (or hit cache for) the 2D entry and exit feed lines.
        let entry_feed = via.solve_feed_2d(FeedEnd::Entry)?;
        let exit_feed = via.solve_feed_2d(FeedEnd::Exit)?;

        // Mesh Top Core (X-Y)
        let (top_scene, top_discrete, top_mesh) = mesh_top_core(self)?;
        let top_gnd = top_scene
            .net_by_name("gnd")
            .ok_or("top core scene missing 'gnd'")?;
        let (top_excitations, top_labels) = if via.is_differential() {
            let p = top_scene
                .net_by_name("sig_p")
                .ok_or("top core scene missing 'sig_p'")?;
            let n = top_scene
                .net_by_name("sig_n")
                .ok_or("top core scene missing 'sig_n'")?;
            (
                vec![vec![(p, 0.5), (n, -0.5)], vec![(p, 1.0), (n, 1.0)]],
                vec!["Differential (+0.5 V / -0.5 V)", "Common (+1 V / +1 V)"],
            )
        } else {
            let s = top_scene
                .net_by_name("sig")
                .ok_or("top core scene missing 'sig'")?;
            (vec![vec![(s, 1.0)]], vec!["Signal (+1 V)"])
        };

        // Mesh Side Axisymmetric (R-Z)
        let r_cyl = initial_return_cyl_r(via);
        let (side_scene, side_discrete, side_mesh, side_geom) = mesh_side(self, r_cyl)?;
        let side_via = side_scene
            .net_by_name("via")
            .ok_or("side scene missing 'via'")?;

        let mut jobs = vec![
            SolveJob::SolveTem {
                scene: top_discrete.clone(),
                reference: top_gnd,
                field_excitations: top_excitations,
            },
            SolveJob::SolveNets {
                scene: side_discrete.clone(),
                excitations: vec![vec![(side_via, 1.0)]],
            },
        ];

        // Optional Top Antipad (X-Y) slice when the drill crosses a ground plane
        let antipad_meshed = if via.has_antipad() {
            let (ap_scene, ap_discrete, ap_mesh) = mesh_top_antipad(self)?;
            let ap_gnd = ap_scene
                .net_by_name("gnd")
                .ok_or("antipad scene missing 'gnd'")?;
            let ap_excitations = if via.is_differential() {
                let p = ap_scene.net_by_name("sig_p").ok_or("missing 'sig_p'")?;
                let n = ap_scene.net_by_name("sig_n").ok_or("missing 'sig_n'")?;
                vec![vec![(p, 0.5), (n, -0.5)], vec![(p, 1.0), (n, 1.0)]]
            } else {
                let s = ap_scene.net_by_name("sig").ok_or("missing 'sig'")?;
                vec![vec![(s, 1.0)]]
            };
            jobs.push(SolveJob::SolveTem {
                scene: ap_discrete.clone(),
                reference: ap_gnd,
                field_excitations: ap_excitations,
            });
            Some((ap_scene, ap_discrete, ap_mesh))
        } else {
            None
        };

        let config = self.clone();
        Ok(Solve2d::new(jobs, move |outputs| {
            let mut profiles = Vec::with_capacity(outputs.len());
            let mut iter = outputs.into_iter();

            // 1. Top Core TEM
            let ProfiledSolveOutput {
                output: top_out,
                profile: top_prof,
            } = iter.next().ok_or("missing top core output")?;
            profiles.push(top_prof.clone());
            let SolveOutput::Tem {
                tem: top_tem,
                solutions: top_sols,
            } = top_out
            else {
                return Err("expected TEM output for top core slice".to_owned());
            };
            let top_fields = if top_tem.is_grounded() {
                top_sols.len()
            } else {
                1
            };
            let top_named: Vec<(String, _)> = top_labels
                .iter()
                .map(|&s| s.to_owned())
                .zip(top_sols)
                .take(top_fields)
                .collect();
            let top_core_tem = TemResults2d {
                scene: top_scene.clone(),
                discrete: top_discrete.clone(),
                mesh: top_mesh.clone(),
                tem: top_tem,
                solutions: top_named.clone(),
                profile: top_prof,
            };

            // 2. Side Axisymmetric
            let ProfiledSolveOutput {
                output: side_out,
                profile: side_prof,
            } = iter.next().ok_or("missing side slice output")?;
            profiles.push(side_prof);
            let SolveOutput::Solutions(mut side_sols) = side_out else {
                return Err("expected Solutions output for side slice".to_owned());
            };
            let side_sol = side_sols
                .pop()
                .ok_or("side slice returned no field solution")?;

            // 3. Optional Top Antipad TEM
            let top_antipad_tem = if let Some((ap_scene, ap_discrete, ap_mesh)) = antipad_meshed {
                let ProfiledSolveOutput {
                    output: ap_out,
                    profile: ap_prof,
                } = iter.next().ok_or("missing antipad output")?;
                profiles.push(ap_prof.clone());
                let SolveOutput::Tem {
                    tem: ap_tem,
                    solutions: ap_sols,
                } = ap_out
                else {
                    return Err("expected TEM output for antipad slice".to_owned());
                };
                let ap_fields = if ap_tem.is_grounded() {
                    ap_sols.len()
                } else {
                    1
                };
                let ap_named: Vec<(String, _)> = top_labels
                    .iter()
                    .map(|&s| s.to_owned())
                    .zip(ap_sols)
                    .take(ap_fields)
                    .collect();
                Some(TemResults2d {
                    scene: ap_scene,
                    discrete: ap_discrete,
                    mesh: ap_mesh,
                    tem: ap_tem,
                    solutions: ap_named,
                    profile: ap_prof,
                })
            } else {
                None
            };

            let modes = top_core_tem.modes();
            let core_mode = if config.via.is_differential() {
                modes.differential()
            } else {
                modes.single
            }
            .ok_or("top core TEM solve produced no driven mode")?;
            let core_z_ohms = core_mode.z0_ohms;
            let core_er = f64::from(config.via.core_er());

            let total_side_capacitance_f =
                side_sol.conductor_charge(side_discrete.net_nodes(side_via).iter().copied());
            let excess_caps = extract_side_excess_capacitances(
                &config.via,
                &side_geom,
                &side_discrete,
                &side_sol,
                side_via,
            );

            let network = build_network_model(
                &config.via,
                &side_geom,
                entry_feed,
                exit_feed,
                core_z_ohms,
                core_er,
                &excess_caps,
            )?;

            let (port_voltages, tdr, sparams, via_impedance) = network.synthesize(&config.via)?;
            let caveats = build_caveats(&config.via);

            let mut slices = vec![
                SolvedSlice2d {
                    name: "Via Side (R–Z)".to_owned(),
                    scene: side_scene,
                    discrete: side_discrete,
                    mesh: side_mesh,
                    solutions: vec![("Via (+1 V)".to_owned(), side_sol)],
                },
                SolvedSlice2d {
                    name: "Via Core Top (X–Y)".to_owned(),
                    scene: top_scene,
                    discrete: top_discrete,
                    mesh: top_mesh,
                    solutions: top_named,
                },
            ];
            if let Some(ap) = &top_antipad_tem {
                slices.push(SolvedSlice2d {
                    name: "Plane Antipad Top (X–Y)".to_owned(),
                    scene: ap.scene.clone(),
                    discrete: ap.discrete.clone(),
                    mesh: ap.mesh.clone(),
                    solutions: ap.solutions.clone(),
                });
            }

            Ok(Via25dResults {
                config,
                network,
                port_voltages,
                tdr,
                via_impedance,
                sparams,
                entry_feed,
                exit_feed,
                top_core_tem,
                top_antipad_tem,
                total_side_capacitance_f,
                slices,
                caveats,
                profiles,
            })
        }))
    }
}

/// Meshes and solves a 2.5D via synchronously on the current thread.
pub fn run_sync(config: &Via25dConfig) -> Result<Via25dResults, String> {
    config.prepare()?.run()
}
