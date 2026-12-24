//! Wave 2 Exterior-GENERIC Dirac port resolution, bilateral momentum & 2nd-law thermal execution,
//! O(1) Flicks multirate stepping, and ETG spectral-diversity island partitioning for
//! [`CoupledMultiphysicsWorld`].

use std::sync::Arc;

use super::{
    add3, dot3, len3, mul3, sub3, AcousticCavityStepMetrics, CoupledMultiphysicsWorld,
    CouplingStepReport, DynamicSolid,
};

/// Resolved domain reference targeting any box inside [`CoupledMultiphysicsWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiracDomainRef {
    RigidBody(usize),
    Articulation(usize),
    Mpm(usize),
    Fluid(usize),
    Cloth(usize),
    TetFem(usize),
    Rod(usize),
    Fracture(usize),
    ChipField(usize),
    AcousticCavity(usize),
    AcousticBody(usize),
    AnalogCircuit(usize),
}

/// Resolved bidirectional Dirac coupling port bridging two named domains in
/// [`CoupledMultiphysicsWorld`] across Mechanical, FluidStructure, ElectroThermoElastic, or
/// VibroAcoustic (`MultirateDiracPort` + passivity clamp) boundaries.
#[derive(Clone, Debug)]
pub struct ResolvedDiracPort {
    pub id: String,
    pub domain_a: DiracDomainRef,
    pub domain_b: DiracDomainRef,
    pub kind: kerf_model::world::DiracCouplingKind,
    pub z0_impedance: f64,
    pub multirate_substeps: Option<u32>,
    pub multirate_port: Option<crate::acoustics::MultirateDiracPort>,
}

impl CoupledMultiphysicsWorld {
    pub fn find_chip(&self, id: &str) -> Option<usize> {
        self.chip_fields.iter().position(|d| d.id == id)
    }

    pub fn find_acoustic_cavity(&self, id: &str) -> Option<usize> {
        self.acoustic_cavities.iter().position(|d| d.id == id)
    }

    pub fn find_acoustic_body(&self, id: &str) -> Option<usize> {
        self.acoustic_bodies.iter().position(|d| d.id == id)
    }

    pub fn find_analog_circuit(&self, id: &str) -> Option<usize> {
        self.analog_circuits.iter().position(|d| d.id == id)
    }

    /// Resolve any declared domain ID across all 12 physical domain families.
    pub fn resolve_domain_ref(&self, id: &str) -> Option<DiracDomainRef> {
        self.find_rigid_body(id)
            .map(DiracDomainRef::RigidBody)
            .or_else(|| self.find_articulation(id).map(DiracDomainRef::Articulation))
            .or_else(|| self.find_mpm(id).map(DiracDomainRef::Mpm))
            .or_else(|| self.find_fluid(id).map(DiracDomainRef::Fluid))
            .or_else(|| self.find_cloth(id).map(DiracDomainRef::Cloth))
            .or_else(|| self.find_tet(id).map(DiracDomainRef::TetFem))
            .or_else(|| self.find_rod(id).map(DiracDomainRef::Rod))
            .or_else(|| self.find_fracture(id).map(DiracDomainRef::Fracture))
            .or_else(|| self.find_chip(id).map(DiracDomainRef::ChipField))
            .or_else(|| {
                self.find_acoustic_cavity(id)
                    .map(DiracDomainRef::AcousticCavity)
            })
            .or_else(|| {
                self.find_acoustic_body(id)
                    .map(DiracDomainRef::AcousticBody)
            })
            .or_else(|| {
                self.find_analog_circuit(id)
                    .map(DiracDomainRef::AnalogCircuit)
            })
    }

    /// Configure the integer Flicks multirate clock strata and rebuild [`Self::scheduler`].
    pub fn set_clock_strata(
        &mut self,
        strata: kerf_model::world::MultirateClockStrata,
    ) -> Result<(), String> {
        let sched = crate::acoustics::FlicksMultirateScheduler::from_strata(strata)?;
        self.clock_strata = strata;
        self.scheduler = sched;
        Ok(())
    }

    /// Resolve and attach a declarative [`kerf_model::world::DiracPortDecl`] by endpoint IDs.
    ///
    /// Returns an explicit error if either `endpoint_a` or `endpoint_b` does not match a known domain.
    pub fn attach_dirac_port(
        &mut self,
        decl: &kerf_model::world::DiracPortDecl,
    ) -> Result<usize, String> {
        let domain_a = self.resolve_domain_ref(&decl.endpoint_a).ok_or_else(|| {
            format!(
                "Dirac port `{}` references unknown endpoint_a `{}`",
                decl.id, decl.endpoint_a
            )
        })?;
        let domain_b = self.resolve_domain_ref(&decl.endpoint_b).ok_or_else(|| {
            format!(
                "Dirac port `{}` references unknown endpoint_b `{}`",
                decl.id, decl.endpoint_b
            )
        })?;
        if !(decl.z0_impedance.is_finite() && decl.z0_impedance > 0.0) {
            return Err(format!(
                "Dirac port `{}` requires finite z0_impedance > 0, got {}",
                decl.id, decl.z0_impedance
            ));
        }
        let multirate_port = if decl.kind == kerf_model::world::DiracCouplingKind::VibroAcoustic {
            let mut net = crate::acoustics::AtomicNetwork::new(2, 1);
            // Derive actual modal frequencies & damping from the coupled 3D DEC AcousticCavity or
            // 5-Atom AcousticBody rather than fabricating a hardcoded dummy resonator.
            let mut omega = Vec::new();
            let mut sigma = Vec::new();
            for end in [domain_a, domain_b] {
                match end {
                    DiracDomainRef::AcousticCavity(ci) => {
                        if let Some(cav) = self.acoustic_cavities.get(ci) {
                            for (mi, &hz) in
                                cav.domain.modal_data.freqs_hz.iter().take(8).enumerate()
                            {
                                if hz.is_finite() && hz > 10.0 {
                                    omega.push(2.0 * std::f64::consts::PI * hz);
                                    let d = cav
                                        .domain
                                        .modal_data
                                        .sigma
                                        .get(mi)
                                        .copied()
                                        .unwrap_or(6.0 + 2.0 * mi as f64);
                                    sigma.push(d.max(0.5));
                                }
                            }
                        }
                    }
                    DiracDomainRef::AcousticBody(bi) => {
                        if let Some(ab) = self.acoustic_bodies.get(bi) {
                            for m in &ab.domain.graph.net.modals {
                                for (&w, &s) in m.omega.iter().zip(&m.sigma).take(8) {
                                    if w.is_finite() && w > 10.0 {
                                        omega.push(w);
                                        sigma.push(s.max(0.5));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if !omega.is_empty() {
                    break;
                }
            }
            if omega.is_empty() {
                // Physical mass-impedance fundamental estimate f0 ~ sqrt(z0 / (2*pi*m)) when
                // coupling a pure solid domain without a precompiled modal cavity.
                let (_, _, ma) = self.domain_kinematics(domain_a);
                let (_, _, mb) = self.domain_kinematics(domain_b);
                let m_eff = ((ma * mb) / (ma + mb).max(1e-3)).clamp(0.05, 100.0);
                let f0 = ((decl.z0_impedance / m_eff).sqrt() * 25.0).clamp(60.0, 2000.0);
                for k in 1..=4 {
                    omega.push(2.0 * std::f64::consts::PI * f0 * (k as f64).powf(1.35));
                    sigma.push(4.0 + 3.5 * k as f64);
                }
            }
            let n_modes = omega.len();
            let weights: Vec<f64> = (0..n_modes)
                .map(|i| 1.0 / (1.0 + 0.35 * i as f64))
                .collect();
            let modal = crate::acoustics::ModalField::new(
                omega,
                sigma,
                Vec::new(),
                vec![(crate::acoustics::Port::grounded(1), weights.clone())],
                weights,
            );
            net.add_modal(modal);
            net.add_port_law(crate::acoustics::PortLaw::new(
                crate::acoustics::Port::grounded(1),
                crate::acoustics::PortLawKind::LinearConductance {
                    g: (1.0 / decl.z0_impedance).clamp(1e-4, 1e2),
                },
                1,
            ));
            let acoustic_hz = self.clock_strata.acoustic_hz.max(1000);
            let macro_hz = self.clock_strata.macro_hz.max(10);
            let clock = if let Some(n_sub) = decl.multirate_substeps.filter(|&n| n > 0) {
                let dt_micro_f =
                    (kerf_model::time::FLICKS_PER_SECOND / i64::from(acoustic_hz)).max(1);
                crate::acoustics::MultirateClock {
                    dt_macro: kerf_model::Time::from_flicks(dt_micro_f * i64::from(n_sub)),
                    dt_micro: kerf_model::Time::from_flicks(dt_micro_f),
                    n_sub: n_sub as usize,
                    macro_steps: 0,
                    current_time: kerf_model::Time::ZERO,
                }
            } else {
                crate::acoustics::MultirateClock::from_rates(macro_hz, acoustic_hz)
                    .unwrap_or_else(|_| crate::acoustics::MultirateClock::mech_240_audio_48k())
            };
            let macro_ref = match (domain_a, domain_b) {
                (m, DiracDomainRef::AcousticCavity(_)) => m,
                (DiracDomainRef::AcousticCavity(_), m) => m,
                (m, _) => m,
            };
            let macro_mass = self.domain_kinematics(macro_ref).2.clamp(1e-3, 1e4);
            let k_couple = (decl.z0_impedance * decl.z0_impedance).clamp(1.0, 1e5);
            let c_couple = (0.05 * decl.z0_impedance).clamp(1e-4, 50.0);
            Some(crate::acoustics::MultirateDiracPort::attach_with_clock(
                net, 1, macro_mass, k_couple, c_couple, clock,
            )?)
        } else {
            None
        };
        let idx = self.dirac_ports.len();
        self.dirac_ports.push(ResolvedDiracPort {
            id: decl.id.clone(),
            domain_a,
            domain_b,
            kind: decl.kind,
            z0_impedance: decl.z0_impedance,
            multirate_substeps: decl.multirate_substeps,
            multirate_port,
        });
        Ok(idx)
    }

    /// Build the pure `ZeroModel` ETG spectral-diversity island partition plan and per-island
    /// deflation rank allocation across all active domains & Dirac ports (Open Problem #903).
    pub fn etg_plan(&self) -> (crate::accel::EtgPartitionPlan, Vec<usize>) {
        let mut sigs = Vec::new();
        let mut ref_to_idx: std::collections::HashMap<DiracDomainRef, usize> =
            std::collections::HashMap::new();
        let macro_hz = f64::from(self.clock_strata.macro_hz.max(1));
        let acoustic_hz = f64::from(self.clock_strata.acoustic_hz.max(1));
        let micro_hz = f64::from(self.clock_strata.micro_hz.unwrap_or(960_000).max(1));
        let mut push_sig =
            |r: DiracDomainRef, id: String, wmin: f64, wmax: f64, z0: f64, clk: f64, nr: usize| {
                let i = sigs.len();
                ref_to_idx.insert(r, i);
                sigs.push(crate::accel::DomainSpectralSignature {
                    id,
                    omega_min: wmin,
                    omega_max: wmax,
                    z0,
                    clock_hz: clk,
                    null_rank: nr,
                });
            };
        for (i, b) in self.rigid_bodies.iter().enumerate() {
            let id = self
                .rigid_body_ids
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("rigid_{i}"));
            let m = if b.is_dynamic() {
                1.0 / b.inv_mass
            } else {
                1e4
            };
            push_sig(
                DiracDomainRef::RigidBody(i),
                id,
                1.0,
                200.0,
                m.sqrt(),
                macro_hz,
                6,
            );
        }
        for (i, d) in self.articulations.iter().enumerate() {
            push_sig(
                DiracDomainRef::Articulation(i),
                d.id.clone(),
                2.0,
                400.0,
                15.0,
                macro_hz,
                6,
            );
        }
        for (i, d) in self.cloths.iter().enumerate() {
            push_sig(
                DiracDomainRef::Cloth(i),
                d.id.clone(),
                5.0,
                300.0,
                2.0,
                macro_hz,
                6,
            );
        }
        for (i, d) in self.tet_bodies.iter().enumerate() {
            let wmax = d.domain.0.youngs_modulus.sqrt().clamp(50.0, 5e4);
            push_sig(
                DiracDomainRef::TetFem(i),
                d.id.clone(),
                5.0,
                wmax,
                25.0,
                macro_hz,
                6,
            );
        }
        for (i, d) in self.rods.iter().enumerate() {
            push_sig(
                DiracDomainRef::Rod(i),
                d.id.clone(),
                5.0,
                500.0,
                5.0,
                macro_hz,
                6,
            );
        }
        for (i, d) in self.fractures.iter().enumerate() {
            push_sig(
                DiracDomainRef::Fracture(i),
                d.id.clone(),
                2.0,
                600.0,
                40.0,
                macro_hz,
                6,
            );
        }
        for (i, d) in self.mpms.iter().enumerate() {
            push_sig(
                DiracDomainRef::Mpm(i),
                d.id.clone(),
                1.0,
                800.0,
                30.0,
                macro_hz,
                3,
            );
        }
        for (i, d) in self.fluids.iter().enumerate() {
            push_sig(
                DiracDomainRef::Fluid(i),
                d.id.clone(),
                0.5,
                400.0,
                10.0,
                macro_hz,
                1,
            );
        }
        for (i, d) in self.acoustic_cavities.iter().enumerate() {
            let z0 = d.domain.air_density * d.domain.speed_of_sound;
            let f0 = d
                .domain
                .modal_data
                .freqs_hz
                .first()
                .copied()
                .unwrap_or(60.0);
            push_sig(
                DiracDomainRef::AcousticCavity(i),
                d.id.clone(),
                2.0 * std::f64::consts::PI * f0,
                2.0 * std::f64::consts::PI * 0.45 * acoustic_hz,
                z0,
                acoustic_hz,
                1,
            );
        }
        for (i, d) in self.chip_fields.iter().enumerate() {
            let z0 = (d.domain.config.permeability_h_m / d.domain.config.permittivity_f_m).sqrt();
            push_sig(
                DiracDomainRef::ChipField(i),
                d.id.clone(),
                1.0e4,
                1.0e7,
                z0,
                micro_hz,
                1,
            );
        }
        for (i, d) in self.acoustic_bodies.iter().enumerate() {
            push_sig(
                DiracDomainRef::AcousticBody(i),
                d.id.clone(),
                2.0 * std::f64::consts::PI * 50.0,
                2.0 * std::f64::consts::PI * 0.45 * acoustic_hz,
                d.domain.z0_impedance,
                acoustic_hz,
                1,
            );
        }
        for (i, d) in self.analog_circuits.iter().enumerate() {
            push_sig(
                DiracDomainRef::AnalogCircuit(i),
                d.id.clone(),
                2.0 * std::f64::consts::PI * 20.0,
                2.0 * std::f64::consts::PI * 0.45 * acoustic_hz,
                d.domain.z0_impedance,
                acoustic_hz,
                1,
            );
        }
        let mut edges = Vec::with_capacity(self.dirac_ports.len());
        for p in &self.dirac_ports {
            if let (Some(&a), Some(&b)) = (ref_to_idx.get(&p.domain_a), ref_to_idx.get(&p.domain_b))
            {
                edges.push(crate::accel::CouplingHyperedge {
                    domain_a: a,
                    domain_b: b,
                    coupling_strength: p.z0_impedance.clamp(1e-4, 1e4),
                    is_causal_delay: p.kind == kerf_model::world::DiracCouplingKind::VibroAcoustic,
                });
            }
        }
        let partitioner = crate::accel::EtgIslandPartitioner::default();
        let plan = partitioner.partition(&sigs, &edges);
        let budget = (sigs.len() * 8).max(16);
        let ranks = partitioner.allocate_deflation_ranks(&plan, &sigs, budget);
        (plan, ranks)
    }

    pub(super) fn domain_kinematics(&self, r: DiracDomainRef) -> ([f64; 3], [f64; 3], f64) {
        match r {
            DiracDomainRef::RigidBody(i) => {
                self.rigid_bodies
                    .get(i)
                    .map_or(([0.0; 3], [0.0; 3], 1.0), |b| {
                        (
                            b.pose.trans,
                            b.twist.v,
                            if b.is_dynamic() {
                                1.0 / b.inv_mass
                            } else {
                                1e6
                            },
                        )
                    })
            }
            DiracDomainRef::Articulation(i) => {
                self.articulations
                    .get(i)
                    .map_or(([0.0; 3], [0.0; 3], 1.0), |a| {
                        let p = a
                            .domain
                            .link_poses()
                            .last()
                            .map_or(a.domain.base_pose.trans, |x| x.trans);
                        let v = a.domain.link_twists().last().map_or([0.0; 3], |t| t.v);
                        let m = a
                            .domain
                            .skeleton
                            .joints
                            .last()
                            .map_or(1.0, |j| j.inertia.mass.max(1e-3));
                        (p, v, m)
                    })
            }
            DiracDomainRef::Cloth(i) => self.cloths.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |c| {
                let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                let areas = c.domain.spec.operator().mass();
                let rho = c.domain.spec.area_density.max(1e-6);
                for (k, (&pi, &vi)) in c
                    .domain
                    .state
                    .positions
                    .iter()
                    .zip(&c.domain.state.velocities)
                    .enumerate()
                {
                    if !c.domain.spec.pinned.get(k).copied().unwrap_or(false) {
                        let mk = (rho * areas.get(k).copied().unwrap_or(0.0)).max(1e-6);
                        p = add3(p, mul3(pi, mk));
                        v = add3(v, mul3(vi, mk));
                        mass += mk;
                    }
                }
                let inv = 1.0 / mass.max(1e-6);
                (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
            }),
            DiracDomainRef::TetFem(i) => {
                self.tet_bodies
                    .get(i)
                    .map_or(([0.0; 3], [0.0; 3], 1.0), |t| {
                        let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                        let vols = t.domain.0.nodal_volumes();
                        let rho = t.domain.0.density.max(1e-6);
                        for (k, (&pi, &vi)) in t
                            .domain
                            .1
                            .positions
                            .iter()
                            .zip(&t.domain.1.velocities)
                            .enumerate()
                        {
                            if !t.domain.0.pinned.get(k).copied().unwrap_or(false) {
                                let mk = (rho * vols.get(k).copied().unwrap_or(0.0)).max(1e-6);
                                p = add3(p, mul3(pi, mk));
                                v = add3(v, mul3(vi, mk));
                                mass += mk;
                            }
                        }
                        let inv = 1.0 / mass.max(1e-6);
                        (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
                    })
            }
            DiracDomainRef::Rod(i) => self.rods.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |rd| {
                let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                for ((&pi, &vi), &wi) in rd
                    .domain
                    .positions
                    .iter()
                    .zip(&rd.domain.velocities)
                    .zip(&rd.domain.inv_masses)
                {
                    if wi > 0.0 {
                        let mk = 1.0 / wi;
                        p = add3(p, mul3(pi, mk));
                        v = add3(v, mul3(vi, mk));
                        mass += mk;
                    }
                }
                let inv = 1.0 / mass.max(1e-6);
                (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
            }),
            DiracDomainRef::Fracture(i) => {
                self.fractures
                    .get(i)
                    .map_or(([0.0; 3], [0.0; 3], 1.0), |fw| {
                        let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                        for pc in &fw.domain.pieces {
                            if pc.inv_mass > 0.0 {
                                let mk = 1.0 / pc.inv_mass;
                                p = add3(p, mul3(pc.pose.trans, mk));
                                v = add3(v, mul3(pc.vel, mk));
                                mass += mk;
                            }
                        }
                        let inv = 1.0 / mass.max(1e-6);
                        (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
                    })
            }
            DiracDomainRef::Mpm(i) => self.mpms.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |m| {
                let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                for pt in m.domain.particles() {
                    p = add3(p, mul3(pt.pos, pt.mass));
                    v = add3(v, mul3(pt.vel, pt.mass));
                    mass += pt.mass;
                }
                let inv = 1.0 / mass.max(1e-6);
                (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
            }),
            DiracDomainRef::Fluid(i) => {
                self.fluids.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |fl| {
                    let c = &fl.domain.grid.cfg;
                    let center = [
                        f64::from(c.origin[0]) + 0.5 * c.dims[0] as f64 * f64::from(c.voxel_size),
                        f64::from(c.origin[1]) + 0.5 * c.dims[1] as f64 * f64::from(c.voxel_size),
                        f64::from(c.origin[2]) + 0.5 * c.dims[2] as f64 * f64::from(c.voxel_size),
                    ];
                    let (v, mass) = fl.domain.grid.mean_velocity_and_mass();
                    (center, v, mass)
                })
            }
            DiracDomainRef::ChipField(i) => self
                .chip_fields
                .get(i)
                .map_or(([0.0; 3], [0.0; 3], 1.0), |ch| {
                    (ch.domain.config.origin, [0.0; 3], 1.0)
                }),
            DiracDomainRef::AcousticCavity(i) => self
                .acoustic_cavities
                .get(i)
                .map_or(([0.0; 3], [0.0; 3], 1.0), |ac| {
                    (ac.domain.default_mic_pos, [0.0; 3], 1.0)
                }),
            DiracDomainRef::AcousticBody(i) => self
                .acoustic_bodies
                .get(i)
                .map_or(([0.0; 3], [0.0; 3], 1.0), |ab| {
                    (ab.domain.pose.trans, [0.0, ab.domain.last_rms, 0.0], 1.0)
                }),
            DiracDomainRef::AnalogCircuit(i) => self
                .analog_circuits
                .get(i)
                .map_or(([0.0; 3], [0.0; 3], 1.0), |ac| {
                    (ac.domain.pose.trans, [0.0, ac.domain.last_rms, 0.0], 1.0)
                }),
        }
    }

    pub(super) fn apply_domain_impulse(&mut self, r: DiracDomainRef, imp: [f64; 3], dt: f64) {
        if len3(imp) < 1e-14 || !imp.iter().all(|v| v.is_finite()) {
            return;
        }
        let m_tot = self.domain_kinematics(r).2.max(1e-6);
        let dv = mul3(imp, 1.0 / m_tot);
        match r {
            DiracDomainRef::RigidBody(i) => {
                if let Some(b) = self.rigid_bodies.get_mut(i)
                    && b.is_dynamic()
                {
                    b.twist.v = add3(b.twist.v, mul3(imp, b.inv_mass));
                }
            }
            DiracDomainRef::Articulation(i) => {
                if let Some(a) = self.articulations.get_mut(i)
                    && !a.domain.skeleton.joints.is_empty()
                {
                    let link = a.domain.skeleton.joints.len() - 1;
                    let f = mul3(imp, 1.0 / dt.max(1e-9));
                    a.domain
                        .add_external_wrench_world(link, [0.0, 0.0, 0.0, f[0], f[1], f[2]]);
                }
            }
            DiracDomainRef::Fluid(i) => {
                if let Some(fl) = self.fluids.get_mut(i) {
                    fl.domain.grid.add_uniform_velocity_delta(dv);
                }
            }
            DiracDomainRef::Cloth(i) => {
                if let Some(c) = self.cloths.get_mut(i) {
                    for (v, &pin) in c
                        .domain
                        .state
                        .velocities
                        .iter_mut()
                        .zip(&c.domain.spec.pinned)
                    {
                        if !pin {
                            *v = add3(*v, dv);
                        }
                    }
                }
            }
            DiracDomainRef::TetFem(i) => {
                if let Some(t) = self.tet_bodies.get_mut(i) {
                    for (v, &pin) in t.domain.1.velocities.iter_mut().zip(&t.domain.0.pinned) {
                        if !pin {
                            *v = add3(*v, dv);
                        }
                    }
                }
            }
            DiracDomainRef::Rod(i) => {
                if let Some(rd) = self.rods.get_mut(i) {
                    for (v, &w) in rd.domain.velocities.iter_mut().zip(&rd.domain.inv_masses) {
                        if w > 0.0 {
                            *v = add3(*v, dv);
                        }
                    }
                }
            }
            DiracDomainRef::Fracture(i) => {
                if let Some(fw) = self.fractures.get_mut(i) {
                    for pc in &mut fw.domain.pieces {
                        if pc.inv_mass > 0.0 {
                            pc.vel = add3(pc.vel, dv);
                        }
                    }
                }
            }
            DiracDomainRef::Mpm(i) => {
                if let Some(m) = self.mpms.get_mut(i) {
                    for pt in m.domain.particles_mut() {
                        pt.vel = add3(pt.vel, dv);
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn step_wave2_domains_and_ports(
        &mut self,
        dt: f64,
        step_flicks: i64,
        solids: &[DynamicSolid],
        accel: &Arc<dyn crate::accel::PhysicsAccelerator>,
        report: &mut CouplingStepReport,
    ) -> Result<(), String> {
        use crate::port_hamiltonian::{
            evaluate_annotation_at_flicks, EvaluatedAnnotation, ExergeticPortBox, PortExcitation,
        };

        let step_start_flicks = self.current_flicks;
        let step_f = step_flicks.max(1);
        let target_flicks = step_start_flicks.saturating_add(step_f);
        let counts = self.scheduler.advance_to_flicks_summary(target_flicks);
        let micro_ticks = counts.micro.min(4) as usize;
        self.current_flicks = target_flicks;
        report.current_flicks = self.current_flicks;

        // 0. Evaluate Flicks-indexed ControlAnnotations for the step interval [step_start, target).
        let mut evaluated_anns: Vec<(String, String, EvaluatedAnnotation)> = Vec::new();
        for ann in &self.annotations {
            if let Some(ev) = evaluate_annotation_at_flicks(ann, step_start_flicks, step_f) {
                evaluated_anns.push((ann.domain.clone(), ann.port.clone(), ev));
            }
        }
        // Apply ControlAnnotations across all Layer-P domains (RigidBody, Chip, Fluid, Cloth,
        // TetFem, Mpm, CosseratRod, Fracture, AcousticCavity).
        let mut chip_currents: Vec<Option<Vec<f64>>> = vec![None; self.chip_fields.len()];
        let mut chip_heat_flux: Vec<Option<Vec<f64>>> = vec![None; self.chip_fields.len()];
        for (dom, port, ev) in &evaluated_anns {
            if let Some(ri) = self.find_rigid_body(dom) {
                if let Some(b) = self.rigid_bodies.get_mut(ri)
                    && b.is_dynamic()
                {
                    let vs = ev.to_vec();
                    match port.as_str() {
                        "force" | "impulse" => {
                            let f = [
                                vs.first().copied().unwrap_or(0.0),
                                vs.get(1).copied().unwrap_or(0.0),
                                vs.get(2).copied().unwrap_or(0.0),
                            ];
                            b.twist.v = add3(b.twist.v, mul3(f, dt * b.inv_mass));
                        }
                        "torque" => {
                            let tau = [
                                vs.first().copied().unwrap_or(0.0),
                                vs.get(1).copied().unwrap_or(0.0),
                                vs.get(2).copied().unwrap_or(0.0),
                            ];
                            let dw = [
                                tau[0] * b.inv_inertia[0] * dt,
                                tau[1] * b.inv_inertia[1] * dt,
                                tau[2] * b.inv_inertia[2] * dt,
                            ];
                            b.twist.omega = add3(b.twist.omega, dw);
                        }
                        _ => {}
                    }
                }
            } else if let Some(ci) = self.find_chip(dom) {
                let n = self.chip_fields[ci].domain.node_count().max(1);
                let amp = ev.as_scalar();
                let per_node = amp / (n as f64);
                match port.as_str() {
                    "heat" | "heat_flux" | "thermal" => {
                        let hf = chip_heat_flux[ci].get_or_insert_with(|| vec![0.0; n]);
                        for h in hf.iter_mut() {
                            *h += per_node;
                        }
                    }
                    "vdd_pulse" | "vdd" | "current" => {
                        let cur = chip_currents[ci].get_or_insert_with(|| vec![0.0; n]);
                        for c in cur.iter_mut() {
                            *c += per_node;
                        }
                    }
                    _ => {}
                }
            } else if let Some(fi) = self.find_fluid(dom)
                && matches!(port.as_str(), "nozzle" | "smoke" | "density" | "velocity")
                && let Some(fl) = self.fluids.get_mut(fi)
            {
                let vs = ev.to_vec();
                match port.as_str() {
                    "smoke" | "density" => {
                        if let Some(em) = fl.domain.emitters.first_mut() {
                            em.density_rate = (ev.as_scalar() as f32).max(0.0);
                        }
                    }
                    "velocity" => {
                        let v = [
                            vs.first().copied().unwrap_or(0.0),
                            vs.get(1).copied().unwrap_or(0.0),
                            vs.get(2).copied().unwrap_or(0.0),
                        ];
                        if let Some(em) = fl.domain.emitters.first_mut() {
                            em.velocity = [v[0] as f32, v[1] as f32, v[2] as f32];
                        } else {
                            fl.domain.grid.add_uniform_velocity_delta(mul3(v, dt));
                        }
                    }
                    _ => {
                        if let Some(em) = fl.domain.emitters.first_mut() {
                            if vs.len() >= 3 {
                                em.velocity = [vs[0] as f32, vs[1] as f32, vs[2] as f32];
                            } else if let Some(&s) = vs.first() {
                                em.density_rate = (s as f32).max(0.0);
                            }
                        } else {
                            let dv = [
                                vs.first().copied().unwrap_or(0.0) * dt,
                                vs.get(1).copied().unwrap_or(0.0) * dt,
                                vs.get(2).copied().unwrap_or(0.0) * dt,
                            ];
                            fl.domain.grid.add_uniform_velocity_delta(dv);
                        }
                    }
                }
            } else if let Some(ci) = self.find_cloth(dom)
                && matches!(port.as_str(), "wind" | "force" | "impulse")
            {
                let vs = ev.to_vec();
                let imp = [
                    vs.first().copied().unwrap_or(0.0) * dt,
                    vs.get(1).copied().unwrap_or(0.0) * dt,
                    vs.get(2).copied().unwrap_or(0.0) * dt,
                ];
                self.apply_domain_impulse(DiracDomainRef::Cloth(ci), imp, dt);
            } else if let Some(ti) = self.find_tet(dom)
                && matches!(port.as_str(), "force" | "impulse")
            {
                let vs = ev.to_vec();
                let imp = [
                    vs.first().copied().unwrap_or(0.0) * dt,
                    vs.get(1).copied().unwrap_or(0.0) * dt,
                    vs.get(2).copied().unwrap_or(0.0) * dt,
                ];
                self.apply_domain_impulse(DiracDomainRef::TetFem(ti), imp, dt);
            } else if let Some(mi) = self.find_mpm(dom)
                && matches!(port.as_str(), "force" | "impulse" | "velocity")
            {
                let vs = ev.to_vec();
                let imp = [
                    vs.first().copied().unwrap_or(0.0) * dt,
                    vs.get(1).copied().unwrap_or(0.0) * dt,
                    vs.get(2).copied().unwrap_or(0.0) * dt,
                ];
                self.apply_domain_impulse(DiracDomainRef::Mpm(mi), imp, dt);
            } else if let Some(ri) = self.find_rod(dom)
                && matches!(port.as_str(), "force" | "impulse")
            {
                let vs = ev.to_vec();
                let imp = [
                    vs.first().copied().unwrap_or(0.0) * dt,
                    vs.get(1).copied().unwrap_or(0.0) * dt,
                    vs.get(2).copied().unwrap_or(0.0) * dt,
                ];
                self.apply_domain_impulse(DiracDomainRef::Rod(ri), imp, dt);
            } else if let Some(fi) = self.find_fracture(dom)
                && matches!(port.as_str(), "force" | "impulse")
            {
                let vs = ev.to_vec();
                let imp = [
                    vs.first().copied().unwrap_or(0.0) * dt,
                    vs.get(1).copied().unwrap_or(0.0) * dt,
                    vs.get(2).copied().unwrap_or(0.0) * dt,
                ];
                self.apply_domain_impulse(DiracDomainRef::Fracture(fi), imp, dt);
            } else if let Some(ci) = self.find_acoustic_cavity(dom)
                && matches!(port.as_str(), "excite" | "impulse" | "pressure")
                && let Some(cav) = self.acoustic_cavities.get_mut(ci)
            {
                let amp = (ev.as_scalar() as f32).clamp(-10.0, 10.0);
                let ext = cav.domain.grid.extents_m();
                let center = [
                    cav.domain.grid.origin_m[0] + 0.5 * ext[0],
                    cav.domain.grid.origin_m[1] + 0.5 * ext[1],
                    cav.domain.grid.origin_m[2] + 0.5 * ext[2],
                ];
                let n_sub = ((dt * 48_000.0).round() as usize).clamp(1, 2048);
                let mut buf = vec![0.0f32; n_sub];
                buf[0] = amp;
                cav.domain.excite_at(center, &buf);
            }
        }

        // A. Micro stratum: step all persistent DEC ChipCochainField solvers.
        if !self.chip_fields.is_empty() {
            let sub = micro_ticks.max(1);
            let sub_dt = dt / sub as f64;
            for (ci, ch) in self.chip_fields.iter_mut().enumerate() {
                if let Some(hf) = chip_heat_flux[ci].as_deref() {
                    ch.domain.apply_external_heat_flux(hf);
                }
                let mut m = ch.domain.last_metrics;
                let ext_i = chip_currents[ci].as_deref();
                for _ in 0..sub {
                    m = ch
                        .domain
                        .step_with_accelerator(sub_dt, ext_i, None, accel.as_ref())
                        .map_err(|e| format!("chip field `{}` step failed: {e}", ch.id))?;
                }
                report.chip_metrics.push(m);
            }
        }

        // B. Acoustic cavities: update solid-carved masks against dynamic solids.
        for ac in &mut self.acoustic_cavities {
            let recompiled = ac.domain.update_solids(solids).unwrap_or(false);
            report
                .acoustic_cavity_metrics
                .push(AcousticCavityStepMetrics {
                    air_cells: ac.domain.air_cell_count(),
                    recompiled,
                    mode_count: ac.domain.modal_data.freqs_hz.len(),
                    fundamental_hz: ac
                        .domain
                        .modal_data
                        .freqs_hz
                        .first()
                        .copied()
                        .unwrap_or(0.0),
                    excited_samples: 0,
                });
        }

        // B2. Post-DAW Layer-P 5-Atom AcousticBody & AnalogCircuit ExergeticPortBoxes:
        //     exchange bilateral scattering waves between Dirac-connected boxes, step each box
        //     with its Flicks-indexed ControlAnnotations, and radiate into coupled or nearest
        //     3D AcousticCavities.
        let prev_body_waves: Vec<Vec<f64>> = self
            .acoustic_bodies
            .iter()
            .map(|b| b.domain.last_outgoing_waves.clone())
            .collect();
        let prev_circuit_waves: Vec<Vec<f64>> = self
            .analog_circuits
            .iter()
            .map(|c| c.domain.last_outgoing_waves.clone())
            .collect();
        let peer_wave = |r: DiracDomainRef| -> f64 {
            match r {
                DiracDomainRef::AcousticBody(i) => prev_body_waves
                    .get(i)
                    .and_then(|v| v.first())
                    .copied()
                    .unwrap_or(0.0),
                DiracDomainRef::AnalogCircuit(i) => prev_circuit_waves
                    .get(i)
                    .and_then(|v| v.first())
                    .copied()
                    .unwrap_or(0.0),
                _ => 0.0,
            }
        };
        let mut body_radiations: Vec<(usize, [f64; 3], Vec<f32>)> = Vec::new();
        for (bi, ab) in self.acoustic_bodies.iter_mut().enumerate() {
            let exs: Vec<PortExcitation<'_>> = evaluated_anns
                .iter()
                .filter(|(d, _, _)| d == &ab.id)
                .map(|(_, p, ev)| PortExcitation {
                    port: p.as_str(),
                    eval: ev.clone(),
                })
                .collect();
            let mut incoming = Vec::new();
            for p in &self.dirac_ports {
                if p.domain_a == DiracDomainRef::AcousticBody(bi) {
                    let w = peer_wave(p.domain_b);
                    if w.abs() > 0.0 {
                        incoming.push(w);
                    }
                } else if p.domain_b == DiracDomainRef::AcousticBody(bi) {
                    let w = peer_wave(p.domain_a);
                    if w.abs() > 0.0 {
                        incoming.push(w);
                    }
                }
            }
            let out = ab.domain.step_ports(step_f, &incoming, &exs);
            if !out.stereo_audio.is_empty() {
                let mono: Vec<f32> = out
                    .stereo_audio
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|lr| 0.5 * (lr[0] + lr[1]))
                    .collect();
                body_radiations.push((bi, ab.domain.pose.trans, mono));
            }
        }
        let mut circuit_radiations: Vec<(usize, [f64; 3], Vec<f32>)> = Vec::new();
        for (ci, ac) in self.analog_circuits.iter_mut().enumerate() {
            let exs: Vec<PortExcitation<'_>> = evaluated_anns
                .iter()
                .filter(|(d, _, _)| d == &ac.id)
                .map(|(_, p, ev)| PortExcitation {
                    port: p.as_str(),
                    eval: ev.clone(),
                })
                .collect();
            let mut incoming = Vec::new();
            for p in &self.dirac_ports {
                if p.domain_a == DiracDomainRef::AnalogCircuit(ci) {
                    let w = peer_wave(p.domain_b);
                    if w.abs() > 0.0 {
                        incoming.push(w);
                    }
                } else if p.domain_b == DiracDomainRef::AnalogCircuit(ci) {
                    let w = peer_wave(p.domain_a);
                    if w.abs() > 0.0 {
                        incoming.push(w);
                    }
                }
            }
            let out = ac.domain.step_ports(step_f, &incoming, &exs);
            if !out.stereo_audio.is_empty() {
                let mono: Vec<f32> = out
                    .stereo_audio
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|lr| 0.5 * (lr[0] + lr[1]))
                    .collect();
                circuit_radiations.push((ci, ac.domain.pose.trans, mono));
            }
        }
        if !self.acoustic_cavities.is_empty() {
            for (bi, pos, mono) in &body_radiations {
                let mut routed = false;
                for p in &self.dirac_ports {
                    if p.kind != kerf_model::world::DiracCouplingKind::VibroAcoustic {
                        continue;
                    }
                    let cav_idx = match (p.domain_a, p.domain_b) {
                        (DiracDomainRef::AcousticBody(b), DiracDomainRef::AcousticCavity(c))
                        | (DiracDomainRef::AcousticCavity(c), DiracDomainRef::AcousticBody(b))
                            if b == *bi =>
                        {
                            Some(c)
                        }
                        _ => None,
                    };
                    if let Some(c) = cav_idx
                        && let Some(cav) = self.acoustic_cavities.get_mut(c)
                    {
                        cav.domain.excite_at(*pos, mono);
                        if let Some(cm) = report.acoustic_cavity_metrics.get_mut(c) {
                            cm.excited_samples += mono.len();
                        }
                        routed = true;
                    }
                }
                if !routed {
                    // Pick the spatially nearest AcousticCavity to the radiating body.
                    let nearest = self
                        .acoustic_cavities
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            let dist2 = |cav: &crate::acoustics::CoupledAcousticCavity| {
                                let ext = cav.grid.extents_m();
                                let c = [
                                    cav.grid.origin_m[0] + 0.5 * ext[0],
                                    cav.grid.origin_m[1] + 0.5 * ext[1],
                                    cav.grid.origin_m[2] + 0.5 * ext[2],
                                ];
                                let d = sub3(*pos, c);
                                dot3(d, d)
                            };
                            dist2(&a.domain).total_cmp(&dist2(&b.domain))
                        })
                        .map(|(i, _)| i);
                    if let Some(c) = nearest
                        && let Some(cav) = self.acoustic_cavities.get_mut(c)
                    {
                        cav.domain.excite_at(*pos, mono);
                        if let Some(cm) = report.acoustic_cavity_metrics.get_mut(c) {
                            cm.excited_samples += mono.len();
                        }
                    }
                }
            }
            for (ci, pos, mono) in &circuit_radiations {
                for p in &self.dirac_ports {
                    if p.kind != kerf_model::world::DiracCouplingKind::VibroAcoustic {
                        continue;
                    }
                    let cav_idx = match (p.domain_a, p.domain_b) {
                        (DiracDomainRef::AnalogCircuit(a), DiracDomainRef::AcousticCavity(c))
                        | (DiracDomainRef::AcousticCavity(c), DiracDomainRef::AnalogCircuit(a))
                            if a == *ci =>
                        {
                            Some(c)
                        }
                        _ => None,
                    };
                    if let Some(c) = cav_idx
                        && let Some(cav) = self.acoustic_cavities.get_mut(c)
                    {
                        cav.domain.excite_at(*pos, mono);
                        if let Some(cm) = report.acoustic_cavity_metrics.get_mut(c) {
                            cm.excited_samples += mono.len();
                        }
                    }
                }
            }
        }

        // C. Execute ALL resolved Dirac ports with exact bilateral momentum conservation,
        //    2nd-law thermal passivity, and continuous VibroAcoustic MultirateDiracPort state.
        let num_ports = self.dirac_ports.len();
        for pi in 0..num_ports {
            let (da, db, kind, z0) = {
                let p = &self.dirac_ports[pi];
                (p.domain_a, p.domain_b, p.kind, p.z0_impedance)
            };
            report.dirac_ports_executed += 1;
            match kind {
                kerf_model::world::DiracCouplingKind::Mechanical => {
                    let (_, va, ma) = self.domain_kinematics(da);
                    let (_, vb, mb) = self.domain_kinematics(db);
                    let dv = sub3(va, vb);
                    let m_eff = (ma * mb) / (ma + mb).max(1e-6);
                    let (a_w, _) = crate::accel::power_wave_exchange(&dv, &[0.0; 3], &[z0; 3]);
                    let scale = (z0 * dt / (m_eff + z0 * dt)).clamp(0.0, 1.0);
                    let imp = mul3(
                        [
                            a_w[0] * (2.0 * z0).sqrt(),
                            a_w[1] * (2.0 * z0).sqrt(),
                            a_w[2] * (2.0 * z0).sqrt(),
                        ],
                        -scale * m_eff * 0.5,
                    );
                    self.apply_domain_impulse(da, imp, dt);
                    self.apply_domain_impulse(db, mul3(imp, -1.0), dt);
                }
                kerf_model::world::DiracCouplingKind::FluidStructure => {
                    let (_, va, ma) = self.domain_kinematics(da);
                    let (_, vb, mb) = self.domain_kinematics(db);
                    let dv = sub3(va, vb);
                    let r_port = ((z0 - 1.0) / (z0 + 1.0)).clamp(-0.95, 0.95);
                    let t_port = (1.0 - r_port.abs()).max(0.05);
                    let s_mat = crate::accel::PortScatteringMatrix::from_reciprocal_2port(
                        r_port.abs() * 0.5,
                        r_port.abs() * 0.5,
                        t_port * 0.5,
                    );
                    let g_robin = crate::accel::scattering_to_admittance(&s_mat)
                        .map_or(z0, |y| y.get(0, 0).abs().max(1e-3));
                    let m_eff = (ma * mb) / (ma + mb).max(1e-6);
                    let imp = mul3(dv, -((g_robin * dt).min(m_eff * 0.5)));
                    self.apply_domain_impulse(da, imp, dt);
                    self.apply_domain_impulse(db, mul3(imp, -1.0), dt);
                }
                kerf_model::world::DiracCouplingKind::ElectroThermoElastic => match (da, db) {
                    (DiracDomainRef::ChipField(ia), DiracDomainRef::ChipField(ib)) if ia != ib => {
                        let ca = self.chip_fields[ia].domain.total_heat_capacity();
                        let cb = self.chip_fields[ib].domain.total_heat_capacity();
                        let ta = self.chip_fields[ia]
                            .domain
                            .temperature_field()
                            .iter()
                            .sum::<f64>()
                            / self.chip_fields[ia].domain.node_count().max(1) as f64;
                        let tb = self.chip_fields[ib]
                            .domain
                            .temperature_field()
                            .iter()
                            .sum::<f64>()
                            / self.chip_fields[ib].domain.node_count().max(1) as f64;
                        // 2nd-law equilibrium bound: |Q| <= C_eff * |T_A - T_B| / dt (Delta S >= 0).
                        let c_eff = (ca * cb) / (ca + cb).max(1e-12);
                        let q_max = c_eff * (ta - tb).abs() / dt.max(1e-9);
                        let q_ab = ((1.0 / z0.max(1e-3)) * (ta - tb)).clamp(-q_max, q_max);
                        let (na, nb) = (
                            self.chip_fields[ia].domain.node_count().max(1),
                            self.chip_fields[ib].domain.node_count().max(1),
                        );
                        self.chip_fields[ia].domain.apply_external_heat_flux(&vec![
                            -q_ab
                                / na as f64;
                            na
                        ]);
                        self.chip_fields[ib]
                            .domain
                            .apply_external_heat_flux(&vec![q_ab / nb as f64; nb]);
                    }
                    (DiracDomainRef::ChipField(ci), other)
                    | (other, DiracDomainRef::ChipField(ci)) => {
                        // Passive viscous mechanical-to-thermal conversion: deduct Delta K from
                        // `other` and inject exact Delta K / dt into the chip thermal reservoir.
                        let (_, vo, mo) = self.domain_kinematics(other);
                        let gamma = (0.05 / z0.max(1e-3)).min(0.25 * mo / dt.max(1e-9));
                        let beta = (gamma * dt) / (mo + gamma * dt).max(1e-9);
                        let damp_imp = mul3(vo, -beta * mo);
                        let v_after = mul3(vo, 1.0 - beta);
                        let delta_k = (0.5 * mo * (dot3(vo, vo) - dot3(v_after, v_after))).max(0.0);
                        self.apply_domain_impulse(other, damp_imp, dt);
                        // Carnot-bounded thermal expansion work deducted from chip thermal energy.
                        let ch = &self.chip_fields[ci].domain;
                        let n0 = ch.node_count().max(1);
                        let t_mean = ch.temperature_field().iter().sum::<f64>() / n0 as f64;
                        let dtemp = (t_mean - ch.config.ambient_temp_k).max(0.0);
                        let e_avail =
                            (ch.total_heat_capacity() * dtemp * (dtemp / t_mean.max(1.0))).max(0.0);
                        let dv_des = (dtemp * ch.config.thermal_expansion_per_k * z0 * 1e4 * dt
                            / mo.max(1e-3))
                        .min(1.0);
                        let dv_cap = (2.0 * e_avail / mo.max(1e-3)).sqrt();
                        let dv_y = dv_des.min(dv_cap);
                        let ke_exp = 0.5 * mo * dv_y * dv_y;
                        if dv_y > 1e-12 {
                            self.apply_domain_impulse(other, [0.0, dv_y * mo, 0.0], dt);
                        }
                        let net_q_w = (delta_k - ke_exp) / dt.max(1e-9);
                        self.chip_fields[ci].domain.apply_external_heat_flux(&vec![
                            net_q_w
                                / n0 as f64;
                            n0
                        ]);
                    }
                    _ => {}
                },
                kerf_model::world::DiracCouplingKind::VibroAcoustic => {
                    let (mech_ref, cav_idx) = match (da, db) {
                        (m, DiracDomainRef::AcousticCavity(c)) => (m, Some(c)),
                        (DiracDomainRef::AcousticCavity(c), m) => (m, Some(c)),
                        (m, _) => (m, None),
                    };
                    // AcousticBody / AnalogCircuit already radiated exact 48 kHz 5-Atom PCM into
                    // the coupled AcousticCavity in step B2; do not double-excite it here.
                    if matches!(
                        mech_ref,
                        DiracDomainRef::AcousticBody(_) | DiracDomainRef::AnalogCircuit(_)
                    ) {
                        continue;
                    }
                    let (pos, vel, _) = self.domain_kinematics(mech_ref);
                    // Preserve oscillation sign by projecting velocity onto a fixed physical
                    // coupling axis (toward cavity center, or +Y fallback) rather than `vel/|vel|`.
                    let axis = if let Some(ci) = cav_idx
                        && let Some(cav) = self.acoustic_cavities.get(ci)
                    {
                        let ext = cav.domain.grid.extents_m();
                        let center = [
                            cav.domain.grid.origin_m[0] + 0.5 * ext[0],
                            cav.domain.grid.origin_m[1] + 0.5 * ext[1],
                            cav.domain.grid.origin_m[2] + 0.5 * ext[2],
                        ];
                        let d = sub3(center, pos);
                        let dl = len3(d);
                        if dl > 1e-6 {
                            mul3(d, 1.0 / dl)
                        } else {
                            [0.0, 1.0, 0.0]
                        }
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let v_proj = dot3(vel, axis);
                    if let Some(ref mut mr_port) = self.dirac_ports[pi].multirate_port {
                        // Preserve continuous `macro_pos` across ticks (never discard spring energy!).
                        let pos_prev = mr_port.macro_pos;
                        mr_port.set_macro_state(pos_prev, v_proj);
                        let n_sub = mr_port.substeps_per_macro.max(1);
                        let mut audio_buf = vec![0.0f32; n_sub];
                        let audit = mr_port.step_macro(0.0, &mut audio_buf);
                        let v_after = mr_port.macro_vel;
                        let port_mass = mr_port.macro_mass;
                        let mut out_waves: Vec<f64> =
                            audio_buf.iter().map(|&s| f64::from(s)).collect();
                        let clamp = crate::acoustics::clamp_spurious_port_waves(
                            &audit,
                            &mut out_waves,
                            dt,
                            1e-10,
                        );
                        if clamp.clamped {
                            for (dst, &w) in audio_buf.iter_mut().zip(&out_waves) {
                                *dst = w as f32;
                            }
                        }
                        if let Some(ci) = cav_idx
                            && let Some(cav) = self.acoustic_cavities.get_mut(ci)
                        {
                            cav.domain.excite_at(pos, &audio_buf);
                            if let Some(cm) = report.acoustic_cavity_metrics.get_mut(ci) {
                                cm.excited_samples += audio_buf.len();
                            }
                        }
                        let dv_recoil = v_after - v_proj;
                        self.apply_domain_impulse(mech_ref, mul3(axis, dv_recoil * port_mass), dt);
                        report.multirate_audits.push(audit);
                        report.passivity_clamps.push(clamp);
                    }
                }
            }
        }

        // D. ETG spectral-diversity island partitioning & deflation rank budget (Open Problem #903).
        let (plan, ranks) = self.etg_plan();
        if !plan.islands.is_empty() {
            report.etg_plan = Some(plan);
            report.etg_deflation_ranks = ranks;
        }
        Ok(())
    }
}
