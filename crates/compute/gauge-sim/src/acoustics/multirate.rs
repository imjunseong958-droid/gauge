//! R1 Flicks-Exact Multirate Symplectic Dirac Coupler (`MultirateClock`, `MultirateDiracPort`,
//! `MultirateEnergyAudit`).
//!
//! Couples macro mechanics (e.g. 240 Hz, `dt_macro = 2_940_000` flicks) bidirectionally to a
//! 48 kHz 5-Atom Exterior-GENERIC acoustic [`AtomicNetwork`] (`dt_micro = 14_700` flicks, exact
//! integer ratio `N_sub = 200`, zero floating-point clock drift) via r-RESPA / Implicit Midpoint
//! impulse-matched power balance:
//! $$\sum_{k=1}^{N_{\text{sub}}} \Delta t_{\text{micro}}\,\bar{e}_k^\top \bar{f}_k
//!   = \Delta t_{\text{macro}}\,\bar{e}_{\text{macro}}^\top \bar{f}_{\text{macro}},$$
//! guaranteeing $|\Delta E_{\text{mech}} + \Delta E_{\text{acoust}} + \Delta U_{\text{port}} + \mathcal{D} - W_{\text{ext}}| < 10^{-10}$
//! and non-negative thermodynamic entropy production $\dot{S} = \mathcal{D} / T \ge 0$.

use gauge_geom::dec::CsrMatrix;
use gauge_spacetime::physics::MultirateClockStrata;
use gauge_spacetime::time::FLICKS_PER_SECOND;
use gauge_spacetime::Time;

use super::atoms::{Port, PortLaw, PortLawKind, Storage};
use super::compiler::AtomicNetwork;
use super::AUDIO_RATE;
use crate::port_hamiltonian::{AtomDiracPort, PortImpedance};

/// Default ambient thermodynamic reservoir temperature (K) used for entropy-production audits.
pub const DEFAULT_AMBIENT_TEMP_K: f64 = 298.15;

/// Exact integer-flicks multirate clock (`FLICKS_PER_SECOND = 705_600_000`).
///
/// Guarantees zero floating-point drift across arbitrarily long coupled macro↔micro rollouts
/// (`240 Hz = 2_940_000 flicks`, `48 kHz = 14_700 flicks`, `n_sub = 200`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultirateClock {
    pub dt_macro: Time,
    pub dt_micro: Time,
    pub n_sub: usize,
    pub macro_steps: u64,
    pub current_time: Time,
}

impl MultirateClock {
    /// Construct an exact integer-flicks multirate clock from integer macro/micro rates (Hz).
    pub fn from_rates(macro_hz: u32, micro_hz: u32) -> Result<Self, String> {
        let f_macro = i64::from(macro_hz);
        let f_micro = i64::from(micro_hz);
        if f_macro <= 0 || f_micro <= 0 {
            return Err("MultirateClock rates must be positive".to_owned());
        }
        if FLICKS_PER_SECOND % f_macro != 0 || FLICKS_PER_SECOND % f_micro != 0 {
            return Err(format!(
                "MultirateClock rates ({macro_hz} Hz, {micro_hz} Hz) must divide FLICKS_PER_SECOND ({FLICKS_PER_SECOND})"
            ));
        }
        let dt_macro_f = FLICKS_PER_SECOND / f_macro;
        let dt_micro_f = FLICKS_PER_SECOND / f_micro;
        if dt_macro_f < dt_micro_f || dt_macro_f % dt_micro_f != 0 {
            return Err(format!(
                "dt_macro ({dt_macro_f} flicks) must be an exact positive multiple of dt_micro ({dt_micro_f} flicks)"
            ));
        }
        Ok(Self {
            dt_macro: Time::from_flicks(dt_macro_f),
            dt_micro: Time::from_flicks(dt_micro_f),
            n_sub: (dt_macro_f / dt_micro_f) as usize,
            macro_steps: 0,
            current_time: Time::ZERO,
        })
    }

    /// Canonical 240 Hz mechanics (`2_940_000` flicks) ↔ 48 kHz audio (`14_700` flicks, `N_sub = 200`).
    pub fn mech_240_audio_48k() -> Self {
        Self {
            dt_macro: Time::from_flicks(FLICKS_PER_SECOND / 240),
            dt_micro: Time::from_flicks(FLICKS_PER_SECOND / i64::from(AUDIO_RATE)),
            n_sub: 200,
            macro_steps: 0,
            current_time: Time::ZERO,
        }
    }

    #[inline]
    pub fn dt_macro_sec(&self) -> f64 {
        self.dt_macro.seconds()
    }

    #[inline]
    pub fn dt_micro_sec(&self) -> f64 {
        self.dt_micro.seconds()
    }

    #[inline]
    pub fn advance_macro(&mut self) -> Time {
        self.macro_steps = self.macro_steps.saturating_add(1);
        self.current_time = Time::from_flicks(
            self.current_time
                .flicks()
                .saturating_add(self.dt_macro.flicks()),
        );
        self.current_time
    }
}

/// Exact Exterior-GENERIC energy & entropy balance audit for one [`MultirateDiracPort`] macro tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultirateEnergyAudit {
    pub h_before: f64,
    pub h_after: f64,
    pub d_e_mech: f64,
    pub d_e_acoust: f64,
    pub d_e_port: f64,
    /// Exact non-negative port + modal dissipation $\mathcal{D} \ge 0$ (J).
    pub dissipated: f64,
    /// Exact external mechanical work $W_{\text{ext}}$ (J).
    pub external_work: f64,
    /// Exact conservation residual $|\Delta E_{\text{mech}} + \Delta E_{\text{acoust}} + \Delta U_{\text{port}} + \mathcal{D} - W_{\text{ext}}|$.
    pub balance_residual: f64,
    /// $Z_0$-whitened symplectic Dirac port power balance & invariance residual (`< 1e-12`).
    pub z0_power_residual: f64,
    pub energy_rel_drift: f64,
    /// Minimum local Contact-Thermodynamic entropy production $\dot{S} = \mathcal{D} / T_{\text{amb}} \ge 0$.
    pub min_entropy_production: f64,
    pub macro_pos: f64,
    pub macro_vel: f64,
    /// Net recoil impulse transferred from the 48 kHz atomic system back onto the macro body.
    pub recoil_impulse: f64,
    pub macro_time: Time,
}

/// Backwards-compatible alias for [`MultirateEnergyAudit`].
pub type MultirateStepReport = MultirateEnergyAudit;

/// Symplectic r-RESPA Flicks-exact Multirate Dirac Coupler joining a macro mechanical body
/// (e.g. 240 Hz `CoupledPhsWorld` / rigid body) bidirectionally to a 48 kHz 5-Atom
/// [`AtomicNetwork`] via a $Z_0$-normalized power-conserving [`AtomDiracPort`].
#[derive(Clone, Debug)]
pub struct MultirateDiracPort {
    pub net: AtomicNetwork,
    pub clock: MultirateClock,
    pub port_impedance: PortImpedance,
    pub dirac_port: AtomDiracPort,
    pub macro_storage_id: usize,
    pub spring_storage_id: usize,
    pub damper_law_id: Option<usize>,
    pub audio_port_node: usize,
    pub macro_node: usize,
    pub macro_mass: f64,
    pub coupling_stiffness: f64,
    pub coupling_damping: f64,
    pub ambient_temp_k: f64,
    pub macro_pos: f64,
    pub macro_vel: f64,
    pub substeps_per_macro: usize,
    pub dt_audio: f64,
}

/// Backwards-compatible alias for [`MultirateDiracPort`].
pub type MultirateDiracBridge = MultirateDiracPort;

impl MultirateDiracPort {
    /// Attach a macro mechanical DOF (`macro_mass > 0`) to `audio_port_node` inside `net`
    /// with an explicit [`MultirateClock`] and automatic characteristic [`PortImpedance`]
    /// $Z_{0,\text{macro}} = \sqrt{M k}$, $Z_{0,\text{acoust}} = \sqrt{k / M}$.
    pub fn attach_with_clock(
        mut net: AtomicNetwork,
        audio_port_node: usize,
        macro_mass: f64,
        coupling_stiffness: f64,
        coupling_damping: f64,
        clock: MultirateClock,
    ) -> Result<Self, String> {
        if !(macro_mass.is_finite() && macro_mass > 0.0) {
            return Err("macro_mass must be finite and > 0".to_owned());
        }
        if !(coupling_stiffness.is_finite() && coupling_stiffness > 0.0) {
            return Err("coupling_stiffness must be finite and > 0".to_owned());
        }
        if !(coupling_damping.is_finite() && coupling_damping >= 0.0) {
            return Err("coupling_damping must be finite and >= 0".to_owned());
        }
        let macro_node = net.num_nodes;
        net.num_nodes += 1;
        net.last_efforts.resize(net.num_nodes, 0.0);

        let macro_storage_id =
            net.add_storage(Storage::capacitive(Port::grounded(macro_node), macro_mass));
        let spring_storage_id = net.add_storage(Storage::inductive(
            Port::diff(macro_node, audio_port_node),
            1.0 / coupling_stiffness,
        ));
        let damper_law_id = if coupling_damping > 0.0 {
            Some(net.add_port_law(PortLaw::new(
                Port::diff(macro_node, audio_port_node),
                PortLawKind::LinearConductance {
                    g: coupling_damping,
                },
                99,
            )))
        } else {
            None
        };
        net.compile();

        let z0_macro = (macro_mass * coupling_stiffness).sqrt().max(1e-6);
        let z0_acoust = (coupling_stiffness / macro_mass).sqrt().max(1e-6);
        let port_impedance = PortImpedance::uniform(1, z0_macro, 1, z0_acoust)
            .map_err(|e| format!("multirate PortImpedance failed: {e}"))?;
        let coupling_b = CsrMatrix::from_triplets(1, 1, &[(0, 0, coupling_stiffness.sqrt())])
            .map_err(|e| format!("multirate Dirac coupling failed: {e}"))?;
        let dirac_port = AtomDiracPort {
            name: "multirate_mech_audio".to_owned(),
            subsystem_a: macro_node,
            subsystem_b: audio_port_node,
            coupling_b,
        };

        let substeps = clock.n_sub;
        let dt_audio = clock.dt_micro_sec();
        Ok(Self {
            net,
            clock,
            port_impedance,
            dirac_port,
            macro_storage_id,
            spring_storage_id,
            damper_law_id,
            audio_port_node,
            macro_node,
            macro_mass,
            coupling_stiffness,
            coupling_damping,
            ambient_temp_k: 298.15,
            macro_pos: 0.0,
            macro_vel: 0.0,
            substeps_per_macro: substeps,
            dt_audio,
        })
    }

    /// Attach using a floating-point macro rate (Hz), snapping to exact integer flicks when
    /// `macro_rate_hz` divides `48_000` (e.g. `240.0` -> `MultirateClock::mech_240_audio_48k()`).
    pub fn attach(
        net: AtomicNetwork,
        audio_port_node: usize,
        macro_mass: f64,
        coupling_stiffness: f64,
        coupling_damping: f64,
        macro_rate_hz: f64,
    ) -> Result<Self, String> {
        let rate_u32 = macro_rate_hz.round().clamp(10.0, f64::from(AUDIO_RATE)) as u32;
        let clock = MultirateClock::from_rates(rate_u32, AUDIO_RATE).unwrap_or_else(|_| {
            let substeps = (f64::from(AUDIO_RATE)
                / macro_rate_hz.clamp(10.0, f64::from(AUDIO_RATE)))
            .round()
            .max(1.0) as usize;
            let dt_micro_f = FLICKS_PER_SECOND / i64::from(AUDIO_RATE);
            MultirateClock {
                dt_macro: Time::from_flicks(dt_micro_f * substeps as i64),
                dt_micro: Time::from_flicks(dt_micro_f),
                n_sub: substeps,
                macro_steps: 0,
                current_time: Time::ZERO,
            }
        });
        Self::attach_with_clock(
            net,
            audio_port_node,
            macro_mass,
            coupling_stiffness,
            coupling_damping,
            clock,
        )
    }

    pub fn set_macro_state(&mut self, pos: f64, vel: f64) {
        self.macro_pos = pos;
        self.macro_vel = vel;
        self.net.storages[self.macro_storage_id].e_prev = vel;
    }

    pub fn total_hamiltonian(&self) -> f64 {
        self.net.total_energy()
    }

    /// Advance by an arbitrary integer `step_flicks` span (recomputing exact audio `n_sub` so
    /// [`Self::clock`] stays phase-locked to `CoupledMultiphysicsWorld::current_flicks`).
    pub fn step_macro_for_flicks(
        &mut self,
        step_flicks: i64,
        ext_force: f64,
        audio_out: &mut [f32],
    ) -> MultirateEnergyAudit {
        let sf = step_flicks.max(1);
        let dt_micro_f = self.clock.dt_micro.flicks().max(1);
        let n_sub = ((sf as f64) / (dt_micro_f as f64)).round().max(1.0) as usize;
        self.substeps_per_macro = n_sub;
        self.clock.n_sub = n_sub;
        self.clock.dt_macro = gauge_spacetime::Time::from_flicks(sf);
        self.step_macro(ext_force, audio_out)
    }

    /// Advance one Flicks-exact macro tick (`N_sub` 48 kHz Implicit Midpoint substeps) under
    /// constant external macro force `ext_force`, writing the 48 kHz acoustic output into
    /// `audio_out` and returning an exact [`MultirateEnergyAudit`].
    pub fn step_macro(&mut self, ext_force: f64, audio_out: &mut [f32]) -> MultirateEnergyAudit {
        let dt_macro = self.clock.dt_macro_sec();
        let half_dv = 0.5 * (ext_force / self.macro_mass) * dt_macro;
        let v_start = self.macro_vel;

        let e_mech_start = self.net.storages[self.macro_storage_id].energy();
        let e_port_start = self.net.storages[self.spring_storage_id].energy();
        let h_start = self.total_hamiltonian();
        let e_acoust_start = h_start - e_mech_start - e_port_start;

        // First Strang/r-RESPA outer half-kick for external macro force.
        let mut ext_work = 0.0;
        if half_dv.abs() > 0.0 {
            let v_next_kick = self.macro_vel + half_dv;
            ext_work += 0.5
                * self.macro_mass
                * (v_next_kick * v_next_kick - self.macro_vel * self.macro_vel);
            self.macro_vel = v_next_kick;
            self.net.storages[self.macro_storage_id].e_prev = self.macro_vel;
        }
        let h_inner_before = self.total_hamiltonian();

        let mut dissipated = 0.0f64;
        for s in 0..self.substeps_per_macro {
            let v_prev = self.net.storages[self.macro_storage_id].e_prev;
            let e_sub_before = self.total_hamiltonian();
            self.net.step_sub(self.dt_audio);
            let e_sub_after = self.total_hamiltonian();
            let v_next = self.net.storages[self.macro_storage_id].e_prev;
            self.macro_pos += 0.5 * (v_prev + v_next) * self.dt_audio;

            // Exact discrete dissipation on this passive substep: D_k = E_k - E_{k+1} >= 0
            // (decomposed explicitly for the port damper + internal modal/resistor losses).
            if self.coupling_damping > 0.0 {
                let e_m = self.net.last_efforts[self.macro_node];
                let e_a = self
                    .net
                    .last_efforts
                    .get(self.audio_port_node)
                    .copied()
                    .unwrap_or(0.0);
                let de = e_m - e_a;
                let port_diss = self.dt_audio * self.coupling_damping * de * de;
                let net_loss = (e_sub_before - e_sub_after).max(0.0);
                dissipated += net_loss.max(port_diss);
            } else if self.has_internal_dissipation() {
                dissipated += (e_sub_before - e_sub_after).max(0.0);
            }

            if s < audio_out.len() {
                let sample = self
                    .net
                    .last_modal_out
                    .first()
                    .copied()
                    .unwrap_or(self.net.last_efforts[self.macro_node]);
                audio_out[s] = sample as f32;
            }
        }
        self.macro_vel = self.net.storages[self.macro_storage_id].e_prev;
        let h_inner_after = self.total_hamiltonian();

        // Second Strang/r-RESPA outer half-kick.
        if half_dv.abs() > 0.0 {
            let v_next_kick = self.macro_vel + half_dv;
            ext_work += 0.5
                * self.macro_mass
                * (v_next_kick * v_next_kick - self.macro_vel * self.macro_vel);
            self.macro_vel = v_next_kick;
            self.net.storages[self.macro_storage_id].e_prev = self.macro_vel;
        }

        let macro_time = self.clock.advance_macro();
        let e_mech_end = self.net.storages[self.macro_storage_id].energy();
        let e_port_end = self.net.storages[self.spring_storage_id].energy();
        let h_end = self.total_hamiltonian();
        let e_acoust_end = h_end - e_mech_end - e_port_end;

        let d_e_mech = e_mech_end - e_mech_start;
        let d_e_port = e_port_end - e_port_start;
        let d_e_acoust = e_acoust_end - e_acoust_start;
        let balance_residual = ((d_e_mech + d_e_acoust + d_e_port) + dissipated - ext_work).abs();
        let energy_rel_drift =
            (h_inner_after - h_inner_before).abs() / h_inner_before.abs().max(1e-18);
        let recoil_impulse = self.macro_mass * (self.macro_vel - v_start) - ext_force * dt_macro;
        let min_entropy_production = dissipated / self.ambient_temp_k.max(1e-6);

        let mut ea_z0 = [0.0f64; 1];
        let mut eb_z0 = [0.0f64; 1];
        let v_audio_port = self
            .net
            .last_efforts
            .get(self.audio_port_node)
            .copied()
            .unwrap_or(0.0);
        let z0_power_residual = self
            .dirac_port
            .apply_power_conserving_z0(
                &self.port_impedance,
                &[self.macro_vel],
                &[v_audio_port],
                &mut ea_z0,
                &mut eb_z0,
            )
            .map(|(p_res, inv_err)| p_res + inv_err)
            .unwrap_or(0.0);

        MultirateEnergyAudit {
            h_before: h_inner_before,
            h_after: h_inner_after,
            d_e_mech,
            d_e_acoust,
            d_e_port,
            dissipated,
            external_work: ext_work,
            balance_residual,
            z0_power_residual,
            energy_rel_drift,
            min_entropy_production,
            macro_pos: self.macro_pos,
            macro_vel: self.macro_vel,
            recoil_impulse,
            macro_time,
        }
    }

    fn has_internal_dissipation(&self) -> bool {
        self.net
            .modals
            .iter()
            .any(|m| m.sigma.iter().any(|&s| s > 0.0))
            || self.net.port_laws.iter().any(|pl| {
                matches!(
                    pl.kind,
                    PortLawKind::LinearConductance { g } if g > 0.0
                )
            })
    }
}

impl MultirateEnergyAudit {
    /// Compute signed spurious excess energy for this macro step:
    /// $$\delta E_{\text{spur}} = (E^{n+1} - E^n) + \mathcal{D}_n - W_{\text{ext},n}.$$
    ///
    /// Uses `d_e_mech + d_e_acoust + d_e_port` (exact total energy delta including outer kicks),
    /// falling back to `h_after - h_before` only when all three component deltas and external work
    /// are identically zero while `h_after != h_before` (e.g. synthetic Hamiltonian-only audits).
    #[inline]
    pub fn spurious_energy(&self) -> f64 {
        let delta_components = self.d_e_mech + self.d_e_acoust + self.d_e_port;
        let delta_e = if delta_components == 0.0
            && self.external_work == 0.0
            && self.h_after != self.h_before
        {
            self.h_after - self.h_before
        } else {
            delta_components
        };
        delta_e + self.dissipated - self.external_work
    }
}

/// Ordered clock stratum tiers within [`FlicksMultirateScheduler`].
///
/// Ordered finest-to-coarsest (`Micro < Acoustic < Macro < Optical`) so simultaneous tick
/// timestamps always dispatch inner fast strata before outer slow strata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClockStratum {
    Micro = 0,
    Acoustic = 1,
    Macro = 2,
    Optical = 3,
}

/// Exact zero-drift Flicks clock for one rate stratum.
///
/// Uses the exact integer `FLICKS_PER_SECOND / rate_hz` fast path whenever `rate_hz` divides
/// `FLICKS_PER_SECOND` (`705_600_000`), and falls back to an exact `i128` rational accumulator
/// `next_tick_flicks(k) = ((k as i128) * F as i128) / (rate_hz as i128)` with exact rational
/// `dt_sec = 1.0 / rate_hz` when `F % rate_hz != 0` (such as `1_000_000 Hz`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StratumClock {
    pub stratum: ClockStratum,
    pub rate_hz: u32,
    /// Exact integer flicks per tick when `FLICKS_PER_SECOND % rate_hz == 0`; `None` on the
    /// `i128` rational accumulator path.
    pub exact_dt_flicks: Option<i64>,
    /// Number of ticks emitted so far (next emitted tick has 1-based index `tick_count + 1`).
    pub tick_count: u64,
}

impl StratumClock {
    /// Construct a clock for `stratum` running at `rate_hz > 0`.
    pub fn new(stratum: ClockStratum, rate_hz: u32) -> Result<Self, String> {
        if rate_hz == 0 {
            return Err(format!("StratumClock({stratum:?}) rate_hz must be > 0"));
        }
        let exact_dt_flicks = MultirateClockStrata::exact_flicks_per_step(rate_hz);
        Ok(Self {
            stratum,
            rate_hz,
            exact_dt_flicks,
            tick_count: 0,
        })
    }

    /// Whether `rate_hz` divides `FLICKS_PER_SECOND` exactly (integer fast path).
    #[inline]
    pub const fn is_exact_divisor(&self) -> bool {
        self.exact_dt_flicks.is_some()
    }

    /// Exact Flicks timestamp for 1-based tick index `k` with zero cumulative drift.
    #[inline]
    pub const fn next_tick_flicks(&self, k: u64) -> i64 {
        if let Some(dt) = self.exact_dt_flicks {
            let prod = (k as i128) * (dt as i128);
            if prod > i64::MAX as i128 {
                i64::MAX
            } else {
                prod as i64
            }
        } else {
            let num = (k as i128) * (FLICKS_PER_SECOND as i128);
            let q = num / (self.rate_hz as i128);
            if q > i64::MAX as i128 {
                i64::MAX
            } else {
                q as i64
            }
        }
    }

    /// Exact fractional flick remainder `(rem_num, rate_hz)` for tick `k` (`(0, rate_hz)` on the
    /// exact divisor fast path).
    #[inline]
    pub const fn tick_remainder(&self, k: u64) -> (i64, u32) {
        if self.exact_dt_flicks.is_some() {
            (0, self.rate_hz)
        } else {
            let num = (k as i128) * (FLICKS_PER_SECOND as i128);
            let rem = (num % (self.rate_hz as i128)) as i64;
            (rem, self.rate_hz)
        }
    }

    /// Exact nominal step duration in seconds (`1.0 / rate_hz`).
    #[inline]
    pub fn dt_sec(&self) -> f64 {
        1.0 / f64::from(self.rate_hz)
    }

    /// Exact physical time of tick `k` in seconds (`k / rate_hz`).
    #[inline]
    pub fn exact_seconds(&self, k: u64) -> f64 {
        (k as f64) / f64::from(self.rate_hz)
    }

    #[inline]
    pub const fn next_tick_index(&self) -> u64 {
        self.tick_count.saturating_add(1)
    }
}

/// One scheduled multirate event emitted by [`FlicksMultirateScheduler`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StratumEvent {
    pub stratum: ClockStratum,
    pub tick_index: u64,
    pub flicks: i64,
    pub dt_sec: f64,
}

/// Per-stratum tick counts returned in $O(1)$ time by
/// [`FlicksMultirateScheduler::advance_to_flicks_summary`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StratumTickCounts {
    pub micro: u64,
    pub acoustic: u64,
    pub macro_ticks: u64,
    pub optical: u64,
}

impl StratumEvent {
    #[inline]
    pub const fn time(&self) -> Time {
        Time::from_flicks(self.flicks)
    }
}

#[inline]
fn cmp_rational_tick(
    k_a: u64,
    r_a: u32,
    s_a: ClockStratum,
    k_b: u64,
    r_b: u32,
    s_b: ClockStratum,
) -> std::cmp::Ordering {
    let lhs = u128::from(k_a) * u128::from(r_b);
    let rhs = u128::from(k_b) * u128::from(r_a);
    lhs.cmp(&rhs).then_with(|| s_a.cmp(&s_b))
}

#[inline]
fn tick_leq_rational(k: u64, r: u32, target_num: u128, target_den: u128) -> bool {
    u128::from(k) * target_den <= target_num * u128::from(r)
}

/// Flicks-anchored multirate event scheduler driving `Micro` (Chip/EM) -> `Acoustic`
/// (`MultirateDiracPort` + `HybridRoomAcoustics`) -> `Macro` (mechanics/continuum/ports) ->
/// `Optical` (frame boundary) with zero phase drift across both exact Flicks divisors and
/// non-divisor rates (such as `1_000_000 Hz`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlicksMultirateScheduler {
    pub strata: MultirateClockStrata,
    pub optical: StratumClock,
    pub macro_clock: StratumClock,
    pub acoustic: StratumClock,
    pub micro: Option<StratumClock>,
    pub current_flicks: i64,
}

impl Default for FlicksMultirateScheduler {
    fn default() -> Self {
        Self::from_strata(MultirateClockStrata::default())
            .expect("default MultirateClockStrata is valid")
    }
}

impl FlicksMultirateScheduler {
    /// Construct a scheduler from a declarative [`MultirateClockStrata`].
    pub fn from_strata(strata: MultirateClockStrata) -> Result<Self, String> {
        if !strata.is_valid() {
            return Err(format!(
                "MultirateClockStrata rates must all be positive: {strata:?}"
            ));
        }
        let optical = StratumClock::new(ClockStratum::Optical, strata.optical_hz)?;
        let macro_clock = StratumClock::new(ClockStratum::Macro, strata.macro_hz)?;
        let acoustic = StratumClock::new(ClockStratum::Acoustic, strata.acoustic_hz)?;
        let micro = match strata.micro_hz {
            Some(hz) => Some(StratumClock::new(ClockStratum::Micro, hz)?),
            None => None,
        };
        Ok(Self {
            strata,
            optical,
            macro_clock,
            acoustic,
            micro,
            current_flicks: 0,
        })
    }

    /// Compute exact zero-drift Flicks timestamp for 1-based tick `k` at `rate_hz`:
    /// - Fast path (`FLICKS_PER_SECOND % rate_hz == 0`): exact integer `k * (F / rate_hz)`.
    /// - Rational accumulator (`FLICKS_PER_SECOND % rate_hz != 0`): `((k as i128) * F) / rate_hz`.
    #[inline]
    pub const fn next_tick_flicks(rate_hz: u32, tick_index: u64) -> i64 {
        if rate_hz == 0 {
            return 0;
        }
        let r = rate_hz as i64;
        if FLICKS_PER_SECOND % r == 0 {
            let dt = FLICKS_PER_SECOND / r;
            let prod = (tick_index as i128) * (dt as i128);
            if prod > i64::MAX as i128 {
                i64::MAX
            } else {
                prod as i64
            }
        } else {
            let num = (tick_index as i128) * (FLICKS_PER_SECOND as i128);
            let q = num / (rate_hz as i128);
            if q > i64::MAX as i128 {
                i64::MAX
            } else {
                q as i64
            }
        }
    }

    /// Whether all active strata divide `FLICKS_PER_SECOND` and form a nested ultrametric
    /// divisibility chain `optical_hz | macro_hz | acoustic_hz` (and `acoustic_hz | micro_hz`
    /// when `micro_hz` is enabled).
    #[inline]
    pub const fn is_ultrametric_divisor_chain(&self) -> bool {
        let base_exact = self.optical.is_exact_divisor()
            && self.macro_clock.is_exact_divisor()
            && self.acoustic.is_exact_divisor()
            && self.strata.macro_hz.is_multiple_of(self.strata.optical_hz)
            && self.strata.acoustic_hz.is_multiple_of(self.strata.macro_hz);
        match self.micro {
            Some(m) => {
                base_exact
                    && m.is_exact_divisor()
                    && m.rate_hz.is_multiple_of(self.strata.acoustic_hz)
            }
            None => base_exact,
        }
    }

    #[inline]
    pub const fn current_time(&self) -> Time {
        Time::from_flicks(self.current_flicks)
    }

    /// Reset all stratum tick counters and `current_flicks` back to zero.
    pub fn reset(&mut self) {
        self.optical.tick_count = 0;
        self.macro_clock.tick_count = 0;
        self.acoustic.tick_count = 0;
        if let Some(m) = self.micro.as_mut() {
            m.tick_count = 0;
        }
        self.current_flicks = 0;
    }

    /// Peek at the next chronologically earliest [`StratumEvent`] without advancing state.
    pub fn peek_next(&self) -> StratumEvent {
        let s = self.select_earliest_stratum();
        let clk = self.stratum_clock(s);
        let k = clk.next_tick_index();
        StratumEvent {
            stratum: s,
            tick_index: k,
            flicks: clk.next_tick_flicks(k),
            dt_sec: clk.dt_sec(),
        }
    }

    /// Pop and advance the next chronologically earliest [`StratumEvent`].
    pub fn next_event(&mut self) -> StratumEvent {
        let s = self.select_earliest_stratum();
        let clk = self.stratum_clock_mut(s);
        clk.tick_count = clk.tick_count.saturating_add(1);
        let k = clk.tick_count;
        let flicks = clk.next_tick_flicks(k);
        let dt_sec = clk.dt_sec();
        self.current_flicks = self.current_flicks.max(flicks);
        StratumEvent {
            stratum: s,
            tick_index: k,
            flicks,
            dt_sec,
        }
    }

    /// Stream all ordered [`StratumEvent`]s up to and including the next optical frame boundary
    /// `(optical.tick_count + 1) / optical_hz` with zero phase drift.
    pub fn for_each_event_in_optical_frame<F: FnMut(StratumEvent)>(&mut self, mut f: F) {
        let k_opt = self.optical.next_tick_index();
        let target_flicks = self.optical.next_tick_flicks(k_opt);
        self.for_each_event_until_rational(
            u128::from(k_opt),
            u128::from(self.optical.rate_hz),
            target_flicks,
            &mut f,
        );
    }

    /// Emit all ordered [`StratumEvent`]s across one optical frame.
    pub fn advance_optical_frame(&mut self) -> Vec<StratumEvent> {
        let mut events = Vec::new();
        self.for_each_event_in_optical_frame(|ev| events.push(ev));
        events
    }

    /// Emit all ordered [`StratumEvent`]s up to and including the next macro mechanics tick
    /// `(macro_clock.tick_count + 1) / macro_hz` (plus any coincident `Optical` tick).
    pub fn advance_macro_step(&mut self) -> Vec<StratumEvent> {
        let k_macro = self.macro_clock.next_tick_index();
        let target_flicks = self.macro_clock.next_tick_flicks(k_macro);
        let mut events = Vec::new();
        self.for_each_event_until_rational(
            u128::from(k_macro),
            u128::from(self.macro_clock.rate_hz),
            target_flicks,
            &mut |ev| events.push(ev),
        );
        events
    }

    /// Stream all ordered [`StratumEvent`]s whose exact rational timestamp `k / rate_hz` is
    /// `<= target_flicks / FLICKS_PER_SECOND`, advancing `current_flicks` to at least `target_flicks`.
    pub fn for_each_event_until_flicks<F: FnMut(StratumEvent)>(
        &mut self,
        target_flicks: i64,
        mut f: F,
    ) {
        if target_flicks < 0 || target_flicks < self.current_flicks {
            return;
        }
        self.for_each_event_until_rational(
            target_flicks as u128,
            FLICKS_PER_SECOND as u128,
            target_flicks,
            &mut f,
        );
    }

    /// Emit all ordered [`StratumEvent`]s up to `target_flicks`.
    pub fn step_to_flicks(&mut self, target_flicks: i64) -> Vec<StratumEvent> {
        let mut events = Vec::new();
        self.for_each_event_until_flicks(target_flicks, |ev| events.push(ev));
        events
    }

    /// Emit all ordered [`StratumEvent`]s across an arbitrary Flicks window
    /// `(current_flicks, current_flicks + delta_flicks]`.
    pub fn advance_window_flicks(&mut self, delta_flicks: i64) -> Vec<StratumEvent> {
        if delta_flicks <= 0 {
            return Vec::new();
        }
        let target = self.current_flicks.saturating_add(delta_flicks);
        self.step_to_flicks(target)
    }

    /// Closed-form $O(1)$ tick-count advancement to `target_flicks`, updating every stratum's
    /// `tick_count` via exact `u128` rational arithmetic (`k_new = floor(target * rate / F)`)
    /// identically to [`Self::for_each_event_until_flicks`] without looping over MHz/GHz ticks.
    pub fn advance_to_flicks_summary(&mut self, target_flicks: i64) -> StratumTickCounts {
        if target_flicks < 0 || target_flicks < self.current_flicks {
            return StratumTickCounts::default();
        }
        let advance_clock = |clk: &mut StratumClock| -> u64 {
            let k_new = (((target_flicks as u128) * u128::from(clk.rate_hz))
                / (FLICKS_PER_SECOND as u128)) as u64;
            let delta = k_new.saturating_sub(clk.tick_count);
            if k_new > clk.tick_count {
                clk.tick_count = k_new;
            }
            delta
        };
        let counts = StratumTickCounts {
            micro: self.micro.as_mut().map_or(0, advance_clock),
            acoustic: advance_clock(&mut self.acoustic),
            macro_ticks: advance_clock(&mut self.macro_clock),
            optical: advance_clock(&mut self.optical),
        };
        self.current_flicks = self.current_flicks.max(target_flicks);
        counts
    }

    fn for_each_event_until_rational<F: FnMut(StratumEvent)>(
        &mut self,
        target_num: u128,
        target_den: u128,
        target_flicks: i64,
        f: &mut F,
    ) {
        loop {
            let s = self.select_earliest_stratum();
            let clk = self.stratum_clock(s);
            let k = clk.next_tick_index();
            if !tick_leq_rational(k, clk.rate_hz, target_num, target_den) {
                break;
            }
            let ev = self.next_event();
            f(ev);
        }
        self.current_flicks = self.current_flicks.max(target_flicks);
    }

    fn select_earliest_stratum(&self) -> ClockStratum {
        let mut best_s = ClockStratum::Optical;
        let mut best_k = self.optical.next_tick_index();
        let mut best_r = self.optical.rate_hz;

        for clk in [
            Some(&self.macro_clock),
            Some(&self.acoustic),
            self.micro.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            let k = clk.next_tick_index();
            if cmp_rational_tick(k, clk.rate_hz, clk.stratum, best_k, best_r, best_s).is_lt() {
                best_s = clk.stratum;
                best_k = k;
                best_r = clk.rate_hz;
            }
        }
        best_s
    }

    fn stratum_clock(&self, stratum: ClockStratum) -> &StratumClock {
        match stratum {
            ClockStratum::Optical => &self.optical,
            ClockStratum::Macro => &self.macro_clock,
            ClockStratum::Acoustic => &self.acoustic,
            ClockStratum::Micro => self
                .micro
                .as_ref()
                .expect("ClockStratum::Micro selected without micro clock"),
        }
    }

    fn stratum_clock_mut(&mut self, stratum: ClockStratum) -> &mut StratumClock {
        match stratum {
            ClockStratum::Optical => &mut self.optical,
            ClockStratum::Macro => &mut self.macro_clock,
            ClockStratum::Acoustic => &mut self.acoustic,
            ClockStratum::Micro => self
                .micro
                .as_mut()
                .expect("ClockStratum::Micro selected without micro clock"),
        }
    }
}

/// Report from Hannaford–Ryu Time-Domain Passivity Observer scattering-wave clamping.
///
/// **Epistemic / Open Problem #902 Note:** Lean 4 is not installed in this environment.
/// This time-domain passivity controller is a principled approximation for Open Problem #902
/// (nonsmooth asynchronous multirate passivity): it guarantees unconditional discrete passivity
/// on nonsmooth/extrapolated ticks whenever outgoing wave energy covers $\delta E_{\text{spur}}$,
/// at the cost of bounded artificial dissipation $\delta E_{\text{clamped}}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassivityClampReport {
    /// Raw spurious excess energy $\delta E_{\text{spur}} = (E^{n+1} - E^n) + \mathcal{D}_n - W_{\text{ext},n}$ (J).
    pub spurious_energy: f64,
    /// Whether scattering-wave attenuation was triggered ($\delta E_{\text{spur}} > \varepsilon_{\text{tol}}$).
    pub clamped: bool,
    /// Attenuation factor $\gamma_n \in [0, 1]$ applied as $b_k \leftarrow \gamma_n b_k$.
    pub gamma: f64,
    /// Total outgoing scattering-wave energy $\frac{1}{2}\Delta t_m \sum_k \|b_k\|_2^2$ before clamping (J).
    pub outgoing_energy_before: f64,
    /// Total outgoing scattering-wave energy $\frac{1}{2}\Delta t_m \sum_k \|\gamma_n b_k\|_2^2$ after clamping (J).
    pub outgoing_energy_after: f64,
    /// Passive energy removed from outgoing scattering waves $\delta E_{\text{clamped}} \ge 0$ (J).
    pub clamped_energy: f64,
    /// Residual unclamped spurious energy $\max(0, \delta E_{\text{spur}} - \delta E_{\text{clamped}})$ (J).
    pub residual_spurious_energy: f64,
    /// Post-clamp energy balance $(\Delta E - \delta E_{\text{clamped}}) + \mathcal{D}_n - W_{\text{ext},n}$ (J).
    pub post_clamp_balance: f64,
    /// Total non-negative dissipation $\mathcal{D}' = \mathcal{D}_n + \delta E_{\text{clamped}} \ge 0$ (J).
    pub post_clamp_dissipation: f64,
    /// Non-negative entropy production $\Delta S' = (\mathcal{D}_n + \delta E_{\text{clamped}}) / T_{\text{amb}} \ge 0$ (J/K).
    pub post_clamp_entropy_production: f64,
    /// `true` iff post-clamp passivity and non-negative entropy production hold within tolerance.
    pub is_passive: bool,
}

/// Hannaford–Ryu Time-Domain Passivity Observer scattering-wave clamp:
/// computes $\delta E_{\text{spur}} = (E^{n+1} - E^n) + \mathcal{D}_n - W_{\text{ext},n}$; if
/// $\delta E_{\text{spur}} > \varepsilon_{\text{tol}}$, attenuates outgoing scattering waves
/// $b_k \leftarrow \gamma_n b_k$ with
/// $$\gamma_n = \sqrt{\max\!\left(0,\; 1 - \frac{2\,\delta E_{\text{spur}}}{\Delta t_m \sum_k \|b_k\|_2^2 + 10^{-30}}\right)} \in [0, 1],$$
/// guaranteeing unconditional passivity $\Delta E' + \mathcal{D}_n \le W_{\text{ext}}$ (whenever
/// outgoing wave energy covers $\delta E_{\text{spur}}$) and non-negative entropy production
/// $\Delta S' = (\mathcal{D}_n + \delta E_{\text{clamped}}) / T_{\text{amb}} \ge 0$.
pub fn clamp_spurious_port_waves(
    audit: &MultirateEnergyAudit,
    outgoing_waves: &mut [f64],
    dt_macro: f64,
    energy_tol: f64,
) -> PassivityClampReport {
    let ambient_temp_k = if audit.dissipated.is_finite()
        && audit.dissipated > 1e-18
        && audit.min_entropy_production.is_finite()
        && audit.min_entropy_production > 1e-18
    {
        (audit.dissipated / audit.min_entropy_production).max(1e-6)
    } else {
        DEFAULT_AMBIENT_TEMP_K
    };
    clamp_spurious_port_waves_with_temp(audit, outgoing_waves, dt_macro, energy_tol, ambient_temp_k)
}

/// Same as [`clamp_spurious_port_waves`] with an explicit ambient reservoir temperature `ambient_temp_k` (K).
pub fn clamp_spurious_port_waves_with_temp(
    audit: &MultirateEnergyAudit,
    outgoing_waves: &mut [f64],
    dt_macro: f64,
    energy_tol: f64,
    ambient_temp_k: f64,
) -> PassivityClampReport {
    let tol = if energy_tol.is_finite() && energy_tol >= 0.0 {
        energy_tol
    } else {
        0.0
    };
    let dt = if dt_macro.is_finite() && dt_macro > 0.0 {
        dt_macro
    } else {
        0.0
    };
    let t_amb = if ambient_temp_k.is_finite() && ambient_temp_k > 1e-6 {
        ambient_temp_k
    } else {
        DEFAULT_AMBIENT_TEMP_K
    };

    let spurious_energy = audit.spurious_energy();
    let base_diss = if audit.dissipated.is_finite() {
        audit.dissipated.max(0.0)
    } else {
        0.0
    };
    let wave_norm_sq: f64 = outgoing_waves
        .iter()
        .map(|&b| if b.is_finite() { b * b } else { 0.0 })
        .sum();
    let outgoing_energy_before = 0.5 * dt * wave_norm_sq;

    if !spurious_energy.is_finite() {
        for b in outgoing_waves.iter_mut() {
            *b = 0.0;
        }
        let post_diss = base_diss + outgoing_energy_before;
        return PassivityClampReport {
            spurious_energy,
            clamped: true,
            gamma: 0.0,
            outgoing_energy_before,
            outgoing_energy_after: 0.0,
            clamped_energy: outgoing_energy_before,
            residual_spurious_energy: f64::INFINITY,
            post_clamp_balance: f64::INFINITY,
            post_clamp_dissipation: post_diss,
            post_clamp_entropy_production: post_diss / t_amb,
            is_passive: false,
        };
    }

    if spurious_energy <= tol {
        let entropy = base_diss / t_amb;
        return PassivityClampReport {
            spurious_energy,
            clamped: false,
            gamma: 1.0,
            outgoing_energy_before,
            outgoing_energy_after: outgoing_energy_before,
            clamped_energy: 0.0,
            residual_spurious_energy: 0.0,
            post_clamp_balance: spurious_energy,
            post_clamp_dissipation: base_diss,
            post_clamp_entropy_production: entropy,
            is_passive: entropy >= 0.0,
        };
    }

    let denom = dt * wave_norm_sq + 1e-30;
    let gamma = (1.0 - (2.0 * spurious_energy) / denom)
        .max(0.0)
        .sqrt()
        .clamp(0.0, 1.0);
    for b in outgoing_waves.iter_mut() {
        *b = if b.is_finite() { *b * gamma } else { 0.0 };
    }

    let wave_norm_sq_after: f64 = outgoing_waves.iter().map(|&b| b * b).sum();
    let outgoing_energy_after = 0.5 * dt * wave_norm_sq_after;
    let clamped_energy = (outgoing_energy_before - outgoing_energy_after).max(0.0);
    let post_clamp_balance = spurious_energy - clamped_energy;
    let residual_spurious_energy = post_clamp_balance.max(0.0);
    let post_clamp_dissipation = base_diss + clamped_energy;
    let post_clamp_entropy_production = post_clamp_dissipation / t_amb;
    let passivity_eps = tol.max(1e-14 * spurious_energy.abs());
    let is_passive = post_clamp_balance <= passivity_eps
        && residual_spurious_energy <= passivity_eps
        && post_clamp_entropy_production >= 0.0;

    PassivityClampReport {
        spurious_energy,
        clamped: true,
        gamma,
        outgoing_energy_before,
        outgoing_energy_after,
        clamped_energy,
        residual_spurious_energy,
        post_clamp_balance,
        post_clamp_dissipation,
        post_clamp_entropy_production,
        is_passive,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acoustics::modal::ModalField;

    #[test]
    fn multirate_clock_exact_flicks_240hz_to_48khz_zero_drift() {
        let mut clk = MultirateClock::mech_240_audio_48k();
        assert_eq!(clk.dt_macro.flicks(), 2_940_000);
        assert_eq!(clk.dt_micro.flicks(), 14_700);
        assert_eq!(clk.n_sub, 200);
        for _ in 0..2400 {
            clk.advance_macro();
        }
        // Exactly 10 seconds to the single flick (0.0 drift!).
        assert_eq!(clk.current_time.flicks(), 10 * FLICKS_PER_SECOND);
    }

    #[test]
    fn multirate_dirac_port_conserves_joint_energy_and_nonneg_entropy() {
        // Lossless 240 Hz macro mass <-> 48 kHz 3-mode lossless acoustic resonator:
        // |dE_mech + dE_acoust + dE_port + D - W_ext| < 1e-10!
        let mut net = AtomicNetwork::new(2, 1);
        let modal = ModalField::new(
            vec![1800.0, 3400.0, 5900.0],
            vec![0.0, 0.0, 0.0],
            Vec::new(),
            vec![(Port::grounded(1), vec![1.0, 0.7, 0.4])],
            vec![1.0, 1.0, 1.0],
        );
        net.add_modal(modal);
        let mut port = MultirateDiracPort::attach_with_clock(
            net,
            1,
            0.25,
            8.0e3,
            0.0,
            MultirateClock::mech_240_audio_48k(),
        )
        .expect("lossless multirate port");
        port.set_macro_state(0.0, 2.5);
        let mut audio = vec![0.0f32; 200];
        let mut max_bal_err = 0.0f64;
        for _ in 0..20 {
            let audit = port.step_macro(0.0, &mut audio);
            max_bal_err = max_bal_err.max(audit.balance_residual);
            assert!(
                audit.balance_residual < 1e-10,
                "lossless multirate energy drift exceeded 1e-10: {}",
                audit.balance_residual
            );
            assert!(
                audit.z0_power_residual < 1e-12,
                "Z0 symplectic port power invariance violated: {}",
                audit.z0_power_residual
            );
            assert!(audit.min_entropy_production >= 0.0);
        }
        assert!(max_bal_err < 1e-10);

        // Dissipative case: positive coupling damping + modal damping -> strict passivity & S_dot >= 0.
        let mut net_d = AtomicNetwork::new(2, 1);
        net_d.add_modal(ModalField::new(
            vec![1800.0, 3400.0],
            vec![8.0, 14.0],
            Vec::new(),
            vec![(Port::grounded(1), vec![1.0, 0.8])],
            vec![1.0, 1.0],
        ));
        let mut port_d = MultirateDiracPort::attach_with_clock(
            net_d,
            1,
            0.25,
            8.0e3,
            0.35,
            MultirateClock::mech_240_audio_48k(),
        )
        .expect("dissipative multirate port");
        port_d.set_macro_state(0.0, 2.5);
        let mut total_s = 0.0;
        for _ in 0..10 {
            let audit = port_d.step_macro(0.0, &mut audio);
            assert!(audit.h_after <= audit.h_before + 1e-12);
            assert!(audit.dissipated >= 0.0);
            assert!(audit.min_entropy_production >= 0.0);
            assert!(audit.balance_residual < 1e-10);
            total_s += audit.min_entropy_production;
        }
        assert!(
            total_s > 0.0,
            "dissipative port must produce positive entropy"
        );
    }

    #[test]
    fn flicks_scheduler_exact_divisor_chain_60_240_48k_960k() {
        let strata = MultirateClockStrata {
            optical_hz: 60,
            macro_hz: 240,
            acoustic_hz: 48_000,
            micro_hz: Some(960_000),
        };
        let mut sched = FlicksMultirateScheduler::from_strata(strata).expect("valid strata");
        assert!(sched.is_ultrametric_divisor_chain());
        assert_eq!(sched.optical.exact_dt_flicks, Some(11_760_000));
        assert_eq!(sched.macro_clock.exact_dt_flicks, Some(2_940_000));
        assert_eq!(sched.acoustic.exact_dt_flicks, Some(14_700));
        assert_eq!(sched.micro.unwrap().exact_dt_flicks, Some(735));

        let events = sched.advance_optical_frame();
        assert_eq!(sched.current_flicks, 11_760_000);
        // 16_000 micro + 800 acoustic + 4 macro + 1 optical = 16_805 events.
        assert_eq!(events.len(), 16_805);

        let mut counts = [0usize; 4];
        let mut prev_flicks = 0i64;
        for ev in &events {
            assert!(
                ev.flicks >= prev_flicks,
                "events must be non-decreasing in flicks: {} < {}",
                ev.flicks,
                prev_flicks
            );
            prev_flicks = ev.flicks;
            counts[ev.stratum as usize] += 1;
        }
        assert_eq!(counts[ClockStratum::Micro as usize], 16_000);
        assert_eq!(counts[ClockStratum::Acoustic as usize], 800);
        assert_eq!(counts[ClockStratum::Macro as usize], 4);
        assert_eq!(counts[ClockStratum::Optical as usize], 1);

        // Final 4 events at exact frame boundary 11_760_000 must dispatch Micro -> Acoustic -> Macro -> Optical.
        let tail = &events[events.len() - 4..];
        assert_eq!(
            tail.iter()
                .map(|e| (e.stratum, e.flicks))
                .collect::<Vec<_>>(),
            vec![
                (ClockStratum::Micro, 11_760_000),
                (ClockStratum::Acoustic, 11_760_000),
                (ClockStratum::Macro, 11_760_000),
                (ClockStratum::Optical, 11_760_000),
            ]
        );

        // Algebraic composition check: 4 macro steps match 1 optical frame event-for-event.
        let mut sched_macro = FlicksMultirateScheduler::from_strata(strata).expect("valid strata");
        let mut by_macro = Vec::new();
        for _ in 0..4 {
            by_macro.extend(sched_macro.advance_macro_step());
        }
        assert_eq!(by_macro, events);

        // Advance 59 more frames (60 total = exactly 1.0 second = FLICKS_PER_SECOND, 0 flick drift).
        for _ in 0..59 {
            sched.for_each_event_in_optical_frame(|_| {});
        }
        assert_eq!(sched.current_flicks, FLICKS_PER_SECOND);
        assert_eq!(sched.optical.tick_count, 60);
        assert_eq!(sched.macro_clock.tick_count, 240);
        assert_eq!(sched.acoustic.tick_count, 48_000);
        assert_eq!(sched.micro.unwrap().tick_count, 960_000);
    }

    #[test]
    fn flicks_scheduler_non_divisor_1mhz_zero_cumulative_drift_over_10000_ticks() {
        // 1_000_000 Hz does NOT divide FLICKS_PER_SECOND (705_600_000 / 1_000_000 = 705.6).
        assert_ne!(FLICKS_PER_SECOND % 1_000_000, 0);
        let strata = MultirateClockStrata {
            optical_hz: 60,
            macro_hz: 240,
            acoustic_hz: 48_000,
            micro_hz: Some(1_000_000),
        };
        let mut sched = FlicksMultirateScheduler::from_strata(strata).expect("valid 1 MHz strata");
        assert!(!sched.is_ultrametric_divisor_chain());
        let micro_clk = sched.micro.expect("micro clock");
        assert!(!micro_clk.is_exact_divisor());
        assert_eq!(micro_clk.exact_dt_flicks, None);
        assert!((micro_clk.dt_sec() - 1e-6).abs() < 1e-18);

        // Advance exactly 10 ms = 7_056_000 flicks (10_000 micro ticks at 1 MHz).
        let target_10ms = FLICKS_PER_SECOND / 100;
        assert_eq!(target_10ms, 7_056_000);
        let events = sched.step_to_flicks(target_10ms);

        let micro_events: Vec<StratumEvent> = events
            .iter()
            .copied()
            .filter(|e| e.stratum == ClockStratum::Micro)
            .collect();
        assert_eq!(micro_events.len(), 10_000);

        // Every single tick k has exact zero-drift rational floor ((k * F) / 1_000_000),
        // bounded within [0, 1) flick of exact continuous time (k * 705.6), never drifting!
        for ev in &micro_events {
            let expected = FlicksMultirateScheduler::next_tick_flicks(1_000_000, ev.tick_index);
            assert_eq!(ev.flicks, expected);
            assert!((ev.dt_sec - 1e-6).abs() < 1e-18);
            let exact_f = (ev.tick_index as f64) * (FLICKS_PER_SECOND as f64) / 1_000_000.0;
            let err = exact_f - (ev.flicks as f64);
            assert!(
                (-1e-9..1.0).contains(&err),
                "quantization drift out of [0, 1) flick at tick {}: err={err}",
                ev.tick_index
            );
        }

        // At tick 10_000: exact 7_056_000 flicks (0.000000 flick cumulative drift; naive integer
        // dt=705 would have drifted by 6_000 flicks!).
        let last_micro = micro_events.last().copied().unwrap();
        assert_eq!(last_micro.tick_index, 10_000);
        assert_eq!(last_micro.flicks, 7_056_000);
        assert_eq!(micro_clk.tick_remainder(10_000), (0, 1_000_000));
        // Coincident 48 kHz tick at 10 ms (480 / 48_000 = 0.01 s = 7_056_000 flicks): Micro precedes Acoustic.
        assert_eq!(sched.acoustic.tick_count, 480);
        let tail = &events[events.len() - 2..];
        assert_eq!(tail[0].stratum, ClockStratum::Micro);
        assert_eq!(tail[0].flicks, 7_056_000);
        assert_eq!(tail[1].stratum, ClockStratum::Acoustic);
        assert_eq!(tail[1].flicks, 7_056_000);

        // Over 3 optical frames (3 / 60 = 0.05 s = 35_280_000 flicks): exactly 50_000 micro ticks, zero drift.
        sched.reset();
        let mut total_micro = 0u64;
        for _ in 0..3 {
            sched.for_each_event_in_optical_frame(|ev| {
                if ev.stratum == ClockStratum::Micro {
                    total_micro += 1;
                }
            });
        }
        assert_eq!(total_micro, 50_000);
        assert_eq!(sched.current_flicks, 35_280_000);
        assert_eq!(sched.micro.unwrap().next_tick_flicks(50_000), 35_280_000);
    }

    #[test]
    fn passivity_clamp_preserves_smooth_steps_and_enforces_unconditional_passivity_on_nonsmooth_spikes(
    ) {
        // 1. Smooth lossless step from live MultirateDiracPort: balance < 1e-10, clamp stays inactive.
        let mut net = AtomicNetwork::new(2, 1);
        net.add_modal(ModalField::new(
            vec![1600.0, 3100.0],
            vec![0.0, 0.0],
            Vec::new(),
            vec![(Port::grounded(1), vec![1.0, 0.6])],
            vec![1.0, 1.0],
        ));
        let mut port = MultirateDiracPort::attach_with_clock(
            net,
            1,
            0.3,
            6.0e3,
            0.0,
            MultirateClock::mech_240_audio_48k(),
        )
        .expect("smooth multirate port");
        port.set_macro_state(0.0, 1.8);
        let mut audio = vec![0.0f32; 200];
        let smooth_audit = port.step_macro(0.25, &mut audio);
        assert!(smooth_audit.balance_residual < 1e-10);

        let dt_macro = port.clock.dt_macro_sec();
        let mut smooth_waves = [12.0, -8.5, 4.25];
        let smooth_before = smooth_waves;
        let smooth_rep =
            clamp_spurious_port_waves(&smooth_audit, &mut smooth_waves, dt_macro, 1e-10);
        assert!(!smooth_rep.clamped);
        assert_eq!(smooth_rep.gamma, 1.0);
        assert_eq!(smooth_waves, smooth_before);
        assert_eq!(smooth_rep.clamped_energy, 0.0);
        assert!(smooth_rep.is_passive);
        assert!(smooth_rep.post_clamp_entropy_production >= 0.0);

        // 2. Nonsmooth contact/fracture tick with positive spurious energy spike (+0.05 J):
        // outgoing scattering waves are attenuated by exact gamma_n in [0, 1] so passivity holds.
        let nonsmooth_audit = MultirateEnergyAudit {
            h_before: 1.0,
            h_after: 1.04,
            d_e_mech: 0.06,
            d_e_acoust: -0.01,
            d_e_port: 0.0,
            dissipated: 0.01,
            external_work: 0.01, // spurious = (0.06 - 0.01 + 0.0) + 0.01 - 0.01 = +0.05 J!
            balance_residual: 0.05,
            z0_power_residual: 0.0,
            energy_rel_drift: 0.04,
            min_entropy_production: 0.01 / 300.0,
            macro_pos: 0.0,
            macro_vel: 1.0,
            recoil_impulse: 0.0,
            macro_time: Time::from_flicks(2_940_000),
        };
        assert!((nonsmooth_audit.spurious_energy() - 0.05).abs() < 1e-15);

        // Outgoing wave energy = 0.5 * (1/240) * (10^2 + 10^2) = 0.416666... J > 0.05 J.
        let mut waves = [10.0, -10.0];
        let rep = clamp_spurious_port_waves(&nonsmooth_audit, &mut waves, dt_macro, 1e-10);
        assert!(rep.clamped);
        assert!(rep.gamma > 0.0 && rep.gamma < 1.0);
        let expected_gamma = (1.0 - (2.0 * 0.05) / (dt_macro * 200.0 + 1e-30)).sqrt();
        assert!((rep.gamma - expected_gamma).abs() < 1e-14);
        assert!((rep.clamped_energy - 0.05).abs() < 1e-14);
        assert!(rep.post_clamp_balance <= 1e-12);
        assert!(rep.residual_spurious_energy <= 1e-12);
        assert!(rep.is_passive);
        assert!((rep.post_clamp_dissipation - 0.06).abs() < 1e-14);
        // Ambient temp recovered from audit (0.01 / (0.01/300) = 300 K): dS' = 0.06 / 300 = 2e-4 J/K.
        assert!((rep.post_clamp_entropy_production - 0.06 / 300.0).abs() < 1e-14);
        assert!(rep.post_clamp_entropy_production > 0.0);

        // 3. Extreme spike exceeding total outgoing wave energy: saturates cleanly at gamma = 0.
        let mut weak_waves = [1.0, 1.0]; // E_out = 0.5 * (1/240) * 2 = 1/240 J < 0.05 J
        let sat_rep = clamp_spurious_port_waves(&nonsmooth_audit, &mut weak_waves, dt_macro, 1e-10);
        assert!(sat_rep.clamped);
        assert_eq!(sat_rep.gamma, 0.0);
        assert_eq!(weak_waves, [0.0, 0.0]);
        assert_eq!(sat_rep.outgoing_energy_after, 0.0);
        assert!((sat_rep.clamped_energy - dt_macro).abs() < 1e-15);
        assert!(sat_rep.residual_spurious_energy > 0.0);
        assert!(!sat_rep.is_passive);
        assert!(sat_rep.post_clamp_entropy_production > 0.0);

        // 4. Multi-step nonsmooth rollout: cumulative post-clamp energy balance stays <= 0 (unconditional passivity).
        let mut cum_post_balance = 0.0;
        let mut cum_entropy = 0.0;
        for step in 0..20 {
            let spike = 0.01 * ((step % 4 + 1) as f64);
            let step_audit = MultirateEnergyAudit {
                d_e_mech: spike,
                d_e_acoust: 0.0,
                d_e_port: 0.0,
                dissipated: 0.005,
                external_work: 0.005,
                ..nonsmooth_audit
            };
            let mut b = [15.0, -12.0, 8.0];
            let r = clamp_spurious_port_waves(&step_audit, &mut b, dt_macro, 1e-12);
            assert!(r.clamped && r.is_passive);
            cum_post_balance += r.post_clamp_balance;
            cum_entropy += r.post_clamp_entropy_production;
        }
        assert!(cum_post_balance <= 1e-11);
        assert!(cum_entropy > 0.0);
    }

    #[test]
    fn flicks_scheduler_window_composition_peek_and_validation() {
        let invalid = MultirateClockStrata {
            optical_hz: 0,
            macro_hz: 240,
            acoustic_hz: 48_000,
            micro_hz: None,
        };
        assert!(FlicksMultirateScheduler::from_strata(invalid).is_err());

        let strata = MultirateClockStrata::default();
        let mut sched_split = FlicksMultirateScheduler::from_strata(strata).unwrap();
        let mut sched_whole = FlicksMultirateScheduler::from_strata(strata).unwrap();

        let peeked = sched_split.peek_next();
        let first = sched_split.next_event();
        assert_eq!(peeked, first);
        assert_eq!(first.stratum, ClockStratum::Acoustic);
        assert_eq!(first.tick_index, 1);
        assert_eq!(first.flicks, 14_700);
        assert_eq!(first.time(), Time::from_flicks(14_700));
        assert_eq!(sched_split.current_time(), Time::from_flicks(14_700));
        assert!((sched_split.acoustic.exact_seconds(48_000) - 1.0).abs() < 1e-15);
        sched_split.reset();

        // Arbitrary Flicks window additivity: window(a) + window(b) == window(a + b).
        let w1 = 1_500_000i64;
        let w2 = 4_380_000i64;
        let mut split_events = sched_split.advance_window_flicks(w1);
        split_events.extend(sched_split.advance_window_flicks(w2));
        let whole_events = sched_whole.advance_window_flicks(w1 + w2);
        assert_eq!(split_events, whole_events);
        assert_eq!(sched_split.current_flicks, w1 + w2);
        assert_eq!(sched_whole.current_flicks, w1 + w2);
        assert_eq!(sched_whole.current_time(), Time::from_flicks(w1 + w2));
    }
}
