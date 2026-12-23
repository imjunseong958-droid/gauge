//! Atoms 1, 2, 4, and 5 of the unified sound physics kernel (`Storage`, `WaveLine`, `PortLaw`,
//! `Junction`, and `Port`). Atom 3 (`ModalField`) lives in [`crate::atomic::modal`].

use crate::synth::Rng;

/// Port terminal pair `(pos, neg)` referencing Kirchhoff nodes (`0` = ground / reference `0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Port {
    pub pos: usize,
    pub neg: usize,
}

impl Port {
    pub const fn grounded(node: usize) -> Self {
        Self { pos: node, neg: 0 }
    }

    pub const fn diff(pos: usize, neg: usize) -> Self {
        Self { pos, neg }
    }
}

/// Atom 1 kind: 0D lumped Hamiltonian energy storage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StorageKind {
    /// `f = C * de/dt`, stored energy `H = 0.5 * C * e^2`.
    Capacitive { c: f64 },
    /// `e = L * df/dt`, stored energy `H = 0.5 * L * f^2`.
    Inductive { l: f64 },
}

/// Atom 1: 0D lumped Hamiltonian energy storage integrated via exact Implicit Midpoint.
#[derive(Clone, Debug)]
pub struct Storage {
    pub port: Port,
    pub kind: StorageKind,
    pub e_prev: f64,
    pub f_prev: f64,
    pub scale: f64,
}

impl Storage {
    pub fn capacitive(port: Port, c: f64) -> Self {
        Self {
            port,
            kind: StorageKind::Capacitive { c: c.max(1e-12) },
            e_prev: 0.0,
            f_prev: 0.0,
            scale: 1.0,
        }
    }

    pub fn inductive(port: Port, l: f64) -> Self {
        Self {
            port,
            kind: StorageKind::Inductive { l: l.max(1e-12) },
            e_prev: 0.0,
            f_prev: 0.0,
            scale: 1.0,
        }
    }

    /// Exact Implicit Midpoint Norton companion: `f_bar = g * e_bar - i_hist`.
    #[inline]
    pub fn companion(&self, dt: f64) -> (f64, f64) {
        match self.kind {
            StorageKind::Capacitive { c } => {
                let c_eff = (c * self.scale).max(1e-12);
                let g = 2.0 * c_eff / dt;
                (g, g * self.e_prev)
            }
            StorageKind::Inductive { l } => {
                let l_eff = (l * self.scale).max(1e-12);
                let g = dt / (2.0 * l_eff);
                (g, -self.f_prev)
            }
        }
    }

    #[inline]
    pub fn commit(&mut self, e_bar: f64, dt: f64) {
        let (g, i_hist) = self.companion(dt);
        let f_bar = g * e_bar - i_hist;
        match self.kind {
            StorageKind::Capacitive { .. } => {
                self.e_prev = 2.0 * e_bar - self.e_prev;
                self.f_prev = f_bar;
            }
            StorageKind::Inductive { .. } => {
                self.f_prev = 2.0 * f_bar - self.f_prev;
                self.e_prev = e_bar;
            }
        }
    }

    #[inline]
    pub fn energy(&self) -> f64 {
        match self.kind {
            StorageKind::Capacitive { c } => 0.5 * c * self.scale * self.e_prev * self.e_prev,
            StorageKind::Inductive { l } => 0.5 * l * self.scale * self.f_prev * self.f_prev,
        }
    }
}

/// Configuration for a multi-section tapered [`WaveLine`].
#[derive(Clone, Debug, PartialEq)]
pub struct TaperedSpec {
    pub z_base: f64,
    pub areas: Vec<f64>,
    pub total_delay_samples: f64,
    pub loss_gain: f64,
    pub lp_alpha: f64,
    pub burgers: f64,
}

/// Atom 2: 1D hyperbolic scattering transmission line.
#[derive(Clone, Debug)]
pub struct WaveLine {
    pub port_left: Port,
    pub port_right: Port,
    pub z_base: f64,
    pub areas: Vec<f64>,
    fwd: Vec<Vec<f64>>,
    bwd: Vec<Vec<f64>>,
    write_idx: Vec<usize>,
    pub delay_samples: Vec<f64>,
    pub loss_gain: f64,
    pub lp_alpha: f64,
    lp_state_l: f64,
    lp_state_r: f64,
    pub burgers: f64,
    pub b_left_out: f64,
    pub b_right_out: f64,
}

impl WaveLine {
    pub fn uniform(
        port_left: Port,
        port_right: Port,
        z0: f64,
        delay_samples: f64,
        loss_gain: f64,
        lp_alpha: f64,
    ) -> Self {
        let cap = ((delay_samples.ceil() as usize) + 16)
            .next_power_of_two()
            .max(32);
        Self {
            port_left,
            port_right,
            z_base: z0.max(1e-6),
            areas: vec![1.0],
            fwd: vec![vec![0.0; cap]],
            bwd: vec![vec![0.0; cap]],
            write_idx: vec![0],
            delay_samples: vec![delay_samples.max(1.0)],
            loss_gain: loss_gain.clamp(0.0, 1.0),
            lp_alpha: lp_alpha.clamp(0.0, 0.999),
            lp_state_l: 0.0,
            lp_state_r: 0.0,
            burgers: 0.0,
            b_left_out: 0.0,
            b_right_out: 0.0,
        }
    }

    pub fn tapered(port_left: Port, port_right: Port, spec: TaperedSpec) -> Self {
        let n = spec.areas.len().max(1);
        let seg_delay = (spec.total_delay_samples / n as f64).max(1.0);
        let cap = ((seg_delay.ceil() as usize) + 8)
            .next_power_of_two()
            .max(16);
        let clean_areas: Vec<f64> = if spec.areas.is_empty() {
            vec![1.0]
        } else {
            spec.areas.into_iter().map(|a| a.max(1e-3)).collect()
        };
        Self {
            port_left,
            port_right,
            z_base: spec.z_base.max(1e-6),
            areas: clean_areas,
            fwd: vec![vec![0.0; cap]; n],
            bwd: vec![vec![0.0; cap]; n],
            write_idx: vec![0; n],
            delay_samples: vec![seg_delay; n],
            loss_gain: spec.loss_gain.clamp(0.0, 1.0),
            lp_alpha: spec.lp_alpha.clamp(0.0, 0.999),
            lp_state_l: 0.0,
            lp_state_r: 0.0,
            burgers: spec.burgers.max(0.0),
            b_left_out: 0.0,
            b_right_out: 0.0,
        }
    }

    /// Update total delay across all sections (clamped safely to allocated ring capacity).
    pub fn set_total_delay(&mut self, total_delay_samples: f64) {
        let n = self.areas.len().max(1);
        let seg_d = (total_delay_samples / n as f64).max(1.0);
        let max_d = (self.fwd[0].len() - 3) as f64;
        self.delay_samples.fill(seg_d.min(max_d));
    }

    #[inline]
    pub fn z_left(&self) -> f64 {
        self.z_base / self.areas[0]
    }

    #[inline]
    pub fn z_right(&self) -> f64 {
        self.z_base / self.areas[self.areas.len() - 1]
    }

    #[inline]
    fn read_frac(buf: &[f64], w: usize, delay: f64) -> f64 {
        let mask = buf.len() - 1;
        let max_d = (buf.len() - 3) as f64;
        let d = delay.clamp(1.0, max_d);
        let di = d.floor() as usize;
        let frac = d - di as f64;
        let i0 = w.wrapping_sub(di) & mask;
        let i1 = w.wrapping_sub(di + 1) & mask;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    pub fn prepare(&mut self) {
        let n = self.areas.len();
        let raw_l = Self::read_frac(&self.bwd[0], self.write_idx[0], self.delay_samples[0]);
        let mut d_r = self.delay_samples[n - 1];
        if self.burgers > 0.0 {
            let peek = Self::read_frac(&self.fwd[n - 1], self.write_idx[n - 1], d_r);
            let p_scale = if n > 1 {
                1.0 / self.areas[n - 1].sqrt()
            } else {
                1.0
            };
            d_r = (d_r - self.burgers * (peek * p_scale).clamp(-2.5, 2.5))
                .clamp(1.0, (self.fwd[n - 1].len() - 3) as f64);
        }
        let raw_r = Self::read_frac(&self.fwd[n - 1], self.write_idx[n - 1], d_r);
        let (p_l, p_r) = if n > 1 {
            (
                raw_l / self.areas[0].sqrt(),
                raw_r / self.areas[n - 1].sqrt(),
            )
        } else {
            (raw_l, raw_r)
        };

        self.lp_state_l = (1.0 - self.lp_alpha) * p_l + self.lp_alpha * self.lp_state_l;
        self.lp_state_r = (1.0 - self.lp_alpha) * p_r + self.lp_alpha * self.lp_state_r;
        self.b_left_out = self.loss_gain * self.lp_state_l;
        self.b_right_out = self.loss_gain * self.lp_state_r;
    }

    #[inline]
    pub fn companions(&self) -> ((f64, f64), (f64, f64)) {
        let gl = 1.0 / self.z_left();
        let gr = 1.0 / self.z_right();
        ((gl, gl * self.b_left_out), (gr, gr * self.b_right_out))
    }

    pub fn commit(&mut self, e_left: f64, e_right: f64) {
        let a_left = 2.0 * e_left - self.b_left_out;
        let a_right = 2.0 * e_right - self.b_right_out;
        let n = self.areas.len();
        if n == 1 {
            let mask = self.fwd[0].len() - 1;
            let w = (self.write_idx[0] + 1) & mask;
            self.fwd[0][w] = a_left;
            self.bwd[0][w] = a_right;
            self.write_idx[0] = w;
            return;
        }

        debug_assert!(n <= 64);
        let mut next_fwd = [0.0f64; 64];
        let mut next_bwd = [0.0f64; 64];
        // Power-normalized boundary waves: f_tilde = sqrt(S) * f_pressure -> strictly passive under time-varying S_i!
        next_fwd[0] = a_left * self.areas[0].sqrt();
        next_bwd[n - 1] = a_right * self.areas[n - 1].sqrt();

        for i in 0..(n - 1) {
            let mut df = self.delay_samples[i];
            if self.burgers > 0.0 {
                let p_est =
                    Self::read_frac(&self.fwd[i], self.write_idx[i], df) / self.areas[i].sqrt();
                df = (df - (self.burgers / n as f64) * p_est.clamp(-2.5, 2.5))
                    .clamp(1.0, (self.fwd[i].len() - 3) as f64);
            }
            let f_in = Self::read_frac(&self.fwd[i], self.write_idx[i], df);
            let b_in = Self::read_frac(
                &self.bwd[i + 1],
                self.write_idx[i + 1],
                self.delay_samples[i + 1],
            );
            let s_i = self.areas[i];
            let s_next = self.areas[i + 1];
            let k = (s_i - s_next) / (s_i + s_next);
            let c = (1.0 - k * k).max(0.0).sqrt();
            let seg_damp = 0.9996;
            next_fwd[i + 1] = seg_damp * (c * f_in - k * b_in);
            next_bwd[i] = seg_damp * (k * f_in + c * b_in);
        }

        for i in 0..n {
            let mask = self.fwd[i].len() - 1;
            let w = (self.write_idx[i] + 1) & mask;
            self.fwd[i][w] = next_fwd[i];
            self.bwd[i][w] = next_bwd[i];
            self.write_idx[i] = w;
        }
    }
}

/// Atom 4 kind: Constitutive effort-flow port law (`f = phi(e, state, ctrl)`).
#[derive(Clone, Debug)]
pub enum PortLawKind {
    LinearConductance {
        g: f64,
    },
    FlowSource {
        value: f64,
    },
    /// Nonlinear `tanh` BJT pair with strictly monotone & globally passive mismatch `asym`.
    TanhJunction {
        i_sat: f64,
        v_t: f64,
        bias: f64,
        asym: f64,
    },
    JfetChannel {
        g_max: f64,
        ctrl: f64,
        asym: f64,
    },
    /// González Discrete-Gradient Hertz / non-tensile Hunt–Crossley unilateral contact.
    UnilateralContact {
        stiffness: f64,
        alpha: f64,
        beta: f64,
        gap: f64,
        disp: f64,
        drive_pos: f64,
        drive_vel: f64,
        rattle_gain: f64,
    },
    /// Stribeck / Friedlander bow friction with thermal rosin softening & bow-hair grain.
    StribeckFriction {
        v_bow: f64,
        f_normal: f64,
        v_scale: f64,
        mu_static: f64,
        mu_dyn: f64,
        rosin_noise: f64,
        thermal_state: f64,
    },
    /// Passive Bernoulli aeroacoustic valve with colored Reynolds-scaled jet turbulence.
    BernoulliValve {
        p_supply: f64,
        p_close: f64,
        y_rest: f64,
        zeta: f64,
        turbulence: f64,
        y_mod: f64,
    },
    /// Jiles–Atherton magnetic transformer / tape core hysteresis branch (`B = mu_0 (H + M)`).
    /// Strictly passive (`g_loss > 0`, bounded susceptibility `M_s/(3a) < 1/L_sat`) with real B–H loop.
    MagneticCore {
        /// Small-signal unsaturated inductance `L_0` (H).
        l_unsat: f64,
        /// Ratio `L_0 / L_sat - 1` (`> 0`, e.g. `6.0` for vintage audio iron).
        mu_ratio: f64,
        /// Saturation flux scale `phi_s` (Wb).
        phi_sat: f64,
        /// Domain-wall pinning / coercivity width `k_pin` in `[0.02, 1.5]`.
        k_pin: f64,
        /// Reversible wall-bending fraction `c_rev` in `[0.05, 0.95]`.
        c_rev: f64,
        /// Core eddy-current shunt loss conductance `g_loss` (S).
        g_loss: f64,
        /// Integrated flux linkage `Phi` and magnetization state `M`.
        flux: f64,
        mag: f64,
    },
    /// Vacuum-tube triode nonlinear plate/grid conduction with asymmetric soft clipping and
    /// positive-swing grid current (`f(0) == 0`, `df/de > 0` everywhere -> globally passive).
    TriodeValve {
        /// Small-signal plate conductance `g_plate` (S).
        g_plate: f64,
        /// Saturation voltage scale `v_sat` (V).
        v_sat: f64,
        /// Cutoff/clipping asymmetry in `[-0.45, 0.45]`.
        asym: f64,
        /// Grid conduction knee voltage `v_grid_knee` (> 0).
        v_grid_knee: f64,
        /// Grid-current shunt conductance above knee `g_grid` (>= 0).
        g_grid: f64,
    },
    /// LA-2A T4B electroluminescent + CdS photoresistor dual-time-constant optical attenuator.
    OptoCell {
        /// Dark (unilluminated) conductance `g_dark` (S).
        g_dark: f64,
        /// Maximum illuminated shunt conductance `g_max` (S).
        g_max: f64,
        /// Optical illumination threshold `v_thresh` (> 0).
        v_thresh: f64,
        /// Photoresistor gamma exponent (typically `1.2..1.8`).
        gamma: f64,
        /// Attack time constant (s, ~0.010).
        tau_attack: f64,
        /// Fast initial release time constant (s, ~0.060).
        tau_fast: f64,
        /// Slow tail release time constant (s, ~0.800).
        tau_slow: f64,
        /// Blend fraction of slow optical memory in `[0, 1]`.
        slow_mix: f64,
        /// Optional external sidechain drive override (if `>= 0`, overrides self-detection).
        sidechain_drive: f64,
        /// Internal fast and slow optical phosphor states.
        env_fast: f64,
        env_slow: f64,
    },
}

/// Atom 4 instance binding a [`PortLawKind`] to a [`Port`] with deterministic per-port PRNG.
#[derive(Clone, Debug)]
pub struct PortLaw {
    pub port: Port,
    pub kind: PortLawKind,
    pub rng: Rng,
    /// Enable Track 7A Passive Implicit ADAA1 (symmetric) / Ramp-Conductance ADAA (asymmetric).
    pub adaa: bool,
    e_prev: f64,
    noise_sample: f64,
    turb_lp: f64,
}

impl PortLaw {
    pub fn new(port: Port, kind: PortLawKind, seed: u64) -> Self {
        Self {
            port,
            kind,
            rng: Rng::new(seed),
            adaa: false,
            e_prev: 0.0,
            noise_sample: 0.0,
            turb_lp: 0.0,
        }
    }

    /// Enable or disable midpoint-centered passive antiderivative antialiasing on this port law.
    pub fn with_adaa(mut self, enabled: bool) -> Self {
        self.adaa = enabled;
        self
    }

    #[inline]
    pub fn is_nonlinear(&self) -> bool {
        !matches!(
            self.kind,
            PortLawKind::LinearConductance { .. } | PortLawKind::FlowSource { .. }
        )
    }

    #[inline]
    pub fn prepare_noise(&mut self) {
        let needs_noise = match self.kind {
            PortLawKind::UnilateralContact { rattle_gain, .. } => rattle_gain != 0.0,
            PortLawKind::StribeckFriction { rosin_noise, .. } => rosin_noise != 0.0,
            PortLawKind::BernoulliValve { turbulence, .. } => turbulence != 0.0,
            _ => false,
        };
        if !needs_noise {
            return;
        }
        let raw = self.rng.bipolar();
        self.noise_sample = raw;
        self.turb_lp = 0.32 * raw + 0.68 * self.turb_lp;
    }

    #[inline]
    fn pow_alpha(x: f64, alpha: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else if (alpha - 1.5).abs() < 1e-12 {
            x * x.sqrt()
        } else {
            x.powf(alpha)
        }
    }

    /// Evaluate `(f(e), df/de)` for nonlinear port laws at midpoint effort `e = e_pos - e_neg`.
    #[inline]
    pub fn eval_nl(&self, e: f64, dt: f64) -> (f64, f64) {
        match self.kind {
            PortLawKind::TanhJunction {
                i_sat,
                v_t,
                bias,
                asym,
            } => {
                let a = asym.clamp(-0.35, 0.35);
                if self.adaa {
                    if a.abs() < 1e-12 {
                        return crate::atomic::adaa::eval_tanh_adaa1_sym(
                            e,
                            self.e_prev,
                            i_sat,
                            v_t,
                            bias,
                        );
                    }
                    return crate::atomic::adaa::eval_ramp_conductance_adaa(
                        e,
                        self.e_prev,
                        |u_e| {
                            let u = ((u_e - bias) / v_t).clamp(-20.0, 20.0);
                            let t = u.tanh();
                            let sech2 = (1.0 - t * t).max(1e-12);
                            let denom = (1.0 - a * t).max(0.2);
                            let scale = 1.0 - a * a;
                            (
                                i_sat * scale * (t / denom),
                                (i_sat / v_t) * scale * sech2 / (denom * denom),
                            )
                        },
                    );
                }
                let u = ((e - bias) / v_t).clamp(-20.0, 20.0);
                let t = u.tanh();
                let sech2 = (1.0 - t * t).max(1e-12);
                if a.abs() < 1e-12 {
                    (i_sat * t, (i_sat / v_t) * sech2)
                } else {
                    let denom = (1.0 - a * t).max(0.2);
                    let scale = 1.0 - a * a;
                    let f = i_sat * scale * (t / denom);
                    let df = (i_sat / v_t) * scale * sech2 / (denom * denom);
                    (f, df)
                }
            }
            PortLawKind::JfetChannel { g_max, ctrl, asym } => {
                let c = ctrl.clamp(0.0, 0.96);
                let g = g_max * (1.0 - c) * (1.0 - c);
                let sat = (e * 1.6).tanh();
                let dsat = 1.6 * (1.0 - sat * sat);
                let f = g * (e + asym * e * sat);
                let df = g * (1.0 + asym * (sat + e * dsat));
                (f, df.max(1e-9))
            }
            PortLawKind::UnilateralContact {
                stiffness,
                alpha,
                beta,
                gap,
                disp,
                drive_pos,
                drive_vel,
                rattle_gain,
            } => {
                let v_rel = e - drive_vel;
                let d0 = disp - drive_pos;
                let d1 = d0 + dt * v_rel;
                let delta0 = (d0 - gap).max(0.0);
                let delta1 = (d1 - gap).max(0.0);

                if delta0 == 0.0 && delta1 == 0.0 {
                    return (0.0, 0.0);
                }

                let inv_ap1 = 1.0 / (alpha + 1.0);
                let dd = d1 - d0;
                let (f_cons, df_cons) = if dd.abs() > 1e-11 {
                    let p0 = Self::pow_alpha(delta0, alpha);
                    let p1 = Self::pow_alpha(delta1, alpha);
                    let phi0 = stiffness * delta0 * p0 * inv_ap1;
                    let phi1 = stiffness * delta1 * p1 * inv_ap1;
                    let fc = (phi1 - phi0) / dd;
                    let dphi1_de = stiffness * p1 * dt;
                    let dfc = (dphi1_de * dd - (phi1 - phi0) * dt) / (dd * dd);
                    (fc, dfc.max(0.0))
                } else {
                    let delta_mid = (0.5 * (d0 + d1) - gap).max(0.0);
                    let pm = Self::pow_alpha(delta_mid, alpha);
                    let fc = stiffness * pm;
                    let dfc = if delta_mid > 1e-15 {
                        stiffness * alpha * (pm / delta_mid) * (0.5 * dt)
                    } else {
                        0.0
                    };
                    (fc, dfc.max(0.0))
                };

                if beta <= 0.0 && rattle_gain <= 0.0 {
                    return (f_cons, df_cons);
                }

                let delta_mid = (0.5 * (d0 + d1) - gap).max(0.0);
                let k_mid = stiffness * Self::pow_alpha(delta_mid, alpha);
                let f_damp = beta * k_mid * v_rel;
                let df_damp = beta * k_mid;
                let f_hc = f_cons + f_damp;
                if f_hc <= 0.0 {
                    return (0.0, 0.0);
                }
                let rattle_mul = 1.0 + rattle_gain * self.noise_sample;
                let f_tot = f_cons * rattle_mul + f_damp;
                // Exact Jacobian including rattle multiplier -> quadratic Newton convergence!
                let df_tot = (df_cons * rattle_mul + df_damp).max(0.0);
                (f_tot, df_tot)
            }
            PortLawKind::StribeckFriction {
                v_bow,
                f_normal,
                v_scale,
                mu_static,
                mu_dyn,
                rosin_noise,
                thermal_state,
            } => {
                if f_normal <= 1e-12 {
                    return (0.0, 0.0);
                }
                let mu_s_eff = mu_dyn + (mu_static - mu_dyn) / (1.0 + 0.18 * thermal_state);
                let vr = e - v_bow;
                let inv_s = 1.0 / v_scale.max(1e-4);
                let u = vr * inv_s;
                let a = u.abs();
                let exp_term = (-a).exp();
                let tanh_u = (2.5 * u).tanh();
                let mu = (mu_dyn + (mu_s_eff - mu_dyn) * exp_term) * tanh_u;
                let dtanh = 2.5 * inv_s * (1.0 - tanh_u * tanh_u);
                let dexp = if vr >= 0.0 { -inv_s } else { inv_s } * exp_term;
                let dmu = (mu_dyn + (mu_s_eff - mu_dyn) * exp_term) * dtanh
                    + (mu_s_eff - mu_dyn) * dexp * tanh_u;
                let grain = rosin_noise * f_normal * (0.15 + vr.abs()) * self.turb_lp;
                (f_normal * mu + grain, f_normal * dmu)
            }
            PortLawKind::BernoulliValve {
                p_supply,
                p_close,
                y_rest,
                zeta,
                turbulence,
                y_mod,
            } => {
                let dp = p_supply - e;
                let y = (y_rest + y_mod - dp / p_close.max(1e-4)).clamp(0.0, 2.0);
                let adp = dp.abs() + 1e-6;
                let sq = adp.sqrt();
                let sgn = if dp >= 0.0 { 1.0 } else { -1.0 };
                let u_flow = zeta * y * sgn * sq;
                let re_scale = 1.0 / (y + 0.12).sqrt();
                let turb = turbulence * u_flow.abs() * re_scale * self.turb_lp;
                let dy_ddp = if y > 0.0 && y < 2.0 {
                    -1.0 / p_close.max(1e-4)
                } else {
                    0.0
                };
                let du_ddp = zeta * (dy_ddp * sgn * sq + 0.5 * y / sq);
                (-(u_flow + turb), du_ddp)
            }
            PortLawKind::MagneticCore {
                l_unsat,
                mu_ratio,
                phi_sat,
                k_pin,
                c_rev,
                g_loss,
                flux,
                mag,
            } => {
                let l0 = l_unsat.max(1e-6);
                let mr = mu_ratio.max(0.05);
                let ps = phi_sat.max(1e-5);
                let inv_l_sat = (1.0 + mr) / l0;
                // Calibrate Langevin parameters so max_x dM_an/dPhi = mr / l0 < inv_l_sat strictly!
                let m_s = 3.0 * mr * ps / l0;
                let inv_a = 1.0 / ps;
                let phi_mid = flux + 0.5 * dt * e;
                let x = (phi_mid * inv_a).clamp(-30.0, 30.0);
                let (lan, dlan) = Self::langevin(x);
                let m_an = m_s * lan;
                let dm_an_dphi = m_s * inv_a * dlan;
                let dphi = dt * e;
                let diff = m_an - mag;
                let align = if dphi * diff > 0.0 { 1.0 } else { 0.0 };
                let c = c_rev.clamp(0.05, 0.98);
                let pin_step = ((1.0 - c) * align * (dphi.abs() / (k_pin.max(0.02) * ps))).min(1.0);
                let blend = (c + pin_step * (1.0 - c)).min(1.0);
                let m_mid = mag + 0.5 * blend * diff;
                let f = g_loss.max(0.0) * e + inv_l_sat * phi_mid - m_mid;
                // Strictly positive differential conductance: inv_l_sat - dm_an_dphi >= 1/l0 > 0!
                let df_dphi = (inv_l_sat - 0.5 * blend * dm_an_dphi).max(1.0 / l0);
                let df = g_loss.max(0.0) + 0.5 * dt * df_dphi;
                (f, df)
            }
            PortLawKind::TriodeValve {
                g_plate,
                v_sat,
                asym,
                v_grid_knee,
                g_grid,
            } => {
                let eval_triode = |ev: f64| -> (f64, f64) {
                    let vs = v_sat.max(0.05);
                    let gp = g_plate.max(1e-6);
                    let a = asym.clamp(-0.45, 0.45);
                    let u = (ev / vs).clamp(-20.0, 20.0);
                    let t = u.tanh();
                    let sech2 = (1.0 - t * t).max(1e-12);
                    let denom = (1.0 - a * t).max(0.2);
                    let scale = 1.0 - a * a;
                    let f_plate = gp * vs * scale * (t / denom);
                    let df_plate = gp * scale * sech2 / (denom * denom);
                    let gg = g_grid.max(0.0);
                    if gg <= 1e-12 {
                        (f_plate, df_plate)
                    } else {
                        let s_w = 0.25 * vs;
                        let z = ((ev - v_grid_knee) / s_w).clamp(-30.0, 30.0);
                        let z0 = (-v_grid_knee / s_w).clamp(-30.0, 30.0);
                        let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                        let sp0 = if z0 > 20.0 { z0 } else { z0.exp().ln_1p() };
                        let sig = 1.0 / (1.0 + (-z).exp());
                        let f_grid = gg * s_w * (sp - sp0);
                        let df_grid = gg * sig;
                        (f_plate + f_grid, df_plate + df_grid)
                    }
                };
                if self.adaa {
                    crate::atomic::adaa::eval_ramp_conductance_adaa(e, self.e_prev, eval_triode)
                } else {
                    eval_triode(e)
                }
            }
            PortLawKind::OptoCell {
                g_dark,
                g_max,
                v_thresh,
                gamma,
                slow_mix,
                env_fast,
                env_slow,
                ..
            } => {
                let sm = slow_mix.clamp(0.0, 1.0);
                let lum = ((1.0 - sm) * env_fast + sm * env_slow).max(0.0);
                let norm = lum / (lum + v_thresh.max(1e-4));
                let g = g_dark.max(1e-9) + g_max.max(0.0) * norm.powf(gamma.clamp(0.5, 3.0));
                (g * e, g)
            }
            PortLawKind::LinearConductance { g } => (g * e, g),
            PortLawKind::FlowSource { value } => (-value, 0.0),
        }
    }

    /// Exact Langevin function `L(x) = coth(x) - 1/x` and its derivative `L'(x)` with smooth
    /// Taylor expansion near `x = 0` (`|x| < 1e-3`).
    #[inline]
    fn langevin(x: f64) -> (f64, f64) {
        crate::atomic::adaa::langevin_and_deriv(x)
    }

    pub fn commit(&mut self, e_bar: f64, dt: f64) {
        if self.adaa {
            self.e_prev = 2.0 * e_bar - self.e_prev;
        }
        match &mut self.kind {
            PortLawKind::UnilateralContact {
                disp,
                drive_pos,
                drive_vel,
                ..
            } => {
                *disp += dt * e_bar;
                *drive_pos += dt * *drive_vel;
            }
            PortLawKind::StribeckFriction {
                v_bow,
                f_normal,
                thermal_state,
                ..
            } => {
                let power = (*f_normal * (e_bar - *v_bow).abs()).min(20.0);
                let alpha = (dt / 0.015).min(1.0);
                *thermal_state += alpha * (power - *thermal_state);
            }
            PortLawKind::MagneticCore {
                l_unsat,
                mu_ratio,
                phi_sat,
                k_pin,
                c_rev,
                flux,
                mag,
                ..
            } => {
                let l0 = l_unsat.max(1e-6);
                let mr = mu_ratio.max(0.05);
                let ps = phi_sat.max(1e-5);
                let m_s = 3.0 * mr * ps / l0;
                let dphi = dt * e_bar;
                *flux += dphi;
                let x = (*flux / ps).clamp(-30.0, 30.0);
                let (lan, _) = Self::langevin(x);
                let m_an = m_s * lan;
                let diff = m_an - *mag;
                let align = if dphi * diff > 0.0 { 1.0 } else { 0.0 };
                let c = c_rev.clamp(0.05, 0.98);
                let pin_step = ((1.0 - c) * align * (dphi.abs() / (k_pin.max(0.02) * ps))).min(1.0);
                let blend = (c + pin_step * (1.0 - c)).min(1.0);
                *mag += blend * diff;
            }
            PortLawKind::OptoCell {
                tau_attack,
                tau_fast,
                tau_slow,
                sidechain_drive,
                env_fast,
                env_slow,
                ..
            } => {
                let level = if *sidechain_drive >= 0.0 {
                    *sidechain_drive
                } else {
                    e_bar.abs()
                };
                let a_att = 1.0 - (-dt / tau_attack.max(1e-4)).exp();
                let a_fast = 1.0 - (-dt / tau_fast.max(1e-3)).exp();
                let a_slow = 1.0 - (-dt / tau_slow.max(5e-3)).exp();
                let cf = if level > *env_fast { a_att } else { a_fast };
                let cs = if level > *env_slow { a_att } else { a_slow };
                *env_fast += cf * (level - *env_fast);
                *env_slow += cs * (level - *env_slow);
            }
            _ => {}
        }
    }

    pub fn potential_energy(&self) -> f64 {
        match self.kind {
            PortLawKind::UnilateralContact {
                stiffness,
                alpha,
                gap,
                disp,
                drive_pos,
                ..
            } => {
                let delta = (disp - drive_pos - gap).max(0.0);
                stiffness * delta.powf(alpha + 1.0) / (alpha + 1.0)
            }
            PortLawKind::MagneticCore {
                l_unsat,
                mu_ratio,
                flux,
                mag,
                ..
            } => {
                let l0 = l_unsat.max(1e-6);
                let inv_l_sat = (1.0 + mu_ratio.max(0.05)) / l0;
                // Stored magnetic co-energy lower bound (>= 0).
                (0.5 * inv_l_sat * flux * flux - flux * mag).max(0.0)
            }
            _ => 0.0,
        }
    }
}

/// Atom 5: Power-conserving Dirac / scattering interconnection (`e_a f_a + e_b f_b = 0`).
#[derive(Clone, Debug)]
pub enum Junction {
    Transformer { a: Port, b: Port, ratio: f64 },
    Gyrator { a: Port, b: Port, g: f64 },
    OrthogonalScatter { endpoints: Vec<(usize, bool)> },
}
