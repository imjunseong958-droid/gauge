//! Stratified non-monotone time warps decoupling observer (video/camera) time from world
//! (simulation/entity) proper time.
//!
//! Unlike [`crate::ClockMorphism`], which models invertible monotone clock maps in
//! $\mathrm{Diff}^+(\mathbb{R})$, a [`TimeWarp`] $\omega: T_{\text{obs}} \to T_{\text{world}}$
//! admits **Whitney 1D fold singularities** ($\dot{\omega}(t) = 0$) and **orientation reversals**
//! ($\dot{\omega}(t) < 0$):
//! - **Bullet-time** ($\dot{\omega} = 0$ on a freeze plateau while the camera keeps moving on
//!   observer time);
//! - **Rewind / oscillation** ($\dot{\omega} < 0$ turning a world event backwards);
//! - **Per-entity time dilation** via exact composition $\omega_i = \omega_i^e \circ \omega$.
//!
//! Because every segment interpolation kernel (`Linear`, `Hold`, `QuadEaseIn`, `QuadEaseOut`,
//! `Smoothstep`) is itself monotone on $[0, 1]$, every critical point lies at an explicit knot or
//! on a constant plateau. This decomposes $\omega$ into maximal monotone/freeze [`Stratum`] pieces
//! and yields an exact set-valued inverse [`TimeWarp::preimage`] (returning instants and freeze
//! intervals where a world event $\tau^*$ is observed) together with the exact analytical time
//! derivative [`TimeWarp::rate_at`] needed for Maurer–Cartan twist pullback on $T(SE(3))$.

use crate::time::{Time, FLICKS_PER_SECOND, MAX_TIME};

/// Interpolation kernel on a [`TimeWarp`] segment $[t_k, t_{k+1}]$.
///
/// Every variant is monotone non-decreasing on $u \in [0, 1]$ with $s(0) = 0$ and $s(1) = 1$
/// (except [`WarpInterp::Hold`], which holds $\tau_k$ constantly with $\dot{\omega} = 0$).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WarpInterp {
    /// Constant rate $\Delta\tau / \Delta t$: $s(u) = u$, $s'(u) = 1$.
    #[default]
    Linear,
    /// Constant freeze at the left knot's world time: $s(u) = 0$, $s'(u) = 0$.
    Hold,
    /// $C^1$ acceleration out of a freeze: $s(u) = u^2$, $s'(0) = 0$, $s'(1) = 2$.
    QuadEaseIn,
    /// $C^1$ deceleration into a freeze: $s(u) = 2u - u^2$, $s'(0) = 2$, $s'(1) = 0$.
    QuadEaseOut,
    /// $C^1$ smooth ramp with zero endpoint derivatives: $s(u) = 3u^2 - 2u^3$, $s'(u) = 6u(1-u)$.
    Smoothstep,
}

impl WarpInterp {
    /// Normalized progression $s(u) \in [0, 1]$ for $u \in [0, 1]$.
    #[inline]
    pub fn eval(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::Hold => 0.0,
            Self::QuadEaseIn => u * u,
            Self::QuadEaseOut => u * (2.0 - u),
            Self::Smoothstep => u * u * (3.0 - 2.0 * u),
        }
    }

    /// Exact derivative $s'(u)$ for $u \in [0, 1]$.
    #[inline]
    pub fn deriv(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Self::Linear => 1.0,
            Self::Hold => 0.0,
            Self::QuadEaseIn => 2.0 * u,
            Self::QuadEaseOut => 2.0 * (1.0 - u),
            Self::Smoothstep => 6.0 * u * (1.0 - u),
        }
    }

    /// Exact inverse $u \in [0, 1]$ solving $s(u) = y$ for $y \in [0, 1]$ (`None` for [`Self::Hold`]).
    pub fn invert(self, y: f64) -> Option<f64> {
        if matches!(self, Self::Hold) || !y.is_finite() {
            return None;
        }
        let y = y.clamp(0.0, 1.0);
        match self {
            Self::Linear => Some(y),
            Self::Hold => None,
            Self::QuadEaseIn => Some(y.sqrt()),
            Self::QuadEaseOut => Some(1.0 - (1.0 - y).max(0.0).sqrt()),
            Self::Smoothstep => {
                // Monotone bisection on [0, 1]: 54 iterations reaches IEEE-754 f64 ulp precision
                // without trigonometric cancellation near u = 0 or u = 1.
                let mut lo = 0.0f64;
                let mut hi = 1.0f64;
                for _ in 0..54 {
                    let mid = 0.5 * (lo + hi);
                    if Self::Smoothstep.eval(mid) < y {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                Some(0.5 * (lo + hi))
            }
        }
    }
}

/// One control knot of a piecewise [`TimeWarp`]: at observer time `obs`, world time is `world`,
/// and the segment running to the next knot uses `interp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpKnot {
    pub obs: Time,
    pub world: Time,
    pub interp: WarpInterp,
}

impl WarpKnot {
    pub const fn new(obs: Time, world: Time, interp: WarpInterp) -> Self {
        Self { obs, world, interp }
    }
}

/// Qualitative orientation of a maximal stratum of a [`TimeWarp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StratumKind {
    /// Strictly increasing ($\dot{\omega} > 0$ on the interior).
    Forward,
    /// Strictly decreasing ($\dot{\omega} < 0$ on the interior).
    Backward,
    /// Constant world time ($\dot{\omega} = 0$ everywhere on the stratum).
    Freeze,
}

/// One maximal monotone or freeze stratum on `[obs_start, obs_end]` mapping to
/// `[world_start, world_end]` (with `world_start > world_end` when `Backward`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stratum {
    pub obs_start: f64,
    pub obs_end: f64,
    pub world_start: f64,
    pub world_end: f64,
    pub kind: StratumKind,
}

/// One connected component of the set-valued inverse $\omega^{-1}(\tau)$ in observer time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Preimage {
    /// A single observer instant $t$ where $\omega(t) = \tau$.
    Instant(Time),
    /// A closed observer interval $[t_0, t_1]$ (e.g., a bullet-time freeze plateau) where
    /// $\omega(t) = \tau$ for all $t \in [t_0, t_1]$.
    Interval(Time, Time),
}

/// Connected component of $\omega^{-1}(\tau)$ in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PreimageSec {
    Instant(f64),
    Interval(f64, f64),
}

/// Stratified non-monotone map $\omega: T_{\text{obs}} \to T_{\text{world}}$ from observer
/// (video/camera) time to world (physics/entity) proper time.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum TimeWarp {
    /// $\omega(t) = t$, $\dot{\omega}(t) = 1$.
    #[default]
    Identity,
    /// Piecewise-smooth warp specified by strictly increasing observer-time knots, with constant
    /// boundary rates outside `[first.obs, last.obs]`.
    Piecewise {
        knots: Vec<WarpKnot>,
        before_rate: f64,
        after_rate: f64,
    },
    /// Exact composition $\omega(t) = \text{outer}(\text{inner}(t))$ (e.g. per-entity warp
    /// composed over a global world warp).
    Composed {
        inner: Box<TimeWarp>,
        outer: Box<TimeWarp>,
    },
}

fn seconds_to_time(seconds: f64) -> Time {
    Time::from_seconds(seconds).unwrap_or(if seconds.is_nan() {
        Time::ZERO
    } else if seconds > 0.0 {
        MAX_TIME
    } else {
        -MAX_TIME
    })
}

fn classify_rate(rate: f64) -> StratumKind {
    if rate > 1e-12 {
        StratumKind::Forward
    } else if rate < -1e-12 {
        StratumKind::Backward
    } else {
        StratumKind::Freeze
    }
}

fn merge_preimages(mut items: Vec<PreimageSec>) -> Vec<PreimageSec> {
    const EPS: f64 = 1e-9;
    items.sort_by(|a, b| {
        let la = match *a {
            PreimageSec::Instant(t) => t,
            PreimageSec::Interval(l, _) => l,
        };
        let lb = match *b {
            PreimageSec::Instant(t) => t,
            PreimageSec::Interval(l, _) => l,
        };
        la.total_cmp(&lb)
    });
    let mut out: Vec<PreimageSec> = Vec::with_capacity(items.len());
    for item in items {
        let (nl, nr) = match item {
            PreimageSec::Instant(t) => (t, t),
            PreimageSec::Interval(l, r) => (l.min(r), l.max(r)),
        };
        if let Some(last) = out.last_mut() {
            let (pl, pr) = match *last {
                PreimageSec::Instant(t) => (t, t),
                PreimageSec::Interval(l, r) => (l, r),
            };
            if nl <= pr + EPS {
                let merged_l = pl.min(nl);
                let merged_r = pr.max(nr);
                *last = if merged_r - merged_l <= EPS {
                    PreimageSec::Instant(0.5 * (merged_l + merged_r))
                } else {
                    PreimageSec::Interval(merged_l, merged_r)
                };
                continue;
            }
        }
        if nr - nl <= EPS {
            out.push(PreimageSec::Instant(0.5 * (nl + nr)));
        } else {
            out.push(PreimageSec::Interval(nl, nr));
        }
    }
    out
}

impl TimeWarp {
    /// Identity warp $\omega(t) = t$.
    pub const fn identity() -> Self {
        Self::Identity
    }

    /// Constant-rate warp $\omega(t) = \tau_0 + \text{rate} \cdot (t - t_0)$ (supports
    /// slow-motion, speed-up, freeze `rate == 0.0`, and reverse `rate < 0.0`).
    pub fn constant_rate(anchor_obs: Time, anchor_world: Time, rate: f64) -> Option<Self> {
        if !rate.is_finite() {
            return None;
        }
        Some(Self::Piecewise {
            knots: vec![WarpKnot::new(anchor_obs, anchor_world, WarpInterp::Linear)],
            before_rate: rate,
            after_rate: rate,
        })
    }

    /// Build a piecewise warp from knots. Returns `None` if `knots` is empty, observer times are
    /// not strictly increasing, or boundary rates are non-finite.
    pub fn piecewise(knots: Vec<WarpKnot>, before_rate: f64, after_rate: f64) -> Option<Self> {
        if knots.is_empty() || !before_rate.is_finite() || !after_rate.is_finite() {
            return None;
        }
        for pair in knots.windows(2) {
            if pair[1].obs <= pair[0].obs {
                return None;
            }
        }
        Some(Self::Piecewise {
            knots,
            before_rate,
            after_rate,
        })
    }

    /// Whether every piecewise segment has non-empty strictly increasing observer knots and finite
    /// boundary rates (checked recursively across [`Self::Composed`]).
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Identity => true,
            Self::Piecewise {
                knots,
                before_rate,
                after_rate,
            } => {
                !knots.is_empty()
                    && before_rate.is_finite()
                    && after_rate.is_finite()
                    && knots.windows(2).all(|pair| pair[1].obs > pair[0].obs)
            }
            Self::Composed { inner, outer } => inner.is_valid() && outer.is_valid(),
        }
    }

    /// Bullet-time freeze warp: runs at 1× up to `freeze_at`, optionally decelerates $C^1$-smoothly
    /// over `ramp` into a complete freeze ($\dot{\omega} = 0$) lasting `freeze_duration`, then
    /// accelerates back to 1× over `ramp`.
    ///
    /// When `ramp > 0`, deceleration uses [`WarpInterp::QuadEaseOut`] over $\Delta\tau = \text{ramp}/2$
    /// so $\dot{\omega}$ is strictly $C^1$-continuous across every transition (1 → 0 → 0 → 1).
    pub fn bullet_time(freeze_at: Time, freeze_duration: Time, ramp: Time) -> Option<Self> {
        if freeze_duration < Time::ZERO || ramp < Time::ZERO {
            return None;
        }
        if freeze_duration == Time::ZERO && ramp == Time::ZERO {
            return Some(Self::Identity);
        }
        if ramp == Time::ZERO {
            return Self::piecewise(
                vec![
                    WarpKnot::new(freeze_at, freeze_at, WarpInterp::Linear),
                    WarpKnot::new(freeze_at + freeze_duration, freeze_at, WarpInterp::Linear),
                ],
                1.0,
                1.0,
            );
        }
        let half_ramp = Time::from_flicks(ramp.flicks() / 2);
        let t0 = freeze_at - ramp;
        let t1 = freeze_at;
        let t2 = freeze_at + freeze_duration;
        let t3 = t2 + ramp;
        let w0 = t0;
        let w_freeze = w0 + half_ramp;
        let w3 = w_freeze + half_ramp;
        let mut knots = vec![WarpKnot::new(t0, w0, WarpInterp::QuadEaseOut)];
        knots.push(WarpKnot::new(t1, w_freeze, WarpInterp::Linear));
        if freeze_duration > Time::ZERO {
            knots.push(WarpKnot::new(t2, w_freeze, WarpInterp::QuadEaseIn));
        } else if let Some(last) = knots.last_mut() {
            last.interp = WarpInterp::QuadEaseIn;
        }
        knots.push(WarpKnot::new(t3, w3, WarpInterp::Linear));
        Self::piecewise(knots, 1.0, 1.0)
    }

    /// Forward-then-rewind-then-resume warp: plays 1× up to `turn_at`, rewinds at `-rewind_speed`
    /// for `rewind_duration`, then resumes forward at `resume_rate`.
    pub fn rewind(
        turn_at: Time,
        rewind_duration: Time,
        rewind_speed: f64,
        resume_rate: f64,
    ) -> Option<Self> {
        if rewind_duration <= Time::ZERO
            || !rewind_speed.is_finite()
            || rewind_speed <= 0.0
            || !resume_rate.is_finite()
        {
            return None;
        }
        let rewound_sec = turn_at.seconds() - rewind_speed * rewind_duration.seconds();
        Self::piecewise(
            vec![
                WarpKnot::new(turn_at, turn_at, WarpInterp::Linear),
                WarpKnot::new(
                    turn_at + rewind_duration,
                    seconds_to_time(rewound_sec),
                    WarpInterp::Linear,
                ),
            ],
            1.0,
            resume_rate,
        )
    }

    /// Exact composition: first apply `self` ($\omega_1$), then `outer` ($\omega_2$), yielding
    /// $t \mapsto \omega_2(\omega_1(t))$.
    pub fn then(self, outer: TimeWarp) -> Self {
        match (self, outer) {
            (Self::Identity, other) | (other, Self::Identity) => other,
            (inner, outer) => Self::Composed {
                inner: Box::new(inner),
                outer: Box::new(outer),
            },
        }
    }

    /// World time $\tau = \omega(t)$ in seconds at observer time `obs_sec`.
    pub fn eval_seconds(&self, obs_sec: f64) -> f64 {
        match self {
            Self::Identity => obs_sec,
            Self::Composed { inner, outer } => outer.eval_seconds(inner.eval_seconds(obs_sec)),
            Self::Piecewise {
                knots,
                before_rate,
                after_rate,
            } => {
                let Some(first) = knots.first() else {
                    return obs_sec;
                };
                let first_obs = first.obs.seconds();
                if obs_sec <= first_obs {
                    return first.world.seconds() + before_rate * (obs_sec - first_obs);
                }
                let Some(last) = knots.last() else {
                    return obs_sec;
                };
                let last_obs = last.obs.seconds();
                if obs_sec >= last_obs {
                    return last.world.seconds() + after_rate * (obs_sec - last_obs);
                }
                let idx = knots.partition_point(|k| k.obs.seconds() <= obs_sec);
                let seg = idx.saturating_sub(1);
                let a = &knots[seg];
                let b = &knots[seg + 1];
                let dt = b.obs.seconds() - a.obs.seconds();
                if dt <= 0.0 {
                    return a.world.seconds();
                }
                let u = (obs_sec - a.obs.seconds()) / dt;
                a.world.seconds() + (b.world.seconds() - a.world.seconds()) * a.interp.eval(u)
            }
        }
    }

    /// World time $\tau = \omega(t)$ quantized to exact Kerf flicks.
    pub fn eval(&self, obs: Time) -> Time {
        match self {
            Self::Identity => obs,
            _ => seconds_to_time(self.eval_seconds(obs.seconds())),
        }
    }

    /// Exact analytical derivative $\dot{\omega}(t) = d\tau / dt$ at observer time `obs_sec`.
    ///
    /// At a non-differentiable corner knot (e.g., an instantaneous rewind turn), returns the
    /// right-hand derivative $\dot{\omega}(t^+)$, consistent with forward frame intervals
    /// $[t, t + \Delta t)$.
    pub fn rate_at_seconds(&self, obs_sec: f64) -> f64 {
        match self {
            Self::Identity => 1.0,
            Self::Composed { inner, outer } => {
                let mid = inner.eval_seconds(obs_sec);
                outer.rate_at_seconds(mid) * inner.rate_at_seconds(obs_sec)
            }
            Self::Piecewise {
                knots,
                before_rate,
                after_rate,
            } => {
                let Some(first) = knots.first() else {
                    return 1.0;
                };
                let first_obs = first.obs.seconds();
                if obs_sec < first_obs {
                    return *before_rate;
                }
                let Some(last) = knots.last() else {
                    return 1.0;
                };
                let last_obs = last.obs.seconds();
                if obs_sec >= last_obs {
                    return *after_rate;
                }
                let idx = knots.partition_point(|k| k.obs.seconds() <= obs_sec);
                let seg = idx.saturating_sub(1);
                let a = &knots[seg];
                let b = &knots[seg + 1];
                let dt = b.obs.seconds() - a.obs.seconds();
                if dt <= 0.0 {
                    return 0.0;
                }
                let u = (obs_sec - a.obs.seconds()) / dt;
                let slope = (b.world.flicks() - a.world.flicks()) as f64
                    / (b.obs.flicks() - a.obs.flicks()) as f64;
                slope * a.interp.deriv(u)
            }
        }
    }

    /// Exact analytical derivative $\dot{\omega}(t)$ at observer time `obs`.
    pub fn rate_at(&self, obs: Time) -> f64 {
        self.rate_at_seconds(obs.seconds())
    }

    /// Decompose this warp over observer interval `[from, to]` into maximal monotone/freeze
    /// strata (Whitney 1D fold stratification).
    pub fn strata_in(&self, from: Time, to: Time) -> Vec<Stratum> {
        let a = from.seconds();
        let b = to.seconds();
        if !(a.is_finite() && b.is_finite()) || b <= a {
            return Vec::new();
        }
        let mut breaks = vec![a, b];
        self.collect_critical_obs_in(a, b, &mut breaks);
        breaks.sort_by(f64::total_cmp);
        breaks.dedup_by(|x, y| (*x - *y).abs() <= 1e-12);

        let mut raw: Vec<Stratum> = Vec::new();
        for pair in breaks.windows(2) {
            let (t0, t1) = (pair[0], pair[1]);
            if t1 - t0 <= 1e-12 {
                continue;
            }
            let mid = 0.5 * (t0 + t1);
            let kind = classify_rate(self.rate_at_seconds(mid));
            let w0 = self.eval_seconds(t0);
            let w1 = self.eval_seconds(t1);
            if let Some(prev) = raw.last_mut()
                && prev.kind == kind
                && (prev.obs_end - t0).abs() <= 1e-9
            {
                prev.obs_end = t1;
                prev.world_end = w1;
            } else {
                raw.push(Stratum {
                    obs_start: t0,
                    obs_end: t1,
                    world_start: w0,
                    world_end: w1,
                    kind,
                });
            }
        }
        raw
    }

    fn collect_critical_obs_in(&self, a: f64, b: f64, out: &mut Vec<f64>) {
        match self {
            Self::Identity => {}
            Self::Piecewise { knots, .. } => {
                for k in knots {
                    let t = k.obs.seconds();
                    if t > a && t < b {
                        out.push(t);
                    }
                }
            }
            Self::Composed { inner, outer } => {
                inner.collect_critical_obs_in(a, b, out);
                // Any critical point of `outer` pulls back through `inner` into observer time.
                let inner_strata = inner.strata_in(seconds_to_time(a), seconds_to_time(b));
                let mut w_min = f64::INFINITY;
                let mut w_max = f64::NEG_INFINITY;
                for s in &inner_strata {
                    w_min = w_min.min(s.world_start).min(s.world_end);
                    w_max = w_max.max(s.world_start).max(s.world_end);
                }
                if w_min < w_max {
                    let mut outer_crit = Vec::new();
                    outer.collect_critical_obs_in(w_min, w_max, &mut outer_crit);
                    for mid_t in outer_crit {
                        for pre in inner.preimage_seconds_in(mid_t, a, b) {
                            match pre {
                                PreimageSec::Instant(t) => {
                                    if t > a && t < b {
                                        out.push(t);
                                    }
                                }
                                PreimageSec::Interval(l, r) => {
                                    if l > a && l < b {
                                        out.push(l);
                                    }
                                    if r > a && r < b {
                                        out.push(r);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Exact set-valued preimage $\omega^{-1}(\tau) \cap [\text{from}, \text{to}]$: all observer
    /// instants and freeze intervals where world time $\tau$ is observed.
    pub fn preimage_in(&self, world_time: Time, from: Time, to: Time) -> Vec<Preimage> {
        let a = from.seconds();
        let b = to.seconds();
        if !(a.is_finite() && b.is_finite()) || b < a {
            return Vec::new();
        }
        self.preimage_seconds_in(world_time.seconds(), a, b)
            .into_iter()
            .map(|p| match p {
                PreimageSec::Instant(t) => Preimage::Instant(seconds_to_time(t)),
                PreimageSec::Interval(l, r) => {
                    Preimage::Interval(seconds_to_time(l), seconds_to_time(r))
                }
            })
            .collect()
    }

    fn preimage_seconds_in(&self, target_w: f64, a: f64, b: f64) -> Vec<PreimageSec> {
        self.preimage_interval_seconds_in(target_w, target_w, a, b)
    }

    /// Set-valued preimage $\omega^{-1}([w_{\lo}, w_{\hi}]) \cap [a, b]$.
    fn preimage_interval_seconds_in(
        &self,
        w_lo: f64,
        w_hi: f64,
        a: f64,
        b: f64,
    ) -> Vec<PreimageSec> {
        const EPS: f64 = 1e-11;
        if b < a || w_hi < w_lo {
            return Vec::new();
        }
        match self {
            Self::Identity => {
                let lo = w_lo.max(a);
                let hi = w_hi.min(b);
                if hi < lo - EPS {
                    Vec::new()
                } else if (hi - lo).abs() <= EPS {
                    vec![PreimageSec::Instant(0.5 * (lo + hi))]
                } else {
                    vec![PreimageSec::Interval(lo, hi)]
                }
            }
            Self::Composed { inner, outer } => {
                // Compute range of `inner` on [a, b] to bound `outer`'s search window.
                let inner_strata = inner.strata_in(seconds_to_time(a), seconds_to_time(b));
                let mut m_lo = inner.eval_seconds(a).min(inner.eval_seconds(b));
                let mut m_hi = inner.eval_seconds(a).max(inner.eval_seconds(b));
                for s in &inner_strata {
                    m_lo = m_lo.min(s.world_start).min(s.world_end);
                    m_hi = m_hi.max(s.world_start).max(s.world_end);
                }
                let mid_hits = outer.preimage_interval_seconds_in(w_lo, w_hi, m_lo, m_hi);
                let mut results = Vec::new();
                for hit in mid_hits {
                    let (ml, mr) = match hit {
                        PreimageSec::Instant(m) => (m, m),
                        PreimageSec::Interval(l, r) => (l, r),
                    };
                    results.extend(inner.preimage_interval_seconds_in(ml, mr, a, b));
                }
                merge_preimages(results)
            }
            Self::Piecewise {
                knots,
                before_rate,
                after_rate,
            } => {
                let Some(first) = knots.first() else {
                    return Vec::new();
                };
                let Some(last) = knots.last() else {
                    return Vec::new();
                };
                let mut hits = Vec::new();

                // 1. Left ray (-inf, first.obs] intersected with [a, b].
                let f_obs = first.obs.seconds();
                let f_w = first.world.seconds();
                if a < f_obs {
                    let seg_b = b.min(f_obs);
                    hits.extend(linear_interval_preimage(
                        a,
                        seg_b,
                        f_w + before_rate * (a - f_obs),
                        f_w + before_rate * (seg_b - f_obs),
                        w_lo,
                        w_hi,
                    ));
                }

                // 2. Interior segments [knots[i].obs, knots[i+1].obs].
                for pair in knots.windows(2) {
                    let (ka, kb) = (&pair[0], &pair[1]);
                    let t0 = ka.obs.seconds();
                    let t1 = kb.obs.seconds();
                    let seg_a = a.max(t0);
                    let seg_b = b.min(t1);
                    if seg_b < seg_a - EPS {
                        continue;
                    }
                    let wa = ka.world.seconds();
                    let wb = kb.world.seconds();
                    if matches!(ka.interp, WarpInterp::Hold) || (wb - wa).abs() <= EPS {
                        if wa >= w_lo - EPS && wa <= w_hi + EPS {
                            hits.push(PreimageSec::Interval(seg_a, seg_b));
                        }
                        continue;
                    }
                    let dt = t1 - t0;
                    let eval_at = |t: f64| wa + (wb - wa) * ka.interp.eval((t - t0) / dt);
                    let w_start = eval_at(seg_a);
                    let w_end = eval_at(seg_b);
                    let seg_w_lo = w_start.min(w_end);
                    let seg_w_hi = w_start.max(w_end);
                    let q_lo = w_lo.max(seg_w_lo);
                    let q_hi = w_hi.min(seg_w_hi);
                    if q_hi < q_lo - EPS {
                        continue;
                    }
                    let invert_w = |w: f64| -> Option<f64> {
                        let norm = ((w - wa) / (wb - wa)).clamp(0.0, 1.0);
                        ka.interp.invert(norm).map(|u| t0 + u * dt)
                    };
                    if let (Some(ta), Some(tb)) = (invert_w(q_lo), invert_w(q_hi)) {
                        let tl = ta.min(tb).clamp(seg_a, seg_b);
                        let tr = ta.max(tb).clamp(seg_a, seg_b);
                        hits.push(PreimageSec::Interval(tl, tr));
                    }
                }

                // 3. Right ray [last.obs, +inf) intersected with [a, b].
                let l_obs = last.obs.seconds();
                let l_w = last.world.seconds();
                if b > l_obs {
                    let seg_a = a.max(l_obs);
                    hits.extend(linear_interval_preimage(
                        seg_a,
                        b,
                        l_w + after_rate * (seg_a - l_obs),
                        l_w + after_rate * (b - l_obs),
                        w_lo,
                        w_hi,
                    ));
                }

                // Single-knot point equality when [a, b] is degenerate at first.obs.
                if knots.len() == 1
                    && a <= f_obs + EPS
                    && b >= f_obs - EPS
                    && f_w >= w_lo - EPS
                    && f_w <= w_hi + EPS
                {
                    hits.push(PreimageSec::Instant(f_obs));
                }

                merge_preimages(hits)
            }
        }
    }

    /// World time step equivalent to one observer step `dt_flicks` at `obs`, scaled by the local
    /// instantaneous warp rate (zero on a freeze, negative on rewind).
    pub fn effective_dt_flicks(&self, obs: Time, dt_flicks: i64) -> i64 {
        let scaled = (dt_flicks as f64) * self.rate_at(obs);
        if !scaled.is_finite() {
            return 0;
        }
        scaled.round().clamp(i64::MIN as f64, i64::MAX as f64) as i64
    }

    /// Instantaneous speed ratio in flicks per flick (alias of [`Self::rate_at`], matching
    /// Posterior v2 `Clock::speed_ratio`).
    pub fn speed_ratio(&self, obs: Time) -> f64 {
        let _ = FLICKS_PER_SECOND;
        self.rate_at(obs)
    }
}

fn linear_interval_preimage(
    t0: f64,
    t1: f64,
    w0: f64,
    w1: f64,
    w_lo: f64,
    w_hi: f64,
) -> Option<PreimageSec> {
    const EPS: f64 = 1e-11;
    if t1 < t0 - EPS {
        return None;
    }
    if (w1 - w0).abs() <= EPS {
        return (w0 >= w_lo - EPS && w0 <= w_hi + EPS).then_some(PreimageSec::Interval(t0, t1));
    }
    let seg_lo = w0.min(w1);
    let seg_hi = w0.max(w1);
    let q_lo = w_lo.max(seg_lo);
    let q_hi = w_hi.min(seg_hi);
    if q_hi < q_lo - EPS {
        return None;
    }
    let ta = t0 + (q_lo - w0) / (w1 - w0) * (t1 - t0);
    let tb = t0 + (q_hi - w0) / (w1 - w0) * (t1 - t0);
    Some(PreimageSec::Interval(
        ta.min(tb).clamp(t0, t1),
        ta.max(tb).clamp(t0, t1),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn sec(s: f64) -> Time {
        Time::from_seconds(s).expect("finite seconds")
    }

    #[test]
    fn bullet_time_is_c1_continuous_and_preimage_finds_freeze_plateau() {
        let warp = TimeWarp::bullet_time(sec(2.0), sec(1.5), sec(0.5)).expect("valid bullet time");

        // C^1 continuity of rate across entry (1.5 -> 2.0) and exit (3.5 -> 4.0).
        let eps = 1e-6;
        for boundary in [1.5, 2.0, 3.5, 4.0] {
            let left = warp.rate_at_seconds(boundary - eps);
            let right = warp.rate_at_seconds(boundary + eps);
            assert!(
                (left - right).abs() < 1e-4,
                "C1 discontinuity at {boundary}: left={left} right={right}"
            );
        }

        // Freeze plateau [2.0, 3.5]: rate is exactly 0 and world time stays fixed at 1.75s.
        let freeze_world = warp.eval(sec(2.5));
        assert!((freeze_world.seconds() - 1.75).abs() < 1e-6);
        assert_eq!(warp.rate_at_seconds(2.75), 0.0);
        assert_eq!(warp.eval(sec(2.0)), warp.eval(sec(3.5)));

        // Preimage of the frozen world instant returns the entire freeze interval [2.0, 3.5].
        let pre = warp.preimage_in(freeze_world, sec(0.0), sec(6.0));
        assert_eq!(pre.len(), 1);
        match pre[0] {
            Preimage::Interval(l, r) => {
                assert!((l.seconds() - 2.0).abs() < 1e-5, "l={}", l.seconds());
                assert!((r.seconds() - 3.5).abs() < 1e-5, "r={}", r.seconds());
            }
            Preimage::Instant(t) => panic!("expected freeze interval, got instant {}", t.seconds()),
        }

        // Strata decompose into Forward -> Freeze -> Forward.
        let strata = warp.strata_in(sec(0.0), sec(6.0));
        assert_eq!(strata.len(), 3);
        assert_eq!(strata[0].kind, StratumKind::Forward);
        assert_eq!(strata[1].kind, StratumKind::Freeze);
        assert_eq!(strata[2].kind, StratumKind::Forward);
    }

    #[test]
    fn rewind_produces_three_preimage_instants_and_exact_negative_rate() {
        // Forward [0, 2] -> world [0, 2]; Rewind [2, 3] at -1x -> world [2, 1]; Resume [3, 6] -> [1, 4].
        let warp = TimeWarp::rewind(sec(2.0), sec(1.0), 1.0, 1.0).expect("valid rewind");
        assert!((warp.rate_at_seconds(1.0) - 1.0).abs() < 1e-12);
        assert!((warp.rate_at_seconds(2.5) - (-1.0)).abs() < 1e-12);
        assert!((warp.rate_at_seconds(4.0) - 1.0).abs() < 1e-12);

        // World time 1.5s is observed three times: at 1.5s, 2.5s (rewinding), and 3.5s (resuming).
        let hits = warp.preimage_in(sec(1.5), sec(0.0), sec(6.0));
        assert_eq!(hits.len(), 3, "hits={hits:?}");
        let expected = [1.5, 2.5, 3.5];
        for (hit, exp) in hits.iter().zip(expected) {
            match *hit {
                Preimage::Instant(t) => {
                    assert!(
                        (t.seconds() - exp).abs() < 1e-6,
                        "got={} exp={exp}",
                        t.seconds()
                    );
                }
                Preimage::Interval(l, r) => panic!("expected instant, got [{l:?}, {r:?}]"),
            }
        }
    }

    proptest! {
        /// Every piecewise non-monotone warp satisfies:
        /// 1. Analytical `rate_at_seconds` matches central difference away from knots.
        /// 2. Every returned preimage instant/interval maps back to the queried world time.
        /// 3. Exact chain rule holds under warp composition `outer(inner(t))`.
        #[test]
        fn time_warp_derivative_preimage_and_composition_laws(
            w0 in -2.0f64..2.0,
            w1 in -2.0f64..2.0,
            w2 in -2.0f64..2.0,
            w3 in -2.0f64..2.0,
            interp_idx in 0usize..5,
            query_w in -1.5f64..1.5,
            probe_t in 0.05f64..2.95,
        ) {
            let interp = [
                WarpInterp::Linear,
                WarpInterp::Hold,
                WarpInterp::QuadEaseIn,
                WarpInterp::QuadEaseOut,
                WarpInterp::Smoothstep,
            ][interp_idx];
            let warp = TimeWarp::piecewise(
                vec![
                    WarpKnot::new(sec(0.0), sec(w0), interp),
                    WarpKnot::new(sec(1.0), sec(w1), WarpInterp::Smoothstep),
                    WarpKnot::new(sec(2.0), sec(w2), WarpInterp::Linear),
                    WarpKnot::new(sec(3.0), sec(w3), WarpInterp::Linear),
                ],
                1.0,
                1.0,
            ).expect("strictly increasing obs times");

            // 1. Preimage round-trip invariant.
            let pre = warp.preimage_in(sec(query_w), sec(0.0), sec(3.0));
            for p in &pre {
                match *p {
                    Preimage::Instant(t) => {
                        let got = warp.eval_seconds(t.seconds());
                        prop_assert!(
                            (got - query_w).abs() < 1e-4,
                            "instant round-trip failed: t={} got={got} query={query_w}",
                            t.seconds()
                        );
                    }
                    Preimage::Interval(l, r) => {
                        let mid = 0.5 * (l.seconds() + r.seconds());
                        let got = warp.eval_seconds(mid);
                        prop_assert!(
                            (got - query_w).abs() < 1e-4,
                            "interval round-trip failed: mid={mid} got={got} query={query_w}"
                        );
                    }
                }
            }

            // 2. Analytical derivative matches central difference away from knot boundaries.
            let near_knot = [0.0, 1.0, 2.0, 3.0].iter().any(|k| (probe_t - k).abs() < 0.02);
            if !near_knot {
                let h = 1e-5;
                let fd = (warp.eval_seconds(probe_t + h) - warp.eval_seconds(probe_t - h)) / (2.0 * h);
                let analytic = warp.rate_at_seconds(probe_t);
                prop_assert!(
                    (fd - analytic).abs() < 1e-4 * (1.0 + analytic.abs()),
                    "derivative mismatch at {probe_t}: fd={fd} analytic={analytic}"
                );
            }

            // 3. Exact chain rule under composition.
            let entity = TimeWarp::constant_rate(sec(0.0), sec(0.25), 0.5).expect("const rate");
            let composed = warp.clone().then(entity.clone());
            let expected_w = entity.eval_seconds(warp.eval_seconds(probe_t));
            let expected_r = entity.rate_at_seconds(warp.eval_seconds(probe_t)) * warp.rate_at_seconds(probe_t);
            prop_assert!((composed.eval_seconds(probe_t) - expected_w).abs() < 1e-12);
            prop_assert!((composed.rate_at_seconds(probe_t) - expected_r).abs() < 1e-12);
        }
    }
}
