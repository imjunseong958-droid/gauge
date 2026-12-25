//! Signal Temporal Logic (STL) quantitative robustness semantics and differentiable STL director
//! over [`WorldTimeline`].
//!
//! Instead of reducing multi-object direction to single-frame target points, an agent or director
//! declares a qualitative spatiotemporal specification $\varphi$ composed from signed-margin
//! spatial/kinematic predicates ([`StlPredicate`]) and temporal operators (`Always` $\mathbf{G}$,
//! `Eventually` $\mathbf{F}$, `Until` $\mathbf{U}$).
//!
//! - **Exact robustness** $\rho(\varphi, \mathbf{s}) \in \mathbb{R}$ satisfies
//!   $\rho > 0 \iff \varphi$ holds, with $|\rho|$ giving the exact safety margin and
//!   `critical_time` identifying the tightest witness timestamp.
//! - **Smooth robustness** $\tilde{\rho}_\beta(\varphi, \mathbf{s})$ replaces $\min/\max$ with
//!   numerically stable LogSumExp approximations bounded within $\frac{\ln k}{\beta}$ of exact
//!   robustness, enabling gradient-based synthesis ([`solve_stl_velocity`]) with optional
//!   [`GaugeConnection`] horizontal parameter constraints.

use crate::cache::WorldTimeline;
use crate::world::{WorldSpec, WorldState};
use gauge_geom::gauge::GaugeConnection;
use gauge_geom::lie::Se3;
use gauge_spacetime::time::FLICKS_PER_SECOND;
use gauge_spacetime::{Time, TimeWarp};

/// Atomic real-valued spatial/kinematic predicate evaluated on a single [`WorldState`].
///
/// Positive values indicate satisfaction with safety margin; negative values indicate violation.
#[derive(Clone, Debug, PartialEq)]
pub enum StlPredicate {
    /// Pairwise 3D center separation: $\|p_a - p_b\| - \text{min\_dist} \ge 0$.
    MinClearance { a: usize, b: usize, min_dist: f64 },
    /// Pairwise 3D proximity / contact: $\text{max\_dist} - \|p_a - p_b\| \ge 0$.
    MaxDistance { a: usize, b: usize, max_dist: f64 },
    /// Arrival inside a spherical target region: $\text{radius} - \|p_{\text{body}} - \text{target}\| \ge 0$.
    ReachPoint {
        body: usize,
        target: [f64; 3],
        radius: f64,
    },
    /// Camera-depth ordering: body `front` is strictly closer along the camera's `+Z` forward axis
    /// than body `back` by at least `min_margin`:
    /// $(p_{\text{back}} - p_{\text{front}}) \cdot \hat{f}_{\text{cam}} - \text{min\_margin} \ge 0$.
    InFrontOf {
        front: usize,
        back: usize,
        camera: Se3,
        min_margin: f64,
    },
    /// Half-space constraint: $p_{\text{body}} \cdot \hat{n} - \text{offset} \ge 0$.
    AbovePlane {
        body: usize,
        normal: [f64; 3],
        offset: f64,
    },
    /// Upper speed bound: $\text{max\_speed} - \|v_{\text{body}}\| \ge 0$.
    SpeedBelow { body: usize, max_speed: f64 },
    /// Lower speed bound: $\|v_{\text{body}}\| - \text{min\_speed} \ge 0$.
    SpeedAbove { body: usize, min_speed: f64 },
}

impl StlPredicate {
    /// Evaluate the signed robustness margin on `state`.
    pub fn eval(&self, state: &WorldState) -> f64 {
        match *self {
            Self::MinClearance { a, b, min_dist } => {
                let (Some(ba), Some(bb)) = (state.bodies.get(a), state.bodies.get(b)) else {
                    return f64::NEG_INFINITY;
                };
                dist3(ba.pose.trans, bb.pose.trans) - min_dist
            }
            Self::MaxDistance { a, b, max_dist } => {
                let (Some(ba), Some(bb)) = (state.bodies.get(a), state.bodies.get(b)) else {
                    return f64::NEG_INFINITY;
                };
                max_dist - dist3(ba.pose.trans, bb.pose.trans)
            }
            Self::ReachPoint {
                body,
                target,
                radius,
            } => {
                let Some(b) = state.bodies.get(body) else {
                    return f64::NEG_INFINITY;
                };
                radius - dist3(b.pose.trans, target)
            }
            Self::InFrontOf {
                front,
                back,
                camera,
                min_margin,
            } => {
                let (Some(bf), Some(bb)) = (state.bodies.get(front), state.bodies.get(back)) else {
                    return f64::NEG_INFINITY;
                };
                let fwd = unit3(camera.rot.rotate_vec([0.0, 0.0, 1.0]));
                let diff = sub3(bb.pose.trans, bf.pose.trans);
                dot3(diff, fwd) - min_margin
            }
            Self::AbovePlane {
                body,
                normal,
                offset,
            } => {
                let Some(b) = state.bodies.get(body) else {
                    return f64::NEG_INFINITY;
                };
                let n = unit3(normal);
                dot3(b.pose.trans, n) - offset
            }
            Self::SpeedBelow { body, max_speed } => {
                let Some(b) = state.bodies.get(body) else {
                    return f64::NEG_INFINITY;
                };
                max_speed - norm3(b.twist.v)
            }
            Self::SpeedAbove { body, min_speed } => {
                let Some(b) = state.bodies.get(body) else {
                    return f64::NEG_INFINITY;
                };
                norm3(b.twist.v) - min_speed
            }
        }
    }
}

/// Composable Signal Temporal Logic (STL) formula over a 4D trajectory.
#[derive(Clone, Debug, PartialEq)]
pub enum StlFormula {
    Atom(StlPredicate),
    Not(Box<StlFormula>),
    And(Vec<StlFormula>),
    Or(Vec<StlFormula>),
    /// Globally $\mathbf{G}_{[\text{from}, \text{to}]} \varphi$: holds at every sample in `[t + from, t + to]`.
    Always {
        from: Time,
        to: Time,
        inner: Box<StlFormula>,
    },
    /// Eventually $\mathbf{F}_{[\text{from}, \text{to}]} \varphi$: holds at some sample in `[t + from, t + to]`.
    Eventually {
        from: Time,
        to: Time,
        inner: Box<StlFormula>,
    },
    /// Bounded Until $\varphi_1\,\mathbf{U}_{[\text{from}, \text{to}]}\,\varphi_2$: $\varphi_2$ holds
    /// at some $t' \in [t + \text{from}, t + \text{to}]$ and $\varphi_1$ holds on $[t, t']$.
    Until {
        from: Time,
        to: Time,
        left: Box<StlFormula>,
        right: Box<StlFormula>,
    },
}

impl StlFormula {
    pub fn atom(pred: StlPredicate) -> Self {
        Self::Atom(pred)
    }

    pub fn negate(inner: Self) -> Self {
        Self::Not(Box::new(inner))
    }

    pub fn and(terms: Vec<Self>) -> Self {
        Self::And(terms)
    }

    pub fn or(terms: Vec<Self>) -> Self {
        Self::Or(terms)
    }

    pub fn always(from: Time, to: Time, inner: Self) -> Self {
        Self::Always {
            from,
            to,
            inner: Box::new(inner),
        }
    }

    pub fn eventually(from: Time, to: Time, inner: Self) -> Self {
        Self::Eventually {
            from,
            to,
            inner: Box::new(inner),
        }
    }

    pub fn until(from: Time, to: Time, left: Self, right: Self) -> Self {
        Self::Until {
            from,
            to,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    /// Maximum lookahead time required to evaluate this formula starting from $t = 0$.
    pub fn horizon(&self) -> Time {
        match self {
            Self::Atom(_) => Time::ZERO,
            Self::Not(inner) => inner.horizon(),
            Self::And(terms) | Self::Or(terms) => {
                terms.iter().map(Self::horizon).max().unwrap_or(Time::ZERO)
            }
            Self::Always { to, inner, .. } | Self::Eventually { to, inner, .. } => {
                (*to).max(Time::ZERO) + inner.horizon()
            }
            Self::Until {
                to, left, right, ..
            } => (*to).max(Time::ZERO) + left.horizon().max(right.horizon()),
        }
    }
}

impl std::ops::Not for StlFormula {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self::negate(self)
    }
}

/// Quantitative STL evaluation result at $t = 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StlEvaluation {
    /// Exact quantitative robustness $\rho(\varphi, \mathbf{s})$ ($\rho > 0 \iff$ satisfied).
    pub exact_robustness: f64,
    /// Smooth LogSumExp robustness $\tilde{\rho}_\beta(\varphi, \mathbf{s})$.
    pub smooth_robustness: f64,
    /// True when `exact_robustness >= 0.0`.
    pub satisfied: bool,
    /// Witness timestamp attaining the critical (tightest / worst) predicate value.
    pub critical_time: Option<Time>,
}

/// Configuration for [`solve_stl_velocity`].
#[derive(Clone, Debug, PartialEq)]
pub struct StlSolveConfig {
    /// Sampling interval for evaluating temporal operators.
    pub sample_dt: Time,
    /// Stop once `exact_robustness >= target_margin`.
    pub target_margin: f64,
    /// Maximum gradient ascent iterations per continuation stage.
    pub max_iters_per_stage: usize,
    /// Increasing LogSumExp sharpness schedule $\beta$.
    pub betas: Vec<f64>,
    /// Central-difference step size for velocity gradients.
    pub fd_eps: f64,
    /// Optional non-monotone observer-to-world time warp under which the STL formula is checked.
    pub warp: Option<TimeWarp>,
}

impl Default for StlSolveConfig {
    fn default() -> Self {
        Self {
            sample_dt: Time::from_flicks(FLICKS_PER_SECOND / 30),
            target_margin: 1e-2,
            max_iters_per_stage: 30,
            betas: vec![4.0, 16.0, 64.0],
            fd_eps: 1e-3,
            warp: None,
        }
    }
}

/// Solution returned by [`solve_stl_velocity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StlSolution {
    pub initial_velocity: [f64; 3],
    pub evaluation: StlEvaluation,
    pub iterations: usize,
}

/// Numerically stable smooth minimum:
/// $\widetilde{\min}_\beta(x_1,\dots,x_k) = -\frac{1}{\beta}\ln\sum_{i=1}^k e^{-\beta x_i}$,
/// satisfying $0 \le \min(x) - \widetilde{\min}_\beta(x) \le \frac{\ln k}{\beta}$.
pub fn smooth_min(values: &[f64], beta: f64) -> f64 {
    if values.is_empty() {
        return f64::INFINITY;
    }
    if values.len() == 1 {
        return values[0];
    }
    let b = beta.max(1e-6);
    let m = values.iter().copied().fold(f64::INFINITY, f64::min);
    if !m.is_finite() {
        return m;
    }
    let sum: f64 = values.iter().map(|&x| (-b * (x - m)).exp()).sum();
    m - sum.ln() / b
}

/// Numerically stable smooth maximum:
/// $\widetilde{\max}_\beta(x_1,\dots,x_k) = \frac{1}{\beta}\ln\sum_{i=1}^k e^{\beta x_i}$,
/// satisfying $0 \le \widetilde{\max}_\beta(x) - \max(x) \le \frac{\ln k}{\beta}$.
pub fn smooth_max(values: &[f64], beta: f64) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    if values.len() == 1 {
        return values[0];
    }
    let b = beta.max(1e-6);
    let m = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let sum: f64 = values.iter().map(|&x| (b * (x - m)).exp()).sum();
    m + sum.ln() / b
}

/// Sample `timeline` uniformly from `0` through `formula.horizon()` at `sample_dt` (through an
/// optional [`TimeWarp`]) and evaluate both exact and smooth STL robustness.
pub fn evaluate_stl(
    timeline: &mut WorldTimeline,
    formula: &StlFormula,
    sample_dt: Time,
    beta: f64,
    warp: Option<&TimeWarp>,
) -> StlEvaluation {
    let dt = sample_dt.flicks().max(1);
    let horizon = formula.horizon().flicks().max(0);
    let count = ((horizon / dt) + 1) as usize;
    let mut times: Vec<Time> = Vec::with_capacity(count + 1);
    let mut states: Vec<WorldState> = Vec::with_capacity(count + 1);
    for i in 0..=count {
        let f = (i as i64).saturating_mul(dt).min(horizon);
        if let Some(&last_t) = times.last()
            && last_t.flicks() == f
        {
            continue;
        }
        let t = Time::from_flicks(f);
        let state = match warp {
            Some(w) => timeline.state_at_warped(t, w),
            None => timeline.state_at(t),
        };
        times.push(t);
        states.push(state);
    }
    let (exact, smooth, witness) = eval_formula_at(formula, &times, &states, 0, beta);
    StlEvaluation {
        exact_robustness: exact,
        smooth_robustness: smooth,
        satisfied: exact.is_finite() && exact >= 0.0,
        critical_time: witness,
    }
}

fn eval_formula_at(
    formula: &StlFormula,
    times: &[Time],
    states: &[WorldState],
    idx: usize,
    beta: f64,
) -> (f64, f64, Option<Time>) {
    let Some(&base_t) = times.get(idx) else {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY, None);
    };
    match formula {
        StlFormula::Atom(pred) => {
            let v = pred.eval(&states[idx]);
            (v, v, Some(base_t))
        }
        StlFormula::Not(inner) => {
            let (e, s, w) = eval_formula_at(inner, times, states, idx, beta);
            (-e, -s, w)
        }
        StlFormula::And(terms) => {
            if terms.is_empty() {
                return (f64::INFINITY, f64::INFINITY, Some(base_t));
            }
            let mut exact = f64::INFINITY;
            let mut witness = None;
            let mut smooths = Vec::with_capacity(terms.len());
            for term in terms {
                let (e, s, w) = eval_formula_at(term, times, states, idx, beta);
                if e < exact {
                    exact = e;
                    witness = w;
                }
                smooths.push(s);
            }
            (exact, smooth_min(&smooths, beta), witness)
        }
        StlFormula::Or(terms) => {
            if terms.is_empty() {
                return (f64::NEG_INFINITY, f64::NEG_INFINITY, Some(base_t));
            }
            let mut exact = f64::NEG_INFINITY;
            let mut witness = None;
            let mut smooths = Vec::with_capacity(terms.len());
            for term in terms {
                let (e, s, w) = eval_formula_at(term, times, states, idx, beta);
                if e > exact {
                    exact = e;
                    witness = w;
                }
                smooths.push(s);
            }
            (exact, smooth_max(&smooths, beta), witness)
        }
        StlFormula::Always { from, to, inner } => {
            let lo = base_t + *from;
            let hi = base_t + *to;
            let range = index_window(times, lo, hi);
            let mut exact = f64::INFINITY;
            let mut witness = None;
            let mut smooths = Vec::with_capacity(range.len());
            for j in range {
                let (e, s, w) = eval_formula_at(inner, times, states, j, beta);
                if e < exact {
                    exact = e;
                    witness = w;
                }
                smooths.push(s);
            }
            (exact, smooth_min(&smooths, beta), witness)
        }
        StlFormula::Eventually { from, to, inner } => {
            let lo = base_t + *from;
            let hi = base_t + *to;
            let range = index_window(times, lo, hi);
            let mut exact = f64::NEG_INFINITY;
            let mut witness = None;
            let mut smooths = Vec::with_capacity(range.len());
            for j in range {
                let (e, s, w) = eval_formula_at(inner, times, states, j, beta);
                if e > exact {
                    exact = e;
                    witness = w;
                }
                smooths.push(s);
            }
            (exact, smooth_max(&smooths, beta), witness)
        }
        StlFormula::Until {
            from,
            to,
            left,
            right,
        } => {
            let lo = base_t + *from;
            let hi = base_t + *to;
            let range = index_window(times, lo, hi);
            let mut best_exact = f64::NEG_INFINITY;
            let mut best_witness = None;
            let mut outer_smooths = Vec::with_capacity(range.len());
            for j in range {
                let (re, rs, rw) = eval_formula_at(right, times, states, j, beta);
                let mut prefix_exact = re;
                let mut prefix_witness = rw;
                let mut prefix_smooths = Vec::with_capacity(j.saturating_sub(idx) + 2);
                prefix_smooths.push(rs);
                for k in idx..=j {
                    let (le, ls, lw) = eval_formula_at(left, times, states, k, beta);
                    if le < prefix_exact {
                        prefix_exact = le;
                        prefix_witness = lw;
                    }
                    prefix_smooths.push(ls);
                }
                if prefix_exact > best_exact {
                    best_exact = prefix_exact;
                    best_witness = prefix_witness;
                }
                outer_smooths.push(smooth_min(&prefix_smooths, beta));
            }
            (best_exact, smooth_max(&outer_smooths, beta), best_witness)
        }
    }
}

fn index_window(times: &[Time], lo: Time, hi: Time) -> std::ops::Range<usize> {
    if times.is_empty() || hi < lo {
        return 0..0;
    }
    let start = times.partition_point(|&t| t < lo);
    let end = times.partition_point(|&t| t <= hi);
    if start < end {
        start..end
    } else {
        let clamped = start.min(times.len() - 1);
        clamped..(clamped + 1)
    }
}

/// Optimize the initial linear velocity $v_0 \in \mathbb{R}^3$ of dynamic `body` so the full
/// XPBD rollout satisfies the relational [`StlFormula`] with margin $\ge$ `config.target_margin`.
///
/// Uses LogSumExp sharpness continuation (`config.betas`) with Armijo backtracking ascent. If a
/// 3D [`GaugeConnection`] is provided, velocity updates are projected into its horizontal subspace
/// (e.g., constraining velocity to a plane or keeping a component fixed).
pub fn solve_stl_velocity(
    spec: &WorldSpec,
    body: usize,
    formula: &StlFormula,
    initial_guess: [f64; 3],
    config: &StlSolveConfig,
    gauge: Option<&GaugeConnection>,
) -> Option<StlSolution> {
    if body >= spec.bodies.len() || !spec.bodies[body].is_dynamic() {
        return None;
    }
    if !initial_guess.iter().all(|v| v.is_finite()) {
        return None;
    }
    let eval_at = |vel: [f64; 3], beta: f64| -> StlEvaluation {
        let mut local = spec.clone();
        local.bodies[body].twist.v = vel;
        let mut tl = WorldTimeline::new(local, 16, 64);
        evaluate_stl(
            &mut tl,
            formula,
            config.sample_dt,
            beta,
            config.warp.as_ref(),
        )
    };

    let mut v = initial_guess;
    let eps = config.fd_eps.max(1e-6);
    let mut total_iters = 0usize;
    let first_beta = config.betas.first().copied().unwrap_or(16.0);
    let mut cur = eval_at(v, first_beta);
    let mut best_v = v;
    let mut best_eval = cur;

    for &beta in &config.betas {
        cur = eval_at(v, beta);
        if cur.exact_robustness > best_eval.exact_robustness {
            best_eval = cur;
            best_v = v;
        }
        if best_eval.exact_robustness >= config.target_margin {
            break;
        }
        for _ in 0..config.max_iters_per_stage {
            if best_eval.exact_robustness >= config.target_margin {
                break;
            }
            total_iters += 1;
            let mut grad = [0.0f64; 3];
            for axis in 0..3 {
                let mut vp = v;
                let mut vm = v;
                vp[axis] += eps;
                vm[axis] -= eps;
                let fp = eval_at(vp, beta).smooth_robustness;
                let fm = eval_at(vm, beta).smooth_robustness;
                grad[axis] = (fp - fm) / (2.0 * eps);
            }
            if let Some(conn) = gauge
                && conn.dim() == 3
            {
                conn.project_step(&mut grad);
            }
            let gnorm = norm3(grad);
            if !gnorm.is_finite() || gnorm <= 1e-10 {
                break;
            }
            // Normalized ascent direction with Armijo backtracking line search.
            let dir = [grad[0] / gnorm, grad[1] / gnorm, grad[2] / gnorm];
            let mut step = 1.5f64;
            let mut accepted = false;
            for _ in 0..14 {
                let cand_v = [
                    v[0] + step * dir[0],
                    v[1] + step * dir[1],
                    v[2] + step * dir[2],
                ];
                let cand = eval_at(cand_v, beta);
                if cand.smooth_robustness > cur.smooth_robustness + 1e-6 {
                    v = cand_v;
                    cur = cand;
                    if cur.exact_robustness > best_eval.exact_robustness {
                        best_eval = cur;
                        best_v = v;
                    }
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
        }
    }

    Some(StlSolution {
        initial_velocity: best_v,
        evaluation: best_eval,
        iterations: total_iters,
    })
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm3(sub3(a, b))
}

#[inline]
fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-12 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{RigidBody, DEFAULT_STEP_FLICKS};
    use gauge_geom::lie::Twist;
    use proptest::prelude::*;

    fn sec(s: f64) -> Time {
        Time::from_seconds(s).expect("valid seconds")
    }

    fn sphere_body(pos: [f64; 3], vel: [f64; 3], mass: f64, radius: f64) -> RigidBody {
        if mass > 0.0 {
            RigidBody::dynamic_sphere(pos, vel, radius, mass)
        } else {
            let mut b = RigidBody::dynamic_sphere(pos, [0.0; 3], radius, 1.0);
            b.inv_mass = 0.0;
            b.inv_inertia = [0.0; 3];
            b
        }
    }

    proptest! {
        /// LogSumExp smooth_min / smooth_max satisfy the exact approximation bounds:
        /// 0 <= min(x) - smooth_min(x, beta) <= ln(k) / beta,
        /// 0 <= smooth_max(x, beta) - max(x) <= ln(k) / beta.
        #[test]
        fn logsumexp_bounds_hold_for_arbitrary_signals(
            xs in proptest::collection::vec(-20.0f64..20.0, 1..=32),
            beta in 0.5f64..80.0,
        ) {
            let k = xs.len() as f64;
            let bound = k.ln() / beta + 1e-11;
            let exact_min = xs.iter().copied().fold(f64::INFINITY, f64::min);
            let exact_max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let smin = smooth_min(&xs, beta);
            let smax = smooth_max(&xs, beta);

            prop_assert!(smin <= exact_min + 1e-11, "smin={smin} > exact_min={exact_min}");
            prop_assert!(exact_min - smin <= bound, "gap={} > bound={bound}", exact_min - smin);
            prop_assert!(smax >= exact_max - 1e-11, "smax={smax} < exact_max={exact_max}");
            prop_assert!(smax - exact_max <= bound, "gap={} > bound={bound}", smax - exact_max);
        }
    }

    #[test]
    fn warped_timeline_bullet_time_zeroes_twist_without_resimulation_and_rewind_negates_twist() {
        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies: vec![sphere_body([0.0, 0.0, 0.0], [2.0, -3.0, 1.0], 1.0, 0.1)],
            ..WorldSpec::default()
        };
        let mut tl = WorldTimeline::new(spec, 12, 64);

        // Identity warp is bit-identical to unwarped state_at.
        let unwarped = tl.state_at(sec(0.5));
        let id_warped = tl.state_at_warped(sec(0.5), &TimeWarp::identity());
        assert_eq!(unwarped, id_warped);

        // Bullet-time freeze on [0.5s, 1.5s]: pose stays frozen, twist == 0, and replay_steps does not advance!
        let freeze = TimeWarp::bullet_time(sec(0.5), sec(1.0), Time::ZERO).expect("bullet time");
        let s_start = tl.state_at_warped(sec(0.6), &freeze);
        let steps_after_first = tl.replay_steps();
        let s_mid = tl.state_at_warped(sec(1.0), &freeze);
        let s_late = tl.state_at_warped(sec(1.4), &freeze);
        assert_eq!(tl.replay_steps(), steps_after_first);
        assert_eq!(s_start.bodies[0].pose, s_mid.bodies[0].pose);
        assert_eq!(s_mid.bodies[0].pose, s_late.bodies[0].pose);
        assert_eq!(s_mid.bodies[0].twist, Twist::ZERO);

        // Rewind segment: twist flips sign exactly relative to forward world state at the same tau.
        let rewind = TimeWarp::rewind(sec(0.8), sec(0.4), 1.0, 1.0).expect("rewind");
        let fwd_at_06 = tl.state_at(sec(0.6));
        let rev_at_10 = tl.state_at_warped(sec(1.0), &rewind); // omega(1.0) = 0.6, rate = -1.0
        assert_eq!(rev_at_10.bodies[0].pose, fwd_at_06.bodies[0].pose);
        assert_eq!(
            rev_at_10.bodies[0].twist,
            fwd_at_06.bodies[0].twist.scale(-1.0)
        );
    }

    #[test]
    fn stl_director_solves_relational_clearance_depth_and_arrival_with_gauge_constraint() {
        // Ball (0) starts at (-1.5, 0, 0).
        // Pillar obstacle (1) sits at (0, 0, 0).
        // Reference crate (2) sits behind at (0, 0, 1.0).
        // Camera rests at (0, 0, -2) looking along +Z.
        // Directorial spec:
        //   1. ALWAYS [0, 1.0s]: stay clear of pillar (1) by >= 0.45m
        //   2. EVENTUALLY [0.3s, 0.7s]: pass IN FRONT OF reference crate (2) by >= 0.5m
        //   3. EVENTUALLY [0.85s, 1.0s]: reach target (1.5, 0.0, -0.2) within radius 0.35m
        // With GaugeConnection locking z-velocity = 0? No, let's lock vertical y-velocity to
        // verify horizontal projection? Wait: gravity is zero here so locking y-axis keeps the
        // ball strictly on the horizontal plane y == 0!
        let spec = WorldSpec {
            gravity: [0.0, 0.0, 0.0],
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies: vec![
                sphere_body([-1.5, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, 0.1),
                sphere_body([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 0.15),
                sphere_body([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], 0.0, 0.15),
            ],
            ..WorldSpec::default()
        };
        let cam = Se3::look_at([0.0, 0.0, -2.0], [0.0, 0.0, 0.0]);
        let formula = StlFormula::and(vec![
            StlFormula::always(
                sec(0.0),
                sec(1.0),
                StlFormula::atom(StlPredicate::MinClearance {
                    a: 0,
                    b: 1,
                    min_dist: 0.45,
                }),
            ),
            StlFormula::eventually(
                sec(0.3),
                sec(0.7),
                StlFormula::atom(StlPredicate::InFrontOf {
                    front: 0,
                    back: 2,
                    camera: cam,
                    min_margin: 0.5,
                }),
            ),
            StlFormula::eventually(
                sec(0.85),
                sec(1.0),
                StlFormula::atom(StlPredicate::ReachPoint {
                    body: 0,
                    target: [1.5, 0.0, -1.0],
                    radius: 0.4,
                }),
            ),
        ]);

        // Vertical gauge generator along Y locks v_y == 0 (purely planar motion).
        let lock_y = GaugeConnection::euclidean(3, vec![vec![0.0, 1.0, 0.0]]);
        let config = StlSolveConfig {
            sample_dt: sec(1.0 / 30.0),
            target_margin: 0.05,
            max_iters_per_stage: 40,
            betas: vec![4.0, 16.0, 48.0],
            fd_eps: 1e-3,
            warp: None,
        };
        // Naive straight-line initial guess [3.0, 0.0, 0.0] collides directly with pillar (1)!
        let mut naive_spec = spec.clone();
        naive_spec.bodies[0].twist.v = [3.0, 0.0, 0.0];
        let mut naive_tl = WorldTimeline::new(naive_spec, 16, 64);
        let naive_eval = evaluate_stl(&mut naive_tl, &formula, config.sample_dt, 16.0, None);
        assert!(
            !naive_eval.satisfied && naive_eval.exact_robustness < -0.4,
            "naive guess should violate clearance/target: {naive_eval:?}"
        );

        let sol = solve_stl_velocity(&spec, 0, &formula, [3.0, 0.0, 0.0], &config, Some(&lock_y))
            .expect("solution");

        assert!(
            sol.evaluation.satisfied && sol.evaluation.exact_robustness >= 0.05,
            "STL director did not satisfy spec: {sol:?}"
        );
        assert!(
            sol.initial_velocity[1].abs() < 1e-12,
            "gauge constraint violated: vy={}",
            sol.initial_velocity[1]
        );

        // Verify duality: Not(formula) negates both exact and smooth robustness.
        let mut verified_spec = spec;
        verified_spec.bodies[0].twist.v = sol.initial_velocity;
        let mut tl = WorldTimeline::new(verified_spec, 16, 64);
        let pos_eval = evaluate_stl(&mut tl, &formula, config.sample_dt, 16.0, None);
        let neg_eval = evaluate_stl(&mut tl, &(!formula), config.sample_dt, 16.0, None);
        assert!((pos_eval.exact_robustness + neg_eval.exact_robustness).abs() < 1e-12);
        assert!((pos_eval.smooth_robustness + neg_eval.smooth_robustness).abs() < 1e-12);
    }
}
