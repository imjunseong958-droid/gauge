//! Forward-mode automatic differentiation, one family for every crate: [`Dual<T>`] carries a value
//! and one directional derivative, [`Jet<T, K>`] a value and `K` partial derivatives, over a real
//! scalar `T` ([`Real`], `f32` or `f64`). Both are arithmetic in the truncated polynomial algebra
//! `T[ε₁, …, ε_K] / (εᵢ εⱼ)` (Griewank & Walther, *Evaluating Derivatives*, ch. 3): a jet is the
//! `K` duals of one point evaluated at once, lane `i` of every jet operation doing what the dual
//! operation does to the derivative along direction `i`, so one jet pass gives the gradient that
//! `K` dual passes give, bit for bit.
//!
//! Physics rollouts (`gauge-sim`) and differentiable 4D solvers run generically over
//! `S: SimScalar`:
//! - `S = f64` executes bit-for-bit identical zero-overhead primal arithmetic.
//! - `S = Dual64` propagates a single directional derivative `(value, deriv)`.
//! - `S = Jet64<K>` propagates `K` exact partial derivatives `(value, [d/dx_0, ..., d/dx_{K-1}])`
//!   in a single forward pass (e.g., `Jet64<3>` replaces 6 finite-difference rollouts with 1 exact
//!   AD pass when solving 3-DOF launch velocities).
//!
//! `gauge-kernel` builds its kernel number type (`Num`) on `Dual<f32>` and `Jet<f32, K>`.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// The real scalar a [`Dual`] or [`Jet`] is built over.
///
/// The two scalars divide differently, each as its users always have, because what a dual's
/// division rounds to is part of their results:
/// - `f64` divides exactly: the value of `a / b` is the plain quotient, so a `gauge-sim` rollout
///   on jets keeps its value bit for bit the `f64` rollout's, and the tangent is
///   `(da − q db) / b`.
/// - `f32`, `gauge-kernel`'s scalar, multiplies by the reciprocal: the value is `a · (1/b)` and
///   the tangent `(da b − a db) · (1/b)²`, which the auto-grade's numbers rest on.
pub trait Real:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;

    /// The value of the quotient `a / b` of two duals, and a factor that [`Self::div_tangent`]
    /// takes for every direction.
    fn div_value(a: Self, b: Self) -> (Self, Self);

    /// The derivative of `a / b` along one direction, where `da` and `db` are the derivatives of
    /// `a` and `b` along it and `(q, factor)` is what [`Self::div_value`] gave.
    fn div_tangent(a: Self, b: Self, q: Self, factor: Self, da: Self, db: Self) -> Self;
}

impl Real for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline(always)]
    fn div_value(a: f64, b: f64) -> (f64, f64) {
        (a / b, b)
    }

    #[inline(always)]
    fn div_tangent(_a: f64, b: f64, q: f64, _factor: f64, da: f64, db: f64) -> f64 {
        (da - q * db) / b
    }
}

impl Real for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline(always)]
    fn div_value(a: f32, b: f32) -> (f32, f32) {
        let inv = 1.0 / b;
        (a * inv, inv * inv)
    }

    #[inline(always)]
    fn div_tangent(a: f32, b: f32, _q: f32, factor: f32, da: f32, db: f32) -> f32 {
        (da * b - a * db) * factor
    }
}

/// A dual number `value + deriv ε` with `ε² = 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dual<T> {
    pub value: T,
    pub deriv: T,
}

/// [`Dual`] over `f64`.
pub type Dual64 = Dual<f64>;

impl<T: Real> Dual<T> {
    pub const ZERO: Self = Self::constant(T::ZERO);
    pub const ONE: Self = Self::constant(T::ONE);

    #[inline(always)]
    pub const fn new(value: T, deriv: T) -> Self {
        Self { value, deriv }
    }

    /// A constant with zero derivative.
    #[inline(always)]
    pub const fn constant(value: T) -> Self {
        Self {
            value,
            deriv: T::ZERO,
        }
    }

    /// An independent variable with unit derivative (`d/dx x = 1`).
    #[inline(always)]
    pub const fn variable(value: T) -> Self {
        Self {
            value,
            deriv: T::ONE,
        }
    }
}

impl<T: Real> Add for Dual<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            deriv: self.deriv + rhs.deriv,
        }
    }
}

impl<T: Real> Sub for Dual<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            deriv: self.deriv - rhs.deriv,
        }
    }
}

impl<T: Real> Mul for Dual<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            deriv: self.deriv * rhs.value + self.value * rhs.deriv,
        }
    }
}

impl<T: Real> Div for Dual<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let (q, factor) = T::div_value(self.value, rhs.value);
        Self {
            value: q,
            deriv: T::div_tangent(self.value, rhs.value, q, factor, self.deriv, rhs.deriv),
        }
    }
}

impl<T: Real> Neg for Dual<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            deriv: -self.deriv,
        }
    }
}

/// A first-order jet: `value` and the `K` partial derivatives `grad` of one point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet<T, const K: usize> {
    pub value: T,
    pub grad: [T; K],
}

/// [`Jet`] over `f64`.
pub type Jet64<const K: usize> = Jet<f64, K>;

impl<T: Real, const K: usize> Default for Jet<T, K> {
    fn default() -> Self {
        Self::ZERO
    }
}

impl<T: Real, const K: usize> Jet<T, K> {
    pub const ZERO: Self = Self::constant(T::ZERO);
    pub const ONE: Self = Self::constant(T::ONE);

    #[inline(always)]
    pub const fn new(value: T, grad: [T; K]) -> Self {
        Self { value, grad }
    }

    #[inline(always)]
    pub const fn constant(value: T) -> Self {
        Self {
            value,
            grad: [T::ZERO; K],
        }
    }

    /// Seed the `axis`-th independent variable (with `grad[axis] = 1`, others `0`).
    /// If `axis >= K`, returns a constant with zero gradient.
    #[inline(always)]
    pub const fn variable(value: T, axis: usize) -> Self {
        let mut grad = [T::ZERO; K];
        if axis < K {
            grad[axis] = T::ONE;
        }
        Self { value, grad }
    }

    /// The dual of lane `axis`: this jet's value and its derivative along `axis`.
    #[inline(always)]
    pub const fn lane(self, axis: usize) -> Dual<T> {
        Dual {
            value: self.value,
            deriv: self.grad[axis],
        }
    }

    /// A jet with `value` whose lane `i` is `f(i, self.grad[i])`.
    #[inline(always)]
    pub fn map_lanes(self, value: T, mut f: impl FnMut(usize, T) -> T) -> Self {
        let mut grad = self.grad;
        for (i, lane) in grad.iter_mut().enumerate() {
            *lane = f(i, *lane);
        }
        Self { value, grad }
    }
}

impl<T: Real, const K: usize> Add for Jet<T, K> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.map_lanes(self.value + rhs.value, |i, g| g + rhs.grad[i])
    }
}

impl<T: Real, const K: usize> Sub for Jet<T, K> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.map_lanes(self.value - rhs.value, |i, g| g - rhs.grad[i])
    }
}

/// `da b + a db`: the tangent of `a b`, as `Dual * Dual` rounds it.
#[inline(always)]
fn product_rule<T: Real>(da: T, b: T, a: T, db: T) -> T {
    da * b + a * db
}

impl<T: Real, const K: usize> Mul for Jet<T, K> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.map_lanes(self.value * rhs.value, |i, g| {
            product_rule(g, rhs.value, self.value, rhs.grad[i])
        })
    }
}

impl<T: Real, const K: usize> Div for Jet<T, K> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let (q, factor) = T::div_value(self.value, rhs.value);
        self.map_lanes(q, |i, g| {
            T::div_tangent(self.value, rhs.value, q, factor, g, rhs.grad[i])
        })
    }
}

impl<T: Real, const K: usize> Neg for Jet<T, K> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.map_lanes(-self.value, |_, g| -g)
    }
}

/// The ordered scalar ring over which deterministic physics substeps and 4D kinematic kernels run.
///
/// Running with `f64` gives exact primal determinism; running with [`Dual64`] or [`Jet64`]
/// computes exact forward-mode derivatives through the same code path without duplicating physics.
pub trait SimScalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;

    fn from_f64(v: f64) -> Self;
    fn val(self) -> f64;
    fn scale_f64(self, s: f64) -> Self;
    fn sqrt(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn atan2(self, x: Self) -> Self;
    fn exp(self) -> Self;
    fn abs(self) -> Self;
    fn clamp_scalar(self, lo: Self, hi: Self) -> Self;
    /// `max(self, other)` with strict primal tie-breaking (`> other`) so inactive clamping
    /// produces zero tangent.
    fn max_f64(self, other: f64) -> Self;
    /// Non-negative clamp (`>= 0.0`) preserving the right-hand derivative at `0.0` (used for
    /// non-negative physical parameters such as damping).
    fn max_nonneg(self) -> Self;
}

impl SimScalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline]
    fn val(self) -> f64 {
        self
    }

    #[inline]
    fn scale_f64(self, s: f64) -> Self {
        self * s
    }

    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        f64::sin_cos(self)
    }

    #[inline]
    fn atan2(self, x: Self) -> Self {
        f64::atan2(self, x)
    }

    #[inline]
    fn exp(self) -> Self {
        f64::exp(self)
    }

    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }

    #[inline]
    fn clamp_scalar(self, lo: Self, hi: Self) -> Self {
        f64::clamp(self, lo, hi)
    }

    #[inline]
    fn max_f64(self, other: f64) -> Self {
        f64::max(self, other)
    }

    #[inline]
    fn max_nonneg(self) -> Self {
        f64::max(self, 0.0)
    }
}

/// [`SimScalar`] for a dual and a jet, written once: `$lanes` maps a jet or dual to its value
/// with each derivative lane replaced, so the jet's lane `i` is the dual's derivative along `i`.
macro_rules! sim_scalar_rules {
    () => {
        const ZERO: Self = Self::ZERO;
        const ONE: Self = Self::ONE;

        #[inline]
        fn from_f64(v: f64) -> Self {
            Self::constant(v)
        }

        #[inline]
        fn val(self) -> f64 {
            self.value
        }

        #[inline]
        fn scale_f64(self, s: f64) -> Self {
            self.lanes(self.value * s, |g| g * s)
        }

        #[inline]
        fn sqrt(self) -> Self {
            let r = self.value.sqrt();
            if r > 0.0 {
                let inv = 0.5 / r;
                self.lanes(r, |g| g * inv)
            } else if r.is_nan() {
                self.lanes(r, |_| f64::NAN)
            } else {
                Self::constant(r)
            }
        }

        #[inline]
        fn sin_cos(self) -> (Self, Self) {
            let (s, c) = self.value.sin_cos();
            (self.lanes(s, |g| c * g), self.lanes(c, |g| -s * g))
        }

        #[inline]
        fn atan2(self, x: Self) -> Self {
            let value = self.value.atan2(x.value);
            let r2 = x.value * x.value + self.value * self.value;
            if r2 > 0.0 {
                let inv = 1.0 / r2;
                self.lanes_with(&x, value, |g, xg| (x.value * g - self.value * xg) * inv)
            } else {
                Self::constant(value)
            }
        }

        #[inline]
        fn exp(self) -> Self {
            let e = self.value.exp();
            self.lanes(e, |g| e * g)
        }

        #[inline]
        fn abs(self) -> Self {
            if self.value.is_nan() {
                self.lanes(f64::NAN, |_| f64::NAN)
            } else if self.value > 0.0 {
                self
            } else if self.value < 0.0 {
                -self
            } else {
                Self::ZERO
            }
        }

        #[inline]
        fn clamp_scalar(self, lo: Self, hi: Self) -> Self {
            if self.value < lo.value {
                lo
            } else if self.value > hi.value {
                hi
            } else {
                self
            }
        }

        #[inline]
        fn max_f64(self, other: f64) -> Self {
            if self.value > other {
                self
            } else {
                Self::constant(other)
            }
        }

        #[inline]
        fn max_nonneg(self) -> Self {
            if self.value > 0.0 {
                self
            } else if self.value == 0.0 {
                self.lanes(0.0, |g| g)
            } else {
                Self::ZERO
            }
        }
    };
}

impl Dual<f64> {
    #[inline(always)]
    fn lanes(self, value: f64, f: impl Fn(f64) -> f64) -> Self {
        Self {
            value,
            deriv: f(self.deriv),
        }
    }

    #[inline(always)]
    fn lanes_with(self, other: &Self, value: f64, f: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            value,
            deriv: f(self.deriv, other.deriv),
        }
    }
}

impl<const K: usize> Jet<f64, K> {
    #[inline(always)]
    fn lanes(self, value: f64, f: impl Fn(f64) -> f64) -> Self {
        self.map_lanes(value, |_, g| f(g))
    }

    #[inline(always)]
    fn lanes_with(self, other: &Self, value: f64, f: impl Fn(f64, f64) -> f64) -> Self {
        self.map_lanes(value, |i, g| f(g, other.grad[i]))
    }
}

impl SimScalar for Dual<f64> {
    sim_scalar_rules!();
}

impl<const K: usize> SimScalar for Jet<f64, K> {
    sim_scalar_rules!();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn composite<S: SimScalar>(x: S, y: S, z: S) -> S {
        let (sx, cx) = x.sin_cos();
        let r = (x * x + y * y + S::from_f64(0.5)).sqrt();
        let ang = y.atan2(x + S::from_f64(2.5));
        (sx * r + cx * ang) / (z.exp() + S::ONE)
    }

    /// Every [`SimScalar`] operation, the non-smooth ones near their kinks.
    fn every_rule<S: SimScalar>(x: S, y: S, z: S) -> S {
        let a = (x * y - z).abs().max_nonneg().max_f64(-0.25);
        let b = (x / (y.exp() + S::ONE)).clamp_scalar(S::from_f64(-0.4), S::from_f64(0.6));
        let c = (a * a + b.scale_f64(3.0)).sqrt();
        composite(a + c, b - z, x.atan2(y)) * c
    }

    /// Bit for bit, or both NaN: Rust leaves the sign and payload of a NaN unspecified
    /// (RFC 3514), so two evaluations of one expression may give NaNs that differ in their bits.
    fn same<T: Real + Into<f64>>(a: T, b: T) -> bool {
        let (a, b): (f64, f64) = (a.into(), b.into());
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    proptest::proptest! {
        #[test]
        fn jet64_matches_central_differences(
            x in -1.5f64..1.5,
            y in -1.5f64..1.5,
            z in -1.5f64..1.5,
        ) {
            let jx = Jet64::<3>::variable(x, 0);
            let jy = Jet64::<3>::variable(y, 1);
            let jz = Jet64::<3>::variable(z, 2);
            let out = composite(jx, jy, jz);
            let primal = composite(x, y, z);
            proptest::prop_assert!((out.value - primal).abs() < 1e-14);

            let eps = 1e-6;
            let fd = [
                (composite(x + eps, y, z) - composite(x - eps, y, z)) / (2.0 * eps),
                (composite(x, y + eps, z) - composite(x, y - eps, z)) / (2.0 * eps),
                (composite(x, y, z + eps) - composite(x, y, z - eps)) / (2.0 * eps),
            ];
            for k in 0..3 {
                let err = (out.grad[k] - fd[k]).abs();
                let tol = 1e-6 * (1.0 + fd[k].abs());
                proptest::prop_assert!(err < tol, "axis {k}: ad={} fd={} err={err}", out.grad[k], fd[k]);
            }
        }

        /// One jet pass is the `K` dual passes, one direction each, bit for bit, and its value
        /// is the `f64` primal bit for bit, through every rule.
        #[test]
        fn a_jet_is_its_duals_bit_for_bit(
            x in -1.5f64..1.5,
            y in -1.5f64..1.5,
            z in -1.5f64..1.5,
            kink in 0usize..4,
        ) {
            // Put the point on a kink of `abs` / `max_nonneg` some of the time.
            let z = if kink == 0 { x * y } else { z };
            let at = [x, y, z];
            let jet = every_rule(
                Jet64::<3>::variable(x, 0),
                Jet64::<3>::variable(y, 1),
                Jet64::<3>::variable(z, 2),
            );
            proptest::prop_assert!(same(jet.value, every_rule(x, y, z)));
            for axis in 0..3 {
                let seed = |i: usize| if i == axis { Dual64::variable(at[i]) } else { Dual64::constant(at[i]) };
                let dual = every_rule(seed(0), seed(1), seed(2));
                proptest::prop_assert!(same(dual.value, jet.value));
                proptest::prop_assert!(same(dual.deriv, jet.grad[axis]), "axis {}", axis);
                proptest::prop_assert!(same(jet.lane(axis).deriv, dual.deriv));
            }
        }

        /// The same holds over `f32`, whose division is the reciprocal rule.
        #[test]
        fn f32_jets_divide_as_f32_duals_do(
            a in proptest::array::uniform4(-4.0f32..4.0),
        ) {
            let jets: [Jet<f32, 4>; 4] = std::array::from_fn(|i| Jet::variable(a[i], i));
            let f = |v: [Jet<f32, 4>; 4]| (v[0] * v[1] - v[2]) / (v[3] * v[3] + Jet::ONE) / (v[0] + Jet::constant(5.0));
            let out = f(jets);
            for axis in 0..4 {
                let seed: [Dual<f32>; 4] = std::array::from_fn(|i| if i == axis { Dual::variable(a[i]) } else { Dual::constant(a[i]) });
                let g = |v: [Dual<f32>; 4]| (v[0] * v[1] - v[2]) / (v[3] * v[3] + Dual::ONE) / (v[0] + Dual::constant(5.0));
                let dual = g(seed);
                proptest::prop_assert!(same(dual.value, out.value));
                proptest::prop_assert!(same(dual.deriv, out.grad[axis]));
            }
        }
    }

    #[test]
    fn non_smooth_tie_breaking_matches_physics_contract() {
        let z = Jet64::<2>::variable(0.0, 0);
        // max_f64 uses strict `>` so at 0.0 tangent is zero.
        assert_eq!(z.max_f64(0.0).grad, [0.0, 0.0]);
        // max_nonneg uses `>=` so at 0.0 right-hand derivative is preserved.
        assert_eq!(z.max_nonneg().grad, [1.0, 0.0]);
        // sqrt(0) and abs(0) remain finite with zero tangent.
        assert_eq!(z.sqrt().grad, [0.0, 0.0]);
        assert_eq!(z.abs().grad, [0.0, 0.0]);
        assert_eq!(z.atan2(Jet64::ZERO).grad, [0.0, 0.0]);
    }

    #[test]
    fn the_two_division_rules_are_the_ones_their_users_had() {
        // f64: the value is the exact quotient.
        let q = Dual64::variable(1.0) / Dual64::constant(3.0);
        assert_eq!(q.value.to_bits(), (1.0f64 / 3.0).to_bits());
        // f32: the value is the product with the reciprocal, which differs from the quotient
        // in its last bit for some operands.
        let (a, b) = (0.1f32, 0.3f32);
        let r = Dual::<f32>::constant(a) / Dual::constant(b);
        assert_eq!(r.value.to_bits(), (a * (1.0 / b)).to_bits());
        assert_ne!((a * (1.0 / b)).to_bits(), (a / b).to_bits());
    }
}
