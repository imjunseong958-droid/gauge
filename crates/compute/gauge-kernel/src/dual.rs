//! Forward-mode automatic differentiation over [`Num`], on `gauge_geom::dual`'s family.
//!
//! Any kernel written generically over [`Num`] can be evaluated with [`Dual`] to obtain both its
//! value and exact analytical derivative in a single pass, or with [`Jet`] to obtain `K` partial
//! derivatives in one pass, lane `i` of a jet doing exactly what a [`Dual`] seeded along `i` does,
//! enabling gradient-based optimization (inverse color grading, parameter fitting, and
//! director-guided control).

use crate::Num;

/// A dual number `value + deriv * ε` with `ε² = 0`.
pub type Dual = gauge_geom::dual::Dual<f32>;

/// A value and its `K` partial derivatives (`gauge_geom::dual::Jet` over `f32`).
pub type Jet<const K: usize> = gauge_geom::dual::Jet<f32, K>;

/// The derivative rules of [`Num`], written once for a dual and a jet: `lanes(value, f)` gives
/// `value` with every derivative lane `g` replaced by `f(g)`, and `lanes2` the same over the
/// lanes of two numbers at once.
macro_rules! num_rules {
    () => {
        #[inline(always)]
        fn lit(value: f32) -> Self {
            Self::constant(value)
        }

        #[inline(always)]
        fn min(self, other: Self) -> Self {
            if self.value <= other.value {
                self
            } else {
                other
            }
        }

        #[inline(always)]
        fn max(self, other: Self) -> Self {
            if self.value >= other.value {
                self
            } else {
                other
            }
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            let v = self.value.sqrt();
            let twice = 2.0 * v;
            lanes(
                self,
                v,
                |d| if v > 0.0 && d != 0.0 { d / twice } else { 0.0 },
            )
        }

        #[inline(always)]
        fn abs(self) -> Self {
            if self.value >= 0.0 {
                self
            } else {
                -self
            }
        }

        #[inline(always)]
        fn hypot(self, other: Self) -> Self {
            let h = self.value.hypot(other.value);
            lanes2(self, other, h, |d, od| {
                if h > 0.0 {
                    (self.value * d + other.value * od) / h
                } else {
                    0.0
                }
            })
        }

        #[inline(always)]
        fn pow(self, power: f32) -> Self {
            let value = self.value.powf(power);
            // Worked out only where some lane takes it: it is the same number either way.
            let slope = if self.moves() {
                power * self.value.powf(power - 1.0)
            } else {
                0.0
            };
            let rule = if power == 0.0 {
                Rule::Zero
            } else if (power - 1.0).abs() == 0.0 {
                Rule::Keep
            } else if self.value <= 0.0 && power < 1.0 {
                Rule::Zero
            } else {
                Rule::Scale(slope)
            };
            lanes(self, value, |d| if d == 0.0 { 0.0 } else { rule.apply(d) })
        }

        #[inline(always)]
        fn powf(self, power: Self) -> Self {
            let value = self.value.powf(power.value);
            // Worked out only where some lane takes them: they are the same numbers either way.
            let slope = if self.moves() {
                power.value * self.value.powf(power.value - 1.0)
            } else {
                0.0
            };
            let growth = if power.moves() {
                value * self.value.ln()
            } else {
                0.0
            };
            // Which rule a lane's derivative takes, but for a lane that does not move, is the
            // same in every lane.
            let base_rule = if power.value == 0.0 {
                Rule::Zero
            } else if (power.value - 1.0).abs() == 0.0 {
                Rule::Keep
            } else if self.value <= 0.0 && power.value < 1.0 {
                Rule::Zero
            } else {
                Rule::Scale(slope)
            };
            let no_growth = self.value <= 0.0;
            lanes2(self, power, value, |d, pd| {
                let d_base = if d == 0.0 { 0.0 } else { base_rule.apply(d) };
                let d_exp = if pd == 0.0 || no_growth {
                    0.0
                } else {
                    growth * pd
                };
                d_base + d_exp
            })
        }

        #[inline(always)]
        fn exp(self) -> Self {
            let v = self.value.exp();
            lanes(self, v, |d| v * d)
        }

        #[inline(always)]
        fn ln(self) -> Self {
            let value = self.value.ln();
            lanes(self, value, |d| {
                if d == 0.0 || self.value <= 0.0 {
                    0.0
                } else {
                    d / self.value
                }
            })
        }

        #[inline(always)]
        fn log10(self) -> Self {
            let value = self.value.log10();
            let scale = self.value * std::f32::consts::LN_10;
            lanes(self, value, |d| {
                if d == 0.0 || self.value <= 0.0 {
                    0.0
                } else {
                    d / scale
                }
            })
        }

        #[inline(always)]
        fn sin(self) -> Self {
            let (s, c) = self.value.sin_cos();
            lanes(self, s, |d| c * d)
        }

        #[inline(always)]
        fn cos(self) -> Self {
            let (s, c) = self.value.sin_cos();
            lanes(self, c, |d| -s * d)
        }

        #[inline(always)]
        fn tan(self) -> Self {
            let (s, c) = self.value.sin_cos();
            let c2 = c * c;
            lanes(self, s / c, |d| {
                if d == 0.0 || c2 <= 1e-12 {
                    0.0
                } else {
                    d / c2
                }
            })
        }

        #[inline(always)]
        fn atan2(self, x: Self) -> Self {
            let value = self.value.atan2(x.value);
            let h = self.value.hypot(x.value);
            lanes2(self, x, value, |d, xd| {
                if (d == 0.0 && xd == 0.0) || h == 0.0 || !h.is_finite() {
                    0.0
                } else {
                    ((x.value / h) * d - (self.value / h) * xd) / h
                }
            })
        }

        #[inline(always)]
        fn hash21(self, y: Self) -> Self {
            Self::constant(crate::hash21_bits(self.value, y.value))
        }

        #[inline(always)]
        fn floor(self) -> Self {
            Self::constant(self.value.floor())
        }

        #[inline(always)]
        fn fract(self) -> Self {
            lanes(self, self.value - self.value.floor(), |d| d)
        }

        #[inline(always)]
        fn rem_euclid(self, by: Self) -> Self {
            let abs_by = by.value.abs();
            let q = (self.value / abs_by).floor();
            let sign_by = if by.value < 0.0 { -1.0 } else { 1.0 };
            let turns = q * sign_by;
            lanes2(self, by, self.value.rem_euclid(by.value), |d, bd| {
                d - turns * bd
            })
        }

        #[inline(always)]
        fn if_at_most<const N: usize>(
            self,
            limit: Self,
            yes: impl FnOnce() -> [Self; N],
            no: impl FnOnce() -> [Self; N],
        ) -> [Self; N] {
            if self.value <= limit.value {
                yes()
            } else {
                no()
            }
        }

        #[inline(always)]
        fn if_less<const N: usize>(
            self,
            limit: Self,
            yes: impl FnOnce() -> [Self; N],
            no: impl FnOnce() -> [Self; N],
        ) -> [Self; N] {
            if self.value < limit.value {
                yes()
            } else {
                no()
            }
        }

        #[inline(always)]
        fn sample_lut1d(
            self,
            lut: Option<&crate::egraph::ToneLut1D>,
            channel: usize,
            _row: u16,
        ) -> Self {
            match lut {
                Some(lut) => {
                    let (value, slope) = lut.eval_channel_deriv(self.value, channel);
                    lanes(self, value, |d| slope * d)
                }
                None => self.clamp(Self::constant(0.0), Self::constant(1.0)),
            }
        }
    };
}

/// What a power does to a derivative lane that moves: nothing of it, all of it, or a multiple.
#[derive(Clone, Copy)]
enum Rule {
    Zero,
    Keep,
    Scale(f32),
}

impl Rule {
    #[inline(always)]
    fn apply(self, d: f32) -> f32 {
        match self {
            Rule::Zero => 0.0,
            Rule::Keep => d,
            Rule::Scale(by) => by * d,
        }
    }
}

impl Num for Dual {
    num_rules!();
}

impl<const K: usize> Num for Jet<K> {
    num_rules!();
}

/// What [`num_rules`] needs of a number's derivative lanes, one lane for a [`Dual`] and `K` for
/// a [`Jet`].
trait Lanes: Sized {
    /// `value`, with every derivative lane `d` replaced by `f(d)`.
    fn lanes(self, value: f32, f: impl Fn(f32) -> f32) -> Self;
    /// `value`, with lane `i` replaced by `f(d, e)` of lane `i` of `self` and of `other`.
    fn lanes2(self, other: Self, value: f32, f: impl Fn(f32, f32) -> f32) -> Self;
    /// Whether any derivative lane is not zero.
    fn moves(&self) -> bool;
}

impl Lanes for Dual {
    #[inline(always)]
    fn lanes(self, value: f32, f: impl Fn(f32) -> f32) -> Self {
        Self::new(value, f(self.deriv))
    }
    #[inline(always)]
    fn lanes2(self, other: Self, value: f32, f: impl Fn(f32, f32) -> f32) -> Self {
        Self::new(value, f(self.deriv, other.deriv))
    }
    #[inline(always)]
    fn moves(&self) -> bool {
        self.deriv != 0.0
    }
}

impl<const K: usize> Lanes for Jet<K> {
    #[inline(always)]
    fn lanes(self, value: f32, f: impl Fn(f32) -> f32) -> Self {
        self.map_lanes(value, |_, d| f(d))
    }
    #[inline(always)]
    fn lanes2(self, other: Self, value: f32, f: impl Fn(f32, f32) -> f32) -> Self {
        self.map_lanes(value, |i, d| f(d, other.grad[i]))
    }
    #[inline(always)]
    fn moves(&self) -> bool {
        self.grad.iter().any(|d| *d != 0.0)
    }
}

#[inline(always)]
fn lanes<N: Lanes>(x: N, value: f32, f: impl Fn(f32) -> f32) -> N {
    x.lanes(value, f)
}

#[inline(always)]
fn lanes2<N: Lanes>(x: N, y: N, value: f32, f: impl Fn(f32, f32) -> f32) -> N {
    x.lanes2(y, value, f)
}

/// Evaluate `f(x)` and its exact derivative `f'(x)` at `at`.
pub fn derivative(f: impl Fn(Dual) -> Dual, at: f32) -> (f32, f32) {
    let out = f(Dual::variable(at));
    (out.value, out.deriv)
}

/// Evaluate `f(x)` and its exact gradient `∇f(x)` at `at` in `K` forward passes.
pub fn gradient<const K: usize>(f: impl Fn([Dual; K]) -> Dual, at: [f32; K]) -> (f32, [f32; K]) {
    let mut value = 0.0;
    let mut grad = [0.0; K];
    for (axis, slot) in grad.iter_mut().enumerate() {
        let args = std::array::from_fn(|i| {
            if i == axis {
                Dual::variable(at[i])
            } else {
                Dual::constant(at[i])
            }
        });
        let out = f(args);
        if axis == 0 {
            value = out.value;
        }
        *slot = out.deriv;
    }
    (value, grad)
}

/// Evaluate `f(x)` and its exact `O × I` Jacobian matrix `J[out][in]` at `at`.
pub fn jacobian<const I: usize, const O: usize>(
    f: impl Fn([Dual; I]) -> [Dual; O],
    at: [f32; I],
) -> ([f32; O], [[f32; I]; O]) {
    let mut values = [0.0; O];
    let mut jac = [[0.0; I]; O];
    for col in 0..I {
        let args = std::array::from_fn(|i| {
            if i == col {
                Dual::variable(at[i])
            } else {
                Dual::constant(at[i])
            }
        });
        let out = f(args);
        for ((val_slot, row_slots), item) in values.iter_mut().zip(jac.iter_mut()).zip(out) {
            if col == 0 {
                *val_slot = item.value;
            }
            row_slots[col] = item.deriv;
        }
    }
    (values, jac)
}
