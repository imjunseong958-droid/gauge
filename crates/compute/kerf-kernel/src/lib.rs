//! One source for a kernel. Written once over [`Num`], a kernel runs on the CPU as plain `f32`,
//! differentiates via [`dual::Dual`], and compiles into an algebraic/color-gauge-simplified SSA
//! graph ([`ir::Graph`]) that writes itself out as WGSL ([`program`]).

pub mod autograde;
pub mod dual;
pub mod egraph;
pub mod ir;
pub mod program;
pub mod stdlib;
pub mod wrangle;

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Bit-exact cross-architecture integer lattice hash in `[0, 1)`, matching WGSL `khash21`
/// identically across CPU (`x86_64`/`aarch64`), Vulkan, Apple Metal, and DX12.
#[inline(always)]
pub(crate) fn hash21_bits(x: f32, y: f32) -> f32 {
    let xi = if x.is_finite() {
        (x.clamp(-2_147_483_000.0, 2_147_483_000.0) + 1e-4).floor() as i32 as u32
    } else {
        0
    };
    let yi = if y.is_finite() {
        (y.clamp(-2_147_483_000.0, 2_147_483_000.0) + 1e-4).floor() as i32 as u32
    } else {
        0
    };
    let mut h = xi
        .wrapping_mul(374_761_393)
        .wrapping_add(yi.wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    ((h >> 8) as f32) * (1.0 / 16_777_216.0)
}

/// What a kernel does with a number.
pub trait Num:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn lit(value: f32) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    /// How long the line is that goes this far across and `other` down.
    fn hypot(self, other: Self) -> Self;
    fn pow(self, power: f32) -> Self;
    /// This to a power the kernel is told, where [`Num::pow`] takes one it is written with.
    fn powf(self, power: Self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn log10(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    /// Deterministic bit-exact integer lattice hash in `[0, 1)`, invariant across CPU/Vulkan/Metal/DX12.
    fn hash21(self, y: Self) -> Self;
    fn floor(self) -> Self;
    fn fract(self) -> Self;
    /// What is left of this once `by`, which is above 0, is taken from it as often as it goes.
    fn rem_euclid(self, by: Self) -> Self;
    /// `yes` where this is at most `limit`, else `no`. The CPU works out the one it takes, and WGSL both.
    fn if_at_most<const N: usize>(
        self,
        limit: Self,
        yes: impl FnOnce() -> [Self; N],
        no: impl FnOnce() -> [Self; N],
    ) -> [Self; N];

    /// `yes` where this is strictly less than `limit`, else `no` (IEEE-754: `NaN < x` is false).
    fn if_less<const N: usize>(
        self,
        limit: Self,
        yes: impl FnOnce() -> [Self; N],
        no: impl FnOnce() -> [Self; N],
    ) -> [Self; N];

    fn clamp(self, low: Self, high: Self) -> Self {
        self.max(low).min(high)
    }

    /// Linear light to sRGB display encoding (first-class color-gauge operator in [`ir::Graph`]).
    fn linear_to_srgb(self) -> Self {
        let [out] = self.if_at_most(
            Self::lit(0.003_130_8),
            || [self * Self::lit(12.92)],
            || [Self::lit(1.055) * self.pow(1.0 / 2.4) - Self::lit(0.055)],
        );
        out
    }

    /// sRGB display encoding to linear light (inverse color-gauge operator in [`ir::Graph`]).
    fn srgb_to_linear(self) -> Self {
        let [out] = self.if_at_most(
            Self::lit(0.04045),
            || [self / Self::lit(12.92)],
            || [((self + Self::lit(0.055)) / Self::lit(1.055)).pow(2.4)],
        );
        out
    }

    /// Linear-to-sRGB transfer without cancelling an immediately preceding [`Self::srgb_to_linear`],
    /// used where bit-for-bit associativity with an intermediate linear framebuffer is required.
    #[inline(always)]
    fn linear_to_srgb_exact(self) -> Self {
        self.linear_to_srgb()
    }

    /// Look up a 1024-interval linearly interpolated 1D tone LUT (`ToneLut1D`) on channel `ch`
    /// stored in GPU `aux` texture row `row` (for `Sym`, `lut` is unused).
    #[inline(always)]
    fn sample_lut1d(self, _lut: Option<&egraph::ToneLut1D>, _channel: usize, _row: u16) -> Self {
        self
    }
}

impl Num for f32 {
    #[inline(always)]
    fn lit(value: f32) -> f32 {
        value
    }
    #[inline(always)]
    fn min(self, other: f32) -> f32 {
        f32::min(self, other)
    }
    #[inline(always)]
    fn max(self, other: f32) -> f32 {
        f32::max(self, other)
    }
    #[inline(always)]
    fn sqrt(self) -> f32 {
        f32::sqrt(self)
    }
    #[inline(always)]
    fn abs(self) -> f32 {
        f32::abs(self)
    }
    #[inline(always)]
    fn hypot(self, other: f32) -> f32 {
        f32::hypot(self, other)
    }
    #[inline(always)]
    fn pow(self, power: f32) -> f32 {
        self.powf(power)
    }
    #[inline(always)]
    fn powf(self, power: f32) -> f32 {
        f32::powf(self, power)
    }
    #[inline(always)]
    fn exp(self) -> f32 {
        f32::exp(self)
    }
    #[inline(always)]
    fn ln(self) -> f32 {
        f32::ln(self)
    }
    #[inline(always)]
    fn log10(self) -> f32 {
        f32::log10(self)
    }
    #[inline(always)]
    fn sin(self) -> f32 {
        f32::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> f32 {
        f32::cos(self)
    }
    #[inline(always)]
    fn tan(self) -> f32 {
        f32::tan(self)
    }
    #[inline(always)]
    fn atan2(self, x: f32) -> f32 {
        f32::atan2(self, x)
    }
    #[inline(always)]
    fn hash21(self, y: f32) -> f32 {
        hash21_bits(self, y)
    }
    #[inline(always)]
    fn floor(self) -> f32 {
        f32::floor(self)
    }
    #[inline(always)]
    fn fract(self) -> f32 {
        self - self.floor()
    }
    #[inline(always)]
    fn rem_euclid(self, by: f32) -> f32 {
        f32::rem_euclid(self, by)
    }
    #[inline(always)]
    fn if_at_most<const N: usize>(
        self,
        limit: f32,
        yes: impl FnOnce() -> [f32; N],
        no: impl FnOnce() -> [f32; N],
    ) -> [f32; N] {
        if self <= limit {
            yes()
        } else {
            no()
        }
    }
    #[inline(always)]
    fn if_less<const N: usize>(
        self,
        limit: f32,
        yes: impl FnOnce() -> [f32; N],
        no: impl FnOnce() -> [f32; N],
    ) -> [f32; N] {
        if self < limit {
            yes()
        } else {
            no()
        }
    }
    #[inline(always)]
    fn sample_lut1d(self, lut: Option<&egraph::ToneLut1D>, channel: usize, _row: u16) -> f32 {
        match lut {
            Some(lut) => lut.eval_channel(self, channel),
            None => self.clamp(0.0, 1.0),
        }
    }
}
