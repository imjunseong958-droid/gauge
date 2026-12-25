//! The discrete Fourier transform of a block of samples held in memory.

use std::f64::consts::{PI, TAU};

/// Transform `re + i·im` in place: forward, or back when `invert` is set, and then without the
/// division by the length that makes it the inverse. The two are as long as each other, and
/// that is a power of two.
///
/// Each stage turns its twiddle step by step from one sine and cosine. A table of twiddles
/// would be nearer the true ones in the last bits, but what is heard, synced and indexed from
/// these spectra has always been computed this way, and is kept to the bit.
pub fn transform(re: &mut [f64], im: &mut [f64], invert: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n <= 1 || n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len >> 1;
        let angle = if invert { 2.0 } else { -2.0 } * PI / len as f64;
        let (step_im, step_re) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut wr, mut wi) = (1.0_f64, 0.0_f64);
            for k in 0..half {
                let (u, v) = (start + k, start + k + half);
                let tr = re[v] * wr - im[v] * wi;
                let ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                let next = wr * step_re - wi * step_im;
                wi = wr * step_im + wi * step_re;
                wr = next;
            }
        }
        len <<= 1;
    }
}

/// A transform of blocks of one length, with its twiddles and its order of bit reversals
/// worked out once: for whoever transforms block after block of that length.
///
/// Each twiddle is computed from its own angle, where [`transform`] turns one into the next,
/// so the two give spectra that differ in their last bits. Whoever was computed with one stays
/// with it.
pub struct Plan {
    n: usize,
    bit_rev: Vec<usize>,
    /// Stage twiddle tables `(re, im)` for forward FFT (`sign = -1`); inverse uses `(re, -im)`.
    stage_twiddles: Vec<Vec<(f64, f64)>>,
}

impl Plan {
    /// A plan for blocks of `n` samples, a power of two and two at the least.
    pub fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two() && n >= 2);
        let mut bit_rev = vec![0usize; n];
        let bits = n.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut stage_twiddles = Vec::new();
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let mut tw = Vec::with_capacity(half);
            let step = -TAU / len as f64;
            for k in 0..half {
                let (s, c) = (step * k as f64).sin_cos();
                tw.push((c, s));
            }
            stage_twiddles.push(tw);
            len <<= 1;
        }
        Self {
            n,
            bit_rev,
            stage_twiddles,
        }
    }

    /// How long the blocks are that this transforms.
    pub fn size(&self) -> usize {
        self.n
    }

    /// Transform `re + i·im` in place: forward, or with `inverse` back, and then divided by
    /// the length, so that it undoes the forward one.
    pub fn execute(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.n;
        debug_assert!(re.len() == n && im.len() == n);
        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let im_sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2usize;
        for tw in &self.stage_twiddles {
            let half = len / 2;
            let mut i = 0usize;
            while i < n {
                for (k, &(w_re, w_im_fwd)) in tw.iter().enumerate() {
                    let w_im = w_im_fwd * im_sign;
                    let a = i + k;
                    let b = a + half;
                    let u_re = re[a];
                    let u_im = im[a];
                    let v_re = re[b] * w_re - im[b] * w_im;
                    let v_im = re[b] * w_im + im[b] * w_re;
                    re[a] = u_re + v_re;
                    im[a] = u_im + v_im;
                    re[b] = u_re - v_re;
                    im[b] = u_im - v_im;
                }
                i += len;
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / n as f64;
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
}
