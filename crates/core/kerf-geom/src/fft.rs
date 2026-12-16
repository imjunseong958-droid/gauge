//! The discrete Fourier transform of a block of samples held in memory.

use std::f64::consts::PI;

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
