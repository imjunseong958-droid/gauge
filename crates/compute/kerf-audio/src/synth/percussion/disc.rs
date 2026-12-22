//! The modes of a disc, stretched or stiff, and the sound each sends out.

use std::f64::consts::{PI, TAU};

use super::{AIR_DENSITY, AIR_SPEED, HIGHEST_HZ, KEPT};

/// One mode's shape: `scale (J_m(λ r) + blend e^{-λ(1-r)} Ĩ_m(λ r)) cos mθ` at radius `r ≤ 1`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    pub(super) order: usize,
    pub(super) lambda: f64,
    pub(super) blend: f64,
    pub(super) scale: f64,
}

impl Shape {
    pub(super) fn radial(&self, r: f64) -> f64 {
        let x = self.lambda * r;
        let mut w = bessel(self.order, x, false).0;
        if self.blend != 0.0 {
            w += self.blend * (x - self.lambda).exp() * bessel(self.order, x, true).0;
        }
        self.scale * w
    }

    pub(super) fn at(&self, r: f64, turn: f64) -> f64 {
        self.radial(r) * (self.order as f64 * turn).cos()
    }
}

/// `J_m` and `J_{m+1}` at `x ≥ 0`, or `e^{-x} I_m` and `e^{-x} I_{m+1}` (Miller's recurrence, down
/// from an order where they vanish).
fn bessel(order: usize, x: f64, modified: bool) -> (f64, f64) {
    if x < 1e-9 {
        return (f64::from(u8::from(order == 0)), 0.0);
    }
    let high = (order as f64).max(x);
    let start = 2 * ((high + 12.0 + 6.0 * high.sqrt()) as usize / 2 + 1);
    let (mut above, mut here) = (0.0f64, 1e-300f64);
    let (mut sum, mut found) = (0.0, (0.0, 0.0));
    for k in (0..=start).rev() {
        // `here` is order k.
        if k == order + 1 {
            found.1 = here;
        } else if k == order {
            found.0 = here;
        }
        if modified || k % 2 == 0 {
            sum += if k == 0 { here } else { 2.0 * here };
        }
        if k == 0 {
            break;
        }
        let below = 2.0 * k as f64 / x * here + if modified { above } else { -above };
        (above, here) = (here, below);
        if here.abs() > 1e200 {
            let small = 1e-200;
            here *= small;
            above *= small;
            sum *= small;
            found = (found.0 * small, found.1 * small);
        }
    }
    (found.0 / sum, found.1 / sum)
}

/// Where `f` crosses zero in `(from, to)`, looking every quarter.
fn crossings(from: f64, to: f64, f: impl Fn(f64) -> f64) -> Vec<f64> {
    let mut found = Vec::new();
    let (mut a, mut fa) = (from, f(from));
    while a < to {
        let b = a + 0.25;
        let fb = f(b);
        if fa * fb < 0.0 {
            let (mut lo, mut hi) = (a, b);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if f(mid) * fa > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            found.push(0.5 * (lo + hi));
        }
        (a, fa) = (b, fb);
    }
    found
}

/// The free edge of a plate: how much of the growing solution goes with `J_m`, asked twice, of
/// the bending moment and of the shear (Leissa, *Vibration of Plates*, 1969, eq. 2.8).
fn plate_edge(m: usize, x: f64, poisson: f64) -> (f64, f64) {
    let order = m as f64;
    let (soft, m_sq, x_sq) = (1.0 - poisson, order * order, x * x);
    let ((j, j1), (i, i1)) = (bessel(m, x, false), bessel(m, x, true));
    let (dj, di) = (order * j - x * j1, order * i + x * i1);
    let moment = [
        x_sq * j + soft * (dj - m_sq * j),
        x_sq * i - soft * (di - m_sq * i),
    ];
    let shear = [
        x_sq * dj + soft * m_sq * (dj - j),
        x_sq * di - soft * m_sq * (di - i),
    ];
    (
        moment[0] * shear[1] - shear[0] * moment[1],
        shear[0] / shear[1],
    )
}

/// The modes of a disc of radius `radius` and `area_density` up to the highest that is heard, as
/// `(k, ω, shape, how many it stands for)`. `omega_of` gives the frequency of a wavenumber.
pub(super) fn disc_modes(
    radius: f64,
    area_density: impl Fn(f64) -> f64,
    omega_of: impl Fn(f64) -> f64,
    poisson: Option<f64>,
    count: usize,
) -> Vec<(f64, f64, Shape, f64)> {
    let mut highest = 4.0;
    while highest < 150.0 && omega_of(highest / radius) < TAU * HIGHEST_HZ {
        highest += 1.0;
    }
    let mut roots: Vec<(f64, usize)> = Vec::new();
    for m in 0..=highest as usize + 1 {
        // The first crossing of order m lies near m; below it there is nothing to find.
        let from = (0.8 * m as f64 - 1.0).max(1.0);
        let found = match poisson {
            None => crossings(from, highest, |x| bessel(m, x, false).0),
            Some(nu) => crossings(from, highest, |x| plate_edge(m, x, nu).0),
        };
        roots.extend(found.into_iter().map(|x| (x, m)));
    }
    roots.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The round modes are few, move air all at once, and are kept every one.
    let (round, roots): (Vec<_>, Vec<_>) = roots.into_iter().partition(|(_, m)| *m == 0);
    // All of the lowest, then ever fewer per octave of rank, each standing for those skipped.
    let mut ranks: Vec<usize> = (0..roots.len().min(KEPT)).collect();
    let rest = count.saturating_sub(KEPT + round.len()).max(1);
    let growth = (roots.len() as f64 / KEPT as f64).max(1.0);
    for k in 1..=rest {
        let next = (KEPT as f64 * growth.powf(k as f64 / rest as f64)) as usize;
        if next < roots.len() && ranks.last().is_some_and(|last| *last < next) {
            ranks.push(next);
        }
    }
    let mut chosen: Vec<(f64, usize, usize)> = round.iter().map(|(x, m)| (*x, *m, 1)).collect();
    chosen.extend(ranks.iter().enumerate().map(|(i, &rank)| {
        let (x, m) = roots[rank];
        (x, m, ranks.get(i + 1).unwrap_or(&roots.len()) - rank)
    }));
    chosen.sort_by(|a, b| a.0.total_cmp(&b.0));
    chosen
        .into_iter()
        .map(|(lambda, order, stands_for)| {
            let mut shape = Shape {
                order,
                lambda,
                blend: poisson.map_or(0.0, |nu| plate_edge(order, lambda, nu).1),
                scale: 1.0,
            };
            // Unit mass: ∫ ρ w² dA = 1.
            let turned = if order == 0 { TAU } else { PI };
            let square =
                radius * radius * turned * over_radius(lambda, |r| shape.radial(r).powi(2));
            let k = lambda / radius;
            shape.scale = (area_density(k) * square).sqrt().recip();
            (k, omega_of(k), shape, stands_for as f64)
        })
        .collect()
}

/// `∫₀¹ f(r) r dr` for an `f` that turns as fast as `J(λ r)²`.
pub(super) fn over_radius(lambda: f64, f: impl Fn(f64) -> f64) -> f64 {
    let points = 24 + (1.5 * lambda) as usize;
    let h = 1.0 / points as f64;
    (0..points)
        .map(|i| {
            let r = (i as f64 + 0.5) * h;
            f(r) * r * h
        })
        .sum()
}

/// `∫ w e^{-ik·y} dA` towards an angle off the axis, without the part that turns with azimuth.
pub(super) fn sent_out(shape: &Shape, radius: f64, omega: f64, off_axis: f64) -> f64 {
    let across = omega / AIR_SPEED * radius * off_axis.sin();
    TAU * radius
        * radius
        * over_radius(shape.lambda.max(across), |r| {
            shape.radial(r) * bessel(shape.order, across * r, false).0
        })
}

/// How fast the amplitude falls for the sound sent into the half space on one side.
pub(super) fn radiated(shape: &Shape, radius: f64, omega: f64) -> f64 {
    const ANGLES: usize = 6;
    let power: f64 = (0..ANGLES)
        .map(|i| {
            let along = (i as f64 + 0.5) / ANGLES as f64;
            sent_out(shape, radius, omega, along.acos()).powi(2)
        })
        .sum::<f64>()
        / ANGLES as f64;
    let turned = if shape.order == 0 { 1.0 } else { 0.5 };
    AIR_DENSITY * omega * omega * power * turned / (2.0 * TAU * AIR_SPEED)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_free_disc_and_a_drumhead_have_their_known_modes() {
        // Leissa, Table 2.5, ν = 0.33: λ² of a free circular plate.
        let plate = disc_modes(1.0, |_| 1.0, |k| 1e3 * k * k, Some(0.33), 100);
        let mut found = plate.iter().map(|m| (m.2.order, m.2.lambda.powi(2)));
        for (order, square) in [(2, 5.253), (0, 9.084), (3, 12.23), (1, 20.52), (4, 21.6)] {
            let (m, lambda_sq) = found.next().unwrap();
            assert!(
                m == order && (lambda_sq / square - 1.0).abs() < 0.012,
                "{m} {lambda_sq} is not {order} {square}"
            );
        }
        let head = disc_modes(1.0, |_| 1.0, |k| 1e3 * k, None, 100);
        for (mode, zero) in head
            .iter()
            .zip([2.404_826, 3.831_706, 5.135_622, 5.520_078])
        {
            assert!((mode.2.lambda - zero).abs() < 1e-6);
        }
    }
}
