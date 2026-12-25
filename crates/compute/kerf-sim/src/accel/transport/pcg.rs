//! The solve of a scalar system with a model's help, and without it where the help falls short.

use super::{ScalarPrecondBackend, ScalarSpdPreconditioner, SparseSpdScalarSystem};

/// Convergence telemetry from [`solve_spd_scalar_pcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarPcgResult {
    pub iters: usize,
    pub rel_res: f64,
    pub accelerator_used: bool,
}

fn true_rel_res(system: &SparseSpdScalarSystem, rhs: &[f64], x: &[f64], b_norm: f64) -> f64 {
    if !x.iter().all(|v| v.is_finite()) {
        return f64::INFINITY;
    }
    let mut ax = vec![0.0; system.n];
    system.apply(x, &mut ax);
    let r_sq: f64 = rhs.iter().zip(&ax).map(|(&b, &a)| (b - a) * (b - a)).sum();
    let r_norm = r_sq.sqrt();
    if r_norm.is_finite() {
        r_norm / b_norm.max(1e-30)
    } else {
        f64::INFINITY
    }
}

/// Solve an SPD scalar system $A x = b$ via Preconditioned Conjugate Gradient with guarded
/// [`ScalarSpdPreconditioner`]. What a model's operator does not bring to `tol` is solved again
/// without it, and the nearer of the two answers kept: a model may make a solve quicker, never
/// what comes of it worse.
pub fn solve_spd_scalar_pcg(
    system: &SparseSpdScalarSystem,
    precond: &ScalarSpdPreconditioner,
    rhs: &[f64],
    x_out: &mut [f64],
    tol: f64,
    max_iters: usize,
) -> ScalarPcgResult {
    let n = system.n;
    x_out.fill(0.0);
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    if n == 0 || b_norm <= 1e-18 {
        return ScalarPcgResult {
            iters: 0,
            rel_res: 0.0,
            accelerator_used: precond.is_accelerated(),
        };
    }
    if let ScalarPrecondBackend::DirectOp(op) = &precond.backend
        && let Some(mut result) = op.solve_scalar_system(system, rhs, x_out, tol, max_iters)
    {
        let tr = true_rel_res(system, rhs, x_out, b_norm);
        result.rel_res = if tr.is_finite() {
            result.rel_res.max(tr)
        } else {
            f64::INFINITY
        };
        if result.rel_res <= tol {
            return result;
        }
        return solve_unhelped(system, precond, rhs, x_out, tol, max_iters, result);
    }
    let result = pcg(system, precond, true, rhs, x_out, tol, max_iters);
    if result.rel_res <= tol || !result.accelerator_used {
        return result;
    }
    solve_unhelped(system, precond, rhs, x_out, tol, max_iters, result)
}

/// Solve without a model what one left at `helped`, with `x_out` its answer.
fn solve_unhelped(
    system: &SparseSpdScalarSystem,
    precond: &ScalarSpdPreconditioner,
    rhs: &[f64],
    x_out: &mut [f64],
    tol: f64,
    max_iters: usize,
    helped: ScalarPcgResult,
) -> ScalarPcgResult {
    let mut x = vec![0.0; system.n];
    let alone = pcg(system, precond, false, rhs, &mut x, tol, max_iters);
    let iters = helped.iters + alone.iters;
    if helped.rel_res <= alone.rel_res && x_out.iter().all(|v| v.is_finite()) {
        return ScalarPcgResult { iters, ..helped };
    }
    x_out.copy_from_slice(&x);
    ScalarPcgResult { iters, ..alone }
}

fn pcg(
    system: &SparseSpdScalarSystem,
    precond: &ScalarSpdPreconditioner,
    helped: bool,
    rhs: &[f64],
    x_out: &mut [f64],
    tol: f64,
    max_iters: usize,
) -> ScalarPcgResult {
    let n = system.n;
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let improve = |r: &[f64], z: &mut [f64]| {
        if helped {
            return precond.apply(system, r, z);
        }
        precond.apply_jacobi(r, z);
        false
    };
    let (mut r, mut z) = (rhs.to_vec(), vec![0.0; n]);
    let mut used_accel = improve(&r, &mut z);
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    if !(rz > 0.0 && rz.is_finite()) {
        return ScalarPcgResult {
            iters: 0,
            rel_res: 1.0,
            accelerator_used: false,
        };
    }
    let (mut p, mut ap, mut iters, mut rel_res) = (z.clone(), vec![0.0; n], 0, 1.0);
    for k in 1..=max_iters {
        iters = k;
        system.apply(&p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if !(pap > 1e-30 && pap.is_finite()) {
            break;
        }
        let (alpha, mut r_sq) = (rz / pap, 0.0);
        for i in 0..n {
            x_out[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r_sq += r[i] * r[i];
        }
        rel_res = r_sq.sqrt() / b_norm;
        if rel_res <= tol {
            break;
        }
        used_accel |= improve(&r, &mut z);
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        if !(rz_new > 0.0 && rz_new.is_finite()) {
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    if used_accel {
        let tr = true_rel_res(system, rhs, x_out, b_norm);
        rel_res = if tr.is_finite() {
            rel_res.max(tr)
        } else {
            f64::INFINITY
        };
    }
    ScalarPcgResult {
        iters,
        rel_res,
        accelerator_used: used_accel,
    }
}
