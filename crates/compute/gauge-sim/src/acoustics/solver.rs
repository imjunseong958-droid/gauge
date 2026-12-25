//! Reduced-island linear LU, Pass-2 static snapshot caching, Pass-3 analytic Schur
//! back-substitution, and zero-allocation damped semismooth Schur–Minty Newton solver.

use crate::acoustics::atoms::{Junction, Port, PortLaw, PortLawKind, Storage, WaveLine};
use crate::acoustics::compiler::{Island, NodeClass};
use crate::acoustics::modal::ModalField;

pub(crate) struct IslandSolveContext<'a> {
    pub storages: &'a [Storage],
    pub wavelines: &'a [WaveLine],
    pub modals: &'a mut [ModalField],
    pub port_laws: &'a [PortLaw],
    pub junctions: &'a [Junction],
    pub global_to_local: &'a [(usize, usize)],
    pub last_efforts: &'a mut [f64],
    pub last_modal_out: &'a mut [f64],
    pub last_modal_stereo: &'a mut [(f64, f64)],
    pub max_nl_residual: &'a mut f64,
}

pub(crate) fn solve_island(isl: &mut Island, ctx: &mut IslandSolveContext<'_>, dt: f64) {
    let nn = isl.nodes.len();
    let dim = isl.core_dim;
    let m_nl = isl.nl_laws.len();
    let g2l = ctx.global_to_local;

    // Pass 2 exact linear parameter dirty check (bit-exact; zero approximation).
    let has_dynamic_modal = isl.modals.iter().any(|&mi| ctx.modals[mi].is_airy_active());
    let mut matrix_static = !has_dynamic_modal && isl.cache_valid;
    if matrix_static {
        let mut idx = 0usize;
        let mut check = |val: f64, snap: &[f64]| -> bool {
            let ok = idx < snap.len() && snap[idx].to_bits() == val.to_bits();
            idx += 1;
            ok
        };
        matrix_static = check(dt, &isl.param_snapshot);
        if matrix_static {
            for &si in &isl.storages {
                if !check(ctx.storages[si].scale, &isl.param_snapshot) {
                    matrix_static = false;
                    break;
                }
            }
        }
        if matrix_static {
            for &(wi, is_r) in &isl.waveline_ends {
                let z = if is_r {
                    ctx.wavelines[wi].z_right()
                } else {
                    ctx.wavelines[wi].z_left()
                };
                if !check(z, &isl.param_snapshot) {
                    matrix_static = false;
                    break;
                }
            }
        }
        if matrix_static {
            for &pi in &isl.linear_laws {
                if let PortLawKind::LinearConductance { g } = ctx.port_laws[pi].kind
                    && !check(g, &isl.param_snapshot)
                {
                    matrix_static = false;
                    break;
                }
            }
        }
        if matrix_static {
            for &ji in &isl.transformers {
                if let Junction::Transformer { ratio, .. } = ctx.junctions[ji]
                    && !check(ratio, &isl.param_snapshot)
                {
                    matrix_static = false;
                    break;
                }
            }
        }
        if matrix_static {
            for &ji in &isl.gyrators {
                if let Junction::Gyrator { g, .. } = ctx.junctions[ji]
                    && !check(g, &isl.param_snapshot)
                {
                    matrix_static = false;
                    break;
                }
            }
        }
        if matrix_static {
            for &mi in &isl.modals {
                if !check(ctx.modals[mi].omega_scale, &isl.param_snapshot) {
                    matrix_static = false;
                    break;
                }
            }
        }
        if idx != isl.param_snapshot.len() {
            matrix_static = false;
        }
    }

    isl.b_hist.fill(0.0);
    let stamp_b = |b: &mut [f64], p: Port, val: f64| {
        if p.pos > 0 {
            b[g2l[p.pos].1] += val;
        }
        if p.neg > 0 {
            b[g2l[p.neg].1] -= val;
        }
    };

    if !matrix_static {
        isl.nl_cache_valid = false;
        isl.leaf_inv_diag.fill(1e-12);
        isl.core_lu.fill(0.0);
        for cn in 0..isl.core_nodes.len() {
            isl.core_lu[cn * dim + cn] += 1e-12;
        }

        let stamp_cond = |mat: &mut [f64], leaf_d: &mut [f64], p: Port, g: f64| {
            let cp = if p.pos > 0 {
                Some((g2l[p.pos].1, isl.node_class[g2l[p.pos].1]))
            } else {
                None
            };
            let cn = if p.neg > 0 {
                Some((g2l[p.neg].1, isl.node_class[g2l[p.neg].1]))
            } else {
                None
            };
            match (cp, cn) {
                (Some((lp, NodeClass::LinearLeaf)), None) => leaf_d[lp] += g,
                (None, Some((ln, NodeClass::LinearLeaf))) => leaf_d[ln] += g,
                (Some((_, NodeClass::Core(rp))), Some((_, NodeClass::Core(rn)))) => {
                    mat[rp * dim + rp] += g;
                    mat[rp * dim + rn] -= g;
                    mat[rn * dim + rp] -= g;
                    mat[rn * dim + rn] += g;
                }
                (Some((_, NodeClass::Core(rp))), None) => mat[rp * dim + rp] += g,
                (None, Some((_, NodeClass::Core(rn)))) => mat[rn * dim + rn] += g,
                _ => {}
            }
        };

        for &si in &isl.storages {
            let s = &ctx.storages[si];
            let (g, i_hist) = s.companion(dt);
            stamp_cond(&mut isl.core_lu, &mut isl.leaf_inv_diag, s.port, g);
            stamp_b(&mut isl.b_hist, s.port, i_hist);
        }
        for &(wi, is_r) in &isl.waveline_ends {
            let w = &ctx.wavelines[wi];
            let ((gl, il), (gr, ir)) = w.companions();
            if is_r {
                stamp_cond(&mut isl.core_lu, &mut isl.leaf_inv_diag, w.port_right, gr);
                stamp_b(&mut isl.b_hist, w.port_right, ir);
            } else {
                stamp_cond(&mut isl.core_lu, &mut isl.leaf_inv_diag, w.port_left, gl);
                stamp_b(&mut isl.b_hist, w.port_left, il);
            }
        }
        for &pi in &isl.linear_laws {
            let p = &ctx.port_laws[pi];
            match p.kind {
                PortLawKind::LinearConductance { g } => {
                    stamp_cond(&mut isl.core_lu, &mut isl.leaf_inv_diag, p.port, g);
                }
                PortLawKind::FlowSource { value } => {
                    stamp_b(&mut isl.b_hist, p.port, value);
                }
                _ => {}
            }
        }

        for ln in 0..nn {
            if isl.node_class[ln] == NodeClass::LinearLeaf {
                isl.leaf_inv_diag[ln] = 1.0 / isl.leaf_inv_diag[ln];
            }
        }

        let tr_off = isl.core_nodes.len();
        for (ti, &ji) in isl.transformers.iter().enumerate() {
            if let Junction::Transformer { a, b, ratio } = ctx.junctions[ji] {
                let row = tr_off + ti;
                for (gn, sgn) in [(a.pos, -ratio), (a.neg, ratio), (b.pos, 1.0), (b.neg, -1.0)] {
                    if gn > 0
                        && let NodeClass::Core(c) = isl.node_class[g2l[gn].1]
                    {
                        isl.core_lu[c * dim + row] += sgn;
                        isl.core_lu[row * dim + c] += sgn;
                    }
                }
            }
        }
        for &ji in &isl.gyrators {
            if let Junction::Gyrator { a, b, g } = ctx.junctions[ji] {
                let terms_a = [(a.pos, 1.0), (a.neg, -1.0)];
                let terms_b = [(b.pos, 1.0), (b.neg, -1.0)];
                for (na, sa) in terms_a {
                    if na == 0 {
                        continue;
                    }
                    let NodeClass::Core(ra) = isl.node_class[g2l[na].1] else {
                        continue;
                    };
                    for (nb, sb) in terms_b {
                        if nb == 0 {
                            continue;
                        }
                        let NodeClass::Core(cb) = isl.node_class[g2l[nb].1] else {
                            continue;
                        };
                        isl.core_lu[ra * dim + cb] += g * sa * sb;
                        isl.core_lu[cb * dim + ra] -= g * sa * sb;
                    }
                }
            }
        }

        let mod_off = isl.core_nodes.len() + isl.transformers.len();
        for (cp_i, &(lmi, pi)) in isl.core_modal_ports.iter().enumerate() {
            let row = mod_off + cp_i;
            let m = &ctx.modals[isl.modals[lmi]];
            let mp = m.ports.len();
            let port = m.ports[pi].0;
            if port.pos > 0
                && let NodeClass::Core(c) = isl.node_class[g2l[port.pos].1]
            {
                isl.core_lu[c * dim + row] += 1.0;
                isl.core_lu[row * dim + c] += 1.0;
            }
            if port.neg > 0
                && let NodeClass::Core(c) = isl.node_class[g2l[port.neg].1]
            {
                isl.core_lu[c * dim + row] -= 1.0;
                isl.core_lu[row * dim + c] -= 1.0;
            }
            for (cp_k, &(lmi_k, pk)) in isl.core_modal_ports.iter().enumerate() {
                if lmi_k == lmi {
                    isl.core_lu[row * dim + (mod_off + cp_k)] -= m.y_port[pi * mp + pk];
                }
            }
        }

        isl.core_lu_ok = factor_lu(&mut isl.core_lu, &mut isl.core_piv, dim);

        if !has_dynamic_modal {
            isl.param_snapshot.clear();
            isl.param_snapshot.push(dt);
            for &si in &isl.storages {
                isl.param_snapshot.push(ctx.storages[si].scale);
            }
            for &(wi, is_r) in &isl.waveline_ends {
                let z = if is_r {
                    ctx.wavelines[wi].z_right()
                } else {
                    ctx.wavelines[wi].z_left()
                };
                isl.param_snapshot.push(z);
            }
            for &pi in &isl.linear_laws {
                if let PortLawKind::LinearConductance { g } = ctx.port_laws[pi].kind {
                    isl.param_snapshot.push(g);
                }
            }
            for &ji in &isl.transformers {
                if let Junction::Transformer { ratio, .. } = ctx.junctions[ji] {
                    isl.param_snapshot.push(ratio);
                }
            }
            for &ji in &isl.gyrators {
                if let Junction::Gyrator { g, .. } = ctx.junctions[ji] {
                    isl.param_snapshot.push(g);
                }
            }
            for &mi in &isl.modals {
                isl.param_snapshot.push(ctx.modals[mi].omega_scale);
            }
            isl.cache_valid = true;
        } else {
            isl.cache_valid = false;
        }
    } else {
        for &si in &isl.storages {
            let s = &ctx.storages[si];
            let (_, i_hist) = s.companion(dt);
            stamp_b(&mut isl.b_hist, s.port, i_hist);
        }
        for &(wi, is_r) in &isl.waveline_ends {
            let w = &ctx.wavelines[wi];
            let ((_, il), (_, ir)) = w.companions();
            if is_r {
                stamp_b(&mut isl.b_hist, w.port_right, ir);
            } else {
                stamp_b(&mut isl.b_hist, w.port_left, il);
            }
        }
        for &pi in &isl.linear_laws {
            if let PortLawKind::FlowSource { value } = ctx.port_laws[pi].kind {
                stamp_b(&mut isl.b_hist, ctx.port_laws[pi].port, value);
            }
        }
    }

    // Open-circuit solve `(e0, f0) = M_lin^{-1} (b_hist, v_free)` (zero alloc).
    let b_hist = std::mem::take(&mut isl.b_hist);
    let mut e0 = std::mem::take(&mut isl.e0);
    let mut f0 = std::mem::take(&mut isl.f0);
    solve_island_reduced(isl, ctx.modals, &b_hist, true, &mut e0, &mut f0);
    isl.b_hist = b_hist;

    // Active-set pruning for nonlinear PortLaws in this island.
    let mut active_local = [0usize; 32];
    let mut active_global = [0usize; 32];
    let mut e0_nl = [0.0f64; 32];
    let mut n_act = 0usize;
    for (j, &p_idx) in isl.nl_laws.iter().enumerate() {
        let pj = ctx.port_laws[p_idx].port;
        let ep = if pj.pos > 0 { e0[g2l[pj.pos].1] } else { 0.0 };
        let en = if pj.neg > 0 { e0[g2l[pj.neg].1] } else { 0.0 };
        let e0_j = ep - en;
        let is_active = match ctx.port_laws[p_idx].kind {
            PortLawKind::UnilateralContact {
                gap,
                disp,
                drive_pos,
                drive_vel,
                ..
            } => {
                let d0 = disp - drive_pos;
                let d1_pred = d0 + dt * (e0_j - drive_vel);
                d0 > gap - 1e-6 || d1_pred > gap - 1e-6
            }
            _ => true,
        };
        if is_active {
            active_local[n_act] = j;
            active_global[n_act] = p_idx;
            e0_nl[n_act] = e0_j;
            n_act += 1;
        }
    }

    if n_act == 0 {
        isl.e_out.copy_from_slice(&e0);
        isl.f_out.copy_from_slice(&f0);
    } else {
        let tot_mf = isl.total_modal_ports;
        let use_cached_nl = isl.cache_valid && m_nl <= 16;
        if use_cached_nl && !isl.nl_cache_valid {
            let mut col_b = std::mem::take(&mut isl.col_b);
            let mut ce = std::mem::take(&mut isl.cached_nl_e);
            let mut cf = std::mem::take(&mut isl.cached_nl_f);
            for j in 0..m_nl {
                let pj = ctx.port_laws[isl.nl_laws[j]].port;
                col_b.fill(0.0);
                if pj.pos > 0 {
                    col_b[g2l[pj.pos].1] = 1.0;
                }
                if pj.neg > 0 {
                    col_b[g2l[pj.neg].1] = -1.0;
                }
                solve_island_reduced(
                    isl,
                    ctx.modals,
                    &col_b,
                    false,
                    &mut ce[j * nn..(j + 1) * nn],
                    &mut cf[j * tot_mf..(j + 1) * tot_mf],
                );
            }
            for i in 0..m_nl {
                let pi = ctx.port_laws[isl.nl_laws[i]].port;
                for j in 0..m_nl {
                    let col = &ce[j * nn..(j + 1) * nn];
                    let vp = if pi.pos > 0 { col[g2l[pi.pos].1] } else { 0.0 };
                    let vn = if pi.neg > 0 { col[g2l[pi.neg].1] } else { 0.0 };
                    isl.cached_z_full[i * m_nl + j] = vp - vn;
                }
            }
            isl.col_b = col_b;
            isl.cached_nl_e = ce;
            isl.cached_nl_f = cf;
            isl.nl_cache_valid = true;
        }

        if use_cached_nl && isl.nl_cache_valid {
            for i in 0..n_act {
                let li = active_local[i];
                for j in 0..n_act {
                    let lj = active_local[j];
                    isl.z_act[i * n_act + j] = isl.cached_z_full[li * m_nl + lj];
                }
            }
        } else {
            let mut col_b = std::mem::take(&mut isl.col_b);
            let mut ae = std::mem::take(&mut isl.act_e_cols);
            let mut af = std::mem::take(&mut isl.act_f_cols);
            for j in 0..n_act {
                let pj = ctx.port_laws[active_global[j]].port;
                col_b.fill(0.0);
                if pj.pos > 0 {
                    col_b[g2l[pj.pos].1] = 1.0;
                }
                if pj.neg > 0 {
                    col_b[g2l[pj.neg].1] = -1.0;
                }
                solve_island_reduced(
                    isl,
                    ctx.modals,
                    &col_b,
                    false,
                    &mut ae[j * nn..(j + 1) * nn],
                    &mut af[j * tot_mf..(j + 1) * tot_mf],
                );
            }
            for i in 0..n_act {
                let pi = ctx.port_laws[active_global[i]].port;
                for j in 0..n_act {
                    let col = &ae[j * nn..(j + 1) * nn];
                    let vp = if pi.pos > 0 { col[g2l[pi.pos].1] } else { 0.0 };
                    let vn = if pi.neg > 0 { col[g2l[pi.neg].1] } else { 0.0 };
                    isl.z_act[i * n_act + j] = vp - vn;
                }
            }
            isl.col_b = col_b;
            isl.act_e_cols = ae;
            isl.act_f_cols = af;
        }

        let mut e_nl = [0.0f64; 32];
        let mut f_nl = [0.0f64; 32];
        for j in 0..n_act {
            let pj = ctx.port_laws[active_global[j]].port;
            e_nl[j] = ctx.last_efforts[pj.pos] - ctx.last_efforts[pj.neg];
        }
        let prob = MintyProblem {
            port_laws: ctx.port_laws,
            active: &active_global[..n_act],
            z_eff: &isl.z_act[..n_act * n_act],
            e0: &e0_nl[..n_act],
            dt,
        };
        let res = solve_minty_newton(
            &prob,
            &mut e_nl[..n_act],
            &mut f_nl[..n_act],
            &mut isl.jac[..n_act * n_act],
        );
        *ctx.max_nl_residual = (*ctx.max_nl_residual).max(res);

        isl.e_out.copy_from_slice(&e0);
        isl.f_out.copy_from_slice(&f0);
        let (e_cols, f_cols) = if use_cached_nl && isl.nl_cache_valid {
            (&isl.cached_nl_e[..], &isl.cached_nl_f[..])
        } else {
            (&isl.act_e_cols[..], &isl.act_f_cols[..])
        };
        for j in 0..n_act {
            let fj = f_nl[j];
            if fj == 0.0 {
                continue;
            }
            let src_idx = if use_cached_nl && isl.nl_cache_valid {
                active_local[j]
            } else {
                j
            };
            let ec = &e_cols[src_idx * nn..(src_idx + 1) * nn];
            for i in 0..nn {
                isl.e_out[i] -= fj * ec[i];
            }
            if tot_mf > 0 {
                let fc = &f_cols[src_idx * tot_mf..(src_idx + 1) * tot_mf];
                for i in 0..tot_mf {
                    isl.f_out[i] -= fj * fc[i];
                }
            }
        }
    }

    isl.e0 = e0;
    isl.f0 = f0;

    for (ln, &gn) in isl.nodes.iter().enumerate() {
        ctx.last_efforts[gn] = isl.e_out[ln];
    }
    for (lmi, &mi) in isl.modals.iter().enumerate() {
        let off = isl.modal_f_offsets[lmi];
        let mp = ctx.modals[mi].ports.len();
        let (mono, st) = ctx.modals[mi].commit(&isl.f_out[off..off + mp], dt);
        ctx.last_modal_out[mi] = mono;
        ctx.last_modal_stereo[mi] = st;
    }
}

fn factor_lu(lu: &mut [f64], piv: &mut [usize], dim: usize) -> bool {
    for (i, slot) in piv.iter_mut().enumerate().take(dim) {
        *slot = i;
    }
    for col in 0..dim {
        let mut best_r = col;
        let mut best_v = lu[col * dim + col].abs();
        for r in (col + 1)..dim {
            let v = lu[r * dim + col].abs();
            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }
        if !(best_v > 1e-18 && best_v.is_finite()) {
            return false;
        }
        if best_r != col {
            piv.swap(col, best_r);
            for c in 0..dim {
                lu.swap(col * dim + c, best_r * dim + c);
            }
        }
        let inv_p = 1.0 / lu[col * dim + col];
        for r in (col + 1)..dim {
            let factor = lu[r * dim + col] * inv_p;
            lu[r * dim + col] = factor;
            for c in (col + 1)..dim {
                lu[r * dim + c] -= factor * lu[col * dim + c];
            }
        }
    }
    true
}

#[inline]
fn lu_solve(lu: &[f64], piv: &[usize], dim: usize, ok: bool, b: &[f64], out: &mut [f64]) {
    if !ok {
        out[..dim].fill(0.0);
        return;
    }
    for i in 0..dim {
        let mut s = b[piv[i]];
        let row = &lu[i * dim..(i + 1) * dim];
        for j in 0..i {
            s -= row[j] * out[j];
        }
        out[i] = s;
    }
    for i in (0..dim).rev() {
        let mut s = out[i];
        let row = &lu[i * dim..(i + 1) * dim];
        for j in (i + 1)..dim {
            s -= row[j] * out[j];
        }
        out[i] = s / row[i];
    }
}

fn solve_island_reduced(
    isl: &mut Island,
    modals: &[ModalField],
    b_nodes: &[f64],
    include_v_free: bool,
    out_e: &mut [f64],
    out_f: &mut [f64],
) {
    let nn = isl.nodes.len();
    let dim = isl.core_dim;

    for ln in 0..nn {
        match isl.node_class[ln] {
            NodeClass::LinearLeaf => {
                out_e[ln] = b_nodes[ln] * isl.leaf_inv_diag[ln];
            }
            NodeClass::PureModal(lmi, pj) => {
                out_f[isl.modal_f_offsets[lmi] + pj] = b_nodes[ln];
            }
            NodeClass::Core(_) => {}
        }
    }

    if dim > 0 {
        let n_cn = isl.core_nodes.len();
        let n_tr = isl.transformers.len();
        for (cn, &ln) in isl.core_nodes.iter().enumerate() {
            isl.core_rhs[cn] = b_nodes[ln];
        }
        for ti in 0..n_tr {
            isl.core_rhs[n_cn + ti] = 0.0;
        }
        let mod_off = n_cn + n_tr;
        for (cp_i, &(lmi, pi)) in isl.core_modal_ports.iter().enumerate() {
            let m = &modals[isl.modals[lmi]];
            let mp = m.ports.len();
            let mut rhs = if include_v_free {
                m.v_free_port[pi]
            } else {
                0.0
            };
            for &(pj, ln_elim) in &isl.modal_elim_ports[lmi] {
                let bv = b_nodes[ln_elim];
                if bv != 0.0 {
                    rhs += m.y_port[pi * mp + pj] * bv;
                }
            }
            isl.core_rhs[mod_off + cp_i] = rhs;
        }

        lu_solve(
            &isl.core_lu,
            &isl.core_piv,
            dim,
            isl.core_lu_ok,
            &isl.core_rhs,
            &mut isl.core_sol,
        );

        for (cn, &ln) in isl.core_nodes.iter().enumerate() {
            out_e[ln] = isl.core_sol[cn];
        }
        for (cp_i, &(lmi, pi)) in isl.core_modal_ports.iter().enumerate() {
            out_f[isl.modal_f_offsets[lmi] + pi] = isl.core_sol[mod_off + cp_i];
        }
    }

    for (lmi, elim_list) in isl.modal_elim_ports.iter().enumerate() {
        if elim_list.is_empty() {
            continue;
        }
        let m = &modals[isl.modals[lmi]];
        let mp = m.ports.len();
        let f_slice = &out_f[isl.modal_f_offsets[lmi]..isl.modal_f_offsets[lmi] + mp];
        for &(pj, ln) in elim_list {
            let mut ev = if include_v_free {
                m.v_free_port[pj]
            } else {
                0.0
            };
            let y_row = &m.y_port[pj * mp..(pj + 1) * mp];
            for k in 0..mp {
                ev += y_row[k] * f_slice[k];
            }
            out_e[ln] = ev;
        }
    }
}

struct MintyProblem<'a> {
    port_laws: &'a [PortLaw],
    active: &'a [usize],
    z_eff: &'a [f64],
    e0: &'a [f64],
    dt: f64,
}

fn solve_minty_newton(
    prob: &MintyProblem<'_>,
    e_nl: &mut [f64],
    f_nl: &mut [f64],
    jac: &mut [f64],
) -> f64 {
    let MintyProblem {
        port_laws,
        active,
        z_eff,
        e0,
        dt,
    } = *prob;
    let n_act = active.len();
    if n_act == 1 {
        let idx = active[0];
        let z0 = z_eff[0];
        let rhs0 = e0[0];
        let mut x = e_nl[0];
        let (mut f, mut df) = port_laws[idx].eval_nl(x, dt);
        let mut res = x + z0 * f - rhs0;
        for _ in 0..16 {
            if res.abs() < 1e-12 {
                break;
            }
            let mut j = 1.0 + z0 * df;
            if j.abs() < 0.05 {
                j = if j >= 0.0 { 0.05 } else { -0.05 };
            }
            let step = (res / j).clamp(-20.0, 20.0);
            let mut alpha = 1.0;
            for _ in 0..5 {
                let cand = x - alpha * step;
                let (fc, dfc) = port_laws[idx].eval_nl(cand, dt);
                let rc = cand + z0 * fc - rhs0;
                if rc.abs() < res.abs() || alpha < 0.1 {
                    x = cand;
                    f = fc;
                    df = dfc;
                    res = rc;
                    break;
                }
                alpha *= 0.5;
            }
        }
        e_nl[0] = x;
        f_nl[0] = f;
        return res.abs();
    }

    let mut df_diag = [0.0f64; 32];
    let mut res_vec = [0.0f64; 32];
    let mut delta = [0.0f64; 32];
    let mut cand = [0.0f64; 32];
    let mut cand_f = [0.0f64; 32];
    let mut cand_df = [0.0f64; 32];
    let mut cand_res = [0.0f64; 32];

    for i in 0..n_act {
        let (fi, dfi) = port_laws[active[i]].eval_nl(e_nl[i], dt);
        f_nl[i] = fi;
        df_diag[i] = dfi;
    }
    let mut max_r = 0.0f64;
    for i in 0..n_act {
        let mut zf = 0.0;
        for j in 0..n_act {
            zf += z_eff[i * n_act + j] * f_nl[j];
        }
        let ri = e_nl[i] + zf - e0[i];
        res_vec[i] = ri;
        max_r = max_r.max(ri.abs());
    }

    for _ in 0..12 {
        if max_r < 1e-11 {
            return max_r;
        }
        for i in 0..n_act {
            for j in 0..n_act {
                jac[i * n_act + j] =
                    (if i == j { 1.0 } else { 0.0 }) + z_eff[i * n_act + j] * df_diag[j];
            }
        }
        let mut b_rhs = res_vec;
        let mut ok = true;
        for col in 0..n_act {
            let mut p = col;
            let mut best = jac[col * n_act + col].abs();
            for r in (col + 1)..n_act {
                let v = jac[r * n_act + col].abs();
                if v > best {
                    best = v;
                    p = r;
                }
            }
            if best < 1e-15 || !best.is_finite() {
                ok = false;
                break;
            }
            if p != col {
                for c in col..n_act {
                    jac.swap(col * n_act + c, p * n_act + c);
                }
                b_rhs.swap(col, p);
            }
            let inv = 1.0 / jac[col * n_act + col];
            for r in (col + 1)..n_act {
                let fac = jac[r * n_act + col] * inv;
                for c in (col + 1)..n_act {
                    jac[r * n_act + c] -= fac * jac[col * n_act + c];
                }
                b_rhs[r] -= fac * b_rhs[col];
            }
        }
        if !ok {
            break;
        }
        for i in (0..n_act).rev() {
            let mut s = b_rhs[i];
            for c in (i + 1)..n_act {
                s -= jac[i * n_act + c] * delta[c];
            }
            delta[i] = s / jac[i * n_act + i];
        }
        let mut alpha = 1.0;
        for _ in 0..4 {
            for i in 0..n_act {
                cand[i] = e_nl[i] - alpha * delta[i].clamp(-50.0, 50.0);
                let (fi, dfi) = port_laws[active[i]].eval_nl(cand[i], dt);
                cand_f[i] = fi;
                cand_df[i] = dfi;
            }
            let mut cand_r = 0.0f64;
            for i in 0..n_act {
                let mut zf = 0.0;
                for j in 0..n_act {
                    zf += z_eff[i * n_act + j] * cand_f[j];
                }
                let ri = cand[i] + zf - e0[i];
                cand_res[i] = ri;
                cand_r = cand_r.max(ri.abs());
            }
            if cand_r < max_r || alpha < 0.15 {
                e_nl[..n_act].copy_from_slice(&cand[..n_act]);
                f_nl[..n_act].copy_from_slice(&cand_f[..n_act]);
                df_diag[..n_act].copy_from_slice(&cand_df[..n_act]);
                res_vec[..n_act].copy_from_slice(&cand_res[..n_act]);
                max_r = cand_r;
                break;
            }
            alpha *= 0.5;
        }
    }
    max_r
}
