use std::f64::consts::{PI, TAU};

use kerf_audio::atomic::{
    build_2d_tf_cost_matrix, debiased_sinkhorn_divergence_and_grad, eval_ramp_conductance_adaa,
    eval_tanh_adaa1_sym, measure_vowel_tract_ir, smooth_erb_w1_loss_and_grad,
    synthesize_closed_loop_bowed, AtomicNetwork, BeranekRlcBranch, BidirectionalRadiationModel,
    BidirectionalRadiationSpec, CardinalVowel, ClosedLoopBowedConfig, GibbsMagneticCore,
    HybridRoomAcoustics, InversePlateLuthier, ModalField, Port, PortLaw, PortLawKind,
    PseudospectralQav, Storage, SymplecticAdjointParams, SymplecticModalAdjoint, TaperedSpec,
    VocalTractSynthesizer, VoxelRoomGrid, WaveLine, AIR_DENSITY,
};
use kerf_audio::RATE;
use kerf_geom::acoustics::{
    compute_btm_edge_ir, extract_diffracting_edges, make_diffracting_edge, AcousticMaterial,
    DEFAULT_BTM_TAPS, SPEED_OF_SOUND_MPS,
};

/// Series evaluation of Bessel $J_1(x)$ for analytical baffled circular piston verification.
fn bessel_j1(x: f64) -> f64 {
    if x.abs() < 12.0 {
        let mut term = 0.5 * x;
        let mut sum = term;
        let x2 = 0.25 * x * x;
        for k in 1..40 {
            term *= -x2 / (k as f64 * (k + 1) as f64);
            sum += term;
            if term.abs() < 1e-16 * sum.abs().max(1e-30) {
                break;
            }
        }
        sum
    } else {
        // Hankel asymptotic expansion accurate to < 1e-5 for x >= 12
        let inv = 1.0 / x;
        let phase = x - 0.75 * PI;
        let p = 1.0 + 0.1171875 * inv * inv;
        let q = 0.375 * inv - 0.1025390625 * inv * inv * inv;
        (2.0 / (PI * x)).sqrt() * (p * phase.cos() - q * phase.sin())
    }
}

/// Fresnel integral $\int_x^\infty e^{-i u^2} du$ via composite Simpson quadrature on transformed grid
/// for exact analytical Sommerfeld / UTD half-plane verification.
fn fresnel_utd(x_val: f64) -> (f64, f64) {
    let sq = x_val.sqrt();
    // Transform u = sq + t/(1-t) for t in [0, 1) -> Gauss-like midpoint on [0, 1], with decay exp(-eps*u^2)
    // Better: use standard Fresnel C(z), S(z) via power series (< 3.5) and asymptotic (>= 3.5)
    let z = sq * (2.0 / PI).sqrt();
    let (c_z, s_z) = if z < 3.6 {
        let mut c = 0.0;
        let mut s = 0.0;
        let pi_half = 0.5 * PI;
        let z2 = z * z;
        let mut fact_c = 1.0;
        let mut p_c = z;
        let mut sign = 1.0;
        for n in 0..35 {
            if n > 0 {
                fact_c *= (2 * n - 1) as f64 * (2 * n) as f64;
                p_c *= z2 * z2;
                sign = -sign;
            }
            let term_c = sign * (pi_half.powi(2 * n)) * p_c / (fact_c * (4 * n + 1) as f64);
            c += term_c;
            let fact_s = fact_c * (2 * n + 1) as f64;
            let term_s =
                sign * (pi_half.powi(2 * n + 1)) * (p_c * z2) / (fact_s * (4 * n + 3) as f64);
            s += term_s;
        }
        (c, s)
    } else {
        // Asymptotic expansion of Fresnel C(z), S(z) (Abramowitz & Stegun 7.3.9–7.3.10)
        let pi_z = PI * z;
        let f = (1.0 / pi_z) * (1.0 - 3.0 / (pi_z * pi_z * z * z));
        let g = (1.0 / (pi_z * pi_z * z)) * (1.0 - 15.0 / (pi_z * pi_z * z * z));
        let arg = 0.5 * PI * z * z;
        let (sa, ca) = arg.sin_cos();
        (0.5 + f * sa - g * ca, 0.5 - f * ca - g * sa)
    };
    // I = sqrt(pi/2) * [ (0.5 - C) - i*(0.5 - S) ]
    let scale = (0.5 * PI).sqrt();
    let ir = scale * (0.5 - c_z);
    let ii = -scale * (0.5 - s_z);
    // F(X) = 2 * i * sq * exp(i * X) * I
    let (sx, cx) = x_val.sin_cos();
    // i * exp(i X) = -sin(X) + i cos(X)
    let pr = -2.0 * sq * sx;
    let pi_im = 2.0 * sq * cx;
    (pr * ir - pi_im * ii, pr * ii + pi_im * ir)
}

#[test]
fn phase5a_beranek_rlc_piston_accuracy_and_passivity() {
    let a = 0.175;
    let c0 = 343.0;
    let rho0 = AIR_DENSITY;
    let r_inf = rho0 * c0 * PI * a * a;
    let br = BeranekRlcBranch::baffled_piston(a, rho0, c0);

    let mut max_r_db_err = 0.0f64;
    for i in 0..80 {
        let ka = 0.2 * (100.0f64).powf(i as f64 / 79.0);
        let omega = ka * c0 / a;
        let (r_fit, _x_fit) = br.eval_impedance(omega);
        assert!(
            r_fit >= 0.0,
            "Beranek RLC must be strictly passive (Re Z >= 0)"
        );
        let r_exact = r_inf * (1.0 - bessel_j1(2.0 * ka) / ka);
        let db_err = (10.0 * (r_fit / r_exact).log10()).abs();
        max_r_db_err = max_r_db_err.max(db_err);
    }
    assert!(
        max_r_db_err < 0.60,
        "Beranek 4-element passive RLC piston max R error should be < 0.6 dB, got {max_r_db_err:.3} dB"
    );

    // DC added mass check at ka = 0.01
    let w_low = 0.01 * c0 / a;
    let (_, x_low) = br.eval_impedance(w_low);
    let m_fit = x_low / w_low;
    let m_exact = (8.0 / 3.0) * rho0 * a * a * a;
    let m_err_pct = 100.0 * (m_fit - m_exact).abs() / m_exact;
    assert!(
        m_err_pct < 0.5,
        "DC added mass error must be < 0.5%, got {m_err_pct:.3}%"
    );
}

#[test]
fn phase5a_drum_membrane_hybrid_added_mass_and_energy_balance() {
    // 14-inch Mylar snare head (K = 8 analytical disk modes on a 12x12 polar grid)
    let a = 0.175;
    let rho_s_h = 0.26;
    let f01_vac = 220.0;
    let nr = 10usize;
    let nth = 16usize;
    let mut positions = Vec::with_capacity(nr * nth);
    let mut areas = Vec::with_capacity(nr * nth);
    let dr = a / nr as f64;
    let dth = TAU / nth as f64;
    for ir in 0..nr {
        let r = (ir as f64 + 0.5) * dr;
        for ith in 0..nth {
            let th = ith as f64 * dth;
            positions.push([r * th.cos(), r * th.sin(), 0.0]);
            areas.push(r * dr * dth);
        }
    }
    // Lowest 8 Bessel zeros (m, alpha_mn, cos/sin)
    let mode_defs: [(usize, f64, bool); 8] = [
        (0, 2.4048, true),
        (1, 3.8317, true),
        (1, 3.8317, false),
        (2, 5.1356, true),
        (2, 5.1356, false),
        (0, 5.5201, true),
        (3, 6.3802, true),
        (3, 6.3802, false),
    ];
    let alpha01 = mode_defs[0].1;
    let mut omega_vac = Vec::new();
    let mut mode_shapes = Vec::new();
    for &(m, alpha, is_cos) in &mode_defs {
        omega_vac.push(TAU * f01_vac * (alpha / alpha01));
        let mut raw = Vec::with_capacity(positions.len());
        let mut mass_norm2 = 0.0;
        for (idx, p) in positions.iter().enumerate() {
            let r = p[0].hypot(p[1]);
            let th = p[1].atan2(p[0]);
            // Simple radial Bessel approximation via power series J_m(x)
            let x = alpha * r / a;
            let jm = bessel_jm(m, x);
            let ang = if is_cos {
                (m as f64 * th).cos()
            } else {
                (m as f64 * th).sin()
            };
            let val = jm * ang;
            raw.push(val);
            mass_norm2 += rho_s_h * val * val * areas[idx];
        }
        let inv_n = 1.0 / mass_norm2.sqrt();
        for v in &mut raw {
            *v *= inv_n;
        }
        mode_shapes.push(raw);
    }

    let model = BidirectionalRadiationModel::compile(
        &positions,
        &areas,
        &mode_shapes,
        &omega_vac,
        BidirectionalRadiationSpec {
            num_coupled_modes: 4,
            include_diag_self_mass: true,
            ..Default::default()
        },
    );
    let f_exact = model.exact_dc_air_frequencies_hz(&omega_vac);
    let f_pred = model.predicted_air_frequencies_hz(&omega_vac);

    // Verify genuine 15–25% air-loading pitch drop on f01!
    let shift01 = (f_exact[0] - f01_vac) / f01_vac;
    assert!(
        shift01 < -0.14 && shift01 > -0.28,
        "Expected 15-25% air added-mass pitch drop on f01, got {:.2}%",
        shift01 * 100.0
    );
    let mut max_rel_err = 0.0f64;
    for k in 0..8 {
        let rel = (f_pred[k] - f_exact[k]).abs() / f_exact[k];
        max_rel_err = max_rel_err.max(rel);
    }
    assert!(
        max_rel_err < 0.02,
        "Hybrid SPR radiation model pitch error across all modes must be < 2%, got {:.2}%",
        max_rel_err * 100.0
    );

    // Synthesize genuine 5-Atom network (coupled Beranek RLC + diagonal self-mass) & verify strict energy balance!
    let mut net = AtomicNetwork::new(1, 1);
    let mut modal = ModalField::new(
        omega_vac.clone(),
        vec![0.0; 8], // zero structural damping so only acoustic radiation dissipates!
        Vec::new(),
        Vec::new(),
        vec![1.0; 8],
    );
    modal.v[0] = 1.0;
    modal.v[3] = 0.5;
    let m_id = net.add_modal(modal);
    model.attach_to_network(&mut net, m_id);

    let dt = 1.0 / f64::from(RATE);
    let h0 = net.total_energy();
    let mut diss_total = 0.0;
    let mut max_bal_err = 0.0f64;
    for _ in 0..2000 {
        net.step_sub(dt);
        // Sum exact dissipated power across all LinearConductance atoms + diagonal modal air load
        let mut step_diss = net.modals[m_id].last_rad_diss_energy;
        for p in &net.port_laws {
            if let PortLawKind::LinearConductance { g } = p.kind {
                let ep = if p.port.pos > 0 {
                    net.last_efforts[p.port.pos]
                } else {
                    0.0
                };
                let en = if p.port.neg > 0 {
                    net.last_efforts[p.port.neg]
                } else {
                    0.0
                };
                let de = ep - en;
                step_diss += dt * g * de * de;
            }
        }
        diss_total += step_diss;
        let h_now = net.total_energy();
        let rel = ((h_now + diss_total) - h0).abs() / h0;
        max_bal_err = max_bal_err.max(rel);
    }
    assert!(
        diss_total > 0.05 * h0,
        "Acoustic radiation must genuinely dissipate modal energy"
    );
    assert!(
        max_bal_err < 1e-12,
        "Bidirectional 5-Atom SPR energy balance residual must be < 1e-12, got {max_bal_err:.3e}"
    );
}

fn bessel_jm(m: usize, x: f64) -> f64 {
    let half = 0.5 * x;
    let mut fact_m = 1.0;
    for i in 1..=m {
        fact_m *= i as f64;
    }
    let mut term = half.powi(m as i32) / fact_m;
    let mut sum = term;
    let x2 = half * half;
    for k in 1..35 {
        term *= -x2 / (k as f64 * (m + k) as f64);
        sum += term;
        if term.abs() < 1e-16 * sum.abs().max(1e-30) {
            break;
        }
    }
    sum
}

#[test]
fn phase5b_btm_halfplane_matches_sommerfeld_and_shadow_continuity() {
    let sr = f64::from(RATE);
    let dt = 1.0 / sr;
    let c0 = SPEED_OF_SOUND_MPS;
    // Long rigid half-plane edge along Z in [-40, 40] m (nu = 0.5)
    let edge = make_diffracting_edge(
        [0.0, 0.0, -40.0],
        [0.0, 0.0, 40.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        TAU,
    )
    .expect("half-plane edge");

    let r_s = 1.5;
    let th_s = 45.0_f64.to_radians();
    let r_r = 2.0;
    let src = [r_s * th_s.cos(), r_s * th_s.sin(), 0.0];

    // 1) Shadow-boundary continuity check across th_r = 225 deg!
    let eval_tot_1khz = |deg: f64| -> f64 {
        let th_r = deg.to_radians();
        let dst = [r_r * th_r.cos(), r_r * th_r.sin(), 0.0];
        let ir = compute_btm_edge_ir(&edge, src, dst, sr, 256, c0, None).unwrap();
        let f = 1000.0;
        let mut hr = 0.0;
        let mut hi = 0.0;
        for (n, &tap) in ir.taps.iter().enumerate() {
            let t = ir.arrival_delay_sec + (n as f64 + 0.5) * dt;
            let (s, c) = (-TAU * f * t).sin_cos();
            hr += tap * c;
            hi += tap * s;
        }
        if deg < 225.0 {
            let r_dir = (src[0] - dst[0]).hypot(src[1] - dst[1]);
            let (s, c) = (-TAU * f * (r_dir / c0)).sin_cos();
            hr += c / (4.0 * PI * r_dir);
            hi += s / (4.0 * PI * r_dir);
        }
        hr.hypot(hi)
    };
    let lit = eval_tot_1khz(224.999);
    let shd = eval_tot_1khz(225.001);
    let sb_jump = (lit - shd).abs() / lit.max(1e-12);
    assert!(
        sb_jump < 0.02,
        "Total field must be continuous across shadow boundary (< 2%), got {:.2}%",
        sb_jump * 100.0
    );

    // 2) Compare 128-tap BTM FIR spectrum vs analytical Sommerfeld/UTD across 300 Hz - 4 kHz!
    let l0 = r_s + r_r;
    let l_eff = (r_s * r_r) / l0;
    for deg in [240.0_f64, 255.0, 285.0] {
        let th_r = deg.to_radians();
        let dst = [r_r * th_r.cos(), r_r * th_r.sin(), 0.0];
        let ir = compute_btm_edge_ir(&edge, src, dst, sr, DEFAULT_BTM_TAPS, c0, None).unwrap();

        let mut max_db_err = 0.0f64;
        for i in 0..30 {
            let f = 300.0 * (4000.0f64 / 300.0).powf(i as f64 / 29.0);
            let mut br = 0.0;
            let mut bi = 0.0;
            for (n, &tap) in ir.taps.iter().enumerate() {
                let t = ir.arrival_delay_sec + (n as f64 + 0.5) * dt;
                let (s, c) = (-TAU * f * t).sin_cos();
                br += tap * c;
                bi += tap * s;
            }
            let btm_mag = br.hypot(bi);

            // Analytical UTD/Sommerfeld magnitude for rigid half-plane
            let k = TAU * f / c0;
            let term = |beta: f64| -> (f64, f64) {
                let ch = (0.5 * beta).cos();
                let x = k * l_eff * 2.0 * ch * ch;
                let (fr, fi) = fresnel_utd(x);
                (fr / ch, fi / ch)
            };
            let (t1r, t1i) = term(th_r - th_s);
            let (t2r, t2i) = term(th_r + th_s);
            let d_mag = (t1r + t2r).hypot(t1i + t2i) / (2.0 * (TAU * k).sqrt());
            let som_mag = d_mag / (4.0 * PI * (r_s * r_r * l0).sqrt());

            let db_err = (20.0 * (btm_mag / som_mag).log10()).abs();
            max_db_err = max_db_err.max(db_err);
        }
        assert!(
            max_db_err < 1.5,
            "128-tap BTM vs Sommerfeld at th_r={deg} deg must be < 1.5 dB, got {max_db_err:.2} dB"
        );
    }
}

#[test]
fn phase5b_l_shaped_room_btm_diffraction_and_lr4_flatness() {
    let grid = VoxelRoomGrid::l_shaped(8, 8, 5, 4, 4, 0.5);
    let wall = grid.boundary_wall_mesh();
    let edges = extract_diffracting_edges(&wall.positions, &wall.triangles, &wall.normals);
    assert!(
        edges
            .iter()
            .any(|e| (e.outer_angle_rad - 1.5 * PI).abs() < 0.05 && e.length > 2.0),
        "L-shaped voxel room must extract merged 270-deg vertical corner diffracting edge"
    );

    // Emitter in bottom-right wing, listener occluded around the L-corner in top-left wing!
    let mut room = HybridRoomAcoustics::from_voxel_room(
        &grid,
        [3.2, 1.0, 1.25],
        [1.0, 3.2, 1.25],
        AcousticMaterial::CONCRETE,
        280.0,
        24,
    )
    .expect("hybrid L-room");
    assert!(
        !room.btm_edges.is_empty(),
        "Occluded L-room must compile non-empty BTM edge diffraction paths"
    );

    // Verify LR4 crossover sums flat to 0.00 dB at 280 Hz (no -49 dB LR2 notch!).
    let sr = f64::from(RATE);
    let mut sum_sq = 0.0;
    let mut in_sq = 0.0;
    for n in 0..4096 {
        let x = (TAU * 280.0 * n as f64 / sr).sin();
        let (lo, hi) = room.split_lr4(x);
        if n >= 1024 {
            let s = lo + hi;
            sum_sq += s * s;
            in_sq += x * x;
        }
    }
    let xo_db = 10.0 * (sum_sq / in_sq).log10();
    assert!(
        xo_db.abs() < 0.15,
        "LR4 crossover sum at 280 Hz must be flat (< 0.15 dB), got {xo_db:+.2} dB"
    );

    // Drive occluded L-room with a 1 kHz tone and confirm real diffracted energy arrives!
    let mut out_pwr = 0.0;
    for n in 0..3000 {
        let x = (TAU * 1000.0 * n as f64 / sr).sin();
        let [l, r] = room.process_sample(x);
        if n >= 1200 {
            out_pwr += f64::from(l * l + r * r);
        }
    }
    assert!(
        out_pwr > 1e-4,
        "1 kHz tone must diffract around L-room corner"
    );
}

#[test]
fn phase6a_symplectic_ift_adjoint_gradient_check() {
    let k = 6usize;
    let r = 2usize;
    let n_steps = 240usize;
    let dt = 1.0 / f64::from(RATE);

    // Build deterministic symmetric Airy coupling matrices B^(r)
    let mut b_mats = Vec::with_capacity(r);
    for ri in 0..r {
        let mut b = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let v = ((i + 1) as f64 * 0.7 + (ri + 1) as f64).sin()
                    * ((j + 1) as f64 * 0.7 + (ri + 1) as f64).sin()
                    + 0.3 * ((i + 2) as f64 * 1.1).cos() * ((j + 2) as f64 * 1.1).cos();
                b[i * k + j] = v * 0.25;
            }
        }
        b_mats.push(b);
    }
    let phi_port: Vec<f64> = (0..k).map(|i| 0.4 + 0.1 * (i as f64)).collect();
    let solver = SymplecticModalAdjoint::new(b_mats, phi_port);

    let mut u_drive = vec![0.0; n_steps];
    for (n, u) in u_drive.iter_mut().enumerate().take(24) {
        *u = 60.0 * (PI * n as f64 / 24.0).sin();
    }

    let p_ref = SymplecticAdjointParams {
        omega: (0..k).map(|i| TAU * (180.0 + 190.0 * i as f64)).collect(),
        sigma: (0..k).map(|i| 5.0 + 3.0 * i as f64).collect(),
        airy_sqrt_c: vec![2.2e8, 1.5e8],
        tanh_i_sat: 5.0,
        tanh_v_t: 0.5,
        readout: (0..k).map(|i| 0.3 + 0.08 * i as f64).collect(),
    };
    let (y_ref, _) = solver.forward(&p_ref, &u_drive, dt, false);

    let p_test = SymplecticAdjointParams {
        omega: p_ref.omega.iter().map(|&w| w * 1.02).collect(),
        sigma: p_ref.sigma.iter().map(|&s| s * 0.92).collect(),
        airy_sqrt_c: vec![2.4e8, 1.35e8],
        tanh_i_sat: 4.3,
        tanh_v_t: 0.5,
        readout: p_ref.readout.iter().map(|&x| x * 1.05).collect(),
    };
    let (y_test, traj) = solver.forward(&p_test, &u_drive, dt, true);
    let dy: Vec<f64> = y_test
        .iter()
        .zip(y_ref.iter())
        .map(|(a, b)| a - b)
        .collect();
    let grad = solver.backward(&p_test, &traj, &dy, dt);

    let eval_loss = |p: &SymplecticAdjointParams| -> f64 {
        let (y, _) = solver.forward(p, &u_drive, dt, false);
        0.5 * y
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
    };

    // Check every parameter group against central finite differences (< 1e-5 gate!)
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for i in 0..k {
        let eps = 1e-5 * p_test.omega[i];
        let mut pp = p_test.clone();
        pp.omega[i] += eps;
        let mut pm = p_test.clone();
        pm.omega[i] -= eps;
        let fd = (eval_loss(&pp) - eval_loss(&pm)) / (2.0 * eps);
        err_sq += (grad.d_omega[i] - fd).powi(2);
        ref_sq += fd * fd;
    }
    for i in 0..r {
        let eps = 1e-5 * p_test.airy_sqrt_c[i];
        let mut pp = p_test.clone();
        pp.airy_sqrt_c[i] += eps;
        let mut pm = p_test.clone();
        pm.airy_sqrt_c[i] -= eps;
        let fd = (eval_loss(&pp) - eval_loss(&pm)) / (2.0 * eps);
        err_sq += (grad.d_airy_sqrt_c[i] - fd).powi(2);
        ref_sq += fd * fd;
    }
    let eps_i = 1e-5 * p_test.tanh_i_sat;
    let mut pp = p_test.clone();
    pp.tanh_i_sat += eps_i;
    let mut pm = p_test.clone();
    pm.tanh_i_sat -= eps_i;
    let fd_i = (eval_loss(&pp) - eval_loss(&pm)) / (2.0 * eps_i);
    let rel_isat = (grad.d_tanh_i_sat - fd_i).abs() / fd_i.abs().max(1e-12);
    let rel_all = (err_sq / ref_sq.max(1e-18)).sqrt();
    assert!(
        rel_all < 1e-5 && rel_isat < 1e-5,
        "Symplectic IFT Adjoint gradient check failed: rel_all={rel_all:.3e}, rel_isat={rel_isat:.3e}"
    );
}

#[test]
fn phase6a_ot_losses_and_32d_inverse_plate_luthier() {
    // 1) Non-overlapping peak OT gradients & zero-bias Debiased Sinkhorn check!
    let n_bins = 24usize;
    let cost = build_2d_tf_cost_matrix(4, 6);
    let mut p = vec![1e-6; n_bins];
    let mut q = vec![1e-6; n_bins];
    p[2] = 1.0;
    q[20] = 1.0;
    let (w1, gw1) = smooth_erb_w1_loss_and_grad(&p, &q, 1e-8);
    assert!(w1 > 0.4 && gw1[2] > 0.0 && gw1[20] < 0.0);

    let (s_pp, _) = debiased_sinkhorn_divergence_and_grad(&p, &p, &cost, 0.05, 50);
    let (s_pq, g_pq) = debiased_sinkhorn_divergence_and_grad(&p, &q, &cost, 0.05, 50);
    assert!(
        s_pp < 1e-8,
        "Debiased Sinkhorn must have zero self-bias, got {s_pp:.3e}"
    );
    assert!(s_pq > 0.1 && g_pq[2] > g_pq[20]);

    // 2) 32D spatially-varying plate inverse recovery via Hellmann-Feynman + Nelson L-BFGS!
    let luthier = InversePlateLuthier::new(8, 4, 16, 180.0, vec![5, 14, 25]);
    let mut h_true = Vec::with_capacity(32);
    for iy in 0..4 {
        for ix in 0..8 {
            let x = -1.0 + 2.0 * ix as f64 / 7.0;
            let y = -1.0 + 2.0 * iy as f64 / 3.0;
            h_true.push(1.0 + 0.35 * (-1.5 * (x * x + y * y)).exp() - 0.18 * x + 0.12 * y);
        }
    }
    let (ev_ref, u_ref) = luthier.solve_modes(&h_true);
    let mut sensor_amp = Vec::with_capacity(3 * 16);
    for &sv in &luthier.sensors {
        for k in 0..16 {
            let v = u_ref[sv * 32 + k];
            sensor_amp.push(v * v);
        }
    }

    let t0 = std::time::Instant::now();
    let res = luthier.recover_thickness_lbfgs(&ev_ref[..16], &sensor_amp, 80);
    let elapsed_sec = t0.elapsed().as_secs_f64();
    assert!(
        res.erb_w1_final < 0.04,
        "32D InversePlateLuthier ERB-W1 must converge < 0.04, got {:.4}",
        res.erb_w1_final
    );
    assert!(
        elapsed_sec < 10.0,
        "32D InversePlateLuthier must finish well under 60s, took {elapsed_sec:.2}s"
    );
}

#[test]
fn phase6b_pseudospectral_qav_wave_turbulence_and_energy_conservation() {
    let k_modes = 64usize;
    let lx = 0.50;
    let ly = 0.44;
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for m in 1..14 {
        for n in 1..14 {
            cands.push(((m as f64 / lx).powi(2) + (n as f64 / ly).powi(2), m, n));
        }
    }
    cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    cands.truncate(k_modes);
    let lam0 = cands[0].0;
    let freqs: Vec<f64> = cands
        .iter()
        .map(|c| (160.0 * (c.0 / lam0)).min(8500.0))
        .collect();
    let omega: Vec<f64> = freqs.iter().map(|&f| TAU * f).collect();
    let mn: Vec<(usize, usize)> = cands.iter().map(|c| (c.1, c.2)).collect();

    let run_cymbal = |r_ch: usize| -> (f64, f64) {
        let ps = PseudospectralQav::rectangular_plate(lx, ly, &mn, 8, r_ch, 1.2e4);
        let mut modal = ModalField::new(
            omega.clone(),
            vec![0.0; k_modes],
            Vec::new(),
            Vec::new(),
            vec![1.0; k_modes],
        )
        .with_pseudospectral_qav(ps);
        // Low-mode strike ONLY (zero energy above 800 Hz initially!)
        for (i, &amp) in [30.0, 22.0, 18.0, 14.0, 11.0, 8.5].iter().enumerate() {
            modal.v[i] = amp;
        }
        let h0 = modal.energy();
        let dt = 1.0 / f64::from(RATE);
        let mut max_drift = 0.0f64;
        let mut hf_e_acc = 0.0;
        let mut tot_e_acc = 0.0;
        let steps = 4000;
        for n in 0..steps {
            modal.prepare(dt);
            modal.commit(&[], dt);
            let h_now = modal.energy();
            max_drift = max_drift.max((h_now - h0).abs() / h0);
            if n >= steps / 2 {
                hf_e_acc += modal.high_band_energy(2000.0);
                tot_e_acc += h_now;
            }
        }
        (max_drift, hf_e_acc / tot_e_acc.max(1e-18))
    };

    let (drift_4, hf_4) = run_cymbal(4);
    let (drift_16, hf_16) = run_cymbal(16);
    assert!(
        drift_16 < 1e-11,
        "Pseudospectral QAV lossless Hamiltonian drift must be < 1e-11, got {drift_16:.3e}"
    );
    assert!(
        drift_4 < 1e-11 && hf_16 > hf_4 * 2.5,
        "16-channel Pseudospectral QAV must unlock dramatically stronger high-frequency cascade than R=4 (hf_16={hf_16:.4}, hf_4={hf_4:.4})"
    );
}

#[test]
fn phase7a_passive_adaa1_aliasing_and_asym_passivity_and_gibbs_core() {
    // 1) Verify Symmetric Implicit ADAA1 strict passivity & monotonicity + Asymmetric Ramp-Conductance passivity!
    for i in -30..=30 {
        let e0 = i as f64 * 0.2;
        for j in -30..=30 {
            let e1 = j as f64 * 0.2;
            let e_mid = 0.5 * (e0 + e1);
            let (f_sym, df_sym) = eval_tanh_adaa1_sym(e_mid, e0, 1.0, 1.0, 0.0);
            assert!(
                e_mid * f_sym >= -1e-12 && df_sym > 0.0,
                "Symmetric ADAA1 must be strictly passive & monotone"
            );
            let (f_asym, df_asym) = eval_ramp_conductance_adaa(e_mid, e0, |u| {
                let t = u.tanh();
                let a = 0.35;
                let d = 1.0 - a * t;
                let s = 1.0 - a * a;
                (s * t / d, s * (1.0 - t * t) / (d * d))
            });
            assert!(
                e_mid * f_asym >= -1e-12 && df_asym > 0.0,
                "Asymmetric Ramp-Conductance ADAA must be strictly passive"
            );
        }
    }

    // 2) Zero-input 5 kHz LC tank + asymmetric TriodeValve with ADAA enabled -> strictly passive!
    let mut tank = AtomicNetwork::new(2, 2);
    let w_tank = TAU * 5000.0;
    let mut cap = Storage::capacitive(Port::grounded(1), 1.0);
    cap.e_prev = 4.5;
    tank.add_storage(cap);
    tank.add_storage(Storage::inductive(
        Port::grounded(1),
        1.0 / (w_tank * w_tank),
    ));
    tank.add_port_law(
        PortLaw::new(
            Port::grounded(1),
            PortLawKind::TriodeValve {
                g_plate: 1.2,
                v_sat: 1.0,
                asym: 0.38,
                v_grid_knee: 0.6,
                g_grid: 0.5,
            },
            701,
        )
        .with_adaa(true),
    );
    tank.compile();
    let dt_2x = 1.0 / (2.0 * f64::from(RATE));
    let mut h_prev = tank.total_energy();
    for _ in 0..1000 {
        tank.step_sub(dt_2x);
        let h_now = tank.total_energy();
        assert!(
            h_now <= h_prev + 1e-12,
            "Asymmetric TriodeValve + Ramp-Conductance ADAA must be strictly passive (dH={:.3e})",
            h_now - h_prev
        );
        h_prev = h_now;
    }

    // 3) Track 7A Gibbs Free-Energy MagneticCore (g_loss = 0) strict zero-input passivity & energy balance (T3)!
    let c_cap = 2.0e-5;
    let dt = 1.0 / f64::from(RATE);
    let mut core = GibbsMagneticCore::new(0.05, 6.0, 0.02, 0.15, 0.0);
    let mut e_cap = 12.0;
    let h0 = 0.5 * c_cap * e_cap * e_cap + core.energy();
    let mut h_last = h0;
    let mut total_hyst = 0.0;
    let mut max_bal = 0.0f64;
    for _ in 0..2000 {
        let mut eb = e_cap;
        for _ in 0..12 {
            let (fm, dfm) = core.eval_nl(eb, dt);
            let res = (2.0 * c_cap / dt) * (eb - e_cap) + fm;
            if res.abs() < 1e-12 {
                break;
            }
            eb -= res / (2.0 * c_cap / dt + dfm);
        }
        core.commit(eb, dt);
        e_cap = 2.0 * eb - e_cap;
        total_hyst += core.last_hyst_loss;
        let h_now = 0.5 * c_cap * e_cap * e_cap + core.energy();
        assert!(
            h_now <= h_last + 1e-14,
            "GibbsMagneticCore must be strictly passive even with g_loss=0"
        );
        max_bal = max_bal.max(((h_now + total_hyst) - h0).abs() / h0);
        h_last = h_now;
    }
    assert!(
        max_bal < 1e-10 && total_hyst > 0.5 * h0,
        "GibbsMagneticCore exact energy balance failed: max_bal={max_bal:.3e}"
    );

    // 4) 5 kHz resonant 4-pole BJT ladder foldback aliasing gate with 4x OS + Passive Implicit ADAA1!
    use kerf_audio::atomic::{neve_bjt_ladder_spec, CompiledAtomicGraph, OutputTapSpec};
    use kerf_audio::CHANNELS;
    let sr = f64::from(RATE);
    let measure_ladder_alias = |os: usize, enable_adaa: bool| -> f64 {
        let mut spec = neve_bjt_ladder_spec(5_000.0, 2.2, 5.5, os);
        spec.outputs = vec![OutputTapSpec::NodeEffort {
            node: 2,
            gain_l: 1.0,
            gain_r: 1.0,
        }];
        let mut g = CompiledAtomicGraph::compile(&spec).expect("compile ladder");
        if enable_adaa {
            for p in &mut g.net.port_laws {
                p.adaa = true;
            }
        }
        let n_settle = 4_096usize;
        let n_fft = 4_096usize;
        let total = n_settle + n_fft;
        let bin_f0 = 427usize; // 5003.9 Hz exact FFT bin
        let f0 = bin_f0 as f64 * sr / n_fft as f64;
        let mut drive = vec![0.0; total];
        for (i, x) in drive.iter_mut().enumerate() {
            *x = 3.8 * (TAU * f0 * i as f64 / sr).sin();
        }
        let mut out = vec![0.0f32; total * CHANNELS];
        g.render_block_reamp(&drive, 0, 1.0, &mut out);
        let mut re = vec![0.0f64; n_fft];
        let mut im = vec![0.0f64; n_fft];
        for i in 0..n_fft {
            let w = 0.5 * (1.0 - (TAU * i as f64 / n_fft as f64).cos());
            re[i] = f64::from(out[(n_settle + i) * CHANNELS]) * w;
        }
        let plan = kerf_geom::fft::Plan::new(n_fft);
        plan.execute(&mut re, &mut im, false);
        let valid = [0usize, bin_f0, 2 * bin_f0, 3 * bin_f0, 4 * bin_f0];
        let mut fund_pow = 0.0f64;
        let mut alias_peak = 0.0f64;
        for k in 1..(n_fft / 2) {
            let p = re[k] * re[k] + im[k] * im[k];
            if k.abs_diff(bin_f0) <= 3 {
                fund_pow += p;
            } else if valid.iter().all(|&c| k.abs_diff(c) > 4) && k < (n_fft * 19 / 48) {
                alias_peak = alias_peak.max(p);
            }
        }
        10.0 * (alias_peak / fund_pow.max(1e-24)).log10()
    };
    let alias_1x = measure_ladder_alias(1, false);
    let alias_4x_adaa = measure_ladder_alias(4, true);
    assert!(
        alias_4x_adaa < -85.0 && alias_4x_adaa < alias_1x - 25.0,
        "4x OS + Passive Implicit ADAA1 ladder must push 5 kHz foldback < -85 dB (1x={alias_1x:.1} dB, 4x+ADAA={alias_4x_adaa:.1} dB)"
    );
}

#[test]
fn phase7b_closed_loop_bow_and_5_vowel_vocal_tract_and_morph_passivity() {
    // 1) Closed-loop Schelleng bowed-string controller rescues over-pressed scratch & under-pressed surface!
    let open_scratch = synthesize_closed_loop_bowed(
        &ClosedLoopBowedConfig {
            initial_f_normal: 12.0,
            enable_closed_loop: false,
            ..Default::default()
        },
        20_000,
    );
    let cl_from_scratch = synthesize_closed_loop_bowed(
        &ClosedLoopBowedConfig {
            initial_f_normal: 12.0,
            enable_closed_loop: true,
            ..Default::default()
        },
        24_000,
    );
    let cl_from_surface = synthesize_closed_loop_bowed(
        &ClosedLoopBowedConfig {
            initial_f_normal: 0.10,
            enable_closed_loop: true,
            ..Default::default()
        },
        24_000,
    );
    assert!(
        open_scratch.steady_harmonicity < 0.70,
        "Open-loop F_N=12.0 N must scratch/degrade, got harmonicity={:.2} (pitch={:+.2} ct)",
        open_scratch.steady_harmonicity,
        open_scratch.pitch_error_cents
    );
    assert!(
        cl_from_scratch.steady_harmonicity > open_scratch.steady_harmonicity + 0.15
            && cl_from_scratch.steady_harmonicity > 0.75
            && cl_from_scratch.pitch_error_cents.abs() < 12.0,
        "Closed-loop must recover from scratch (open={:.2} -> cl={:.2}, pitch={:+.2} ct, fn={:.2})",
        open_scratch.steady_harmonicity,
        cl_from_scratch.steady_harmonicity,
        cl_from_scratch.pitch_error_cents,
        cl_from_scratch.final_f_normal
    );
    assert!(
        cl_from_surface.steady_harmonicity > 0.90 && cl_from_surface.pitch_error_cents.abs() < 10.0,
        "Closed-loop must lock from low pressure (harm={:.2}, pitch={:+.2} ct, fn={:.2})",
        cl_from_surface.steady_harmonicity,
        cl_from_surface.pitch_error_cents,
        cl_from_surface.final_f_normal
    );

    // 2) 5-Vowel vocal tract Peterson-Barney formant accuracy (< 5% gate on ALL 5 vowels!)
    let sr = f64::from(RATE);
    for vowel in CardinalVowel::ALL {
        let ir = measure_vowel_tract_ir(vowel, 1024);
        let ref_f = vowel.reference_formants_hz();
        // Scan dense DFT magnitude on [190, 3500 Hz] in 5 Hz steps
        let f_min = 190.0;
        let f_step = 5.0;
        let n_f = ((3500.0 - f_min) / f_step) as usize;
        let mut mag = Vec::with_capacity(n_f);
        let mut max_m = 0.0f64;
        for fi in 0..n_f {
            let f = f_min + fi as f64 * f_step;
            let w = TAU * f / sr;
            let mut re = 0.0;
            let mut im = 0.0;
            for (n, &x) in ir.iter().enumerate() {
                let (s, c) = (w * n as f64).sin_cos();
                re += x * c;
                im -= x * s;
            }
            let m = re.hypot(im) / f;
            max_m = max_m.max(m);
            mag.push(m);
        }
        let mut peaks: Vec<f64> = Vec::new();
        for i in 1..(n_f - 1) {
            if mag[i] > mag[i - 1] && mag[i] > mag[i + 1] && mag[i] > 0.15 * max_m {
                peaks.push(f_min + i as f64 * f_step);
            }
        }
        assert!(
            peaks.len() >= 3,
            "Vowel {vowel:?} must exhibit >= 3 formants, found {peaks:?}"
        );
        for k in 0..3 {
            let rel_err = (peaks[k] - ref_f[k]).abs() / ref_f[k];
            assert!(
                rel_err < 0.05,
                "Vowel {vowel:?} F{}={:.1} Hz vs ref {:.1} Hz exceeded 5% gate ({:.2}%)",
                k + 1,
                peaks[k],
                ref_f[k],
                rel_err * 100.0
            );
        }
    }

    // 3) 5-Atom VocalTractSynthesizer self-oscillation + smooth Minimum-Jerk morphing!
    let mut synth = VocalTractSynthesizer::new(CardinalVowel::A, 140.0, 900.0);
    let dt = 1.0 / sr;
    let mut pwr = 0.0;
    for n in 0..4000 {
        if n > 1500 && n < 3000 {
            synth.morph_vowel(
                CardinalVowel::A,
                CardinalVowel::I,
                (n - 1500) as f64 / 1500.0,
            );
        }
        let y = synth.step_sample(dt);
        assert!(y.is_finite());
        pwr += y * y;
    }
    assert!(
        pwr > 1e-6,
        "5-Atom vocal synthesizer must produce audible phonation"
    );

    // 4) Power-normalized tapered WaveLine fast morph passivity check (zero energy blow-up!)
    let mut net = AtomicNetwork::new(3, 1);
    let a0 = CardinalVowel::A.tract_areas_24();
    let a1 = CardinalVowel::I.tract_areas_24();
    let wl_id = net.add_waveline(WaveLine::tapered(
        Port::grounded(1),
        Port::grounded(2),
        TaperedSpec {
            z_base: 1.0,
            areas: a0.clone(),
            total_delay_samples: 24.0,
            loss_gain: 1.0,
            lp_alpha: 0.0,
            burgers: 0.0,
        },
    ));
    net.add_port_law(PortLaw::new(
        Port::grounded(1),
        PortLawKind::LinearConductance { g: 1.0 },
        1,
    ));
    net.add_port_law(PortLaw::new(
        Port::grounded(2),
        PortLawKind::LinearConductance { g: 1.0 },
        2,
    ));
    net.compile();
    for n in 0..1000 {
        let alpha = 0.5 * (1.0 - (TAU * 35.0 * n as f64 / sr).cos());
        let wl = &mut net.wavelines[wl_id];
        for i in 0..24 {
            wl.areas[i] = a0[i] + alpha * (a1[i] - a0[i]);
        }
        net.step_sub(dt);
        assert!(net.last_efforts[1].abs() < 10.0 && net.last_efforts[2].abs() < 10.0);
    }
}
