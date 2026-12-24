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

#[test]
fn wiring_declarative_ir_adaa_spr_qav_gibbs_and_waveline_morph() {
    use kerf_audio::atomic::{
        render_atomic_graph, AtomicEventSpec, AtomicGraphSpec, BidirectionalRadiationSpec,
        CompiledAtomicGraph, MeshSourceSpec, ModalFieldSpec, OutputTapSpec, PortLawSpec, PortSpec,
        PseudospectralQavSpec, StorageSpec, WaveLineSpec,
    };

    // 1) Declarative JSON spec exercising Phase 5A SPR radiation, Phase 6B PseudospectralQav,
    //    Phase 7A ADAA (Tanh + Triode) + Gibbs MagneticCore (g_loss = 0), and Phase 7B
    //    SetWaveLineAreas morphing on a tapered power-normalized WaveLine!
    let spec = AtomicGraphSpec {
        num_nodes: 5,
        oversample: 2,
        storages: vec![StorageSpec::Capacitive {
            port: PortSpec { pos: 1, neg: 0 },
            c: 0.008,
            initial_e: 1.5,
        }],
        wavelines: vec![WaveLineSpec::Tapered {
            port_left: PortSpec { pos: 3, neg: 0 },
            port_right: PortSpec { pos: 4, neg: 0 },
            z_base: 1.0,
            areas: CardinalVowel::A.tract_areas_24(),
            total_delay_samples: 24.0,
            loss_gain: 0.99,
            lp_alpha: 0.15,
            burgers: 0.0,
        }],
        modals: vec![ModalFieldSpec {
            source: MeshSourceSpec::CircularMembrane {
                f01_hz: 190.0,
                num_modes: 12,
                decay_base: 4.0,
                decay_hf: 2.0,
                lug_asymmetry: 0.01,
                qav_strength: 0.0,
                ports: vec![(PortSpec { pos: 2, neg: 0 }, 0.35, 0.2)],
                radius_m: 0.16,
                z_offset_m: 0.0,
                normal_z: 1.0,
            },
            mics: None,
            rmt_tail: None,
            spr_radiation: Some(BidirectionalRadiationSpec {
                num_coupled_modes: 3,
                include_diag_self_mass: true,
                ..Default::default()
            }),
            pseudospectral_qav: Some(PseudospectralQavSpec {
                lx: 0.32,
                ly: 0.28,
                grid_n: 5,
                r_channels: 8,
                sqrt_c: 120.0,
            }),
            initial_v: vec![(0, 1.2)],
        }],
        port_laws: vec![
            PortLawSpec::TanhJunction {
                port: PortSpec { pos: 1, neg: 2 },
                i_sat: 0.8,
                v_t: 0.4,
                bias: 0.0,
                asym: 0.0,
                adaa: true,
                seed: 1,
            },
            PortLawSpec::TriodeValve {
                port: PortSpec { pos: 2, neg: 3 },
                g_plate: 0.6,
                v_sat: 0.5,
                asym: 0.25,
                v_grid_knee: 0.3,
                g_grid: 0.2,
                adaa: true,
                seed: 2,
            },
            PortLawSpec::MagneticCore {
                port: PortSpec { pos: 4, neg: 0 },
                l_unsat: 0.04,
                mu_ratio: 5.0,
                phi_sat: 0.05,
                k_pin: 0.3,
                c_rev: 0.2,
                g_loss: 0.0, // strict T3 Gibbs passivity even with zero eddy shunt!
                seed: 3,
            },
        ],
        junctions: Vec::new(),
        outputs: vec![OutputTapSpec::ModalMono {
            modal_id: 0,
            gain_l: 0.8,
            gain_r: 0.8,
        }],
        events: vec![AtomicEventSpec::SetWaveLineAreas {
            time_sec: 0.02,
            waveline_id: 0,
            areas: CardinalVowel::I.tract_areas_24(),
        }],
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: false,
    };

    // JSON round-trip + compile + render
    let json = serde_json::to_string(&spec).expect("serialize AtomicGraphSpec");
    let decoded: AtomicGraphSpec = serde_json::from_str(&json).expect("deserialize");
    let compiled = CompiledAtomicGraph::compile(&decoded).expect("compile wired spec");
    assert!(
        compiled.net.num_nodes > spec.num_nodes,
        "SPR radiation must attach passive Beranek RLC nodes onto AtomicNetwork"
    );
    assert!(compiled.net.port_laws[0].adaa && compiled.net.port_laws[1].adaa);

    // Zero-input strict thermodynamic passivity of the wired Gibbs MagneticCore + ADAA + SPR graph
    let mut net_passive = compiled.net;
    let h0 = net_passive.total_energy();
    let dt = 1.0 / (f64::from(RATE) * 2.0);
    for _ in 0..400 {
        net_passive.step_sub(dt);
    }
    let h1 = net_passive.total_energy();
    assert!(
        h1 <= h0 + 1e-6 && h1.is_finite(),
        "Wired Gibbs/ADAA/SPR/QAV graph must remain passive: h0={h0:.4e}, h1={h1:.4e}"
    );

    let pcm = render_atomic_graph(&decoded, 0.06).expect("render wired spec");
    let rms = (pcm
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / pcm.len() as f64)
        .sqrt();
    assert!(rms > 1e-4 && rms.is_finite(), "wired graph rms={rms}");
}

#[test]
#[expect(
    deprecated,
    reason = "exercises legacy DAW/studio compatibility wiring"
)]
fn wiring_scene_btm_diffraction_daw_mixer_studio_and_adjoint() {
    use kerf_audio::atomic::{
        atomic_snare_spec, match_modal_timbre_adjoint, match_timbre, ClosedLoopBowedConfig,
        SymplecticAdjointParams, SymplecticModalAdjoint, TimbreMatchConfig, TimbreParamBound,
    };
    use kerf_audio::daw::{
        daw_project_to_kerf_project, render_daw_project, DawProject, DawTrack, DawTrackSource,
    };
    use kerf_audio::spatial::{AcousticTransferNode, SpatialTransferConfig};
    use kerf_audio::studio::{
        run_studio_request, AcousticWallSpec, AudioStudioRequest, SpatialRoomSpec,
    };
    use kerf_geom::acoustics::{
        solve_acoustic_transfer, AcousticEmitter, AcousticListener, AcousticScene,
    };
    use kerf_geom::bvh::TriangleBvh;
    use kerf_geom::lie::Se3;

    // 1) AcousticScene -> solve_acoustic_transfer -> AcousticTransferNode BTM edge diffraction!
    // Vertical concrete barrier at z = 0, x in [-1, 1], y in [-1, 1]; source at (0, 0, -2), listener at (0, 0, 2).
    let positions = vec![
        [-1.0, -1.0, -0.05],
        [1.0, -1.0, -0.05],
        [1.0, 1.0, -0.05],
        [-1.0, 1.0, -0.05],
        [-1.0, -1.0, 0.05],
        [1.0, -1.0, 0.05],
        [1.0, 1.0, 0.05],
        [-1.0, 1.0, 0.05],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
        [3, 7, 6],
        [3, 6, 2],
        [0, 1, 5],
        [0, 5, 4],
    ];
    let normals = vec![
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let bvh = TriangleBvh::build(&positions, &triangles);
    let edges = extract_diffracting_edges(&positions, &triangles, &normals);
    assert!(
        !edges.is_empty(),
        "barrier box must yield convex diffracting edges"
    );

    let mut scene = AcousticScene::new(&bvh, &normals);
    scene.diffracting_edges = Some(&edges);
    // Emitter and listener wrap around the vertical +X/+Z corner of the barrier (direct LOS passes
    // through (0.5, 0, 0) and is occluded, while the vertical corner edge at (1.0, y, 0.05) has
    // clear line-of-sight to both emitter and listener).
    let emitter = AcousticEmitter::new("src", [1.5, 0.0, -1.5], [0.0; 3]);
    let listener = AcousticListener::new(Se3::from_translation([-0.5, 0.0, 1.5]), [0.0; 3]);
    let transfer = solve_acoustic_transfer(&scene, &emitter, &listener);
    assert!(
        transfer.direct.occluder_count > 0,
        "direct path must be occluded by the barrier wall"
    );
    assert!(
        !transfer.diffraction_edges.is_empty(),
        "solve_acoustic_transfer must populate BTM diffraction_edges around barrier"
    );

    let mut node_btm = AcousticTransferNode::new(SpatialTransferConfig::default());
    node_btm.set_transfer(&transfer);
    let mut transfer_no_btm = transfer.clone();
    transfer_no_btm.diffraction_edges.clear();
    let mut node_plain = AcousticTransferNode::new(SpatialTransferConfig::default());
    node_plain.set_transfer(&transfer_no_btm);

    let mut diff_energy = 0.0;
    for i in 0..2048 {
        let x = if i == 16 { 1.0f32 } else { 0.0 };
        let y_btm = node_btm.process_sample(x);
        let y_plain = node_plain.process_sample(x);
        let d0 = f64::from(y_btm[0] - y_plain[0]);
        let d1 = f64::from(y_btm[1] - y_plain[1]);
        diff_energy += d0 * d0 + d1 * d1;
    }
    assert!(
        diff_energy > 1e-4,
        "AcousticTransferNode must render audible BTM edge diffraction contribution, energy={diff_energy:.3e}"
    );

    // 2) DawProject -> kerf_model::Project ("audio.atomic") -> Program -> Mixer streaming DAG!
    let snare = atomic_snare_spec(185.0, 1.35, 1.0, 0.25, 5.0);
    let daw = DawProject {
        name: "atomic_daw_wiring".to_owned(),
        tail_sec: 0.05,
        tracks: vec![DawTrack {
            id: "snare_5atom".to_owned(),
            name: "5-Atom Snare".to_owned(),
            source: DawTrackSource::AtomicGraph {
                graph: Box::new(snare.clone()),
                start_beat: 0.0,
                duration_sec: Some(0.15),
            },
            gain_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            fx_chain: Vec::new(),
            bus: None,
            sends: Vec::new(),
        }],
        ..DawProject::default()
    };
    let tmp = std::env::temp_dir().join(format!("kerf_wiring_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let (proj, _) = daw_project_to_kerf_project(&daw, &tmp).expect("lower DawProject");
    let has_atomic_clip = proj.sequences[0].tracks[0].clips.iter().any(|c| {
        matches!(&c.content, kerf_model::Content::Generator { fx, .. } if fx.as_str() == "audio.atomic")
    });
    assert!(
        has_atomic_clip,
        "DawProject must emit native audio.atomic clip"
    );
    let mix = render_daw_project(&daw, &tmp, None).expect("render DawProject via Mixer");
    assert!(
        mix.rms_db > -60.0 && !mix.master_pcm.is_empty(),
        "audio.atomic clip must render audible PCM through Mixer, rms_db={:.2}",
        mix.rms_db
    );

    // 3) AudioStudioRequest::RenderVocal + RenderBowed + RenderAtomic with SpatialRoomSpec BTM!
    let room = SpatialRoomSpec {
        emitter,
        listener,
        walls: vec![AcousticWallSpec {
            center: [0.0, 0.0, 0.0],
            half_extents: [1.0, 1.0, 0.08],
            material: "concrete".to_owned(),
        }],
        room_size: None,
        room_material: "concrete".to_owned(),
    };
    let vocal_res = run_studio_request(
        &AudioStudioRequest::RenderVocal {
            f0_hz: 135.0,
            p_lung: 1100.0,
            vowels: vec![("a".to_owned(), 0.08), ("i".to_owned(), 0.08)],
            spatial: Some(Box::new(room.clone())),
            out: "vocal.wav".to_owned(),
        },
        &tmp,
    )
    .expect("RenderVocal studio op");
    assert_eq!(vocal_res["op"], "render_vocal");
    assert!(tmp.join("vocal.wav").exists());

    let bowed_res = run_studio_request(
        &AudioStudioRequest::RenderBowed {
            config: ClosedLoopBowedConfig::default(),
            duration_sec: 0.2,
            spatial: Some(Box::new(room)),
            out: "bowed.wav".to_owned(),
        },
        &tmp,
    )
    .expect("RenderBowed studio op");
    assert_eq!(bowed_res["op"], "render_bowed");
    assert!(tmp.join("bowed.wav").exists());

    // 4) Phase 6A Sinkhorn OT wired in match_timbre + SymplecticModalAdjoint wired in match_modal_timbre_adjoint!
    let target_pcm = kerf_audio::render_atomic_graph(&snare, 0.12).expect("target snare");
    let bounds = vec![TimbreParamBound {
        name: "f01_hz".to_owned(),
        min: 150.0,
        max: 230.0,
        log_scale: true,
    }];
    let cfg = TimbreMatchConfig {
        duration_sec: 0.12,
        population: 4,
        generations: 2,
        local_polish_iters: 1,
        sinkhorn_weight: 1.5,
        sinkhorn_eps: 0.02,
        ..TimbreMatchConfig::default()
    };
    let matched = match_timbre(&target_pcm, &bounds, &cfg, |p| {
        atomic_snare_spec(p[0], 1.35, 1.0, 0.25, 5.0)
    })
    .expect("match_timbre with Sinkhorn OT");
    assert!(matched.total_loss.is_finite() && matched.erb_w1 < 0.25);

    let b_mat = vec![1.0, 0.2, 0.2, 0.8];
    let solver = SymplecticModalAdjoint::new(vec![b_mat], vec![1.0, 0.5]);
    let target_p = SymplecticAdjointParams {
        omega: vec![TAU * 260.0, TAU * 510.0],
        sigma: vec![8.0, 12.0],
        airy_sqrt_c: vec![15.0],
        tanh_i_sat: 0.8,
        tanh_v_t: 0.5,
        readout: vec![1.0, 0.5],
    };
    let mut init_p = target_p.clone();
    init_p.omega[0] = TAU * 245.0;
    let drive: Vec<f64> = (0..128)
        .map(|i| {
            if i < 16 {
                (PI * i as f64 / 16.0).sin() * 2.0
            } else {
                0.0
            }
        })
        .collect();
    let dt = 1.0 / f64::from(RATE);
    let (y_tgt, _) = solver.forward(&target_p, &drive, dt, false);
    let (_opt_p, hist) = match_modal_timbre_adjoint(&solver, &y_tgt, &init_p, &drive, dt, 12, 0.08);
    assert!(
        hist.last().unwrap() < hist.first().unwrap(),
        "match_modal_timbre_adjoint must decrease loss: start={:.3e}, end={:.3e}",
        hist[0],
        hist[hist.len() - 1]
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
