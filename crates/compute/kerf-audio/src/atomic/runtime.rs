//! Compiled executable 5-Atom graph ([`CompiledAtomicGraph`]) with bit-exact chunk-size
//! invariance and one-shot renderer ([`render_atomic_graph`]).

use std::f64::consts::TAU;

use crate::atomic::atoms::{Junction, Port, PortLaw, PortLawKind, Storage, TaperedSpec, WaveLine};
use crate::atomic::compiler::{AtomicNetwork, CompilerStats};
use crate::atomic::dec::{
    build_circular_membrane_modes, build_cymbal_mesh, build_rectangular_plate_mesh,
    build_twisted_sculpture_mesh, compile_dec_mesh_to_modal, CircularMembraneSpec, DecCompileSpec,
};
use crate::atomic::modal::ModalField;
use crate::atomic::radiation::{
    ModalRadiationProjection, RmtDiffuseSpec, RmtDiffuseTail, StereoMicArray,
};
use crate::atomic::spec::{
    AtomicAutomationCurve, AtomicEventSpec, AtomicGraphSpec, DecPortBindingSpec, JunctionSpec,
    MeshSourceSpec, OutputTapSpec, PortLawSpec, StorageSpec, WaveLineSpec,
};
use crate::synth::Oversampler4x;
use crate::{CHANNELS, CONTROL, RATE};

struct DecModalBuild<'a> {
    positions: &'a [[f64; 3]],
    triangles: &'a [[u32; 3]],
    pinned: &'a [bool],
    compile: DecCompileSpec,
    port_specs: &'a [DecPortBindingSpec],
    mics: Option<&'a StereoMicArray>,
    rmt_tail: Option<RmtDiffuseSpec>,
    sr: f64,
}

fn build_dec_modal(args: &DecModalBuild<'_>) -> Result<ModalField, String> {
    let DecModalBuild {
        positions,
        triangles,
        pinned,
        compile,
        port_specs,
        mics,
        rmt_tail,
        sr,
    } = *args;
    let data = compile_dec_mesh_to_modal(positions, triangles, pinned, compile)?;
    let k = data.omega.len();
    let n_verts = positions.len();
    let w0 = data.omega[0].max(1.0);

    let mut ports = Vec::with_capacity(port_specs.len());
    for pb in port_specs {
        let v = pb.vertex.min(n_verts.saturating_sub(1));
        let mut phi: Vec<f64> = (0..k).map(|m| data.mode_shapes[m][v]).collect();
        if pb.rms_normalize {
            let rms = (phi.iter().map(|x| x * x).sum::<f64>() / k.max(1) as f64)
                .sqrt()
                .max(1e-9);
            for x in &mut phi {
                *x /= rms;
            }
        }
        for (m, x) in phi.iter_mut().enumerate() {
            let ratio = data.omega[m] / w0;
            let roll = if pb.hf_rolloff > 0.0 {
                1.0 / (1.0 + pb.hf_rolloff * ratio * ratio)
            } else {
                1.0
            };
            *x *= pb.gain * roll;
        }
        ports.push((Port::from(pb.port), phi));
    }

    let mut readout = vec![0.0; k];
    let inv_area = 1.0 / data.areas.iter().sum::<f64>().max(1e-12);
    for m in 0..k {
        let mut s = 0.0;
        for v in 0..n_verts {
            s += data.areas[v] * inv_area * data.mode_shapes[m][v];
        }
        readout[m] = s;
    }
    let max_r = readout.iter().map(|x| x.abs()).fold(1e-9, f64::max);
    for rw in &mut readout {
        *rw /= max_r;
    }

    let mut modal = ModalField::new(data.omega.clone(), data.sigma, data.airy, ports, readout);
    if let Some(mic_arr) = mics {
        let proj = ModalRadiationProjection::compile(
            positions,
            &data.normals,
            &data.areas,
            &data.mode_shapes,
            &data.omega,
            mic_arr,
            sr,
        );
        modal = modal.with_radiation(proj);
    }
    if let Some(rmt_spec) = rmt_tail {
        modal = modal.with_rmt_tail(RmtDiffuseTail::new(rmt_spec, sr));
    }
    Ok(modal)
}

/// Compiled, bit-exact chunk-size-invariant executable 5-Atom graph.
#[derive(Clone, Debug)]
pub struct CompiledAtomicGraph {
    pub net: AtomicNetwork,
    outputs: Vec<OutputTapSpec>,
    sorted_events: Vec<(u64, AtomicEventSpec)>,
    next_event: usize,
    curves: Vec<AtomicAutomationCurve>,
    output_gain: f64,
    soft_clip: bool,
    sample_idx: u64,
    dec_l: Oversampler4x,
    dec_r: Oversampler4x,
    dec_8x_l: Oversampler4x,
    dec_8x_r: Oversampler4x,
    up_in: Oversampler4x,
    up_8x_in: Oversampler4x,
}

impl CompiledAtomicGraph {
    pub fn compile(spec: &AtomicGraphSpec) -> Result<Self, String> {
        let sr = f64::from(RATE);
        let mut net = AtomicNetwork::new(spec.num_nodes.max(1), spec.oversample.max(1));

        for st in &spec.storages {
            match *st {
                StorageSpec::Capacitive { port, c, initial_e } => {
                    let mut s = Storage::capacitive(port.into(), c);
                    s.e_prev = initial_e;
                    net.add_storage(s);
                }
                StorageSpec::Inductive { port, l, initial_f } => {
                    let mut s = Storage::inductive(port.into(), l);
                    s.f_prev = initial_f;
                    net.add_storage(s);
                }
            }
        }

        for wl in &spec.wavelines {
            match wl {
                WaveLineSpec::Uniform {
                    port_left,
                    port_right,
                    z0,
                    delay_samples,
                    loss_gain,
                    lp_alpha,
                } => {
                    net.add_waveline(WaveLine::uniform(
                        (*port_left).into(),
                        (*port_right).into(),
                        *z0,
                        *delay_samples,
                        *loss_gain,
                        *lp_alpha,
                    ));
                }
                WaveLineSpec::Tapered {
                    port_left,
                    port_right,
                    z_base,
                    areas,
                    total_delay_samples,
                    loss_gain,
                    lp_alpha,
                    burgers,
                } => {
                    net.add_waveline(WaveLine::tapered(
                        (*port_left).into(),
                        (*port_right).into(),
                        TaperedSpec {
                            z_base: *z_base,
                            areas: areas.clone(),
                            total_delay_samples: *total_delay_samples,
                            loss_gain: *loss_gain,
                            lp_alpha: *lp_alpha,
                            burgers: *burgers,
                        },
                    ));
                }
            }
        }

        for ms in &spec.modals {
            let mut modal = match &ms.source {
                MeshSourceSpec::RawModes {
                    freqs_hz,
                    sigmas,
                    ports,
                    readout,
                } => {
                    let omega: Vec<f64> = freqs_hz.iter().map(|&f| TAU * f).collect();
                    let p_vec: Vec<(Port, Vec<f64>)> = ports
                        .iter()
                        .map(|(p, phi)| (Port::from(*p), phi.clone()))
                        .collect();
                    let mut m =
                        ModalField::new(omega, sigmas.clone(), Vec::new(), p_vec, readout.clone());
                    if let Some(rmt_spec) = ms.rmt_tail {
                        m = m.with_rmt_tail(RmtDiffuseTail::new(rmt_spec, sr));
                    }
                    m
                }
                MeshSourceSpec::CircularMembrane {
                    f01_hz,
                    num_modes,
                    decay_base,
                    decay_hf,
                    lug_asymmetry,
                    qav_strength,
                    ports,
                    radius_m,
                    z_offset_m,
                    normal_z,
                } => {
                    let coords: Vec<(f64, f64)> = ports.iter().map(|&(_, r, th)| (r, th)).collect();
                    let cm = build_circular_membrane_modes(
                        CircularMembraneSpec {
                            f01_hz: *f01_hz,
                            num_modes: *num_modes,
                            decay_base: *decay_base,
                            decay_hf: *decay_hf,
                            lug_asymmetry: *lug_asymmetry,
                            qav_strength: *qav_strength,
                            radius_m: *radius_m,
                            z_offset_m: *z_offset_m,
                            normal_z: *normal_z,
                        },
                        &coords,
                    );
                    let p_vec: Vec<(Port, Vec<f64>)> = ports
                        .iter()
                        .enumerate()
                        .map(|(i, &(p, _, _))| (Port::from(p), cm.port_phis[i].clone()))
                        .collect();
                    let mut m =
                        ModalField::new(cm.omega.clone(), cm.sigma, cm.airy, p_vec, cm.readout);
                    if let Some(mic_arr) = &ms.mics {
                        let proj = ModalRadiationProjection::compile(
                            &cm.surface_pos,
                            &cm.surface_normals,
                            &cm.surface_areas,
                            &cm.surface_modes,
                            &cm.omega,
                            mic_arr,
                            sr,
                        );
                        m = m.with_radiation(proj);
                    }
                    if let Some(rmt_spec) = ms.rmt_tail {
                        m = m.with_rmt_tail(RmtDiffuseTail::new(rmt_spec, sr));
                    }
                    m
                }
                MeshSourceSpec::DecMesh {
                    positions,
                    triangles,
                    pinned,
                    compile,
                    ports,
                } => build_dec_modal(&DecModalBuild {
                    positions,
                    triangles,
                    pinned,
                    compile: *compile,
                    port_specs: ports,
                    mics: ms.mics.as_ref(),
                    rmt_tail: ms.rmt_tail,
                    sr,
                })?,
                MeshSourceSpec::CymbalMesh {
                    n_rad,
                    n_ang,
                    radius_m,
                    compile,
                    ports,
                } => {
                    let (pos, tris, pinned) = build_cymbal_mesh(*n_rad, *n_ang, *radius_m);
                    build_dec_modal(&DecModalBuild {
                        positions: &pos,
                        triangles: &tris,
                        pinned: &pinned,
                        compile: *compile,
                        port_specs: ports,
                        mics: ms.mics.as_ref(),
                        rmt_tail: ms.rmt_tail,
                        sr,
                    })?
                }
                MeshSourceSpec::TwistedSculpture {
                    nx,
                    ny,
                    compile,
                    ports,
                } => {
                    let (pos, tris, pinned) = build_twisted_sculpture_mesh(*nx, *ny);
                    build_dec_modal(&DecModalBuild {
                        positions: &pos,
                        triangles: &tris,
                        pinned: &pinned,
                        compile: *compile,
                        port_specs: ports,
                        mics: ms.mics.as_ref(),
                        rmt_tail: ms.rmt_tail,
                        sr,
                    })?
                }
                MeshSourceSpec::RectangularPlate {
                    nx,
                    ny,
                    width_m,
                    height_m,
                    clamp_edges,
                    compile,
                    ports,
                } => {
                    let (pos, tris, pinned) =
                        build_rectangular_plate_mesh(*nx, *ny, *width_m, *height_m, *clamp_edges);
                    build_dec_modal(&DecModalBuild {
                        positions: &pos,
                        triangles: &tris,
                        pinned: &pinned,
                        compile: *compile,
                        port_specs: ports,
                        mics: ms.mics.as_ref(),
                        rmt_tail: ms.rmt_tail,
                        sr,
                    })?
                }
            };
            for &(mi, v0) in &ms.initial_v {
                if mi < modal.v.len() {
                    modal.v[mi] = v0;
                }
            }
            net.add_modal(modal);
        }

        for pl in &spec.port_laws {
            let (port, kind, seed) = match *pl {
                PortLawSpec::LinearConductance { port, g, seed } => {
                    (port, PortLawKind::LinearConductance { g }, seed)
                }
                PortLawSpec::FlowSource { port, value, seed } => {
                    (port, PortLawKind::FlowSource { value }, seed)
                }
                PortLawSpec::TanhJunction {
                    port,
                    i_sat,
                    v_t,
                    bias,
                    asym,
                    seed,
                } => (
                    port,
                    PortLawKind::TanhJunction {
                        i_sat,
                        v_t,
                        bias,
                        asym,
                    },
                    seed,
                ),
                PortLawSpec::JfetChannel {
                    port,
                    g_max,
                    ctrl,
                    asym,
                    seed,
                } => (port, PortLawKind::JfetChannel { g_max, ctrl, asym }, seed),
                PortLawSpec::UnilateralContact {
                    port,
                    stiffness,
                    alpha,
                    beta,
                    gap,
                    disp,
                    drive_pos,
                    drive_vel,
                    rattle_gain,
                    seed,
                } => (
                    port,
                    PortLawKind::UnilateralContact {
                        stiffness,
                        alpha,
                        beta,
                        gap,
                        disp,
                        drive_pos,
                        drive_vel,
                        rattle_gain,
                    },
                    seed,
                ),
                PortLawSpec::StribeckFriction {
                    port,
                    v_bow,
                    f_normal,
                    v_scale,
                    mu_static,
                    mu_dyn,
                    rosin_noise,
                    seed,
                } => (
                    port,
                    PortLawKind::StribeckFriction {
                        v_bow,
                        f_normal,
                        v_scale,
                        mu_static,
                        mu_dyn,
                        rosin_noise,
                        thermal_state: 0.0,
                    },
                    seed,
                ),
                PortLawSpec::BernoulliValve {
                    port,
                    p_supply,
                    p_close,
                    y_rest,
                    zeta,
                    turbulence,
                    y_mod,
                    seed,
                } => (
                    port,
                    PortLawKind::BernoulliValve {
                        p_supply,
                        p_close,
                        y_rest,
                        zeta,
                        turbulence,
                        y_mod,
                    },
                    seed,
                ),
                PortLawSpec::MagneticCore {
                    port,
                    l_unsat,
                    mu_ratio,
                    phi_sat,
                    k_pin,
                    c_rev,
                    g_loss,
                    seed,
                } => (
                    port,
                    PortLawKind::MagneticCore {
                        l_unsat,
                        mu_ratio,
                        phi_sat,
                        k_pin,
                        c_rev,
                        g_loss,
                        flux: 0.0,
                        mag: 0.0,
                    },
                    seed,
                ),
                PortLawSpec::TriodeValve {
                    port,
                    g_plate,
                    v_sat,
                    asym,
                    v_grid_knee,
                    g_grid,
                    seed,
                } => (
                    port,
                    PortLawKind::TriodeValve {
                        g_plate,
                        v_sat,
                        asym,
                        v_grid_knee,
                        g_grid,
                    },
                    seed,
                ),
                PortLawSpec::OptoCell {
                    port,
                    g_dark,
                    g_max,
                    v_thresh,
                    gamma,
                    tau_attack,
                    tau_fast,
                    tau_slow,
                    slow_mix,
                    sidechain_drive,
                    seed,
                } => (
                    port,
                    PortLawKind::OptoCell {
                        g_dark,
                        g_max,
                        v_thresh,
                        gamma,
                        tau_attack,
                        tau_fast,
                        tau_slow,
                        slow_mix,
                        sidechain_drive,
                        env_fast: 0.0,
                        env_slow: 0.0,
                    },
                    seed,
                ),
            };
            net.add_port_law(PortLaw::new(port.into(), kind, seed));
        }

        for j in &spec.junctions {
            match j {
                JunctionSpec::Transformer { a, b, ratio } => {
                    net.add_junction(Junction::Transformer {
                        a: (*a).into(),
                        b: (*b).into(),
                        ratio: *ratio,
                    });
                }
                JunctionSpec::Gyrator { a, b, g } => {
                    net.add_junction(Junction::Gyrator {
                        a: (*a).into(),
                        b: (*b).into(),
                        g: *g,
                    });
                }
                JunctionSpec::OrthogonalScatter { endpoints } => {
                    net.add_junction(Junction::OrthogonalScatter {
                        endpoints: endpoints.clone(),
                    });
                }
            }
        }

        net.compile();

        let mut sorted_events: Vec<(u64, AtomicEventSpec)> = spec
            .events
            .iter()
            .map(|ev| {
                let t = ev.time_sec();
                ((t.max(0.0) * sr).round() as u64, ev.clone())
            })
            .collect();
        sorted_events.sort_by_key(|(s, _)| *s);

        let mut curves = spec.curves.clone();
        for c in &mut curves {
            c.points.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        Ok(Self {
            net,
            outputs: spec.outputs.clone(),
            sorted_events,
            next_event: 0,
            curves,
            output_gain: spec.output_gain,
            soft_clip: spec.soft_clip,
            sample_idx: 0,
            dec_l: Oversampler4x::new(),
            dec_r: Oversampler4x::new(),
            dec_8x_l: Oversampler4x::new(),
            dec_8x_r: Oversampler4x::new(),
            up_in: Oversampler4x::new(),
            up_8x_in: Oversampler4x::new(),
        })
    }

    pub fn compiler_stats(&self) -> &CompilerStats {
        self.net.compiler_stats()
    }

    #[inline]
    fn read_taps(&self) -> (f64, f64) {
        let mut l = 0.0;
        let mut r = 0.0;
        for tap in &self.outputs {
            match *tap {
                OutputTapSpec::ModalStereo {
                    modal_id,
                    gain_l,
                    gain_r,
                } => {
                    if let Some(&(ml, mr)) = self.net.last_modal_stereo.get(modal_id) {
                        l += ml * gain_l;
                        r += mr * gain_r;
                    }
                }
                OutputTapSpec::ModalMono {
                    modal_id,
                    gain_l,
                    gain_r,
                } => {
                    if let Some(&m) = self.net.last_modal_out.get(modal_id) {
                        l += m * gain_l;
                        r += m * gain_r;
                    }
                }
                OutputTapSpec::NodeEffort {
                    node,
                    gain_l,
                    gain_r,
                } => {
                    if let Some(&e) = self.net.last_efforts.get(node) {
                        l += e * gain_l;
                        r += e * gain_r;
                    }
                }
                OutputTapSpec::WaveLineOut {
                    waveline_id,
                    is_right,
                    gain_l,
                    gain_r,
                } => {
                    if let Some(w) = self.net.wavelines.get(waveline_id) {
                        let sig = if is_right {
                            w.b_right_out
                        } else {
                            w.b_left_out
                        };
                        l += sig * gain_l;
                        r += sig * gain_r;
                    }
                }
            }
        }
        (l, r)
    }

    #[inline]
    fn set_flow_val(&mut self, flow_id: usize, val: f64) {
        if let Some(p) = self.net.port_laws.get_mut(flow_id)
            && let PortLawKind::FlowSource { value } = &mut p.kind
        {
            *value = val;
        }
    }

    #[inline]
    fn step_and_decimate(&mut self, sr: f64, reamp_sample: Option<(usize, f64)>) -> (f64, f64) {
        let os = self.net.oversample;
        let dt = 1.0 / (sr * os as f64);
        match os {
            1 => {
                if let Some((fid, x)) = reamp_sample {
                    self.set_flow_val(fid, x);
                }
                self.net.step_sub(dt);
                self.read_taps()
            }
            2 => {
                let u = reamp_sample.map(|(fid, x)| (fid, self.up_in.upsample_2x(x)));
                if let Some((fid, s)) = u {
                    self.set_flow_val(fid, s[0]);
                }
                self.net.step_sub(dt);
                let (l0, r0) = self.read_taps();
                if let Some((fid, s)) = u {
                    self.set_flow_val(fid, s[1]);
                }
                self.net.step_sub(dt);
                let (l1, r1) = self.read_taps();
                (
                    self.dec_l.downsample_2x([l0, l1]),
                    self.dec_r.downsample_2x([r0, r1]),
                )
            }
            4 => {
                let u = reamp_sample.map(|(fid, x)| (fid, self.up_in.upsample_4x(x)));
                let mut sl = [0.0; 4];
                let mut sr_s = [0.0; 4];
                for i in 0..4 {
                    if let Some((fid, s)) = u {
                        self.set_flow_val(fid, s[i]);
                    }
                    self.net.step_sub(dt);
                    let (l, r) = self.read_taps();
                    sl[i] = l;
                    sr_s[i] = r;
                }
                (self.dec_l.downsample_4x(sl), self.dec_r.downsample_4x(sr_s))
            }
            8 => {
                let u4 = reamp_sample.map(|(fid, x)| (fid, self.up_in.upsample_4x(x)));
                let mut ml = [0.0; 4];
                let mut mr = [0.0; 4];
                for i in 0..4 {
                    let u2 = u4.map(|(fid, s4)| (fid, self.up_8x_in.upsample_2x(s4[i])));
                    if let Some((fid, s2)) = u2 {
                        self.set_flow_val(fid, s2[0]);
                    }
                    self.net.step_sub(dt);
                    let (l0, r0) = self.read_taps();
                    if let Some((fid, s2)) = u2 {
                        self.set_flow_val(fid, s2[1]);
                    }
                    self.net.step_sub(dt);
                    let (l1, r1) = self.read_taps();
                    ml[i] = self.dec_8x_l.downsample_2x([l0, l1]);
                    mr[i] = self.dec_8x_r.downsample_2x([r0, r1]);
                }
                (self.dec_l.downsample_4x(ml), self.dec_r.downsample_4x(mr))
            }
            _ => {
                if let Some((fid, x)) = reamp_sample {
                    self.set_flow_val(fid, x);
                }
                let mut sl = 0.0;
                let mut sr_s = 0.0;
                for _ in 0..os {
                    self.net.step_sub(dt);
                    let (l, r) = self.read_taps();
                    sl += l;
                    sr_s += r;
                }
                let inv = 1.0 / os as f64;
                (sl * inv, sr_s * inv)
            }
        }
    }

    /// Render `frames` interleaved stereo samples into `out_stereo` (`len >= frames * 2`).
    /// Strictly **bit-exact chunk-size invariant** regardless of how `frames` is partitioned.
    pub fn render_block(&mut self, frames: usize, out_stereo: &mut [f32]) {
        self.render_block_internal(frames, None, out_stereo);
    }

    /// Re-amp a live/recorded mono audio buffer (`input_mono`, length >= `frames`) directly into
    /// `flow_source_id` (Atom-4 `FlowSource`) of the 5-atom physical network, writing 48 kHz
    /// stereo output into `out_stereo`.
    pub fn render_block_reamp(
        &mut self,
        input_mono: &[f64],
        flow_source_id: usize,
        input_gain: f64,
        out_stereo: &mut [f32],
    ) {
        let frames = input_mono.len().min(out_stereo.len() / CHANNELS);
        self.render_block_internal(
            frames,
            Some((input_mono, flow_source_id, input_gain)),
            out_stereo,
        );
    }

    fn render_block_internal(
        &mut self,
        frames: usize,
        reamp: Option<(&[f64], usize, f64)>,
        out_stereo: &mut [f32],
    ) {
        let sr = f64::from(RATE);
        let ctrl_step = CONTROL as u64;
        for f in 0..frames {
            let s = self.sample_idx;
            if !self.curves.is_empty() && s.is_multiple_of(ctrl_step) {
                let t = s as f64 / sr;
                for curve in &self.curves {
                    curve.apply(t, &mut self.net);
                }
            }
            while self.next_event < self.sorted_events.len()
                && self.sorted_events[self.next_event].0 <= s
            {
                self.sorted_events[self.next_event].1.apply(&mut self.net);
                self.next_event += 1;
            }
            let reamp_sample = reamp.map(|(buf, flow_id, gain)| (flow_id, buf[f] * gain));
            let (mut l, mut r) = self.step_and_decimate(sr, reamp_sample);
            l *= self.output_gain;
            r *= self.output_gain;
            if self.soft_clip {
                l = l.tanh();
                r = r.tanh();
            }
            out_stereo[f * CHANNELS] = l as f32;
            out_stereo[f * CHANNELS + 1] = r as f32;
            self.sample_idx += 1;
        }
    }
}

/// Compile and render a declarative [`AtomicGraphSpec`] to interleaved 48 kHz stereo PCM (`f32`).
pub fn render_atomic_graph(spec: &AtomicGraphSpec, duration_sec: f64) -> Result<Vec<f32>, String> {
    let mut compiled = CompiledAtomicGraph::compile(spec)?;
    let frames = ((duration_sec.clamp(0.01, 600.0)) * f64::from(RATE)).round() as usize;
    let mut out = vec![0.0f32; frames * CHANNELS];
    compiled.render_block(frames, &mut out);
    Ok(out)
}
