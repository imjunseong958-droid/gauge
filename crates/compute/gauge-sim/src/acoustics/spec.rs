//! Agent-friendly JSON-serializable 5-Atom Physical Graph IR ([`AtomicGraphSpec`]).

use serde::{Deserialize, Serialize};

use crate::acoustics::atoms::{Junction, Port, PortLawKind};
use crate::acoustics::compiler::AtomicNetwork;
use crate::acoustics::dec::DecCompileSpec;
use crate::acoustics::fdn::RmtDiffuseSpec;
use crate::acoustics::radiation::StereoMicArray;
use crate::acoustics::radiation_spr::BidirectionalRadiationSpec;

/// Serializable Kirchhoff port `(pos, neg)` (`0` = ground).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortSpec {
    pub pos: usize,
    #[serde(default)]
    pub neg: usize,
}

impl From<PortSpec> for Port {
    fn from(p: PortSpec) -> Self {
        Port {
            pos: p.pos,
            neg: p.neg,
        }
    }
}

/// Declarative Atom-1 [`crate::acoustics::Storage`] specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StorageSpec {
    Capacitive {
        port: PortSpec,
        c: f64,
        #[serde(default)]
        initial_e: f64,
    },
    Inductive {
        port: PortSpec,
        l: f64,
        #[serde(default)]
        initial_f: f64,
    },
}

/// Declarative Atom-2 [`crate::acoustics::WaveLine`] specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WaveLineSpec {
    Uniform {
        port_left: PortSpec,
        port_right: PortSpec,
        z0: f64,
        delay_samples: f64,
        loss_gain: f64,
        lp_alpha: f64,
    },
    Tapered {
        port_left: PortSpec,
        port_right: PortSpec,
        z_base: f64,
        areas: Vec<f64>,
        total_delay_samples: f64,
        loss_gain: f64,
        lp_alpha: f64,
        #[serde(default)]
        burgers: f64,
    },
}

/// Spatial port binding attaching a Kirchhoff [`PortSpec`] onto a DEC mesh vertex.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecPortBindingSpec {
    pub port: PortSpec,
    pub vertex: usize,
    #[serde(default = "default_one")]
    pub gain: f64,
    #[serde(default)]
    pub hf_rolloff: f64,
    #[serde(default)]
    pub rms_normalize: bool,
}

/// Geometry/modal source for an Atom-3 [`ModalFieldSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MeshSourceSpec {
    RawModes {
        freqs_hz: Vec<f64>,
        sigmas: Vec<f64>,
        ports: Vec<(PortSpec, Vec<f64>)>,
        readout: Vec<f64>,
    },
    CircularMembrane {
        f01_hz: f64,
        num_modes: usize,
        decay_base: f64,
        decay_hf: f64,
        #[serde(default)]
        lug_asymmetry: f64,
        #[serde(default)]
        qav_strength: f64,
        ports: Vec<(PortSpec, f64, f64)>,
        #[serde(default = "default_membrane_radius")]
        radius_m: f64,
        #[serde(default)]
        z_offset_m: f64,
        #[serde(default = "default_one")]
        normal_z: f64,
    },
    DecMesh {
        positions: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
        pinned: Vec<bool>,
        compile: DecCompileSpec,
        ports: Vec<DecPortBindingSpec>,
    },
    CymbalMesh {
        n_rad: usize,
        n_ang: usize,
        radius_m: f64,
        compile: DecCompileSpec,
        ports: Vec<DecPortBindingSpec>,
    },
    TwistedSculpture {
        nx: usize,
        ny: usize,
        compile: DecCompileSpec,
        ports: Vec<DecPortBindingSpec>,
    },
    RectangularPlate {
        nx: usize,
        ny: usize,
        width_m: f64,
        height_m: f64,
        clamp_edges: bool,
        compile: DecCompileSpec,
        ports: Vec<DecPortBindingSpec>,
    },
}

/// Declarative Track 6B physical-space Föppl–von Kármán pseudospectral Monge–Ampère QAV spec.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PseudospectralQavSpec {
    pub lx: f64,
    pub ly: f64,
    #[serde(default = "default_qav_grid")]
    pub grid_n: usize,
    #[serde(default = "default_qav_channels")]
    pub r_channels: usize,
    pub sqrt_c: f64,
}

/// Declarative Atom-3 [`crate::acoustics::ModalField`] specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModalFieldSpec {
    pub source: MeshSourceSpec,
    #[serde(default)]
    pub mics: Option<StereoMicArray>,
    #[serde(default)]
    pub rmt_tail: Option<RmtDiffuseSpec>,
    #[serde(default)]
    pub spr_radiation: Option<BidirectionalRadiationSpec>,
    #[serde(default)]
    pub pseudospectral_qav: Option<PseudospectralQavSpec>,
    #[serde(default)]
    pub initial_v: Vec<(usize, f64)>,
}

/// Declarative Atom-4 [`crate::acoustics::PortLaw`] specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PortLawSpec {
    LinearConductance {
        port: PortSpec,
        g: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    FlowSource {
        port: PortSpec,
        value: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    TanhJunction {
        port: PortSpec,
        i_sat: f64,
        v_t: f64,
        #[serde(default)]
        bias: f64,
        #[serde(default)]
        asym: f64,
        #[serde(default)]
        adaa: bool,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    JfetChannel {
        port: PortSpec,
        g_max: f64,
        ctrl: f64,
        #[serde(default)]
        asym: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    UnilateralContact {
        port: PortSpec,
        stiffness: f64,
        alpha: f64,
        #[serde(default)]
        beta: f64,
        gap: f64,
        #[serde(default)]
        disp: f64,
        #[serde(default)]
        drive_pos: f64,
        #[serde(default)]
        drive_vel: f64,
        #[serde(default)]
        rattle_gain: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    StribeckFriction {
        port: PortSpec,
        v_bow: f64,
        f_normal: f64,
        v_scale: f64,
        mu_static: f64,
        mu_dyn: f64,
        #[serde(default)]
        rosin_noise: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    BernoulliValve {
        port: PortSpec,
        p_supply: f64,
        p_close: f64,
        y_rest: f64,
        zeta: f64,
        #[serde(default)]
        turbulence: f64,
        #[serde(default)]
        y_mod: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    MagneticCore {
        port: PortSpec,
        l_unsat: f64,
        mu_ratio: f64,
        phi_sat: f64,
        k_pin: f64,
        c_rev: f64,
        g_loss: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    TriodeValve {
        port: PortSpec,
        g_plate: f64,
        v_sat: f64,
        #[serde(default)]
        asym: f64,
        #[serde(default = "default_one")]
        v_grid_knee: f64,
        #[serde(default)]
        g_grid: f64,
        #[serde(default)]
        adaa: bool,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    OptoCell {
        port: PortSpec,
        g_dark: f64,
        g_max: f64,
        v_thresh: f64,
        #[serde(default = "default_opto_gamma")]
        gamma: f64,
        #[serde(default = "default_opto_att")]
        tau_attack: f64,
        #[serde(default = "default_opto_fast")]
        tau_fast: f64,
        #[serde(default = "default_opto_slow")]
        tau_slow: f64,
        #[serde(default = "default_opto_mix")]
        slow_mix: f64,
        #[serde(default = "default_opto_sc")]
        sidechain_drive: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
}

/// Declarative Atom-5 [`crate::acoustics::Junction`] specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JunctionSpec {
    Transformer {
        a: PortSpec,
        b: PortSpec,
        ratio: f64,
    },
    Gyrator {
        a: PortSpec,
        b: PortSpec,
        g: f64,
    },
    OrthogonalScatter {
        endpoints: Vec<(usize, bool)>,
    },
}

/// Stereo output readout tap summing physical signals into the 48 kHz stereo output bus.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OutputTapSpec {
    ModalStereo {
        modal_id: usize,
        #[serde(default = "default_one")]
        gain_l: f64,
        #[serde(default = "default_one")]
        gain_r: f64,
    },
    ModalMono {
        modal_id: usize,
        gain_l: f64,
        gain_r: f64,
    },
    NodeEffort {
        node: usize,
        gain_l: f64,
        gain_r: f64,
    },
    WaveLineOut {
        waveline_id: usize,
        #[serde(default)]
        is_right: bool,
        gain_l: f64,
        gain_r: f64,
    },
}

/// Discrete time-stamped physical action applied at its exact sample index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AtomicEventSpec {
    Strike {
        time_sec: f64,
        storage_id: usize,
        velocity: f64,
        #[serde(default)]
        contact_id: Option<usize>,
        #[serde(default)]
        reset_disp: Option<f64>,
    },
    SetFlowSource {
        time_sec: f64,
        port_law_id: usize,
        value: f64,
    },
    SetStorageScale {
        time_sec: f64,
        storage_id: usize,
        scale: f64,
    },
    SetModalPitchRatio {
        time_sec: f64,
        modal_id: usize,
        ratio: f64,
    },
    SetBow {
        time_sec: f64,
        port_law_id: usize,
        v_bow: f64,
        f_normal: f64,
    },
    SetValve {
        time_sec: f64,
        port_law_id: usize,
        p_supply: f64,
        y_mod: f64,
    },
    SetJfetCtrl {
        time_sec: f64,
        port_law_id: usize,
        ctrl: f64,
    },
    SetGyrator {
        time_sec: f64,
        junction_id: usize,
        g: f64,
    },
    SetWaveLineDelay {
        time_sec: f64,
        waveline_id: usize,
        delay_samples: f64,
    },
    SetOptoSidechain {
        time_sec: f64,
        port_law_id: usize,
        sidechain_drive: f64,
    },
    /// Dynamically update cross-sectional areas of a tapered power-normalized [`WaveLine`]
    /// (e.g. Track 7B vocal-tract vowel morphing; strictly passive under orthogonal KL scattering).
    SetWaveLineAreas {
        time_sec: f64,
        waveline_id: usize,
        areas: Vec<f64>,
    },
}

impl AtomicEventSpec {
    pub fn time_sec(&self) -> f64 {
        match *self {
            Self::Strike { time_sec, .. }
            | Self::SetFlowSource { time_sec, .. }
            | Self::SetStorageScale { time_sec, .. }
            | Self::SetModalPitchRatio { time_sec, .. }
            | Self::SetBow { time_sec, .. }
            | Self::SetValve { time_sec, .. }
            | Self::SetJfetCtrl { time_sec, .. }
            | Self::SetGyrator { time_sec, .. }
            | Self::SetWaveLineDelay { time_sec, .. }
            | Self::SetOptoSidechain { time_sec, .. }
            | Self::SetWaveLineAreas { time_sec, .. } => time_sec,
        }
    }

    pub(crate) fn apply(&self, net: &mut AtomicNetwork) {
        match self {
            &Self::Strike {
                storage_id,
                velocity,
                contact_id,
                reset_disp,
                ..
            } => {
                if let Some(s) = net.storages.get_mut(storage_id) {
                    s.e_prev = velocity;
                }
                if let (Some(cid), Some(d)) = (contact_id, reset_disp)
                    && let Some(p) = net.port_laws.get_mut(cid)
                    && let PortLawKind::UnilateralContact { disp, .. } = &mut p.kind
                {
                    *disp = d;
                }
            }
            &Self::SetFlowSource {
                port_law_id, value, ..
            } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::FlowSource { value: v } = &mut p.kind
                {
                    *v = value;
                }
            }
            &Self::SetStorageScale {
                storage_id, scale, ..
            } => {
                if let Some(s) = net.storages.get_mut(storage_id) {
                    s.scale = scale;
                }
            }
            &Self::SetModalPitchRatio {
                modal_id, ratio, ..
            } => {
                if let Some(m) = net.modals.get_mut(modal_id) {
                    m.omega_scale = ratio.max(1e-4);
                }
            }
            &Self::SetBow {
                port_law_id,
                v_bow,
                f_normal,
                ..
            } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::StribeckFriction {
                        v_bow: vb,
                        f_normal: fnm,
                        ..
                    } = &mut p.kind
                {
                    *vb = v_bow;
                    *fnm = f_normal;
                }
            }
            &Self::SetValve {
                port_law_id,
                p_supply,
                y_mod,
                ..
            } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::BernoulliValve {
                        p_supply: ps,
                        y_mod: ym,
                        ..
                    } = &mut p.kind
                {
                    *ps = p_supply;
                    *ym = y_mod;
                }
            }
            &Self::SetJfetCtrl {
                port_law_id, ctrl, ..
            } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::JfetChannel { ctrl: c, .. } = &mut p.kind
                {
                    *c = ctrl;
                }
            }
            &Self::SetGyrator { junction_id, g, .. } => {
                if let Some(Junction::Gyrator { g: gv, .. }) = net.junctions.get_mut(junction_id) {
                    *gv = g;
                }
            }
            &Self::SetWaveLineDelay {
                waveline_id,
                delay_samples,
                ..
            } => {
                if let Some(w) = net.wavelines.get_mut(waveline_id) {
                    w.set_total_delay(delay_samples);
                }
            }
            &Self::SetOptoSidechain {
                port_law_id,
                sidechain_drive,
                ..
            } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::OptoCell {
                        sidechain_drive: sc,
                        ..
                    } = &mut p.kind
                {
                    *sc = sidechain_drive;
                }
            }
            Self::SetWaveLineAreas {
                waveline_id, areas, ..
            } => {
                if let Some(w) = net.wavelines.get_mut(*waveline_id) {
                    for (dst, &src) in w.areas.iter_mut().zip(areas.iter()) {
                        *dst = src.max(1e-6);
                    }
                }
            }
        }
    }
}

/// Continuous physical parameter target driven by an [`AtomicAutomationCurve`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "target", rename_all = "snake_case")]
pub enum AtomicAutomationTarget {
    FlowSource { port_law_id: usize },
    StorageScale { storage_id: usize },
    ModalPitchRatio { modal_id: usize },
    BowVelocity { port_law_id: usize },
    BowForce { port_law_id: usize },
    ValvePressure { port_law_id: usize },
    ValveOpening { port_law_id: usize },
    JfetCtrl { port_law_id: usize },
    GyratorG { junction_id: usize },
    WaveLineDelay { waveline_id: usize },
    OptoSidechain { port_law_id: usize },
}

/// Piecewise-linear continuous control trajectory `(time_sec, value)` sampled on Gauge's global
/// `CONTROL = 32` grid (strictly chunk-size invariant).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtomicAutomationCurve {
    pub target: AtomicAutomationTarget,
    pub points: Vec<(f64, f64)>,
}

impl AtomicAutomationCurve {
    pub(crate) fn eval(&self, t_sec: f64) -> Option<f64> {
        let pts = &self.points;
        if pts.is_empty() {
            return None;
        }
        if pts.len() == 1 || t_sec <= pts[0].0 {
            return Some(pts[0].1);
        }
        let last = pts[pts.len() - 1];
        if t_sec >= last.0 {
            return Some(last.1);
        }
        for win in pts.windows(2) {
            let (t0, v0) = win[0];
            let (t1, v1) = win[1];
            if t_sec >= t0 && t_sec <= t1 {
                let dt = (t1 - t0).max(1e-12);
                let frac = (t_sec - t0) / dt;
                return Some(v0 + frac * (v1 - v0));
            }
        }
        Some(last.1)
    }

    pub(crate) fn apply(&self, t_sec: f64, net: &mut AtomicNetwork) {
        let Some(val) = self.eval(t_sec) else {
            return;
        };
        match self.target {
            AtomicAutomationTarget::FlowSource { port_law_id } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::FlowSource { value } = &mut p.kind
                {
                    *value = val;
                }
            }
            AtomicAutomationTarget::StorageScale { storage_id } => {
                if let Some(s) = net.storages.get_mut(storage_id) {
                    s.scale = val;
                }
            }
            AtomicAutomationTarget::ModalPitchRatio { modal_id } => {
                if let Some(m) = net.modals.get_mut(modal_id) {
                    m.omega_scale = val.max(1e-4);
                }
            }
            AtomicAutomationTarget::BowVelocity { port_law_id } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::StribeckFriction { v_bow, .. } = &mut p.kind
                {
                    *v_bow = val;
                }
            }
            AtomicAutomationTarget::BowForce { port_law_id } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::StribeckFriction { f_normal, .. } = &mut p.kind
                {
                    *f_normal = val;
                }
            }
            AtomicAutomationTarget::ValvePressure { port_law_id } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::BernoulliValve { p_supply, .. } = &mut p.kind
                {
                    *p_supply = val;
                }
            }
            AtomicAutomationTarget::ValveOpening { port_law_id } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::BernoulliValve { y_mod, .. } = &mut p.kind
                {
                    *y_mod = val;
                }
            }
            AtomicAutomationTarget::JfetCtrl { port_law_id } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::JfetChannel { ctrl, .. } = &mut p.kind
                {
                    *ctrl = val;
                }
            }
            AtomicAutomationTarget::GyratorG { junction_id } => {
                if let Some(Junction::Gyrator { g, .. }) = net.junctions.get_mut(junction_id) {
                    *g = val;
                }
            }
            AtomicAutomationTarget::WaveLineDelay { waveline_id } => {
                if let Some(w) = net.wavelines.get_mut(waveline_id) {
                    w.set_total_delay(val);
                }
            }
            AtomicAutomationTarget::OptoSidechain { port_law_id } => {
                if let Some(p) = net.port_laws.get_mut(port_law_id)
                    && let PortLawKind::OptoCell {
                        sidechain_drive, ..
                    } = &mut p.kind
                {
                    *sidechain_drive = val;
                }
            }
        }
    }
}

/// Complete declarative 5-Atom physical sound graph specification (JSON-serializable).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtomicGraphSpec {
    pub num_nodes: usize,
    #[serde(default = "default_oversample")]
    pub oversample: usize,
    #[serde(default)]
    pub storages: Vec<StorageSpec>,
    #[serde(default)]
    pub wavelines: Vec<WaveLineSpec>,
    #[serde(default)]
    pub modals: Vec<ModalFieldSpec>,
    #[serde(default)]
    pub port_laws: Vec<PortLawSpec>,
    #[serde(default)]
    pub junctions: Vec<JunctionSpec>,
    #[serde(default)]
    pub outputs: Vec<OutputTapSpec>,
    #[serde(default)]
    pub events: Vec<AtomicEventSpec>,
    #[serde(default)]
    pub curves: Vec<AtomicAutomationCurve>,
    #[serde(default = "default_one")]
    pub output_gain: f64,
    #[serde(default)]
    pub soft_clip: bool,
}

fn default_one() -> f64 {
    1.0
}
fn default_seed() -> u64 {
    1
}
fn default_oversample() -> usize {
    1
}
fn default_membrane_radius() -> f64 {
    0.175
}
fn default_opto_gamma() -> f64 {
    1.45
}
fn default_opto_att() -> f64 {
    0.010
}
fn default_opto_fast() -> f64 {
    0.060
}
fn default_opto_slow() -> f64 {
    0.800
}
fn default_opto_mix() -> f64 {
    0.38
}
fn default_opto_sc() -> f64 {
    -1.0
}
fn default_qav_grid() -> usize {
    6
}
fn default_qav_channels() -> usize {
    16
}
