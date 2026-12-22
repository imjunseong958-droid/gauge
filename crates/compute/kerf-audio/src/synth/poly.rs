//! Polyphonic V1 Sound Physics Synthesizer & Analog Aliveness Runtime (per-voice component
//! spread, Gillespie OU thermal drift, residual-charge envelopes, shared power-rail sag, and
//! passive Kirchhoff sympathetic soundboard bridge).

use std::f64::consts::{PI, TAU};

use crate::{CHANNELS, CONTROL, RATE};

use super::circuit::{AnalogFilter, BbdChorus, HallFdnReverb, TapeHysteresis};
use super::continuous::{BowedStringVoice, ReedBoreVoice};
use super::dsp::{
    Adaa2Shaper, AnalogAdsr, OnePoleTpt, OscWaveform, OuDrift, PinkNoise, PolyBlepOsc, Rng,
    ShaperKind,
};
use super::modal::{BodyResonator, UnisonStringVoice};
use super::percussion::PercussionKit;
use super::score::{
    AnalogAliveness, AnalogVoiceSpec, GestureCurve, Score, ScoreNote, SynthPatch, TempoMap,
    VoiceEngineSpec,
};
use super::voice::Voices;

/// Internal per-voice analog slot state (preserves capacitor charges, tolerances, and thermal drift
/// across note retriggers just like real physical voice cards).
struct AnalogVoiceSlot {
    osc1: PolyBlepOsc,
    osc2: PolyBlepOsc,
    sub: PolyBlepOsc,
    filter: AnalogFilter,
    shaper: Option<Adaa2Shaper>,
    amp_env: AnalogAdsr,
    filt_env: AnalogAdsr,
    fm_env_val: f64,
    pwm_phase: f64,
    vib_phase: f64,
    pink: PinkNoise,
    rng: Rng,
    drift_pitch: OuDrift,
    drift_cutoff: OuDrift,
    /// Static hardware component tolerances (seeded once per voice card).
    tol_pitch_ratio: f64,
    tol_cutoff_mul: f64,
    tol_res_offset: f64,
    pan_l: f64,
    pan_r: f64,
    /// Active note parameters.
    freq_hz: f64,
    target_freq_hz: f64,
    glide_coeff: f64,
    velocity: f64,
    brightness: f64,
    vib_rate: f64,
    vib_depth_cents: f64,
    vib_delay: f64,
    note_age_sec: f64,
    note_dur_sec: f64,
    expression: GestureCurve,
    active_note_id: Option<usize>,
    last_trigger_sample: usize,
    cached_drift_p: f64,
    cached_drift_c: f64,
}

impl AnalogVoiceSlot {
    fn new(
        slot_idx: usize,
        poly: usize,
        spec: &AnalogVoiceSpec,
        alive: &AnalogAliveness,
        sample_rate: f64,
        seed: u64,
    ) -> Self {
        let slot_seed =
            seed.wrapping_add((slot_idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
        let mut rng = Rng::new(slot_seed);
        let sp = alive.component_spread.clamp(0.0, 0.12);
        let tol_pitch_ratio = 2.0_f64.powf((rng.normal() * sp * 180.0) / 1200.0);
        let tol_cutoff_mul = (1.0 + rng.normal() * sp * 1.4).clamp(0.82, 1.22);
        let tol_res_offset = (rng.normal() * sp * 0.45).clamp(-0.04, 0.04);
        let env_mul = (1.0 + rng.normal() * sp * 1.1).clamp(0.85, 1.18);

        // Balanced stereo spread across voice cards (like OB-Xa / Prophet voice pan trimpots).
        let pan = if poly <= 1 {
            0.0
        } else {
            let norm = (slot_idx as f64) / ((poly - 1) as f64) * 2.0 - 1.0;
            norm * alive.stereo_spread.clamp(0.0, 1.0) * 0.72
        };
        let angle = 0.25 * PI * (pan + 1.0);
        let (pan_r, pan_l) = angle.sin_cos();

        let ctrl_dt = (CONTROL as f64) / sample_rate;
        let drift_sigma = alive.thermal_drift.clamp(0.0, 0.08);
        let drift_pitch = OuDrift::new(0.42, drift_sigma, ctrl_dt, slot_seed ^ 0x1111);
        let drift_cutoff = OuDrift::new(0.28, drift_sigma * 2.2, ctrl_dt, slot_seed ^ 0x2222);

        Self {
            // Free-running analog oscillators start at staggered random phases!
            osc1: PolyBlepOsc::new(rng.uniform()),
            osc2: PolyBlepOsc::new(rng.uniform()),
            sub: PolyBlepOsc::new(rng.uniform()),
            filter: AnalogFilter::new(spec.filter_kind, sample_rate),
            shaper: spec.shaper.map(|k| Adaa2Shaper::new(k, 4.0 * sample_rate)),
            amp_env: AnalogAdsr::new(
                spec.amp_adsr[0] * env_mul,
                spec.amp_adsr[1] * env_mul,
                spec.amp_adsr[2],
                spec.amp_adsr[3] * env_mul,
            ),
            filt_env: AnalogAdsr::new(
                spec.filt_adsr[0] * env_mul,
                spec.filt_adsr[1] * env_mul,
                spec.filt_adsr[2],
                spec.filt_adsr[3] * env_mul,
            ),
            fm_env_val: 0.0,
            pwm_phase: rng.uniform(),
            vib_phase: rng.uniform(),
            pink: PinkNoise::default(),
            rng,
            drift_pitch,
            drift_cutoff,
            tol_pitch_ratio,
            tol_cutoff_mul,
            tol_res_offset,
            pan_l,
            pan_r,
            freq_hz: 220.0,
            target_freq_hz: 220.0,
            glide_coeff: 1.0,
            velocity: 0.8,
            brightness: 0.5,
            vib_rate: 0.0,
            vib_depth_cents: 0.0,
            vib_delay: 0.25,
            note_age_sec: 0.0,
            note_dur_sec: 1.0,
            expression: GestureCurve::constant(1.0),
            active_note_id: None,
            last_trigger_sample: 0,
            cached_drift_p: 0.0,
            cached_drift_c: 0.0,
        }
    }

    fn trigger(
        &mut self,
        note_id: usize,
        note: &ScoreNote,
        dur_sec: f64,
        sample_idx: usize,
        sample_rate: f64,
    ) {
        let was_active = self.amp_env.is_active();
        if !was_active || note.glide_ms <= 0.5 {
            self.freq_hz = note.freq_hz;
        }
        self.target_freq_hz = note.freq_hz;
        self.glide_coeff = if note.glide_ms > 0.5 {
            1.0 - (-1.0 / (note.glide_ms * 0.001 * sample_rate)).exp()
        } else {
            1.0
        };
        self.velocity = note.velocity;
        self.brightness = note.brightness;
        self.vib_rate = note.vibrato[0];
        self.vib_depth_cents = note.vibrato[1];
        self.vib_delay = note.vibrato[2];
        self.note_age_sec = 0.0;
        self.note_dur_sec = dur_sec.max(0.02);
        self.expression = note.expression.clone();
        self.active_note_id = Some(note_id);
        self.last_trigger_sample = sample_idx;
        self.amp_env.trigger();
        self.filt_env.trigger();
        self.fm_env_val = 1.0;
    }

    fn release(&mut self) {
        self.amp_env.release();
        self.filt_env.release();
        self.active_note_id = None;
    }

    fn step_control(&mut self) {
        self.cached_drift_p = self.drift_pitch.step();
        self.cached_drift_c = self.drift_cutoff.step();
    }

    #[inline]
    fn step_sample(
        &mut self,
        spec: &AnalogVoiceSpec,
        rail_voltage: f64,
        macro_bright: f64,
        sample_rate: f64,
        inv_sr: f64,
    ) -> (f64, f64, f64) {
        if !self.amp_env.is_active() {
            return (0.0, 0.0, 0.0);
        }
        self.note_age_sec += inv_sr;
        self.freq_hz += (self.target_freq_hz - self.freq_hz) * self.glide_coeff;

        let amp = self.amp_env.step(inv_sr);
        let fenv = self.filt_env.step(inv_sr);
        if spec.tzfm_decay_sec > 1e-4 {
            self.fm_env_val *= (-inv_sr / spec.tzfm_decay_sec).exp();
        } else {
            self.fm_env_val = fenv;
        }

        // Delayed smooth vibrato + Gillespie OU thermal pitch drift + power-rail subtle sag.
        let mut vib_cents = 0.0;
        if self.vib_rate > 0.01 && self.vib_depth_cents > 0.01 {
            self.vib_phase = (self.vib_phase + self.vib_rate * inv_sr).fract();
            let ramp = ((self.note_age_sec - self.vib_delay) / 0.28).clamp(0.0, 1.0);
            vib_cents = self.vib_depth_cents * ramp * ramp * (TAU * self.vib_phase).sin();
        }
        let drift_cents = self.cached_drift_p * 140.0 + (1.0 - rail_voltage) * 6.0;
        let f1 =
            self.freq_hz * self.tol_pitch_ratio * 2.0_f64.powf((vib_cents + drift_cents) / 1200.0);
        let f2 = f1 * 2.0_f64.powf(spec.osc2_semitones / 12.0 + spec.osc2_detune_cents / 1200.0);

        self.pwm_phase = (self.pwm_phase + spec.pwm_rate_hz * inv_sr).fract();
        let pw =
            (spec.pulse_width + spec.pwm_depth * (TAU * self.pwm_phase).sin()).clamp(0.08, 0.92);

        let t_norm = (self.note_age_sec / self.note_dur_sec).clamp(0.0, 1.0);
        let expr = self.expression.sample(t_norm);
        let key_mul = (f1 / 261.63).powf(spec.key_track.clamp(0.0, 1.2));
        let vel_mul = 1.0 - spec.vel_to_cutoff * (1.0 - self.velocity);
        let bright_mul = (0.45 + 1.1 * self.brightness) * (0.55 + 0.9 * macro_bright);
        let cutoff = ((spec.cutoff_hz * key_mul * vel_mul * bright_mul
            + spec.filter_env_hz * fenv * (0.35 + 0.65 * self.velocity))
            * self.tol_cutoff_mul
            * (1.0 + self.cached_drift_c * 0.14)
            * rail_voltage
            * (0.4 + 0.6 * expr))
            .clamp(22.0, 0.42 * sample_rate);

        let res = (spec.resonance + self.tol_res_offset).clamp(0.0, 1.05);
        let inv_sr_os = 0.25 * inv_sr;
        let fm_gain = spec.tzfm_index * self.fm_env_val * self.velocity;
        let sync_ratio = f2 / f1.max(1.0);
        let shaper_drv = spec.shaper_drive.clamp(0.25, 8.0);
        let inv_shaper_comp = 1.0 / shaper_drv.powf(0.45);
        let osc1 = &mut self.osc1;
        let osc2 = &mut self.osc2;
        let sub = &mut self.sub;
        let pink = &mut self.pink;
        let rng = &mut self.rng;
        let shaper = &mut self.shaper;

        let sig = self.filter.process_4x_chain(
            || {
                let (o2_raw, _) = osc2.step(spec.osc2_wave, f2, inv_sr_os, pw, 0.0);
                let pm_rad = fm_gain * o2_raw;
                let (o1, wrapped) = osc1.step(spec.osc1_wave, f1, inv_sr_os, pw, pm_rad);
                if spec.hard_sync
                    && let Some(frac) = wrapped
                {
                    osc2.hard_sync(frac * sync_ratio);
                }
                let (sub_s, _) = sub.step(OscWaveform::Sine, 0.5 * f1, inv_sr_os, 0.5, 0.0);
                let noise = if spec.noise_level > 1e-5 {
                    pink.next(rng) * spec.noise_level
                } else {
                    0.0
                };
                (o1 + o2_raw * spec.osc2_mix + sub_s * spec.sub_level + noise) * 0.42
            },
            |u| {
                if let Some(sh) = shaper.as_mut() {
                    sh.process(u * shaper_drv) * inv_shaper_comp
                } else {
                    u
                }
            },
            cutoff,
            res,
            spec.filter_drive * rail_voltage,
            spec.filter_morph,
        );

        let out = sig * amp * (0.25 + 0.75 * self.velocity) * expr * spec.gain;
        (out * self.pan_l, out * self.pan_r, out.abs())
    }
}

/// Active acoustic string slot.
struct StringVoiceSlot {
    voice: UnisonStringVoice,
    pan_l: f64,
    pan_r: f64,
    active_note_id: Option<usize>,
    sustain_held: bool,
}

/// Scheduled sample-accurate event derived from a [`Score`].
#[derive(Clone, Debug)]
pub struct ScheduledScoreEvent {
    pub sample: usize,
    pub note_id: usize,
    pub is_on: bool,
    pub dur_sec: f64,
}

/// Unified stateful Sound Physics Synthesizer supporting chunk-invariant streaming & offline render.
pub struct SoundPhysicsSynth {
    patch: SynthPatch,
    sample_rate: f64,
    analog_slots: Vec<AnalogVoiceSlot>,
    string_slots: Vec<StringVoiceSlot>,
    string_body_l: Option<BodyResonator>,
    string_body_r: Option<BodyResonator>,
    reed_voice: Option<ReedBoreVoice>,
    bowed_voice: Option<BowedStringVoice>,
    kit: Option<PercussionKit>,
    voices: Option<Voices>,
    /// Shared polyphonic analog power-rail current tracker.
    rail_current: f64,
    chorus: Option<BbdChorus>,
    tape: Option<TapeHysteresis>,
    reverb: Option<HallFdnReverb>,
    bus_hp_l: OnePoleTpt,
    bus_hp_r: OnePoleTpt,
    bus_hp_g: Option<f64>,
    master_clip_l: Adaa2Shaper,
    master_clip_r: Adaa2Shaper,
    sample_cursor: usize,
    /// Monophonic continuous-gesture state for ReedBore / BowedString.
    mono_active: Option<(usize, ScoreNote, f64, f64)>,
    mono_vib_phase: f64,
}

impl SoundPhysicsSynth {
    pub fn new(patch: SynthPatch, sample_rate: f64) -> Self {
        let poly = patch.polyphony.clamp(1, 24);
        let mut analog_slots = Vec::new();
        let mut string_body_l = None;
        let mut string_body_r = None;
        let mut reed_voice = None;
        let mut bowed_voice = None;
        let mut kit = None;
        let mut voices = None;

        match &patch.engine {
            VoiceEngineSpec::Analog(spec) => {
                for i in 0..poly {
                    analog_slots.push(AnalogVoiceSlot::new(
                        i,
                        poly,
                        spec,
                        &patch.aliveness,
                        sample_rate,
                        patch.seed,
                    ));
                }
            }
            VoiceEngineSpec::StiffString { body, .. } => {
                string_body_l = Some(BodyResonator::from_profile(*body, sample_rate));
                string_body_r = Some(BodyResonator::from_profile(*body, sample_rate));
            }
            VoiceEngineSpec::ReedBore(cfg) => {
                reed_voice = Some(ReedBoreVoice::new(220.0, *cfg, sample_rate, patch.seed));
            }
            VoiceEngineSpec::BowedString(cfg) => {
                bowed_voice = Some(BowedStringVoice::new(220.0, *cfg, sample_rate, patch.seed));
            }
            VoiceEngineSpec::Voice(cfg) => {
                let spread = patch.aliveness.stereo_spread;
                voices = Some(Voices::new(cfg, poly, spread, sample_rate, patch.seed));
            }
            VoiceEngineSpec::Percussion { pieces } => {
                let spread = patch.aliveness.component_spread;
                kit = Some(PercussionKit::new(pieces, spread, sample_rate, patch.seed));
            }
        }

        let chorus = patch
            .bus_fx
            .chorus
            .map(|[r, d, m]| BbdChorus::new(sample_rate, r, d, m));
        let tape = patch
            .bus_fx
            .tape
            .map(|[drv, sat, w, fl]| TapeHysteresis::new(sample_rate, drv, sat, w, fl, patch.seed));
        let reverb = patch
            .bus_fx
            .hall_reverb
            .map(|[rt, damp, pre, md, m]| HallFdnReverb::new(sample_rate, rt, damp, pre, md, m));
        let bus_hp_g = if patch.bus_fx.bus_hp_hz > 1.0 {
            Some(OnePoleTpt::lp_coeff(patch.bus_fx.bus_hp_hz, sample_rate))
        } else {
            None
        };

        Self {
            patch,
            sample_rate,
            analog_slots,
            string_slots: Vec::with_capacity(poly),
            string_body_l,
            string_body_r,
            reed_voice,
            bowed_voice,
            kit,
            voices,
            rail_current: 0.0,
            chorus,
            tape,
            reverb,
            bus_hp_l: OnePoleTpt::default(),
            bus_hp_r: OnePoleTpt::default(),
            bus_hp_g,
            master_clip_l: Adaa2Shaper::new(ShaperKind::SoftClip, sample_rate),
            master_clip_r: Adaa2Shaper::new(ShaperKind::SoftClip, sample_rate),
            sample_cursor: 0,
            mono_active: None,
            mono_vib_phase: 0.0,
        }
    }

    fn note_on(&mut self, note_id: usize, note: &ScoreNote, dur_sec: f64) {
        let sr = self.sample_rate;
        match &self.patch.engine {
            VoiceEngineSpec::Analog(_) => {
                // Prefer an idle voice card; otherwise steal the oldest triggered card.
                let slot_idx = self
                    .analog_slots
                    .iter()
                    .position(|s| !s.amp_env.is_active())
                    .unwrap_or_else(|| {
                        self.analog_slots
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, s)| s.last_trigger_sample)
                            .map_or(0, |(i, _)| i)
                    });
                self.analog_slots[slot_idx].trigger(note_id, note, dur_sec, self.sample_cursor, sr);
            }
            VoiceEngineSpec::StiffString { config, .. } => {
                let poly = self.patch.polyphony.clamp(1, 24);
                if self.string_slots.len() >= poly {
                    self.string_slots.remove(0);
                }
                let voice_seed = self
                    .patch
                    .seed
                    .wrapping_add((note_id as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407));
                let mut voice = UnisonStringVoice::new(note.freq_hz, config, sr, voice_seed);
                voice.strike(note.velocity, note.brightness);
                // Natural piano/guitar stereo keyboard imaging: lows left-of-center, highs right.
                let midi_est = 69.0 + 12.0 * (note.freq_hz / 440.0).log2();
                let pan = ((midi_est - 60.0) / 34.0).clamp(-1.0, 1.0)
                    * self.patch.aliveness.stereo_spread.clamp(0.0, 1.0)
                    * 0.58;
                let angle = 0.25 * PI * (pan + 1.0);
                let (pan_r, pan_l) = angle.sin_cos();
                self.string_slots.push(StringVoiceSlot {
                    voice,
                    pan_l,
                    pan_r,
                    active_note_id: Some(note_id),
                    sustain_held: note.sustain_pedal,
                });
            }
            VoiceEngineSpec::ReedBore(_) | VoiceEngineSpec::BowedString(_) => {
                self.mono_active = Some((note_id, note.clone(), 0.0, dur_sec.max(0.02)));
            }
            VoiceEngineSpec::Voice(_) => {
                if let Some(voices) = &mut self.voices {
                    voices.start(note_id, note, dur_sec);
                }
            }
            VoiceEngineSpec::Percussion { .. } => {
                if let Some(kit) = &mut self.kit {
                    kit.strike(note_id, note);
                }
            }
        }
    }

    fn note_off(&mut self, note_id: usize) {
        match &self.patch.engine {
            VoiceEngineSpec::Analog(_) => {
                for s in &mut self.analog_slots {
                    if s.active_note_id == Some(note_id) {
                        s.release();
                    }
                }
            }
            VoiceEngineSpec::StiffString { .. } => {
                for s in &mut self.string_slots {
                    if s.active_note_id == Some(note_id) {
                        s.active_note_id = None;
                        if !s.sustain_held {
                            s.voice.set_damper(true);
                        }
                    }
                }
            }
            VoiceEngineSpec::ReedBore(_) | VoiceEngineSpec::BowedString(_) => {
                if let Some((active_id, _, _, _)) = &self.mono_active
                    && *active_id == note_id
                {
                    self.mono_active = None;
                }
            }
            VoiceEngineSpec::Voice(_) => {
                if let Some(voices) = &mut self.voices {
                    voices.stop(note_id);
                }
            }
            // A struck body rings on after the stick has left.
            VoiceEngineSpec::Percussion { .. } => {}
        }
    }

    /// Render a contiguous chunk of `frames` stereo samples (`out.len() == frames * 2`),
    /// processing any score events scheduled inside `[self.sample_cursor, self.sample_cursor + frames)`.
    pub fn render_block(
        &mut self,
        score: &Score,
        events: &[ScheduledScoreEvent],
        ev_cursor: &mut usize,
        total_samples: usize,
        out: &mut [f32],
    ) {
        let frames = out.len() / CHANNELS;
        let sr = self.sample_rate;
        let inv_sr = 1.0 / sr;
        let rail_tau = 1.0 - (-inv_sr / 0.022).exp();
        let sag_strength = self.patch.aliveness.rail_sag.clamp(0.0, 0.6);

        for f in 0..frames {
            let cur = self.sample_cursor;
            while *ev_cursor < events.len() && events[*ev_cursor].sample <= cur {
                let ev = &events[*ev_cursor];
                if ev.is_on {
                    self.note_on(ev.note_id, &score.notes[ev.note_id], ev.dur_sec);
                } else {
                    self.note_off(ev.note_id);
                }
                *ev_cursor += 1;
            }

            if cur.is_multiple_of(CONTROL as usize) {
                for s in &mut self.analog_slots {
                    s.step_control();
                }
            }

            let macro_t = (cur as f64 / total_samples.max(1) as f64).clamp(0.0, 1.0);
            let macro_bright = score
                .macro_brightness
                .as_ref()
                .map_or(0.5, |c| c.sample(macro_t));

            let (mut l, mut r) = (0.0, 0.0);

            match &self.patch.engine {
                VoiceEngineSpec::Analog(spec) => {
                    let rail_v = 1.0 / (1.0 + sag_strength * self.rail_current);
                    let mut draw = 0.0;
                    for slot in &mut self.analog_slots {
                        let (vl, vr, amp_draw) =
                            slot.step_sample(spec, rail_v, macro_bright, sr, inv_sr);
                        l += vl;
                        r += vr;
                        draw += amp_draw;
                    }
                    self.rail_current += (draw - self.rail_current) * rail_tau;
                }
                VoiceEngineSpec::StiffString { .. } => {
                    let mut sum_v = 0.0;
                    let mut total_strings = 0usize;
                    for slot in &self.string_slots {
                        sum_v += slot.voice.bridge_velocity_sum();
                        total_strings += slot.voice.string_count();
                    }
                    // Strictly passive Kirchhoff soundboard bridge node (radiation load alpha_0 = 2.0):
                    // sum_s v_s * R_b * (v_B - v_s) = -R_0 * v_B^2 - R_b * sum_s (v_s - v_B)^2 <= 0.
                    let v_bridge = sum_v / (2.0 + total_strings as f64);
                    for slot in &mut self.string_slots {
                        let (y, _) = slot.voice.step(v_bridge);
                        l += y * slot.pan_l;
                        r += y * slot.pan_r;
                    }
                    if cur.is_multiple_of(256) {
                        self.string_slots.retain(|s| s.voice.is_audible());
                    }
                    if let (Some(bl), Some(br)) = (&mut self.string_body_l, &mut self.string_body_r)
                    {
                        l = bl.process(l);
                        r = br.process(r);
                    }
                }
                VoiceEngineSpec::ReedBore(_) => {
                    if let Some(reed) = &mut self.reed_voice {
                        let (freq, breath, bright) = if let Some((_, n, age, dur)) =
                            &mut self.mono_active
                        {
                            *age += inv_sr;
                            let t_norm = (*age / *dur).clamp(0.0, 1.0);
                            let expr = n.expression.sample(t_norm);
                            let mut vib_c = 0.0;
                            if n.vibrato[0] > 0.01 && n.vibrato[1] > 0.01 {
                                self.mono_vib_phase =
                                    (self.mono_vib_phase + n.vibrato[0] * inv_sr).fract();
                                let ramp = ((*age - n.vibrato[2]) / 0.25).clamp(0.0, 1.0);
                                vib_c =
                                    n.vibrato[1] * ramp * ramp * (TAU * self.mono_vib_phase).sin();
                            }
                            let f_cur = n.freq_hz * 2.0_f64.powf(vib_c / 1200.0);
                            (
                                f_cur,
                                (0.28 + 0.72 * n.velocity) * expr,
                                (n.brightness * 0.65 + macro_bright * 0.35).clamp(0.0, 1.0),
                            )
                        } else {
                            (220.0, 0.0, 0.4)
                        };
                        let y = reed.step(freq, breath, bright);
                        l = y * 0.92;
                        r = y * 0.92;
                    }
                }
                VoiceEngineSpec::BowedString(_) => {
                    if let Some(bowed) = &mut self.bowed_voice {
                        let (freq, bvel, bforce) = if let Some((_, n, age, dur)) =
                            &mut self.mono_active
                        {
                            *age += inv_sr;
                            let t_norm = (*age / *dur).clamp(0.0, 1.0);
                            let expr = n.expression.sample(t_norm);
                            let mut vib_c = 0.0;
                            if n.vibrato[0] > 0.01 && n.vibrato[1] > 0.01 {
                                self.mono_vib_phase =
                                    (self.mono_vib_phase + n.vibrato[0] * inv_sr).fract();
                                let ramp = ((*age - n.vibrato[2]) / 0.22).clamp(0.0, 1.0);
                                vib_c =
                                    n.vibrato[1] * ramp * ramp * (TAU * self.mono_vib_phase).sin();
                            }
                            let f_cur = n.freq_hz * 2.0_f64.powf(vib_c / 1200.0);
                            (
                                f_cur,
                                (0.35 + 0.65 * n.velocity) * expr,
                                (0.35 + 0.65 * n.brightness) * (0.4 + 0.6 * expr),
                            )
                        } else {
                            (220.0, 0.0, 0.0)
                        };
                        let y = bowed.step(freq, bvel, bforce);
                        l = y;
                        r = y;
                    }
                }
                VoiceEngineSpec::Voice(_) => {
                    if let Some(voices) = &mut self.voices {
                        (l, r) = voices.step();
                    }
                }
                VoiceEngineSpec::Percussion { .. } => {
                    if let Some(kit) = &mut self.kit {
                        (l, r) = kit.step();
                    }
                }
            }

            // Bus DC / sub-rumble cleanup + analog coloration chain.
            if let Some(hp_g) = self.bus_hp_g {
                l = self.bus_hp_l.process_hp_g(l, hp_g);
                r = self.bus_hp_r.process_hp_g(r, hp_g);
            }
            if let Some(ch) = &mut self.chorus {
                (l, r) = ch.process_stereo(l, r);
            }
            if let Some(tape) = &mut self.tape {
                (l, r) = tape.process_stereo(l, r);
            }
            if let Some(rev) = &mut self.reverb {
                (l, r) = rev.process_stereo(l, r);
            }

            let g = self.patch.bus_fx.output_gain;
            let out_l = self.master_clip_l.process(l * g);
            let out_r = self.master_clip_r.process(r * g);

            out[f * CHANNELS] += out_l as f32;
            out[f * CHANNELS + 1] += out_r as f32;
            self.sample_cursor += 1;
        }
    }
}

pub fn compile_score_events(score: &Score, sample_rate: f64) -> (Vec<ScheduledScoreEvent>, usize) {
    let pts = score.tempo_map.normalized();
    let mut events = Vec::with_capacity(score.notes.len() * 2);
    let mut max_end_sample = 0usize;

    for (note_id, note) in score.notes.iter().enumerate() {
        let t_on = (TempoMap::beat_to_seconds_normalized(&pts, note.beat) + note.micro_ms * 0.001)
            .max(0.0);
        let t_off = (TempoMap::beat_to_seconds_normalized(&pts, note.beat + note.duration_beats)
            + note.micro_ms * 0.001)
            .max(t_on + 0.005);
        let s_on = (t_on * sample_rate).round() as usize;
        let s_off = (t_off * sample_rate).round().max((s_on + 1) as f64) as usize;
        let dur_sec = t_off - t_on;
        max_end_sample = max_end_sample.max(s_off);
        events.push(ScheduledScoreEvent {
            sample: s_on,
            note_id,
            is_on: true,
            dur_sec,
        });
        events.push(ScheduledScoreEvent {
            sample: s_off,
            note_id,
            is_on: false,
            dur_sec,
        });
    }

    // Deterministic order: earlier sample first; at identical samples process note-off before note-on.
    events.sort_by_key(|e| (e.sample, usize::from(e.is_on), e.note_id));
    (events, max_end_sample)
}

/// Render a [`SynthPatch`] + expressive [`Score`] at 48 kHz stereo with optional custom chunk size
/// (bit-identical regardless of `block_frames`).
pub fn render_patch_score(
    patch: &SynthPatch,
    score: &Score,
    tail_sec: f64,
    block_frames: usize,
) -> Vec<f32> {
    let sr = f64::from(RATE);
    let (events, end_sample) = compile_score_events(score, sr);
    let tail_samples = (tail_sec.max(0.1) * sr).round() as usize;
    let total_frames = end_sample + tail_samples;
    let mut out = vec![0.0f32; total_frames * CHANNELS];
    let mut synth = SoundPhysicsSynth::new(patch.clone(), sr);
    let mut ev_cursor = 0usize;
    let chunk = block_frames.max(1);
    let mut offset = 0usize;
    while offset < total_frames {
        let take = chunk.min(total_frames - offset);
        synth.render_block(
            score,
            &events,
            &mut ev_cursor,
            total_frames,
            &mut out[offset * CHANNELS..(offset + take) * CHANNELS],
        );
        offset += take;
    }
    out
}
