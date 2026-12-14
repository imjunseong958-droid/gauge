//! Minimal, exact MIDI timeline and musical [`TempoMap`] coupled to Kerf's flick timebase.
//!
//! Kerf's timeline measures time in flicks (`705,600,000` / s), which divides every film/video
//! frame rate and audio sample rate evenly. [`TempoMap`] bridges musical quarter-note beats
//! (`f64`) to exact [`Time`] (flicks) and 48 kHz sample offsets so MIDI clips sit on the exact
//! same timeline as video cuts, physics events, and audio clips.

use crate::{sample_of, time_of};
use kerf_model::Time;
use serde::{Deserialize, Serialize};

/// A tempo marker beginning at musical beat `beat` (quarter notes from clip start).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempoChange {
    pub beat: f64,
    pub bpm: f64,
}

/// Piecewise-constant musical tempo map converting between beats and Kerf [`Time`] (flicks).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempoMap {
    /// Sorted by ascending `beat`; first entry defines initial tempo (defaults to 120 BPM).
    pub changes: Vec<TempoChange>,
}

impl Default for TempoMap {
    fn default() -> Self {
        Self::constant(120.0)
    }
}

impl TempoMap {
    pub fn constant(bpm: f64) -> Self {
        Self {
            changes: vec![TempoChange {
                beat: 0.0,
                bpm: bpm.clamp(20.0, 400.0),
            }],
        }
    }

    /// Normalize and sort tempo changes, guaranteeing at least one positive tempo at beat 0.
    pub fn normalized(&self) -> Vec<TempoChange> {
        let mut pts: Vec<TempoChange> = self
            .changes
            .iter()
            .copied()
            .filter(|c| c.beat.is_finite() && c.beat >= 0.0 && c.bpm.is_finite() && c.bpm > 0.0)
            .map(|c| TempoChange {
                beat: c.beat,
                bpm: c.bpm.clamp(20.0, 400.0),
            })
            .collect();
        pts.sort_by(|a, b| a.beat.total_cmp(&b.beat));
        if pts.is_empty() || pts[0].beat > 0.0 {
            let initial_bpm = pts.first().map_or(120.0, |c| c.bpm);
            pts.insert(
                0,
                TempoChange {
                    beat: 0.0,
                    bpm: initial_bpm,
                },
            );
        }
        pts
    }

    /// Convert a musical beat position to seconds using a pre-normalized tempo point slice.
    #[inline]
    pub fn beat_to_seconds_normalized(pts: &[TempoChange], beat: f64) -> f64 {
        if !beat.is_finite() || beat <= 0.0 {
            return 0.0;
        }
        let mut secs = 0.0;
        for i in 0..pts.len() {
            let cur = pts[i];
            let next_beat = pts.get(i + 1).map_or(f64::INFINITY, |n| n.beat);
            if beat <= next_beat {
                secs += (beat - cur.beat) * (60.0 / cur.bpm);
                break;
            }
            secs += (next_beat - cur.beat) * (60.0 / cur.bpm);
        }
        secs
    }

    /// Convert a musical beat position to seconds from clip start.
    pub fn beat_to_seconds(&self, beat: f64) -> f64 {
        if !beat.is_finite() || beat <= 0.0 {
            return 0.0;
        }
        let pts = self.normalized();
        Self::beat_to_seconds_normalized(&pts, beat)
    }

    /// Convert seconds from clip start back to musical beats.
    pub fn seconds_to_beat(&self, seconds: f64) -> f64 {
        if !seconds.is_finite() || seconds <= 0.0 {
            return 0.0;
        }
        let pts = self.normalized();
        let mut rem = seconds;
        for i in 0..pts.len() {
            let cur = pts[i];
            let next_beat = pts.get(i + 1).map_or(f64::INFINITY, |n| n.beat);
            let seg_secs = if next_beat.is_finite() {
                (next_beat - cur.beat) * (60.0 / cur.bpm)
            } else {
                f64::INFINITY
            };
            if rem <= seg_secs {
                return cur.beat + rem * (cur.bpm / 60.0);
            }
            rem -= seg_secs;
        }
        pts.last().map_or(0.0, |c| c.beat)
    }

    /// Convert musical beat to exact Kerf [`Time`] (flicks).
    pub fn beat_to_time(&self, beat: f64) -> Time {
        Time::from_seconds(self.beat_to_seconds(beat)).unwrap_or(Time::ZERO)
    }

    /// Convert exact Kerf [`Time`] back to musical beats.
    pub fn time_to_beat(&self, time: Time) -> f64 {
        self.seconds_to_beat(time.seconds())
    }

    /// Convert musical beat to nearest 48 kHz sample index.
    pub fn beat_to_sample(&self, beat: f64) -> i64 {
        sample_of(self.beat_to_time(beat))
    }

    /// Convert musical beat to nearest 48 kHz sample index using pre-normalized tempo points.
    #[inline]
    pub fn beat_to_sample_normalized(pts: &[TempoChange], beat: f64) -> i64 {
        let secs = Self::beat_to_seconds_normalized(pts, beat);
        sample_of(Time::from_seconds(secs).unwrap_or(Time::ZERO))
    }

    /// Convert 48 kHz sample index to musical beat.
    pub fn sample_to_beat(&self, sample: i64) -> f64 {
        self.time_to_beat(time_of(sample))
    }
}

/// One MIDI note event on a musical timeline.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MidiNote {
    /// Start position in quarter-note beats.
    pub beat: f64,
    /// Note length in quarter-note beats.
    pub duration_beats: f64,
    /// MIDI note number `0..=127` (60 = C4).
    pub pitch: u8,
    /// Velocity `1..=127`.
    #[serde(default = "default_velocity")]
    pub velocity: u8,
    /// MIDI channel `0..=15`.
    #[serde(default)]
    pub channel: u8,
}

fn default_velocity() -> u8 {
    100
}

/// One MIDI Continuous Controller (CC) automation point (e.g. sustain CC64, mod wheel CC1).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MidiCC {
    pub beat: f64,
    pub controller: u8,
    /// Normalized `[0.0, 1.0]` controller value.
    pub value: f32,
    #[serde(default)]
    pub channel: u8,
}

/// One MIDI Pitch Bend automation point (`value` in `[-1.0, 1.0]`, default ±2 semitones).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MidiPitchBend {
    pub beat: f64,
    /// Normalized pitch wheel position in `[-1.0, 1.0]` (`0.0` = center).
    pub value: f32,
    #[serde(default)]
    pub channel: u8,
}

/// Polyphonic (`pitch = Some(p)`) or Channel (`pitch = None`) Aftertouch / Pressure event.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MidiAftertouch {
    pub beat: f64,
    #[serde(default)]
    pub pitch: Option<u8>,
    /// Normalized pressure in `[0.0, 1.0]`.
    pub pressure: f32,
    #[serde(default)]
    pub channel: u8,
}

/// MIDI Program / Bank Select change (for multi-program plugins & GM/hardware synths).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MidiProgramChange {
    pub beat_thousandths: u64,
    pub program: u8,
    #[serde(default)]
    pub bank_msb: Option<u8>,
    #[serde(default)]
    pub bank_lsb: Option<u8>,
    #[serde(default)]
    pub channel: u8,
}

/// MPE / CLAP per-note expression event (microtonal pitch bend, timbre/brightness, pressure).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MidiNoteExpression {
    pub beat: f64,
    pub pitch: u8,
    #[serde(default)]
    pub channel: u8,
    /// Per-note detune offset in semitones (e.g. `+0.5` = quarter-tone sharp).
    #[serde(default)]
    pub tuning_semitones: f32,
    /// Per-note timbre/brightness modulation in `[0.0, 1.0]`.
    #[serde(default)]
    pub brightness: f32,
    /// Per-note pressure in `[0.0, 1.0]`.
    #[serde(default)]
    pub pressure: f32,
}

/// Sample-accurate plugin parameter automation point (`param_index` normalized to `[0.0, 1.0]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MidiParamAutomation {
    pub beat: f64,
    pub param_index: u32,
    pub value: f32,
}

/// Sample-scheduled MIDI / automation event ready for plugin/instrument rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScheduledMidiEvent {
    pub sample: i64,
    pub kind: ScheduledMidiKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScheduledMidiKind {
    NoteOn {
        channel: u8,
        pitch: u8,
        velocity: u8,
    },
    NoteOff {
        channel: u8,
        pitch: u8,
    },
    ControlChange {
        channel: u8,
        controller: u8,
        value: f32,
    },
    PitchBend {
        channel: u8,
        /// Normalized pitch bend in `[-1.0, 1.0]`.
        value: f32,
    },
    Aftertouch {
        channel: u8,
        /// `Some(pitch)` for Polyphonic Key Pressure, `None` for Channel Pressure.
        pitch: Option<u8>,
        pressure: f32,
    },
    ProgramChange {
        channel: u8,
        program: u8,
        bank_msb: Option<u8>,
        bank_lsb: Option<u8>,
    },
    NoteExpression {
        channel: u8,
        pitch: u8,
        tuning_semitones: f32,
        brightness: f32,
        pressure: f32,
    },
    ParamAutomation {
        param_index: u32,
        value: f32,
    },
}

/// A musical MIDI clip with its own [`TempoMap`], notes, CC, pitch bend, aftertouch, MPE note
/// expressions, and sample-accurate parameter automation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MidiClip {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub tempo_map: TempoMap,
    #[serde(default)]
    pub notes: Vec<MidiNote>,
    #[serde(default)]
    pub cc: Vec<MidiCC>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pitch_bends: Vec<MidiPitchBend>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aftertouch: Vec<MidiAftertouch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub program_changes: Vec<MidiProgramChange>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub note_expressions: Vec<MidiNoteExpression>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_automation: Vec<MidiParamAutomation>,
}

impl MidiClip {
    /// Total musical length of the clip in beats (end of last note or controller/automation event).
    pub fn duration_beats(&self) -> f64 {
        let mut end = self
            .notes
            .iter()
            .map(|n| n.beat.max(0.0) + n.duration_beats.max(0.0))
            .fold(0.0f64, f64::max);
        for c in &self.cc {
            end = end.max(c.beat.max(0.0));
        }
        for pb in &self.pitch_bends {
            end = end.max(pb.beat.max(0.0));
        }
        for at in &self.aftertouch {
            end = end.max(at.beat.max(0.0));
        }
        for pc in &self.program_changes {
            end = end.max(pc.beat_thousandths as f64 / 1000.0);
        }
        for ne in &self.note_expressions {
            end = end.max(ne.beat.max(0.0));
        }
        for pa in &self.param_automation {
            end = end.max(pa.beat.max(0.0));
        }
        end
    }

    /// Total length in seconds according to [`Self::tempo_map`].
    pub fn duration_seconds(&self) -> f64 {
        self.tempo_map.beat_to_seconds(self.duration_beats())
    }

    /// Convert all notes, CCs, pitch bends, aftertouch, program changes, note expressions, and
    /// parameter automation points into deterministically sorted 48 kHz sample events.
    ///
    /// At identical timestamps, `NoteOff` is ordered before `ProgramChange` / `ParamAutomation` /
    /// `ControlChange` / `PitchBend` before `NoteOn` before `NoteExpression` / `Aftertouch` so
    /// legato re-triggers never kill their own newly started voice and expressions land on active
    /// notes.
    pub fn scheduled_events(&self) -> Vec<ScheduledMidiEvent> {
        self.scheduled_events_with_tempo(&self.tempo_map, 0.0)
    }

    /// Schedule this clip onto a parent [`TempoMap`] placed at `offset_beat` (enabling continuous
    /// multi-clip instrument streaming without per-clip `reset()` tail truncation).
    pub fn scheduled_events_with_tempo(
        &self,
        tempo: &TempoMap,
        offset_beat: f64,
    ) -> Vec<ScheduledMidiEvent> {
        let pts = tempo.normalized();
        let cap = self.notes.len() * 2
            + self.cc.len()
            + self.pitch_bends.len()
            + self.aftertouch.len()
            + self.program_changes.len()
            + self.note_expressions.len()
            + self.param_automation.len();
        let mut events = Vec::with_capacity(cap);
        let base_b = offset_beat.max(0.0);

        for note in &self.notes {
            if !note.beat.is_finite()
                || !note.duration_beats.is_finite()
                || note.duration_beats <= 0.0
            {
                continue;
            }
            let ch = note.channel & 0x0f;
            let pitch = note.pitch & 0x7f;
            let vel = note.velocity.clamp(1, 127);
            let b_on = base_b + note.beat.max(0.0);
            let on_s = TempoMap::beat_to_sample_normalized(&pts, b_on).max(0);
            let off_s =
                TempoMap::beat_to_sample_normalized(&pts, b_on + note.duration_beats).max(on_s + 1);
            events.push(ScheduledMidiEvent {
                sample: on_s,
                kind: ScheduledMidiKind::NoteOn {
                    channel: ch,
                    pitch,
                    velocity: vel,
                },
            });
            events.push(ScheduledMidiEvent {
                sample: off_s,
                kind: ScheduledMidiKind::NoteOff { channel: ch, pitch },
            });
        }
        for cc in &self.cc {
            if !cc.beat.is_finite() {
                continue;
            }
            events.push(ScheduledMidiEvent {
                sample: TempoMap::beat_to_sample_normalized(&pts, base_b + cc.beat.max(0.0)).max(0),
                kind: ScheduledMidiKind::ControlChange {
                    channel: cc.channel & 0x0f,
                    controller: cc.controller & 0x7f,
                    value: cc.value.clamp(0.0, 1.0),
                },
            });
        }
        for pb in &self.pitch_bends {
            if !pb.beat.is_finite() || !pb.value.is_finite() {
                continue;
            }
            events.push(ScheduledMidiEvent {
                sample: TempoMap::beat_to_sample_normalized(&pts, base_b + pb.beat.max(0.0)).max(0),
                kind: ScheduledMidiKind::PitchBend {
                    channel: pb.channel & 0x0f,
                    value: pb.value.clamp(-1.0, 1.0),
                },
            });
        }
        for at in &self.aftertouch {
            if !at.beat.is_finite() || !at.pressure.is_finite() {
                continue;
            }
            events.push(ScheduledMidiEvent {
                sample: TempoMap::beat_to_sample_normalized(&pts, base_b + at.beat.max(0.0)).max(0),
                kind: ScheduledMidiKind::Aftertouch {
                    channel: at.channel & 0x0f,
                    pitch: at.pitch.map(|p| p & 0x7f),
                    pressure: at.pressure.clamp(0.0, 1.0),
                },
            });
        }
        for pc in &self.program_changes {
            let beat = base_b + pc.beat_thousandths as f64 / 1000.0;
            events.push(ScheduledMidiEvent {
                sample: TempoMap::beat_to_sample_normalized(&pts, beat).max(0),
                kind: ScheduledMidiKind::ProgramChange {
                    channel: pc.channel & 0x0f,
                    program: pc.program & 0x7f,
                    bank_msb: pc.bank_msb.map(|b| b & 0x7f),
                    bank_lsb: pc.bank_lsb.map(|b| b & 0x7f),
                },
            });
        }
        for ne in &self.note_expressions {
            if !ne.beat.is_finite() {
                continue;
            }
            events.push(ScheduledMidiEvent {
                sample: TempoMap::beat_to_sample_normalized(&pts, base_b + ne.beat.max(0.0)).max(0),
                kind: ScheduledMidiKind::NoteExpression {
                    channel: ne.channel & 0x0f,
                    pitch: ne.pitch & 0x7f,
                    tuning_semitones: ne.tuning_semitones.clamp(-48.0, 48.0),
                    brightness: ne.brightness.clamp(0.0, 1.0),
                    pressure: ne.pressure.clamp(0.0, 1.0),
                },
            });
        }
        for pa in &self.param_automation {
            if !pa.beat.is_finite() || !pa.value.is_finite() {
                continue;
            }
            events.push(ScheduledMidiEvent {
                sample: TempoMap::beat_to_sample_normalized(&pts, base_b + pa.beat.max(0.0)).max(0),
                kind: ScheduledMidiKind::ParamAutomation {
                    param_index: pa.param_index,
                    value: pa.value.clamp(0.0, 1.0),
                },
            });
        }

        sort_scheduled_events(&mut events);
        events
    }
}

/// Deterministically sort scheduled MIDI events by `(sample, kind_priority)`.
pub fn sort_scheduled_events(events: &mut [ScheduledMidiEvent]) {
    events.sort_by_key(|ev| {
        let order = match ev.kind {
            ScheduledMidiKind::NoteOff { .. } => 0u8,
            ScheduledMidiKind::ProgramChange { .. } => 1u8,
            ScheduledMidiKind::ParamAutomation { .. } => 2u8,
            ScheduledMidiKind::ControlChange { .. } => 3u8,
            ScheduledMidiKind::PitchBend { .. } => 4u8,
            ScheduledMidiKind::NoteOn { .. } => 5u8,
            ScheduledMidiKind::NoteExpression { .. } => 6u8,
            ScheduledMidiKind::Aftertouch { .. } => 7u8,
        };
        (ev.sample, order)
    });
}

/// Standard MIDI pitch to frequency in Hz (`A4 = 69 -> 440 Hz`).
#[inline]
pub fn midi_pitch_to_hz(pitch: u8) -> f64 {
    440.0 * 2.0f64.powf((f64::from(pitch) - 69.0) / 12.0)
}

/// Fractional MIDI pitch (supporting pitch bend & MPE microtonal tuning) to Hz.
#[inline]
pub fn midi_pitch_f64_to_hz(pitch: f64) -> f64 {
    440.0 * 2.0f64.powf((pitch - 69.0) / 12.0)
}

const SMF_PPQN: u16 = 480;

/// Encode a [`MidiClip`] as a Standard MIDI File (SMF Format 0, 480 PPQN), preserving tempo,
/// notes, CC, pitch bend, poly/channel aftertouch, and program/bank changes.
pub fn encode_smf(clip: &MidiClip) -> Vec<u8> {
    #[derive(Clone)]
    struct RawEv {
        tick: u32,
        order: u8,
        bytes: Vec<u8>,
    }

    let mut raw: Vec<RawEv> = Vec::new();
    for tc in clip.tempo_map.normalized() {
        let tick = (tc.beat * f64::from(SMF_PPQN)).round().max(0.0) as u32;
        let us_per_quarter = (60_000_000.0 / tc.bpm).round().clamp(1.0, 16_777_215.0) as u32;
        raw.push(RawEv {
            tick,
            order: 0,
            bytes: vec![
                0xFF,
                0x51,
                0x03,
                ((us_per_quarter >> 16) & 0xFF) as u8,
                ((us_per_quarter >> 8) & 0xFF) as u8,
                (us_per_quarter & 0xFF) as u8,
            ],
        });
    }
    for note in &clip.notes {
        if !note.beat.is_finite() || !note.duration_beats.is_finite() || note.duration_beats <= 0.0
        {
            continue;
        }
        let ch = note.channel & 0x0f;
        let pitch = note.pitch & 0x7f;
        let vel = note.velocity.clamp(1, 127);
        let t_on = (note.beat.max(0.0) * f64::from(SMF_PPQN)).round() as u32;
        let t_off = ((note.beat.max(0.0) + note.duration_beats) * f64::from(SMF_PPQN))
            .round()
            .max(f64::from(t_on + 1)) as u32;
        raw.push(RawEv {
            tick: t_on,
            order: 4,
            bytes: vec![0x90 | ch, pitch, vel],
        });
        raw.push(RawEv {
            tick: t_off,
            order: 1,
            bytes: vec![0x80 | ch, pitch, 0],
        });
    }
    for cc in &clip.cc {
        if !cc.beat.is_finite() {
            continue;
        }
        let tick = (cc.beat.max(0.0) * f64::from(SMF_PPQN)).round() as u32;
        let val = (cc.value.clamp(0.0, 1.0) * 127.0).round() as u8;
        raw.push(RawEv {
            tick,
            order: 2,
            bytes: vec![0xB0 | (cc.channel & 0x0f), cc.controller & 0x7f, val],
        });
    }
    for pb in &clip.pitch_bends {
        if !pb.beat.is_finite() || !pb.value.is_finite() {
            continue;
        }
        let tick = (pb.beat.max(0.0) * f64::from(SMF_PPQN)).round() as u32;
        let raw14 =
            ((pb.value.clamp(-1.0, 1.0) * 8191.0).round() as i32 + 8192).clamp(0, 16383) as u16;
        raw.push(RawEv {
            tick,
            order: 3,
            bytes: vec![
                0xE0 | (pb.channel & 0x0f),
                (raw14 & 0x7F) as u8,
                ((raw14 >> 7) & 0x7F) as u8,
            ],
        });
    }
    for at in &clip.aftertouch {
        if !at.beat.is_finite() || !at.pressure.is_finite() {
            continue;
        }
        let tick = (at.beat.max(0.0) * f64::from(SMF_PPQN)).round() as u32;
        let val = (at.pressure.clamp(0.0, 1.0) * 127.0).round() as u8;
        let bytes = match at.pitch {
            Some(p) => vec![0xA0 | (at.channel & 0x0f), p & 0x7f, val],
            None => vec![0xD0 | (at.channel & 0x0f), val],
        };
        raw.push(RawEv {
            tick,
            order: 5,
            bytes,
        });
    }
    for pc in &clip.program_changes {
        let tick = ((pc.beat_thousandths as f64 / 1000.0) * f64::from(SMF_PPQN)).round() as u32;
        let ch = pc.channel & 0x0f;
        if let Some(msb) = pc.bank_msb {
            raw.push(RawEv {
                tick,
                order: 2,
                bytes: vec![0xB0 | ch, 0, msb & 0x7f],
            });
        }
        if let Some(lsb) = pc.bank_lsb {
            raw.push(RawEv {
                tick,
                order: 2,
                bytes: vec![0xB0 | ch, 32, lsb & 0x7f],
            });
        }
        raw.push(RawEv {
            tick,
            order: 2,
            bytes: vec![0xC0 | ch, pc.program & 0x7f],
        });
    }
    raw.sort_by_key(|e| (e.tick, e.order));

    let mut track = Vec::new();
    if !clip.name.is_empty() {
        let name_bytes = clip.name.as_bytes();
        let len = name_bytes.len().min(127);
        track.push(0x00); // delta = 0
        track.push(0xFF);
        track.push(0x03); // Track Name meta event
        write_vlq(len as u32, &mut track);
        track.extend_from_slice(&name_bytes[..len]);
    }
    let mut prev_tick = 0u32;
    for ev in &raw {
        write_vlq(ev.tick.saturating_sub(prev_tick), &mut track);
        track.extend_from_slice(&ev.bytes);
        prev_tick = ev.tick;
    }
    // End of track meta-event.
    track.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);

    let mut out = Vec::with_capacity(22 + track.len());
    out.extend_from_slice(b"MThd");
    out.extend_from_slice(&6u32.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // Format 0
    out.extend_from_slice(&1u16.to_be_bytes()); // 1 track
    out.extend_from_slice(&SMF_PPQN.to_be_bytes());
    out.extend_from_slice(b"MTrk");
    out.extend_from_slice(&(track.len() as u32).to_be_bytes());
    out.extend_from_slice(&track);
    out
}

/// Decode a Standard MIDI File (SMF Format 0 or 1) into separate per-track [`MidiClip`]s,
/// sharing the parsed global [`TempoMap`].
pub fn decode_smf_tracks(bytes: &[u8]) -> Result<Vec<MidiClip>, String> {
    if bytes.len() < 14 || &bytes[0..4] != b"MThd" {
        return Err("not a Standard MIDI File (missing MThd)".to_owned());
    }
    let header_len = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if header_len < 6 || 8 + header_len > bytes.len() {
        return Err("invalid SMF header length".to_owned());
    }
    let division = u16::from_be_bytes([bytes[12], bytes[13]]);
    if division == 0 || (division & 0x8000) != 0 {
        return Err("SMPTE time division not supported; expected PPQN".to_owned());
    }
    let ppqn = f64::from(division);

    let mut pos = 8 + header_len;
    let mut tempo_changes = Vec::new();
    let mut clips: Vec<MidiClip> = Vec::new();

    while pos + 8 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let len = u32::from_be_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + len > bytes.len() {
            return Err("truncated SMF track chunk".to_owned());
        }
        if tag == b"MTrk" {
            let trk = &bytes[pos..pos + len];
            let mut cursor = 0usize;
            let mut tick = 0u64;
            let mut running_status = 0u8;
            let mut active: Vec<((u8, u8), (u64, u8))> = Vec::new();
            let mut track_name = String::new();
            let mut notes = Vec::new();
            let mut cc = Vec::new();
            let mut pitch_bends = Vec::new();
            let mut aftertouch = Vec::new();
            let mut program_changes = Vec::new();

            while cursor < trk.len() {
                let delta = read_vlq(trk, &mut cursor)?;
                tick = tick.saturating_add(u64::from(delta));
                if cursor >= trk.len() {
                    break;
                }
                let mut status = trk[cursor];
                if status < 0x80 {
                    status = running_status;
                } else {
                    cursor += 1;
                    if status < 0xF0 {
                        running_status = status;
                    }
                }

                match status {
                    0xFF => {
                        if cursor >= trk.len() {
                            break;
                        }
                        let meta_type = trk[cursor];
                        cursor += 1;
                        let meta_len = read_vlq(trk, &mut cursor)? as usize;
                        if cursor + meta_len > trk.len() {
                            return Err("truncated SMF meta event".to_owned());
                        }
                        if meta_type == 0x03 && track_name.is_empty() {
                            track_name = String::from_utf8_lossy(&trk[cursor..cursor + meta_len])
                                .into_owned();
                        } else if meta_type == 0x51 && meta_len == 3 {
                            let us = (u32::from(trk[cursor]) << 16)
                                | (u32::from(trk[cursor + 1]) << 8)
                                | u32::from(trk[cursor + 2]);
                            if us > 0 {
                                tempo_changes.push(TempoChange {
                                    beat: tick as f64 / ppqn,
                                    bpm: 60_000_000.0 / f64::from(us),
                                });
                            }
                        }
                        cursor += meta_len;
                    }
                    0xF0 | 0xF7 => {
                        let syx_len = read_vlq(trk, &mut cursor)? as usize;
                        cursor = (cursor + syx_len).min(trk.len());
                    }
                    s if (0x80..=0xEF).contains(&s) => {
                        let kind = s & 0xF0;
                        let ch = s & 0x0F;
                        let data_len = if kind == 0xC0 || kind == 0xD0 { 1 } else { 2 };
                        if cursor + data_len > trk.len() {
                            return Err("truncated SMF channel event".to_owned());
                        }
                        let d1 = trk[cursor] & 0x7F;
                        let d2 = if data_len == 2 {
                            trk[cursor + 1] & 0x7F
                        } else {
                            0
                        };
                        cursor += data_len;

                        let beat = tick as f64 / ppqn;
                        match kind {
                            0x90 if d2 > 0 => active.push(((ch, d1), (tick, d2))),
                            0x80 | 0x90 => {
                                if let Some(idx) =
                                    active.iter().position(|(key, _)| *key == (ch, d1))
                                {
                                    let (_, (start_tick, vel)) = active.remove(idx);
                                    let dur = tick.saturating_sub(start_tick).max(1);
                                    notes.push(MidiNote {
                                        beat: start_tick as f64 / ppqn,
                                        duration_beats: dur as f64 / ppqn,
                                        pitch: d1,
                                        velocity: vel,
                                        channel: ch,
                                    });
                                }
                            }
                            0xA0 => aftertouch.push(MidiAftertouch {
                                beat,
                                pitch: Some(d1),
                                pressure: f32::from(d2) / 127.0,
                                channel: ch,
                            }),
                            0xB0 => cc.push(MidiCC {
                                beat,
                                controller: d1,
                                value: f32::from(d2) / 127.0,
                                channel: ch,
                            }),
                            0xC0 => program_changes.push(MidiProgramChange {
                                beat_thousandths: (beat * 1000.0).round().max(0.0) as u64,
                                program: d1,
                                bank_msb: None,
                                bank_lsb: None,
                                channel: ch,
                            }),
                            0xD0 => aftertouch.push(MidiAftertouch {
                                beat,
                                pitch: None,
                                pressure: f32::from(d1) / 127.0,
                                channel: ch,
                            }),
                            0xE0 => {
                                let raw14 = (u16::from(d2) << 7) | u16::from(d1);
                                let norm = (f32::from(raw14) - 8192.0) / 8191.0;
                                pitch_bends.push(MidiPitchBend {
                                    beat,
                                    value: norm.clamp(-1.0, 1.0),
                                    channel: ch,
                                });
                            }
                            _ => {}
                        }
                    }
                    _ => break,
                }
            }

            if !notes.is_empty()
                || !cc.is_empty()
                || !pitch_bends.is_empty()
                || !aftertouch.is_empty()
                || !program_changes.is_empty()
            {
                notes.sort_by(|a, b| {
                    a.beat
                        .total_cmp(&b.beat)
                        .then_with(|| a.pitch.cmp(&b.pitch))
                });
                clips.push(MidiClip {
                    name: track_name,
                    tempo_map: TempoMap::default(),
                    notes,
                    cc,
                    pitch_bends,
                    aftertouch,
                    program_changes,
                    note_expressions: Vec::new(),
                    param_automation: Vec::new(),
                });
            }
        }
        pos += len;
    }

    let tempo_map = if tempo_changes.is_empty() {
        TempoMap::default()
    } else {
        TempoMap {
            changes: tempo_changes,
        }
    };
    if clips.is_empty() {
        clips.push(MidiClip {
            tempo_map,
            ..MidiClip::default()
        });
    } else {
        for clip in &mut clips {
            clip.tempo_map = tempo_map.clone();
        }
    }
    Ok(clips)
}

/// Decode a Standard MIDI File (SMF Format 0 or 1) merged into a single [`MidiClip`].
pub fn decode_smf(bytes: &[u8]) -> Result<MidiClip, String> {
    let mut tracks = decode_smf_tracks(bytes)?;
    if tracks.len() == 1 {
        return Ok(tracks.remove(0));
    }
    let tempo_map = tracks[0].tempo_map.clone();
    let mut merged = MidiClip {
        name: tracks[0].name.clone(),
        tempo_map,
        ..MidiClip::default()
    };
    for t in tracks {
        merged.notes.extend(t.notes);
        merged.cc.extend(t.cc);
        merged.pitch_bends.extend(t.pitch_bends);
        merged.aftertouch.extend(t.aftertouch);
        merged.program_changes.extend(t.program_changes);
    }
    merged.notes.sort_by(|a, b| {
        a.beat
            .total_cmp(&b.beat)
            .then_with(|| a.pitch.cmp(&b.pitch))
    });
    Ok(merged)
}

fn write_vlq(mut val: u32, out: &mut Vec<u8>) {
    let mut buf = [0u8; 5];
    let mut n = 0usize;
    buf[n] = (val & 0x7F) as u8;
    n += 1;
    val >>= 7;
    while val > 0 {
        buf[n] = ((val & 0x7F) as u8) | 0x80;
        n += 1;
        val >>= 7;
    }
    for i in (0..n).rev() {
        out.push(buf[i]);
    }
}

fn read_vlq(buf: &[u8], cursor: &mut usize) -> Result<u32, String> {
    let mut val = 0u32;
    for _ in 0..4 {
        if *cursor >= buf.len() {
            return Err("unexpected EOF in SMF VLQ".to_owned());
        }
        let b = buf[*cursor];
        *cursor += 1;
        val = (val << 7) | u32::from(b & 0x7F);
        if (b & 0x80) == 0 {
            return Ok(val);
        }
    }
    Err("SMF VLQ exceeds 4 bytes".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tempo_map_round_trips_beats_and_exact_flicks() {
        let map = TempoMap {
            changes: vec![
                TempoChange {
                    beat: 0.0,
                    bpm: 120.0,
                },
                TempoChange {
                    beat: 4.0,
                    bpm: 60.0,
                },
            ],
        };
        // Beats 0..4 at 120 BPM = 2.0 s; beats 4..6 at 60 BPM = +2.0 s => 4.0 s total.
        assert!((map.beat_to_seconds(4.0) - 2.0).abs() < 1e-12);
        assert!((map.beat_to_seconds(6.0) - 4.0).abs() < 1e-12);
        assert_eq!(map.beat_to_sample(6.0), 4 * 48_000);
        assert!((map.time_to_beat(map.beat_to_time(5.25)) - 5.25).abs() < 1e-6);
    }

    #[test]
    fn smf_encode_decode_round_trips_notes_tempo_and_cc() {
        let clip = MidiClip {
            name: "chord_prog".to_owned(),
            tempo_map: TempoMap::constant(118.0),
            notes: vec![
                MidiNote {
                    beat: 0.0,
                    duration_beats: 2.0,
                    pitch: 53,
                    velocity: 92,
                    channel: 0,
                },
                MidiNote {
                    beat: 0.0,
                    duration_beats: 2.0,
                    pitch: 60,
                    velocity: 88,
                    channel: 0,
                },
                MidiNote {
                    beat: 2.0,
                    duration_beats: 1.5,
                    pitch: 63,
                    velocity: 105,
                    channel: 0,
                },
            ],
            cc: vec![MidiCC {
                beat: 1.0,
                controller: 64,
                value: 1.0,
                channel: 0,
            }],
            ..MidiClip::default()
        };

        let bytes = encode_smf(&clip);
        let decoded = decode_smf(&bytes).expect("SMF decode succeeds");
        assert_eq!(decoded.notes.len(), clip.notes.len());
        for (a, b) in clip.notes.iter().zip(decoded.notes.iter()) {
            assert_eq!(a.pitch, b.pitch);
            assert_eq!(a.velocity, b.velocity);
            assert!((a.beat - b.beat).abs() < 1e-3);
            assert!((a.duration_beats - b.duration_beats).abs() < 1e-3);
        }
        assert_eq!(decoded.cc.len(), 1);
        assert_eq!(decoded.cc[0].controller, 64);
        assert!((decoded.tempo_map.changes[0].bpm - 118.0).abs() < 0.05);
    }

    #[test]
    fn smf_round_trips_pitch_bend_aftertouch_program_change_and_tracks() {
        let clip = MidiClip {
            name: "expressive_lead".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            notes: vec![MidiNote {
                beat: 0.0,
                duration_beats: 1.0,
                pitch: 60,
                velocity: 100,
                channel: 0,
            }],
            pitch_bends: vec![MidiPitchBend {
                beat: 0.5,
                value: 0.5,
                channel: 0,
            }],
            aftertouch: vec![
                MidiAftertouch {
                    beat: 0.25,
                    pitch: Some(60),
                    pressure: 0.75,
                    channel: 0,
                },
                MidiAftertouch {
                    beat: 0.75,
                    pitch: None,
                    pressure: 0.5,
                    channel: 0,
                },
            ],
            program_changes: vec![MidiProgramChange {
                beat_thousandths: 0,
                program: 42,
                bank_msb: None,
                bank_lsb: None,
                channel: 0,
            }],
            note_expressions: vec![MidiNoteExpression {
                beat: 0.25,
                pitch: 60,
                channel: 0,
                tuning_semitones: 0.35,
                brightness: 0.8,
                pressure: 0.5,
            }],
            param_automation: vec![MidiParamAutomation {
                beat: 0.5,
                param_index: 0,
                value: 0.9,
            }],
            ..MidiClip::default()
        };

        let events = clip.scheduled_events();
        assert!(events
            .iter()
            .any(|e| matches!(e.kind, ScheduledMidiKind::PitchBend { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e.kind, ScheduledMidiKind::NoteExpression { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e.kind, ScheduledMidiKind::ParamAutomation { .. })));

        let bytes = encode_smf(&clip);
        let tracks = decode_smf_tracks(&bytes).expect("decode_smf_tracks succeeds");
        assert_eq!(tracks.len(), 1);
        let trk = &tracks[0];
        assert_eq!(trk.name, "expressive_lead");
        assert_eq!(trk.pitch_bends.len(), 1);
        assert!((trk.pitch_bends[0].value - 0.5).abs() < 0.01);
        assert_eq!(trk.aftertouch.len(), 2);
        assert_eq!(trk.aftertouch[0].pitch, Some(60));
        assert_eq!(trk.aftertouch[1].pitch, None);
        assert_eq!(trk.program_changes.len(), 1);
        assert_eq!(trk.program_changes[0].program, 42);
    }
}
