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

    /// Convert a musical beat position to seconds from clip start.
    pub fn beat_to_seconds(&self, beat: f64) -> f64 {
        if !beat.is_finite() || beat <= 0.0 {
            return 0.0;
        }
        let pts = self.normalized();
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

/// Sample-scheduled MIDI event ready for plugin/instrument rendering.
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
}

/// A musical MIDI clip with its own [`TempoMap`], notes, and CC automation.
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
}

impl MidiClip {
    /// Total musical length of the clip in beats (end of last note or CC).
    pub fn duration_beats(&self) -> f64 {
        let note_end = self
            .notes
            .iter()
            .map(|n| n.beat.max(0.0) + n.duration_beats.max(0.0))
            .fold(0.0f64, f64::max);
        let cc_end = self
            .cc
            .iter()
            .map(|c| c.beat.max(0.0))
            .fold(0.0f64, f64::max);
        note_end.max(cc_end)
    }

    /// Total length in seconds according to [`Self::tempo_map`].
    pub fn duration_seconds(&self) -> f64 {
        self.tempo_map.beat_to_seconds(self.duration_beats())
    }

    /// Convert all notes and CCs into deterministically sorted 48 kHz sample events.
    ///
    /// At identical timestamps, `NoteOff` is ordered before `ControlChange` before `NoteOn` so
    /// legato re-triggers never kill their own newly started voice.
    pub fn scheduled_events(&self) -> Vec<ScheduledMidiEvent> {
        let mut events = Vec::with_capacity(self.notes.len() * 2 + self.cc.len());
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
            let on_s = self.tempo_map.beat_to_sample(note.beat.max(0.0)).max(0);
            let off_s = self
                .tempo_map
                .beat_to_sample((note.beat.max(0.0) + note.duration_beats).max(0.0))
                .max(on_s + 1);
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
                sample: self.tempo_map.beat_to_sample(cc.beat.max(0.0)).max(0),
                kind: ScheduledMidiKind::ControlChange {
                    channel: cc.channel & 0x0f,
                    controller: cc.controller & 0x7f,
                    value: cc.value.clamp(0.0, 1.0),
                },
            });
        }
        events.sort_by_key(|ev| {
            let order = match ev.kind {
                ScheduledMidiKind::NoteOff { .. } => 0u8,
                ScheduledMidiKind::ControlChange { .. } => 1u8,
                ScheduledMidiKind::NoteOn { .. } => 2u8,
            };
            (ev.sample, order)
        });
        events
    }
}

/// Standard MIDI pitch to frequency in Hz (`A4 = 69 -> 440 Hz`).
#[inline]
pub fn midi_pitch_to_hz(pitch: u8) -> f64 {
    440.0 * 2.0f64.powf((f64::from(pitch) - 69.0) / 12.0)
}

const SMF_PPQN: u16 = 480;

/// Encode a [`MidiClip`] as a Standard MIDI File (SMF Format 0, 480 PPQN).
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
            order: 3,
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
    raw.sort_by_key(|e| (e.tick, e.order));

    let mut track = Vec::new();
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

/// Decode a Standard MIDI File (SMF Format 0 or 1) into a [`MidiClip`].
pub fn decode_smf(bytes: &[u8]) -> Result<MidiClip, String> {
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
    let mut notes = Vec::new();
    let mut cc = Vec::new();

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
            // Track active NoteOn per (channel, pitch) -> (start_tick, velocity).
            let mut active: Vec<((u8, u8), (u64, u8))> = Vec::new();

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
                        if meta_type == 0x51 && meta_len == 3 {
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

                        if kind == 0x90 && d2 > 0 {
                            active.push(((ch, d1), (tick, d2)));
                        } else if kind == 0x80 || (kind == 0x90 && d2 == 0) {
                            if let Some(idx) = active.iter().position(|(key, _)| *key == (ch, d1)) {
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
                        } else if kind == 0xB0 {
                            cc.push(MidiCC {
                                beat: tick as f64 / ppqn,
                                controller: d1,
                                value: f32::from(d2) / 127.0,
                                channel: ch,
                            });
                        }
                    }
                    _ => break,
                }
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
    notes.sort_by(|a, b| {
        a.beat
            .total_cmp(&b.beat)
            .then_with(|| a.pitch.cmp(&b.pitch))
    });
    Ok(MidiClip {
        name: String::new(),
        tempo_map,
        notes,
        cc,
    })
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
}
