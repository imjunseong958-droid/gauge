//! A singing voice: vocal folds, and a vocal tract whose shape is worked out from the vowel.
//!
//! The folds open and close at the note's pitch, and the breath's flow between them is solved
//! against the pressure the tract sends back, so the tract shapes the source as well as
//! filtering it. The tract is a row of short tubes (Kelly–Lochbaum), and the lips radiate.
//!
//! A vowel is given by where its first three resonances lie. Finding a tube with those is an
//! inverse problem that has many answers (Borg: a string is fixed by two spectra, not one), so
//! the shape is held to a few cosine bends, which are what moves the resonances (Schroeder
//! 1967), and reached from a tube at rest by damped Newton steps (Levenberg–Marquardt). The tract
//! is narrow just above the folds, which draws the third to fifth resonances together: the
//! singer's formant.

use std::f64::consts::{PI, TAU};

use super::dsp::{DcBlocker, OuDrift, Oversampler4x, Rng};
use super::score::ScoreNote;

/// kg/m³ and m/s of warm, moist breath.
const DENSITY: f64 = 1.14;
const SPEED: f64 = 350.0;
/// The tract runs at twice the rate, so that a tube is one step long.
const TWICE: f64 = 2.0;
/// Resonances a vowel is given by.
const FORMANTS: usize = 3;
/// Cosines a tract is bent by.
const BENDS: usize = 6;
/// The longest tract, in tubes.
const TUBES: usize = 64;
/// Samples between looks at the note's gestures and the tract's shape.
const HELD: usize = 16;
/// Metres of narrow tube above the folds, and square metres of a tract at rest.
const LARYNX: f64 = 0.025;
const REST: f64 = 3.5e-4;
/// How far a tube opens from rest and closes, as logarithms: 12 and 0.15 cm².
const WIDEST: f64 = 1.23;
const NARROWEST: f64 = 3.15;
/// Hertz the walls and the air widen every resonance by.
const LOSS: f64 = 50.0;
/// Pascals of breath at full strength.
const BREATH: f64 = 2_000.0;

/// A vowel, by the word it is in for a speaker of American English.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vowel {
    /// `father`
    A,
    /// `bet`
    E,
    /// `beet`
    I,
    /// `bought`
    O,
    /// `boot`
    U,
    /// `bat`
    Ae,
    /// `bit`
    Ih,
    /// `book`
    Oo,
    /// `but`
    Uh,
    /// `bird`
    Er,
}

impl Vowel {
    /// Its first three resonances in a man's tract, in hertz (Peterson and Barney 1952).
    fn formants(self) -> [f64; FORMANTS] {
        match self {
            Self::A => [730.0, 1_090.0, 2_440.0],
            Self::E => [530.0, 1_840.0, 2_480.0],
            Self::I => [270.0, 2_290.0, 3_010.0],
            Self::O => [570.0, 840.0, 2_410.0],
            Self::U => [300.0, 870.0, 2_240.0],
            Self::Ae => [660.0, 1_720.0, 2_410.0],
            Self::Ih => [390.0, 1_990.0, 2_550.0],
            Self::Oo => [440.0, 1_020.0, 2_240.0],
            Self::Uh => [640.0, 1_190.0, 2_390.0],
            Self::Er => [490.0, 1_350.0, 1_690.0],
        }
    }
}

/// Who sings.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct VoiceConfig {
    /// Folds to lips, in centimetres: about 17.5 for a man, 15 for a woman, 12 for a child.
    /// The vowels' resonances move with it.
    pub tract_cm: f64,
    /// Length of the folds that swings, in millimetres: about 16 for a man, 10 for a woman.
    pub fold_mm: f64,
    /// How narrow the tube above the folds is held, in `[0, 1]`: the ring of a trained voice.
    /// It shows in open and front vowels; rounded ones (`o`, `u`) lose highs by it instead.
    pub ring: f64,
    /// How far the folds stay apart, in `[0, 1]`.
    pub breathiness: f64,
    /// `(rate_hz, depth_cents, onset_delay_sec)` for notes that have no vibrato of their own.
    pub vibrato: [f64; 3],
    /// Singers to a note.
    pub singers: usize,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            tract_cm: 17.0,
            fold_mm: 14.0,
            ring: 0.7,
            breathiness: 0.12,
            vibrato: [5.6, 45.0, 0.35],
            singers: 1,
        }
    }
}

/// The logarithm of each tube's area, folds to lips.
type Shape = [f64; TUBES];

/// A tract's build: how many tubes, how many of them the narrow ones, and how narrow.
#[derive(Clone, Copy, Debug)]
struct Build {
    tubes: usize,
    larynx: usize,
    narrow: f64,
    /// Seconds a tube takes to cross.
    step: f64,
}

/// What stands in for the open air at lips of `area`: resistance and mass, side by side
/// (Flanagan's piston in a sphere).
fn open_air(area: f64) -> (f64, f64) {
    (
        128.0 * DENSITY * SPEED / (9.0 * PI * PI * area),
        8.0 * DENSITY / (3.0 * PI * (PI * area).sqrt()),
    )
}

impl Build {
    fn new(cfg: &VoiceConfig, size: f64, rate: f64) -> Self {
        let step = 1.0 / (TWICE * rate);
        let tube = SPEED * step;
        let length = (cfg.tract_cm * 0.01 * size).clamp(0.09, 0.22);
        Self {
            tubes: ((length / tube).round() as usize).clamp(8, TUBES),
            larynx: (LARYNX * length / 0.175 / tube).round() as usize,
            narrow: 0.4 + (0.12 - 0.4) * cfg.ring.clamp(0.0, 1.0),
            step,
        }
    }

    fn length(&self) -> f64 {
        self.tubes as f64 * SPEED * self.step
    }

    /// The tube bent by `bends`: each a cosine along it. No part closes, or opens past
    /// what a mouth can, however far it is bent.
    fn shape(&self, bends: &[f64; BENDS]) -> Shape {
        let mut shape = [REST.ln(); TUBES];
        for (i, area) in shape.iter_mut().enumerate().take(self.tubes) {
            if i < self.larynx {
                *area += self.narrow.ln();
                continue;
            }
            let x = (i as f64 + 0.5) / self.tubes as f64;
            let bent: f64 = (bends.iter().enumerate())
                .map(|(n, bend)| bend * ((n + 1) as f64 * PI * x).cos())
                .sum();
            let room = if bent > 0.0 { WIDEST } else { NARROWEST };
            *area += room * (bent / room).tanh();
        }
        shape
    }

    /// Its first resonances with the folds shut, in hertz: where a wave let out at the folds
    /// comes to the lips as the mass of the air there would have it.
    fn resonances(&self, shape: &Shape) -> [f64; FORMANTS] {
        let areas = shape.map(f64::exp);
        let mass = open_air(areas[self.tubes - 1]).1;
        // Pressure, and flow a quarter turn behind it, carried from tube to tube.
        let miss = |hertz: f64| {
            let (sin, cos) = (TAU * hertz * self.step).sin_cos();
            let (mut p, mut u) = (1.0, 0.0);
            for area in &areas[..self.tubes] {
                let z = DENSITY * SPEED / area;
                (p, u) = (p * cos - z * u * sin, u * cos + p * sin / z);
            }
            // The step the mass is solved by bends its frequencies.
            p - 2.0 / self.step * (PI * hertz * self.step).tan() * mass * u
        };
        let mut found = [0.0; FORMANTS];
        let mut count = 0;
        let stride = 40.0;
        let (mut at, mut last) = (stride, miss(stride));
        while count < FORMANTS && at < 9_000.0 {
            let next = miss(at + stride);
            if (last > 0.0) != (next > 0.0) {
                let (mut lo, mut hi) = (at, at + stride);
                for _ in 0..12 {
                    let middle = 0.5 * (lo + hi);
                    if (miss(middle) > 0.0) == (last > 0.0) {
                        lo = middle;
                    } else {
                        hi = middle;
                    }
                }
                found[count] = 0.5 * (lo + hi);
                count += 1;
            }
            (at, last) = (at + stride, next);
        }
        found
    }

    /// The tube that sings `vowel` at a pitch of `hertz`. Over its first resonance a singer
    /// opens the mouth to keep that resonance up with the note.
    fn solve(&self, vowel: Vowel, hertz: f64) -> Shape {
        let mut wanted = vowel.formants().map(|f| f * 0.175 / self.length());
        wanted[0] = wanted[0].max(1.05 * hertz).min(1_400.0);
        wanted[1] = wanted[1].max(1.25 * wanted[0]);
        wanted[2] = wanted[2].max(1.15 * wanted[1]);
        let off = |bends: &[f64; BENDS]| {
            let found = self.resonances(&self.shape(bends));
            std::array::from_fn::<f64, FORMANTS, _>(|n| (wanted[n] / found[n].max(1.0)).ln())
        };
        let far = |miss: &[f64; FORMANTS]| miss.iter().map(|m| m * m).sum::<f64>();
        let mut bends = [0.0; BENDS];
        let mut miss = off(&bends);
        let mut damping = 1e-3;
        for _ in 0..40 {
            if far(&miss) < 1e-6 || damping > 1e3 {
                break;
            }
            // How each bend moves each resonance.
            let moves: [[f64; FORMANTS]; BENDS] = std::array::from_fn(|by| {
                let mut bent = bends;
                bent[by] += 0.02;
                let after = off(&bent);
                std::array::from_fn(|n| (miss[n] - after[n]) / 0.02)
            });
            let along = |a: &[f64; FORMANTS], b: &[f64; FORMANTS]| -> f64 {
                a.iter().zip(b).map(|(a, b)| a * b).sum()
            };
            // Of the steps that close the gap, damped, take the one that helps.
            while damping <= 1e3 {
                let mut normal = [[0.0; BENDS + 1]; BENDS];
                for i in 0..BENDS {
                    for j in 0..BENDS {
                        normal[i][j] = along(&moves[i], &moves[j]);
                    }
                    normal[i][i] += damping;
                    normal[i][BENDS] = along(&moves[i], &miss);
                }
                let step = eliminate(normal);
                let tried = std::array::from_fn(|n| bends[n] + step[n]);
                let left = off(&tried);
                if far(&left) < far(&miss) {
                    (bends, miss) = (tried, left);
                    damping = (damping * 0.2).max(1e-6);
                    break;
                }
                damping *= 5.0;
            }
        }
        self.shape(&bends)
    }
}

/// The solution of a small symmetric positive system, its right side in the last column.
fn eliminate(mut rows: [[f64; BENDS + 1]; BENDS]) -> [f64; BENDS] {
    for i in 0..BENDS {
        let pivot = rows[i];
        for (j, row) in rows.iter_mut().enumerate() {
            if i != j {
                let by = row[i] / pivot[i];
                for (value, with) in row.iter_mut().zip(pivot) {
                    *value -= by * with;
                }
            }
        }
    }
    std::array::from_fn(|i| rows[i][BENDS] / rows[i][i])
}

/// The waves in a tract, as pressures going to the lips and coming back.
#[derive(Clone, Debug)]
struct Tract {
    tubes: usize,
    out: [f64; TUBES],
    back: [f64; TUBES],
    /// Share of a wave each joint turns back, and what the walls leave of it in a step.
    joints: [f64; TUBES],
    keeps: f64,
    /// Impedance of the first tube and the last.
    first: f64,
    last: f64,
    /// The open air: its resistance's conductance, its mass's step, and the mass's flow.
    air: (f64, f64),
    mass_flow: f64,
    mass_drop: f64,
    lip_flow: f64,
}

impl Tract {
    fn new(build: &Build, shape: &Shape) -> Self {
        let mut tract = Self {
            tubes: build.tubes,
            out: [0.0; TUBES],
            back: [0.0; TUBES],
            joints: [0.0; TUBES],
            keeps: (-PI * LOSS * build.step).exp(),
            first: 0.0,
            last: 0.0,
            air: (0.0, 0.0),
            mass_flow: 0.0,
            mass_drop: 0.0,
            lip_flow: 0.0,
        };
        tract.bend(build, shape);
        tract
    }

    fn bend(&mut self, build: &Build, shape: &Shape) {
        for i in 1..self.tubes {
            // `(A₋ − A₊)/(A₋ + A₊)`, from the areas' logarithms.
            self.joints[i] = (0.5 * (shape[i - 1] - shape[i])).tanh();
        }
        let lips = shape[self.tubes - 1].exp();
        self.first = DENSITY * SPEED / shape[0].exp();
        self.last = DENSITY * SPEED / lips;
        let (resistance, mass) = open_air(lips);
        self.air = (1.0 / resistance, 0.5 * build.step / mass);
    }

    /// One step, with `enters` the wave that leaves the folds. Gives how fast the flow out of
    /// the lips grew, which is what is heard far off.
    fn step(&mut self, enters: f64) -> f64 {
        let n = self.tubes;
        let arrives = self.out[n - 1] * self.keeps;
        // At the lips, `p = 2·arrives − Z·flow`, and the flow is the resistance's and the mass's.
        let (leak, grows) = self.air;
        let held = self.mass_flow + grows * self.mass_drop;
        let p = (2.0 * arrives - self.last * held) / (1.0 + self.last * (leak + grows));
        self.mass_flow = held + grows * p;
        self.mass_drop = p;
        let flow = leak * p + self.mass_flow;
        let returns = p - arrives;

        let mut carried = enters;
        for i in 0..n {
            // What came to the joint before tube `i` from the left is in `carried`.
            let from_left = std::mem::replace(&mut carried, self.out[i] * self.keeps);
            if i == 0 {
                self.out[0] = from_left;
                continue;
            }
            let from_right = self.back[i] * self.keeps;
            let turned = self.joints[i] * (from_left - from_right);
            self.out[i] = from_left + turned;
            self.back[i - 1] = from_right + turned;
        }
        self.back[n - 1] = returns;
        flow - std::mem::replace(&mut self.lip_flow, flow)
    }

    /// The wave at the folds.
    fn returning(&self) -> f64 {
        self.back[0] * self.keeps
    }
}

/// One singer.
#[derive(Clone, Debug)]
struct Singer {
    cfg: VoiceConfig,
    build: Build,
    tract: Tract,
    shape: Shape,
    /// The vowels of the note, as shapes.
    sings: Vec<Shape>,
    note: Option<(usize, ScoreNote)>,
    /// Seconds into the note, how long it is, and how long this singer waits.
    age: f64,
    lasts: f64,
    late: f64,
    hertz: f64,
    aims: f64,
    glide: f64,
    phase: f64,
    /// Turns the folds make in a step of the tract.
    turns: f64,
    vibrato_phase: f64,
    /// The breath's pressure now and where it is going, and how loose the folds are held.
    breath: f64,
    pushes: f64,
    apart: f64,
    until_look: usize,
    /// Samples since the breath ran out.
    quiet: usize,
    drift: OuDrift,
    cents: f64,
    rng: Rng,
    jet_noise: [f64; 2],
    down: Oversampler4x,
    dc: DcBlocker,
    pan: [f64; 2],
    rate: f64,
}

impl Singer {
    fn new(cfg: &VoiceConfig, alone: bool, spread: f64, rate: f64, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let unlike = if alone { 0.0 } else { 1.0 };
        let mut cfg = *cfg;
        cfg.vibrato[0] *= 1.0 + 0.08 * unlike * rng.bipolar();
        cfg.vibrato[1] *= 1.0 + 0.3 * unlike * rng.bipolar();
        let build = Build::new(&cfg, 1.0 + 0.04 * unlike * rng.bipolar(), rate);
        let shape = build.shape(&[0.0; BENDS]);
        let angle = 0.25 * PI * (1.0 + unlike * spread.clamp(0.0, 1.0) * rng.bipolar());
        Self {
            build,
            tract: Tract::new(&build, &shape),
            shape,
            sings: Vec::with_capacity(4),
            note: None,
            age: 0.0,
            lasts: 1.0,
            late: 0.03 * unlike * rng.uniform(),
            hertz: 220.0,
            aims: 220.0,
            glide: 1.0,
            phase: 0.0,
            turns: 0.0,
            vibrato_phase: rng.uniform() * unlike,
            breath: 0.0,
            pushes: 0.0,
            apart: 1.0,
            until_look: 0,
            quiet: usize::MAX / 2,
            drift: OuDrift::new(2.5, 1.0, HELD as f64 / rate, seed ^ 0x51_9E),
            cents: 9.0 * unlike * rng.bipolar(),
            rng,
            jet_noise: [0.0; 2],
            down: Oversampler4x::new(),
            dc: DcBlocker::new(rate),
            pan: [angle.cos(), angle.sin()],
            cfg,
            rate,
        }
    }

    fn start(&mut self, id: usize, note: &ScoreNote, lasts: f64) {
        let silent = self.breath < 0.02 * BREATH;
        self.sings.clear();
        let vowels: &[Vowel] = if note.sing.is_empty() {
            &[Vowel::A]
        } else {
            &note.sing
        };
        for vowel in vowels {
            self.sings.push(self.build.solve(*vowel, note.freq_hz));
        }
        self.aims = note.freq_hz.clamp(40.0, 1_500.0);
        // Joined notes slide; one after a silence starts where it is.
        let slide = if note.glide_ms > 0.0 {
            note.glide_ms * 0.001
        } else {
            0.045
        };
        self.glide = 1.0 - (-3.0 * HELD as f64 / (slide * self.rate)).exp();
        if silent {
            self.hertz = self.aims;
            self.shape = self.sings[0];
            self.apart = 1.0;
        }
        self.age = -self.late;
        self.lasts = lasts.max(0.02);
        self.note = Some((id, note.clone()));
    }

    /// Read the note's gestures, and bring the folds and the tract toward them.
    fn look(&mut self) {
        let toward = |tau: f64| 1.0 - (-(HELD as f64) / (tau * self.rate)).exp();
        let wander = self.drift.step();
        let mut cents = self.cents + 5.0 * wander;
        self.pushes = 0.0;
        let mut loose = 1.0;
        if let Some((_, note)) = &self.note
            && self.age >= 0.0
        {
            let through = (self.age / self.lasts).clamp(0.0, 1.0);
            let strength = note.velocity * note.expression.sample(through).max(0.0);
            // Seven times the breath from the softest to the loudest.
            self.pushes = if strength > 0.0 {
                BREATH * (0.15 + 0.85 * strength.min(1.2)) * (1.0 + 0.03 * wander)
            } else {
                0.0
            };
            // Loud and bright notes are sung with the folds pressed together.
            loose = (0.75 * self.cfg.breathiness + 0.4
                - 0.5 * strength.min(1.0)
                - 0.35 * (note.brightness - 0.55))
                .clamp(-0.45, 1.0);
            let own = note.vibrato[0] > 0.01 && note.vibrato[1] > 0.01;
            let [rate, depth, delay] = if own { note.vibrato } else { self.cfg.vibrato };
            let ramp = ((self.age - delay) / 0.3).clamp(0.0, 1.0);
            cents += depth * ramp * ramp * (TAU * self.vibrato_phase).sin();
            self.vibrato_phase = (self.vibrato_phase + rate * HELD as f64 / self.rate).fract();

            // Each vowel holds, then moves to the next over a tenth of a second or so.
            let place = through * self.sings.len() as f64;
            let sung = self.sings[(place as usize).min(self.sings.len() - 1)];
            let moves = toward(0.035);
            for (area, aim) in self.shape.iter_mut().zip(sung) {
                *area += (aim - *area) * moves;
            }
            self.tract.bend(&self.build, &self.shape);
        }
        self.apart += (loose - self.apart) * toward(0.02);
        self.breath += (self.pushes - self.breath) * toward(0.025);
        self.hertz += (self.aims - self.hertz) * self.glide;
        self.turns = self.hertz * 2f64.powf(cents / 1200.0) / (TWICE * self.rate);
    }

    /// The next sample, as pascals a metre away.
    fn step(&mut self) -> f64 {
        if self.until_look == 0 {
            self.until_look = HELD;
            self.look();
        }
        self.until_look -= 1;
        self.age += 1.0 / self.rate;
        if self.breath < 0.2 && self.pushes == 0.0 {
            // The tract rings for some hundredths of a second after the breath.
            self.quiet += 1;
            if self.quiet as f64 > 0.2 * self.rate {
                return 0.0;
            }
        } else {
            self.quiet = 0;
        }
        // The folds swing about half a millimetre in a gap shaped like a lens, wider with more breath and less at a high pitch,
        // their lower edges ahead of the upper: the gap is what the nearer pair leaves.
        let length = self.cfg.fold_mm * 1e-3;
        let swing = 0.045 * length * (self.breath / BREATH) / (1.0 + self.hertz / 900.0);
        let gap = 0.10 * self.cfg.breathiness * swing;
        let (turns, rate) = (self.turns, TWICE * self.rate);
        let (phase, tract, rng) = (&mut self.phase, &mut self.tract, &mut self.rng);
        let jet_noise = &mut self.jet_noise;
        let eddies = 1.0 - (-TAU * EDDIES / rate).exp();
        let (breath, apart, hiss) = (self.breath, self.apart, self.cfg.breathiness);
        let heard = self.down.process_2x(0.0, |_| {
            *phase = (*phase + turns).fract();
            // They part slowly and shut fast.
            let turned = TAU * *phase;
            let swung = turned - HASTE * turned.sin();
            let edge = |ahead: f64| apart + (swung + ahead).sin();
            let open = swing * edge(LEADS).min(edge(-LEADS)).max(0.0) + gap;
            let area = 4.0 / PI * length * open;
            // `a·U² + Z·U = D`: the jet's loss, and the tract's answer to the flow itself.
            let returning = tract.returning();
            let drop = breath - 2.0 * returning;
            let jet = 0.55 * DENSITY / (area * area).max(1e-18);
            let flow = 2.0 * drop
                / (tract.first + (tract.first * tract.first + 4.0 * jet * drop.abs()).sqrt());
            // The jet's eddies are large, so its noise falls off with pitch.
            jet_noise[0] += eddies * (rng.bipolar() - jet_noise[0]);
            jet_noise[1] += eddies * (jet_noise[0] - jet_noise[1]);
            let rough = 1.0 + 1.2 * hiss * jet_noise[1];
            DENSITY / (4.0 * PI) * rate * tract.step(returning + tract.first * flow * rough)
        });
        self.dc.process(heard)
    }
}

/// How far the folds' lower edges are ahead of the upper, in radians either way.
const LEADS: f64 = 0.5;

/// Hertz over which the noise of the breath falls off.
const EDDIES: f64 = 2_000.0;
/// How much faster the folds shut than they would on a plain swing.
const HASTE: f64 = 0.5;

/// The singers of a patch: each note is given to as many as sing together, joined to the note
/// before when that one is still held and there are no others free.
pub(crate) struct Voices {
    singers: Vec<Singer>,
    together: usize,
    /// Which note each group last took, and when, in order.
    taken: Vec<u64>,
    count: u64,
}

impl Voices {
    pub(crate) fn new(cfg: &VoiceConfig, parts: usize, spread: f64, rate: f64, seed: u64) -> Self {
        let together = cfg.singers.clamp(1, 16);
        let alone = together == 1 && parts == 1;
        let singers = (0..parts * together)
            .map(|i| {
                let own = seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                Singer::new(cfg, alone, spread, rate, own)
            })
            .collect();
        Self {
            singers,
            together,
            taken: vec![0; parts],
            count: 0,
        }
    }

    pub(crate) fn start(&mut self, id: usize, note: &ScoreNote, lasts: f64) {
        // Of the groups that are free, the one whose last note was nearest; with none free, the
        // one that has sung longest.
        let groups = self.singers.chunks(self.together).enumerate();
        let free = groups
            .filter(|(_, group)| group[0].note.is_none())
            .map(|(g, group)| (g, (group[0].aims / note.freq_hz).ln().abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let g = free.map_or_else(
            || {
                (0..self.taken.len())
                    .min_by_key(|g| self.taken[*g])
                    .unwrap_or(0)
            },
            |(g, _)| g,
        );
        self.count += 1;
        self.taken[g] = self.count;
        for singer in &mut self.singers[g * self.together..(g + 1) * self.together] {
            singer.start(id, note, lasts);
        }
    }

    pub(crate) fn stop(&mut self, id: usize) {
        for singer in &mut self.singers {
            if singer.note.as_ref().is_some_and(|(sung, _)| *sung == id) {
                singer.note = None;
            }
        }
    }

    pub(crate) fn step(&mut self) -> (f64, f64) {
        // Singers together add as powers do.
        let level = 1.8 / (self.together as f64).sqrt();
        self.singers.iter_mut().fold((0.0, 0.0), |(l, r), singer| {
            let y = singer.step() * level;
            (l + y * singer.pan[0], r + y * singer.pan[1])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 48_000.0;

    fn size(signal: &[f64], hertz: f64, rate: f64) -> f64 {
        let (re, im) = signal
            .iter()
            .enumerate()
            .fold((0.0, 0.0), |(re, im), (n, x)| {
                let (sin, cos) = (TAU * hertz * n as f64 / rate).sin_cos();
                (re + x * cos, im + x * sin)
            });
        re.hypot(im)
    }

    const VOWELS: [Vowel; 10] = [
        Vowel::A,
        Vowel::E,
        Vowel::I,
        Vowel::O,
        Vowel::U,
        Vowel::Ae,
        Vowel::Ih,
        Vowel::Oo,
        Vowel::Uh,
        Vowel::Er,
    ];

    /// The tract worked out for each vowel, struck at the folds, rings at the resonances
    /// Peterson and Barney measured.
    #[test]
    fn each_vowel_rings_where_it_was_measured() {
        for ring in [0.0, 0.7] {
            let cfg = VoiceConfig {
                tract_cm: 17.5,
                ring,
                ..VoiceConfig::default()
            };
            let build = Build::new(&cfg, 1.0, RATE);
            for vowel in VOWELS {
                let shape = build.solve(vowel, 100.0);
                let mut tract = Tract::new(&build, &shape);
                let rung: Vec<f64> = (0..9_600)
                    .map(|n| {
                        let struck = if n == 0 { 1.0 } else { 0.0 };
                        let back = tract.returning();
                        tract.step(back + struck)
                    })
                    .collect();
                let found = vowel.formants().map(|wanted| {
                    (-120..=120)
                        .map(|k| wanted * (1.0 + 0.001 * f64::from(k)))
                        .max_by(|a, b| {
                            size(&rung, *a, 2.0 * RATE).total_cmp(&size(&rung, *b, 2.0 * RATE))
                        })
                        .unwrap()
                });
                println!("{ring} {vowel:?}: {found:.0?} for {:?}", vowel.formants());
                for (found, wanted) in found.iter().zip(vowel.formants()) {
                    assert!(
                        (found / wanted - 1.0).abs() < 0.04,
                        "{vowel:?} {found} {wanted}"
                    );
                }
            }
        }
    }

    /// With the folds shut, the tract never holds more than it did a step before.
    #[test]
    fn a_struck_tract_only_dies_away() {
        let build = Build::new(&VoiceConfig::default(), 1.0, RATE);
        let shape = build.solve(Vowel::I, 100.0);
        let areas = shape.map(f64::exp);
        let mut tract = Tract::new(&build, &shape);
        let mut last = f64::MAX;
        for n in 0..20_000 {
            let back = tract.returning();
            tract.step(back + if n == 0 { 1.0 } else { 0.0 });
            let waves: f64 = (0..tract.tubes)
                .map(|i| {
                    let area = areas[i];
                    area * (tract.out[i].powi(2) + tract.back[i].powi(2))
                })
                .sum();
            let grows = tract.air.1;
            let moving = tract.mass_flow + grows * tract.mass_drop;
            let air = 0.25 * moving * moving / grows * DENSITY * SPEED;
            let energy = waves + air;
            assert!(energy <= last * (1.0 + 1e-12), "{n}: {energy} after {last}");
            last = energy;
        }
    }

    fn sung(cfg: &VoiceConfig, note: &ScoreNote, seconds: f64) -> Vec<f64> {
        let mut voices = Voices::new(cfg, 1, 0.0, RATE, 7);
        voices.start(0, note, seconds);
        (0..(seconds * RATE) as usize)
            .map(|_| voices.step().0)
            .collect()
    }

    /// The narrow tube above the folds gathers the upper resonances: the singer's formant.
    #[test]
    fn a_trained_voice_rings_near_three_kilohertz() {
        let band = |ring: f64, vowel: Vowel| {
            let cfg = VoiceConfig {
                ring,
                vibrato: [0.0, 0.0, 0.0],
                ..VoiceConfig::default()
            };
            // Over several pitches, so that it does not hang on where one's harmonics fall.
            let (mut above, mut below) = (0.0, 0.0);
            for hertz in [98.0, 104.0, 110.0, 117.0, 123.0, 131.0] {
                let note = ScoreNote::new(0.0, 0.6, hertz, 0.8).with_vowels(&[vowel]);
                let y = sung(&cfg, &note, 0.6);
                for k in 1..(4_200.0 / hertz) as usize {
                    let power = size(&y[9_600..], hertz * k as f64, RATE).powi(2);
                    match hertz * k as f64 {
                        ..1_000.0 => below += power,
                        2_800.0.. => above += power,
                        _ => {}
                    }
                }
            }
            10.0 * (above / below).log10()
        };
        for vowel in [Vowel::A, Vowel::E, Vowel::I, Vowel::Ae] {
            let (plain, trained) = (band(0.0, vowel), band(1.0, vowel));
            println!("ring, {vowel:?}: {plain} dB to {trained} dB");
            assert!(trained > plain + 2.5, "{vowel:?} {plain} {trained}");
        }
    }

    /// The pitch is the note's, and singing louder brightens as well as it swells.
    #[test]
    fn a_voice_is_in_tune_and_brightens_with_breath() {
        let cfg = VoiceConfig {
            vibrato: [0.0, 0.0, 0.0],
            ..VoiceConfig::default()
        };
        for hertz in [98.0, 220.0, 440.0, 880.0] {
            let y = sung(&cfg, &ScoreNote::new(0.0, 1.0, hertz, 0.7), 1.5);
            let best = (-300..=300)
                .map(|k| hertz * 2f64.powf(f64::from(k) / 12_000.0 * 2.0))
                .max_by(|a, b| {
                    size(&y[24_000..], *a, RATE).total_cmp(&size(&y[24_000..], *b, RATE))
                })
                .unwrap();
            let cents = 1200.0 * (best / hertz).log2();
            println!("{hertz}: {cents} cents");
            assert!(cents.abs() < 12.0, "{hertz}: {cents}");
        }
        let loudness = |velocity: f64| {
            let y = sung(&cfg, &ScoreNote::new(0.0, 1.0, 196.0, velocity), 1.0);
            let of = |k: usize| size(&y[24_000..], 196.0 * k as f64, RATE);
            let highs = (10..20).map(|k| of(k).powi(2)).sum::<f64>().sqrt();
            (y.iter().fold(0f64, |m, x| m.max(x.abs())), highs / of(1))
        };
        let (soft, loud) = (loudness(0.2), loudness(1.0));
        println!("soft {soft:?} loud {loud:?}");
        assert!(
            loud.0 > 3.0 * soft.0 && loud.1 > 1.5 * soft.1,
            "{soft:?} {loud:?}"
        );
    }
}
