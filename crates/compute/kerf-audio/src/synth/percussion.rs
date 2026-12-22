//! Drums and cymbals from their size, weight and tuning.
//!
//! A drum is two circular membranes with the air between them; a cymbal is a flat circular plate
//! with a free edge. Each is a bank of its own modes, and what makes it more than that (the
//! stick, the snare wires, the air spring, the tension a deep stroke adds) is a potential energy
//! over the modes. Every potential is kept as half a square, so a step solves one small linear
//! system, whose size is the number of things touching, and the energy never grows (Ducceschi,
//! Bilbao, Willemsen & Serafin, *J. Acoust. Soc. Am.* 149, 2021).
//!
//! What it leaves out: a cymbal's bow and the exchange between its modes that turns a hard crash
//! into a wash, so cymbals are for sticks at ordinary strength; the shell; and above the lowest
//! modes one mode stands for several neighbours.

use std::f64::consts::{PI, TAU};

use kerf_geom::linalg::{lanes_dot, solve_spd};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

mod disc;

use self::disc::{disc_modes, over_radius, radiated, sent_out, Shape};
use super::dsp::Rng;
use super::score::ScoreNote;

const AIR_DENSITY: f64 = 1.2;
const AIR_SPEED: f64 = 343.0;
/// How far off the axis the listener sits, in radians, and turned from the player's stroke.
const LISTENER: (f64, f64) = (0.7, 0.5);
/// Where a head's microphone stands: metres off it, and its share of the radius.
const CLOSE: (f64, f64) = (0.05, 0.7);
/// Metres from there to where the stick lands.
const TO_STROKE: f64 = 0.15;
/// The modes a drum head is given, and a cymbal; the lowest [`KEPT`] are all there.
const HEAD_MODES: usize = 130;
const PLATE_MODES: usize = 240;
const KEPT: usize = 40;
const HIGHEST_HZ: f64 = 15_000.0;
/// Poisson's ratio of polyester film.
const FILM_POISSON: f64 = 0.38;
/// Natural frequency of what holds a rattling part against the body.
const RATTLE_HZ: f64 = 60.0;

/// One stretched head.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DrumHead {
    /// The lowest tone of the head alone, with the air it carries.
    pub tune_hz: f64,
    /// kg/m²: about 0.26 for a thin film, 0.7 for a two-ply kick head.
    pub area_density: f64,
    /// Young's modulus times thickness, N/m: how far a deep stroke raises the pitch.
    pub stretch: f64,
    /// Loss factor of the film.
    pub loss: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PercussionBody {
    Drum {
        radius: f64,
        /// How deep the shell is, metres.
        depth: f64,
        batter: DrumHead,
        resonant: DrumHead,
        /// How much of the air spring between the heads is left: 1 in a closed shell, less where
        /// a hole in the far head lets it out.
        air: f64,
        /// How much of each head its own microphone takes, the struck one first. When both heads
        /// move the same way the two hear opposite pressures, so a negative second one (its
        /// polarity turned, as on a snare's lower microphone) keeps the lowest tone.
        mics: [f64; 2],
    },
    Cymbal {
        radius: f64,
        thickness: f64,
        density: f64,
        young: f64,
        poisson: f64,
        loss: f64,
    },
}

/// Loose parts held against the body, which they leave and hit again: snare wires on the far
/// head, or the lower cymbal of a hi-hat.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rattle {
    pub count: usize,
    /// kg, of each.
    pub mass: f64,
    /// N/m where they touch.
    pub stiffness: f64,
    /// N each is pressed on with.
    pub preload: f64,
}

/// A way to play a piece, and the note that asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stroke {
    /// MIDI note.
    pub key: f64,
    /// Where it lands, from the middle (0) to the rim (1).
    pub at: f64,
    /// kg of the stick or beater that take part, a fraction of its weight as it turns in the
    /// hand; a heavier one rides the head down and is thrown back with what it brought.
    pub mass: f64,
    /// N/m^1.5 at a middling brightness; a softer tip is a smaller number.
    pub stiffness: f64,
    /// m/s at full velocity.
    pub speed: f64,
    /// Damping laid on the body while it sounds, 1/s: a foot closing a hi-hat, a hand.
    pub grip: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PercussionPiece {
    pub body: PercussionBody,
    #[serde(default)]
    pub rattle: Option<Rattle>,
    pub strokes: Vec<Stroke>,
    /// Tape, a pillow, a felt strip: damping on every mode, 1/s.
    #[serde(default)]
    pub damping: f64,
    pub gain: f64,
    /// -1 left to 1 right.
    #[serde(default)]
    pub pan: f64,
}

impl PercussionPiece {
    fn head(tune_hz: f64, area_density: f64) -> DrumHead {
        DrumHead {
            tune_hz,
            area_density,
            stretch: 3.5e9 * area_density / 1390.0,
            loss: 0.012,
        }
    }

    /// 22 × 16 inch bass drum with a felt beater.
    pub fn kick() -> Self {
        Self {
            body: PercussionBody::Drum {
                radius: 0.28,
                depth: 0.40,
                batter: Self::head(48.0, 0.55),
                resonant: Self::head(56.0, 0.35),
                air: 0.25,
                mics: [0.25, -1.0],
            },
            rattle: None,
            strokes: vec![Stroke {
                key: 36.0,
                at: 0.12,
                mass: 0.05,
                stiffness: 4.0e6,
                speed: 3.0,
                grip: 0.0,
            }],
            damping: 7.0,
            gain: 0.033,
            pan: 0.0,
        }
    }

    /// 14 × 5.5 inch snare drum, wires on.
    pub fn snare() -> Self {
        Self {
            body: PercussionBody::Drum {
                radius: 0.178,
                depth: 0.14,
                batter: Self::head(185.0, 0.35),
                resonant: Self::head(260.0, 0.105),
                air: 1.0,
                mics: [1.0, -0.8],
            },
            rattle: Some(Rattle {
                count: 14,
                mass: 0.8e-3,
                stiffness: 2.0e7,
                preload: 0.25,
            }),
            strokes: vec![Stroke {
                key: 38.0,
                at: 0.18,
                mass: 0.009,
                stiffness: 1.0e8,
                speed: 5.0,
                grip: 0.0,
            }],
            damping: 6.0,
            gain: 0.0036,
            pan: 0.05,
        }
    }

    /// A tom of `inches` across, `tune_hz` at rest.
    pub fn tom(key: f64, inches: f64, tune_hz: f64, pan: f64) -> Self {
        let radius = 0.0127 * inches;
        Self {
            body: PercussionBody::Drum {
                radius,
                depth: 1.5 * radius,
                batter: Self::head(tune_hz, 0.35),
                resonant: Self::head(1.12 * tune_hz, 0.26),
                air: 1.0,
                mics: [1.0, -0.25],
            },
            rattle: None,
            strokes: vec![Stroke {
                key,
                at: 0.3,
                mass: 0.008,
                stiffness: 5.0e7,
                speed: 4.0,
                grip: 0.0,
            }],
            damping: 1.5,
            gain: 0.012,
            pan,
        }
    }

    fn bronze(inches: f64, thickness: f64) -> PercussionBody {
        PercussionBody::Cymbal {
            radius: 0.0127 * inches,
            thickness,
            density: 8600.0,
            young: 1.0e11,
            poisson: 0.34,
            loss: 6.0e-4,
        }
    }

    /// 14 inch hi-hat: 42 closed, 46 open. The next stroke's foot damps what still rings.
    pub fn hi_hat() -> Self {
        let stroke = |key, grip| Stroke {
            key,
            at: 0.85,
            mass: 0.012,
            stiffness: 8.0e7,
            speed: 5.0,
            grip,
        };
        Self {
            body: Self::bronze(14.0, 1.0e-3),
            rattle: Some(Rattle {
                count: 6,
                mass: 0.02,
                stiffness: 2.0e6,
                preload: 0.3,
            }),
            strokes: vec![stroke(42.0, 55.0), stroke(46.0, 5.0)],
            damping: 0.0,
            gain: 1.6,
            pan: -0.35,
        }
    }

    /// 20 inch ride: 51 on the bow, 53 near the bell.
    pub fn ride() -> Self {
        let stroke = |key, at| Stroke {
            key,
            at,
            mass: 0.012,
            stiffness: 1.2e8,
            speed: 4.0,
            grip: 0.0,
        };
        Self {
            body: Self::bronze(20.0, 2.0e-3),
            rattle: None,
            strokes: vec![stroke(51.0, 0.62), stroke(53.0, 0.15)],
            damping: 0.6,
            gain: 0.7,
            pan: 0.4,
        }
    }
}

/// Something that touches: `contact = c·u + …`, and the root of twice its energy.
#[derive(Clone, Debug)]
struct Link {
    /// How much each degree of freedom moves it.
    c: Vec<f64>,
    stiffness: f64,
    law: Law,
    psi: f64,
    /// This step's `dψ/ds`, or nothing when it does not touch.
    slope: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Law {
    /// A linear spring both ways: the air.
    Spring,
    /// `K s^1.5` with Hunt and Crossley's loss, in seconds per metre, pushing only.
    Touch(f64),
}

/// The tension a head gains by being stretched: `ψ = root Σ k² u²` over its modes.
#[derive(Clone, Debug)]
struct Tension {
    from: usize,
    k_sq: Vec<f64>,
    root: f64,
    psi: f64,
}

/// One piece of a kit, ringing. Each mode has unit mass.
#[derive(Clone, Debug)]
struct Instrument {
    piece: PercussionPiece,
    step: f64,
    omega_sq: Vec<f64>,
    loss: Vec<f64>,
    /// `1 / (1/h² + σ/h + ω²/4)`.
    inverse: Vec<f64>,
    /// A constant push on each degree of freedom.
    push: Vec<f64>,
    now: Vec<f64>,
    before: Vec<f64>,
    /// Sound pressure at one metre per unit of acceleration.
    heard: Vec<f64>,
    shapes: Vec<Shape>,
    /// The stick, always the last degree of freedom, and the last link.
    links: Vec<Link>,
    tensions: Vec<Tension>,
    /// `c_i · inverse · c_j`.
    shared: Vec<f64>,
    grip: f64,
    striking: bool,
    asleep: bool,
    rest: Vec<f64>,
    rest_psi: Vec<f64>,
    age: usize,
    pan: [f64; 2],
    work: Work,
}

#[derive(Clone, Debug, Default)]
struct Work {
    free: Vec<f64>,
    active: Vec<usize>,
    stretch: Vec<Vec<f64>>,
    matrix: Vec<f64>,
    right: Vec<f64>,
}

impl Instrument {
    fn new(piece: &PercussionPiece, sample_rate: f64) -> Self {
        let step = 1.0 / sample_rate;
        let angle = 0.25 * PI * (piece.pan.clamp(-1.0, 1.0) + 1.0);
        let mut it = Self {
            piece: piece.clone(),
            step,
            omega_sq: Vec::new(),
            loss: Vec::new(),
            inverse: Vec::new(),
            push: Vec::new(),
            now: Vec::new(),
            before: Vec::new(),
            heard: Vec::new(),
            shapes: Vec::new(),
            links: Vec::new(),
            tensions: Vec::new(),
            shared: Vec::new(),
            grip: 0.0,
            striking: false,
            asleep: false,
            rest: Vec::new(),
            rest_psi: Vec::new(),
            age: 0,
            pan: [angle.cos(), angle.sin()],
            work: Work::default(),
        };
        // Displacements all count downwards, away from the stick. `rattled` is where the modes
        // begin that loose parts touch.
        let mut moved = Vec::new();
        let (radius, rattled) = match piece.body {
            PercussionBody::Drum {
                radius,
                depth,
                batter,
                resonant,
                air,
                mics,
            } => {
                let radius = radius.max(0.02);
                moved.extend(it.add_head(&batter, radius, -mics[0]));
                let far = it.shapes.len();
                moved.extend(it.add_head(&resonant, radius, mics[1]).iter().map(|a| -a));
                let volume = PI * radius * radius * depth.max(0.01);
                it.links.push(Link {
                    c: moved,
                    stiffness: air.max(0.0) * AIR_DENSITY * AIR_SPEED * AIR_SPEED / volume,
                    law: Law::Spring,
                    psi: 0.0,
                    slope: 0.0,
                });
                (radius, far)
            }
            PercussionBody::Cymbal {
                radius,
                thickness,
                density,
                young,
                poisson,
                loss,
            } => {
                let radius = radius.max(0.02);
                let speed =
                    thickness * (young / (12.0 * density * (1.0 - poisson * poisson))).sqrt();
                let modes = disc_modes(
                    radius,
                    |_| density * thickness,
                    |k| speed * k * k,
                    Some(poisson),
                    PLATE_MODES,
                );
                it.add_modes(&modes, radius, loss, -1.0, None);
                (radius, 0)
            }
        };
        let modes = it.shapes.len();
        if let Some(rattle) = piece.rattle {
            let drum = matches!(piece.body, PercussionBody::Drum { .. });
            for i in 0..rattle.count.min(16) {
                let share = (i as f64 + 0.5) / rattle.count.min(16) as f64;
                // Snare wires cross the head; a cymbal's partner touches round its edge.
                let (r, turn) = if drum {
                    let x = 1.7 * share - 0.85;
                    (x.abs(), if x < 0.0 { 0.6 + PI } else { 0.6 })
                } else {
                    (0.95, 2.4 * i as f64 + 0.4)
                };
                let mass = rattle.mass.max(1e-5);
                let mut c = vec![0.0; it.omega_sq.len() + 1];
                for (k, shape) in it.shapes.iter().enumerate().skip(rattled) {
                    c[k] = shape.at(r, turn);
                }
                c[it.omega_sq.len()] = -mass.sqrt().recip();
                it.links.push(Link {
                    c,
                    stiffness: rattle.stiffness,
                    law: Law::Touch(0.4),
                    psi: 0.0,
                    slope: 0.0,
                });
                it.omega_sq.push((TAU * RATTLE_HZ).powi(2));
                it.loss.push(12.0);
                it.push.push(-rattle.preload / mass.sqrt());
                it.heard.push(0.0);
            }
        }
        // The stick.
        it.omega_sq.push(0.0);
        it.loss.push(0.0);
        it.push.push(0.0);
        it.heard.push(0.0);
        it.links.push(Link {
            c: Vec::new(),
            stiffness: 0.0,
            law: Law::Touch(0.1),
            psi: 0.0,
            slope: 0.0,
        });
        let size = it.omega_sq.len();
        it.links.iter_mut().for_each(|l| l.c.resize(size, 0.0));
        it.push.resize(size, 0.0);
        it.now = vec![0.0; size];
        it.before = vec![0.0; size];
        debug_assert!(modes < size && radius > 0.0);

        // Let what is pressed on settle, so that nothing sounds before it is struck.
        if piece.rattle.is_some() {
            it.prepare(400.0);
            for _ in 0..(0.12 * sample_rate) as usize {
                it.advance();
            }
        }
        it.before.copy_from_slice(&it.now);
        it.rest = it.now.clone();
        it.rest_psi = it.links.iter().map(|l| l.psi).collect();
        it.prepare(0.0);
        it.asleep = true;
        it
    }

    /// Add one head and return how much air each of its modes moves.
    fn add_head(&mut self, head: &DrumHead, radius: f64, level: f64) -> Vec<f64> {
        let mass = head.area_density.max(0.02);
        // A membrane slower than sound carries air `ρ/k` deep on either side.
        let loaded = |k: f64| mass + 2.0 * AIR_DENSITY / k;
        let lowest = 2.404_825_557_695_773 / radius;
        let tension = (TAU * head.tune_hz / lowest).powi(2) * loaded(lowest);
        let modes = disc_modes(
            radius,
            loaded,
            |k| k * (tension / loaded(k)).sqrt(),
            None,
            HEAD_MODES,
        );
        let from = self.shapes.len();
        self.add_modes(&modes, radius, head.loss, level, Some(CLOSE));
        // `I = ∫|∇w|² dA = Σ k² u² / ρ`. Shared evenly over the head it is a strain of `I / 4A` both
        // ways, a tension of `E h I / 4 A (1 − ν)`, and an energy of `E h I² / 16 A (1 − ν)`.
        let area = PI * radius * radius;
        self.tensions.push(Tension {
            from,
            k_sq: modes.iter().map(|(k, ..)| k * k / loaded(*k)).collect(),
            root: (head.stretch.max(0.0) / (8.0 * area * (1.0 - FILM_POISSON))).sqrt(),
            psi: 0.0,
        });
        modes
            .iter()
            .map(|(_, _, shape, _)| match shape.order {
                0 => TAU * radius * radius * over_radius(shape.lambda, |r| shape.radial(r)),
                _ => 0.0,
            })
            .collect()
    }

    fn add_modes(
        &mut self,
        modes: &[(f64, f64, Shape, f64)],
        radius: f64,
        loss: f64,
        level: f64,
        close: Option<(f64, f64)>,
    ) {
        // A cymbal gives off sound on both sides, a head outwards only.
        let sides = if close.is_some() { 1.0 } else { 2.0 };
        for (_, omega, shape, stands_for) in modes {
            // The bilinear step sounds at the frequency asked for.
            let warped = 2.0 / self.step * (0.5 * self.step * omega).tan();
            self.omega_sq.push(warped * warped);
            self.loss.push(
                0.5 * loss * omega + self.piece.damping + sides * radiated(shape, radius, *omega),
            );
            let azimuth = (shape.order as f64 * LISTENER.1).cos();
            let pressure = match close {
                None => azimuth * sent_out(shape, radius, *omega, LISTENER.0) / TAU,
                // Near a head slower than sound the pressure is `ρ/k` of its acceleration, and
                // dies out `1/k` away from it. What a sharp blow sends further is the air it
                // displaces at once, `F/σ`, which the round modes add up to.
                Some((off, r)) => {
                    let k = shape.lambda / radius;
                    let hugging = (-k * off).exp();
                    let displaced = match shape.order {
                        0 => sent_out(shape, radius, 0.0, 0.0),
                        _ => 0.0,
                    };
                    azimuth * shape.radial(r) * hugging / k
                        + displaced * (1.0 - hugging) / (TAU * TO_STROKE)
                }
            };
            self.heard.push(level * AIR_DENSITY * pressure);
            // One mode struck for several takes their force together.
            self.shapes.push(Shape {
                scale: shape.scale * stands_for.sqrt(),
                ..*shape
            });
        }
        self.push.resize(self.omega_sq.len(), 0.0);
    }

    /// Work out what a step reuses, with `grip` more damping on the body.
    fn prepare(&mut self, grip: f64) {
        self.grip = grip;
        let h = self.step;
        let modes = self.shapes.len();
        self.inverse = (0..self.omega_sq.len())
            .map(|i| {
                let loss = self.loss[i] + if i < modes { grip } else { 0.0 };
                1.0 / (1.0 / (h * h) + loss / h + 0.25 * self.omega_sq[i])
            })
            .collect();
        let n = self.links.len();
        self.shared = vec![0.0; n * n];
        let eased: Vec<Vec<f64>> = self
            .links
            .iter()
            .map(|l| l.c.iter().zip(&self.inverse).map(|(c, d)| c * d).collect())
            .collect();
        for (i, eased) in eased.iter().enumerate() {
            for (j, link) in self.links.iter().enumerate() {
                self.shared[i * n + j] = lanes_dot(eased, &link.c);
            }
        }
    }

    fn strike(&mut self, stroke: &Stroke, note: &ScoreNote, spread: f64, rng: &mut Rng) {
        self.asleep = false;
        self.age = 0;
        // No two strokes land alike.
        let at = (stroke.at + 1.6 * spread * rng.normal()).abs().min(0.97);
        let turn = 1.6 * spread * rng.normal();
        let mass = stroke.mass.max(1e-3);
        let stick = self.now.len() - 1;
        let link = self.links.last_mut().expect("the stick is always there");
        for (c, shape) in link.c.iter_mut().zip(&self.shapes) {
            *c = -shape.at(at, turn);
        }
        if let PercussionBody::Drum { .. } = self.piece.body {
            // Only the near head.
            let near = self.tensions[1].from;
            link.c[near..stick].iter_mut().for_each(|c| *c = 0.0);
        } else {
            link.c[self.shapes.len()..stick]
                .iter_mut()
                .for_each(|c| *c = 0.0);
        }
        link.c[stick] = mass.sqrt().recip();
        link.stiffness = stroke.stiffness * 30f64.powf(note.brightness.clamp(0.0, 1.0) - 0.55);
        link.psi = 0.0;
        let speed = stroke.speed * note.velocity.clamp(0.0, 1.0);
        // It starts on the surface, moving in.
        let surface = -lanes_dot(&link.c[..stick], &self.now[..stick]);
        self.now[stick] = surface * mass.sqrt();
        self.before[stick] = self.now[stick] - speed * self.step * mass.sqrt();
        self.striking = true;
        self.prepare(stroke.grip);
    }

    /// One sample of sound pressure.
    fn advance(&mut self) -> f64 {
        let h = self.step;
        let rate_sq = 1.0 / (h * h);
        let work = &mut self.work;
        // Where every part would go with nothing touching: `free = u⁺ − u⁻`.
        work.free.clear();
        work.free.extend((0..self.now.len()).map(|i| {
            let (u, v) = (self.now[i], self.before[i]);
            (2.0 * rate_sq * (u - v) - 0.5 * self.omega_sq[i] * (u + v) + self.push[i])
                * self.inverse[i]
        }));

        let links = self.links.len();
        work.active.clear();
        for (j, link) in self.links.iter_mut().enumerate() {
            if j == links - 1 && !self.striking {
                continue;
            }
            link.slope = match link.law {
                Law::Spring => link.stiffness.sqrt(),
                Law::Touch(_) => {
                    let s = lanes_dot(&link.c, &self.now);
                    if s <= 0.0 {
                        // What the root still held when they parted is lost, never given back.
                        link.psi = 0.0;
                        continue;
                    }
                    // V = K s^2.5 / 2.5 = ψ²/2.
                    (1.25 * link.stiffness).sqrt() * s.powf(0.25)
                }
            };
            work.active.push(j);
        }
        // Rows: the heads' tension first, then the links that touch.
        let heads = self.tensions.len();
        work.stretch.resize(heads, Vec::new());
        for (tension, row) in self.tensions.iter().zip(&mut work.stretch) {
            row.clear();
            row.extend(
                tension
                    .k_sq
                    .iter()
                    .zip(&self.now[tension.from..])
                    .map(|(k, u)| 2.0 * tension.root * k * u),
            );
        }
        let size = heads + work.active.len();
        work.matrix.clear();
        work.matrix.resize(size * size, 0.0);
        work.right.clear();
        work.right.resize(size, 0.0);
        // `weight` is how much force a unit of closing brings, whose root scales the system to a
        // symmetric one; `held` is the force of what is stored already.
        let weight = |links: &[Link], active: &[usize], row: usize| -> (f64, f64) {
            if row < heads {
                return (0.25, self.tensions[row].psi);
            }
            let link = &links[active[row - heads]];
            let lossy = match link.law {
                Law::Spring => 0.0,
                // F = K s^1.5 (1 + λ ṡ), and K s^1.5 = slope² s · 0.8.
                Law::Touch(loss) => {
                    let s = (link.slope / (1.25 * link.stiffness).sqrt()).powi(4);
                    loss * 0.8 * link.slope * link.slope * s / (2.0 * h)
                }
            };
            (
                0.25 * link.slope * link.slope + lossy,
                link.slope * link.psi,
            )
        };
        let between = |stretch: &[Vec<f64>], active: &[usize], a: usize, b: usize| -> f64 {
            match (a < heads, b < heads) {
                (true, true) if a != b => 0.0,
                (true, true) => {
                    let from = self.tensions[a].from;
                    stretch[a]
                        .iter()
                        .zip(&self.inverse[from..])
                        .map(|(g, d)| g * g * d)
                        .sum()
                }
                (true, false) => {
                    let from = self.tensions[a].from;
                    let c = &self.links[active[b - heads]].c[from..];
                    stretch[a]
                        .iter()
                        .zip(&self.inverse[from..])
                        .zip(c)
                        .map(|((g, d), c)| g * d * c)
                        .sum()
                }
                (false, true) => 0.0,
                (false, false) => self.shared[active[a - heads] * links + active[b - heads]],
            }
        };
        let mut scales = [(0.0f64, 0.0f64); 24];
        for (row, scale) in scales.iter_mut().enumerate().take(size) {
            let (w, held) = weight(&self.links, &work.active, row);
            *scale = (w.sqrt(), held);
        }
        for a in 0..size {
            for b in a..size {
                let shared = between(&work.stretch, &work.active, a, b);
                work.right[a] -= shared * scales[b].1;
                if a != b {
                    work.right[b] -= shared * scales[a].1;
                }
                let entry = scales[a].0 * shared * scales[b].0;
                work.matrix[a * size + b] = entry;
                work.matrix[b * size + a] = entry;
            }
            work.matrix[a * size + a] += 1.0;
            work.right[a] += if a < heads {
                let from = self.tensions[a].from;
                lanes_dot(
                    &work.stretch[a],
                    &work.free[from..from + work.stretch[a].len()],
                )
            } else {
                lanes_dot(&self.links[work.active[a - heads]].c, &work.free)
            };
        }
        for (right, scale) in work.right.iter_mut().zip(&scales) {
            *right *= scale.0;
        }
        solve_spd(&mut work.matrix, size, &mut work.right);
        for (row, closing) in work.right.iter().enumerate() {
            let (scale, held) = scales[row];
            let force = held + scale * closing;
            // The solved unknown is `scale · closing`.
            let closed = if scale > 0.0 { closing / scale } else { 0.0 };
            if row < heads {
                let tension = &mut self.tensions[row];
                for ((free, g), d) in work.free[tension.from..]
                    .iter_mut()
                    .zip(&work.stretch[row])
                    .zip(&self.inverse[tension.from..])
                {
                    *free -= g * d * force;
                }
                tension.psi += 0.5 * closed;
            } else {
                let link = &mut self.links[work.active[row - heads]];
                for ((free, c), d) in work.free.iter_mut().zip(&link.c).zip(&self.inverse) {
                    *free -= c * d * force;
                }
                link.psi += 0.5 * link.slope * closed;
            }
        }

        let mut sound = 0.0;
        for i in 0..self.now.len() {
            let (u, v) = (self.now[i], self.before[i]);
            sound += self.heard[i] * (work.free[i] - 2.0 * (u - v));
            self.before[i] = u;
            self.now[i] = v + work.free[i];
        }
        if self.striking {
            // A head can leave the stick for a moment and meet it again, so the stroke is over
            // only once the stick is well clear and on its way back.
            let stick = self.now.len() - 1;
            let link = &self.links[links - 1];
            let clear = -lanes_dot(&link.c, &self.now) > 1e-3;
            self.striking = !(clear && self.now[stick] < self.before[stick]);
        }
        sound * rate_sq
    }

    #[cfg(test)]
    fn energy(&self) -> f64 {
        let h = self.step;
        let parts: f64 = (0..self.now.len())
            .map(|i| {
                let (u, v) = (self.now[i], self.before[i]);
                let (speed, mid) = ((u - v) / h, 0.5 * (u + v));
                0.5 * speed * speed + 0.5 * self.omega_sq[i] * mid * mid - self.push[i] * mid
            })
            .sum();
        parts
            + self.links.iter().map(|l| 0.5 * l.psi * l.psi).sum::<f64>()
            + self
                .tensions
                .iter()
                .map(|t| 0.5 * t.psi * t.psi)
                .sum::<f64>()
    }

    /// Whether nothing of it can be heard any more; if so it goes back to rest, and costs nothing
    /// until the next stroke.
    fn fall_asleep(&mut self) {
        let modes = self.shapes.len();
        let loud: f64 = (0..modes)
            .map(|i| {
                let speed = (self.now[i] - self.before[i]) / self.step;
                (self.heard[i] * speed).powi(2) * self.omega_sq[i]
            })
            .sum::<f64>()
            .sqrt();
        if !self.striking && loud * self.piece.gain < 3e-5 {
            self.asleep = true;
            self.now.copy_from_slice(&self.rest);
            self.before.copy_from_slice(&self.rest);
            for (link, psi) in self.links.iter_mut().zip(&self.rest_psi) {
                link.psi = *psi;
            }
            self.tensions.iter_mut().for_each(|t| t.psi = 0.0);
        }
    }
}

/// Every piece of a kit, each struck again where it still rings.
pub(super) struct PercussionKit {
    instruments: Vec<Instrument>,
    spread: f64,
    seed: u64,
}

impl PercussionKit {
    pub fn new(pieces: &[PercussionPiece], spread: f64, sample_rate: f64, seed: u64) -> Self {
        Self {
            instruments: pieces
                .par_iter()
                .filter(|p| !p.strokes.is_empty())
                .map(|p| Instrument::new(p, sample_rate))
                .collect(),
            spread,
            seed,
        }
    }

    /// Play the stroke whose key is nearest to the note.
    pub fn strike(&mut self, note_id: usize, note: &ScoreNote) {
        let key = 69.0 + 12.0 * (note.freq_hz / 440.0).log2();
        let nearest = self
            .instruments
            .iter()
            .enumerate()
            .flat_map(|(i, it)| it.piece.strokes.iter().map(move |s| (i, *s)))
            .min_by(|a, b| (a.1.key - key).abs().total_cmp(&(b.1.key - key).abs()));
        if let Some((i, stroke)) = nearest {
            let mut rng = Rng::new(
                self.seed
                    .wrapping_add((note_id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            self.instruments[i].strike(&stroke, note, self.spread, &mut rng);
        }
    }

    #[inline]
    pub fn step(&mut self) -> (f64, f64) {
        let (mut l, mut r) = (0.0, 0.0);
        for it in &mut self.instruments {
            if it.asleep {
                continue;
            }
            let sound = it.advance() * it.piece.gain;
            l += sound * it.pan[0];
            r += sound * it.pan[1];
            it.age += 1;
            if it.age.is_multiple_of(512) {
                it.fall_asleep();
            }
        }
        (l, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 48_000.0;

    fn note(velocity: f64) -> ScoreNote {
        serde_json::from_value(serde_json::json!({
            "beat": 0.0, "duration_beats": 1.0, "freq_hz": 100.0, "velocity": velocity
        }))
        .unwrap()
    }

    fn played(piece: &PercussionPiece, velocity: f64, seconds: f64) -> Vec<f64> {
        let mut it = Instrument::new(piece, RATE);
        it.strike(&piece.strokes[0], &note(velocity), 0.0, &mut Rng::new(1));
        (0..(seconds * RATE) as usize)
            .map(|_| it.advance())
            .collect()
    }

    /// The strongest frequency between two others, over a window from `at` seconds.
    fn strongest(sound: &[f64], at: f64, length: f64, from: f64, to: f64) -> f64 {
        let part = &sound[(at * RATE) as usize..((at + length) * RATE) as usize];
        let power = |f: f64| {
            let (mut re, mut im) = (0.0, 0.0);
            for (n, x) in part.iter().enumerate() {
                let hann = (PI * n as f64 / part.len() as f64).sin().powi(2);
                let (s, c) = (TAU * f * n as f64 / RATE).sin_cos();
                re += x * hann * c;
                im += x * hann * s;
            }
            re * re + im * im
        };
        let steps = ((to - from) / 0.25) as usize;
        (0..steps)
            .map(|i| from + 0.25 * i as f64)
            .max_by(|a, b| power(*a).total_cmp(&power(*b)))
            .unwrap()
    }

    #[test]
    fn nothing_that_touches_adds_energy() {
        for mut piece in [
            PercussionPiece::kick(),
            PercussionPiece::snare(),
            PercussionPiece::tom(45.0, 12.0, 110.0, 0.0),
            PercussionPiece::hi_hat(),
        ] {
            piece.damping = 0.0;
            let mut it = Instrument::new(&piece, RATE);
            it.strike(&piece.strokes[0], &note(1.0), 0.0, &mut Rng::new(1));
            let first = it.energy();
            let mut last = first;
            for n in 0..12_000 {
                it.advance();
                let energy = it.energy();
                assert!(
                    energy <= last + 1e-9 * first.abs(),
                    "step {n}: {last} to {energy} of {first}, {:?}",
                    piece.body
                );
                last = energy;
            }
            assert!(last.is_finite());
        }
    }

    #[test]
    fn a_tom_sounds_near_its_tuning_and_a_deep_stroke_raises_it() {
        let piece = PercussionPiece::tom(45.0, 12.0, 110.0, 0.0);
        let settled = strongest(&played(&piece, 0.05, 0.6), 0.2, 0.3, 60.0, 150.0);
        assert!((105.0..125.0).contains(&settled), "{settled}");

        let mut stiff = piece.clone();
        if let PercussionBody::Drum {
            batter, resonant, ..
        } = &mut stiff.body
        {
            batter.stretch = 0.0;
            resonant.stretch = 0.0;
        }
        // How far stretching lifts the first eighty milliseconds.
        let lift = |velocity: f64| {
            let start =
                |p: &PercussionPiece| strongest(&played(p, velocity, 0.1), 0.0, 0.08, 60.0, 200.0);
            start(&piece) / start(&stiff)
        };
        let (soft, hard) = (lift(0.1), lift(1.0));
        assert!((soft - 1.0).abs() < 0.005 && hard > 1.01, "{soft} {hard}");
    }

    #[test]
    fn snare_wires_add_the_highs_and_a_closed_hat_is_short() {
        let above = |sound: &[f64]| {
            // First difference twice: the highs' share of the whole.
            let all: f64 = sound.iter().map(|x| x * x).sum();
            let high: f64 = sound
                .windows(3)
                .map(|w| (w[2] - 2.0 * w[1] + w[0]).powi(2))
                .sum();
            high / all
        };
        let on = PercussionPiece::snare();
        let off = PercussionPiece {
            rattle: None,
            ..on.clone()
        };
        let (on, off) = (played(&on, 0.7, 0.3), played(&off, 0.7, 0.3));
        let tail = 2400;
        assert!(above(&on[tail..]) > 10.0 * above(&off[tail..]));

        let mut hat = PercussionPiece::hi_hat();
        let left = |piece: &PercussionPiece| {
            let sound = played(piece, 0.7, 0.4);
            let size = |s: &[f64]| s.iter().map(|x| x * x).sum::<f64>();
            size(&sound[14_400..]) / size(&sound[..4800])
        };
        let closed = left(&hat);
        hat.strokes.reverse();
        assert!(left(&hat) > 100.0 * closed);
    }

    #[test]
    fn a_kit_is_silent_until_struck_and_again_once_it_has_rung() {
        let mut kit = PercussionKit::new(&[PercussionPiece::snare()], 0.02, RATE, 1);
        assert!((0..1000).all(|_| kit.step() == (0.0, 0.0)));
        kit.strike(0, &note(0.8));
        let loud = (0..4800).map(|_| kit.step().0.abs()).fold(0.0, f64::max);
        assert!(loud > 0.01, "{loud}");
        (0..4 * 48_000).for_each(|_| {
            kit.step();
        });
        assert!(kit.instruments[0].asleep);
    }
}
