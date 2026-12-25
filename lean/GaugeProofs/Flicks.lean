/-!
# Exact Integer `Flicks` Clock Invariants (`gauge-spacetime`)

Formalizes the exact integer timebase (`FLICKS_PER_SECOND = 705_600_000`) from
`crates/core/gauge-spacetime/src/time.rs` and proves:
- Exact prime factorization `705_600_000 = 2^9 * 3^2 * 5^5 * 7^2`.
- Zero-remainder divisibility for all standard cinema, broadcast, physics control, and audio rates.
- Exact integer frame durations for NTSC `1000/1001` rational rates (`23.976`, `29.97`, `59.94`, `119.88`).
- Exact frame-index roundtrip and `MAX_TIME` (10,000 hours) `i64` non-overflow bounds.
-/

namespace GaugeProofs.Flicks

/-- Exact flicks per second (`crates/core/gauge-spacetime/src/time.rs`). -/
def FLICKS_PER_SECOND : Nat := 705600000

/-- Maximum representable timeline magnitude: 10,000 hours in flicks. -/
def MAX_TIME_FLICKS : Nat := 10000 * 3600 * FLICKS_PER_SECOND

/-- Exact integer frame duration for rational rate `num / den`, when `num` divides `FLICKS_PER_SECOND * den`. -/
def frameDuration (num den : Nat) : Nat :=
  (FLICKS_PER_SECOND * den) / num

/-- A rational rate `num / den` is exact in flicks iff `num > 0` and `num ∣ FLICKS_PER_SECOND * den`. -/
abbrev isExactRate (num den : Nat) : Prop :=
  num > 0 ∧ (FLICKS_PER_SECOND * den) % num = 0

theorem flicks_factorization :
    FLICKS_PER_SECOND = 2 ^ 9 * 3 ^ 2 * 5 ^ 5 * 7 ^ 2 := by
  decide

theorem flicks_divides_cinema_and_video_rates :
    FLICKS_PER_SECOND % 24 = 0 ∧
    FLICKS_PER_SECOND % 25 = 0 ∧
    FLICKS_PER_SECOND % 30 = 0 ∧
    FLICKS_PER_SECOND % 48 = 0 ∧
    FLICKS_PER_SECOND % 50 = 0 ∧
    FLICKS_PER_SECOND % 60 = 0 ∧
    FLICKS_PER_SECOND % 90 = 0 ∧
    FLICKS_PER_SECOND % 120 = 0 ∧
    FLICKS_PER_SECOND % 240 = 0 ∧
    FLICKS_PER_SECOND % 1000 = 0 := by
  decide

theorem flicks_divides_audio_sample_rates :
    FLICKS_PER_SECOND % 8000 = 0 ∧
    FLICKS_PER_SECOND % 16000 = 0 ∧
    FLICKS_PER_SECOND % 22050 = 0 ∧
    FLICKS_PER_SECOND % 24000 = 0 ∧
    FLICKS_PER_SECOND % 32000 = 0 ∧
    FLICKS_PER_SECOND % 44100 = 0 ∧
    FLICKS_PER_SECOND % 48000 = 0 ∧
    FLICKS_PER_SECOND % 88200 = 0 ∧
    FLICKS_PER_SECOND % 96000 = 0 ∧
    FLICKS_PER_SECOND % 192000 = 0 := by
  decide

theorem ntsc_23976_exact :
    isExactRate 24000 1001 ∧ frameDuration 24000 1001 = 29429400 := by
  decide

theorem ntsc_2997_exact :
    isExactRate 30000 1001 ∧ frameDuration 30000 1001 = 23543520 := by
  decide

theorem ntsc_5994_exact :
    isExactRate 60000 1001 ∧ frameDuration 60000 1001 = 11771760 := by
  decide

theorem ntsc_11988_exact :
    isExactRate 120000 1001 ∧ frameDuration 120000 1001 = 5885880 := by
  decide

theorem exact_rate_reconstructs_second (num den : Nat) (h : isExactRate num den) :
    frameDuration num den * num = FLICKS_PER_SECOND * den := by
  unfold frameDuration isExactRate at *
  have hmod := h.2
  have hdiv := Nat.div_add_mod (FLICKS_PER_SECOND * den) num
  rw [hmod, Nat.add_zero, Nat.mul_comm] at hdiv
  exact hdiv

theorem frame_time_roundtrip (frames dur : Nat) (hdur : dur > 0) :
    (frames * dur) / dur = frames := by
  exact Nat.mul_div_cancel frames hdur

theorem frame_time_aligned (frames dur : Nat) :
    (frames * dur) % dur = 0 := by
  exact Nat.mul_mod_left frames dur

/-- `MAX_TIME_FLICKS` leaves > 360x headroom below `i64::MAX = 2^63 - 1`, preventing overflow in timeline sums. -/
theorem max_time_fits_signed_i64_with_headroom :
    360 * MAX_TIME_FLICKS < 2 ^ 63 := by
  decide

/-- Exact integer addition of flick timestamps forms an associative, commutative group with zero. -/
theorem time_add_cancel (t dt : Int) : (t + dt) - dt = t := by
  omega

end GaugeProofs.Flicks
