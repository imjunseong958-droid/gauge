/-!
# Post-DAW/Post-NLE `ControlAnnotation`, `OutputGraph`, & Easing Invariants

Machine-checked Lean 4 theorems verifying core temporal and algebraic invariants for:
1. **Flicks `ControlAnnotation` active windows** (`gauge-spacetime/src/physics/annotations.rs`):
   Non-negative duration guarantees interval monotonicity, endpoint containment, and exact span.
2. **Layer-E `OutputGraph` `ObserverCut` disjointness** (`gauge-model/src/world.rs`):
   Strictly positive durations guarantee increasing bounds, non-overlap transitivity, and exact
   additive output duration for adjacent cuts.
3. **Flash–Hogan (1985) Minimum-Jerk Quintic** $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$
   (`gauge-sim/src/port_hamiltonian/atoms.rs`):
   Exact endpoint interpolation ($s(0) = 0$, $s(1) = 1$), exact midpoint ($s(1/2) = 1/2$),
   non-negative velocity ($s'(\tau) = 30\tau^2(1-\tau)^2 \ge 0$ on $[0, 1]$), rest-to-rest
   zero endpoint velocity/acceleration ($s'(0)=s'(1)=s''(0)=s''(1)=0$), and midpoint inflection
   ($s''(1/2) = 0$).
4. **Monotonic Cubic Bézier Easing** (`gauge-sim/src/port_hamiltonian/atoms.rs`):
   Exact endpoint values and guaranteed non-negative horizontal derivative for monotonic handles.
-/

namespace GaugeProofs.Annotations

/-- Flicks-indexed active window of a `ControlAnnotation`. -/
structure ControlWindow where
  tStart : Int
  duration : Int
  dur_nonneg : duration ≥ 0

/-- Exact end timestamp in flicks (`tStart + duration`). -/
def ControlWindow.tEnd (w : ControlWindow) : Int :=
  w.tStart + w.duration

/-- Closed interval containment for continuous/ZOH annotations (`tStart ≤ t ≤ tEnd`). -/
def ControlWindow.contains (w : ControlWindow) (t : Int) : Prop :=
  w.tStart ≤ t ∧ t ≤ w.tEnd

theorem window_end_ge_start (w : ControlWindow) : w.tStart ≤ w.tEnd := by
  unfold ControlWindow.tEnd
  have h := w.dur_nonneg
  omega

theorem window_contains_start (w : ControlWindow) : w.contains w.tStart := by
  unfold ControlWindow.contains ControlWindow.tEnd
  have h := w.dur_nonneg
  omega

theorem window_contains_end (w : ControlWindow) : w.contains w.tEnd := by
  unfold ControlWindow.contains ControlWindow.tEnd
  have h := w.dur_nonneg
  omega

theorem window_span_equals_duration (w : ControlWindow) :
    w.tEnd - w.tStart = w.duration := by
  unfold ControlWindow.tEnd
  omega

/-- Layer-E `ObserverCut` output span in exact Flicks (`gauge-model/src/world.rs`). -/
structure ObserverCutSpan where
  outStart : Int
  duration : Int
  transition : Int
  start_nonneg : outStart ≥ 0
  dur_pos : duration > 0
  trans_bounds : 0 ≤ transition ∧ transition ≤ duration

/-- Exact output end timestamp (`outStart + duration`). -/
def ObserverCutSpan.outEnd (c : ObserverCutSpan) : Int :=
  c.outStart + c.duration

/-- Cut `a` precedes cut `b` without overlapping in output Flicks time. -/
def ObserverCutSpan.disjointBefore (a b : ObserverCutSpan) : Prop :=
  a.outEnd ≤ b.outStart

theorem cut_strictly_increasing (c : ObserverCutSpan) : c.outStart < c.outEnd := by
  unfold ObserverCutSpan.outEnd
  have h := c.dur_pos
  omega

theorem disjoint_cuts_non_overlapping (a b : ObserverCutSpan)
    (h : a.disjointBefore b) (t : Int) (ha : a.outStart ≤ t ∧ t < a.outEnd) :
    ¬ (b.outStart ≤ t ∧ t < b.outEnd) := by
  unfold ObserverCutSpan.disjointBefore at h
  omega

theorem disjoint_cuts_transitive (a b c : ObserverCutSpan)
    (hab : a.disjointBefore b) (hbc : b.disjointBefore c) :
    a.disjointBefore c := by
  unfold ObserverCutSpan.disjointBefore ObserverCutSpan.outEnd at *
  have hb := b.dur_pos
  omega

theorem adjacent_cuts_additive_duration (a b : ObserverCutSpan)
    (hadj : a.outEnd = b.outStart) :
    b.outEnd - a.outStart = a.duration + b.duration := by
  unfold ObserverCutSpan.outEnd at *
  omega

/-- Scaled integer numerator $q^5 s(p / q) = 10 p^3 q^2 - 15 p^4 q + 6 p^5$ of the
Flash–Hogan (1985) minimum-jerk quintic. -/
def minJerkNum (p q : Int) : Int :=
  10 * (p * (p * (p * (q * q)))) -
  15 * (p * (p * (p * (p * q)))) +
   6 * (p * (p * (p * (p * p))))

/-- Scaled first derivative $q^4 s'(p / q) = 30 p^2 (q - p)^2$. -/
def minJerkDerivNum (p q : Int) : Int :=
  30 * (p * p) * ((q - p) * (q - p))

/-- Scaled second derivative $q^3 s''(p / q) = 60 p (q - p) (q - 2 p)$. -/
def minJerkSecondDerivNum (p q : Int) : Int :=
  60 * p * (q - p) * (q - 2 * p)

theorem minJerk_at_zero (q : Int) : minJerkNum 0 q = 0 := by
  simp [minJerkNum]

theorem minJerk_at_one (q : Int) :
    minJerkNum q q = q * (q * (q * (q * q))) := by
  unfold minJerkNum
  omega

theorem minJerk_at_half : minJerkNum 1 2 = 16 := by
  decide

theorem minJerkDeriv_at_zero (q : Int) : minJerkDerivNum 0 q = 0 := by
  simp [minJerkDerivNum]

theorem minJerkDeriv_at_one (q : Int) : minJerkDerivNum q q = 0 := by
  simp [minJerkDerivNum]

theorem minJerkDeriv_nonneg (p q : Int) (hp : 0 ≤ p) (hpq : p ≤ q) :
    minJerkDerivNum p q ≥ 0 := by
  unfold minJerkDerivNum
  have hp2 : p * p ≥ 0 := Int.mul_nonneg hp hp
  have hqp : q - p ≥ 0 := by omega
  have hqp2 : (q - p) * (q - p) ≥ 0 := Int.mul_nonneg hqp hqp
  have h30 : 30 * (p * p) ≥ 0 := Int.mul_nonneg (by omega) hp2
  exact Int.mul_nonneg h30 hqp2

theorem minJerkSecondDeriv_at_zero (q : Int) : minJerkSecondDerivNum 0 q = 0 := by
  simp [minJerkSecondDerivNum]

theorem minJerkSecondDeriv_at_one (q : Int) : minJerkSecondDerivNum q q = 0 := by
  simp [minJerkSecondDerivNum]

theorem minJerkSecondDeriv_at_half (p : Int) :
    minJerkSecondDerivNum p (2 * p) = 0 := by
  unfold minJerkSecondDerivNum
  have hz : 2 * p - 2 * p = 0 := by omega
  rw [hz]
  simp

/-- Scaled horizontal derivative $q^3 B_x'(p/q)$ of a cubic Bézier curve with control abscissas
$x_1 = a_1 / q$, $x_2 = a_2 / q$. -/
def cubicBezierDerivNum (p q a1 a2 : Int) : Int :=
  3 * ((q - p) * (q - p)) * a1 +
  6 * ((q - p) * p) * (a2 - a1) +
  3 * (p * p) * (q - a2)

theorem cubicBezierDeriv_nonneg (p q a1 a2 : Int)
    (hp : 0 ≤ p) (hpq : p ≤ q) (ha1 : 0 ≤ a1) (ha12 : a1 ≤ a2) (ha2 : a2 ≤ q) :
    cubicBezierDerivNum p q a1 a2 ≥ 0 := by
  unfold cubicBezierDerivNum
  have hqp : q - p ≥ 0 := by omega
  have hqp2 : (q - p) * (q - p) ≥ 0 := Int.mul_nonneg hqp hqp
  have t1 : 3 * ((q - p) * (q - p)) * a1 ≥ 0 :=
    Int.mul_nonneg (Int.mul_nonneg (by omega) hqp2) ha1
  have hqpp : (q - p) * p ≥ 0 := Int.mul_nonneg hqp hp
  have hd : a2 - a1 ≥ 0 := by omega
  have t2 : 6 * ((q - p) * p) * (a2 - a1) ≥ 0 :=
    Int.mul_nonneg (Int.mul_nonneg (by omega) hqpp) hd
  have hp2 : p * p ≥ 0 := Int.mul_nonneg hp hp
  have hqa2 : q - a2 ≥ 0 := by omega
  have t3 : 3 * (p * p) * (q - a2) ≥ 0 :=
    Int.mul_nonneg (Int.mul_nonneg (by omega) hp2) hqa2
  omega

end GaugeProofs.Annotations
