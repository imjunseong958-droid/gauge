/-!
# Layer-E `OutputGraph` Skew-Product Isolation & Temporal Pullback Invariants

Machine-checked Lean 4 theorems verifying core mathematical invariants of the GAUGE Layer-P / Layer-E
skew-product decomposition (`crates/core/gauge-model/src/world.rs`, `world/output.rs`):
1. **Skew-Product Causal Isolation (`physics_digest` projection invariance)**:
   For any `WorldState` partitioned into Layer P (`physics`) and Layer E (`output`), replacing or
   mutating Layer E (`withOutput`) leaves the Layer-P projection and any pure Layer-P digest function
   strictly invariant. Therefore, editing optical filters, cuts, transitions, overlays, or Layer-E
   audio finishing ops never invalidates the Layer-P physics simulation cache.
2. **ObserverCut Affine Pullback Monotonicity & Endpoint Exactness**:
   For an `ObserverCut` with non-negative `time_scale = num / den` (`num ≥ 0`, `den > 0`), the
   exact rational-scaled pullback `t_world = worldStart * den + (t_out - outStart) * num` is
   monotonically non-decreasing in `t_out`, hits `worldStart` at `t_out = outStart`, and preserves
   non-negativity whenever `worldStart ≥ 0` and `t_out ≥ outStart`.
3. **Transition Progress Partition of Unity**:
   Within an incoming transition window `[tStart, tStart + d)` with `d > 0`, the exact scaled
   progress `u_num = t - tStart` satisfies `0 ≤ u_num < d`, and the complementary fade weights
   `w_out = d - u_num`, `w_in = u_num` satisfy `w_out ≥ 0`, `w_in ≥ 0`, and `w_out + w_in = d`.
-/

namespace GaugeProofs.OutputGraph

/-- Abstract skew-product world state pairing Layer-P physics state `P` with Layer-E output graph `E`. -/
structure SkewWorld (P E : Type) where
  physics : P
  output : E

/-- Replace the Layer-E output graph while keeping Layer-P untouched. -/
def SkewWorld.withOutput {P E : Type} (w : SkewWorld P E) (e' : E) : SkewWorld P E :=
  { w with output := e' }

/-- Any Layer-P digest/simulation functional depending only on `w.physics` is strictly invariant
under arbitrary Layer-E `OutputGraph` edits. -/
theorem layer_p_digest_invariant_under_output_edit {P E D : Type}
    (physicsDigest : P → D) (w : SkewWorld P E) (e' : E) :
    physicsDigest (w.withOutput e').physics = physicsDigest w.physics := by
  rfl

/-- Applying two sequential Layer-E edits is identical to applying the second directly and preserves
Layer-P state identically. -/
theorem layer_e_edits_compose_without_physics_drift {P E : Type}
    (w : SkewWorld P E) (e1 e2 : E) :
    ((w.withOutput e1).withOutput e2).physics = w.physics := by
  rfl

/-- Exact denominator-scaled affine observer pullback chart:
`scaledPullback worldStart outStart scaleNum scaleDen tOut = worldStart * scaleDen + (tOut - outStart) * scaleNum`. -/
def scaledPullback (worldStart outStart scaleNum scaleDen tOut : Int) : Int :=
  worldStart * scaleDen + (tOut - outStart) * scaleNum

theorem pullback_at_cut_start (worldStart outStart scaleNum scaleDen : Int) :
    scaledPullback worldStart outStart scaleNum scaleDen outStart = worldStart * scaleDen := by
  unfold scaledPullback
  have h : outStart - outStart = 0 := by omega
  rw [h]
  simp

theorem pullback_monotone (worldStart outStart scaleNum scaleDen t1 t2 : Int)
    (hScale : scaleNum ≥ 0) (ht : t1 ≤ t2) :
    scaledPullback worldStart outStart scaleNum scaleDen t1 ≤
    scaledPullback worldStart outStart scaleNum scaleDen t2 := by
  unfold scaledPullback
  have hdiff : t2 - t1 ≥ 0 := by omega
  have hprod : (t2 - t1) * scaleNum ≥ 0 := Int.mul_nonneg hdiff hScale
  have hlin : (t2 - outStart) * scaleNum - (t1 - outStart) * scaleNum = (t2 - t1) * scaleNum := by
    rw [← Int.sub_mul]
    have hs : (t2 - outStart) - (t1 - outStart) = t2 - t1 := by omega
    rw [hs]
  omega

theorem pullback_nonneg (worldStart outStart scaleNum scaleDen tOut : Int)
    (hw : worldStart ≥ 0) (hDen : scaleDen > 0) (hScale : scaleNum ≥ 0) (ht : outStart ≤ tOut) :
    scaledPullback worldStart outStart scaleNum scaleDen tOut ≥ 0 := by
  unfold scaledPullback
  have h1 : worldStart * scaleDen ≥ 0 := Int.mul_nonneg hw (by omega)
  have h2 : (tOut - outStart) * scaleNum ≥ 0 := Int.mul_nonneg (by omega) hScale
  omega

/-- Scaled incoming transition progress numerator `t - tStart` for window `[tStart, tStart + d)`. -/
def transitionProgressNum (tStart t : Int) : Int :=
  t - tStart

/-- Complementary outgoing weight numerator `d - (t - tStart)`. -/
def transitionOutWeightNum (tStart d t : Int) : Int :=
  d - transitionProgressNum tStart t

theorem transition_progress_bounds (tStart d t : Int)
    (hStart : tStart ≤ t) (hEnd : t < tStart + d) :
    0 ≤ transitionProgressNum tStart t ∧ transitionProgressNum tStart t < d := by
  unfold transitionProgressNum
  omega

theorem transition_partition_of_unity (tStart d t : Int)
    (hStart : tStart ≤ t) (hEnd : t < tStart + d) :
    transitionOutWeightNum tStart d t ≥ 0 ∧
    transitionProgressNum tStart t ≥ 0 ∧
    transitionOutWeightNum tStart d t + transitionProgressNum tStart t = d := by
  unfold transitionOutWeightNum transitionProgressNum
  omega

end GaugeProofs.OutputGraph
