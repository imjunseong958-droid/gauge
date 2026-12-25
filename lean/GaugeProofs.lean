import GaugeProofs.Annotations
import GaugeProofs.Flicks
import GaugeProofs.Gmdl
import GaugeProofs.OutputGraph
import GaugeProofs.Scattering

/-!
# GAUGE Formal Proofs (`GaugeProofs`)

Machine-checked Lean 4 theorems verifying core invariants of the GAUGE 4D spacetime engine:
- `GaugeProofs.Annotations`: Flicks `ControlAnnotation` active window bounds, Layer-E `ObserverCut`
  disjointness and duration additivity, Flash–Hogan minimum-jerk quintic endpoint/velocity/inflection
  laws, and monotonic cubic Bézier derivative non-negativity.
- `GaugeProofs.Flicks`: Exact integer `Flicks` (`705_600_000 Hz`) clock divisibility across cinema,
  NTSC `1000/1001`, physics control, and audio sample rates, plus `MAX_TIME` `i64` overflow safety.
- `GaugeProofs.Gmdl`: `.gmdl` v2 64-byte alignment, header/manifest/slab non-overlap, and tensor
  bounds safety.
- `GaugeProofs.OutputGraph`: Layer-P/E skew-product causal isolation (`physics_digest` invariance
  under Layer-E edits), `ObserverCut` affine pullback monotonicity/non-negativity, and transition
  partition-of-unity bounds.
- `GaugeProofs.Scattering`: Exact algebraic Cayley transform passivity, Redheffer/Möbius cascade
  passivity closure, discrete Port-Hamiltonian dissipation monotonicity, and lossless Dirac port
  energy conservation.
-/
