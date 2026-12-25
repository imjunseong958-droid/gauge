/-!
# Discrete Passivity, Scattering & Dirac Port Energy Conservation (`gauge-sim`)

Exact algebraic formalization of core physical stability laws used across GAUGE's
Port-Hamiltonian acoustic/circuit solver, Contact-GENERIC integrators, and Dirac port coupling:
1. **Cayley Scattering Passivity**: Any non-negative passive impedance `Z = a / b` (`a ≥ 0, b > 0`)
   maps under the Cayley transform `s = (a - b) / (a + b)` to a passive reflection coefficient
   `|s| ≤ 1` (`(a - b)^2 ≤ (a + b)^2`).
2. **Redheffer / Möbius Cascade Passivity Closure**: Composing two passive scattering stages
   (`|s₁| ≤ 1`, `|s₂| ≤ 1`) via `(s₁ + s₂) / (1 + s₁ s₂)` preserves `|s| ≤ 1` via the exact
   algebraic identity `(d₁ d₂ + n₁ n₂)^2 - (n₁ d₂ + n₂ d₁)^2 = (d₁^2 - n₁^2)(d₂^2 - n₂^2) ≥ 0`.
3. **Discrete GENERIC / Port-Hamiltonian Dissipation Monotonicity**: Non-negative step dissipation
   guarantees monotone non-increasing total Hamiltonian energy `H_{k+1} ≤ H_k` and `n`-step
   telescoping stability `H_n ≤ H_0`.
4. **Lossless Dirac Power Balance**: Skew-symmetric power exchange `P₁ + P₂ = 0` between two
   coupled physical domains strictly conserves total energy `H₁' + H₂' = H₁ + H₂`.
-/

namespace GaugeProofs.Scattering

/-- Exact rational scattering coefficient `num / den` (`den > 0`). -/
structure RatCoeff where
  num : Int
  den : Int
  den_pos : den > 0

/-- A scattering coefficient is passive iff `|num / den| ≤ 1`, i.e., `num^2 ≤ den^2`. -/
def RatCoeff.isPassive (s : RatCoeff) : Prop :=
  s.num * s.num ≤ s.den * s.den

/-- Exact integer identity underlying Cayley transform passivity. -/
theorem cayley_diff_sq_identity (a b : Int) :
    (a + b) * (a + b) - (a - b) * (a - b) = 4 * (a * b) := by
  have h1 : (a + b) * (a + b) = a * a + a * b + b * a + b * b := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  have h2 : (a - b) * (a - b) = a * a - a * b - b * a + b * b := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  have hcomm : b * a = a * b := Int.mul_comm b a
  omega

/-- Cayley transform of any passive impedance `a / b` (`a ≥ 0, b > 0`) yields a passive reflection coefficient. -/
theorem cayley_transform_passive (a b : Int) (ha : a ≥ 0) (hb : b > 0) :
    let s : RatCoeff := ⟨a - b, a + b, by omega⟩
    s.isPassive := by
  dsimp [RatCoeff.isPassive]
  have hid := cayley_diff_sq_identity a b
  have hab : a * b ≥ 0 := Int.mul_nonneg ha (by omega)
  omega

/-- Exact Brahmagupta–Redheffer identity for Möbius composition of two scattering coefficients. -/
theorem redheffer_passivity_identity (n₁ d₁ n₂ d₂ : Int) :
    (d₁ * d₂ + n₁ * n₂) * (d₁ * d₂ + n₁ * n₂) -
      (n₁ * d₂ + n₂ * d₁) * (n₁ * d₂ + n₂ * d₁) =
    (d₁ * d₁ - n₁ * n₁) * (d₂ * d₂ - n₂ * n₂) := by
  have expand_lhs1 :
      (d₁ * d₂ + n₁ * n₂) * (d₁ * d₂ + n₁ * n₂) =
        (d₁ * d₂) * (d₁ * d₂) + 2 * ((d₁ * d₂) * (n₁ * n₂)) + (n₁ * n₂) * (n₁ * n₂) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hc : (n₁ * n₂) * (d₁ * d₂) = (d₁ * d₂) * (n₁ * n₂) := Int.mul_comm _ _
    omega
  have expand_lhs2 :
      (n₁ * d₂ + n₂ * d₁) * (n₁ * d₂ + n₂ * d₁) =
        (n₁ * d₂) * (n₁ * d₂) + 2 * ((n₁ * d₂) * (n₂ * d₁)) + (n₂ * d₁) * (n₂ * d₁) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hc : (n₂ * d₁) * (n₁ * d₂) = (n₁ * d₂) * (n₂ * d₁) := Int.mul_comm _ _
    omega
  have expand_rhs :
      (d₁ * d₁ - n₁ * n₁) * (d₂ * d₂ - n₂ * n₂) =
        (d₁ * d₁) * (d₂ * d₂) - (d₁ * d₁) * (n₂ * n₂) -
        (n₁ * n₁) * (d₂ * d₂) + (n₁ * n₁) * (n₂ * n₂) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  have p1 : (d₁ * d₂) * (d₁ * d₂) = (d₁ * d₁) * (d₂ * d₂) := by
    calc (d₁ * d₂) * (d₁ * d₂)
        = d₁ * (d₂ * (d₁ * d₂)) := by rw [Int.mul_assoc]
      _ = d₁ * ((d₂ * d₁) * d₂) := by rw [Int.mul_assoc]
      _ = d₁ * ((d₁ * d₂) * d₂) := by rw [Int.mul_comm d₂ d₁]
      _ = d₁ * (d₁ * (d₂ * d₂)) := by rw [Int.mul_assoc]
      _ = (d₁ * d₁) * (d₂ * d₂) := by rw [Int.mul_assoc]
  have p2 : (n₁ * n₂) * (n₁ * n₂) = (n₁ * n₁) * (n₂ * n₂) := by
    calc (n₁ * n₂) * (n₁ * n₂)
        = n₁ * (n₂ * (n₁ * n₂)) := by rw [Int.mul_assoc]
      _ = n₁ * ((n₂ * n₁) * n₂) := by rw [Int.mul_assoc]
      _ = n₁ * ((n₁ * n₂) * n₂) := by rw [Int.mul_comm n₂ n₁]
      _ = n₁ * (n₁ * (n₂ * n₂)) := by rw [Int.mul_assoc]
      _ = (n₁ * n₁) * (n₂ * n₂) := by rw [Int.mul_assoc]
  have p3 : (n₁ * d₂) * (n₁ * d₂) = (n₁ * n₁) * (d₂ * d₂) := by
    calc (n₁ * d₂) * (n₁ * d₂)
        = n₁ * (d₂ * (n₁ * d₂)) := by rw [Int.mul_assoc]
      _ = n₁ * ((d₂ * n₁) * d₂) := by rw [Int.mul_assoc]
      _ = n₁ * ((n₁ * d₂) * d₂) := by rw [Int.mul_comm d₂ n₁]
      _ = n₁ * (n₁ * (d₂ * d₂)) := by rw [Int.mul_assoc]
      _ = (n₁ * n₁) * (d₂ * d₂) := by rw [Int.mul_assoc]
  have p4 : (n₂ * d₁) * (n₂ * d₁) = (d₁ * d₁) * (n₂ * n₂) := by
    calc (n₂ * d₁) * (n₂ * d₁)
        = (d₁ * n₂) * (d₁ * n₂) := by rw [Int.mul_comm n₂ d₁]
      _ = d₁ * (n₂ * (d₁ * n₂)) := by rw [Int.mul_assoc]
      _ = d₁ * ((n₂ * d₁) * n₂) := by rw [Int.mul_assoc]
      _ = d₁ * ((d₁ * n₂) * n₂) := by rw [Int.mul_comm n₂ d₁]
      _ = d₁ * (d₁ * (n₂ * n₂)) := by rw [Int.mul_assoc]
      _ = (d₁ * d₁) * (n₂ * n₂) := by rw [Int.mul_assoc]
  have p5 : (d₁ * d₂) * (n₁ * n₂) = (n₁ * d₂) * (n₂ * d₁) := by
    calc (d₁ * d₂) * (n₁ * n₂)
        = d₁ * (d₂ * (n₁ * n₂)) := by rw [Int.mul_assoc]
      _ = d₁ * ((d₂ * n₁) * n₂) := by rw [Int.mul_assoc]
      _ = d₁ * ((n₁ * d₂) * n₂) := by rw [Int.mul_comm d₂ n₁]
      _ = ((n₁ * d₂) * n₂) * d₁ := by rw [Int.mul_comm]
      _ = (n₁ * d₂) * (n₂ * d₁) := by rw [Int.mul_assoc]
  rw [expand_lhs1, expand_lhs2, expand_rhs, p1, p2, p3, p4, p5]
  omega

/-- Redheffer / Möbius cascade of two passive scattering coefficients remains passive. -/
theorem redheffer_cascade_preserves_passivity (s₁ s₂ : RatCoeff)
    (h₁ : s₁.isPassive) (h₂ : s₂.isPassive)
    (hden : s₁.den * s₂.den + s₁.num * s₂.num > 0) :
    let composed : RatCoeff :=
      ⟨s₁.num * s₂.den + s₂.num * s₁.den, s₁.den * s₂.den + s₁.num * s₂.num, hden⟩
    composed.isPassive := by
  dsimp [RatCoeff.isPassive] at *
  have hid := redheffer_passivity_identity s₁.num s₁.den s₂.num s₂.den
  have h1' : s₁.den * s₁.den - s₁.num * s₁.num ≥ 0 := by omega
  have h2' : s₂.den * s₂.den - s₂.num * s₂.num ≥ 0 := by omega
  have hprod : (s₁.den * s₁.den - s₁.num * s₁.num) * (s₂.den * s₂.den - s₂.num * s₂.num) ≥ 0 :=
    Int.mul_nonneg h1' h2'
  omega

/-- Single-step discrete Port-Hamiltonian dissipation monotonicity. -/
theorem discrete_dissipation_step (H₀ D : Int) (hD : D ≥ 0) :
    H₀ - D ≤ H₀ := by
  omega

/-- Telescoping `n`-step discrete energy stability under non-negative dissipation schedule. -/
def energyAfterSteps (H₀ : Int) : List Int → Int
  | [] => H₀
  | d :: ds => energyAfterSteps (H₀ - d) ds

theorem energy_monotone_all_steps (H₀ : Int) (ds : List Int)
    (hnonneg : ∀ d ∈ ds, d ≥ 0) :
    energyAfterSteps H₀ ds ≤ H₀ := by
  induction ds generalizing H₀ with
  | nil =>
    simp [energyAfterSteps]
  | cons d rest ih =>
    simp only [energyAfterSteps]
    have hd : d ≥ 0 := hnonneg d (by simp)
    have hrest : ∀ x ∈ rest, x ≥ 0 := fun x hx => hnonneg x (by simp [hx])
    have hsub := ih (H₀ - d) hrest
    omega

/-- Lossless Dirac port interconnection strictly conserves total energy across coupled domains. -/
theorem dirac_port_energy_conservation (H₁ H₂ P₁ P₂ : Int)
    (hskew : P₁ + P₂ = 0) :
    (H₁ + P₁) + (H₂ + P₂) = H₁ + H₂ := by
  omega

/-- Lossy Dirac port interconnection with internal dissipation `D ≥ 0` never creates energy. -/
theorem dirac_port_dissipative_bound (H₁ H₂ P₁ P₂ D : Int)
    (hskew : P₁ + P₂ = 0) (hD : D ≥ 0) :
    (H₁ + P₁) + (H₂ + P₂) - D ≤ H₁ + H₂ := by
  omega

end GaugeProofs.Scattering
