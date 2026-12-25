import Lean

/-!
# GaugeProofs Kernel Axiom Audit (`lake test`)

Imports the compiled `GaugeProofs` environment and inspects EVERY declaration in the
`GaugeProofs` namespace using Lean 4's kernel axiom collector (`Lean.collectAxioms`):
1. Rejects ANY custom `axiom` declaration inside `GaugeProofs.*`.
2. Rejects `sorryAx` or ANY non-standard axiom in EVERY `theorem` inside `GaugeProofs.*`
   (only Lean's standard logical foundation `{propext, Classical.choice, Quot.sound}` is permitted).
3. Verifies a non-empty theorem suite was audited and exits non-zero on any failure.
-/

open Lean

private def allowedAxioms : List Name :=
  [`propext, `Classical.choice, `Quot.sound]

private def isInNamespace (root : Name) (decl : Name) : Bool :=
  root.isPrefixOf decl

def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `GaugeProofs }] {}
  let (customAxioms, theorems) :=
    env.constants.fold (init := (#[], #[])) fun (axs, thms) name (cinfo : ConstantInfo) =>
      if !isInNamespace `GaugeProofs name then
        (axs, thms)
      else
        match cinfo with
        | .axiomInfo _ => (axs.push name, thms)
        | .thmInfo _ => (axs, thms.push name)
        | _ => (axs, thms)

  if !customAxioms.isEmpty then
    IO.eprintln s!"FAIL: Found custom axiom declarations in GaugeProofs: {customAxioms.toList}"
    return 1

  let mut violations : Array (Name × List Name) := #[]
  let ctx : Core.Context := { fileName := "<audit>", fileMap := default }
  let st : Core.State := { env }
  for name in theorems do
    let (axioms, _) ← Core.CoreM.toIO (Lean.collectAxioms name) ctx st
    let bad := axioms.toList.filter (fun ax => !allowedAxioms.contains ax)
    if !bad.isEmpty then
      violations := violations.push (name, bad)

  if !violations.isEmpty then
    for (thm, bad) in violations do
      IO.eprintln s!"FAIL: Theorem `{thm}` depends on disallowed axioms: {bad}"
    return 1

  let userTheorems := theorems.filter (fun n => !n.isInternalDetail && !n.isInternal)
  if userTheorems.size < 25 then
    IO.eprintln s!"FAIL: Expected at least 25 user theorems in GaugeProofs, found {userTheorems.size}"
    return 1

  IO.println s!"OK: GaugeProofs verified {userTheorems.size} theorems ({theorems.size} kernel theorems total) with 0 sorry, 0 custom axioms (standard kernel axioms only)."
  return 0
