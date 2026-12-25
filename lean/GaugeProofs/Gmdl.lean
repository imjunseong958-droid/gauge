/-!
# `.gmdl` v2 Binary Weight Archive Invariants (`gauge-gmdl`)

Formalizes the 64-byte alignment and contiguous tensor slab layout of `.gmdl` v2 archives
(`crates/core/gauge-gmdl/src/lib.rs`, compatible with `geode/gmdl.py` and `glint`):
- `[0..48]` fixed header (`magic || manifest_len || flags || sha256`)
- `[48..48 + manifest_len]` canonical UTF-8 JSON manifest
- zero padding up to next 64-byte boundary (`alignUp64`)
- `[slabStart..slabStart + slabLen]` 64-byte-aligned GPU-ready tensor slab
-/

namespace GaugeProofs.Gmdl

/-- GPU storage alignment for `.gmdl` v2 tensor slabs. -/
def GMDL_ALIGNMENT : Nat := 64

/-- Fixed `.gmdl` v2 header byte count (`8 + 4 + 4 + 32`). -/
def HEADER_BYTES : Nat := 48

/-- Maximum manifest JSON length (`8 MiB`). -/
def MAX_MANIFEST_BYTES : Nat := 8 * 1024 * 1024

/-- Round `n` up to the next multiple of 64 bytes. -/
def alignUp64 (n : Nat) : Nat :=
  ((n + 63) / 64) * 64

/-- Byte offset where the contiguous tensor slab begins. -/
def slabStart (manifestLen : Nat) : Nat :=
  alignUp64 (HEADER_BYTES + manifestLen)

/-- Supported numeric tensor element types in `.gmdl`. -/
inductive TensorDType where
  | f32
  | f16
  | bf16
  | i32
  | u32
  deriving DecidableEq, Repr

/-- Element byte width matching `TensorDType::byte_size`. -/
def TensorDType.byteSize : TensorDType → Nat
  | .f32 | .i32 | .u32 => 4
  | .f16 | .bf16 => 2

theorem alignUp64_mod_eq_zero (n : Nat) : alignUp64 n % 64 = 0 := by
  unfold alignUp64
  omega

theorem le_alignUp64 (n : Nat) : n ≤ alignUp64 n := by
  unfold alignUp64
  omega

theorem alignUp64_lt_add (n : Nat) : alignUp64 n < n + 64 := by
  unfold alignUp64
  omega

theorem alignUp64_idempotent (n : Nat) : alignUp64 (alignUp64 n) = alignUp64 n := by
  unfold alignUp64
  omega

theorem alignUp64_monotone (a b : Nat) (h : a ≤ b) : alignUp64 a ≤ alignUp64 b := by
  unfold alignUp64
  omega

theorem header_manifest_before_slab (manifestLen : Nat) :
    HEADER_BYTES + manifestLen ≤ slabStart manifestLen := by
  unfold slabStart
  exact le_alignUp64 (HEADER_BYTES + manifestLen)

theorem slabStart_aligned (manifestLen : Nat) :
    slabStart manifestLen % GMDL_ALIGNMENT = 0 := by
  unfold slabStart GMDL_ALIGNMENT
  exact alignUp64_mod_eq_zero (HEADER_BYTES + manifestLen)

theorem padding_strictly_less_than_alignment (manifestLen : Nat) :
    slabStart manifestLen - (HEADER_BYTES + manifestLen) < GMDL_ALIGNMENT := by
  unfold slabStart GMDL_ALIGNMENT
  have h1 := le_alignUp64 (HEADER_BYTES + manifestLen)
  have h2 := alignUp64_lt_add (HEADER_BYTES + manifestLen)
  omega

theorem tensor_slice_in_slab (manifestLen offset byteLen slabLen : Nat)
    (h : offset + byteLen ≤ slabLen) :
    slabStart manifestLen + offset + byteLen ≤ slabStart manifestLen + slabLen := by
  omega

theorem tensor_dtype_divides_alignment (dt : TensorDType) :
    GMDL_ALIGNMENT % dt.byteSize = 0 ∧ dt.byteSize ≥ 2 := by
  cases dt <;> decide

end GaugeProofs.Gmdl
