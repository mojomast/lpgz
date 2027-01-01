/-
  Lpgz/Basic.lean — Core constants and Byte ↔ (Nibble × Nibble) factorization
  for the LPGZ / NeonFW-SLM neural compression algorithm.
-/

namespace Lpgz

/-- Quantization bit precision (matching `PREC = 12` in `cli/lpgz.c`). -/
abbrev PREC : Nat := 12

/-- Total quantized frequency mass (`TFREQ = 2^12 = 4096`). -/
abbrev TFREQ : Nat := 2 ^ PREC

/-- Alphabet size for nibbles (`Fin 16`). -/
abbrev NUM_NIBBLES : Nat := 16

/-- Byte radix for rANS renormalization (`2^8 = 256`). -/
abbrev RANS_B : Nat := 256

/-- Lower bound of the rANS state invariant (`RANS_L = 2^23`). -/
abbrev RANS_L : Nat := 2 ^ 23

/-- Per-frequency renormalization threshold factor (`(RANS_L / TFREQ) * RANS_B = 2^19`). -/
abbrev RANS_XMAX_F : Nat := (RANS_L / TFREQ) * RANS_B

/-- Byte alphabet (`Fin 256`). -/
abbrev Byte := Fin 256

/-- Nibble alphabet (`Fin 16`). -/
abbrev Nibble := Fin 16

/-- Extract the high nibble (`b >> 4`). -/
def hiNibble (b : Byte) : Nibble :=
  ⟨b.val / 16, by omega⟩

/-- Extract the low nibble (`b & 15`). -/
def loNibble (b : Byte) : Nibble :=
  ⟨b.val % 16, by omega⟩

/-- Reconstruct a byte from high and low nibbles (`(hi << 4) | lo = 16 * hi + lo`). -/
def byteOfNibbles (hi lo : Nibble) : Byte :=
  ⟨16 * hi.val + lo.val, by omega⟩

theorem byteOfNibbles_nibbles (b : Byte) :
    byteOfNibbles (hiNibble b) (loNibble b) = b := by
  apply Fin.ext
  simp [byteOfNibbles, hiNibble, loNibble]
  omega

theorem hiNibble_byteOfNibbles (hi lo : Nibble) :
    hiNibble (byteOfNibbles hi lo) = hi := by
  apply Fin.ext
  simp [hiNibble, byteOfNibbles]
  omega

theorem loNibble_byteOfNibbles (hi lo : Nibble) :
    loNibble (byteOfNibbles hi lo) = lo := by
  apply Fin.ext
  simp [loNibble, byteOfNibbles]

theorem byteOfNibbles_injective {hi₁ lo₁ hi₂ lo₂ : Nibble}
    (h : byteOfNibbles hi₁ lo₁ = byteOfNibbles hi₂ lo₂) :
    hi₁ = hi₂ ∧ lo₁ = lo₂ := by
  constructor
  · rw [← hiNibble_byteOfNibbles hi₁ lo₁, h, hiNibble_byteOfNibbles]
  · rw [← loNibble_byteOfNibbles hi₁ lo₁, h, loNibble_byteOfNibbles]

end Lpgz
