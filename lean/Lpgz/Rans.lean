/-
  Lpgz/Rans.lean — Exact byte-renormalized rANS entropy coder (ryg_rans scheme,
  matching `cli/lpgz.c`: `PREC = 12`, `TFREQ = 4096`, `RANS_L = 2^23`, `RANS_B = 256`,
  `RANS_XMAX_F = 2^19`) and formal proofs of step-level and stream-level
  bijective round-trip inversion.
-/

import Lpgz.Basic
import Lpgz.PMF

namespace Lpgz

/-- State of the byte-renormalized rANS coder: integer state `x` plus LIFO stack
    of emitted renormalization bytes. -/
structure RansState where
  x     : Nat
  bytes : List Byte
  deriving Repr, DecidableEq

namespace RansState

/-- State invariant: `RANS_L ≤ x < RANS_L * RANS_B` (`[2^23, 2^31)`). -/
def Valid (st : RansState) : Prop :=
  RANS_L ≤ st.x ∧ st.x < RANS_L * RANS_B

/-- Initial rANS state `(RANS_L, [])`. -/
def init : RansState := ⟨RANS_L, []⟩

theorem init_valid : init.Valid := by
  constructor
  · exact Nat.le_refl RANS_L
  · show RANS_L < RANS_L * RANS_B
    decide

end RansState

/-- Encoder renormalization: emit low bytes while `x ≥ bound`. -/
def renormDown (bound : Nat) (hbound : 0 < bound) (x : Nat) (bs : List Byte) : RansState :=
  if h : x ≥ bound then
    renormDown bound hbound (x / RANS_B) (⟨x % RANS_B, Nat.mod_lt _ (by decide)⟩ :: bs)
  else
    ⟨x, bs⟩
termination_by x
decreasing_by
  have hx : 0 < x := by omega
  exact Nat.div_lt_self hx (by decide)

/-- Decoder renormalization: pull bytes while `x < RANS_L`. -/
def renormUp (x : Nat) (bs : List Byte) : RansState :=
  if x < RANS_L then
    match bs with
    | [] => ⟨x, []⟩
    | b :: rest => renormUp (x * RANS_B + b.val) rest
  else
    ⟨x, bs⟩

theorem renormDown_lt (bound : Nat) (hbound : 0 < bound) (x : Nat) (bs : List Byte) :
    (renormDown bound hbound x bs).x < bound := by
  unfold renormDown
  split
  · exact renormDown_lt bound hbound (x / RANS_B) _
  · dsimp only
    omega
termination_by x
decreasing_by
  have hx : 0 < x := by omega
  exact Nat.div_lt_self hx (by decide)

theorem renormDown_congr_bound {b₁ b₂ : Nat} (h : b₁ = b₂) (h₁ : 0 < b₁) (h₂ : 0 < b₂)
    (x : Nat) (bs : List Byte) :
    renormDown b₁ h₁ x bs = renormDown b₂ h₂ x bs := by
  subst h; rfl

theorem renormDown_ge (lo : Nat) (hlo : 0 < lo) (x : Nat) (bs : List Byte) (hx : lo ≤ x) :
    lo ≤ (renormDown (lo * RANS_B) (Nat.mul_pos hlo (by decide)) x bs).x := by
  unfold renormDown
  split
  · rename_i hge
    have hx' : lo ≤ x / RANS_B := (Nat.le_div_iff_mul_le (by decide)).mpr hge
    exact renormDown_ge lo hlo (x / RANS_B) _ hx'
  · dsimp only
    exact hx
termination_by x
decreasing_by
  have hxpos : 0 < x := by omega
  exact Nat.div_lt_self hxpos (by decide)

theorem renormUp_of_ge {x : Nat} (hx : RANS_L ≤ x) (bs : List Byte) :
    renormUp x bs = ⟨x, bs⟩ := by
  unfold renormUp
  have hnot : ¬ x < RANS_L := by omega
  simp [hnot]

/-- Core renormalization duality: for any `x < RANS_L * RANS_B`, `renormUp` after
    `renormDown` reduces directly to `renormUp` on the original `(x, bs)`. -/
theorem renormUp_renormDown_eq (bound : Nat) (hbound : 0 < bound) (x : Nat) (bs : List Byte)
    (hx : x < RANS_L * RANS_B) :
    let r := renormDown bound hbound x bs
    renormUp r.x r.bytes = renormUp x bs := by
  unfold renormDown
  split
  · rename_i hge
    have hdiv_lt : x / RANS_B < RANS_L := (Nat.div_lt_iff_lt_mul (by decide)).mpr hx
    have hL_lt : RANS_L < RANS_L * RANS_B := by decide
    have hdiv_lt_max : x / RANS_B < RANS_L * RANS_B := Nat.lt_trans hdiv_lt hL_lt
    have ih := renormUp_renormDown_eq bound hbound (x / RANS_B)
      (⟨x % RANS_B, Nat.mod_lt _ (by decide)⟩ :: bs) hdiv_lt_max
    dsimp only at ih ⊢
    rw [ih]
    conv => lhs; unfold renormUp
    simp only [hdiv_lt, ↓reduceIte]
    have hrecon : x / RANS_B * RANS_B + x % RANS_B = x := by
      rw [Nat.mul_comm]
      exact Nat.div_add_mod x RANS_B
    rw [hrecon]
  · rfl
termination_by x
decreasing_by
  have hxpos : 0 < x := by omega
  exact Nat.div_lt_self hxpos (by decide)

/-- Exact inverse of `renormDown` on any valid rANS state. -/
theorem renormUp_renormDown (bound : Nat) (hbound : 0 < bound) (st : RansState)
    (hv : st.Valid) :
    let r := renormDown bound hbound st.x st.bytes
    renormUp r.x r.bytes = st := by
  dsimp only
  rw [renormUp_renormDown_eq bound hbound st.x st.bytes hv.2]
  exact renormUp_of_ge hv.1 st.bytes

/-- Encode a single nibble `s` under `P : PositivePMF`. -/
def encodeSymbol (P : PositivePMF) (s : Nibble) (st : RansState) : RansState :=
  let f := P.freq s
  let c := P.cum s.val
  let bound := RANS_XMAX_F * f
  have hbound : 0 < bound := Nat.mul_pos (by decide) (P.pos s)
  let r := renormDown bound hbound st.x st.bytes
  ⟨(r.x / f) * TFREQ + (r.x % f) + c, r.bytes⟩

/-- Decode a single nibble under `P : PositivePMF`. -/
def decodeSymbol (P : PositivePMF) (st : RansState) : Nibble × RansState :=
  let v := st.x % TFREQ
  let q := st.x / TFREQ
  let s := P.findSymbol v
  let f := P.freq s
  let c := P.cum s.val
  let x_prev := f * q + (v - c)
  (s, renormUp x_prev st.bytes)

/-- `encodeSymbol` preserves the rANS state invariant `RANS_L ≤ x < RANS_L * RANS_B`. -/
theorem encodeSymbol_valid (P : PositivePMF) (s : Nibble) (st : RansState)
    (hv : st.Valid) : (encodeSymbol P s st).Valid := by
  unfold encodeSymbol
  dsimp only
  let f := P.freq s
  let c := P.cum s.val
  have hf_pos : 0 < f := P.pos s
  have hf_le : f ≤ TFREQ := P.freq_le_tfreq s
  have hcf_le : c + f ≤ TFREQ := P.cum_add_freq_le s
  have hlo_pos : 0 < (RANS_L / TFREQ) * f := Nat.mul_pos (by decide) hf_pos
  have hlo_le_x : (RANS_L / TFREQ) * f ≤ st.x := by
    have hmul : (RANS_L / TFREQ) * f ≤ (RANS_L / TFREQ) * TFREQ :=
      Nat.mul_le_mul_left (RANS_L / TFREQ) hf_le
    have heq : (RANS_L / TFREQ) * TFREQ = RANS_L := by decide
    rw [heq] at hmul
    exact Nat.le_trans hmul hv.1
  have hbound_pos : 0 < RANS_XMAX_F * f := Nat.mul_pos (by decide) hf_pos
  have hr_lt : (renormDown (RANS_XMAX_F * f) hbound_pos st.x st.bytes).x < RANS_XMAX_F * f :=
    renormDown_lt _ _ _ _
  have hr_ge : (RANS_L / TFREQ) * f ≤
      (renormDown (RANS_XMAX_F * f) hbound_pos st.x st.bytes).x := by
    have hbound_eq : RANS_XMAX_F * f = ((RANS_L / TFREQ) * f) * RANS_B := by
      show ((RANS_L / TFREQ) * RANS_B) * f = ((RANS_L / TFREQ) * f) * RANS_B
      rw [Nat.mul_right_comm]
    have h := renormDown_ge ((RANS_L / TFREQ) * f) hlo_pos st.x st.bytes hlo_le_x
    have heq_r := renormDown_congr_bound hbound_eq hbound_pos (Nat.mul_pos hlo_pos (by decide)) st.x st.bytes
    rw [heq_r]
    exact h
  let rx := (renormDown (RANS_XMAX_F * f) hbound_pos st.x st.bytes).x
  have hq_ge : RANS_L / TFREQ ≤ rx / f := by
    have h1 : (RANS_L / TFREQ) * f / f ≤ rx / f := Nat.div_le_div_right hr_ge
    rwa [Nat.mul_div_cancel _ hf_pos] at h1
  have hq_lt : rx / f < (RANS_L / TFREQ) * RANS_B := by
    rw [Nat.div_lt_iff_lt_mul hf_pos]
    exact hr_lt
  have hmod_lt : rx % f < f := Nat.mod_lt rx hf_pos
  constructor
  · show RANS_L ≤ rx / f * TFREQ + rx % f + c
    have hmul : (RANS_L / TFREQ) * TFREQ ≤ (rx / f) * TFREQ :=
      Nat.mul_le_mul_right TFREQ hq_ge
    have heq : (RANS_L / TFREQ) * TFREQ = RANS_L := by decide
    rw [heq] at hmul
    exact Nat.le_trans hmul (Nat.le_trans (Nat.le_add_right _ _) (Nat.le_add_right _ _))
  · show rx / f * TFREQ + rx % f + c < RANS_L * RANS_B
    have hq_le : rx / f + 1 ≤ (RANS_L / TFREQ) * RANS_B := hq_lt
    have hmul : (rx / f + 1) * TFREQ ≤ ((RANS_L / TFREQ) * RANS_B) * TFREQ :=
      Nat.mul_le_mul_right TFREQ hq_le
    rw [Nat.add_mul, Nat.one_mul] at hmul
    have heq : ((RANS_L / TFREQ) * RANS_B) * TFREQ = RANS_L * RANS_B := by decide
    rw [heq] at hmul
    have hrem : rx % f + c < TFREQ :=
      Nat.lt_of_lt_of_le (Nat.add_lt_add_right hmod_lt c) (by rw [Nat.add_comm]; exact hcf_le)
    rw [Nat.add_assoc]
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hrem _) hmul

/-- Step-level round-trip inversion: `decodeSymbol P (encodeSymbol P s st) = (s, st)`
    for every `P : PositivePMF`, every nibble `s : Fin 16`, and every valid rANS state. -/
theorem decodeSymbol_encodeSymbol (P : PositivePMF) (s : Nibble) (st : RansState)
    (hv : st.Valid) :
    decodeSymbol P (encodeSymbol P s st) = (s, st) := by
  unfold decodeSymbol encodeSymbol
  dsimp only
  let f := P.freq s
  let c := P.cum s.val
  have hf_pos : 0 < f := P.pos s
  have hcf_le : c + f ≤ TFREQ := P.cum_add_freq_le s
  have hbound_pos : 0 < RANS_XMAX_F * f := Nat.mul_pos (by decide) hf_pos
  let r := renormDown (RANS_XMAX_F * f) hbound_pos st.x st.bytes
  have hmod_lt : r.x % f < f := Nat.mod_lt r.x hf_pos
  have hrem_lt : r.x % f + c < TFREQ := by omega
  have hT_pos : 0 < TFREQ := by decide
  have hx_eq : r.x / f * TFREQ + r.x % f + c = (r.x % f + c) + TFREQ * (r.x / f) := by
    rw [Nat.mul_comm]
    omega
  have hv_eq : (r.x / f * TFREQ + r.x % f + c) % TFREQ = r.x % f + c := by
    rw [hx_eq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hrem_lt]
  have hq_eq : (r.x / f * TFREQ + r.x % f + c) / TFREQ = r.x / f := by
    rw [hx_eq, Nat.add_mul_div_left _ _ hT_pos, Nat.div_eq_of_lt hrem_lt, Nat.zero_add]
  have hfind : P.findSymbol (r.x % f + c) = s := by
    apply P.findSymbol_unique s
    · omega
    · rw [P.cum_succ s]
      omega
  show (P.findSymbol ((r.x / f * TFREQ + r.x % f + c) % TFREQ),
        renormUp (P.freq (P.findSymbol ((r.x / f * TFREQ + r.x % f + c) % TFREQ)) *
                  ((r.x / f * TFREQ + r.x % f + c) / TFREQ) +
                  ((r.x / f * TFREQ + r.x % f + c) % TFREQ -
                   P.cum (P.findSymbol ((r.x / f * TFREQ + r.x % f + c) % TFREQ)).val)) r.bytes) = (s, st)
  rw [hv_eq, hq_eq, hfind]
  have hx_recon : f * (r.x / f) + (r.x % f + c - c) = r.x := by
    rw [Nat.add_sub_cancel]
    exact Nat.div_add_mod r.x f
  show (s, renormUp (f * (r.x / f) + (r.x % f + c - c)) r.bytes) = (s, st)
  rw [hx_recon]
  have hrenorm : renormUp r.x r.bytes = st :=
    renormUp_renormDown (RANS_XMAX_F * f) hbound_pos st hv
  rw [hrenorm]

/-! ### Stream-level rANS encode / decode -/

/-- LIFO rANS stream encoder: encodes `rest` first, then `(s, P)` on top of the stack
    so the decoder pops symbols in forward order. -/
def encodeStream (syms : List (Nibble × PositivePMF)) (st : RansState) : RansState :=
  match syms with
  | [] => st
  | (s, P) :: rest => encodeSymbol P s (encodeStream rest st)

/-- Forward rANS stream decoder over a list of PMFs. -/
def decodeStream (pmfs : List PositivePMF) (st : RansState) : List Nibble × RansState :=
  match pmfs with
  | [] => ([], st)
  | P :: rest =>
    let (s, st') := decodeSymbol P st
    let (ss, st'') := decodeStream rest st'
    (s :: ss, st'')

theorem encodeStream_valid (syms : List (Nibble × PositivePMF)) (st : RansState)
    (hv : st.Valid) : (encodeStream syms st).Valid := by
  induction syms with
  | nil => exact hv
  | cons p rest ih =>
    exact encodeSymbol_valid p.2 p.1 (encodeStream rest st) ih

/-- Stream-level round-trip inversion for arbitrary finite sequences of `(Nibble, PositivePMF)`. -/
theorem decodeStream_encodeStream (syms : List (Nibble × PositivePMF)) (st : RansState)
    (hv : st.Valid) :
    decodeStream (syms.map Prod.snd) (encodeStream syms st) = (syms.map Prod.fst, st) := by
  induction syms with
  | nil => rfl
  | cons p rest ih =>
    simp only [List.map_cons, encodeStream, decodeStream]
    have hv_rest : (encodeStream rest st).Valid := encodeStream_valid rest st hv
    rw [decodeSymbol_encodeSymbol p.2 p.1 (encodeStream rest st) hv_rest]
    dsimp only
    rw [ih]

end Lpgz
