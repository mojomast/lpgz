/-
  Lpgz/InterleavedRans.lean — Formal verification of NeonFW-SLM v2:
    1. 4-Way Stream Split / Join Bijection (exact for all `bs : List Byte`, incl. `len < 4`)
    2. 4-Way Interleaved rANS with super-chunking (`SC_STEPS = 4096`) and shared
       online-SGD fast-weight neural state (`decompressBlock4_compressBlock4`, injectivity)
    3. Multi-Block `LPZF` Frame Completeness (`decompressFrame_compressFrame`, injectivity)
    4. Pluggable Drop-In `NeuralBackboneSpec` & `FastWeightLayerSpec` Universality Theorem
    5. Epoch-Invalidated Causal Neural CDF Cache (`CachedCausalModel`, `cached_model_equiv`)
    6. Level-Adaptive Multi-Tier `LPZF` Frame Completeness (`TieredFrame`,
       `decompressTieredFrame_compressTieredFrame`, `compressTieredFrame_injective`)
-/

import Lpgz.Basic
import Lpgz.PMF
import Lpgz.NeuralModel
import Lpgz.Rans
import Lpgz.Completeness

namespace Lpgz

/-- Super-chunk step count matching `SC_STEPS = 4096` in `rust/src/engine.rs`. -/
abbrev SC_STEPS : Nat := 4096

/-- Default LPZF block size matching `BLOCK_SIZE = 65536` in `rust/src/engine.rs`. -/
abbrev BLOCK_SIZE : Nat := 65536

/-! ### 4-Lane Container (`Quad`) -/

/-- A 4-lane tuple corresponding to the 4 interleaved rANS streams. -/
structure Quad (α : Type) where
  s0 : α
  s1 : α
  s2 : α
  s3 : α
  deriving Repr, DecidableEq

namespace Quad

/-- Map a function across all 4 lanes. -/
def map {α β : Type} (f : α → β) (q : Quad α) : Quad β :=
  ⟨f q.s0, f q.s1, f q.s2, f q.s3⟩

/-- Zip two 4-lane tuples with a binary function. -/
def zipWith {α β γ : Type} (f : α → β → γ) (a : Quad α) (b : Quad β) : Quad γ :=
  ⟨f a.s0 b.s0, f a.s1 b.s1, f a.s2 b.s2, f a.s3 b.s3⟩

/-- All 4 rANS states satisfy the `RansState.Valid` invariant. -/
def Valid (q : Quad RansState) : Prop :=
  q.s0.Valid ∧ q.s1.Valid ∧ q.s2.Valid ∧ q.s3.Valid

/-- Initial 4-lane rANS state. -/
def initRans : Quad RansState :=
  ⟨RansState.init, RansState.init, RansState.init, RansState.init⟩

theorem initRans_valid : initRans.Valid :=
  ⟨RansState.init_valid, RansState.init_valid, RansState.init_valid, RansState.init_valid⟩

/-- Decidable check for `Quad.Valid`. -/
def isValidBool (q : Quad RansState) : Bool :=
  (RANS_L ≤ q.s0.x && q.s0.x < RANS_L * RANS_B) &&
  (RANS_L ≤ q.s1.x && q.s1.x < RANS_L * RANS_B) &&
  (RANS_L ≤ q.s2.x && q.s2.x < RANS_L * RANS_B) &&
  (RANS_L ≤ q.s3.x && q.s3.x < RANS_L * RANS_B)

theorem isValidBool_eq_true_iff (q : Quad RansState) :
    q.isValidBool = true ↔ q.Valid := by
  simp [isValidBool, Valid, RansState.Valid, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

end Quad

/-! ### 1. 4-Way Stream Split / Join Bijection -/

/-- Decomposition of a byte block into 4 contiguous equal-length quarter-streams
    plus `rem < 4` tail bytes (matching `compress_block_with_ctx` in `engine.rs`). -/
structure Split4 where
  s0   : List Byte
  s1   : List Byte
  s2   : List Byte
  s3   : List Byte
  tail : List Byte
  deriving Repr, DecidableEq

/-- Split any byte sequence `bs` into 4 quarter-streams of length `L = bs.length / 4`
    and a tail of length `bs.length % 4 < 4`. -/
def split4 (bs : List Byte) : Split4 :=
  let L := bs.length / 4
  { s0   := bs.take L
    s1   := (bs.drop L).take L
    s2   := (bs.drop (2 * L)).take L
    s3   := (bs.drop (3 * L)).take L
    tail := bs.drop (4 * L) }

/-- Rejoin 4 quarter-streams and a tail back into a single byte sequence. -/
def join4 (sp : Split4) : List Byte :=
  sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail

/-- Exact length invariants of `split4` for all `bs : List Byte` (including `bs.length < 4`). -/
theorem split4_lengths (bs : List Byte) :
    let sp := split4 bs
    let L := bs.length / 4
    sp.s0.length = L ∧
    sp.s1.length = L ∧
    sp.s2.length = L ∧
    sp.s3.length = L ∧
    sp.tail.length = bs.length % 4 ∧
    sp.tail.length < 4 := by
  simp only [split4, List.length_take, List.length_drop]
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega⟩

/-- **4-Way Split/Join Left Inverse**: `join4 (split4 bs) = bs` for EVERY `bs : List Byte`. -/
theorem join4_split4 (bs : List Byte) : join4 (split4 bs) = bs := by
  unfold join4 split4
  dsimp only
  let L := bs.length / 4
  change bs.take L ++ (bs.drop L).take L ++ (bs.drop (2 * L)).take L ++
      (bs.drop (3 * L)).take L ++ bs.drop (4 * L) = bs
  have h3 : (bs.drop (3 * L)).take L ++ bs.drop (4 * L) = bs.drop (3 * L) := by
    have h4 : bs.drop (4 * L) = (bs.drop (3 * L)).drop L := by
      rw [List.drop_drop]
      congr 1; omega
    rw [h4, List.take_append_drop]
  have h2 : (bs.drop (2 * L)).take L ++ bs.drop (3 * L) = bs.drop (2 * L) := by
    have h3' : bs.drop (3 * L) = (bs.drop (2 * L)).drop L := by
      rw [List.drop_drop]
      congr 1; omega
    rw [h3', List.take_append_drop]
  have h1 : (bs.drop L).take L ++ bs.drop (2 * L) = bs.drop L := by
    have h2' : bs.drop (2 * L) = (bs.drop L).drop L := by
      rw [List.drop_drop]
      congr 1; omega
    rw [h2', List.take_append_drop]
  rw [List.append_assoc, List.append_assoc, List.append_assoc, h3, h2, h1, List.take_append_drop]

private theorem take_append_eq_left {α : Type} (xs ys : List α) {n : Nat} (h : xs.length = n) :
    (xs ++ ys).take n = xs := by
  subst h
  simp

private theorem drop_append_eq_right {α : Type} (xs ys : List α) {n : Nat} (h : xs.length = n) :
    (xs ++ ys).drop n = ys := by
  subst h
  simp

/-- **4-Way Split/Join Right Inverse**: any well-formed `Split4` (4 streams of equal
    length `L` and `tail.length < 4`) is recovered exactly by `split4 (join4 sp)`. -/
theorem split4_join4 (sp : Split4) (L : Nat)
    (h0 : sp.s0.length = L) (h1 : sp.s1.length = L)
    (h2 : sp.s2.length = L) (h3 : sp.s3.length = L)
    (ht : sp.tail.length < 4) :
    split4 (join4 sp) = sp := by
  unfold split4 join4
  have hlen : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).length / 4 = L := by
    simp [h0, h1, h2, h3]
    omega
  rw [hlen]
  have ha0 : sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail =
      sp.s0 ++ (sp.s1 ++ (sp.s2 ++ (sp.s3 ++ sp.tail))) := by
    simp [List.append_assoc]
  have hd1 : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).drop L =
      sp.s1 ++ (sp.s2 ++ (sp.s3 ++ sp.tail)) := by
    rw [ha0]; exact drop_append_eq_right sp.s0 _ h0
  have hd2 : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).drop (2 * L) =
      sp.s2 ++ (sp.s3 ++ sp.tail) := by
    have : 2 * L = L + L := by omega
    rw [this, ← List.drop_drop, hd1]
    exact drop_append_eq_right sp.s1 _ h1
  have hd3 : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).drop (3 * L) =
      sp.s3 ++ sp.tail := by
    have : 3 * L = 2 * L + L := by omega
    rw [this, ← List.drop_drop, hd2]
    exact drop_append_eq_right sp.s2 _ h2
  have hd4 : (sp.s0 ++ sp.s1 ++ sp.s2 ++ sp.s3 ++ sp.tail).drop (4 * L) =
      sp.tail := by
    have : 4 * L = 3 * L + L := by omega
    rw [this, ← List.drop_drop, hd3]
    exact drop_append_eq_right sp.s3 _ h3
  cases sp with
  | mk s0 s1 s2 s3 tail =>
    dsimp only at h0 h1 h2 h3 ht ha0 hd1 hd2 hd3 hd4 ⊢
    congr 1
    · rw [ha0]; exact take_append_eq_left s0 _ h0
    · rw [hd1]; exact take_append_eq_left s1 _ h1
    · rw [hd2]; exact take_append_eq_left s2 _ h2
    · rw [hd3]; exact take_append_eq_left s3 _ h3

/-! ### Zip / Unzip between 4 Byte Streams and Lockstep `List (Quad Byte)` -/

/-- Zip 4 byte streams step-by-step into lockstep 4-lane steps. -/
def zip4 : List Byte → List Byte → List Byte → List Byte → List (Quad Byte)
  | b0 :: r0, b1 :: r1, b2 :: r2, b3 :: r3 => ⟨b0, b1, b2, b3⟩ :: zip4 r0 r1 r2 r3
  | _, _, _, _ => []

/-- Unzip lockstep 4-lane steps back into 4 byte streams. -/
def unzip4 : List (Quad Byte) → Quad (List Byte)
  | [] => ⟨[], [], [], []⟩
  | q :: qs =>
    let rest := unzip4 qs
    ⟨q.s0 :: rest.s0, q.s1 :: rest.s1, q.s2 :: rest.s2, q.s3 :: rest.s3⟩

theorem unzip4_zip4 (s0 s1 s2 s3 : List Byte) (L : Nat)
    (h0 : s0.length = L) (h1 : s1.length = L) (h2 : s2.length = L) (h3 : s3.length = L) :
    unzip4 (zip4 s0 s1 s2 s3) = ⟨s0, s1, s2, s3⟩ := by
  induction L generalizing s0 s1 s2 s3 with
  | zero =>
    cases s0 with
    | cons => simp at h0
    | nil =>
      cases s1 with
      | cons => simp at h1
      | nil =>
        cases s2 with
        | cons => simp at h2
        | nil =>
          cases s3 with
          | cons => simp at h3
          | nil => rfl
  | succ L ih =>
    cases s0 with
    | nil => simp at h0
    | cons b0 r0 =>
      cases s1 with
      | nil => simp at h1
      | cons b1 r1 =>
        cases s2 with
        | nil => simp at h2
        | cons b2 r2 =>
          cases s3 with
          | nil => simp at h3
          | cons b3 r3 =>
            simp only [zip4, unzip4]
            rw [ih r0 r1 r2 r3 (by simpa using h0) (by simpa using h1)
                  (by simpa using h2) (by simpa using h3)]

theorem zip4_unzip4 (qs : List (Quad Byte)) :
    let u := unzip4 qs
    zip4 u.s0 u.s1 u.s2 u.s3 = qs := by
  induction qs with
  | nil => rfl
  | cons q qs ih =>
    simp only [unzip4, zip4]
    rw [ih]

/-! ### Generic Fixed-Size Chunking (Used for Both Super-Chunks and LPZF Blocks) -/

/-- Partition any list `xs` into contiguous chunks of size at most `k` (`k > 0`).
    Returns `[]` for `xs = []`. -/
def chunkList {α : Type} (k : Nat) (hk : 0 < k) (xs : List α) : List (List α) :=
  match xs with
  | [] => []
  | x :: rest => (x :: rest).take k :: chunkList k hk ((x :: rest).drop k)
termination_by xs.length
decreasing_by
  simp only [List.length_drop, List.length_cons]
  omega

/-- Concatenating (`flatten`) all chunks recovers `xs` identically. -/
theorem chunkList_flatten {α : Type} (k : Nat) (hk : 0 < k) (xs : List α) :
    (chunkList k hk xs).flatten = xs := by
  match xs with
  | [] =>
    unfold chunkList
    rfl
  | x :: rest =>
    unfold chunkList
    rw [List.flatten_cons, chunkList_flatten k hk ((x :: rest).drop k), List.take_append_drop]
termination_by xs.length
decreasing_by
  simp only [List.length_drop, List.length_cons]
  omega

/-- Every chunk produced by `chunkList k hk xs` has length `≤ k`. -/
theorem chunkList_length_le {α : Type} (k : Nat) (hk : 0 < k) (xs : List α) :
    ∀ c ∈ chunkList k hk xs, c.length ≤ k := by
  match xs with
  | [] =>
    unfold chunkList
    intro c hc; simp at hc
  | x :: rest =>
    unfold chunkList
    intro c hc
    simp only [List.mem_cons] at hc
    rcases hc with rfl | hmem
    · simp only [List.length_take]; exact Nat.min_le_left _ _
    · exact chunkList_length_le k hk ((x :: rest).drop k) c hmem
termination_by xs.length
decreasing_by
  simp only [List.length_drop, List.length_cons]
  omega

/-! ### 2. 4-Way Interleaved rANS with Shared Causal Fast-Weight Neural Model -/

/-- General interface for a 4-way lockstep causal nibble predictor with shared
    online-SGD fast-weight state (matching NeonFW-SLM v2 in `rust/src/engine.rs`). -/
structure Causal4Model where
  State     : Type
  initState : State
  predictHi : State → Quad PositivePMF
  predictLo : State → Quad Nibble → Quad PositivePMF
  update    : State → Quad Byte → State

/-- Run the 4-way causal model forward over a super-chunk of lockstep `Quad Byte` steps,
    producing 4 per-lane `(Nibble × PositivePMF)` streams and the final shared state. -/
def causal4Symbols (M : Causal4Model) (st : M.State) :
    List (Quad Byte) → Quad (List (Nibble × PositivePMF)) × M.State
  | [] => (⟨[], [], [], []⟩, st)
  | q :: qs =>
    let hi := q.map hiNibble
    let lo := q.map loNibble
    let pmfHi := M.predictHi st
    let pmfLo := M.predictLo st hi
    let (rest, stFinal) := causal4Symbols M (M.update st q) qs
    (⟨(hi.s0, pmfHi.s0) :: (lo.s0, pmfLo.s0) :: rest.s0,
      (hi.s1, pmfHi.s1) :: (lo.s1, pmfLo.s1) :: rest.s1,
      (hi.s2, pmfHi.s2) :: (lo.s2, pmfLo.s2) :: rest.s2,
      (hi.s3, pmfHi.s3) :: (lo.s3, pmfLo.s3) :: rest.s3⟩,
     stFinal)

/-- Every PMF emitted across all 4 lanes by `causal4Symbols` is strictly positive
    and satisfies Kraft's equality (`cum 16 = TFREQ`). -/
theorem causal4Symbols_kraft_complete (M : Causal4Model) (st : M.State) (qs : List (Quad Byte)) :
    let syms := (causal4Symbols M st qs).1
    (∀ p ∈ syms.s0, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s1, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s2, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s3, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) := by
  refine ⟨fun p _ => ⟨p.2.pos, p.2.kraft_sum_eq⟩,
          fun p _ => ⟨p.2.pos, p.2.kraft_sum_eq⟩,
          fun p _ => ⟨p.2.pos, p.2.kraft_sum_eq⟩,
          fun p _ => ⟨p.2.pos, p.2.kraft_sum_eq⟩⟩

/-- Encode 4 independent symbol streams into 4 independent rANS states. -/
def encodeQuadStream (syms : Quad (List (Nibble × PositivePMF))) (base : Quad RansState) :
    Quad RansState :=
  ⟨encodeStream syms.s0 base.s0,
   encodeStream syms.s1 base.s1,
   encodeStream syms.s2 base.s2,
   encodeStream syms.s3 base.s3⟩

theorem encodeQuadStream_valid (syms : Quad (List (Nibble × PositivePMF)))
    (base : Quad RansState) (hv : base.Valid) :
    (encodeQuadStream syms base).Valid :=
  ⟨encodeStream_valid syms.s0 base.s0 hv.1,
   encodeStream_valid syms.s1 base.s1 hv.2.1,
   encodeStream_valid syms.s2 base.s2 hv.2.2.1,
   encodeStream_valid syms.s3 base.s3 hv.2.2.2⟩

/-- Decode one nibble from each of the 4 rANS streams in lockstep. -/
def decodeQuadSymbol (pmfs : Quad PositivePMF) (st : Quad RansState) :
    Quad Nibble × Quad RansState :=
  let (n0, r0) := decodeSymbol pmfs.s0 st.s0
  let (n1, r1) := decodeSymbol pmfs.s1 st.s1
  let (n2, r2) := decodeSymbol pmfs.s2 st.s2
  let (n3, r3) := decodeSymbol pmfs.s3 st.s3
  (⟨n0, n1, n2, n3⟩, ⟨r0, r1, r2, r3⟩)

/-- 4-way lockstep causal decompression loop for a single super-chunk. -/
def decompressSuperChunk4Loop (M : Causal4Model) :
    Nat → M.State → Quad RansState → List (Quad Byte) × M.State × Quad RansState
  | 0, mState, rState => ([], mState, rState)
  | n + 1, mState, rState =>
    let pmfHi := M.predictHi mState
    let (hi, rState1) := decodeQuadSymbol pmfHi rState
    let pmfLo := M.predictLo mState hi
    let (lo, rState2) := decodeQuadSymbol pmfLo rState1
    let q : Quad Byte := Quad.zipWith byteOfNibbles hi lo
    let mState' := M.update mState q
    let (rest, mFinal, rFinal) := decompressSuperChunk4Loop M n mState' rState2
    (q :: rest, mFinal, rFinal)

/-- **4-Way Causal Lockstep Invariance Theorem**:
    Decoding `qs.length` lockstep 4-way steps from `encodeQuadStream (causal4Symbols M mState qs).1 rBase`
    recovers the exact `Quad Byte` sequence `qs`, ends in the exact same shared neural
    state `(causal4Symbols M mState qs).2`, and restores all 4 rANS states to `rBase`. -/
theorem causal4_lockstep_invariance (M : Causal4Model) (qs : List (Quad Byte))
    (mState : M.State) (rBase : Quad RansState) (hr : rBase.Valid) :
    decompressSuperChunk4Loop M qs.length mState
      (encodeQuadStream (causal4Symbols M mState qs).1 rBase) =
      (qs, (causal4Symbols M mState qs).2, rBase) := by
  induction qs generalizing mState with
  | nil => rfl
  | cons q qs ih =>
    simp only [List.length_cons, causal4Symbols, encodeQuadStream, decompressSuperChunk4Loop,
      decodeQuadSymbol, encodeStream, Quad.zipWith]
    have hv0_t := encodeStream_valid (causal4Symbols M (M.update mState q) qs).1.s0 rBase.s0 hr.1
    have hv1_t := encodeStream_valid (causal4Symbols M (M.update mState q) qs).1.s1 rBase.s1 hr.2.1
    have hv2_t := encodeStream_valid (causal4Symbols M (M.update mState q) qs).1.s2 rBase.s2 hr.2.2.1
    have hv3_t := encodeStream_valid (causal4Symbols M (M.update mState q) qs).1.s3 rBase.s3 hr.2.2.2
    have hv0_lo := encodeSymbol_valid (M.predictLo mState (q.map hiNibble)).s0 (q.map loNibble).s0 _ hv0_t
    have hv1_lo := encodeSymbol_valid (M.predictLo mState (q.map hiNibble)).s1 (q.map loNibble).s1 _ hv1_t
    have hv2_lo := encodeSymbol_valid (M.predictLo mState (q.map hiNibble)).s2 (q.map loNibble).s2 _ hv2_t
    have hv3_lo := encodeSymbol_valid (M.predictLo mState (q.map hiNibble)).s3 (q.map loNibble).s3 _ hv3_t
    rw [decodeSymbol_encodeSymbol (M.predictHi mState).s0 (q.map hiNibble).s0 _ hv0_lo]
    rw [decodeSymbol_encodeSymbol (M.predictHi mState).s1 (q.map hiNibble).s1 _ hv1_lo]
    rw [decodeSymbol_encodeSymbol (M.predictHi mState).s2 (q.map hiNibble).s2 _ hv2_lo]
    rw [decodeSymbol_encodeSymbol (M.predictHi mState).s3 (q.map hiNibble).s3 _ hv3_lo]
    dsimp only
    have hhi_eq : (⟨(q.map hiNibble).s0, (q.map hiNibble).s1,
                    (q.map hiNibble).s2, (q.map hiNibble).s3⟩ : Quad Nibble) = q.map hiNibble := rfl
    rw [hhi_eq]
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (q.map hiNibble)).s0 (q.map loNibble).s0 _ hv0_t]
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (q.map hiNibble)).s1 (q.map loNibble).s1 _ hv1_t]
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (q.map hiNibble)).s2 (q.map loNibble).s2 _ hv2_t]
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (q.map hiNibble)).s3 (q.map loNibble).s3 _ hv3_t]
    dsimp only
    have hq_eq : (⟨byteOfNibbles (q.map hiNibble).s0 (q.map loNibble).s0,
                   byteOfNibbles (q.map hiNibble).s1 (q.map loNibble).s1,
                   byteOfNibbles (q.map hiNibble).s2 (q.map loNibble).s2,
                   byteOfNibbles (q.map hiNibble).s3 (q.map loNibble).s3⟩ : Quad Byte) = q := by
      cases q; simp [Quad.map, byteOfNibbles_nibbles]
    rw [hq_eq]
    have hih := ih (M.update mState q)
    simp only [encodeQuadStream] at hih
    rw [hih]

/-- Compressed representation of a single super-chunk (up to `SC_STEPS = 4096` lockstep steps). -/
structure SuperChunk4 where
  steps  : Nat
  states : Quad RansState
  deriving Repr, DecidableEq

/-- Encode a list of super-chunks, threading the shared causal neural state across
    super-chunks while resetting the 4 rANS states to `Quad.initRans` per super-chunk. -/
def encodeSuperChunks4 (M : Causal4Model) (mState : M.State) :
    List (List (Quad Byte)) → List SuperChunk4
  | [] => []
  | sc :: rest =>
    let (syms, mNext) := causal4Symbols M mState sc
    let encoded : SuperChunk4 := ⟨sc.length, encodeQuadStream syms Quad.initRans⟩
    encoded :: encodeSuperChunks4 M mNext rest

/-- Decode a list of super-chunks, verifying all 4 rANS state invariants before each
    super-chunk and verifying clean return to `Quad.initRans` after each super-chunk. -/
def decodeSuperChunks4 (M : Causal4Model) (mState : M.State) :
    List SuperChunk4 → Option (List (Quad Byte))
  | [] => some []
  | sc :: rest =>
    if sc.states.isValidBool then
      let (qs, mNext, rFinal) := decompressSuperChunk4Loop M sc.steps mState sc.states
      if rFinal == Quad.initRans then
        match decodeSuperChunks4 M mNext rest with
        | some qsRest => some (qs ++ qsRest)
        | none => none
      else
        none
    else
      none

theorem encodeSuperChunks4_valid (M : Causal4Model) (mState : M.State)
    (scs : List (List (Quad Byte))) :
    ∀ sc ∈ encodeSuperChunks4 M mState scs, sc.states.Valid := by
  induction scs generalizing mState with
  | nil => intro sc h; simp [encodeSuperChunks4] at h
  | cons sc rest ih =>
    intro c hc
    simp only [encodeSuperChunks4, List.mem_cons] at hc
    rcases hc with rfl | hmem
    · exact encodeQuadStream_valid _ Quad.initRans Quad.initRans_valid
    · exact ih (causal4Symbols M mState sc).2 c hmem

theorem decodeSuperChunks4_encodeSuperChunks4 (M : Causal4Model) (mState : M.State)
    (scs : List (List (Quad Byte))) :
    decodeSuperChunks4 M mState (encodeSuperChunks4 M mState scs) = some scs.flatten := by
  induction scs generalizing mState with
  | nil => rfl
  | cons sc rest ih =>
    simp only [encodeSuperChunks4, decodeSuperChunks4, List.flatten_cons]
    have hv : (encodeQuadStream (causal4Symbols M mState sc).1 Quad.initRans).Valid :=
      encodeQuadStream_valid _ Quad.initRans Quad.initRans_valid
    have hvb : (encodeQuadStream (causal4Symbols M mState sc).1 Quad.initRans).isValidBool = true :=
      (Quad.isValidBool_eq_true_iff _).mpr hv
    simp only [hvb, ↓reduceIte]
    rw [causal4_lockstep_invariance M sc mState Quad.initRans Quad.initRans_valid]
    simp only [beq_self_eq_true, ↓reduceIte]
    rw [ih (causal4Symbols M mState sc).2]

/-- Compressed representation of a 4-way interleaved rANS block:
    `tail` (`rem < 4` raw tail bytes) + super-chunks of 4 independent rANS bitstreams. -/
structure CompressedBlock4 where
  tail   : List Byte
  chunks : List SuperChunk4
  deriving Repr, DecidableEq

/-- Compress any finite byte block `bs : List Byte` with 4-way interleaved rANS
    and super-chunks of `SC_STEPS = 4096` steps. -/
def compressBlock4 (M : Causal4Model) (bs : List Byte) : CompressedBlock4 :=
  let sp := split4 bs
  let steps := zip4 sp.s0 sp.s1 sp.s2 sp.s3
  let scs := chunkList SC_STEPS (by decide) steps
  { tail   := sp.tail
    chunks := encodeSuperChunks4 M M.initState scs }

/-- Decompress a 4-way interleaved rANS block `cb : CompressedBlock4`. -/
def decompressBlock4 (M : Causal4Model) (cb : CompressedBlock4) : Option (List Byte) :=
  if cb.tail.length < 4 then
    match decodeSuperChunks4 M M.initState cb.chunks with
    | none => none
    | some qs =>
      let u := unzip4 qs
      some (join4 ⟨u.s0, u.s1, u.s2, u.s3, cb.tail⟩)
  else
    none

theorem compressBlock4_valid (M : Causal4Model) (bs : List Byte) :
    (compressBlock4 M bs).tail.length < 4 ∧
    ∀ sc ∈ (compressBlock4 M bs).chunks, sc.states.Valid := by
  unfold compressBlock4
  have hlen := split4_lengths bs
  exact ⟨hlen.2.2.2.2.2, encodeSuperChunks4_valid M M.initState _⟩

/-- **4-Way Interleaved rANS Completeness Theorem**:
    For EVERY 4-way causal neural model `M` and EVERY finite byte sequence `bs : List Byte`
    (including `bs = []` and `bs.length < 4`), `decompressBlock4 M (compressBlock4 M bs) = some bs`. -/
theorem decompressBlock4_compressBlock4 (M : Causal4Model) (bs : List Byte) :
    decompressBlock4 M (compressBlock4 M bs) = some bs := by
  unfold decompressBlock4 compressBlock4
  dsimp only
  have hlen := split4_lengths bs
  have ht : (split4 bs).tail.length < 4 := hlen.2.2.2.2.2
  simp only [ht, ↓reduceIte]
  rw [decodeSuperChunks4_encodeSuperChunks4]
  rw [chunkList_flatten]
  dsimp only
  rw [unzip4_zip4 (split4 bs).s0 (split4 bs).s1 (split4 bs).s2 (split4 bs).s3 (bs.length / 4)
        hlen.1 hlen.2.1 hlen.2.2.1 hlen.2.2.2.1]
  dsimp only
  rw [join4_split4 bs]

/-- **4-Way Interleaved rANS Injectivity**:
    Distinct byte sequences always produce distinct 4-way compressed blocks. -/
theorem compressBlock4_injective (M : Causal4Model) (a b : List Byte)
    (h : compressBlock4 M a = compressBlock4 M b) : a = b := by
  have ha := decompressBlock4_compressBlock4 M a
  have hb := decompressBlock4_compressBlock4 M b
  rw [h] at ha
  rw [ha] at hb
  exact Option.some.inj hb

/-! ### 3. Multi-Block `LPZF` Frame Completeness -/

/-- Formal model of a multi-block `LPZF` frame: original byte length, fixed block size,
    and the block table of independently compressed 4-way blocks. -/
structure CompressedFrame where
  origSize  : Nat
  blockSize : Nat
  blocks    : List CompressedBlock4
  deriving Repr, DecidableEq

/-- Compress any arbitrary byte sequence `bs : List Byte` into a multi-block `LPZF` frame
    with block size `B > 0`, compressing each block independently with `compressBlock4 M`. -/
def compressFrame (M : Causal4Model) (B : Nat) (hB : 0 < B) (bs : List Byte) : CompressedFrame :=
  { origSize  := bs.length
    blockSize := B
    blocks    := (chunkList B hB bs).map (compressBlock4 M) }

/-- Decompress a list of independent compressed blocks. -/
def decompressBlockList (M : Causal4Model) : List CompressedBlock4 → Option (List (List Byte))
  | [] => some []
  | cb :: rest =>
    match decompressBlock4 M cb, decompressBlockList M rest with
    | some bs, some restBs => some (bs :: restBs)
    | _, _ => none

/-- Decompress a multi-block `LPZF` frame, verifying `blockSize > 0`, block-level
    decompression of every block, and exact original length match. -/
def decompressFrame (M : Causal4Model) (fr : CompressedFrame) : Option (List Byte) :=
  if 0 < fr.blockSize then
    match decompressBlockList M fr.blocks with
    | none => none
    | some bss =>
      let out := bss.flatten
      if out.length == fr.origSize then some out else none
  else
    none

private theorem decompressBlockList_map_compressBlock4 (M : Causal4Model)
    (bss : List (List Byte)) :
    decompressBlockList M (bss.map (compressBlock4 M)) = some bss := by
  induction bss with
  | nil => rfl
  | cons b rest ih =>
    simp only [List.map_cons, decompressBlockList, decompressBlock4_compressBlock4, ih]

/-- **Multi-Block LPZF Frame Completeness Theorem**:
    For EVERY 4-way causal model `M`, EVERY block size `B > 0`, and EVERY byte sequence
    `bs : List Byte`, `decompressFrame M (compressFrame M B hB bs) = some bs`. -/
theorem decompressFrame_compressFrame (M : Causal4Model) (B : Nat) (hB : 0 < B)
    (bs : List Byte) :
    decompressFrame M (compressFrame M B hB bs) = some bs := by
  unfold decompressFrame compressFrame
  dsimp only
  simp only [hB, ↓reduceIte]
  rw [decompressBlockList_map_compressBlock4]
  dsimp only
  rw [chunkList_flatten]
  simp

/-- **Multi-Block LPZF Frame Injectivity**:
    Distinct byte sequences always produce distinct LPZF frames. -/
theorem compressFrame_injective (M : Causal4Model) (B : Nat) (hB : 0 < B)
    (a b : List Byte) (h : compressFrame M B hB a = compressFrame M B hB b) : a = b := by
  have ha := decompressFrame_compressFrame M B hB a
  have hb := decompressFrame_compressFrame M B hB b
  rw [h] at ha
  rw [ha] at hb
  exact Option.some.inj hb

/-- Default `LPZF` frame compressor instantiated at `BLOCK_SIZE = 65536`. -/
def compressLPZF (M : Causal4Model) (bs : List Byte) : CompressedFrame :=
  compressFrame M BLOCK_SIZE (by decide) bs

/-- Default `LPZF` frame decompressor. -/
def decompressLPZF (M : Causal4Model) (fr : CompressedFrame) : Option (List Byte) :=
  decompressFrame M fr

theorem decompressLPZF_compressLPZF (M : Causal4Model) (bs : List Byte) :
    decompressLPZF M (compressLPZF M bs) = some bs :=
  decompressFrame_compressFrame M BLOCK_SIZE (by decide) bs

/-! ### 4. Pluggable Drop-In `NeuralBackboneSpec` & Universality Theorem -/

/-- Pluggable neural backbone interface for NeonFW-SLM v2.
    Any pretrained causal neural backbone (e.g. NSLM0001, quantized INT8/INT4
    transformers, CNNs, or future larger backbones) implementing this interface
    can be dropped into the codec without changing the entropy coder or frame format. -/
structure NeuralBackboneSpec where
  BackboneState : Type
  initBackbone  : BackboneState
  logitsHi      : BackboneState → Quad (Nibble → Int)
  logitsLo      : BackboneState → Quad Nibble → Quad (Nibble → Int)
  stepBackbone  : BackboneState → Quad Byte → BackboneState

/-- Shared online-SGD fast-weight neural layer interface (modeling the L2-resident
    INT8 Q3.4 O1/O2/O4/O7/S3 fast-weight tables + learned neural gate in `engine.rs`). -/
structure FastWeightLayerSpec where
  FWState    : Type
  initFW     : FWState
  fwLogitsHi : FWState → Quad (Nibble → Int)
  fwLogitsLo : FWState → Quad Nibble → Quad (Nibble → Int)
  gateHi     : FWState → Int × Int
  gateLo     : FWState → Quad Nibble → Int × Int
  sgdStep    : FWState → Quad Byte → FWState

/-- Combine ANY pluggable `NeuralBackboneSpec` with ANY `FastWeightLayerSpec`
    into a `Causal4Model` via gated logit mixing and exact `softmaxQuantize`. -/
def neonFWSLMv2 (bb : NeuralBackboneSpec) (fw : FastWeightLayerSpec) : Causal4Model where
  State := bb.BackboneState × fw.FWState
  initState := (bb.initBackbone, fw.initFW)
  predictHi := fun (bst, fst) =>
    let (α, β) := fw.gateHi fst
    let bLog := bb.logitsHi bst
    let fLog := fw.fwLogitsHi fst
    Quad.zipWith (fun bl fl => softmaxQuantize fun s => α * bl s + β * fl s) bLog fLog
  predictLo := fun (bst, fst) hi =>
    let (α, β) := fw.gateLo fst hi
    let bLog := bb.logitsLo bst hi
    let fLog := fw.fwLogitsLo fst hi
    Quad.zipWith (fun bl fl => softmaxQuantize fun s => α * bl s + β * fl s) bLog fLog
  update := fun (bst, fst) q =>
    (bb.stepBackbone bst q, fw.sgdStep fst q)

/-- Packaging predicate: a `Causal4Model` yields a complete, injective, state-valid,
    Kraft-valid lossless compression algorithm at both 4-way block and LPZF frame levels. -/
def IsCompleteCodecV2 (M : Causal4Model) (B : Nat) (hB : 0 < B) : Prop :=
  (∀ bs : List Byte, decompressBlock4 M (compressBlock4 M bs) = some bs) ∧
  (∀ a b : List Byte, compressBlock4 M a = compressBlock4 M b → a = b) ∧
  (∀ bs : List Byte, (compressBlock4 M bs).tail.length < 4 ∧
    ∀ sc ∈ (compressBlock4 M bs).chunks, sc.states.Valid) ∧
  (∀ bs : List Byte, decompressFrame M (compressFrame M B hB bs) = some bs) ∧
  (∀ a b : List Byte, compressFrame M B hB a = compressFrame M B hB b → a = b) ∧
  (∀ st qs,
    let syms := (causal4Symbols M st qs).1
    (∀ p ∈ syms.s0, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s1, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s2, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) ∧
    (∀ p ∈ syms.s3, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ))

/-- **NeonFW-SLM v2 Universal Completeness Theorem**:
    For ANY pluggable neural backbone `bb : NeuralBackboneSpec`, ANY fast-weight layer
    `fw : FastWeightLayerSpec`, and ANY block size `B > 0`, `neonFWSLMv2 bb fw` is a
    complete, injective, state-valid, Kraft-valid lossless compression algorithm. -/
theorem neonfw_slm_v2_universal (bb : NeuralBackboneSpec) (fw : FastWeightLayerSpec)
    (B : Nat) (hB : 0 < B) :
    IsCompleteCodecV2 (neonFWSLMv2 bb fw) B hB :=
  ⟨decompressBlock4_compressBlock4 (neonFWSLMv2 bb fw),
   compressBlock4_injective (neonFWSLMv2 bb fw),
   compressBlock4_valid (neonFWSLMv2 bb fw),
   decompressFrame_compressFrame (neonFWSLMv2 bb fw) B hB,
   compressFrame_injective (neonFWSLMv2 bb fw) B hB,
   causal4Symbols_kraft_complete (neonFWSLMv2 bb fw)⟩

/-- **Drop-In Model Universality Theorem**:
    Replacing any neural backbone `B₁ : NeuralBackboneSpec` with any other backbone
    `B₂ : NeuralBackboneSpec` (including future larger or differently quantized models)
    under any shared fast-weight layer `FW : FastWeightLayerSpec` and any block size
    `B > 0` preserves complete, injective, state-valid, Kraft-valid lossless compression. -/
theorem dropin_backbone_universality
    (B₁ B₂ : NeuralBackboneSpec) (FW : FastWeightLayerSpec)
    (B : Nat) (hB : 0 < B) :
    IsCompleteCodecV2 (neonFWSLMv2 B₁ FW) B hB ∧
    IsCompleteCodecV2 (neonFWSLMv2 B₂ FW) B hB :=
  ⟨neonfw_slm_v2_universal B₁ FW B hB,
   neonfw_slm_v2_universal B₂ FW B hB⟩

/-! ### 5. Epoch-Invalidated Causal Neural CDF Cache -/

/-- Specification of cacheable context keys and fast-weight epoch invalidation
    for any `CausalNibbleModel` (Phase 3: Epoch-Invalidated Neural CDF Cache). -/
structure EpochCacheSpec (M : CausalNibbleModel) where
  Key           : Type
  [decKey       : DecidableEq Key]
  Params        : Type
  keyOf         : M.State → Key
  paramsOf      : M.State → Params
  fwUpdated     : M.State → Byte → Bool
  predictHi_eq  : ∀ s₁ s₂, keyOf s₁ = keyOf s₂ → paramsOf s₁ = paramsOf s₂ →
                    M.predictHi s₁ = M.predictHi s₂
  predictLo_eq  : ∀ s₁ s₂ hi, keyOf s₁ = keyOf s₂ → paramsOf s₁ = paramsOf s₂ →
                    M.predictLo s₁ hi = M.predictLo s₂ hi
  params_stable : ∀ st b, fwUpdated st b = false → paramsOf (M.update st b) = paramsOf st

attribute [instance] EpochCacheSpec.decKey

/-- Cache state `(epoch, tableHi, tableLo)` for an epoch-invalidated neural CDF cache.
    Stale entries from earlier epochs are ignored in O(1) without clearing the table. -/
structure CdfCacheState (Key : Type) where
  epoch   : Nat
  tableHi : Key → Option (Nat × PositivePMF)
  tableLo : Key × Nibble → Option (Nat × PositivePMF)

/-- Empty initial CDF cache at epoch `0`. -/
def CdfCacheState.empty (Key : Type) : CdfCacheState Key :=
  { epoch   := 0
    tableHi := fun _ => none
    tableLo := fun _ => none }

/-- Look up a high-nibble `PositivePMF` for context key `k` at the current `epoch`. -/
def CdfCacheState.lookupHi {Key : Type} (c : CdfCacheState Key) (k : Key) :
    Option PositivePMF :=
  match c.tableHi k with
  | some (e, pmf) => if e == c.epoch then some pmf else none
  | none => none

/-- Look up a low-nibble `PositivePMF` for `(k, hi)` at the current `epoch`. -/
def CdfCacheState.lookupLo {Key : Type} (c : CdfCacheState Key) (k : Key) (hi : Nibble) :
    Option PositivePMF :=
  match c.tableLo (k, hi) with
  | some (e, pmf) => if e == c.epoch then some pmf else none
  | none => none

/-- Store a high-nibble `PositivePMF` under context key `k` at the current `epoch`. -/
def CdfCacheState.storeHi {Key : Type} [DecidableEq Key] (c : CdfCacheState Key)
    (k : Key) (pmf : PositivePMF) : CdfCacheState Key :=
  { c with tableHi := fun k' => if k' = k then some (c.epoch, pmf) else c.tableHi k' }

/-- Store a low-nibble `PositivePMF` under `(k, hi)` at the current `epoch`. -/
def CdfCacheState.storeLo {Key : Type} [DecidableEq Key] (c : CdfCacheState Key)
    (k : Key) (hi : Nibble) (pmf : PositivePMF) : CdfCacheState Key :=
  { c with tableLo := fun kh' => if kh' = (k, hi) then some (c.epoch, pmf) else c.tableLo kh' }

/-- O(1) lazy epoch invalidation triggered on any fast-weight update. -/
def CdfCacheState.bumpEpoch {Key : Type} (c : CdfCacheState Key) : CdfCacheState Key :=
  { c with epoch := c.epoch + 1 }

/-- Combined state of a cached causal neural model: underlying state plus epoch cache. -/
structure CachedState (M : CausalNibbleModel) (Key : Type) where
  inner : M.State
  cache : CdfCacheState Key

/-- Wrap any `CausalNibbleModel` with an epoch-invalidated CDF cache.
    Returns the cached `PositivePMF` when the context matches the current `epoch` and
    no fast-weight update occurred since the entry was stored; otherwise invokes
    `M.predictHi` / `M.predictLo` and stores the result in the cache table. -/
def CachedCausalModel (M : CausalNibbleModel) (spec : EpochCacheSpec M) : CausalNibbleModel where
  State := CachedState M spec.Key
  initState := ⟨M.initState, CdfCacheState.empty spec.Key⟩
  predictHi := fun cs =>
    match cs.cache.lookupHi (spec.keyOf cs.inner) with
    | some pmf => pmf
    | none     => M.predictHi cs.inner
  predictLo := fun cs hi =>
    match cs.cache.lookupLo (spec.keyOf cs.inner) hi with
    | some pmf => pmf
    | none     => M.predictLo cs.inner hi
  update := fun cs b =>
    let k := spec.keyOf cs.inner
    let hi := hiNibble b
    let pmfHi := match cs.cache.lookupHi k with
      | some pmf => pmf
      | none     => M.predictHi cs.inner
    let c1 := cs.cache.storeHi k pmfHi
    let pmfLo := match c1.lookupLo k hi with
      | some pmf => pmf
      | none     => M.predictLo cs.inner hi
    let c2 := c1.storeLo k hi pmfLo
    let cNext := if spec.fwUpdated cs.inner b then c2.bumpEpoch else c2
    ⟨M.update cs.inner b, cNext⟩

/-- Soundness invariant for an epoch-invalidated CDF cache state:
    every entry has stored epoch `≤ cs.cache.epoch`, and every entry matching the
    current epoch agrees with `M.predictHi` / `M.predictLo` on all states with the
    same `(keyOf, paramsOf)` as `cs.inner`. -/
def CachedState.Valid {M : CausalNibbleModel} (spec : EpochCacheSpec M)
    (cs : CachedState M spec.Key) : Prop :=
  (∀ k e pmf, cs.cache.tableHi k = some (e, pmf) →
    e ≤ cs.cache.epoch ∧
    (e = cs.cache.epoch → ∀ s, spec.keyOf s = k → spec.paramsOf s = spec.paramsOf cs.inner →
      pmf = M.predictHi s)) ∧
  (∀ k hi e pmf, cs.cache.tableLo (k, hi) = some (e, pmf) →
    e ≤ cs.cache.epoch ∧
    (e = cs.cache.epoch → ∀ s, spec.keyOf s = k → spec.paramsOf s = spec.paramsOf cs.inner →
      pmf = M.predictLo s hi))

private theorem cachedState_init_valid (M : CausalNibbleModel) (spec : EpochCacheSpec M) :
    CachedState.Valid spec (CachedCausalModel M spec).initState := by
  refine ⟨?_, ?_⟩
  · intro k e pmf h; simp [CachedCausalModel, CdfCacheState.empty] at h
  · intro k hi e pmf h; simp [CachedCausalModel, CdfCacheState.empty] at h

private theorem cached_lookupHi_eq {M : CausalNibbleModel} (spec : EpochCacheSpec M)
    (cs : CachedState M spec.Key) (hv : CachedState.Valid spec cs) :
    (match cs.cache.lookupHi (spec.keyOf cs.inner) with
     | some pmf => pmf
     | none     => M.predictHi cs.inner) = M.predictHi cs.inner := by
  unfold CdfCacheState.lookupHi
  cases h : cs.cache.tableHi (spec.keyOf cs.inner) with
  | none => rfl
  | some ep =>
    rcases ep with ⟨e, pmf⟩
    by_cases he : e == cs.cache.epoch
    · simp only [he, ↓reduceIte]
      have heq : e = cs.cache.epoch := eq_of_beq he
      exact (hv.1 (spec.keyOf cs.inner) e pmf h).2 heq cs.inner rfl rfl
    · simp only [he, Bool.false_eq_true, ↓reduceIte]

private theorem cached_lookupLo_eq {M : CausalNibbleModel} (spec : EpochCacheSpec M)
    (cs : CachedState M spec.Key) (hi : Nibble) (hv : CachedState.Valid spec cs) :
    (match cs.cache.lookupLo (spec.keyOf cs.inner) hi with
     | some pmf => pmf
     | none     => M.predictLo cs.inner hi) = M.predictLo cs.inner hi := by
  unfold CdfCacheState.lookupLo
  cases h : cs.cache.tableLo (spec.keyOf cs.inner, hi) with
  | none => rfl
  | some ep =>
    rcases ep with ⟨e, pmf⟩
    by_cases he : e == cs.cache.epoch
    · simp only [he, ↓reduceIte]
      have heq : e = cs.cache.epoch := eq_of_beq he
      exact (hv.2 (spec.keyOf cs.inner) hi e pmf h).2 heq cs.inner rfl rfl
    · simp only [he, Bool.false_eq_true, ↓reduceIte]

private theorem cached_predictHi_eq {M : CausalNibbleModel} (spec : EpochCacheSpec M)
    (cs : CachedState M spec.Key) (hv : CachedState.Valid spec cs) :
    (CachedCausalModel M spec).predictHi cs = M.predictHi cs.inner :=
  cached_lookupHi_eq spec cs hv

private theorem cached_predictLo_eq {M : CausalNibbleModel} (spec : EpochCacheSpec M)
    (cs : CachedState M spec.Key) (hi : Nibble) (hv : CachedState.Valid spec cs) :
    (CachedCausalModel M spec).predictLo cs hi = M.predictLo cs.inner hi :=
  cached_lookupLo_eq spec cs hi hv

private theorem cached_update_valid {M : CausalNibbleModel} (spec : EpochCacheSpec M)
    (cs : CachedState M spec.Key) (b : Byte) (hv : CachedState.Valid spec cs) :
    CachedState.Valid spec ((CachedCausalModel M spec).update cs b) := by
  have hHi : (match cs.cache.lookupHi (spec.keyOf cs.inner) with
      | some pmf => pmf
      | none => M.predictHi cs.inner) = M.predictHi cs.inner :=
    cached_lookupHi_eq spec cs hv
  let c1 := cs.cache.storeHi (spec.keyOf cs.inner) (M.predictHi cs.inner)
  have hLo : (match c1.lookupLo (spec.keyOf cs.inner) (hiNibble b) with
      | some pmf => pmf
      | none => M.predictLo cs.inner (hiNibble b)) = M.predictLo cs.inner (hiNibble b) := by
    have hEq : c1.lookupLo (spec.keyOf cs.inner) (hiNibble b) =
        cs.cache.lookupLo (spec.keyOf cs.inner) (hiNibble b) := rfl
    rw [hEq]
    exact cached_lookupLo_eq spec cs (hiNibble b) hv
  let c2 := c1.storeLo (spec.keyOf cs.inner) (hiNibble b) (M.predictLo cs.inner (hiNibble b))
  have hc2_valid : CachedState.Valid spec ⟨cs.inner, c2⟩ := by
    refine ⟨?_, ?_⟩
    · intro k e pmf htbl
      change (if k = spec.keyOf cs.inner then some (cs.cache.epoch, M.predictHi cs.inner)
              else cs.cache.tableHi k) = some (e, pmf) at htbl
      by_cases hk : k = spec.keyOf cs.inner
      · simp only [hk, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at htbl
        rcases htbl with ⟨rfl, rfl⟩
        refine ⟨Nat.le_refl _, fun _ s hks hps => ?_⟩
        exact spec.predictHi_eq cs.inner s (hk.symm.trans hks.symm) hps.symm
      · simp only [hk, ↓reduceIte] at htbl
        exact hv.1 k e pmf htbl
    · intro k hi e pmf htbl
      change (if (k, hi) = (spec.keyOf cs.inner, hiNibble b)
              then some (cs.cache.epoch, M.predictLo cs.inner (hiNibble b))
              else cs.cache.tableLo (k, hi)) = some (e, pmf) at htbl
      by_cases hkh : (k, hi) = (spec.keyOf cs.inner, hiNibble b)
      · simp only [hkh, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at htbl
        rcases htbl with ⟨rfl, rfl⟩
        rcases Prod.mk.inj hkh with ⟨rfl, rfl⟩
        refine ⟨Nat.le_refl _, fun _ s hks hps => ?_⟩
        exact spec.predictLo_eq cs.inner s (hiNibble b) hks.symm hps.symm
      · simp only [hkh, ↓reduceIte] at htbl
        exact hv.2 k hi e pmf htbl
  have hupd_eq : (CachedCausalModel M spec).update cs b =
      ⟨M.update cs.inner b, if spec.fwUpdated cs.inner b then c2.bumpEpoch else c2⟩ := by
    simp only [CachedCausalModel, hHi]
    change CachedState.mk (M.update cs.inner b)
      (if spec.fwUpdated cs.inner b then
        (c1.storeLo (spec.keyOf cs.inner) (hiNibble b)
          (match c1.lookupLo (spec.keyOf cs.inner) (hiNibble b) with
           | some pmf => pmf
           | none => M.predictLo cs.inner (hiNibble b))).bumpEpoch
       else
        c1.storeLo (spec.keyOf cs.inner) (hiNibble b)
          (match c1.lookupLo (spec.keyOf cs.inner) (hiNibble b) with
           | some pmf => pmf
           | none => M.predictLo cs.inner (hiNibble b))) = _
    rw [hLo]
  rw [hupd_eq]
  cases hfw : spec.fwUpdated cs.inner b with
  | true =>
    simp only [↓reduceIte]
    refine ⟨?_, ?_⟩
    · intro k e pmf htbl
      have hle := (hc2_valid.1 k e pmf htbl).1
      exact ⟨Nat.le_succ_of_le hle, fun heq => by
        dsimp only [CdfCacheState.bumpEpoch] at heq hle
        omega⟩
    · intro k hi e pmf htbl
      have hle := (hc2_valid.2 k hi e pmf htbl).1
      exact ⟨Nat.le_succ_of_le hle, fun heq => by
        dsimp only [CdfCacheState.bumpEpoch] at heq hle
        omega⟩
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hps := spec.params_stable cs.inner b hfw
    refine ⟨?_, ?_⟩
    · intro k e pmf htbl
      rcases hc2_valid.1 k e pmf htbl with ⟨hle, hpred⟩
      exact ⟨hle, fun heq s hks hp => hpred heq s hks (hp.trans hps)⟩
    · intro k hi e pmf htbl
      rcases hc2_valid.2 k hi e pmf htbl with ⟨hle, hpred⟩
      exact ⟨hle, fun heq s hks hp => hpred heq s hks (hp.trans hps)⟩

private theorem cached_causalSymbols_eq (M : CausalNibbleModel) (spec : EpochCacheSpec M)
    (bs : List Byte) (cs : CachedState M spec.Key) (hv : CachedState.Valid spec cs) :
    causalSymbols (CachedCausalModel M spec) cs bs = causalSymbols M cs.inner bs := by
  induction bs generalizing cs with
  | nil => rfl
  | cons b bs ih =>
    simp only [causalSymbols]
    rw [cached_predictHi_eq spec cs hv, cached_predictLo_eq spec cs (hiNibble b) hv]
    have hv' := cached_update_valid spec cs b hv
    have hinner : ((CachedCausalModel M spec).update cs b).inner = M.update cs.inner b := rfl
    rw [ih ((CachedCausalModel M spec).update cs b) hv', hinner]

private theorem cached_causalTrace_eq (M : CausalNibbleModel) (spec : EpochCacheSpec M)
    (bs : List Byte) (cs : CachedState M spec.Key) (hv : CachedState.Valid spec cs) :
    (causalTrace (CachedCausalModel M spec) cs bs).map
        (fun (s, pHi, pLo) => (s.inner, pHi, pLo)) =
      causalTrace M cs.inner bs := by
  induction bs generalizing cs with
  | nil => rfl
  | cons b bs ih =>
    simp only [causalTrace, List.map_cons]
    rw [cached_predictHi_eq spec cs hv, cached_predictLo_eq spec cs (hiNibble b) hv]
    have hv' := cached_update_valid spec cs b hv
    have hinner : ((CachedCausalModel M spec).update cs b).inner = M.update cs.inner b := rfl
    rw [ih ((CachedCausalModel M spec).update cs b) hv', hinner]

private theorem cached_foldl_inner_eq (M : CausalNibbleModel) (spec : EpochCacheSpec M)
    (bs : List Byte) (cs : CachedState M spec.Key) :
    (bs.foldl (CachedCausalModel M spec).update cs).inner =
      bs.foldl M.update cs.inner := by
  induction bs generalizing cs with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.foldl_cons]
    exact ih ((CachedCausalModel M spec).update cs b)

/-- **Epoch-Invalidated Neural CDF Cache Equivalence Theorem**:
    For EVERY `CausalNibbleModel` `M`, EVERY valid `EpochCacheSpec M`, and EVERY input
    `bs : List Byte`, the epoch-cached model `CachedCausalModel M spec`:
    1. Emits the EXACT same sequence of `(Nibble × PositivePMF)` pairs (`causalSymbols`),
    2. Visits the EXACT same trace of `(innerState, pmfHi, pmfLo)` (`causalTrace`),
    3. Ends in the EXACT same underlying neural state (`foldl`),
    4. Produces the BIT-FOR-BIT identical `CompressedStream` as `M`, and
    5. Preserves complete lossless round-trip decompression both self-consistently
       and cross-compatibly with the uncached model `M`. -/
theorem cached_model_equiv (M : CausalNibbleModel) (spec : EpochCacheSpec M) (bs : List Byte) :
    causalSymbols (CachedCausalModel M spec) (CachedCausalModel M spec).initState bs =
      causalSymbols M M.initState bs ∧
    (causalTrace (CachedCausalModel M spec) (CachedCausalModel M spec).initState bs).map
        (fun (s, pHi, pLo) => (s.inner, pHi, pLo)) =
      causalTrace M M.initState bs ∧
    (bs.foldl (CachedCausalModel M spec).update
        (CachedCausalModel M spec).initState).inner =
      bs.foldl M.update M.initState ∧
    compress (CachedCausalModel M spec) bs = compress M bs ∧
    decompress (CachedCausalModel M spec) (compress (CachedCausalModel M spec) bs) = some bs ∧
    decompress M (compress (CachedCausalModel M spec) bs) = some bs ∧
    decompress (CachedCausalModel M spec) (compress M bs) = some bs := by
  have hv0 := cachedState_init_valid M spec
  have hsym := cached_causalSymbols_eq M spec bs (CachedCausalModel M spec).initState hv0
  have htr := cached_causalTrace_eq M spec bs (CachedCausalModel M spec).initState hv0
  have hst := cached_foldl_inner_eq M spec bs (CachedCausalModel M spec).initState
  have hcomp : compress (CachedCausalModel M spec) bs = compress M bs := by
    unfold compress
    rw [hsym]
    rfl
  refine ⟨hsym, htr, hst, hcomp, ?_, ?_, ?_⟩
  · exact decompress_compress (CachedCausalModel M spec) bs
  · rw [hcomp]; exact decompress_compress M bs
  · rw [← hcomp]; exact decompress_compress (CachedCausalModel M spec) bs

/-! ### 6. Level-Adaptive Multi-Tier `LPZF` Frame Completeness -/

/-- Level-adaptive multi-tier `LPZF` frame (Phase 5):
    - `tier`      : neural architecture tier (e.g. Fast 3-layer / Balanced 5-layer / Max-Ratio)
    - `blockSize` : block partitioning size `B > 0`
    - `blocks`    : independently compressed 4-way interleaved rANS blocks under `tierModel tier`. -/
structure TieredFrame where
  tier      : Nat
  blockSize : Nat
  blocks    : List CompressedBlock4
  deriving Repr, DecidableEq

/-- Compress any finite byte sequence `bs : List Byte` into a level-adaptive `TieredFrame`
    using the neural tier selected by `tierModel tier` and block size `B`. -/
def compressTieredFrame (tierModel : Nat → Causal4Model) (tier : Nat) (B : Nat)
    (bs : List Byte) : TieredFrame :=
  if hB : 0 < B then
    { tier      := tier
      blockSize := B
      blocks    := (chunkList B hB bs).map (compressBlock4 (tierModel tier)) }
  else
    { tier      := tier
      blockSize := B
      blocks    := [] }

/-- Decompress a level-adaptive `TieredFrame`, dispatching to `tierModel tf.tier` and
    verifying `0 < tf.blockSize` and per-block 4-way rANS completeness. -/
def decompressTieredFrame (tierModel : Nat → Causal4Model) (tf : TieredFrame) :
    Option (List Byte) :=
  if 0 < tf.blockSize then
    match decompressBlockList (tierModel tf.tier) tf.blocks with
    | none => none
    | some bss => some bss.flatten
  else
    none

/-- **Level-Adaptive Multi-Tier LPZF Frame Completeness Theorem**:
    For EVERY tier family `tierModel : Nat → Causal4Model`, EVERY tier `tier : Nat`,
    EVERY block size `B > 0`, and EVERY byte sequence `bs : List Byte`,
    `decompressTieredFrame tierModel (compressTieredFrame tierModel tier B bs) = some bs`. -/
theorem decompressTieredFrame_compressTieredFrame (tierModel : Nat → Causal4Model)
    (tier B : Nat) (bs : List Byte) (hB : B > 0) :
    decompressTieredFrame tierModel (compressTieredFrame tierModel tier B bs) = some bs := by
  unfold decompressTieredFrame compressTieredFrame
  simp only [hB, ↓reduceDIte, ↓reduceIte]
  rw [decompressBlockList_map_compressBlock4]
  dsimp only
  rw [chunkList_flatten]

/-- **Level-Adaptive Multi-Tier LPZF Frame Injectivity**:
    For any tier family `tierModel`, tier `tier`, and block size `B > 0`, distinct byte
    sequences always produce distinct `TieredFrame`s. -/
theorem compressTieredFrame_injective (tierModel : Nat → Causal4Model)
    (tier B : Nat) (hB : B > 0) (a b : List Byte)
    (h : compressTieredFrame tierModel tier B a = compressTieredFrame tierModel tier B b) :
    a = b := by
  have ha := decompressTieredFrame_compressTieredFrame tierModel tier B a hB
  have hb := decompressTieredFrame_compressTieredFrame tierModel tier B b hB
  rw [h] at ha
  rw [ha] at hb
  exact Option.some.inj hb

end Lpgz
