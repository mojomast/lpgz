/-
  Lpgz/Completeness.lean — Full LPGZ neural compression & decompression codec,
  causal lockstep invariance, main Completeness Theorem, injectivity, and
  Kraft / Shannon information-theoretic completeness.
-/

import Lpgz.Basic
import Lpgz.PMF
import Lpgz.NeuralModel
import Lpgz.Rans

namespace Lpgz

/-- Compressed representation of a finite byte string: original length plus final
    rANS state `(x_final, renormBytes)`. -/
structure CompressedStream where
  length : Nat
  state  : RansState
  deriving Repr, DecidableEq

/-- Compress any finite byte string `bs : List Byte` using causal neural model `M`:
    1. Causal forward pass through `M` produces `(hi_t, pmfHi_t), (lo_t, pmfLo_t)`.
    2. Exact LIFO rANS stream encoding produces the final rANS state. -/
def compress (M : CausalNibbleModel) (bs : List Byte) : CompressedStream :=
  { length := bs.length
    state  := encodeStream (causalSymbols M M.initState bs) RansState.init }

/-- Single-pass causal decompression loop returning:
    - decoded bytes
    - final neural state
    - final rANS state
    - trace of `(neuralState, pmfHi, pmfLo)` visited by the decoder. -/
def decompressLoopWithTrace (M : CausalNibbleModel) :
    Nat → M.State → RansState →
      List Byte × M.State × RansState × List (M.State × PositivePMF × PositivePMF)
  | 0, mState, rState => ([], mState, rState, [])
  | n + 1, mState, rState =>
    let pmfHi := M.predictHi mState
    let (hi, rState1) := decodeSymbol pmfHi rState
    let pmfLo := M.predictLo mState hi
    let (lo, rState2) := decodeSymbol pmfLo rState1
    let b := byteOfNibbles hi lo
    let mState' := M.update mState b
    let (rest, mFinal, rFinal, tr) := decompressLoopWithTrace M n mState' rState2
    (b :: rest, mFinal, rFinal, (mState, pmfHi, pmfLo) :: tr)

/-- Decompress a `CompressedStream` using causal neural model `M`.
    Verifies the rANS state invariant before decoding and confirms that the rANS
    state returns cleanly to `RansState.init` after decoding `cs.length` bytes. -/
def decompress (M : CausalNibbleModel) (cs : CompressedStream) : Option (List Byte) :=
  if RANS_L ≤ cs.state.x ∧ cs.state.x < RANS_L * RANS_B then
    let (bs, _, rFinal, _) := decompressLoopWithTrace M cs.length M.initState cs.state
    if rFinal == RansState.init then some bs else none
  else
    none

/-- **Causal Lockstep Invariance Theorem**:
    For any starting neural state `mState`, any valid base rANS state `rBase`, and
    any finite byte sequence `bs`, the causal decoder:
    1. Recovers the exact byte sequence `bs`,
    2. Ends in the exact same neural state `bs.foldl M.update mState`,
    3. Restores the exact base rANS state `rBase`, and
    4. Visits the exact same trace of `(neuralState, pmfHi, pmfLo)` as the encoder! -/
theorem causal_lockstep_invariance (M : CausalNibbleModel) (bs : List Byte)
    (mState : M.State) (rBase : RansState) (hr : rBase.Valid) :
    decompressLoopWithTrace M bs.length mState (encodeStream (causalSymbols M mState bs) rBase) =
      (bs, bs.foldl M.update mState, rBase, causalTrace M mState bs) := by
  induction bs generalizing mState with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons, causalSymbols, encodeStream, decompressLoopWithTrace,
      List.foldl_cons, causalTrace]
    have hv_tail : (encodeStream (causalSymbols M (M.update mState b) bs) rBase).Valid :=
      encodeStream_valid _ rBase hr
    have hv_lo : (encodeSymbol (M.predictLo mState (hiNibble b)) (loNibble b)
        (encodeStream (causalSymbols M (M.update mState b) bs) rBase)).Valid :=
      encodeSymbol_valid _ _ _ hv_tail
    rw [decodeSymbol_encodeSymbol (M.predictHi mState) (hiNibble b) _ hv_lo]
    dsimp only
    rw [decodeSymbol_encodeSymbol (M.predictLo mState (hiNibble b)) (loNibble b) _ hv_tail]
    dsimp only
    rw [byteOfNibbles_nibbles b]
    rw [ih (M.update mState b)]

/-- `compress` always produces a valid rANS state (`RANS_L ≤ x < RANS_L * RANS_B`). -/
theorem compress_state_valid (M : CausalNibbleModel) (bs : List Byte) :
    (compress M bs).state.Valid :=
  encodeStream_valid _ RansState.init RansState.init_valid

/-- **Main Completeness Theorem (Exact Lossless Round-Trip Invertibility)**:
    For EVERY causal nibble neural model `M` and EVERY finite byte sequence
    `bs : List (Fin 256)`, `decompress M (compress M bs) = some bs`. -/
theorem decompress_compress (M : CausalNibbleModel) (bs : List Byte) :
    decompress M (compress M bs) = some bs := by
  unfold decompress compress
  have hv : (encodeStream (causalSymbols M M.initState bs) RansState.init).Valid :=
    encodeStream_valid _ RansState.init RansState.init_valid
  simp only [hv.1, hv.2, and_self, ↓reduceIte]
  rw [causal_lockstep_invariance M bs M.initState RansState.init RansState.init_valid]
  simp

/-- **Injectivity / Unique Decodability**:
    Distinct byte sequences always produce distinct compressed streams. -/
theorem compress_injective (M : CausalNibbleModel) (a b : List Byte)
    (h : compress M a = compress M b) : a = b := by
  have ha := decompress_compress M a
  have hb := decompress_compress M b
  rw [h] at ha
  rw [ha] at hb
  exact Option.some.inj hb

/-- **Complete Compression Algorithm Summary Theorem**:
    Packages exact lossless round-trip invertibility, injectivity, valid rANS state,
    and Kraft / positive-PMF completeness for any `CausalNibbleModel` (including
    any `NeonFWSLM` with pretrained backbone + online-SGD fast weights + neural gate). -/
theorem lpgz_complete_compression (M : CausalNibbleModel) :
    (∀ bs : List Byte, decompress M (compress M bs) = some bs) ∧
    (∀ a b : List Byte, compress M a = compress M b → a = b) ∧
    (∀ bs : List Byte, (compress M bs).state.Valid) ∧
    (∀ bs : List Byte, ∀ p ∈ causalSymbols M M.initState bs,
      (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ) :=
  ⟨decompress_compress M,
   compress_injective M,
   compress_state_valid M,
   causalSymbols_kraft_complete M M.initState⟩

/-- Corollary specifically instantiated for any `NeonFWSLM` neural architecture. -/
theorem neonfw_slm_complete_compression (nn : NeonFWSLM) :
    ∀ bs : List Byte,
      decompress nn.toCausalNibbleModel (compress nn.toCausalNibbleModel bs) = some bs :=
  decompress_compress nn.toCausalNibbleModel

end Lpgz
