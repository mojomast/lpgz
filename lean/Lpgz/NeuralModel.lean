/-
  Lpgz/NeuralModel.lean — Nibble-factorized causal neural predictor interface
  covering pretrained backbone + online-SGD fast-weight layers + neural gate
  (LPGZ / NeonFW-SLM).
-/

import Lpgz.Basic
import Lpgz.PMF

namespace Lpgz

/-- General interface for any deterministic nibble-factorized causal neural predictor.
    Given the current causal state (e.g. context window + online fast weights),
    it predicts a strictly positive PMF for the high nibble, then conditioned on
    the high nibble predicts a strictly positive PMF for the low nibble, and
    deterministically updates its state given the observed byte. -/
structure CausalNibbleModel where
  State     : Type
  initState : State
  predictHi : State → PositivePMF
  predictLo : State → Nibble → PositivePMF
  update    : State → Byte → State

/-- Run the causal neural model forward over a byte sequence `bs`, emitting the
    exact sequence of `(symbol, PositivePMF)` pairs (high nibble then low nibble
    for each byte). -/
def causalSymbols (M : CausalNibbleModel) (st : M.State) :
    List Byte → List (Nibble × PositivePMF)
  | [] => []
  | b :: bs =>
    let hi := hiNibble b
    let lo := loNibble b
    let pmfHi := M.predictHi st
    let pmfLo := M.predictLo st hi
    (hi, pmfHi) :: (lo, pmfLo) :: causalSymbols M (M.update st b) bs

/-- Trace of causal neural states and predicted PMFs visited during a forward pass. -/
def causalTrace (M : CausalNibbleModel) (st : M.State) :
    List Byte → List (M.State × PositivePMF × PositivePMF)
  | [] => []
  | b :: bs =>
    let hi := hiNibble b
    (st, M.predictHi st, M.predictLo st hi) :: causalTrace M (M.update st b) bs

theorem causalSymbols_length (M : CausalNibbleModel) (st : M.State) (bs : List Byte) :
    (causalSymbols M st bs).length = 2 * bs.length := by
  induction bs generalizing st with
  | nil => rfl
  | cons b bs ih =>
    simp [causalSymbols, ih]
    omega

/-- Every PMF emitted by a `CausalNibbleModel` during any forward pass is strictly
    positive on every nibble and satisfies Kraft's equality (`cum 16 = TFREQ`). -/
theorem causalSymbols_kraft_complete (M : CausalNibbleModel) (st : M.State) (bs : List Byte) :
    ∀ p ∈ causalSymbols M st bs, (∀ s : Nibble, 1 ≤ p.2.freq s) ∧ p.2.cum 16 = TFREQ := by
  intro p _
  exact ⟨p.2.pos, p.2.kraft_sum_eq⟩

/-! ### NeonFW-SLM Architecture: Pretrained Backbone + Online-SGD Fast Weights + Neural Gate -/

/-- Structured specification of a NeonFW-SLM neural architecture:
    - A pretrained backbone predicting hi/lo nibble logits from the byte context
    - An online-SGD fast-weight layer predicting residual hi/lo logits
    - A neural gate producing fixed-point mixing weights `(α, β)`
    - Deterministic context shift and online-SGD fast-weight update. -/
structure NeonFWSLM where
  ContextState    : Type
  FastWeightState : Type
  initContext     : ContextState
  initFastWeights : FastWeightState
  backboneHi      : ContextState → Nibble → Int
  backboneLo      : ContextState → Nibble → Nibble → Int
  fastWeightHi    : FastWeightState → ContextState → Nibble → Int
  fastWeightLo    : FastWeightState → ContextState → Nibble → Nibble → Int
  gateHi          : ContextState → FastWeightState → Int × Int
  gateLo          : ContextState → FastWeightState → Nibble → Int × Int
  updateContext   : ContextState → Byte → ContextState
  sgdUpdate       : FastWeightState → ContextState → Byte → FastWeightState

/-- Blend backbone and fast-weight logits with a neural gate and quantize via
    `softmaxQuantize` into a provably valid `PositivePMF`. -/
def NeonFWSLM.toCausalNibbleModel (nn : NeonFWSLM) : CausalNibbleModel where
  State := nn.ContextState × nn.FastWeightState
  initState := (nn.initContext, nn.initFastWeights)
  predictHi := fun (ctx, fw) =>
    let (α, β) := nn.gateHi ctx fw
    softmaxQuantize fun s => α * nn.backboneHi ctx s + β * nn.fastWeightHi fw ctx s
  predictLo := fun (ctx, fw) hi =>
    let (α, β) := nn.gateLo ctx fw hi
    softmaxQuantize fun s => α * nn.backboneLo ctx hi s + β * nn.fastWeightLo fw ctx hi s
  update := fun (ctx, fw) b =>
    (nn.updateContext ctx b, nn.sgdUpdate fw ctx b)

/-- Concrete runnable NeonFW-SLM instance (4-byte lag context + online-SGD nibble
    bias fast weights + neural gate) for executable verification. -/
def exampleNeonFWSLM : NeonFWSLM where
  ContextState := Byte × Byte × Byte × Byte
  FastWeightState := (Nibble → Int) × (Nibble → Int)
  initContext := (⟨0, by omega⟩, ⟨0, by omega⟩, ⟨0, by omega⟩, ⟨0, by omega⟩)
  initFastWeights := (fun _ => 0, fun _ => 0)
  backboneHi := fun (p1, p2, _, _) s =>
    if s = hiNibble p1 then 2 else if s = hiNibble p2 then 1 else 0
  backboneLo := fun (p1, _, _, _) hi s =>
    if hi = hiNibble p1 ∧ s = loNibble p1 then 2 else 0
  fastWeightHi := fun (wHi, _) _ s => wHi s
  fastWeightLo := fun (_, wLo) _ _ s => wLo s
  gateHi := fun _ _ => (1, 1)
  gateLo := fun _ _ _ => (1, 1)
  updateContext := fun (p1, p2, p3, _) b => (b, p1, p2, p3)
  sgdUpdate := fun (wHi, wLo) _ b =>
    let hi := hiNibble b
    let lo := loNibble b
    (fun s => if s = hi then wHi s + 1 else wHi s,
     fun s => if s = lo then wLo s + 1 else wLo s)

def exampleModel : CausalNibbleModel := exampleNeonFWSLM.toCausalNibbleModel

end Lpgz
