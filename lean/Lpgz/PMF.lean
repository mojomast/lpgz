/-
  Lpgz/PMF.lean — Strictly positive quantized probability mass functions (PMFs)
  on `Fin 16` (`PREC = 12`, `TFREQ = 4096`), cumulative frequency tables,
  exact symbol lookup, Kraft equality, and largest-remainder `softmaxQuantize`.
-/

import Lpgz.Basic

namespace Lpgz

/-- Cumulative sum of `f` over `{0, ..., k - 1}` (clamped to `Fin 16`). -/
def cumOf (f : Nibble → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => cumOf f k + (if h : k < 16 then f ⟨k, h⟩ else 0)

theorem cumOf_zero (f : Nibble → Nat) : cumOf f 0 = 0 := rfl

theorem cumOf_succ_lt (f : Nibble → Nat) {k : Nat} (hk : k < 16) :
    cumOf f (k + 1) = cumOf f k + f ⟨k, hk⟩ := by
  simp [cumOf, hk]

theorem cumOf_add (f g : Nibble → Nat) (k : Nat) :
    cumOf (fun s => f s + g s) k = cumOf f k + cumOf g k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    by_cases hk : k < 16
    · simp [cumOf, hk, ih]; omega
    · simp [cumOf, hk, ih]

theorem cumOf_const (c : Nat) {k : Nat} (hk : k ≤ 16) :
    cumOf (fun _ => c) k = k * c := by
  induction k with
  | zero => simp [cumOf]
  | succ k ih =>
    have hk' : k < 16 := by omega
    rw [cumOf_succ_lt _ hk', ih (by omega)]
    rw [Nat.succ_mul]

theorem cumOf_mul_left (c : Nat) (f : Nibble → Nat) (k : Nat) :
    cumOf (fun s => c * f s) k = c * cumOf f k := by
  induction k with
  | zero => simp [cumOf]
  | succ k ih =>
    by_cases hk : k < 16
    · simp [cumOf, hk, ih, Nat.mul_add]
    · simp [cumOf, hk, ih]

theorem cumOf_mul_right (f : Nibble → Nat) (c : Nat) (k : Nat) :
    cumOf (fun s => f s * c) k = cumOf f k * c := by
  induction k with
  | zero => simp [cumOf]
  | succ k ih =>
    by_cases hk : k < 16
    · simp [cumOf, hk, ih, Nat.add_mul]
    · simp [cumOf, hk, ih]

theorem cumOf_congr {f g : Nibble → Nat} (h : ∀ s, f s = g s) (k : Nat) :
    cumOf f k = cumOf g k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    by_cases hk : k < 16
    · simp [cumOf, hk, ih, h]
    · simp [cumOf, hk, ih]

theorem cumOf_le_of_le {f g : Nibble → Nat} (h : ∀ s, f s ≤ g s) (k : Nat) :
    cumOf f k ≤ cumOf g k := by
  induction k with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    by_cases hk : k < 16
    · simp only [cumOf, hk, ↓reduceDIte]
      have := h ⟨k, hk⟩
      omega
    · simp [cumOf, hk, ih]

theorem cumOf_indicator (a : Nibble) :
    cumOf (fun s => if s = a then 1 else 0) 16 = 1 := by
  suffices ∀ k ≤ 16, cumOf (fun s => if s = a then 1 else 0) k = (if a.val < k then 1 else 0) by
    have h := this 16 (Nat.le_refl 16)
    simp [a.isLt] at h
    exact h
  intro k hk
  induction k with
  | zero => simp [cumOf]
  | succ k ih =>
    have hk' : k < 16 := by omega
    rw [cumOf_succ_lt _ hk', ih (by omega)]
    by_cases hka : (⟨k, hk'⟩ : Nibble) = a
    · have hval : a.val = k := by rw [← hka]
      simp [hka, hval]
    · have hval : a.val ≠ k := by
        intro heq
        apply hka
        exact Fin.ext heq.symm
      by_cases hlt : a.val < k
      · have hlt' : a.val < k + 1 := by omega
        simp [hka, hlt, hlt']
      · have hlt' : ¬ a.val < k + 1 := by omega
        simp [hka, hlt, hlt']

theorem cumOf_mem_nodup (l : List Nibble) (hnd : l.Nodup) :
    cumOf (fun s => if s ∈ l then 1 else 0) 16 = l.length := by
  induction l with
  | nil =>
    simpa using cumOf_const 0 (k := 16) (Nat.le_refl 16)
  | cons a t ih =>
    rw [List.nodup_cons] at hnd
    obtain ⟨ha, hnd_t⟩ := hnd
    have hsplit : ∀ s : Nibble,
        (if s ∈ a :: t then 1 else 0) =
        (if s = a then 1 else 0) + (if s ∈ t then 1 else 0) := by
      intro s
      by_cases hsa : s = a
      · subst hsa
        simp [ha]
      · simp [hsa]
    rw [cumOf_congr hsplit, cumOf_add, cumOf_indicator, ih hnd_t]
    simp [Nat.add_comm]

/-- A valid quantized probability mass function on `Fin 16` with `TFREQ = 4096`.
    Every symbol has strictly positive mass (`freq s ≥ 1`), so no symbol can ever
    trigger a zero-probability trap, and the total mass satisfies Kraft's equality
    (`∑ s, freq s = TFREQ`, equivalently `∑ s, freq s / TFREQ = 1`). -/
structure PositivePMF where
  freq   : Nibble → Nat
  pos    : ∀ s : Nibble, 1 ≤ freq s
  sum_eq : cumOf freq 16 = TFREQ

namespace PositivePMF

/-- Cumulative frequency table `cum[0..16]`. -/
def cum (P : PositivePMF) (k : Nat) : Nat := cumOf P.freq k

theorem cum_zero (P : PositivePMF) : P.cum 0 = 0 := rfl

theorem cum_succ (P : PositivePMF) (s : Nibble) :
    P.cum (s.val + 1) = P.cum s.val + P.freq s :=
  cumOf_succ_lt P.freq s.isLt

/-- Kraft's equality: total probability mass equals `TFREQ` (`∑_s freq(s) / TFREQ = 1`). -/
theorem kraft_sum_eq (P : PositivePMF) : P.cum 16 = TFREQ := P.sum_eq

theorem cum_strictMono (P : PositivePMF) {i j : Nat} (hij : i < j) (hj : j ≤ 16) :
    P.cum i < P.cum j := by
  induction j with
  | zero => omega
  | succ j ih =>
    have hj' : j < 16 := by omega
    have hstep : P.cum (j + 1) = P.cum j + P.freq ⟨j, hj'⟩ := cumOf_succ_lt P.freq hj'
    have hpos : 1 ≤ P.freq ⟨j, hj'⟩ := P.pos ⟨j, hj'⟩
    by_cases h : i = j
    · subst h; omega
    · have := ih (by omega) (by omega)
      omega

theorem cum_mono (P : PositivePMF) {i j : Nat} (hij : i ≤ j) (hj : j ≤ 16) :
    P.cum i ≤ P.cum j := by
  by_cases h : i = j
  · subst h; exact Nat.le_refl _
  · exact Nat.le_of_lt (P.cum_strictMono (by omega) hj)

theorem cum_add_freq_le (P : PositivePMF) (s : Nibble) :
    P.cum s.val + P.freq s ≤ TFREQ := by
  rw [← P.cum_succ s, ← P.sum_eq]
  exact P.cum_mono (by omega) (Nat.le_refl 16)

theorem freq_le_tfreq (P : PositivePMF) (s : Nibble) :
    P.freq s ≤ TFREQ := by
  have := P.cum_add_freq_le s
  omega

/-- Linear symbol lookup matching `while (s < 15 && v >= cum[s + 1]) s++;` in `cli/lpgz.c`. -/
def findSymbolAux (P : PositivePMF) (v : Nat) (k : Nat) : Nibble :=
  if h : k < 15 then
    if v < P.cum (k + 1) then ⟨k, by omega⟩
    else findSymbolAux P v (k + 1)
  else
    ⟨15, by omega⟩
termination_by 15 - k

/-- Find the unique nibble `s` such that `P.cum s ≤ v < P.cum (s + 1)`. -/
def findSymbol (P : PositivePMF) (v : Nat) : Nibble :=
  findSymbolAux P v 0

private theorem findSymbolAux_spec (P : PositivePMF) (v : Nat) (k : Nat)
    (hk : k ≤ 15) (hlo : P.cum k ≤ v) (hhi : v < TFREQ) :
    P.cum (findSymbolAux P v k).val ≤ v ∧ v < P.cum ((findSymbolAux P v k).val + 1) := by
  unfold findSymbolAux
  split
  · rename_i hlt
    split
    · rename_i hv
      exact ⟨hlo, hv⟩
    · rename_i hv
      have hlo' : P.cum (k + 1) ≤ v := by omega
      exact findSymbolAux_spec P v (k + 1) (by omega) hlo' hhi
  · rename_i hge
    have hk15 : k = 15 := by omega
    subst hk15
    refine ⟨hlo, ?_⟩
    rw [P.kraft_sum_eq]
    exact hhi
termination_by 15 - k

theorem findSymbol_spec (P : PositivePMF) {v : Nat} (hv : v < TFREQ) :
    P.cum (P.findSymbol v).val ≤ v ∧ v < P.cum ((P.findSymbol v).val + 1) :=
  findSymbolAux_spec P v 0 (by omega) (by simp [cum_zero]) hv

/-- Exact uniqueness of symbol lookup: if `P.cum s ≤ v < P.cum (s + 1)`,
    then `P.findSymbol v = s`. -/
theorem findSymbol_unique (P : PositivePMF) (s : Nibble) {v : Nat}
    (hlo : P.cum s.val ≤ v) (hhi : v < P.cum (s.val + 1)) :
    P.findSymbol v = s := by
  have hv : v < TFREQ := by
    have hle : P.cum (s.val + 1) ≤ TFREQ := by
      rw [← P.kraft_sum_eq]
      exact P.cum_mono (by omega) (Nat.le_refl 16)
    omega
  have ⟨hlo', hhi'⟩ := P.findSymbol_spec hv
  generalize hs' : P.findSymbol v = s' at hlo' hhi' ⊢
  apply Fin.ext
  rcases Nat.lt_trichotomy s'.val s.val with hlt | heq | hgt
  · exfalso
    have hle : P.cum (s'.val + 1) ≤ P.cum s.val :=
      P.cum_mono (by omega) (by omega)
    omega
  · exact heq
  · exfalso
    have hle : P.cum (s.val + 1) ≤ P.cum s'.val :=
      P.cum_mono (by omega) (by omega)
    omega

end PositivePMF

/-! ### Exact Largest-Remainder Quantization (`softmax_quantize`) -/

/-- Insert `x` into a list sorted descending by `key`. -/
def insertDesc (key : Nibble → Nat) (x : Nibble) : List Nibble → List Nibble
  | [] => [x]
  | y :: ys =>
    if key x ≥ key y then x :: y :: ys
    else y :: insertDesc key x ys

/-- Insertion sort descending by `key`. -/
def sortDesc (key : Nibble → Nat) : List Nibble → List Nibble
  | [] => []
  | x :: xs => insertDesc key x (sortDesc key xs)

theorem insertDesc_length (key : Nibble → Nat) (x : Nibble) (l : List Nibble) :
    (insertDesc key x l).length = l.length + 1 := by
  induction l with
  | nil => rfl
  | cons y ys ih =>
    unfold insertDesc
    split <;> simp [ih]

theorem mem_insertDesc (key : Nibble → Nat) (x y : Nibble) (l : List Nibble) :
    y ∈ insertDesc key x l ↔ y = x ∨ y ∈ l := by
  induction l with
  | nil => simp [insertDesc]
  | cons z zs ih =>
    unfold insertDesc
    split
    · simp
    · simp only [List.mem_cons, ih]
      exact ⟨fun h => by rcases h with rfl | rfl | h' <;> simp [*],
             fun h => by rcases h with rfl | rfl | h' <;> simp [*]⟩

theorem insertDesc_nodup (key : Nibble → Nat) (x : Nibble) (l : List Nibble)
    (hx : x ∉ l) (hnd : l.Nodup) : (insertDesc key x l).Nodup := by
  induction l with
  | nil => simp [insertDesc]
  | cons z zs ih =>
    rw [List.nodup_cons] at hnd
    simp only [List.mem_cons, not_or] at hx
    unfold insertDesc
    split
    · rw [List.nodup_cons]
      exact ⟨by simp [hx.1, hx.2], List.nodup_cons.mpr hnd⟩
    · rw [List.nodup_cons]
      refine ⟨?_, ih hx.2 hnd.2⟩
      rw [mem_insertDesc]
      intro hmem
      rcases hmem with rfl | hmem
      · exact hx.1 rfl
      · exact hnd.1 hmem

theorem sortDesc_length (key : Nibble → Nat) (l : List Nibble) :
    (sortDesc key l).length = l.length := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp [sortDesc, insertDesc_length, ih]

theorem mem_sortDesc (key : Nibble → Nat) (y : Nibble) (l : List Nibble) :
    y ∈ sortDesc key l ↔ y ∈ l := by
  induction l with
  | nil => simp [sortDesc]
  | cons x xs ih =>
    simp [sortDesc, mem_insertDesc, ih]

theorem sortDesc_nodup (key : Nibble → Nat) (l : List Nibble) (hnd : l.Nodup) :
    (sortDesc key l).Nodup := by
  induction l with
  | nil => simp [sortDesc]
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    unfold sortDesc
    apply insertDesc_nodup
    · rw [mem_sortDesc]; exact hnd.1
    · exact ih hnd.2

/-- Exact largest-remainder quantization of any strictly positive weight vector
    `w : Fin 16 → Nat` into a `PositivePMF` with `TFREQ = 4096`.
    Matches `softmax_quantize` in `cli/lpgz.c` (floor + top-`leftover` remainders). -/
def quantizeWeights (w : Nibble → Nat) (hw : ∀ s, 1 ≤ w s) : PositivePMF :=
  let totalW := cumOf w 16
  let budget := TFREQ - 16
  let quot : Nibble → Nat := fun s => (w s * budget) / totalW
  let rem  : Nibble → Nat := fun s => (w s * budget) % totalW
  let base : Nibble → Nat := fun s => 1 + quot s
  let leftover := TFREQ - cumOf base 16
  let topK := (sortDesc rem (List.finRange 16)).take leftover
  { freq := fun s => base s + (if s ∈ topK then 1 else 0)
    pos := fun s => by
      show 1 ≤ 1 + quot s + (if s ∈ topK then 1 else 0)
      omega
    sum_eq := by
      have htotal_ge : 16 ≤ totalW := by
        have h1 : cumOf (fun _ => 1) 16 ≤ cumOf w 16 := cumOf_le_of_le hw 16
        rw [cumOf_const 1 (Nat.le_refl 16)] at h1
        simpa [totalW] using h1
      have htotal_pos : 0 < totalW := by omega
      -- Euclidean division identity summed over all 16 nibbles
      have hdiv_sum : ∀ k ≤ 16, totalW * cumOf quot k + cumOf rem k = cumOf w k * budget := by
        intro k hk
        induction k with
        | zero => simp [cumOf]
        | succ k ih =>
          have hk' : k < 16 := by omega
          rw [cumOf_succ_lt quot hk', cumOf_succ_lt rem hk', cumOf_succ_lt w hk']
          have hstep : totalW * quot ⟨k, hk'⟩ + rem ⟨k, hk'⟩ = w ⟨k, hk'⟩ * budget :=
            Nat.div_add_mod (w ⟨k, hk'⟩ * budget) totalW
          have hih := ih (by omega)
          rw [Nat.mul_add, Nat.add_mul]
          omega
      have hdiv16 : totalW * cumOf quot 16 + cumOf rem 16 = totalW * budget :=
        hdiv_sum 16 (Nat.le_refl 16)
      -- cumOf base 16 = 16 + cumOf quot 16
      have hbase_sum : cumOf base 16 = 16 + cumOf quot 16 := by
        have h := cumOf_add (fun _ => 1) quot 16
        rw [cumOf_const 1 (Nat.le_refl 16)] at h
        simpa [base] using h
      -- cumOf quot 16 ≤ budget, hence cumOf base 16 ≤ TFREQ
      have hquot_le : cumOf quot 16 ≤ budget := by
        have hle : totalW * cumOf quot 16 ≤ totalW * budget := by omega
        exact Nat.le_of_mul_le_mul_left hle htotal_pos
      have htfreq : TFREQ = 4096 := rfl
      have hbudget : budget = 4080 := rfl
      have hbase_le : cumOf base 16 ≤ TFREQ := by omega
      -- leftover < 16 because each remainder < totalW
      have hrem_lt : ∀ k, 1 ≤ k → k ≤ 16 → cumOf rem k < k * totalW := by
        intro k hk1 hk16
        induction k with
        | zero => omega
        | succ k ih =>
          have hk' : k < 16 := by omega
          rw [cumOf_succ_lt rem hk']
          have hr : rem ⟨k, hk'⟩ < totalW := Nat.mod_lt _ htotal_pos
          by_cases hk0 : k = 0
          · subst hk0; simp [cumOf]; exact hr
          · have hih := ih (by omega) (by omega)
            rw [Nat.succ_mul]
            omega
      have hrem16_lt : cumOf rem 16 < 16 * totalW := hrem_lt 16 (by omega) (Nat.le_refl 16)
      have hleft_mul : totalW * leftover = cumOf rem 16 := by
        have h1 : totalW * leftover + totalW * cumOf quot 16 = totalW * budget := by
          rw [← Nat.mul_add]
          congr 1
          have : leftover = TFREQ - cumOf base 16 := rfl
          omega
        omega
      have hleft_lt : leftover < 16 := by
        have : totalW * leftover < totalW * 16 := by
          rw [hleft_mul, Nat.mul_comm]
          exact hrem16_lt
        exact Nat.lt_of_mul_lt_mul_left this
      -- topK has length = leftover and is Nodup
      have hsort_len : (sortDesc rem (List.finRange 16)).length = 16 := by
        rw [sortDesc_length, List.length_finRange]
      have hsort_nd : (sortDesc rem (List.finRange 16)).Nodup :=
        sortDesc_nodup rem (List.finRange 16) (List.nodup_finRange 16)
      have htop_len : topK.length = leftover := by
        simp [topK, List.length_take, hsort_len]
        omega
      have htop_nd : topK.Nodup := hsort_nd.take
      -- Combine sums
      rw [cumOf_add, cumOf_mem_nodup topK htop_nd, htop_len]
      have : leftover = TFREQ - cumOf base 16 := rfl
      omega }

/-- Deterministic strictly-positive fixed-point exponential of a signed logit gap
    `d = maxLogit - logit ≥ 0`. Maps `d = 0` to `2^16 = 65536` and any `d ≥ 16` to `1`. -/
def expNegFixed (d : Nat) : Nat :=
  2 ^ (16 - min 16 d)

theorem expNegFixed_pos (d : Nat) : 1 ≤ expNegFixed d := by
  unfold expNegFixed
  exact Nat.one_le_two_pow

/-- Maximum logit over `Fin 16`. -/
def maxLogitAux (logits : Nibble → Int) : (k : Nat) → k < 16 → Int
  | 0, h => logits ⟨0, h⟩
  | k + 1, h => max (maxLogitAux logits k (by omega)) (logits ⟨k + 1, h⟩)

def maxLogit (logits : Nibble → Int) : Int :=
  maxLogitAux logits 15 (by omega)

/-- Exact constructive `softmaxQuantize`: maps any 16-element neural logit vector
    to a provably valid `PositivePMF` (`freq s ≥ 1`, `∑ s, freq s = TFREQ = 4096`). -/
def softmaxQuantize (logits : Nibble → Int) : PositivePMF :=
  let mx := maxLogit logits
  let w : Nibble → Nat := fun s => expNegFixed (mx - logits s).toNat
  quantizeWeights w (fun _ => expNegFixed_pos _)

theorem softmaxQuantize_pos (logits : Nibble → Int) (s : Nibble) :
    1 ≤ (softmaxQuantize logits).freq s :=
  (softmaxQuantize logits).pos s

theorem softmaxQuantize_kraft (logits : Nibble → Int) :
    (softmaxQuantize logits).cum 16 = TFREQ :=
  (softmaxQuantize logits).kraft_sum_eq

end Lpgz
