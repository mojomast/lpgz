/-
  Lpgz/Hybrid.lean — Formal verification of LPZF v2 Hybrid 5 MiB Sliding-Window LZ77
  layered over the unchanged LPGZ / NeonFW-SLM v2 neural entropy coder (`rust/src/hybrid.rs`):
    1. Overlapping Byte-by-Byte Back-Reference Copy (`copyMatch`, `ValidMatch`, `copyMatch_exact`)
    2. 3-Slot MRU Repeat-Offset Cache (`RepCache`, `encodeRepOffset`, `decodeRepOffset`, bijection)
       + Exact Bit-Packed Offset `(code, extra)` & LEB128 Varint Codecs
    3. LZ77 Sequence Parse / Reconstruct Soundness (`HybridSeq`, `HybridChunkParsed`,
       `ValidParse`, `reconstructChunk_valid`, constructive `literalOnlyParse_valid`)
       + 4-Substream + Raw Extra-Bits Serialization Round-Trip
    4. Adaptive Substream Compression (`SubstreamMode.raw` / `SubstreamMode.neural`) &
       3-Mode Adaptive Chunk Codec (`ChunkMode.raw` / `ChunkMode.neural` / `ChunkMode.hybrid`)
       composed with `compressTieredFrame` / `decompressTieredFrame`
    5. Full `LPZF v2` Multi-Chunk (5 MiB) End-to-End Platform Completeness & Injectivity
       (`HYBRID_WINDOW_SIZE`, `compressLPZFv2`, `decompressLPZFv2`,
        `decompressLPZFv2_compressLPZFv2`, `compressLPZFv2_injective`,
        `full_platform_completeness`)
-/

import Lpgz.Basic
import Lpgz.PMF
import Lpgz.NeuralModel
import Lpgz.Rans
import Lpgz.Completeness
import Lpgz.InterleavedRans

namespace Lpgz

/-- Exact 5 MiB (5,242,880 bytes) sliding-window match cache per chunk,
    matching `HYBRID_WINDOW_SIZE` in `rust/src/hybrid.rs`. -/
abbrev HYBRID_WINDOW_SIZE : Nat := 5 * 1024 * 1024

/-- LPZF frame version for hybrid 5 MiB cache frames (`LPZF_VERSION_HYBRID = 2`). -/
abbrev LPZF_VERSION_HYBRID : Nat := 2

/-! ### 1. Overlapping Byte-by-Byte Back-Reference Copy (`copyMatch`) -/

/-- Perform one byte-by-byte back-reference copy step from `buf.length - offset`.
    Fails (`none`) if `offset = 0` or `offset > buf.length`. -/
def copyMatchStep (buf : List Byte) (offset : Nat) : Option (List Byte) :=
  if h : 0 < offset ∧ offset ≤ buf.length then
    some (buf ++ [buf[buf.length - offset]'(by omega)])
  else
    none

/-- Copy `len` bytes one-by-one from `buf.length - offset`, appending each copied byte
    to `buf` before reading the next. Handles both non-overlapping copies (`offset ≥ len`)
    and overlapping RLE/short-period copies (`1 ≤ offset < len`). -/
def copyMatch (buf : List Byte) (offset : Nat) : Nat → Option (List Byte)
  | 0 => if 0 < offset ∧ offset ≤ buf.length then some buf else none
  | n + 1 =>
    match copyMatchStep buf offset with
    | some buf' => copyMatch buf' offset n
    | none => none

/-- Validity predicate for a back-reference match `(offset, len)` at the end of `buf`
    producing `target`: `offset` is in bounds (`1 ≤ offset ≤ buf.length`), `target.length = len`,
    and every byte `target[i]` equals the byte `offset` positions earlier in `buf ++ target`. -/
def ValidMatch (buf : List Byte) (offset len : Nat) (target : List Byte) : Prop :=
  0 < offset ∧
  offset ≤ buf.length ∧
  target.length = len ∧
  ∀ (i : Nat) (hi : i < target.length),
    (buf ++ target)[buf.length + i]'(by simp [List.length_append]; omega) =
    (buf ++ target)[buf.length + i - offset]'(by simp [List.length_append]; omega)

/-- **Overlapping Back-Reference Copy Exactness Theorem**:
    Any valid back-reference match (non-overlapping or overlapping RLE) decodes
    via `copyMatch` to `some (buf ++ target)`. -/
theorem copyMatch_exact (buf : List Byte) (offset len : Nat) (target : List Byte)
    (hv : ValidMatch buf offset len target) :
    copyMatch buf offset len = some (buf ++ target) := by
  induction len generalizing buf target with
  | zero =>
    rcases hv with ⟨hoff, hle, hlen, _⟩
    cases target with
    | nil =>
      simp [copyMatch, hoff, hle]
    | cons _ _ =>
      simp at hlen
  | succ n ih =>
    rcases hv with ⟨hoff, hle, hlen, hmatch⟩
    cases target with
    | nil => simp at hlen
    | cons t ts =>
      have h0 := hmatch 0 (by simp)
      have hhead : buf[buf.length - offset]'(by omega) = t := by
        have hl : (buf ++ t :: ts)[buf.length + 0]'(by simp) = t := by
          simp [List.getElem_append_right]
        have hr : (buf ++ t :: ts)[buf.length + 0 - offset]'(by simp; omega) =
            buf[buf.length - offset]'(by omega) := by
          have hlt : buf.length + 0 - offset < buf.length := by omega
          rw [List.getElem_append_left hlt]
          rfl
        rw [hl, hr] at h0
        exact h0.symm
      have hstep : copyMatchStep buf offset = some (buf ++ [t]) := by
        simp [copyMatchStep, hoff, hle, hhead]
      simp only [copyMatch, hstep]
      have hv' : ValidMatch (buf ++ [t]) offset n ts := by
        refine ⟨hoff, by simp; omega, by simpa using hlen, ?_⟩
        intro i hi
        have hmi := hmatch (i + 1) (by simp; omega)
        have hassoc : (buf ++ [t]) ++ ts = buf ++ (t :: ts) := by simp
        have hidx1 : (buf ++ [t]).length + i = buf.length + (i + 1) := by simp; omega
        simp only [hassoc, hidx1]
        exact hmi
      rw [ih (buf ++ [t]) ts hv']
      simp

/-! ### 2. 3-Slot MRU Repeat-Offset Cache (`RepCache`) & Offset/Varint Bit Codecs -/

/-- 3-slot MRU repeat-offset cache (`rep[0..3]`), initialized to `(1, 4, 8)` as in `hybrid.rs`. -/
structure RepCache where
  r0 : Nat
  r1 : Nat
  r2 : Nat
  deriving Repr, DecidableEq

/-- Initial 3-slot MRU repeat-offset cache `[1, 4, 8]`. -/
def RepCache.init : RepCache := ⟨1, 4, 8⟩

/-- Encoded offset token: repeat slot `0..2` or literal positive offset. -/
inductive EncodedOffset where
  | rep0
  | rep1
  | rep2
  | literal (offset : Nat)
  deriving Repr, DecidableEq

/-- Encode an offset against the 3-slot MRU repeat-offset cache, returning the
    encoded offset token and updated `RepCache` (matching `SeqBuilder::emit` in `hybrid.rs`). -/
def encodeRepOffset (rc : RepCache) (offset : Nat) : EncodedOffset × RepCache :=
  if offset = rc.r0 then
    (.rep0, rc)
  else if offset = rc.r1 then
    (.rep1, ⟨rc.r1, rc.r0, rc.r2⟩)
  else if offset = rc.r2 then
    (.rep2, ⟨rc.r2, rc.r0, rc.r1⟩)
  else
    (.literal offset, ⟨offset, rc.r0, rc.r1⟩)

/-- Decode an `EncodedOffset` against the 3-slot MRU repeat-offset cache, returning the
    decoded offset and updated `RepCache` (matching `reconstruct_chunk` in `hybrid.rs`). -/
def decodeRepOffset (rc : RepCache) : EncodedOffset → Nat × RepCache
  | .rep0        => (rc.r0, rc)
  | .rep1        => (rc.r1, ⟨rc.r1, rc.r0, rc.r2⟩)
  | .rep2        => (rc.r2, ⟨rc.r2, rc.r0, rc.r1⟩)
  | .literal off => (off, ⟨off, rc.r0, rc.r1⟩)

/-- Canonical predicate for `EncodedOffset` relative to `rc` (the exact image of
    `encodeRepOffset rc`). -/
def CanonicalEncodedOffset (rc : RepCache) : EncodedOffset → Prop
  | .rep0        => True
  | .rep1        => rc.r1 ≠ rc.r0
  | .rep2        => rc.r2 ≠ rc.r0 ∧ rc.r2 ≠ rc.r1
  | .literal off => off ≠ rc.r0 ∧ off ≠ rc.r1 ∧ off ≠ rc.r2

/-- **3-Slot MRU Repeat-Offset Cache Left-Inverse Theorem**:
    `decodeRepOffset` exactly inverts `encodeRepOffset` for every `RepCache` and `offset`. -/
theorem decodeRepOffset_encodeRepOffset (rc : RepCache) (offset : Nat) :
    let (enc, rc') := encodeRepOffset rc offset
    decodeRepOffset rc enc = (offset, rc') := by
  unfold encodeRepOffset
  by_cases h0 : offset = rc.r0
  · simp only [h0, ↓reduceIte, decodeRepOffset]
  · simp only [h0, ↓reduceIte]
    by_cases h1 : offset = rc.r1
    · simp only [h1, ↓reduceIte, decodeRepOffset]
    · simp only [h1, ↓reduceIte]
      by_cases h2 : offset = rc.r2
      · simp only [h2, ↓reduceIte, decodeRepOffset]
      · simp only [h2, ↓reduceIte, decodeRepOffset]

/-- **3-Slot MRU Repeat-Offset Cache Right-Inverse Theorem**:
    On canonical encodings, `encodeRepOffset` is the exact right inverse of `decodeRepOffset`,
    establishing an exact 1-to-1 bijection. -/
theorem encodeRepOffset_decodeRepOffset (rc : RepCache) (enc : EncodedOffset)
    (hc : CanonicalEncodedOffset rc enc) :
    let (off, rc') := decodeRepOffset rc enc
    encodeRepOffset rc off = (enc, rc') := by
  cases enc with
  | rep0 =>
    simp [decodeRepOffset, encodeRepOffset]
  | rep1 =>
    simp [CanonicalEncodedOffset] at hc
    simp [decodeRepOffset, encodeRepOffset, hc]
  | rep2 =>
    rcases hc with ⟨h0, h1⟩
    simp [decodeRepOffset, encodeRepOffset, h0, h1]
  | literal off =>
    rcases hc with ⟨h0, h1, h2⟩
    simp [decodeRepOffset, encodeRepOffset, h0, h1, h2]

/-! #### Exact `(code, extra)` Offset Split, LEB128 Varint, and Raw LSB-First Bit Packing -/

/-- Split a positive offset into `(code = floor(log2 offset), extra = offset - 2^code)`. -/
def encodeOffsetBits (offset : Nat) : Nat × Nat :=
  let code := Nat.log2 offset
  (code, offset - 2 ^ code)

/-- Reconstruct a positive offset from `(code, extra)`. -/
def decodeOffsetBits (code extra : Nat) : Nat :=
  2 ^ code + extra

theorem decodeOffsetBits_encodeOffsetBits (offset : Nat) (h : 0 < offset) :
    let (code, extra) := encodeOffsetBits offset
    decodeOffsetBits code extra = offset ∧ extra < 2 ^ code := by
  unfold encodeOffsetBits decodeOffsetBits
  dsimp only
  have hne : offset ≠ 0 := Nat.ne_of_gt h
  have hle : 2 ^ Nat.log2 offset ≤ offset := Nat.log2_self_le hne
  have hlt : offset < 2 ^ (Nat.log2 offset + 1) := (Nat.log2_lt hne).mp (Nat.lt_succ_self _)
  have hpow : 2 ^ (Nat.log2 offset + 1) = 2 ^ Nat.log2 offset + 2 ^ Nat.log2 offset := by
    rw [Nat.pow_succ]; omega
  constructor <;> omega

/-- LEB128 varint encoder (matching `write_varint` in `hybrid.rs`). -/
def encodeVarint (n : Nat) : List Byte :=
  if h : n < 128 then
    [⟨n, by omega⟩]
  else
    ⟨n % 128 + 128, by omega⟩ :: encodeVarint (n / 128)
termination_by n

/-- LEB128 varint decoder helper with bit-shift accumulator (matching `read_varint`). -/
def decodeVarintAux : List Byte → Nat → Option (Nat × List Byte)
  | [], _ => none
  | b :: rest, shift =>
    if b.val < 128 then
      some (b.val * 2 ^ shift, rest)
    else
      match decodeVarintAux rest (shift + 7) with
      | some (v, rem) => some ((b.val - 128) * 2 ^ shift + v, rem)
      | none => none

/-- LEB128 varint decoder. -/
def decodeVarint (bs : List Byte) : Option (Nat × List Byte) :=
  decodeVarintAux bs 0

private theorem decodeVarintAux_encodeVarint (n : Nat) (rest : List Byte) (shift : Nat) :
    decodeVarintAux (encodeVarint n ++ rest) shift = some (n * 2 ^ shift, rest) := by
  unfold encodeVarint
  by_cases h : n < 128
  · simp only [h, ↓reduceDIte, List.cons_append, List.nil_append, decodeVarintAux, ↓reduceIte]
  · simp only [h, ↓reduceDIte, List.cons_append, decodeVarintAux]
    have hge : ¬ (n % 128 + 128 < 128) := by omega
    simp only [hge, ↓reduceIte]
    rw [decodeVarintAux_encodeVarint (n / 128) rest (shift + 7)]
    dsimp only
    congr 1
    apply Prod.ext
    · have hsub : n % 128 + 128 - 128 = n % 128 := by omega
      rw [hsub, Nat.pow_add]
      have h128 : (2 : Nat) ^ 7 = 128 := by decide
      rw [h128]
      have hdiv : n % 128 + 128 * (n / 128) = n := by omega
      calc
        n % 128 * 2 ^ shift + n / 128 * (2 ^ shift * 128)
            = n % 128 * 2 ^ shift + 128 * (n / 128) * 2 ^ shift := by
                simp [Nat.mul_comm, Nat.mul_left_comm]
        _ = (n % 128 + 128 * (n / 128)) * 2 ^ shift := by rw [Nat.add_mul]
        _ = n * 2 ^ shift := by rw [hdiv]
    · rfl
termination_by n

theorem decodeVarint_encodeVarint (n : Nat) (rest : List Byte) :
    decodeVarint (encodeVarint n ++ rest) = some (n, rest) := by
  unfold decodeVarint
  rw [decodeVarintAux_encodeVarint]
  simp

/-- Write the lowest `nbits` bits of `val` in LSB-first order (matching `BitWriter`). -/
def writeBitsNat (val : Nat) : Nat → List Bool
  | 0 => []
  | n + 1 => (val % 2 == 1) :: writeBitsNat (val / 2) n

/-- Read `nbits` bits in LSB-first order (matching `BitReader`). -/
def readBitsNat : Nat → List Bool → Option (Nat × List Bool)
  | 0, bs => some (0, bs)
  | _ + 1, [] => none
  | n + 1, b :: bs =>
    match readBitsNat n bs with
    | some (v, rem) => some ((if b then 1 else 0) + 2 * v, rem)
    | none => none

theorem readBitsNat_writeBitsNat (nbits val : Nat) (h : val < 2 ^ nbits) (rest : List Bool) :
    readBitsNat nbits (writeBitsNat val nbits ++ rest) = some (val, rest) := by
  induction nbits generalizing val with
  | zero =>
    have hv : val = 0 := by simp at h; omega
    subst hv
    rfl
  | succ n ih =>
    simp only [writeBitsNat, List.cons_append, readBitsNat]
    have hdiv : val / 2 < 2 ^ n := by
      rw [Nat.pow_succ] at h
      omega
    rw [ih (val / 2) hdiv]
    dsimp only
    congr 1
    apply Prod.ext
    · by_cases hmod : val % 2 = 1
      · simp [hmod]; omega
      · have hmod0 : val % 2 = 0 := by omega
        simp [hmod0]; omega
    · rfl

private def bitVal (b : Bool) : Nat := if b then 1 else 0

private def packByte8 (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) : Byte :=
  ⟨bitVal b0 + 2 * (bitVal b1 + 2 * (bitVal b2 + 2 * (bitVal b3 +
   2 * (bitVal b4 + 2 * (bitVal b5 + 2 * (bitVal b6 + 2 * bitVal b7)))))),
   by
     have h0 : bitVal b0 ≤ 1 := by cases b0 <;> decide
     have h1 : bitVal b1 ≤ 1 := by cases b1 <;> decide
     have h2 : bitVal b2 ≤ 1 := by cases b2 <;> decide
     have h3 : bitVal b3 ≤ 1 := by cases b3 <;> decide
     have h4 : bitVal b4 ≤ 1 := by cases b4 <;> decide
     have h5 : bitVal b5 ≤ 1 := by cases b5 <;> decide
     have h6 : bitVal b6 ≤ 1 := by cases b6 <;> decide
     have h7 : bitVal b7 ≤ 1 := by cases b7 <;> decide
     omega⟩

private def unpackByte8 (b : Byte) : List Bool :=
  [b.val % 2 == 1,
   (b.val / 2) % 2 == 1,
   (b.val / 4) % 2 == 1,
   (b.val / 8) % 2 == 1,
   (b.val / 16) % 2 == 1,
   (b.val / 32) % 2 == 1,
   (b.val / 64) % 2 == 1,
   (b.val / 128) % 2 == 1]

private theorem bitVal_mod2 (b : Bool) (n : Nat) :
    ((bitVal b + 2 * n) % 2 == 1) = b := by
  cases b <;> simp [bitVal] <;> omega

private theorem bitVal_div2 (b : Bool) (n : Nat) :
    (bitVal b + 2 * n) / 2 = n := by
  cases b <;> simp [bitVal] <;> omega

private theorem unpackByte8_packByte8 (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) :
    unpackByte8 (packByte8 b0 b1 b2 b3 b4 b5 b6 b7) = [b0, b1, b2, b3, b4, b5, b6, b7] := by
  unfold unpackByte8 packByte8
  dsimp only
  have h1 : ∀ x, x / 4 = (x / 2) / 2 := fun x => by omega
  have h2 : ∀ x, x / 8 = ((x / 2) / 2) / 2 := fun x => by omega
  have h3 : ∀ x, x / 16 = (((x / 2) / 2) / 2) / 2 := fun x => by omega
  have h4 : ∀ x, x / 32 = ((((x / 2) / 2) / 2) / 2) / 2 := fun x => by omega
  have h5 : ∀ x, x / 64 = (((((x / 2) / 2) / 2) / 2) / 2) / 2 := fun x => by omega
  have h6 : ∀ x, x / 128 = ((((((x / 2) / 2) / 2) / 2) / 2) / 2) / 2 := fun x => by omega
  rw [h1, h2, h3, h4, h5, h6]
  simp only [bitVal_div2, bitVal_mod2]
  have h7 : ∀ b : Bool, (bitVal b % 2 == 1) = b := fun b => by cases b <;> decide
  simp only [h7]

/-- Pack an LSB-first bit stream into bytes, zero-padding the final partial byte
    (matching `BitWriter::finish` in `hybrid.rs`). -/
def packBits : List Bool → List Byte
  | [] => []
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest =>
    packByte8 b0 b1 b2 b3 b4 b5 b6 b7 :: packBits rest
  | [b0] => [packByte8 b0 false false false false false false false]
  | [b0, b1] => [packByte8 b0 b1 false false false false false false]
  | [b0, b1, b2] => [packByte8 b0 b1 b2 false false false false false]
  | [b0, b1, b2, b3] => [packByte8 b0 b1 b2 b3 false false false false]
  | [b0, b1, b2, b3, b4] => [packByte8 b0 b1 b2 b3 b4 false false false]
  | [b0, b1, b2, b3, b4, b5] => [packByte8 b0 b1 b2 b3 b4 b5 false false]
  | [b0, b1, b2, b3, b4, b5, b6] => [packByte8 b0 b1 b2 b3 b4 b5 b6 false]

/-- Unpack bytes into an LSB-first bit stream (matching `BitReader` in `hybrid.rs`). -/
def unpackBits (bs : List Byte) : List Bool :=
  (bs.map unpackByte8).flatten

theorem unpackBits_packBits (bits : List Bool) :
    ∃ pad : List Bool, unpackBits (packBits bits) = bits ++ pad := by
  match bits with
  | [] => exact ⟨[], rfl⟩
  | [b0] =>
    exact ⟨[false, false, false, false, false, false, false],
      by simp [packBits, unpackBits, unpackByte8_packByte8]⟩
  | [b0, b1] =>
    exact ⟨[false, false, false, false, false, false],
      by simp [packBits, unpackBits, unpackByte8_packByte8]⟩
  | [b0, b1, b2] =>
    exact ⟨[false, false, false, false, false],
      by simp [packBits, unpackBits, unpackByte8_packByte8]⟩
  | [b0, b1, b2, b3] =>
    exact ⟨[false, false, false, false],
      by simp [packBits, unpackBits, unpackByte8_packByte8]⟩
  | [b0, b1, b2, b3, b4] =>
    exact ⟨[false, false, false],
      by simp [packBits, unpackBits, unpackByte8_packByte8]⟩
  | [b0, b1, b2, b3, b4, b5] =>
    exact ⟨[false, false],
      by simp [packBits, unpackBits, unpackByte8_packByte8]⟩
  | [b0, b1, b2, b3, b4, b5, b6] =>
    exact ⟨[false],
      by simp [packBits, unpackBits, unpackByte8_packByte8]⟩
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest =>
    rcases unpackBits_packBits rest with ⟨pad, hpad⟩
    refine ⟨pad, ?_⟩
    simp only [packBits, unpackBits, List.map_cons, List.flatten_cons, unpackByte8_packByte8]
    change [b0, b1, b2, b3, b4, b5, b6, b7] ++ unpackBits (packBits rest) = _
    rw [hpad]
    simp

/-! ### 3. LZ77 Sequence Parse / Reconstruct Soundness & 4-Substream Serialization -/

/-- A single LZ77 sequence: literal run followed by a back-reference `(matchOffset, matchLen)`. -/
structure HybridSeq where
  literals    : List Byte
  matchOffset : Nat
  matchLen    : Nat
  deriving Repr, DecidableEq

/-- Complete LZ77 parse of a chunk: a list of sequences plus trailing literals. -/
structure HybridChunkParsed where
  seqs         : List HybridSeq
  tailLiterals : List Byte
  deriving Repr, DecidableEq

/-- Sequentially reconstruct a list of `HybridSeq`s onto an output buffer `buf`. -/
def reconstructSeqs (buf : List Byte) : List HybridSeq → Option (List Byte)
  | [] => some buf
  | s :: rest =>
    match copyMatch (buf ++ s.literals) s.matchOffset s.matchLen with
    | some buf' => reconstructSeqs buf' rest
    | none => none

/-- Reconstruct a chunk from its `HybridChunkParsed` representation. -/
def reconstructChunk (p : HybridChunkParsed) : Option (List Byte) :=
  match reconstructSeqs [] p.seqs with
  | some buf => some (buf ++ p.tailLiterals)
  | none => none

/-- Inductive validity relation for a sequence list `seqs` emitted starting from
    already-emitted prefix `buf`, consuming `rem` bytes and ending with `tail` literals. -/
inductive ValidSeqs : List Byte → List HybridSeq → List Byte → List Byte → Prop where
  | nil (buf tail : List Byte) :
      ValidSeqs buf [] tail tail
  | cons (buf : List Byte) (s : HybridSeq) (rest : List HybridSeq)
      (target remRest tail : List Byte) :
      ValidMatch (buf ++ s.literals) s.matchOffset s.matchLen target →
      ValidSeqs (buf ++ s.literals ++ target) rest remRest tail →
      ValidSeqs buf (s :: rest) (s.literals ++ target ++ remRest) tail

/-- Validity predicate for a complete LZ77 chunk parse `p` of source bytes `src`. -/
def ValidParse (src : List Byte) (p : HybridChunkParsed) : Prop :=
  ValidSeqs [] p.seqs src p.tailLiterals

private theorem reconstructSeqs_valid (buf : List Byte) (seqs : List HybridSeq)
    (rem tail : List Byte) (hv : ValidSeqs buf seqs rem tail) :
    ∃ out, reconstructSeqs buf seqs = some out ∧ out ++ tail = buf ++ rem := by
  induction hv with
  | nil buf tail =>
    exact ⟨buf, rfl, rfl⟩
  | cons buf s rest target remRest tail hm hrest ih =>
    rcases ih with ⟨out, hrec, heq⟩
    refine ⟨out, ?_, ?_⟩
    · simp only [reconstructSeqs, copyMatch_exact _ _ _ _ hm, hrec]
    · rw [heq]
      simp [List.append_assoc]

/-- **LZ77 Sequence Reconstruction Soundness Theorem**:
    Every valid LZ77 parse `p` of `src` reconstructs identically to `some src`. -/
theorem reconstructChunk_valid (src : List Byte) (p : HybridChunkParsed)
    (hv : ValidParse src p) :
    reconstructChunk p = some src := by
  unfold reconstructChunk
  rcases reconstructSeqs_valid [] p.seqs src p.tailLiterals hv with ⟨out, hrec, heq⟩
  simp only [hrec, heq, List.nil_append]

/-- Every sequence in a valid parse has a strictly positive match offset. -/
theorem validParse_pos_offsets (src : List Byte) (p : HybridChunkParsed)
    (hv : ValidParse src p) :
    ∀ s ∈ p.seqs, 0 < s.matchOffset := by
  have aux : ∀ buf seqs rem tail, ValidSeqs buf seqs rem tail → ∀ s ∈ seqs, 0 < s.matchOffset := by
    intro buf seqs rem tail h
    induction h with
    | nil _ _ =>
      intro s hs; simp at hs
    | cons _ s rest _ _ _ hm _ ih =>
      intro s' hs'
      simp only [List.mem_cons] at hs'
      rcases hs' with rfl | hmem
      · exact hm.1
      · exact ih s' hmem
  exact aux [] p.seqs src p.tailLiterals hv

/-- Constructive literal-only parse witness (always valid for every `src : List Byte`). -/
def literalOnlyParse (src : List Byte) : HybridChunkParsed :=
  { seqs := [], tailLiterals := src }

/-- **Constructive `ValidParse` Witness**:
    For every byte sequence `src`, `literalOnlyParse src` satisfies `ValidParse src`. -/
theorem literalOnlyParse_valid (src : List Byte) :
    ValidParse src (literalOnlyParse src) :=
  ValidSeqs.nil [] src

/-! #### 4-Substream + Raw Extra-Bits Serialization of `HybridChunkParsed` -/

/-- The 4 neural-friendly byte substreams + 1 raw bit-packed extra-bits stream
    (matching `ParsedStreams` in `rust/src/hybrid.rs`). -/
structure HybridStreams where
  nSeq      : Nat
  literals  : List Byte
  tokens    : List Byte
  offCodes  : List Byte
  extLen    : List Byte
  extraBits : List Byte
  deriving Repr, DecidableEq

/-- Internal bit-level stream accumulator before byte-packing `extraBits`. -/
private structure RawHybridStreams where
  literals  : List Byte
  tokens    : List Byte
  offCodes  : List Byte
  extLen    : List Byte
  extraBits : List Bool

private def offModeOf : EncodedOffset → Nat
  | .rep0      => 0
  | .rep1      => 1
  | .rep2      => 2
  | .literal _ => 3

private theorem offModeOf_le (e : EncodedOffset) : offModeOf e ≤ 3 := by
  cases e <;> simp [offModeOf]

private def encodeSeqsStreams (rc : RepCache) :
    List HybridSeq → List Byte → RawHybridStreams
  | [], tail =>
    { literals := tail, tokens := [], offCodes := [], extLen := [], extraBits := [] }
  | s :: rest, tail =>
    let ll := s.literals.length
    let ml := s.matchLen
    let llCode := if ll < 7 then ll else 7
    let mlCode := if ml < 7 then ml else 7
    let extLl := if ll < 7 then [] else encodeVarint (ll - 7)
    let extMl := if ml < 7 then [] else encodeVarint (ml - 7)
    let (encOff, rc') := encodeRepOffset rc s.matchOffset
    let offMode := offModeOf encOff
    let (offCodeBytes, offExtraBits) := match encOff with
      | .rep0        => ([], [])
      | .rep1        => ([], [])
      | .rep2        => ([], [])
      | .literal off =>
        let (code, extra) := encodeOffsetBits off
        (encodeVarint code, writeBitsNat extra code)
    let tok : Byte := ⟨llCode * 32 + mlCode * 4 + offMode, by
      have hll : llCode ≤ 7 := by dsimp [llCode]; by_cases h : ll < 7 <;> simp [h] <;> omega
      have hml : mlCode ≤ 7 := by dsimp [mlCode]; by_cases h : ml < 7 <;> simp [h] <;> omega
      have hom : offMode ≤ 3 := offModeOf_le encOff
      omega⟩
    let r := encodeSeqsStreams rc' rest tail
    { literals  := s.literals ++ r.literals
      tokens    := tok :: r.tokens
      offCodes  := offCodeBytes ++ r.offCodes
      extLen    := extLl ++ extMl ++ r.extLen
      extraBits := offExtraBits ++ r.extraBits }

/-- Serialize a `HybridChunkParsed` into the 4 byte substreams (`literals`, `tokens`,
    `offCodes`, `extLen`) + raw bit-packed `extraBits`. -/
def encodeHybridStreams (p : HybridChunkParsed) : HybridStreams :=
  let r := encodeSeqsStreams RepCache.init p.seqs p.tailLiterals
  { nSeq      := p.seqs.length
    literals  := r.literals
    tokens    := r.tokens
    offCodes  := r.offCodes
    extLen    := r.extLen
    extraBits := packBits r.extraBits }

private def decodeSeqsStreams (rc : RepCache) :
    Nat → List Byte → List Byte → List Byte → List Byte → List Bool →
      Option HybridChunkParsed
  | 0, lits, _, _, _, _ => some { seqs := [], tailLiterals := lits }
  | _ + 1, _, [], _, _, _ => none
  | n + 1, lits, tok :: toks, offCodes, extLen, extraBits =>
    let llCode := tok.val / 32
    let mlCode := (tok.val / 4) % 8
    let offMode := tok.val % 4
    let resLl := if llCode < 7 then some (llCode, extLen) else
      match decodeVarint extLen with
      | some (v, ext1) => some (7 + v, ext1)
      | none => none
    match resLl with
    | none => none
    | some (ll, ext1) =>
      let resMl := if mlCode < 7 then some (mlCode, ext1) else
        match decodeVarint ext1 with
        | some (v, ext2) => some (7 + v, ext2)
        | none => none
      match resMl with
      | none => none
      | some (ml, ext2) =>
        if lits.length < ll then none
        else
          let seqLits := lits.take ll
          let restLits := lits.drop ll
          let resOff := match offMode with
            | 0 => some (decodeRepOffset rc .rep0, offCodes, extraBits)
            | 1 => some (decodeRepOffset rc .rep1, offCodes, extraBits)
            | 2 => some (decodeRepOffset rc .rep2, offCodes, extraBits)
            | _ =>
              match decodeVarint offCodes with
              | none => none
              | some (code, offCodes1) =>
                match readBitsNat code extraBits with
                | none => none
                | some (extra, extraBits1) =>
                  let off := decodeOffsetBits code extra
                  some (decodeRepOffset rc (.literal off), offCodes1, extraBits1)
          match resOff with
          | none => none
          | some ((off, rc'), offCodes', extraBits') =>
            match decodeSeqsStreams rc' n restLits toks offCodes' ext2 extraBits' with
            | none => none
            | some restParsed =>
              some { seqs := ⟨seqLits, off, ml⟩ :: restParsed.seqs
                     tailLiterals := restParsed.tailLiterals }

/-- Deserialize the 4 byte substreams + raw bit-packed `extraBits` back into `HybridChunkParsed`. -/
def decodeHybridStreams (hs : HybridStreams) : Option HybridChunkParsed :=
  decodeSeqsStreams RepCache.init hs.nSeq hs.literals hs.tokens hs.offCodes hs.extLen
    (unpackBits hs.extraBits)

private theorem decodeSeqsStreams_encodeSeqsStreams (rc : RepCache)
    (seqs : List HybridSeq) (tail : List Byte) (pad : List Bool)
    (hpos : ∀ s ∈ seqs, 0 < s.matchOffset) :
    let r := encodeSeqsStreams rc seqs tail
    decodeSeqsStreams rc seqs.length r.literals r.tokens r.offCodes r.extLen
      (r.extraBits ++ pad) = some ⟨seqs, tail⟩ := by
  induction seqs generalizing rc with
  | nil =>
    simp [encodeSeqsStreams, decodeSeqsStreams]
  | cons s rest ih =>
    have hsPos : 0 < s.matchOffset := hpos s (by simp)
    have hrestPos : ∀ s' ∈ rest, 0 < s'.matchOffset := fun s' h' => hpos s' (by simp [h'])
    simp only [List.length_cons, encodeSeqsStreams]
    let ll := s.literals.length
    let ml := s.matchLen
    let llCode := if ll < 7 then ll else 7
    let mlCode := if ml < 7 then ml else 7
    let extLl := if ll < 7 then [] else encodeVarint (ll - 7)
    let extMl := if ml < 7 then [] else encodeVarint (ml - 7)
    let encPair := encodeRepOffset rc s.matchOffset
    let encOff := encPair.1
    let rc' := encPair.2
    have hllCode_le : llCode ≤ 7 := by
      dsimp [llCode]; by_cases h : ll < 7 <;> simp [h] <;> omega
    have hmlCode_le : mlCode ≤ 7 := by
      dsimp [mlCode]; by_cases h : ml < 7 <;> simp [h] <;> omega
    have hrep : decodeRepOffset rc encOff = (s.matchOffset, rc') := by
      have h := decodeRepOffset_encodeRepOffset rc s.matchOffset
      simpa [encPair, encOff, rc'] using h
    have hresLl :
        (if llCode < 7 then some (llCode, extLl ++ extMl ++ (encodeSeqsStreams rc' rest tail).extLen)
         else match decodeVarint (extLl ++ extMl ++ (encodeSeqsStreams rc' rest tail).extLen) with
           | some (v, ext1) => some (7 + v, ext1)
           | none => none) =
        some (ll, extMl ++ (encodeSeqsStreams rc' rest tail).extLen) := by
      by_cases hll : ll < 7
      · simp [llCode, extLl, hll]
      · have hllCode7 : llCode = 7 := by simp [llCode, hll]
        have hextLl : extLl = encodeVarint (ll - 7) := by simp [extLl, hll]
        rw [hllCode7, hextLl, List.append_assoc, decodeVarint_encodeVarint]
        simp; omega
    have hresMl :
        (if mlCode < 7 then some (mlCode, extMl ++ (encodeSeqsStreams rc' rest tail).extLen)
         else match decodeVarint (extMl ++ (encodeSeqsStreams rc' rest tail).extLen) with
           | some (v, ext2) => some (7 + v, ext2)
           | none => none) =
        some (ml, (encodeSeqsStreams rc' rest tail).extLen) := by
      by_cases hml : ml < 7
      · simp [mlCode, extMl, hml]
      · have hmlCode7 : mlCode = 7 := by simp [mlCode, hml]
        have hextMl : extMl = encodeVarint (ml - 7) := by simp [extMl, hml]
        rw [hmlCode7, hextMl, decodeVarint_encodeVarint]
        simp; omega
    have hlits_len : ¬ ((s.literals ++ (encodeSeqsStreams rc' rest tail).literals).length < ll) := by
      simp [ll]
    have hlits_take : (s.literals ++ (encodeSeqsStreams rc' rest tail).literals).take ll = s.literals := by
      simp [ll]
    have hlits_drop : (s.literals ++ (encodeSeqsStreams rc' rest tail).literals).drop ll =
        (encodeSeqsStreams rc' rest tail).literals := by
      simp [ll]
    cases henc : encOff with
    | rep0 =>
      have htok_ll : (llCode * 32 + mlCode * 4 + 0) / 32 = llCode := by omega
      have htok_ml : ((llCode * 32 + mlCode * 4 + 0) / 4) % 8 = mlCode := by omega
      have htok_om : (llCode * 32 + mlCode * 4 + 0) % 4 = 0 := by omega
      rw [henc] at hrep
      change decodeSeqsStreams rc (rest.length + 1)
          (s.literals ++ (encodeSeqsStreams rc' rest tail).literals)
          (⟨llCode * 32 + mlCode * 4 + offModeOf encOff, _⟩ :: (encodeSeqsStreams rc' rest tail).tokens)
          ((match encOff with
              | .rep0 => ([], [])
              | .rep1 => ([], [])
              | .rep2 => ([], [])
              | .literal off => (encodeVarint (encodeOffsetBits off).1, writeBitsNat (encodeOffsetBits off).2 (encodeOffsetBits off).1)).1 ++
            (encodeSeqsStreams rc' rest tail).offCodes)
          (extLl ++ extMl ++ (encodeSeqsStreams rc' rest tail).extLen)
          ((match encOff with
              | .rep0 => ([], [])
              | .rep1 => ([], [])
              | .rep2 => ([], [])
              | .literal off => (encodeVarint (encodeOffsetBits off).1, writeBitsNat (encodeOffsetBits off).2 (encodeOffsetBits off).1)).2 ++
            (encodeSeqsStreams rc' rest tail).extraBits ++ pad) = _
      simp only [henc, offModeOf, decodeSeqsStreams, htok_ll, htok_ml, htok_om, hresLl, hresMl,
        hlits_len, ↓reduceIte, hlits_take, hlits_drop, List.nil_append, hrep]
      rw [ih rc' hrestPos]
    | rep1 =>
      have htok_ll : (llCode * 32 + mlCode * 4 + 1) / 32 = llCode := by omega
      have htok_ml : ((llCode * 32 + mlCode * 4 + 1) / 4) % 8 = mlCode := by omega
      have htok_om : (llCode * 32 + mlCode * 4 + 1) % 4 = 1 := by omega
      rw [henc] at hrep
      change decodeSeqsStreams rc (rest.length + 1)
          (s.literals ++ (encodeSeqsStreams rc' rest tail).literals)
          (⟨llCode * 32 + mlCode * 4 + offModeOf encOff, _⟩ :: (encodeSeqsStreams rc' rest tail).tokens)
          ((match encOff with
              | .rep0 => ([], [])
              | .rep1 => ([], [])
              | .rep2 => ([], [])
              | .literal off => (encodeVarint (encodeOffsetBits off).1, writeBitsNat (encodeOffsetBits off).2 (encodeOffsetBits off).1)).1 ++
            (encodeSeqsStreams rc' rest tail).offCodes)
          (extLl ++ extMl ++ (encodeSeqsStreams rc' rest tail).extLen)
          ((match encOff with
              | .rep0 => ([], [])
              | .rep1 => ([], [])
              | .rep2 => ([], [])
              | .literal off => (encodeVarint (encodeOffsetBits off).1, writeBitsNat (encodeOffsetBits off).2 (encodeOffsetBits off).1)).2 ++
            (encodeSeqsStreams rc' rest tail).extraBits ++ pad) = _
      simp only [henc, offModeOf, decodeSeqsStreams, htok_ll, htok_ml, htok_om, hresLl, hresMl,
        hlits_len, ↓reduceIte, hlits_take, hlits_drop, List.nil_append, hrep]
      rw [ih rc' hrestPos]
    | rep2 =>
      have htok_ll : (llCode * 32 + mlCode * 4 + 2) / 32 = llCode := by omega
      have htok_ml : ((llCode * 32 + mlCode * 4 + 2) / 4) % 8 = mlCode := by omega
      have htok_om : (llCode * 32 + mlCode * 4 + 2) % 4 = 2 := by omega
      rw [henc] at hrep
      change decodeSeqsStreams rc (rest.length + 1)
          (s.literals ++ (encodeSeqsStreams rc' rest tail).literals)
          (⟨llCode * 32 + mlCode * 4 + offModeOf encOff, _⟩ :: (encodeSeqsStreams rc' rest tail).tokens)
          ((match encOff with
              | .rep0 => ([], [])
              | .rep1 => ([], [])
              | .rep2 => ([], [])
              | .literal off => (encodeVarint (encodeOffsetBits off).1, writeBitsNat (encodeOffsetBits off).2 (encodeOffsetBits off).1)).1 ++
            (encodeSeqsStreams rc' rest tail).offCodes)
          (extLl ++ extMl ++ (encodeSeqsStreams rc' rest tail).extLen)
          ((match encOff with
              | .rep0 => ([], [])
              | .rep1 => ([], [])
              | .rep2 => ([], [])
              | .literal off => (encodeVarint (encodeOffsetBits off).1, writeBitsNat (encodeOffsetBits off).2 (encodeOffsetBits off).1)).2 ++
            (encodeSeqsStreams rc' rest tail).extraBits ++ pad) = _
      simp only [henc, offModeOf, decodeSeqsStreams, htok_ll, htok_ml, htok_om, hresLl, hresMl,
        hlits_len, ↓reduceIte, hlits_take, hlits_drop, List.nil_append, hrep]
      rw [ih rc' hrestPos]
    | literal off =>
      have htok_ll : (llCode * 32 + mlCode * 4 + 3) / 32 = llCode := by omega
      have htok_ml : ((llCode * 32 + mlCode * 4 + 3) / 4) % 8 = mlCode := by omega
      have htok_om : (llCode * 32 + mlCode * 4 + 3) % 4 = 3 := by omega
      rw [henc] at hrep
      have hoff_eq : off = s.matchOffset := by
        simp [decodeRepOffset] at hrep
        exact hrep.1
      have hoff_pos : 0 < off := hoff_eq ▸ hsPos
      have hbits := decodeOffsetBits_encodeOffsetBits off hoff_pos
      rcases hbits with ⟨hdecOff, hextraLt⟩
      change decodeSeqsStreams rc (rest.length + 1)
          (s.literals ++ (encodeSeqsStreams rc' rest tail).literals)
          (⟨llCode * 32 + mlCode * 4 + offModeOf encOff, _⟩ :: (encodeSeqsStreams rc' rest tail).tokens)
          ((match encOff with
              | .rep0 => ([], [])
              | .rep1 => ([], [])
              | .rep2 => ([], [])
              | .literal off => (encodeVarint (encodeOffsetBits off).1, writeBitsNat (encodeOffsetBits off).2 (encodeOffsetBits off).1)).1 ++
            (encodeSeqsStreams rc' rest tail).offCodes)
          (extLl ++ extMl ++ (encodeSeqsStreams rc' rest tail).extLen)
          ((match encOff with
              | .rep0 => ([], [])
              | .rep1 => ([], [])
              | .rep2 => ([], [])
              | .literal off => (encodeVarint (encodeOffsetBits off).1, writeBitsNat (encodeOffsetBits off).2 (encodeOffsetBits off).1)).2 ++
            (encodeSeqsStreams rc' rest tail).extraBits ++ pad) = _
      simp only [henc, offModeOf, decodeSeqsStreams, htok_ll, htok_ml, htok_om, hresLl, hresMl,
        hlits_len, ↓reduceIte, hlits_take, hlits_drop]
      rw [decodeVarint_encodeVarint]
      simp only [List.append_assoc, encodeOffsetBits]
      rw [readBitsNat_writeBitsNat _ _ hextraLt]
      simp only [hdecOff, hrep]
      rw [ih rc' hrestPos]

/-- **4-Substream + Raw Extra-Bits Serialization Round-Trip Theorem**:
    Encoding any positive-offset `HybridChunkParsed` into the 4 byte substreams +
    raw bit-packed `extraBits` and decoding recovers `some p` identically. -/
theorem decodeHybridStreams_encodeHybridStreams (p : HybridChunkParsed)
    (hpos : ∀ s ∈ p.seqs, 0 < s.matchOffset) :
    decodeHybridStreams (encodeHybridStreams p) = some p := by
  unfold decodeHybridStreams encodeHybridStreams
  dsimp only
  rcases unpackBits_packBits (encodeSeqsStreams RepCache.init p.seqs p.tailLiterals).extraBits
    with ⟨pad, hpad⟩
  rw [hpad]
  exact decodeSeqsStreams_encodeSeqsStreams RepCache.init p.seqs p.tailLiterals pad hpos

/-! ### 4. Substream Compression & 3-Mode Adaptive Chunk Codec -/

/-- Substream compression mode matching `SUBSTREAM_RAW = 0` / `SUBSTREAM_NEURAL = 1`. -/
inductive SubstreamMode where
  | raw
  | neural
  deriving Repr, DecidableEq

/-- Compressed substream: either raw bytes or a `TieredFrame` from `Lpgz/InterleavedRans.lean`. -/
inductive CompressedSubstream where
  | raw (data : List Byte)
  | neural (frame : TieredFrame)
  deriving Repr, DecidableEq

/-- Compress a substream in either `raw` or `neural` (`compressTieredFrame`) mode. -/
def compressSubstream (tierModel : Nat → Causal4Model) (mode : SubstreamMode)
    (tier B : Nat) (data : List Byte) : CompressedSubstream :=
  match mode with
  | .raw    => .raw data
  | .neural => .neural (compressTieredFrame tierModel tier B data)

/-- Decompress a `CompressedSubstream`. -/
def decompressSubstream (tierModel : Nat → Causal4Model) :
    CompressedSubstream → Option (List Byte)
  | .raw data  => some data
  | .neural fr => decompressTieredFrame tierModel fr

/-- **Substream Round-Trip Completeness Theorem** (both `raw` and `neural` modes). -/
theorem decompressSubstream_compressSubstream (tierModel : Nat → Causal4Model)
    (mode : SubstreamMode) (tier B : Nat) (hB : B > 0) (data : List Byte) :
    decompressSubstream tierModel (compressSubstream tierModel mode tier B data) = some data := by
  cases mode with
  | raw => rfl
  | neural => exact decompressTieredFrame_compressTieredFrame tierModel tier B data hB

/-- 3-mode adaptive chunk kind matching `CHUNK_KIND_RAW / NEURAL / HYBRID` in `hybrid.rs`. -/
inductive ChunkMode where
  | raw
  | neural
  | hybrid
  deriving Repr, DecidableEq

/-- Compressed payload of a `HYBRID` chunk: 4 independently compressed substreams
    (`literals`, `tokens`, `offCodes`, `extLen`) + raw bit-packed `extraBits`. -/
structure CompressedHybridPayload where
  nSeq      : Nat
  literals  : CompressedSubstream
  tokens    : CompressedSubstream
  offCodes  : CompressedSubstream
  extLen    : CompressedSubstream
  extraBits : List Byte
  deriving Repr, DecidableEq

/-- 3-mode compressed chunk (`RAW`, `NEURAL`, or `HYBRID`). -/
inductive CompressedHybridChunk where
  | raw (data : List Byte)
  | neural (frame : TieredFrame)
  | hybrid (payload : CompressedHybridPayload)
  deriving Repr, DecidableEq

/-- Adaptive substream mode policy (matching `encode_substream` in `hybrid.rs`:
    substreams `< 64` bytes are stored raw; larger substreams use neural compression). -/
def adaptiveSubstreamMode (data : List Byte) : SubstreamMode :=
  if data.length < 64 then .raw else .neural

/-- Adaptive 3-mode chunk policy (matching `compress_chunk` in `hybrid.rs`):
    tiny chunks `< 256` bytes or sparse-match chunks fall back to `neural`,
    otherwise `hybrid` LZ77 + 4 neural substreams + raw extra bits. -/
def adaptiveChunkMode (chunk : List Byte) (p : HybridChunkParsed) : ChunkMode :=
  if chunk.length < 256 then
    .neural
  else
    let litLen := (p.seqs.map (fun s => s.literals.length)).sum + p.tailLiterals.length
    let matched := chunk.length - litLen
    if matched * 100 < chunk.length * 12 then
      .neural
    else
      .hybrid

/-- Compress a single chunk in the specified `ChunkMode` (`raw`, `neural`, or `hybrid`),
    compressing the 4 `HYBRID` substreams via `subMode` + `compressTieredFrame`. -/
def compressHybridChunk (tierModel : Nat → Causal4Model) (mode : ChunkMode)
    (subMode : List Byte → SubstreamMode) (parser : List Byte → HybridChunkParsed)
    (tier B : Nat) (chunk : List Byte) : CompressedHybridChunk :=
  match mode with
  | .raw    => .raw chunk
  | .neural => .neural (compressTieredFrame tierModel tier B chunk)
  | .hybrid =>
    let hs := encodeHybridStreams (parser chunk)
    .hybrid
      { nSeq      := hs.nSeq
        literals  := compressSubstream tierModel (subMode hs.literals) tier B hs.literals
        tokens    := compressSubstream tierModel (subMode hs.tokens) tier B hs.tokens
        offCodes  := compressSubstream tierModel (subMode hs.offCodes) tier B hs.offCodes
        extLen    := compressSubstream tierModel (subMode hs.extLen) tier B hs.extLen
        extraBits := hs.extraBits }

/-- Decompress a 3-mode `CompressedHybridChunk` (`RAW`, `NEURAL`, or `HYBRID`). -/
def decompressHybridChunk (tierModel : Nat → Causal4Model) :
    CompressedHybridChunk → Option (List Byte)
  | .raw data  => some data
  | .neural fr => decompressTieredFrame tierModel fr
  | .hybrid pay =>
    match decompressSubstream tierModel pay.literals,
          decompressSubstream tierModel pay.tokens,
          decompressSubstream tierModel pay.offCodes,
          decompressSubstream tierModel pay.extLen with
    | some lits, some toks, some offs, some exts =>
      let hs : HybridStreams :=
        { nSeq      := pay.nSeq
          literals  := lits
          tokens    := toks
          offCodes  := offs
          extLen    := exts
          extraBits := pay.extraBits }
      match decodeHybridStreams hs with
      | some parsed => reconstructChunk parsed
      | none => none
    | _, _, _, _ => none

/-- **3-Mode Adaptive Chunk Completeness Theorem**:
    For EVERY `ChunkMode` (`raw`, `neural`, `hybrid`), EVERY substream mode selector,
    EVERY block size `B > 0`, and EVERY valid chunk parse `ValidParse chunk (parser chunk)`,
    `decompressHybridChunk` exactly inverts `compressHybridChunk`. -/
theorem decompressHybridChunk_compressHybridChunk (tierModel : Nat → Causal4Model)
    (mode : ChunkMode) (subMode : List Byte → SubstreamMode)
    (parser : List Byte → HybridChunkParsed) (tier B : Nat) (hB : B > 0)
    (chunk : List Byte) (hv : ValidParse chunk (parser chunk)) :
    decompressHybridChunk tierModel
      (compressHybridChunk tierModel mode subMode parser tier B chunk) = some chunk := by
  cases mode with
  | raw => rfl
  | neural => exact decompressTieredFrame_compressTieredFrame tierModel tier B chunk hB
  | hybrid =>
    unfold compressHybridChunk decompressHybridChunk
    dsimp only
    rw [decompressSubstream_compressSubstream tierModel _ tier B hB]
    rw [decompressSubstream_compressSubstream tierModel _ tier B hB]
    rw [decompressSubstream_compressSubstream tierModel _ tier B hB]
    rw [decompressSubstream_compressSubstream tierModel _ tier B hB]
    dsimp only
    have hpos := validParse_pos_offsets chunk (parser chunk) hv
    rw [decodeHybridStreams_encodeHybridStreams (parser chunk) hpos]
    exact reconstructChunk_valid chunk (parser chunk) hv

/-! ### 5. Full `LPZF v2` Multi-Chunk (5 MiB) End-to-End Platform Completeness -/

/-- Formal model of a multi-chunk `LPZF v2` hybrid frame:
    - `version`    : frame version (`LPZF_VERSION_HYBRID = 2`)
    - `tier`       : neural architecture tier
    - `origSize`   : original uncompressed byte length
    - `windowSize` : 5 MiB sliding-window chunk size (`HYBRID_WINDOW_SIZE`)
    - `chunks`     : independently compressed 3-mode chunks (`RAW` / `NEURAL` / `HYBRID`). -/
structure CompressedLPZFv2Frame where
  version    : Nat
  tier       : Nat
  origSize   : Nat
  windowSize : Nat
  chunks     : List CompressedHybridChunk
  deriving Repr, DecidableEq

/-- Compress any finite byte sequence `bs : List Byte` into an `LPZF v2` multi-chunk
    frame partitioned into independent `HYBRID_WINDOW_SIZE` (5 MiB) chunks. -/
def compressLPZFv2 (tierModel : Nat → Causal4Model) (parser : List Byte → HybridChunkParsed)
    (tier B : Nat) (bs : List Byte) : CompressedLPZFv2Frame :=
  let chunks := chunkList HYBRID_WINDOW_SIZE (by decide) bs
  { version    := LPZF_VERSION_HYBRID
    tier       := tier
    origSize   := bs.length
    windowSize := HYBRID_WINDOW_SIZE
    chunks     := chunks.map fun c =>
      compressHybridChunk tierModel (adaptiveChunkMode c (parser c))
        adaptiveSubstreamMode parser tier B c }

/-- Decompress a list of independent 3-mode hybrid chunks. -/
def decompressHybridChunkList (tierModel : Nat → Causal4Model) :
    List CompressedHybridChunk → Option (List (List Byte))
  | [] => some []
  | c :: rest =>
    match decompressHybridChunk tierModel c, decompressHybridChunkList tierModel rest with
    | some bs, some restBs => some (bs :: restBs)
    | _, _ => none

/-- Decompress an `LPZF v2` multi-chunk frame, verifying frame version, positive window size,
    per-chunk 3-mode decompression, and exact original length match. -/
def decompressLPZFv2 (tierModel : Nat → Causal4Model) (fr : CompressedLPZFv2Frame) :
    Option (List Byte) :=
  if fr.version == LPZF_VERSION_HYBRID && 0 < fr.windowSize then
    match decompressHybridChunkList tierModel fr.chunks with
    | none => none
    | some bss =>
      let out := bss.flatten
      if out.length == fr.origSize then some out else none
  else
    none

private theorem decompressHybridChunkList_map (tierModel : Nat → Causal4Model)
    (parser : List Byte → HybridChunkParsed) (tier B : Nat) (hB : B > 0)
    (hparser : ∀ c, ValidParse c (parser c)) (cs : List (List Byte)) :
    decompressHybridChunkList tierModel
      (cs.map fun c => compressHybridChunk tierModel (adaptiveChunkMode c (parser c))
        adaptiveSubstreamMode parser tier B c) = some cs := by
  induction cs with
  | nil => rfl
  | cons c rest ih =>
    simp only [List.map_cons, decompressHybridChunkList]
    rw [decompressHybridChunk_compressHybridChunk tierModel _ _ parser tier B hB c (hparser c)]
    rw [ih]

/-- **LPZF v2 Multi-Chunk End-to-End Completeness Theorem**:
    For EVERY tier family `tierModel`, EVERY valid LZ77 match-finder `parser`,
    EVERY neural tier `tier`, EVERY neural block size `B > 0`, and EVERY finite
    byte sequence `bs : List Byte`,
    `decompressLPZFv2 tierModel (compressLPZFv2 tierModel parser tier B bs) = some bs`. -/
theorem decompressLPZFv2_compressLPZFv2 (tierModel : Nat → Causal4Model)
    (parser : List Byte → HybridChunkParsed) (tier B : Nat) (bs : List Byte)
    (hB : B > 0) (hparser : ∀ c, ValidParse c (parser c)) :
    decompressLPZFv2 tierModel (compressLPZFv2 tierModel parser tier B bs) = some bs := by
  unfold decompressLPZFv2 compressLPZFv2
  dsimp only
  have hcond : (LPZF_VERSION_HYBRID == LPZF_VERSION_HYBRID &&
      decide (0 < HYBRID_WINDOW_SIZE)) = true := by decide
  simp only [hcond, ↓reduceIte]
  rw [decompressHybridChunkList_map tierModel parser tier B hB hparser]
  dsimp only
  rw [chunkList_flatten]
  simp

/-- **LPZF v2 Injectivity / Unique Decodability**:
    Distinct byte sequences always produce distinct `LPZF v2` hybrid frames. -/
theorem compressLPZFv2_injective (tierModel : Nat → Causal4Model)
    (parser : List Byte → HybridChunkParsed) (tier B : Nat)
    (hB : B > 0) (hparser : ∀ c, ValidParse c (parser c)) (a b : List Byte)
    (h : compressLPZFv2 tierModel parser tier B a = compressLPZFv2 tierModel parser tier B b) :
    a = b := by
  have ha := decompressLPZFv2_compressLPZFv2 tierModel parser tier B a hB hparser
  have hb := decompressLPZFv2_compressLPZFv2 tierModel parser tier B b hB hparser
  rw [h] at ha
  rw [ha] at hb
  exact Option.some.inj hb

/-- **Full Platform Completeness Theorem (`LPZF v1` Pure Neural + `LPZF v2` Hybrid 5 MiB)**:
    For ANY pluggable neural backbone family `backbones : Nat → NeuralBackboneSpec`,
    ANY fast-weight layer family `fastWeights : Nat → FastWeightLayerSpec`,
    ANY valid LZ77 parser `parser`, ANY tier `tier`, and ANY block size `B > 0`:
    1. `LPZF v1` (pure 4-way interleaved neural frame under `neonFWSLMv2`) is complete,
       injective, state-valid, and Kraft-valid (`IsCompleteCodecV2`).
    2. `LPZF v1` level-adaptive `TieredFrame` is complete and injective.
    3. `LPZF v2` (5 MiB sliding-window LZ77 + 3-slot MRU repeat-offset cache +
       overlapping RLE copy + 4 neural substreams + raw bit-packed extra bits +
       3-mode `RAW`/`NEURAL`/`HYBRID` adaptive chunks) is complete and injective. -/
theorem full_platform_completeness
    (backbones : Nat → NeuralBackboneSpec)
    (fastWeights : Nat → FastWeightLayerSpec)
    (parser : List Byte → HybridChunkParsed)
    (tier B : Nat) (hB : B > 0)
    (hparser : ∀ c, ValidParse c (parser c)) :
    let tierModel : Nat → Causal4Model := fun t => neonFWSLMv2 (backbones t) (fastWeights t)
    IsCompleteCodecV2 (tierModel tier) B hB ∧
    (∀ bs : List Byte,
      decompressTieredFrame tierModel (compressTieredFrame tierModel tier B bs) = some bs) ∧
    (∀ a b : List Byte,
      compressTieredFrame tierModel tier B a = compressTieredFrame tierModel tier B b → a = b) ∧
    (∀ bs : List Byte,
      decompressLPZFv2 tierModel (compressLPZFv2 tierModel parser tier B bs) = some bs) ∧
    (∀ a b : List Byte,
      compressLPZFv2 tierModel parser tier B a = compressLPZFv2 tierModel parser tier B b →
      a = b) :=
  ⟨neonfw_slm_v2_universal (backbones tier) (fastWeights tier) B hB,
   fun bs => decompressTieredFrame_compressTieredFrame _ tier B bs hB,
   compressTieredFrame_injective _ tier B hB,
   fun bs => decompressLPZFv2_compressLPZFv2 _ parser tier B bs hB hparser,
   compressLPZFv2_injective _ parser tier B hB hparser⟩

end Lpgz
