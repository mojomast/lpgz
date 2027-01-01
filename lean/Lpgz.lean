/-
  Lpgz.lean — Root module for the formal completeness proof of the
  LPGZ / NeonFW-SLM neural compression algorithm.
-/

import Lpgz.Basic
import Lpgz.PMF
import Lpgz.NeuralModel
import Lpgz.Rans
import Lpgz.Completeness
import Lpgz.InterleavedRans
import Lpgz.Hybrid

-- Axiom audit: verify zero `sorryAx` and zero custom axioms
#print axioms Lpgz.softmaxQuantize
#print axioms Lpgz.PositivePMF.findSymbol_unique
#print axioms Lpgz.decodeSymbol_encodeSymbol
#print axioms Lpgz.decodeStream_encodeStream
#print axioms Lpgz.causal_lockstep_invariance
#print axioms Lpgz.decompress_compress
#print axioms Lpgz.compress_injective
#print axioms Lpgz.lpgz_complete_compression
#print axioms Lpgz.neonfw_slm_complete_compression
#print axioms Lpgz.join4_split4
#print axioms Lpgz.split4_join4
#print axioms Lpgz.causal4_lockstep_invariance
#print axioms Lpgz.decompressBlock4_compressBlock4
#print axioms Lpgz.compressBlock4_injective
#print axioms Lpgz.decompressFrame_compressFrame
#print axioms Lpgz.compressFrame_injective
#print axioms Lpgz.decompressLPZF_compressLPZF
#print axioms Lpgz.neonfw_slm_v2_universal
#print axioms Lpgz.dropin_backbone_universality
#print axioms Lpgz.cached_model_equiv
#print axioms Lpgz.decompressTieredFrame_compressTieredFrame
#print axioms Lpgz.compressTieredFrame_injective
#print axioms Lpgz.copyMatch_exact
#print axioms Lpgz.decodeRepOffset_encodeRepOffset
#print axioms Lpgz.encodeRepOffset_decodeRepOffset
#print axioms Lpgz.decodeOffsetBits_encodeOffsetBits
#print axioms Lpgz.decodeVarint_encodeVarint
#print axioms Lpgz.readBitsNat_writeBitsNat
#print axioms Lpgz.unpackBits_packBits
#print axioms Lpgz.reconstructChunk_valid
#print axioms Lpgz.literalOnlyParse_valid
#print axioms Lpgz.decodeHybridStreams_encodeHybridStreams
#print axioms Lpgz.decompressSubstream_compressSubstream
#print axioms Lpgz.decompressHybridChunk_compressHybridChunk
#print axioms Lpgz.decompressLPZFv2_compressLPZFv2
#print axioms Lpgz.compressLPZFv2_injective
#print axioms Lpgz.full_platform_completeness
