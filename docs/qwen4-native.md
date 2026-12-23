# Qwen4 native CPU implementation (acceptance in progress)

This branch implements qwen4exp on StellaLink's own execution path. There is no
third-party inference library or submodule. Existing model execution is unchanged.

## Scope
- Bounded GGUF v2/v3 index, complete tensor shapes and required tensor checks.
- Text-only trunk with native low-rank HC, Gated DeltaNet (sigmoid output gate),
  compressed QSA indexer/pool/tail selection, lazy PLE row lookup and dilated
  history convolution, shared/routed experts and final HC projection.
- Reuses the existing quantization formats, Math/Pool/NEON/I8MM, ExpertCache,
  sampling and cancellation. PLE integer metadata never passes through float.
- Native byte-rank tokenizer plus official-format Unicode pre-segmentation.
- CPU only for now. MTP auxiliary layers are identified and not executed.
  GPU, vision, recurrent snapshots and disk-backed QSA/KV are not claimed.
- PLE is read directly from the original read-only mapping. It is not copied
  into a resident 20B-parameter float table. Expert caches remain budgeted.
- Every request clears all recurrent/PLE/QSA history and recomputes the supplied
  messages. No unsafe prefix rewind. Initial working-set admission is an estimate,
  not an operating-system hard RSS cap for reclaimable mmap pages.

## Evidence so far (not final acceptance)
The exact 22,346,076,256-byte downloaded IQ1_M file passes native full layout
checks: 40 trunk layers plus one MTP auxiliary layer, PLE table 160,003,584 rows.
The CPU graph and JNI APK compile. Fixed token fixtures for one token, batch
extension, two continuations, and reset + a 17-token chat match the reference
in all five greedy predictions. PLE lookup values are bit-identical. Detailed
40-layer activations and full vocabulary logits are compared, not only text.
Observed full-logit relative L2 differences grew from 4.07% (single) to 12.69%
(chat) with cosine .999396 to .992003. Their source is still being isolated;
matching greedy output does NOT establish numerical acceptance.

Pending release gates: isolate quantized kernel differences, long-context QSA
selection, chunk/state invariance, real JSON/SSE tool round trips, cancellation,
old-model regressions, and measured phone memory/latency. Do not release this
as completed Qwen4 support until those gates are recorded as passed.

## Developer probe
Build `stella-q4-native` with STELLA_PHONE_TOOLS=ON using the existing Android NDK.
It takes a read-only model path, token-ID fixture, and optional activation output
directory; the optional final `reference` argument uses the existing unquantized
activation FP32 matrix path. The diagnostic does not load or delegate to another
engine. Model weights and generated diagnostics are not source artifacts.
