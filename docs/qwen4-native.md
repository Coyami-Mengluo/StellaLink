# Qwen4 self-developed CPU text path

This implementation executes `qwen4exp` on StellaLink's own CPU graph. There is
no third-party inference runtime, bundled inference library, or submodule. Existing
model paths remain unchanged. Fixed upstream code is a development-time oracle
and format reference, not a production dependency.

## Scope and limits

- Bounded GGUF v2/v3 index; complete required tensor shapes, precision and file
  range checks, including integer-safe PLE metadata.
- Native low-rank HC, Gated DeltaNet with sigmoid output gate, compressed QSA
  pool/top-k/tail selection, lazy PLE row lookup and dilated convolution, shared
  and routed experts, and final HC projection.
- Reuses existing Math/Pool/NEON/DotProd/I8MM, ExpertCache, sampling and cancellation.
- Native byte-rank tokenizer plus official Unicode pre-segmentation and control
  token boundaries. See [tokenizer tests](qwen4-tokenizer.md).
- **CPU only, with RAM or RAM + storage KV/QSA.** GPU, vision/audio and MTP
  speculative decoding are not implemented. MTP-only files are not complete models.
- As of 0.7.2, a request can extend an exact, intact, strictly shorter processed
  prefix. Equal, shorter or differing prefixes clear recurrent, PLE and QSA
  state and recompute. No unsafe prefix rewind or recurrent snapshots. Changing
  an Agent's leading tool definition/choice can invalidate the entire prefix.
- PLE is accessed in the original read-only mapping, not expanded into a resident
  float table. Expert caches remain budgeted. Admission is a working-set estimate,
  not an OS-enforced hard RSS cap on reclaimable mmap pages.

## Exact real model and device

Qwen4-35B-A3B-UD-IQ1_M.gguf, from the Unsloth Qwen4-35B-A3B-GGUF distribution,
**22,346,076,256 bytes**, merged into one file by the application's download path.
The native index validates 40 text trunk layers plus one auxiliary MTP layer and
160,003,584 PLE table rows. The test does not claim every Qwen4 size/quantization
or the maximum advertised context works.

Tests used the attached Xiaomi 2608BPX34C phone (Android 17), CPU 4 threads,
context 4096; standalone probes use a 512 MiB expert cache. Separate API tests
use 256 MiB. The formal app and original model were not replaced or modified by
these probes.

## Independent mathematical validation

`tools/qwen4_tiny_oracle.py` generates a deterministic synthetic F32 GGUF and a
pure NumPy float64 reference. It does not import Stella/GGML inference code.
The reference contains all native graph components (HC/GDN/PLE/MoE/QSA), rounds
only at declared F32 weights and F16 caches, and exercises EOS history, dilation,
sparse top-k beyond the budget, incomplete tails, batch/chunk/single-token input,
and state reset.

Real ARM64 results: **133/133 full tensors**, **19/19 greedy logits**, and **5/5
prefix/chunk/reset invariants** passed. Worst relative L2 error 1.9762889e-5,
worst absolute error 2.6464462e-5. Whole vs chunked/one-token final-logit relative
errors are 3.80e-7/3.48e-7. Reset then repeat is bit-identical. The comparator
rejects missing, duplicate, truncated, or unexpected shapes rather than silently
skipping them.

The GGUF layout program separately passes **23/23** valid/malformed cases,
including tensor overlap, overflow, truncation, transposed convolution, grouped
HC gamma, PLE ranges, nondefault unsupported scales and inconsistent QSA pools.

## Actual quantized file comparisons

Five short fixtures (single token, batch extension, two continuations, reset +
17-token chat) match all five greedy predictions from pinned upstream
`962e7fd9a5a23501c02f6e3f36b02622f70566a3`. Embedding and PLE lookup rows are
bit-identical. Full vocabulary logits are not bit-identical: relative L2 ranges
from 4.07% to 12.69% (cosine .999396 to .992003). These differences must not be
hidden by reporting only matching text.

The first HC discrepancy was isolated with 4,227,072 actual weight coefficients:
Stella and upstream dequantization are elementwise equal. Independent double
matmuls agree exactly; Stella FP32-activation HC output relative error is
1.53e-7. Upstream's Q8_0 / Q8_K activation quantization reproduces its original
HC result exactly, whereas Stella uses its existing 32-value activation scheme.
This establishes that first discrepancy's source, not a claim that all later
quantized logits must agree. The independent F32 full-graph test above verifies
mathematical semantics without conflating different activation quantizers.

### Real-model chunk and kernel checks

The same 17-token prompt was evaluated as a batch (16+1), one token at a time,
and after reset. Fast-path reset/repeat is bit-identical; both chunk layouts
choose token 3793 (`OK`), but full-logit relative L2 differs by **13.75%**
(cosine .991304). This batch sensitivity is recorded rather than hidden.

With the *same actual quantized weights* and the native FP32-activation matrix
path, that chunk difference falls to **1.81876e-5** (cosine .999999999835,
max absolute .00023365), and reset/repeat remains bit-identical. A separate
actual-weight kernel probe compares batched I8MM to the same input evaluated
one token at a time through DotProd: **164/164 matrix comparisons are
bit-identical** across five representative layers and batches 2/3/5/16.
This rules out an obvious packed-kernel layout error and supports sensitivity
to repeated rounding/activation quantization and discrete expert decisions,
not a guarantee that every quantized batch produces the same distribution.
Stella retains its normal fast kernels; it does not switch users silently to a
slower FP32 path solely to force agreement with a different engine.

## Long-context sparse attention

The actual file was evaluated through 2048 prefix tokens followed by five tokens,
so the 2048-token QSA budget really becomes sparse (513 complete pools).
Independent NumPy recomputation from the native Q and pooled K gives relative
score errors below 5.71e-8. Both sparse selected sets match exactly, retain the
unfinished tail and contain no future/duplicate positions. This is not a claim
of maximum-context coverage.

Pinned upstream's long run also completed. Four of five selected QSA token
sets are identical; the other overlaps 2044/2048 (99.805%). At that query the
native minimum-scoring pool is 422 and the reference minimum is 447; both select
correctly for their own independently recomputed Q/K scores. Last-query sets
are identical, excluding pool 218 and retaining token 2052. Full vocabulary
logits differ by 4.0545% relative L2 (cosine .999183, max absolute .37313),
with top-10 overlap 9/10. Greedy tokens **differ**: reference 279 (16.33024)
then 11 (16.24194); native 11 (16.26536) then 279 (16.19970). The narrow
margins and quantization-sensitive sparse decisions mean this is not numerical
identity or a guarantee of identical generated text.

Native timings: 2048 prefill tokens in 228.565 s, last five in 1.011 s;
peak RSS 2,293,500 KiB (2.19 GiB). Android thermal status remained 0 at sampled
checks. This single diagnostic includes trace output and is not a benchmark
comparison with other engines or a guarantee of sustained phone performance.

## Native hybrid storage

The memory + storage path uses the same native `KvStore`, not an external
inference engine or a file-shaped placeholder. Full-attention FP16 K/V and the
already-FP16-rounded QSA pooled keys are stored in one anonymous private file.
The GDN matrices, PLE histories, incomplete-pool accumulation and small working
buffers stay in RAM. Moving a pool key from FP32 containing an exact half value
to its half representation introduces no new numerical quantization.

Indexes are read in at most 256-pool tiles. Selected KV rows are sorted and
coalesced into contiguous reads; I/O checks cancellation at each 1 MiB boundary.
RAM uses direct views for contiguous selections. Buffers have pre-reserved
upper bounds and are reused. In storage mode, within a single layer/batch only,
a selection that preserves all previous rows and appends the current token
reuses the bounded FP16 tile. Any changed top-k/pool membership rereads the
selection. This is not an all-context RAM cache and is invalidated at every
layer/batch boundary. Storage is sparse and grows with written rows;
a logical file end near the configured capacity does not mean all its holes
consume disk blocks.

The 25-field Qwen4 inspection result appends KV bytes/token, index bytes/full
pool, uniform pool size and bounded workspace bytes. Conservative native/Kotlin
admission is the same:

```text
store = kv_bytes_per_token * context
      + index_bytes_per_pool * floor(context / pool_size)
dynamic_RAM = 32 * context + 8 * floor(context / pool_size)
base = shared + fixed_state + 8 * largest_expert + 384 MiB
     + workspace + dynamic_RAM + (RAM_mode ? store : 0)
```

Explicit RAM and storage modes never silently change into each other. AUTO
selects RAM when its full admission budget fits, otherwise eligible storage;
fixed GDN/PLE state, bounded I/O tiles and generation metadata remain in RAM.
The selected execution mode is exposed by the native backend string.

The expert cache is added separately. Dynamic RAM includes context-scaled prefix,
input/latency-vector capacity and QSA selection metadata. Storage capacity is
checked with overflow-safe arithmetic, capped at 4 TiB and requires 512 MiB free
space beyond that capacity. Only empty, unlinked, same-owner, read/write regular
file descriptors are accepted. Model files and named files are rejected before
any write. This is an admission estimate, not a bound on the OS page cache or
unrelated application UI allocations.

Cancellation and failed inference discard the partially written state instead
of resuming it. Reset truncates file size/allocated blocks to zero; closing the
session releases its owned duplicate descriptor. Read/write failures become
normal errors, not SIGBUS from a writable mapping. Runtime state is not designed
for persistence after process exit.

Device storage tests: **10/10** groups passed, covering RAM/disk bit equality,
actual allocated blocks, repeated reset, range/overflow/descriptor ownership,
truncated reads, cancellation between I/O tiles, bounded EFBIG fault injection
and duplicate-FD lifetime. No test fills the device to simulate ENOSPC.
Tiny independent-NumPy comparison passes **133/133** tensors, **19/19** greedy
and **5/5** chunk/reset invariants in both modes; all **1917** native trace files
are byte-identical between RAM and storage, including the bounded batch-tile
optimization. The actual-model long-run comparison below uses the same fixed
token IDs and chunking, rather than comparing different generated histories.

### Actual-model hybrid results

The same **2053 fixed input tokens** (2048 prefill + five more) were evaluated
in RAM, initial storage, and bounded-tile storage modes. All **140 trace files**
(16,023,204 bytes per run), including QSA selected rows/scores, layer outputs
and full vocabulary logits, are byte-identical across the three runs. Prefill
chooses token 279; the continuation chooses token 11. After cancellation, a fresh
17-token request returns token 3793 (`OK`) with the same full logits as RAM.

At 2053 tokens, storage reports **43,358,720 bytes written**, **43,544,576 bytes
actually allocated** (85,048 filesystem blocks), within a logical 4096-token
capacity of 86,507,520 bytes. Reset and cancellation both leave file length,
allocated blocks and reported KV storage bytes at zero. A diagnostic `fsync`
and `/proc` write counters independently verified nonempty file I/O; production
does not force an `fsync` after every generation step.

The bounded-tile change reduces measured KV/index reads from **43,191,715,072**
to **2,790,497,536 bytes** (93.54% fewer), and read calls from 61,995 to 4,257.
These are cache-layer counters, not total model-file reads.

| Single diagnostic run | 2048-token prefill | Peak process RSS |
| --- | ---: | ---: |
| RAM | 215.641 s | 2,294,296 KiB |
| Initial storage | 280.841 s | 2,283,860 KiB |
| Bounded-tile storage | 275.969 s | 2,293,072 KiB |

This is a correctness/I/O comparison, **not a repeatable performance benchmark**.
Storage remains slower in this sample and the RSS reduction is negligible at
this short history. Model mappings, allocator state and reclaimable filesystem
page cache dominate; storage mode is not a promise to reduce total system memory
or improve token speed. No peak-memory claim is extrapolated to longer inputs.

An additional independent **131072-context capacity** smoke test loads the same
model and evaluates only 17 tokens, returning `OK`. Logical capacity is
2,768,240,640 bytes, with 573,440 bytes actually allocated. This checks large
sparse offsets and a short real write/read, **not a 131072-token prompt or its
speed/quality**. It does not change the user's formal app settings. Probe-owned
phone executables, traces, synthetic weights and token fixtures were removed
after evidence collection; the original downloaded GGUF was retained unchanged.

## Developer reproduction

Build with `STELLA_PHONE_TOOLS=ON` and the existing Android NDK. These executables
are developer-only; generated weights, oracle libraries and traces do not ship.

```text
python tools/qwen4_tiny_oracle.py generate <fixture-dir>
stella-q4-layout-tests
stella-q4-storage-tests
stella-q4-kernels <actual-model.gguf>
stella-q4-native <tiny-qwen4.gguf> @<tokens.txt> <trace-dir>
python tools/qwen4_tiny_oracle.py compare <fixture-dir> <trace-dir>
```

`stella-q4-native` accepts a read-only real model and fixed token IDs as well.
The optional `reference` flag chooses the existing FP32 activation matrix path;
`disk` creates an anonymous scratch file and reports real I/O and allocated
blocks. `context=N` and `cache=N` change only the independent probe. Trace
generation always executes the same native graph.

LAN JSON/SSE tool round trips, client disconnect/cancellation, credential
rotation and old-model regressions are recorded separately in [phone tests](phone.md)
and [LAN protocol](lan.md). Publishing remains gated on those integration checks.

## Release dependency verification (0.7.1)

The final hybrid and live-thinking candidate was rebuilt offline with `:app:clean :app:assembleRelease :app:lintRelease`
after removing the separate reference-runtime checkout. Native link auditing checked
all 22 project source objects and LLD trace/map/archive extraction records, not only
APK filenames. The only static archives were Android NDK libc++, libc++abi,
libunwind and compiler builtins; no external inference runtime or git submodule
was linked. An independently relinked audit library was byte-identical to the
actual unstripped release library. The APK's stripped library matched the Gradle
output, and the other native library was AndroidX `graphics-path:1.0.1` for UI.
The repeated hybrid audit found 49 extracted members, all from those NDK archives;
the unstripped library and independent relink both have SHA-256
`a8aeb016e8dee9e819bcfc69c7234ca5bcab53147cdff68bf550cdcc24178049`.
The stripped engine inside the APK matches
`0bb975cfa60ba6ed31320d029d3735f06b9f55601b365c7b30697d6aa68942ce`.
Lint reported no errors and two pre-existing target-API/ChromeOS-ABI warnings.
This does not mean zero third-party code: the existing MIT quantization tables,
Android platform and UI dependencies remain acknowledged in NOTICE.

The actual phone API route was asserted to use the `Stella Qwen4 CPU` prefix
and `native HC+QSA+PLE (no MTP)` graph, obtained from the C++ session through
JNI. Hybrid sessions additionally report `KV storage + QSA pools`.
Reference-engine first-token timings are not reported as StellaLink performance.
