# NInfer · NemoChonk-3090

**Run Mistral 5 Nano (95B total, 7B active) on one RTX 3090 with 24 GB VRAM and 32 GB system RAM.**

> **[Download Unbound for NInfer on Hugging Face](https://huggingface.co/schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer)** · 57.8 GiB · NInfer v4 · No conversion required.
>
> [Download, verify and run](#download-unbound-for-ninfer) with the RTX 3090 launch settings below.

This fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) speeds up interactive generation and long prompts without dropping selected experts. On the reference RTX 3090, **NemoChonk Preview** reached **93.40 tok/s** live on `bench_quick` (build `d9cc72060`), with a validated **98.81 tok/s** candidate pending promotion (build `04cef590e`), and **70.08 s** to first token on a 215K-token prompt (build `df6139ffd`). The [launch example](#recommended-3090--32-gb-launch-config) uses **Unbound**, a separate fine-tune tested for loading and text generation, not for these benchmarks.

> **Target hardware:** Any NVIDIA RTX 3090 (`24 GB` VRAM, Ampere `sm_86`) · `32 GB` system RAM target (`~30.7 GiB` usable on Linux; scales up cleanly to `64 GB+` hosts) · NVMe SSD  
> **Target model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`MXFP4`, `95.2B` total / ~`7B` active, `28` routed MoE layers × `512` experts, top-10, `262,144` max context)

---

**PAL1/PAL2** compress expert scales without changing their bits. **Workspace loans** let the engine process up to 110,592 prompt tokens per span. **FXS** splits experts between VRAM and pinned RAM, swapping them in both directions over PCIe. Frequently reused CPU-served experts move into VRAM instead of repeatedly running on the CPU. The reference configuration holds all 14,336 experts in memory at startup; long prompts can still trigger SSD reads when prefill borrows cache space.

---

## Why 3090 + 32 GB RAM needs its own path

Running a 95B MXFP4 MoE model (`~58 GiB` v4 artifact on disk, `~45 GiB` of routed experts alone) on **24 GB VRAM + 32 GB RAM** hits a double memory squeeze that doesn't show up on 48 GB cards or 64–128 GB hosts:

1. **Both VRAM and RAM overflow:** `24 GB` VRAM holds ~`39–40%` of routed experts, and `~30.7 GiB` usable RAM cannot hold the entire ~`45 GiB` expert table alongside OS buffers and runtime state.
2. **Naive pinning duplicates hot experts and thrashes NVMe:** Without disjoint VRAM/RAM placement and hot-slot locking, VRAM evictions spill back to disk (`157–208 GiB` of NVMe reads in a short 10-prompt bench).
3. **Dense weights + static 256K KV + prefill buffers starve the expert cache:** 12-bit/BF16 dense projections, a ~`1.2 GiB` output head, oversized prompt-span buffers, and statically backed `1,366 MiB` 256K KV allocations steal gigabytes that should hold routed experts on GPU.
4. **Decode kernel & CPU/GPU sync ceilings:** Register-spilled 6-bit unpacks, low-occupancy sparse down-projections (`latent=768`), sequential router barriers, and futex sleeps in file-read/CPU pools limit both zero-miss compute speed and hybrid CPU+PCIe miss handling.

---

## What we're doing & how it works

Clean topic commits stacked on `iamwavecut/ninfer-all` `2026-12-18.8` (`b037463c9`):

1. **Disjoint 32 GB RAM pinning + VRAM hot-expert lock (`--expert-lock`, `f19a485ec`, aligned in `b2632a8de` + `0c731e004`)**
   - `order_pinned_experts` pins host experts in routing-profile order matching `ExpertDelivery::prime`'s exact tie-breaks, skipping experts expected in VRAM so the `32 GB` host tier holds the *next* hottest tier instead of duplicating VRAM slots (`4,259` of `4,678` persistent profile experts locked in VRAM, zero stranded hot experts).
   - `--expert-lock` pins profile-hot VRAM experts that have no host RAM copy (`Pending`, never victimized), cutting short-bench NVMe reads from `157–208 GiB` down to `8.4–10.6 GiB` with zero arithmetic change.
2. **Load-time 6/8-bit dense, Q6 output head & MXFP8 support (`--dense-bits mixed --lm-head-q6`, `3b5e0162b` + `b2632a8de` + `#975` `a8ff15448`)**
   - Re-quantizes non-expert matrices directly from the v4 artifact at load into compact 32-weight block row layouts (including WaveCut's `Form::Mxfp8` Preview artifact via a 256-entry E4M3 LUT) and immediately drops source host memory (zero host overcommit).
   - `mixed` keeps GDN mixers, DSA indexers, and MTP linear at 8-bit while packing dense, shared MLP, latent, and attention projections (plus `output/weight` with `--lm-head-q6`, shrinking head storage to `624 MiB` and freeing `576 MiB`) at 6-bit.
   - Switching to WaveCut's Preview MXFP8 artifact dropped `ppl_big.txt` below `5.000` (**`4.998530` wide / `4.998757` narrow**) at the same VRAM footprint and `~939 MB` smaller on disk.
3. **Ampere `sm_86` decode & prefill kernels (`7dec020b0`, `0c731e004`, `a8ff15448`, `opt/prefill-mtp-3090` `bc4029daa`)**
   - Rewrote 6-bit `Columns<3>` loads (`projection.cu`) to use aligned 32-bit loads + `__funnelshift_r`, added lossless BF16 `4×1` `project_1_fast_kernel<false/true>` (`__ldcs`, `uint4` Q8, contiguous Q6 `eval16`, MXFP8 `Columns<4>`), a 16-lane half-warp `project_1_q6_768_kernel` (`cols==768`), vectorized mixed row decode + shape-staged narrow verification (`781f8dd94`), and fused residual write+read (`#1013`, `0bc920043`).
   - Added a `Tile=16` (`64`-thread) sparse-stage narrow kernel (`experts.cu`, `n=1`) with `__ldcs` streaming loads (`32.08 → 20.71 µs`), and shrank grouped MXFP4 prefill tiles (`64×128 → 64×64`, `112 → 80` regs, `2 → 3` resident blocks/SM on `sm_86`, `c8efeffe7`).
   - Replaced `route_kernel`'s multi-pass loop (`kernels.cu`) with a 1-barrier bit-exact warp-local top-10 + warp-0 merge.
4. **Low-latency CPU experts, batched I/O & tighter host RAM (`7dec020b0` + `0c731e004` + `#978` `05ee9c392` / `31b93b318`)**
   - Eliminated `mutex_`/`notify_all()` on the spinning `CpuSpinPool` fast path, added waiter-tracked `_mm_pause()` spinning (`kSpinLimit = 250000`) ahead of futex sleeps in `file_read_pool.cpp`, batched DMA + unpinned CPU reads into one `FileReadPool::read()` with streaming DMA H2D (`expert_delivery.cu`), and switched `cpu_rows_avx2.cpp` to `vpshufb` signed-int LUT + deferred block scale + `_mm_prefetch` matching GPU's 4-accumulator reduction bit-identically (with `#978` BF16 `expert_relu2()` rounding).
   - Cut `staging_bytes` (`128 → 32 MiB`) and added `::malloc_trim(0)` after `load()`, allowing `--expert-host-mib 26500` alongside `--host-cache-mib 512`.
5. **Fine-grained `2 MiB` KV-to-expert lending & 5-chunk prefill spans (`--expert-cache-adaptive`, `2c90f3bed`, `0c731e004`, `#977` `9dd1cf3c7`, `bc4029daa`)**
   - Full upstream PR `#977` `2 MiB`-paged growing KV beside elastic experts with `kKvHeadroom = 0` (`5,695` slots before `#998` rewind state), reclaiming `424 MiB` permanently (`index_rows` `264 → 128 MiB`, `streams` `576 → 288 MiB`).
   - `opt/prefill-mtp-3090` (`bc4029daa`) spans **5 offloaded prompt chunks (`10,240` tokens)** instead of 4 (`8,192`), avoiding a 3rd expert-bank pass past `16K` at a cost of only `22` slots (`5,686 → 5,664`).
6. **Correctness & agent-friendly prefix retention (`#998`, `#1007`, `#1015–#1017`, `--host-cache-mib 512`)**
   - Banned-word `rewind()` (`#998`, `27 MiB` / `-9` slots), media-part cache boundary fix (`#1007`), and opt-in MTP/lookup upgrades (`#995`, `#1015`, `#1016` lone-gate renewal, `#1017` SMEM projection staging for `n=2..4`).
   - Keeps a `512 MiB` pinned host checkpoint store alongside `26,500 MiB` of pinned host experts (saturates around `~96K–100K` tokens; `10,052` tokens restored in `cache2.py`).
7. **Lossless MXFP4 scale codecs — PAL2-bitmap, then PAL1-2level (`--expert-pal2` / `--expert-pal1`)**
   - E8M0 expert scales are overwhelmingly two-valued (98.2% of scale bytes); both codecs exploit that with bit-exact palette/bitmap encodings over raw E2M1 nibbles (signed zero preserved verbatim), decoded inline in the narrow/grouped kernels and AVX2 CPU rows with no staging pass. PAL2 (`R = 0.9637`) pinned 8,618 host experts; PAL1-2level (`R = 0.9527`, per-warp prefix tables) supersedes it and frees a further ~0.52 GiB.
   - Separate-kernel entropy codecs (rANS/Huffman) are **proven dead ends on Gen 3** by measurement: sign bits are incompressible (`H = 1.000000`), the Shannon floor leaves ≤4.2% beyond inline codecs, and even a 162.8 GB/s GPU Huffman decoder loses to raw PCIe transfer at decode batch sizes.
8. **Fixed-VA workspace loans & ultra-wide prompt spans (`6cd90e40b`, `a2fe6867f`)**
   - Idle verification-trail and logits-tail VRAM is lent to prompt-span workspace at fixed virtual addresses (CUDA-graph safe), then held across consecutive spans; spans widened from 10,240 to 110,592 tokens by temporarily borrowing expert-cache VRAM for the per-token streams buffer. Per-layer expert re-fetch across spans collapses (215K H2D `-87.6%`) while every kernel still executes on identical 2,048-token chunks — outputs verified token-for-token across 1-span vs 7-span runs.
9. **FXS exclusive VRAM↔host expert swap (`--expert-fxs`, `69d3f5da8`)**
   - The locked/dynamic split is replaced (opt-in; `--expert-lock` intact) by one exclusive cache: on a VRAM miss, the needed expert swaps in H2D while the evicted victim swaps out D2H over PCIe's otherwise-idle downstream lane (measured 22.52 GB/s aggregate full-duplex, only 1.18× H2D slowdown). Zero duplication means VRAM slots + host slots cover all 14,336 experts — **zero SSD-only experts at startup on all 28 layers**, zero SSD reads in steady decode, with per-layer pools, `call_cpu` quiesce at `post()`, and in-flight/bank-round protection.

---

## Verified benchmarks & quality gates

### What changed on the reference RTX 3090

The [default-branch merge](https://github.com/schlambos/ninfer-nemochonk-3090/commit/65244c2dc) includes three changes. No new launch flags are required.

- **CPU-miss promotion (`f70093802`):** On the third CPU miss, an eligible expert goes through the existing FXS admission path. Counters halve every 128 decode passes. CPU routes fell from 29.78 to 17.75 per decode token; the expert hit rate rose from 85.05% to 87.74%.
- **FP8 indexer (`6490d0196`):** Eight warps share a 64-token tile for chunks with at least 64 rows. Smaller chunks and BF16 keep their existing paths.
- **Attention (`df6139ffd`):** Splitting the accumulators into smaller groups reduces register use, allowing three resident blocks per SM instead of two for the non-BF16 tensor-core kernels on `sm_86`.

On **Preview**, the combined changes raised `bench_quick` from 87.15 to **91.17 tok/s** (+4.61%, mean of five prompt medians, two 400-token runs each). Time to first token fell from 20.56 to **20.35 s** at 64K and from 71.40 to **70.08 s** at 215K. Both recall checks passed.

Wide and narrow perplexity matched `a42759964` at full reported precision. All seven final-answer fields matched in the greedy comparison; six of seven reasoning traces matched. The remaining trace differed in a possessive and punctuation on both runs. Its n-gram speculation schedule also differed, but the cause was not isolated.

### Benchmark history

Measured at **256K (`262,144`) context** on RTX 3090 (`366 W`) + Ryzen 5 5500 (`2133 MT/s` DDR4) + 32 GB RAM (`5,946`-token `ppl_big.txt` gate `<= 5.015`):

| Build / Config | Artifact | Context | Main bench | Held-out | `16K` / `32K` TTFT | Slots | `ppl_big.txt` (Wide / Narrow) | Status |
|---|---|---|---|---|---|---|---|---|
| Stock `ninfer-all` `2026-12-17.4` | v4 | 64K / 500K | `20.36` / `15.18` | — | — (`9m00s` @64K) | 3,860 / 2,354 | `5.0030` | Superseded |
| Stock `ninfer-all` `2026-12-18.8` (`b037463c9`) | v4b | 64K | `36.5` | `33.0` | — (`35 s` @64K) | 4,722 | `5.01516` | Baseline (`157 GiB` disk) |
| PR 1 + PR 2 (`3b5e0162b`, `--dense-bits mixed`) | v4b | 256K | `52.47` | `52.27` | — | 4,982 | `5.011980` | Fallback |
| `opt/crank-3090` (`2c90f3bed`) | v4b | 256K | `69.70` | `66.03` | — | 5,518 | `5.011191` / `5.011284` | Fallback |
| `opt/crank-3090-p2` (`0c731e004`) | v4b | 256K | `72.99 / 73.56` | `75.94` | — | 5,700 | `5.011191` / `5.004707` | Fallback |
| **`sync/upstream-2026-12-18-p2` (`a8ff15448`)** | **MXFP8** | **256K** | **`77.22`** *(3-run avg)* | **`70.94`** *(3-run avg)* | `7.31 s` / `14.58 s` | **5,686** | **`4.998530` / `4.998757`** | **Validated (fallback)** |
| **`opt/prefill-mtp-3090` (`bc4029daa`)** | **MXFP8** | **256K** | `76.87` *(med `77.30`)* | `72.83` *(med `73.65`)* | `6.32 s` / `12.83 s` | `5,664` | `4.998530` / `4.998757` | Fallback |
| `sync/upstream-2026-12-19-p3` (`393711c1b`) | MXFP8 | 256K | `76.95` *(clean rerun)* | `73.78` *(clean rerun)* | `6.13 s` / `12.31 s` | `5,664` | `4.998530` / `4.998757` | Fallback |
| `opt/1033-prefill-counters` (`b68f55006`) | MXFP8 | 256K | `77.22 tok/s` | `72.09 tok/s` | `5.81 s` / `11.52 s` | `5,665` | `4.992014` / `4.998757` | Fallback |
| `opt/fill-ahead-spans` (`34f5fc3bd`) | MXFP8 | 256K | `79.35 tok/s` | `73.50 tok/s` | `5.55 s` *(warm)* / `11.49 s` | `5,665` | `4.992014` / `4.998757` | Fallback |
| `sync/upstream-2026-12-19-p4` (`cd8e77eba` + `ff52ce9bc`) | MXFP8 | 256K | — | — | `20.88 s` `@64K` / `70.14 s` `@215K` | `5,665` | `4.992014` / `4.998757` | Fallback (`#1035`, `#1040`, `#1055`) |
| `opt/flashbang-ports-3090` (`df65dd66d`) | MXFP8 | 256K | `76.45 tok/s` | `72.65 tok/s` | `5.80 s` / `11.71 s` | `5,713` (`4,307` locked) | `4.996087` / `4.998757` | Fallback |
| `opt/basalt-lossless-3090` (`e6faef2de`) | MXFP8 | 256K | *(not swept)* | *(not swept)* | *(not swept)* | `5,835` (`4,430` locked) | `4.996087` / `4.998757` | Fallback |
| `opt/lossless-wave1-3090` (`51c92c2c4`) | MXFP8 | 256K | `72.85 tok/s` | `76.14 tok/s` | `6.25 s` / `22.40 s`† | `5,835` (`4,429` locked) | `4.996087` / `4.998757` | Fallback |
| `opt/lossless-wave2-3090` (`8b0974e16`) | MXFP8 | 256K | *(rans off)* | *(rans off)* | `165.1 s` `@215K`† | `5,765` | `4.996087` / `4.998757` | Fallback |
| `sync/upstream-2026-12-20-p5` (`9b63f9126`) | MXFP8 | 256K | `82.42 tok/s` | `80.04 tok/s` | `5.94 s` / `27.47 s`† | `5,765` | `4.996087` / `4.998757` | Fallback |
| `fix/prefill-2x-read` (`88dbb98c6`) | MXFP8 | 256K | `82.45 tok/s` | `77.42 tok/s` | `6.49 s` / `12.70 s` *(215K: `83.02 s`)* | `5,765` (`4,369` locked) | `4.996087` / `4.998757` | Fallback |
| `opt/pal2-nmr2-3090` (`d8aa1f76a`, PAL2 on) | MXFP8 | 256K | `83.86 tok/s` | `80.56 tok/s` | `6.89 s` / `13.51 s` *(215K: `88.60 s`)* | `5,765` (`4,369` locked) / `8,618` pinned | `4.996087` / `4.998757` | Fallback |
| `opt/prefill-reuse-3090` (`d04bb9e66`) | MXFP8 | 256K | *(not swept)* | *(not swept)* | `6.07 s` / `12.73 s` *(215K: `79.88 s`)* | `5,765` / `8,618` pinned | `4.996087` / `4.998757` | Stable fallback (swap-back) |
| `exp/fxs-wide-prefill-pal1-3090` (`a7f8633be`, FXS + PAL1 + wide spans) | MXFP8 | 256K | `86.71 tok/s` | `85.05 tok/s` | `6.0 s` / `11.81 s` *(215K: `78.80 s`; ~260K: `96.60 s`)* | `5,884` live, 0 SSD-only @ startup | `4.996087` / `4.998757` | Mainlined (`96fb5e50d`) |
| `a42759964` (rehydration overlap + unified grouped GEMM) | MXFP8 | 256K | `87.15 tok/s` | *(not rerun)* | `7.29 s` / `10.89 s` (215K: `71.40 s`) | `5,884`, 0 SSD-only at startup | `4.996087` / `4.998757` | Mainlined (`2f874c236`) |
| **`df6139ffd` (CPU-miss promotion + FP8 indexer + attention)** | Preview MXFP8 | 256K | **`91.17 tok/s`** | *(not rerun)* | `7.20 s` / `10.75 s` (215K: `70.08 s`) | `5,884`, 0 SSD-only at startup | `4.996087` / `4.998757` | Mainlined (`65244c2dc`) |
| `d9cc72060` (control-span narrow delivery + AW1 service-thread ports + lookup-gate fix) | Preview MXFP8 | 256K | `93.40 tok/s` | *(not rerun)* | `bench_quick` all five categories improved | `5,884`, 0 SSD-only at startup | `4.996087` / `4.998757` | **Live `.best`** (merged here) |
| `04cef590e` (100 tok/s sprint: async EOT FXS promotion, narrow `n1` kernel, LookupGate tightening) | Preview MXFP8 | 256K | **`98.81 tok/s`** | *(not rerun)* | `bench_quick` 98.81 (code 93.30 / thinking 96.55) | `5,884` | `4.996087` / `4.998757` | Validated candidate, promotion pending owner |
| `d0d20224e` (Engram graft CUDA path: graph-safe, GPU hash/gather, row cache) | Preview MXFP8 | 256K | flag off = `04cef590e` | — | graft overhead −1.8/−3.2% clean bench (was −16.5% eager) | `5,884` | flag-off exact | Merged; `--engram-graft` dormant |

*(†`71648837c`'s `borrow_span()` double-charged already-shrunk `kv_backed` + fixed state against `cache_bytes`, collapsing `10,240`-token spans to `2,048`-token chunks on `32K+` prompts (`172.8 GiB` / `160.4 s` at `~215K`). **`88dbb98c6`** fixes the borrow gate and allows streams-tail-only borrows — cutting `~215K` `160.4 → 83.0 s` (`172.8 → 73.2 GiB` disk, `miss_read_bytes` `140.0 → 16.2 GiB`, `bank_wait` `85.8 → 6.6 s`), `32K`-on-`64K` `27.5 → 12.7 s` (`29.5 → 11.7 GiB`), and `64K` `28.4 → 23.5 s` (`32.3 → 20.6 GiB`). Wave 1 adds BF16 embedding rANS (`1,536 → 1,021 MiB`, `514 MiB` reclaimed), Landlord/GDSF cost-aware `ExpertTier`, idle lock swapping (`64` swaps), `--route-trace`, and the `NMR1` census (`28,672/28,672` `memcmp == 0`, `R = 0.910849`). Wave 2 adds opt-in `NMR1` codec/GPU decoder (`38–44 GB/s` wide, kept **off** pending high-segment `NMR2` due to `~1.7 ms` narrow latency) + lookup-only `lookup_gate.h`. Sync 5 ports 16 lossless PRs (`#1057`, `#1058` DMA-FQ huge pages `22 GB AnonHugePages`, `#1061`, `#1088` `4 MiB` round cap, `#1090`, `#1092`, `#1095`, `#1103`, `#1105`, `#1120`, `#1122` Hermes prior-turn reasoning strip, `#1130`, `#1135` F16C AVX2, `#1137`, `#1138`, `#1146`) plus `8e79b7cfd` (`512 MiB` headroom on both paths + parallel embedding gather).)*

> **Rejected on 3090 + 32 GB (tested & discarded):**  
> - **MTP / `--adaptive-mtp` / context lookup (`#980`, `#995`, `#1015`, `#1016`, `#1017` — fair same-build `bc4029daa` test, `18/18` requests drafted):** Plain **`75.75 / 71.04`** (`9.99 GiB` disk) vs Adaptive **`62.70 / 65.62`** (`31.29 GiB`), Fixed **`62.65 / 62.29`** (`30.18 GiB`), MTP+lookup **`60.51 / 64.88`** (`31.54 GiB`). Instrumented adaptive run requested `54.78 GiB` of file-backed experts (`40.49 GiB` from target verification alone, `6.02 GiB` MTP layer, `8.27 GiB` other target work) vs `21.36 GiB` plain, losing `278` locked experts (`4,259 → 3,981`). Keep opt-in for `64 GB+` RAM hosts.  
> - **`io_uring` buffered (`63.03 / 64.78`) & `O_DIRECT` (`66.95 / 62.98`, `34.07 GiB` disk):** Both trailed `FileReadPool`'s spin-polled `pread` path (`70.84 / 69.72`).  
> - **`__dp4a` projections (`71.04 / 70.85`), `__dp4a` narrow experts (`72.05 / 70.33`), AVX2 INT8 `maddubs` (`72.39 / 72.42`):** All trailed lossless `4×1` BF16 + `vpshufb` (`73.65 / 72.90`).  
> - **`--kv-dtype rk4v4`:** PPL rose to `5.023517` (`> 5.015` gate). **`sk4v4` (`#1003`) & `--expert-route-bias` (`#983`):** Skipped (recall flip / lossy).  
> - **`--lm-head-q8` (`66.38 / 66.12` screen):** Slower and higher wide PPL (`5.014366`) than `--lm-head-q6` (`5.011191`).  
> - **Blended custom routing profile (`69.42` main / `66.75` held-out):** Helped code but hurt thinking vs WaveCut's embedded profile.  
> - **`SPAN_CHUNKS=2` + `SCORE_MIB=64`:** Collapsed 64K prefill `2.76k → 1.92k tok/s`. **`16,384 / 4,096` chunk:** `20.54 s` `64K` TTFT, but cost `168` slots (`5,518`).

---

## Engram graft (opt-in, off by default)

`--engram-graft <manifest>` ports cross-tokenizer Conditional Memory grafting (DeepSeek-V4.1-Flash Layer-1 Engram table onto frozen Mistral 5 Nano) into the engine: CPU token-bridge into the donor vocabulary, GPU XOR-multiply-prime hash, VRAM row cache (163.6 MiB) over the mmap'd 94.6 GiB FP8 Layer-1 shard, projection/gate and injection at the Layer-1 mHC trunk point under captured CUDA graphs. Faithful to the donor semantics (pending residual flush, stream mask `{0,0,1}`, bridge 169/169 hash agreement) and bit-identical to the eager reference; flag-off is bit-identical to the base build (wide PPL `4.996086701670027`, narrow `4.998756913202109`).

Measured quality on a 65-item factual eval: base / graft / shuffled all statistically tied (graft does not beat the shuffled control). With the flag on, graft overhead is −1.8 to −3.2% decode on a clean bench (was −16.5% before the CUDA-graph rework). The flag stays dormant until an adapter calibrated for a measurable effect is available; nothing in the default path changes.

---

## RTX 3090 Portability & 32 GB Target Design

This repository is **portable across any RTX 3090 (`sm_86`) Linux/Windows build and any x86-64 CPU**:

- **Zero machine-specific paths or CPU hardcodes:** No local model paths, hostnames, SM-count constants, or CPU-brand compiler flags (`-mtune` is not used). `CpuExperts` auto-detects AVX2/AVX-512 and dynamically balances CPU vs PCIe misses by measured speed; GPU memory/cache layout is sized via `cudaMemGetInfo()` at startup. Also compatible with newer Ampere/Ada/Blackwell GPUs (`-DCMAKE_CUDA_ARCHITECTURES=...`).
- **Tuned for a 32 GB system RAM ceiling (`~30.7 GiB` usable):**
  - `--expert-host-mib 26500 --host-cache-mib 512` fits alongside the `1.5 GiB` mapped token embedding, `32 MiB` staging, and OS pages (`~29.4 GiB` RSS).
  - **Pinning auto-estimate (`src/models/mistral5/model.cpp`):** Estimates non-expert device allocations (`kFixed = 4808 MiB` + `5248 B/token`, sharing chunk-aware prompt-span borrowing metadata with `executor.cpp`) assuming `--kv-dtype fp8` and `--max-concurrency 1` so host RAM pinning avoids duplicating VRAM slots. If you change `--kv-dtype` (e.g. `bf16`) or concurrency, pass `--expert-cache-mib` explicitly so host pinning assumes the real cache size.
  - **`--expert-cache-adaptive` scope:** Currently requires `--max-concurrency 1` without `--spec mtp` or `--tensor-parallel`.
- **If you have `64 GB+` system RAM:** You can pin the entire ~`45 GiB` expert table (`--expert-host-mib 48000`) and raise `--host-cache-mib` (`4096–8192`) to eliminate all NVMe expert misses while keeping every `sm_86` kernel, Q6/mixed weight, and KV-lending speedup.

---

## Building for RTX 3090 (`sm_86`) on Linux

Follow [`docs/build-linux.md`](docs/build-linux.md) with `-DCMAKE_CUDA_ARCHITECTURES=86`:

```bash
cmake -S . -B build-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_BUILD_APPS=ON
cmake --build build-sm86 --parallel
```

## Alienware and upstream highlights

- **2026-12-22** · [Muse Glimmer 1.5 30B in 3 bits](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs): ISTA-DASLab's GSQ-RCO IQ3_XXS with image input on a 16 GB card under Linux. Faster [NVFP4 on Turing and Volta](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#engine-and-cli-rates-1), [Muse Glimmer on Turing](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#document-summaries), [packed INT4 models](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4), [2- and 3-bit GGUF matrices](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products) and [paired INT8 verification](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#paired-int8-verification) on every card. [Loop adapters for DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41) with a [halting head](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#the-halting-head) and an optional [early exit](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#the-1214-adapters) or [loops inside the reasoning only](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#loops-inside-the-reasoning-only).
- **2026-12-21** · [OpenUncensored adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters) let each request scale the edit on Mistral 5 Nano, Qwen4-35B-A3B, Inkling 2 Mini and DeepSeek-V4.1-Flash 1214. [Linux weight uploads](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html#device-uploads-from-the-file-cache) reuse blocks in the file cache. [Muse Glimmer LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer) lets each request scale the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all). [Generation headers](https://iamwavecut.github.io/ninfer-all/docs/serving.html#active-lora-adapters) list active adapters and their scales. [Batched Muse Glimmer projections](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#batched-nvfp4-projections) reuse activations at 17 to 64 tokens on the RTX 3090, 4090 and 5090. [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#expert-workspace) saves 92 MiB of workspace at a 2,048-token prompt chunk. [Muse on the RTX 5090](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#batched-nvfp4-projections) uses smaller tiles for partially filled batches.
- **2026-12-20** · [Single-token projection order for Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#single-token-projection-order), [Optional Muse Glimmer proposal trees](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#proposal-trees), [Faster RAM reads for PLE and Engram](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#reads-from-ram), [Cumulative Muse Glimmer draft confidence](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#cumulative-confidence), [Expert prefetch after decode](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), [Fixed Muse Glimmer draft rounds](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fixed-draft-rounds), [Longer Muse Glimmer copies](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#longer-copies), [Muse Glimmer INT4 with DFlash2](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4), [AnyJev decisions, choice calibration and shared reasoning limits](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#anyjev-compatibility), [Mistral 5 LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-mistral-5), [up to 255 choices](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions) on more tokenizers and [AVX expert computation](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share). Faster [Muse Glimmer verification](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#nvfp4-projections), [paired INT8 attention](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#paired-int8-verification) on RTX 3090 and 5090 and [PTQ1_0 matrix products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#ptq1_0-matrix-products).
- **2026-12-19** · [Muse Glimmer 1.5 30B](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html) in NVFP4 with image and video input and its [DFlash2 drafter](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting) (7 drafts for one request on a single Ampere or newer GPU), and its [Uncensored build](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#uncensored); faster NVFP4 on [Volta and Turing](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#measurements); host experts that do not all pin [stay in RAM](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit) instead of the artifact's files; Qwen3.8-27B, Qwen3.6-35B-A3B and DeepSeek-V4.1 [draft by default](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec) when they serve one request, Mistral 5 Nano with RAM experts [also for two](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation); faster image encoding for [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation), [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs) and [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#images); opt-in [fast prefill](https://iamwavecut.github.io/ninfer-all/docs/options.html#--fast-prefill) for Qwen3.5-core models, Mistral 5 Nano and Muse Glimmer on Ada; Muse Glimmer's [token table in RAM](https://iamwavecut.github.io/ninfer-all/docs/options.html#--embedding-residency); six more [KV formats](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#kv-cache) for Muse Glimmer, Flint and Inkling 2; faster [Mistral 5 Nano long prompts on Volta](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements); the sequences of Mistral 5 Nano, Flint, Gemma 4, DeepSeek-V4.1 and Inkling 2 [share their attention caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches) where whole contexts do not fit; [prompt log probabilities](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--prompt-logprobs) for `/v1/completions` with `echo`. Pipeline stages keep reading a lone prompt with free request slots. [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html) supports two GPUs and streamed vision weights. [Flash-Next disk experts](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#long-prompts-with-disk-experts) can share prompt calls and replay decode graphs.
- **2026-12-18** · Mistral 5 Nano [12-bit matrices](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution), [tool calls](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation), [KV formats](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution), [expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-parallelism) and [Uncensored v2](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#convert) in MXFP4. Qwen4-35B-A3B [Uncensored DealignAI Q4_K_M](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#uncensored-dealignai-q4_k_m); [Mistral 5 Flash Uncensored](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#flash-422b-a24b) as a work in progress.
- **2026-12-17** · [Mistral 5 Nano Preview](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html) in MXFP4, [Version 4 artifacts](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#write-and-repack-v4), [Swift Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#swift-qwen4-35b-a3b) in IQ3_XXS and IQ4_XS, [smaller Qwen4 index keys](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys), faster [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), faster [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read), faster [model switches](https://iamwavecut.github.io/ninfer-all/docs/performance.html#weight-loading), faster [tokenizer loading and encoding](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#tokenization) for Gemma 4 and Qwen, and faster [Dexter INT8](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#int8-on-the-rtx-3060) on the RTX 3060 when the screen or cursor changes.
- **2026-12-16** · [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/models.html#qwen4-35b-a3b) is available in NVIDIA’s NVFP4 and ISTA-DASLab’s GSQ-RCO Q3_K and Q4_K_S; the [KV cache](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) can take 2 bits a value.
- **2026-12-15** · [Chat setup](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) suggests models that fit your GPU.
- **2026-12-14** · [DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#deepseek-v41-flash-1214) is available with its own Engram table.
- **2026-12-13** · Qwen4 and Flash-Next can [reuse image embeddings](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache) across requests.
- [Full changelog](./CHANGELOG)

> [!IMPORTANT]
> **Ubuntu CUDA 12/13 ABI trap:** If `/usr/lib/x86_64-linux-gnu/` still holds CUDA 12.x host libraries (`libcudart.so.12`, `libcublas.so.12`) alongside CUDA 13.3 headers, CMake may link `libcudart.so.12`. Because CUDA 13 changed `cudaDeviceProp`, the mixed linkage shifts struct fields (`multiProcessorCount` reads `1` SM instead of `82`, `sharedMemPerBlockOptin` reads `4 GiB`) and breaks route profiles and shared memory allocation. Pass explicit overrides pointing at `/usr/local/cuda-13.3/lib64/` (`CUDA_cudart_LIBRARY`, `CUDA_cudart_static_LIBRARY`, `CUDA_cublas_LIBRARY`, `CUDA_cublas_static_LIBRARY`, `CUDA_cublasLt_LIBRARY`, `CUDA_cublasLt_static_LIBRARY`, `CUDA_culibos_LIBRARY`) and verify with `ldd build-sm86/apps/ninfer-serve | grep cudart`.

---

## Download Unbound for NInfer

The [ready-to-run NInfer v4 release](https://huggingface.co/schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer) contains the same `.ninfer` file tested on the reference RTX 3090. You don't need the original checkpoint or a conversion step.

On a 32 GB system, **stop any running model servers before downloading**. From the repository root, use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download the model and verify its SHA-256:

```bash
hf download schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer \
  Mistral-5-Nano-95B-A7B-Unbound-MXFP4-ninferall-v4.ninfer \
  SHA256SUMS.txt LICENSE.md NOTICE \
  --local-dir ./models/unbound
(cd ./models/unbound && sha256sum -c SHA256SUMS.txt)
```

Check for `OK` before launching. To reproduce the conversion yourself, use [Mistral-5-Nano-95B-A7B-Unbound by nokeep](https://huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound) with the [`mistral5_mxfp4` recipe](docs/weight-conversion.md).

## Recommended 3090 + 32 GB launch config

Unbound loaded with a 262,144-token context limit and returned a text completion on the reference system. That checks startup and generation, not full-context recall or throughput. To serve Preview or Uncensored v2 instead, change both the file path and `--model-id` below.

Make sure `LimitMEMLOCK=infinity` (`ulimit -l unlimited`) is set so pinned host allocations succeed. Recommended OS settings for hybrid CPU+GPU execution: `performance` CPU governor and `sudo nvidia-smi -pm 1`.

```bash
export NINFER_NO_FUSED_NARROW=1   # required: fused narrow path stays off (see narrow-fusion notes)
./build-sm86/apps/ninfer-serve \
  ./models/unbound/Mistral-5-Nano-95B-A7B-Unbound-MXFP4-ninferall-v4.ninfer \
  --model-id Mistral-5-Nano-95B-A7B-Unbound \
  --max-concurrency 1 \
  --host 0.0.0.0 --port 8080 \
  --expert-residency host \
  --expert-host-mib 26500 \
  --host-cache-mib 512 \
  --expert-fxs \
  --expert-pal1 \
  --dense-bits mixed \
  --lm-head-q6 \
  --expert-cache-adaptive \
  --structured-output \
  --max-context 262144
```

*(Using `--host-cache-mib 0` with `--expert-host-mib 27000` squeezes ~500 MiB more experts into RAM for single-stream benchmarks, at the cost of evicting your prompt prefix cache whenever another request hits `:8080`.)*

**After long prompts:** FXS refills borrowed cache space while the reply is being generated. On Preview, the first 400 tokens averaged 46.02 tok/s after 64K and 34.80 tok/s after 215K. Estimated first-to-last quarter rates were 27.18 → 93.90 and 16.92 → 70.55 tok/s respectively. Short-prompt throughput does not describe those first tokens.

---

## Repository branches

- `nemochonk-3090` — default branch for builds. Includes the engine, tests and converter from `df6139ffd` via merge `65244c2dc`.
- `exp/fxs-wide-prefill-pal1-3090` — development branch for FXS, wide prefill and PAL1 (now merged into `nemochonk-3090` through `d0d20224e`: control-span delivery, 100 tok/s sprint, Engram graft port/correction/CUDA).
- `opt/prefill-reuse-3090` — stable fallback (`d04bb9e66`: raw/PAL grouped-kernel split, span hold, conversation-checkpoint supersession fixes)
- `fix/long-prefill-workspace-3090` — fixed-VA workspace loans for late prompt spans (`6cd90e40b`)
- `opt/narrow-fusion-3090` — narrow fusion stack, live only via `NINFER_NO_FUSED_NARROW=1` fallback (flag-wait fusion rejected as unsound) (`57cf829c1`)
- `opt/pal2-nmr2-3090` — PAL2-bitmap live + NMR2 rANS validated-correct, kept off (`d8aa1f76a`)
- `fix/prefill-2x-read` — live `borrow_span()` double-charge fix + streams-tail-only borrow (`88dbb98c6`)
- `sync/upstream-2026-12-20-p5` — upstream sync pass 5 (`9b63f9126`: 16 lossless PRs `#1057–#1146`, parallel embed gather + `512 MiB` headroom on both paths)
- `opt/lossless-wave2-3090` — opt-in `NMR1` codec/GPU decoder (`off`), `lookup_gate.h`, idle-swap `origin` fix (`8b0974e16`)
- `opt/lossless-wave1-3090` — BF16 embedding rANS (`+514 MiB`), cost-aware `ExpertTier`, `--route-trace`, `NMR1` census (`51c92c2c4`)
- `opt/basalt-lossless-3090` — lossless Basalt `sm_86` ports (`e6faef2de`: 3-pass radix `select`, main-stream `route()`/doorbell, `cudaMemcpyBatchAsync`, fixed-VA prompt-span borrowing)
- `opt/flashbang-ports-3090` — Flashbang `sm_86` ports (`df65dd66d`: `workspace_arena` aliasing, FP8 SMEM compaction, fused GDP conv, `TC-WY` GDP, 3-deep `26 MiB` ahead ring, fused `advance_draft`)
- `sync/upstream-2026-12-19-p4` — upstream sync pass 4 (`cd8e77eba` + `ff52ce9bc`: `#1035`, opt-in `#1040` `--fast-prefill`, `#1055` RTX 3090 profiles)
- `opt/fill-ahead-spans` — narrow same-layer tail prefetch fix (`34f5fc3bd`)
- `opt/1033-prefill-counters` — `#1033` FP32-exact staged scan + `/stats` `fill_ahead()` / respell counters (`b68f55006`)
- `sync/upstream-2026-12-19-p3` — upstream sync pass 3 (`393711c1b`: `#1018–#1021`, `#1023–#1026`, `#1030`)
- `opt/prefill-mtp-3090` — prefill/TTFT + `#1013`/`#1015`/`#1016`/`#1017` stack (`bc4029daa`: vectorized row decode, `64×64` MXFP4 tiles, 5-chunk `10,240` span)
- `sync/upstream-2026-12-18-p2` — upstream sync pass 2 (`a8ff15448`: `#975` MXFP8 + E4M3 LUT, `#977` `2 MiB` paged KV `kKvHeadroom=0`, `#978` BF16 `expert_relu2` + bit-exact AVX2, `#995`, `#998` rewind, `#1007`)
- `opt/crank-3090-p2` — pass-2 optimization stack (`0c731e004`: `4×1` BF16 / `768`-col Q6, 1-barrier `route_kernel`, `vpshufb` AVX2, `FileReadPool` spin, `2 MiB` KV steps, `8192` span, `32 MiB` staging)
- `opt/crank-3090` — pass-1 optimization stack (`2c90f3bed`: `pr1` + `pr2` + Q6 head + `32K` KV loan)
- `pr1-expert-lock-pinning` — standalone upstream PR candidate (`f19a485ec`)
- `pr2-dense-bits` — stacked upstream PR candidate (`3b5e0162b`)
- `master` — untouched mirror of upstream `iamwavecut/ninfer-all`

## Alienware branches in fleet-combined

`fleet-combined` retains this 3090 line and explicitly merges `alienware-4070` (AW1 Inkling) and
`alienware-4070-qwen4` (AW2 Qwen4). The combined tree includes their elastic expert and KV caches,
sealed and paged KV, streamed vision, LoRA and per-request adapters, per-slot CUDA graphs, variable
expert routes, fast-prefill paths, and Qwen4/Muse work. The source branches remain unchanged; G7 is
not part of this merge.

## Upstream & License

All core engine architecture, prefill spans, MXFP4/GDN/DSA kernels, and upstream docs (`docs/`) come from [**iamwavecut/ninfer-all**](https://github.com/iamwavecut/ninfer-all), continuing [NInfer](https://github.com/Neroued/ninfer) through the `NInfer-3090` line.

The engine is licensed under **Apache-2.0**, matching upstream. Model weights have their own licenses. For Unbound, see the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound/blob/main/LICENSE.md) and [nokeep attribution notice](https://huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound/blob/main/NOTICE).
