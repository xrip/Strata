# xrip/Strata: upstream Strata for a box with 2x CMP 50HX

`main` is upstream's head with three patches on top, one start-up fix for AVX-only CPUs, two of upstream's own fixes that it builds only for Qwen4, and this file and the README's fork section.
The history before 2026-11-24 (every sync, A/B and dropped patch since 2026-10-10) is the tag `fork-main-2026-11-24`;
before 2026-10-28, `fork-main-2026-10-28`.

The box: 2x Xeon E5-2670 v2 (Ivy Bridge-EP, AVX only, 2 NUMA nodes), 80 GB DDR3-1866, 2x CMP 50HX (sm_75, 20 GB) on a
layer split over PCIe 3.0 x16 (2.0 until 2026-12-30), a third CMP 50HX (10 GB, PCIe x1) for pictures; Swift 1.5 Qwen3.8-Flash-Next IQ3_S with
the FP8 per-layer token table. The config and what each setting gave: the README's fork section.

## The patches

| Patch | Upstream PR | What it does | Measured here |
|---|---|---|---|
| The SSD tier on a layer split | #6288 (closed by upstream's tracker housekeeping 2026-12-08, not rejected) | upstream opens its SSD tier only for one stage; this opens it for a layer split too. Since 0.2.49 the file is upstream's (session format v3, one file with every stage); the patch only lifts the one-stage limits in `generate.cpp` and passes the later stages' read limits. With `--conversation-spill-persist` signals are ignored until QUIT; since 0.2.44 upstream's own idle and stop writes (bounded, 12 s) save the parked conversations, so the fork's QUIT save and the server's 300 s wait are gone | 3 conversations (42K / 42K / 166K) saved at SIGTERM in 9.2 s (5.7 GiB), back after a restart in 2.7 / 3.1 / 8.9 s against 20.4 / 20.8 / 64.7 s cold, the same answers (2026-11-24); live log to 2026-12-28: 184 conversations written, 86 read back (a 165,679-token one in 20.7 s, a 304,524-token one in 33.9 s) |
| The one-buffer GDN plan behind `STRATA_GDN_TC75=1` | #4876 (closed 2026-12-22 in upstream's backlog cleanup; a fresh PR on 0.2.44 is branch `pr/gdn-tc75-one`) | upstream's own sm_75 tensor-core GDN scan (0.2.37+, `gdn_tc_scan_sm75_kernel`, 4 tiles a head) gets the fork's one-buffer plan (one 62,480 B block a value head, m16n8k16 as two m16n8k8, plain copies) on cards with an SM for every value head; others keep the 4-tile kernel. Until 0.2.44 this was the fork's own `STRATA_GDN_TC=2` | recurrence 11.1 -> 5.1 ms a layer at 8K; prompt reads ~6 % faster (2026-11-01). Against upstream's 4-tile kernel: the same bits (first logits, `gdn_harness h=aea57e39`), 64K read -2.6 %, 172K -2.0 % (2026-12-28, P U U P) |
| 5-8 row windows on the interleaved kernels (sm_75) | #5137 | `kIlRows58_75` and the 5-8 column activation copy as two 4-column planes on sm_75; bitwise | IQ4_XS 2560x10240 at 5-6 columns -16..-22 % per kernel; decode -1.2 % against upstream 0.2.44 without it, 4 starts out of 4 (2026-12-28, N P P N; earlier within noise) |
| The MXFP4 scale table is a compile-time constant | #12918 (another author's, open; issue #12986) | since 0.2.47 upstream builds this table at program start with AVX2 code, so every program died with SIGILL on an AVX-only CPU. Goes when upstream has its fix | `strata --version` and the CPU tests run again on the E5-2670 v2 (2027-01-02) |
| A parked conversation survives another agent with the same long system prompt | #12649, in upstream for Qwen4 only | the cache took the other agent's conversation for a rewritten copy of this one and dropped it when the shared system prompt was more than three quarters of it. The `STRATA_Q4_LITE` fence is gone; this model has the same turn tokens | `conversation_cache_test` with upstream's case: 15,106 checks pass (2027-01-02) |
| The index key after a rejected draft | #12533, in upstream for Qwen4 only | a rejected draft could leave its own key in the attention index's unfinished row; now the row is what a fresh read gives. The fence is gone. Answers can change | `qsa_append_groups_parity` on sm_75: 120 of 352 windows wrong without the repair, 0 with it; decode of 4 x 512 tokens at 72K 28.9 s with, 30.2 s without (M Q Q M, noise). The first answer is the same in all 4 starts; the later ones already differ between two starts of one build (2027-01-02) |

## Syncing

`git fetch upstream && git merge upstream/main` on `main` (the patches are small; conflicts so far were in the spill
tier's files). Build from `engine/` (`-DSTRATA_ISA_FLOOR=avx -DCMAKE_CUDA_ARCHITECTURES=75`, GCC 14, CUDA 13.3). After
every sync, on GPU 0 with Strata stopped:
- `CUDA_VISIBLE_DEVICES=0 STRATA_GDN_TC=1 STRATA_GDN_TC75=1 gdn_harness --T 5000 --chunk 2500 --cuts 37 --paths auto,pipe
  --ref-heads 0,17,47` (the tool does not set the engine's `STRATA_GDN_TC=1` itself): the `auto` line must show `tc->tc` and
  PASS (`h=aea57e39` so far); `tc->pipe` means the sm_75 scan is off; the engine's start line must say `one-buffer plan`;
- `STRATA_SM75_PERF=1 mmvq_il_parity`: OK (since 0.2.44 IQ4_XS fails on upstream's own code too: its plain kernel now
  multiplies `dw * (ls - 32)` in float, the interleaved one keeps the integer `sumi * (ls - 32)`; every other type must pass);
- `conversation_spill_test`, `conversation_cache_test`.
Then the speed gate when our path changed: `~/opt-avx1/chunk.sh A N N A` (64K and 172K cold reads, 6 x 512 tokens at
~8K; compare decode by ms per verify window). Skip it when nothing on our path changed. Every config keeps
`"STRATA_GDN_TC75": "1"` (before 0.2.44: `"STRATA_GDN_TC": "2"`) and, since 0.2.46, `"STRATA_SPLIT_BY_HELD": "0"`.

## Last sync

Upstream 0.2.49 (`3a78c82f1`, engine 0.1.101), 2027-01-02; 704 commits (0.2.47-0.2.49), merge `b0a67dc89`. Most of it is Qwen4 (its own
build), DeepSeek-V4.1, NemoChonk, the desktop app and AVX-VNNI / AVX-512 CPU kernels. Two conflict blocks in `generate.cpp` and one in
`native_mmvq.cu` (upstream took the name `kIlRows58_75` for its Qwen4 table). Two things broke at run time, not in the merge:
- every program died with SIGILL on this AVX-only CPU, before `main`: the MXFP4 table above (`908324cd8`);
- a layer split's conversation did not read back from the SSD tier: upstream now writes every stage into one session file (format v3), and
  the fork wrote one file per stage. The fork's format is gone (`75b2dd4da`), and with it every change of the fork in `conversation_spill.hpp`.

Checks: the CPU tests pass (`conversation_spill_test` 206, `conversation_cache_test` 15,102, `pool_tasks_test` 414 bitwise / 192 NUMA-split);
sm_75 SASS 4,209 of 4,218 kernels identical to 0.1.98, the other 9 are Q4_K / Q5_K `native_mmvq_il_pf_kernel`; `mmvq_il_parity`: only IQ4_XS
fails (upstream's, above); GDN `tc->tc PASS h=aea57e39`; first logits of the 71,792-token prompt byte-identical to 0.1.98 at the same
split and slot count (`87501485`), the same answer. SSD tier on the layer split: a 71,855-token conversation written at the stop in 7.8 s
(1,726 MiB, HDD), found after a restart, read back in 10.2 s, the reply after 12.2 s against 29.6 s cold, the same answer. Server suite: 3,976
passed, 15 failed, all upstream's tests (12 send a stub that is not a picture, 3 test Windows paths on Linux). Speed against 0.1.98 (one
start each, `auto` split): 64K 25.42 against 26.14 s, 172K 61.3 against 63.4 s, decode 5,625 against 5,729 ms per 512 tokens.
`pgrep -x strata` does not find the engine (its main thread is named `strata-host`); scripts must look for the command line.

**The layer split is fixed at 23 now.** The cards run with more SMs than before (56 and 56 until 2026-12-30; 60 and 70 on 2027-01-02),
and `auto` moved from 25 to 23 (2026-12-30, 58 and 60 SMs: 64K 25.0-25.2 s, 172K 58.6-58.8 s) and then to 19 with them. 19 is slower here than 23 on every number (the README's settings table).

**No new setting for this box:** of 125 new switches only `STRATA_WIN_LONG_CHUNK` (Windows) is not tied to another model family or card.
Behind Qwen4's `STRATA_Q4_LITE` and useful here: #12533 and #12649, both adapted (the table above). Not adapted: #12801 (a cache for side
requests) works on one card only; #11822 / #11823 (the SSD tier keeps the older copy until the longer one is written, and checks the free
space on every write) are ~1,100 lines against failures this box does not have: 190 writes in the live log since 2026-11-04, none failed,
and 11 TB are free on that disk.

**GPUDirect Storage: works on these cards, not used.** With a shim that registers the video memory, `nvidia-fs` read 51 GiB from the NVMe
drive straight into GPUs 0 and 1 without an error, at most 1.79 GB/s (64 KiB a read, 32 threads); the usual way, drive to RAM to card, gives
1.83 GB/s. That was the limit of the drive's PCIe link at Gen2 x4; at Gen3 x4 it is 1.97 against 2.42 GB/s. All experts of this model
are in RAM already, and RAM to card is ~10 GB/s. Only 64 KiB buffers work: the NVIDIA driver maps each 64 KiB page of video memory for the
drive in its own call (`rm_p2p_dma_map_pages`), the IOMMU hands the addresses out from the top down, and `nvidia-fs` refuses a buffer whose
pages are not in one piece (`DMA Address chunks 2 != GPU Physical address chunks 1`, then an I/O error for that read; the drive is fine).

**The SSD's PCIe link: Gen3 x4 is possible.** The machine starts it at Gen2. A retrain needs the target speed on both ends *and* Perform
Equalization in the port's Link Control 3; without that bit the link stays at Gen2. Direct reads 1.80 -> 2.53 GB/s, no PCIe error in a
38.8 GB checksum, a 4 GiB write (2.98 GB/s) and two engine starts; the start takes 61 / 55 s against 60-67 s. A boot service on the box
(`ssd-gen3`, not part of this repo) sets it after every start and goes back to Gen2 on a fault.

Upstream 0.2.46 (`60ae5d102`, engine 0.1.98), 2026-12-30; 472 commits (0.2.45-0.2.46), merge `037ab04ce`. Most of it is Hy4.1-Flash,
the desktop app, AMD, Metal, Intel Arc and sm_120 work. Four conflict blocks, all in the first patch's files: upstream now deletes an
SSD entry only after a successful read and keeps an entry that RAM refused (`conversation_spill.hpp`, taken, for all of a split's stage
files), and it opens the tier under a new condition (`generate.cpp`, taken without its one-stage limit). Checks: the CPU tests pass
(`conversation_spill_test` 216, `conversation_cache_test` 15,102, `pool_tasks_test` 414 bitwise / 192 NUMA-split,
`arch_defaults_test` too now); sm_75 SASS 3,352 of 4,047 kernels identical to 0.1.96; `mmvq_il_parity`: only IQ4_XS fails (upstream's,
above); GDN `tc->tc PASS h=aea57e39`. First logits of the 71,792-token prompt (CPU share 0, swaps off, the same layer boundary):
**not** identical to 0.1.96 (`21c09748` -> `ecce62c0`; KL 0.0054, the same top token, the 32-token answers differ in their last word),
the same again on a second start. Later the same day the logits turned out to depend on the number of expert cache slots, and the two
engines did not hold the same number, so this is not evidence of a kernel change. The server suite was stopped at 21 % without a
failure: the fork changes no server file.

**One new default is slower here:** the automatic layer split now takes the boundary that holds the most experts
(`strata generate: layer split auto (G2 experts-held)`), K=19 instead of K=25: 64K read 28.28 s, 172K 68.21 s, 5,960 ms per 512 tokens (one
start), against 25.96 / 26.47 s, 61.14 / 61.58 s, 5,520 / 5,439 ms with `STRATA_SPLIT_BY_HELD=0`, which every config needs from now on.
With it 0.1.98 is as fast as 0.1.96 (25.90 / 26.38 / 26.63 s, 60.77 / 61.83 / 62.14 s, 5,532 / 5,429 / 5,558 ms, the same day).
0.2.46 also turns direct copies between the cards off under a Linux IOMMU, and `STRATA_P2P_HANDOFF=1` with them;
`STRATA_PEER_NO_P2P=0` brings them back (not measured; this box has logged no DMAR fault since 2026-11-20).

**PCIe 3.0.** Since 2026-12-30 the two x16 cards run at 8.0 GT/s (before: 5.0). Host to card 6.1-6.2 -> 10.4 GB/s, both cards at once
12.2-12.3 -> 19.6 GB/s, card to card 5.3 -> 10.3 GB/s. Engine 0.1.96, the live settings, against the 0.2.44 gate's two runs of
2026-12-28 on Gen2 (another build of the same version; the link speed must not be switched back, so there is no same-day A/B): 64K read
-5.0 %, 172K -3.4 %, decode the same (means of 3 against 2 starts). Settings chosen on Gen2, tried again on Gen3 with 0.1.98: CPU share
0 (64K 26.74 / 26.70 s, 172K 61.82 / 61.93 s, decode 5,468 / 5,472 ms), `STRATA_PCIE_AUTO_SPLIT=1` (26.46 s, 62.19 s, 5,507 ms) and
`STRATA_PREFILL_LAYER_MAJOR=1` (26.40 s, 61.82 s, 5,411 ms; the prompt path's loan is the same as without it, so it may not be taken) are all
within the start-to-start spread: nothing changed. Every number older than this was measured on Gen2.

Could be adapted to sm_75: `STRATA_MTP_2TIER_VOCAB=1` (a smaller first pass of the draft head, on by default on sm_89 and sm_120, +2.4..+5.4 %
decode there; changes drafts only, needs a multi-tier `draft_vocab.bin`) and `STRATA_SPEC_COST=1` (the draft length by its cost, on by
default from sm_86). The first is not tried here: 1-2 % at best is expected on English and code (the README's fork section says when it
is worth a try, for Russian); the second gave +1 % on 0.2.3, within noise (2026-10-23). Not usable: `STRATA_PF_PRUNE_L39` (one card, no MTP), `STRATA_HC_SOA128_SM75` (q4_lite only).

Upstream 0.2.44 (`464a7bde8`, engine 0.1.96), 2026-12-28, live; 1,672 commits (0.2.32-0.2.44), merge `027431dbf`. Most of it is
new model families (Qwen4-35B-A3B on the main engine, NemoChonk, Muse-Glimmer, Hy4.1, DeepSeek-V4.1), AMD and Intel Arc work. Six
conflicts, all in the patches' files: upstream wrote its own sm_75 GDN scan (`STRATA_GDN_TC75=1`, off by default), so the fork's plan
now sits behind that switch (above); upstream rewrote the SSD tier (peer folders, progress callbacks, idle and stop writes), so the
split patch was put on its new code and the fork's QUIT save dropped. Checks: CPU tests pass (`conversation_spill_test` 214,
`conversation_cache_test` 15,102, `pool_tasks_test` 414 bitwise / 192 NUMA-split) except `arch_defaults_test` (2 AMD `STRATA_PF_FUSED`
checks, upstream's); sm_75 SASS 2,866 of 3,386 kernels identical to 0.1.80. First logits of the 71,792-token prompt: **not** identical
to 0.1.80 (`4f3a9c8f` -> `21c09748`; KL 0.0045, the same top token, the same 32-token answer; no default switch changed, so an
upstream kernel change = the new reference, as at 0.2.0's KL 0.0057). `mmvq_il_parity`: only IQ4_XS fails (upstream's, above). Server
suite: 3,496 passed; the 15 failures and one hang are upstream's tests (an image stub that is not a picture, a 15 s timing limit, two
Monitor page checks, a test stub with `Lock` where the server has `RLock`). Speed gate A N N A: 64K 27.42 / 27.88 s against 27.59 /
27.79 s, 172K 63.04 / 64.58 against 63.65 / 63.85, decode 5,814 / 5,703 against 5,465 / 5,580 ms per 512 tokens (decode -4.1 %, reads
equal). Upstream's new sm_75 table (`STRATA_SM75_PERF`) takes only cards named RTX 20 / TITAN RTX / Quadro RTX / Tesla T, so a CMP
50HX keeps its settings (the table has `STRATA_PA_V2T`, which changes answers). Bitwise on sm_75 but no gain: `STRATA_DQ_FAST=1` +
`STRATA_Q8_V70=1` (64K +0.2 %, 172K +0.1 %, decode in noise), `STRATA_HMMA_GROUPED=1`; not bitwise: `STRATA_SELECT_SIMT=1`. The new
sm_80 defaults (`HC_BF16TC`, `K256_CPASYNC`, `PF_GEMM_W8A8`, `PA_I8_TR`, `VHEAD_BITPLANE`) need sm_80 instructions or the RTX 30
build. No NUMA change for AVX-only CPUs.

Upstream 0.2.31 (`53f58154d`, engine 0.1.80), 2026-12-14, live; 1,314 commits (0.2.26-0.2.31), merge `e24776e5d`. Most of it is
Qwen4 / q4_lite, Intel Arc (SYCL), RDNA2/3 and Strix Halo, sm_120 / sm_86 kernels and drafting work. Four conflicts, all in the
patches' files: `gdn_tc.cuh` / `kernels.cu` (upstream's new 8-column GDN TC scan, `448007c99`, sits beside our sm_75 one-buffer
plan; its new check "the binary has sm_80 code, else no TC scan at all" would have turned our sm_75 scan off, so it skips the sm_75
plan), `generate.cpp` (the SSD tier stays on for a layer split, with upstream's new loop key) and `conversation_spill.hpp` (upstream
took the index tag `SPM2` for its loop key, so a split entry's index is `SPM3` now). Checks: sm_75 SASS against 0.1.73 - 2692 of
3092 kernels identical (the prompt expert, route and HC kernels changed); first logits byte-identical (sha `4f3a9c8fa6bef882`, the
same since 0.1.69), same answer; `mmvq_il_parity` OK bitwise (default and `--pf 0..6`); GDN `tc->tc PASS h=aea57e39`; the
conversation suites, `pool_tasks_test` (414 bitwise comparisons, 192 NUMA-split) and `expert_layout_test` pass; the server suite
2820 passed, 27 skipped. Speed gate `A N C C N A` (C = N + the bitwise switches below): 64K 27.49 / 28.33 s (A) against 27.84 /
28.28 s (N), 172K 63.61 / 65.43 against 64.59 / 65.10, decode 5686 / 5706 against 5621 / 5600 ms per 512 tokens: equal.
Ported from the sm_70 / sm_75 / sm_80 / NUMA work, measured: upstream's opt-ins that are plain CUDA (no cp.async, no sm_80 MMA) were
checked on sm_75 for bitwise output, then for speed. Bitwise and faster, now in the live config: `STRATA_GDN_NORM_WARP=1`,
`STRATA_PF_FUSE_COMBINE_WRITE=1`, `STRATA_PF_FUSE_INJECT=1`, `STRATA_ROUTER_WIDE=1` (64K -1.5 %, 172K -1.4 %, decode the same; the
README's settings table). Bitwise, no gain: `STRATA_RESIDENT_PLAN_FAST=1`, `STRATA_GR_DOWN_RPW=2`. Not bitwise: `STRATA_PF_SG_DOT=1`.
Not taken: Volta's `STRATA_PF_WMMA` (FP16 activations, other answers), the Volta prompt-attention K/V union (`5c92a5cb7`; the Turing
kernels already have their own two-blocks-an-SM plan), the 8-column GDN scan (cp.async and 86 KB of shared memory: sm_80+),
`STRATA_NV8211=1` (upstream's review: sm_75 answers change, plain decode -1.2 %). No NUMA change for AVX-only CPUs (the new CPU
work is AVX-512 and Q4S). Worth a separate test: a hand-tuned layer split instead of `auto` (upstream's community run on 3x RTX
2080 Ti, Flash-Next IQ2_XS: +18.7 % at 30K; answers change with the split). The engine version change makes the SSD tier refuse
its saved conversations once.

Upstream 0.2.25 (`781d7d55a`, engine 0.1.73), 2026-12-04; no conflicts (merge `6d16224e4`, 744 commits). Most of it is a
new model family (Ling-3.2-Air: its own engine under `engine/src/ling32`, off by default), Inkling-2 and Intel Arc (SYCL /
Battlemage) work. On our path: one engine change, the CPU expert pool's stall fix (`af34ea030`, issue #35: a worker that
sleeps through the prefetch no longer runs it; the pool used to abort the engine after 60 s). The pool is on our path (the CPU
prompt share, `STRATA_NUMA_ARENA=1`); the fix also prints the thread table and every pool thread's stack when the pool stalls.
`pool_tasks_test` passes here (414 bitwise comparisons, 192 of them in NUMA-split mode). Checks: sm_75 SASS against 0.1.72 -
3092 of 3092 kernels identical; first logits byte-identical (sha `4f3a9c8fa6bef882`, the same since 0.1.69), same answer;
`mmvq_il_parity` OK bitwise (default and `--pf 0..6`); GDN `tc->tc PASS h=aea57e39`; the conversation suites,
`pool_tasks_test` and `expert_layout_test` pass; the server suite 2617 passed, 27 skipped. Speed gate `A N N A`: 64K 27.39 /
28.28 s against 27.85 / 28.13 s, 172K 62.89 / 65.17 s against 64.32 / 64.61 s, decode 5612 / 5696 ms per 512 tokens against
5670 / 5717 ms: equal (the expert arena landed 14-19 % in the slow memory channel across the starts). Nothing to port from the
sm_70 / sm_75 / sm_80 work: the tensor-core prefill on Turing (`175d8a7ec`, `mma16816` as two `mma.sync m16n8k8`) and on Volta
is Ling's kernels (KDA, absorbed MLA, exact integer weights) and uses the idiom our own GDN TC patch (#4876) already has;
the new MLA latent attention kernel with its sm_80 tensor-core paths is for Ling and Hy4 (absorbed MLA), not for Flash-Next.
The version change makes the engine refuse the saved conversations of the SSD tier once (the tier was empty at the deploy).

Upstream 0.2.24 (`03bb4f48b`, engine 0.1.72), 2026-12-02, live; no conflicts. Most of it is the GUI, Hy4-Flash on CUDA (its own clean-room
kernels) and Inkling-2 (`--kv auto` = FP8 on NVIDIA for Inkling only; we pass `--kv int8`). On our path: the vendored llama.cpp
(`third_party/strata-llama`) is gone (the older-CPU `STRATA_ISA_FLOOR=avx` build and `third_party/strata-ggml` stay; the AVX1 expert
kernels `iq_avx1` / `kq_avx1` / `q2_avx1` / `dot_avx` are unchanged); the clean-room rewrite replaced the AVX2 / AVX-512 / NEON tiers,
`dequant.hpp`, `dp4a.hpp` and the YaRN math (now `rope_yarn_math.hpp`, same formulas). sm_75 SASS against 0.1.70: 3059 of 3086
identical; changed: the rope kernels (10, YaRN rewrite), 8 `native_mmvq_il_pf_kernel` (no source change) and the peer-mode kernels (unused
here). Exact check with the live config (YaRN 393K, int8 K/V, CPU share 0, swaps off, 71,792-token prompt): first logits byte-identical old
/ new (sha `4f3a9c8fa6bef882`, the same as on 0.1.69), same answer. `mmvq_il_parity` OK bitwise (default and `--pf 0..6`); `--bench --pf 0`
old / new = noise (+0.0..+0.8 %, unchanged formats alike). GDN `tc->tc PASS h=aea57e39`, the conversation suites and `expert_layout_test`
pass. Not taken: the autonomous dual-GPU peer decode (#7310, sm_120 only; peer mode is 2.5x slower than the layer split here). Useful for
tests: `--deterministic` (opt-in; same prompt, same tokens: misses on the GPU, no CPU prompt share, fixed draft windows).

Upstream 0.2.23 (`8db8753d5`, engine 0.1.70), 2026-11-29, live; no conflicts. Almost all of it is Inkling-2 (DFlash 2 on every
backend, RTX 50 / R9700 / Strix Halo / Intel Arc / M5 sets). On our path: the Turing series is on by default now (#7041, #7076;
we already set `STRATA_SM75_PERF=1`); the 4-row CPU dots are on from 2 tokens per expert (#7075), but they exist only for AVX2 /
AVX-512 and only for Q8_0 / Q4_K / IQ4_XS, and our experts (IQ3_XXS / IQ2_S gate-up, IQ4_NL / Q2_0 down) already take the AVX1
multi-token kernels (`iq128_*`, the weights decoded once for all the tokens of a call): nothing to port. The GGUF stage-pool
fix (34cf13848) is in. sm_75 SASS against 0.1.69: 3080 of 3086 kernels identical; the 6 others are `native_mmvq_il_pf_kernel`
Q4_K / Q5_K / IQ4_XS instantiations with a new instruction order (no source change: `sm75_series.hpp`, which the file includes,
changed only in host code). `mmvq_il_parity` OK bitwise (default and `--pf 0..6`); `--bench --pf 0`, 744 cases, new against the
mean of two old runs around it: changed formats +0.4..+0.7 %, unchanged Q3_K / Q6_K +0.2..+0.4 % = noise. GDN `tc->tc PASS
h=aea57e39`, the conversation suites pass.

Upstream 0.2.22 (`c23477403`, engine 0.1.69), 2026-11-26, live; no conflicts. No speed gate: no CUDA kernel or decode change on our
path (sm_75 SASS of the new binary against 0.1.67: 3086 of 3086 kernels identical). GDN `tc->tc PASS h=aea57e39`,
`mmvq_il_parity` OK (GPU 0), the conversation suites pass. New opt-in `STRATA_SPLIT_LEND_RESERVE`
(#7089) acts only on a RAM-budgeted expert copy; ours is the whole-pack arena, so it does nothing here. Server: a request that
names no sampling gets the model card's sampling again under `--mtp` (#7070; greedy stays for Qwen3.6 only); our config sets
`--conversation-cache-mib`, so the RAM-sized cache (#7044) does not apply.

Upstream 0.2.21 (`d46f5f268`, engine 0.1.67), 2026-11-24. Gate `A N N A` against 0.1.66: 64K 28.23 / 28.24 s
against 27.71 / 28.24, 172K 65.24 / 65.53 against 64.00 / 65.31, ms per verify window 30.02 / 29.73 against 30.17 / 30.16:
equal. GDN `tc->tc PASS h=aea57e39`, `mmvq_il_parity` OK, the conversation suites pass.

## Dropped (measured, not carried)

The older-copies rule of the conversation cache (#3404, closed: no copy dropped by any rule in a 2 h multi-agent
session); `STRATA_IQ4_W4A8` on sm_75 (#5498, went with upstream's MMQ path in 0.2.16); the fork's own disk tier (#1937,
replaced by upstream's SSD tier); Volta's `STRATA_GR_V70` widened to sm_75 (bitwise, 0.5-1 % slower); `STRATA_DOWN_SUB8`;
the Monitor's disk row; faster AVX1 CPU expert kernels (2026-12-02: the CPU experts are off the critical path here: with the
`iq128` kernels off, 1.5-3x slower, 64K +0.9 %, 172K +0.2 %, ms per verify window +0.6 %, all inside the run-to-run spread). Settings measured and not used are in the README's table notes and in the tagged history.
