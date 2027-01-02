<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

## This fork: Strata on 2x CMP 50HX

[xrip/Strata](https://github.com/xrip/Strata) is [Niko1221/Strata](https://github.com/Niko1221/Strata) with three patches and one start-up fix
(upstream's SSD tier of the conversation cache on a layer split, #6288; the one-buffer plan of the tensor-core GDN scan behind
upstream's `STRATA_GDN_TC75=1` on sm_75, #4876; 5-8 row decode windows on the interleaved kernels, #5137) and the settings measured fastest on one box: 2x Xeon E5-2670 v2 (AVX only, 2 NUMA
nodes), 80 GB DDR3-1866, 2x CMP 50HX (Turing sm_75, 20 GB) on a layer split over PCIe 3.0 x16 (2.0 until 2026-12-30), a third CMP 50HX
(10 GB, PCIe x1) for pictures. The model: [Swift 1.5 Qwen3.8-Flash-Next GSQ-RCO IQ3_S](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
with an FP8 per-layer token table made from Qwen's FP8 checkpoint (`tools/ple_fp8_pack.py`) in place of the GGUF's
IQ4_NL one. The rest of this README is upstream's; the patches, the build and the syncs are in [docs/FORK.md](docs/FORK.md).

**Gain over upstream** (upstream 0.2.11, engine 0.1.57, 2026-11-05; the same model files; each start with the page cache dropped, a 64K
and a 172K prompt read cold, then 6 x 512 tokens of decode at ~8K context; ranges are two starts, interleaved U L L U):

| | 64K prompt | 172K prompt | Decode | ms per verify window |
|---|---:|---:|---:|---:|
| Stock upstream: no fork env, the engine's own pool size (18 here), `--prefill auto` | 45.55-45.84 s (1,441 tok/s) | 127.5-128.2 s (1,349 tok/s) | 74.3-75.0 tok/s | 37.7-38.1 |
| This fork + this config without the prompt switches (see the settings below) | 30.26-30.33 s (2,173 tok/s) | 70.41-70.47 s (2,449 tok/s) | 84.1-85.0 tok/s | 32.1-32.9 |
| This fork + the live config (with the prompt switches; a later run, whose arm without them read 30.04 s / 70.10 s) | 29.08-29.33 s (2,255 tok/s) | 67.23-67.47 s (2,561 tok/s) | 84.7-85.2 tok/s | 32.9 |
| **Live config faster than stock** | **+56 %** (36 % less time) | **+90 %** (47 % less time) | **+14 %** | 13 % less |

The longer the prompt, the bigger the gain: a 172K prompt that takes stock Strata 2 min 8 s is read here in 1 min 7 s.
**Now** (2027-01-02): upstream 0.2.49 (engine 0.1.101) with the patches and this config, the cards on PCIe 3.0 and with 70 and 60 SMs
enabled: 64K read 24.7-24.8 s, 172K 58.2-58.4 s, ~10 ms per token at 8K (5.2-5.3 s per 512 tokens; docs/FORK.md has the gate and the gain from PCIe 3.0, 3-5 % on reads; the table is from PCIe 2.0; every earlier one is in the tag `fork-main-2026-11-24`). Both arms of the table keep the same model and
capacity settings (393K context with YaRN, MTP drafts, int8 KV, the conversation cache, pictures on the third card); stock
upstream ran `STRATA_GDN_TC=1`, which left sm_75 on the old scan (0.2.37+ has its own sm_75 scan behind `STRATA_GDN_TC75=1`, off by default). Decode of one config moves ~2 % from start to start
here (where the expert memory lands in RAM).

The engine is built from `engine/` (`-DSTRATA_ISA_FLOOR=avx`, `-DCMAKE_CUDA_ARCHITECTURES=75`); the server is `terminal/serve/server.py`. The config (`strata-swift-iq3_s-fp8ple.json`):

```json
"gpu": [0, 1], "layer_split": "23",
"env": {"STRATA_BF16_TC": "1", "STRATA_PREFILL_CPU_SHARE": "auto", "STRATA_PREFILL_CPU_SHARE_MAX": "4096",
        "STRATA_SM75_PERF": "1", "STRATA_EXP_MODE": "8",
        "STRATA_SIDE_MIXER": "2", "STRATA_ATTN_DAILY": "1", "STRATA_B6_MMVQ_ROWS": "1",
        "STRATA_SPLIT_MTP_BATCH": "1", "STRATA_PREFILL_LAYER_MAJOR": "0", "STRATA_GDN_TC75": "1",
        "STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_ROUTE_PRIOR": "0", "STRATA_PCIE_AUTO_SPLIT": "0",
        "STRATA_P2P_HANDOFF": "1", "STRATA_PREFILL_WARM": "0", "STRATA_NUMA_ARENA": "1",
        "STRATA_PF_GROUP_SCRATCH": "1", "STRATA_PF_HC_REGION": "1", "STRATA_KV_PREFETCH": "1",
        "STRATA_PREFILL_ROUTED_STREAM": "1", "STRATA_MTP_ROOM_MIN": "16384", "STRATA_PREFILL_RING": "256",
        "STRATA_GDN_NORM_WARP": "1", "STRATA_PF_FUSE_COMBINE_WRITE": "1", "STRATA_PF_FUSE_INJECT": "1",
        "STRATA_ROUTER_WIDE": "1", "STRATA_SPLIT_BY_HELD": "0",
        "CUDA_ENABLE_COREDUMP_ON_EXCEPTION": "1", "CUDA_ENABLE_LIGHTWEIGHT_COREDUMP": "1",
        "CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION": "0", "CUDA_COREDUMP_FILE": "/mnt/hdd12tb/cuda-core/core_%t_%p.nvcudmp"},
"args": ["--pack", ".../packs/swift-iq3_s", "--native", ".../Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
         "--ple-gguf", ".../ple/ple-fp8.gguf", "--expert-profile", ".../terminal/data/expert-profile.bin",
         "--pool-workers", "19", "--expert-cache", "auto", "--prefill", "auto:16384",
         "--spec", "4", "--spec-min-p", "0.5", "--mtp", ".../mtp/rt",
         "--max-context", "393216", "--rope-scaling", "yarn", "--rope-scale", "1.5", "--yarn-orig-ctx", "262144",
         "--kv", "int8", "--kv-resident", "32768",
         "--conversation-cache-mib", "10240", "--conversation-cache-slots", "16", "--conversation-cache-min-tokens", "32768",
         "--conversation-cache-min-free-mib", "1536",
         "--conversation-spill-dir", "/mnt/hdd12tb/conversation-spill", "--conversation-spill-persist",
         "--conversation-cache-rewind-keep", "8192",
         "--prompt-cache-spread", "--prompt-cache", "8", "--vision"],
"vision": {"exe": ".../build-vision-cuda/bin/strata-vision", "gpu": true, "cuda_device": 2, "threads": 20, ...},
"sampling": {"presence_penalty": 1.5}
```

What each setting does and what it gave here (each measured on the version of its date; the table above is all of
them together):

| Setting | What it does | Measured on this box |
|---|---|---|
| Swift 1.5 IQ3_S (the model: `--pack`, `--native`) | the fine-tune's IQ3_S quant (78 GiB, experts 46.8 GiB) | against its IQ3_XXS (40.0 GiB of experts): 64K read -15 %, decode -11 %, because 17 % fewer experts fit the cards (2026-11-04) |
| `--ple-gguf .../ple-fp8.gguf` | the per-layer token table in FP8 from Qwen's FP8 checkpoint, not the GGUF's IQ4_NL one | speed the same (64K read 1,927 against 1,925 tok/s, 2026-11-04); per-row error 7.60 % -> 2.64 % against the BF16 table (upstream's measurement, docs/DETAILS.md). The GGUFs' own tables are cut out on this box, so the flag is required here |
| `--expert-cache auto`, `--expert-profile .../expert-profile.bin` | as many experts in each card's VRAM as fit (here 8,715 + 7,054 slots, 64 % of the 24,576), filled at start with the ones this box used most (the profile is saved while it runs) | the cache size is the main decode factor here (Swift IQ3_XXS against IQ3_S above); the profile itself was not measured as its own A/B |
| `--spec 4`, `--spec-min-p 0.5`, `--mtp .../mtp/rt` | the MTP draft layer proposes up to 4 tokens a step and the model checks them in one pass; 0.5 is setup's confidence threshold | not an A/B; the live log of 2026-11-24 (316 requests, 252,708 tokens): 76.4 % of the drafts accepted, 3.08 tokens per verify window, 90 tok/s on average |
| `--kv int8`, `--kv-resident 32768` | K/V as int8 codes (half of FP16's memory); each QSA layer keeps 32,768 cells in VRAM and the whole K/V in pinned RAM, so the VRAM goes to expert slots | capacity: the 393K context fits beside the expert cache; not measured as its own A/B |
| `--conversation-cache-min-free-mib 1536` | the RAM floor for parking and restoring conversations (default 2,560 MiB); the engine and its arena use ~55 GB of the 80 | more parks fit in this box's RAM; not measured as its own A/B |
| `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1` and the other `CUDA_*COREDUMP*` | a lightweight GPU core dump to the HDD when a kernel faults, to find the rare "layer N never rang" verify crash (upstream #5629) | no speed effect; diagnostics only |
| `STRATA_BF16_TC=1`, `STRATA_PREFILL_CPU_SHARE=auto` | BF16 projections on the FP16 tensor cores (opt-in on Turing); the CPU computes the experts few prompt tokens route to while the GPUs do the rest (in chunks up to `STRATA_PREFILL_CPU_SHARE_MAX`, default 1,024) | prompt 708 -> 792 tok/s, +12 % (2026-10-10) |
| `STRATA_SM75_PERF=1`, `STRATA_EXP_MODE=8` | the bitwise Turing decode kernels and the grouped expert kernel (opt-in upstream) | decode 72.6 -> 80.0 tok/s, +10.3 % (2026-10-12) |
| `STRATA_SIDE_MIXER=2`, `STRATA_ATTN_DAILY=1`, `STRATA_B6_MMVQ_ROWS=1` | upstream's exact sm_86 decode switches, on sm_75 | decode 75.0 -> 77.1 tok/s, +2.8 % (2026-10-19) |
| `--pool-workers 19` | CPU expert workers on both sockets, one per physical core except the host thread's | against 0.2.0's 9 (the host's socket only): decode 65.5 -> 75.1 tok/s, +14.6 % (2026-10-19); 0.2.11 picks 18 by itself here, 19 against 18 not measured |
| `STRATA_SPLIT_MTP_BATCH=1` | on a layer split, the draft layer's prompt K/V in one batched pass on CUDA1, not 8 rows at a time | 64K prompt -4.3 %, decode same (2026-10-28) |
| `STRATA_PREFILL_LAYER_MAJOR=0` | keeps the chunked prompt path; 0.2.7's layer-by-layer path streams the experts over PCIe 2.0 (upstream's default since 0.2.10; kept as a pin) | forced on: 64K prompt 53.0 s against 30.5 s (2026-10-28) |
| `STRATA_GDN_TC75=1` (upstream's switch since 0.2.37; the second patch puts the one-buffer plan behind it; before 0.2.44 the fork's own `STRATA_GDN_TC=2`) | the prompt's DeltaNet recurrence on the tensor cores on sm_75 (not bitwise against the old scan, upstream's rounding) | recurrence 11.2 -> 5.1 ms a layer at 8K; prompt reads of 4-46K tokens 6 % faster than 0.2.8 (2026-11-01). Against upstream's own 4-tile sm_75 kernel: the same bits, 64K read -2.6 %, 172K -2.0 % (2026-12-28, P U U P) |
| `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_ROUTE_PRIOR=0` | the model's own routing, so the answers stay exact (`ROUTE_PRIOR` is off by default since 0.2.8; `TAIL_SKIP` also defaults off upstream since 0.1.63) | the tail skip gave no speed here |
| `STRATA_PREFILL_WARM=0` (since 0.2.19) | no cuBLAS warm-up at the engine's start: 0.2.19 added it on CUDA, and its workspace takes GPU1 69 expert slots (6,987 instead of 7,056) | decode -1.8 % against 0.2.19 as shipped, back to the 0.2.18 speed; reads within 1 % (2026-11-22, N D W WD WD W D N); only the first prompt after a start skips the warm-up |
| `STRATA_P2P_HANDOFF=1` (since 0.2.17, upstream #6023 opt-in) | the layer split's hand-off buffers sit in the next card's VRAM, written over P2P (a PHB path here, PCIe Gen2 x16), not through pinned host memory | 64K read -0.6 %, decode -0.9 %, 172K unchanged (2026-11-20, N H H N); `STRATA_L2_PF=1` and `STRATA_PREFILL_CPU_SHARE_NT=1` of the same release measured neutral-to-worse here, `STRATA_POOL_DEP` (on by default) neutral |
| `--prefill auto:16384` | 16,384-token prompt chunks (a bare `auto` keeps 8,192 on a layer split; upstream raises it to 32,768 only on cc 8.0+ single cards) | 64K cold read 34.59 -> 30.21 s (-12.7 %), 172K 87.93 -> 70.40 s (-19.9 %), decode same within noise (2026-11-05); `auto:32768` and `auto:20480` leave an 8-slot ring here and are slower. Like any chunk size change, not bit-exact against 8K (upstream's 0.2.11 notes: near-tie block choices) |
| `STRATA_PREFILL_CPU_SHARE_MAX=4096`, `STRATA_PREFILL_RING=256` (since 0.2.16; the ring 384 -> 256 later the same day) | the no-MMQ prompt path sizes its staged-chunk buffers up to this limit and takes a 512-slot ring by itself; these keep its loan of cache slots at 0.2.14's | 64K read 29.78 -> 28.58 s, 172K 68.0 -> 65.4 s, ~8K prompt 11.1 -> 9.3 s (2026-11-19, N S S N): 0.2.16 then reads as 0.2.14.1 did, ~8K prompts 12.5 % faster; ring 256 against 384: 64K 28.31 against 28.54 s (-0.8 %), the rest the same; a share limit of 8192 made ~8K prompts 18 % slower |
| `--conversation-cache-rewind-keep 8192` (upstream opt-in) | an agent sends the history back without the model's reasoning, so each next turn resumes a little before the end of the live conversation; without it the engine first parks (copies) the whole conversation, with it the reasoning past the resume point is dropped and nothing is copied. The output does not change (a park only reads) | at 49K context the next turn's prompt part 1.1-1.4 s -> 0.28-0.34 s (2 starts each); the live log had 451 such turns within 8,192 tokens, 1,718 s of parks (median 3.6 s at 100K+) |
| `STRATA_PF_GROUP_SCRATCH=1`, `STRATA_PF_HC_REGION=1`, `STRATA_KV_PREFETCH=1`, `STRATA_PREFILL_ROUTED_STREAM=1`, `STRATA_MTP_ROOM_MIN=16384` (the prompt switches) | upstream opt-ins, all on in the [Speedy](https://github.com/DevDock-AI/Speedy) fork: prompt buffers that hold one expert group, the hyper-connection scratch in the shared region, the next layer's KV upload beside the compute, no copy of an expert no token routes to, the draft layer's experts lent to the prompt ring on reads of 16K+ | 64K read 30.04 -> 29.20 s (-2.8 %), 172K 70.10 -> 67.35 s (-3.9 %), decode the same (2026-11-05); the same greedy answers (2K / 20K / 70K prompts, CPU share fixed, swaps off) |
| `STRATA_GDN_NORM_WARP=1`, `STRATA_PF_FUSE_COMBINE_WRITE=1`, `STRATA_PF_FUSE_INJECT=1`, `STRATA_ROUTER_WIDE=1` (since 0.2.31, upstream opt-ins; the first two are on by default only on desktop sm_120) | the prompt's DeltaNet output norm one warp a row; the MoE combine fused into the hyper-connection write; the next half's inject product fused into that write; the router projection of 17+ tokens in one launch | bitwise: first logits and a 32-token greedy answer identical to 0.2.31 without them (71,792-token prompt, CPU share 0, swaps off). 64K read 28.32 -> 27.89 s (-1.5 %), 172K 65.27 -> 64.39 s (-1.4 %), decode the same (2026-12-14, N P P N); every run with them read 172K faster than every run without (8 starts). `STRATA_PF_SG_DOT=1` changes the answers; `STRATA_RESIDENT_PLAN_FAST=1` and `STRATA_GR_DOWN_RPW=2` are bitwise but gave no decode gain (not used) |
| `STRATA_NUMA_ARENA=1` (since 0.2.20, upstream opt-in) | each expert's rows are placed on the NUMA node whose CPU workers read them (half on each socket), before the arena is pinned; 4 KB pages, ~3-5 s more at start | decode -4.4 % per 512 tokens against 0.2.20 without it, reads the same (2026-11-24, A N P M V V M P N A) |
| `"sampling": {"presence_penalty": 1.5}` | a default for requests that set no penalty (Claude Code sends no sampling): the model card's 1.0 / 0.95 / 20 plus a presence penalty over the last 64 tokens. Long agent sessions (230K+ tokens of hex-byte comparisons) fell into a `= = =` thinking loop that ran to the client's max_tokens, and the client sent the loop back, so it repeated | replay of a real looping conversation (232,068 tokens, engine 0.1.69, 2026-11-27): from inside the loop 0 of 8 runs got out without it, 7 of 8 with it; just before the collapse 3 of 8 against 8 of 8 closed their thinking; from the clean prompt 0 loops in 30 runs either way, thinking about a third shorter with it. Answer quality not scored |
| `STRATA_PCIE_AUTO_SPLIT=0` | keeps the CPU/PCIe miss share of a layer split at the probe's 0.17; 0.2.11 refines it from the CPU pool (0.25-0.30 here) | 0.2.11's rule: decode 84.4 -> 83.3 tok/s, -1.3 % (2026-11-05, Swift IQ3_S) |
| `STRATA_SPLIT_BY_HELD=0` (since 0.2.46) | the automatic layer split weighs time per layer as before 0.2.45 (K=25 here), not only the number of experts held (K=19); no effect while the split is fixed (next row) | without it 64K read 28.28 s against 25.96-26.47 s, 172K 68.21 against 61.14-61.58 s, decode 5,960 against 5,439-5,520 ms per 512 tokens (2026-12-30, one start against two) |
| `"gpu": [0, 1]`, `"layer_split": "23"` (since 2027-01-02, before: `auto`) | the two x16 cards share the layers, the 60-SM card runs the first 23 and the 70-SM card the other 25; `auto` prices decode only and takes 19 now that the cards differ. The x1 card is left out (upstream's setup offers it as a helper) | against `auto`: 64K read 25.42 / 26.42 -> 24.80 / 24.70 s (-4.5 %), 172K 61.3 / 64.1 -> 58.4 / 58.2 s (-7.0 %), decode 5,625 / 5,681 -> 5,234 / 5,349 ms per 512 tokens (-6.4 %) (2027-01-02, N S S N). A helper cache on the x1 card: decode 34-108 % slower (2026-10-18) |
| `--max-context 393216`, `--rope-scaling yarn --rope-scale 1.5 --yarn-orig-ctx 262144` | a 393,216-token context: YaRN stretches the model's trained 262,144 positions 1.5x (setup writes the same for this length) | not measured here; upstream's run (RTX 5080, IQ3_S, YaRN factor 2): at 293K tokens the loss 2.22 -> 2.04 nats a token against no scaling (docs/DETAILS.md) |
| conversation cache (`--conversation-cache-mib 10240`, `--conversation-cache-slots 16`, `--conversation-cache-min-tokens 32768`) + `--conversation-spill-dir` + `--conversation-spill-persist` (the first patch: upstream opens the SSD tier on one stage only) | parked agent conversations stay in RAM, then on the HDD, and survive a restart (since 0.2.44 upstream's own idle and stop writes put them there) | 165,558 tokens back after a restart in 8.4 s against a 66.1 s cold read, the same answers (2026-11-19); the same e2e PASSes on 0.2.17 (QUIT save 8.8 s, back in 3.0 / 3.5 / 9.8 s, 2026-11-20) and on 0.2.18 (kept 5.7 GiB, back in 2.7 / 3.2 / 8.4 s, 2026-11-22); earlier tier: 286,199 tokens from the HDD in 41.7 s, cold ~136 s |
| `--prompt-cache-spread`, `--prompt-cache 8` | after an agent edits its history, the read restarts near the edit | a 196K conversation reused 187,696 tokens, not a ~100 s re-read |
| picture reader on CUDA 2 (`--vision`, the config's `"vision"`) | the x1 card reads pictures; layers on it were slower | a picture 2.8 s -> 0.18 s (2026-10-18) |

**If you talk to the model in Russian and it answers in Russian**, try the Cyrillic draft vocabulary. The default file has almost no
Cyrillic tokens, so the draft layer can guess almost nothing in Russian text. Add to the config:

```json
"args": [..., "--mtp-draft-vocab", ".../terminal/data/draft_vocab_cyrillic.bin"],
"env": {..., "STRATA_MTP_2TIER_VOCAB": "1"}
```

The first line lets it guess Russian words too; the second (since 0.2.32) keeps the shorter English and code list until a Cyrillic token
appears. The model still checks every guess. Upstream measured Russian 180.0 -> 227.6 tok/s with the Cyrillic file (RTX PRO 5000, IQ3_S,
docs/DETAILS.md); on this box Russian text is not measured, and English and code gained 1.8 % with the file alone, within noise
(2026-11-03). The cost: Chinese, Japanese and Korean text gets almost no guesses, and conversations saved on the SSD tier before the
change are read again from the start.

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | Compact (11.49 GB · 12 GiB card), Balanced (22.64 GB · 24 GiB card), Ultra (28.08 GB · 32 GiB card) |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | Q3\_K\_XXS (14.46 GB), Q3\_K (16.61 GB), Q3\_K\_XL (18.77 GB), Q4\_K\_S (20.92 GB), plus IQ2\_S, Q2\_K\_XL, IQ3\_XXS, IQ3\_S |
| **Unsloth · Dynamic v3.5 (and v2)** | UD-IQ2\_XS, UD-Q2\_K\_XL, UD-IQ3\_XXS, UD-IQ4\_XS, UD-Q4\_K\_M, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, UD-Q8\_K\_XL (dual v3.5 + v2), plus extended UD/Q8 catalog |

Built-in companions: **MTP / DFlash-2 drafter** (on by default), **Vision** (dynamic elastic GPU vision across all VRAM sizes), and optional **Loop (2 steps)** adapter.

Every pack starts on a 6 GiB graphics card or a 16 GiB Mac, supports automatic 2-GPU Tensor Parallelism (`TP=2`) on matched NVIDIA cards, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Model guide](docs/QWEN4_35B.md)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (26.21 GiB), IQ2\_XS (28.95 GiB), IQ2\_S (31.71 GiB), IQ3\_XXS (34.47 GiB), IQ3\_S (37.22 GiB) |
| **Strata** | Ultra (47.22 GiB · full 4.25-bit MXFP4), Compact (35.53 GiB), plus Kujirachan CHiPS-Abliterated Ultra & Compact |
| **Community GGUF / Safetensors** | Unsloth UD-Q4\_K\_XL (49.72 GiB native MXFP4, streams on 24 GB Macs), Q4\_K\_M, MXFP4\_MOE, Q8\_0, official BF16 + MXFP4 |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB, on by default on supported GPUs) and **Pixtral Vision** (1.62 GiB, native GPU on NVIDIA, AMD, and Apple Silicon).

Starts on an 8 GiB graphics card with RAM or SSD overflow, supports automatic 2-GPU Tensor Parallelism (`TP=2`), continuous text batching (`--parallel 1..4` on CUDA), and up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4.1-Flash</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (41.36 GiB), IQ2\_S (50.38 GiB), Q2\_K\_XL (54.88 GiB), Q3\_K\_S (63.95 GiB) + shared BF16 (118.0 GiB) or compact IQ4\_NL (33.19 GiB) Engram |
| **AngelSlim GGUF** | IQ2\_CH (58.43 GiB), IQ2\_AH (66.72 GiB), Q4\_K\_M (97.78 GiB) + shared FP8 Engram (59.01 GiB) |
| **Xylolabs GGUF** | IQ2\_M (52.40 GiB), IQ3\_XXS (60.43 GiB), IQ3\_S (67.28 GiB), IQ4\_XS (80.97 GiB) + shared IQ4\_NL Engram (33.19 GiB) |
| **Legacy Hy4.0 `.strata`** | Local SQ-64, SQ-96, SQ-128 packs remain supported |

Built-in companions: **DFly2.1 drafter** (`Q8_0`, on by default) and **Vision** (`mmproj-Q8_0`, 748 MiB). Runs across NVIDIA, AMD, Intel Arc, and Apple Silicon with up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) · [AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · [Xylolabs GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc (Windows), and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [Model guide](docs/DEEPSEEK41.md)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS (14.60 GiB), UD-Q5\_K\_XL (20.28 GiB), UD-Q6\_K\_XL (24.44 GiB), Q8\_0 (27.58 GiB), BF16 (51.90 GiB), plus extended UD catalog |
| **Meta** | INT4-Q4\_K (14.61 GiB) |
| **Kujirachan** | CHiPS-Abliterated GSQ-RCO & Unsloth variants |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (`mmproj-Q8_0`, 1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Model guide](docs/MUSE_GLIMMER.md)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **ISTA-DASLab · GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

Built-in sidecars: **DFlash-2 drafter** (0.55 GB) and **Vision** (0.64 GB).

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

> [!IMPORTANT]
> **Official Download Sources Only:** Strata has **no standalone download website**. Download Strata only from:
> - **GitHub Releases:** [github.com/Niko1221/Strata/releases](https://github.com/Niko1221/Strata/releases/latest)
> - **Windows WinGet:** `winget install Niko1221.Strata`
> - **Docker (GHCR):** `ghcr.io/niko1221/strata`
> - **Model weights:** Official [huggingface.co/strata-engine](https://huggingface.co/strata-engine) and SHA-256-pinned repositories linked above (plus ModelScope mirrors verified by Strata's built-in checksums)
>
> Third-party lookalike websites using Strata's name (such as `strata-ai[.]net`) are **not affiliated with Strata** and have been reported distributing malware. Never run shell or PowerShell commands from untrusted websites or unknown tracker comments.

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>Files: `Strata-0.2.49-windows-x64-setup.exe` · `Strata-0.2.49-linux-x86_64.AppImage` · `Strata-0.2.49-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/maxsun-logo-white.png"><img src="docs/media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<a href="https://github.com/wengzhiwen"><img src="https://images.weserv.nl/?url=github.com/wengzhiwen.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="wengzhiwen" title="wengzhiwen"></a>
<a href="https://github.com/philosopherkk"><img src="https://images.weserv.nl/?url=github.com/philosopherkk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="philosopherkk" title="philosopherkk"></a>
<a href="https://github.com/hassanhabib"><img src="https://images.weserv.nl/?url=github.com/hassanhabib.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hassanhabib" title="hassanhabib"></a>
<a href="https://github.com/tori3ama"><img src="https://images.weserv.nl/?url=github.com/tori3ama.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tori3ama" title="tori3ama"></a>
<a href="https://github.com/ChihweiLHBird"><img src="https://images.weserv.nl/?url=github.com/ChihweiLHBird.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ChihweiLHBird" title="ChihweiLHBird"></a>
<a href="https://github.com/tinokahnefend"><img src="https://images.weserv.nl/?url=github.com/tinokahnefend.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tinokahnefend" title="tinokahnefend"></a>
<a href="https://github.com/Sabatha781"><img src="https://images.weserv.nl/?url=github.com/Sabatha781.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Sabatha781" title="Sabatha781"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

