# RadianceErnie55 (RDNA4 `gfx1201` Optimized Fork)

Optimized fork of [Radiance 2.9.0](https://codeberg.org/StillDeadcode/radiance) for serving **ERNIE-5.5-Flash (`ernie55-u21.rad`, 121.4 GiB: IQ8R trunk + IQR-V4 routed experts + bundled DSpark block-7 drafter)** on **AMD RDNA4 (`gfx1201`, e.g. 2× / 4× AMD Radeon AI PRO R9700 32 GiB)**.

Synthesized, formally verified via Z3 (`0` bit-diffs on Decode/Verify, exact **Ozaki-BF16×3** `FP32 -> 3×BF16` decomposition + `v_wmma_f32_16x16x16_bf16` Prefill fastpaths at `max_ulp = 1`), and hardware-benchmarked with [`radmath`](https://github.com/Code000-211/radiance-rdna4-isa-suite). Full kernel & microbenchmark details live in [`ERNIE55_RDNA4.md`](ERNIE55_RDNA4.md).

### Live Performance on 2× R9700 (`64 GiB` VRAM, `c=1`, `32k–200k` Context)

| Workload (`ernie55-u21.rad`, `c=1`, `TP=2` `expert_tiered` PCIe Gen4) | Stock Radiance 2.9.0 | **RadianceErnie55 (`TP=2` Optimal)** | Speedup |
| :--- | :---: | :---: | :---: |
| **Prefill `2k / 3.3k` (`2,048` / `3,302` tok)** | `522.9 tok/s` | **`1,339.7` / `1,437.4 tok/s`** | **`2.56× – 2.75×`** |
| **Prefill `4k` (`4,096` tok) Mean** | `~515 tok/s` | **`1,483.7 tok/s`** | **`~2.88×`** |
| **Prefill `8k` (`8,192` tok) Mean** | `507.0 tok/s` | **`2,061.1 tok/s`** (`prefill-span: 2`) | **`4.07×` (`+306.5%`)** |
| **Decode (`temp=0`, `4×512` tok) Median / Weighted / Peak** | `61.3` / `66.8` / `138.5 tok/s` | **`69.0` / `73.3` / `149.2 tok/s`** (`0` bit-diff SHA) | **`+12.6%` med** |
| **Decode (`temp=1.0, p=0.95, k=20`) Median (`512t` / `1024t`) / Weighted / Peak** | — / `74.6` / `81.9` / `125.2 tok/s` | **`80.9` / `76.9` / `83.0` / `131.6 tok/s`** (`acc=0.501`) | **`+8.5%` @ 512t** |

---

## Optimal ERNIE-5.5 Configurations (`c=1`, `200k` Context)

### 1. `2× R9700` (`TP=2`, `64 GiB` VRAM, `>= 120–178 GiB` Host RAM)
File: [`configs/ernie55_2x_r9700_c1_200k.yaml`](configs/ernie55_2x_r9700_c1_200k.yaml)

```yaml
server:
  host: 127.0.0.1
  port: 8000
  kernels: libr4d_ernie55,spechub,libavx,libgeneric
cards: all
memory:
  gpu-headroom-mib: 256
models:
  ernie55-u21:
    model: /path/to/ernie55-u21/ernie55-u21.rad
    tp: 2
    max-model-len: 200000
    max-num-seqs: 1
    max-num-batched-tokens: 8192
    checkpoint-interval: 4096
    prefill-span: 2
    prefill-span-pass: step
    prefill-span-first: on
    prefill-span-min: 0
    prefill-tail-snapshot: off
    # Default to bf16 KV cache (preserves full 0.501 DSpark acceptance); set i8 as opt-in for high-concurrency memory saving.
    kv-cache-dtype: bf16
    placement: expert_tiered
    embedding-placement: ram
    draft-expert-placement: auto
    # On >= 144 GiB RAM hosts you can also use host-pool-mib: 112640 + copyless-residents: true
    host-pool-mib: 92160
    copyless-residents: false
    weight-prefetch: off
    weights-disk-tier: false
    tp-wire: exact
    prefix-cache-mib: 0
    prefix-cache-ttl: 0
    num-speculative-tokens: 7
    draft-hybrid: on
    draft-coupling: on
    draft-verify: traversal
    draft-depth: adaptive
    draft-depth-stop: 0.65
```

**Why these settings matter:**
- **Fused Push-First `r4dchain_ar_mhc_post_2rank_reg<512, 4>` + `RADIANCE_HCA_SPLITK_MIN_M=8` + `copy2d_vec16_kernel<r4dchain>`:** Overlaps the `32 KiB/row` 4-stream HyperConn residual read directly with PCIe Gen4 P2P AllReduce across all `86` trunk & DSpark junctions (`1,633.7 -> 747.4 µs/pass`, `-886 µs`), enables WMMA split-K attention at `M=8` DSpark verify (`1,339.8 -> 810.8 µs/pass`, `-529 µs`), and eliminates all 6 DSA `hipMemcpy2DAsync` AQL chain breaks (`95.06%` chained trunk PassTape).
- **`max-num-batched-tokens: 8192` + `checkpoint-interval: 4096` + `prefill-span: 2` (`prefill-span-pass: step`):** Combines full `4096`-token WMMA prefill chunks (`auto_pt = 10` packed-tile trellis decode at `TP=2`) with span-2 step batching to reach **`2,061.1 tok/s` at `8k` prefill** while Radiance's multilevel arena lends unused activation memory back to resident VRAM experts during Decode.
- **`embedding-placement: ram` + `gpu-headroom-mib: 256` + `weight-prefetch: off`:** Frees `+3.07 GiB` of `640 GB/s` VRAM across both cards for hot routed experts (`~45 GiB` resident VRAM slab) and avoids speculative host-to-device prefetch contention. On `120–128 GiB` RAM servers (`ki01-gpu`), `host-pool-mib: 92160` + `copyless-residents: false` avoids OS page-cache/NUMA contention; on `>= 144 GiB` RAM hosts `host-pool-mib: 112640` + `copyless-residents: true` is equally supported.
- **`kv-cache-dtype: bf16`:** Preserves full DSpark block-7 draft acceptance (`0.501` vs `0.447` on `i8` KV; `1.67 GiB` VRAM/card for `200k` context).
- **`tp-wire: exact`:** 100% lossless TP AllReduce (uses `128 KiB` PCIe Gen4 crossover `coded_u4` wire compression for large prefill AllReduces and exact push-first BF16 for decode).
- **`num-speculative-tokens: 7` + `draft-hybrid: on` + `draft-coupling: on` + `draft-verify: traversal` + `draft-depth: adaptive` (`draft-depth-stop: 0.65`):** Activates the coupled `dspark_walk_topk` (`spechub`) Markov walk with Traversal Verification and confidence-gated adaptive verify depth (`+8.6%` combined decode in official `GGZ14/BetterBench`: `79.1 -> 85.9 tok/s`, `math 104.2 -> 129.0 tok/s`).

### 2. `4× R9700` (`TP=4`, `128 GiB` VRAM)
File: [`configs/ernie55_4x_r9700_tp4_200k.yaml`](configs/ernie55_4x_r9700_tp4_200k.yaml)

```yaml
server:
  host: 127.0.0.1
  port: 8000
  kernels: libr4d_ernie55,spechub,libavx,libgeneric
models:
  ernie55-u21:
    model: /path/to/ernie55-u21/ernie55-u21.rad
    tp: 4
    max-model-len: 200000
    max-num-seqs: 1
    max-num-batched-tokens: 8192
    checkpoint-interval: 8192
    # Default to bf16 KV cache (preserves full DSpark acceptance); set i8 as opt-in for high-concurrency memory saving.
    kv-cache-dtype: bf16
    placement: expert_tiered
    draft-expert-placement: vram
    host-pool-mib: 32768
    copyless-residents: true
    weights-disk-tier: false
    tp-wire: exact
    prefix-cache-mib: 0
    prefix-cache-ttl: 0
    num-speculative-tokens: 7
    draft-hybrid: on
    draft-coupling: on
    draft-verify: traversal
    draft-depth: adaptive
    draft-depth-stop: 0.65
```

### Build & Run (`gfx1201`)

```sh
cmake -S . -B build_gfx1201 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS='gfx1201'
ninja -C build_gfx1201

export RADIANCE_HOME=$PWD/build_gfx1201/radiance_home
build_gfx1201/bin/radiance --check --config configs/ernie55_2x_r9700_c1_200k.yaml
build_gfx1201/bin/radiance --config configs/ernie55_2x_r9700_c1_200k.yaml
```

---

## Native Shared-KV Test-Time Compute (TTC)

**RadianceErnie55** includes an in-process C++ **Shared-KV parallel Test-Time Compute (TTC)** engine in `core/server/` (strictly opt-in and off by default). Instead of prefilling a prompt `N` times, the server prefills the prompt **once** and forks up to `N` parallel decode branches that share prefix KV pages in VRAM.

```mermaid
flowchart TD
    Req["Chat Request (/v1/chat/completions)"] --> Gate{"Bypass (non-chat, N<=1)?"}
    Gate -- Yes --> Single["Run standard N=1 decode"]
    Gate -- No --> Elastic["Elastic N Admission (max-ttc-seqs & KV headroom)"]
    Elastic --> Prefill["1x Shared Prompt Prefill"]
    Prefill --> Cast{"ttc-cast-routes set?"}
    Cast -- "No match" --> SingleCont["Continue branch 0 only (N=1)"]
    Cast -- "Match / unset" --> Fork["Fork N Parallel Decode Branches (shared KV)"]
    Fork --> RouteMode{"Resolved Mode (auto / math / general / patch / refine)"}
    RouteMode -- Math --> Maj{"Strict majority >= N/2 + 1?"}
    Maj -- Yes --> Cancel["Early-cancel running siblings (math_majority)"]
    Maj -- "Exact tie" --> Tie["Spawn +1 Shared-KV Tie-Break Branch"]
    Maj -- Split --> JudgeM["1-shot Math Judge"]
    RouteMode -- "Patch / Refine" --> ToolChk{"Tool calls emitted?"}
    ToolChk -- Yes --> JudgeG["Downgrade to General Critic Judge (preserves tool_calls)"]
    ToolChk -- No --> Agree{"All valid drafts agree?"}
    Agree -- Yes --> Fast["Ship Complete Draft (agree_fast, 0 extra calls)"]
    Agree -- "No (Patch)" --> CriticPatch["Critic Winner + Bounded Search/Replace Patcher"]
    Agree -- "No (Refine)" --> Synth["1-shot Union Synthesizer (meta-leak & context-guarded)"]
    RouteMode -- General --> JudgeG
```

### Key Features

- **1× Shared Prompt Prefill & Elastic Concurrency (`--ttc-elastic`, `--max-ttc-seqs`):** Branch `0` prefills the prompt once; sibling branches share the prefix KV pages. Elastic gating scales `N` down dynamically under live scheduler load or tight KV headroom (`<= 2` below 30% free KV, `1` below 15%), while `--max-ttc-seqs` raises lightweight decode slots without inflating `max-num-seqs` buffers.
- **Adaptive CAST-Route Gating (`--ttc-cast-routes`):** When paired with a CAST v3 control vector (`core/cvec.cpp`), branch `0` latches the prompt's CAST route during prefill and forks parallel branches only when the route is listed in `--ttc-cast-routes` (e.g. `deep_reasoning,code_tech,code_review`).
- **Per-Route Mode Resolution (`--ttc-route-mode` / `cast.ttc_route_mode`):** In `auto` mode, `math*` prompts run `math`, `code_review`/`critical_review` run `refine`, `code_tech`/`professional_writing`/`source_grounded`/non-math `deep_reasoning` run `patch`, and others run `general`. Per-route overrides can be set in `--ttc-route-mode` or in the control vector JSON under `cast.ttc_route_mode`.
- **Math Majority Early Cancel & +1 Tie-Break Branch:** Normalized `\boxed{...}` / `\fbox{...}` / `FINAL ANSWER:` answers are checked incrementally; strict majorities (`>= N/2 + 1`) cancel remaining sibling branches immediately when `--ttc-early-cancel` is enabled, freeing KV slots. Even-`N` exact 2-way ties spawn a single shared-KV `+1` tie-breaker branch before invoking a fallback judge.
- **Disagreement-Gated Pick+Patch & 1-Shot Refine:** Agreeing valid drafts bypass extra calls via the agreement fast-path. When branches diverge:
  - **`patch` (Pick+Patch):** Runs a grammar-constrained critic (`WINNER: k`) and applies a bounded `<<<SEARCH ... === ... >>>REPLACE` patch (`--ttc-patch-max-hunks`, `--ttc-patch-max-delta`), checking code fence/delimiter balance and rejecting meta-chatter, falling back safely to the unpatched winner on rejection.
  - **`refine`:** Synthesizes a clean unified response from all complete candidates that fit whole in context (dropping to top-2 whole if tight), clamping temperature `<= 0.3` and rejecting meta-references (`Draft 1`, `Candidate #2`, etc.), supporting both blocking and SSE streaming (`refine_streaming`).
- **Tool-Call Preservation:** Tool-equipped requests participate in parallel branching and preserve `tool_calls` verbatim — if any branch emits a tool call, `patch` and `refine` automatically downgrade to the listwise critic judge (`general_judge`) instead of overwriting structured tool arguments.

### TTC CLI / YAML Configuration & Per-Request Overrides

| Key / CLI flag | Default | Description |
|---|---|---|
| `--ttc-default-mode` | `off` | `off` \| `auto` \| `math` \| `general` \| `patch` \| `refine` |
| `--ttc-max-n` | `1` | Parallel branch ceiling (`1..16`) |
| `--max-ttc-seqs` | `0` (`2 × max-num-seqs` when active) | Total slot ceiling for shared-KV TTC branches (`0..256`) |
| `--ttc-elastic` | `true` | Dynamically clamp `N` under scheduler load / free KV |
| `--ttc-early-cancel` | `true` | Cancel running sibling branches once a strict math majority forms |
| `--ttc-effort-n` | *(unset)* | Per-`reasoning_effort` map, e.g. `low=1,medium=2,high=4,xhigh=8` |
| `--ttc-cast-routes` | *(empty = all)* | Comma-separated CAST routes allowed to trigger multi-branch TTC |
| `--ttc-route-mode` | *(unset)* | Comma-separated per-route TTC modes (`off\|auto\|math\|general\|patch\|refine`) |
| `--ttc-patch-max-hunks` | `5` | Max search/replace hunks allowed in `patch` mode (`1..20`) |
| `--ttc-patch-max-delta` | `0.15` | Max relative length delta ratio allowed in `patch` mode (`0.01..0.50`) |

Per-request overrides work via the JSON `"ttc"` object in `/v1/chat/completions` (`{"n":4,"mode":"patch","elastic":true,"early_cancel":true}`) or HTTP headers `X-TTC-N`, `X-TTC-Mode`, `X-TTC-Elastic`, and `X-TTC-Early-Cancel` (precedence: JSON body > HTTP headers > server defaults). Diagnostics headers (`X-TTC-Strategy`, `X-TTC-Effective-N`, `X-TTC-Cancelled`, `X-TTC-Judge-Calls`, `X-TTC-Cast-Route`) and SSE comments (`: ttc-meta ...`) report the execution path.

---

## `0.1 s` Live Kernel Hot-Reload (`R4D_OVERRIDE_UNITS`)

When iterating on individual RDNA4 HIP kernel units without rebuilding all device units or restarting a loaded 121 GiB ERNIE-5.5 server, build an override kernel library containing only the modified unit(s) and hot-swap row hooks at a scheduler step boundary:

```sh
# 1. Build a single-unit override over your baseline kernel build
cmake -S . -B build_override -G Ninja \
  -DRAD_GPU_TARGETS='gfx1201' \
  -DR4D_OVERRIDE_UNITS=r4d_gemm_iqr \
  -DR4D_OVERRIDE_BASE=$PWD/build_gfx1201/radiance_home/kernels/libr4d.so
cmake --build build_override --target libr4d_override

# 2. Launch the server with the override directory first in RADIANCE_HOME
RADIANCE_HOME=$PWD/build_override/override_home:$PWD/build_gfx1201/radiance_home \
  build_gfx1201/bin/radiance --config configs/ernie55_2x_r9700_c1_200k.yaml

# 3. Rebuild the edited unit in place and hot-reload in ~0.1 s (no model reload)
cmake --build build_override --target libr4d_override
curl -X POST http://127.0.0.1:8000/admin/kernels/reload
```

> **Note:** Hook swaps require identical row declarations, shapes, and scratch sizes (changes to row declarations or shared headers require rebuilding the full kernel library, e.g. `libr4d` / `libr4d_ernie55` and `libr4d_ernie55_override`). Always replace the override `.so` atomically (linker output / `mv` / `install`, not `cp` in place). See [`docs/PLUGIN.md`](docs/PLUGIN.md) §14 for details.

---

# Upstream Radiance Overview

An inference server for AMD GPUs written in C++20 and HIP. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation behind one process and one port.

Its HTTP and WebSocket API speaks OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic (`/v1/messages`), vLLM (`/v1/rerank`, `/v1/classify`, `/metrics`, `/tokenize`) and llama-server (`/completion`, `/infill`, `/props`). Architectures, kernel libraries and quantisers are `.so` plugins using a stable C ABI ([`docs/PLUGIN.md`](docs/PLUGIN.md)).

**Hardware support:**
- **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d` and `plugin/glm` (EXL3-V3 plugins are maintained out of tree).
- **AMD RDNA3** (`gfx110x`, `gfx11-generic`): `libr3d`.
- **AMD RDNA2** (`gfx1030`..`gfx1036`, `gfx10-3-generic`): `libr2d` (wave32 VALU; the family has no matrix cores).
- **AMD RDNA3.5** (Strix Halo `gfx1151`, `gfx1152`): `libhalo` (WMMA), with `libr3d` behind it.
- **AMD Vega 20** (`gfx906`, Instinct MI50/MI60, Radeon VII): `libv20`, built with `-DRAD_GPU_TARGETS=gfx906`.
- **AMD CDNA1** (`gfx908`, Instinct MI100): `libcdna`, built with `-DRAD_GPU_TARGETS=gfx908`.
- **Shared GPU fallback**: `libgeneric` supplies hardware-neutral HIP kernels behind every GPU kernel library.
- **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) serves every model without a GPU.

Support development on [Patreon](https://patreon.com/StillDeadCode).

---

## Quick Start (Docker)

The host needs Docker and an `amdgpu` kernel driver supporting ROCm 10.1 (no host ROCm install required). Enable **Above 4G Decoding** and **Resizable BAR** in firmware for full performance.

The [`stilldeadcode/radiance`](https://hub.docker.com/r/stilldeadcode/radiance) image bundles kernels for `gfx1201`, `gfx12-generic`, `gfx11-generic` and `gfx1151`:

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env                 # set RADIANCE_MODELS, RADIANCE_API_KEY, device GIDs
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b-iq8r","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

> Migrating from pre-2.0 CLI flags? Run `rad-yaml --model x.rad --tp 2 > radiance.yaml` to convert them.

---

## Supported Models

Radiance serves self-contained `.rad` containers (weights, tokenizer, chat template, and optional drafter/vision tower) as well as unquantised Hugging Face checkpoints directly. Ready-to-run containers and recipes are listed below; full architecture details live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

### Text & Multimodal LLMs

| Family | Notable Models & Modalities | Pre-built Containers / Conversion |
|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / 4** | Qwen4-35B-A3B MoE (vision, DFlash2/MTP), Qwen3.8-27B (vision, DFlash2), Qwen3.6-35B-A3B MoE (MTP), Qwen3.8-Flash-Next MoE (vision, MTP), Qwen3-VL 32B | [Qwen4-35B-A3B IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) · [Qwen4-35B-A3B IQ6R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) · [Qwen4-35B-A3B IQ5R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) · [Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) · [Flash-Next IQ5R BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-iq5r-v4-u5-w5-bf16ple) · [Flash-Next U4/W6NL BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-u4-w6-bf16ple) · [Flash-Next Q5 W5DN64 BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-radiance-q5-w5dn64-bf16ple) · [27B IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) · [27B IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) · [Hemmingway-1.5 (27B fine-tune) IQ4R-S + MTP](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) · [35B-A3B IQ8R](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) |
| **Gemma 3 & 4** | Gemma 4 12B / 26B-A4B MoE / 31B (vision, audio on E2B/E4B, DFlash2/MTP), TranslateGemma 27B | [31B EXL3-V3](https://huggingface.co/keptn/gemma4-31b-exl3) · [12B EXL3-V3](https://huggingface.co/keptn/gemma4-12b-exl3) · [TranslateGemma 27B](https://huggingface.co/StillDeadcode/translategemma-27b-i8) · [MedGemma 2 26B-A4B i8 TP2](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) |
| **GLM-5.3 / DeepSeek-V4.1 / ERNIE-5.5** | GLM-5.3-Flash (vision, MTP), DeepSeek-V4.1-Flash (vision, DSpark), ERNIE-5.5-Flash-Preview (DSpark) | [GLM-5.3 IQR-V4](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) · [GLM-5.3 IQR-V4 + MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) · [DeepSeek-V4.1](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) · [ERNIE-5.5 native + DSpark](https://huggingface.co/gostar77/ERNIE-5.5-Flash-Preview-radiance) · [ERNIE-5.5 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) · `rad-convert` |
| **OpenAI GPT-OSS** | GPT-OSS 120B MoE (128E top-4), GPT-OSS 20B MoE (32E top-4), Harmony reasoning & tool calls | [120B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) · [20B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-20b-iq4r-v4) · `tools/gptoss_prep.py` + `rad-convert` |
| **Nemotron / Ling / Inkling / Flint** | Nemotron-3.5-Bolt 74B-A9B & E4B, Ling-3.0-tiny, Inkling 2 Mini (vision, DFlash2), Recursive Flint | [Inkling 2 Mini IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) · [Bolt-E4B EXL3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) · [Flint IQ8R](https://huggingface.co/StillDeadcode/flint-iq8r) · [Ling-3.0-tiny](https://huggingface.co/StillDeadcode/ling-3.0-tiny-iq8r) |
| **MiniCPM / Spark / Muse / LFM / Hy / Raon** | MiniCPM5-2B (DSpark), Spark X2.6 4B (DSpark), Meta Muse Glimmer 30B (vision/video, DFlash2), LFM2/LFM3, Hy-Memory-30B-A3B, Hy4-Flash (vision, DFlash2/MTP), KRAFTON Raon-1 mini 30B-A4B (DFlash2) | [MiniCPM5-2B IQ8R](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) · [Muse Glimmer IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) · [Muse Glimmer IQ4R-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-v4-radiance) · [Muse Glimmer IQ4R-S-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-s-v4-radiance) · [Spark X2.6](https://huggingface.co/gostar77/spark-x2.6-4b-radiance) · [Hy-Memory](https://huggingface.co/gostar77/hy-memory-30b-a3b-radiance) · `rad-convert` |
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), Convai Laya, akivet Mica, Liquid AI D1, Qwen3.5 readout models (GLiDE, Meteor, Adjudex, pplx-decider), hindsight-ai hs-decide-1-flash | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · hs-decide-1-flash (bf16, `--set decision.type=hsdecide`) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], SDXL & finetunes, Anima | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) |
| **Image Upscalers** (`/v1/images/edits`) | ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR 2.0 | `rad-convert` (`data/recipes/*{esrgan,realplksr,dat,kandinsky-imagesr}*.recipe`) |
| **Video** (`/v1/videos`) | MiniMax-H3 / FastH3 (stereo audio), LTX-2.5 (stereo audio), Wan 2.2 TI2V-5B | [MiniMax-H3](https://huggingface.co/StillDeadcode/minimax-h3-i8) · [FastH3](https://huggingface.co/StillDeadcode/fasth3-8-step-v2-i8) · [LTX-2.5 Distilled](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) |
| **Speech & Music** (`/v1/audio/speech`) | Breeze-TTS-2 (streaming + WS), Fish Audio drama-3, Ming-3.0-TTS 0.5B (streaming, voice design, zero-shot cloning), MiniMax-Music3 (44.1 kHz stereo) | [Breeze-TTS-2](https://huggingface.co/StillDeadcode/radiance-breeze-tts2-bf16) · [Music3](https://huggingface.co/StillDeadcode/minimax-music3-bf16) · [Ming-3.0-TTS 0.5B](https://huggingface.co/gostar77/ming-3.0-tts-0.5b-bf16-radiance) · `data/recipes/drama3-i8.recipe` · `data/recipes/ming3-tts-bf16.recipe` |
| **3D Shape** (`/generate`) | Hunyuan3D-2 | `rad-convert` |

### Embeddings, Rerankers & Speech Recognition

| Task | Models | Source |
|---|---|---|
| **Embeddings** (`/v1/embeddings`) | EmbeddingGemma 2 (text/image/video/audio), Qwen3-Embedding (0.6B/4B/8B), Nemotron-3.5-Embed (1B/8B), nomic-embed-text-v2-moe, ModernBERT | Serve HF checkpoints directly or `rad-convert` |
| **Rerankers** (`/v1/rerank`) | Qwen3-Reranker (0.6B/4B/8B), Nemotron-3.5-Rerank 8B, ModernBERT cross-encoders | Serve HF checkpoints directly; a ModernBERT classifier is declared one with `rad-convert --set retrieval.type=rerank` |
| **ASR** (`/v1/audio/transcriptions`, `/v1/realtime`) | Qwen3-ASR 1.7B (30 languages, live WebSocket) | [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) |

> **Format note:** Legacy block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a `.rad` container using recipes from `data/recipes/` (use `scripts/hfget.sh <org/repo> <dir>` to download):

```sh
# Pack as-is (BF16)
build/bin/rad-convert /srv/models/hf/XHToken-Spark-X2.6-4B -o spark-x2.6-4b-bf16.rad --max-ctx 4096

# Quantise with a recipe and bundle a drafter
build/bin/rad-convert /srv/models/hf/google/gemma-4-31B-it -o gemma4-31b-q8-df.rad \
  --recipe data/recipes/gemma4-31b-dense-bf16-q8-df.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --draft-model /srv/models/hf/z-lab/gemma-4-31B-it-DFlash

# Inside Docker (recipes live in /opt/radiance/share/radiance/recipes/)
docker run --rm -v /srv/models:/models --entrypoint rad-convert stilldeadcode/radiance ...
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `rad-kbench` and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests (~5 min)
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference, operations |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 50) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries and running `rad-kbench` verification/benchmarks |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement and `--autodiagnose` verification modes |
| [`docs/DISAGG.md`](docs/DISAGG.md), [`docs/CPU-TAIL.md`](docs/CPU-TAIL.md) | Disaggregated prefill/decode pools and CPU-tail expert execution |
| [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) | Qwen4-35B-A3B conversion, calibration, DFlash2 and serving guide |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective upstream licenses. The Docker image includes third-party libraries under their own licenses (listed in `/usr/share/doc/THIRD-PARTY` inside the image).
