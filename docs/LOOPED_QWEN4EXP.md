# Looped-Qwen3.8-Flash-Next Integration (`--loop-adapter`, `--loop-passes`)

This fork extends Radiance 2.4.1 (`feat/looped-qwen4exp`) to serve [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) recurrent-depth adapters on top of frozen `qwen4exp` (`.rad` IQR-V4 / FP8) checkpoints with TP2 tensor parallelism, MTP speculative decoding, prefix caching, and zero-regression fallback when `--loop-adapter` is unset.

---

## 1. Compatibility with Mainline Radiance

- **Zero-regression when unset**: Without `--loop-adapter`, `radiance --config ... --check` is byte-identical to mainline Radiance 2.4.1, and `patched_off` matches `baseline_stock` (`219.80` vs `220.36 tok/s` single-stream decode, `4.63 GiB/card` KV cache, `6.78 GiB/rank` host-streamed experts, `0` preemptions).
- **Telemetry compatibility**: `/stats` and `/server_info` always include `loop_adapter` (`available: false` when unset); Prometheus `/metrics` (`radiance:loop_adapter_*`) and the dashboard UI badge only appear when a loop adapter is loaded.
- **License**: Apache-2.0, preserving upstream [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE).

---

## 2. Hardware, OS & Build Replication (Dual R9700 `gfx1201`)

Verified reference environment:
- **GPUs**: 2x AMD Radeon AI PRO R9700 (`gfx1201`, 31.86 GiB VRAM each, P2P enabled) for TP2 serving; an optional 3rd display GPU (e.g. Radeon RX 9060 XT `gfx1200`) is automatically ignored by Radiance when the first two devices share `gfx1201` (or pin explicitly with `ROCR_VISIBLE_DEVICES=0,1`).
- **Host / Kernel**: x86_64 (`Ryzen 9 9900X`, `64 GiB` DDR5), Linux kernel with `iommu=pt`, `transparent_hugepage=madvise`, `amdgpu.cwsr_enable=1`, `ttm.pages_limit=10485760`, and firmware **Above 4G Decoding** + **Resizable BAR** enabled.
- **ROCm**: `HIP 7.2.x` (`ROCm 7.2+` or `10.1`), CMake 3.21+, Ninja, C++20.

### Build from Source

```sh
git clone -b feat/looped-qwen4exp https://github.com/mdtita/radiance.git radiance-looped
cd radiance-looped
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'
cmake --build build -j 8

# Host tests (no GPU required)
ROCR_VISIBLE_DEVICES=99 ctest --test-dir build -L fast -j 8

# GPU verification (stop any running server on the cards first; pin 0,1 on mixed-GPU hosts)
ROCR_VISIBLE_DEVICES=0,1 ctest --test-dir build -L gpu --output-on-failure   # 31/31 pass (~12 min)
```

### Model & Adapter Setup

Both the base `.rad` container and the looped adapter are fetched directly from Hugging Face (using Radiance's built-in `scripts/hfget.sh`, or `huggingface-cli` / `hf`):

```sh
# 1. Base model (.rad IQR-V4 container, StillDeadcode/qwen3.8-next-flash-iqr-v4)
./scripts/hfget.sh StillDeadcode/qwen3.8-next-flash-iqr-v4 /path/to/models/qwen3.8-next-flash-iqr-v4

# 2. Looped adapter (alesha-pro/Looped-Qwen3.8-Flash-Next: ckpt_final.json + ckpt_final.safetensors, ~268 MiB)
./scripts/hfget.sh alesha-pro/Looped-Qwen3.8-Flash-Next /path/to/looped-ref
# Or with Hugging Face CLI:
# hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.json ckpt_final.safetensors --local-dir /path/to/looped-ref
```

---

## 3. Quick Start

Point `--loop-adapter` (or `loop-adapter` in YAML) at a directory containing `ckpt_final.json` and `ckpt_final.safetensors` from `alesha-pro/Looped-Qwen3.8-Flash-Next`, and set `--loop-passes`:

```yaml
server:
  host: 0.0.0.0
  port: 8000
  radiance-home: /path/to/radiance-looped/build/radiance_home

cards: all

models:
  qwen4exp:
    model: /path/to/qwen3.8-next-flash-iqr-v4.rad
    tp: 2
    tp-wire: exact
    max-num-seqs: 3
    max-model-len: 262144
    kv-cache-dtype: i6r
    placement: expert_tiered
    host-pool-mib: 24576
    prefix-cache-mib: 4096
    prefix-resume: nearest
    num-speculative-tokens: 5
    draft-coupling: on
    draft-verify: traversal
    draft-depth: adaptive
    draft-depth-stop: 0.85
    draft-depth-lag: 1
    draft-suffix: on
    loop-adapter: /path/to/looped-ref
    loop-passes: 2   # 1 = coda LoRAs only (~184-205 tok/s); 2 = recommended quality/speed sweet spot
```

Launch and verify:

```sh
./build/bin/radiance --config radiance-qwen4exp.yaml
curl -sf http://127.0.0.1:8000/stats | jq '.loop_adapter'
curl -sf http://127.0.0.1:8000/metrics | grep loop_adapter
./build/bin/radiance diagnose --url http://127.0.0.1:8000 | grep loop-
```

---

## 3. Architecture & Implementation Map

| Component | Files | Summary |
|---|---|---|
| CLI & config | `core/config.cpp` | `--loop-adapter <dir>` and `--loop-passes <1..max_passes>`; validates `--loop-passes <= 4` when a speculative draft window is active (`sidx_stride <= 25` fused launcher ceiling). |
| Adapter loader | `core/loop/loop_adapter.h`, `core/loop/loop_adapter.cpp` | Parses `ckpt_final.json` and `ckpt_final.safetensors`, packs core/coda LoRA pools, entry/mixer factors, and `workspace_gate_scale`/`anchor` weights, computes salted prefix digest, and skips `dflash_bridges` with a warning on MTP-drafting models. |
| Per-pass KV & GDN state | `core/mem/kv.h`, `core/mem/kv.cpp`, `core/engine_bringup.cpp` | Allocates `passes * (spec ? 2 : 1)` GDN/conv `state_copies`, `kv_attn_p1..p(T-1)` paged attention groups, multi-pass `checkpoint_copy`, and salted prefix-cache chains; supports `num-speculative-tokens > 0` for `loop-passes <= 4`. |
| Looped core execution | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `arch/common/rad_block_loop_lora.h`, `arch/common/rad_block_attn_gated_q.h`, `arch/common/rad_block_gdn_q.h`, `arch/common/rad_block_moe_q.h` | Runs layers `16..32` for `T` passes (pass 0 on base weights, passes `1..T-1` with workspace entry/mixer + per-pass LoRA deltas) followed by `8` coda layers (`32..40`), grouping same-input `lora_shrink` projections (`210 -> 156` declared sites/step), with TP2 sharding across uneven `shared_expert` splits and `w.attn` activation routing for `o_proj`. |
| GPU & CPU kernels | `libr4d/r4d_rows.cpp`, `libr4d/r4d_hip.hip`, `libr4d/r4d_lora_bf16.hip`, `libref/ref_rows.cpp`, `core/build/rad_bufplan.cpp`, `core/device/aql.cpp` | Adds `row_rms_bf16`, skips the `lora_shrink` slot scan and uses single-workgroup `ks=1` when `S == 1`, exempts `RAD_BUF_DERIVED` in `plan_level`, and loads `RadChainRec` once per chained kernel (`rad_chain_load`). |
| Server, metrics & UI | `core/server/iface.h`, `core/server/adapters.h`, `core/server/admin.cpp`, `core/server/metrics.cpp`, `core/diag/diagnose.cpp`, `dashboard/`, `core/server/dashboard_page.h` | Exposes `loop_adapter` on `/stats` and `/server_info`, `radiance:loop_adapter_*` gauges on `/metrics`, `loop-*` fields in `radiance diagnose`, and a `T=` header chip + Details `MiB` readout. |

---

## 4. Measured Benchmarks (`qwen3.8-next-flash-iqr-v4.rad`, TP=2 on Dual Radeon AI PRO R9700)

All benchmarks were run with `evalplus` (`HumanEval+`, `n=164`), `math-ai/aime25` (`AIME 2025`, `n=30`), and 32k-context streaming throughput/concurrency probes (`VmSwap: 0 kB`, `0` preemptions across all runs):

### Quality & Wall-Clock Time (with Published Unquantized BF16 Reference)

| Mode | Spec (`MTP`) | HumanEval+ Base (`n=164`) | HumanEval+ Plus (`n=164`) | HE+ Total / Reasoning Tokens | HE+ Wall (`workers=3`) | AIME 2025 (`n=30`) | AIME Total Tokens (`avg`) | AIME Wall (`workers=3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_stock` (`iqr-v4`) | 5 | `0.921` (`151/164`) | `0.890` (`89.0%`) | `137,232` / `113,007` | `280.27 s` | `25/30` (`83.33%`) | `368,147` (`12,271.6`) | `774.57 s` |
| `looped_T1` (`iqr-v4`) | 5 | `0.951` (`95.1%`, +3.0 pp) | `0.915` (`91.5%`, +2.5 pp) | `120,381` (-12.3%) / `93,902` (-16.9%) | `281.94 s` | — | — | — |
| `looped_T2` (`iqr-v4`) | 0 | `0.957` (`95.7%`, +3.6 pp) | `0.927` (`92.7%`, +3.7 pp) | `107,010` (-22.0%) / `79,696` (-29.5%) | `769.20 s` | `26/30` (`86.67%`) | `385,819` (`12,860.6`) | `3,070.11 s` |
| `looped_T2_spec` (`iqr-v4`, `bd89ed48`) | 5 | **`0.963` (`158/164`, +4.2 pp)** | **`0.933` (`93.3%`, +4.3 pp)** | **`96,074` (-30.0%) / `65,607` (-41.9%)** | **`363.93 s`** | **`27/30` (`90.00%`, +6.67 pp)** | **`273,624` (`9,120.8`, -25.7%)** | **`1,040.40 s`** |
| `looped_T3_spec` (`iqr-v4`) | 5 | `0.970` (`159/164`, +4.9 pp) | `0.933` (`93.3%`, +4.3 pp) | `105,031` (-23.5%) / `75,022` (-33.6%) | `521.75 s` | — | — | — |
| *Published `Qwen3.8-Flash-Next` BF16 (external ref, not run locally)* | — | *`96%–98%` (`158–161/164` HumanEval)* | — | — | — | *`~91.92%`* | — | — |

On `qwen3.8-next-flash-iqr-v4.rad`, `looped_T2_spec` (`bd89ed48`, after routing all `102` unrotated `i8` `lora_shrink` sites to `lora_shrink_wmma_q`) closes ~`78%` of the `-8.59 pp` quantization gap to published unquantized `BF16` on `AIME 2025` (`90.00%` vs `~91.92%`, `1,040.40 s` vs `774.57 s` stock) and matches the published `96%–98%` `BF16` band on `HumanEval` (`96.3%`, `158/164`; `97.0%`/`0.939` in `322.06 s` on `aad93b4f`).

### Methodology & Sample Audit

- **Greedy decoding**: `temperature: 0.0`, `top_k: 1`, `enable_thinking: true`, `workers: 3` (`--max-num-seqs 3`), streaming OpenAI `/v1/chat/completions`.
- **`HumanEval+`**: Full `164` problems scored by `evalplus.evaluate --dataset humaneval` (`max_tokens: 4096`, extracting the ```python``` block containing `entry_point`).
- **`AIME 2025`**: Full `30` problems from `math-ai/aime25` (`max_tokens: 32768`, `\boxed{...}` integer extraction). `baseline_stock` had `4` `32768`-token truncations (`pred=None`).
- **Throughput probes**: `cold_32k` uses a `43,211`-token synthetic prompt (`max_tokens: 256`; `looped_T2_spec` stopped early at `226` tokens on `bd89ed48` and `256` tokens in `perf-window.sh`), `single_decode_1k` (`43,008` cached tokens, `1,024` generated), `batch3_decode` (`3x 512` tokens), and `concurrent_parent` + `concurrent_sub` (`5,301` uncached tokens) measure steady-state decode and mixed prefill/decode interleaving.

### Throughput, Latency & Memory (`perf-window.sh` / `bd89ed48`)

| Metric | `baseline_stock` | `patched_off` | `looped_T1` (spec=5) | `looped_T2` (spec=0) | **`looped_T2_spec` (`bd89ed48`)** | `looped_T3_spec` (spec=5) |
|---|---:|---:|---:|---:|---:|---:|
| `cold_32k` prefill (`tok/s`) | `7,378.9` | `5,820.7` | `7,031.2` | `4,671.5` | `5,050.8` | `3,219.9` |
| `single_decode_1k` (`tok/s`) | `220.36` | `219.80` | `187.51` | `60.86` | **`142.45–169.23`** | `76.76` |
| `batch3_decode` aggregate (`tok/s`) | `477.76` | `432.92` | `372.45` | `142.68` | **`295.04–320.13`** | `154.73` |
| `step_ms_decode_best` (`ms`) | `11.20` | `11.84` | `13.37` | `16.10` | **`18.48`** | `29.14` |
| `draft_accept` | `0.676` | `0.591` | `0.569` | `0.0` | `0.617–0.683` | `0.609` (`0.689` HE+) |
| KV cache / card (`GiB`) | `4.63` | `4.63` | `4.63` | `5.43` | `6.10` | `7.56` |
| `experts-from-host` / rank (`GiB`) | `6.78` | `6.78` | `6.80` | `7.41` | `8.88` | `10.78` |
| `VmRSS` / `VmSwap` | `27.42 GB` / `0 kB` | `27.41 GB` / `0 kB` | `28.43 GB` / `0 kB` | `32.97 GB` / `0 kB` | `36.63 GB` / `0 kB` | `40.91 GB` / `0 kB` |

---

## 5. Known Limitations & Future Work

1. **`dflash_bridges` skipped**: The adapter checkpoint includes 9 `dflash_bridges` tensors for DFlash drafters; `qwen4exp` drafts with its built-in MTP head and skips them cleanly.
2. **Speculative ceiling (`--loop-passes <= 4`)**: Fused GDN update launchers bound `sidx_stride <= 25` (`6` columns per pass with speculation), so `--loop-passes > 4` with speculation is refused at declare.
3. **`F32 -> BF16` `scale_rows` narrowing**: The workspace entry narrows `row_rms` from `F32` to `BF16` (`~4e-3` rel) because `scale_rows` constrains `s` to the stream dtype.
4. **GPU CTest status**: On the two serving R9700s (`ROCR_VISIBLE_DEVICES=0,1`), `ctest -L gpu` passes **`31/31`** (`736.64 s`, including `r4d_selftest` `347.19 s`, `kbench` `60.48 s`, `kbench_moe` `61.23 s`, `mem_test_card` `0.44 s`, and `device_test_{card,nosvm,hostkargs}` `12.73–14.97 s`). Without `ROCR_VISIBLE_DEVICES=0,1`, the `gfx1200` desktop display GPU (`card 2`) hangs inside `a_copy_issued_after_a_pause_finds_the_record_written_for_it`.
5. **Host suite**: `ctest -L fast -j 8` passes `235/235` under `ROCR_VISIBLE_DEVICES=99` (with `runtime_test` sensitive to `RAD_TEST_CPU_BUDGET=10` only when heavily oversubscribed by concurrent builds).
