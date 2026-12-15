# Looped-Qwen3.8-Flash-Next Integration (`--loop-adapter`, `--loop-passes`)

This fork (`feat/looped-qwen4exp`) extends Radiance `v2.9.0` (`acd90986`, `RAD_ABI_VERSION 51`) to serve [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) recurrent-depth adapters on top of frozen `qwen4exp` (`.rad` IQR-V4 / FP8) checkpoints with TP2 tensor parallelism, MTP speculative decoding, prefix caching, and byte-identical `--check` parity when `--loop-adapter` is unset. The pre-rebase `v2.4.1` fork history is preserved on branch `backup-feat-looped-qwen4exp-v241`.

## 1. Compatibility with Mainline Radiance

- **Zero-regression when unset**: Without `--loop-adapter`, `radiance --config ... --check` produces identical output to mainline Radiance `v2.9.0` (`/home/mtita/radiance-qwen4exp.yaml`).
- **Telemetry compatibility**: `/stats` and `/server_info` always include `loop_adapter` (`{"available": false}` when unset); Prometheus `/metrics` (`radiance:loop_adapter_*`), `/diagnostics` (`derived` `loop-*` rows), and the dashboard UI (`T=` pill and `Details` rows) expose adapter metrics only when an adapter is loaded (wired in `core/engine_server.cpp` independent of `cvec_.loaded()`).
- **License**: Apache-2.0, preserving upstream [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE).

## 2. Build & Host Setup (Dual R9700 `gfx1201`)

- **GPUs**: 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM each, P2P enabled) for TP2 serving (`cards: [0, 1]` or `ROCR_VISIBLE_DEVICES=0,1` when a `gfx1200` display GPU is present).
- **Host / Kernel**: x86_64 (`Ryzen 9 9900X`, `64 GiB` DDR5), ROCm / HIP `7.2.4`, CMake 3.21+, Ninja, C++20.

### Build from Source

```sh
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201;gfx1200'
cmake --build build -j 20

# Host tests (no GPU required)
ROCR_VISIBLE_DEVICES=99 ctest --test-dir build -L fast -j 8 --output-on-failure

# GPU verification (stop any server holding the GPUs first; pin 0,1 on mixed-GPU hosts)
ROCR_VISIBLE_DEVICES=0,1 ctest --test-dir build -L gpu --output-on-failure
ROCR_VISIBLE_DEVICES=0,1 RADIANCE_HOME=$PWD/build/radiance_home ./build/bin/r4d_selftest ./build/radiance_home/kernels/libr4d.so
```

### Model & Adapter Setup

```sh
# Base model (.rad IQR-V4 container)
./scripts/hfget.sh StillDeadcode/qwen3.8-next-flash-iqr-v4 /path/to/models/qwen3.8-next-flash-iqr-v4

# Looped adapter (ckpt_final.json + ckpt_final.safetensors, ~268 MiB)
./scripts/hfget.sh alesha-pro/Looped-Qwen3.8-Flash-Next /path/to/looped-ref
```

## 3. Quick Start

Point `loop-adapter` (`--loop-adapter`) at a directory containing `ckpt_final.json` and `ckpt_final.safetensors` from `alesha-pro/Looped-Qwen3.8-Flash-Next`, and set `loop-passes` (`--loop-passes`):

```yaml
server:
  host: 0.0.0.0
  port: 8000
  radiance-home: /home/mtita/dev/radiance-looped/build/radiance_home

cards: [0, 1]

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
    loop-passes: 2   # 1 = coda LoRAs only; 2 = quality/speed sweet spot
```

Launch and verify:

```sh
./build/bin/radiance --config radiance-qwen4exp.yaml --check
./build/bin/radiance --config radiance-qwen4exp.yaml
curl -sf http://127.0.0.1:8000/stats | jq '.loop_adapter'
curl -sf http://127.0.0.1:8000/metrics | grep loop_adapter
```

## 4. Architecture & Rebase Commit Map (`v2.9.0`, `acd90986`)

Rebased onto Radiance `v2.9.0` (`acd90986`) across seven functional/doc layers:

| Commit / Component | Key Files | Summary |
|---|---|---|
| CLI, ABI 51 & adapter loader | `abi/{rad_abi.h,rad_builder.h,rad_abi_layout_rows.h}`, `core/rad_core.h`, `core/config.cpp`, `core/loop/loop_adapter.{h,cpp}`, `core/build/rad_bufplan.cpp`, `tests/loop_adapter_test.cpp` | Bumps `RAD_ABI_VERSION` to `51`, adds `--loop-adapter` / `--loop-passes` (refuses `--loop-passes > 4` under speculation), parses `ckpt_final.{json,safetensors}` (computing salted digest and skipping `dflash_bridges`), and exempts `RAD_BUF_DERIVED` buffers in `rad_bufplan.cpp`. |
| Per-pass KV/GDN state & bring-up | `core/mem/kv.{h,cpp}`, `core/sched/mem_iface.h`, `core/engine.{h,cpp}`, `core/engine_{kv,bringup,draft}.cpp`, `core/gen/audio_driver.{h,cpp}`, `{libr4d,libhalo}/*_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` | Allocates `passes * (spec ? 2 : 1)` GDN/conv `state_copies`, per-pass `kv_attn_p1..p(T-1)` paged attention groups, multi-pass `checkpoint_copy`, and salted prefix-cache keys. |
| `row_rms` op & looped `qwen4exp` core | `abi/rad_op_schemas.h`, `docs/OPS.md`, `libref/`, `libavx/`, `libgeneric/`, `arch/qwen4exp_fp8/{qwen4exp_fp8.cpp,rad_qsa.h}`, `arch/common/rad_block_{loop_lora,gdn_q,attn_gated_q,moe_q}.h` | Registers `row_rms` in `abi/rad_op_schemas.h`, `libref`, `libavx`, `libgeneric` (`v2.9.0` moved image rows out of `libr4d/r4d_gen.hip`), and `libr4d/r4d_selftest.cpp`; runs layers `16..32` for `T` passes + `8` coda layers (`32..40`) with grouped `lora_shrink`, `wflush()` guards for `v2.9.0` `hc_write_read` deferrals, and persistent `b_inj`/`b_inj2` buffers when `num_passes > 1 \|\| coda_lora_layers > 0`. |
| `lora_shrink` `S == 1` optimizations | `libr4d/{r4d_lora_bf16.hip,r4d_plugin.h,r4d_rows.cpp,r4d_selftest.cpp,README.md}` | Preserves `v2.9.0` `lora_expand_row_body` (`A.rs`) and `shrink_freed` while adding single-workgroup `ks = 1` planning and zero scratch/slot-scan bypass for `A.S == 1`, plus `kRowStallSec = 1200.0` stall guard in `r4d_selftest.cpp`. |
| AQL chain hardening & read-once records | `core/device/{aql.cpp,chain_kernel.h,aql_blit.hip}`, `libr4d/r4d_chain.h`, 47 `libr4d/` units, `tests/device_test.cpp` | Gates chained `keep` / `ordered = false` on `!asked` in `aql.cpp`, converts 147 kernel sites to read-once `r4d_chain_load` (`rad_chain_load`), retains `r4d_chain_rec()` short-circuit handling for zero-arg callers (`r4dchain_attn_decode` in `libr4d/r4d_attn_decode_h256_gqa6.hip`) so register-heavy split-KV decode matches `v2.9.0` (`chain_scalar_audit` clean), and scales `device_test` laps by card count squared. |
| Server, metrics & dashboard UI | `core/engine_diag.cpp`, `core/engine_server.cpp`, `core/server/{server.h,server.cpp,metrics.h,metrics.cpp,dashboard.cpp,dashboard_page.h}`, `dashboard/src/{lib/api.ts,pages/details.tsx,pages/model.tsx}`, `tests/{ARTIFACTS,server_test.cpp}` | Wires `d.loop_adapter` standalone outside `if (cvec_.loaded())`, exposes `/stats` `loop_adapter`, `/metrics` `radiance:loop_adapter_*` gauges, `loop-*` diagnostic rows, `T=` badge, and Details panel rows, with regenerated `dashboard_page.h` and `tests/ARTIFACTS`. |
| Documentation | `docs/LOOPED_QWEN4EXP.md`, `README.md` | Updates rebase documentation for `Radiance v2.9.0` (`acd90986`) and adds link in `README.md`. |

## 5. Verification Status & Benchmarks

### Verified on `v2.9.0` Rebase (Host + Dual R9700 GPU)

- **Full build** (`cmake --build build -j 20`): `415/415` targets built (`exit 0`, `gfx1201;gfx1200`).
- **Fast host suite** (`ROCR_VISIBLE_DEVICES=99 ctest --test-dir build -L fast -j 8 --output-on-failure`): **`179/179` Passed** (`28.55 s`), including `kernel_table_selftest`, `plugin_symbols`, `gpu_kernel_audit`, `ops_doc`, `artifact_sums`, `dashboard_page`, `dashboard_test`, `server_test`, `device_test`, and `loop_adapter_test`.
- **Real adapter suite** (`RAD_LOOP_ADAPTER_REF=/home/mtita/dev/radiance/build/looped-ref ROCR_VISIBLE_DEVICES=99 ctest --test-dir build -R "^loop_adapter_test$"`): **`1/1` Passed** (`5.74 s`, `612` checks over `52` cases).
- **--check config parity** (`ROCR_VISIBLE_DEVICES=99`): `/home/mtita/radiance-qwen4exp.yaml` output is byte-identical to mainline `v2.9.0`; temp checks pointing `radiance-home` at `build/radiance_home` pass for `qwen4exp` and `qwen4-35b`, and `build/looped-ref/t2-spec5.yaml --check` exits `0`.
- **Chain scalar audit** (`tests/chain_scalar_audit.py`): `3498` chained kernels (`2403` keep `s_dcache_inv`, `1095` skip it, `6` flagged `BAD`, all 6 inside upstream `v2.9.0`'s `libr4d/r4d_rmsnorm_quant_i8.hip`, `0` in `r4dchain_attn_decode`).
- **GPU `ctest -L gpu` parity audit (`ROCR_VISIBLE_DEVICES=0,1`)**: **`26/51` Passed**, including every fork-touched device suite (`device_test_card`, `device_test_nosvm`, `device_test_hostkargs`, `mem_test_card`, `runtime_test_card`, `runtime_test_hostkargs`, `place_test_card`) and `r4d_selftest` LoRA/GDN smoke rows (`lora_shrink_wmma`, `lora_shrink_wmma_q`, `lora_shrink_scalar`, `lora_expand_scalar`, `gdn_recurrent_update_k128_v128_bf16_fp32state`). All `25` failing `ctest -L gpu` entries match untouched mainline `v2.9.0` (`7/7` non-kbench device tests `dspark_device_test`, `spechub_device_test`, `r4d_swiglu_rows_device_test_card`, `sconv_device_test_card`, `l2clip_device_test_card`, `nemotron35_device_test_card`, `r4d_ggml_wmma_device_test_card`; `kbench`/`kbench_moe`/`kbench_model_*` ratchet/accuracy failures including `1802` checked / `47` failed / `12` diverged on `qwen3.8-next-flash-iqr-v4_kvi8`; and split-prefill tolerances in `attn_prefill_h256_gqa{6,2}_bf16kv` inside `r4d_selftest`).

### Measured Quality (`v2.9.0` on `qwen3.8-next-flash-iqr-v4.rad`, TP2 on Dual R9700)

Measured via `evalplus` (`HumanEval+`, `n=164`, `max_tokens=4096`) and `math-ai/aime25` (`AIME 2025`, `n=30`, `max_tokens=32768`, `2` truncations with `pred=None`), greedy (`temperature=0.0`, `top_k=1`, `workers=3`, `enable_thinking=true`, `VmSwap=0 kB`, `0` preemptions), alongside the pre-rebase `v2.4.1` baseline:

| Mode | Spec | HumanEval+ Base (`n=164`) | HumanEval+ Plus (`n=164`) | HE+ Total / Reasoning Tokens | HE+ Wall | AIME 2025 (`n=30`) | AIME Total Tokens (`avg`) | AIME Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.9.0` `baseline_stock` | 5 (win 7) | `0.927` (`152/164`) | `0.909` (`149/164`) | `138,336` (`843.5`/prob) / `113,831` | `317.34 s` | — | — | — |
| `v2.9.0` `looped_T2_spec` | 5 (win 7) | `0.957` (`157/164`, +3.0 pp) | `0.927` (`152/164`, +1.8 pp) | `97,977` (-29.2%) / `67,425` (-40.8%) | `335.99 s` | `27/30` (`90.00%`) | `312,989` (`10,433.0`) | `1,072.7 s` |
| *`v2.4.1` `baseline_stock` (hist.)* | 5 | `0.921` (`151/164`) | `0.890` (`89.0%`) | `137,232` / `113,007` | `280.27 s` | `25/30` (`83.33%`) | `368,147` (`12,271.6`) | `774.57 s` |
| *`v2.4.1` `looped_T2_spec` (`bd89ed48`, hist.)* | 5 | `0.963` (`158/164`, +4.2 pp) | `0.933` (`93.3%`, +4.3 pp) | `96,074` (-30.0%) / `65,607` (-41.9%) | `363.93 s` | `27/30` (`90.00%`) | `273,624` (`9,120.8`) | `1,040.40 s` |

### Measured Throughput, Latency, Memory & Telemetry (`v2.9.0`, `window-v290/`, 32k Context)

Note: Under `v2.9.0`, `num-speculative-tokens: 5` with `draft-depth: adaptive` and `draft-suffix: on` resolves the verify window to `7`. On `v290_patched_off`, `RAD_BUF_DERIVED` resolves mainline `v2.9.0`'s `projection_on` multi-level arena warning and unlocks arena lending plus the `282.73 MiB` prefill staging ring (`cold_32k` prefill `+17.4%` vs `baseline_stock`), while introducing a one-time `0.92 s` mover warm-up gap on `single_decode_1k` (`p95_inter_chunk_gap_s` remains `0.013 s`, identical to `baseline_stock`).

| Metric | `v290_baseline_stock` | `v290_patched_off` | `v290_looped_T1` | `v290_looped_T2_spec` (perf / eval) | `v290_looped_T3_spec` |
|---|---:|---:|---:|---:|---:|
| `cold_32k` prefill (`tok/s`) | `5,159.5` (`5,874.5` HE run) | `6,055.4` | `5,257.1` | `3,699.4` / `4,016.1` | `3,256.6` |
| `single_decode_1k` (`tok/s`) | `216.00` (`219.22` HE run) | `183.20` (`p95` `0.013 s`) | `195.16` | `153.34` / `133.05` (`144.16` smoke) | `115.40` (was `76.76` in `v2.4.1`) |
| `batch3_decode` aggregate (`tok/s`) | `441.51` (`325.29` HE run) | `413.79` | `301.59` | `208.75` / `307.82` (`293.86` smoke) | `224.53` (was `154.73` in `v2.4.1`) |
| `step_ms_decode_best` (`ms`) | `11.73` (`11.66` HE run) | `11.76` | `12.58` | `18.31` / `17.75` (was `18.48` in `v2.4.1`) | `24.03` (was `29.14` in `v2.4.1`) |
| `draft_accept` | `0.632` (`0.666` HE run) | `0.619` | `0.629` | `0.656` / `0.691` | `0.663` |
| KV cache / card (`GiB`, tokens) | `4.63` (`786,508`) | `4.63` (`786,508`) | `4.63` (`786,508`) | `6.10` (`786,512`) | `7.56` (`786,536`) |
| `experts-from-host` / rank (`GiB`) | `6.78` | `7.06` | `7.08` | `9.24` | `10.78` |
| `VmRSS` (`GiB`) / `VmSwap` | `36.57` / `0 kB` | `36.69` / `0 kB` | `36.97` / `0 kB` | `40.46–40.47` / `0 kB` | `41.44` / `0 kB` |
| `/stats` `loop_adapter` | absent | `{"available": false}` | `passes=1`, `20.3 MB` | `passes=2`, `153.6 MB`, `bridges=9` | `passes=3`, `166.3 MB`, `bridges=9` |
| `/metrics` `radiance:loop_adapter_*` | `0` gauges | `0` gauges | `3` gauges | `3` gauges | `3` gauges |

## 6. Known Limitations

1. **`dflash_bridges` skipped**: The adapter checkpoint includes 9 `dflash_bridges` tensors for DFlash drafters; `qwen4exp` drafts with its built-in MTP head and skips them cleanly.
2. **Speculative ceiling (`--loop-passes <= 4`)**: Fused GDN update launchers bound `sidx_stride <= 25` (`6` columns per pass with speculation), so `--loop-passes > 4` with speculation is refused at declare.
3. **`F32 -> BF16` `scale_rows` narrowing**: The workspace entry narrows `row_rms` from `F32` to `BF16` because `scale_rows` constrains scale `s` to the stream dtype.
4. **Mixed-GPU card pinning**: On systems with a `gfx1200` display GPU alongside dual `gfx1201` R9700 cards, pin `cards: [0, 1]` or `ROCR_VISIBLE_DEVICES=0,1` when running GPU tests or servers.
