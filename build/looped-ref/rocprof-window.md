# rocprof window: attributing the +9.99 ms decode gap and the pass-2 prefill gap

Three numbers are on the table, from this window's recorded runs:

| quantity | looped | stock | delta |
| --- | --- | --- | --- |
| `step_ms_decode_best` (`looped_T2`) | 21.19 ms | 11.20 ms | **+9.99 ms** |
| `step_ms_decode_best` (`looped_T1`) | 13.41 ms | 11.20 ms | **+7.78 ms** |
| `cold_32k` prefill | 4,472.3 tok/s | 7,001.5 tok/s | **-2,529.2 tok/s** |
| `experts-from-host` (diagnose note) | 8.88 GiB/rank | 6.78 GiB/rank | **+2.10 GiB/rank** |

The `experts-from-host` line is the `host_weight_bytes` note (`core/diag/checks.cpp:380-387`,
"8.86 -> 8.88" arithmetic in `memory-tightening.md`); the older captures read 21.07 ms and
4,550.4 tok/s (`gpu-window.md`), which is what these runs moved.

The question the GPU window must answer: is the gap **kernel time** (the looped core's per-pass
launches: LoRA shrink/expand at M=1..8 over 140 core + 70 coda sites, GDN, QSA, MoE expert gemm,
HC mix) or **PCIe / experts-from-host time** (`placement: expert_tiered` + `host-pool-mib: 24576`
streaming pinned host expert pools onto the card, `core/runtime/stager.h:5-7`: the stager
"copies an off-card weight into VRAM ahead of the op that reads it").

Rules for the window: `:8000` is stopped by the operator, never by these commands. Every run
below is wrapped by `rocprofv2` with the known-good pattern from `gpu-window.md`
(`rocprofv2 -k "lora_shrink_wmma_kernel.*|lora_expand_tiled_kernel.*" -d prof/lora <cmd>`),
extended per hypothesis. `R4D_KNAME(x)` is `x` (`libr4d/r4d_launch.h:14`), so the demangled
names are exactly what `-k` matched.

## 0. Preconditions (host, no card)

```sh
cd /home/mtita/dev/radiance-looped
cmake --build build -j 8                                   # the binary the arms wrap
grep -n "loop-adapter\|loop-passes" /tmp/looped-adapter-ref >/dev/null 2>&1 || \
  ls /tmp/looped-adapter-ref                                # the adapter dir the yamls point at
```

The arms all wrap the same binary and the same main config, overriding only what the
hypothesis needs (`--radiance-home` `core/config.cpp:749`, `--loop-adapter` `:744`,
`--loop-passes` `:748`):

```sh
BIN=/home/mtita/dev/radiance-looped/build/bin/radiance
CFG=/home/mtita/radiance-qwen4exp.yaml        # tp2, expert_tiered, host-pool-mib 24576, n_spec 5
HOME1=/home/mtita/dev/radiance-looped/build/radiance_home   # the looped arch plugin
```

`--loop-passes` without `--loop-adapter` is refused (`core/config.cpp:1609-1611`), so both flags
travel together on every arm. The tree's own step counters — `RADIANCE_LOG_STEPS`
(`core/engine.cpp:1678-1680`, one line per step with its phase) and `RADIANCE_PROFILE_EVERY`
(`core/engine.cpp:1833-1841`, the `--profile-ops` dump period) — mark the step windows the CSV
sums are cut by. `--profile-ops` itself (`core/config.cpp:535/:1523`) synchronises around every
launch and "restores synchronisations" (`core/diag/checks.cpp:399-403`), so it is a per-op
cross-check, never the measured arm.

## 1. The kernel inventory, with `path:line`

Names exactly as the looped core launches them for `qwen4exp` (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:92-98`
composes `rad_block_gdn_q`, `rad_block_hc`, `rad_block_moe_q`, `rad_qsa`, `rad_block_mtp_hc`):

| op (declared) | `__global__` name (demangled) | template | definition | launch |
| --- | --- | --- | --- | --- |
| `lora_shrink` | `r4d_lora::lora_shrink_wmma_kernel<0, true, true>` (codes: `<3/4/5, VX, VA>`) | `<ADT, VX, VA>` | `libr4d/r4d_lora_bf16.hip:378` | `:1017`, entry `:1079` |
| `lora_expand` | `r4d_lora::lora_expand_tiled_kernel<0, true>` | `<YDT, V>` | `:491` | `:1031`, entry `:1133` |
| `lora_expand_mm` (never declared by the loop) | `r4d_lora::lora_expand_mm_kernel<0, true>` | `<YDT, V>` | `:608` | `:1038`, entry `:1161` |
| scalar fallbacks | `r4d_lora::lora_shrink_kernel<ADT>` / `lora_expand_kernel<YDT>` | `<ADT>` / `<YDT>` | `:189` / `:210` | `:778` / `:784`, entries `:1047` / `:1058` |
| `gdn_recurrent_update` / `gdn_conv_recurrent_update_k128_v128_bf16` | `halo_gdn_recurrent_update_kernel<ABF16, NORM, VS, NT, ANC, STG, SDT, CV, CH>` | 9 params | `libhalo/halo_gdn_recurrent_update_k128_v128_bf16_fp32state.hip:799` | `:889` (plain), `:1021` (fused conv, `CV=1`, row `libhalo/halo_rows.cpp:9128`, entry `:1164`) |
| `gdn_chunk_scan_k128_v128_c64_bf16` (prefill) | `halo_gdn_chunk_scan_kernel<SDT, H0, HT>` | 3 params | `libhalo/halo_gdn_chunk_scan.hip:160` | row `libhalo/halo_rows.cpp:9080` |
| `qsa_work_bf16` | `qsa_work_kernel<CH>` | `<CH>` | `libhalo/halo_qsa_work_bf16.hip:121` | `:163` |
| `qsa_block_key_bf16` | `qsa_block_key_kernel<CH>` | `<CH>` | `libhalo/halo_qsa_block_key_bf16.hip:132` | `:164` |
| `qsa_score_bf16` | `qsa_score_kernel<VPL, HEADS>` | `<int, int>` | `libhalo/halo_qsa_score_bf16.hip:65` | `:414` (`qsa_score_mx_kernel<HEADS, CH>` `:342` is the wide form) |
| `qsa_select_i32` | `qsa_select_kernel<Signed, CH>` | `<bool, CH>` | `libhalo/halo_qsa_select_bf16.hip:302` | `:1168` (`qsa_select_wide_kernel` `:419` stays plain) |
| `qsa_tail_store_bf16` | `qsa_tail_store_kernel<CH>` | `<CH>` | `libhalo/halo_qsa_tail_store_bf16.hip:67` | `:94` |
| `moe_gemm_iqr` / `moe_gemm_iqr_mod4` | `moe_iqr_kernel<F, KW, RTB, MAP, NT, TPW, CH>` | 7 params | `libhalo/halo_moe_iqr.hip:559` | `:603`, rows `libhalo/halo_rows.cpp:10131` / `:10146` |
| `moe_gemm_w4a8` / `i8a8` / `fp8a8` / `mxfp4a8` | `moe_gemm_q_kernel<W4, ES, NTL, WGN, HC, FKP, MTP, WMP, CH>` | 9 params | `libhalo/halo_moe_gemm_q.hip:1059` | entries `:1942` / `:1947`; rows `:10036` / `:10055` |
| `moe_gemm_q` decode down | `moe_down_dec_kernel<W4, CH>` | `<int, CH>` | `libhalo/halo_moe_gemm_q.hip:1220` / `:1926` | row family `:10028+` |
| `hc_read_e4m3` (mix) | `hc_mix_kernel` (non-template; `hc_norm_kernel` `:41`, `hc_inj_kernel` `:94`) | — | `libhalo/halo_hc_read.hip:113` | `:1578` (`hc_norm` `:1551`, `hc_inj` `:1567`), entry `:1473` |
| `ar_hc_write` / `ar_gather_hc_write` | `halo_ar_hc_write_kernel` / `halo_ar_gather_hc_write_kernel` | `<bool>` | `libhalo/halo_ar_oneshot_2rank_exact.hip:149` / `:237` | `:421` / `:427`, rows `:10894` / `:10924` |
| GDN/KDA sibling (GLM, **not** qwen4exp) | `kda_replay_kernel` / `kda_rows_kernel`, entry `halo_rad_kda_update` | — | `libhalo/halo_kda.hip:34` / `:82` | `:344`, row `libhalo/halo_rows.cpp:9151` |

The pinned qwen4exp decode list (`libhalo/halo_rows.cpp:12342-12356`) names the same rows:
`"hc_read_e4m3"`, `"moe_gemm_iqr"`, `"moe_gemm_iqr_mod4"`, `"gdn_conv_recurrent_update_k128_v128_bf16"`,
`"ar_hc_write"`, `"ar_gather_hc_write"`, `"qsa_work_bf16"`, `"qsa_tail_store_bf16"`,
`"qsa_block_key_bf16"`, `"qsa_score_bf16"`, `"qsa_select_i32"`. The loop declares exactly
`lora_shrink` / `lora_expand` (`arch/common/rad_block_loop_lora.h:318` / `:328`, `S = 1`,
`R = rank16 = 16`) over **140 core sites and 70 coda sites** (`:151`), and at `--loop-passes 1`
the core family is never read (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:986-989` `if (pass == 0 &&
LP.Q == 0) continue;`) — the T=1 arm is the coda's 70 sites alone.

rocprofv2 flag set for this stack (ROCm 7.2.4; option table in the [ROCm comparison doc](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/conceptual/comparing-with-legacy-tools.html)):
`-k <regex>` kernel filter, `-d <dir>` output directory, `--kernel-trace`, `--hip-trace`
(which on rocprofv2 **includes kernel dispatches and memory copies** — `--memory-copy-trace`
is rocprofv3-only, and `--memory2-trace` / `--stats` are rocprofv1 flags that do not exist on
rocprofv2), `--output-format csv`, `--basenames off` to keep the full demangled template names.
TP2 spawns one process per rank, so each `-d` dir holds one CSV per rank; the aggregators below
sum across files, which is per-rank accounting against the 8.88 GiB/rank figure.

## 2. Hypothesis A — LoRA dispatch at M=1..8 across 140+70 sites

Does the sum of the two looped LoRA kernels explain the +9.99 ms?

```sh
RADIANCE_LOG_STEPS=1 rocprofv2 --kernel-trace --hip-trace -k "lora_shrink_wmma_kernel.*|lora_expand_tiled_kernel.*" \
  --basenames off --output-format csv -d build/looped-ref/rocprof/lora-t2 -- \
  "$BIN" --config "$CFG" --radiance-home "$HOME1" --loop-adapter /tmp/looped-adapter-ref --loop-passes 2
# same arm, one pass (coda sites only):
RADIANCE_LOG_STEPS=1 rocprofv2 --kernel-trace --hip-trace -k "lora_shrink_wmma_kernel.*|lora_expand_tiled_kernel.*" \
  --basenames off --output-format csv -d build/looped-ref/rocprof/lora-t1 -- \
  "$BIN" --config "$CFG" --radiance-home "$HOME1" --loop-adapter /tmp/looped-adapter-ref --loop-passes 1
```

One-line per-kernel sum over every rank CSV (rocprofv2 `--kernel-trace` columns:
`Agent_Id, Kernel_Name, Dispatch_Id, ..., Start_Timestamp, ..., Durator` — `$2` is the demangled
name, `$11` the wall duration in ns; check the header once and shift the index if the build
reorders them):

```sh
awk -F, 'FNR>1 && $2!="" {s[$2]+=$11; n[$2]++} END {for (k in s) printf "%-64s %10.3f ms  %8d launches  %6.2f us avg\n", k, s[k]/1e6, n[k], s[k]/n[k]/1e3}' \
  build/looped-ref/rocprof/lora-t2/*.csv
```

What must be true for the hypothesis to hold, and what its failure says:

- Launch counts: T=2 = (140 core + 70 coda) x 2 kernels = **420 per decode step**; T=1 = 70 x 2
  = **140**. Grids must match `lora-dispatch.md` section 2: shrink `(ks, 1, 1)`, expand
  `(ceil(N/128), 1, 1)` at decode M, `z_fan` = 1 at `S = 1` (`r4d_lora_bf16.hip:952-959`).
- Device sums at the recorded p50s (shrink ~4.2 us, expand ~3.7 us, `lora-dispatch.md` section 3):
  T=2 ~ **1.6 ms**, T=1 ~ **0.55 ms**. That is ~16 % of +9.99 ms and ~7 % of +7.78 ms — so the
  expected outcome is that **kernel time alone does not explain the gap**, and the remainder is
  host dispatch. Read it beside `RADIANCE_DEBUG_ISSUE=1` (`core/runtime/issue.cpp:525-536`), the
  one tree-side toggle that splits the issue path's host cost into `own` (band scan, domain
  lookup, operand resolution) and `launch` (plugin shim + HIP) per op, precisely because "kernel
  traces and the per-op profiler only see device time".
- `lora_expand_mm_kernel`'s round-to-bf16 of `t` (`f2bf(A.t[...])`, `libr4d/r4d_lora_bf16.hip:648`,
  row `lora_expand_mm_wmma` `libr4d/r4d_rows.cpp:11654`) is **not in these sums and cannot be**:
  the loop declares `lora_expand`, never `lora_expand_mm` (`rad_block_loop_lora.h:328`). This
  arm's job is to prove the `mm` instantiation is not the decode cost, so the M-gated switch to
  it stays correctly refused on numerics (`lora-dispatch.md` section 4.3) rather than on a guess.

## 3. Hypothesis B — PCIe / experts-from-host streaming (prefill, 8.88 GiB/rank)

Does the H2D traffic the stager issues explain the 2,529.2 tok/s `cold_32k` deficit?

```sh
RADIANCE_LOG_STEPS=1 RADIANCE_KV_STAGE_TRACE=1 rocprofv2 --hip-trace \
  --output-format csv -d build/looped-ref/rocprof/h2d-t2 -- \
  "$BIN" --config "$CFG" --radiance-home "$HOME1" --loop-adapter /tmp/looped-adapter-ref --loop-passes 2
# same arm at --loop-passes 1 for the 6.78-style baseline delta
```

`RADIANCE_KV_STAGE_TRACE` prints "one line per pass that staged: the bytes it moved against the
bytes of history it could read" (`core/kvstream/stage.cpp:29-38`): `grep "stage pass phase"
<log>` gives MiB per pass directly. `RADIANCE_TRACE_ALLOC=N` (`core/device/dispatch.cpp:139`,
`:205`) logs every allocation of at least N bytes, which shows the pinned pool and the staged
slot sizes on the way up.

One-line H2D sum over the `--hip-trace` `API_CALL` rows (`$2` = API name, `$6` = duration ns,
`$8` = the `hipMemcpyAsync` direction enum — verify against the header):

```sh
awk -F, 'FNR>1 && $2=="hipMemcpyAsync" {t+=$6; n++; b[$8]+=$6} END {printf "H2D+D2H+D2D %d calls %.1f ms total; by direction: ", n, t/1e6; for (d in b) printf "%s=%.1f ms ", d, b[d]/1e6; print ""}' \
  build/looped-ref/rocprof/h2d-t2/*.csv
```

What closes the argument:

- `cold_32k` is one step (`--max-num-batched-tokens 4096` x `prefill-span: 2`), so cut the sums
  by the `RADIANCE_LOG_STEPS` `step N prefill` line and compare T=2 against T=1: the H2D byte
  delta is the core family's expert block, the 2.10 GiB/rank the diagnose note added.
- If prefill H2D time is a large fraction of the step wall (rule of thumb: >= 30 % of the
  2,529.2 tok/s deficit's worth of wall), **PCIe is the prefill gap**: the levers are the ones
  the note names (`core/diag/checks.cpp:384-386`): `vram_kv`, `experts`, `experts-from-host` on
  `t2-spec.yaml`, a shorter `--max-model-len`, `--kv-cache-dtype i8`, `--host-pool-mib`.
- If H2D is small and the kernel sums of hypotheses A and C together track 21.19 / 13.41 ms,
  the prefill gap is kernel-side `M`-scaling instead — `lora_expand`'s `N x R x 2 x ceil(M/32)`
  B re-read (60 MB at M=4096 for one site, `lora-dispatch.md` section 3) — and the follow-up is
  the packer's uniform per-site pitch, not the link.

## 4. Hypothesis C — per-pass GDN / QSA / MoE-gemm / HC-mix cost

Is the marginal pass a kernel-bound ~2.2 ms (the T=1 delta) plus a super-linear second pass, or
more?

```sh
RADIANCE_LOG_STEPS=1 rocprofv2 --kernel-trace \
  -k "halo_gdn_recurrent_update_kernel.*|halo_gdn_chunk_scan_kernel.*|qsa_(work|block_key|score|select|tail_store)_kernel.*|moe_iqr_kernel.*|moe_gemm_q_kernel.*|moe_down_dec_kernel.*|hc_mix_kernel.*|hc_norm_kernel.*|hc_inj_kernel.*|halo_ar_hc_write_kernel.*" \
  --basenames off --output-format csv -d build/looped-ref/rocprof/passes-t2 -- \
  "$BIN" --config "$CFG" --radiance-home "$HOME1" --loop-adapter /tmp/looped-adapter-ref --loop-passes 2
```

Per-step sums need the step boundaries, so pair the CSV with the log:

```sh
python3 -c 'import csv,glob,re,sys
steps=[(float(m.group(1)),int(m.group(2))) for m in (re.search(r"(\S+)\S* .*step (\d+) (decode|prefill)",l) for l in open(sys.argv[1]) if "step " in l) if m]
agg={}
for f in glob.glob("build/looped-ref/rocprof/passes-t2/*kernel_trace*.csv"):
    for r in csv.reader(open(f)):
        if r and r[1].startswith(("halo_","qsa_","moe_","hc_")):
            t=int(r[10]); w=max((ts for ts,si in steps if ts<=t), default=-1)
            k=(si,r[1]); a=agg.setdefault(k,[0.,0]); a[0]+=int(r[-1]); a[1]+=1
for (si,k),(s,n) in sorted(agg.items()): print(f"step {si} {k:70s} {s/1e6:8.3f} ms {n:6d}")' step.log
```

What to read:

- At steady decode (M=1..8 verify rows, `n_spec = max(5, draft_suffix_max) = 7`,
  `core/engine_bringup.cpp:1692-1699`), the whole-kernel sum of the T=2 run must approach
  **21.19 ms** and the T=1 run **13.41 ms** if the step is kernel-bound. The T=1 - stock
  relation already says a single extra pass of GDN + QSA + MoE + HC costs ~+7.78 ms, not the
  ~+2.2 ms the per-kernel p50s predict (`state_index_width` 12 columns at T=2, 18 at T=3,
  ceiling 25, `qwen4exp_fp8.cpp:883`), so this arm measures where the non-linearity lives:
  the `moe_iqr_kernel` gate_up/down pair per layer per pass, the `hc_read_e4m3` mix re-read of
  the four HC streams, or the factor-pool reads the second pass adds on top of `ar_hc_write`.
- The per-kernel deltas T=2 minus T=1 name the marginal-pass kernel; whichever delta carries
  the extra ~7.8 ms is the one a follow-up must touch.

## 5. How to read the result — which sum must explain 9.99 ms

| measured pattern | verdict | follow-up it justifies |
| --- | --- | --- |
| A sum ~1.6 ms (T=2), C sum ~13 ms, neither near 21.19, `RADIANCE_DEBUG_ISSUE` `own`+`launch` x issues/step ~ the remainder | the gap is **host dispatch**, not kernel time | cross-site LoRA batching in the packer / new byte-identical instantiations in `libr4d/r4d_rows.cpp` (the only path `lora-dispatch.md` section 4 left open; predicted delta moves off 0.00 ms once the sums prove the launch tax) |
| A + B + C sums close 21.19 and 13.41 within a few % | the step is **kernel-bound**; the +9.99 ms is the marginal pass' kernels | optimise the C delta kernel (GDN state copies, `hc_mix`, or `moe_iqr_kernel` at 12-column rows); the 6.78 -> 8.88 GiB delta stays memory-side and is argued with `vram_kv` / `experts` re-measurements |
| B's prefill H2D dominates the `cold_32k` step wall | the prefill gap is **PCIe / experts-from-host** | memory plan (`--host-pool-mib`, `--kv-cache-dtype`, `--max-model-len`, `--tp`) plus re-measure `t2-spec.yaml`; no kernel change |
| A's decode grids show the `(ks, 1, 1)` / `(ceil(N/128), 1, 1)` shapes but sums exceed 1.6 ms by ~2x | per-launch gap grew with the loop's stream churn | re-audit the M-gated rows decision with fresh numbers — still not `lora_expand_mm_wmma` at decode, because `:648`'s bf16 rounding moves `y` |

A follow-up code change is justified only when a sum accounts for the named delta within the
measurement error and the owning file is in scope; `lora-dispatch.md` section 4 and the pinned
`graph_hash` values stand until then. Nothing in this note changed code: `git status` shows the
pre-existing `tests/CMakeLists.txt` edit and this file only, and no `radiance` process was
signal from these pages.
