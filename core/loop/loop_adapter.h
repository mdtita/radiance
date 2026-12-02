/* loop_adapter.h -- the Looped-Qwen3.8-Flash-Next adapter: `ckpt_final.json` plus
 * `ckpt_final.safetensors`, read at startup into a host-side catalogue.
 *
 * The adapter is not a runtime LoRA. Its factors are conditioned on which pass of the looped core is
 * running (`p_idx = p - 1` and `rem_idx = T - 1 - p` index the same `[max_passes - 1, ...]` tensor), so
 * one `RadBatch::lora_slot` per step cannot express it, and its rank-16 deltas sit on weights the trunk
 * reads through a fused kernel. It is therefore a table of its own, which the engine hands to the
 * architecture plugin and which declares its own buffers (docs/../../build spec §4). This file is the
 * host side only: nothing here touches a device, so the loader is testable without a GPU.
 *
 * Stage 1 loads, validates and reports; it does not upload. The catalogue is the promise Stage 3
 * declares against, which is why a tensor the loader cannot name is refused rather than skipped: an
 * adapter that is silently missing its mixer weights still runs, and its output is simply wrong.
 *
 * Reference: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next, whose training-side
 * `layers.py` defines the fold. Two of its details are load-bearing and encoded below: the mixer's
 * per-pass deltas are `dkappa_pass`/`dkappa_rem` (not `delta_kappa_*`), and a partially present gate
 * family must fail here because both reference implementations skip the whole fold when one key is
 * missing. `t_max: null` means uncapped (the supervisor's Q-3), which is the torch reading; the
 * published CUDA engine mis-reads it and caps at 3.
 */
#pragma once

#include "../rad_internal.h"

#include <string>
#include <vector>

namespace rad {
namespace loop {

/* The sidecar's `loop_config`, plus what this build decides from it. Field names follow the sidecar
 * so a log line and this struct say the same thing. */
struct LoopConfig {
    /* The looped core: model layers [core_start, core_end), T passes deep. Pass 0 runs base-only;
     * passes 1..T-1 add the workspace entry and the per-step mixers. */
    int core_start = 16;
    int core_end = 32;
    int max_passes = 8;      /* tensor extent + 1: the [7, ...] conditioning slots */
    int t_max = -1;          /* -1 = uncapped, which is `null` in the sidecar (Q-3) */

    /* The served depth, from --loop-passes. `num_passes_json` is kept only to warn when the
     * checkpoint was trained at a different depth than the one being served. */
    int num_passes = 1;
    int num_passes_json = 0;

    int entry_rank = 128;    /* workspace_entry: [rank, 2 * hc_dim] then [hc_dim, rank] */
    int mixer_rank = 128;    /* per-core-step cross-pass mixer, same shape family */
    int lora_rank = 16;
    int router_lora_rank = 16;
    int coda_lora_rank = 16;
    double lora_alpha = 32.0;   /* scale is alpha / rank, never alpha / sqrt(rank) */
    int coda_lora_layers = 8;   /* LoRA'd layers from core_end; layers past it carry nothing */

    bool per_pass_conditioning = true;
    bool lora_moe_router = true;
    bool fp32_lora_eval = false;
    bool enable_dflash_bridges = false;
    double loop_cd_omega = 0.0;   /* nonzero is LoopCD-Hidden, which this build refuses */
    std::string mode;             /* must be "gated_workspace" */
    std::string lora_targets;     /* must be "routing_and_out" */
    std::string loop_cd_ref;
    std::vector<int> dflash_tap_layers;

    int core_len() const { return core_end - core_start; }
    /* The conditioning slot cap: none unless the sidecar names a `t_max` at or above 2. */
    int max_slot() const { return t_max >= 2 ? (t_max - 2 > 0 ? t_max - 2 : 0) : -1; }
};

/* One adapter tensor in the catalogue. Shapes are as written in the safetensors header, row-major,
 * and `bytes` is the whole extent; everything in the published checkpoint is F32. */
struct LoopTensor {
    std::string name;
    std::vector<int64_t> shape;
    uint64_t offset = 0;      /* into Adapter::bytes() */
    uint64_t bytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return shape.empty() ? 0 : n;
    }
};

/* A loaded, validated adapter. Movable, not copyable: the data block is hundreds of megabytes. */
class Adapter {
public:
    Adapter() = default;
    ~Adapter();
    Adapter(Adapter&&) noexcept;
    Adapter& operator=(Adapter&&) noexcept;
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;

    /* `path` is a directory holding `ckpt_final.json` and `ckpt_final.safetensors`, or the
     * `.safetensors` file itself, whose sidecar sits beside it. `cli_passes` is --loop-passes; the
     * sidecar never decides the served depth (the reference takes it from the CLI too).
     *
     * Returns RAD_OK with `*this` filled, or a negative code with a message in `err` that names the
     * file, the key or tensor, and what was expected. Refuses: a missing or unreadable sidecar or
     * weight file; a tensor that is not F32 or whose extent contradicts `loop_config` (a rank that
     * does not match the [rank, K] factors, a conditioning tensor narrower than the passes being
     * served); a partially present per-pass gate family; `mode`, `lora_targets`,
     * `per_pass_conditioning: false`, `fp32_lora_eval: true`, `loop_cd_omega != 0`, or a
     * `core_start`/`core_end` other than the 16/32 this build was written for; and any tensor whose
     * prefix is not one the loader maps. `enable_dflash_bridges` is the one exception: it warns once
     * and leaves those tensors out (Q-4), because qwen4exp drafts with the MTP head and nothing in
     * either reference implementation reads them. */
    int load(const std::string& path, int cli_passes, std::string* err);

    const LoopConfig& config() const { return cfg_; }
    /* Stable across runs and across the two files' byte-for-byte copies: FNV-1a 64 over, in this
     * literal order, the sidecar's bytes, the safetensors header's bytes as stored -- the whole span
     * between the 8-byte length and the data section, padding included -- then for every tensor the
     * file lists, in name-sorted order, its name and each shape dimension as eight little-endian
     * bytes. Every tensor, including the nine the loader skips: a file whose bridge tensors differ
     * is a different file, even though the catalogue is the same. Published constants (offset basis
     * 14695981039346656037, prime 1099511628211), not the truncated basis core/cvec.cpp carries --
     * tests/loop_adapter_test.cpp recomputes this independently, and the two spellings differ, so
     * which one is meant has to be written down. It is the prefix-cache salt's first input, so it
     * must not depend on load order, paths, the served pass count, or timestamps. */
    uint64_t digest() const { return digest_; }
    const std::string& path() const { return path_; }
    const std::vector<uint8_t>& bytes() const { return bytes_; }

    size_t tensor_count() const { return tensors_.size(); }
    const std::vector<LoopTensor>& tensors() const { return tensors_; }
    const LoopTensor* find(const std::string& name) const;
    /* The F32 elements of a catalogue entry, or null for a name the file does not carry. */
    const float* data(const std::string& name) const;

    /* The names left out on purpose, for the one-time warning. */
    const std::vector<std::string>& skipped() const { return skipped_; }

    /* Counts the architecture plugin declares against, derived from the catalogue rather than
     * hard-coded so a checkpoint with a different mix fails its own declare rather than this one. */
    int n_core_gdn_steps() const { return n_core_gdn_; }
    int n_core_qsa_steps() const { return n_core_qsa_; }
    int n_coda_layers() const { return n_coda_; }

private:
    friend class Loader;   /* the .cpp's parsing helper, the only thing that fills these */
    LoopConfig cfg_;
    std::string path_;
    uint64_t digest_ = 0;
    std::vector<uint8_t> bytes_;
    std::vector<LoopTensor> tensors_;
    std::vector<std::string> skipped_;
    int n_core_gdn_ = 0, n_core_qsa_ = 0, n_coda_ = 0;
};

/* The catalogue's tensor-name prefixes, exported for the tests and for the plugin's own lookups.
 * `core_steps.<i>.`, `coda.<j>.` and `workspace_entry.` are the three families; anything else is
 * refused at load. */
bool is_known_prefix(const std::string& name);

}  /* namespace loop */
}  /* namespace rad */
