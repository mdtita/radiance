/* rad_block_loop_lora.h -- the loop adapter's rank-16 projection patch, shared by the three blocks
 * whose projections a `--loop-adapter` checkpoint carries: the gated delta net
 * (rad_block_gdn_q.h), the routed feed-forward block (rad_block_moe_q.h) and the gated attention
 * block (rad_block_attn_gated_q.h).
 *
 * `--loop-adapter` runs the core's layers T times (`--loop-passes`, 1..8) inside one step. Pass 0
 * runs the base weights alone -- the checkpoint's first pass is the plain layer. Passes 1..T-1 read
 * their own recurrent state column and write their own attention cache, both by an operand offset
 * into the KV group at the group's own pitch, and add this checkpoint's patch to every projection
 * the block owns. The factors themselves are persistent buffers the plugin declares once and the
 * loader fills (core/loop/loop_adapter.h); a block declares only the two ops below and its own
 * scratch, and issues the pair after the base GEMM has written its output (docs/OPS.md:136-137):
 *
 *     lora_shrink{M,K,R,S,group?/opt,dtype}: a, a_scale?, slot, lora_a -> t
 *     lora_expand{M,N,R,S,dtype}:            t, slot, lora_b, scale, y:inout
 *
 * ============================== WHY THE PER-PASS GATE FOLDS INTO `lora_b` =====================
 *
 * The reference gates the RANK BOTTLENECK, not the projection's output. `gate = 1 +
 * pass_delta[p] + rem_delta[rem]` is one f32 per rank channel per pass, and the patch is
 *
 *     y += ( (x . A^T) * gate ) . B^T * scale,        scale = alpha / rank = 32 / 16 = 2.0
 *
 * `gate` scales the rank axis, and the second contraction is a sum over exactly that axis, so it
 * can be pulled into B's columns instead of applied to `t`:
 *
 *     y += (x . A^T) . (gate * scale * B)^T     <=>     b_eff[pass] = b * (gate * scale)
 *
 * with `a` and the scale row left as stored. The fold is exact rather than merely close -- a scalar
 * on a term of a sum the same f32 accumulator already runs over -- and it costs the issue nothing:
 * no gate operand, no per-pass scale row, one rounding, in the packer, once. (Build spec §2.5; the
 * torch reference gates the bottleneck at T:layers.py:634-667.)
 *
 * ============================== THE THREE-WAY PASS RULE =======================================
 *
 * Every block that carries these patches threads one `int pass` through its step, and every block
 * reads it the same way. It is a small enum, not a count:
 *
 *   pass == -1  the layer is OUTSIDE the looped core (the coda). Its LoRAs are keyed on pass 0 and
 *               carry no gate, so they apply at T = 1 and on every pass of the core alike: issue,
 *               with the factor block 0.
 *   pass == 0   the core's first pass runs base weights alone. Issue NOTHING -- not a shrink, not
 *               an expand, no scratch touched (C:src/kernels/cuda/loop_adapter.cu:872-891).
 *   pass >= 1   issue with `lora_b` and `scale` offset to the factor block `pass - 1`, because the
 *               packer stores one block per pass beyond the first.
 *
 * A block that treats -1 as 0 drops the coda's patch; a block that issues on 0 makes the core's
 * first pass double-count it. Both are silent.
 *
 * ============================== WHY S = 1 AND A SLOT ARRAY OF ZEROS ===========================
 *
 * `slot` is the batch's per-token adapter id, and a row is patched only when its slot lies in
 * [0, S): `row_slot()` returns -1 outside that range and the row is left exactly as the base GEMM
 * wrote it (libref/ref_lora.cpp:29-33; the row text says the same, "for each row m whose s =
 * slot[m] is in [0, S)", libr4d/r4d_rows.cpp:4561-4569). This feature does not select a pass with
 * it, for two reasons. `RadBatch::lora_slot` is one value for the whole step, uploaded once per
 * step (core/runtime/issue.cpp:543-587), and a looped core records all T passes into one tape, so
 * no value in it can differ between them. And every row of every pass here is patched: the pass is
 * a property of the issue, not of the token. So S = 1, `slot` is one persistent I32 array of zeros
 * shared by every site, and the pass is chosen by which bytes `lora_b` and `scale` point at.
 * `y` is an INOUT operand read-modify-written in place (`y[m,n] = y[m,n] + sc * acc`,
 * libref/ref_lora.cpp:137-141), which is why the pair's `y` must be the very buffer the base GEMM
 * wrote -- taken from the caller, never reconstructed here.
 *
 * ============================== TP2: AN OFFSET, AND A PITCH WHERE K IS SPLIT ==================
 *
 * Every extent in `LoopLora` below is FULL AND UNSHARDED -- what the packer stored -- and this
 * rank's slice is taken at issue:
 *
 *   N split (a row-sharded projection): `lora_b` starts at element `pass_slot * (N * rank) +
 *     n_lo * rank` of its buffer -- the byte offset `n_lo * rank * 2` inside this pass's block --
 *     and `scale` at element `n_lo`, the byte offset `n_lo * 4`. The `y` the caller hands over is
 *     already this rank's output; nothing about the model's channel numbering appears in it.
 *   K split (a column-sharded projection: the delta net's out-projection, the MoE's down-projection
 *     and attention's o_proj, each of which contracts a dimension the row-sharded projection in
 *     front of it split across ranks): the site needs rows [rank] of the factor at columns
 *     [k_lo, k_lo + k_len) -- a two-dimensional read at the FULL K's row pitch and a column offset.
 *     That is expressible, and only in one shape. `cols` on an operand narrows the last dimension and
 *     leaves every stride alone, so the declared width stays the row pitch
 *     (abi/rad_runtime.h:895-896 and :905-907 `RAD_B_COL`, applied by core/runtime/issue.cpp:34-40
 *     `narrow_cols`), and `offset` is an element offset (abi/rad_runtime.h:893). But the two LoRA
 *     factor operands are not read through those strides unless they have three of them:
 *     `pool3` (libr4d/r4d_lora_bf16.hip:749-753, "anything but rank 3 is read dense") is what reads
 *     `lora_a` at :854 and `lora_b` at :899, and libref/ref_lora.cpp:38-44 is the same function. So:
 *       - a site with `k_len == K` needs nothing: the dense read is exact;
 *       - a K-split site reads correctly when the A pool is declared RANK 3: shape
 *         [n_sites][rank][pitch], strides {rank * pitch, pitch, 1}, pitch the family's largest K.
 *         The slot axis stays 1 in effect (`S = 1`, `slot[m] = 0`), so `pool3`'s s0 adds nothing,
 *         `pool3`'s s1 is the pitch every site's rows advance by, and `RAD_B_COL` narrows the last
 *         dimension to `k_len` at element `a_off + k_lo` -- exactly the read above. Set
 *         `a_pitched` for such a blob. Nothing stands in its way on the host side: `oLoraShrink`
 *         (libr4d/r4d_rows.cpp:3032-3038) puts no rank limit on `lora_a`, `cLoraShrink` (:5572-5575)
 *         constrains only R, S and dtype, the row's own bound is `numel >= S*R*K` (:821 of the hip),
 *         and issue.cpp:47-53 checks the span against the BUFFER's element count, so the shape has to
 *         name every site, not one.
 *       - a K-split site in a blob declared rank 2 reads its neighbour's bytes: the dense read
 *         advances rows by the declared `K` parameter, which is `k_len`, not by the stored pitch.
 *         That pairing is refused at declare, loudly, rather than issued.
 *     Because a rank-3 pool carries one stride for the whole family, `a_off` is the running sum of
 *     `rank * pitch`, not of `rank * K_i`: a site whose own K is smaller than the pitch still
 *     advances by the pitch. `b_off` and `s_off` keep their ragged running sums -- N is never padded.
 *     The other way out, if the packer will not pad, is to store this rank's K slice and set
 *     `k_lo = 0` with `k_len` the stored width; the blocks then need no pitch at all.
 *
 * Every one of those four fields -- `k_lo`, `k_len`, `n_lo`, `n_len` -- belongs to the BLOCK, not to
 * the plugin: the plugin hands the container's extents and nothing else, because only the block
 * knows the extents it declared its weights at (see `rad_block_gdn_q.h` and `rad_block_moe_q.h`,
 * which fill them from their own config, and `rad_block_attn_gated_q.h:239-242` for the same four
 * lines on the attention side). `n_lo` is in the CONTAINER's column numbering, because that is the
 * numbering the pool is packed at, whatever the rank ends up reading. At `--tp 1` the container's
 * extents equal this rank's, so both offsets stay 0, both lengths stay full, and the narrowing is a
 * no-op. The pitch bound follows from the same numbers: a plugin that pads `a` to the family's
 * widest container K refuses a wider site outright, and `k_lo + k_len <= K`, so a narrowed read
 * cannot leave the site's padded rows -- the blocks check it anyway and refuse rather than clamp.
 *
 * A projection whose rank-owned output is more than one contiguous run of the model's channel
 * numbering is ONE ENTRY PER RUN -- `lora_expand`'s `N` is a declared parameter and not an operand
 * extent, so one entry cannot span two runs of different width. `linear_attn.in_proj_qkv` is the only
 * one on this family: its output is [q|k|v], each sharded over its own heads, so rank r holds three
 * runs (its q rows, its k rows, its v rows) of the full 10240. Entry i covers `n_len` model channels
 * starting at `n_lo`, and its width in `y` is the same count, taken at the block's cumulative column
 * offset -- which for [q|k|v] is exactly the layout the block already reads it at.
 */
#ifndef RAD_BLOCK_LOOP_LORA_H
#define RAD_BLOCK_LOOP_LORA_H

#include "rad_linear.h"

#include <cstdio>

namespace rad {
namespace arch {

/* The ABI spells the empty handle RAD_NULL_HANDLE (abi/rad_types.h:333) and keeps one name for
 * every handle type. These are the two spellings this feature's blocks read. */
#ifndef RAD_BUF_NONE
#define RAD_BUF_NONE RAD_NULL_HANDLE
#endif
#ifndef RAD_OP_NONE
#define RAD_OP_NONE  RAD_NULL_HANDLE
#endif

/* One column run of one patched projection of one block: where in the family's factors it lives,
 * the extents they are stored at, and the two ops declared for them. A block keeps its entries in
 * one list, grouped by `site` and, within a site, in the order the runs' columns appear. */
struct LoopLora {
    /* The factors, as core/loop/loop_adapter.h's packer stores them. It produces ONE concatenated
     * blob per family -- `loop.core_a`, `loop.core_b`, `loop.core_scale`, and the coda's three --
     * and the plugin declares one RAD_BUF_PERSIST per family, so on every site of a family these
     * three handles are the same handle and the site differs only by `a_off`, `b_off`, `s_off` and
     * `b_pass_stride`. That is the representation, not a shortcut: 140 core sites and 70 coda ones
     * would otherwise be 210*3 declarations the arena has to bound one by one, a graph listing that
     * many lines of it, and a loader whose name contract is per layer instead of per family. Do not
     * tidy it back.
     *
     * The layout inside a blob is NOT per site: it is pass-major, and inside a pass the sites in
     * their declared order. So the step from one pass's block to the next is the whole family's
     * width, not this site's: `b_pass_stride` is (the sum of N over EVERY site of the family) * rank
     * * 2 bytes -- for this checkpoint's core family, Sum N = 361,600 over 140 sites, so 11,571,200
     * bytes a pass. Do not write the closed form for one site (`N * rank * 2`): it is right on a
     * family of one site and reads the neighbouring site's factors on every other.
     *
     * The same running-sum rule gives the three offsets, and N is ragged across sites (512 for a
     * router, 10240 for `in_proj_qkv`, 640 for a shared expert, 12288 for `q_proj`), so none of them
     * factors: `a_off` is the sum over earlier sites of rank * K_i, `b_off` the sum of N_i * rank,
     * `s_off` the sum of N_i -- all in elements, all inside one pass's block.
     *
     * Every extent below is FULL AND UNSHARDED -- what the packer stored; this rank's slice is
     * taken at issue. Shared across passes unless said otherwise. */
    rad_buf a = RAD_BUF_NONE;        /* the family's A blob, this site at `a_off` */
    rad_buf b = RAD_BUF_NONE;        /* its B blob, per-pass gate folded in, this site at `b_off` */
    rad_buf scale = RAD_BUF_NONE;    /* its scale row (alpha/rank, 2.0), this site at `s_off` */
    rad_buf slot = RAD_BUF_NONE;     /* [max_tok] I32, every element 0 -- one for the whole model */
    rad_buf t = RAD_BUF_NONE;        /* [max_tok][rank] F32 scratch, one per site, declared here */

    rad_op op_shrink = RAD_OP_NONE;
    rad_op op_expand = RAD_OP_NONE;

    /* The buffer this site's base GEMM writes, for the liveness declaration only: `lora_expand`
     * mutates it in place, and the arena bounds a buffer by the ops that declare a use of it. The
     * issue takes the operand itself from the caller, sliced, so this stays a declare-time fact.
     * Left RAD_BUF_NONE, the four factors are still declared and `y`'s own readers bound its life
     * -- the patch sits between the GEMM that wrote it and the op that consumes it.
     * `y` is the EXPAND's operand. It is the shrink's activation only where that happens to be the
     * same buffer; where it is not, `x_read` below is the activation, and it is not optional there. */
    rad_buf y = RAD_BUF_NONE;

    /* The two buffers behind the activation the shrink is going to read: `lora_shrink`'s operand
     * list is `{x, x_scale?, slot, lora_a}`, so a plan that names only `y` in its reads is a plan
     * that may hand `x`'s bytes to somebody else between the quantiser that wrote them and this
     * contraction. Most sites read the bf16 stream the expand also updates in place, which is `y`,
     * and leave these alone. The rest -- a site whose GEMM contracts fp8 or int8 codes rather than
     * the float plane -- have to name them, from `loop_lora_act_plane()` for the same linear the
     * issue will pass, so the declared read and the issued operand cannot drift. */
    rad_buf x_read = RAD_BUF_NONE;
    rad_buf xs_read = RAD_BUF_NONE;

    int64_t K = 0;                   /* the projection's input width, full */
    int64_t N = 0;                   /* its output width, full */
    int64_t rank = 0;                /* 16 for this checkpoint */
    int64_t k_lo = 0;                /* this rank's K slice */
    int64_t k_len = 0;               /* its length; k_len == K and k_lo == 0 when K is not split */
    int64_t n_lo = 0;                /* this rank's N slice, likewise */
    int64_t n_len = 0;
    /* BYTES from one pass's block of `b` to the next: the whole family's width, (Sum N over every
     * site) * rank * 2, not this site's N. Zero says the blob holds one pass only, which is a
     * single-pass adapter: a second pass's block is then refused at issue rather than guessed. */
    int64_t b_pass_stride = 0;
    int64_t t_rows = 0;              /* max_tok, for the operand extents */
    bool    rotated = false;         /* the trunk's activation arrives as int8 codes in the fwht128
                                      * basis, so `a` was pre-rotated and the shrink reads scales */
    /* Set when the family's A blob is declared rank 3 -- [n_sites][rank][pitch], strides
     * {rank*pitch, pitch, 1}, pitch the family's largest K -- which is the one shape whose declared
     * strides both back ends read, and so the only shape a K-split site can contract correctly in.
     * With it, `a_off` advances by rank*pitch over the sites (see the header's TP2 note). A K-split
     * site without it is refused at declare rather than issued: a rank-2 pool is read dense, rows
     * advancing by the declared K (this rank's slice), and the site would contract its neighbour's
     * bytes. */
    bool    a_pitched = false;
    /* An entry that only expands: it reuses the [rows][rank] scratch a sibling entry of the same
     * site declared, and issues no shrink of its own. The delta net's `in_proj_qkv` needs it -- one
     * site in the pool, and up to three disjoint runs of `b` and `scale` for this rank once the q,
     * k and v head groups split, all three of them the same contraction of the same activation. The
     * first entry of the site keeps the shrink; the rest are marked with this. */
    bool    expand_only = false;

    /* Projections that share ONE input activation and the same `k_len` -- the attention's
     * `q_proj + k_proj + v_proj`, the delta net's `in_proj_a + in_proj_b`, the shared expert's
     * `sh_gate + sh_up` -- read that activation through ONE `lora_shrink` instead of one a site.
     * The block stamps the run: every member carries `group_n` (the run's size, 1 alone), and the
     * member at `group_slot` 0 is its leader: it declares `lora_shrink` with `R = rank * group_n`
     * and the shared scratch `[t_rows][rank * group_n]`, whose column block
     * `[group_slot * rank, (group_slot + 1) * rank)` each member's `lora_expand` reads as its own
     * `[rows][rank]` `t`. The summation order is `sh_plan(K, rank * group_n, S)`'s, a function of
     * K, R and S alone and never of M or of the group's position: the family declares `S = 1`, so
     * every group size from 1 to 3 gets `ks = 1` -- one block's four waves summed in LDS straight
     * into `t`, with no `part[]` round-trip, no arrival counter and no `__threadfence()` on the
     * row's tail. An `S > 1` pool at K 2560 still gives `ks = 5`, `spb = 16`, as does a single
     * site of R 16; the grouped rows' `t[j0..j0 + 15]` slice still sits at `[m][j0..j0 + 15]`, and
     * `lora_expand_tiled` reads exactly that slice for its `t[m][j]`. Both ends resolve the same
     * `lora_shrink_wmma*` + `lora_expand_tiled` rows at every M as an ungrouped entry (the entry
     * point's branches stay dtype/group/S only, libr4d/r4d_lora_bf16.hip); the grouping is a
     * declare-time extent, not a new op and not an ABI field. */
    int64_t group_n = 1;               /* sites sharing this shrink; 1 = no group */
    int64_t group_slot = 0;            /* this site's index in the run, 0 = the leader */

    /* --- beyond that list, all with a default a caller may leave alone --- */
    /* `lora_expand`'s dtype is its `y` dtype, not the activation's (libr4d/r4d_rows.cpp:3022-3024:
     * "dtype is the tensor dtype name of a (shrink) or y (expand)"). Every site this feature
     * patches writes the trunk's bf16 activations, so the default is right for all of them. */
    const char* out_dtype = "bf16";
    /* The shrink's `group`: the activation's scale group, which the row cross-checks against the
     * scale operand's grid. 0 asks for the default -- 128 for a rotated trunk, absent otherwise,
     * which is also right for an E4M3 activation at one scale a 128. */
    int64_t group = 0;
    /* The activation's tensor dtype name -- "bf16", "i8", "fp8_e4m3" -- for the declare form that
     * takes the base projection's buffers and so is not told it (rad_block_attn_gated_q.h calls
     * that one). The four-argument form is passed it explicitly and ignores this. */
    const char* act = "bf16";
    /* Which projection this entry patches -- a value of the carrying block's own enum, so a block
     * walks its list once and hands each entry the next run of columns of that projection. A block
     * that owns five projections can need more than five entries: `lora_expand`'s `N` is a declared
     * parameter and not an operand extent, so a projection whose parts are sharded separately
     * ([q|k|v], three head groups, three different widths on this rank) is one entry per part, each
     * with its own `n_lo`/`n_len` and its own factor slice. Entries of one projection are adjacent,
     * in the order their columns appear. */
    int site = 0;
    /* Where this site's factors start, in elements, inside ONE pass's block: running sums over the
     * sites declared before this one -- rank*K_i, N_i*rank and N_i respectively. The blob is
     * pass-major, so `b_off` never carries a pass term; that is `b_pass_stride`'s job alone. */
    int64_t a_off = 0, b_off = 0, s_off = 0;
};

/* Declare this site's two ops and its scratch. `name` is the projection's declared name; it names
 * the scratch buffer (`<name>.lora_t`, which must be unique per site because the builder refuses a
 * second buffer of the same name) and every message. `act_dtype` is the operand-combination name of
 * the activation the base GEMM reads: "bf16", "i8", "fp8_e4m3".
 *
 * Returns RAD_OK with both op handles set; RAD_OK with both left RAD_OP_NONE when the loaded
 * libraries have no row for one of them, so the caller can fall back to base weights; another
 * status only for a site it cannot describe at all. */
inline int declare_loop_lora(RadBuilder* b, LoopLora* p, const char* name, const char* act_dtype) {
    p->op_shrink = RAD_OP_NONE;
    p->op_expand = RAD_OP_NONE;
    /* `t` is NOT reset: a block may hand one scratch to every entry of a projection (a run's shrink
     * writes [rows][rank] whole and its expand reads it whole, whatever the run's columns), and a
     * plugin may hand one to a whole family. A block that re-declares a config across layers then
     * reuses the scratch it declared for the first of them, which is what a per-family scratch is. */
    if (!p->rank || !p->k_len || !p->n_len || !p->t_rows || !act_dtype) {
        fprintf(stderr, "radiance: loop LoRA '%s': rank %lld, K %lld, N %lld and the row extent "
                        "%lld all have to be positive, with the activation's dtype named\n",
                name ? name : "(null)", (long long)p->rank, (long long)p->k_len,
                (long long)p->n_len, (long long)p->t_rows);
        return RAD_E_INVAL;
    }
    /* A K split needs a pitched read and the plugin says the blob can carry one. Without the flag
     * the site would read the bytes next to its factor: refuse here, where the message can name the
     * buffer's shape, not at issue, where it is a wrong number. */
    if (p->k_len < p->K && !p->a_pitched) {
        fprintf(stderr, "radiance: loop LoRA '%s': this rank takes columns [%lld, %lld) of K %lld, "
                        "but the A pool is not declared pitched (rank 3), and a rank-2 pool operand "
                        "is read dense -- the site would contract its neighbour's bytes. Declare the "
                        "pool [n_sites][rank][pitch] with strides {rank*pitch, pitch, 1} and a pitch "
                        "of the family's largest K (then a_off advances by rank*pitch), or store this "
                        "rank's K slice with k_lo = 0.\n",
                name ? name : "(null)", (long long)p->k_lo, (long long)(p->k_lo + p->k_len),
                (long long)p->K);
        return RAD_E_UNSUPPORTED;
    }
    if (p->expand_only && !p->t) {
        fprintf(stderr, "radiance: loop LoRA '%s' is marked expand_only but carries no scratch: such "
                        "an entry reuses the [rows][rank] `t` a sibling entry of its own site "
                        "declared, so the block has to declare that one first\n",
                name ? name : "(null)");
        return RAD_E_INVAL;
    }
    if (!rad_op_declared(b, "lora_expand") ||
        (!p->expand_only && !rad_op_declared(b, "lora_shrink"))) {
        static bool told = false;
        if (!told) {
            told = true;
            rad_note(b, "no loaded library declares lora_shrink and lora_expand: a looped core's "
                        "projections stay base weights, so passes 2..T would repeat pass 1");
        }
        return RAD_OK;
    }

    const bool coded_act = std::strcmp(act_dtype, "bf16") != 0 &&
                           std::strcmp(act_dtype, "f16") != 0 &&
                           std::strcmp(act_dtype, "f32") != 0;
    const int64_t group = p->group > 0 ? p->group
                        : ((p->rotated || coded_act) ? (int64_t)RAD_SCALE_GROUP : 0);
    RadParam sp[6];
    int n = 0;
    if (!p->expand_only) {
        sp[n++] = RAD_RANGE("M", 1, p->t_rows);
        sp[n++] = RAD_INT("K", p->k_len);
        sp[n++] = RAD_INT("R", p->rank * (p->group_n > 0 ? p->group_n : 1));
        sp[n++] = RAD_INT("S", 1);              /* one entry: the pass is an operand offset */
        if (group > 0) sp[n++] = RAD_INT("group", group);
        sp[n++] = RAD_STR("dtype", act_dtype);
        p->op_shrink = rad_decl_op(b, "lora_shrink", sp, n, RAD_NOWEIGHTS);
    }

    RadParam ep[5];
    n = 0;
    ep[n++] = RAD_RANGE("M", 1, p->t_rows);
    ep[n++] = RAD_INT("N", p->n_len);           /* this rank's channels, not the model's */
    ep[n++] = RAD_INT("R", p->rank);
    ep[n++] = RAD_INT("S", 1);
    ep[n++] = RAD_STR("dtype", p->out_dtype ? p->out_dtype : "bf16");
    p->op_expand = rad_decl_op(b, "lora_expand", ep, n, RAD_NOWEIGHTS);

    if (!p->op_expand || (!p->expand_only && !p->op_shrink)) {
        static bool told = false;
        if (!told) {
            told = true;
            rad_note(b, "lora_shrink / lora_expand resolved for no site of this shape (a rotated "
                        "int8 shrink at rank %lld, or a '%s' expand): the loop adapter's "
                        "projections stay base weights", (long long)p->rank,
                     p->out_dtype ? p->out_dtype : "bf16");
        }
        p->op_shrink = p->op_expand = RAD_OP_NONE;
        return RAD_OK;
    }

    /* The site's scratch, unless the block declared one itself (the packer may hand out a shared
     * scratch for a family). `t` is transient, so the name only has to be unique at declare. */
    if (!p->t) {
        char tn[256];
        std::snprintf(tn, sizeof tn, "%s.lora_t", name ? name : "lora");
        p->t = decl_b(b, tn, RAD_F32,
                      { p->t_rows, p->rank * (p->group_n > 0 ? p->group_n : 1) });
        if (!p->t) return RAD_E_INVAL;
    }

    /* Liveness, over the shrink's `{a, slot, y}` plus whatever activation it really reads, and the
     * expand's `{a, t, slot, b, scale, y}`. `t` is transient and the arena packs transients by the
     * ops that declare a use: a buffer read or written without one is assumed live for the whole
     * program, which is sound for the four persistent factors and wasteful for the scratch -- and for
     * a `y` the block owns, whose declared readers are what bound its life at all. A buffer read
     * without a declared use is bytes the arena may have handed elsewhere.
     * `x_read` and `xs_read` are appended when the block set them, and never twice: a site that reads
     * the float plane has `x_read == y`, and a duplicated handle in the list would only say the same
     * thing with one more entry. */
    rad_buf s_read[5] = { p->a, p->slot, p->y, RAD_BUF_NONE, RAD_BUF_NONE };
    int     nr = p->y ? 3 : 2;
    const rad_buf act[2] = { p->x_read, p->xs_read };
    for (int i = 0; i < 2; ++i) {
        bool have = !act[i];
        for (int j = 0; j < nr; ++j) have = have || act[i] == s_read[j];
        if (!have) s_read[nr++] = act[i];
    }
    const rad_buf s_writ[1] = { p->t };
    const rad_buf e_read[5] = { p->t, p->slot, p->b, p->scale, p->y };
    const rad_buf e_writ[1] = { p->y };
    if (!p->expand_only) {
        RAD_ARCH_TRY(rad_op_reads(b, p->op_shrink, s_read, nr));
        RAD_ARCH_TRY(rad_op_writes(b, p->op_shrink, s_writ, 1));
    }
    RAD_ARCH_TRY(rad_op_reads(b, p->op_expand, e_read, p->y ? 5 : 4));
    if (p->y) RAD_ARCH_TRY(rad_op_writes(b, p->op_expand, e_writ, 1));
    return RAD_OK;
}

/* Issue this site's patch over `rows` rows starting at `row0`, whose activation is `x` (with its
 * scale plane `x_scale`, or RAD_NONE for a float activation) and whose base output is `y`.
 *
 * Both operands come from the caller and are the base GEMM's own: `x` is the operand it read as its
 * activation and `y` the buffer it wrote, sliced to the same rows. Do not reconstruct them here --
 * the block knows which of a fused buffer's column views it passed, and the patch has to land on
 * the bytes the GEMM wrote or it is a no-op with extra steps.
 *
 * `pass_slot` is the factor block: the core's pass 1 and everything outside the core (pass -1) use
 * 0, pass 2 uses 1, and so on. The 7-argument form is that same block 0 and is correct for a layer
 * outside the looped core; a caller inside the core has to name its pass. */
inline void issue_loop_lora(RadCtx* c, const LoopLora* p, int rows, int64_t row0, RadOperand x,
                            RadOperand x_scale, RadOperand y, int pass_slot) {
    if (rows <= 0 || p->op_expand == RAD_OP_NONE) return;
    const int64_t gn = p->group_n > 0 ? p->group_n : 1;
    const RadOperand slot = brow_slice(p->slot, row0, rows, 1);
    /* The leader's shrink writes the group's whole [rows][rank * group_n] slab; this entry's expand
     * reads its own [rows][rank] column block of it. Ungrouped (group_n 1, group_slot 0) both
     * operands are exactly what a single site always built. */
    const RadOperand t = brow_slice(p->t, row0, rows, p->rank * gn);
    RadOperand te = RAD_B_COL(p->t, row0 * p->rank * gn + p->group_slot * p->rank, p->rank);
    te.rows = rows;
    /* The factor operands, each with its extent pinned to exactly the site's own block. That is
     * not a style: issue.cpp narrows dim 0 for `rows` and then the LAST dim for `cols` (:829,
     * `narrow_cols` overwrites shape[rank-1] whatever `rows` asked for), keeps the declared
     * strides, and checks `offset + sum((extent-1) * stride)` against the declared buffer
     * (`operand_fits`, core/runtime/issue.cpp:42-56, applied at :826-829 and :839), while the
     * kernels check the NARROWED tensor's own element count against what the op asks for (`numel` is
     * a product of the narrowed shape, libref/ref_common.h:327-331, against `numel(LA) < S*R*K`,
     * libref/ref_lora.cpp:70, and `numel(LB) < S*N*R || numel(SC) < S*N`, :112-113). An operand that names `cols` without naming `rows`
     * fails one of the two on a shared pool: a rank-1 pool shrinks to `k_len` against a demand of
     * `rank * k_len`, and a rank-2 or rank-3 pool whose middle extent spans the family walks past
     * the buffer from any offset that is not near its start -- which is most of the family. With
     * the extent pinned, the count is precisely the demand, the walk is the block alone, and
     * `pool3` still gets its pitch from the declaration where there is one (rank 3) or from the
     * op's own K and N where the pool is dense (rank 1, `pool3`'s fallback). */
    RadOperand a{};
    if (p->a_pitched) {
        /* [n_sites][rank][K_pitch]: the group's consecutive sites' padded rows, this rank's
         * columns inside them (one site alone: the shape keeps the declared row pitch). */
        a = RAD_B_COL(p->a, p->a_off + p->k_lo, p->k_len);
        a.rows = (int)gn;               /* group_n slots' rows, contiguous at the declared pitch */
    } else {
        /* Flat (rank-1) pool: the group's consecutive sites' [rank][K] blocks as one run of
         * group_n * rank * k_len elements at an element offset, which is what `pool3`'s dense
         * fallback reads at the op's K and rank (libr4d/r4d_lora_bf16.hip:749-753; one site
         * alone: group_n 1, the run the fallback always read). A per-site rank-2 [rank][K]
         * buffer does not fit this branch -- pinning dim 0 to rank*k_len would name more rows
         * than it declares -- and needs the pitched form above with a leading axis. The packer
         * ships rank-3 pools for both families, so every site takes that branch and this one is
         * the fallback for a dense A. */
        a = RAD_B(p->a);
        a.offset = p->a_off + p->k_lo;
        a.rows   = p->rank * gn * p->k_len;
    }
    /* A coded activation is never read without its scales. `rotated` says the codes are in the
     * fwht128 basis; an E4M3 activation needs its scale operand too and is not rotated, so a scale
     * the caller brought along is passed whatever the basis says. */
    const RadOperand xs = (p->rotated || x_scale.kind != RAD_OPK_NONE) ? x_scale : RAD_NONE;
    /* The family's per-pass step, in elements: the stride is stated in bytes because that is how the
     * packer lays the blocks out. No fallback to this site's N -- the blob is pass-major over the
     * whole family, so a per-site step lands inside the pass that was already read. */
    const int64_t b_pass = p->b_pass_stride / 2;
    if (pass_slot > 0 && b_pass <= 0) {
        /* The blob holds one pass's block (the coda's does), so this pass's factors are not there.
         * Both ops are skipped together rather than one of them reading the neighbour's bytes: the
         * pass runs on base weights, which is wrong but visible, and said once. */
        static bool told = false;
        if (!told)
            fprintf(stderr, "radiance: a loop-adapter site was issued for pass %d with no "
                            "b_pass_stride, and the factor blob holds one pass: every site of the "
                            "family needs the whole family's step there, (sum of N over the sites) * "
                            "rank * 2 bytes. Later ones are silent.\n", pass_slot + 1);
        told = true;
        return;
    }
    RadOperand yy = y;
    if (yy.cols > 0) yy.cols = p->n_len; /* keep yy.cols == 0 for 3D full-width buffers (e.g. attn_qg) */
    /* `b` and `scale` are never padded and never pitched: one [N][rank] block and one [N] row, at
     * an element offset, dense at the op's N and rank. */
    RadOperand bop = RAD_B(p->b);
    bop.offset = p->b_off + (int64_t)pass_slot * b_pass + p->n_lo * p->rank;
    bop.rows   = p->n_len * p->rank;
    RadOperand sop = RAD_B(p->scale);
    sop.offset = p->s_off + p->n_lo;
    sop.rows   = p->n_len;
    /* An expand-only entry shares its site's `t` and adds its own run of columns to `y`. */
    if (p->op_shrink != RAD_OP_NONE) RAD_ISSUE_N(c, p->op_shrink, rows, x, xs, slot, a, t);
    RAD_ISSUE_N(c, p->op_expand, rows, te, slot, bop, sop, yy);
}

inline void issue_loop_lora(RadCtx* c, const LoopLora* p, int rows, int64_t row0, RadOperand x,
                            RadOperand x_scale, RadOperand y) {
    issue_loop_lora(c, p, rows, row0, x, x_scale, y, 0);
}

/* Two thin forms so an existing call shape compiles against this header unchanged: the signature
 * the blocks were specified with, which is factor block 0 (above), and the shape
 * rad_block_attn_gated_q.h calls, which names the step's `pass` rather than a block and hands the
 * three buffers instead of the operands. Both run the one body above, so they resolve to the same
 * issue: same fold, same slice, same factor block. */
inline void issue_loop_lora(RadCtx* c, const LoopLora& p, int pass, int64_t rows, int64_t row0,
                            rad_buf x, rad_buf x_scale, rad_buf y) {
    if (pass == 0) return;                          /* the core's first pass: base weights alone */
    if (p.k_lo != 0) {
        /* This form names the activation by buffer, so it can only take its rows, not a window of
         * their columns: a K-split site would contract the wrong K. Its caller has to build the
         * operand itself and use the eight-argument form. */
        static bool told = false;
        if (!told)
            fprintf(stderr, "radiance: a loop-adapter site with k_lo != 0 was issued through the "
                            "buffer-naming form, which cannot express a K window; later ones are "
                            "silent\n");
        told = true;
        return;
    }
    const int64_t g = p.group > 0 ? p.group : (int64_t)RAD_SCALE_GROUP;
    issue_loop_lora(c, &p, (int)rows, row0,
                    brow_slice(x, row0, rows, p.k_len),
                    x_scale ? brow_slice(x_scale, row0, rows, p.k_len / g) : RAD_NONE,
                    brow_slice(y, row0, rows, p.n_len),
                    pass > 0 ? pass - 1 : 0);       /* -1, the coda, is block 0 */
}

/* The same convenience at declare: `rows` sizes the scratch, `y` is the buffer this site's base
 * GEMM writes, and the activation's dtype is the site's `act`. `x` and `x_scale` name nothing the
 * declaration needs -- the patch reads the factors and the scratch, and the operands are built at
 * issue -- so they are taken for symmetry with the issue form and unread. */
inline int declare_loop_lora(RadBuilder* b, LoopLora& p, int64_t rows, rad_buf x, rad_buf x_scale,
                             rad_buf y) {
    (void)x; (void)x_scale;
    if (rows > 0) p.t_rows = rows;
    p.y = y;
    char nm[96];
    std::snprintf(nm, sizeof nm, "lora.%u.%lld", (unsigned)y, (long long)p.b_off);
    return declare_loop_lora(b, &p, nm, p.act ? p.act : "bf16");
}

/* Which plane a LinearQ reads its activation from, in one place so the operand a block issues and
 * the buffer it declares as its shrink's read cannot be two different answers. `from0` marks the two
 * cases where the linear keeps its own copy, indexed from row 0 rather than the step's rows;
 * `xs_cols` is the scale's columns per row -- 1 for a per-row grid, K/group for a blocked one, and 0
 * where there is no scale at all.
 *
 * `rows` only matters to the two `from0` cases: a w4 linear with a split reads its own copies above
 * the split and the shared plane below it, so for that linear the answer depends on the step. Both
 * of them are the case `loop_lora_act_dtype()` answers nullptr for, and every block refuses a loop
 * adapter on that answer, so a site that reaches a declare has one answer regardless. A declare
 * caller passes the site's `t_rows` and a site with a split never gets that far. */
struct LoopLoraActPlane {
    rad_buf x = RAD_BUF_NONE, xs = RAD_BUF_NONE;
    bool    from0 = false;
    int64_t xs_cols = 0;
};

inline LoopLoraActPlane loop_lora_act_plane(const LinearQ& L, const ActQ& a, int64_t rows) {
    LoopLoraActPlane p;
    if (L.row_i8) {                                  /* its own grid, from row 0 */
        p.x = L.row_q; p.xs = L.row_scale; p.from0 = true; p.xs_cols = 1;
    } else if (L.bf16 || L.ggml) {
        p.x = a.x;
    } else if (L.i8) {
        p.x = a.q8; p.xs = a.s8; p.xs_cols = L.K / a.g8;
    } else if (L.w4 && L.w4_split && rows > L.w4_split) {   /* its own copies, from row 0 */
        p.x = L.a8q; p.xs = L.a8s; p.from0 = true; p.xs_cols = L.K / RAD_SCALE_GROUP;
    } else if (L.w4) {
        p.x = a.x;
    } else {
        p.x = a.q; p.xs = a.s; p.xs_cols = L.K / RAD_SCALE_GROUP;
    }
    return p;
}

/* The operand pair a LinearQ reads as its activation, so a shrink contracts the same codes its
 * base GEMM contracted. Mirrors LinearQ::step's own choice of plane (rad_linear.h) -- the trunk
 * keeps E4M3 codes, rotated int8 codes, or a bf16 plane depending on the container and on what a
 * runtime LoRA took a view of, and the patch is exact only over the plane actually read. */
inline void loop_lora_act(const Geom& g, const LinearQ& L, const ActQ& a, int64_t r0, int64_t rows,
                          RadOperand* x, RadOperand* x_scale) {
    const LoopLoraActPlane p = loop_lora_act_plane(L, a, rows);
    const int64_t r = p.from0 ? 0 : r0;
    *x = brow_slice(p.x, r, rows, L.K);
    *x_scale = p.xs ? brow_slice(p.xs, r, rows, p.xs_cols) : RAD_NONE;
    (void)g;
}

/* The activation's tensor dtype name, from the plane the base GEMM reads it in -- what
 * `lora_shrink`'s `dtype` is. Null for a site one shrink cannot describe: a linear with a row split
 * contracts int8 codes above the split and its bf16 plane below it, so one projection would need two
 * dtypes, and a patch of one of them alone is wrong on the other. */
inline const char* loop_lora_act_dtype(const LinearQ& L) {
    if (L.row_i8 || (L.w4 && L.w4_split)) return nullptr;
    return L.i8 ? "i8" : ((L.bf16 || L.ggml || L.w4) ? "bf16" : "fp8_e4m3");
}

/* Whether a block's entry list is usable: empty -- no adapter on this block -- or every projection
 * it owns present at least once, with the entries of one projection adjacent and the sites in order.
 * The order is the contract: a block walks the list once and hands each entry the next columns of
 * its projection, so a reordered list patches one projection with another's factors. */
inline bool loop_lora_sites_ok(const char* what, int layer, const LoopLora* e, size_t n, int sites,
                               const char* const* names, bool all = true) {
    if (!n) return true;
    int seen[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (sites > 8) return false;
    for (size_t i = 0; i < n; ++i) {
        const int s = e[i].site;
        if (s < 0 || s >= sites) {
            fprintf(stderr, "radiance: layer %d's %s carries a loop-adapter entry for site %d, which "
                            "it does not own; its sites run 0..%d\n", layer, what, s, sites - 1);
            return false;
        }
        if (seen[s] && (!i || s != e[i - 1].site)) {
            /* A site may be several entries -- the delta net's `in_proj_qkv` is one site in the pool
             * and three runs of `b` once its head groups split -- but they have to be adjacent,
             * because the block walks the list once and accumulates each projection's columns as it
             * goes. The list need not be SORTED by site: the packer lays the sites out in its own
             * order and names each entry's site, and this checkpoint's plugin hands the expert
             * mixture's four as gate, shared down, shared gate, shared up. */
            fprintf(stderr, "radiance: layer %d's %s carries a second loop-adapter entry for %s apart "
                            "from the first. The entries of one projection have to be adjacent: the "
                            "list is walked once and each entry takes the next columns of its "
                            "projection\n", layer, what, names[s]);
            return false;
        }
        seen[s] = 1;
    }
    if (!all) return true;     /* a block that may carry a subset checks the rest of its own way */
    for (int s = 0; s < sites; ++s) {
        if (seen[s]) continue;
        fprintf(stderr, "radiance: layer %d's %s carries loop-adapter entries but none for %s. A "
                        "projection the adapter means to patch has to be listed: left out, it runs "
                        "base weights on the very passes meant to patch it\n", layer, what, names[s]);
        return false;
    }
    return true;
}

}  // namespace arch
}  // namespace rad

#endif  /* RAD_BLOCK_LOOP_LORA_H */
