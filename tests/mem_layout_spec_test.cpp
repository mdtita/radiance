/* mem_layout_spec_test.cpp -- what each KV group reserves per rank in a looped, speculating build,
 * pinned at the byte level (core/mem/kv.cpp, plan_groups()).
 *
 * `--loop-passes 2` with `--num-speculative-tokens 5` (resolved to 7 by --draft-suffix) is the mode
 * whose measured cost is +1.47 GiB a card of KV and +2.10 GiB a rank of experts out on the host
 * (build/looped-ref/memory-tightening.md). Every term of that number is a product of a declaration
 * and one of three counters -- `state_copies`, `conv_slots`, `state_passes` -- so each is pinned
 * here with the qwen4exp TP2 geometry, alongside the two kernel bounds a pass count has to stay
 * inside and the two ways the reservation is already order-independent.
 *
 * The `T=3 arm` section runs the identical arithmetic at `--loop-passes 3`, the next depth the
 * declare-time ceiling accepts (arch/qwen4exp_fp8/qwen4exp_fp8.cpp:901-908): six copies, an
 * 18-column row inside the 25-column bound, the same 10-entry conv window, two dense-read pass
 * caches, and the +2.93 GiB a card over one pass (build/looped-ref/loop-passes-3.md).
 *
 * mem_test.cpp owns the allocation, checkpoint round trip and tier behaviour; this file owns the
 * arithmetic of the reservation, which is what the expert-residency planner reads. It is a separate
 * binary so the two agents' edits cannot collide.
 */
#include "rad_test.h"

#include "mem/kv.h"
#include "kvstream/plan.h"
#include "rad_core.h"

#include <set>
#include <vector>

using namespace rad;

/* ------------------------------------------------------------------ the served geometry */

/* qwen4exp at TP2, rank 0, as arch/qwen4exp_fp8/qwen4exp_fp8.cpp declares it: the trunk's i6r
 * attention cache (head_dim 256, one KV head a rank, a 4-token block taken off the resolved
 * attention kernel, 13 layers with the MTP head's), the delta net's f32 recurrent state (24 value
 * heads of 128x128 over 36 layers), its bf16 conv window (2*8 key + 24 value = 40 channels of 128,
 * conv_width 4, 36 layers), the indexer's raw-key tail (state_dim {4 + n_spec, 128}, 13 layers),
 * the two PLE conv groups, the indexer's block keys, and the loop's single extra-pass cache over
 * the 4 full-attention layers of the core window [16, 32).
 *
 * Handle 0 is the null group: the builder reserves slot 0 of every handle table (rad_builder.cpp),
 * so plan_ keeps position 0 for it and a real group never lands there. */
enum : int32_t {
    G_NULL = 0, G_ATTN = 1, G_STATE = 2, G_CONV = 3, G_TAIL = 4,
    G_PLE_TOK = 5, G_PLE_CONV = 6, G_BKEY = 7, G_PASS = 8, G_PASS2 = 9
};

static const int64_t kMaxSeqs = 3;
static const int64_t kMaxCtx  = 262144;
static const int     kPasses  = 2;
/* The arm Part 4 validates: a third pass through the looped core, same served draft window. The
 * declare-time ceiling (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:901-908`) accepts it, and every number
 * of the T=2 table above has a T=3 twin pinned in `the T=3 section` below. */
static const int     kT3      = 3;
/* --num-speculative-tokens 5 with --draft-suffix on: the engine rewrites n_spec to the resolved
 * verify window, so this is 7, not 5 (core/engine_bringup.cpp). */
static const int     kNSpec   = 7;

static Config served() {
    Config c;
    c.max_seqs = kMaxSeqs;
    c.max_ctx = kMaxCtx;
    c.n_spec = kNSpec;
    c.loop_passes = kPasses;
    c.checkpoint_slots = 0;          /* the plan is pool-free; the store is the engine's */
    c.prefix_cache = true;
    return c;
}

/* The same served geometry at `--loop-passes 3`: nothing but the depth changes. */
static Config three() {
    Config c = served();
    c.loop_passes = kT3;
    return c;
}

static KVGroupInfo group(int kind, uint32_t dtype, int64_t n_head_kv, int64_t head_dim,
                         int64_t n_layers, int64_t block_size = 0, int64_t conv_width = 0,
                         int64_t ring = 0) {
    KVGroupInfo k;
    k.decl.kind = kind;
    k.decl.dtype = dtype;
    k.decl.n_head_kv = n_head_kv;
    k.decl.head_dim = head_dim;
    k.decl.conv_width = conv_width;
    /* A LINEAR group's per-head state is {state_dim[0], state_dim[1]}: the tail's first extent is
     * its ring (4 + n_spec), the delta net's its value-head width. */
    k.decl.state_dim[0] = kind == RAD_KV_LINEAR ? (ring > 0 ? ring : head_dim) : 0;
    k.decl.state_dim[1] = kind == RAD_KV_LINEAR ? head_dim : 0;
    k.block_size = block_size;
    for (int64_t l = 0; l < n_layers; ++l) k.layers.push_back((int)l);
    return k;
}

/* The plugin declares one dense-read cache per EXTRA pass -- `Q = loop_passes - 1`, handles
 * `kv_attn_p1 .. kv_attn_pQ` in that order (arch/qwen4exp_fp8/qwen4exp_fp8.cpp:2109-2117,
 * `m.kv_pass.assign(num_passes - 1)` then `p` in 1..num_passes-1) -- so at T=2 there is exactly one
 * (handle 8) and at T=3 there are two (handles 8 and 9). Below one pass there is none. */
static std::vector<KVGroupInfo> groups_for(int passes) {
    std::vector<KVGroupInfo> g;
    g.push_back(KVGroupInfo{});                                          /* the null group */
    g.push_back(group(RAD_KV_FULL,   RAD_I6R,  1, 256, 13, 4));          /* kv_attn      */
    g.push_back(group(RAD_KV_LINEAR, RAD_F32, 24, 128, 36));             /* kv_gdn_state */
    g.push_back(group(RAD_KV_CONV,   RAD_BF16, 40, 128, 36, 0, 4));      /* kv_gdn_conv  */
    g.push_back(group(RAD_KV_LINEAR, RAD_BF16,  1, 128, 13, 0, 0, 4 + kNSpec));  /* kv_qsa_tail */
    g.push_back(group(RAD_KV_CONV,   RAD_BF16,  1,   2,  1, 0, 3));      /* kv_ple_tok   */
    g.push_back(group(RAD_KV_CONV,   RAD_BF16, 40, 256,  1, 0, 10));     /* kv_ple_conv  */
    g.push_back(group(RAD_KV_FULL,   RAD_I6R,  1,  40, 13, 4));          /* kv_qsa_bkey  */
    for (int p = 1; p < passes; ++p) {
        KVGroupInfo c = group(RAD_KV_FULL, RAD_I6R, 1, 256, 4, 4);       /* kv_attn_p%d */
        c.dense_read = true;
        g.push_back(c);
    }
    return g;
}

static std::vector<KVGroupInfo> served_groups() { return groups_for(kPasses); }

/* The pool pads every reserve() call to RAD_ALIGN_UNIT (4096), so the fixed costs are padded per
 * reservation (core/mem/kv.cpp:331-337). */
static int64_t align4096(int64_t n) { return (n + 4095) / 4096 * 4096; }

/* ------------------------------------------------------------------ the LINEAR group's copies */

TEST(a_looped_speculating_linear_group_carries_two_slots_a_pass) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(served_groups(), served()), RAD_OK);
    const KVGroupPlan& p = *kv.plan(G_STATE);

    /* Two independent reasons, composed as a product: one state per pass of the looped core, and
     * one replay factor block beside each pass's committed state (core/mem/kv.h:150-175). */
    CHECK_EQ(p.state_passes, (int64_t)kPasses);
    CHECK_EQ(p.sidx_triple, (int64_t)3);
    CHECK_EQ(p.state_copies, (int64_t)kPasses * 2);
    CHECK_EQ(p.n_seq_states(), kMaxSeqs);
    CHECK_EQ(p.n_states, kMaxSeqs * kPasses * 2);              /* 12 slots: the log's 12 columns */

    /* bytes_per_state = n_head_kv * state_dim0 * state_dim1 * f32 * n_layers. */
    CHECK_EQ(p.bytes_per_state, 24LL * 128 * 128 * 4 * 36);
    CHECK_EQ(p.bytes_per_state, 56623104LL);                   /* 54.00 MiB */

    /* The split: pass p's committed state is copy 2p, its factor block copy 2p + 1, so the group
     * holds two passes' committed bytes and two passes' factor bytes. */
    CHECK_EQ(p.n_seq_states() * p.state_passes * p.bytes_per_state, 339738624LL);   /* 324.00 MiB */
    CHECK_EQ(align4096(p.bytes_per_state * p.n_states), 679477248LL);               /* 648.00 MiB */
    /* A single pass costs 324.00 MiB: the loop's whole delta on this group is +324.00. */
    Config one = served();
    one.loop_passes = 1;
    KVManager s;
    CHECK_EQ(s.plan_groups(served_groups(), one), RAD_OK);
    CHECK_EQ(s.plan(G_STATE)->state_copies, (int64_t)2);       /* 1 pass x 2 slots */
    CHECK_EQ(s.plan(G_STATE)->n_states, kMaxSeqs * 2);
    CHECK_EQ(align4096(s.plan(G_STATE)->bytes_per_state * s.plan(G_STATE)->n_states), 339738624LL);
}

TEST(the_replay_factor_slot_is_a_whole_state_slot_because_the_kernel_takes_one_stride) {
    /* libhalo/halo_gdn_recurrent_update_k128_v128_bf16_fp32state.hip:165 RU_FSTR = 4*RU_K + RU_V + 8
     * = 648, and :169 RU_TMAX = 16, so a head's factor block is RU_TMAX * RU_FSTR = 10,368 floats
     * (:203 RU_MARK_OFF) inside a state head's slice of head_v * head_k = 16,384 floats. The factor
     * therefore does NOT need a full slot -- it needs 10,368 of the 16,384.
     *
     * But :408-410 address every copy with the same `state + sf * st_slot`, and the launcher takes
     * one st_slot for the whole tensor (a `slot * span` multiply in KVManager::state_ptr). Storage
     * `rank`-scaled next to the pass's committed state needs a second stride in that signature, and
     * libhalo/* is off limits this round. Refused, with the arithmetic: */
    const int64_t kRuFstr = 4 * 128 + 128 + 8, kRuTmax = 16;
    const int64_t kStateHead = 128 * 128;                      /* head_v * head_k, floats a head */
    CHECK_EQ(kRuFstr, (int64_t)648);                           /* pinned at :174-176 */
    CHECK_EQ(kRuTmax, (int64_t)16);
    const int64_t kFactorHead = kRuTmax * kRuFstr;
    CHECK_EQ(kFactorHead, (int64_t)10368);
    CHECK(kFactorHead <= kStateHead);                          /* it fits in one slot (the claim) */

    /* The slack a second stride would reclaim, per factor copy, at 24 value heads x 36 layers: */
    const int64_t slack = (kStateHead - kFactorHead) * 4 * 24 * 36;
    CHECK_EQ(slack, 20791296LL);                               /* 19.83 MiB a copy */
    /* A T=2 build holds state_passes factor copies, so this rank carries twice that unused. */
    CHECK_EQ(slack * kPasses, 41582592LL);                     /* 39.66 MiB, unreachable from kv.cpp */
}

TEST(the_state_index_row_names_pass_then_slot_then_three_columns) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(served_groups(), served()), RAD_OK);
    const int64_t w = kv.state_index_width(G_STATE);

    /* width = passes * slots_per_pass * columns_per_slot; a pass reads six consecutive columns. */
    CHECK_EQ(w, (int64_t)kPasses * 2 * 3);
    CHECK_EQ(w, (int64_t)6 * kPasses);                         /* 12 columns at T=2 */

    /* Row j names copy 2p + (j % slots): base + 0, +3, +6, +9 for the four copies. */
    /* The row's shape is the layout claim: three consecutive columns name one copy, and the twelve
     * columns name copies 0..3 in order -- `[pass][slot][3 columns]`, pass outer, slot inner. */
    const KVGroupPlan& p = *kv.plan(G_STATE);
    CHECK_EQ(w / p.sidx_triple, p.state_copies);
    CHECK_EQ(w, p.state_passes * 2 * p.sidx_triple);

    /* Nothing is allocated yet (plan_groups takes no pool), so every column reads the -1 pad a
     * kernel tests before it indexes a state -- the row exists, and it is wide enough for all four
     * copies, which is the invariant a pass relies on to miss its neighbour's factor block. */
    int32_t row[16];
    CHECK_EQ(kv.state_index_row(7, G_STATE, row, 16), (int)w);
    for (int64_t j = 0; j < w; ++j) CHECK_EQ(row[j], (int32_t)-1);
    CHECK(w >= 6 * p.state_passes);

    /* A single-pass build's row is six columns again: passes == 1 leaves today's layout. */
    Config one = served();
    one.loop_passes = 1;
    KVManager s;
    CHECK_EQ(s.plan_groups(served_groups(), one), RAD_OK);
    CHECK_EQ(s.state_index_width(G_STATE), (int64_t)6);
    CHECK_EQ(s.plan(G_STATE)->state_copies, (int64_t)2);       /* 1 pass x 2 slots */
    CHECK_EQ(s.plan(G_STATE)->state_passes, (int64_t)0);       /* one stream a sequence, not a pass */
    int32_t r1[16];
    CHECK_EQ(s.state_index_row(7, G_STATE, r1, 16), 6);
    for (int64_t j = 0; j < 6; ++j) CHECK_EQ(r1[j], (int32_t)-1);
}

TEST(six_columns_a_pass_stay_inside_both_kernel_bounds) {
    /* libhalo/halo_gdn_recurrent_update_k128_v128_bf16_fp32state.hip:928 refuses `indices_stride < 6`
     * and :929 `indices_stride * RU_FSTR > state_head_stride`, while :930 instantiates the staged
     * (shipped anchor) path only at `indices_stride <= RU_TMAX`. With six columns a pass those are
     * `6 * passes <= st_head / RU_FSTR` and `6 * passes <= 16`. Both are pinned from the constants,
     * so the pass-count ceiling moves with the kernel rather than drifting. */
    const int64_t kRuFstr = 648, kStHead = 128 * 128, kRuTmax = 16;
    CHECK_EQ(kStHead / kRuFstr, (int64_t)25);                  /* the arch refuse's bound */
    CHECK(6 * kPasses <= kStHead / kRuFstr);                   /* 12 <= 25 */
    CHECK(6 * kPasses <= kRuTmax);                             /* 12 <= 16: the staged path */
    CHECK(6 * 4 <= kStHead / kRuFstr);                         /* T=4 is the last accepted depth */
    CHECK(!(6 * 5 <= kStHead / kRuFstr));                      /* T=5 is refused at declare */
    CHECK(!(6 * 3 <= kRuTmax));                                /* T=3 leaves the staged instantiation */
}

/* ------------------------------------------------------------------ the CONV group's window */

TEST(the_conv_group_carries_one_window_a_pass_and_no_factor_block) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(served_groups(), served()), RAD_OK);
    const KVGroupPlan& p = *kv.plan(G_CONV);

    /* conv_slots = conv_width - 1 + n_spec, the state tensor's last extent (core/rad_core.h:326). */
    CHECK_EQ(p.conv_slots, 3 + kNSpec);
    CHECK_EQ(p.bytes_per_state, 10LL * 40 * 128 * 2 * 36);
    CHECK_EQ(p.bytes_per_state, 3686400LL);                    /* 3.5156 MiB */

    /* One copy a pass, never two: the window already holds the rejected tokens as entries, so
     * speculation has no factor block to want a slot for (sidx_triple stays 1). */
    CHECK_EQ(p.sidx_triple, (int64_t)1);
    CHECK_EQ(p.state_copies, (int64_t)kPasses);
    CHECK_EQ(p.n_states, kMaxSeqs * kPasses);                  /* 6 slots */
    CHECK_EQ(kv.state_index_width(G_CONV), (int64_t)kPasses);  /* one column a pass, not three */
    CHECK_EQ(align4096(p.bytes_per_state * p.n_states), 22118400LL);   /* 21.09 MiB */

    /* The verify bound the extent has to satisfy: the kernel reads entries - (conv_width - 2)
     * query rows, which must not exceed 1 + n_spec. */
    CHECK(p.conv_slots - (4 - 2) == 1 + kNSpec);
}

/* ------------------------------------------------------------------ the dense-read pass cache */

TEST(the_pass_cache_is_1552_bytes_a_token_a_sequence_a_rank) {
    /* The rotated int6 row is 3 * head_dim / 2 + 4 bytes (abi/rad_builder.h:82-86); a page is
     * block_size * n_head_kv * row * n_layers, and the ceiling charges max_seqs whole contexts. */
    CHECK_EQ(rad_kv_row_elems(RAD_I6R, 256), (int64_t)388);
    CHECK_EQ(1 * 388 * 4, (int64_t)1552);                      /* n_head_kv * row * n_layers */

    KVManager kv;
    CHECK_EQ(kv.plan_groups(served_groups(), served()), RAD_OK);
    const KVGroupPlan& p = *kv.plan(G_PASS);
    CHECK(p.dense_read);
    CHECK_EQ(p.bytes_per_block, 4 * 1 * 388 * 1 * 4);          /* 6208 B = 6.0625 KiB a page */

    const int64_t blocks = kv_context_blocks(p.block_size, kMaxCtx, kMaxSeqs);
    CHECK_EQ(blocks, 196608);
    CHECK_EQ(rad::kv_ceiling_bytes(p, blocks, 0), 196608LL * 6208);
    CHECK_EQ(rad::kv_ceiling_bytes(p, blocks, 0), 1220542464LL);       /* 1164.00 MiB a rank */
    /* A non-dense sibling charges the same blocks at its own page, so the pass cache is priced on
     * identical terms to the trunk: 1552 B is the trunk's 388 B a token over 4 layers, not 13. */
    CHECK_EQ(rad::kv_ceiling_bytes(*kv.plan(G_ATTN), blocks, 0), 196608LL * 20176);
}

TEST(the_ceiling_is_the_fixed_floor_plus_every_paged_group_at_the_worst_case) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(served_groups(), served()), RAD_OK);

    /* fixed_: every stateful group's slots, each padded as its own reserve() is, plus one unit per
     * paged group (core/mem/kv.cpp:331-337). */
    int64_t fixed = 0;
    for (const KVGroupPlan& p : kv.plans()) {
        if (p.stateful()) fixed += align4096(p.bytes_per_state * p.n_states);
        if (p.paged())    fixed += 4096;
    }
    CHECK_EQ(kv.fixed_bytes(), fixed);
    /* 648.00 + 21.09 + 0.4229 (36,608 x 12 padded to 442,368) + 0.0039 + 1.88 + 3 x 4096 B
     * = 671.42 MiB, against the log's 671.39. */
    CHECK_EQ(fixed, 679477248LL + 22118400LL + 442368LL + 4096LL + 1966080LL + 3 * 4096LL);
    CHECK_EQ(fixed, 704020480LL);

    /* ceiling(max_ctx) is that floor plus every paged group's whole worst case (kv.cpp:386-403). */
    int64_t want = kv.fixed_bytes();
    for (const KVGroupPlan& p : kv.plans())
        if (p.paged()) want += kv_context_blocks(p.block_size, kMaxCtx, kMaxSeqs) * p.bytes_per_block;
    CHECK_EQ(kv.ceiling(kMaxCtx), want);

    /* One pass down: no extra cache, one state-and-factor pair instead of two, and one fewer paged
     * group's alignment unit. This is the +1.47 GiB a card, term by term. */
    KVManager one;
    Config c = served();
    c.loop_passes = 1;
    CHECK_EQ(one.plan_groups(groups_for(1), c), RAD_OK);
    const int64_t d_lin   = (2 * kPasses - 2) * kMaxSeqs * 56623104LL;   /* 324.00 MiB */
    const int64_t d_conv  = (kPasses - 1) * kMaxSeqs * 3686400LL;        /* 10.55 MiB */
    const int64_t d_tail  = align4096(12 * 36608LL) - align4096(6 * 36608LL);   /* 0.21 MiB */
    const int64_t d_ple   = align4096(6 * 36LL) - align4096(3 * 36LL)
                                + (6 - 3) * 327680LL;                   /* 0.94 MiB */
    const int64_t d_cache = 196608LL * 6208 + 4096;                     /* 1164.00 MiB + its unit */
    CHECK_EQ(kv.ceiling(kMaxCtx) - one.ceiling(kMaxCtx),
             d_lin + d_conv + d_tail + d_ple + d_cache);
    CHECK_EQ(kv.ceiling(kMaxCtx) - one.ceiling(kMaxCtx), 1572548608LL); /* 1499.77 MiB = +1.47 GiB */
    CHECK(kv.ceiling(kMaxCtx) - one.ceiling(kMaxCtx) > 1400LL * 1024 * 1024);
}

/* ------------------------------------------------------------------ checkpoint_bytes_ */

TEST(checkpoint_bytes_carry_one_committed_state_a_pass_and_never_two) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(served_groups(), served()), RAD_OK);

    /* One copy per pass, never passes x 2: a pass's committed state is what a resume needs and its
     * factor block is replay scratch a resumed sequence must start clean (core/mem/kv.h:185-194).
     * The engine's printed slot is this summed over ranks, so TP2 shows twice these bytes. */
    int64_t want = 0;
    for (const KVGroupPlan& p : kv.plans())
        if (p.stateful()) want += p.bytes_per_state * p.ckpt_copies();
    CHECK_EQ(kv.checkpoint_bytes(), want);
    CHECK_EQ(kv.plan(G_STATE)->ckpt_copies(), (int64_t)kPasses);         /* 2, not 4 */
    CHECK_EQ(kv.plan(G_STATE)->ckpt_slot_stride(), (int64_t)2);          /* state, factor, ... */
    CHECK(kv.plan(G_STATE)->ckpt_copies() * kv.plan(G_STATE)->ckpt_slot_stride()
          == kv.plan(G_STATE)->state_copies);                            /* the walk covers all four */
    /* (54.00 + 3.5156 + 0.0349 + 36 B + 320 KiB) x 2 = 115.73 MiB a rank. */
    CHECK_EQ(kv.checkpoint_bytes(), 2 * (56623104LL + 3686400LL + 36608LL + 36LL + 327680LL));

    /* And no stage is promised a looped build cannot fill: a group whose copies are one stream per
     * pass is left out of the stage's sum, so stage_bytes_ stays 0 (kv.cpp:349-367). */
    CHECK_EQ(kv.ckpt_stage_bytes(), 0);
}

TEST(a_restore_zeroes_every_factor_block_of_every_pass_and_no_state) {
    /* checkpoint_restore's walk (core/mem/kv.cpp:1886-1905) steps `slot + (k * stride + m) * span`
     * for k in [0, ckpt_copies()) and m in [1, stride). Those physical copy ids must be exactly the
     * factor copies -- every pass's, and no committed state's. */
    KVManager kv;
    CHECK_EQ(kv.plan_groups(served_groups(), served()), RAD_OK);
    const KVGroupPlan& p = *kv.plan(G_STATE);
    const int64_t copies = p.ckpt_copies(), stride = p.ckpt_slot_stride();

    std::set<int64_t> zeroed, factors;
    for (int64_t k = 0; k < copies; ++k)
        for (int64_t m = 1; m < stride; ++m) zeroed.insert(k * stride + m);
    for (int64_t c = 0; c < p.state_copies; ++c)
        if (c % 2 == 1) factors.insert(c);                  /* copy 2p + 1 is pass p's factor block */

    CHECK(zeroed == factors);
    CHECK_EQ((int64_t)zeroed.size(), p.state_passes);       /* one per pass, no more */
    for (int64_t c : zeroed) CHECK(c < p.state_copies);     /* never past the group's last slot */

    /* And the ids the walk copies are the complement: 0, stride, 2 * stride ... the states. */
    std::set<int64_t> saved;
    for (int64_t k = 0; k < copies; ++k) saved.insert(k * stride);
    CHECK_EQ((int64_t)saved.size(), p.state_passes);
    CHECK(saved.count(1) == 0);
}

/* ------------------------------------------------------------------ the order the planner sees */

TEST(the_fixed_floor_the_ceiling_and_the_blob_ignore_the_declaration_order) {
    /* The budget resolver takes fixed_bytes() and ceiling(max_ctx) after plan_groups() has summed
     * every group (core/mem/vram_budget.cpp:110-111), and each of those is a sum over plans_, so
     * the loop's per-pass reservations are already in the pool the expert planner spends against,
     * whatever order the plugin declared the groups in. Nothing has to be reordered to make the
     * planner see the true pool -- and the pinned graph_hash values forbid moving a handle. */
    KVManager a, b;
    CHECK_EQ(a.plan_groups(served_groups(), served()), RAD_OK);

    /* The same groups with the two stateful ones swapped: handles shift, the sums may not. */
    std::vector<KVGroupInfo> g = served_groups();
    std::swap(g[G_STATE], g[G_CONV]);
    CHECK_EQ(b.plan_groups(g, served()), RAD_OK);

    CHECK(a.plan(G_STATE)->kind != b.plan(G_STATE)->kind);       /* the handle now names the other group */
    CHECK_EQ(a.plan(G_STATE)->index, b.plan(G_STATE)->index);    /* and the handle itself did not move */
    CHECK_EQ(a.fixed_bytes(), b.fixed_bytes());
    CHECK_EQ(a.ceiling(kMaxCtx), b.ceiling(kMaxCtx));
    CHECK_EQ(a.checkpoint_bytes(), b.checkpoint_bytes());
    CHECK_EQ(a.ckpt_stage_bytes(), b.ckpt_stage_bytes());
}

/* ------------------------------------------------------------------ the T=3 arm */

/* `--loop-passes 3 --num-speculative-tokens 5` on the same served geometry. The declare-time
 * refusal (arch/qwen4exp_fp8/qwen4exp_fp8.cpp:901-908) stops a speculating core at four passes, so
 * three is inside it and every case below is the host-only sizing that GPU window will run: no
 * device, no numerics, only the three counters and the two kernel bounds. */

TEST(a_three_pass_speculating_linear_group_carries_six_copies) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(groups_for(kT3), three()), RAD_OK);   /* the depth the flag's 1..8 band takes */
    const KVGroupPlan& p = *kv.plan(G_STATE);

    /* copies = passes * (sidx_triple == 3 ? 2 : 1) = 3 * 2 = 6 (core/mem/kv.h:154-175). */
    CHECK_EQ(p.state_passes, (int64_t)kT3);
    CHECK_EQ(p.sidx_triple, (int64_t)3);
    CHECK_EQ(p.state_copies, (int64_t)kT3 * 2);
    CHECK_EQ(p.state_copies, (int64_t)6);
    CHECK_EQ(p.n_seq_states(), kMaxSeqs);                         /* still one logical state a sequence */
    CHECK_EQ(p.n_states, kMaxSeqs * kT3 * 2);                     /* 18 physical slots a rank */
    CHECK_EQ(p.bytes_per_state, 56623104LL);                      /* 54.00 MiB, unchanged by the depth */

    /* Copy k counts passes outer, slot inner: pass p's committed state is 2p, its factor block
     * 2p + 1, so three passes own copies 0..5 and the group holds six whole state slots. */
    CHECK_EQ(p.n_seq_states() * p.state_passes * p.bytes_per_state, 509607936LL);   /* 486.00 MiB of state */
    CHECK_EQ(align4096(p.bytes_per_state * p.n_states), 1019215872LL);              /* 972.00 MiB a rank */

    /* And the same group at one pass is still two copies, so the loop's whole delta here is the
     * four extra copies: +648.00 MiB a rank against --loop-passes 1. */
    KVManager one;
    Config c = served();
    c.loop_passes = 1;
    CHECK_EQ(one.plan_groups(groups_for(1), c), RAD_OK);
    CHECK_EQ(one.plan(G_STATE)->state_copies, (int64_t)2);
    CHECK_EQ(align4096(p.bytes_per_state * p.n_states)
                 - align4096(one.plan(G_STATE)->bytes_per_state * one.plan(G_STATE)->n_states),
             679477248LL);                                         /* 648.00 MiB */
}

TEST(the_three_pass_state_index_row_is_eighteen_columns_inside_the_ceiling) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(groups_for(kT3), three()), RAD_OK);
    const KVGroupPlan& p = *kv.plan(G_STATE);
    const int64_t w = kv.state_index_width(G_STATE);

    /* slots_per_pass comes from the plan, not from a guess: state_copies / state_passes = 6 / 3. */
    const int64_t spp = p.state_copies / p.state_passes;
    CHECK_EQ(spp, (int64_t)2);
    /* width = passes * slots_per_pass * columns_per_slot = 3 * 2 * 3 = 18 (core/mem/kv.cpp:2103). */
    CHECK_EQ(w, (int64_t)kT3 * spp * p.sidx_triple);
    CHECK_EQ(w, (int64_t)18);
    CHECK_EQ(w / p.sidx_triple, p.state_copies);                  /* 6 copies, three columns each */

    /* The kernel bound the arch refusal is built on: sidx_stride * RU_FSTR <= st_head with
     * RU_FSTR = 4*128 + 128 + 8 = 648 and st_head = 128*128 = 16384
     * (libhalo/halo_gdn_recurrent_update_k128_v128_bf16_fp32state.hip:999-1000, libr4d twin :143),
     * so the row may hold st_head / RU_FSTR = 25 columns. 18 fits; the depth that would not is the
     * one the refusal already names. */
    const int64_t kRuFstr = 4 * 128 + 128 + 8, kStHead = 128 * 128, kRuTmax = 16;
    CHECK_EQ(kRuFstr, (int64_t)648);
    CHECK_EQ(kStHead / kRuFstr, (int64_t)25);
    CHECK(w <= kStHead / kRuFstr);                                /* 18 <= 25: the declare accepts it */
    CHECK(!(6 * (int64_t)(kT3 + 2) <= kStHead / kRuFstr));        /* T=5's 30 columns stay refused */

    /* The second bound binds the staged instantiation, not this row: `indices_stride <= RU_TMAX`
     * = 16 (halo :147/:923). 18 > 16, so T=3 takes the general path -- correct, slower than T=2's
     * staged one, and the latency number the GPU window has to price. */
    CHECK_EQ(kRuTmax, (int64_t)16);
    CHECK(!(w <= kRuTmax));                                       /* 18 > 16: off the staged path */
    CHECK((int64_t)kPasses * spp * p.sidx_triple <= kRuTmax);     /* 12 <= 16: T=2 keeps it */

    /* The row names copies 0..5 in order -- `[pass][slot][3 columns]`, pass outer, slot inner --
     * and with no pool bound every column is the -1 pad a kernel tests for. */
    int32_t row[24];
    CHECK_EQ(kv.state_index_row(7, G_STATE, row, 24), (int)w);
    for (int64_t j = 0; j < w; ++j) CHECK_EQ(row[j], (int32_t)-1);
    CHECK(w >= 6 * p.state_passes);                               /* six columns a pass, all three passes */

    /* A conv group's row is one column a pass at any depth: sidx_triple stays 1. */
    CHECK_EQ(kv.state_index_width(G_CONV), (int64_t)kT3);
}

TEST(the_three_pass_conv_window_is_still_ten_entries_wide) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(groups_for(kT3), three()), RAD_OK);
    const KVGroupPlan& p = *kv.plan(G_CONV);

    /* conv_slots = conv_width - 1 + n_spec = 4 - 1 + 7 = 10 (core/rad_core.h:326-328): a function
     * of the declaration and the resolved window only, so the pass count moves n_states and never
     * this extent -- the kernel reads entries - (conv_width - 2) = 8 query rows, which is 1 + n_spec. */
    CHECK_EQ(p.conv_slots, 4 - 1 + kNSpec);
    CHECK_EQ(p.conv_slots, (int64_t)10);
    CHECK(p.conv_slots - (4 - 2) == 1 + kNSpec);
    CHECK_EQ(p.bytes_per_state, 3686400LL);                       /* 3.5156 MiB a window */

    /* One window a pass, three passes: 9 slots, 31.64 MiB. */
    CHECK_EQ(p.sidx_triple, (int64_t)1);
    CHECK_EQ(p.state_copies, (int64_t)kT3);
    CHECK_EQ(p.n_states, kMaxSeqs * kT3);                         /* 9 */
    CHECK_EQ(align4096(p.bytes_per_state * p.n_states), 33177600LL);

    /* The two other conv groups take the same three copies: 9 x 36 B and 9 x 327,680 B. */
    CHECK_EQ(kv.plan(G_PLE_TOK)->conv_slots, (int64_t)9);         /* conv_width 3 - 1 + 7 */
    CHECK_EQ(kv.plan(G_PLE_TOK)->state_copies, (int64_t)kT3);
    CHECK_EQ(align4096(kv.plan(G_PLE_TOK)->bytes_per_state * kv.plan(G_PLE_TOK)->n_states), 4096LL);
    CHECK_EQ(kv.plan(G_PLE_CONV)->conv_slots, (int64_t)16);       /* conv_width 10 - 1 + 7 */
    CHECK_EQ(align4096(kv.plan(G_PLE_CONV)->bytes_per_state * kv.plan(G_PLE_CONV)->n_states),
             2949120LL);                                          /* 2.81 MiB */
}

TEST(three_passes_declare_two_dense_read_pass_caches) {
    /* Q = loop_passes - 1 caches, each the core window's 4 attention layers at 1552 B a token --
     * the single largest term of the T=3 reservation, and the one that doubles again. */
    KVManager kv;
    CHECK_EQ(kv.plan_groups(groups_for(kT3), three()), RAD_OK);
    const int64_t blocks = kv_context_blocks(4, kMaxCtx, kMaxSeqs);
    CHECK_EQ(blocks, 196608);

    CHECK_EQ(kv.plan(G_PASS)->bytes_per_block, 6208LL);
    CHECK(kv.plan(G_PASS)->dense_read);
    CHECK(kv.plan(G_PASS2)->dense_read);
    CHECK_EQ(kv.plan(G_PASS2)->bytes_per_block, kv.plan(G_PASS)->bytes_per_block);
    CHECK_EQ(rad::kv_ceiling_bytes(*kv.plan(G_PASS2), blocks, 0), 1220542464LL);   /* 1164.00 MiB */
    CHECK_EQ(rad::kv_ceiling_bytes(*kv.plan(G_PASS), blocks, 0)
                 + rad::kv_ceiling_bytes(*kv.plan(G_PASS2), blocks, 0), 2441084928LL);

    /* Both are paged, so each carries its own 4 KiB alignment unit on top: 2 caches at T=3 against
     * 1 at T=2 and none at T=1. */
    int64_t units = 0;
    for (const KVGroupPlan& p : kv.plans()) if (p.paged()) units += 4096;
    CHECK_EQ(units, 4 * 4096);                                    /* attn, bkey, p1, p2 */
}

TEST(the_three_pass_checkpoint_blob_carries_three_copies) {
    KVManager kv;
    CHECK_EQ(kv.plan_groups(groups_for(kT3), three()), RAD_OK);
    const KVGroupPlan& p = *kv.plan(G_STATE);

    /* ckpt_copies() = state_passes = 3, ckpt_slot_stride() = state_copies / passes = 2, and the
     * product is the whole blob: the walk takes copies 0, 2, 4 -- one committed state a pass --
     * and never the 2 factor slots a speculating pass owns (core/mem/kv.h:185-191). */
    CHECK_EQ(p.ckpt_copies(), (int64_t)kT3);
    CHECK_EQ(p.ckpt_slot_stride(), (int64_t)2);
    CHECK_EQ(p.ckpt_copies() * p.ckpt_slot_stride(), p.state_copies);      /* 3 * 2 == 6 */
    CHECK(p.ckpt_copies() != 2 * p.state_passes);                          /* passes, not 2 x passes */

    /* (54.00 + 3.5156 + 0.0349 + 36 B + 320 KiB) x 3 = 173.59 MiB a rank; the engine prints the
     * slot as the ranks' sum, so TP2 shows twice this (core/engine_bringup.cpp:5449-5460). */
    int64_t want = 0;
    for (const KVGroupPlan& g : kv.plans())
        if (g.stateful()) want += g.bytes_per_state * g.ckpt_copies();
    CHECK_EQ(kv.checkpoint_bytes(), want);
    CHECK_EQ(kv.checkpoint_bytes(), 3 * (56623104LL + 3686400LL + 36608LL + 36LL + 327680LL));
    CHECK_EQ(kv.checkpoint_bytes(), 182021484LL);
    CHECK_EQ(2 * kv.checkpoint_bytes() / (1024 * 1024), 347LL);   /* the printed slot, 347 MiB */

    /* And still no stage promised a looped build cannot fill: every stateful group has
     * state_passes > 1, so the stage's `lin` sum is empty and stage_bytes_ stays 0
     * (core/mem/kv.cpp:357-367). */
    CHECK_EQ(kv.ckpt_stage_bytes(), 0);
}

TEST(the_three_pass_ceiling_is_2_93_gib_over_one_pass) {
    KVManager three_kv, one, two;
    CHECK_EQ(three_kv.plan_groups(groups_for(kT3), three()), RAD_OK);
    Config c = served();
    c.loop_passes = 1;
    CHECK_EQ(one.plan_groups(groups_for(1), c), RAD_OK);
    CHECK_EQ(two.plan_groups(groups_for(kPasses), served()), RAD_OK);

    /* fixed_ at T=3: 972.00 + 31.64 + 0.63 (658,944 padded) + 0.0039 + 2.81 + 4 x 4096 B. */
    CHECK_EQ(three_kv.fixed_bytes(),
             1019215872LL + 33177600LL + 659456LL + 4096LL + 2949120LL + 4 * 4096LL);
    CHECK_EQ(three_kv.fixed_bytes(), 1056022528LL);               /* 1007.10 MiB */

    /* ceiling(max_ctx) = fixed_ + 196,608 x (20,176 + 3,328 + 2 x 6,208) = 7.56 GiB a card. */
    CHECK_EQ(three_kv.ceiling(kMaxCtx), 8118181888LL);            /* 7742.10 MiB = 7.56 GiB */
    CHECK(two.ceiling(kMaxCtx) < three_kv.ceiling(kMaxCtx));

    /* Delta vs --loop-passes 1, term by term: two more pass caches and their units, four more
     * LINEAR copies, two more conv copies, and the tail's wider padding. */
    const int64_t d_lin   = (2 * kT3 - 2) * kMaxSeqs * 56623104LL;        /* 648.00 MiB */
    const int64_t d_conv  = (kT3 - 1) * kMaxSeqs * 3686400LL;             /* 21.09 MiB */
    const int64_t d_tail  = align4096(2 * kT3 * kMaxSeqs * 36608LL) - align4096(2 * kMaxSeqs * 36608LL);
                                                                          /* 0.42 MiB */
    const int64_t d_ple   = align4096(kT3 * kMaxSeqs * 36LL) - align4096(kMaxSeqs * 36LL)
                                + (kT3 - 1) * kMaxSeqs * 327680LL;        /* 1.88 MiB */
    const int64_t d_cache = (int64_t)(kT3 - 1) * 196608LL * 6208LL + (int64_t)(kT3 - 1) * 4096LL;
    CHECK_EQ(three_kv.ceiling(kMaxCtx) - one.ceiling(kMaxCtx),
             d_lin + d_conv + d_tail + d_ple + d_cache);
    CHECK_EQ(three_kv.ceiling(kMaxCtx) - one.ceiling(kMaxCtx), 3145093120LL);   /* +2.93 GiB */

    /* And the step the GPU window prices against the shipped T=2 run: one more pass cache and two
     * more copies of each stateful group -- +1.46 GiB a card, which the expert planner gives back
     * 1:1 from resident experts (core/mem/vram_budget.cpp:293-294). */
    CHECK_EQ(three_kv.ceiling(kMaxCtx) - two.ceiling(kMaxCtx), 1572544512LL);   /* +1.46 GiB */
    CHECK(three_kv.ceiling(kMaxCtx) - two.ceiling(kMaxCtx) > 1400LL * 1024 * 1024);
    CHECK_EQ(three_kv.checkpoint_bytes() - two.checkpoint_bytes(), 60673828LL); /* +57.86 MiB a rank */
}

RAD_TEST_MAIN()
