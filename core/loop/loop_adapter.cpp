/* loop_adapter.cpp -- see loop_adapter.h. Pure host code: nothing here reaches a device, and
 * nothing here logs. A load that goes wrong answers through `err`, naming the file and the key or
 * tensor, so a unit test can drive it with no GPU and no log, and so the warnings that are the
 * caller's to make once -- the served-depth mismatch, the DFlash bridges -- stay the caller's.
 */
#include "loop_adapter.h"

#include "../format/safetensors.h"
#include "../lora/lora.h"
#include "rad_plugin.h"
#include "util/json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sys/stat.h>

namespace rad {
namespace loop {
namespace {

using ojson = Json;

/* The bytes a looped adapter may be snapshotted at. The published checkpoint is 281 MB of F32; the
 * ceiling is the argument `SafeTensorsFile::open_snapshot` takes, stated here as well so the refusal
 * can name it instead of returning a bare RAD_E_FULL. */
constexpr uint64_t kMaxSnapshotBytes = 4ull << 30;

/* A safetensors header is one flat JSON object: the reference's 863 entries make 90 KB. A length
 * beyond this is a corrupt or hostile header, and refusing it beats allocating what it claims. */
constexpr uint64_t kMaxHeaderBytes = 1ull << 28;

/* The catalogue's four tensor families. `is_known_prefix` and the loader's own dispatch read this
 * one list, so a test or the plugin asking whether a name is known gets the loader's answer. */
constexpr const char* kPrefixes[] = { "workspace_entry.", "core_steps.", "coda.",
                                      "dflash_bridges." };

/* ------------------------------------------------------------------ the table
 * The widths are the architecture's -- the sidecar carries only ranks and pass counts, never a
 * width -- and the ranks are `LoopConfig`'s, so this is where the two are tied together. Every
 * conditioning tensor is [max_passes - 1, ...] because pass 0 runs base-only (design §2.4). */
constexpr int64_t kHidden = 2560;        /* the model's hidden size */
constexpr int64_t kHcDim = 10240;        /* the hyper-connection stream: 4 * 2560 */
constexpr int64_t kTwoHc = 2 * kHcDim;   /* the entry's concat of the two normalised streams */
constexpr int64_t kGdnQkv = 10240;       /* in_proj_qkv's output: q, k and v over the streams */
constexpr int64_t kGdnV = 6144;          /* in_proj_z and out_proj: the GDN value stream */
constexpr int64_t kGdnHeads = 48;        /* in_proj_a / in_proj_b: one scalar per value head */
constexpr int64_t kQsaQ = 12288;         /* self_attn q_proj's output */
constexpr int64_t kQsaKV = 512;          /* self_attn k_proj / v_proj's output */
constexpr int64_t kNExperts = 512;       /* mlp.gate's logits */
constexpr int64_t kShared = 640;         /* the shared expert's intermediate width */

enum AttnFamily { kGdnFamily, kQsaFamily, kMlpFamily };

/* One LoRA'd target, by the name it carries after the group index: under `layer.` on a core step,
 * straight off the family on the coda. The same rows serve both; only the coda leaves stop at
 * lora_a and lora_b. */
struct GateLeaf {
    const char* path;
    AttnFamily fam;
    int64_t in, out;
};

constexpr GateLeaf kGateLeaves[] = {
    { "linear_attn.in_proj_a",       kGdnFamily, kHidden,  kGdnHeads },
    { "linear_attn.in_proj_b",       kGdnFamily, kHidden,  kGdnHeads },
    { "linear_attn.in_proj_qkv",     kGdnFamily, kHidden,  kGdnQkv   },
    { "linear_attn.in_proj_z",       kGdnFamily, kHidden,  kGdnV     },
    { "linear_attn.out_proj",        kGdnFamily, kGdnV,    kHidden   },
    { "self_attn.q_proj",            kQsaFamily, kHidden,  kQsaQ     },
    { "self_attn.k_proj",            kQsaFamily, kHidden,  kQsaKV    },
    { "self_attn.v_proj",            kQsaFamily, kHidden,  kQsaKV    },
    { "self_attn.o_proj",            kQsaFamily, kGdnV,    kHidden   },
    { "mlp.gate",                    kMlpFamily, kHidden,  kNExperts },
    { "mlp.shared_expert.gate_proj", kMlpFamily, kHidden,  kShared   },
    { "mlp.shared_expert.up_proj",   kMlpFamily, kHidden,  kShared   },
    { "mlp.shared_expert.down_proj", kMlpFamily, kShared,  kHidden   },
};

/* The four suffixes of a core step's gate leaf, in the order a refusal lists them; the coda's two. */
constexpr const char* kGateKeys[] = { "lora_a", "lora_b", "pass_delta", "rem_delta" };
constexpr const char* kCodaKeys[] = { "lora_a", "lora_b" };

enum RankField { kEntryRank, kMixerRank, kLoraRank };

/* The shapes a table row can name; each is one or two dimensions wide. */
enum ShapeKind {
    kVecHc,    /* [10240]                 a gate or a norm over the stream */
    kCondVec,  /* [cond, 10240]           its per-pass and remaining-pass deltas */
    kRankHc,   /* [rank, 10240]           the low-rank factor up from the stream */
    kHcRank,   /* [10240, rank]           the low-rank factor back down */
    kVecRank,  /* [cond, rank]            the LoRA gate deltas, per rank channel */
    kRankIn,   /* [rank, aux]             lora_A, and entry_a up from the two-stream concat */
    kOutRank,  /* [aux, rank]             lora_B */
};

struct LeafSpec {
    ShapeKind shape;
    RankField rank;   /* unused by the kinds that name no rank */
    int64_t aux;      /* the in or out width for kRankIn and kOutRank */
};

/* `workspace_entry.*` (design §2.2): the low-rank path from the concat of the two normalised
 * streams, and the two gates that mix it in -- `g_state` tanh-ed, `g_mix` not -- each a base plus
 * the pass and remaining-pass deltas. */
constexpr struct {
    const char* leaf;
    LeafSpec spec;
} kEntryLeaves[] = {
    { "entry_a",       { kRankIn,  kEntryRank, kTwoHc } },
    { "entry_b",       { kHcRank,  kEntryRank, 0 } },
    { "norm_s.weight", { kVecHc,   kEntryRank, 0 } },
    { "norm_a.weight", { kVecHc,   kEntryRank, 0 } },
    { "g_state_base",  { kVecHc,   kEntryRank, 0 } },
    { "g_state_pass",  { kCondVec, kEntryRank, 0 } },
    { "g_state_rem",   { kCondVec, kEntryRank, 0 } },
    { "g_mix_base",    { kVecHc,   kEntryRank, 0 } },
    { "g_mix_pass",    { kCondVec, kEntryRank, 0 } },
    { "g_mix_rem",     { kCondVec, kEntryRank, 0 } },
};

/* `core_steps.I.mixer.*` (design §2.3). The naming trap the header warns about is here: the gate
 * deltas are `gamma_pass`/`gamma_rem` but `dkappa_pass`/`dkappa_rem`, not `delta_kappa_pass`. */
constexpr struct {
    const char* leaf;
    LeafSpec spec;
} kMixerLeaves[] = {
    { "norm.weight",  { kVecHc,   kMixerRank, 0 } },
    { "mix_a",        { kRankHc,  kMixerRank, 0 } },
    { "mix_b",        { kHcRank,  kMixerRank, 0 } },
    { "delta_kappa",  { kVecHc,   kMixerRank, 0 } },
    { "dkappa_pass",  { kCondVec, kMixerRank, 0 } },
    { "dkappa_rem",   { kCondVec, kMixerRank, 0 } },
    { "gamma",        { kVecHc,   kMixerRank, 0 } },
    { "gamma_pass",   { kCondVec, kMixerRank, 0 } },
    { "gamma_rem",    { kCondVec, kMixerRank, 0 } },
};

const LeafSpec* entry_spec_of(const std::string& leaf) {
    for (const auto& e : kEntryLeaves)
        if (leaf == e.leaf) return &e.spec;
    return nullptr;
}

const LeafSpec* mixer_spec_of(const std::string& leaf) {
    for (const auto& e : kMixerLeaves)
        if (leaf == e.leaf) return &e.spec;
    return nullptr;
}

const GateLeaf* gate_leaf_of(const std::string& path) {
    for (const GateLeaf& g : kGateLeaves)
        if (path == g.path) return &g;
    return nullptr;
}

int rank_of(RankField f, const LoopConfig& c) {
    switch (f) {
        case kEntryRank: return c.entry_rank;
        case kMixerRank: return c.mixer_rank;
        default:         return c.lora_rank;
    }
}

/* The extent the table expects for one leaf. */
std::vector<int64_t> expect_shape(const LeafSpec& s, const LoopConfig& c) {
    const int64_t rank = rank_of(s.rank, c);
    const int64_t cond = c.max_passes - 1;
    switch (s.shape) {
        case kVecHc:   return { kHcDim };
        case kCondVec: return { cond, kHcDim };
        case kRankHc:  return { rank, kHcDim };
        case kHcRank:  return { kHcDim, rank };
        case kVecRank: return { cond, rank };
        case kRankIn:  return { rank, s.aux };
        case kOutRank: return { s.aux, rank };
    }
    return {};
}

std::string shape_str(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + std::to_string(s[i]);
    return r + "]";
}

int fail(std::string* err, int code, const std::string& m) {
    if (err) *err = m;
    return code;
}

/* A config value as it reads in a refusal: quoted for a string, spelled for the rest. */
std::string json_text(const ojson& o) {
    if (o.is_null()) return "null";
    if (o.is_string()) return "\"" + o.get<std::string>() + "\"";
    if (o.is_boolean()) return o.get<bool>() ? "true" : "false";
    if (o.is_number_integer()) return std::to_string(o.get<int64_t>());
    if (o.is_number()) {
        char b[32];
        std::snprintf(b, sizeof b, "%g", o.get<double>());
        return b;
    }
    if (o.is_array()) return "an array";
    if (o.is_object()) return "an object";
    return "null";
}

std::string found_text(const ojson& c, const char* key) {
    return c.contains(key) ? json_text(c[key]) : "absent";
}

/* `<file>: <key> is <value found>; <why>` -- the one shape every config refusal takes, so the key
 * and what the sidecar actually said are always both in the text. */
int refuse_key(std::string* err, int code, const std::string& p, const char* key,
               const std::string& found, const std::string& why) {
    return fail(err, code, p + ": " + key + " is " + found + "; " + why);
}

/* ------------------------------------------------------------------ FNV-1a 64
 * The published constants -- offset basis 14695981039346656037, prime 1099511628211 -- not the
 * truncated basis core/cvec.cpp carries, which is that basis with a digit dropped. A test that
 * recomputes the digest from the two files with the published constants must agree with this. */
constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;

void fnv(uint64_t* h, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) {
        *h ^= (uint64_t)b[i];
        *h *= kFnvPrime;
    }
}

/* Which of the two attention families each group carries, whether it carries anything at all, and
 * one tensor naming each family it does. A refusal that says "step 3 carries both" is only
 * actionable once it says which tensors it saw, and the tensor it keeps is the table's first leaf of
 * that family with `lora_a` -- `in_proj_a` on a gated-delta-net step, `q_proj` on a
 * sparse-attention one -- whichever order the file happened to list them in. */
struct Groups {
    static constexpr int kUnset = 1 << 30;
    std::vector<char> any, gdn, qsa;
    std::vector<int> gdn_rank, qsa_rank;
    std::vector<std::string> gdn_name, qsa_name;

    void init(size_t n) {
        any.assign(n, 0);
        gdn.assign(n, 0);
        qsa.assign(n, 0);
        gdn_rank.assign(n, kUnset);
        qsa_rank.assign(n, kUnset);
        gdn_name.assign(n, std::string());
        qsa_name.assign(n, std::string());
    }
    /* `row` is the leaf's place in the gate table and `key` the suffix's, so the pair orders the
     * same way the table and kGateKeys are written. */
    void note(size_t i, bool is_gdn, int row, int key, const std::string& name) {
        std::vector<char>* fam = is_gdn ? &gdn : &qsa;
        std::vector<int>* best = is_gdn ? &gdn_rank : &qsa_rank;
        std::vector<std::string>* nm = is_gdn ? &gdn_name : &qsa_name;
        (*fam)[i] = 1;
        const int rank = row * 4 + key;
        if (rank < (*best)[i]) {
            (*best)[i] = rank;
            (*nm)[i] = name;
        }
    }
};

}  /* namespace */

/* The header's `friend class Loader`, and the only thing that fills an Adapter. `load` is a member
 * and could write the private catalogue itself, but every write goes through here, so the header's
 * readers know that a non-empty Adapter is a validated one. */
class Loader {
public:
    explicit Loader(Adapter* a) : a_(a) {}

    int run(const std::string& path, int cli_passes, std::string* err);

private:
    int read_config(const ojson& c, int cli_passes, std::string* err);
    int need_int(const ojson& c, const char* key, int* out, std::string* err);

    int classify(const SafeTensorsFile& st, std::string* err);
    void fold_digest(const SafeTensorsFile& st, const std::string& text, const std::string& header);
    int check_gate_families(const std::string& group_prefix, AttnFamily want, bool deltas,
                            std::string* err);
    int check_groups(std::string* err);

    LoopConfig* cfg() { return &a_->cfg_; }

    Adapter* a_;
    std::string json_path_, st_path_;
    /* The names the catalogue carries, for the completeness checks that run once the whole file
     * has been seen. */
    std::set<std::string> present_;
    Groups core_, coda_;
};

int Loader::run(const std::string& path, int cli_passes, std::string* err) {
    /* ---- resolve the two files. A directory holds the published pair; a `.safetensors` path
     * carries its sidecar beside it, which is what a renamed or re-exported adapter looks like. */
    struct stat probe{};
    if (::stat(path.c_str(), &probe) != 0)
        return fail(err, RAD_E_IO, path + ": cannot read a looped adapter from here");
    if (S_ISDIR(probe.st_mode)) {
        json_path_ = path + "/ckpt_final.json";
        st_path_ = path + "/ckpt_final.safetensors";
    } else if (path.ends_with(".safetensors")) {
        st_path_ = path;
        json_path_ = path.substr(0, path.size() - (sizeof(".safetensors") - 1)) + ".json";
    } else {
        return fail(err, RAD_E_INVAL,
                    path + ": not a directory and not a .safetensors file; expected a directory "
                           "holding ckpt_final.json and ckpt_final.safetensors");
    }

    /* ---- the sidecar, with the same size and shape screens a container file gets. */
    std::string text;
    const int rst = read_text_file(json_path_, text, kMaxContainerFile);
    if (rst == RAD_E_FORMAT)
        return fail(err, RAD_E_FORMAT,
                    json_path_ + ": larger than the 256 MiB a container file may be");
    if (rst != RAD_OK)
        return fail(err, RAD_E_IO,
                    json_path_ + ": cannot read (a looped adapter carries ckpt_final.json beside "
                                 "its weights, naming the file they were trained with)");
    bool over = false, deep = false;
    const ojson root = ojson::parse_container(text, &over, &deep);
    if (over || deep)
        return fail(err, RAD_E_FORMAT, json_path_ + ": " + ojson::bound_why(over, deep));
    if (root.is_discarded() || !root.is_object())
        return fail(err, RAD_E_FORMAT, json_path_ + ": not a JSON object");
    if (!root.contains("loop_config") || !root["loop_config"].is_object())
        return fail(err, RAD_E_FORMAT, json_path_ + ": no loop_config object");

    int st = read_config(root["loop_config"], cli_passes, err);
    if (st) return st;

    /* ---- the weights. Snapshot, never mmap: the catalogue's bytes are the promise Stage 3
     * declares against and must outlive the open, and the digest needs the header as bytes. The
     * revision is taken before the header read so `open_snapshot` refuses anything that moved in
     * between: a digest of one revision salted with tensors from another would be a cache key that
     * does not describe the bytes it keys. */
    FileRevision rev{};
    if ((st = read_file_revision(st_path_, &rev)) != RAD_OK)
        return fail(err, st,
                    st_path_ + ": cannot read (a looped adapter needs its weights beside the "
                               "sidecar that names them)");
    if (rev.bytes > kMaxSnapshotBytes)
        return fail(err, RAD_E_FULL,
                    fmt("%s: %s is above the 4 GiB a looped adapter is snapshotted at",
                        st_path_.c_str(), humanb((int64_t)rev.bytes).c_str()));

    std::string header;
    {
        std::ifstream in(st_path_, std::ios::binary);
        if (!in) return fail(err, RAD_E_IO, st_path_ + ": cannot read the safetensors header");
        uint64_t hlen = 0;
        in.read((char*)&hlen, 8);
        if (!in) return fail(err, RAD_E_FORMAT, st_path_ + ": shorter than a safetensors header");
        if (hlen == 0 || hlen > rev.bytes - 8)
            return fail(err, RAD_E_FORMAT,
                        fmt("%s: header length %llu does not fit in a %llu-byte file",
                            st_path_.c_str(), (unsigned long long)hlen,
                            (unsigned long long)rev.bytes));
        if (hlen > kMaxHeaderBytes)
            return fail(err, RAD_E_FORMAT,
                        fmt("%s: header length %llu is above the 256 MiB a header may be",
                            st_path_.c_str(), (unsigned long long)hlen));
        header.resize((size_t)hlen);
        in.read(header.data(), (std::streamsize)hlen);
        if (!in) return fail(err, RAD_E_IO, st_path_ + ": cannot read the safetensors header");
    }

    SafeTensorsFile file;
    const int ost = file.open_snapshot(st_path_, kMaxSnapshotBytes, &rev);
    if (ost != RAD_OK) {
        if (ost == RAD_E_STATE)
            return fail(err, RAD_E_STATE,
                        st_path_ + ": changed while it was read; an adapter must not be written "
                                   "during load");
        return fail(err, ost, fmt("%s: cannot open as safetensors (%s)", st_path_.c_str(),
                                  rad_strerror(ost)));
    }

    st = classify(file, err);
    if (st) return st;
    st = check_groups(err);
    if (st) return st;

    /* ---- the digest, in the literal order the header promises. It is folded over the whole file,
     * not over the catalogue, and `fold_digest` says why. */
    fold_digest(file, text, header);
    a_->path_ = path;   /* as the caller named it: the digest, not this, is the identity */
    return RAD_OK;
}

/* The digest is the identity the prefix-cache key is salted with, so it is the two files and nothing
 * else: the sidecar's bytes, the safetensors header's bytes, then every tensor of the file in
 * name-sorted order -- including the nine under dflash_bridges. that this loader does not load,
 * because a file whose bridges differ is a different file even while its catalogue is identical --
 * each one as its name and then each shape dimension as its eight little-endian bytes. No path, no
 * timestamp, no read order: two copies of the same two files give the same salt whichever way they
 * were addressed, and a reader recomputes it from the two files alone. */
void Loader::fold_digest(const SafeTensorsFile& st, const std::string& text,
                         const std::string& header) {
    std::vector<const StTensor*> all;
    all.reserve(st.tensors().size());
    for (const StTensor& t : st.tensors()) all.push_back(&t);
    std::sort(all.begin(), all.end(),
              [](const StTensor* a, const StTensor* b) { return a->name < b->name; });

    uint64_t h = kFnvOffset;
    fnv(&h, text.data(), text.size());
    fnv(&h, header.data(), header.size());
    for (const StTensor* t : all) {
        fnv(&h, t->name.data(), t->name.size());
        for (int64_t d : t->shape) {
            const uint64_t u = (uint64_t)d;
            uint8_t le[8];
            for (int i = 0; i < 8; ++i) le[i] = (uint8_t)(u >> (8 * i));
            fnv(&h, le, sizeof le);
        }
    }
    a_->digest_ = h;
}

/* ------------------------------------------------------------------ the sidecar */

/* An integer field the tensors are sized against: absent keeps the header's default, and anything
 * the tensors cannot be reconciled with is refused here rather than as a shape mismatch later. */
int Loader::need_int(const ojson& c, const char* key, int* out, std::string* err) {
    if (!c.contains(key) || c[key].is_null()) return RAD_OK;
    if (!c[key].is_number_integer() || c[key].get<int64_t>() <= 0)
        return refuse_key(err, RAD_E_FORMAT, json_path_, key, found_text(c, key),
                          "expected a positive integer");
    *out = (int)c[key].get<int64_t>();
    return RAD_OK;
}

int Loader::read_config(const ojson& c, int cli_passes, std::string* err) {
    LoopConfig& k = *cfg();

    /* The refusals first. Each names the key and the value found, because a sidecar that disagrees
     * with this build is the one error an operator can act on. The two strings are stored as read
     * so a log line and `config()` say the same thing as the file did. */
    if (!c.contains("mode") || !(c["mode"] == "gated_workspace"))
        return refuse_key(err, RAD_E_UNSUPPORTED, json_path_, "mode", found_text(c, "mode"),
                          "this build serves the gated workspace entry and cross-pass mixer only");
    k.mode = c["mode"].get<std::string>();
    if (!c.contains("lora_targets") || !(c["lora_targets"] == "routing_and_out"))
        return refuse_key(err, RAD_E_UNSUPPORTED, json_path_, "lora_targets",
                          found_text(c, "lora_targets"),
                          "the table below maps the router and output projections only");
    k.lora_targets = c["lora_targets"].get<std::string>();

    struct { const char* key; int* into; } fields[] = {
        { "core_start", &k.core_start },       { "core_end", &k.core_end },
        { "max_passes", &k.max_passes },       { "entry_rank", &k.entry_rank },
        { "mixer_rank", &k.mixer_rank },       { "lora_rank", &k.lora_rank },
        { "router_lora_rank", &k.router_lora_rank },
    };
    for (auto& f : fields) {
        int v = 0;
        const int s = need_int(c, f.key, &v, err);
        if (s) return s;
        if (v) *f.into = v;
    }

    /* The core this build's plugin was written against: layers 16..31, sixteen steps. An adapter
     * for a different core is not broken, it is just not this one's -- the posture §6.4 records and
     * inkling2 takes for its own schedule. */
    if (k.core_start != 16 || k.core_end != 32)
        return fail(err, RAD_E_UNSUPPORTED,
                    fmt("%s: core_start %d and core_end %d; this build's looped core is layers "
                        "16..32", json_path_.c_str(), k.core_start, k.core_end));

    if (c.contains("coda_lora_layers") && !c["coda_lora_layers"].is_null()) {
        if (!c["coda_lora_layers"].is_number_integer() || c["coda_lora_layers"].get<int64_t>() < 0)
            return refuse_key(err, RAD_E_FORMAT, json_path_, "coda_lora_layers",
                              found_text(c, "coda_lora_layers"), "expected a non-negative integer");
        k.coda_lora_layers = (int)c["coda_lora_layers"].get<int64_t>();
    }
    if (c.contains("lora_alpha") && !c["lora_alpha"].is_null()) {
        if (!c["lora_alpha"].is_number())
            return refuse_key(err, RAD_E_FORMAT, json_path_, "lora_alpha",
                              found_text(c, "lora_alpha"), "expected a number");
        k.lora_alpha = c["lora_alpha"].get<double>();
        /* The fold's scale is alpha / rank, never alpha / sqrt(rank) (§2.5), so a zero or
         * non-finite alpha is a LoRA that quietly does nothing. */
        if (!(k.lora_alpha > 0.0) || !(k.lora_alpha < 1e300))
            return refuse_key(err, RAD_E_UNSUPPORTED, json_path_, "lora_alpha",
                              found_text(c, "lora_alpha"),
                              "the fold scales by alpha / rank, which needs a finite positive "
                              "alpha -- a zero alpha is a LoRA that does nothing");
    }
    if (c.contains("coda_lora_rank")) {
        int v = 0;
        const int s = need_int(c, "coda_lora_rank", &v, err);
        if (s) return s;
        if (v) k.coda_lora_rank = v;
    }

    /* Two flags the fold's shape depends on: it adds the [max_passes - 1, ...] deltas, and it
     * evaluates the delta in the activation dtype. Neither may ask for the other behaviour. */
    if (c.contains("per_pass_conditioning") && c["per_pass_conditioning"].is_boolean() &&
        !c["per_pass_conditioning"].get<bool>())
        return refuse_key(err, RAD_E_UNSUPPORTED, json_path_, "per_pass_conditioning", "false",
                          "the fold adds the pass and remaining-pass deltas, so an adapter trained "
                          "without per-pass conditioning is not this one");
    if (c.contains("fp32_lora_eval") && c["fp32_lora_eval"].is_boolean() &&
        c["fp32_lora_eval"].get<bool>())
        return refuse_key(err, RAD_E_UNSUPPORTED, json_path_, "fp32_lora_eval", "true",
                          "this build folds in F32 and evaluates the delta in the activation dtype "
                          "(D-2), so it does not serve an fp32-evaluated adapter");
    if (c.contains("lora_moe_router")) {
        if (!c["lora_moe_router"].is_boolean())
            return refuse_key(err, RAD_E_FORMAT, json_path_, "lora_moe_router",
                              found_text(c, "lora_moe_router"), "expected a boolean");
        k.lora_moe_router = c["lora_moe_router"].get<bool>();
    }
    if (c.contains("loop_cd_omega") && !c["loop_cd_omega"].is_null()) {
        if (!c["loop_cd_omega"].is_number())
            return refuse_key(err, RAD_E_FORMAT, json_path_, "loop_cd_omega",
                              found_text(c, "loop_cd_omega"), "expected a number");
        k.loop_cd_omega = c["loop_cd_omega"].get<double>();
        /* LoopCD-Hidden is not implemented; refusing beats half-implementing a correction whose
         * reference never expands its own `loop_cd_ref` identifier (§2.6 D-3). */
        if (k.loop_cd_omega != 0.0)
            return refuse_key(err, RAD_E_UNSUPPORTED, json_path_, "loop_cd_omega",
                              found_text(c, "loop_cd_omega"),
                              "LoopCD-Hidden is not served by this build");
    }

    /* `t_max: null`, or no `t_max` at all, is uncapped: the torch reference reads the nested
     * loop_config and takes null as "no cap", which is the semantics this checkpoint was scored
     * under. The published CUDA engine reads only top-level keys, so its compiled default of 3
     * survives and caps the slots at 1 -- the divergence D-1, decided for torch. `max_slot()` turns
     * this into the clamp, and -1 is what says "no clamp". */
    if (c.contains("t_max") && !c["t_max"].is_null()) {
        if (!c["t_max"].is_number())
            return refuse_key(err, RAD_E_FORMAT, json_path_, "t_max", found_text(c, "t_max"),
                              "expected an integer or null");
        k.t_max = (int)c["t_max"].get<int64_t>();
    } else {
        k.t_max = -1;
    }

    /* The served depth comes from --loop-passes, exactly as in the reference. The sidecar's
     * `num_passes` is kept only so the caller can warn when the checkpoint was trained at a
     * different depth than the one being served; 0 means it named none. */
    k.num_passes_json = 0;
    if (c.contains("num_passes") && !c["num_passes"].is_null()) {
        if (!c["num_passes"].is_number_integer())
            return refuse_key(err, RAD_E_FORMAT, json_path_, "num_passes",
                              found_text(c, "num_passes"), "expected an integer");
        k.num_passes_json = (int)c["num_passes"].get<int64_t>();
    }
    k.num_passes = cli_passes;
    if (cli_passes < 1)
        return fail(err, RAD_E_INVAL,
                    fmt("--loop-passes %d: a looped run is at least one pass", cli_passes));
    if (cli_passes > k.max_passes)
        return fail(err, RAD_E_UNSUPPORTED,
                    fmt("--loop-passes %d is above max_passes %d in %s", cli_passes, k.max_passes,
                        json_path_.c_str()));

    /* Read and reported, never acted on: the bridges are a supervisor decision (Q-4), and LoopCD
     * was refused above. */
    if (c.contains("enable_dflash_bridges") && c["enable_dflash_bridges"].is_boolean())
        k.enable_dflash_bridges = c["enable_dflash_bridges"].get<bool>();
    if (c.contains("loop_cd_ref") && c["loop_cd_ref"].is_string())
        k.loop_cd_ref = c["loop_cd_ref"].get<std::string>();
    if (c.contains("dflash_tap_layers") && c["dflash_tap_layers"].is_array()) {
        for (const ojson& e : c["dflash_tap_layers"])
            if (e.is_number_integer()) k.dflash_tap_layers.push_back((int)e.get<int64_t>());
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the tensors */

int Loader::classify(const SafeTensorsFile& st, std::string* err) {
    const LoopConfig& k = *cfg();
    core_.init((size_t)k.core_len());
    coda_.init((size_t)(k.coda_lora_layers > 0 ? k.coda_lora_layers : 0));

    /* Name-sorted, so the catalogue's byte offsets, the digest's fold, and which of several broken
     * tensors gets named in a refusal are all reproducible from the file alone. */
    std::vector<const StTensor*> order;
    for (const StTensor& t : st.tensors()) order.push_back(&t);
    std::sort(order.begin(), order.end(),
              [](const StTensor* a, const StTensor* b) { return a->name < b->name; });

    const std::string bridges = kPrefixes[3];
    std::vector<const StTensor*> loaded;

    for (const StTensor* t : order) {
        const std::string& name = t->name;

        /* The DFlash bridges are recorded, not loaded and not refused (Q-4): qwen4exp drafts with
         * the MTP head and neither reference implementation reads them. The skip comes before the
         * dtype screen precisely because nothing here loads them, so their dtype is not this
         * build's business; the caller warns once from config().enable_dflash_bridges. */
        if (name.starts_with(bridges)) {
            a_->skipped_.push_back(name);
            continue;
        }
        if (!is_known_prefix(name))
            return fail(err, RAD_E_UNSUPPORTED,
                        fmt("%s: tensor %s is not under workspace_entry., core_steps., coda. or "
                            "dflash_bridges.; a tensor the loader cannot name is one the loop "
                            "would read as missing", st_path_.c_str(), name.c_str()));
        /* Every tensor of the published checkpoint is F32 and the catalogue hands out `float*`, so
         * there is nothing to convert: a BF16 adapter is a different file, not this loader's job. */
        if (t->dtype != RAD_F32)
            return fail(err, RAD_E_DTYPE,
                        fmt("%s: tensor %s is %s; a looped adapter is F32-only", st_path_.c_str(),
                            name.c_str(), t->dtype_str.c_str()));

        LeafSpec spec{};
        std::string leaf;                 /* what the group checks below match on */
        int64_t idx = -1;
        bool is_core = false, is_coda = false, is_mixer = false;
        int gate_row = -1, gate_key = 0;  /* the gate table's row and suffix, for the refusal names */

        if (name.starts_with(kPrefixes[0])) {
            leaf = name.substr(std::strlen(kPrefixes[0]));
            const LeafSpec* s = entry_spec_of(leaf);
            if (!s)
                return fail(err, RAD_E_UNSUPPORTED,
                            fmt("%s: tensor %s is not a workspace_entry key this loader maps",
                                st_path_.c_str(), name.c_str()));
            spec = *s;
        } else {
            is_core = name.starts_with(kPrefixes[1]);
            is_coda = !is_core && name.starts_with(kPrefixes[2]);
            const std::string pre = is_core ? kPrefixes[1] : kPrefixes[2];
            const std::string which = is_core ? "core_steps" : "coda";
            const size_t dot = name.find('.', pre.size());
            const std::string raw = dot == std::string::npos ? name.substr(pre.size())
                                                            : name.substr(pre.size(),
                                                                          dot - pre.size());
            long long v = 0;
            const char* const noun = is_core ? "core step" : "coda layer";
            if (raw.empty() || raw.size() > 9)
                return fail(err, RAD_E_UNSUPPORTED,
                            fmt("%s: tensor %s has no usable %s index '%s'", st_path_.c_str(),
                                name.c_str(), noun, raw.c_str()));
            for (char ch : raw) {
                if (ch < '0' || ch > '9')
                    return fail(err, RAD_E_UNSUPPORTED,
                                fmt("%s: tensor %s has a non-numeric %s index '%s'",
                                    st_path_.c_str(), name.c_str(), noun, raw.c_str()));
                v = v * 10 + (ch - '0');
            }
            idx = v;
            const int64_t limit = is_core ? (int64_t)k.core_len() : (int64_t)k.coda_lora_layers;
            if (dot == std::string::npos || idx >= limit)
                return fail(err, RAD_E_SHAPE,
                            fmt("%s: tensor %s names %s %lld; this adapter has %d (%s, so %s "
                                "0..%lld)", st_path_.c_str(), name.c_str(),
                                is_core ? "a core step" : "a coda layer", (long long)idx,
                                (int)limit, is_core ? "core_end - core_start" : "coda_lora_layers",
                                which.c_str(), (long long)(limit - 1)));
            const std::string rest = name.substr(dot + 1);

            if (rest.starts_with("mixer.")) {
                if (is_coda)
                    return fail(err, RAD_E_UNSUPPORTED,
                                fmt("%s: tensor %s is a mixer key under coda.; the coda carries "
                                    "LoRAs only, no cross-pass mixer", st_path_.c_str(),
                                    name.c_str()));
                is_mixer = true;
                leaf = rest.substr(sizeof("mixer.") - 1);
                const LeafSpec* s = mixer_spec_of(leaf);
                if (!s)
                    return fail(err, RAD_E_UNSUPPORTED,
                                fmt("%s: tensor %s is not a mixer key this loader maps",
                                    st_path_.c_str(), name.c_str()));
                spec = *s;
            } else if ((is_core && rest.starts_with("layer.")) || is_coda) {
                /* A core step writes its LoRA'd targets under `layer.` and its cross-pass mixer
                 * under `mixer.`; the coda has no mixer and no `layer.` in the middle -- its names
                 * are `coda.<j>.<target>.<key>`, straight off the target family. */
                const std::string path = is_core ? rest.substr(sizeof("layer.") - 1) : rest;
                const bool is_a = path.ends_with(".lora_a");
                const bool is_b = !is_a && path.ends_with(".lora_b");
                const bool is_pass = path.ends_with(".pass_delta");
                const bool is_rem = !is_pass && path.ends_with(".rem_delta");
                if (!is_a && !is_b && !is_pass && !is_rem)
                    return fail(err, RAD_E_UNSUPPORTED,
                                fmt("%s: tensor %s does not end in .lora_a, .lora_b, .pass_delta "
                                    "or .rem_delta", st_path_.c_str(), name.c_str()));
                /* The coda's LoRAs are folded once, at scale alpha / rank, with the gate left at
                 * ones (§2.7): a delta under coda. is a name the fold has no place for. */
                if (is_coda && (is_pass || is_rem))
                    return fail(err, RAD_E_UNSUPPORTED,
                                fmt("%s: tensor %s is a per-pass delta under coda.; the coda LoRAs "
                                    "carry no per-pass conditioning", st_path_.c_str(),
                                    name.c_str()));
                /* The leaf is the name with its suffix cut off; the suffixes are not all the same
                 * length, so the cut is the match, not a constant. */
                const size_t cut = is_a || is_b ? std::strlen(".lora_a")
                               : is_pass        ? std::strlen(".pass_delta")
                                                : std::strlen(".rem_delta");
                leaf = path.substr(0, path.size() - cut);
                const GateLeaf* g = gate_leaf_of(leaf);
                if (!g)
                    return fail(err, RAD_E_UNSUPPORTED,
                                fmt("%s: tensor %s names the target '%s', which this adapter does "
                                    "not train", st_path_.c_str(), name.c_str(), leaf.c_str()));
                if (is_a)        spec = LeafSpec{ kRankIn,  kLoraRank, g->in };
                else if (is_b)   spec = LeafSpec{ kOutRank, kLoraRank, g->out };
                else             spec = LeafSpec{ kVecRank, kLoraRank, 0 };
                gate_row = (int)(g - kGateLeaves);
                gate_key = is_a ? 0 : is_b ? 1 : is_pass ? 2 : 3;
            } else {
                return fail(err, RAD_E_UNSUPPORTED,
                            fmt("%s: tensor %s is neither a layer.* nor a mixer.* key of a core "
                                "step", st_path_.c_str(), name.c_str()));
            }
        }

        const std::vector<int64_t> want = expect_shape(spec, k);
        if (t->shape != want)
            return fail(err, RAD_E_SHAPE,
                        fmt("%s: tensor %s has shape %s; expected %s", st_path_.c_str(),
                            name.c_str(), shape_str(t->shape).c_str(), shape_str(want).c_str()));

        /* Family bookkeeping, for the completeness checks that need the whole file. */
        const bool gdn_leaf = leaf.starts_with("linear_attn.");
        const bool qsa_leaf = leaf.starts_with("self_attn.");
        if (is_core) {
            core_.any[(size_t)idx] = 1;
            if (!is_mixer && (gdn_leaf || qsa_leaf))
                core_.note((size_t)idx, gdn_leaf, gate_row, gate_key, name);
        } else if (is_coda) {
            coda_.any[(size_t)idx] = 1;
            if (gdn_leaf || qsa_leaf) coda_.note((size_t)idx, gdn_leaf, gate_row, gate_key, name);
        }
        present_.insert(name);
        loaded.push_back(t);
    }

    if (loaded.empty())
        return fail(err, RAD_E_FORMAT, st_path_ + ": no looped adapter tensors");

    /* Copy the F32 bytes into one block: the catalogue is one contiguous image so the plugin can
     * upload it in one transfer, and so it outlives `file`, which owns the snapshot it came from.
     * 64-byte alignment costs tens of kilobytes and gives every tensor an aligned start. */
    std::vector<uint8_t>& bytes = a_->bytes_;
    uint64_t total = 0;
    for (const StTensor* t : loaded) total = (uint64_t)align_up((int64_t)total, 64) + t->bytes;
    bytes.resize((size_t)total);
    uint64_t at = 0;
    for (const StTensor* t : loaded) {
        at = (uint64_t)align_up((int64_t)at, 64);
        LoopTensor lt;
        lt.name = t->name;
        lt.shape = t->shape;
        lt.offset = at;
        lt.bytes = t->bytes;
        std::memcpy(bytes.data() + at, t->data, t->bytes);
        at += t->bytes;
        a_->tensors_.push_back(std::move(lt));
    }
    std::sort(a_->skipped_.begin(), a_->skipped_.end());
    return RAD_OK;
}

/* Every LoRA'd target of one group: the attention family it carries plus the mlp, which every
 * LoRA'd layer carries. A family must be whole -- both reference loaders require all four keys of
 * a gate and silently skip the fold when one is absent, so `lora_a` and `lora_b` without their
 * deltas would load, run, and be conditioned wrong. That is the failure this loader exists to
 * catch, which is why a partial family is refused rather than folded as far as it goes. */
int Loader::check_gate_families(const std::string& group_prefix, AttnFamily want, bool deltas,
                                std::string* err) {
    const char* const* keys = deltas ? kGateKeys : kCodaKeys;
    const size_t n_keys = deltas ? sizeof(kGateKeys) / sizeof(*kGateKeys)
                                 : sizeof(kCodaKeys) / sizeof(*kCodaKeys);

    for (const GateLeaf& g : kGateLeaves) {
        if (g.fam != want && g.fam != kMlpFamily) continue;
        /* Both halves are named, the missing ones as whole tensor names: "in_proj_a is missing
         * rem_delta" leaves the question of which of the two loaders' two silent paths this is, and
         * a name is what the operator greps for. */
        std::vector<std::string> missing, have_keys;
        for (size_t i = 0; i < n_keys; ++i) {
            if (present_.count(group_prefix + g.path + "." + keys[i])) have_keys.push_back(keys[i]);
            else missing.push_back(group_prefix + g.path + "." + keys[i]);
        }
        if (missing.empty()) continue;
        if (have_keys.empty())
            return fail(err, RAD_E_FORMAT,
                        fmt("%s: %s%s carries none of %s; every LoRA'd layer of this adapter "
                            "carries the same targets", st_path_.c_str(), group_prefix.c_str(),
                            g.path, join(missing, ", ").c_str()));
        return fail(err, RAD_E_FORMAT,
                    fmt("%s: %s%s is missing %s; it has %s, and %s must be present together -- both "
                        "reference loaders skip the fold silently when one is absent",
                        st_path_.c_str(), group_prefix.c_str(), g.path, join(missing, ", ").c_str(),
                        join(have_keys, ", ").c_str(),
                        deltas ? "a per-pass gate family" : "a coda LoRA pair"));
    }
    return RAD_OK;
}

int Loader::check_groups(std::string* err) {
    const LoopConfig& k = *cfg();

    /* The workspace entry: one set of ten tensors, used once per extra pass. */
    std::vector<std::string> emissing;
    size_t ehave = 0;
    for (const auto& e : kEntryLeaves) {
        if (present_.count(std::string(kPrefixes[0]) + e.leaf)) ++ehave;
        else emissing.push_back(std::string(kPrefixes[0]) + e.leaf);
    }
    if (!emissing.empty()) {
        if (!ehave)
            return fail(err, RAD_E_FORMAT,
                        st_path_ + ": no workspace_entry tensors; an extra pass cannot build its "
                                   "residual without one");
        return fail(err, RAD_E_FORMAT,
                    fmt("%s: the workspace entry is missing %s; all ten keys are needed, and an "
                        "extra pass cannot build its residual without them", st_path_.c_str(),
                        join(emissing, ", ").c_str()));
    }

    int n_gdn = 0, n_qsa = 0;
    for (int i = 0; i < k.core_len(); ++i) {
        const std::string g = std::string(kPrefixes[1]) + std::to_string(i);
        if (!core_.any[(size_t)i])
            return fail(err, RAD_E_FORMAT,
                        fmt("%s: core_steps.%d carries no tensors; the loop is %d steps "
                            "(core_end - core_start)", st_path_.c_str(), i, k.core_len()));
        if (core_.gdn[(size_t)i] && core_.qsa[(size_t)i])
            return fail(err, RAD_E_SHAPE,
                        fmt("%s: core_steps.%d carries both %s and %s; a step is one attention "
                            "family, and its cache is the other one's", st_path_.c_str(), i,
                            core_.gdn_name[(size_t)i].c_str(), core_.qsa_name[(size_t)i].c_str()));
        if (!core_.gdn[(size_t)i] && !core_.qsa[(size_t)i])
            return fail(err, RAD_E_SHAPE,
                        fmt("%s: core_steps.%d carries neither layer.linear_attn.* nor "
                            "layer.self_attn.*", st_path_.c_str(), i));
        if (core_.gdn[(size_t)i]) ++n_gdn;
        else ++n_qsa;

        int s = check_gate_families(g + ".layer.", core_.gdn[(size_t)i] ? kGdnFamily : kQsaFamily,
                                    true, err);
        if (s) return s;

        std::vector<std::string> mmissing;
        size_t mhave = 0;
        for (const auto& e : kMixerLeaves) {
            if (present_.count(g + ".mixer." + e.leaf)) ++mhave;
            else mmissing.push_back(g + ".mixer." + e.leaf);
        }
        if (!mmissing.empty())
            return fail(err, RAD_E_FORMAT,
                        fmt("%s: core_steps.%d carries %d of the nine mixer keys and is missing %s; "
                            "a mixer with a key missing is skipped by both reference loaders",
                            st_path_.c_str(), i, (int)mhave, join(mmissing, ", ").c_str()));
    }

    /* The coda: layers core_end..core_end+n-1, LoRA'd once, no conditioning. A checkpoint may
     * carry fewer groups than coda_lora_layers when the model ends earlier (§2.7), but a gap in the
     * middle would mis-associate every layer after it. */
    int n_coda = 0;
    while (n_coda < k.coda_lora_layers && coda_.any[(size_t)n_coda]) ++n_coda;
    for (int j = n_coda; j < k.coda_lora_layers; ++j) {
        if (!coda_.any[(size_t)j]) continue;
        return fail(err, RAD_E_SHAPE,
                    fmt("%s: coda.%d carries tensors while coda.%d carries none; the coda groups "
                        "must be contiguous from 0", st_path_.c_str(), j, n_coda));
    }
    for (int j = 0; j < n_coda; ++j) {
        if (coda_.gdn[(size_t)j] && coda_.qsa[(size_t)j])
            return fail(err, RAD_E_SHAPE,
                        fmt("%s: coda.%d carries both %s and %s; a coda layer is one attention "
                            "family, and its cache is the other one's", st_path_.c_str(), j,
                            coda_.gdn_name[(size_t)j].c_str(), coda_.qsa_name[(size_t)j].c_str()));
        if (!coda_.gdn[(size_t)j] && !coda_.qsa[(size_t)j])
            return fail(err, RAD_E_SHAPE,
                        fmt("%s: coda.%d carries neither a linear_attn.* nor a self_attn.* LoRA, so "
                            "it is not a LoRA'd layer of this trunk", st_path_.c_str(), j));
        int s = check_gate_families(std::string(kPrefixes[2]) + std::to_string(j) + ".",
                                    coda_.gdn[(size_t)j] ? kGdnFamily : kQsaFamily, false, err);
        if (s) return s;
    }

    a_->n_core_gdn_ = n_gdn;
    a_->n_core_qsa_ = n_qsa;
    a_->n_coda_ = n_coda;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the Adapter's surface */

Adapter::~Adapter() = default;
Adapter::Adapter(Adapter&&) noexcept = default;
Adapter& Adapter::operator=(Adapter&&) noexcept = default;

int Adapter::load(const std::string& path, int cli_passes, std::string* err) {
    *this = Adapter{};
    Loader loader(this);
    return loader.run(path, cli_passes, err);
}

const LoopTensor* Adapter::find(const std::string& name) const {
    /* `tensors_` is built in name-sorted order, so the catalogue looks its own entries up by binary
     * search instead of walking 854 names at every step of a decode. */
    auto it = std::lower_bound(tensors_.begin(), tensors_.end(), name,
                               [](const LoopTensor& t, const std::string& n) { return t.name < n; });
    return it != tensors_.end() && it->name == name ? &*it : nullptr;
}

const float* Adapter::data(const std::string& name) const {
    const LoopTensor* t = find(name);
    if (!t || bytes_.empty()) return nullptr;
    return (const float*)(bytes_.data() + t->offset);
}

/* ==================================================================== the factor table (Stage 3)
 *
 * design §2.2 to §2.5, folded into the buffers `qwen4exp_fp8` declares. Two arithmetic rules run
 * through all of it, and both are about where a gain lives rather than what it is worth:
 *
 *   - The gains fold into the factor that *consumes* the normalised vector, never into the norm,
 *     because the plugin runs the weightless `rmsnorm_p` (core/gdn/ops_gdn.cpp) and would otherwise
 *     have to carry two more vectors per step. `entry_a` takes `norm_s.weight` down its first `hc_dim`
 *     columns and `norm_a.weight` down its second, and the entry's blend carries `gs_eff * norm_s`
 *     beside a bare `1 - gs_eff`. That is exact, not approximated: `delta = cat @ entry_a.T` with
 *     `cat` the concatenation of the two normalised streams, so scaling a stream is the same number
 *     as scaling the matching columns of `a`. The mixer's `mix_a` takes its own norm the same way,
 *     which lets the plugin compute `rmsnorm_p(m_prev)` once per pass and share it across all
 *     `core_len` steps.
 *
 *   - The gain is applied RAW, with no `1 +`, on the three tensors this fold reads as norms:
 *     `workspace_entry.norm_s.weight`, `workspace_entry.norm_a.weight` and each core step's
 *     `mixer.norm.weight`. All three are `GroupedStandardRMSNorm` in the training-side reference,
 *     whose forward is `normed.reshape(orig) * self.weight`
 *     (`build/looped-ref/strata/vllm_looped_qwen38/vllm_looped_qwen38/layers.py:83-87`, staged raw at
 *     `:124-125` and constructed the same way at `:174`, and applied at `:156-157` and `:230`), and
 *     the CUDA engine's twin is `yr = xr * inv * wr` with the weight uploaded unmodified
 *     (`build/looped-ref/strata/engine/src/kernels/cuda/loop_adapter.cu:361-367`, uploaded at
 *     `:689-713`). `1 +` is reserved, in this repository's own vocabulary, for a genuinely
 *     zero-centred gamma -- `libr4d/r4d_model_bf16.hip:227-234` ("`wadd` ... is GemmaRMSNorm's `1 +`
 *     (Qwen3.5, Qwen3-Next and Gemma store a zero-centred gamma)"), `libr4d/r4d_rows.cpp:303`,
 *     `arch/common/rad_block_hc.h:8-12` -- and these three are not zero-centred. Measured over the
 *     published checkpoint (mean and standard deviation over the 10240 elements of `workspace_entry.*`
 *     and `core_steps.0.mixer.*`, read straight out of `/tmp/looped-adapter-ref/ckpt_final.safetensors`
 *     and agreeing with `build/looped-ref/numerics-parity.md:161-164`):
 *     `norm_s` 0.992091 / 0.007924, `norm_a` 0.989934 / 0.007944, mixer `norm` 0.991751 / 0.007444 --
 *     the signature of a raw gain initialised at 1.0 and tuned slightly down. The tensors this fold
 *     DOES increment are all centred at zero and are so marked at their own lines: `g_state_base`
 *     -0.000292, `g_mix_base` +0.000011, `delta_kappa` +0.001702, `gamma` +0.000002, `pass_delta`
 *     +0.000020. Adding 1 to the norms was
 *     worth a factor of two on the anchor term -- measured 4.972e-1 relative L2 against the reference
 *     (`numerics-parity.md:131`) -- and 1.2e-3 on the rank-128 patch. Nobody should re-add it: if a
 *     future checkpoint ships a zero-centred gamma for one of these three, the evidence to check
 *     first is that tensor's mean, and the two `loop_adapter_test.cpp` cases that pin the raw reading
 *     (`pack_applies_the_one_tanh_to_the_state_gate_only`,
 *     `pack_folds_the_grouped_norm_gains_into_the_entry_factors`) are the ones to move with it.
 *
 *   - A LoRA gate goes into B and the module scale stays `alpha / rank` in its own operand.
 *     `y += (x A^T) (gate . B^T)` gates the rank bottleneck, which is the same product as gating the
 *     output; `32 / 16` is `2.0`, exact in binary, so leaving it out of `b_eff` rounds no worse than
 *     folding `gate * scale` would and keeps one `scale` shared by every pass. `a` is never scaled
 *     and never gated: a gate on the input side would gate the input.
 *
 * What gets rotated is decided by *target name*, because the name is what decides the basis of the
 * activation it reads. Every target in the list below except `mlp.gate` is a trunk projection whose
 * operand the trunk keeps as row-major H128 int8 codes (`Site::fwht128_input`, core/lora/lora.cpp
 * :327-350) and `lora_shrink` reads those codes straight against `a`, so `a` has to be pre-rotated
 * into that basis (core/lora/lora.cpp:1046-1071: for the unnormalised H, `<H(A)/128, H(x)> = <A,x>`).
 * `mlp.gate` is the exception: its operand is the BF16 post-norm row -- design §2.5's "THE ROUTER'S
 * WEIGHT IS BF16", where a narrower or differently based activation is an 8.1e-03 error large enough
 * to flip an expert selection -- so its `a` is stored as it is and only rounded to BF16. Shape
 * cannot decide this: `mlp.gate.lora_a` is `[16, 2560]`, the same extent as `self_attn.q_proj`,
 * which is rotated.
 *
 * And the layout is decided by the operand, not by the weights. The `a` families are rank 3 and
 * pitched -- `[sites][rank][pitch]`, `pitch` the widest K in the family -- because a K-split site is
 * read as `[rank, k_len]` at row pitch `K_site` with a column offset, `RadOperand::cols` narrows the
 * last dimension while keeping the declared width as the pitch (abi/rad_runtime.h:895-896, applied
 * by core/runtime/issue.cpp:34-40), and factor operands go through `pool3`, where anything but rank
 * 3 is read dense (libr4d/r4d_lora_bf16.hip:749-753, used for `lora_a` at :854). The `b` and
 * `_scale` families carry no such operand and are not padded: their offsets stay the running sums of
 * `N * rank`, which is why the two families in one site list have two different strides.
 */
namespace {

/* The site order, and nothing else decides it. Both sides of the contract -- this fold and the
 * architecture plugin's declarations -- produce the same list from this list and the catalogue:
 * core steps 0..core_len-1 in order, then coda groups 0..n_coda-1, and inside each these targets in
 * this order, keeping a site only when the catalogue carries its `lora_a`. A step of the other
 * attention family simply contributes nothing for the targets it does not train, which is why the
 * published checkpoint has nine sites on a gated-delta-net step and eight on a sparse-attention one.
 * The order is load-bearing for both families: `core_a` stacks its sites at a common pitch in this
 * order and `core_b` runs them off inside each pass block in it, so a different order is the same
 * bytes in the wrong place. */
constexpr const char* kSiteOrder[] = {
    "linear_attn.in_proj_a",       "linear_attn.in_proj_b",   "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",       "linear_attn.out_proj",    "self_attn.q_proj",
    "self_attn.k_proj",            "self_attn.v_proj",        "self_attn.o_proj",
    "mlp.gate",                    "mlp.shared_expert.down_proj",
    "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
};

/* `kLoraTransformWidth` in core/lora/lora.cpp: the rotated basis folds 128 columns at a time, and
 * `pack_fwht128_row` reads a whole block before it writes, so a row whose columns are not a
 * multiple of it would read past the factor. */
constexpr int64_t kRotateWidth = 128;

bool rotates_lora_a(const std::string& target) { return target != "mlp.gate"; }

/* Every pack refusal takes this shape, so a message always names a tensor and the one thing about
 * it that made the fold refuse. */
int pack_fail(std::string* err, int code, const std::string& tensor, const std::string& why) {
    return fail(err, code, "loop pack: " + tensor + ": " + why);
}

/* `_clamp_slot(idx, n_slots, max_slot)`, whose one reading is design §2.4's: cap the slot at the
 * extent, and at `max_slot` when the sidecar names a `t_max` at or above 2. `LoopConfig::max_slot()`
 * is the only reader of `t_max` and answers -1 for uncapped, which is `null` in the sidecar (Q-3). */
int clamp_slot(int64_t idx, int64_t n_slots, int max_slot) {
    int64_t cap = n_slots - 1;
    if (max_slot >= 0 && max_slot < cap) cap = max_slot;
    if (cap < 0) cap = 0;
    return (int) (idx < cap ? idx : cap);
}

int64_t numel_of(const std::vector<int64_t>& dims) {
    int64_t n = 1;
    for (int64_t d : dims) n *= d;
    return dims.empty() ? 0 : n;
}

int item_size_of(int dtype) { return dtype == RAD_BF16 ? 2 : dtype == RAD_F32 ? 4 : 0; }

/* A factor's buffer, sized from its own extents. */
Adapter::PackedFactor new_factor(const std::string& name, int dtype, std::vector<int64_t> dims) {
    Adapter::PackedFactor f;
    f.name = name;
    f.dtype = dtype;
    f.dims = std::move(dims);
    f.bytes.assign((size_t) (numel_of(f.dims) * item_size_of(dtype)), 0);
    return f;
}

/* One LoRA'd target of one group, read out of the catalogue and typed. `pd` and `rd` are null on the
 * coda, which carries no per-pass conditioning at all (design §2.7: "NO pass_delta / rem_delta"), so
 * its gate is the constant 1 and its `b` is stored as it is. */
struct PackSite {
    std::string target, a_name, b_name, pd_name, rd_name;
    const float* a = nullptr;
    const float* b = nullptr;
    const float* pd = nullptr;
    const float* rd = nullptr;
    int64_t r = 0, K = 0, N = 0;
};

}  /* namespace */

int Adapter::pack(std::vector<PackedFactor>* out, std::string* err) const {
    if (!out) return fail(err, RAD_E_INVAL, "loop pack: no output vector");
    out->clear();
    /* A fold that refuses partway must not leave its partial table where the caller can pick it up.
     * The uploader trusts the return code, but a half-folded table -- an entry family with no core
     * behind it, or a `core_b` with two of its three pass slots -- is the same silently-wrong weights
     * both reference loaders refuse, and a vector that looks populated is the one thing a caller is
     * tempted to trust. So the output is emptied on every path that does not end in success. */
    struct Rollback {
        std::vector<PackedFactor>* v;
        bool ok = false;
        ~Rollback() { if (!ok) v->clear(); }
    } rollback{ out, false };
    if (bytes_.empty())
        return fail(err, RAD_E_STATE, "loop pack: the adapter holds no data bytes to fold");

    const LoopConfig& c = cfg_;
    const int T = c.num_passes;
    const int Q = T > 1 ? T - 1 : 0;
    const int core_len = c.core_len();
    const int64_t hc = kHcDim, two_hc = kTwoHc;
    const int64_t entry_r = c.entry_rank, mix_r = c.mixer_rank;
    const int64_t cond = c.max_passes - 1;   /* the [7, ...] every conditioning tensor carries */

    if (T < 1)
        return fail(err, RAD_E_SHAPE, fmt("loop pack: num_passes %d serves no pass at all", T));
    if (core_len < 1)
        return fail(err, RAD_E_SHAPE, fmt("loop pack: core_start %d and core_end %d leave no core",
                                          c.core_start, c.core_end));
    if (Q > 0 && cond < 1)
        return fail(err, RAD_E_SHAPE,
                    fmt("loop pack: max_passes %d leaves no conditioning slot for %d extra passes",
                        c.max_passes, Q));

    /* The slot rule, computed once (design §2.4, `_pad_slots` in the reference's T=15 looped
     * forward): extra pass p takes its own delta from slot p-1 and the remaining-pass delta from
     * slot T-1-p, so the padding is spread from both ends -- at T=4 the three extra passes read
     * (0,2), (1,1) and (2,0). Pass 0 is base-only and has no slot, which is why there are Q of
     * these and not T. */
    std::vector<int> p_slot(Q), rem_slot(Q);
    int deepest = 0;
    for (int p = 1; p <= Q; ++p) {
        p_slot[p - 1] = clamp_slot(p - 1, cond, c.max_slot());
        rem_slot[p - 1] = clamp_slot(T - 1 - p, cond, c.max_slot());
        deepest = std::max({deepest, p_slot[p - 1], rem_slot[p - 1]});
    }

    int rc = RAD_OK;

    /* A tensor the fold reads. Absent, or not four bytes an element, is refused here by name: the
     * loader screens both, so either message means a catalogue assembled somewhere else. */
    auto need = [&](const std::string& name, const std::string& why,
                    const LoopTensor** got) -> const float* {
        const LoopTensor* t = find(name);
        if (!t) {
            rc = pack_fail(err, RAD_E_FORMAT, name, "the catalogue carries no such tensor, and " + why);
            return nullptr;
        }
        if (t->shape.empty() || t->bytes != (uint64_t) t->numel() * 4ull) {
            rc = pack_fail(err, RAD_E_DTYPE, name,
                           fmt("is %llu bytes over %lld elements, so it is not F32; the fold reads a "
                               "four-byte source", (unsigned long long) t->bytes, (long long) t->numel()));
            return nullptr;
        }
        if (got) *got = t;
        return (const float*) (bytes_.data() + t->offset);
    };

    auto shape_is = [&](const LoopTensor* t, const std::vector<int64_t>& want) -> bool {
        if (t->shape == want) return true;
        rc = pack_fail(err, RAD_E_SHAPE, t->name,
                       fmt("is %s; the fold reads %s", shape_str(t->shape).c_str(),
                           shape_str(want).c_str()));
        return false;
    };

    /* A conditioning tensor must reach the slot the rule points at. The clamp caps at the extent, so
     * a tensor narrower than the extent is a fold reading past its end, and the cap is a bound on
     * t_max rather than a licence. */
    auto slots_fit = [&](const LoopTensor* t) -> bool {
        if (!t->shape.empty() && t->shape[0] > deepest) return true;
        rc = pack_fail(err, RAD_E_SHAPE, t->name,
                       fmt("has %lld conditioning slot(s) and the slot rule for --loop-passes %d reads "
                           "slot %d; it has to carry at least %d",
                           (long long) (t->shape.empty() ? 0 : t->shape[0]), T, deepest, deepest + 1));
        return false;
    };

    const std::string w_entry = "workspace_entry.";
    const float* norm_s = nullptr;   /* workspace_entry.norm_s.weight, and per step its mixer norm */
    const float* norm_a = nullptr;

    /* ------------------------------------------------------- the workspace entry (§2.2)
     * `gs_eff` is the only tanh in the fold. Everything else -- `g_mix`, `gamma`, `dkappa`, the LoRA
     * gates -- is a plain sum, and one extra tanh on `g_mix` is a 0.23 relative error on the entry,
     * so the two lines below are deliberately different.
     *
     * The two blend factors are BF16 and the mix gate is F32, which is not a style choice: the arch
     * issues `ws_gs` and `wa_1mgs` as the `b` operand of a `mul` over BF16 activations, and a `mul`
     * row takes one dtype for all three operands (libr4d/r4d_model_bf16.hip:2423), so an F32 `b`
     * beside a BF16 `a` is declined by the selector. `entry_scale` is F32 because it is the `scale`
     * operand of `lora_expand`, which is read as float (libr4d/r4d_lora_bf16.hip:900). Both are
     * computed in float here and rounded once, last, by the same helper as everything else. */
    if (Q > 0) {
        const LoopTensor *ea_t = nullptr;
        const float* ea = need(w_entry + "entry_a", "the entry fold needs it", &ea_t);
        if (!ea) return rc;
        if (!shape_is(ea_t, {entry_r, two_hc})) return rc;
        const float* eb = need(w_entry + "entry_b", "the entry fold needs it", nullptr);
        if (!eb) return rc;
        const LoopTensor* eb_t = find(w_entry + "entry_b");
        if (!shape_is(eb_t, {hc, entry_r})) return rc;
        const float* gs_base = need(w_entry + "g_state_base", "the state gate is read with it", nullptr);
        if (!gs_base) return rc;
        const float* gs_pass = need(w_entry + "g_state_pass", "the state gate is read with it", nullptr);
        if (!gs_pass) return rc;
        const float* gs_rem = need(w_entry + "g_state_rem", "the state gate is read with it", nullptr);
        if (!gs_rem) return rc;
        const float* gm_base = need(w_entry + "g_mix_base", "the mix gate is read with it", nullptr);
        if (!gm_base) return rc;
        const float* gm_pass = need(w_entry + "g_mix_pass", "the mix gate is read with it", nullptr);
        if (!gm_pass) return rc;
        const float* gm_rem = need(w_entry + "g_mix_rem", "the mix gate is read with it", nullptr);
        if (!gm_rem) return rc;
        norm_s = need(w_entry + "norm_s.weight", "the entry's two streams are normalised by them", nullptr);
        if (!norm_s) return rc;
        norm_a = need(w_entry + "norm_a.weight", "the entry's two streams are normalised by them", nullptr);
        if (!norm_a) return rc;
        for (const char* n : {"g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"}) {
            const LoopTensor* t = find(w_entry + n);
            if (!slots_fit(t) || !shape_is(t, {cond, hc})) return rc;
        }

        /* `delta = cat @ entry_a.T`, with `cat` the two normalised streams concatenated: a gain on a
         * stream is the same product as that gain on the matching columns of `a`. The half order is
         * the reference's -- `cat = torch.cat([ns, na])` with `ns` the normalised `m_prev` and `na`
         * the normalised anchor (`layers.py:159`) -- so `norm_s` rides the first `hc` columns and
         * `norm_a` the second, each read raw for the reason in this file's rule above. */
        std::vector<uint16_t> a((size_t) entry_r * (size_t) two_hc);
        for (int64_t row = 0; row < entry_r; ++row) {
            for (int64_t j = 0; j < hc; ++j)
                a[(size_t)(row * two_hc + j)] = rad_f32_to_bf16(ea[row * two_hc + j] * norm_s[j]);
            for (int64_t j = 0; j < hc; ++j)
                a[(size_t)(row * two_hc + hc + j)] =
                    rad_f32_to_bf16(ea[row * two_hc + hc + j] * norm_a[j]);
        }
        PackedFactor fa = new_factor("loop.entry_a", RAD_BF16, {entry_r, two_hc});
        std::memcpy(fa.bytes.data(), a.data(), fa.bytes.size());
        out->push_back(std::move(fa));

        std::vector<uint16_t> b((size_t) hc * (size_t) entry_r);
        for (int64_t i = 0; i < hc * entry_r; ++i) b[(size_t) i] = rad_f32_to_bf16(eb[i]);
        PackedFactor fb = new_factor("loop.entry_b", RAD_BF16, {hc, entry_r});
        std::memcpy(fb.bytes.data(), b.data(), fb.bytes.size());
        out->push_back(std::move(fb));

        /* The entry's blend, which the reference writes as
         *
         *     out = af + gs_eff * (s_hat - af) + gm_eff * delta,
         *     s_hat = norm_s(sf) * rms_per_stream(af)
         *
         * (`layers.py:156-161`, and the CUDA engine's `R_out[idx] = a + gs_eff[j]*(s_hat - a) +
         * gm_eff[j]*delta` at `loop_adapter.cu:474-479`). Read as three terms it is
         * `(1 - gs_eff) * af + gs_eff * rms(af) * norm_s(sf) + gm_eff * delta`, and the two
         * conditioning rows below are the coefficients of its first two terms.
         *
         * `wa_1mgs` carries NO norm gain. `na` never appears in the blend: `af` is the raw anchor and
         * `norm_a` is used only as the second half of `cat`, so the coefficient of the anchor term is
         * `1 - gs_eff` and nothing else. The arch still gets a raw `af` out of a normalised buffer,
         * because `rmsnorm_p` divides by the row's rms and `row_rms` returns exactly that divisor --
         * the product is the row it started from. That identity is what makes the anchor term exact
         * under the group-size deviation below, and it is why a gain folded onto this row would not
         * merely be slightly wrong but structurally unable to produce the reference's term at all.
         *
         * `ws_gs` carries `gs_eff * norm_s`, because `s_hat` IS `norm_s` applied to the normalised
         * previous state (`s_hat = ns * rms_a`, with `ns` already multiplied by `norm_s.weight` at
         * `layers.py:87`). `g_state_base` and `g_mix_base` are gates, not gains, and are never
         * incremented: they are measured at -0.00029 and +0.00001, i.e. centred at zero, and only
         * `gs_eff` gets the fold's one `tanh`.
         *
         * KNOWN DEVIATION, ON THE RECORD -- the normalisation group size. Both references normalise
         * per (token, stream) of 2560 and re-impose `rms_a[t*hc + c]` per stream (`layers.py:65-70`
         * and `:83-88`; `loop_adapter.cu:333-360` and `:474`); this build normalises one group of
         * 10240 a token. It is not expressible otherwise: `RadOperand::cols` narrows the last
         * dimension while keeping the declared width as the pitch (abi/rad_runtime.h:895-896, applied
         * by core/runtime/issue.cpp:34-40), so a per-stream view of a [rows][10240] buffer cannot be
         * named, `rmsnorm_p` has no `group` parameter (docs/OPS.md:25), and the grouped form costs
         * four column-sliced issues each of `rmsnorm_p`, `row_rms` and `scale_rows` -- twelve launches
         * a pass, twenty-four a step, and twelve bytes a token (numerics-parity.md:176-178, 196-197).
         * Measured size: 5.209e-3 relative L2 on the composed step, pass 2 of T=4 on published gates
         * (numerics-parity.md:130). The anchor term cancels it -- the same rms multiplies and divides
         * it -- so only the `gs_eff` cross term is exposed, and it scales with the spread between the
         * four streams' magnitudes: data-dependent, and larger on real rows than on the sigma-0.25
         * synthetic ones the study used. Deliberately kept, not overlooked: the parity case in
         * tests/loop_adapter_test.cpp measures it every run and its stated tolerance accounts for it
         * by name. */
        std::vector<float> es((size_t) Q * (size_t) hc);
        std::vector<uint16_t> ws(es.size()), wm(es.size());   /* BF16: they are a `mul`'s `b` */
        for (int q = 0; q < Q; ++q) {
            const float* gp = gs_pass + (int64_t) p_slot[q] * hc;
            const float* gr = gs_rem + (int64_t) rem_slot[q] * hc;
            const float* up = gm_pass + (int64_t) p_slot[q] * hc;
            const float* ur = gm_rem + (int64_t) rem_slot[q] * hc;
            for (int64_t ch = 0; ch < hc; ++ch) {
                const float gs = std::tanh(gs_base[ch] + gp[ch] + gr[ch]);
                es[(size_t)(q * hc + ch)] = gm_base[ch] + up[ch] + ur[ch];
                ws[(size_t)(q * hc + ch)] = rad_f32_to_bf16(gs * norm_s[ch]);
                wm[(size_t)(q * hc + ch)] = rad_f32_to_bf16(1.0f - gs);
            }
        }
        PackedFactor f1 = new_factor("loop.entry_scale", RAD_F32, {(int64_t) Q, hc});
        std::memcpy(f1.bytes.data(), es.data(), f1.bytes.size());
        out->push_back(std::move(f1));
        PackedFactor f2 = new_factor("loop.ws_gs", RAD_BF16, {(int64_t) Q, hc});
        std::memcpy(f2.bytes.data(), ws.data(), f2.bytes.size());
        out->push_back(std::move(f2));
        PackedFactor f3 = new_factor("loop.wa_1mgs", RAD_BF16, {(int64_t) Q, hc});
        std::memcpy(f3.bytes.data(), wm.data(), f3.bytes.size());
        out->push_back(std::move(f3));
    }

    /* ------------------------------------------------- the cross-pass mixers (§2.3)
     * One norm per core step, and the same gain-into-the-columns fold as the entry -- the weight read
     * raw, for the reason at the head of this table -- so the plugin runs `rmsnorm_p(m_prev)` once per
     * pass for all 16 steps. `dk1` carries `1 + dkappa_eff`
     * because the hyper-connection reads it as a multiplier on the residual and a `+1` at issue is a
     * pass over 16 x Q x 10240 floats. That `1 +` is the legitimate kind and is not touched by the
     * rule above: the reference's own mixer line is `out = x + dk_eff*x + g_eff*delta`, i.e.
     * `(1 + dk_eff) * x + g_eff * delta` (`layers.py:228-234`, `loop_adapter.cu:490-499`), so the
     * increment is the reference's arithmetic, not a reading of a stored gamma -- and `delta_kappa`
     * and `gamma` are both measured centred at zero (+0.001702 and +0.000002), which is what a tensor
     * the `1 +` belongs to looks like. The three norm weights, at 0.99, are what it does not.
     * The two gates differ in dtype on purpose and it is the arch,
     * not taste: `dk1` is a `mul`'s `b` operand beside BF16 activations and a `mul` row takes one
     * dtype for all three operands (libr4d/r4d_model_bf16.hip:2423), so it is BF16; `gamma_eff` rides
     * `lora_expand`'s `scale`, which that row reads as float (libr4d/r4d_lora_bf16.hip:900), so it
     * stays F32 and a gate keeps its full precision. */
    if (Q > 0) {
        std::vector<uint16_t> ma((size_t) core_len * (size_t) mix_r * (size_t) hc);
        std::vector<uint16_t> mb((size_t) core_len * (size_t) hc * (size_t) mix_r);
        std::vector<float> gm((size_t) core_len * (size_t) Q * (size_t) hc);
        std::vector<uint16_t> dk(gm.size());              /* BF16, for the reason above */
        for (int i = 0; i < core_len; ++i) {
            const std::string p = "core_steps." + std::to_string(i) + ".mixer.";
            const LoopTensor *ma_t = nullptr, *mb_t = nullptr;
            const float* mix_a = need(p + "mix_a", "the cross-pass mixer fold needs it", &ma_t);
            if (!mix_a) return rc;
            if (!shape_is(ma_t, {mix_r, hc})) return rc;
            const float* mix_b = need(p + "mix_b", "the cross-pass mixer fold needs it", &mb_t);
            if (!mix_b) return rc;
            if (!shape_is(mb_t, {hc, mix_r})) return rc;
            const float* nw = need(p + "norm.weight", "the mixer normalises its input with it", nullptr);
            if (!nw) return rc;
            const float* dk0 = need(p + "delta_kappa", "the residual gate fold needs it", nullptr);
            if (!dk0) return rc;
            const float* dkp = need(p + "dkappa_pass", "the residual gate fold needs it", nullptr);
            if (!dkp) return rc;
            const float* dkr = need(p + "dkappa_rem", "the residual gate fold needs it", nullptr);
            if (!dkr) return rc;
            const float* g0 = need(p + "gamma", "the output gate fold needs it", nullptr);
            if (!g0) return rc;
            const float* gp = need(p + "gamma_pass", "the output gate fold needs it", nullptr);
            if (!gp) return rc;
            const float* gr = need(p + "gamma_rem", "the output gate fold needs it", nullptr);
            if (!gr) return rc;
            /* The naming trap: the gate deltas are `dkappa_pass`/`dkappa_rem` next to a base named
             * `delta_kappa`, and both reference implementations skip the whole fold when one of the
             * three is missing. Reading `delta_kappa_pass` is the mistake; it is not in the file. */
            for (const char* n : {"dkappa_pass", "dkappa_rem", "gamma_pass", "gamma_rem"}) {
                const LoopTensor* t = find(p + n);
                if (!slots_fit(t) || !shape_is(t, {cond, hc})) return rc;
            }

            for (int64_t row = 0; row < mix_r; ++row)
                for (int64_t j = 0; j < hc; ++j)
                    ma[(size_t)(i * mix_r * hc + row * hc + j)] =
                        rad_f32_to_bf16(mix_a[row * hc + j] * nw[j]);
            for (int64_t j = 0; j < hc * mix_r; ++j)
                mb[(size_t)(i * hc * mix_r + j)] = rad_f32_to_bf16(mix_b[j]);
            for (int q = 0; q < Q; ++q) {
                const float* bpp = dkp + (int64_t) p_slot[q] * hc;
                const float* brr = dkr + (int64_t) rem_slot[q] * hc;
                const float* gpp = gp + (int64_t) p_slot[q] * hc;
                const float* grr = gr + (int64_t) rem_slot[q] * hc;
                for (int64_t ch = 0; ch < hc; ++ch) {
                    const int64_t at = (int64_t) i * Q * hc + (int64_t) q * hc + ch;
                    gm[at] = g0[ch] + gpp[ch] + grr[ch];
                    dk[at] = rad_f32_to_bf16(1.0f + dk0[ch] + bpp[ch] + brr[ch]);
                }
            }
        }
        PackedFactor f1 = new_factor("loop.mix_a", RAD_BF16, {(int64_t) core_len, mix_r, hc});
        std::memcpy(f1.bytes.data(), ma.data(), f1.bytes.size());
        out->push_back(std::move(f1));
        PackedFactor f2 = new_factor("loop.mix_b", RAD_BF16, {(int64_t) core_len, hc, mix_r});
        std::memcpy(f2.bytes.data(), mb.data(), f2.bytes.size());
        out->push_back(std::move(f2));
        PackedFactor f3 = new_factor("loop.gamma_scale", RAD_F32, {(int64_t) core_len, (int64_t) Q, hc});
        std::memcpy(f3.bytes.data(), gm.data(), f3.bytes.size());
        out->push_back(std::move(f3));
        PackedFactor f4 = new_factor("loop.dk1", RAD_BF16, {(int64_t) core_len, (int64_t) Q, hc});
        std::memcpy(f4.bytes.data(), dk.data(), f4.bytes.size());
        out->push_back(std::move(f4));
    }

    /* -------------------------------------------------------------- the LoRA sites */
    auto collect = [&](int idx, bool core, std::vector<PackSite>* sites) -> bool {
        /* The core's leaves sit under `layer.`; the coda's sit straight off the group (§2.7). */
        const std::string p = core ? "core_steps." + std::to_string(idx) + ".layer."
                                   : "coda." + std::to_string(idx) + ".";
        for (const char* t : kSiteOrder) {
            PackSite s;
            s.target = t;
            s.a_name = p + s.target + ".lora_a";
            s.b_name = p + s.target + ".lora_b";
            const LoopTensor* a_t = find(s.a_name);
            if (!a_t) continue;      /* this group does not train this target; no site, no bytes */
            const LoopTensor* b_t = nullptr;
            s.a = need(s.a_name, "the site walk found lora_a for it", &a_t);
            if (!s.a) return false;
            s.b = need(s.b_name, "a site with a lora_a is a whole LoRA and needs its lora_b", &b_t);
            if (!s.b) return false;
            if (a_t->shape.size() != 2 || b_t->shape.size() != 2) {
                rc = pack_fail(err, RAD_E_SHAPE, s.a_name,
                               fmt("is %s against a lora_b of %s; a LoRA pair is [rank, K] and [N, rank]",
                                   shape_str(a_t->shape).c_str(), shape_str(b_t->shape).c_str()));
                return false;
            }
            s.r = a_t->shape[0];
            const int64_t want = s.target == "mlp.gate" ? c.router_lora_rank : c.lora_rank;
            if (s.r != want || b_t->shape[1] != want) {
                rc = pack_fail(err, RAD_E_SHAPE, s.a_name,
                               fmt("carries %lld rank channels against a lora_b of %s; %s says %lld",
                                   (long long) s.r, shape_str(b_t->shape).c_str(),
                                   s.target == "mlp.gate" ? "router_lora_rank" : "lora_rank",
                                   (long long) want));
                return false;
            }
            s.K = a_t->shape[1];
            s.N = b_t->shape[0];
            if (s.K < 1 || s.N < 1) {
                rc = pack_fail(err, RAD_E_SHAPE, s.a_name,
                               fmt("is %s against a lora_b of %s; both extents have to be positive",
                                   shape_str(a_t->shape).c_str(), shape_str(b_t->shape).c_str()));
                return false;
            }
            if (rotates_lora_a(s.target) && s.K % kRotateWidth != 0) {
                rc = pack_fail(err, RAD_E_UNSUPPORTED, s.a_name,
                               fmt("has %lld columns; a rotated factor is folded in blocks of %lld",
                                   (long long) s.K, (long long) kRotateWidth));
                return false;
            }
            if (core) {
                const LoopTensor* pd_t = nullptr;
                const LoopTensor* rd_t = nullptr;
                s.pd_name = p + s.target + ".pass_delta";
                s.rd_name = p + s.target + ".rem_delta";
                s.pd = need(s.pd_name, "a core site's gate needs its pass delta", &pd_t);
                if (!s.pd) return false;
                s.rd = need(s.rd_name, "a core site's gate needs its remaining-pass delta", &rd_t);
                if (!s.rd) return false;
                if (!slots_fit(pd_t) || !shape_is(pd_t, {cond, s.r})) return false;
                if (!slots_fit(rd_t) || !shape_is(rd_t, {cond, s.r})) return false;
            }
            sites->push_back(std::move(s));
        }
        return true;
    };

    std::vector<PackSite> core_sites, coda_sites;
    if (Q > 0) {
        for (int i = 0; i < core_len; ++i)
            if (!collect(i, true, &core_sites)) return rc;
        if (core_sites.empty())
            return fail(err, RAD_E_FORMAT,
                        fmt("loop pack: no core step from 0 to %d carries a %s.lora_a, so the core_* "
                            "family has nothing to pack", core_len - 1, kSiteOrder[0]));
    }
    for (int j = 0; j < n_coda_; ++j)
        if (!collect(j, false, &coda_sites)) return rc;

    /* One declaration carries one stride, and that is as true of the rank dimension as of the column
     * one: `pool3` reads a factor operand as [sites][rank][pitch] (libr4d/r4d_lora_bf16.hip:749-753,
     * used for `lora_a` at :854) and anything else dense. A family whose sites disagree on rank is
     * therefore not one operand, and no padding fixes that -- the smaller site would read rows that
     * do not exist. The published checkpoint has `lora_rank` and `router_lora_rank` both at 16, so
     * this never fires on it; it fires on a sidecar that splits them. */
    auto one_rank = [&](const std::vector<PackSite>& sites, const char* what) -> bool {
        for (const PackSite& s : sites) {
            if (s.r == sites[0].r) continue;
            rc = pack_fail(err, RAD_E_SHAPE, s.a_name,
                           fmt("carries %lld rank channels where %s's first site carries %lld; the "
                               "family is one rank-3 operand and one declaration carries one stride",
                               (long long) s.r, what, (long long) sites[0].r));
            return false;
        }
        return true;
    };
    if (!one_rank(core_sites, "loop.core_a")) return rc;
    if (!one_rank(coda_sites, "loop.coda_a")) return rc;

    /* `loop.<core|coda>_a`: every site's A factor at a common row pitch, in site order, as
     * [sites][rank][pitch]. Pitched because a K-split site -- `self_attn.o_proj`,
     * `linear_attn.out_proj`, `mlp.shared_expert.down_proj` -- is read as [rank, k_len] at row pitch
     * K_site with a column offset, and `RadOperand::cols` narrows the last dimension while keeping
     * the declared width as the pitch (abi/rad_runtime.h:895-896, applied by
     * core/runtime/issue.cpp:34-40). One declaration carries one stride, so the widest site decides
     * for the family: `pitch` is the largest K here, and site `s` starts at `s * rank * pitch`.
     * Rotation is still over the full, unsharded K -- the fold runs on the host, before any shard
     * exists, and one H128 block must not straddle two ranks -- except `mlp.gate`, which is rounded
     * only. The columns [K_i, pitch) are never read; they are zeros because the vector is
     * value-initialised, which keeps the pack deterministic run to run and a byte-level comparison
     * meaningful, and costs one memset. */
    auto emit_a = [&](const std::vector<PackSite>& sites, const std::string& name) {
        if (sites.empty()) return;                 /* nothing to declare, so nothing to emit */
        const int64_t rank = sites[0].r;
        int64_t pitch = 0;
        for (const PackSite& s : sites) if (s.K > pitch) pitch = s.K;
        const int64_t per_site = rank * pitch;
        std::vector<uint16_t> v((size_t) (per_site * (int64_t) sites.size()), 0);
        for (size_t si = 0; si < sites.size(); ++si) {
            const PackSite& s = sites[si];
            uint16_t* base = v.data() + (int64_t) si * per_site;
            if (rotates_lora_a(s.target)) {
                StTensor row;                      /* a view over the catalogue's F32 bytes */
                row.dtype = RAD_F32;
                row.shape = {s.K};
                row.bytes = (uint64_t)(s.K * 4);
                row.data = (const uint8_t*) s.a;
                for (int64_t j = 0; j < s.r; ++j)
                    lora::pack_fwht128_row(base + j * pitch, row, j * s.K, s.K);
            } else {
                for (int64_t j = 0; j < s.r; ++j)
                    for (int64_t c = 0; c < s.K; ++c)
                        base[j * pitch + c] = rad_f32_to_bf16(s.a[j * s.K + c]);
            }
        }
        PackedFactor f = new_factor(name, RAD_BF16, {(int64_t) sites.size(), rank, pitch});
        std::memcpy(f.bytes.data(), v.data(), v.size() * 2);
        out->push_back(std::move(f));
    };

    /* `loop.<core|coda>_b`: pass-major, then site-major, then row-major within a site. With a
     * uniform N the byte offset of site s of slot q is (q * n_sites + s) * N * r * 2; the real
     * checkpoint's N varies by target, so the stride is the per-pass block and the intra-block
     * offset is the running sum of the preceding sites' N * r. */
    auto emit_b = [&](const std::vector<PackSite>& sites, const std::string& name, int passes,
                      bool gated) {
        int64_t per_pass = 0;
        for (const PackSite& s : sites) per_pass += s.N * s.r;
        std::vector<uint16_t> v((size_t)(per_pass * (passes > 0 ? passes : 1)));
        for (int q = 0; q < (passes > 0 ? passes : 1); ++q) {
            int64_t at = (int64_t) q * per_pass;
            for (const PackSite& s : sites) {
                std::vector<float> gate((size_t) s.r, 1.0f);
                if (gated) {
                    for (int64_t j = 0; j < s.r; ++j)
                        gate[(size_t) j] = 1.0f + s.pd[(int64_t) p_slot[q] * s.r + j]
                                              + s.rd[(int64_t) rem_slot[q] * s.r + j];
                }
                for (int64_t i = 0; i < s.N * s.r; ++i)
                    v[(size_t)(at + i)] = rad_f32_to_bf16(s.b[i] * gate[(size_t)(i % s.r)]);
                at += s.N * s.r;
            }
        }
        PackedFactor f = gated && passes > 1
                             ? new_factor(name, RAD_BF16, {(int64_t) passes, per_pass})
                             : new_factor(name, RAD_BF16, {per_pass});
        std::memcpy(f.bytes.data(), v.data(), v.size() * 2);
        out->push_back(std::move(f));
    };

    /* One `alpha / rank` per output row: 32/16 is 2.0, exact in binary, and shared by every pass. */
    auto emit_scale = [&](const std::vector<PackSite>& sites, const std::string& name) {
        int64_t rows = 0;
        for (const PackSite& s : sites) rows += s.N;
        std::vector<float> v((size_t) rows);
        int64_t at = 0;
        for (const PackSite& s : sites) {
            const float sc = (float) (c.lora_alpha / (double) s.r);
            for (int64_t i = 0; i < s.N; ++i) v[(size_t)(at + i)] = sc;
            at += s.N;
        }
        PackedFactor f = new_factor(name, RAD_F32, {rows});
        std::memcpy(f.bytes.data(), v.data(), v.size() * 4);
        out->push_back(std::move(f));
    };

    if (!core_sites.empty()) {
        emit_a(core_sites, "loop.core_a");
        emit_b(core_sites, "loop.core_b", Q, true);
        emit_scale(core_sites, "loop.core_scale");
    }
    /* The coda is packed at every T, 1 included: its LoRAs run on pass 0, so at T=1 they are the
     * only thing an adapter changes at all (design §2.4). No pass axis, and no gate to fold. */
    if (!coda_sites.empty()) {
        emit_a(coda_sites, "loop.coda_a");
        emit_b(coda_sites, "loop.coda_b", 1, false);
        emit_scale(coda_sites, "loop.coda_scale");
    }
    rollback.ok = true;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the two-way check */

int loop_slot_constant(const std::string& name) {
    static const std::string kPrefix = "loop.slot.";
    if (!name.starts_with(kPrefix)) return -1;
    const size_t n = name.size() - kPrefix.size();
    if (n == 0 || n > 6) return -1;                 /* no digits, or not a row count worth having */
    if (name.find('.', kPrefix.size()) != std::string::npos) return -1;
    int v = 0;
    for (size_t i = 0; i < n; ++i) {
        const char ch = name[kPrefix.size() + i];
        if (ch < '0' || ch > '9') return -1;
        v = v * 10 + (ch - '0');
    }
    return v;
}

std::string loop_buffer_key(const std::string& declared_name) {
    if (declared_name.starts_with("loop.")) return declared_name;
    const size_t at = declared_name.rfind(".loop.");
    return at == std::string::npos ? declared_name : declared_name.substr(at + 1);
}

int check_pack_against_declared(const std::vector<Adapter::PackedFactor>& packed,
                                const std::vector<DeclaredFactor>& declared, std::string* err) {
    std::vector<std::string> no_buffer, no_factor, wrong_size, wrong_dtype;
    int code = RAD_OK;

    for (const DeclaredFactor& d : declared) {
        const std::string key = loop_buffer_key(d.name);
        if (!key.starts_with("loop.")) continue;    /* not this contract's business */
        const Adapter::PackedFactor* f = nullptr;
        for (const Adapter::PackedFactor& p : packed)
            if (p.name == key) { f = &p; break; }
        if (!f) {
            const int slot = loop_slot_constant(key);
            if (slot < 0) { no_factor.push_back(d.name); continue; }
            /* The one declared buffer with no source tensor: the upload fills the declared extent
             * with the constant, so it is satisfied here and only needs to be an I32 array. */
            if (d.dtype != RAD_I32) {
                wrong_dtype.push_back(fmt("%s is filled with the constant %d and so has to be declared "
                                          "I32; it is declared %s", d.name.c_str(), slot,
                                          rad_dtype_name((uint32_t) d.dtype)));
                if (!code) code = RAD_E_DTYPE;
            } else if (d.bytes < 0 || d.bytes % 4 != 0) {
                wrong_size.push_back(fmt("%s is %lld bytes, which is not a whole number of I32 elements",
                                         d.name.c_str(), (long long) d.bytes));
                if (!code) code = RAD_E_SHAPE;
            }
            continue;
        }
        if (f->bytes.size() != (size_t) d.bytes) {
            wrong_size.push_back(fmt("%s declares %lld bytes and the adapter packs %zu", d.name.c_str(),
                                     (long long) d.bytes, f->bytes.size()));
            if (!code) code = RAD_E_SHAPE;
        }
        if (f->dtype != d.dtype) {
            wrong_dtype.push_back(fmt("%s is declared %s and the adapter packs it as %s", d.name.c_str(),
                                      rad_dtype_name((uint32_t) d.dtype),
                                      rad_dtype_name((uint32_t) f->dtype)));
            if (!code) code = RAD_E_DTYPE;
        }
    }
    for (const Adapter::PackedFactor& p : packed) {
        bool found = false;
        for (const DeclaredFactor& d : declared)
            if (loop_buffer_key(d.name) == p.name) { found = true; break; }
        if (!found) no_buffer.push_back(p.name);
    }

    if (no_buffer.empty() && no_factor.empty() && wrong_size.empty() && wrong_dtype.empty())
        return RAD_OK;
    if (!code) code = RAD_E_UNSUPPORTED;

    /* One sentence naming every offender, so a single launch tells whoever wrote the other half all
     * of what is wrong with it. */
    std::string m = "the looped adapter and the declared buffers do not agree: ";
    auto list = [](const std::vector<std::string>& v) {
        std::string s;
        for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + v[i];
        return s;
    };
    std::vector<std::string> parts;
    if (!no_buffer.empty())
        parts.push_back(fmt("%d packed factor(s) no declared buffer carries (%s)", (int) no_buffer.size(),
                            list(no_buffer).c_str()));
    if (!no_factor.empty())
        parts.push_back(fmt("%d declared loop buffer(s) no packed factor carries (%s); every one is "
                            "either a folded factor or a loop.slot.<N> constant",
                            (int) no_factor.size(), list(no_factor).c_str()));
    for (const std::string& s : wrong_size) parts.push_back(s);
    for (const std::string& s : wrong_dtype) parts.push_back(s);
    for (size_t i = 0; i < parts.size(); ++i) m += (i ? "; " : "") + parts[i];
    return fail(err, code, m);
}

bool is_known_prefix(const std::string& name) {
    for (const char* p : kPrefixes)
        if (name.starts_with(p)) return true;
    return false;
}

}  /* namespace loop */
}  /* namespace rad */
