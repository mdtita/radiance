/* loop_adapter.cpp -- see loop_adapter.h. Pure host code: nothing here reaches a device, and
 * nothing here logs. A load that goes wrong answers through `err`, naming the file and the key or
 * tensor, so a unit test can drive it with no GPU and no log, and so the warnings that are the
 * caller's to make once -- the served-depth mismatch, the DFlash bridges -- stay the caller's.
 */
#include "loop_adapter.h"

#include "../format/safetensors.h"
#include "util/json.h"

#include <algorithm>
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

bool is_known_prefix(const std::string& name) {
    for (const char* p : kPrefixes)
        if (name.starts_with(p)) return true;
    return false;
}

}  /* namespace loop */
}  /* namespace rad */
