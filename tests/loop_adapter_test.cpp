/* loop_adapter_test.cpp -- core/loop/loop_adapter.h: the Looped-Qwen3.8-Flash-Next adapter.
 *
 * Host only, no device, no model: `Adapter::load` reads two files and fills a catalogue, so every
 * case here is a directory of the test's own making plus one call. The contract tested is the one
 * written in loop_adapter.h, whose whole value is that it refuses: a missing `rem_delta`, an F16
 * tensor or a `mode` the fold cannot express must stop the run, because both reference
 * implementations skip the affected fold instead and produce weights that are silently wrong.
 *
 * The fixtures are synthesised from the checkpoint's own grammar, which build/looped-ref/grammar.txt
 * records verbatim (863 tensors, all F32, the four families, the per-step gate leaves, and the
 * sidecar as published). This file rebuilds that name/shape table from its template, and case 13
 * checks the table against the published file when the machine has it -- so the positive fixture is
 * the real grammar rather than an approximation of it.
 *
 * Two things make the fixtures cheap:
 *   - the data region is a hole. The header is written, then the file is ftruncate'd to its full
 *     extent, so every tensor reads back as zeros and the file costs its header in blocks. Nothing
 *     in the contract looks at values, so a fully valid 863-tensor fixture is ~100 KB on disk.
 *   - a negative fixture carries only the workspace family and one complete core step. The loader
 *     refuses bad grammar, bad dtype, a partial gate family and a bad sidecar value before it asks
 *     whether all 16 core steps are present, so an incomplete fixture still refuses for the reason
 *     under test -- and says which tensor it refused.
 *
 * Fixtures live in radtest::make_tmp_dir(), inside the harness's own directory, which rad_test.h
 * removes when the binary passes and keeps (printing its path) when it fails. Nothing here creates
 * a path the harness does not already clean, on any exit path.
 *
 * Case 13 is the published checkpoint itself. It is machine state, not an artifact this build
 * makes, so it is gated with SKIP the way rad_test.h prescribes: $RAD_LOOP_ADAPTER_REF, else
 * /tmp/looped-adapter-ref. The numbers it pins (854 loaded, 9 skipped, 12 GDN + 4 QSA steps) are
 * the ones the checkpoint was measured at.
 */
#include "rad_test.h"

#include "loop/loop_adapter.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

using namespace rad;

namespace {

/* ------------------------------------------------------------------ the checkpoint's grammar */
/* Everything the published sidecar states that a shape is derived from. */
constexpr int kMaxPasses = 8;              /* the conditioning extent is max_passes - 1 = 7 */
constexpr int kCond = kMaxPasses - 1;
constexpr int kLoraRank = 16;
constexpr int kMixerRank = 128;            /* == entry_rank */
constexpr int64_t kHc = 10240;             /* the mixer/workspace width: mix_a, gamma, g_*, entry_b */
constexpr int64_t kHidden = 2560;

bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

/* One LoRA'd module: its lora_a / lora_b extents, exactly as the checkpoint spells them. */
struct Leaf {
    const char* leaf;
    int64_t a0, a1, b0, b1;
};

const Leaf kGdn[] = {                      /* the gated-delta-net (linear_attn) steps */
    { "linear_attn.in_proj_a",   kLoraRank, kHidden,   48,      kLoraRank },
    { "linear_attn.in_proj_b",   kLoraRank, kHidden,   48,      kLoraRank },
    { "linear_attn.in_proj_qkv", kLoraRank, kHidden,   kHc,     kLoraRank },
    { "linear_attn.in_proj_z",   kLoraRank, kHidden,   6144,    kLoraRank },
    { "linear_attn.out_proj",    kLoraRank, 6144,      kHidden, kLoraRank },
};
const Leaf kQsa[] = {                      /* the sparse-attention (self_attn) steps */
    { "self_attn.q_proj",        kLoraRank, kHidden,   12288,   kLoraRank },
    { "self_attn.k_proj",        kLoraRank, kHidden,   512,     kLoraRank },
    { "self_attn.v_proj",        kLoraRank, kHidden,   512,     kLoraRank },
    { "self_attn.o_proj",        kLoraRank, 6144,      kHidden, kLoraRank },
};
const Leaf kMlp[] = {
    { "mlp.gate",                    kLoraRank, kHidden, 512,     kLoraRank },
    { "mlp.shared_expert.down_proj", kLoraRank, 640,     kHidden, kLoraRank },
    { "mlp.shared_expert.gate_proj", kLoraRank, kHidden, 640,     kLoraRank },
    { "mlp.shared_expert.up_proj",   kLoraRank, kHidden, 640,     kLoraRank },
};

/* Steps 3, 7, 11 and 15 of the real core are the self_attn ones, and the coda mirrors them at 3
 * and 7. */
bool is_qsa_group(int i) { return i % 4 == 3; }

struct Spec {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype = "F32";
};

Spec sp(std::string name, std::vector<int64_t> shape, const char* dtype = "F32") {
    return Spec{ std::move(name), std::move(shape), dtype };
}

/* The LoRA'd leaves of one core step or coda group. A core step carries the per-pass gate pair
 * (`pass_delta`, `rem_delta`); a coda group never does. A core step's leaves hang under `layer.`
 * while a coda group's do not -- the checkpoint's own spelling. */
void add_leaves(std::vector<Spec>* v, const std::string& prefix, bool qsa, bool core) {
    std::vector<Leaf> leaves(qsa ? std::begin(kQsa) : std::begin(kGdn),
                             qsa ? std::end(kQsa) : std::end(kGdn));
    leaves.insert(leaves.end(), std::begin(kMlp), std::end(kMlp));
    const std::string mid = core ? prefix + "layer." : prefix;
    for (const Leaf& l : leaves) {
        const std::string base = mid + l.leaf;
        v->push_back(sp(base + ".lora_a", { l.a0, l.a1 }));
        v->push_back(sp(base + ".lora_b", { l.b0, l.b1 }));
        if (!core) continue;
        v->push_back(sp(base + ".pass_delta", { kCond, kLoraRank }));
        v->push_back(sp(base + ".rem_delta",  { kCond, kLoraRank }));
    }
}

void add_mixer(std::vector<Spec>* v, const std::string& prefix) {
    const std::string m = prefix + "mixer.";
    v->push_back(sp(m + "delta_kappa", { kHc }));
    v->push_back(sp(m + "dkappa_pass", { kCond, kHc }));
    v->push_back(sp(m + "dkappa_rem",  { kCond, kHc }));
    v->push_back(sp(m + "gamma",       { kHc }));
    v->push_back(sp(m + "gamma_pass",  { kCond, kHc }));
    v->push_back(sp(m + "gamma_rem",   { kCond, kHc }));
    v->push_back(sp(m + "mix_a",       { kMixerRank, kHc }));
    v->push_back(sp(m + "mix_b",       { kHc, kMixerRank }));
    v->push_back(sp(m + "norm.weight", { kHc }));
}

void add_workspace(std::vector<Spec>* v) {
    const std::string p = "workspace_entry.";
    v->push_back(sp(p + "entry_a", { kMixerRank, 2 * kHc }));
    v->push_back(sp(p + "entry_b", { kHc, kMixerRank }));
    for (const char* g : { "g_mix", "g_state" }) {
        v->push_back(sp(p + g + "_base", { kHc }));
        v->push_back(sp(p + g + "_pass", { kCond, kHc }));
        v->push_back(sp(p + g + "_rem",  { kCond, kHc }));
    }
    v->push_back(sp(p + "norm_a.weight", { kHc }));
    v->push_back(sp(p + "norm_s.weight", { kHc }));
}

/* The nine the loader is told to leave out (Q-4): known, never loaded, reported in skipped(). */
void add_dflash(std::vector<Spec>* v) {
    for (int layer : { 25, 35, 45 }) {
        const std::string p = "dflash_bridges.layer_" + std::to_string(layer) + ".";
        v->push_back(sp(p + "norm.weight", { kHidden }));
        v->push_back(sp(p + "proj_a", { 64, kHidden }));
        v->push_back(sp(p + "proj_b", { kHidden, 64 }));
    }
}

void add_core_step(std::vector<Spec>* v, int i) {
    const std::string p = "core_steps." + std::to_string(i) + ".";
    add_leaves(v, p, is_qsa_group(i), /*core=*/true);
    add_mixer(v, p);
}

void add_coda_group(std::vector<Spec>* v, int j) {
    add_leaves(v, "coda." + std::to_string(j) + ".", is_qsa_group(j), /*core=*/false);
}

/* The published grammar: 16 core steps (45 tensors each, 41 on a self_attn step), 8 coda groups,
 * the workspace entry and the nine dflash bridges -- 863 tensors, as grammar.txt counts them. */
std::vector<Spec> full_grammar() {
    std::vector<Spec> v;
    add_workspace(&v);
    for (int i = 0; i < 16; ++i) add_core_step(&v, i);
    for (int j = 0; j < 8; ++j) add_coda_group(&v, j);
    add_dflash(&v);
    return v;
}

/* What every negative fixture carries besides the tensor it breaks: the workspace family and one
 * complete core step. Both families are whole, so a refusal names the mutated tensor. */
std::vector<Spec> anchor_grammar() {
    std::vector<Spec> v;
    add_workspace(&v);
    add_core_step(&v, 0);
    return v;
}

/* ------------------------------------------------------------------ the sidecar */
using Kv = std::vector<std::pair<std::string, std::string>>;

/* `loop_config` as published: the checkpoint's keys, order and values, from grammar.txt's verbatim
 * copy. The whole content sits under `loop_config` apart from the version, arch and step stamps. */
Kv sidecar_defaults() {
    return {
        { "core_start", "16" },                 { "core_end", "32" },
        { "num_passes", "4" },                  { "mode", "\"gated_workspace\"" },
        { "mixer_rank", "128" },                { "entry_rank", "128" },
        { "lora_rank", "16" },                  { "lora_alpha", "32.0" },
        { "lora_targets", "\"routing_and_out\"" },
        { "lora_moe_router", "true" },          { "router_lora_rank", "16" },
        { "coda_lora_rank", "16" },             { "coda_lora_layers", "8" },
        { "per_pass_conditioning", "true" },    { "fp32_lora_eval", "false" },
        { "enable_dflash_bridges", "true" },    { "dflash_tap_layers", "[5,15,25,35,45]" },
        { "deep_supervision", "true" },         { "grad_checkpoint", "true" },
        { "max_passes", "8" },                  { "t_max", "null" },
        { "loop_cd_omega", "0.0" },             { "loop_cd_ref", "\"prev\"" },
        { "loop_cd_rms_match", "true" },        { "loop_cd_thinking", "true" },
    };
}

std::string sidecar_render(Kv kv) {
    std::string s = "{\"version\":3,\"arch\":\"qwen4_exp\",\"loop_config\":{";
    bool first = true;
    for (const auto& e : kv) {
        if (e.second.empty()) continue;                    /* a key the case removed */
        if (!first) s += ",";
        first = false;
        s += "\"" + e.first + "\":" + e.second;
    }
    s += "},\"step\":200,\"stage\":\"flash_stage2_rlvr\"}";
    return s;
}

/* The published sidecar with one key's literal replaced. */
std::string sidecar_json(std::initializer_list<std::pair<std::string, std::string>> over) {
    Kv kv = sidecar_defaults();
    for (const auto& o : over) {
        bool found = false;
        for (auto& e : kv) if (e.first == o.first) { e.second = o.second; found = true; }
        if (!found) kv.push_back(o);
    }
    return sidecar_render(std::move(kv));
}

/* The published sidecar with one key absent, which is a different reading from a key set to null. */
std::string sidecar_without(const std::string& key) {
    Kv kv = sidecar_defaults();
    kv.erase(std::remove_if(kv.begin(), kv.end(),
                            [&](const std::pair<std::string, std::string>& e) {
                                return e.first == key;
                            }),
             kv.end());
    return sidecar_render(std::move(kv));
}

/* ------------------------------------------------------------------ the fixture builder */
/* The interface every case uses:

       Fixture fx = make_fixture(anchors, sidecar_json({{ "mode", "\"plain\"" }}));
       loop::Adapter ad;  std::string err;
       const int rc = ad.load(fx.dir, 4, &err);        // 4 is cli_passes

   make_fixture(specs, sidecar_text) creates a fresh directory "<stem>.XXXXXX" under the harness's
   temp directory (radtest::make_tmp_dir, so the harness owns its lifetime), sorts `specs` by name,
   and writes

     <dir>/ckpt_final.json         exactly `sidecar_text`, byte for byte
     <dir>/ckpt_final.safetensors  8-byte little-endian header length, that JSON header, then the
                                   tensors concatenated in the same sorted order

   A header entry is {"dtype":<dt>,"shape":[...],"data_offsets":[lo,hi]}, with offsets sized in that
   dtype's element width so a non-F32 fixture is well formed and fails on its dtype rather than on
   a short file. The header's length is a multiple of 8, with the padding inserted inside the JSON
   so the stored span and the JSON text are the same bytes and nothing about alignment is left to
   interpretation. The data region is a hole: the file is ftruncate'd to 8 + header + data, so it
   has its full extent and reads back as zeros at the cost of its header.

   The returned Fixture keeps the sorted specs and the header length, which the digest case needs in
   order to hash the same two files without going through the loader.
*/
struct Fixture {
    std::string dir;              /* pass this to Adapter::load */
    std::string st_path;          /* <dir>/ckpt_final.safetensors */
    std::string json_path;        /* <dir>/ckpt_final.json */
    std::vector<Spec> specs;      /* the header's tensors, sorted by name */
    uint64_t header_len = 0;
    uint64_t data_bytes = 0;
};

size_t elem_bytes(const std::string& dtype) {
    if (dtype == "F32") return 4;
    if (dtype == "F16" || dtype == "BF16") return 2;
    throw std::runtime_error("the fixture writer does not know dtype " + dtype);
}

uint64_t spec_bytes(const Spec& s) {
    uint64_t n = elem_bytes(s.dtype);
    for (int64_t d : s.shape) n *= (uint64_t) d;
    return n;
}

Fixture make_fixture(std::vector<Spec> specs, const std::string& sidecar) {
    Fixture fx;
    fx.dir = radtest::make_tmp_dir("adapter");
    fx.st_path = fx.dir + "/ckpt_final.safetensors";
    fx.json_path = fx.dir + "/ckpt_final.json";

    std::sort(specs.begin(), specs.end(),
              [](const Spec& a, const Spec& b) { return a.name < b.name; });
    fx.specs = specs;

    std::string hdr = "{";
    for (size_t i = 0; i < specs.size(); ++i) {
        const Spec& s = specs[i];
        if (i) hdr += ",";
        hdr += "\"" + s.name + "\":{\"dtype\":\"" + s.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < s.shape.size(); ++k) {
            if (k) hdr += ",";
            hdr += std::to_string(s.shape[k]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(fx.data_bytes) + "," +
               std::to_string(fx.data_bytes + spec_bytes(s)) + "]}";
        fx.data_bytes += spec_bytes(s);
    }
    hdr += "}";
    while (hdr.size() % 8) hdr.insert(hdr.end() - 1, 1, ' ');   /* pad inside the JSON, see above */
    fx.header_len = hdr.size();

    FILE* f = std::fopen(fx.st_path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + fx.st_path + ": " + std::strerror(errno));
    const uint64_t hl = hdr.size();
    bool ok = std::fwrite(&hl, 1, 8, f) == 8 &&
              std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
    const long total = (long) (8 + hl + fx.data_bytes);
    if (ok && (std::fflush(f) != 0 || ftruncate(fileno(f), (off_t) total) != 0)) ok = false;
    if (std::fclose(f) != 0 || !ok)
        throw std::runtime_error("cannot write " + fx.st_path + ": " + std::strerror(errno));

    write_file(fx.json_path, sidecar);
    return fx;
}

/* Nothing in it refused, with the published sidecar. */
Fixture valid_fixture() { return make_fixture(full_grammar(), sidecar_json({})); }

/* ------------------------------------------------------------------ spec editing */
const Spec* spec_of(const std::vector<Spec>& v, const std::string& name) {
    for (const Spec& s : v) if (s.name == name) return &s;
    throw std::runtime_error("the fixture has no tensor " + name);
}

Spec* find_spec(std::vector<Spec>* v, const std::string& name) {
    for (Spec& s : *v) if (s.name == name) return &s;
    throw std::runtime_error("the fixture has no tensor " + name);
}

void set_shape(std::vector<Spec>* v, const std::string& name, std::vector<int64_t> shape) {
    find_spec(v, name)->shape = std::move(shape);
}

void set_dtype(std::vector<Spec>* v, const std::string& name, const std::string& dtype) {
    find_spec(v, name)->dtype = dtype;
}

void drop_spec(std::vector<Spec>* v, const std::string& name) {
    Spec* s = find_spec(v, name);
    v->erase(v->begin() + (s - v->data()));
}

std::vector<std::string> names_of(const std::vector<Spec>& v) {
    std::vector<std::string> n;
    for (const Spec& s : v) n.push_back(s.name);
    return n;
}

size_t count_prefix(const std::vector<std::string>& names, const char* prefix) {
    size_t n = 0;
    for (const std::string& s : names) if (starts_with(s, prefix)) ++n;
    return n;
}

std::vector<std::string> names_of_specs_with_prefix(const std::vector<Spec>& v, const char* prefix) {
    std::vector<std::string> out;
    for (const Spec& s : v) if (starts_with(s.name, prefix)) out.push_back(s.name);
    return out;
}

/* ------------------------------------------------------------------ assertions */
/* A needle list for CHECK_REFUSED, spelled as a call so that the commas in it stay inside one
 * macro argument -- the preprocessor does not treat a brace as nesting. */
std::vector<std::string> says(std::initializer_list<std::string> v) {
    return std::vector<std::string>(v);
}

/* A refusal, stated as the claim it checks: the load failed, and its message names what it refused.
 * The loader's own text is printed on a miss, because "which tensor did it blame" is the whole
 * question in these cases. */
#define CHECK_REFUSED(rc, err, needles, claim)                                               \
    do {                                                                                     \
        const int _rc = (rc);                                                                \
        ++::radtest::checks();                                                               \
        if (_rc >= 0)                                                                        \
            ::radtest::fail(__FILE__, __LINE__,                                              \
                std::string("expected a refusal for ") + (claim) + ", but load() returned " + \
                std::to_string(_rc) + " with err \"" + (err) + "\"");                         \
        for (const std::string& _n : std::vector<std::string>(needles)) {                     \
            ++::radtest::checks();                                                           \
            if (!has((err), _n))                                                   \
                ::radtest::fail(__FILE__, __LINE__,                                          \
                    std::string("the refusal for ") + (claim) + " does not name \"" + _n +    \
                    "\"; the loader said: \"" + (err) + "\"");                                \
        }                                                                                    \
    } while (0)

/* And the other half: a fixture that must load. The case leaves, because every later check in it
 * reads a catalogue that was never filled. */
#define REQUIRE_LOADED(rc_, err_, claim)                                                     \
    do {                                                                                     \
        const int _rc = (rc_);                                                               \
        ++::radtest::checks();                                                               \
        if (_rc != RAD_OK) {                                                                 \
            ::radtest::fail(__FILE__, __LINE__,                                              \
                std::string("load() refused a fixture that must load (") + (claim) + "): " +  \
                rad_strerror(_rc) + " -- " + (err_));                                        \
            return;                                                                          \
        }                                                                                    \
    } while (0)

/* is_known_prefix with the reading that failed spelled out. */
#define CHECK_PREFIX(name, want, claim)                                                      \
    do {                                                                                     \
        ++::radtest::checks();                                                               \
        const bool _got = loop::is_known_prefix(name);                                       \
        if (_got != (want))                                                                  \
            ::radtest::fail(__FILE__, __LINE__,                                              \
                std::string("is_known_prefix(\"") + (name) + "\") said " +                   \
                (_got ? "true" : "false") + ", expected " + ((want) ? "true" : "false") +     \
                " (" + (claim) + ")");                                                       \
    } while (0)

/* Loads one fixture and keeps only what the refusal cases assert, so the check itself happens at
 * the case's own line. `key` names a sidecar key to change, or nullptr to change nothing. */
std::pair<int, std::string> try_load(const std::vector<Spec>& specs, int cli_passes,
                                     const char* key, const std::string& value) {
    const std::string sidecar = key ? sidecar_json({ { key, value } }) : sidecar_json({});
    const Fixture fx = make_fixture(specs, sidecar);
    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, cli_passes, &err);
    return { rc, err };
}

/* One sidecar key refused, at the published depth. The fixture is the small anchor: the sidecar is
 * what decides the shapes, so it is read before the catalogue is walked, and the anchor keeps the
 * only thing wrong with the file the key under test. */
void sidecar_refuses(const char* key, const std::string& value, const char* claim,
                     const char* file, int line) {
    const std::pair<int, std::string> r = try_load(anchor_grammar(), 4, key, value);
    ++::radtest::checks();
    if (r.first >= 0)
        ::radtest::fail(file, line, std::string("expected a refusal for ") + claim +
                                        ", but load() returned " + std::to_string(r.first) +
                                        " with err \"" + r.second + "\"");
    for (const std::string& n : { std::string(key), value }) {
        ++::radtest::checks();
        if (!has(r.second, n))
            ::radtest::fail(file, line, std::string("the refusal for ") + claim +
                                            " does not name \"" + n + "\"; the loader said: \"" +
                                            r.second + "\"");
    }
}

#define CHECK_SIDECAR_REFUSED(key, value, claim) \
    sidecar_refuses(key, value, claim, __FILE__, __LINE__)

/* ------------------------------------------------------------------ an independent digest */
/* The test's own FNV-1a-64, so that case 12 compares against a second implementation and not
 * against a restatement of the loader's. Deliberate duplication: this digest salts the prefix-cache
 * key later, so it has to be pinned by something that did not compute it. */
uint64_t fnv1a(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
constexpr uint64_t kFnvBasis = 14695981039346656037ull;   /* 0xcbf29ce484222325, the FNV-1a basis */
/* The offset basis as core/cvec.cpp and core/engine_probe.cpp spell it, one digit short of the one
 * core/engine.cpp uses. The digest must be pinned by something independent of the loader, but it is
 * written in this repository, so the basis this house already uses is a reading too. */
constexpr uint64_t kFnvBasisRepo = 1469598103934665603ull;

/* loop_adapter.h's order: the sidecar text, the safetensors header bytes, then every tensor in
 * name-sorted order with its name and its shape dimensions. Two details are not stated: how a
 * dimension becomes bytes, and which of the two bases above starts the hash. Both readings of both
 * are computed and any one matching is enough -- a digest that matches none of the four is not this
 * byte stream at all, which is the failure worth catching. */
uint64_t expected_digest(const std::string& sidecar, const std::string& header,
                         const std::vector<Spec>& sorted, bool dims_as_text, uint64_t basis) {
    uint64_t h = fnv1a(basis, sidecar.data(), sidecar.size());
    h = fnv1a(h, header.data(), header.size());
    for (const Spec& s : sorted) {
        h = fnv1a(h, s.name.data(), s.name.size());
        for (int64_t d : s.shape) {
            if (dims_as_text) {
                const std::string t = std::to_string((long long) d);
                h = fnv1a(h, t.data(), t.size());
            } else {
                h = fnv1a(h, &d, sizeof d);
            }
        }
    }
    return h;
}

std::string hex64(uint64_t v) {
    char b[32];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) v);
    return b;
}

/* The bytes a fixture's safetensors header occupies: [8, 8 + length). */
std::string safetensors_header(const Fixture& fx) {
    const std::string all = read_file(fx.st_path);
    if (all.size() < 8 + fx.header_len)
        throw std::runtime_error(fx.st_path + " is shorter than the header length it states");
    uint64_t stated = 0;
    std::memcpy(&stated, all.data(), 8);
    if (stated != fx.header_len)
        throw std::runtime_error(fx.st_path + " states a header of " + std::to_string(stated) +
                                 " bytes; the writer wrote " + std::to_string(fx.header_len));
    return all.substr(8, fx.header_len);
}

bool is_file(const std::string& p) { return std::filesystem::is_regular_file(p); }

}  /* namespace */

/* ================================================================== 1. the name grammar */

TEST(unknown_tensor_prefix_is_refused_naming_the_tensor) {
    /* A name in no family. Both spellings are ones a converter produces: a trunk name left in the
     * adapter, and the singular `core_step.` for `core_steps.`. Neither may be skipped quietly --
     * an adapter missing its mixer weights still runs and is simply wrong. */
    const std::vector<std::pair<std::string, std::string>> unknown = {
        { "transformer.layers.16.mlp.gate.weight", "a trunk tensor name that is no family's" },
        { "core_step.0.mixer.gamma", "a tensor name one character off a known one" },
    };
    for (const auto& u : unknown) {
        std::vector<Spec> specs = anchor_grammar();
        specs.push_back(sp(u.first, { kLoraRank, kLoraRank }));
        const Fixture fx = make_fixture(specs, sidecar_json({}));

        loop::Adapter ad;
        std::string err;
        const int rc = ad.load(fx.dir, 4, &err);
        CHECK_REFUSED(rc, err, says({ u.first }), u.second.c_str());
    }
}

TEST(is_known_prefix_agrees_with_the_loader_on_representative_names) {
    /* One name from each family the loader maps. `dflash_bridges.` is included because it is a
     * family the loader knows and declines (Q-4), not one it refuses: a name in skipped() has to
     * have been recognised in order to land there. */
    CHECK_PREFIX("workspace_entry.entry_a", true, "the workspace family");
    CHECK_PREFIX("workspace_entry.norm_s.weight", true, "a nested workspace leaf");
    CHECK_PREFIX("core_steps.0.layer.linear_attn.in_proj_a.pass_delta", true,
                 "a core step's gate delta");
    CHECK_PREFIX("core_steps.15.layer.self_attn.q_proj.lora_b", true, "a self_attn core step");
    CHECK_PREFIX("core_steps.15.mixer.dkappa_pass", true, "a core step's mixer");
    CHECK_PREFIX("coda.0.linear_attn.in_proj_qkv.lora_a", true, "a coda group");
    CHECK_PREFIX("coda.7.self_attn.q_proj.lora_b", true, "a coda group's self_attn leaf");
    CHECK_PREFIX("dflash_bridges.layer_45.proj_b", true,
                 "a dflash bridge: known, and skipped rather than refused");

    /* And names outside all four. */
    CHECK_PREFIX("core_step.0.mixer.gamma", false, "the singular of a known prefix");
    CHECK_PREFIX("workspace_entryx.entry_a", false, "a known prefix with a suffix glued on");
    CHECK_PREFIX("model.layers.16.mlp.gate.weight", false, "a trunk tensor");
    CHECK_PREFIX("lm_head.weight", false, "the LM head");
    CHECK_PREFIX("", false, "the empty name");
}

/* ================================================================== 2. dtype */

TEST(non_f32_dtype_is_refused_naming_the_tensor_and_its_dtype) {
    /* "everything in the published checkpoint is F32" (loop_adapter.h), and the fold's conditioning
     * is F32 arithmetic: an F16 factor is a different checkpoint, not a rounding. */
    for (const char* dt : { "F16", "BF16" }) {
        std::vector<Spec> specs = anchor_grammar();
        const std::string name = "core_steps.0.layer.linear_attn.in_proj_a.lora_a";
        set_dtype(&specs, name, dt);
        const Fixture fx = make_fixture(specs, sidecar_json({}));

        loop::Adapter ad;
        std::string err;
        const int rc = ad.load(fx.dir, 4, &err);
        CHECK_REFUSED(rc, err, says({ name, dt }), "a tensor stored as a dtype other than F32");
    }
}

/* ================================================================== 3. shape */

TEST(shape_contradicting_the_table_is_refused) {
    /* entry_a is [entry_rank, 2 * hc_dim]. [128, 4096] is a workspace entry for a different model:
     * read anyway it would write 4096-wide rows into a 20480-wide workspace. */
    std::vector<Spec> specs = anchor_grammar();
    const std::string wide = "workspace_entry.entry_a";
    set_shape(&specs, wide, { 128, 4096 });
    Fixture fx = make_fixture(specs, sidecar_json({}));

    loop::Adapter ad;
    std::string err;
    int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ wide }), "a workspace entry whose extent contradicts entry_rank");

    /* The cheap one: an lora_b with 64 rows where the checkpoint has 48 (the value/head split). */
    std::vector<Spec> s2 = anchor_grammar();
    const std::string b = "core_steps.0.layer.linear_attn.in_proj_a.lora_b";
    set_shape(&s2, b, { 64, 16 });
    fx = make_fixture(s2, sidecar_json({}));

    loop::Adapter ad2;
    rc = ad2.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ b }), "a lora_b whose row count contradicts the module it conditions");
}

/* ================================================================== 4. the gate pair */

TEST(pass_delta_without_rem_delta_is_refused) {
    /* This is the guard against the reference implementations' silent skip: layers.py folds
     * dkappa_pass and dkappa_rem together, and both skip the whole fold when one key is missing. A
     * half pair here is not "that delta is zero", it is a fold that will not happen. */
    std::vector<Spec> specs = anchor_grammar();
    const std::string leaf = "core_steps.0.layer.linear_attn.in_proj_a";
    const std::string gone = leaf + ".rem_delta";
    REQUIRE_EQ(names_of_specs_with_prefix(specs, (leaf + ".").c_str()).size(), (size_t) 4);
    drop_spec(&specs, gone);
    REQUIRE(find_spec(&specs, leaf + ".pass_delta") != nullptr);
    const Fixture fx = make_fixture(specs, sidecar_json({}));

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ gone, "pass_delta" }),
                  "a core step leaf with pass_delta and no rem_delta");
}

TEST(rem_delta_without_pass_delta_is_refused) {
    /* The pair is symmetric: neither half alone conditions anything. */
    std::vector<Spec> specs = anchor_grammar();
    const std::string leaf = "core_steps.0.layer.mlp.gate";
    const std::string gone = leaf + ".pass_delta";
    drop_spec(&specs, gone);
    const Fixture fx = make_fixture(specs, sidecar_json({}));

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ gone, "rem_delta" }),
                  "a core step leaf with rem_delta and no pass_delta");
}

TEST(pass_delta_extent_narrower_than_max_passes_is_refused) {
    /* The conditioning slots are p_idx = p - 1 and rem_idx = T - 1 - p over max_passes - 1 = 7 rows.
     * A pass_delta with 3 rows is a checkpoint trained to a shallower cap: pass 5 would read row 4
     * of a 3-row table, which is a wild read, not a wrong number. */
    std::vector<Spec> specs = anchor_grammar();
    const std::string leaf = "core_steps.0.layer.linear_attn.in_proj_a";
    set_shape(&specs, leaf + ".pass_delta", { 3, 16 });
    const Fixture fx = make_fixture(specs, sidecar_json({}));
    REQUIRE_EQ(spec_of(fx.specs, leaf + ".pass_delta")->shape[0], (int64_t) 3);
    REQUIRE_EQ(spec_of(fx.specs, leaf + ".rem_delta")->shape[0], (int64_t) kCond);

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ leaf + ".pass_delta" }),
                  "a pass_delta of 3 rows where max_passes - 1 says 7");
}

/* ================================================================== 6. the step's attention kind */

TEST(core_step_carrying_both_attention_kinds_is_refused) {
    /* A step is one attention block. Both kinds present means the loader cannot tell which cache
     * the step declares against, and n_core_gdn_steps() + n_core_qsa_steps() would count it twice. */
    std::vector<Spec> specs = anchor_grammar();
    REQUIRE(count_prefix(names_of(specs), "core_steps.0.layer.linear_attn.") != 0);
    REQUIRE_EQ(count_prefix(names_of(specs), "core_steps.0.layer.self_attn."), (size_t) 0);
    for (const Leaf& l : kQsa) {
        const std::string base = "core_steps.0.layer." + std::string(l.leaf);
        specs.push_back(sp(base + ".lora_a", { l.a0, l.a1 }));
        specs.push_back(sp(base + ".lora_b", { l.b0, l.b1 }));
        specs.push_back(sp(base + ".pass_delta", { kCond, kLoraRank }));
        specs.push_back(sp(base + ".rem_delta", { kCond, kLoraRank }));
    }
    REQUIRE_EQ(count_prefix(names_of(specs), "core_steps.0.layer.self_attn."), (size_t) 16);
    const Fixture fx = make_fixture(specs, sidecar_json({}));

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ "core_steps.0.layer.linear_attn.in_proj_a.lora_a",
                                "core_steps.0.layer.self_attn.q_proj.lora_a" }),
                  "one core step carrying linear_attn and self_attn leaves together");
}

TEST(core_step_carrying_neither_attention_kind_is_refused) {
    /* A core step with mlp and mixer only has no attention to mix, so it is not a step of this
     * trunk. Counting it as a GDN step would declare a cache nothing reads. */
    std::vector<Spec> specs = anchor_grammar();
    const std::vector<std::string> gone =
        names_of_specs_with_prefix(specs, "core_steps.0.layer.linear_attn.");
    REQUIRE_EQ(gone.size(), (size_t) 20);                  /* 5 leaves x (a, b, pass, rem) */
    for (const std::string& n : gone) drop_spec(&specs, n);
    REQUIRE_EQ(count_prefix(names_of(specs), "core_steps.0.layer.linear_attn."), (size_t) 0);
    REQUIRE_EQ(count_prefix(names_of(specs), "core_steps.0.layer.self_attn."), (size_t) 0);
    REQUIRE(count_prefix(names_of(specs), "core_steps.0.layer.mlp.") != 0);
    REQUIRE(count_prefix(names_of(specs), "core_steps.0.mixer.") != 0);
    const Fixture fx = make_fixture(specs, sidecar_json({}));

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ "core_steps.0" }),
                  "a core step with neither linear_attn nor self_attn leaves");
}

/* ================================================================== 7. family index range */

TEST(core_step_index_past_the_core_is_refused) {
    /* core_end - core_start is 16, so core_steps.16 is a tensor the fold never reaches: it is not
     * an extra step, it is a checkpoint for a deeper core than this build was written for. */
    std::vector<Spec> specs = anchor_grammar();
    const std::string p = "core_steps.16.";
    add_leaves(&specs, p, /*qsa=*/false, /*core=*/true);
    add_mixer(&specs, p);
    REQUIRE_EQ(count_prefix(names_of(specs), "core_steps.16."), (size_t) 45);
    const Fixture fx = make_fixture(specs, sidecar_json({}));

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ "core_steps.16" }), "a core step index at or past core_len 16");
}

TEST(coda_group_index_past_coda_lora_layers_is_refused) {
    /* coda_lora_layers is 8: layers past it carry nothing, so coda.8 is not "no LoRA", it is a
     * different checkpoint. */
    std::vector<Spec> specs = anchor_grammar();
    add_coda_group(&specs, 8);
    REQUIRE_EQ(count_prefix(names_of(specs), "coda.8."), (size_t) 18);
    const Fixture fx = make_fixture(specs, sidecar_json({}));

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ "coda.8" }), "a coda group at or past coda_lora_layers 8");
}

/* ================================================================== 8. the sidecar */

/* Each of these is the one value that changes what the fold does, so each is a refusal rather than
 * a warning: the loader would otherwise run a loop the checkpoint's training did not have. */

TEST(sidecar_mode_other_than_gated_workspace_is_refused) {
    CHECK_SIDECAR_REFUSED("mode", "\"plain\"", "a mode with no workspace to gate, so no loop to run");
}

TEST(sidecar_lora_targets_other_than_routing_and_out_is_refused) {
    CHECK_SIDECAR_REFUSED("lora_targets", "\"all_linear\"",
                          "LoRA on modules the fused kernels read, which this build cannot condition");
}

TEST(sidecar_per_pass_conditioning_false_is_refused) {
    CHECK_SIDECAR_REFUSED("per_pass_conditioning", "false",
                          "a checkpoint with no per-pass conditioning, whose pass_delta rows are dead");
}

TEST(sidecar_fp32_lora_eval_true_is_refused) {
    CHECK_SIDECAR_REFUSED("fp32_lora_eval", "true",
                          "fp32 LoRA evaluation, which the rank-16 F32 host tables do not reproduce");
}

TEST(sidecar_loop_cd_omega_nonzero_is_refused) {
    /* Nonzero is LoopCD-Hidden: a different conditioning path, not the one the mixers implement. */
    CHECK_SIDECAR_REFUSED("loop_cd_omega", "0.25",
                          "LoopCD-Hidden, which this build does not implement");
}

TEST(sidecar_core_start_other_than_16_is_refused) {
    /* The core is the 16 steps this build's caches and mixer buffers were declared for, and the
     * tensor names are indexed from it, so the loader cannot shift it. */
    CHECK_SIDECAR_REFUSED("core_start", "12", "a core starting below the layer 16 this build assumes");
}

TEST(sidecar_core_end_other_than_32_is_refused) {
    CHECK_SIDECAR_REFUSED("core_end", "30", "a core of other than 16 steps (core_end 32)");
}

TEST(cli_passes_above_max_passes_is_refused) {
    /* --loop-passes decides the served depth; the sidecar never does. Pass 9 of 8 would index
     * conditioning row 8 of a 7-row table. */
    const Fixture fx = make_fixture(anchor_grammar(), sidecar_json({}));
    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, /*cli_passes=*/9, &err);
    CHECK_REFUSED(rc, err, says({ "9", "max_passes" }),
                  "9 passes served from a checkpoint whose max_passes is 8");
}

/* ================================================================== 9. what is on disk */

TEST(missing_sidecar_is_refused_naming_the_path) {
    const Fixture fx = make_fixture(anchor_grammar(), sidecar_json({}));
    REQUIRE_EQ(std::remove(fx.json_path.c_str()), 0);
    REQUIRE(is_file(fx.st_path));

    loop::Adapter ad;
    std::string err;
    int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ "ckpt_final.json", fx.dir }),
                  "a weight file with no sidecar beside it");

    /* The same refusal when the path is the safetensors file itself. */
    loop::Adapter ad2;
    rc = ad2.load(fx.st_path, 4, &err);
    CHECK_REFUSED(rc, err, says({ "ckpt_final.json" }), "the sidecar, addressed by its weight file");
}

TEST(missing_weight_file_is_refused_naming_the_path) {
    const Fixture fx = make_fixture(anchor_grammar(), sidecar_json({}));
    REQUIRE_EQ(std::remove(fx.st_path.c_str()), 0);

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ "ckpt_final.safetensors", fx.dir }),
                  "a sidecar with no weight file beside it");
}

TEST(directory_holding_neither_file_is_refused) {
    const std::string dir = radtest::make_tmp_dir("empty");
    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ dir }), "a directory holding neither ckpt_final.json nor .safetensors");
}

TEST(path_that_does_not_exist_is_refused) {
    const std::string dir = radtest::tmp_path("no-such-adapter-dir");
    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(dir, 4, &err);
    CHECK_REFUSED(rc, err, says({ dir }), "--loop-adapter pointing at nothing");
}

/* ================================================================== 10. t_max */

TEST(t_max_null_is_uncapped) {
    /* Q-3: `null` is uncapped, which is the torch reading (the published CUDA engine mis-reads it
     * and caps at 3). max_slot() is therefore -1, not 1 and not 3. */
    const Fixture fx = make_fixture(full_grammar(), sidecar_json({ { "t_max", "null" } }));
    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    REQUIRE_LOADED(rc, err, "the published grammar with t_max null");
    CHECK_EQ(ad.config().t_max, -1);
    CHECK_EQ(ad.config().max_slot(), -1);
    CHECK_EQ(ad.config().max_passes, kMaxPasses);
}

TEST(t_max_key_absent_is_uncapped) {
    /* Absent is the same reading as null: a cap is something the sidecar states. */
    const Fixture fx = make_fixture(full_grammar(), sidecar_without("t_max"));
    REQUIRE(!has(read_file(fx.json_path), "\"t_max\""));
    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    REQUIRE_LOADED(rc, err, "the published grammar with no t_max key at all");
    CHECK_EQ(ad.config().t_max, -1);
    CHECK_EQ(ad.config().max_slot(), -1);
}

TEST(t_max_four_caps_the_slot_at_two) {
    /* Slots are p_idx = p - 1 with p <= t_max, so t_max 4 reaches slot 2. */
    const Fixture fx = make_fixture(full_grammar(), sidecar_json({ { "t_max", "4" } }));
    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    REQUIRE_LOADED(rc, err, "the published grammar with t_max 4");
    CHECK_EQ(ad.config().t_max, 4);
    CHECK_EQ(ad.config().max_slot(), 2);
}

TEST(max_slot_and_core_len_follow_the_sidecar_arithmetic) {
    /* The header's own arithmetic, pinned without a file: max_slot() is -1 below t_max 2, and
     * core_len() is the window rather than its endpoints. */
    loop::LoopConfig c;
    CHECK_EQ(c.core_len(), 16);                 /* the 16/32 default this build was written for */
    c.t_max = -1; CHECK_EQ(c.max_slot(), -1);
    c.t_max = 0;  CHECK_EQ(c.max_slot(), -1);
    c.t_max = 1;  CHECK_EQ(c.max_slot(), -1);
    c.t_max = 2;  CHECK_EQ(c.max_slot(), 0);
    c.t_max = 4;  CHECK_EQ(c.max_slot(), 2);
    c.t_max = 8;  CHECK_EQ(c.max_slot(), 6);
    c.core_start = 20; c.core_end = 25;
    CHECK_EQ(c.core_len(), 5);
}

/* ================================================================== 11. the skipped nine */

TEST(dflash_bridge_tensors_are_skipped_not_refused) {
    /* Q-4: qwen4exp drafts with the MTP head and neither reference implementation reads these, so
     * the loader warns once and leaves them out. They are the only thing in the published file it
     * does not load: 863 tensors, 854 loaded, 9 in skipped().
     *
     * This one fixture is the full published grammar rather than the small anchor: leaving out a
     * family the loader refuses for incompleteness would test that refusal instead. The core and the
     * coda are whole, so the nine are the only thing left unloaded -- and, because the data is a
     * hole, the whole grammar still costs ~100 KB of disk. */
    const Fixture fx = valid_fixture();
    REQUIRE_EQ(fx.specs.size(), (size_t) 863);
    REQUIRE_EQ(count_prefix(names_of(fx.specs), "dflash_bridges."), (size_t) 9);

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, 4, &err);
    REQUIRE_LOADED(rc, err, "the published grammar, dflash bridges included");

    std::vector<std::string> want = names_of_specs_with_prefix(fx.specs, "dflash_bridges.");
    REQUIRE_EQ(want.size(), (size_t) 9);
    std::sort(want.begin(), want.end());

    const std::vector<std::string> skipped = ad.skipped();
    CHECK_EQ(skipped.size(), (size_t) 9);
    std::vector<std::string> got = skipped;
    std::sort(got.begin(), got.end());
    CHECK(got == want);

    CHECK_EQ(ad.tensor_count(), fx.specs.size() - ad.skipped().size());
    CHECK_EQ(ad.tensor_count(), (size_t) 854);

    /* Skipped is not loaded: neither name resolves, and none of them is in the catalogue. */
    for (const std::string& n : want) {
        CHECK(ad.find(n) == nullptr);
        CHECK(ad.data(n) == nullptr);
    }
}

/* ================================================================== 12. the digest */

TEST(digest_is_stable_and_matches_an_independent_fnv) {
    /* Two things, and the second is the point. The digest salts the prefix-cache key, so it has to
     * be the two files and the catalogue and nothing else -- no path, no timestamp, no read order --
     * and the second load has to read the same answer from the other spelling of `path`.
     *
     * The expected value is computed here, from the two files, with this file's own FNV-1a (see
     * expected_digest): a digest re-derived from the loader's own code would agree with whatever the
     * loader did. */
    const Fixture fx = valid_fixture();
    const std::string sidecar = read_file(fx.json_path);
    const std::string header = safetensors_header(fx);
    REQUIRE(!sidecar.empty());
    REQUIRE_EQ(header.size(), fx.header_len);
    CHECK(has(sidecar, "\"loop_config\""));
    CHECK(has(header, "\"workspace_entry.entry_a\""));

    uint64_t first = 0;
    {
        loop::Adapter ad;
        std::string err;
        REQUIRE_LOADED(ad.load(fx.dir, 4, &err), err, "the published grammar, first load");
        first = ad.digest();
        CHECK(first != 0);
    }

    loop::Adapter again;
    std::string err;
    /* The same two files addressed by the weight file's path: the digest may not depend on how the
     * adapter was named, because two runs that name it differently must share a cache. */
    REQUIRE_LOADED(again.load(fx.st_path, 4, &err), err,
                   "the same two files, addressed by the safetensors path");
    CHECK_EQ(again.digest(), first);
    CHECK(has(again.path(), fx.dir));

    const uint64_t dims_binary = expected_digest(sidecar, header, fx.specs, false, kFnvBasis);
    bool matched = false;
    for (uint64_t basis : { kFnvBasis, kFnvBasisRepo })
        for (bool text : { false, true })
            if (first == expected_digest(sidecar, header, fx.specs, text, basis)) matched = true;
    ++radtest::checks();
    if (!matched)
        radtest::fail(__FILE__, __LINE__,
                      "digest() is not FNV-1a over the sidecar bytes, the safetensors header bytes "
                      "and each tensor's name and shape in name-sorted order: digest " +
                          hex64(first) + ", expected " + hex64(dims_binary) +
                          " (canonical basis, dimensions as their 8 little-endian bytes)");

    /* One byte of either file changes it: the salt is over content, not over a name. The sidecar is
     * one fixture with a different `lora_alpha`; the weights need a fixture whose *header* differs,
     * because a sidecar-only change leaves the header byte-identical and comparing the original
     * sidecar against that header measures nothing. */
    const Fixture other = make_fixture(full_grammar(), sidecar_json({ { "lora_alpha", "16.0" } }));
    CHECK(expected_digest(read_file(other.json_path), safetensors_header(other),
                          other.specs, false, kFnvBasis) != dims_binary);
    std::vector<Spec> reshaped = full_grammar();
    for (Spec& s : reshaped)
        if (s.name == "workspace_entry.entry_a") { s.shape[1] = 2 * kHc + 2; break; }
    const Fixture moved = make_fixture(reshaped, sidecar_json({}));
    CHECK(expected_digest(sidecar, safetensors_header(moved), moved.specs, false, kFnvBasis) !=
          dims_binary);
}

/* ================================================================== the positive catalogue */

TEST(synthesized_grammar_loads_the_catalogue_the_plugin_declares_against) {
    /* The counts n_core_gdn_steps(), n_core_qsa_steps() and n_coda_layers() are derived from the
     * catalogue and not hard-coded, so they are checked here against a fixture whose composition
     * this file chose: 12 gated-delta-net steps, 4 sparse-attention ones, 8 coda groups. */
    const Fixture fx = valid_fixture();
    loop::Adapter ad;
    std::string err;
    REQUIRE_LOADED(ad.load(fx.dir, 4, &err), err, "the published grammar");

    CHECK_EQ(ad.tensor_count(), (size_t) 854);
    CHECK_EQ(ad.tensors().size(), ad.tensor_count());
    CHECK_EQ(ad.n_core_gdn_steps() + ad.n_core_qsa_steps(), 16);
    CHECK_EQ(ad.n_core_gdn_steps(), 12);
    CHECK_EQ(ad.n_core_qsa_steps(), 4);
    CHECK_EQ(ad.n_coda_layers(), 8);

    const loop::LoopConfig& c = ad.config();
    CHECK_EQ(c.core_start, 16);
    CHECK_EQ(c.core_end, 32);
    CHECK_EQ(c.core_len(), 16);
    CHECK_EQ(c.max_passes, 8);
    CHECK_EQ(c.entry_rank, 128);
    CHECK_EQ(c.mixer_rank, 128);
    CHECK_EQ(c.lora_rank, 16);
    CHECK_EQ(c.coda_lora_layers, 8);
    CHECK_NEAR(c.lora_alpha, 32.0, 0.0);
    CHECK_EQ(c.num_passes, 4);              /* served depth: from cli_passes, not the sidecar */
    CHECK_EQ(c.num_passes_json, 4);         /* trained depth: from the sidecar, kept to warn */
    CHECK(c.mode == "gated_workspace");
    CHECK(c.lora_targets == "routing_and_out");
    CHECK(c.per_pass_conditioning);
    CHECK(!c.fp32_lora_eval);
    CHECK_EQ(c.loop_cd_omega, 0.0);
    CHECK_EQ(ad.skipped().size(), (size_t) 9);

    /* A catalogue entry reads back where its header entry says it sits. */
    const std::string name = "workspace_entry.entry_a";
    const loop::LoopTensor* t = ad.find(name);
    REQUIRE(t != nullptr);
    CHECK_EQ(t->name, name);
    REQUIRE_EQ(t->shape.size(), (size_t) 2);
    CHECK_EQ(t->shape[0], (int64_t) 128);
    CHECK_EQ(t->shape[1], (int64_t) 2 * kHc);
    CHECK_EQ(t->bytes, (uint64_t) 128 * (uint64_t) (2 * kHc) * (uint64_t) 4);
    CHECK_EQ(t->numel(), (int64_t) 128 * 2 * kHc);
    CHECK(ad.data(name) != nullptr);
    CHECK(ad.data(name) == reinterpret_cast<const float*>(ad.bytes().data() + t->offset));
    /* A leaf this grammar keeps for the coda only: absent from a core step, and null for it. */
    const std::string absent = "core_steps.0.layer.self_attn.q_proj.lora_a";
    CHECK(ad.find(absent) == nullptr);
    CHECK(ad.data(absent) == nullptr);

    /* A core step of each kind: the gate pair on the attention leaf and on the MLP leaves. */
    const std::string gdn = "core_steps.0.layer.linear_attn.in_proj_qkv.rem_delta";
    const std::string qsa = "core_steps.3.layer.self_attn.o_proj.pass_delta";
    REQUIRE(ad.find(gdn) != nullptr);
    REQUIRE(ad.find(qsa) != nullptr);
    CHECK_EQ(ad.find(gdn)->shape.size(), (size_t) 2);
    CHECK_EQ(ad.find(gdn)->shape[0], (int64_t) kCond);
    CHECK_EQ(ad.find(qsa)->shape[0], (int64_t) kCond);

    /* A coda group carries no conditioning: the fold is per pass and the coda runs once. */
    CHECK_EQ(count_prefix(names_of(fx.specs), "coda.0."), (size_t) 18);
    size_t coda_conditioned = 0;
    for (const loop::LoopTensor& x : ad.tensors())
        if (starts_with(x.name, "coda.") &&
            (has(x.name, ".pass_delta") || has(x.name, ".rem_delta")))
            ++coda_conditioned;
    CHECK_EQ(coda_conditioned, (size_t) 0);
}

TEST(served_passes_come_from_the_command_line) {
    /* num_passes is --loop-passes and num_passes_json is the sidecar's. They are kept apart so a
     * checkpoint served at a depth it was not trained at can be warned about, and so the sidecar
     * cannot move the served depth on its own. */
    const Fixture fx = make_fixture(full_grammar(), sidecar_json({ { "num_passes", "4" } }));
    loop::Adapter ad;
    std::string err;
    REQUIRE_LOADED(ad.load(fx.dir, 2, &err), err, "the published grammar at cli_passes 2");
    CHECK_EQ(ad.config().num_passes, 2);
    CHECK_EQ(ad.config().num_passes_json, 4);
}

/* ================================================================== 13. the published checkpoint */

TEST(real_checkpoint_matches_the_published_catalogue) {
    /* The published checkpoint, when this machine has it. It is machine state rather than an
     * artifact of this build, so it skips rather than fails: the cases above cover the same contract
     * on a synthesised grammar, and the numbers below are what that grammar was copied from. */
    const char* env = std::getenv("RAD_LOOP_ADAPTER_REF");
    const std::string dir = (env && *env) ? env : "/tmp/looped-adapter-ref";
    const std::string js = dir + "/ckpt_final.json";
    const std::string st = dir + "/ckpt_final.safetensors";
    if (!is_file(js) || !is_file(st))
        SKIP("real-checkpoint case skipped: %s holds no readable ckpt_final.json / "
             "ckpt_final.safetensors (set RAD_LOOP_ADAPTER_REF at a directory holding them)",
             dir.c_str());

    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(dir, /*cli_passes=*/4, &err);
    REQUIRE_EQ(rc, RAD_OK);

    CHECK_EQ(ad.tensor_count(), (size_t) 854);
    CHECK_EQ(ad.skipped().size(), (size_t) 9);
    CHECK_EQ(ad.n_core_gdn_steps() + ad.n_core_qsa_steps(), 16);
    CHECK_EQ(ad.n_coda_layers(), 8);

    const loop::LoopConfig& c = ad.config();
    CHECK_EQ(c.core_len(), 16);
    CHECK_EQ(c.max_passes, 8);
    CHECK_EQ(c.t_max, -1);                 /* the sidecar's t_max is null */
    CHECK_EQ(c.max_slot(), -1);
    CHECK_EQ(c.num_passes, 4);
    CHECK_EQ(c.num_passes_json, 4);

    CHECK(ad.data("workspace_entry.entry_a") != nullptr);
    const loop::LoopTensor* pd = ad.find("core_steps.0.layer.linear_attn.in_proj_a.pass_delta");
    REQUIRE(pd != nullptr);
    REQUIRE_EQ(pd->shape.size(), (size_t) 2);
    CHECK_EQ(pd->shape[0], (int64_t) 7);
    CHECK_EQ(pd->shape[1], (int64_t) 16);
    CHECK(ad.digest() != 0);

    /* And the synthesised grammar of the cases above is this file's, so the two catalogues have to
     * agree tensor for tensor. The digest will differ between them, because the published header
     * carries its own byte length and padding -- the name and shape sets may not. */
    std::vector<std::string> mine = names_of(full_grammar());
    std::sort(mine.begin(), mine.end());   /* `theirs` is sorted below; names_of keeps file order */
    std::vector<std::string> theirs;
    for (const loop::LoopTensor& t : ad.tensors()) theirs.push_back(t.name);
    for (const std::string& s : ad.skipped()) theirs.push_back(s);
    std::sort(theirs.begin(), theirs.end());
    CHECK_EQ(theirs.size(), mine.size());
    CHECK(theirs == mine);
}

RAD_TEST_MAIN()
