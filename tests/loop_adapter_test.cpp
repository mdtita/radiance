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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <initializer_list>
#include <map>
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

/* ------------------------------------------------------------------ writing values into a fixture
 *
 * The fold is what Stage 3 adds, and every one of its rules is a statement about a VALUE: which
 * conditioning slot a pass reads, whether a `tanh` was applied, whether a `1` was added. The builder
 * above leaves the data region a hole -- zeros -- which is right for the load cases and useless here,
 * so a fold case pokes its own numbers into the tensors it reads. The offset is recomputed exactly as
 * `make_fixture` computed it (the specs are sorted by name and laid out in that order), and the write
 * lands at 8 + header_len + offset. Nothing is reallocated: a hole is written, not appended to, so a
 * fold fixture costs the same blocks as a load fixture.
 *
 * Every value below is a small binary-exact number -- 1, 0.5, 0.25, 3, 0.0625 -- so a folded BF16
 * result is exact rather than near, and the expectation in a case is a literal the reader can verify
 * by hand. */
std::vector<float> vfill(size_t n, float v) { return std::vector<float>(n, v); }
const Spec* spec_of(const std::vector<Spec>& v, const std::string& name);

/* One tensor filled with `v`, plus `at[i] = value` applied after it. */
void poke(const Fixture& fx, const std::string& name, float v,
          const std::vector<std::pair<size_t, float>>& at = {}) {
    const Spec* s = spec_of(fx.specs, name);
    size_t n = 1;
    for (int64_t d : s->shape) n *= (size_t) d;
    std::vector<float> buf = vfill(n, v);
    for (const auto& kv : at) {
        if (kv.first >= n) throw std::runtime_error(name + ": element " + std::to_string(kv.first) + " is past the tensor");
        buf[kv.first] = kv.second;
    }
    size_t off = 0;
    for (const Spec& t : fx.specs) {
        if (&t == s) break;
        off += spec_bytes(t);
    }
    int fd = ::open(fx.st_path.c_str(), O_WRONLY);
    if (fd < 0) throw std::runtime_error("cannot reopen " + fx.st_path);
    const ssize_t w = ::pwrite(fd, buf.data(), buf.size() * 4, (off_t)(8 + fx.header_len + off));
    ::close(fd);
    if (w != (ssize_t) (buf.size() * 4))
        throw std::runtime_error("cannot write " + name + " into the fixture");
}

/* A conditioning tensor `[slots, w]` whose slot `s` holds `a*s + b` in every column: the way to make
 * "which slot did this pass read" visible in one number. */
const char* kFoldOrder[] = {
    "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
    "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate", "mlp.shared_expert.down_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"
};

/* The (target, K, N) of every packed site, core then coda, in the order the fold concatenates them.
 * A site is kept when the grammar carries its `lora_a`, which is the rule under test: the same walk
 * written twice, once here and once in the folder, is what makes the byte totals a check rather than
 * a restatement. */
struct FoldSite { std::string target, a_name; int64_t K, N; };

std::vector<FoldSite> fold_sites_one(const std::vector<Spec>& v, const std::string& prefix, bool core) {
    std::vector<FoldSite> out;
    for (const char* t : kFoldOrder) {
        const std::string base = prefix + (core ? "layer." : "") + t;
        const Spec* a = nullptr;
        for (const Spec& s : v) if (s.name == base + ".lora_a") { a = &s; break; }
        if (!a) continue;
        for (const Spec& s : v)
            if (s.name == base + ".lora_b")
                out.push_back(FoldSite{ t, base + ".lora_a", a->shape[1], s.shape[0] });
    }
    return out;
}

std::vector<FoldSite> fold_sites(const std::vector<Spec>& v, size_t* n_core) {
    std::vector<FoldSite> out;
    for (int i = 0; i < 16; ++i)
        for (const FoldSite& s : fold_sites_one(v, "core_steps." + std::to_string(i) + ".", true))
            out.push_back(s);
    *n_core = out.size();
    for (int j = 0; j < 8; ++j)
        for (const FoldSite& s : fold_sites_one(v, "coda." + std::to_string(j) + ".", false))
            out.push_back(s);
    return out;
}

/* A positive pattern in every element of a rank-2 factor: never zero, and every value a small
 * integer, so it survives the BF16 round-trip exactly. A fold that forgot the pitch would leave row
 * 1's data inside row 0's padding, and this is what makes that visible. */
void poke_pattern(const Fixture& fx, const std::string& name) {
    const Spec* s = spec_of(fx.specs, name);
    size_t off = 0;
    for (const Spec& t : fx.specs) {
        if (&t == s) break;
        off += spec_bytes(t);
    }
    std::vector<float> buf;
    for (int64_t row = 0; row < s->shape[0]; ++row)
        for (int64_t c = 0; c < s->shape[1]; ++c) buf.push_back(1.0f + (float) ((row * 7 + c) % 13));
    int fd = ::open(fx.st_path.c_str(), O_WRONLY);
    if (fd < 0) throw std::runtime_error("cannot reopen " + fx.st_path);
    const ssize_t w = ::pwrite(fd, buf.data(), buf.size() * 4, (off_t)(8 + fx.header_len + off));
    ::close(fd);
    if (w != (ssize_t) (buf.size() * 4))
        throw std::runtime_error("cannot write " + name + " into the fixture");
}

/* A ramp over BOTH axes: element (slot, channel) = a * slot + b * channel. `poke_ramp` varies only
 * the slot, which cannot show that a per-channel index is being honoured -- every channel reads the
 * same number, so a fold that ignored the channel would pass. Used for the LoRA gates, whose whole
 * point is that the gate is per rank channel. */
void poke_grid(const Fixture& fx, const std::string& name, float a, float b) {
    const Spec* s = spec_of(fx.specs, name);
    size_t off = 0;
    for (const Spec& t : fx.specs) {
        if (&t == s) break;
        off += spec_bytes(t);
    }
    std::vector<float> buf;
    for (int64_t slot = 0; slot < s->shape[0]; ++slot)
        for (int64_t ch = 0; ch < s->shape[1]; ++ch) buf.push_back(a * (float) slot + b * (float) ch);
    int fd = ::open(fx.st_path.c_str(), O_WRONLY);
    if (fd < 0) throw std::runtime_error("cannot reopen " + fx.st_path);
    const ssize_t w = ::pwrite(fd, buf.data(), buf.size() * 4, (off_t)(8 + fx.header_len + off));
    ::close(fd);
    if (w != (ssize_t) (buf.size() * 4))
        throw std::runtime_error("cannot write " + name + " into the fixture");
}

void poke_ramp(const Fixture& fx, const std::string& name, float a, float b) {
    const Spec* s = spec_of(fx.specs, name);
    size_t off = 0;
    for (const Spec& t : fx.specs) {
        if (&t == s) break;
        off += spec_bytes(t);
    }
    std::vector<float> buf;
    for (int64_t slot = 0; slot < s->shape[0]; ++slot)
        for (int64_t c = 0; c < s->shape[1]; ++c) buf.push_back(a * (float) slot + b);
    int fd = ::open(fx.st_path.c_str(), O_WRONLY);
    if (fd < 0) throw std::runtime_error("cannot reopen " + fx.st_path);
    const ssize_t w = ::pwrite(fd, buf.data(), buf.size() * 4, (off_t)(8 + fx.header_len + off));
    ::close(fd);
    if (w != (ssize_t) (buf.size() * 4))
        throw std::runtime_error("cannot write " + name + " into the fixture");
}

/* The fold fixture: the published grammar, with the values the cases below read. */
Fixture fold_fixture() {
    Fixture fx = make_fixture(full_grammar(), sidecar_json({}));
    /* Every `lora_a` first gets the positive pattern, before the handful of factors the cases below
     * read exact values from are overwritten. The reason is the pitch: a packed family is only shown
     * to be padded if its real columns hold something, or a test that the pad is zero passes on a
     * family of zeros. */
    size_t n_walk = 0;
    for (const FoldSite& st : fold_sites(fx.specs, &n_walk)) poke_pattern(fx, st.a_name);
    /* Both workspace gates get the same three terms -- base 0.25, +0.5 per pass slot, +1.0 per
     * remaining-pass slot -- so at four passes the two families are handed the identical numbers
     * 2.25, 1.75 and 1.25 and only the fold's one `tanh` can tell them apart: `loop.entry_scale`
     * holds those sums, `loop.ws_gs` holds 0.5 times their tangents -- the state stream's own norm
     * weight, applied raw -- and `loop.wa_1mgs` their bare complements, because the anchor term of
     * the reference's blend is `(1 - gs_eff) * af` and carries no norm gain at all
     * (core/loop/loop_adapter.cpp, "the entry's blend"). None of 2.25, 1.75 and 1.25 is a
     * representable tanh output, so a stray tanh
     * on the mix side cannot hide as a rounding. */
    poke(fx, "workspace_entry.g_mix_base", 0.25f);
    poke_ramp(fx, "workspace_entry.g_mix_pass", 0.5f, 0.0f);
    poke_ramp(fx, "workspace_entry.g_mix_rem", 1.0f, 0.0f);
    poke(fx, "workspace_entry.g_state_base", 0.25f);
    poke_ramp(fx, "workspace_entry.g_state_pass", 0.5f, 0.0f);
    poke_ramp(fx, "workspace_entry.g_state_rem", 1.0f, 0.0f);
    /* The three norm weights, poked to values that separate the two readings by a wide margin. The
     * published checkpoint holds 0.992091 (`norm_s`), 0.989934 (`norm_a`) and 0.991751 (mixer `norm`)
     * with a standard deviation of about 0.008 -- raw gains, initialised at 1.0 and tuned slightly
     * down, NOT the zero-centred gamma that `wadd` exists for -- so the fold applies them raw. 0.5 and
     * 0.25 are neither: a `1 +` would read 1.5 and 1.25, three times and five times the value, which
     * is why these cases stay sharp if someone is tempted to put it back. The tensors whose means ARE
     * zero (`g_state_base` -0.000292, `g_mix_base` +0.000011, `delta_kappa` +0.001702, `gamma`
     * +0.000002) keep the fold's `1 +` where the reference writes one, and `dk1` below pins it. */
    poke(fx, "workspace_entry.norm_s.weight", 0.5f);
    poke(fx, "workspace_entry.norm_a.weight", 0.25f);
    /* entry_a's two halves take the two gains raw: column 0 is stream `s` (x0.5), column kHc the
     * start of stream `a` (x0.25), and the last element of the tensor is row 127's last `a` column. */
    poke(fx, "workspace_entry.entry_a", 0.0f,
         {{0, 1.0f}, {1, 3.0f}, {(size_t) kHc, 2.0f}, {(size_t) (2 * kHc), -1.0f},
          {(size_t) (128 * 2 * kHc - 1), 0.5f}});
    /* entry_b is the round-trip case: the two BF16 ties, one rounding down to an even mantissa and
     * one up. A fold of the norm gains onto this factor would move both off 1.0. */
    poke(fx, "workspace_entry.entry_b", 0.0f, {{0, 1.00390625f}, {1, 1.01171875f}});

    /* Core step 0's mixer. `delta_kappa` 1.0 with the same two ramps as the gates, so slot (1,1) sums
     * to 2.5 and `dk1` has to come out 3.5 -- the extra 1 is the fold's, and it is the whole
     * difference between the two readings at every slot. `gamma` runs the ramps from 0.5 with nothing
     * added, the mixer's norm of 0.5 gains `mix_a`'s columns by 0.5 -- raw, as the reference's
     * `GroupedStandardRMSNorm` applies it -- and `mix_b` takes neither. */
    poke(fx, "core_steps.0.mixer.delta_kappa", 1.0f);
    poke_ramp(fx, "core_steps.0.mixer.dkappa_pass", 0.5f, 0.0f);
    poke_ramp(fx, "core_steps.0.mixer.dkappa_rem", 1.0f, 0.0f);
    poke(fx, "core_steps.0.mixer.gamma", 0.5f);
    poke_ramp(fx, "core_steps.0.mixer.gamma_pass", 0.5f, 0.0f);
    poke_ramp(fx, "core_steps.0.mixer.gamma_rem", 1.0f, 0.0f);
    poke(fx, "core_steps.0.mixer.norm.weight", 0.5f);
    poke(fx, "core_steps.0.mixer.mix_a", 0.0f, {{0, 2.0f}});
    poke(fx, "core_steps.0.mixer.mix_b", 0.0f, {{0, 2.0f}});

    /* Core step 0's first LoRA'd module. `lora_a`'s first row is e_1, the one input a FWHT row can be
     * checked against without running one: H.e_1 alternates +-1, and the fold divides by 128, so the
     * row has to come out +-0.0078125 in the first 128 columns and zero after. The gate is 2.5 at rank
     * channel 0 of pass slot 1, and 2.5 + 0.1875 per channel, which BF16 holds exactly. */
    poke(fx, "core_steps.0.layer.linear_attn.in_proj_a.lora_a", 0.0f, {{1, 1.0f}});
    poke(fx, "core_steps.0.layer.linear_attn.in_proj_a.lora_b", 1.0f);
    poke_grid(fx, "core_steps.0.layer.linear_attn.in_proj_a.pass_delta", 0.5f, 0.0625f);
    poke_grid(fx, "core_steps.0.layer.linear_attn.in_proj_a.rem_delta", 1.0f, 0.125f);
    /* The MoE router: the same gate arithmetic, and the one `lora_a` the fold must not rotate -- an
     * all-ones row rotated would be 1 in 128 columns and zero in the other 127, so a tensor of
     * 0x3f80 says it went straight through. */
    /* Its last element is a BF16 tie: the unrotated path is a plain downcast, so it has to round to
     * nearest-even like every other write here. */
    poke(fx, "core_steps.0.layer.mlp.gate.lora_a", 1.0f,
         {{(size_t) (kLoraRank * 2560 - 1), 1.01171875f}});
    poke(fx, "core_steps.0.layer.mlp.gate.lora_b", 1.0f);
    poke_grid(fx, "core_steps.0.layer.mlp.gate.pass_delta", 0.5f, 0.0625f);
    poke_grid(fx, "core_steps.0.layer.mlp.gate.rem_delta", 1.0f, 0.125f);
    /* The coda's first module: rotated like the core's, gated by nothing, at every pass count. */
    poke(fx, "coda.0.linear_attn.in_proj_a.lora_a", 0.0f, {{1, 1.0f}});
    poke(fx, "coda.0.linear_attn.in_proj_a.lora_b", 1.0f);
    return fx;
}

/* ------------------------------------------------------------------ packed factors */
using Factor = loop::Adapter::PackedFactor;

const Factor* factor_of(const std::vector<Factor>& f, const std::string& name) {
    for (const Factor& x : f) if (x.name == name) return &x;
    return nullptr;
}
int64_t bytes_of(const std::vector<Factor>& f, const std::string& name) {
    const Factor* x = factor_of(f, name);
    return x ? (int64_t) x->bytes.size() : -1;
}
int64_t total_of(const std::vector<Factor>& f) {
    int64_t n = 0;
    for (const Factor& x : f) n += (int64_t) x.bytes.size();
    return n;
}

/* The published grammar with values in it, loaded at `passes` and folded, once per `passes`: the
 * table is 131 MB at two passes and 209 MB at eight, every case below reads one number out of it, and
 * rebuilding it per case would make the fold the most expensive thing in the suite for no reason. */
const std::vector<Factor>& fold_at(int passes) {
    static std::map<int, std::vector<Factor>> cache;
    const auto it = cache.find(passes);
    if (it != cache.end()) return it->second;
    /* One fixture for every pass count: the file it writes does not depend on --loop-passes, only
     * the load does, so the folds at 1, 2, 4 and 8 share one 281 MB file and one pattern fill. */
    static const Fixture fx = fold_fixture();
    loop::Adapter ad;
    std::string err;
    const int rc = ad.load(fx.dir, passes, &err);
    if (rc != RAD_OK)
        throw std::runtime_error("the fold fixture refused to load at --loop-passes " +
                                 std::to_string(passes) + ": " + err);
    std::vector<Factor> out;
    const int pc = ad.pack(&out, &err);
    if (pc != RAD_OK) throw std::runtime_error("the fold fixture refused to pack: " + err);
    return cache.emplace(passes, std::move(out)).first->second;
}

/* A case cannot read a factor that is not there. */
#define NEED_FACTOR(f_, name_)                                                            \
    do {                                                                                  \
        ++::radtest::checks();                                                             \
        if (factor_of((f_), (name_)) == nullptr) {                                         \
            ::radtest::fail(__FILE__, __LINE__, std::string("pack() emitted no factor named ") + (name_)); \
            return;                                                                       \
        }                                                                                 \
    } while (0)

uint16_t bf16_at(const Factor& f, size_t i) {
    uint16_t v = 0;
    std::memcpy(&v, f.bytes.data() + i * 2, 2);
    return v;
}
/* What the card multiplies by: a BF16 factor's element widened back to float, which is exact. */
float bf16_as_f32(const Factor& f, size_t i) {
    const uint32_t bits = (uint32_t) bf16_at(f, i) << 16;
    float v = 0;
    std::memcpy(&v, &bits, 4);
    return v;
}
float f32_at(const Factor& f, size_t i) {
    float v = 0;
    std::memcpy(&v, f.bytes.data() + i * 4, 4);
    return v;
}

/* The bits a float occupies when it is exactly representable in BF16: every gate, gain and product
 * the cases below poke is a multiple of a negative power of two, so the fold rounds nothing and the
 * expectation is a comparison of bits rather than a tolerance. The two tie cases state their literals
 * by hand instead -- there, what is under test is exactly this rounding. */
uint16_t exact_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

/* Every element of a BF16 factor, or of a slice of one, at the value it should hold. */
bool bf16_all(const Factor& f, size_t from, size_t to, uint16_t v) {
    for (size_t i = from; i < to && i * 2 + 2 <= f.bytes.size(); ++i) if (bf16_at(f, i) != v) return false;
    return true;
}
bool f32_all(const Factor& f, float v) {
    for (size_t i = 0; i * 4 + 4 <= f.bytes.size(); ++i) if (f32_at(f, i) != v) return false;
    return true;
}

/* The fold's own site order, spelled here rather than read from the implementation: a case that used
 * the same list to compute an offset would not notice the implementation reorder it. */
/* The byte totals the fold owes a family of sites. The `a` family is pitched -- every site at the
 * widest K in the family, so n_sites * rank * pitch -- while `b` and the scale run ragged on N,
 * which is never split. All three in the dtype the table writes. */
struct FamilyBytes { int64_t a, b, scale, pitch; };
FamilyBytes family_bytes(const std::vector<FoldSite>& sites, size_t from, size_t to, int passes) {
    int64_t nb = 0, pitch = 0;
    for (size_t i = from; i < to; ++i) {
        nb += sites[i].N;
        if (sites[i].K > pitch) pitch = sites[i].K;
    }
    const int64_t r = kLoraRank;
    const int64_t q = passes > 1 ? passes - 1 : 0;
    const int64_t n = (int64_t) (to - from);
    return FamilyBytes{ n * r * pitch * 2, q * r * nb * 2, nb * 4, pitch };
}

/* ------------------------------------------------------------------ spec editing */
/* The specs are sorted by name before they are written, which is the order `make_fixture` lays the
 * data region out in and so the order `poke` walks to find a tensor's offset. */
const Spec* spec_of(const std::vector<Spec>& v, const std::string& name) {
    for (const Spec& s : v) if (s.name == name) return &s;
    return nullptr;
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

/* ------------------------------------------------------------------ Stage 3: the fold
 *
 * The cases below read one number out of a folded table, so the fixture pokes binary-exact values
 * into the tensors the fold reads and every expectation is a literal computed by hand from the rules
 * in loop_adapter.h -- which conditioning slot a pass reads, where the one `tanh` goes, that a
 * `(1 + w)` lands on the consuming factor rather than on the gate, that the gate multiplies B and not
 * the scale, and that the rotation is decided by target name. Nothing here reimplements the fold:
 * where a check needs a sum, the sum is the three poked terms, not a call to the code under test.
 */

TEST(pack_reads_pass_conditioning_slots_from_both_ends) {
    /* At four passes the three extra passes read conditioning slots (0,2), (1,1) and (2,0). Both gate
     * families were poked with the same three terms, 0.25 + 0.5*p_idx + 1.0*rem_idx, so the two other
     * rules that look plausible give different numbers: reading both deltas from the same end gives
     * 0.25, 1.75, 3.25, and padding from the other end first gives 1.25, 1.75, 2.25. All three agree
     * at the middle slot, which is why the case checks the outer pair. */
    const std::vector<Factor>& f = fold_at(4);
    NEED_FACTOR(f, "loop.entry_scale");
    const Factor* es = factor_of(f, "loop.entry_scale");
    REQUIRE(es != nullptr);
    REQUIRE_EQ(es->dims.size(), (size_t) 2);
    CHECK_EQ(es->dims[0], (int64_t) 3);              /* Q = T - 1: pass 0 is base-only */
    CHECK_EQ(es->dims[1], kHc);
    CHECK_EQ(es->dtype, RAD_F32);
    CHECK_EQ(f32_at(*es, 0), 2.25f);
    CHECK_EQ(f32_at(*es, (size_t) kHc), 1.75f);
    CHECK_EQ(f32_at(*es, 2 * (size_t) kHc), 1.25f);
    /* The last channel of the last slot: a row stride off by anything misses this and still gets the
     * first column of every slot right. */
    CHECK_EQ(f32_at(*es, 3 * (size_t) kHc - 1), 1.25f);
    /* Q, not T: a fourth slot would be a pass reading conditioning that does not exist. */
    CHECK_EQ(es->bytes.size(), (size_t) (3 * kHc * 4));
}

TEST(pack_applies_the_one_tanh_to_the_state_gate_only) {
    /* Same three terms in both families, so the only thing that can separate them is the tanh. The
     * mix gate is the sum as it stands -- 2.25 could not be the output of a tanh -- and the state gate
     * is tanh(2.25) = 0.9780261, scaled by the state stream's own norm weight of 0.5 and entering the
     * blend's second term, while the first term is its bare complement 1 - tanh(2.25). The complement
     * carries no norm weight at all: `na` never appears in the reference's blend -- `af` is the raw
     * anchor and `norm_a` is read only as the second half of `cat`
     * (build/looped-ref/strata/vllm_looped_qwen38/vllm_looped_qwen38/layers.py:156-161, and the CUDA
     * engine's `R_out[idx] = a + gs_eff[j]*(s_hat - a) + gm_eff[j]*delta` at
     * build/looped-ref/strata/engine/src/kernels/cuda/loop_adapter.cu:474-479). */
    const std::vector<Factor>& f = fold_at(4);
    NEED_FACTOR(f, "loop.ws_gs");
    NEED_FACTOR(f, "loop.wa_1mgs");
    const Factor* ws = factor_of(f, "loop.ws_gs");
    const Factor* wm = factor_of(f, "loop.wa_1mgs");
    const Factor* es = factor_of(f, "loop.entry_scale");
    REQUIRE(es != nullptr);
    CHECK_EQ(ws->dims.size(), (size_t) 2);
    CHECK_EQ(ws->dims[0], (int64_t) 3);
    CHECK_EQ(ws->dtype, RAD_BF16);              /* a `mul`'s `b` beside BF16 activations */
    CHECK_EQ(wm->dtype, RAD_BF16);
    CHECK_EQ(es->dtype, RAD_F32);               /* lora_expand's `scale`, read as float */
    CHECK_EQ(f32_at(*es, 0), 2.25f);            /* no tanh, no gain */
    /* Each blend factor is the product rounded once, last, to BF16. The decimal in each comment is
     * the exact F32 product; what the card gets is the nearest BF16 to it, and both are pinned so a
     * second rounding -- or none -- is visible rather than merely a different last digit. */
    CHECK_EQ(bf16_at(*ws, 0), (uint16_t) 0x3efa);   /* tanh(2.25) * 0.5 = 0.48901305 */
    CHECK_EQ(bf16_as_f32(*ws, 0), 0.48828125f);
    CHECK_EQ(bf16_at(*wm, 0), (uint16_t) 0x3cb4);   /* 1 - tanh(2.25) = 0.021973908, no norm weight */
    CHECK_EQ(bf16_as_f32(*wm, 0), 0.02197265625f);
    CHECK_EQ(bf16_at(*ws, (size_t) kHc), (uint16_t) 0x3ef1);   /* tanh(1.75) * 0.5 = 0.47068777 */
    CHECK_EQ(bf16_at(*wm, (size_t) kHc), (uint16_t) 0x3d70);   /* 0.058624446 */
    CHECK_EQ(bf16_at(*ws, 2 * (size_t) kHc), (uint16_t) 0x3ed9);  /* tanh(1.25) * 0.5 = 0.42414182 */
    CHECK_EQ(bf16_at(*wm, 2 * (size_t) kHc), (uint16_t) 0x3e1b);  /* 0.15171638 */
    /* The complement is not `norm_a`'s either: with `norm_a` poked to 0.25 the `(1 + norm_a)` reading
     * would put 0.0274658203125 (0x3ce1) here instead of 0.02197265625, a quarter more, and the
     * `(1 + norm_s)` one would put 1.46875 on the row above. Both wrong readings are pinned by these
     * six literals. */
    CHECK(bf16_at(*wm, 0) != (uint16_t) 0x3ce1);
    /* The blend the two are read as, at channel 0 of slot 0: 0.48828125 + 0.02197265625 is
     * 0.51025390625. Neither factor is a bare gate, and the pair is far from the 1.49621582 the two
     * `(1 + w)` readings produced, so a re-added increment moves this line. */
    CHECK_NEAR(bf16_as_f32(*ws, 0) + bf16_as_f32(*wm, 0), 0.51025390625f, 1e-6f);
}

TEST(pack_folds_the_mixer_gates_and_their_norm) {
    /* Step 0's mixer: `delta_kappa` 1.0 with `dkappa_pass` 0.5 per slot and `dkappa_rem` 1.0 per
     * slot, so slot (1,1) sums to 2.5 and `dk1` has to read 3.5 -- the extra 1 is the fold, and at
     * every one of the three slots it is the difference between the two readings. `gamma` runs the
     * same ramp from 0.5 with no 1 added, and stays F32 because it rides a per-channel F32 scale. */
    const std::vector<Factor>& f = fold_at(4);
    NEED_FACTOR(f, "loop.dk1");
    NEED_FACTOR(f, "loop.gamma_scale");
    const Factor* dk = factor_of(f, "loop.dk1");
    const Factor* gm = factor_of(f, "loop.gamma_scale");
    REQUIRE_EQ(dk->dims.size(), (size_t) 3);
    CHECK_EQ(dk->dims[0], (int64_t) 16);            /* one slice per core step */
    CHECK_EQ(dk->dims[1], (int64_t) 3);             /* and one per extra pass */
    CHECK_EQ(dk->dims[2], kHc);
    CHECK_EQ(dk->dtype, RAD_BF16);                  /* the residual `mul`'s `b` operand */
    CHECK_EQ(gm->dtype, RAD_F32);                   /* lora_expand's scale stays F32 */
    /* Step 0 begins each factor, so offset q * kHc is (step 0, slot q, channel 0). */
    CHECK_EQ(bf16_at(*dk, 0), exact_bf16(4.0f));    /* 1 + (1 + 0 + 2), and exactly representable */
    CHECK_EQ(bf16_at(*dk, (size_t) kHc), exact_bf16(3.5f));   /* 1 + (1 + 0.5 + 1) */
    CHECK_EQ(bf16_at(*dk, 2 * (size_t) kHc), exact_bf16(3.0f)); /* 1 + (1 + 1 + 0) */
    CHECK_EQ(f32_at(*gm, 0), 2.5f);                 /* 0.5 + 0 + 2, no +1 and no tanh */
    CHECK_EQ(f32_at(*gm, (size_t) kHc), 2.0f);      /* 0.5 + 0.5 + 1 */
    CHECK_EQ(f32_at(*gm, 2 * (size_t) kHc), 1.5f);  /* 0.5 + 1 + 0 */
    /* Step 1 was never poked, so its slice -- one Q-stride in -- carries the fold of zeros: gamma 0,
     * and dk1 the lone 1 it always adds. A stride that read slots fastest would land here on step 0's
     * 4.0 / 2.5 instead. */
    const size_t step1 = (size_t) 3 * (size_t) kHc;
    CHECK_EQ(bf16_at(*dk, step1), exact_bf16(1.0f));
    CHECK_EQ(f32_at(*gm, step1), 0.0f);
    /* The mixer's own norm folds into the consuming factor, raw: mix_a's columns gain 0.5 (the norm
     * is a `GroupedStandardRMSNorm` weight, applied as `normed * self.weight` at
     * layers.py:87, constructed as a plain weight at :174 and never restaged by the mixer's own
     * stage_from_ckpt (:201-204) -- no `1 +`, because its published mean is 0.991751,
     * not zero), and mix_b is the low-rank projection out of the mixer and takes nothing. */
    const Factor* ma = factor_of(f, "loop.mix_a");
    const Factor* mb = factor_of(f, "loop.mix_b");
    REQUIRE(ma != nullptr && mb != nullptr);
    CHECK_EQ(ma->dtype, RAD_BF16);
    CHECK_EQ(bf16_at(*ma, 0), exact_bf16(1.0f));    /* 2.0 * 0.5, raw; (1 + 0.5) would be 3.0 */
    CHECK_EQ(bf16_at(*mb, 0), exact_bf16(2.0f));    /* 2.0, unchanged */
    const size_t mix_step1 = (size_t) kMixerRank * (size_t) kHc;
    CHECK_EQ(bf16_at(*ma, mix_step1), (uint16_t) 0);
}

TEST(pack_folds_the_grouped_norm_gains_into_the_entry_factors) {
    /* entry_a is read against the two normalised streams concatenated, so `norm_s` belongs on its
     * first kHc columns and `norm_a` on its second -- a gain on the wrong half is a wrong entry at
     * every token, and entry_b, which is read before the norm, takes neither. Both gains are applied
     * RAW: `GroupedStandardRMSNorm.forward` ends at `normed.reshape(orig_shape) * self.weight`
     * (build/looped-ref/strata/vllm_looped_qwen38/vllm_looped_qwen38/layers.py:83-87), and the CUDA
     * engine's grouped norm is `yr = xr * inv * wr` on the uploaded weight
     * (build/looped-ref/strata/engine/src/kernels/cuda/loop_adapter.cu:361-367). Their published means
     * are 0.992091 and 0.989934, so they are not the zero-centred gamma `wadd` exists for. */
    const std::vector<Factor>& f = fold_at(4);
    NEED_FACTOR(f, "loop.entry_a");
    NEED_FACTOR(f, "loop.entry_b");
    const Factor* ea = factor_of(f, "loop.entry_a");
    const Factor* eb = factor_of(f, "loop.entry_b");
    REQUIRE_EQ(ea->dims.size(), (size_t) 2);
    CHECK_EQ(ea->dims[0], (int64_t) kMixerRank);
    CHECK_EQ(ea->dims[1], (int64_t) (2 * kHc));
    CHECK_EQ(bf16_at(*ea, 0), exact_bf16(0.5f));                     /* 1.0 * 0.5, raw */
    CHECK_EQ(bf16_at(*ea, 1), exact_bf16(1.5f));                     /* 3.0 * 0.5 */
    CHECK_EQ(bf16_at(*ea, (size_t) kHc), exact_bf16(0.5f));          /* 2.0 * 0.25, stream a */
    CHECK_EQ(bf16_at(*ea, (size_t) (2 * kHc)), exact_bf16(-0.5f));   /* row 1, stream s */
    CHECK_EQ(bf16_at(*ea, (size_t) (128 * 2 * kHc - 1)), exact_bf16(0.125f));  /* 0.5 * 0.25 */
    /* The four readings this pins out. `1 + norm_s` would put 1.5 and 4.5 on the first two,
     * `1 + norm_a` 2.5 at kHc; swapping the halves would put 0.25 at 0 and 1.0 at kHc. Every one of
     * those is a different bit pattern, so the case is not satisfied by any of them. */
    CHECK(bf16_at(*ea, 0) != exact_bf16(1.5f) && bf16_at(*ea, (size_t) kHc) != exact_bf16(2.5f));
    /* The two BF16 ties, both of which the fold has to round to nearest-even. 1 + 2^-8 is exactly
     * halfway between 1.0 and 1 + 2^-7 and takes the even mantissa 0x3f80; 1 + 3*2^-8 is halfway
     * between 1 + 2^-7 and 1 + 2^-6 and takes 0x3f82. Truncation, the usual wrong answer, would give
     * 0x3f80 and 0x3f81. */
    CHECK_EQ(bf16_at(*eb, 0), (uint16_t) 0x3f80);
    CHECK_EQ(bf16_at(*eb, 1), (uint16_t) 0x3f82);
    CHECK_EQ(bf16_at(*eb, 2), (uint16_t) 0x0000);                   /* untouched, not 0.5 * something */
}

TEST(pack_rotates_lora_a_by_target_and_not_by_shape) {
    /* The rotation is the trunk's own fwht128: for the unnormalised H, a one-hot row at column 1 comes
     * out as H.e_1 / 128, which alternates +2^-7, -2^-7 for the first 128 columns and is zero for the
     * rest of the row -- the other 19 blocks of that row were zeros and a Hadamard of zeros is zeros.
     * mlp.gate.lora_a is the same [16, 2560] extent as self_attn.q_proj and is the one target the fold
     * must leave alone, because its activation is BF16 and not int8 codes: an all-ones row left alone
     * is 128 columns of 0x3f80, where rotated it would be one 0x3f80 and 127 zeros. */
    const std::vector<Factor>& f = fold_at(4);
    NEED_FACTOR(f, "loop.core_a");
    const Factor* ca = factor_of(f, "loop.core_a");
    CHECK_EQ(ca->dtype, RAD_BF16);
    /* Pitched, rank 3, and site 0 starts at element 0 either way, so the rotation is read at the
     * same place it always was. */
    const size_t pitch = (size_t) ca->dims[2];
    REQUIRE_EQ(ca->dims.size(), (size_t) 3);
    CHECK_EQ(ca->dims[1], kLoraRank);
    bool alternating = true;
    for (size_t i = 0; i < 128; ++i)
        if (bf16_at(*ca, i) != (i % 2 ? (uint16_t) 0xbc00 : (uint16_t) 0x3c00)) alternating = false;
    CHECK(alternating);                             /* +1/128, -1/128, ...: (-1)^popcount(i & 1) */
    /* The rest of row 0 of that row's site: the remaining 2432 real columns were zeros and a
     * Hadamard of zeros is zeros, and then the padding to the pitch. */
    CHECK(bf16_all(*ca, 128, pitch, (uint16_t) 0));
    /* mlp.gate is the sixth site of core step 0 -- the step has no self_attn leaves -- and under the
     * pitch its site block starts at 5 * rank * pitch, not at the running sum of the K before it.
     * Each of its rows is 2560 columns of 0x3f80 and then pitch - 2560 columns of zeros. */
    const size_t router_at = (size_t) (5 * kLoraRank * pitch);
    for (int64_t row = 0; row < kLoraRank; ++row) {
        const size_t at = router_at + (size_t) (row * pitch);
        CHECK(bf16_all(*ca, at, at + 2559, (uint16_t) 0x3f80));
        /* The tie, on the same unrotated path: 1 + 3*2^-8 rounds up to 0x3f82, where truncation
         * would give 0x3f81 and a rotation would give something near zero. */
        CHECK_EQ(bf16_at(*ca, at + 2559), (uint16_t) (row == kLoraRank - 1 ? 0x3f82 : 0x3f80));
        CHECK(bf16_all(*ca, at + 2560, at + pitch, (uint16_t) 0));
    }
    /* And the coda rotates what the core rotates: the same e_1 row, the same alternating first block. */
    const Factor* oa = factor_of(f, "loop.coda_a");
    REQUIRE(oa != nullptr);
    bool coda_rotated = true;
    for (size_t i = 0; i < 128; ++i)
        if (bf16_at(*oa, i) != (i % 2 ? (uint16_t) 0xbc00 : (uint16_t) 0x3c00)) coda_rotated = false;
    CHECK(coda_rotated);
    CHECK(bf16_all(*oa, 128, (size_t) oa->dims[2], (uint16_t) 0));
}

TEST(the_a_families_are_pitched_to_their_widest_site) {
    /* The two `a` families are [sites][rank][pitch] with pitch the widest K in the family, because a
     * K-split site is read at row pitch K_site with a column offset and one declaration carries one
     * stride for the whole family. Two things are under test: the closed form of the total, and that
     * the columns between a site's K and the pitch are zeros the fold wrote -- the fixture put a
     * positive pattern into every `lora_a`, so a fold that laid its rows out at stride K_i instead of
     * the pitch would leave row 1's data inside row 0's padding. The two sites that set the pitch of
     * this checkpoint's families are `linear_attn.out_proj`, in every step and every coda group, and
     * `self_attn.o_proj`, in the sparse-attention ones, both [16, 6144]; the narrowest is
     * `mlp.shared_expert.down_proj` at [16, 640], which takes 5504 zero columns per row. */
    const std::vector<Factor>& f = fold_at(4);
    size_t n_core = 0;
    const std::vector<FoldSite> sites = fold_sites(full_grammar(), &n_core);
    const struct { const char* name; size_t from, to; } fam[2] = {
        { "loop.core_a", 0, n_core }, { "loop.coda_a", n_core, sites.size() },
    };
    for (const auto& g : fam) {
        const Factor* a = factor_of(f, g.name);
        REQUIRE(a != nullptr);
        REQUIRE_EQ(a->dims.size(), (size_t) 3);
        int64_t pitch = 0;
        for (size_t i = g.from; i < g.to; ++i) if (sites[i].K > pitch) pitch = sites[i].K;
        const int64_t n = (int64_t) (g.to - g.from);
        CHECK_EQ(a->dims[0], n);
        CHECK_EQ(a->dims[1], kLoraRank);
        CHECK_EQ(a->dims[2], pitch);
        CHECK_EQ(pitch, (int64_t) 6144);
        CHECK_EQ(a->bytes.size(), (size_t) (n * kLoraRank * pitch * 2));
        size_t over = 0, pad = 0, empty = 0;
        for (size_t i = g.from; i < g.to; ++i) {
            if (sites[i].K > pitch) ++over;                        /* impossible, and fatal if not */
            const size_t base = (i - g.from) * (size_t) (kLoraRank * pitch);
            if (bf16_at(*a, base) == 0) ++empty;                   /* the pattern did not land here */
            for (int64_t row = 0; row < kLoraRank; ++row)
                if (!bf16_all(*a, base + (size_t) (row * pitch + sites[i].K),
                              base + (size_t) ((row + 1) * pitch), (uint16_t) 0)) ++pad;
        }
        CHECK_EQ(over, (size_t) 0);
        CHECK_EQ(empty, (size_t) 0);
        CHECK_EQ(pad, (size_t) 0);
        if (over || pad || empty)
            ::radtest::fail(__FILE__, __LINE__,
                            std::string(g.name) + ": " + std::to_string(over) + " site(s) wider than "
                            "the pitch, " + std::to_string(pad) + " row(s) with a non-zero pad, "
                            + std::to_string(empty) + " site(s) whose data never arrived");
    }
    /* The two closed forms, as literals. */
    CHECK_EQ(bytes_of(f, "loop.core_a"), (int64_t) 27525120);      /* 140 * 16 * 6144 * 2 */
    CHECK_EQ(bytes_of(f, "loop.coda_a"), (int64_t) 13762560);      /*  70 * 16 * 6144 * 2 */
}

TEST(pack_folds_the_lora_gate_into_b_and_keeps_the_scale_at_alpha_over_rank) {
    /* gate = 1 + pass_delta[p_idx] + rem_delta[rem_idx], per rank channel, and it multiplies B. The
     * scale stays alpha / rank = 32 / 16 = 2.0 for every output row of every pass. Folding the gate
     * into the scale instead, which is the same mistake in another place, would leave B at 1.0 and put
     * 6.0 in a scale whose every one of 361600 elements is 2.0. */
    const std::vector<Factor>& f = fold_at(4);
    NEED_FACTOR(f, "loop.core_b");
    NEED_FACTOR(f, "loop.core_scale");
    const Factor* cb = factor_of(f, "loop.core_b");
    const Factor* cs = factor_of(f, "loop.core_scale");
    CHECK_EQ(cs->dtype, RAD_F32);
    CHECK(f32_all(*cs, 2.0f));                      /* every one of 361600 rows */
    REQUIRE_EQ(cb->dims.size(), (size_t) 2);
    CHECK_EQ(cb->dtype, RAD_BF16);
    /* pass_delta (slot, channel) = 0.5*slot + 0.0625*channel and rem_delta = 1.0*slot + 0.125*channel,
     * both written by `poke_grid` so the channels differ, and lora_b is 1.0 everywhere -- so every
     * element here is the gate itself, and every value below is exact in BF16. The channel column is
     * what makes the +1 and +15 assertions below mean something: a gate read at one channel for the
     * whole block would give 2.5 at all three. */
    const size_t per_pass = (size_t) cb->dims[1];
    CHECK_EQ(cb->dims[0], (int64_t) 3);
    CHECK_EQ(cb->bytes.size(), (size_t) (3 * per_pass * 2));
    CHECK_EQ(bf16_at(*cb, 0), exact_bf16(3.0f));                    /* slot (0,2): 1+0+2 */
    CHECK_EQ(bf16_at(*cb, per_pass), exact_bf16(2.5f));             /* slot (1,1): 1+0.5+1 */
    CHECK_EQ(bf16_at(*cb, per_pass + 1), exact_bf16(2.6875f));      /* + 0.1875 per rank channel */
    CHECK_EQ(bf16_at(*cb, per_pass + 15), exact_bf16(5.3125f));
    CHECK_EQ(bf16_at(*cb, 2 * per_pass), exact_bf16(2.0f));         /* slot (2,0): 1+1+0 */
    /* The coda has no pass dim and no gate at all, so its B is its lora_b. */
    const Factor* ob = factor_of(f, "loop.coda_b");
    REQUIRE(ob != nullptr);
    CHECK_EQ(ob->dims.size(), (size_t) 1);
    CHECK_EQ(bf16_at(*ob, 0), exact_bf16(1.0f));
}

TEST(pack_lays_core_b_pass_major_then_site_major) {
    /* The N a site contributes is its lora_b's rows and it varies by target -- 48 for in_proj_a, 10240
     * for in_proj_qkv -- so the intra-pass stride is the running sum of the sites before it, not a
     * per-site block. With one N throughout the two readings coincide, and the last two sites of a
     * step both have N = 640, so their stride is the closed form (640 * 16 * 2 bytes) all the same. */
    const std::vector<Factor>& f = fold_at(4);
    NEED_FACTOR(f, "loop.core_b");
    const Factor* cb = factor_of(f, "loop.core_b");
    size_t n_core = 0;
    const std::vector<FoldSite> sites = fold_sites(full_grammar(), &n_core);
    REQUIRE(n_core > 5);
    int64_t block = 0, before5 = 0, before7 = 0, before8 = 0;
    for (size_t i = 0; i < n_core; ++i) {
        if (i == 5) before5 = block;
        if (i == 7) before7 = block;
        if (i == 8) before8 = block;
        block += sites[i].N * kLoraRank;
    }
    CHECK_EQ(cb->dims[1], block);
    CHECK_EQ(cb->bytes.size(), (size_t) (3 * block * 2));
    /* Site 5 of step 0 is mlp.gate, whose gate at slot (1,1) is 2.5. */
    CHECK_EQ(bf16_at(*cb, (size_t) (block + before5)), exact_bf16(2.5f));
    /* The reading this rules out: a uniform stride of the first site's N puts site 5 at
     * 5 * 48 * 16 elements into the pass, which is inside site 2 -- in_proj_qkv, whose lora_b was
     * never poked. So where the fold puts the router's 2.5, that reading finds a zero, and the two
     * offsets are 300,800 elements apart. */
    CHECK_EQ(bf16_at(*cb, (size_t) (block + 5 * 48 * kLoraRank)), (uint16_t) 0);
    /* gate_proj and up_proj, adjacent and both N = 640. */
    CHECK_EQ(before8 - before7, 640 * (int64_t) kLoraRank);
}

TEST(pack_packs_the_coda_alone_at_one_pass) {
    /* One pass is not the baseline: the coda's LoRAs run on pass 0, so at T=1 they are the only thing
     * an adapter changes. Everything with a pass axis -- the entry, the mixers, the core -- has no
     * slot to be read from and is not emitted at all. */
    Fixture fx = valid_fixture();
    loop::Adapter ad;
    std::string err;
    REQUIRE_EQ(ad.load(fx.dir, 1, &err), RAD_OK);
    std::vector<Factor> out;
    const int rc = ad.pack(&out, &err);
    if (rc != RAD_OK)
        ::radtest::fail(__FILE__, __LINE__,
                        std::string("pack() at one pass refused: ") + rad_strerror(rc) + " -- " + err);
    size_t coda_bytes = 0;
    for (const Factor& x : out) {
        CHECK(x.name != "loop.entry_a" && x.name != "loop.entry_b" && x.name != "loop.entry_scale");
        CHECK(x.name != "loop.ws_gs" && x.name != "loop.wa_1mgs");
        CHECK(x.name != "loop.mix_a" && x.name != "loop.mix_b");
        CHECK(x.name != "loop.gamma_scale" && x.name != "loop.dk1");
        CHECK(x.name != "loop.core_a" && x.name != "loop.core_b" && x.name != "loop.core_scale");
        if (starts_with(x.name, "loop.coda")) coda_bytes += x.bytes.size();
    }
    CHECK_EQ(out.size(), (size_t) 3);              /* coda_a, coda_b, coda_scale and nothing else */
    /* The coda is 70 sites: 6 gated-delta-net groups of 9 leaves and 2 sparse-attention groups of 8. */
    size_t n_core = 0;
    const std::vector<FoldSite> sites = fold_sites(full_grammar(), &n_core);
    const FamilyBytes o = family_bytes(sites, n_core, sites.size(), 2);   /* the coda has one copy */
    CHECK_EQ((int64_t) coda_bytes, o.a + o.b + o.scale);
    CHECK_EQ(coda_bytes, (size_t) 20271360);   /* 13,762,560 pitched a + 5,785,600 b + 723,200 scale */
}

TEST(pack_packs_the_sites_the_grammar_carries_and_its_size_is_their_sum) {
    /* Two passes: the entry, the mixers and the core appear beside the coda, and every factor's size
     * is the site list's arithmetic. */
    const std::vector<Factor>& f = fold_at(2);
    size_t n_core = 0;
    const std::vector<FoldSite> sites = fold_sites(full_grammar(), &n_core);
    /* The published checkpoint's shape table, counted the way the fold walks it: 12 gated-delta-net
     * steps of 9 sites and 4 sparse-attention steps (3, 7, 11, 15) of 8 make 140 core sites, and the
     * coda's 6 + 2 groups make 70. Every one of them carries mlp.gate, whose lora_a is not rotated --
     * rotation is a property of the target, not of whether the site exists. */
    CHECK_EQ(n_core, (size_t) 140);
    CHECK_EQ(sites.size(), (size_t) 210);

    const FamilyBytes c = family_bytes(sites, 0, n_core, 2);
    const FamilyBytes o = family_bytes(sites, n_core, sites.size(), 2);
    CHECK_EQ(bytes_of(f, "loop.core_a"), c.a);
    CHECK_EQ(bytes_of(f, "loop.core_b"), c.b);
    CHECK_EQ(bytes_of(f, "loop.core_scale"), c.scale);
    CHECK_EQ(bytes_of(f, "loop.coda_a"), o.a);
    CHECK_EQ(bytes_of(f, "loop.coda_b"), o.b);
    CHECK_EQ(bytes_of(f, "loop.coda_scale"), o.scale);
    CHECK_EQ(bytes_of(f, "loop.entry_a"), (int64_t) (kMixerRank * 2 * kHc * 2));
    CHECK_EQ(bytes_of(f, "loop.entry_b"), (int64_t) (kHc * kMixerRank * 2));
    CHECK_EQ(bytes_of(f, "loop.entry_scale"), (int64_t) (1 * kHc * 4));   /* F32: a `scale` */
    CHECK_EQ(bytes_of(f, "loop.ws_gs"), (int64_t) (1 * kHc * 2));          /* BF16: a `mul`'s `b` */
    CHECK_EQ(bytes_of(f, "loop.wa_1mgs"), (int64_t) (1 * kHc * 2));
    CHECK_EQ(bytes_of(f, "loop.mix_a"), (int64_t) (16 * kMixerRank * kHc * 2));
    CHECK_EQ(bytes_of(f, "loop.mix_b"), (int64_t) (16 * kHc * kMixerRank * 2));
    CHECK_EQ(bytes_of(f, "loop.gamma_scale"), (int64_t) (16 * 1 * kHc * 4));
    CHECK_EQ(bytes_of(f, "loop.dk1"), (int64_t) (16 * 1 * kHc * 2));
    CHECK_EQ(total_of(f), (int64_t) 153629440);

    /* Everything else about the shape: the `a` families are rank 3 and pitched, the `b` family is
     * [pass][one ragged block], the scales are flat, and four factors are F32 in a table that is
     * otherwise BF16. */
    const Factor* ca = factor_of(f, "loop.core_a");
    REQUIRE(ca != nullptr);
    CHECK_EQ(ca->dims.size(), (size_t) 3);
    const Factor* gm = factor_of(f, "loop.gamma_scale");
    REQUIRE(gm != nullptr);
    REQUIRE_EQ(gm->dims.size(), (size_t) 3);
    CHECK_EQ(gm->dims[1], (int64_t) 1);
    int n_f32 = 0;
    for (const Factor& x : f) if (x.dtype == RAD_F32) ++n_f32;
    CHECK_EQ(n_f32, 4);       /* the four `_scale` names, and nothing else */
}

TEST(every_factor_that_is_not_a_scale_is_bf16) {
    /* The permanent guard, and the one this table needed. The split is the kernel's, not the fold's:
     * a factor the arch issues as a `mul`'s `b` operand beside BF16 activations has to be BF16, and
     * only the four `_scale` names -- `lora_expand`'s `scale`, which that row reads as float -- may
     * be F32. Getting one of these wrong is not a rounding: the row selector declines the kernel and
     * startup stops at every T > 1. The arithmetic still sums exactly either way, which is precisely
     * how the first version of the fold came to pack `ws_gs`, `wa_1mgs` and `dk1` as F32. */
    for (const int t : {1, 2, 4, 8}) {
        const std::vector<Factor>& f = fold_at(t);
        int n_scale = 0;
        for (const Factor& x : f) {
            const bool scale = x.name.ends_with("_scale");
            CHECK_EQ(x.dtype, scale ? RAD_F32 : RAD_BF16);
            if (scale) ++n_scale;
            int64_t n = 1;
            for (int64_t d : x.dims) n *= d;
            /* Every element is two or four bytes and nothing is padded or strided: the upload copies
             * `bytes` straight into the declared extent. */
            CHECK_EQ(x.bytes.size(), (size_t) (n * (scale ? 4 : 2)));
        }
        CHECK_EQ(n_scale, t == 1 ? 1 : 4);   /* at one pass only the coda's scale is packed */
    }
}

/* ------------------------------------------------------------------ the upload's two-way check
 *
 * This is the part of Stage 3 the host can exercise without a card: a function from (the buffers a
 * plugin declared, the factors the adapter packed) to either RAD_OK or the sentence the launch stops
 * on. The fixtures are two small vectors rather than a checkpoint, so every way the two halves can
 * disagree is one case. */

loop::DeclaredFactor decl(std::string n, int dtype, int64_t bytes) {
    loop::DeclaredFactor d;
    d.name = std::move(n);
    d.dtype = dtype;
    d.bytes = bytes;
    return d;
}

Factor fac(std::string n, int dtype, size_t bytes) {
    Factor x;
    x.name = std::move(n);
    x.dtype = dtype;
    x.dims = { (int64_t) bytes };
    x.bytes.assign(bytes, 0);
    return x;
}

TEST(the_packed_table_is_the_table_the_plugin_declares) {
    /* The contract written out as a table, with every number a literal rather than the fold's own
     * arithmetic: the shape the arch plugin declares its `loop.*` buffers at two passes, name, dtype
     * and bytes, checked against `pack()` by the same function `Engine::loop_upload()` stops the
     * launch on. A dtype or an extent that drifts here is a `mul` row declined on the card, and the
     * message names the buffer. `loop.slot.0` is on the declared side only -- the one buffer no
     * tensor carries -- and the check has to accept it. */
    const std::vector<loop::DeclaredFactor> declared = {
        decl("loop.entry_a",    RAD_BF16,   5242880),     /* 128 x 20480 */
        decl("loop.entry_b",    RAD_BF16,   2621440),     /* 10240 x 128 */
        decl("loop.entry_scale", RAD_F32,     40960),     /* 1 x 10240 */
        decl("loop.ws_gs",      RAD_BF16,     20480),
        decl("loop.wa_1mgs",    RAD_BF16,     20480),
        decl("loop.mix_a",      RAD_BF16,  41943040),     /* 16 x 128 x 10240 */
        decl("loop.mix_b",      RAD_BF16,  41943040),
        decl("loop.gamma_scale", RAD_F32,    655360),     /* 16 x 1 x 10240, F32 */
        decl("loop.dk1",        RAD_BF16,    327680),     /* 16 x 1 x 10240, BF16 */
        decl("loop.core_a",     RAD_BF16,  27525120),     /* 140 x 16 x 6144, pitched */
        decl("loop.core_b",     RAD_BF16,  11571200),     /* 1 x 16 x 361600 */
        decl("loop.core_scale", RAD_F32,    1446400),     /* 361600 rows */
        decl("loop.coda_a",     RAD_BF16,  13762560),     /*  70 x 16 x 6144, pitched */
        decl("loop.coda_b",     RAD_BF16,   5785600),     /* 16 x 180800 */
        decl("loop.coda_scale", RAD_F32,     723200),     /* 180800 rows */
        decl("loop.slot.0",     RAD_I32,       4096),     /* constant-filled, not packed */
    };
    const std::vector<Factor>& f = fold_at(2);
    std::string err;
    const int rc = loop::check_pack_against_declared(f, declared, &err);
    if (rc != RAD_OK)
        ::radtest::fail(__FILE__, __LINE__, "the packed table disagrees with the declared one: " + err);
    CHECK_EQ(total_of(f), (int64_t) 153629440);   /* the fifteen factors; the slot table is on top */
    /* And the direction the plugin can get wrong: the same table, same extents, with `dk1` declared
     * F32 -- which is what the fold wrongly packed at first. Same bytes, so only the dtype rule can
     * catch it, and the message has to name the buffer and both dtypes. */
    std::vector<loop::DeclaredFactor> wrong = declared;
    for (loop::DeclaredFactor& d : wrong) if (d.name == "loop.dk1") d.dtype = RAD_F32;
    std::string why;
    CHECK_EQ(loop::check_pack_against_declared(f, wrong, &why), RAD_E_DTYPE);
    CHECK_REFUSED(RAD_E_DTYPE, why, says({"loop.dk1", "bf16", "f32"}),
                  "a declared dtype that is not the one the fold wrote");
}

TEST(pack_and_the_declared_buffers_agree_when_they_say_the_same_thing) {
    const std::vector<Factor> packed = { fac("loop.entry_a", RAD_BF16, 100),
                                        fac("loop.dk1", RAD_BF16, 64),
                                        fac("loop.gamma_scale", RAD_F32, 64) };
    const std::vector<loop::DeclaredFactor> declared = {
        decl("attn.k", RAD_BF16, 4096),                 /* not this contract's business */
        decl("loop.entry_a", RAD_BF16, 100),
        decl("loop.dk1", RAD_BF16, 64),
        decl("loop.gamma_scale", RAD_F32, 64),
        decl("loop.slot.0", RAD_I32, 4096),             /* the one buffer with no source tensor */
    };
    std::string err;
    CHECK_EQ(loop::check_pack_against_declared(packed, declared, &err), RAD_OK);
    CHECK(err.empty());
}

TEST(the_two_way_check_names_a_factor_no_buffer_carries_and_a_buffer_no_factor_carries) {
    const std::vector<Factor> packed = { fac("loop.entry_a", RAD_BF16, 100),
                                         fac("loop.orphan", RAD_BF16, 8) };
    const std::vector<loop::DeclaredFactor> declared = { decl("loop.entry_a", RAD_BF16, 100),
                                                         decl("loop.missing", RAD_F32, 16) };
    std::string err;
    const int rc = loop::check_pack_against_declared(packed, declared, &err);
    CHECK_REFUSED(rc, err,
                  says({"loop.orphan", "loop.missing", "no declared buffer", "loop.slot.<N> constant"}),
                  "a factor with no buffer and a buffer with no factor");
    CHECK_EQ(rc, RAD_E_UNSUPPORTED);
}

TEST(the_two_way_check_separates_a_wrong_size_from_a_wrong_dtype) {
    std::string err;
    const int sz = loop::check_pack_against_declared({ fac("loop.entry_a", RAD_BF16, 100) },
                                                    { decl("loop.entry_a", RAD_BF16, 96) }, &err);
    CHECK_EQ(sz, RAD_E_SHAPE);
    CHECK_REFUSED(sz, err, says({"loop.entry_a", "declares 96 bytes", "packs 100"}),
                  "a size the two sides disagree about");
    err.clear();
    const int rc = loop::check_pack_against_declared({ fac("loop.gamma_scale", RAD_BF16, 64) },
                                                    { decl("loop.gamma_scale", RAD_F32, 64) }, &err);
    CHECK_EQ(rc, RAD_E_DTYPE);
    CHECK_REFUSED(rc, err, says({"loop.gamma_scale", "bf16", "f32"}),
                  "a gate declared F32 and packed BF16");
}

TEST(the_slot_table_is_satisfied_by_its_constant_and_only_by_its_constant) {
    /* `loop.slot.0` is the one declared loop buffer with no tensor behind it: the engine fills the
     * declared extent with the I32 constant the name carries, so the check passes without a factor and
     * refuses anything else under that name. */
    std::string err;
    CHECK_EQ(loop::check_pack_against_declared({}, { decl("loop.slot.0", RAD_I32, 8192) }, &err),
             RAD_OK);
    CHECK_EQ(loop::check_pack_against_declared({}, { decl("loop.slot.3", RAD_I32, 4) }, &err), RAD_OK);
    err.clear();
    int rc = loop::check_pack_against_declared({}, { decl("loop.slot.0", RAD_F32, 8192) }, &err);
    CHECK_REFUSED(rc, err, says({"loop.slot.0", "constant 0", "f32"}), "a slot table that is not I32");
    CHECK_EQ(rc, RAD_E_DTYPE);
    err.clear();
    rc = loop::check_pack_against_declared({}, { decl("loop.slot.0", RAD_I32, 6) }, &err);
    CHECK_REFUSED(rc, err, says({"loop.slot.0", "6 bytes", "whole number of I32"}),
                  "a slot table that is not whole elements");
    CHECK_EQ(rc, RAD_E_SHAPE);
    /* And the name is read exactly: a prefix match would let `loop.slot.0.extra` through as slot 0. */
    CHECK_EQ(loop::loop_slot_constant("loop.slot.0"), 0);
    CHECK_EQ(loop::loop_slot_constant("loop.slot.12"), 12);
    CHECK_EQ(loop::loop_slot_constant("loop.slot."), -1);
    CHECK_EQ(loop::loop_slot_constant("loop.slot.0x"), -1);
    CHECK_EQ(loop::loop_slot_constant("loop.slot.0.extra"), -1);
    CHECK_EQ(loop::loop_slot_constant("loop.entry_a"), -1);
    /* A buffer declared inside a build scope carries that scope as a prefix, and the contract is on the
     * `loop.` end of the name. */
    CHECK_EQ(loop::loop_buffer_key("loop.entry_a"), std::string("loop.entry_a"));
    CHECK_EQ(loop::loop_buffer_key("draft.loop.entry_a"), std::string("loop.entry_a"));
    CHECK_EQ(loop::loop_buffer_key("attn.k"), std::string("attn.k"));
    err.clear();
    CHECK_EQ(loop::check_pack_against_declared({ fac("loop.entry_a", RAD_BF16, 8) },
                                              { decl("draft.loop.entry_a", RAD_BF16, 8) }, &err),
             RAD_OK);
}

TEST(a_partial_gate_family_is_refused_before_the_fold_runs) {
    /* The loader is what refuses a gate family with a leaf missing (Stage 1); the fold is the second
     * half of the same contract and has to refuse too, because a half-folded table is exactly the
     * silently-wrong weights both reference implementations ship. */
    std::vector<Spec> g = full_grammar();
    drop_spec(&g, "core_steps.0.mixer.dkappa_rem");
    Fixture fx = make_fixture(std::move(g), sidecar_json({}));
    loop::Adapter ad;
    std::string err;
    CHECK_REFUSED(ad.load(fx.dir, 4, &err), err,
                  says({"core_steps.0.mixer.dkappa_rem", "dkappa"}),
                  "a mixer gate family with dkappa_rem missing");
    /* The load refused, but it had already read the header and the data region before the mixer
     * screen caught the missing key, so the fold runs over a catalogue that is one tensor short.
     * It has to name that tensor and hand back nothing: five factors and a refusal is the shape of
     * a half-folded table, and the entry family alone on the card is a wrong model, not a crash. */
    std::vector<Factor> out;
    const int rc = ad.pack(&out, &err);
    CHECK_REFUSED(rc, err, says({"core_steps.0.mixer.dkappa_rem", "no such tensor"}),
                  "a fold over the catalogue of a load that refused on a missing mixer key");
    CHECK_EQ(out.size(), (size_t) 0);
    /* And the fold over an adapter that never loaded anything at all: no catalogue, no bytes. */
    loop::Adapter fresh;
    out.push_back(Factor{});                        /* a stale vector must not survive the refusal */
    err.clear();
    CHECK_REFUSED(fresh.pack(&out, &err), err, says({"no data bytes"}),
                  "a fold over an adapter that was never loaded");
    CHECK_EQ(out.size(), (size_t) 0);
}

TEST(real_checkpoint_folds_to_the_published_families) {
    /* Same gate as case 13: this is the published file, not something the build makes. */
    const char* env = std::getenv("RAD_LOOP_ADAPTER_REF");
    const std::string dir = (env && *env) ? env : "/tmp/looped-adapter-ref";
    if (!is_file(dir + "/ckpt_final.json") || !is_file(dir + "/ckpt_final.safetensors"))
        SKIP("real-checkpoint fold skipped: %s holds no readable ckpt_final.json / "
             "ckpt_final.safetensors (set RAD_LOOP_ADAPTER_REF at a directory holding them)",
             dir.c_str());

    /* The site list, counted off the catalogue rather than off this file's grammar: every `lora_a` in
     * the checkpoint is one site of its family, and the two families are separated by
     * their prefix. 140 core sites and 70 coda ones -- 12 gated-delta-net steps of 9 leaves plus the
     * 4 sparse-attention steps (3, 7, 11, 15) of 8, and the coda's 6 + 2 groups behind them. */
    std::vector<Factor> out;
    int64_t total8 = 0;
    {
        loop::Adapter ad;
        std::string err;
        REQUIRE_LOADED(ad.load(dir, /*cli_passes=*/8, &err), err, "the published checkpoint at 8 passes");
        int core_sites = 0, coda_sites = 0;
        for (const loop::LoopTensor& t : ad.tensors()) {
            if (!t.name.ends_with(".lora_a")) continue;
            if (starts_with(t.name, "core_steps.")) ++core_sites;
            else if (starts_with(t.name, "coda.")) ++coda_sites;
        }
        CHECK_EQ(core_sites, 140);
        CHECK_EQ(coda_sites, 70);
        const int rc = ad.pack(&out, &err);
        if (rc != RAD_OK)
            ::radtest::fail(__FILE__, __LINE__,
                            std::string("the published checkpoint refused to pack: ") +
                            rad_strerror(rc) + " -- " + err);
        total8 = total_of(out);
    }
    /* 209,220,352 bytes: the sum of the families at seven extra passes. */
    CHECK_EQ(total8, (int64_t) 229446400);

    std::string err;
    loop::Adapter two;
    REQUIRE_LOADED(two.load(dir, /*cli_passes=*/2, &err), err, "the published checkpoint at 2 passes");
    std::vector<Factor> out2;
    REQUIRE_EQ(two.pack(&out2, &err), RAD_OK);
    CHECK_EQ(total_of(out2), (int64_t) 153629440);
    CHECK_EQ(bytes_of(out2, "loop.core_a"), (int64_t) 27525120);   /* 140 * 16 * 6144 * 2 */
    CHECK_EQ(bytes_of(out2, "loop.core_b"), (int64_t) 11571200);   /* 1 * 16 * 361600 * 2 */
    CHECK_EQ(bytes_of(out2, "loop.core_scale"), (int64_t) 1446400); /* 361600 F32 rows */
    CHECK_EQ(bytes_of(out2, "loop.coda_a"), (int64_t) 13762560);   /*  70 * 16 * 6144 * 2 */
    CHECK_EQ(bytes_of(out2, "loop.coda_b"), (int64_t) 5785600);
    CHECK_EQ(bytes_of(out2, "loop.coda_scale"), (int64_t) 723200);
    /* The one factor whose extent is the pass count: seven slots, not eight, at T=8. */
    const Factor* cb = factor_of(out, "loop.core_b");
    REQUIRE(cb != nullptr);
    REQUIRE_EQ(cb->dims.size(), (size_t) 2);
    CHECK_EQ(cb->dims[0], (int64_t) 7);
    CHECK_EQ(cb->dims[1], (int64_t) 5785600);
    CHECK_EQ(cb->bytes.size(), (size_t) 80998400);
    CHECK_EQ(bytes_of(out, "loop.dk1"), (int64_t) (16 * 7 * kHc * 2));
    CHECK_EQ(bytes_of(out, "loop.gamma_scale"), (int64_t) (16 * 7 * kHc * 4));
    CHECK_EQ(bytes_of(out, "loop.ws_gs"), (int64_t) (7 * kHc * 2));
    CHECK_EQ(bytes_of(out, "loop.entry_scale"), (int64_t) (7 * kHc * 4));
}

/* ================================================================== parity with the reference
 * Everything above asks whether the fold computes what THIS file says the fold means. Nothing here
 * yet asked whether what the fold means is what the looped model computes. That is the question this
 * section answers, and it can, because both references are on disk:
 *
 *   build/looped-ref/strata/vllm_looped_qwen38/vllm_looped_qwen38/layers.py        (torch, 701 lines)
 *   build/looped-ref/strata/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py
 *   build/looped-ref/strata/engine/src/kernels/cuda/loop_adapter.cu                (the CUDA engine)
 *
 * and the transcription in build/looped-ref/radiance_looped_design.md §2.2, lines 99-140, agrees with
 * them at every line number it quotes. The entry, `HCPreFoldedWorkspaceEntry.forward`:
 *
 *   af = anchor.float(); sf = s_prev.float()                                 layers.py:153-154
 *   ns = self.norm_s(sf); na = self.norm_a(af)                                     :156-157
 *   s_hat = ns * rms_per_stream(af, self.hc_count, eps=1e-6)                       :158
 *   cat = torch.cat([ns, na], dim=-1)                                              :159
 *   delta = (cat @ self.entry_a_t) @ self.entry_b_t                                :160
 *   out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta                    :161
 *   return out.to(orig_dtype)                                                      :162
 *
 * and the CUDA engine's fused form says the same thing with the per-stream index spelled out:
 *
 *   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]                     loop_adapter.cu:459, :474
 *   R_out[t, j] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta                :461, :479
 *
 * Its primitives: `GroupedStandardRMSNorm.forward` is `normed.reshape(orig_shape) * self.weight` with
 * `normed = grouped * rsqrt(mean(grouped * grouped) + eps)` (layers.py:83-87) at
 * `group_size = hidden_size` = 2560, one group per (token, stream) (:99-100), and `rms_per_stream` is
 * `sqrt(mean(grouped * grouped, -1) + eps)` with eps INSIDE the sqrt (:65-70); `kRmsEps = 1e-6f` at
 * loop_adapter.cu:28. The gates are `gs_eff = torch.tanh(g_state_base + g_state_pass[pi] +
 * g_state_rem[ri])` and a `gm_eff` with no tanh (:116-122, :128-129), and `norm_s.weight`,
 * `norm_a.weight` and the mixer's `norm.weight` are used exactly as published (:124-125, :174) -- no `1 +`
 * anywhere. The mixer, `HCPreFoldedCrossPassMixer.forward`:
 *
 *   u = self.norm(m_prev.float()); delta = (u @ self.mix_a_t) @ self.mix_b_t   layers.py:230-231
 *   out = xf + self.dk_eff * xf + self.g_eff * delta                                :233
 *
 * and the anchor is the stream at the core's entrance, never refreshed: `anchor = hidden_states` at
 * modeling_looped_qwen4_exp.py:891, read at :915 as `x = self.workspace_entries[p - 1](anchor,
 * m_prev)`, with `m_prev = x` at :942.
 *
 * Our side is the packer's table read by the op sequence the plugin actually issues, in the operand
 * dtypes that sequence uses: arch/qwen4exp_fp8/qwen4exp_fp8.cpp:2255-2317 declares `rmsnorm_p` over
 * both halves of the [2 * rows][HC] state, `row_rms` (F32 out) over one of them, an F32->BF16 `cast`,
 * two `mul`s that ride `ws_gs` and `wa_1mgs` down the two halves, an `add`, a `scale_rows`, and then
 * `lora_shrink`/`lora_expand` for the rank-128 patch; :2665-2722 is the order they are issued in. Each
 * op's arithmetic is the host reference's -- `ref_rmsnorm_p` (libref/ref_elementwise.cpp:59,
 * weightless, eps inside), `ref_row_rms` (libref/ref_gen.cpp:1251-1258), `ref_mul` and `ref_add`
 * through `elementwise2` (one rounding of the F32 product or sum to BF16, one row broadcast down the
 * rows), `ref_scale_rows` (libref/ref_elementwise.cpp:622, `y = narrow(x * v)` with `v` the BF16 scale
 * widened, no `add` operand here) and `ref_lora_shrink`/`ref_lora_expand` (libref/ref_lora.cpp: `t`
 * stays F32, then `d = sc * acc` with one rounding on `y + d`).
 *
 * The tolerance is the two deviations this build keeps on purpose, added in quadrature, and it was
 * written down before the first run rather than fitted to one. The study in
 * build/looped-ref/numerics-parity.md measured, on 80 synthetic tokens through this same composed
 * step: the F32->BF16 narrowing of the per-row scale, 4.059e-3 (:129), rising to 5.469e-3 once the row
 * goes through the i8 codes the trunk reads (:108, where 2.585e-3 at the entry becomes 5.469e-3, a
 * factor 2.12); and the one-group-per-token normalisation, 5.209e-3 (:130). Quadrature gives 6.6e-3 on
 * the step and 1.4e-2 through the codes; both bounds below carry a margin for a row distribution other
 * than the study's. The separation that matters is the one to the structural arms in the same table:
 * 4.972e-1 for the norm gain read as `1 + w` (:131), 1.402e+0 for the two anchor operands exchanged
 * (:132), 1.126e+0 for all four together (:128). Those are one hundred times the bound, so no arm here
 * can be made to pass by loosening a digit -- and equally, a pass at 1e-2 does not mean the chain is
 * bit-exact, only that it is structurally right.
 *
 * What this does NOT cover, stated so that it is not mistaken for coverage: the reference's four-stream
 * grouped norm is modelled at OUR group size on the reference side too only where noted -- no: it is
 * modelled at the reference's 2560 there and at our 10240 on our side, because that difference is one
 * of the deviations under measurement. Only core step 0's mixer runs per pass; the other fifteen, the
 * rank-16 trunk sites, the coda and the LoopCD read are outside this step. Rows are synthetic -- the
 * adapter carries weights, not activations -- with the study's row model: a lognormal per-row
 * magnitude, a per-stream scale spread of sigma 0.25, and one channel in a hundred at twenty times its
 * stream. The group-size deviation's share of the error scales with that sigma; the two order-1e0
 * deviations do not depend on it at all.
 */

/* What the two arms below mean, and what this file can and cannot know.
 *
 * Arm (c) is the reference's own operand order (`layers.py:153-161`): `gs_eff * norm_s` down the
 * refreshed half, `1 - gs_eff` -- no norm gain at all -- down the anchor half, and `row_rms` read
 * from the anchor. Arm (a) is the wiring this tree shipped until the entry operand-order repair:
 * the same two gain rows on the opposite halves, with the norm weights still folded into both. The
 * numbers say the difference is not rounding -- 5.1e-3 against 1.35, and arm (b) shows that moving
 * `row_rms` alone, leaving the gains crossed, does not close it.
 *
 * A harness models an operand sequence; it does not read one. So nothing here can detect a change
 * to the arch: what this file can do is price both wirings and insist the crossed one stays far,
 * which is the control that proves the model still distinguishes them. Whether the shipped step
 * issues arm (c) is pinned by the operand-level case in tests/arch_test.cpp,
 * `flashnext_the_entry_pairs_each_gain_with_the_reference_stream`, and measured end to end by the
 * benchmark rerun in build/looped-ref/parity-harness.md. */

/* Derived above, not fitted: quadrature of 4.059e-3 and 5.209e-3 is 6.6e-3, rounded up to 1.0e-2 for
 * the different row distribution, and the study's own 2.12 amplification through the codes puts the
 * second at 1.4e-2, rounded up to 2.0e-2. */
constexpr float kPbBoundEntry = 1.0e-2f;
constexpr float kPbBoundI8 = 2.0e-2f;
/* A structural error is what the study measures at order 1e0 (4.972e-1, 1.402e+0, 1.126e+0). Half an
 * order below that is far enough to be a deliberate claim rather than a fitted threshold. */
constexpr float kPbFloorDetected = 5.0e-1f;

#define PB_EXPECT(what_, got_, bound_, word_)                                              \
    do {                                                                                   \
        ++::radtest::checks();                                                             \
        if (!((got_) <= (bound_))) {                                                       \
            char pb_msg_[320];                                                             \
            std::snprintf(pb_msg_, sizeof pb_msg_, "%s: %s %g relative L2, over the bound of %g", \
                          (what_), (word_), (double) (got_), (double) (bound_));           \
            ::radtest::fail(__FILE__, __LINE__, pb_msg_);                                  \
        }                                                                                  \
    } while (0)

#define PB_EXPECT_MIN(what_, got_, floor_, word_)                                          \
    do {                                                                                   \
        ++::radtest::checks();                                                             \
        if (!((got_) >= (floor_))) {                                                       \
            char pb_msg_[320];                                                             \
            std::snprintf(pb_msg_, sizeof pb_msg_,                                         \
                          "%s: %s %g relative L2, under the detection floor of %g -- the " \
                          "deviation this case exists to catch has moved",                 \
                          (what_), (word_), (double) (got_), (double) (floor_));           \
            ::radtest::fail(__FILE__, __LINE__, pb_msg_);                                  \
        }                                                                                  \
    } while (0)

/* A float through BF16 and back: what the card holds in the buffer the next op reads. Spelled here
 * rather than taken from abi/rad_plugin.h so that this side of the comparison is an independent
 * reading of round-to-nearest-even (it is the rule `exact_bf16` above already states). */
float pb_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return v;                 /* NaN stays NaN */
    const uint32_t h = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    uint32_t w = h << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

/* Deterministic xorshift with a Box-Muller on top. Not std::mt19937 with std::normal_distribution:
 * that pair is not reproducible across standard libraries, and a parity number that moves when the
 * toolchain moves cannot be pinned. */
struct PbRng {
    uint64_t s;
    explicit PbRng(uint64_t seed) : s(seed) {}
    float unit() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (float) ((s >> 11) & 0x1fffffffffffffull) * (1.0f / 9007199254740992.0f);
    }
    float norm() {
        float u1 = unit();
        if (u1 < 1e-9f) u1 = 1e-9f;
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * unit());
    }
};

/* One token's HC stream, in the shape the study used: a lognormal magnitude for the row, one scale per
 * 2560-wide stream with a sigma-0.25 spread, and a sink channel in one out of a hundred. Held as
 * BF16-rounded floats, because a BF16 buffer is where an activation lives. */
std::vector<float> pb_row(PbRng* rng, float scale) {
    float st[4];
    for (int c = 0; c < 4; ++c) st[c] = std::exp(rng->norm() * 0.25f);
    const float mag = std::exp(rng->norm() * 1.2f) * scale;
    std::vector<float> x(kHc);
    for (int64_t j = 0; j < kHc; ++j) {
        const float sink = rng->unit() < 0.01f ? 20.0f : 1.0f;
        x[(size_t) j] = pb_bf16(mag * st[j / kHidden] * rng->norm() * sink);
    }
    return x;
}

float pb_rel(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0.0 ? (float) std::sqrt(num / den) : 0.0f;
}

/* The trunk's activation quantiser as the rank-16 `lora_shrink` sees it: the unnormalised width-128
 * Hadamard (`kLoraTransformWidth` at core/lora/lora.cpp:323, the butterfly at
 * libref/ref_common.h:596-605), then symmetric int8 with one scale per 128-column group --
 * `q = round(x * 127 / amax)`, `scale = amax / 127`, round-to-nearest-even saturating at the type's
 * range (libref/ref_quant.cpp:100-131, libref/ref_common.h:180-184 and :196). The `sqrt(g)` the
 * reference's returned scale carries cancels between the quantiser and the dot product, so it is left
 * out. The unnormalised basis is the packer's own convention (core/lora/lora.cpp:1046-1071: for the
 * unnormalised H, `<H(A)/128, H(x)> = <A, x>`); `accepts_fwht128_input` (core/lora/lora.cpp:331-350)
 * is what allows group 128 beside group 256. */
void pb_fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 2 * h; i += 2 * h)
            for (int j = 0; j < h; ++j) {
                const float a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
}

struct PbQ {
    std::vector<float> deq;
    std::vector<int8_t> code;
};

PbQ pb_i8(const std::vector<float>& x) {
    PbQ r;
    r.deq.resize(x.size());
    r.code.resize(x.size(), 0);
    for (size_t b = 0; b + 128 <= x.size(); b += 128) {
        float h[128], amax = 0.0f;
        for (int i = 0; i < 128; ++i) h[i] = x[b + (size_t) i];
        pb_fwht128(h);
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(h[i]));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
        for (int i = 0; i < 128; ++i) {
            float q = std::nearbyintf(h[i] * inv);
            if (q > 127.0f) q = 127.0f;
            if (q < -128.0f) q = -128.0f;
            r.code[b + (size_t) i] = (int8_t) q;
            r.deq[b + (size_t) i] = (float) r.code[b + (size_t) i] * sc;
        }
    }
    return r;
}

/* ------------------------------------------------------------------ one package, two readings */
/* The fold and the catalogue out of one Adapter: the reference side reads the F32 tensors the fold
 * read, our side reads what the fold wrote. An Adapter is not movable, so the cache holds it by
 * pointer and lets it live to the end of the process -- the checkpoint block plus a packed table that
 * every case below still needs. */
struct PbPkg {
    loop::Adapter ad;
    std::vector<Factor> f;
};

const PbPkg* pb_pkg(const std::string& dir, int passes) {
    static std::map<std::string, PbPkg*> cache;
    const std::string key = dir + "@" + std::to_string(passes);
    const auto hit = cache.find(key);
    if (hit != cache.end()) return hit->second;
    PbPkg* p = new PbPkg();
    std::string err;
    if (p->ad.load(dir, passes, &err) != RAD_OK) {
        delete p;
        throw std::runtime_error("the parity package " + key + " refused to load: " + err);
    }
    if (p->ad.pack(&p->f, &err) != RAD_OK) {
        delete p;
        throw std::runtime_error("the parity package " + key + " refused to pack: " + err);
    }
    return cache.emplace(key, p).first->second;
}

/* The published checkpoint's values with realistic distributions. The fold fixture's 0.5 and 0.25 are
 * right for a bit-exact expectation and useless for a magnitude; here the three norm weights carry the
 * published signature (mean 0.99, standard deviation about 0.008), the conditioning carries the
 * published spread, and the low-rank factors are small and dense. Only the entry and core step 0's
 * mixer are filled -- the other fifteen mixers pack as zeros and are never read. */
void poke_generated(const Fixture& fx, const std::string& name, PbRng* rng, float sigma, float offset) {
    const Spec* s = spec_of(fx.specs, name);
    size_t n = 1;
    for (int64_t d : s->shape) n *= (size_t) d;
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) buf[i] = offset + sigma * rng->norm();
    size_t off = 0;
    for (const Spec& t : fx.specs) {
        if (&t == s) break;
        off += spec_bytes(t);
    }
    int fd = ::open(fx.st_path.c_str(), O_WRONLY);
    if (fd < 0) throw std::runtime_error("cannot reopen " + fx.st_path);
    const ssize_t w = ::pwrite(fd, buf.data(), buf.size() * 4, (off_t) (8 + fx.header_len + off));
    ::close(fd);
    if (w != (ssize_t) (buf.size() * 4))
        throw std::runtime_error("cannot write " + name + " into the fixture");
}

const Fixture& parity_fixture() {
    static const Fixture fx = [] {
        Fixture f = make_fixture(full_grammar(), sidecar_json({}));
        PbRng r(0x5eed20261203ull);
        poke_generated(f, "workspace_entry.norm_s.weight", &r, 0.007924f, 0.992091f);
        poke_generated(f, "workspace_entry.norm_a.weight", &r, 0.007944f, 0.989934f);
        poke_generated(f, "core_steps.0.mixer.norm.weight", &r, 0.007444f, 0.991751f);
        poke_generated(f, "workspace_entry.g_state_base", &r, 0.004617f, -0.000292f);
        poke_generated(f, "workspace_entry.g_state_pass", &r, 0.003017f, -0.000110f);
        poke_generated(f, "workspace_entry.g_state_rem", &r, 0.003017f, -0.000110f);
        poke_generated(f, "workspace_entry.g_mix_base", &r, 0.003165f, 0.000011f);
        poke_generated(f, "workspace_entry.g_mix_pass", &r, 0.002839f, -0.000008f);
        poke_generated(f, "workspace_entry.g_mix_rem", &r, 0.002839f, -0.000008f);
        poke_generated(f, "core_steps.0.mixer.gamma", &r, 0.003614f, 0.000002f);
        poke_generated(f, "core_steps.0.mixer.gamma_pass", &r, 0.003614f, 0.0f);
        poke_generated(f, "core_steps.0.mixer.gamma_rem", &r, 0.003614f, 0.0f);
        poke_generated(f, "core_steps.0.mixer.delta_kappa", &r, 0.004368f, 0.001702f);
        poke_generated(f, "core_steps.0.mixer.dkappa_pass", &r, 0.004368f, 0.0f);
        poke_generated(f, "core_steps.0.mixer.dkappa_rem", &r, 0.004368f, 0.0f);
        poke_generated(f, "workspace_entry.entry_a", &r, 0.02f, 0.0f);
        poke_generated(f, "workspace_entry.entry_b", &r, 0.02f, 0.0f);
        poke_generated(f, "core_steps.0.mixer.mix_a", &r, 0.02f, 0.0f);
        poke_generated(f, "core_steps.0.mixer.mix_b", &r, 0.02f, 0.0f);
        return f;
    }();
    return fx;
}

/* ------------------------------------------------------------------ the model */
/* The packer's slot rule, transcribed from core/loop/loop_adapter.cpp:1031-1034 and :1109-1115, which
 * is `_clamp_slot` (layers.py:196): extra pass p reads slot p-1 of the pass family and T-1-p of the
 * remaining family, each capped at the extent and at `t_max - 2` when the sidecar names a t_max. */
struct PbSlots {
    std::vector<int> ps, rs;
    int Q = 0;
};

PbSlots pb_slots(const loop::Adapter& ad, int passes) {
    const loop::LoopConfig& c = ad.config();
    PbSlots s;
    s.Q = passes > 1 ? passes - 1 : 0;
    const int64_t cond = c.max_passes - 1;
    for (int p = 1; p <= s.Q; ++p) {
        const int64_t idx[2] = { p - 1, passes - 1 - p };
        int64_t cap = cond - 1;
        if (c.max_slot() >= 0 && c.max_slot() < cap) cap = c.max_slot();
        if (cap < 0) cap = 0;
        s.ps.push_back((int) (idx[0] < cap ? idx[0] : cap));
        s.rs.push_back((int) (idx[1] < cap ? idx[1] : cap));
    }
    return s;
}

std::vector<float> pb_widen(const Factor& f) {
    const size_t n = f.bytes.size() / (f.dtype == RAD_F32 ? 4u : 2u);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f.dtype == RAD_F32 ? f32_at(f, i) : bf16_as_f32(f, i);
    return v;
}

const float* pb_cat(const loop::Adapter& ad, const char* name) {
    const float* p = ad.data(name);
    if (!p) throw std::runtime_error(std::string("the parity package carries no ") + name);
    return p;
}

/* Every operand both sides read, widened once. A BF16 factor widened is exact, so nothing is lost and
 * both sides can index the same way. */
struct PbOps {
    std::vector<float> ea, eb, ws, wm, es, ma, mb, gam, dk;   /* the packed table */
    std::vector<float> ea_pre, ws_pre, wm_pre, ma_pre;        /* the readings the fold no longer makes */
    const float *ns = nullptr, *na = nullptr, *nw = nullptr;
    const float *c_a = nullptr, *c_b = nullptr, *c_ma = nullptr, *c_mb = nullptr;
    const float *gsb = nullptr, *gsp = nullptr, *gsr = nullptr;
    const float *gmb = nullptr, *gmp = nullptr, *gmr = nullptr;
    const float *g0 = nullptr, *gp = nullptr, *gr = nullptr;
    const float *dk0 = nullptr, *dkp = nullptr, *dkr = nullptr;
    PbSlots slot;
};

PbOps pb_ops(const PbPkg& p, int passes) {
    PbOps o;
    const loop::Adapter& ad = p.ad;
    auto packed = [&](const char* name) {
        const Factor* f = factor_of(p.f, name);
        if (!f) throw std::runtime_error(std::string("pack() emitted no factor named ") + name);
        return pb_widen(*f);
    };
    o.ea = packed("loop.entry_a");
    o.eb = packed("loop.entry_b");
    o.ws = packed("loop.ws_gs");
    o.wm = packed("loop.wa_1mgs");
    o.es = packed("loop.entry_scale");
    o.ma = packed("loop.mix_a");                 /* core step 0 is the first core_len-major slice */
    o.mb = packed("loop.mix_b");
    o.gam = packed("loop.gamma_scale");
    o.dk = packed("loop.dk1");
    o.ns = pb_cat(ad, "workspace_entry.norm_s.weight");
    o.na = pb_cat(ad, "workspace_entry.norm_a.weight");
    o.nw = pb_cat(ad, "core_steps.0.mixer.norm.weight");
    o.c_a = pb_cat(ad, "workspace_entry.entry_a");
    o.c_b = pb_cat(ad, "workspace_entry.entry_b");
    o.c_ma = pb_cat(ad, "core_steps.0.mixer.mix_a");
    o.c_mb = pb_cat(ad, "core_steps.0.mixer.mix_b");
    o.gsb = pb_cat(ad, "workspace_entry.g_state_base");
    o.gsp = pb_cat(ad, "workspace_entry.g_state_pass");
    o.gsr = pb_cat(ad, "workspace_entry.g_state_rem");
    o.gmb = pb_cat(ad, "workspace_entry.g_mix_base");
    o.gmp = pb_cat(ad, "workspace_entry.g_mix_pass");
    o.gmr = pb_cat(ad, "workspace_entry.g_mix_rem");
    o.g0 = pb_cat(ad, "core_steps.0.mixer.gamma");
    o.gp = pb_cat(ad, "core_steps.0.mixer.gamma_pass");
    o.gr = pb_cat(ad, "core_steps.0.mixer.gamma_rem");
    o.dk0 = pb_cat(ad, "core_steps.0.mixer.delta_kappa");
    o.dkp = pb_cat(ad, "core_steps.0.mixer.dkappa_pass");
    o.dkr = pb_cat(ad, "core_steps.0.mixer.dkappa_rem");
    o.slot = pb_slots(ad, passes);

    /* Rebuild the two readings the fold no longer makes, so the case can price them. Each is the
     * fold's arithmetic in the fold's order: one product, rounded once to BF16. `wm_pre` and `wm_gain`
     * are the same number -- the `(1 + norm_a)` anchor gain -- reached from the two different arms that
     * want it. */
    const int64_t R = kMixerRank, two = 2 * kHc;
    o.ea_pre.resize((size_t) (R * two));
    for (int64_t r = 0; r < R; ++r)
        for (int64_t j = 0; j < two; ++j)
            o.ea_pre[(size_t) (r * two + j)] =
                pb_bf16(o.c_a[r * two + j] * (1.0f + (j < kHc ? o.ns[j] : o.na[j - kHc])));
    o.ma_pre.resize((size_t) (R * kHc));
    for (int64_t r = 0; r < R; ++r)
        for (int64_t j = 0; j < kHc; ++j)
            o.ma_pre[(size_t) (r * kHc + j)] = pb_bf16(o.c_ma[r * kHc + j] * (1.0f + o.nw[j]));
    const size_t qhc = (size_t) (o.slot.Q * kHc);
    o.ws_pre.resize(qhc);
    o.wm_pre.resize(qhc);
    for (int q = 0; q < o.slot.Q; ++q) {
        const float* g1 = o.gsp + (int64_t) o.slot.ps[q] * kHc;
        const float* g2 = o.gsr + (int64_t) o.slot.rs[q] * kHc;
        for (int64_t j = 0; j < kHc; ++j) {
            const float g = std::tanh(o.gsb[j] + g1[j] + g2[j]);
            o.ws_pre[(size_t) (q * kHc + j)] = pb_bf16(g * (1.0f + o.ns[j]));
            o.wm_pre[(size_t) (q * kHc + j)] = pb_bf16((1.0f - g) * (1.0f + o.na[j]));
        }
    }
    return o;
}

/* The gates of extra pass `q` as the reference stages them: three terms summed, the `tanh` on the
 * state gate only (layers.py:116-122, :128-129). */
void pb_gates(const PbOps& o, int q, std::vector<float>* gs, std::vector<float>* gm) {
    const float* g1 = o.gsp + (int64_t) o.slot.ps[q] * kHc;
    const float* g2 = o.gsr + (int64_t) o.slot.rs[q] * kHc;
    const float* m1 = o.gmp + (int64_t) o.slot.ps[q] * kHc;
    const float* m2 = o.gmr + (int64_t) o.slot.rs[q] * kHc;
    gs->resize(kHc);
    gm->resize(kHc);
    for (int64_t j = 0; j < kHc; ++j) {
        (*gs)[j] = std::tanh(o.gsb[j] + g1[j] + g2[j]);
        (*gm)[j] = o.gmb[j] + m1[j] + m2[j];
    }
}

/* The reference's entry, term by term in F32 and rounded once at the end -- `out.to(orig_dtype)`,
 * layers.py:162. `af` is the anchor, `sf` the previous pass's stream. */
void pb_ref_entry(const PbOps& o, int q, const std::vector<float>& af, const std::vector<float>& sf,
                  std::vector<float>* out) {
    std::vector<float> gs, gm;
    pb_gates(o, q, &gs, &gm);
    std::vector<float> ns(kHc), cat((size_t) (2 * kHc));
    float inv_s[4], inv_a[4], rms_a[4];
    for (int c = 0; c < 4; ++c) {                       /* one group per stream, 2560 wide */
        float ss = 0.0f, sa = 0.0f;
        for (int64_t j = (int64_t) c * kHidden; j < (int64_t) (c + 1) * kHidden; ++j) {
            ss += sf[j] * sf[j];
            sa += af[j] * af[j];
        }
        inv_s[c] = 1.0f / std::sqrt(ss / (float) kHidden + 1e-6f);        /* layers.py:86 */
        inv_a[c] = 1.0f / std::sqrt(sa / (float) kHidden + 1e-6f);
        rms_a[c] = std::sqrt(sa / (float) kHidden + 1e-6f);               /* :69, eps inside */
    }
    for (int64_t j = 0; j < kHc; ++j) {
        const int c = (int) (j / kHidden);
        ns[j] = sf[j] * inv_s[c] * o.ns[j];                               /* :86-87, raw weight */
        cat[j] = ns[j];                                                   /* :159, ns first */
        cat[kHc + j] = af[j] * inv_a[c] * o.na[j];                        /* na second */
    }
    const int64_t R = kMixerRank;
    std::vector<float> t(R, 0.0f);                                        /* :160 */
    for (int64_t r = 0; r < R; ++r) {
        const float* a = o.c_a + r * 2 * kHc;
        float acc = 0.0f;
        for (int64_t k = 0; k < 2 * kHc; ++k) acc += cat[k] * a[k];
        t[r] = acc;
    }
    out->resize(kHc);
    for (int64_t j = 0; j < kHc; ++j) {
        const float* b = o.c_b + j * R;
        float dl = 0.0f;
        for (int64_t r = 0; r < R; ++r) dl += t[r] * b[r];
        const float s_hat = ns[j] * rms_a[j / kHidden];                   /* :158, cu:474 */
        (*out)[j] = af[j] + gs[j] * (s_hat - af[j]) + gm[j] * dl;         /* :161 */
        (*out)[j] = pb_bf16((*out)[j]);                                   /* :162 */
    }
}

/* The reference's mixer of core step 0 (layers.py:228-233): `x` is what the entry produced and `sf`
 * the same previous-pass stream the entry read (`x = pass_mixers[i](x, m_prev)`,
 * modeling_looped_qwen4_exp.py:923). */
void pb_ref_mixer(const PbOps& o, int q, const std::vector<float>& x, const std::vector<float>& sf,
                  std::vector<float>* out) {
    const float* m1 = o.gp + (int64_t) o.slot.ps[q] * kHc;
    const float* m2 = o.gr + (int64_t) o.slot.rs[q] * kHc;
    const float* b1 = o.dkp + (int64_t) o.slot.ps[q] * kHc;
    const float* b2 = o.dkr + (int64_t) o.slot.rs[q] * kHc;
    std::vector<float> u(kHc);
    for (int c = 0; c < 4; ++c) {
        float ss = 0.0f;
        for (int64_t j = (int64_t) c * kHidden; j < (int64_t) (c + 1) * kHidden; ++j) ss += sf[j] * sf[j];
        const float inv = 1.0f / std::sqrt(ss / (float) kHidden + 1e-6f);
        for (int64_t j = (int64_t) c * kHidden; j < (int64_t) (c + 1) * kHidden; ++j)
            u[j] = sf[j] * inv * o.nw[j];                                 /* :230 */
    }
    const int64_t R = kMixerRank;
    std::vector<float> t(R, 0.0f);
    for (int64_t r = 0; r < R; ++r) {
        const float* a = o.c_ma + r * kHc;
        float acc = 0.0f;
        for (int64_t k = 0; k < kHc; ++k) acc += u[k] * a[k];
        t[r] = acc;                                                       /* :231 */
    }
    out->resize(kHc);
    for (int64_t j = 0; j < kHc; ++j) {
        const float* b = o.c_mb + j * R;
        float dl = 0.0f;
        for (int64_t r = 0; r < R; ++r) dl += t[r] * b[r];
        const float g = o.g0[j] + m1[j] + m2[j];
        const float dk = o.dk0[j] + b1[j] + b2[j];
        (*out)[j] = pb_bf16(x[j] + dk * x[j] + g * dl);                   /* :233, then .to() */
    }
}

/* The arms. Each is one statement about the issued sequence; all of them read the SAME packed table,
 * so what separates (a), (b) and (c) is only where the graph puts each operand. */
enum PbArm { PB_BEFORE, PB_A, PB_B, PB_C, PB_C_GAIN, PB_ARMS };
const char* const kPbArmName[PB_ARMS] = {
    "shipped, before the norm fix",
    "(a) deviation 2 fixed only",
    "(b) a + row_rms on the anchor half",
    "(c) b + the raw anchor as the base term",
    "(c') c, keeping (1-gs)*(1+norm_a)",
};

/* The entry as our graph produces it. `bh` is the running stream the pass continues with and `cat0`
 * is the refreshed half of `cat`, which the mixer's shrink reads afterwards -- the buffer stays live
 * between the two, so both are outputs. */
void pb_our_entry(const PbOps& o, int q, PbArm arm, const std::vector<float>& af,
                  const std::vector<float>& sf, std::vector<float>* bh, std::vector<float>* cat0) {
    const bool pre_fix = arm == PB_BEFORE;
    const bool uncross = arm == PB_C || arm == PB_C_GAIN;
    const bool rms_anchor = arm == PB_B || arm == PB_C || arm == PB_C_GAIN;
    const bool keep_gain = arm == PB_C_GAIN;

    /* st[0:HC] is refreshed from the running stream each pass; st[HC:2HC] keeps the anchor the prelude
     * wrote and is never refreshed (qwen4exp_fp8.cpp:2665-2668 and :2677-2680). */
    const std::vector<float>& st0 = sf;   /* the refreshed half  */
    const std::vector<float>& st1 = af;   /* the anchor half     */

    /* op_norm: `rmsnorm_p` over each half as one 10240-wide group -- weightless, eps inside
     * (ref_elementwise.cpp:59-62) -- stored BF16, because `cat` is a BF16 buffer. */
    std::vector<float> cat((size_t) (2 * kHc));
    for (int h = 0; h < 2; ++h) {
        const std::vector<float>& s = h == 0 ? st0 : st1;
        float ss = 0.0f;
        for (int64_t j = 0; j < kHc; ++j) ss += s[j] * s[j];
        const float inv = 1.0f / std::sqrt(ss / (float) kHc + 1e-6f);
        for (int64_t j = 0; j < kHc; ++j) cat[(size_t) (h * kHc + j)] = pb_bf16(s[j] * inv);
    }
    *cat0 = std::vector<float>(cat.begin(), cat.begin() + kHc);

    /* op_rms then op_cast: `row_rms` over ONE half (ref_gen.cpp:1251-1258), F32 out, narrowed to BF16
     * by the cast the graph runs before scale_rows. */
    const std::vector<float>& rms_src = rms_anchor ? st1 : st0;
    float ss = 0.0f;
    for (int64_t j = 0; j < kHc; ++j) ss += rms_src[j] * rms_src[j];
    const float rsb = pb_bf16(std::sqrt(ss / (float) kHc + 1e-6f));

    /* The two `op_gate` rows, the `add`, and `scale_rows` with no `add` operand. In the shipped
     * ordering `wa_1mgs` rides cat[0:HC], the refreshed half, and `ws_gs` rides the anchor half
     * (qwen4exp_fp8.cpp:2687-2690); arm (c) puts each on the half the reference reads it against. */
    const float* g_row0 = uncross ? (pre_fix ? o.ws_pre.data() : o.ws.data())
                                  : (pre_fix ? o.wm_pre.data() : o.wm.data());
    const float* g_row1 = uncross ? (keep_gain ? o.wm_pre.data()
                                               : (pre_fix ? o.wm_pre.data() : o.wm.data()))
                                  : (pre_fix ? o.ws_pre.data() : o.ws.data());
    const float* row0 = g_row0 + (int64_t) q * kHc;
    const float* row1 = g_row1 + (int64_t) q * kHc;
    bh->resize(kHc);
    for (int64_t j = 0; j < kHc; ++j) {
        const float a = pb_bf16(cat[j] * row0[j]);                  /* mul, one rounding */
        const float b = pb_bf16(cat[kHc + j] * row1[j]);            /* mul, one rounding */
        (*bh)[j] = pb_bf16(pb_bf16(a + b) * rsb);                   /* add, then scale_rows */
    }

    /* op_e_sh / op_e_ex: the rank-128 patch off the same `cat`, `t` in F32 and one rounding on the
     * add (ref_lora.cpp). This is where the entry's norm gains re-appear after the fold, so a wrong
     * `entry_a` shows up as a delta error and not a blend error. */
    const std::vector<float>& ea = pre_fix ? o.ea_pre : o.ea;
    const int64_t R = kMixerRank;
    std::vector<float> t(R, 0.0f);
    for (int64_t r = 0; r < R; ++r) {
        const float* a = &ea[(size_t) (r * 2 * kHc)];
        float acc = 0.0f;
        for (int64_t k = 0; k < 2 * kHc; ++k) acc += cat[k] * a[k];
        t[r] = acc;
    }
    for (int64_t j = 0; j < kHc; ++j) {
        const float* b = &o.eb[(size_t) (j * R)];
        float acc = 0.0f;
        for (int64_t r = 0; r < R; ++r) acc += t[r] * b[r];
        (*bh)[j] = pb_bf16((*bh)[j] + o.es[(size_t) (q * kHc + j)] * acc);
    }
}

/* The mixer as our graph produces it: `op_dk` on the running stream, then `op_m_sh` on the refreshed
 * half of `cat` -- the weightless norm, with the mixer's own weight folded into `mix_a`'s columns --
 * then `op_m_ex`. */
void pb_our_mixer(const PbOps& o, int q, PbArm arm, std::vector<float>* bh,
                  const std::vector<float>& cat0) {
    for (int64_t j = 0; j < kHc; ++j) (*bh)[j] = pb_bf16((*bh)[j] * o.dk[(size_t) (q * kHc + j)]);
    const std::vector<float>& ma = arm == PB_BEFORE ? o.ma_pre : o.ma;
    const int64_t R = kMixerRank;
    std::vector<float> t(R, 0.0f);
    for (int64_t r = 0; r < R; ++r) {
        const float* a = &ma[(size_t) (r * kHc)];
        float acc = 0.0f;
        for (int64_t k = 0; k < kHc; ++k) acc += cat0[k] * a[k];
        t[r] = acc;
    }
    for (int64_t j = 0; j < kHc; ++j) {
        const float* b = &o.mb[(size_t) (j * R)];
        float acc = 0.0f;
        for (int64_t r = 0; r < R; ++r) acc += t[r] * b[r];
        (*bh)[j] = pb_bf16((*bh)[j] + o.gam[(size_t) (q * kHc + j)] * acc);
    }
}

/* One arm across the extra passes. Each side carries its own state forward, so the divergence
 * compounds the way it does in the run: the reference's `m_prev` is its own last output and ours is
 * ours (`m_prev = x`, modeling_looped_qwen4_exp.py:942). */
struct PbPass {
    float entry = 0.0f, mixed = 0.0f, i8 = 0.0f, codes = 0.0f;
};

std::vector<PbPass> pb_run(const PbOps& o, PbArm arm, const std::vector<float>& anchor,
                           const std::vector<float>& first_prev) {
    std::vector<PbPass> out;
    std::vector<float> prev_ref = first_prev, prev_our = first_prev;
    for (int q = 0; q < o.slot.Q; ++q) {
        std::vector<float> ref_e, our_e, cat0, ref_m, our_m;
        pb_ref_entry(o, q, anchor, prev_ref, &ref_e);
        pb_our_entry(o, q, arm, anchor, prev_our, &our_e, &cat0);
        pb_ref_mixer(o, q, ref_e, prev_ref, &ref_m);
        our_m = our_e;
        pb_our_mixer(o, q, arm, &our_m, cat0);
        const PbQ a = pb_i8(ref_m), b = pb_i8(our_m);
        size_t diff = 0;
        for (size_t i = 0; i < a.code.size(); ++i) diff += a.code[i] != b.code[i];
        PbPass r;
        r.entry = pb_rel(our_e, ref_e);
        r.mixed = pb_rel(our_m, ref_m);
        r.i8 = pb_rel(b.deq, a.deq);
        r.codes = a.code.empty() ? 0.0f : 100.0f * (float) diff / (float) a.code.size();
        out.push_back(r);
        prev_ref = ref_m;
        prev_our = our_m;
    }
    return out;
}

struct PbNumbers {
    float entry_c = 0.0f, i8_c = 0.0f, entry_ship = 0.0f, i8_ship = 0.0f;
};

/* Every arm, printed, and the last pass of each taken back for the assertions: the last pass is the
 * worst, because the state each side carries forward is itself diverged. */
PbNumbers pb_measure(const PbPkg& p, int passes, const char* label) {
    const PbOps o = pb_ops(p, passes);
    PbRng rng(0x1a2b3c4d5e6f7081ull);
    const std::vector<float> anchor = pb_row(&rng, 1.0f);
    const std::vector<float> first_prev = pb_row(&rng, 1.15f);

    printf("  parity of the workspace entry against layers.py:152-162 -- %s, T = %d\n", label, passes);
    printf("  %-36s %-6s %-11s %-11s %-11s %s\n", "arm", "pass", "entry", "+ mixer",
           "i8 codes", "codes differing");
    PbNumbers n;
    for (int a = 0; a < PB_ARMS; ++a) {
        const std::vector<PbPass> r = pb_run(o, (PbArm) a, anchor, first_prev);
        for (size_t i = 0; i < r.size(); ++i)
            printf("  %-36s p%zu   %9.3e %11.3e %11.3e %8.2f %%\n", kPbArmName[a], i + 1,
                   (double) r[i].entry, (double) r[i].mixed, (double) r[i].i8, (double) r[i].codes);
        if (r.empty()) continue;
        if (a == PB_C) { n.entry_c = r.back().entry; n.i8_c = r.back().i8; }
        if (a == PB_A) { n.entry_ship = r.back().entry; n.i8_ship = r.back().i8; }
    }
    /* The harness writes its progress to stderr, so an unflushed stdout would park this table after
     * the summary instead of beside the case that printed it. */
    std::fflush(stdout);
    return n;
}

TEST(loop_parity_of_the_fold_against_the_reference_expression) {
    /* The always-running half of the harness: the published grammar with the published distributions
     * and synthetic rows, so the numbers below exist on any machine and not only next to a checkpoint.
     * The point of this case is the pair: arm (c) lands inside the tolerance the study's own rounding
     * numbers predict, and the ordering the graph ships today lands four orders away from it. */
    PbNumbers n;
    try {
        const PbPkg* p = pb_pkg(parity_fixture().dir, 4);
        n = pb_measure(*p, 4, "the synthetic parity fixture");
    } catch (const std::exception& e) {
        ::radtest::fail(__FILE__, __LINE__, std::string("the parity fixture did not run: ") + e.what());
        return;
    }
    PB_EXPECT("arm (c), the reference's own operand order, at the entry", n.entry_c, kPbBoundEntry,
              "relative L2");
    PB_EXPECT("arm (c), through the int8 codes the trunk reads", n.i8_c, kPbBoundI8, "relative L2");
    PB_EXPECT_MIN("the crossed operand order, arm (a), stays far from the reference",
                  n.entry_ship, kPbFloorDetected, "relative L2");
}

TEST(loop_parity_on_the_published_checkpoint) {
    /* The same model over the published factors, where the gates, the norm weights and the two
     * low-rank entry matrices are the trained ones rather than draws from their measured
     * distributions. Same gate as the two checkpoint cases above. */
    const char* env = std::getenv("RAD_LOOP_ADAPTER_REF");
    const std::string dir = (env && *env) ? env : "/tmp/looped-adapter-ref";
    if (!is_file(dir + "/ckpt_final.json") || !is_file(dir + "/ckpt_final.safetensors"))
        SKIP("real-checkpoint parity skipped: %s holds no readable ckpt_final.json / "
             "ckpt_final.safetensors (set RAD_LOOP_ADAPTER_REF at a directory holding them)",
             dir.c_str());

    PbNumbers n;
    try {
        const PbPkg* p = pb_pkg(dir, 4);
        n = pb_measure(*p, 4, "the published checkpoint");
    } catch (const std::exception& e) {
        ::radtest::fail(__FILE__, __LINE__,
                        std::string("the published checkpoint parity did not run: ") + e.what());
        return;
    }
    PB_EXPECT("arm (c) on the published factors, at the entry", n.entry_c, kPbBoundEntry,
              "relative L2");
    PB_EXPECT("arm (c) on the published factors, through the int8 codes", n.i8_c, kPbBoundI8,
              "relative L2");
    PB_EXPECT_MIN("the crossed operand order on the published factors stays far",
                  n.entry_ship, kPbFloorDetected, "relative L2");
}

RAD_TEST_MAIN()
