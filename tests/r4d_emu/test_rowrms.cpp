/* tests/r4d_emu: row_rms (r4d_gen.hip) on the host SIMT emulator.
 *
 * s[m] = sqrt(sum_n x[m, n]^2 / n + eps), x bf16 [M, n] at a row pitch, s f32 [M]. No card is
 * needed: r4d_gen.hip is compiled as C++ into r4d_emu_kernels and launched through the fiber
 * emulator, exactly as the device runs it.
 *
 * Three oracles, each with a different job:
 *   f64      a double-precision sum of squares, always run. The kernel's f32 block sum and a
 *            sequential f32 sum both sit inside a few n * 2^-24 of it, which is what this prints.
 *   libref   libref's host row, through the plugin's own exports when $RADIANCE_HOME holds one
 *            (ctest sets it). Held to a relative bound, not to bytes: the kernel sums the row in
 *            256-lane strides and an xor butterfly, ref in ascending n.
 *   exact    an all-zero row. eps is INSIDE the root, so the answer is sqrt(eps) -- not 0, not
 *            NaN, and bit for bit the f32 sqrt of eps.
 *
 * Then what the row promises beyond the numbers: a row computed alone (M = 1) and as row p of
 * M = 3 leaves the same bits, and a pitched, offset row leaves the same bits as a dense one.
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "lora_cases.h"          /* mk(): a RadTensor over a host buffer */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

typedef int (*LaunchFn)(const RadArgs*, RadStream);

static int g_fails = 0;
static int g_checks = 0;
/* A number the checks print, in scientific form: a relative error of 3e-9 must not read as 0. */
static std::string gnum(double v) {
    char b[40];
    std::snprintf(b, sizeof b, "%.3g", v);
    return b;
}

static void ok(const std::string& what, bool pass, const std::string& detail = "") {
    ++g_checks;
    if (pass) {
        std::printf("ok   %s\n", what.c_str());
        return;
    }
    ++g_fails;
    std::printf("FAIL %s%s%s\n", what.c_str(), detail.empty() ? "" : ": ", detail.c_str());
}

/* One problem: x [M, n] bf16 at row pitch `ld` from element `off`, s [M] f32, dense. */
struct Problem {
    int M = 0, n = 0, ld = 0, off = 0;
    double eps = 1e-6;
    std::vector<uint16_t> x;
    std::vector<float> s;
};

static void build(Problem& P, std::mt19937& rng, double amp, int zero_row) {
    std::normal_distribution<float> nd(0.f, 1.f);
    P.x.assign((size_t)P.off + (size_t)P.M * P.ld, 0);
    for (int r = 0; r < P.M; ++r) {
        if (r == zero_row) continue;
        for (int c = 0; c < P.n; ++c)
            P.x[(size_t)P.off + (size_t)r * P.ld + c] = rad_f32_to_bf16(amp * nd(rng));
    }
    P.s.assign((size_t)P.M, -1.0f);
}

static int run(const Problem& P, LaunchFn fn) {
    RadTensor ts[2]{};
    ts[0] = lora_cases::mk((void*)(P.x.data() + (size_t)P.off), RAD_BF16, { P.M, P.n },
                           { (int64_t)P.ld, 1 });
    ts[1] = lora_cases::mk((void*)P.s.data(), RAD_F32, { P.M }, { 1 });
    std::vector<RadParam> p;
    auto add_i = [&](const char* k, long long v) {
        RadParam q{}; q.key = k; q.kind = RAD_P_INT; q.ival = v; p.push_back(q);
    };
    auto add_s = [&](const char* k, const char* v) {
        RadParam q{}; q.key = k; q.kind = RAD_P_STR; q.sval = v; p.push_back(q);
    };
    add_i("M", P.M);
    add_i("n", P.n);
    RadParam q{}; q.key = "eps"; q.kind = RAD_P_F64; q.dval = P.eps; p.push_back(q);
    add_s("dtype", "bf16");
    RadArgs a{};
    a.t = ts; a.n_t = 2; a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1;
    return fn(&a, nullptr);
}

/* The f64 answer a row must sit inside a bound of, and the f32 sqrt of eps an empty row hits. */
static double want_row(const Problem& P, int r) {
    double acc = 0.0;
    for (int c = 0; c < P.n; ++c) {
        const double v = rad_bf16_to_f32(P.x[(size_t)P.off + (size_t)r * P.ld + c]);
        acc += v * v;
    }
    return std::sqrt(acc / (double)P.n + P.eps);
}

static double worst_rel(const Problem& P, const std::vector<float>& got) {
    double worst = 0.0;
    for (int r = 0; r < P.M; ++r) {
        const double w = want_row(P, r);
        if (!std::isfinite(got[(size_t)r])) return 1e300;
        worst = std::max(worst, std::fabs((double)got[(size_t)r] - w) / w);
    }
    return worst;
}

/* libref's host row, through its plugin's exports; null when no libref is installed. */
static LaunchFn load_libref() {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return nullptr;
    const std::string path = std::string(home) + "/kernels/libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return nullptr;
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (!open || open() < 0) return nullptr;
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return nullptr;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (k && k->op && !std::strcmp(k->op, "row_rms") && k->domain == RAD_DOMAIN_HOST)
            return k->launch;
    }
    return nullptr;
}

int main() {
    std::mt19937 rng(0x50edull);
    const LaunchFn ref_row = load_libref();
    std::printf("row_rms: the emulator vs %s\n", ref_row ? "libref's host row and an f64 sum"
                                                         : "an f64 sum (no libref installed)");

    /* n 2560 is the looped adapter's stream width; 1920 and 20480 are not powers of two either,
     * and every row pitch here is a multiple of 8 with the base 16-byte aligned, as rows8 asks. */
    struct Case { int M, n, ld, off, zero_row; };
    const Case cases[] = {
        { 3, 2560, 2560, 0, 1 },       /* dense, with an all-zero row among two live ones */
        { 1, 2560, 2560, 0, -1 },      /* one row on its own */
        { 3, 1920, 1920, 0, -1 },      /* a non-power-of-two n */
        { 3, 20480, 20480, 0, -1 },    /* the entry's concatenated stream width */
        { 3, 2560, 2560 + 64, 8, -1 }, /* a pitched row read from an element offset */
        { 3, 2048, 2048 + 24, 0, -1 }, /* a power-of-two n at a pitched stride */
    };

    for (const Case& c : cases) {
        Problem P;
        P.M = c.M; P.n = c.n; P.ld = c.ld ? c.ld : c.n; P.off = c.off; P.eps = 1e-6;
        build(P, rng, 1.0, c.zero_row);
        const std::string tag = "M " + std::to_string(c.M) + " n " + std::to_string(c.n) +
                                " ld " + std::to_string(P.ld) + " off " + std::to_string(c.off);

        const int rc = run(P, r4d_rad_row_rms);
        ok("row_rms launches, " + tag, rc == RAD_OK, "rc " + std::to_string(rc));
        if (rc != RAD_OK) continue;

        /* Bound: (n + 32) 2^-24 relative on the mean of squares, the f32 strided-and-butterfly
         * sum against the sequential double one, widened for the divide and the root. */
        const double bound = (double)(c.n + 32) * std::ldexp(1.0, -24) + 2e-7;
        const double rel = worst_rel(P, P.s);
        ok("emulator vs f64, " + tag + " (worst rel " + gnum(rel) + ")", rel <= bound,
           "bound " + gnum(bound));

        if (c.zero_row >= 0) {
            /* sqrtf in the kernel and the host's double sqrt can sit an ulp apart. What must hold
             * is that the row is sqrt(eps): not the 0 of an eps left outside the root, not a NaN. */
            const float want = (float)std::sqrt(P.eps);
            const float got = P.s[(size_t)c.zero_row];
            ok("an all-zero row is sqrt(eps), not 0 and not NaN",
               std::isfinite(got) && got != 0.0f &&
               std::fabs(got - want) <= std::numeric_limits<float>::epsilon() * want,
               gnum(got) + " vs " + gnum(want));
        }

        if (ref_row) {
            Problem Q = P;
            Q.s.assign((size_t)Q.M, -1.0f);
            const int rc2 = run(Q, ref_row);
            ok("libref's row launches, " + tag, rc2 == RAD_OK, "rc " + std::to_string(rc2));
            if (rc2 == RAD_OK) {
                double d = 0.0;
                for (int r = 0; r < Q.M; ++r)
                    d = std::max(d, std::fabs((double)Q.s[(size_t)r] - (double)P.s[(size_t)r]) /
                                        std::fabs((double)Q.s[(size_t)r]));
                ok("emulator vs libref, " + tag + " (worst rel " + gnum(d) + ")",
                   d <= 1e-6, "bound 1e-6");
                /* libref is itself held to the same f64 answer, so the comparison above is not
                 * two implementations agreeing on the same mistake. */
                ok("libref vs f64, " + tag, worst_rel(Q, Q.s) <= bound,
                   gnum(worst_rel(Q, Q.s)) + " vs " + gnum(bound));
                /* An all-zero row through libref too: same sqrt(eps), bit for bit. */
                if (c.zero_row >= 0)
                    ok("libref's all-zero row is sqrt(eps) too",
                       Q.s[(size_t)c.zero_row] == (float)std::sqrt(P.eps),
                       gnum(Q.s[(size_t)c.zero_row]));
            }
        }
    }

    /* A row alone and a row in a batch: the grid is one workgroup a row, so the bits match. */
    {
        Problem all;
        all.M = 3; all.n = 2560; all.ld = 2560; all.off = 0; all.eps = 1e-6;
        build(all, rng, 1.0, -1);
        ok("batched row_rms launches", run(all, r4d_rad_row_rms) == RAD_OK);
        for (int r = 0; r < 3; ++r) {
            Problem one;
            one.M = 1; one.n = all.n; one.ld = all.n; one.off = 0; one.eps = all.eps;
            one.x.assign(all.x.begin() + (ptrdiff_t)(r * all.ld),
                         all.x.begin() + (ptrdiff_t)(r * all.ld + all.n));
            one.s.assign(1, -1.0f);
            ok("row alone launches", run(one, r4d_rad_row_rms) == RAD_OK);
            ok("row " + std::to_string(r) + " alone is the same bits as in the batch",
               one.s[0] == all.s[(size_t)r],
               gnum(one.s[0]) + " vs " + gnum(all.s[(size_t)r]));
        }
    }

    /* eps = 0 on a live row: the root of the plain mean of squares, still finite. */
    {
        Problem P;
        P.M = 2; P.n = 2560; P.ld = 2560; P.off = 0; P.eps = 0.0;
        build(P, rng, 3.0, -1);
        ok("eps 0 launches", run(P, r4d_rad_row_rms) == RAD_OK);
        ok("eps 0 still matches the f64 sum", worst_rel(P, P.s) <= 1e-6,
           gnum(worst_rel(P, P.s)));
    }

    std::printf("\nrow_rms: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
