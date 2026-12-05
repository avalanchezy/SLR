// SLR encoder in C++: port of the frozen Python reference src/slr (FREEZE 23bdf7ea) — routes.py, relations.py,
// kernel.py, wordmaps.py, segment.py, discover.py, planner.py, codec.py, encoder.py. Target: byte-identical
// archives. Build flags must keep IEEE semantics (-ffp-contract=off -fno-fast-math): fits and predictions use the
// same operation order as numpy's elementwise ufuncs. The 2x2..4x4 latent solves and condition numbers call the same
// LAPACK as numpy 2.2.6 (scipy-openblas 0.3.29: dgesv, dgesdd).
#include <chrono>
#include <functional>
#include <mutex>
#include <omp.h>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_set>

#include "common.hpp"

extern "C" {
void scipy_dgesv_64_(const i64 *n, const i64 *nrhs, double *a, const i64 *lda, i64 *ipiv, double *b, const i64 *ldb, i64 *info);
void scipy_dgesdd_64_(const char *jobz, const i64 *m, const i64 *n, double *a, const i64 *lda, double *s, double *u,
                      const i64 *ldu, double *vt, const i64 *ldvt, double *work, const i64 *lwork, i64 *iwork, i64 *info,
                      size_t jobz_len);
}

// parallel loop over [0, n): dynamic schedule; results are written by index, so the output never depends on threads
template <class Fn>
static void pfor(size_t n, Fn fn) {
    std::exception_ptr err = nullptr;
    std::mutex em;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < n; i++) {
        try { fn(i); } catch (...) { std::lock_guard<std::mutex> g(em); if (!err) err = std::current_exception(); }
    }
    if (err) std::rethrow_exception(err);
}

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ================================================================== table / context (codec.Table, codec.Ctx)
struct Table {
    size_t n = 0;
    std::vector<Arr> cols;
    std::vector<std::string> names;
    bool has_frames = false;
    std::vector<i64> frames;
    int F() const { return (int)cols.size(); }
};

struct Ctx {
    size_t n = 0;
    bool has_frames = false;
    const std::vector<i64> *frames = nullptr;
    std::vector<i64> frame_starts, frame_id;
    Policy pol;
    Ctx(size_t n_, const std::vector<i64> *fr, Policy p) : n(n_), pol(p) {
        if (fr) {
            has_frames = true;
            frames = fr;
            frame_starts.resize(fr->size());
            i64 s = 0;
            for (size_t k = 0; k < fr->size(); k++) { frame_starts[k] = s; s += (*fr)[k]; }
            frame_id.reserve(n);
            for (size_t k = 0; k < fr->size(); k++) for (i64 j = 0; j < (*fr)[k]; j++) frame_id.push_back((i64)k);
        }
    }
};

// ================================================================== word maps (wordmaps.py, routes._zz_narrow)
static inline u64 keyw(u64 w, int it) {
    u64 m = maskW(it), s = (u64)1 << (8 * it - 1);
    return (w & s) ? ((~(w & (s - 1))) & m) : w;
}
// in-width zigzag of an unsigned W-bit two's complement value (wordmaps.zigzag and routes._zz_narrow agree)
static inline u64 zzw(u64 d, int it) { return zz64(sext(d & maskW(it), it)); }

// ================================================================== L1 routes (routes.py)
enum { R_RAW, R_CONST, R_IFOR, R_IDELTA, R_SEGCONST, R_SEGRAMP, R_PREV, R_LAT, R_LATD, NROUTES };
static const char *RNAMES[NROUTES] = {"RAW", "CONST", "IFOR", "IDELTA", "SEGCONST", "SEGRAMP", "PREV", "LAT", "LATD"};

static std::optional<Bytes> raw_enc(const Arr &c, const Ctx &ctx) { return encode_stream(c, ctx.pol); }

static std::optional<Bytes> const_enc(const Arr &c, const Ctx &) {
    if (c.n() == 0) return std::nullopt;
    for (u64 v : c.w) if (v != c.w[0]) return std::nullopt;
    Bytes b(c.it(), '\0');
    memcpy(&b[0], &c.w[0], c.it());
    return b;
}

static std::optional<Bytes> ifor_enc(const Arr &c, const Ctx &ctx) {
    if (isfdt(c.dt)) return std::nullopt;
    i128 base;
    Arr z = for_narrow(c.w, c.dt, &base);
    Bytes o;
    put_sv(o, base);
    o += encode_stream(z, ctx.pol);
    return o;
}

static std::optional<Bytes> idelta_enc(const Arr &c, const Ctx &ctx) {
    if (isfdt(c.dt) || c.n() == 0) return std::nullopt;
    int it = c.it();
    u64 m = maskW(it);
    std::vector<u64> z(c.n());
    u64 prev = 0;
    for (size_t i = 0; i < c.n(); i++) { z[i] = zzw((c.w[i] - prev) & m, it); prev = c.w[i]; }
    return encode_stream(narrow_unsigned(std::move(z)), ctx.pol);
}

static std::optional<Bytes> segconst_enc(const Arr &c, const Ctx &ctx) {
    if (!ctx.has_frames || c.n() == 0) return std::nullopt;
    int it = c.it();
    u64 m = maskW(it);
    size_t nf = ctx.frames->size();
    std::vector<u64> first(nf, 0);
    for (size_t k = 0; k < nf; k++) if ((*ctx.frames)[k] > 0) first[k] = c.w[ctx.frame_starts[k]];
    std::vector<u64> res(c.n());
    for (size_t i = 0; i < c.n(); i++) res[i] = zzw((c.w[i] - first[ctx.frame_id[i]]) & m, it);
    Bytes o;
    if (!isfdt(c.dt)) {
        i128 base;
        Arr fz = for_narrow(first, c.dt, &base);
        put_sv(o, base);
        o += encode_stream(fz, ctx.pol);
    } else {
        put_sv(o, 0);
        o += encode_stream(first, ucode(it), ctx.pol);
    }
    o += encode_stream(narrow_unsigned(std::move(res)), ctx.pol);
    return o;
}

static std::optional<Bytes> segramp_enc(const Arr &c, const Ctx &ctx) {
    if (!ctx.has_frames || isfdt(c.dt) || c.n() == 0) return std::nullopt;
    int it = c.it();
    u64 m = maskW(it);
    std::vector<u64> z(c.n());
    for (size_t i = 0; i < c.n(); i++) {
        u64 ramp = (u64)((i64)i - ctx.frame_starts[ctx.frame_id[i]]) & m;
        z[i] = zzw((c.w[i] - ramp) & m, it);
    }
    return encode_stream(narrow_unsigned(std::move(z)), ctx.pol);
}

static std::optional<Bytes> prev_enc(const Arr &c, const Ctx &ctx) {
    if (!isfdt(c.dt) || c.n() == 0) return std::nullopt;
    int it = c.it();
    u64 m = maskW(it);
    std::vector<u64> z(c.n());
    u64 kp = 0;  // key(+0) = 0
    for (size_t i = 0; i < c.n(); i++) { u64 k = keyw(c.w[i], it); z[i] = zzw((k - kp) & m, it); kp = k; }
    return encode_stream(narrow_unsigned(std::move(z)), ctx.pol);
}

// ---------------------------------------------------------------- decimal lattice
static double POW10[23];
static void init_pow10() { for (int e = 0; e < 23; e++) { double x = 1.0; for (int k = 0; k < e; k++) x *= 10.0; POW10[e] = x; } }

// routes._admit for one value: returns ok and k
static inline bool admit1(u64 w, int dt, int e, i64 *kout) {
    double x = w2d(w, dt);
    volatile double prod = x * POW10[e];
    double kf = rint(prod);
    bool ok = std::isfinite(kf) && std::fabs(kf) < 4503599627370496.0;
    i64 k = ok ? (i64)kf : 0;
    *kout = k;
    if (!ok) return false;
    double q = (double)k / POW10[e];
    u64 rec = dt == 8 ? f2w((float)q) : d2w(q);
    return rec == w;
}

// numpy.linspace(0, stop, num).astype(int64) for stop >= 0 (numpy 2.2 function_base.linspace)
static std::vector<i64> linspace_i64(double stop, i64 num) {
    std::vector<i64> out(num);
    if (num == 1) { out[0] = 0; return out; }
    i64 div = num - 1;
    double step = stop / (double)div;
    for (i64 i = 0; i < num; i++) {
        double y;
        if (step == 0.0) { y = ((double)i / (double)div) * stop; }
        else y = (double)i * step;
        y = y + 0.0;
        out[i] = (i64)y;
    }
    out[num - 1] = (i64)stop;
    return out;
}

static int lat_choose_e(const Arr &c) {
    if (!isfdt(c.dt) || c.n() == 0) return -1;
    int emax = c.dt == 8 ? 12 : 18;
    i64 k = std::min<i64>(65536, (i64)c.n());
    std::vector<i64> idx = linspace_i64((double)(c.n() - 1), k);
    bool anyfin = false;
    for (i64 i : idx) if (w_isfinite(c.w[i], c.dt)) { anyfin = true; break; }
    if (!anyfin) return -1;
    std::vector<double> adm;
    for (int e = 0; e <= emax; e++) {
        i64 cnt = 0, kk;
        for (i64 i : idx) cnt += admit1(c.w[i], c.dt, e, &kk);
        adm.push_back((double)cnt / (double)k);
    }
    double best = *std::max_element(adm.begin(), adm.end());
    if (best < 0.5) return -1;
    for (int e = 0; e <= emax; e++) if (adm[e] >= best - 1e-3) return e;
    return -1;
}

static i64 pymod(i64 a, i64 b) { i64 r = a % b; return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r; }

static std::optional<Bytes> lat_enc(const Arr &c, const Ctx &ctx, int e, int delta) {
    if (!isfdt(c.dt) || c.n() == 0) return std::nullopt;
    size_t n = c.n();
    std::vector<i64> k(n);
    std::vector<uint8_t> ok(n);
    size_t nok = 0;
    for (size_t i = 0; i < n; i++) { ok[i] = admit1(c.w[i], c.dt, e, &k[i]); nok += ok[i]; }
    if (!nok) return std::nullopt;
    i64 k0 = 0; bool got = false;
    i64 g = 0;
    for (size_t i = 0; i < n; i++) if (ok[i]) {
        if (!got) { k0 = k[i]; got = true; }
        i64 d = k[i] - k0; d = d < 0 ? -d : d;
        g = std::gcd(g, d);
    }
    if (nok <= 1) g = 0;
    g = g > 0 ? g : 1;
    i64 cc = pymod(k0, g);
    std::vector<i64> Kc(n);
    bool allok = nok == n;
    i64 last = 0; bool have = false;
    for (size_t i = 0; i < n; i++) {
        if (ok[i]) { Kc[i] = (k[i] - cc) / g; last = Kc[i]; have = true; }
        else Kc[i] = have ? last : 0;
    }
    i128 base = 0;
    Arr z;
    if (delta) {
        std::vector<u64> d(n);
        i64 prev = 0;
        for (size_t i = 0; i < n; i++) { d[i] = zz64(Kc[i] - prev); prev = Kc[i]; }
        z = narrow_unsigned(std::move(d));
    } else {
        std::vector<u64> kw(n);
        for (size_t i = 0; i < n; i++) kw[i] = (u64)Kc[i];
        z = for_narrow(kw, 7, &base);
    }
    Bytes o;
    o.push_back((char)e); o.push_back((char)delta); o.push_back((char)(allok ? 0 : 1));
    put_uv(o, (u128)g);
    put_sv(o, cc);
    put_sv(o, base);
    o += encode_stream(z, ctx.pol);
    if (!allok) {
        std::vector<u64> dp, ew;
        i64 pp = 0;
        for (size_t i = 0; i < n; i++) if (!ok[i]) { dp.push_back((u64)((i64)i - pp)); pp = (i64)i; ew.push_back(c.w[i]); }
        o += encode_stream(narrow_unsigned(std::move(dp)), ctx.pol);
        o += encode_stream(ew, ucode(c.it()), ctx.pol);
    }
    return o;
}

// routes.best_root: exact bytes for every applicable route in `allowed` order, smallest wins (ties: first)
static std::optional<std::pair<int, Bytes>> best_root(const Arr &c, const Ctx &ctx, const std::vector<int> &allowed) {
    std::optional<std::pair<int, Bytes>> best;
    bool e_done = false; int e = -1;
    for (int rid : allowed) {
        std::optional<Bytes> p;
        if (rid == R_LAT || rid == R_LATD) {
            if (!e_done) { e = isfdt(c.dt) ? lat_choose_e(c) : -1; e_done = true; }
            if (e < 0) continue;
            p = lat_enc(c, ctx, e, rid == R_LATD ? 1 : 0);
        } else {
            switch (rid) {
            case R_RAW: p = raw_enc(c, ctx); break;
            case R_CONST: p = const_enc(c, ctx); break;
            case R_IFOR: p = ifor_enc(c, ctx); break;
            case R_IDELTA: p = idelta_enc(c, ctx); break;
            case R_SEGCONST: p = segconst_enc(c, ctx); break;
            case R_SEGRAMP: p = segramp_enc(c, ctx); break;
            case R_PREV: p = prev_enc(c, ctx); break;
            }
        }
        if (!p) continue;
        if (!best || p->size() < best->second.size()) best = std::make_pair(rid, std::move(*p));
    }
    return best;
}

// ================================================================== segmentations (segment.py)
enum { S_NONE, S_GLOBAL, S_FRAME, S_RUN, S_GROUP, S_BLOCK, S_GROUPN };
static const char *SKINDS[7] = {"none", "global", "frame", "run", "group", "block", "groupn"};
struct Seg {
    int kind = S_NONE;
    std::vector<i64> a;
    bool operator<(const Seg &o) const { return std::tie(kind, a) < std::tie(o.kind, o.a); }
    bool operator==(const Seg &o) const { return kind == o.kind && a == o.a; }
};
static Seg mkseg(int k, std::vector<i64> a = {}) { Seg s; s.kind = k; s.a = std::move(a); return s; }
static void ser_seg(Bytes &o, const Seg &s) {
    o.push_back((char)s.kind);
    if (s.kind == S_RUN || s.kind == S_GROUPN) { put_uv(o, s.a.size()); for (i64 f : s.a) put_uv(o, (u128)f); }
    else if (s.kind == S_GROUP || s.kind == S_BLOCK) put_uv(o, (u128)s.a[0]);
}
static std::vector<int> key_fields(const Seg &s) {
    if (s.kind == S_RUN || s.kind == S_GROUPN || s.kind == S_GROUP) return std::vector<int>(s.a.begin(), s.a.end());
    return {};
}
static std::string seg_str(const Seg &s) {
    std::string r = SKINDS[s.kind];
    if (!s.a.empty()) { r += "("; for (size_t i = 0; i < s.a.size(); i++) { if (i) r += ","; r += std::to_string(s.a[i]); } r += ")"; }
    return r;
}

struct SegIds { bool none = true; std::vector<i64> sid; i64 nseg = 0; };

// dense ranks of sorted unique keys (np.unique(..., return_inverse=True))
template <class K>
static i64 unique_inverse(const std::vector<K> &key, std::vector<i64> &sid) {
    size_t n = key.size();
    std::vector<uint32_t> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return key[a] < key[b]; });
    sid.assign(n, 0);
    i64 r = -1;
    for (size_t i = 0; i < n; i++) {
        if (i == 0 || key[o[i - 1]] < key[o[i]]) r++;
        sid[o[i]] = r;
    }
    return r + 1;
}

static SegIds seg_ids(const Seg &s, const std::vector<Arr> &cols, size_t n, const std::vector<i64> *frames) {
    SegIds out;
    out.none = false;
    switch (s.kind) {
    case S_NONE: out.none = true; return out;
    case S_GLOBAL: out.sid.assign(n, 0); out.nseg = 1; return out;
    case S_FRAME: {
        if (!frames) die("frame segmentation without frames");
        out.sid.reserve(n);
        for (size_t k = 0; k < frames->size(); k++) for (i64 j = 0; j < (*frames)[k]; j++) out.sid.push_back((i64)k);
        out.nseg = (i64)frames->size();
        return out;
    }
    case S_BLOCK: {
        i64 B = s.a[0];
        out.sid.resize(n);
        for (size_t i = 0; i < n; i++) out.sid[i] = (i64)i / B;
        out.nseg = ((i64)n + B - 1) / B;
        return out;
    }
    case S_RUN: {
        out.sid.resize(n);
        i64 id = -1;
        for (size_t i = 0; i < n; i++) {
            bool ch = i == 0;
            if (!ch) for (i64 f : s.a) if (cols[f].w[i] != cols[f].w[i - 1]) { ch = true; break; }
            id += ch;
            out.sid[i] = id;
        }
        out.nseg = n ? id + 1 : 0;
        return out;
    }
    case S_GROUP: { out.nseg = unique_inverse(cols[s.a[0]].w, out.sid); return out; }
    case S_GROUPN: {
        if (s.a.size() == 2) {
            std::vector<std::pair<u64, u64>> key(n);
            for (size_t i = 0; i < n; i++) key[i] = {cols[s.a[0]].w[i], cols[s.a[1]].w[i]};
            out.nseg = unique_inverse(key, out.sid);
        } else {
            std::vector<std::vector<u64>> key(n);
            for (size_t i = 0; i < n; i++) for (i64 f : s.a) key[i].push_back(cols[f].w[i]);
            out.nseg = unique_inverse(key, out.sid);
        }
        return out;
    }
    }
    die("seg kind");
}

// ================================================================== relations (relations.py)
enum { F_T0, F_T1, F_T2, F_T3, F_TL };
static const char *FAMS[5] = {"T0", "T1", "T2", "T3", "TL"};
static const std::vector<std::vector<std::string>> OPS = {
    {"copy", "add", "sub", "mul", "div", "muldiv", "neg", "sum3", "unit3"}, {"aff"}, {"proj"}, {"polar", "scalar", "harm"}, {"lookup"}};
enum { M_XOR, M_ZULP, M_SULP, M_ZINT };
static const char *RMAPS[4] = {"XOR", "ZULP", "SULP", "ZINT"};
enum { P_F32, P_F64, P_NATIVE };
static const char *PRECS[3] = {"f32", "f64", "native"};
enum { T0_COPY, T0_ADD, T0_SUB, T0_MUL, T0_DIV, T0_MULDIV, T0_NEG, T0_SUM3, T0_UNIT3 };
enum { T3_POLAR, T3_SCALAR, T3_HARM };

struct Inst {
    int fam = 0, op = 0, tgt = 0;
    std::vector<int> par;
    Seg seg;
    int rmap = M_ZULP, prec = P_F32;
    int fit = -1;  // T2 partner field for the projected-domain fit (encoder-only)
};

static int n_latents(const Inst &s) {
    switch (s.fam) {
    case F_T0: return 0;
    case F_T1: return 1 + (int)s.par.size();
    case F_T2: return 2;
    case F_T3: return s.op == T3_SCALAR ? 2 : 3;
    case F_TL: return 1;
    }
    die("fam");
}
static Bytes serialize_inst(const Inst &s) {
    Bytes o;
    o.push_back((char)s.fam); o.push_back((char)s.op);
    put_uv(o, s.par.size());
    for (int p : s.par) put_uv(o, (u128)p);
    ser_seg(o, s.seg);
    o.push_back((char)s.rmap); o.push_back((char)s.prec);
    return o;
}
static std::vector<int> inst_deps(const Inst &s) {
    std::set<int> d(s.par.begin(), s.par.end());
    for (int f : key_fields(s.seg)) d.insert(f);
    return std::vector<int>(d.begin(), d.end());
}
static std::string inst_str(const Inst &s) {
    std::string r = std::string(FAMS[s.fam]) + "/" + OPS[s.fam][s.op] + " par=[";
    for (size_t i = 0; i < s.par.size(); i++) { if (i) r += ","; r += std::to_string(s.par[i]); }
    r += "] seg=" + seg_str(s.seg) + " rmap=" + RMAPS[s.rmap] + " prec=" + PRECS[s.prec];
    if (s.fit >= 0) r += " fit=" + std::to_string(s.fit);
    return r;
}

// ---------------------------------------------------------------- kernel.sincos / unit2
static const double INVPIO2 = 6.36619772367581382433e-01, PIO2_1 = 1.57079632673412561417e+00,
                    PIO2_2 = 6.07710050630396597660e-11, PIO2_3 = 2.02226624871116645580e-21;
static const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04,
                    S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
static const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05,
                    C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
static inline void sincos_k(double x, double *sn, double *cs) {
    double k = rint(x * INVPIO2);
    double r = x - k * PIO2_1;
    r = r - k * PIO2_2;
    r = r - k * PIO2_3;
    i64 q = std::isfinite(k) ? (((i64)k) & 3) : 0;
    double z = r * r, p;
    p = S6; p = S5 + z * p; p = S4 + z * p; p = S3 + z * p; p = S2 + z * p; p = S1 + z * p;
    double s = r + (r * z) * p;
    p = C6; p = C5 + z * p; p = C4 + z * p; p = C3 + z * p; p = C2 + z * p; p = C1 + z * p;
    double c = 1.0 + z * ((-0.5) + z * p);
    if (q == 0) { *sn = s; *cs = c; } else if (q == 1) { *sn = c; *cs = -s; }
    else if (q == 2) { *sn = -s; *cs = -c; } else { *sn = -c; *cs = s; }
}
static inline u64 cast_canon(double p, int dt) {
    if (dt == 8) { float f = (float)p; if (!std::isfinite(f)) f = 0.0f; return f2w(f); }
    if (!std::isfinite(p)) p = 0.0;
    return d2w(p);
}
static inline double np_maximum(double a, double b) { return (a >= b || a != a) ? a : b; }

// ---------------------------------------------------------------- relations.Cache
struct Cache {
    const std::vector<Arr> *colsp = nullptr;
    size_t n = 0;
    const std::vector<i64> *frames = nullptr;
    std::map<int, std::vector<double>> f64m;
    std::map<Seg, SegIds> segm;
    std::map<std::pair<int, int>, std::pair<std::vector<double>, std::vector<double>>> unitm;
    std::map<int, std::pair<std::vector<double>, std::vector<double>>> trigm;
    std::recursive_mutex mu;  // lazily filled maps; std::map references stay valid after insertion
    Cache(const std::vector<Arr> *c, size_t n_, const std::vector<i64> *fr) : colsp(c), n(n_), frames(fr) {}
    virtual ~Cache() {}
    const Arr &col(int i) const { return (*colsp)[i]; }
    const std::vector<double> &f64(int i) {
        std::lock_guard<std::recursive_mutex> g(mu);
        auto it = f64m.find(i);
        if (it != f64m.end()) return it->second;
        const Arr &c = col(i);
        std::vector<double> v(c.n());
        for (size_t j = 0; j < c.n(); j++) v[j] = w2d(c.w[j], c.dt);
        return f64m[i] = std::move(v);
    }
    virtual const SegIds &seg(const Seg &s) {
        std::lock_guard<std::recursive_mutex> g(mu);
        auto it = segm.find(s);
        if (it != segm.end()) return it->second;
        return segm[s] = seg_ids(s, *colsp, n, frames);
    }
    const std::pair<std::vector<double>, std::vector<double>> &unit(int a, int b) {
        std::lock_guard<std::recursive_mutex> g(mu);
        auto k = std::make_pair(a, b);
        auto it = unitm.find(k);
        if (it != unitm.end()) return it->second;
        const auto &d1 = f64(a);
        const auto &d2 = f64(b);
        std::vector<double> u1(n), u2(n);
        for (size_t i = 0; i < n; i++) {
            double nn = sqrt(d1[i] * d1[i] + d2[i] * d2[i]);
            u1[i] = d1[i] / nn; u2[i] = d2[i] / nn;
        }
        return unitm[k] = std::make_pair(std::move(u1), std::move(u2));
    }
    const std::pair<std::vector<double>, std::vector<double>> &trig(int i) {
        std::lock_guard<std::recursive_mutex> g(mu);
        auto it = trigm.find(i);
        if (it != trigm.end()) return it->second;
        const auto &x = f64(i);
        std::vector<double> sn(n), cs(n);
        for (size_t j = 0; j < n; j++) sincos_k(x[j], &sn[j], &cs[j]);
        return trigm[i] = std::make_pair(std::move(sn), std::move(cs));
    }
};

// discover.SampleCache: sampled rows; segment ids from the full table, sliced and relabelled
struct SampleCache : Cache {
    std::vector<Arr> own;
    Cache *full;
    std::vector<i64> idx;
    SampleCache(Cache *f, const std::vector<i64> &ix) : Cache(nullptr, ix.size(), nullptr), full(f), idx(ix) {
        for (size_t c = 0; c < f->colsp->size(); c++) {
            const Arr &a = f->col((int)c);
            std::vector<u64> w(idx.size());
            for (size_t i = 0; i < idx.size(); i++) w[i] = a.w[idx[i]];
            own.emplace_back(a.dt, std::move(w));
        }
        colsp = &own;
    }
    const SegIds &seg(const Seg &s) override {
        std::lock_guard<std::recursive_mutex> g(mu);
        auto it = segm.find(s);
        if (it != segm.end()) return it->second;
        const SegIds &fs = full->seg(s);
        SegIds o;
        if (fs.none) { o.none = true; o.nseg = 0; }
        else {
            o.none = false;
            std::vector<i64> sub(idx.size());
            for (size_t i = 0; i < idx.size(); i++) sub[i] = fs.sid[idx[i]];
            o.nseg = unique_inverse(sub, o.sid);
        }
        return segm[s] = std::move(o);
    }
};

// theta: nseg x m, row-major, stored as words of dtype dt (f4/f8, or the target dtype for TL)
struct Theta { bool none = true; int dt = 8; i64 nseg = 0; int m = 0; std::vector<u64> w; };

// ---------------------------------------------------------------- LAPACK, as numpy.linalg calls it
static bool np_cond_finite_below(double *As, int m, double thr) {  // numpy.linalg.cond(As) < thr, finite
    PScope ps(PR_LAPACK);
    i64 M = m, lda = m, ldu = m, ldvt = m, info = 0, lwork = -1;
    thread_local i64 wq[8] = {0};
    thread_local std::vector<double> work;
    i64 iwork[64];
    double s[8], q = 0, dummy[64];
    if (!wq[m]) {
        scipy_dgesdd_64_("N", &M, &M, As, &lda, s, dummy, &ldu, dummy, &ldvt, &q, &lwork, iwork, &info, 1);
        if (info != 0) throw NumpyError("gesdd query");
        i64 wc = (i64)q; if (wc == 0) wc = 1;
        wq[m] = wc;
    }
    if ((i64)work.size() < wq[m]) work.resize(wq[m]);
    lwork = wq[m];
    scipy_dgesdd_64_("N", &M, &M, As, &lda, s, dummy, &ldu, dummy, &ldvt, work.data(), &lwork, iwork, &info, 1);
    if (info != 0) throw NumpyError("SVD did not converge");
    double r = s[0] / s[m - 1];
    return std::isfinite(r) && r < thr;
}

// relations.fit_theta
static Theta fit_theta(const Inst &s, Cache &cache) {
    PScope ps(PR_FIT);
    int m = n_latents(s);
    const SegIds &sg = cache.seg(s.seg);
    i64 nseg = sg.nseg;
    size_t n = cache.n;
    const std::vector<double> &t = cache.f64(s.tgt);
    std::vector<const std::vector<double> *> P;
    for (int p : s.par) P.push_back(&cache.f64(p));
    const std::vector<double> *partner = s.fit >= 0 ? &cache.f64(s.fit) : nullptr;
    const std::pair<std::vector<double>, std::vector<double>> *un = nullptr, *tr = nullptr;
    if (s.fam == F_T2) un = &cache.unit(s.par[0], s.par[1]);
    if (s.fam == F_T3) tr = &cache.trig(s.par.back());
    std::vector<double> cnt(nseg, 0.0), A((size_t)nseg * m * m, 0.0), b((size_t)nseg * m, 0.0);
    double G[4];
    for (size_t i = 0; i < n; i++) {
        double z;
        if (s.fam == F_T1) {
            z = t[i]; G[0] = 1.0;
            for (size_t k = 0; k < P.size(); k++) G[1 + k] = (*P[k])[i];
        } else if (s.fam == F_T2) {
            double u1 = un->first[i], u2 = un->second[i];
            double base = P.size() == 4 ? ((*P[2])[i] * u1 + (*P[3])[i] * u2) : 0.0;
            if (partner) { z = (t[i] * u1 + (*partner)[i] * u2) - base; G[0] = u1; G[1] = u2; }
            else { z = t[i] - base * u1; G[0] = u1 * u1; G[1] = u2 * u1; }
        } else if (s.fam == F_T3) {
            double sn = tr->first[i], cs = tr->second[i];
            if (s.op == T3_POLAR) { z = t[i]; G[0] = 1.0; G[1] = (*P[0])[i] * cs; G[2] = (*P[0])[i] * sn; }
            else if (s.op == T3_SCALAR) { z = t[i] - (*P[0])[i]; G[0] = cs; G[1] = sn; }
            else { z = t[i]; G[0] = 1.0; G[1] = cs; G[2] = sn; }
        } else die("fit fam");
        bool ok = std::isfinite(z);
        for (int k = 0; k < m; k++) ok = ok && std::isfinite(G[k]);
        if (!ok) { z = 0.0; for (int k = 0; k < m; k++) G[k] = 0.0; }
        i64 sd = sg.sid[i];
        cnt[sd] += ok ? 1.0 : 0.0;
        double *Ab = &A[(size_t)sd * m * m], *bb = &b[(size_t)sd * m];
        for (int a = 0; a < m; a++) {
            volatile double pz = G[a] * z;
            bb[a] += pz;
            for (int c = a; c < m; c++) { volatile double pg = G[a] * G[c]; Ab[a * m + c] += pg; }
        }
    }
    for (i64 sd = 0; sd < nseg; sd++) {
        double *Ab = &A[(size_t)sd * m * m];
        for (int a = 0; a < m; a++) for (int c = a + 1; c < m; c++) Ab[c * m + a] = Ab[a * m + c];
    }
    std::vector<double> th((size_t)nseg * m, 0.0);
    // good segments: cond on the Jacobi-scaled matrices (all of them first: numpy raises if any fails)
    std::vector<i64> good;
    for (i64 sd = 0; sd < nseg; sd++) if (cnt[sd] >= (double)m) good.push_back(sd);
    if (!good.empty()) {
        std::vector<uint8_t> ok2(good.size());
        double As[16];
        for (size_t g = 0; g < good.size(); g++) {
            const double *Ab = &A[(size_t)good[g] * m * m];
            double d[4];
            for (int a = 0; a < m; a++) d[a] = sqrt(np_maximum(Ab[a * m + a], 1e-300));
            // column-major copy of the (symmetric) scaled matrix
            for (int a = 0; a < m; a++) for (int c = 0; c < m; c++) { volatile double dd = d[a] * d[c]; As[c * m + a] = Ab[a * m + c] / dd; }
            ok2[g] = np_cond_finite_below(As, m, 1e12);
        }
        std::vector<i64> idx;
        for (size_t g = 0; g < good.size(); g++) if (ok2[g]) idx.push_back(good[g]);
        std::vector<double> sol(idx.size() * (size_t)m);
        for (size_t g = 0; g < idx.size(); g++) {
            const double *Ab = &A[(size_t)idx[g] * m * m];
            double Af[16], bf[4];
            for (int a = 0; a < m; a++) for (int c = 0; c < m; c++) Af[c * m + a] = Ab[a * m + c];
            for (int a = 0; a < m; a++) bf[a] = b[(size_t)idx[g] * m + a];
            i64 N = m, nrhs = 1, lda = m, ldb = m, info = 0, ipiv[4];
            scipy_dgesv_64_(&N, &nrhs, Af, &lda, ipiv, bf, &ldb, &info);
            if (info > 0) throw NumpyError("Singular matrix");
            if (info < 0) die("dgesv argument");
            for (int a = 0; a < m; a++) sol[g * m + a] = bf[a];
        }
        for (size_t g = 0; g < idx.size(); g++) {
            bool fin = true;
            for (int a = 0; a < m; a++) fin = fin && std::isfinite(sol[g * m + a]);
            for (int a = 0; a < m; a++) th[(size_t)idx[g] * m + a] = fin ? sol[g * m + a] : 0.0;
        }
    }
    Theta T;
    T.none = false; T.nseg = nseg; T.m = m;
    T.dt = s.prec == P_F32 ? 8 : 9;
    T.w.resize(th.size());
    for (size_t j = 0; j < th.size(); j++) {
        if (T.dt == 8) { float f = (float)th[j]; if (!std::isfinite(f)) f = 0.0f; T.w[j] = f2w(f); }
        else { double v = th[j]; if (!std::isfinite(v)) v = 0.0; T.w[j] = d2w(v); }
    }
    return T;
}

// relations.fit_lookup: per-segment mode of the target words; ties -> smallest word
static Theta fit_lookup(const Arr &t, const SegIds &sg) {
    size_t n = t.n();
    std::vector<std::pair<i64, u64>> kv(n);
    for (size_t i = 0; i < n; i++) kv[i] = {sg.sid[i], t.w[i]};
    std::sort(kv.begin(), kv.end());
    Theta T;
    T.none = false; T.nseg = sg.nseg; T.m = 1; T.dt = t.dt;
    T.w.assign(sg.nseg, 0);
    std::vector<i64> bestc(sg.nseg, -1);
    for (size_t i = 0; i < n;) {
        size_t j = i;
        while (j < n && kv[j] == kv[i]) j++;
        i64 sd = kv[i].first, c = (i64)(j - i);
        if (c > bestc[sd]) { bestc[sd] = c; T.w[sd] = kv[i].second; }  // words ascending: first max = smallest word
        i = j;
    }
    return T;
}

static Theta fit(const Inst &s, Cache &cache) {
    if (n_latents(s) == 0) return Theta();
    if (s.fam == F_TL) return fit_lookup(cache.col(s.tgt), cache.seg(s.seg));
    return fit_theta(s, cache);
}

// relations.prediction -> target words
static std::vector<u64> prediction(const Inst &s, Cache &cache, const Theta &th) {
    PScope ps(PR_PRED);
    size_t n = cache.n;
    int dt = cache.col(s.tgt).dt;
    std::vector<u64> p(n);
    const SegIds &sg = cache.seg(s.seg);
    if (s.fam == F_TL) {
        for (size_t i = 0; i < n; i++) p[i] = th.w[sg.sid[i]];
        return p;
    }
    std::vector<const std::vector<double> *> P;
    for (int q : s.par) P.push_back(&cache.f64(q));
    std::vector<double> thd;
    if (!th.none) { thd.resize(th.w.size()); for (size_t j = 0; j < th.w.size(); j++) thd[j] = w2d(th.w[j], th.dt); }
    int m = th.m;
#define TH(j) (thd[(size_t)sg.sid[i] * m + (j)])
    const std::pair<std::vector<double>, std::vector<double>> *un = nullptr, *tr = nullptr;
    if (s.fam == F_T2) un = &cache.unit(s.par[0], s.par[1]);
    if (s.fam == F_T3) tr = &cache.trig(s.par.back());
    for (size_t i = 0; i < n; i++) {
        double v = 0.0;
        if (s.fam == F_T0) {
            switch (s.op) {
            case T0_COPY: v = (*P[0])[i]; break;
            case T0_ADD: v = (*P[0])[i] + (*P[1])[i]; break;
            case T0_SUB: v = (*P[0])[i] - (*P[1])[i]; break;
            case T0_MUL: v = (*P[0])[i] * (*P[1])[i]; break;
            case T0_DIV: v = (*P[0])[i] / (*P[1])[i]; break;
            case T0_MULDIV: { volatile double a = (*P[0])[i] * (*P[1])[i]; v = a / (*P[2])[i]; break; }
            case T0_NEG: v = -(*P[0])[i]; break;
            case T0_SUM3: { volatile double a = (*P[0])[i] + (*P[1])[i]; v = a + (*P[2])[i]; break; }
            case T0_UNIT3: {
                volatile double a0 = (*P[0])[i] * (*P[0])[i]; double q = 1.0 - a0;
                volatile double a1 = (*P[1])[i] * (*P[1])[i]; q = q - a1;
                volatile double a2 = (*P[2])[i] * (*P[2])[i]; q = q - a2;
                v = sqrt(np_maximum(q, 0.0));
                break;
            }
            default: die("t0 op");
            }
        } else if (s.fam == F_T1) {
            volatile double a = TH(1) * (*P[0])[i];
            v = TH(0) + a;
            if (P.size() > 1) { volatile double c = TH(2) * (*P[1])[i]; v = v + c; }
        } else if (s.fam == F_T2) {
            double u1 = un->first[i], u2 = un->second[i];
            volatile double a = TH(0) * u1, c = TH(1) * u2;
            double sv = a + c;
            if (P.size() == 4) { volatile double e = (*P[2])[i] * u1, f = (*P[3])[i] * u2; volatile double vu = e + f; sv = vu + sv; }
            v = sv * u1;
        } else if (s.fam == F_T3) {
            double sn = tr->first[i], cs = tr->second[i];
            if (s.op == T3_POLAR) {
                volatile double rc = (*P[0])[i] * cs, rs = (*P[0])[i] * sn;
                volatile double a = TH(1) * rc, c = TH(2) * rs;
                volatile double h = TH(0) + a;
                v = h + c;
            } else if (s.op == T3_SCALAR) {
                volatile double a = TH(0) * cs, c = TH(1) * sn;
                volatile double h = a + c;
                v = (*P[0])[i] + h;
            } else {
                volatile double a = TH(1) * cs, c = TH(2) * sn;
                volatile double h = TH(0) + a;
                v = h + c;
            }
        }
        p[i] = cast_canon(v, dt);
    }
#undef TH
    return p;
}

// relations.residual_streams
static std::vector<Arr> residual_streams(int rmap, const std::vector<u64> &w, const std::vector<u64> &p, int it) {
    PScope ps(PR_RES);
    size_t n = w.size();
    u64 m = maskW(it);
    std::vector<Arr> out;
    if (rmap == M_ZINT) {
        std::vector<u64> z(n);
        for (size_t i = 0; i < n; i++) z[i] = zzw((w[i] - p[i]) & m, it);
        out.push_back(narrow_unsigned(std::move(z)));
    } else if (rmap == M_XOR) {
        std::vector<u64> z(n);
        for (size_t i = 0; i < n; i++) z[i] = w[i] ^ p[i];
        out.emplace_back(ucode(it), std::move(z));
    } else if (rmap == M_ZULP) {
        std::vector<u64> z(n);
        for (size_t i = 0; i < n; i++) z[i] = zzw((keyw(w[i], it) - keyw(p[i], it)) & m, it);
        out.push_back(narrow_unsigned(std::move(z)));
    } else if (rmap == M_SULP) {
        int W = 8 * it;
        u64 sign = (u64)1 << (W - 1), mk = sign - 1, top = (u64)1 << (W - 2);
        std::vector<u64> sb((n + 7) / 8, 0), z(n);
        for (size_t i = 0; i < n; i++) {
            u64 bit = ((w[i] ^ p[i]) >> (W - 1)) & 1;
            sb[i >> 3] |= bit << (7 - (i & 7));
            u64 dm = ((w[i] & mk) - (p[i] & mk)) & mk;
            u64 sv = (dm & top) ? (dm | sign) : dm;
            z[i] = zzw(sv, it);
        }
        out.emplace_back(0, std::move(sb));
        out.push_back(narrow_unsigned(std::move(z)));
    } else die("rmap");
    return out;
}

static std::vector<u64> theta_T(const Theta &th) {  // ascontiguousarray(theta.T).reshape(-1)
    std::vector<u64> o(th.w.size());
    for (i64 sd = 0; sd < th.nseg; sd++) for (int j = 0; j < th.m; j++) o[(size_t)j * th.nseg + sd] = th.w[(size_t)sd * th.m + j];
    return o;
}

// relations.encode_arc with a given theta
[[maybe_unused]] static Bytes encode_arc(const Inst &s, Cache &cache, const Policy &pol, const Theta &th) {
    std::vector<u64> p = prediction(s, cache, th);
    const Arr &tg = cache.col(s.tgt);
    Bytes out = serialize_inst(s);
    if (!th.none) out += encode_stream(theta_T(th), th.dt, pol);
    for (const Arr &a : residual_streams(s.rmap, tg.w, p, tg.it())) out += encode_stream(a, pol);
    return out;
}

// encode_arc with the latent section already encoded
static Bytes encode_arc_ths(const Inst &s, Cache &cache, const Policy &pol, const Theta &th, const Bytes &ths) {
    std::vector<u64> p = prediction(s, cache, th);
    const Arr &tg = cache.col(s.tgt);
    Bytes out = serialize_inst(s);
    out += ths;
    for (const Arr &a : residual_streams(s.rmap, tg.w, p, tg.it())) out += encode_stream(a, pol);
    return out;
}

// relations.quick_bytes
static size_t quick_bytes(const Inst &s, Cache &cache, int rmap, int level) {
    PScope ps(PR_QB);
    Theta th = fit(s, cache);
    std::vector<u64> p = prediction(s, cache, th);
    const Arr &tg = cache.col(s.tgt);
    size_t b = 0;
    for (const Arr &a : residual_streams(rmap, tg.w, p, tg.it())) b += zbytes_shuffled(a.w, a.dt, level);
    if (!th.none) b += zbytes_shuffled(theta_T(th), th.dt, level);
    return b;
}

// ================================================================== discovery (discover.py, DEFAULT config)
struct Cfg {
    i64 sampleA = 16384, sampleB = 65536, blocks = 16, keepA = 4, keepB = 3;
    double margin = 0.98, min_run = 4.0;
    i64 max_groups = 256;
    double seg_max_frac = 0.25;
    i64 natural_min_len = 16, max_lookup = 4096, keepTL = 8, block = 1024, levelA = 3;
    double angle_bound = 6.2832 + 0.01;
};

static std::vector<i64> sample_index(i64 n, i64 size, i64 blocks) {
    std::vector<i64> out;
    if (n <= size) { out.resize(n); std::iota(out.begin(), out.end(), 0); return out; }
    i64 bl = size / blocks;
    std::vector<i64> starts = linspace_i64((double)(n - bl), blocks);
    for (i64 s : starts) for (i64 j = 0; j < bl; j++) out.push_back(s + j);
    return out;
}

static std::vector<int> canonical_rank(const Table &t) {
    struct K { std::string dts, h; int i; };
    std::vector<K> keys;
    for (int i = 0; i < t.F(); i++) {
        const Arr &c = t.cols[i];
        size_t st = std::max<size_t>(1, c.n() / 65536);
        std::vector<u64> sub;
        for (size_t j = 0; j < c.n(); j += st) sub.push_back(c.w[j]);
        Bytes b = pack(sub, c.it());
        Sha256 h; h.update((const uint8_t *)b.data(), b.size());
        keys.push_back({DTSTR[c.dt], h.hex(), i});
    }
    std::vector<int> order(t.F());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return std::tie(keys[a].dts, keys[a].h, keys[a].i) < std::tie(keys[b].dts, keys[b].h, keys[b].i); });
    std::vector<int> rk(t.F());
    for (int r = 0; r < t.F(); r++) rk[order[r]] = r;
    return rk;
}

// number of distinct values, saturating just above `cap`
static size_t n_unique_capped(const std::vector<u64> &w, size_t step, size_t cap) {
    std::unordered_set<u64> s;
    for (size_t j = 0; j < w.size(); j += step) { s.insert(w[j]); if (s.size() > cap) break; }
    return s.size();
}

struct Discovery {
    std::map<int, std::vector<std::pair<Inst, Bytes>>> arcs;  // target -> [(inst, arc bytes)]
    std::vector<int> arc_order;                                // dict order of targets
    i64 evalA = 0, evalB = 0, evalC = 0;
    std::vector<int> floats, discrete, runkeys, groupable, ints, angle_like;
    std::vector<Seg> segs;
    Seg nat;
};

static bool tuple_less(const std::vector<i64> &a, const std::vector<i64> &b) { return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end()); }

static Discovery discover(const Table &T, const Policy &pol, const Cfg &cfg) {
    Discovery D;
    size_t n = T.n;
    Cache full(&T.cols, n, T.has_frames ? &T.frames : nullptr);
    // ---- field_types
    for (int i = 0; i < T.F(); i++) {
        const Arr &c = T.cols[i];
        bool cst = true;
        for (u64 v : c.w) if (v != c.w[0]) { cst = false; break; }
        if (n == 0 || cst) continue;
        size_t step = std::max<size_t>(1, n / 200000);
        if (isfdt(c.dt)) {
            bool anyf = false;
            for (u64 v : c.w) if (w_isfinite(v, c.dt)) { anyf = true; break; }
            if (anyf) D.floats.push_back(i);
            if ((i64)n_unique_capped(c.w, step, cfg.max_groups) <= cfg.max_groups) {
                i64 nu = (i64)n_unique_capped(c.w, 1, cfg.max_groups);
                if (2 <= nu && nu <= cfg.max_groups) D.groupable.push_back(i);
            }
        } else {
            D.ints.push_back(i);
            i64 nu = (i64)n_unique_capped(c.w, step, cfg.max_groups);
            if (nu <= cfg.max_groups) {
                nu = (i64)n_unique_capped(c.w, 1, cfg.max_groups);
                if (2 <= nu && nu <= cfg.max_groups) { D.discrete.push_back(i); D.groupable.push_back(i); }
            }
            i64 runs = 1;
            for (size_t j = 1; j < n; j++) runs += c.w[j] != c.w[j - 1];
            if ((double)n / (double)runs >= cfg.min_run) D.runkeys.push_back(i);
        }
    }
    std::vector<int> rk = canonical_rank(T);
    auto cs = [&](std::vector<int> &L) { std::sort(L.begin(), L.end(), [&](int a, int b) { return rk[a] < rk[b]; }); };
    cs(D.floats); cs(D.discrete); cs(D.runkeys); cs(D.groupable); cs(D.ints);
    auto segkey = [&](const Seg &s) {
        std::vector<i64> v;
        for (i64 x : s.a) v.push_back((s.kind == S_RUN || s.kind == S_GROUP || s.kind == S_GROUPN) ? rk[x] : x);
        return std::make_pair(std::string(SKINDS[s.kind]), v);
    };
    // ---- seg_candidates
    {
        std::vector<Seg> S;
        S.push_back(mkseg(S_GLOBAL));
        if (T.has_frames) S.push_back(mkseg(S_FRAME));
        S.push_back(mkseg(S_BLOCK, {cfg.block}));
        for (int f : D.runkeys) S.push_back(mkseg(S_RUN, {f}));
        for (size_t a = 0; a < D.runkeys.size(); a++) for (size_t b = a + 1; b < D.runkeys.size(); b++) S.push_back(mkseg(S_RUN, {D.runkeys[a], D.runkeys[b]}));
        for (int f : D.discrete) S.push_back(mkseg(S_GROUP, {f}));
        std::vector<std::pair<Seg, i64>> out;
        std::vector<std::pair<i64, std::vector<i64>>> seen;
        double lim = std::max(1.0, cfg.seg_max_frac * (double)n);
        for (const Seg &s : S) {
            const SegIds &sg = full.seg(s);
            if ((double)sg.nseg > lim) continue;
            std::vector<i64> smp;
            size_t st = std::max<size_t>(1, n / 4096);
            for (size_t j = 0; j < n; j += st) smp.push_back(sg.sid[j]);
            auto sig = std::make_pair(sg.nseg, smp);
            bool dup = std::find(seen.begin(), seen.end(), sig) != seen.end();
            if (s.kind != S_GLOBAL && dup) continue;
            if (!dup) seen.push_back(sig);
            out.push_back({s, sg.nseg});
        }
        D.nat = mkseg(S_GLOBAL);
        i64 bestk = -1;
        for (auto &pr : out) {
            if (pr.first.kind == S_GLOBAL) continue;
            if ((double)n / (double)std::max<i64>(pr.second, 1) >= (double)cfg.natural_min_len) {
                if (pr.second > bestk) { bestk = pr.second; D.nat = pr.first; }
            }
        }
        for (auto &pr : out) D.segs.push_back(pr.first);
    }
    Policy zpol; zpol.pco = false;
    std::vector<i64> idxA = sample_index((i64)n, cfg.sampleA, cfg.blocks), idxB = sample_index((i64)n, cfg.sampleB, cfg.blocks);
    SampleCache cA(&full, idxA), cB(&full, idxB);
    for (int f : D.floats) {
        const Arr &c = cB.col(f);
        size_t nf = 0;
        double mx = 0.0; float mxf = 0.0f;
        for (u64 v : c.w) if (w_isfinite(v, c.dt)) {
            nf++;
            if (c.dt == 8) { float x; uint32_t u = (uint32_t)v; memcpy(&x, &u, 4); x = fabsf(x); mxf = std::max(mxf, x); }
            else { double x = fabs(w2d(v, 9)); mx = std::max(mx, x); }
        }
        if (!((double)nf / (double)c.n() > 0.9)) continue;
        bool within = c.dt == 8 ? (mxf <= (float)cfg.angle_bound) : (mx <= cfg.angle_bound);  // NEP 50: compared in the column dtype
        if (within) D.angle_like.push_back(f);
    }
    Ctx ctxB(idxB.size(), nullptr, zpol);
    std::map<int, size_t> rootB;
    for (int t : D.floats) {
        auto rb = best_root(cB.col(t), ctxB, {R_RAW, R_CONST, R_LAT, R_LATD, R_PREV});
        rootB[t] = rb ? rb->second.size() : cB.col(t).n() * cB.col(t).it();
    }
    std::map<int, std::vector<Inst>> survivors;
    std::vector<int> surv_order;
    auto rkpar = [&](const std::vector<int> &par) { std::vector<i64> v; for (int p : par) v.push_back(rk[p]); return v; };
    for (int t : D.floats) {
        std::vector<int> others;
        for (int f : D.floats) if (f != t) others.push_back(f);
        // ---- stage A
        struct Sc { size_t b; int fam, op; std::vector<int> par; };
        std::vector<Sc> kept;
        for (int fam = 0; fam < 5; fam++) {
            std::vector<std::pair<int, std::vector<int>>> st;  // (op, par) in itertools order
            if (fam == F_T0) {
                size_t K = others.size();
                for (int a : others) st.push_back({T0_COPY, {a}});
                for (size_t a = 0; a < K; a++) for (size_t b = a + 1; b < K; b++) { st.push_back({T0_ADD, {others[a], others[b]}}); st.push_back({T0_MUL, {others[a], others[b]}}); }
                for (size_t a = 0; a < K; a++) for (size_t b = 0; b < K; b++) if (a != b) { st.push_back({T0_SUB, {others[a], others[b]}}); st.push_back({T0_DIV, {others[a], others[b]}}); }
                for (size_t a = 0; a < K; a++) for (size_t b = a + 1; b < K; b++) for (int c : others) if (c != others[a] && c != others[b]) st.push_back({T0_MULDIV, {others[a], others[b], c}});
                for (size_t a = 0; a < K; a++) for (size_t b = a + 1; b < K; b++) for (size_t c = b + 1; c < K; c++) {
                    st.push_back({T0_SUM3, {others[a], others[b], others[c]}});
                    st.push_back({T0_UNIT3, {others[a], others[b], others[c]}});
                }
            } else if (fam == F_T1) {
                for (int a : others) st.push_back({0, {a}});
                for (size_t a = 0; a < others.size(); a++) for (size_t b = a + 1; b < others.size(); b++) st.push_back({0, {others[a], others[b]}});
            } else if (fam == F_T2) {
                for (int d1 : others) for (int d2 : others) if (d1 != d2) {
                    st.push_back({0, {d1, d2}});
                    std::vector<int> rest;
                    for (int f : others) if (f != d1 && f != d2) rest.push_back(f);
                    for (int v1 : rest) for (int v2 : rest) if (v1 != v2) st.push_back({0, {d1, d2, v1, v2}});
                }
            } else if (fam == F_T3) {
                for (int phi : D.angle_like) {
                    if (phi == t) continue;
                    st.push_back({T3_HARM, {phi}});
                    for (int rho : others) if (rho != phi) { st.push_back({T3_POLAR, {rho, phi}}); st.push_back({T3_SCALAR, {rho, phi}}); }
                }
            }
            std::vector<Sc> scored;
            std::vector<Seg> levels;
            if (fam == F_T0) levels = {mkseg(S_NONE)};
            else if (!(D.nat == mkseg(S_GLOBAL))) levels = {mkseg(S_GLOBAL), D.nat};
            else levels = {mkseg(S_GLOBAL)};
            std::vector<uint8_t> hv(st.size(), 0);
            std::vector<size_t> bv(st.size(), 0);
            std::vector<i64> ev(st.size(), 0);
            pfor(st.size(), [&](size_t q) {
                Inst base; base.fam = fam; base.op = st[q].first; base.tgt = t; base.par = st[q].second; base.rmap = M_ZULP; base.prec = P_F32;
                for (const Seg &s : levels) {
                    Inst in = base; in.seg = s;
                    size_t b;
                    try { b = quick_bytes(in, cA, M_ZULP, (int)cfg.levelA); } catch (const NumpyError &) { continue; }
                    ev[q]++;
                    if (!hv[q] || b < bv[q]) { bv[q] = b; hv[q] = 1; }
                }
            });
            for (size_t q = 0; q < st.size(); q++) {
                D.evalA += ev[q];
                if (hv[q]) scored.push_back({bv[q], fam, st[q].first, st[q].second});
            }
            std::stable_sort(scored.begin(), scored.end(), [&](const Sc &x, const Sc &y) {
                if (x.b != y.b) return x.b < y.b;
                const std::string &ox = OPS[x.fam][x.op], &oy = OPS[y.fam][y.op];
                if (ox != oy) return ox < oy;
                return tuple_less(rkpar(x.par), rkpar(y.par));
            });
            for (size_t k = 0; k < scored.size() && (i64)k < cfg.keepA; k++) kept.push_back(scored[k]);
        }
        // ---- stage B
        std::vector<std::pair<size_t, Inst>> candB;
        {
            std::vector<Inst> jobs;
            for (const Sc &k : kept) {
                std::vector<Seg> levels = k.fam == F_T0 ? std::vector<Seg>{mkseg(S_NONE)} : D.segs;
                for (const Seg &s : levels) {
                    Inst in; in.fam = k.fam; in.op = k.op; in.tgt = t; in.par = k.par; in.rmap = M_ZULP; in.prec = P_F32; in.seg = s;
                    jobs.push_back(in);
                }
            }
            std::vector<uint8_t> okj(jobs.size(), 0);
            std::vector<size_t> bj(jobs.size(), 0);
            pfor(jobs.size(), [&](size_t q) {
                try { bj[q] = quick_bytes(jobs[q], cB, M_ZULP, 9); okj[q] = 1; } catch (const NumpyError &) {}
            });
            for (size_t q = 0; q < jobs.size(); q++) if (okj[q]) { D.evalB++; candB.push_back({bj[q], jobs[q]}); }
        }
        std::stable_sort(candB.begin(), candB.end(), [&](const std::pair<size_t, Inst> &x, const std::pair<size_t, Inst> &y) {
            if (x.first != y.first) return x.first < y.first;
            const Inst &a = x.second, &b = y.second;
            if (a.fam != b.fam) return a.fam < b.fam;
            const std::string &oa = OPS[a.fam][a.op], &ob = OPS[b.fam][b.op];
            if (oa != ob) return oa < ob;
            std::vector<i64> pa = rkpar(a.par), pb = rkpar(b.par);
            if (pa != pb) return tuple_less(pa, pb);
            auto ka = segkey(a.seg), kb = segkey(b.seg);
            if (ka.first != kb.first) return ka.first < kb.first;
            return tuple_less(ka.second, kb.second);
        });
        std::vector<Inst> out;
        std::vector<std::tuple<int, int, std::vector<int>>> seen;
        for (auto &cb : candB) {
            if (!((double)cb.first <= cfg.margin * (double)rootB[t])) continue;
            auto k = std::make_tuple(cb.second.fam, cb.second.op, cb.second.par);
            if (std::find(seen.begin(), seen.end(), k) != seen.end()) continue;
            seen.push_back(k);
            out.push_back(cb.second);
            if ((i64)out.size() >= cfg.keepB) break;
        }
        survivors[t] = out;
        surv_order.push_back(t);
    }
    // ---- TL lookups for integer targets
    {
        std::vector<Seg> gsegs;
        for (int g : D.groupable) gsegs.push_back(mkseg(S_GROUP, {g}));
        for (size_t a = 0; a < D.groupable.size(); a++) for (size_t b = a + 1; b < D.groupable.size(); b++) {
            Seg sp = mkseg(S_GROUPN, {D.groupable[a], D.groupable[b]});
            if (full.seg(sp).nseg <= cfg.max_lookup) gsegs.push_back(sp);
        }
        for (int t : D.ints) {
            auto rb = best_root(cB.col(t), ctxB, {R_RAW, R_CONST, R_IFOR, R_IDELTA});
            size_t root_t = rb ? rb->second.size() : cB.col(t).n() * cB.col(t).it();
            std::vector<std::pair<size_t, Inst>> cand;
            for (const Seg &sp : gsegs) {
                if (std::find(sp.a.begin(), sp.a.end(), (i64)t) != sp.a.end()) continue;
                Inst in; in.fam = F_TL; in.op = 0; in.tgt = t; in.seg = sp; in.rmap = M_ZINT; in.prec = P_NATIVE;
                cand.push_back({0, in});
            }
            pfor(cand.size(), [&](size_t q) { cand[q].first = quick_bytes(cand[q].second, cB, M_ZINT, 9); });
            D.evalB += (i64)cand.size();
            std::stable_sort(cand.begin(), cand.end(), [&](const std::pair<size_t, Inst> &x, const std::pair<size_t, Inst> &y) {
                if (x.first != y.first) return x.first < y.first;
                auto ka = segkey(x.second.seg), kb = segkey(y.second.seg);
                if (ka.first != kb.first) return ka.first < kb.first;
                return tuple_less(ka.second, kb.second);
            });
            std::vector<Inst> keep;
            for (auto &c : cand) if ((double)c.first <= cfg.margin * (double)root_t) keep.push_back(c.second);
            if ((i64)keep.size() > cfg.keepTL) keep.resize(cfg.keepTL);
            if (!survivors.count(t)) surv_order.push_back(t);
            survivors[t] = keep;
        }
    }
    // ---- stage C: exact full-data arcs
    struct CTask { int t; size_t j; Inst v; std::vector<std::pair<Inst, Bytes>> out; };
    std::vector<CTask> tasks;
    for (int t : surv_order) {
        D.arc_order.push_back(t);
        D.arcs[t];
        const auto &sv = survivors[t];
        for (size_t j = 0; j < sv.size(); j++) {
            const Inst &inst = sv[j];
            std::vector<int> partners = {-1};
            if (inst.fam == F_T2) for (int f : D.floats) if (f != t && std::find(inst.par.begin(), inst.par.end(), f) == inst.par.end()) partners.push_back(f);
            for (int pt : partners) { Inst v = inst; v.fit = pt; tasks.push_back({t, j, v, {}}); }
        }
    }
    pfor(tasks.size(), [&](size_t q) {
        CTask &k = tasks[q];
        Theta th = fit(k.v, full);
        std::vector<int> rms = k.v.fam != F_TL ? std::vector<int>{M_XOR, M_ZULP, M_SULP} : std::vector<int>{M_ZINT, M_XOR};
        Bytes ths = th.none ? Bytes() : encode_stream(theta_T(th), th.dt, pol);  // shared by the rmaps (same bytes)
        for (int rm : rms) {
            Inst v2 = k.v; v2.rmap = rm;
            k.out.push_back({v2, encode_arc_ths(v2, full, pol, th, ths)});
        }
    });
    for (size_t q = 0; q < tasks.size();) {
        size_t r = q;
        bool have = false;
        std::pair<Inst, Bytes> best;
        while (r < tasks.size() && tasks[r].t == tasks[q].t && tasks[r].j == tasks[q].j) {
            for (auto &ia : tasks[r].out) {
                D.evalC++;
                if (!have || ia.second.size() < best.second.size()) { best = std::move(ia); have = true; }
            }
            r++;
        }
        D.arcs[tasks[q].t].push_back(std::move(best));
        q = r;
    }
    return D;
}

// ================================================================== planner (planner.py)
typedef std::vector<std::pair<size_t, std::vector<int>>> ArcW;  // (weight, deps)

static bool is_acyclic(const std::map<int, std::vector<int>> &choice) {
    std::map<int, int> state;
    std::function<bool(int)> visit = [&](int f) -> bool {
        int s = state.count(f) ? state[f] : 0;
        if (s == 1) return false;
        if (s == 2) return true;
        state[f] = 1;
        auto it = choice.find(f);
        if (it != choice.end()) for (int d : it->second) if (!visit(d)) return false;
        state[f] = 2;
        return true;
    };
    for (auto &kv : choice) if (!visit(kv.first)) return false;
    return true;
}

static size_t solve_greedy(const std::map<int, size_t> &root_w, const std::map<int, ArcW> &arcs, std::map<int, int> &sel) {
    sel.clear();
    for (auto &kv : root_w) sel[kv.first] = -1;
    std::vector<std::tuple<i64, int, int, std::vector<int>>> cand;
    for (auto &kv : arcs) for (size_t i = 0; i < kv.second.size(); i++) {
        if (kv.second[i].first < root_w.at(kv.first)) cand.push_back({(i64)kv.second[i].first - (i64)root_w.at(kv.first), kv.first, (int)i, kv.second[i].second});
    }
    std::sort(cand.begin(), cand.end());
    std::map<int, std::vector<int>> deps;
    for (auto &c : cand) {
        int f = std::get<1>(c);
        if (sel[f] != -1) continue;
        auto trial = deps;
        trial[f] = std::get<3>(c);
        if (is_acyclic(trial)) { deps = trial; sel[f] = std::get<2>(c); }
    }
    size_t total = 0;
    for (auto &kv : root_w) total += sel[kv.first] == -1 ? kv.second : arcs.at(kv.first)[sel[kv.first]].first;
    return total;
}

static size_t solve_dp(const std::map<int, size_t> &root_w, const std::map<int, ArcW> &arcs, std::map<int, int> &sel, int max_r = 22) {
    std::vector<int> fields;
    for (auto &kv : root_w) fields.push_back(kv.first);
    std::vector<int> R;
    for (int f : fields) { auto it = arcs.find(f); if (it != arcs.end() && !it->second.empty()) R.push_back(f); }
    if ((int)R.size() > max_r) return solve_greedy(root_w, arcs, sel);
    std::map<int, int> pos;
    for (size_t i = 0; i < R.size(); i++) pos[R[i]] = (int)i;
    struct Opt { size_t w; int i; u64 mask; };
    std::vector<std::vector<Opt>> opts(R.size());
    for (size_t r = 0; r < R.size(); r++) {
        int f = R[r];
        std::vector<Opt> lst = {{root_w.at(f), -1, 0}};
        const ArcW &a = arcs.at(f);
        for (size_t i = 0; i < a.size(); i++) {
            u64 mask = 0;
            for (int x : a[i].second) { auto it = pos.find(x); if (it != pos.end()) mask |= (u64)1 << it->second; }
            if ((mask >> pos[f]) & 1) continue;
            lst.push_back({a[i].first, (int)i, mask});
        }
        std::stable_sort(lst.begin(), lst.end(), [](const Opt &x, const Opt &y) { return std::tie(x.w, x.i) < std::tie(y.w, y.i); });
        opts[r] = lst;
    }
    u64 full = R.empty() ? 0 : (((u64)1 << R.size()) - 1);
    const size_t INF = (size_t)-1;
    std::vector<size_t> best(full + 1, INF);
    std::vector<std::pair<int, int>> arg(full + 1, {-1, -1});
    best[0] = 0;
    for (u64 S = 1; S <= full; S++) {
        size_t bS = INF; std::pair<int, int> aS = {-1, -1};
        u64 s = S;
        while (s) {
            u64 low = s & (~s + 1);
            int j = __builtin_ctzll(low);
            s ^= low;
            u64 P = S ^ low;
            if (best[P] == INF) continue;
            for (const Opt &o : opts[j]) {
                if ((o.mask & ~P) == 0) {
                    size_t c = best[P] + o.w;
                    if (c < bS) { bS = c; aS = {j, o.i}; }
                    break;
                }
            }
        }
        best[S] = bS; arg[S] = aS;
    }
    sel.clear();
    for (int f : fields) sel[f] = -1;
    u64 S = full;
    while (S) { auto a = arg[S]; sel[R[a.first]] = a.second; S ^= (u64)1 << a.first; }
    size_t total = best[full];
    for (int f : fields) if (!pos.count(f)) total += root_w.at(f);
    return total;
}

static std::vector<int> topo_order(int F, const std::map<int, std::vector<int>> &deps) {
    std::vector<int> order, remaining(F);
    std::iota(remaining.begin(), remaining.end(), 0);
    std::set<int> done;
    while (!remaining.empty()) {
        bool prog = false;
        for (size_t k = 0; k < remaining.size(); k++) {
            int f = remaining[k];
            bool ready = true;
            auto it = deps.find(f);
            if (it != deps.end()) for (int d : it->second) if (!done.count(d)) { ready = false; break; }
            if (ready) { order.push_back(f); done.insert(f); remaining.erase(remaining.begin() + k); prog = true; break; }
        }
        if (!prog) die("cycle");
    }
    return order;
}

// ================================================================== container (codec.py) and encoder (encoder.py)
static Bytes header(const Table &t, int mode, const Policy &pol) {
    Bytes h = "SLR1";
    h.push_back((char)1); h.push_back((char)mode);
    put_uv(h, t.n); put_uv(h, (u128)t.F());
    for (const Arr &c : t.cols) h.push_back((char)c.dt);
    for (const std::string &nm : t.names) put_lbytes(h, nm);
    if (!t.has_frames) h.push_back('\0');
    else {
        h.push_back('\1');
        std::vector<u64> fr(t.frames.size());
        for (size_t k = 0; k < fr.size(); k++) fr[k] = (u64)t.frames[k];
        h += encode_stream(narrow_unsigned(std::move(fr)), pol);
    }
    return h;
}
static Bytes typesplit(const Table &t, const Policy &pol) {
    Bytes o = header(t, 1, pol);
    for (int w : {1, 2, 4, 8}) {
        std::vector<u64> cat;
        bool any = false;
        for (const Arr &c : t.cols) if (c.it() == w) { any = true; cat.insert(cat.end(), c.w.begin(), c.w.end()); }
        if (any) o += encode_stream(cat, ucode(w), pol, w > 1 ? 2 : 1);
    }
    return o;
}

struct Report {
    size_t bytes = 0, plan_bytes = 0, fallback_bytes = 0, header_bytes = 0, roots_only = 0;
    int mode = 0;
    double t_roots = 0, t_disc = 0, t_plan = 0, t_total = 0;
    std::vector<std::string> fields;
    std::map<int, size_t> root_w;
    std::map<int, std::vector<std::pair<std::string, size_t>>> alts;
    i64 evalA = 0, evalB = 0, evalC = 0;
};

// M-schema program file (.prog, written by bench/cpp_identity.py from config/programs/*.json via make_program.load_program):
// one instance per line: tgt fam op npar par... segkind nargs args... rmap prec fit(-1 = none)
static std::vector<Inst> read_program(const std::string &path) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) die("cannot open program " + path);
    std::vector<Inst> out;
    long long v;
    auto rd = [&]() -> long long { if (fscanf(f, "%lld", &v) != 1) die("bad program file"); return v; };
    while (fscanf(f, "%lld", &v) == 1) {
        Inst s; s.tgt = (int)v; s.fam = (int)rd(); s.op = (int)rd();
        int np = (int)rd();
        for (int k = 0; k < np; k++) s.par.push_back((int)rd());
        s.seg.kind = (int)rd();
        int na = (int)rd();
        for (int k = 0; k < na; k++) s.seg.a.push_back(rd());
        s.rmap = (int)rd(); s.prec = (int)rd(); s.fit = (int)rd();
        out.push_back(s);
    }
    fclose(f);
    return out;
}

static Bytes encode_table(const Table &T, const Policy &pol, bool relations, Report &rep, bool greedy = false,
                          const std::vector<Inst> *program = nullptr) {
    double t0 = now_s();
    int F = T.F();
    Ctx ctx(T.n, T.has_frames ? &T.frames : nullptr, pol);
    std::vector<int> all;
    for (int r = 0; r < NROUTES; r++) all.push_back(r);
    std::map<int, std::pair<int, Bytes>> roots;
    std::map<int, size_t> root_w;
    {
        std::vector<int> evec(F, -1);
        pfor(F, [&](size_t f) { if (isfdt(T.cols[f].dt)) evec[f] = lat_choose_e(T.cols[f]); });
        std::vector<std::optional<Bytes>> pay((size_t)F * NROUTES);
        pfor(pay.size(), [&](size_t q) {
            int f = (int)(q / NROUTES), rid = (int)(q % NROUTES);
            const Arr &c = T.cols[f];
            switch (rid) {
            case R_RAW: pay[q] = raw_enc(c, ctx); break;
            case R_CONST: pay[q] = const_enc(c, ctx); break;
            case R_IFOR: pay[q] = ifor_enc(c, ctx); break;
            case R_IDELTA: pay[q] = idelta_enc(c, ctx); break;
            case R_SEGCONST: pay[q] = segconst_enc(c, ctx); break;
            case R_SEGRAMP: pay[q] = segramp_enc(c, ctx); break;
            case R_PREV: pay[q] = prev_enc(c, ctx); break;
            case R_LAT: case R_LATD: if (evec[f] >= 0) pay[q] = lat_enc(c, ctx, evec[f], rid == R_LATD ? 1 : 0); break;
            }
        });
        for (int f = 0; f < F; f++) {
            int br = -1;
            for (int rid : all) {
                auto &p = pay[(size_t)f * NROUTES + rid];
                if (p && (br < 0 || p->size() < pay[(size_t)f * NROUTES + br]->size())) br = rid;
            }
            roots[f] = {br, std::move(*pay[(size_t)f * NROUTES + br])};
            root_w[f] = uv_len((u128)f) + 2 + roots[f].second.size();
        }
    }
    double t1 = now_s();
    Discovery D;
    if (relations && program) {  // encoder.encode_table(program=...): frozen structures, latents/residuals fitted per file
        Cache full(&T.cols, T.n, T.has_frames ? &T.frames : nullptr);
        std::vector<Bytes> arcs(program->size());
        pfor(program->size(), [&](size_t q) {
            const Inst &in = (*program)[q];
            Theta th = fit(in, full);
            Bytes ths = th.none ? Bytes() : encode_stream(theta_T(th), th.dt, pol);
            arcs[q] = encode_arc_ths(in, full, pol, th, ths);
        });
        for (size_t q = 0; q < program->size(); q++) D.arcs[(*program)[q].tgt].push_back({(*program)[q], std::move(arcs[q])});
    } else if (relations) D = discover(T, pol, Cfg());
    double t2 = now_s();
    std::map<int, ArcW> arc_w;
    for (auto &kv : D.arcs) {
        if (kv.second.empty()) continue;
        ArcW lst;
        for (auto &ia : kv.second) lst.push_back({uv_len((u128)kv.first) + 1 + ia.second.size(), inst_deps(ia.first)});
        arc_w[kv.first] = lst;
    }
    std::map<int, int> sel;
    size_t total = greedy ? solve_greedy(root_w, arc_w, sel) : solve_dp(root_w, arc_w, sel);
    std::map<int, std::vector<int>> deps;
    for (int f = 0; f < F; f++) deps[f] = sel[f] >= 0 ? arc_w[f][sel[f]].second : std::vector<int>();
    std::vector<int> order = topo_order(F, deps);
    Bytes body;
    for (int f : order) {
        Bytes e;
        put_uv(e, (u128)f);
        if (sel[f] >= 0) {
            const auto &ia = D.arcs[f][sel[f]];
            e.push_back('\1'); e += ia.second;
            rep.fields.push_back("{\"field\":" + std::to_string(f) + ",\"kind\":\"rel\",\"inst\":\"" + inst_str(ia.first) + "\",\"bytes\":" + std::to_string(e.size()) + "}");
        } else {
            e.push_back('\0'); e.push_back((char)roots[f].first); e += roots[f].second;
            rep.fields.push_back("{\"field\":" + std::to_string(f) + ",\"kind\":\"root\",\"route\":\"" + RNAMES[roots[f].first] + "\",\"bytes\":" + std::to_string(e.size()) + "}");
        }
        body += e;
    }
    Bytes hdr = header(T, 0, pol);
    Bytes plan = hdr + body;
    if (plan.size() != hdr.size() + total) die("plan size mismatch");
    Bytes fb = typesplit(T, pol);
    double t3 = now_s();
    rep.mode = plan.size() <= fb.size() ? 0 : 1;
    rep.plan_bytes = plan.size(); rep.fallback_bytes = fb.size(); rep.header_bytes = hdr.size();
    rep.roots_only = hdr.size();
    for (auto &kv : root_w) rep.roots_only += kv.second;
    rep.root_w = root_w;
    for (auto &kv : D.arcs) for (auto &ia : kv.second) rep.alts[kv.first].push_back({inst_str(ia.first), uv_len((u128)kv.first) + 1 + ia.second.size()});
    rep.evalA = D.evalA; rep.evalB = D.evalB; rep.evalC = D.evalC;
    rep.t_roots = t1 - t0; rep.t_disc = t2 - t1; rep.t_plan = t3 - t2; rep.t_total = t3 - t0;
    Bytes out = rep.mode == 0 ? plan : fb;
    rep.bytes = out.size();
    return out;
}

// ================================================================== I/O and CLI
// .slrt table file (written by bench/export_tables.py):
//   "SLRT" u32 version(1) | u64 n | u32 F | per field: u8 dtype code, u32 name length, name bytes
//   | u8 has_frames [u64 nframes, nframes x i64] | per field: n x itemsize little-endian bytes
static Table read_table(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    auto rd = [&](void *p, size_t k) { if (k && fread(p, 1, k, f) != k) die("short read " + path); };
    char mg[4]; rd(mg, 4);
    if (memcmp(mg, "SLRT", 4)) die("bad magic " + path);
    uint32_t ver, F; u64 n;
    rd(&ver, 4); rd(&n, 8); rd(&F, 4);
    Table t;
    t.n = n;
    std::vector<int> dts(F);
    for (uint32_t i = 0; i < F; i++) {
        uint8_t dt; uint32_t L;
        rd(&dt, 1); rd(&L, 4);
        std::string nm(L, '\0');
        rd(L ? &nm[0] : nullptr, L);
        dts[i] = dt; t.names.push_back(nm);
    }
    uint8_t hf; rd(&hf, 1);
    t.has_frames = hf != 0;
    if (t.has_frames) { u64 nf; rd(&nf, 8); t.frames.resize(nf); rd(t.frames.data(), nf * 8); }
    std::vector<uint8_t> buf;
    for (uint32_t i = 0; i < F; i++) {
        int it = DTS[dts[i]];
        buf.resize(n * it);
        rd(buf.data(), buf.size());
        std::vector<u64> w(n, 0);
        if (it == 8) memcpy(w.data(), buf.data(), n * 8);
        else for (size_t j = 0; j < n; j++) memcpy(&w[j], buf.data() + j * it, it);
        t.cols.emplace_back(dts[i], std::move(w));
    }
    fclose(f);
    return t;
}

static std::string sha256_hex(const Bytes &b) { Sha256 h; h.update((const uint8_t *)b.data(), b.size()); return h.hex(); }

int main(int argc, char **argv) {
    init_pow10();
    std::string in, out, rep_path, policy = "pco", prog_path;
    bool relations = true, greedy = false, do_prof = false;
    int reps = 1, warmup = 0, threads = 1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) die("missing value for " + a); return std::string(argv[++i]); };
        if (a == "--in") in = nx();
        else if (a == "--out") out = nx();
        else if (a == "--report") rep_path = nx();
        else if (a == "--policy") policy = nx();
        else if (a == "--l1") relations = false;
        else if (a == "--greedy") greedy = true;
        else if (a == "--reps") reps = std::stoi(nx());
        else if (a == "--warmup") warmup = std::stoi(nx());
        else if (a == "--prof") do_prof = true;
        else if (a == "--threads") threads = std::stoi(nx());
        else if (a == "--program") prog_path = nx();
        else die("unknown argument " + a);
    }
    if (in.empty()) die("usage: slr_encode --in t.slrt [--out a.slr] [--report r.json] [--policy pco|zstd] [--l1] [--reps R --warmup W]");
    omp_set_num_threads(threads);
    omp_set_max_active_levels(1);
    Policy pol; pol.pco = policy == "pco";
    if (policy != "pco" && policy != "zstd") die("policy must be pco or zstd");
    double tl0 = now_s();
    Table T = read_table(in);
    double t_load = now_s() - tl0;
    std::vector<Inst> program;
    if (!prog_path.empty()) program = read_program(prog_path);
    std::vector<double> times;
    Bytes arc; Report rep;
    for (int r = 0; r < warmup + reps; r++) {
        Report rr;
        double a = now_s();
        Bytes b = encode_table(T, pol, relations, rr, greedy, prog_path.empty() ? nullptr : &program);
        double e = now_s() - a;
        if (r >= warmup) times.push_back(e);
        if (r == 0) { arc = std::move(b); rep = rr; }
        else if (b.size() != arc.size() || b != arc) die("non-deterministic output across repeats");
    }
    if (!out.empty()) { FILE *f = fopen(out.c_str(), "wb"); if (!f || fwrite(arc.data(), 1, arc.size(), f) != arc.size()) die("write " + out); fclose(f); }
    size_t raw = 0;
    for (const Arr &c : T.cols) raw += c.n() * c.it();
    std::string js = "{\"n\":" + std::to_string(T.n) + ",\"F\":" + std::to_string(T.F()) + ",\"raw_bytes\":" + std::to_string(raw) +
                     ",\"bytes\":" + std::to_string(rep.bytes) + ",\"mode\":" + std::to_string(rep.mode) +
                     ",\"plan_bytes\":" + std::to_string(rep.plan_bytes) + ",\"fallback_bytes\":" + std::to_string(rep.fallback_bytes) +
                     ",\"header_bytes\":" + std::to_string(rep.header_bytes) + ",\"roots_only_bytes\":" + std::to_string(rep.roots_only) +
                     ",\"archive_sha256\":\"" + sha256_hex(arc) + "\",\"policy\":\"" + policy + "\",\"threads\":" + std::to_string(threads) + ",\"relations\":" + (relations ? "true" : "false") +
                     ",\"load_seconds\":" + std::to_string(t_load) + ",\"encode_seconds\":[";
    for (size_t i = 0; i < times.size(); i++) { if (i) js += ","; char b[32]; snprintf(b, sizeof b, "%.6f", times[i]); js += b; }
    char tb[160];
    snprintf(tb, sizeof tb, "],\"t_roots\":%.6f,\"t_discover\":%.6f,\"t_plan\":%.6f,", rep.t_roots, rep.t_disc, rep.t_plan);
    js += tb;
    js += "\"evalA\":" + std::to_string(rep.evalA) + ",\"evalB\":" + std::to_string(rep.evalB) + ",\"evalC\":" + std::to_string(rep.evalC) + ",\"fields\":[";
    for (size_t i = 0; i < rep.fields.size(); i++) { if (i) js += ","; js += rep.fields[i]; }
    js += "],\"root_bytes\":{";
    bool first = true;
    for (auto &kv : rep.root_w) { if (!first) js += ","; first = false; js += "\"" + std::to_string(kv.first) + "\":" + std::to_string(kv.second); }
    js += "},\"alternatives\":{";
    first = true;
    for (auto &kv : rep.alts) {
        if (!first) js += ",";
        first = false;
        js += "\"" + std::to_string(kv.first) + "\":[";
        for (size_t i = 0; i < kv.second.size(); i++) { if (i) js += ","; js += "{\"inst\":\"" + kv.second[i].first + "\",\"bytes\":" + std::to_string(kv.second[i].second) + "}"; }
        js += "]";
    }
    js += "}}\n";
    if (!rep_path.empty()) { FILE *f = fopen(rep_path.c_str(), "w"); if (!f) die("write report"); fputs(js.c_str(), f); fclose(f); }
    else fputs(js.c_str(), stdout);
    if (do_prof) {
        const char *nm[8] = {"zstd3", "zstd9", "pco", "lapack", "fit", "pred", "resid", "quick_bytes"};
        for (int k = 0; k < 8; k++) fprintf(stderr, "PROF %-12s %8.3fs %8ld calls\n", nm[k], prof().t[k], prof().c[k]);
    }
    return 0;
}
