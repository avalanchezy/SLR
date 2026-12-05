/* SLR1 reference decoder in C (Tier A timing, Lemma-1 portability cross-check).
 *
 * Decodes archives written by src/slr (any back-end except pcodec: raw, zstd, zstd byte-shuffled). The replay
 * kernel mirrors src/slr/kernel.py operation by operation; build with -O2 -ffp-contract=off -fno-fast-math
 * (c/build.sh). c/build_negctl.sh builds the A11 negative controls from this same file: FMA-contracted
 * (-O3 -ffp-contract=fast -mfma) and SLR_LIBM_TRIG (libm sin/cos instead of the in-house trig).
 *
 *   slr_decode <in.slr> <out.bin> [reps [warmup]]
 *     decodes the in-memory archive warmup + reps times (default 1 rep, 0 warm-up), times each timed rep, writes
 *     the decoded table of the last rep to out.bin and prints one JSON line (n, F, dtypes, frames, per-rep times).
 *
 * out.bin (all integers little-endian):
 *   "SLRD" | u32 format=1 | u64 n | u32 F | u8 dtype code[F] | per field: u32 len + name bytes
 *   | u8 has_frames | u64 nframes | u64 frames[nframes] | per field in field order: n words of its native width
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "zstd.h"

typedef uint64_t u64;
typedef int64_t i64;

static void die(const char *m) { fprintf(stderr, "error: %s\n", m); exit(2); }
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("oom"); return p; }
static void *xcalloc(size_t n, size_t s) { void *p = calloc(n ? n : 1, s ? s : 1); if (!p) die("oom"); return p; }

/* ------------------------------------------------------------------ reader */
typedef struct { const uint8_t *p; size_t off, len; } Rd;
static uint8_t rd_u8(Rd *r) { if (r->off >= r->len) die("eof"); return r->p[r->off++]; }
static u64 rd_uv(Rd *r) { u64 x = 0; int sh = 0; for (;;) { uint8_t b = rd_u8(r); x |= (u64)(b & 0x7F) << sh; if (!(b & 0x80)) return x; sh += 7; } }
static i64 rd_sv(Rd *r) { u64 z = rd_uv(r); return (i64)(z >> 1) ^ -(i64)(z & 1); }
static const uint8_t *rd_take(Rd *r, size_t n) { if (r->off + n > r->len) die("eof"); const uint8_t *q = r->p + r->off; r->off += n; return q; }

/* dtype codes: 0 u1, 1 i1, 2 u2, 3 i2, 4 u4, 5 i4, 6 u8, 7 i8, 8 f4, 9 f8 */
static const int DTS[10] = {1, 1, 2, 2, 4, 4, 8, 8, 4, 8};
static u64 maskW(int it) { return it == 8 ? ~(u64)0 : (((u64)1 << (8 * it)) - 1); }

typedef struct { int dt; size_t n; u64 *w; } Arr; /* words zero-extended to 64 bits */

static Arr decode_stream(Rd *r) {
    int bid = rd_u8(r), dt = rd_u8(r);
    if (dt > 9) die("dtype");
    size_t n = (size_t)rd_uv(r), len = (size_t)rd_uv(r);
    const uint8_t *pl = rd_take(r, len);
    int it = DTS[dt];
    size_t nb = n * (size_t)it;
    uint8_t *buf = xmalloc(nb);
    if (bid == 0) { if (len != nb) die("raw len"); memcpy(buf, pl, nb); }
    else if (bid == 1 || bid == 2) {
        size_t got = ZSTD_decompress(buf, nb, pl, len);
        if (ZSTD_isError(got) || got != nb) die("zstd");
        if (bid == 2 && it > 1) {
            uint8_t *t = xmalloc(nb);
            for (int b = 0; b < it; b++) { const uint8_t *src = buf + (size_t)b * n; for (size_t i = 0; i < n; i++) t[i * it + b] = src[i]; }
            free(buf); buf = t;
        }
    } else die("backend not supported in C kernel (pcodec)");
    Arr a = {dt, n, xmalloc(n * sizeof(u64))};
    for (size_t i = 0; i < n; i++) { u64 v = 0; memcpy(&v, buf + i * it, it); a.w[i] = v; }
    free(buf);
    return a;
}

/* ------------------------------------------------------------------ float helpers */
static double w2d(u64 w, int dt) {
    switch (dt) {
    case 8: { uint32_t u = (uint32_t)w; float f; memcpy(&f, &u, 4); return (double)f; }
    case 9: { double d; memcpy(&d, &w, 8); return d; }
    case 0: return (double)(uint8_t)w; case 1: return (double)(int8_t)w;
    case 2: return (double)(uint16_t)w; case 3: return (double)(int16_t)w;
    case 4: return (double)(uint32_t)w; case 5: return (double)(int32_t)w;
    case 6: return (double)w; case 7: return (double)(i64)w;
    }
    die("w2d"); return 0;
}
static u64 cast_canon(double p, int dt) { /* kernel.cast_canon */
    if (dt == 8) { float f = (float)p; if (!isfinite(f)) f = 0.0f; uint32_t u; memcpy(&u, &f, 4); return u; }
    if (dt == 9) { if (!isfinite(p)) p = 0.0; u64 u; memcpy(&u, &p, 8); return u; }
    die("cast_canon on int"); return 0;
}

static u64 cast_plain(double p, int dt) { /* numpy astype without canonicalization (LAT replay) */
    if (dt == 8) { float f = (float)p; uint32_t u; memcpy(&u, &f, 4); return u; }
    u64 u; memcpy(&u, &p, 8); return u;
}

/* ------------------------------------------------------------------ word maps */
static u64 key_w(u64 w, int it) { u64 m = maskW(it), s = ((u64)1) << (8 * it - 1); return (w & s) ? ((~(w & (s - 1))) & m) : w; }
static u64 unkey_w(u64 k, int it) { u64 m = maskW(it), s = ((u64)1) << (8 * it - 1); return (k & s) ? (((~k) | s) & m) : k; }
static u64 unzz_w(u64 z, int it) { return ((z >> 1) ^ ((u64)0 - (z & 1))) & maskW(it); }

/* ------------------------------------------------------------------ trig (kernel.sincos) */
static const double INVPIO2 = 6.36619772367581382433e-01, PIO2_1 = 1.57079632673412561417e+00,
                    PIO2_2 = 6.07710050630396597660e-11, PIO2_3 = 2.02226624871116645580e-21;
static const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04,
                    S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
static const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05,
                    C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
static void sincos_k(double x, double *sn, double *cs) {
#ifdef SLR_LIBM_TRIG /* A11 negative control: platform libm instead of the portable in-house kernel */
    *sn = sin(x); *cs = cos(x); return;
#endif
    double k = rint(x * INVPIO2);
    double r = x - k * PIO2_1; r = r - k * PIO2_2; r = r - k * PIO2_3;
    i64 q = isfinite(k) ? (((i64)k) & 3) : 0;
    double z = r * r, p;
    p = S6; p = S5 + z * p; p = S4 + z * p; p = S3 + z * p; p = S2 + z * p; p = S1 + z * p;
    double s = r + (r * z) * p;
    p = C6; p = C5 + z * p; p = C4 + z * p; p = C3 + z * p; p = C2 + z * p; p = C1 + z * p;
    double c = 1.0 + z * ((-0.5) + z * p);
    if (q == 0) { *sn = s; *cs = c; } else if (q == 1) { *sn = c; *cs = -s; }
    else if (q == 2) { *sn = -s; *cs = -c; } else { *sn = -c; *cs = s; }
}

/* ------------------------------------------------------------------ table state */
typedef struct {
    size_t n; int F; int *dt; u64 **col; double **f64;
    u64 *frames; size_t nframes; i64 *fstart; i64 *fid;
    int has_frames, version, mode; size_t *name_off, *name_len; /* names point into the archive buffer */
} T;

static double *get_f64(T *t, int i) {
    if (!t->col[i]) die("parent not decoded");
    if (!t->f64[i]) { t->f64[i] = xmalloc(t->n * sizeof(double)); for (size_t j = 0; j < t->n; j++) t->f64[i][j] = w2d(t->col[i][j], t->dt[i]); }
    return t->f64[i];
}

/* segmentation: kinds none, global, frame, run, group, block, groupn */
typedef struct { int kind; int nf; int f[8]; u64 B; } Seg;
static Seg rd_seg(Rd *r) {
    Seg s; memset(&s, 0, sizeof s); s.kind = rd_u8(r);
    if (s.kind == 3 || s.kind == 6) { s.nf = (int)rd_uv(r); if (s.nf > 8) die("seg fields"); for (int i = 0; i < s.nf; i++) s.f[i] = (int)rd_uv(r); }
    else if (s.kind == 4) { s.nf = 1; s.f[0] = (int)rd_uv(r); }
    else if (s.kind == 5) s.B = rd_uv(r);
    return s;
}
static int cmp_u64(const void *a, const void *b) { u64 x = *(const u64 *)a, y = *(const u64 *)b; return x < y ? -1 : x > y; }
static size_t uniq_index(u64 *key, size_t n, i64 *sid) { /* sorted unique of key, inverse into sid */
    u64 *s = xmalloc(n * sizeof(u64)); memcpy(s, key, n * sizeof(u64)); qsort(s, n, sizeof(u64), cmp_u64);
    size_t m = 0; for (size_t i = 0; i < n; i++) if (i == 0 || s[i] != s[m - 1]) s[m++] = s[i];
    for (size_t i = 0; i < n; i++) { size_t lo = 0, hi = m; while (lo < hi) { size_t mid = (lo + hi) / 2; if (s[mid] < key[i]) lo = mid + 1; else hi = mid; } sid[i] = (i64)lo; }
    free(s); return m;
}
static int LEXF; static u64 **LEXC;
static int cmp_lex(const void *a, const void *b) {
    size_t i = *(const size_t *)a, j = *(const size_t *)b;
    for (int k = 0; k < LEXF; k++) { u64 x = LEXC[k][i], y = LEXC[k][j]; if (x != y) return x < y ? -1 : 1; }
    return 0;
}
static size_t seg_ids(T *t, Seg *s, i64 **out) {
    size_t n = t->n; i64 *sid = NULL; size_t nseg = 0;
    if (s->kind == 0) { *out = NULL; return 0; }
    sid = xmalloc(n * sizeof(i64));
    if (s->kind == 1) { for (size_t i = 0; i < n; i++) sid[i] = 0; nseg = 1; }
    else if (s->kind == 2) { memcpy(sid, t->fid, n * sizeof(i64)); nseg = t->nframes; }
    else if (s->kind == 5) { for (size_t i = 0; i < n; i++) sid[i] = (i64)(i / s->B); nseg = (n + s->B - 1) / s->B; }
    else if (s->kind == 3) {
        i64 c = -1;
        for (size_t i = 0; i < n; i++) {
            int ch = (i == 0);
            for (int k = 0; k < s->nf && !ch; k++) ch = t->col[s->f[k]][i] != t->col[s->f[k]][i - 1];
            c += ch; sid[i] = c;
        }
        nseg = n ? (size_t)(c + 1) : 0;
    } else if (s->kind == 4) { nseg = uniq_index(t->col[s->f[0]], n, sid); }
    else if (s->kind == 6) {
        int bits = 0; for (int k = 0; k < s->nf; k++) bits += 8 * DTS[t->dt[s->f[k]]];
        if (bits <= 64) {
            u64 *key = xcalloc(n, sizeof(u64));
            for (int k = 0; k < s->nf; k++) { int b = 8 * DTS[t->dt[s->f[k]]]; for (size_t i = 0; i < n; i++) key[i] = (b == 64 ? 0 : (key[i] << b)) | t->col[s->f[k]][i]; }
            nseg = uniq_index(key, n, sid); free(key);
        } else { /* lexicographic unique of field tuples (np.unique axis=0) */
            size_t *ord = xmalloc(n * sizeof(size_t)); for (size_t i = 0; i < n; i++) ord[i] = i;
            LEXF = s->nf; LEXC = xmalloc(sizeof(u64 *) * s->nf); for (int k = 0; k < s->nf; k++) LEXC[k] = t->col[s->f[k]];
            qsort(ord, n, sizeof(size_t), cmp_lex);
            i64 g = -1; for (size_t r = 0; r < n; r++) { if (r == 0 || cmp_lex(&ord[r], &ord[r - 1]) != 0) g++; sid[ord[r]] = g; }
            nseg = n ? (size_t)(g + 1) : 0; free(ord); free(LEXC);
        }
    } else die("seg kind");
    *out = sid; return nseg;
}

/* ------------------------------------------------------------------ L1 routes */
static const double POW10[23] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

static u64 *route_decode(Rd *r, int rid, T *t, int f) {
    size_t n = t->n; int dt = t->dt[f], it = DTS[dt]; u64 m = maskW(it);
    u64 *out = xmalloc(n * sizeof(u64));
    switch (rid) {
    case 0: { Arr a = decode_stream(r); for (size_t i = 0; i < n; i++) out[i] = a.w[i] & m; free(a.w); break; } /* RAW */
    case 1: { u64 v = 0; memcpy(&v, rd_take(r, it), it); for (size_t i = 0; i < n; i++) out[i] = v; break; }  /* CONST */
    case 2: { i64 base = rd_sv(r); Arr a = decode_stream(r); /* IFOR */
        for (size_t i = 0; i < n; i++) out[i] = (dt == 6) ? (a.w[i] + (u64)base) : ((u64)((i64)a.w[i] + base) & m);
        free(a.w); break; }
    case 3: { Arr a = decode_stream(r); u64 acc = 0; for (size_t i = 0; i < n; i++) { acc = (acc + unzz_w(a.w[i], it)) & m; out[i] = acc; } free(a.w); break; } /* IDELTA */
    case 4: { i64 base = rd_sv(r); Arr fz = decode_stream(r); Arr rs = decode_stream(r); /* SEGCONST */
        int isint = dt < 8;
        for (size_t i = 0; i < n; i++) {
            u64 first = fz.w[t->fid[i]];
            if (isint) first = (u64)((i64)first + base) & m;
            out[i] = (first + unzz_w(rs.w[i], it)) & m;
        }
        free(fz.w); free(rs.w); break; }
    case 5: { Arr rs = decode_stream(r); for (size_t i = 0; i < n; i++) { u64 ramp = (u64)((i64)i - t->fstart[t->fid[i]]) & m; out[i] = (ramp + unzz_w(rs.w[i], it)) & m; } free(rs.w); break; } /* SEGRAMP */
    case 6: { Arr a = decode_stream(r); u64 k = 0; for (size_t i = 0; i < n; i++) { k = (k + unzz_w(a.w[i], it)) & m; out[i] = unkey_w(k, it); } free(a.w); break; } /* PREV */
    case 7: case 8: { /* LAT / LATD */
        int e = rd_u8(r), delta = rd_u8(r), has_exc = rd_u8(r); u64 g = rd_uv(r); i64 c = rd_sv(r), base = rd_sv(r);
        Arr z = decode_stream(r); u64 K = 0;
        for (size_t i = 0; i < n; i++) {
            if (delta) K += unzz_w(z.w[i], 8); else K = (u64)((i64)z.w[i] + base);
            i64 k = (i64)(K * g + (u64)c);
            double x = (double)k / POW10[e];
            out[i] = cast_plain(x, dt);
        }
        free(z.w);
        if (has_exc) { Arr p = decode_stream(r); Arr w = decode_stream(r); i64 pos = 0; for (size_t j = 0; j < p.n; j++) { pos += (i64)p.w[j]; out[pos] = w.w[j] & m; } free(p.w); free(w.w); }
        break; }
    default: die("route id");
    }
    return out;
}

/* ------------------------------------------------------------------ L2 relations */
static int n_latents(int fam, int op, int npar) {
    if (fam == 0) return 0;
    if (fam == 1) return 1 + npar;
    if (fam == 2) return 2;
    if (fam == 3) return op == 1 ? 2 : 3;
    if (fam == 4) return 1;
    die("fam"); return 0;
}

static u64 *relation_decode(Rd *r, T *t, int tgt) {
    size_t n = t->n; int dt = t->dt[tgt], it = DTS[dt]; u64 m = maskW(it);
    int fam = rd_u8(r), op = rd_u8(r); int npar = (int)rd_uv(r); int par[8];
    if (npar > 8) die("npar");
    for (int i = 0; i < npar; i++) par[i] = (int)rd_uv(r);
    Seg sg = rd_seg(r); int rmap = rd_u8(r); int prec = rd_u8(r); (void)prec;
    int mlat = n_latents(fam, op, npar);
    i64 *sid = NULL; size_t nseg = seg_ids(t, &sg, &sid);
    Arr th = {0, 0, NULL};
    if (mlat) { th = decode_stream(r); if (th.n != (size_t)mlat * nseg) die("latent count"); }
    u64 *p = xmalloc(n * sizeof(u64));
    if (fam == 4) { /* TL lookup: theta in target dtype */
        for (size_t i = 0; i < n; i++) p[i] = th.w[sid[i]] & m;
    } else {
        double *P[8]; for (int i = 0; i < npar; i++) P[i] = get_f64(t, par[i]);
        double *thd = NULL;
        if (mlat) { thd = xmalloc(th.n * sizeof(double)); for (size_t j = 0; j < th.n; j++) thd[j] = w2d(th.w[j], th.dt); }
#define TH(j) (thd[(size_t)(j) * nseg + (size_t)sid[i]])
        for (size_t i = 0; i < n; i++) {
            double v = 0.0;
            if (fam == 0) {
                switch (op) {
                case 0: v = P[0][i]; break;
                case 1: v = P[0][i] + P[1][i]; break;
                case 2: v = P[0][i] - P[1][i]; break;
                case 3: v = P[0][i] * P[1][i]; break;
                case 4: v = P[0][i] / P[1][i]; break;
                case 5: v = (P[0][i] * P[1][i]) / P[2][i]; break;
                case 6: v = -P[0][i]; break;
                case 7: v = (P[0][i] + P[1][i]) + P[2][i]; break;
                case 8: { double q = 1.0 - P[0][i] * P[0][i]; q = q - P[1][i] * P[1][i]; q = q - P[2][i] * P[2][i];
                          q = (q != q) ? q : (q >= 0.0 ? q : 0.0); /* np.maximum(q, 0): NaN propagates; q is never -0 */
                          v = sqrt(q); break; }
                default: die("t0 op");
                }
            } else if (fam == 1) {
                v = TH(0) + TH(1) * P[0][i];
                if (npar > 1) v = v + TH(2) * P[1][i];
            } else if (fam == 2) {
                double d1 = P[0][i], d2 = P[1][i];
                double nn = sqrt(d1 * d1 + d2 * d2);
                double u1 = d1 / nn, u2 = d2 / nn;
                double s = TH(0) * u1 + TH(1) * u2;
                if (npar == 4) s = (P[2][i] * u1 + P[3][i] * u2) + s;
                v = s * u1;
            } else if (fam == 3) {
                double sn, cs; sincos_k(P[npar - 1][i], &sn, &cs);
                if (op == 0) v = (TH(0) + TH(1) * (P[0][i] * cs)) + TH(2) * (P[0][i] * sn);
                else if (op == 1) v = P[0][i] + (TH(0) * cs + TH(1) * sn);
                else v = (TH(0) + TH(1) * cs) + TH(2) * sn;
            }
            p[i] = cast_canon(v, dt);
        }
#undef TH
        free(thd);
    }
    free(th.w);
    u64 *w = xmalloc(n * sizeof(u64));
    if (rmap == 0) { Arr a = decode_stream(r); for (size_t i = 0; i < n; i++) w[i] = (a.w[i] ^ p[i]) & m; free(a.w); }
    else if (rmap == 1) { Arr a = decode_stream(r); for (size_t i = 0; i < n; i++) w[i] = unkey_w((key_w(p[i], it) + unzz_w(a.w[i], it)) & m, it); free(a.w); }
    else if (rmap == 2) {
        Arr sb = decode_stream(r); Arr z = decode_stream(r);
        u64 sgn = ((u64)1) << (8 * it - 1), mk = sgn - 1;
        for (size_t i = 0; i < n; i++) {
            u64 sx = (sb.w[i >> 3] >> (7 - (i & 7))) & 1;
            u64 x = unzz_w(z.w[i], it);
            u64 mag = ((p[i] & mk) + x) & mk;
            u64 s = (p[i] >> (8 * it - 1)) ^ sx;
            w[i] = (mag | (s << (8 * it - 1))) & m;
        }
        free(sb.w); free(z.w);
    } else if (rmap == 3) { Arr a = decode_stream(r); for (size_t i = 0; i < n; i++) w[i] = (p[i] + unzz_w(a.w[i], it)) & m; free(a.w); }
    else die("rmap");
    free(p); free(sid);
    return w;
}

/* ------------------------------------------------------------------ container */
static T *decode_all(const uint8_t *buf, size_t len) {
    Rd r = {buf, 0, len};
    if (len < 6 || memcmp(buf, "SLR1", 4) != 0) die("magic");
    r.off = 4; int version = rd_u8(&r); int mode = rd_u8(&r);
    T *t = xcalloc(1, sizeof(T));
    t->version = version; t->mode = mode;
    t->n = (size_t)rd_uv(&r); t->F = (int)rd_uv(&r);
    t->dt = xmalloc(sizeof(int) * t->F); t->col = xcalloc(t->F, sizeof(u64 *)); t->f64 = xcalloc(t->F, sizeof(double *));
    t->name_off = xmalloc(sizeof(size_t) * t->F); t->name_len = xmalloc(sizeof(size_t) * t->F);
    for (int i = 0; i < t->F; i++) { t->dt[i] = rd_u8(&r); if (t->dt[i] > 9) die("dtype"); }
    for (int i = 0; i < t->F; i++) { size_t l = (size_t)rd_uv(&r); t->name_off[i] = r.off; t->name_len[i] = l; rd_take(&r, l); }
    if (rd_u8(&r)) {
        Arr fr = decode_stream(&r); t->frames = fr.w; t->nframes = fr.n; t->has_frames = 1;
        t->fstart = xmalloc(sizeof(i64) * (t->nframes + 1)); t->fid = xmalloc(sizeof(i64) * (t->n + 1));
        i64 s = 0; size_t row = 0;
        for (size_t k = 0; k < t->nframes; k++) {
            t->fstart[k] = s;
            if (t->frames[k] > (u64)(t->n - row)) die("frames sum");
            for (u64 j = 0; j < t->frames[k]; j++) t->fid[row++] = (i64)k;
            s += (i64)t->frames[k];
        }
        if (row != t->n) die("frames sum");
    }
    if (mode == 1) {
        for (int w = 1; w <= 8; w <<= 1) {
            int cnt = 0; for (int i = 0; i < t->F; i++) cnt += DTS[t->dt[i]] == w;
            if (!cnt) continue;
            Arr a = decode_stream(&r); int j = 0;
            if (a.n != (size_t)cnt * t->n) die("type-split count");
            for (int i = 0; i < t->F; i++) if (DTS[t->dt[i]] == w) { t->col[i] = xmalloc(t->n * sizeof(u64)); memcpy(t->col[i], a.w + (size_t)j * t->n, t->n * sizeof(u64)); j++; }
            free(a.w);
        }
        if (r.off != len) die("trailing bytes");
        return t;
    }
    for (int k = 0; k < t->F; k++) {
        int f = (int)rd_uv(&r); int kind = rd_u8(&r);
        if (f < 0 || f >= t->F) die("field");
        if (kind == 0) { int rid = rd_u8(&r); t->col[f] = route_decode(&r, rid, t, f); }
        else t->col[f] = relation_decode(&r, t, f);
    }
    if (r.off != len) die("trailing bytes");
    return t;
}

static void free_t(T *t) {
    for (int i = 0; i < t->F; i++) { free(t->col[i]); free(t->f64[i]); }
    free(t->col); free(t->f64); free(t->dt); free(t->frames); free(t->fstart); free(t->fid);
    free(t->name_off); free(t->name_len); free(t);
}

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

static void put(FILE *fo, const void *p, size_t n) { if (n && fwrite(p, 1, n, fo) != n) die("write out"); }
static void put_u32(FILE *fo, uint32_t v) { uint8_t b[4]; for (int i = 0; i < 4; i++) b[i] = (uint8_t)(v >> (8 * i)); put(fo, b, 4); }
static void put_u64(FILE *fo, u64 v) { uint8_t b[8]; for (int i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (8 * i)); put(fo, b, 8); }

#ifndef SLR_VARIANT
#define SLR_VARIANT "ref"
#endif
#ifndef SLR_CFLAGS
#define SLR_CFLAGS "unknown"
#endif

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: slr_decode in.slr out.bin [reps [warmup]]\n"); return 2; }
    int reps = argc > 3 ? atoi(argv[3]) : 1; if (reps < 1) reps = 1;
    int warm = argc > 4 ? atoi(argv[4]) : 0; if (warm < 0) warm = 0;
    FILE *fp = fopen(argv[1], "rb"); if (!fp) die("open in");
    fseek(fp, 0, SEEK_END); long len = ftell(fp); fseek(fp, 0, SEEK_SET);
    if (len < 0) die("size");
    uint8_t *buf = xmalloc((size_t)len); if (fread(buf, 1, (size_t)len, fp) != (size_t)len) die("read"); fclose(fp);
    double *ts = xmalloc(sizeof(double) * reps), *srt = xmalloc(sizeof(double) * reps); T *t = NULL;
    for (int k = 0; k < warm + reps; k++) { /* in-memory input; warm-up reps are decoded but not timed */
        if (t) free_t(t);
        double a = now_s(); t = decode_all(buf, (size_t)len); double b = now_s();
        if (k >= warm) ts[k - warm] = b - a;
    }
    memcpy(srt, ts, sizeof(double) * reps); qsort(srt, reps, sizeof(double), cmp_d);
    double med = (reps % 2) ? srt[reps / 2] : 0.5 * (srt[reps / 2 - 1] + srt[reps / 2]);
    FILE *fo = fopen(argv[2], "wb"); if (!fo) die("open out");
    put(fo, "SLRD", 4); put_u32(fo, 1); put_u64(fo, (u64)t->n); put_u32(fo, (uint32_t)t->F);
    for (int i = 0; i < t->F; i++) { uint8_t c = (uint8_t)t->dt[i]; put(fo, &c, 1); }
    for (int i = 0; i < t->F; i++) { put_u32(fo, (uint32_t)t->name_len[i]); put(fo, buf + t->name_off[i], t->name_len[i]); }
    { uint8_t hf = (uint8_t)t->has_frames; put(fo, &hf, 1); }
    put_u64(fo, (u64)t->nframes);
    for (size_t k = 0; k < t->nframes; k++) put_u64(fo, t->frames[k]);
    size_t rawb = 0;
    for (int i = 0; i < t->F; i++) {
        int it = DTS[t->dt[i]]; uint8_t *cb = xmalloc(t->n * (size_t)it);
        for (size_t j = 0; j < t->n; j++) { u64 v = t->col[i][j]; for (int b = 0; b < it; b++) cb[j * it + b] = (uint8_t)(v >> (8 * b)); }
        put(fo, cb, t->n * (size_t)it); free(cb); rawb += (size_t)it * t->n;
    }
    if (fclose(fo) != 0) die("close out");
    printf("{\"variant\":\"%s\",\"cflags\":\"%s\",\"version\":%d,\"mode\":%d,\"n\":%zu,\"F\":%d,\"dtypes\":[",
           SLR_VARIANT, SLR_CFLAGS, t->version, t->mode, t->n, t->F);
    for (int i = 0; i < t->F; i++) printf("%s%d", i ? "," : "", t->dt[i]);
    printf("],\"has_frames\":%d,\"nframes\":%zu,\"archive_bytes\":%ld,\"raw_bytes\":%zu,\"reps\":%d,\"warmup\":%d,\"times\":[",
           t->has_frames, t->nframes, len, rawb, reps, warm);
    for (int k = 0; k < reps; k++) printf("%s%.9f", k ? "," : "", ts[k]);
    printf("],\"decode_s_median\":%.9f,\"decode_s_min\":%.9f,\"MBps_raw\":%.3f}\n", med, srt[0],
           med > 0 ? rawb / 1e6 / med : 0.0);
    free_t(t); free(buf); free(ts); free(srt);
    return 0;
}
