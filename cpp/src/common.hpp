// Shared pieces of the C++ SLR encoder: dtypes, word arrays, varints, SHA-256, back-ends, streams.
// Port of src/slr/{util,backends}.py (frozen reference, FREEZE 23bdf7ea). Every function mirrors the Python
// semantics bit for bit; comments name the Python function it reproduces.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <chrono>

#include "zstd.h"

// optional profile counters (printed with --prof); timing only, never affects output
struct Prof { double t[8] = {0}; long c[8] = {0}; };
enum { PR_Z3, PR_Z9, PR_PCO, PR_LAPACK, PR_FIT, PR_PRED, PR_RES, PR_QB };
inline Prof &prof() { thread_local Prof p; return p; }  // per thread; printed for the main thread
inline double pnow() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct PScope { int k; double t0; PScope(int k_) : k(k_), t0(pnow()) {} ~PScope() { prof().t[k] += pnow() - t0; prof().c[k]++; } };

typedef uint64_t u64;
typedef int64_t i64;
typedef unsigned __int128 u128;
typedef __int128 i128;
typedef std::string Bytes;

[[noreturn]] inline void die(const std::string &m) { fprintf(stderr, "error: %s\n", m.c_str()); exit(2); }

// numpy would raise here (LinAlgError, ...); discovery stages A/B skip the candidate, as Python's try/except does
struct NumpyError : std::runtime_error { using std::runtime_error::runtime_error; };

// ------------------------------------------------------------------ dtypes (util.DTYPES order)
// 0 u1, 1 i1, 2 u2, 3 i2, 4 u4, 5 i4, 6 u8, 7 i8, 8 f4, 9 f8
static const int DTS[10] = {1, 1, 2, 2, 4, 4, 8, 8, 4, 8};
static const char *DTSTR[10] = {"|u1", "|i1", "<u2", "<i2", "<u4", "<i4", "<u8", "<i8", "<f4", "<f8"};
inline u64 maskW(int it) { return it == 8 ? ~(u64)0 : (((u64)1 << (8 * it)) - 1); }
inline int ucode(int it) { return it == 1 ? 0 : it == 2 ? 2 : it == 4 ? 4 : 6; }
inline bool isfdt(int dt) { return dt >= 8; }
inline bool is_signed_int(int dt) { return dt == 1 || dt == 3 || dt == 5 || dt == 7; }
inline i64 sext(u64 w, int it) {
    if (it == 8) return (i64)w;
    int sh = 64 - 8 * it;
    return ((i64)(w << sh)) >> sh;
}
inline u64 zz64(i64 s) { return ((u64)s << 1) ^ (u64)(s >> 63); }

// word array: dtype code + words zero-extended to 64 bits
struct Arr {
    int dt = 0;
    std::vector<u64> w;
    Arr() {}
    Arr(int d, std::vector<u64> &&v) : dt(d), w(std::move(v)) {}
    size_t n() const { return w.size(); }
    int it() const { return DTS[dt]; }
};

inline double w2d(u64 w, int dt) {
    switch (dt) {
    case 8: { uint32_t u = (uint32_t)w; float f; memcpy(&f, &u, 4); return (double)f; }
    case 9: { double d; memcpy(&d, &w, 8); return d; }
    case 0: return (double)(uint8_t)w;
    case 1: return (double)(int8_t)w;
    case 2: return (double)(uint16_t)w;
    case 3: return (double)(int16_t)w;
    case 4: return (double)(uint32_t)w;
    case 5: return (double)(int32_t)w;
    case 6: return (double)w;
    case 7: return (double)(i64)w;
    }
    die("w2d");
}
inline u64 f2w(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline u64 d2w(double d) { u64 u; memcpy(&u, &d, 8); return u; }
inline bool w_isfinite(u64 w, int dt) {
    if (dt == 8) return ((w >> 23) & 0xFF) != 0xFF;
    if (dt == 9) return ((w >> 52) & 0x7FF) != 0x7FF;
    return true;
}

// ------------------------------------------------------------------ varints (util.uvarint / svarint)
inline void put_uv(Bytes &o, u128 x) {
    for (;;) {
        uint8_t b = (uint8_t)(x & 0x7F);
        x >>= 7;
        if (x) o.push_back((char)(b | 0x80));
        else { o.push_back((char)b); return; }
    }
}
// Python: (x << 1) ^ (x >> 127) if x < 0 else x << 1  (arbitrary precision)
inline void put_sv(Bytes &o, i128 x) { put_uv(o, x < 0 ? (u128)(-(x * 2) - 1) : (u128)(x * 2)); }
inline size_t uv_len(u128 x) { size_t k = 1; while (x >>= 7) k++; return k; }
inline void put_lbytes(Bytes &o, const Bytes &b) { put_uv(o, b.size()); o += b; }

// ------------------------------------------------------------------ SHA-256 (hashlib, canonical_rank)
struct Sha256 {
    uint32_t h[8]; uint64_t len = 0; uint8_t buf[64]; size_t bl = 0;
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    Sha256() {
        const uint32_t i[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        memcpy(h, i, sizeof h);
    }
    void block(const uint8_t *p) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
            0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
            0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
            0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
            0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
            0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25), ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22), mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const uint8_t *p, size_t n) {
        len += n;
        while (n) {
            size_t k = std::min(n, 64 - bl);
            memcpy(buf + bl, p, k); bl += k; p += k; n -= k;
            if (bl == 64) { block(buf); bl = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = len * 8;
        uint8_t pad = 0x80; update(&pad, 1);
        uint8_t z = 0; while (bl != 56) update(&z, 1);
        uint8_t L[8]; for (int i = 0; i < 8; i++) L[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(L, 8);
        static const char *hx = "0123456789abcdef";
        std::string s;
        for (int i = 0; i < 8; i++) for (int j = 3; j >= 0; j--) { uint8_t b = (uint8_t)(h[i] >> (8 * j)); s += hx[b >> 4]; s += hx[b & 15]; }
        return s;
    }
};

// ------------------------------------------------------------------ back-ends (backends.py)
extern "C" {
int slr_pco_compress(int dt, const uint8_t *src, size_t n, uint8_t **out, size_t *out_len);
void slr_pco_free(uint8_t *p, size_t len);
}

inline Bytes pack(const std::vector<u64> &w, int it) {
    Bytes b(w.size() * (size_t)it, '\0');
    char *p = &b[0];
    if (it == 8) memcpy(p, w.data(), b.size());
    else for (size_t i = 0; i < w.size(); i++) memcpy(p + i * it, &w[i], it);
    return b;
}
// backends.shuffle: byte plane b holds byte b of every element
inline Bytes shuffle_bytes(const std::vector<u64> &w, int it) {
    size_t n = w.size();
    Bytes b(n * (size_t)it, '\0');
    if (it == 1) { for (size_t i = 0; i < n; i++) b[i] = (char)(uint8_t)w[i]; return b; }
    for (int k = 0; k < it; k++) {
        char *p = &b[(size_t)k * n];
        for (size_t i = 0; i < n; i++) p[i] = (char)(uint8_t)(w[i] >> (8 * k));
    }
    return b;
}

// python-zstandard 0.25 ZstdCompressor(level=L).compress(): content size on, checksum off, dict id on,
// pledged source size, one ZSTD_compressStream2(e_end) call (libzstd 1.5.7)
inline Bytes zstd_compress(const char *src, size_t len, int level) {
    PScope ps(level == 3 ? PR_Z3 : PR_Z9);
    thread_local std::map<int, ZSTD_CCtx *> cc;  // one context per thread and level
    ZSTD_CCtx *&c = cc[level];
    if (!c) {
        c = ZSTD_createCCtx();
        ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, level);
        ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, 1);
        ZSTD_CCtx_setParameter(c, ZSTD_c_checksumFlag, 0);
        ZSTD_CCtx_setParameter(c, ZSTD_c_dictIDFlag, 1);
    }
    ZSTD_CCtx_reset(c, ZSTD_reset_session_only);
    ZSTD_CCtx_setPledgedSrcSize(c, len);
    Bytes out(ZSTD_compressBound(len), '\0');
    ZSTD_inBuffer in = {src, len, 0};
    ZSTD_outBuffer ob = {&out[0], out.size(), 0};
    size_t r = ZSTD_compressStream2(c, &ob, &in, ZSTD_e_end);
    if (ZSTD_isError(r) || r != 0) die(std::string("zstd: ") + (ZSTD_isError(r) ? ZSTD_getErrorName(r) : "incomplete"));
    out.resize(ob.pos);
    return out;
}

struct Policy {
    bool pco = true;
    int level = 9;
};

// backends._encode_with; returns false when the back-end does not apply
inline bool encode_with(int bid, const std::vector<u64> &w, int dt, int level, const Bytes &raw, Bytes &out) {
    int it = DTS[dt];
    if (bid == 0) { out = raw; return true; }
    if (bid == 1) { out = zstd_compress(raw.data(), raw.size(), level); return true; }
    if (bid == 2) {
        if (it == 1) return false;
        Bytes s = shuffle_bytes(w, it);
        out = zstd_compress(s.data(), s.size(), level);
        return true;
    }
    if (bid == 3) {
        if (it < 2 || w.empty()) return false;
        PScope ps(PR_PCO);
        uint8_t *p = nullptr; size_t L = 0;
        if (slr_pco_compress(dt, (const uint8_t *)raw.data(), w.size(), &p, &L) != 0) return false;
        out.assign((const char *)p, L);
        slr_pco_free(p, L);
        return true;
    }
    die("bid");
}

// backends.encode_stream: complete section, smallest allowed back-end (ties: lowest id)
inline Bytes encode_stream(const std::vector<u64> &w, int dt, const Policy &pol, int only = -1) {
    int nb = pol.pco ? 4 : 3;
    int best_bid = -1;
    Bytes best, p;
    Bytes raw = pack(w, DTS[dt]);
    for (int k = 0; k < nb; k++) {
        int bid = only >= 0 ? only : k;
        if (only >= 0 && k > 0) break;
        if (w.empty() && bid != 0) continue;
        if (!encode_with(bid, w, dt, pol.level, raw, p)) continue;
        if (best_bid < 0 || p.size() < best.size()) { best_bid = bid; best.swap(p); }
    }
    if (best_bid < 0) die("encode_stream: no back-end");
    Bytes out;
    out.push_back((char)best_bid);
    out.push_back((char)dt);
    put_uv(out, w.size());
    put_uv(out, best.size());
    out += best;
    return out;
}
inline Bytes encode_stream(const Arr &a, const Policy &pol, int only = -1) { return encode_stream(a.w, a.dt, pol, only); }

// backends.zbytes_shuffled
inline size_t zbytes_shuffled(const std::vector<u64> &w, int dt, int level) {
    Bytes s = shuffle_bytes(w, DTS[dt]);
    return zstd_compress(s.data(), s.size(), level).size();
}

// ------------------------------------------------------------------ util.narrow_unsigned / for_narrow
inline Arr narrow_unsigned(std::vector<u64> &&z) {
    u64 m = 0;
    for (u64 v : z) m = v > m ? v : m;
    int dt = m <= 0xFFu ? 0 : m <= 0xFFFFu ? 2 : m <= 0xFFFFFFFFull ? 4 : 6;
    return Arr(dt, std::move(z));
}
// returns narrowed array; *base = frame of reference (Python int)
inline Arr for_narrow(const std::vector<u64> &w, int dt, i128 *base) {
    size_t n = w.size();
    if (!n) { *base = 0; return Arr(0, {}); }
    std::vector<u64> z(n);
    if (dt == 6) {
        u64 b = w[0];
        for (u64 v : w) b = v < b ? v : b;
        for (size_t i = 0; i < n; i++) z[i] = w[i] - b;
        *base = (i128)b;
    } else {
        int it = DTS[dt];
        bool sg = is_signed_int(dt);
        i64 b = sg ? sext(w[0], it) : (i64)w[0];
        for (size_t i = 0; i < n; i++) { i64 v = sg ? sext(w[i], it) : (i64)w[i]; b = v < b ? v : b; }
        for (size_t i = 0; i < n; i++) { i64 v = sg ? sext(w[i], it) : (i64)w[i]; z[i] = (u64)v - (u64)b; }
        *base = (i128)b;
    }
    return narrow_unsigned(std::move(z));
}
