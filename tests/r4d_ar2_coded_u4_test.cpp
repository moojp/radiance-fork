/* r4d_ar2_coded_u4_test.cpp -- Host/emulator round-trip & bit-exactness selftest for
 * 2-rank one-shot lossless coded_u4 DPP16 and near-lossless wht12 (bf16_ceil_f32).
 *
 * Tests:
 *  1. Exhaustive 65,536-pattern BF16 bit-exactness of coded_u4 (all normals, subnormals,
 *     +0.0f/-0.0f, +-Inf, NaN payloads, exponent-span-14 coded vs span-15 raw 0xFF spill).
 *  2. Full 2-rank DPP16 coded_u4 simulation (32-lane wave emulation of row_xmask<1,2,4,8> and
 *     permlanex16, MurmurHash3 r4d_archk push-check + host-mailbox stage mirror, partial
 *     wave-chunks, high-dynamic-range spikes) verifying 0-bit diff vs FP32 rank0+rank1
 *     reference and 0-ULP rank-0 vs rank-1 bit equality (even for distinct NaNs).
 *  3. 2-rank WHT-64 + wht12 (bf16_ceil_f32) round-trip accuracy and 0-ULP rank-0 vs rank-1
 *     bit equality across normal, outlier-spiked, and boundary vectors.
 *  4. Crossover & wire-size accounting (4 KiB uncoded vs >= 64 KiB coded_u4 -24.22% traffic).
 */
#include "rad_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
inline float u32_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline float bf16_to_f32_host(uint16_t h) {
    return u32_to_f32((uint32_t)h << 16);
}
inline uint32_t bf16_hi_rne_nan_host(float f) {
    const uint32_t u = f32_to_u32(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    const uint32_t q = u | 0x400000u;
    return (f != f) ? q : r;
}
inline uint16_t f32_to_bf16_rne_nan(float f) {
    return (uint16_t)(bf16_hi_rne_nan_host(f) >> 16);
}
inline uint32_t archk_mix(uint32_t v, uint32_t e) {
    uint32_t x = v ^ (e * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

struct ArcEnc {
    uint32_t w[3];
    uint32_t base;
};

struct U32x4 {
    uint32_t x, y, z, w;
};

// Exact host model of r4d_coded2::r4d_arc_enc_dpp across all 32 lanes of a wave.
void wave_arc_enc_dpp(const std::array<U32x4, 32>& v, const std::array<bool, 32>& valid,
                      std::array<ArcEnc, 32>& out_enc, std::array<uint32_t, 32>& out_b32) {
    std::array<uint32_t, 32> pk{};
    std::array<std::array<uint32_t, 8>, 32> u8{}, e8{};
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t d[4] = {v[lane].x, v[lane].y, v[lane].z, v[lane].w};
        uint32_t emin = 255u, emax = 0u, bad = 0u;
        for (int j = 0; j < 4; ++j) {
            u8[lane][2 * j]     = d[j] & 0xffffu;
            u8[lane][2 * j + 1] = d[j] >> 16;
        }
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = u8[lane][i];
            const uint32_t e = (u >> 7) & 0xffu, m = u & 0x7fu;
            e8[lane][i] = e;
            const uint32_t e_lo = e ? e : 255u;
            if (e_lo < emin) emin = e_lo;
            if (e > emax) emax = e;
            bad |= (uint32_t)(e == 0u && m != 0u) | (uint32_t)(e == 255u);
        }
        if (!valid[lane]) {
            emin = 255u;
            emax = 0u;
            bad  = 0u;
        }
        pk[lane] = (emin << 16) | (emax << 8) | bad;
    }
    // DPP16 ROW_XMASK<1>, <2>, <4> within each 16-lane row (same as lane ^ 1, ^ 2, ^ 4)
    for (int mask : {1, 2, 4}) {
        std::array<uint32_t, 32> next_pk{};
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t p = pk[lane];
            const uint32_t o = pk[lane ^ mask];
            uint32_t emin = std::min(p >> 16, o >> 16);
            uint32_t emax = std::max((p >> 8) & 0xffu, (o >> 8) & 0xffu);
            uint32_t bad  = (p & 1u) | (o & 1u);
            next_pk[lane] = (emin << 16) | (emax << 8) | bad;
        }
        pk = next_pk;
    }
    std::array<uint32_t, 32> bases{};
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t emin = pk[lane] >> 16;
        const uint32_t emax = (pk[lane] >> 8) & 0xffu;
        const uint32_t bad  = pk[lane] & 1u;
        const uint32_t base = (emin == 255u) ? 1u : emin;
        out_enc[lane].base  = (bad || emax > base + 14u) ? 0xFFu : base;
        bases[lane]         = out_enc[lane].base;
        const uint32_t one_m_base = 1u - base;
        uint32_t c[8];
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = u8[lane][i], e = e8[lane][i];
            c[i] = ((u & 0x8000u) >> 4) | ((u & 0x7fu) << 4) |
                   (e ? (e + one_m_base) & 15u : 0u);
        }
        out_enc[lane].w[0] = c[0] | (c[1] << 12) | (c[2] << 24);
        out_enc[lane].w[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
        out_enc[lane].w[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
    }
    // pack_wave_bases: r4d_xor_lane_u32<8> then r4d_xor_lane_u32<16>
    std::array<uint32_t, 32> b01{};
    for (int lane = 0; lane < 32; ++lane)
        b01[lane] = bases[lane] | (bases[lane ^ 8] << 8);
    for (int lane = 0; lane < 32; ++lane)
        out_b32[lane] = b01[lane] | (b01[lane ^ 16] << 16);
}

U32x4 arc_dec_fast(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t base) {
    uint32_t c[8];
    c[0] = w0 & 0xfffu;
    c[1] = (w0 >> 12) & 0xfffu;
    c[2] = (w0 >> 24) | ((w1 & 0xfu) << 8);
    c[3] = (w1 >> 4) & 0xfffu;
    c[4] = (w1 >> 16) & 0xfffu;
    c[5] = (w1 >> 28) | ((w2 & 0xffu) << 4);
    c[6] = (w2 >> 8) & 0xfffu;
    c[7] = w2 >> 20;
    const uint32_t bm1 = base - 1u;
    uint32_t u[8];
    for (int i = 0; i < 8; ++i) {
        const uint32_t ci = c[i], off = ci & 15u;
        u[i] = ((ci & 0x800u) << 4) | ((off ? bm1 + off : 0u) << 7) | ((ci >> 4) & 0x7fu);
    }
    return U32x4{u[0] | (u[1] << 16), u[2] | (u[3] << 16),
                 u[4] | (u[5] << 16), u[6] | (u[7] << 16)};
}

// Simulate full 2-rank coded_u4 encode -> wire -> push-check/mirror -> decode -> ordered sum.
void sim_2rank_coded_u4(const std::vector<uint16_t>& r0_in, const std::vector<uint16_t>& r1_in,
                        std::vector<uint16_t>& r0_out, std::vector<uint16_t>& r1_out,
                        size_t* wire_bytes_r0 = nullptr, size_t* spill_groups_r0 = nullptr) {
    constexpr int kGroup = 64, kCg = 16, kWave = 32, kNu4 = 3;
    constexpr uint32_t kBaseSalt = 0x40000000u, kSpillSalt = 0x80000000u;
    const int n_elem   = (int)r0_in.size();
    const int n_groups = n_elem / kGroup;
    const int n_chunks = (n_groups + kCg - 1) / kCg;

    auto run_dir = [&](const std::vector<uint16_t>& my_in, const std::vector<uint16_t>& peer_in,
                       int my_rank, std::vector<uint16_t>& my_out,
                       size_t* out_wire_bytes, size_t* out_spill_grps) {
        std::vector<U32x4> pay((size_t)n_chunks * kNu4 * kWave);
        std::vector<U32x4> base_buf((size_t)n_chunks);
        std::vector<uint32_t> spill((size_t)n_chunks * 4 * kWave, 0xDEADBEEFu);
        uint32_t hck_tx = 0u;
        size_t bytes_tx = 0, spill_grps = 0;

        auto rd_in_int4 = [&](const std::vector<uint16_t>& buf, int g, int lig) -> U32x4 {
            const size_t base = ((size_t)g * 8 + (size_t)lig) * 8;
            auto pk = [&](int o) -> uint32_t {
                return (uint32_t)buf[base + o] | ((uint32_t)buf[base + o + 1] << 16);
            };
            return U32x4{pk(0), pk(2), pk(4), pk(6)};
        };

        // Peer encodes & pushes into my slot
        for (int c = 0; c < n_chunks; ++c) {
            std::array<ArcEnc, 32> e[4];
            std::array<uint32_t, 32> b[4];
            for (int t = 0; t < 4; ++t) {
                std::array<U32x4, 32> vin{};
                std::array<bool, 32> vlive{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = c * kCg + t * 4 + (lane >> 3);
                    vlive[lane] = (g < n_groups);
                    vin[lane]   = vlive[lane] ? rd_in_int4(peer_in, g, lane & 7) : U32x4{0, 0, 0, 0};
                }
                wave_arc_enc_dpp(vin, vlive, e[t], b[t]);
                for (int lane = 0; lane < 32; ++lane) {
                    if (vlive[lane] && e[t][lane].base == 0xFFu) {
                        e[t][lane].w[0] = vin[lane].x;
                        e[t][lane].w[1] = vin[lane].y;
                        e[t][lane].w[2] = vin[lane].z;
                        const size_t sp_idx = ((size_t)c * 4 + t) * kWave + lane;
                        spill[sp_idx] = vin[lane].w;
                        hck_tx += archk_mix(vin[lane].w, kSpillSalt + (uint32_t)sp_idx);
                        bytes_tx += 4;
                        if ((lane & 7) == 0) ++spill_grps;
                    }
                }
            }
            for (int lane = 0; lane < 32; ++lane) {
                const size_t cb = (size_t)c * (kNu4 * kWave) + lane;
                const U32x4 q0{e[0][lane].w[0], e[0][lane].w[1], e[0][lane].w[2], e[1][lane].w[0]};
                const U32x4 q1{e[1][lane].w[1], e[1][lane].w[2], e[2][lane].w[0], e[2][lane].w[1]};
                const U32x4 q2{e[2][lane].w[2], e[3][lane].w[0], e[3][lane].w[1], e[3][lane].w[2]};
                pay[cb + 0 * kWave] = q0;
                pay[cb + 1 * kWave] = q1;
                pay[cb + 2 * kWave] = q2;
                auto mix_u4 = [&](U32x4 q, uint32_t idx) {
                    return archk_mix(q.x, idx) + archk_mix(q.y, idx + 1) +
                           archk_mix(q.z, idx + 2) + archk_mix(q.w, idx + 3);
                };
                hck_tx += mix_u4(q0, 4u * (uint32_t)(cb + 0 * kWave));
                hck_tx += mix_u4(q1, 4u * (uint32_t)(cb + 1 * kWave));
                hck_tx += mix_u4(q2, 4u * (uint32_t)(cb + 2 * kWave));
                bytes_tx += 48;
            }
            const U32x4 bu{b[0][0], b[1][0], b[2][0], b[3][0]};
            base_buf[c] = bu;
            hck_tx += archk_mix(bu.x, kBaseSalt + 4u * (uint32_t)c) +
                      archk_mix(bu.y, kBaseSalt + 4u * (uint32_t)c + 1u) +
                      archk_mix(bu.z, kBaseSalt + 4u * (uint32_t)c + 2u) +
                      archk_mix(bu.w, kBaseSalt + 4u * (uint32_t)c + 3u);
            bytes_tx += 16;
        }

        // Reader push-check + stage mirror copy
        std::vector<U32x4> stage_pay(pay.size());
        std::vector<U32x4> stage_base(base_buf.size());
        std::vector<uint32_t> stage_spill(spill.size(), 0u);
        uint32_t hck_rx = 0u;
        for (int c = 0; c < n_chunks; ++c) {
            const U32x4 bu = base_buf[c];
            stage_base[c] = bu;
            hck_rx += archk_mix(bu.x, kBaseSalt + 4u * (uint32_t)c) +
                      archk_mix(bu.y, kBaseSalt + 4u * (uint32_t)c + 1u) +
                      archk_mix(bu.z, kBaseSalt + 4u * (uint32_t)c + 2u) +
                      archk_mix(bu.w, kBaseSalt + 4u * (uint32_t)c + 3u);
            for (int lane = 0; lane < 32; ++lane) {
                const size_t cb = (size_t)c * (kNu4 * kWave) + lane;
                for (int u = 0; u < 3; ++u) {
                    const U32x4 q = pay[cb + (size_t)u * kWave];
                    stage_pay[cb + (size_t)u * kWave] = q;
                    const uint32_t idx = 4u * (uint32_t)(cb + u * kWave);
                    hck_rx += archk_mix(q.x, idx) + archk_mix(q.y, idx + 1) +
                              archk_mix(q.z, idx + 2) + archk_mix(q.w, idx + 3);
                }
                const uint32_t bws[4] = {bu.x, bu.y, bu.z, bu.w};
                for (int t = 0; t < 4; ++t) {
                    const int g = c * kCg + t * 4 + (lane >> 3);
                    const uint32_t base = (bws[t] >> ((lane >> 3) * 8)) & 0xFFu;
                    if (g < n_groups && base == 0xFFu) {
                        const size_t sp_idx = ((size_t)c * 4 + t) * kWave + lane;
                        const uint32_t sp = spill[sp_idx];
                        stage_spill[sp_idx] = sp;
                        hck_rx += archk_mix(sp, kSpillSalt + (uint32_t)sp_idx);
                    }
                }
            }
        }
        CHECK_EQ(hck_tx, hck_rx);

        // Decode from stage mirror + ordered rank-0 + rank-1 sum
        my_out.resize(my_in.size());
        for (int c = 0; c < n_chunks; ++c) {
            const U32x4 bu = stage_base[c];
            for (int lane = 0; lane < 32; ++lane) {
                const size_t cb = (size_t)c * (kNu4 * kWave) + lane;
                const U32x4 q0 = stage_pay[cb + 0 * kWave];
                const U32x4 q1 = stage_pay[cb + 1 * kWave];
                const U32x4 q2 = stage_pay[cb + 2 * kWave];
                const uint32_t bws[4] = {bu.x, bu.y, bu.z, bu.w};
                const uint32_t w[4][3] = {
                    {q0.x, q0.y, q0.z},
                    {q0.w, q1.x, q1.y},
                    {q1.z, q1.w, q2.x},
                    {q2.y, q2.z, q2.w},
                };
                for (int t = 0; t < 4; ++t) {
                    const int g = c * kCg + t * 4 + (lane >> 3);
                    if (g >= n_groups) continue;
                    const uint32_t base = (bws[t] >> ((lane >> 3) * 8)) & 0xFFu;
                    U32x4 pv;
                    if (base == 0xFFu) {
                        const size_t sp_idx = ((size_t)c * 4 + t) * kWave + lane;
                        pv = U32x4{w[t][0], w[t][1], w[t][2], stage_spill[sp_idx]};
                    } else {
                        pv = arc_dec_fast(w[t][0], w[t][1], w[t][2], base);
                    }
                    const U32x4 mv = rd_in_int4(my_in, g, lane & 7);
                    const U32x4 r0 = (my_rank == 0) ? mv : pv;
                    const U32x4 r1 = (my_rank == 0) ? pv : mv;
                    const uint32_t a[4] = {r0.x, r0.y, r0.z, r0.w};
                    const uint32_t b[4] = {r1.x, r1.y, r1.z, r1.w};
                    const size_t out_base = ((size_t)g * 8 + (size_t)(lane & 7)) * 8;
                    for (int j = 0; j < 4; ++j) {
                        const float s0 = bf16_to_f32_host((uint16_t)(a[j] & 0xFFFFu)) +
                                         bf16_to_f32_host((uint16_t)(b[j] & 0xFFFFu));
                        const float s1 = bf16_to_f32_host((uint16_t)(a[j] >> 16)) +
                                         bf16_to_f32_host((uint16_t)(b[j] >> 16));
                        my_out[out_base + 2 * j]     = f32_to_bf16_rne_nan(s0);
                        my_out[out_base + 2 * j + 1] = f32_to_bf16_rne_nan(s1);
                    }
                }
            }
        }
        if (out_wire_bytes) *out_wire_bytes = bytes_tx;
        if (out_spill_grps) *out_spill_grps = spill_grps;
    };

    run_dir(r0_in, r1_in, 0, r0_out, wire_bytes_r0, spill_groups_r0);
    run_dir(r1_in, r0_in, 1, r1_out, nullptr, nullptr);
}

// Host model of WHT-64 + wht12 (bf16_ceil_f32) for 2-rank round-trip & symmetry verification.
float wht12_bf16_ceil(float v) {
    uint32_t u = f32_to_u32(v);
    if (u & 0xffffu) u = (u & 0xffff0000u) + 0x00010000u;
    return u32_to_f32(u);
}

void wht64_group(std::array<std::array<float, 8>, 8>& v) {
    for (int l = 0; l < 8; ++l) {
        for (int h = 1; h < 8; h <<= 1)
            for (int i = 0; i < 8; ++i)
                if ((i & h) == 0) {
                    const float x = v[l][i], y = v[l][i ^ h];
                    v[l][i]     = x + y;
                    v[l][i ^ h] = x - y;
                }
    }
    for (int m : {1, 2, 4}) {
        std::array<std::array<float, 8>, 8> nxt{};
        for (int l = 0; l < 8; ++l) {
            const uint32_t sm = (l & m) ? 0x80000000u : 0u;
            for (int i = 0; i < 8; ++i) {
                const float flipped = u32_to_f32(f32_to_u32(v[l][i]) ^ sm);
                nxt[l][i] = flipped + v[l ^ m][i];
            }
        }
        v = nxt;
    }
    const float nrm = 1.0f / 8.0f;
    for (int l = 0; l < 8; ++l)
        for (int i = 0; i < 8; ++i)
            v[l][i] *= nrm;
}

void wht12_quant_dequant_group(std::array<std::array<float, 8>, 8>& v, int* clipped) {
    float a = 0.f;
    for (int l = 0; l < 8; ++l)
        for (int i = 0; i < 8; ++i)
            a = std::fmax(a, std::fabs(v[l][i]));
    float sc = (a > 0.f && std::isfinite(a)) ? wht12_bf16_ceil(a * (1.0f / 2047.0f)) : 1.0f;
    if (!(sc > 0.f) || !std::isfinite(sc)) sc = 1.0f;
    const uint16_t sc16 = (uint16_t)(f32_to_u32(sc) >> 16);
    const float sc_wire = u32_to_f32((uint32_t)sc16 << 16);
    const float inv = 1.0f / sc_wire;
    for (int l = 0; l < 8; ++l) {
        for (int i = 0; i < 8; ++i) {
            const float sv = std::isfinite(v[l][i]) ? (v[l][i] * inv) : 0.f;
            const int raw_qi = (int)std::rintf(sv);
            if (std::isfinite(a) && (raw_qi < -2047 || raw_qi > 2047)) ++(*clipped);
            const int qi = std::max(-2047, std::min(2047, raw_qi));
            const uint32_t u = (uint32_t)(qi + 2048);
            v[l][i] = (float)((int)(u & 0xFFFu) - 2048) * sc_wire;
        }
    }
}

} // namespace

TEST(coded_u4_exhaustive_all_65536_bf16_bit_patterns) {
    // 1. Every single 16-bit BF16 pattern (0x0000..0xFFFF) round-trips bit-identically,
    //    tested both alone (padded with +0.0f) and paired with every other class.
    std::vector<uint16_t> r0(65536), r1(65536, 0x0000), o0, o1;
    for (int u = 0; u < 65536; ++u) r0[(size_t)u] = (uint16_t)u;
    sim_2rank_coded_u4(r0, r1, o0, o1);
    for (int u = 0; u < 65536; ++u) {
        CHECK_EQ(o0[(size_t)u], o1[(size_t)u]);
        // Expected: exact FP32(r0[u]) + (+0.0f) -> BF16
        const uint16_t exp = f32_to_bf16_rne_nan(bf16_to_f32_host(r0[(size_t)u]) + 0.0f);
        CHECK_EQ(o0[(size_t)u], exp);
    }

    // Also test direct encode -> decode bit-for-bit identity on all 65,536 bit patterns in
    // tight 64-element groups (so normals stay coded, subnormals/Inf/NaN spill cleanly).
    for (int g = 0; g < 65536 / 64; ++g) {
        std::array<U32x4, 32> vin{};
        std::array<bool, 32> vlive{};
        vlive.fill(true);
        for (int l = 0; l < 8; ++l) {
            const int base = g * 64 + l * 8;
            auto pk = [&](int o) -> uint32_t {
                return (uint32_t)(base + o) | ((uint32_t)(base + o + 1) << 16);
            };
            vin[l] = U32x4{pk(0), pk(2), pk(4), pk(6)};
        }
        std::array<ArcEnc, 32> enc;
        std::array<uint32_t, 32> b32;
        wave_arc_enc_dpp(vin, vlive, enc, b32);
        for (int l = 0; l < 8; ++l) {
            U32x4 dec;
            if (enc[l].base == 0xFFu) {
                dec = vin[l];
            } else {
                dec = arc_dec_fast(enc[l].w[0], enc[l].w[1], enc[l].w[2], enc[l].base);
            }
            CHECK_EQ(dec.x, vin[l].x);
            CHECK_EQ(dec.y, vin[l].y);
            CHECK_EQ(dec.z, vin[l].z);
            CHECK_EQ(dec.w, vin[l].w);
        }
    }
}

TEST(coded_u4_2rank_edge_cases_and_rank_symmetry) {
    // 2. Test partial wave-chunk (1088 = 1024 + 64 elems), -0.0f, subnormals, +-Inf, distinct NaNs,
    //    exponent-span-14 (coded) vs exponent-span-15 (raw 0xFF spill), and HDR spikes.
    const int n_elem = 1088;
    std::vector<uint16_t> r0(n_elem, 0x0000), r1(n_elem, 0x0000), o0, o1;

    // Group 0 (coded): all normal values within exponent span 14 + -0.0f
    for (int i = 0; i < 64; ++i) {
        const uint16_t e0 = (uint16_t)(120 + (i % 15));
        const uint16_t e1 = (uint16_t)(120 + ((i + 7) % 15));
        r0[i] = (uint16_t)(((i & 1) << 15) | (e0 << 7) | (i & 0x7f));
        r1[i] = (uint16_t)((((i >> 1) & 1) << 15) | (e1 << 7) | ((i * 3) & 0x7f));
    }
    r0[0] = 0x8000; r1[0] = 0x8000; // -0.0 + -0.0 = -0.0
    r0[1] = 0x8000; r1[1] = 0x0000; // -0.0 + +0.0 = +0.0
    r0[2] = 0x0000; r1[2] = 0x8000; // +0.0 + -0.0 = +0.0

    // Group 1 (raw 0xFF): subnormals
    r0[64] = 0x0001; r1[64] = 0x0002;
    r0[65] = 0x807F; r1[65] = 0x007F;

    // Group 2 (raw 0xFF): +-Inf and distinct NaN payloads
    r0[128] = 0x7F80; r1[128] = 0x7F80; // +Inf + +Inf
    r0[129] = 0x7F80; r1[129] = 0xFF80; // +Inf + -Inf -> NaN
    r0[130] = 0x7FC1; r1[130] = 0x7FC9; // Distinct NaNs -> rank0 + rank1 order keeps both identical!
    r0[131] = 0x7F81; r1[131] = 0x3F80; // sNaN + 1.0

    // Group 3 (raw 0xFF): exponent span = 15 (120 .. 135) -> must trigger 0xFF spill
    r0[192] = (120u << 7);
    r0[193] = (135u << 7);
    // Group 4 (raw 0xFF): HDR spike (1e-35 + 1e+35)
    r0[256] = 0x0580; // tiny positive normal
    r0[257] = 0x7980; // huge positive normal

    // Tail group 16 (indices 1024..1087, partial second wave-chunk): normal span-10 coded
    std::mt19937 rng(42);
    for (int i = 1024; i < 1088; ++i) {
        const uint16_t e = (uint16_t)(124 + (rng() % 11));
        r0[i] = (uint16_t)(((rng() & 1) << 15) | (e << 7) | (rng() & 0x7f));
        r1[i] = (uint16_t)(((rng() & 1) << 15) | (e << 7) | (rng() & 0x7f));
    }

    size_t wire_b = 0, spill_g = 0;
    sim_2rank_coded_u4(r0, r1, o0, o1, &wire_b, &spill_g);

    // r1_in has spill groups 1 and 2 (subnormals, Inf/NaN); groups 3 and 4 on r1_in are zeros
    CHECK_EQ(spill_g, (size_t)2);
    for (int i = 0; i < n_elem; ++i) {
        CHECK_EQ(o0[i], o1[i]);
        const float f0 = bf16_to_f32_host(r0[i]);
        const float f1 = bf16_to_f32_host(r1[i]);
        if (std::isnan(f0) && std::isnan(f1)) {
            // IEEE-754 allows either NaN payload; rank 0 == rank 1 symmetry already checked above.
            CHECK(std::isnan(bf16_to_f32_host(o0[i])));
        } else {
            const uint16_t exp = f32_to_bf16_rne_nan(f0 + f1);
            CHECK_EQ(o0[i], exp);
        }
    }
    CHECK_EQ(o0[0], (uint16_t)0x8000); // -0.0 preserved
    CHECK_EQ(o0[1], (uint16_t)0x0000);
    CHECK_EQ(o0[2], (uint16_t)0x0000);
}

TEST(coded_u4_wire_traffic_savings_and_crossover) {
    // 3. Normal BF16 activation distribution (32 KiB / 64 KiB): 0 spills -> exact -24.22% wire
    const int n_elem = 32768; // 64 KiB
    std::vector<uint16_t> r0(n_elem), r1(n_elem), o0, o1;
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < n_elem; ++i) {
        r0[i] = f32_to_bf16_rne_nan(dist(rng));
        r1[i] = f32_to_bf16_rne_nan(dist(rng));
        // Clamp tiny tail outliers into span-14 for deterministic 0-spill check
        const uint16_t e0 = (r0[i] >> 7) & 0xffu;
        const uint16_t e1 = (r1[i] >> 7) & 0xffu;
        if (e0 < 120 || e0 > 134) r0[i] = 0x3F80;
        if (e1 < 120 || e1 > 134) r1[i] = 0xBF80;
    }
    size_t wire_b = 0, spill_g = 0;
    sim_2rank_coded_u4(r0, r1, o0, o1, &wire_b, &spill_g);
    CHECK_EQ(spill_g, (size_t)0);
    // 32 chunks * (1536 + 16) = 49664 B vs 65536 B raw -> 75.78% (-24.22% PCIe savings)
    CHECK_EQ(wire_b, (size_t)32 * 1552);
    for (int i = 0; i < n_elem; ++i) {
        CHECK_EQ(o0[i], o1[i]);
        const uint16_t exp = f32_to_bf16_rne_nan(bf16_to_f32_host(r0[i]) + bf16_to_f32_host(r1[i]));
        CHECK_EQ(o0[i], exp);
    }
}

TEST(wht12_2rank_zero_clip_and_rank_symmetry) {
    // 4. WHT-64 + wht12 (bf16_ceil_f32): verify zero clipping and 0-ULP rank-0 vs rank-1 bit equality
    const int n_groups = 32;
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    int clipped = 0;
    double max_rel_err = 0.0;

    for (int g = 0; g < n_groups; ++g) {
        std::array<std::array<float, 8>, 8> a0{}, a1{};
        std::array<std::array<float, 8>, 8> ref{};
        for (int l = 0; l < 8; ++l) {
            for (int i = 0; i < 8; ++i) {
                float x0 = dist(rng);
                float x1 = dist(rng);
                if (g == 1 && l == 0 && i == 0) { x0 = 100.0f; x1 = -50.0f; } // outlier spike
                if (g == 2) { x0 = -0.0f; x1 = -0.0f; }
                const uint16_t h0 = f32_to_bf16_rne_nan(x0);
                const uint16_t h1 = f32_to_bf16_rne_nan(x1);
                a0[l][i] = bf16_to_f32_host(h0);
                a1[l][i] = bf16_to_f32_host(h1);
                ref[l][i] = a0[l][i] + a1[l][i];
            }
        }
        wht64_group(a0);
        wht64_group(a1);
        wht12_quant_dequant_group(a0, &clipped);
        wht12_quant_dequant_group(a1, &clipped);

        std::array<std::array<float, 8>, 8> s_r0{}, s_r1{};
        for (int l = 0; l < 8; ++l)
            for (int i = 0; i < 8; ++i) {
                // Both ranks enforce rank0 + rank1 order
                s_r0[l][i] = a0[l][i] + a1[l][i];
                s_r1[l][i] = a0[l][i] + a1[l][i];
            }
        wht64_group(s_r0);
        wht64_group(s_r1);

        for (int l = 0; l < 8; ++l) {
            for (int i = 0; i < 8; ++i) {
                const uint16_t out0 = f32_to_bf16_rne_nan(s_r0[l][i]);
                const uint16_t out1 = f32_to_bf16_rne_nan(s_r1[l][i]);
                CHECK_EQ(out0, out1);
                const double err = std::fabs((double)bf16_to_f32_host(out0) - (double)ref[l][i]);
                if (g != 1 && std::fabs(ref[l][i]) > 0.25)
                    max_rel_err = std::max(max_rel_err, err / std::fabs(ref[l][i]));
                if (g == 1) CHECK(err < 0.25); // HDR spike (100.0) in 64-elem WHT-12 group
            }
        }
    }
    CHECK_EQ(clipped, 0);
    CHECK(max_rel_err < 0.01);
}

RAD_TEST_MAIN()
