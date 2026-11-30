// SPDX-License-Identifier: GPL-3.0-or-later
// CUDA kernels for the 33-ray 5.800 GHz ITU-R P.2040-3 multipath RF solver and
// 512x512 RGBA16F shared RF link map over SdfMaterialBrick Morton hash tables.

#include "rf_multipath_58ghz.cuh"

#include <cmath>
#include <cstdint>

namespace fpv::gpu {

namespace {

inline constexpr float kRfNoiseFloorDbm  = -96.0f; // 20 MHz 5.8 GHz BW (-101 dBm thermal + 5 dB NF)
inline constexpr float kRfTxGainDbi      = 2.0f;   // Typical 5.8 GHz RHCP lollipop omni
inline constexpr float kRfRxGainDbi      = 5.0f;   // Typical goggle diversity omni/patch
inline constexpr float kRfMaxRayDistM    = 96.0f;
inline constexpr int   kRfMaxMarchSteps  = 160;
inline constexpr float kRfMaxPenLossDb   = 120.0f;

__device__ __forceinline__ uint64_t PackRgba16f(float r, float g, float b, float a) noexcept {
    const uint16_t hr = __half_as_ushort(__float2half_rn(fminf(fmaxf(r, -65000.0f), 65000.0f)));
    const uint16_t hg = __half_as_ushort(__float2half_rn(fminf(fmaxf(g, -65000.0f), 65000.0f)));
    const uint16_t hb = __half_as_ushort(__float2half_rn(fminf(fmaxf(b, -65000.0f), 65000.0f)));
    const uint16_t ha = __half_as_ushort(__float2half_rn(fminf(fmaxf(a, -65000.0f), 65000.0f)));
    return static_cast<uint64_t>(hr)
         | (static_cast<uint64_t>(hg) << 16)
         | (static_cast<uint64_t>(hb) << 32)
         | (static_cast<uint64_t>(ha) << 48);
}

// Builds an orthonormal basis (tangent, bitangent) perpendicular to unit vector n.
__device__ __forceinline__ void BuildOrthonormalBasis(Vec3f n, Vec3f& t, Vec3f& b) noexcept {
    const Vec3f up = (fabsf(n.z) < 0.9f) ? Vec3f{0.0f, 0.0f, 1.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    t = up.cross(n).normalized();
    b = n.cross(t);
}

// Deterministic 32-direction Fibonacci sphere unit vector for reflection ray idx in [0..31].
__device__ __forceinline__ Vec3f FibonacciSphereDir32(uint32_t idx, Vec3f chord_dir) noexcept {
    constexpr float kGoldenAngle = 2.39996322972865332f; // pi * (3 - sqrt(5))
    const float y = 1.0f - 2.0f * (static_cast<float>(idx) + 0.5f) * (1.0f / 32.0f);
    const float r = sqrtf(fmaxf(0.0f, 1.0f - y * y));
    const float theta = kGoldenAngle * static_cast<float>(idx);

    Vec3f t{}, b{};
    BuildOrthonormalBasis(chord_dir, t, b);
    const float cx = cosf(theta) * r;
    const float cz = sinf(theta) * r;
    return (t * cx + chord_dir * y + b * cz).normalized();
}

struct ChordMarchSummary {
    float    pen_loss_db;
    float    knife_edge_loss_db;
    float    v_max;
    uint32_t los_blocked;
    uint8_t  dominant_mat_id;
};

// Marches direct segment a -> b accumulating interior SDF slab attenuation (alpha_np)
// and Fresnel-Kirchhoff single knife-edge diffraction parameter v_max.
__device__ __forceinline__ ChordMarchSummary MarchChordSdf(
    const SdfMaterialBrick* __restrict__ bricks,
    const SdfBrickHashSlot* __restrict__ hash_table,
    uint32_t hash_mask,
    float voxel_size_m,
    double freq_ghz,
    double lambda_m,
    Vec3f a,
    Vec3f b,
    bool compute_knife_edge) noexcept
{
    ChordMarchSummary out{};
    out.pen_loss_db        = 0.0f;
    out.knife_edge_loss_db = 0.0f;
    out.v_max              = -10.0f;
    out.los_blocked        = 0u;
    out.dominant_mat_id    = static_cast<uint8_t>(ItuMaterialId::Air);

    if (!bricks || !hash_table || hash_mask == 0u || voxel_size_m <= 0.0f) {
        return out;
    }

    const Vec3f diff = b - a;
    const float dist = diff.length();
    if (dist < 1e-4f) return out;
    const Vec3f dir = diff / dist;

    const float fine_step = fmaxf(0.35f * voxel_size_m, 0.02f);
    const float empty_jump = 4.0f * voxel_size_m; // Half-brick conservative jump in empty air
    const float end_margin = fminf(0.10f * dist, fmaxf(0.05f, voxel_size_m));

    double pen_np = 0.0;
    double v_max = -10.0;
    float s = fine_step;
    int steps = 0;

    while (s < dist && steps < 512) {
        ++steps;
        const Vec3f p = a + dir * s;
        const SdfSampleResult smp = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, p);

        float ds = fine_step;
        if (!smp.in_brick) {
            ds = fminf(empty_jump, dist - s);
            if (ds < fine_step) ds = fine_step;
        } else {
            // Knife-edge clearance sample strictly inside (end_margin, dist - end_margin)
            if (compute_knife_edge && s > end_margin && (dist - s) > end_margin) {
                const double v = ComputeFresnelDiffractionParamV(
                    static_cast<double>(smp.sdf_m),
                    static_cast<double>(s),
                    static_cast<double>(dist),
                    lambda_m);
                if (v > v_max) v_max = v;
            }

            if (smp.sdf_m <= 0.0f) {
                out.los_blocked = 1u;
                const uint8_t mid = (smp.mat_id >= 1u && smp.mat_id <= 8u) ? smp.mat_id : 1u;
                if (out.dominant_mat_id == 0u) out.dominant_mat_id = mid;
                const ItuMaterialProps props = EvalItuMaterial58GHz(mid, freq_ghz);
                pen_np += props.alpha_np_m * static_cast<double>(fine_step);
                if (pen_np * kRfNpToDb >= static_cast<double>(kRfMaxPenLossDb)) {
                    pen_np = static_cast<double>(kRfMaxPenLossDb) / kRfNpToDb;
                    // Continue scanning if we still need v_max; otherwise break early
                    if (!compute_knife_edge) break;
                }
                ds = fine_step;
            } else {
                // Adaptive sphere-trace step while keeping fine resolution near zero-crossing
                ds = fminf(fmaxf(fine_step, 0.5f * smp.sdf_m), empty_jump);
            }
        }
        s += ds;
    }

    out.pen_loss_db = fminf(static_cast<float>(pen_np * kRfNpToDb), kRfMaxPenLossDb);
    out.v_max = static_cast<float>(v_max);
    out.knife_edge_loss_db = compute_knife_edge ? static_cast<float>(ComputeKnifeEdgeLossDb(v_max)) : 0.0f;
    return out;
}

struct RayHitResult {
    bool    hit;
    float   t_hit;
    Vec3f   pos;
    Vec3f   normal;
    uint8_t mat_id;
};

// Sphere-traces a ray against the sparse SdfMaterialBrick Morton hash table.
__device__ __forceinline__ RayHitResult TraceSdfRay(
    const SdfMaterialBrick* __restrict__ bricks,
    const SdfBrickHashSlot* __restrict__ hash_table,
    uint32_t hash_mask,
    float voxel_size_m,
    Vec3f origin,
    Vec3f dir,
    float t_min,
    float t_max) noexcept
{
    RayHitResult res{};
    res.hit    = false;
    res.t_hit  = t_max;
    res.mat_id = 0u;

    if (!bricks || !hash_table || hash_mask == 0u || voxel_size_m <= 0.0f) {
        return res;
    }

    const float hit_eps = 0.25f * voxel_size_m;
    const float empty_jump = 4.0f * voxel_size_m;
    float t = t_min;

    for (int step = 0; step < kRfMaxMarchSteps && t < t_max; ++step) {
        const Vec3f p = origin + dir * t;
        const SdfSampleResult smp = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, p);
        if (!smp.in_brick) {
            t += empty_jump;
            continue;
        }
        if (smp.sdf_m <= hit_eps) {
            // Refine zero-crossing by 2 bisection/Newton steps along the ray
            t = fmaxf(t_min, t + smp.sdf_m);
            const Vec3f p_hit = origin + dir * t;
            const SdfSampleResult smp_ref = SampleSdfVoxel(bricks, hash_table, hash_mask, voxel_size_m, p_hit);
            Vec3f n = ComputeSdfNormal(bricks, hash_table, hash_mask, voxel_size_m, p_hit);
            if (n.dot(dir) > 0.0f) {
                n = -n; // Orient normal toward incoming ray
            }
            uint8_t mid = smp_ref.mat_id;
            if (mid == 0u) mid = smp.mat_id;
            if (mid == 0u) {
                // Sample slightly inside surface along -n to grab material ID
                const SdfSampleResult inside = SampleSdfVoxel(
                    bricks, hash_table, hash_mask, voxel_size_m, p_hit - n * (0.6f * voxel_size_m));
                mid = (inside.mat_id >= 1u && inside.mat_id <= 8u) ? inside.mat_id : 1u;
            }
            res.hit    = true;
            res.t_hit  = t;
            res.pos    = p_hit;
            res.normal = n;
            res.mat_id = mid;
            return res;
        }
        t += fmaxf(0.5f * voxel_size_m, 0.85f * smp.sdf_m);
    }
    return res;
}

// =============================================================================
// 33-Ray Coherent 5.8 GHz Multipath Solver Kernel (1 block x 64 threads)
// =============================================================================
__global__ void SolveMultipath58GHzKernel(
    const SimControlBlock*  __restrict__ ctrl,
    const SdfMaterialBrick* __restrict__ bricks0,
    const SdfMaterialBrick* __restrict__ bricks1,
    const SdfBrickHashSlot* __restrict__ hash0,
    const SdfBrickHashSlot* __restrict__ hash1,
    RfRayTap*               __restrict__ d_taps,
    RfChannelState*         __restrict__ d_out_state)
{
    __shared__ RfRayTap s_taps[kRfRayCount];
    __shared__ float    s_los_pen_db;
    __shared__ float    s_los_ke_db;
    __shared__ uint32_t s_los_blocked;

    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* __restrict__ bricks     = (bank == 0u) ? bricks0 : bricks1;
    const SdfBrickHashSlot* __restrict__ hash_table = (bank == 0u) ? hash0   : hash1;

    const uint32_t tid = threadIdx.x;
    const Vec3f tx = ctrl->drone_pos_world;
    const Vec3f rx = ctrl->pilot_pos_world;
    const Vec3f chord = rx - tx;
    const float chord_dist = fmaxf(chord.length(), 0.25f);
    const Vec3f chord_dir = (chord.length() > 1e-5f) ? (chord / chord.length()) : Vec3f{1.0f, 0.0f, 0.0f};

    const double freq_ghz = (ctrl->carrier_freq_ghz > 0.1f) ? static_cast<double>(ctrl->carrier_freq_ghz) : kRfDefaultFreqGHz;
    const double lambda_m = kRfSpeedOfLightMps / (freq_ghz * 1.0e9);
    const float  voxel_m  = (ctrl->brick_voxel_size_m > 0.0f) ? ctrl->brick_voxel_size_m : 0.25f;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    const CircularJonesWeights j_tx = ComputeCircularJonesWeights(static_cast<double>(ctrl->tx_axial_ratio_db));
    const CircularJonesWeights j_rx = ComputeCircularJonesWeights(static_cast<double>(ctrl->rx_axial_ratio_db));

    if (tid < kRfRayCount) {
        RfRayTap tap{};
        tap.valid = 0u;

        if (tid == 0u) {
            // Ray 0: Direct TX -> RX chord (FSPL + slab penetration + Fresnel-Kirchhoff knife-edge)
            const ChordMarchSummary cm = MarchChordSdf(
                bricks, hash_table, hash_mask, voxel_m, freq_ghz, lambda_m, tx, rx, true);

            s_los_pen_db  = cm.pen_loss_db;
            s_los_ke_db   = cm.knife_edge_loss_db;
            s_los_blocked = cm.los_blocked;

            double extra_amp = 1.0;
            if (cm.los_blocked != 0u) {
                // Combine through-slab attenuated wave + diffracted over-edge wave in power
                const double g_pen = pow(10.0, -static_cast<double>(cm.pen_loss_db) / 10.0);
                const double g_ke  = pow(10.0, -static_cast<double>(cm.knife_edge_loss_db) / 10.0);
                extra_amp = sqrt(fmin(1.0, g_pen + g_ke));
            } else {
                // Clear or grazing Fresnel zone: pure Fresnel-Kirchhoff diffraction loss
                extra_amp = pow(10.0, -static_cast<double>(cm.knife_edge_loss_db) / 20.0);
            }

            const ComplexD j_los = EvalCircularJonesLOS(j_tx, j_rx, true);
            const double friis_amp = lambda_m / (4.0 * kRfPi * static_cast<double>(chord_dist));
            const double phase = -2.0 * kRfPi * static_cast<double>(chord_dist) / lambda_m;
            const ComplexD carrier{cos(phase), sin(phase)};
            const ComplexD h0 = j_los * carrier * (friis_amp * extra_amp);

            tap.amp_re         = static_cast<float>(h0.re);
            tap.amp_im         = static_cast<float>(h0.im);
            tap.excess_delay_s = 0.0f;
            tap.path_len_m     = chord_dist;
            tap.attenuation_db = (extra_amp > 1e-12) ? static_cast<float>(-20.0 * log10(extra_amp)) : kRfMaxPenLossDb;
            tap.bounce_count   = 0u;
            tap.valid          = 1u;
            tap.mat_id         = cm.dominant_mat_id;
        } else {
            // Rays 1..32: 1-bounce & 2-bounce specular reflections over SdfMaterialBrick hash
            const Vec3f d1 = FibonacciSphereDir32(tid - 1u, chord_dir);
            const RayHitResult hit1 = TraceSdfRay(
                bricks, hash_table, hash_mask, voxel_m, tx, d1, fmaxf(0.15f, voxel_m), kRfMaxRayDistM);

            if (hit1.hit) {
                const ItuMaterialProps mat1 = EvalItuMaterial58GHz(hit1.mat_id, freq_ghz);
                const Vec3f refl1 = (d1 - hit1.normal * (2.0f * d1.dot(hit1.normal))).normalized();
                const Vec3f p1_safe = hit1.pos + hit1.normal * (0.6f * voxel_m);

                // --- 1-Bounce Specular Contribution to RX ---
                ComplexD h_best{0.0, 0.0};
                double   best_len = static_cast<double>(chord_dist);
                uint32_t best_bounces = 0u;
                uint8_t  best_mat = hit1.mat_id;

                const Vec3f p1_to_rx = rx - p1_safe;
                const float d1_rx = p1_to_rx.length();
                if (d1_rx > 0.1f) {
                    const Vec3f dir1_rx = p1_to_rx / d1_rx;
                    const float cos_out = hit1.normal.dot(dir1_rx);
                    const float cos_spec = fmaxf(0.0f, refl1.dot(dir1_rx));
                    if (cos_out > 0.02f && cos_spec > 0.25f) {
                        const float lobe = powf(cos_spec, 6.0f);
                        const double cos_i1 = fmax(0.0, static_cast<double>(hit1.normal.dot(-d1)));
                        const FresnelCircularResult f1 = ComputeFresnelCircular(mat1.eps_r, cos_i1);
                        const ComplexD j1 = EvalCircularJones1Bounce(j_tx, j_rx, f1.gamma_same, f1.gamma_opp, true);

                        const ChordMarchSummary vis1 = MarchChordSdf(
                            bricks, hash_table, hash_mask, voxel_m, freq_ghz, lambda_m, p1_safe, rx, false);
                        const double vis_amp = pow(10.0, -static_cast<double>(vis1.pen_loss_db) / 20.0);

                        const double L1 = static_cast<double>(hit1.t_hit + d1_rx);
                        const double friis1 = lambda_m / (4.0 * kRfPi * fmax(L1, 0.25));
                        const double ph1 = -2.0 * kRfPi * L1 / lambda_m;
                        const ComplexD c1{cos(ph1), sin(ph1)};

                        h_best = j1 * c1 * (friis1 * vis_amp * static_cast<double>(lobe));
                        best_len = L1;
                        best_bounces = 1u;
                    }
                }

                // --- 2-Bounce Specular Contribution (RHCP -> LHCP -> RHCP co-polar recovery!) ---
                const RayHitResult hit2 = TraceSdfRay(
                    bricks, hash_table, hash_mask, voxel_m, p1_safe, refl1, fmaxf(0.15f, voxel_m),
                    fmaxf(1.0f, kRfMaxRayDistM - hit1.t_hit));
                if (hit2.hit) {
                    const Vec3f p2_safe = hit2.pos + hit2.normal * (0.6f * voxel_m);
                    const Vec3f p2_to_rx = rx - p2_safe;
                    const float d2_rx = p2_to_rx.length();
                    if (d2_rx > 0.1f) {
                        const Vec3f dir2_rx = p2_to_rx / d2_rx;
                        const Vec3f refl2 = (refl1 - hit2.normal * (2.0f * refl1.dot(hit2.normal))).normalized();
                        const float cos_out2 = hit2.normal.dot(dir2_rx);
                        const float cos_spec2 = fmaxf(0.0f, refl2.dot(dir2_rx));
                        if (cos_out2 > 0.02f && cos_spec2 > 0.25f) {
                            const float lobe2 = powf(cos_spec2, 6.0f);
                            const double cos_i1 = fmax(0.0, static_cast<double>(hit1.normal.dot(-d1)));
                            const double cos_i2 = fmax(0.0, static_cast<double>(hit2.normal.dot(-refl1)));
                            const ItuMaterialProps mat2 = EvalItuMaterial58GHz(hit2.mat_id, freq_ghz);

                            const FresnelCircularResult f1 = ComputeFresnelCircular(mat1.eps_r, cos_i1);
                            const FresnelCircularResult f2 = ComputeFresnelCircular(mat2.eps_r, cos_i2);
                            const ComplexD j2 = EvalCircularJones2Bounce(
                                j_tx, j_rx, f1.gamma_same, f1.gamma_opp, f2.gamma_same, f2.gamma_opp, true);

                            const ChordMarchSummary vis2 = MarchChordSdf(
                                bricks, hash_table, hash_mask, voxel_m, freq_ghz, lambda_m, p2_safe, rx, false);
                            const double vis_amp2 = pow(10.0, -static_cast<double>(vis2.pen_loss_db) / 20.0);

                            const double L2 = static_cast<double>(hit1.t_hit + hit2.t_hit + d2_rx);
                            const double friis2 = lambda_m / (4.0 * kRfPi * fmax(L2, 0.25));
                            const double ph2 = -2.0 * kRfPi * L2 / lambda_m;
                            const ComplexD c2{cos(ph2), sin(ph2)};

                            const ComplexD h2 = j2 * c2 * (friis2 * vis_amp2 * static_cast<double>(lobe2));
                            if (h2.normSq() > h_best.normSq()) {
                                h_best = h2;
                                best_len = L2;
                                best_bounces = 2u;
                                best_mat = hit2.mat_id;
                            }
                        }
                    }
                }

                if (best_bounces > 0u && h_best.normSq() > 1e-28) {
                    const double excess_m = fmax(0.0, best_len - static_cast<double>(chord_dist));
                    tap.amp_re         = static_cast<float>(h_best.re);
                    tap.amp_im         = static_cast<float>(h_best.im);
                    tap.excess_delay_s = static_cast<float>(excess_m / kRfSpeedOfLightMps);
                    tap.path_len_m     = static_cast<float>(best_len);
                    tap.attenuation_db = static_cast<float>(-10.0 * log10(h_best.normSq()));
                    tap.bounce_count   = best_bounces;
                    tap.valid          = 1u;
                    tap.mat_id         = best_mat;
                }
            }
        }

        s_taps[tid] = tap;
        if (d_taps) {
            d_taps[tid] = tap;
        }
    }

    __syncthreads();

    // Thread 0 coherently reduces all 33 taps into RfChannelState
    if (tid == 0u && d_out_state) {
        double h_sum_re = 0.0;
        double h_sum_im = 0.0;
        double p_total  = 0.0;
        double p_multipath_isi = 0.0;
        double tau_num  = 0.0;
        double tau2_num = 0.0;

        const double p_los = static_cast<double>(s_taps[0].amp_re) * static_cast<double>(s_taps[0].amp_re)
                           + static_cast<double>(s_taps[0].amp_im) * static_cast<double>(s_taps[0].amp_im);
        double max_echo_p = 0.0;
        double max_echo_delay_s = 0.0;

        for (uint32_t k = 0u; k < kRfRayCount; ++k) {
            if (s_taps[k].valid == 0u) continue;
            const double re = static_cast<double>(s_taps[k].amp_re);
            const double im = static_cast<double>(s_taps[k].amp_im);
            const double pk = re * re + im * im;
            const double tk = static_cast<double>(s_taps[k].excess_delay_s);

            h_sum_re += re;
            h_sum_im += im;
            p_total  += pk;
            tau_num  += pk * tk;
            tau2_num += pk * tk * tk;

            if (k >= 1u) {
                // Late echoes (> 25 ns = half symbol at 20 MHz) contribute multipath ISI
                if (tk > 25.0e-9) {
                    p_multipath_isi += pk;
                }
                if (pk > max_echo_p) {
                    max_echo_p = pk;
                    max_echo_delay_s = tk;
                }
            }
        }

        // Coherent received power gain |sum a_k|^2 (blended with 1e-24 floor to avoid log(0))
        const double h_coh_sq = fmax(h_sum_re * h_sum_re + h_sum_im * h_sum_im, 1e-24);
        const double tx_eirp_dbm = static_cast<double>(ctrl->tx_power_dbm > 0.0f ? ctrl->tx_power_dbm : 24.0f)
                                 + static_cast<double>(kRfTxGainDbi + kRfRxGainDbi);
        const double rssi_dbm = tx_eirp_dbm + 10.0 * log10(h_coh_sq);

        // Compute SINR = P_sig / (P_noise + P_isi) in linear mW
        const double p_sig_mw   = pow(10.0, rssi_dbm / 10.0);
        const double p_noise_mw = pow(10.0, static_cast<double>(kRfNoiseFloorDbm) / 10.0);
        const double p_isi_mw   = pow(10.0, tx_eirp_dbm / 10.0) * p_multipath_isi;
        const double sinr_db    = 10.0 * log10(fmax(p_sig_mw, 1e-20) / fmax(p_noise_mw + p_isi_mw, 1e-20));

        // Power-delay profile RMS delay spread tau_rms [ns]
        double tau_rms_ns = 0.0;
        if (p_total > 1e-24) {
            const double tau_mean = tau_num / p_total;
            const double var_tau  = fmax(0.0, (tau2_num / p_total) - tau_mean * tau_mean);
            tau_rms_ns = sqrt(var_tau) * 1.0e9;
        }

        // Dominant multipath echo delay [us] & relative amplitude gain [0..1]
        const double ghost_delay_us = max_echo_delay_s * 1.0e6;
        const double ghost_gain = (p_los > 1e-24)
                                ? fmin(1.0, sqrt(max_echo_p / fmax(p_los, 1e-24)))
                                : (max_echo_p > 1e-24 ? 1.0 : 0.0);

        const double fspl_db = 20.0 * log10(4.0 * kRfPi * static_cast<double>(chord_dist) / lambda_m);
        const float lq = fminf(fmaxf((static_cast<float>(sinr_db) + 4.0f) / 28.0f, 0.0f), 1.0f);

        RfChannelState st{};
        st.update_seq          = ctrl->sim_step_index;
        st.sim_time_ns         = static_cast<uint64_t>(static_cast<double>(ctrl->sim_step_index) *
                                                       static_cast<double>(ctrl->dt_inner_s) * 1.0e9);
        st.sinr_db             = static_cast<float>(sinr_db);
        st.rssi_dbm            = static_cast<float>(rssi_dbm);
        st.fspl_db             = static_cast<float>(fspl_db);
        st.knife_edge_loss_db  = s_los_ke_db;
        st.penetration_loss_db = s_los_pen_db;
        st.delay_spread_ns     = static_cast<float>(tau_rms_ns);
        st.ghost_delay_us      = static_cast<float>(ghost_delay_us);
        st.ghost_gain          = static_cast<float>(ghost_gain);
        st.link_quality_0_1    = lq;
        st.chord_distance_m    = chord_dist;
        st.los_blocked         = s_los_blocked;
        st.active_rays         = kRfRayCount;
        st.link_mode           = 0u;
        st.reserved            = 0u;
        *d_out_state = st;
    }
}

// =============================================================================
// 512x512 RGBA16F Shared RF Link Map Kernel
// Renders a 2D spatial horizontal RF field map around the pilot/drone midpoint:
//   R = local SINR [dB], G = delay spread / obstruction indicator [ns],
//   B = knife-edge + penetration loss [dB], A = normalized link quality [0..1]
// =============================================================================
__global__ void UpdateRfLinkMap512Kernel(
    const SimControlBlock*  __restrict__ ctrl,
    const SdfMaterialBrick* __restrict__ bricks0,
    const SdfMaterialBrick* __restrict__ bricks1,
    const SdfBrickHashSlot* __restrict__ hash0,
    const SdfBrickHashSlot* __restrict__ hash1,
    const RfChannelState*   __restrict__ rf_state,
    uint64_t*               __restrict__ d_link_map_rgba16f)
{
    const uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= kRfLinkMapDim || py >= kRfLinkMapDim) return;

    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* __restrict__ bricks     = (bank == 0u) ? bricks0 : bricks1;
    const SdfBrickHashSlot* __restrict__ hash_table = (bank == 0u) ? hash0   : hash1;

    const Vec3f rx = ctrl->pilot_pos_world;
    const Vec3f tx = ctrl->drone_pos_world;
    const float span_m = fmaxf(32.0f, 1.5f * (tx - rx).length());
    const float u = (static_cast<float>(px) + 0.5f) * (1.0f / static_cast<float>(kRfLinkMapDim)) - 0.5f;
    const float v = (static_cast<float>(py) + 0.5f) * (1.0f / static_cast<float>(kRfLinkMapDim)) - 0.5f;

    const Vec3f mid = (rx + tx) * 0.5f;
    const Vec3f p_sample{mid.x + u * span_m, mid.y + v * span_m, tx.z};

    const float dist = fmaxf((p_sample - rx).length(), 0.5f);
    const double freq_ghz = (ctrl->carrier_freq_ghz > 0.1f) ? static_cast<double>(ctrl->carrier_freq_ghz) : kRfDefaultFreqGHz;
    const double lambda_m = kRfSpeedOfLightMps / (freq_ghz * 1.0e9);
    const float fspl_db = static_cast<float>(20.0 * log10(4.0 * kRfPi * static_cast<double>(dist) / lambda_m));

    const float voxel_m = (ctrl->brick_voxel_size_m > 0.0f) ? ctrl->brick_voxel_size_m : 0.25f;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    // Fast local SDF occupancy + midpoint obstruction check for real-time 512x512 link map
    const SdfSampleResult smp_end = SampleSdfVoxel(bricks, hash_table, hash_mask, voxel_m, p_sample);
    const SdfSampleResult smp_mid = SampleSdfVoxel(bricks, hash_table, hash_mask, voxel_m, (p_sample + rx) * 0.5f);

    float extra_loss = 0.0f;
    if (smp_end.is_solid) extra_loss += 18.0f;
    if (smp_mid.is_solid) extra_loss += 14.0f;

    const float tx_eirp = (ctrl->tx_power_dbm > 0.0f ? ctrl->tx_power_dbm : 24.0f) + kRfTxGainDbi + kRfRxGainDbi;
    const float local_sinr_db = (tx_eirp - fspl_db - extra_loss) - kRfNoiseFloorDbm;
    const float local_lq = fminf(fmaxf((local_sinr_db + 4.0f) / 28.0f, 0.0f), 1.0f);
    const float base_tau = rf_state ? rf_state->delay_spread_ns : 0.0f;

    d_link_map_rgba16f[py * kRfLinkMapDim + px] = PackRgba16f(local_sinr_db, base_tau, extra_loss, local_lq);
}

} // namespace

cudaError_t LaunchSolveMultipath58GHz(
    LbmGreenEngine& eng,
    bool            update_link_map_512,
    cudaStream_t    stream)
{
    if (!eng.d_ctrl || !eng.d_rf_channel) {
        return cudaErrorInvalidValue;
    }

    SolveMultipath58GHzKernel<<<1, 64, 0, stream>>>(
        eng.d_ctrl,
        eng.d_brick_window[0], eng.d_brick_window[1],
        eng.d_brick_hash[0],   eng.d_brick_hash[1],
        eng.d_rf_ray_taps,     eng.d_rf_channel);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (update_link_map_512 && eng.d_rf_link_map_rgba16f) {
        const dim3 block(16u, 16u, 1u);
        const dim3 grid((kRfLinkMapDim + 15u) / 16u, (kRfLinkMapDim + 15u) / 16u, 1u);
        UpdateRfLinkMap512Kernel<<<grid, block, 0, stream>>>(
            eng.d_ctrl,
            eng.d_brick_window[0], eng.d_brick_window[1],
            eng.d_brick_hash[0],   eng.d_brick_hash[1],
            eng.d_rf_channel,      eng.d_rf_link_map_rgba16f);
        err = cudaGetLastError();
    }
    return err;
}

} // namespace fpv::gpu
