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
inline constexpr int   kRfMaxMarchSteps  = 256;
inline constexpr float kRfMaxPenLossDb   = 120.0f;

__device__ __forceinline__ float SmoothstepF(float edge0, float edge1, float x) noexcept {
    const float denom = edge1 - edge0;
    if (fabsf(denom) < 1e-8f) return (x >= edge1) ? 1.0f : 0.0f;
    const float t = fminf(fmaxf((x - edge0) / denom, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ double SmoothstepD(double edge0, double edge1, double x) noexcept {
    const double denom = edge1 - edge0;
    if (fabs(denom) < 1e-12) return (x >= edge1) ? 1.0 : 0.0;
    const double t = fmin(fmax((x - edge0) / denom, 0.0), 1.0);
    return t * t * (3.0 - 2.0 * t);
}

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

// Deterministic world-space 32-direction isotropic Fibonacci sphere for reflection ray idx in [0..31].
// World-fixed orientation eliminates abrupt 90-deg basis flips when flying directly overhead the pilot.
__device__ __forceinline__ Vec3f FibonacciSphereDir32World(uint32_t idx) noexcept {
    constexpr float kGoldenAngle = 2.39996322972865332f; // pi * (3 - sqrt(5))
    const float z = 1.0f - 2.0f * (static_cast<float>(idx) + 0.5f) * (1.0f / 32.0f);
    const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    const float phi = kGoldenAngle * static_cast<float>(idx);
    return Vec3f{cosf(phi) * r, sinf(phi) * r, z};
}

// Exact 3D DDA empty-brick step: advances across unoccupied 8^3 SDF bricks straight to the
// 0.5-voxel trilinear entry margin of the next brick without blind fixed-step wall overshooting.
__device__ __forceinline__ float StepAcrossEmptyBrick(
    Vec3f p, Vec3f dir, float voxel_size_m, float min_step) noexcept
{
    const float brick_m = 8.0f * voxel_size_m;
    const float inv_b   = 1.0f / brick_m;
    const float bx = floorf(p.x * inv_b);
    const float by = floorf(p.y * inv_b);
    const float bz = floorf(p.z * inv_b);

    const float tx = (dir.x > 1e-6f)  ? (((bx + 1.0f) * brick_m - p.x) / dir.x)
                   : (dir.x < -1e-6f  ? ((bx * brick_m - p.x) / dir.x) : 1.0e9f);
    const float ty = (dir.y > 1e-6f)  ? (((by + 1.0f) * brick_m - p.y) / dir.y)
                   : (dir.y < -1e-6f  ? ((by * brick_m - p.y) / dir.y) : 1.0e9f);
    const float tz = (dir.z > 1e-6f)  ? (((bz + 1.0f) * brick_m - p.z) / dir.z)
                   : (dir.z < -1e-6f  ? ((bz * brick_m - p.z) / dir.z) : 1.0e9f);

    const float t_exit = fminf(fminf(tx, ty), tz);
    if (t_exit > 0.65f * voxel_size_m) {
        // Land right inside the 0.5-voxel trilinear boundary zone of the next brick
        return fmaxf(min_step, t_exit - 0.50f * voxel_size_m);
    }
    // Already inside the boundary margin of an empty neighbor: cross cleanly into the next brick
    return fmaxf(min_step, t_exit + 0.05f * voxel_size_m);
}

struct ChordMarchSummary {
    float    pen_loss_db;
    float    knife_edge_loss_db;
    float    v_max;
    uint32_t los_blocked;
    uint8_t  dominant_mat_id;
};

// Marches direct segment a -> b with exact 3D DDA empty-brick skipping and sub-step
// trapezoidal zero-crossing integration for C0-smooth interior SDF slab attenuation (alpha_np)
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

    const float fine_step = fmaxf(0.25f * voxel_size_m, 0.02f);
    const float min_ke_s  = fminf(0.05f, 0.25f * dist);

    double pen_np = 0.0;
    double v_max  = -10.0;

    float   s        = 0.0f;
    bool    has_prev = false;
    float   s_prev   = 0.0f;
    float   sdf_prev = 4.0f * voxel_size_m;
    uint8_t mat_prev = 0u;

    for (int step = 0; step < 768; ++step) {
        const Vec3f p = a + dir * s;
        const SdfSampleResult smp = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, p);

        if (smp.in_brick && compute_knife_edge && dist > 0.05f) {
            // Evaluate knife-edge clearance along chord; clamp s away from endpoint 1/s singularity
            // while still capturing walls/pillars immediately adjacent to TX or RX when obstructed.
            const bool inside_span = (s >= min_ke_s && (dist - s) >= min_ke_s);
            if (inside_span || smp.sdf_m <= 0.0f) {
                const float s_eff = fminf(fmaxf(s, min_ke_s), dist - min_ke_s);
                const double v = ComputeFresnelDiffractionParamV(
                    static_cast<double>(smp.sdf_m),
                    static_cast<double>(s_eff),
                    static_cast<double>(dist),
                    lambda_m);
                if (v > v_max) v_max = v;
            }
        }

        if (smp.in_brick && smp.sdf_m <= 0.0f) {
            out.los_blocked = 1u;
        }

        // Exact sub-step trapezoidal integration of interior length across [s_prev, s]
        if (has_prev) {
            const float ds_seg = s - s_prev;
            float inside_len = 0.0f;
            uint8_t seg_mat = 0u;
            if (sdf_prev <= 0.0f && smp.sdf_m <= 0.0f) {
                inside_len = ds_seg;
                seg_mat = (smp.mat_id >= 1u && smp.mat_id <= 8u) ? smp.mat_id : mat_prev;
            } else if (sdf_prev > 0.0f && smp.sdf_m <= 0.0f) {
                const float t_enter = fminf(fmaxf(sdf_prev / fmaxf(sdf_prev - smp.sdf_m, 1e-8f), 0.0f), 1.0f);
                inside_len = (1.0f - t_enter) * ds_seg;
                seg_mat = (smp.mat_id >= 1u && smp.mat_id <= 8u) ? smp.mat_id : mat_prev;
            } else if (sdf_prev <= 0.0f && smp.sdf_m > 0.0f) {
                const float t_exit = fminf(fmaxf((-sdf_prev) / fmaxf(smp.sdf_m - sdf_prev, 1e-8f), 0.0f), 1.0f);
                inside_len = t_exit * ds_seg;
                seg_mat = (mat_prev >= 1u && mat_prev <= 8u) ? mat_prev : smp.mat_id;
            }

            if (inside_len > 0.0f) {
                out.los_blocked = 1u;
                const uint8_t mid = (seg_mat >= 1u && seg_mat <= 8u) ? seg_mat : 1u;
                if (out.dominant_mat_id == 0u) out.dominant_mat_id = mid;
                const ItuMaterialProps props = EvalItuMaterial58GHz(mid, freq_ghz);
                pen_np += props.alpha_np_m * static_cast<double>(inside_len);
                if (pen_np * kRfNpToDb >= static_cast<double>(kRfMaxPenLossDb)) {
                    pen_np = static_cast<double>(kRfMaxPenLossDb) / kRfNpToDb;
                    if (!compute_knife_edge) break;
                }
            }
        }

        if (s >= dist) break;

        s_prev   = s;
        sdf_prev = smp.in_brick ? smp.sdf_m : (4.0f * voxel_size_m);
        mat_prev = smp.mat_id;
        has_prev = true;

        float ds = fine_step;
        if (!smp.in_brick) {
            ds = StepAcrossEmptyBrick(p, dir, voxel_size_m, fine_step);
        } else if (smp.sdf_m > 0.0f) {
            // Adaptive sphere-trace step while keeping dense sampling near the zero-crossing
            ds = fminf(fmaxf(fine_step, 0.45f * smp.sdf_m), 4.0f * voxel_size_m);
        } else {
            ds = fine_step;
        }
        s = fminf(s + ds, dist);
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

// Sub-brick smooth sphere-tracer against the sparse SdfMaterialBrick Morton hash table.
// Uses exact 3D DDA empty-brick skipping + 4-step safeguarded secant/bisection root refinement
// to localize the SDF=0 surface to < 1 mm without voxel-face popping.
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

    const float hit_eps  = 0.02f * voxel_size_m;
    const float min_step = fmaxf(0.15f * voxel_size_m, 0.015f);
    float t = t_min;
    bool  has_prev = false;
    float t_prev   = t_min;
    float sdf_prev = 4.0f * voxel_size_m;

    for (int step = 0; step < kRfMaxMarchSteps && t < t_max; ++step) {
        const Vec3f p = origin + dir * t;
        const SdfSampleResult smp = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_size_m, p);
        if (!smp.in_brick) {
            t_prev   = t;
            sdf_prev = 4.0f * voxel_size_m;
            has_prev = true;
            t += StepAcrossEmptyBrick(p, dir, voxel_size_m, min_step);
            continue;
        }
        if (smp.sdf_m <= hit_eps) {
            float t_ref = t;
            if (has_prev && sdf_prev > 0.0f && smp.sdf_m <= 0.0f) {
                // 4-step safeguarded secant/bisection root-finding on exact zero crossing
                float ta = t_prev;
                float tb = t;
                float fa = sdf_prev;
                float fb = smp.sdf_m;
                for (int it = 0; it < 4; ++it) {
                    const float denom = fa - fb;
                    float tm = (denom > 1e-7f) ? (ta + (tb - ta) * (fa / denom)) : (0.5f * (ta + tb));
                    tm = fminf(fmaxf(tm, ta + 0.1f * (tb - ta)), tb - 0.1f * (tb - ta));
                    const SdfSampleResult sm = SampleSdfTrilinear(
                        bricks, hash_table, hash_mask, voxel_size_m, origin + dir * tm);
                    if (sm.sdf_m <= 0.0f) {
                        tb = tm; fb = sm.sdf_m;
                    } else {
                        ta = tm; fa = sm.sdf_m;
                    }
                }
                t_ref = 0.5f * (ta + tb);
            } else {
                // Grazing contact or started inside: 2 small corrective steps
                t_ref = fmaxf(t_min, t + smp.sdf_m);
                const SdfSampleResult sm = SampleSdfTrilinear(
                    bricks, hash_table, hash_mask, voxel_size_m, origin + dir * t_ref);
                if (sm.in_brick) {
                    t_ref = fmaxf(t_min, t_ref + sm.sdf_m);
                }
            }

            const Vec3f p_hit = origin + dir * t_ref;
            Vec3f n = ComputeSdfNormal(bricks, hash_table, hash_mask, voxel_size_m, p_hit);
            if (n.dot(dir) > 0.0f) {
                n = -n; // Orient normal toward incoming ray
            }

            // Sample material slightly inside the surface along -n for consistent surface ID
            const SdfSampleResult inside_tri = SampleSdfTrilinear(
                bricks, hash_table, hash_mask, voxel_size_m, p_hit - n * (0.25f * voxel_size_m));
            uint8_t mid = inside_tri.mat_id;
            if (mid == 0u) mid = smp.mat_id;
            if (mid == 0u) {
                const SdfSampleResult inside_vox = SampleSdfVoxel(
                    bricks, hash_table, hash_mask, voxel_size_m, p_hit - n * (0.60f * voxel_size_m));
                mid = (inside_vox.mat_id >= 1u && inside_vox.mat_id <= 8u) ? inside_vox.mat_id : 1u;
            }
            res.hit    = true;
            res.t_hit  = t_ref;
            res.pos    = p_hit;
            res.normal = n;
            res.mat_id = mid;
            return res;
        }

        t_prev   = t;
        sdf_prev = smp.sdf_m;
        has_prev = true;
        t += fminf(fmaxf(min_step, 0.75f * smp.sdf_m), 4.0f * voxel_size_m);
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
    __shared__ RfRayTap s_taps2[kRfRayCount];
    __shared__ float    s_los_pen_db;
    __shared__ float    s_los_ke_db;
    __shared__ uint32_t s_los_blocked;

    const uint32_t bank = ctrl->active_brick_bank & 1u;
    const SdfMaterialBrick* __restrict__ bricks     = (bank == 0u) ? bricks0 : bricks1;
    const SdfBrickHashSlot* __restrict__ hash_table = (bank == 0u) ? hash0   : hash1;

    const uint32_t tid = threadIdx.x;
    const Vec3f tx = ctrl->drone_pos_world;
    const Vec3f rx = ctrl->pilot_pos_world;
    const Vec3f tx_ant = ctrl->drone_ant_dir_world;
    const Vec3f rx_ant = ctrl->pilot_ant_dir_world;
    const Vec3f chord = rx - tx;
    const float chord_len = chord.length();
    const float chord_dist = fmaxf(chord_len, 0.25f);
    const Vec3f chord_dir = (chord_len > 1e-5f) ? (chord / chord_len) : Vec3f{1.0f, 0.0f, 0.0f};

    const double freq_ghz = (ctrl->carrier_freq_ghz > 0.1f) ? static_cast<double>(ctrl->carrier_freq_ghz) : kRfDefaultFreqGHz;
    const double lambda_m = kRfSpeedOfLightMps / (freq_ghz * 1.0e9);
    const float  voxel_m  = (ctrl->brick_voxel_size_m > 0.0f) ? ctrl->brick_voxel_size_m : 0.25f;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    const CircularJonesWeights j_tx = ComputeCircularJonesWeights(static_cast<double>(ctrl->tx_axial_ratio_db));
    const CircularJonesWeights j_rx = ComputeCircularJonesWeights(static_cast<double>(ctrl->rx_axial_ratio_db));

    if (tid < kRfRayCount) {
        RfRayTap tap1{};
        RfRayTap tap2{};
        tap1.valid = 0u;
        tap2.valid = 0u;

        if (tid == 0u) {
            // Ray 0: Direct TX -> RX chord (FSPL + TX/RX cloverleaf pattern + slab penetration + knife-edge)
            const ChordMarchSummary cm = MarchChordSdf(
                bricks, hash_table, hash_mask, voxel_m, freq_ghz, lambda_m, tx, rx, true);

            s_los_pen_db  = cm.pen_loss_db;
            s_los_ke_db   = cm.knife_edge_loss_db;
            s_los_blocked = cm.los_blocked;

            // Smooth C1 transition across grazing edge (v = 0):
            // Diffracted power g_ke always governs grazing clearance; through-slab power g_pen
            // blends smoothly via Fresnel penetration depth w_depth = smoothstep(0, 0.8, v_max)
            // so touching an obstacle edge never creates an unphysical +6 dB gain jump.
            const double g_ke = pow(10.0, -static_cast<double>(cm.knife_edge_loss_db) / 10.0);
            double g_eff = g_ke;
            if (cm.los_blocked != 0u) {
                const double g_pen   = pow(10.0, -static_cast<double>(cm.pen_loss_db) / 10.0);
                const double w_depth = SmoothstepD(0.0, 0.8, static_cast<double>(cm.v_max));
                g_eff = fmin(1.0, g_ke + (w_depth * w_depth) * g_pen);
            }
            const double extra_amp = sqrt(fmax(g_eff, 1e-24));

            // TX/RX dipole/cloverleaf toroidal elevation pattern
            const double ant_pat_amp = EvalCloverleafElevationGainAmp(chord_dir, tx_ant)
                                     * EvalCloverleafElevationGainAmp(-chord_dir, rx_ant);

            const ComplexD j_los = EvalCircularJonesLOS(j_tx, j_rx, true);
            const double friis_amp = lambda_m / (4.0 * kRfPi * static_cast<double>(chord_dist));
            const double phase = -2.0 * kRfPi * static_cast<double>(chord_dist) / lambda_m;
            const ComplexD carrier{cos(phase), sin(phase)};
            const ComplexD h0 = j_los * carrier * (friis_amp * extra_amp * ant_pat_amp);

            tap1.amp_re         = static_cast<float>(h0.re);
            tap1.amp_im         = static_cast<float>(h0.im);
            tap1.excess_delay_s = 0.0f;
            tap1.path_len_m     = chord_dist;
            tap1.attenuation_db = (extra_amp > 1e-12) ? static_cast<float>(-20.0 * log10(extra_amp)) : kRfMaxPenLossDb;
            tap1.bounce_count   = 0u;
            tap1.valid          = 1u;
            tap1.mat_id         = cm.dominant_mat_id;
        } else {
            // Rays 1..32: 1-bounce & 2-bounce specular reflections over SdfMaterialBrick hash
            const Vec3f d1 = FibonacciSphereDir32World(tid - 1u);
            const double tx_pat_d1 = EvalCloverleafElevationGainAmp(d1, tx_ant);
            const RayHitResult hit1 = TraceSdfRay(
                bricks, hash_table, hash_mask, voxel_m, tx, d1, fmaxf(0.15f, voxel_m), kRfMaxRayDistM);

            if (hit1.hit) {
                const ItuMaterialProps mat1 = EvalItuMaterial58GHz(hit1.mat_id, freq_ghz);
                const Vec3f refl1 = (d1 - hit1.normal * (2.0f * d1.dot(hit1.normal))).normalized();
                const Vec3f p1_safe = hit1.pos + hit1.normal * (0.45f * voxel_m);
                const double cos_i1 = fmax(0.0, static_cast<double>(hit1.normal.dot(-d1)));
                const FresnelCircularResult f1 = ComputeFresnelCircular(mat1.eps_r, cos_i1);

                // --- 1-Bounce Specular Contribution to RX ---
                const Vec3f p1_to_rx = rx - p1_safe;
                const float d1_rx = p1_to_rx.length();
                if (d1_rx > 0.1f) {
                    const Vec3f dir1_rx = p1_to_rx / d1_rx;
                    const float cos_out = hit1.normal.dot(dir1_rx);
                    const float cos_spec = fmaxf(0.0f, refl1.dot(dir1_rx));
                    if (cos_out > 0.0f && cos_spec > 0.20f) {
                        const float win = SmoothstepF(0.0f, 0.12f, cos_out)
                                        * SmoothstepF(0.20f, 0.35f, cos_spec);
                        const float lobe = powf(cos_spec, 6.0f) * win;
                        if (lobe > 1e-6f) {
                            const ComplexD j1 = EvalCircularJones1Bounce(j_tx, j_rx, f1.gamma_same, f1.gamma_opp, true);
                            const ChordMarchSummary vis1 = MarchChordSdf(
                                bricks, hash_table, hash_mask, voxel_m, freq_ghz, lambda_m, p1_safe, rx, false);
                            const double vis_amp = pow(10.0, -static_cast<double>(vis1.pen_loss_db) / 20.0);
                            const double rx_pat1 = EvalCloverleafElevationGainAmp(-dir1_rx, rx_ant);

                            const double L1 = static_cast<double>(hit1.t_hit + d1_rx);
                            const double friis1 = lambda_m / (4.0 * kRfPi * fmax(L1, 0.25));
                            const double ph1 = -2.0 * kRfPi * L1 / lambda_m;
                            const ComplexD c1{cos(ph1), sin(ph1)};

                            const ComplexD h1 = j1 * c1 * (friis1 * vis_amp * tx_pat_d1 * rx_pat1 * static_cast<double>(lobe));
                            if (h1.normSq() > 1e-28) {
                                const double excess_m = fmax(0.0, L1 - static_cast<double>(chord_dist));
                                tap1.amp_re         = static_cast<float>(h1.re);
                                tap1.amp_im         = static_cast<float>(h1.im);
                                tap1.excess_delay_s = static_cast<float>(excess_m / kRfSpeedOfLightMps);
                                tap1.path_len_m     = static_cast<float>(L1);
                                tap1.attenuation_db = static_cast<float>(-10.0 * log10(h1.normSq()));
                                tap1.bounce_count   = 1u;
                                tap1.valid          = 1u;
                                tap1.mat_id         = hit1.mat_id;
                            }
                        }
                    }
                }

                // --- 2-Bounce Specular Contribution (RHCP -> LHCP -> RHCP co-polar recovery!) ---
                const RayHitResult hit2 = TraceSdfRay(
                    bricks, hash_table, hash_mask, voxel_m, p1_safe, refl1, fmaxf(0.15f, voxel_m),
                    fmaxf(1.0f, kRfMaxRayDistM - hit1.t_hit));
                if (hit2.hit) {
                    const Vec3f p2_safe = hit2.pos + hit2.normal * (0.45f * voxel_m);
                    const Vec3f p2_to_rx = rx - p2_safe;
                    const float d2_rx = p2_to_rx.length();
                    if (d2_rx > 0.1f) {
                        const Vec3f dir2_rx = p2_to_rx / d2_rx;
                        const Vec3f refl2 = (refl1 - hit2.normal * (2.0f * refl1.dot(hit2.normal))).normalized();
                        const float cos_out2 = hit2.normal.dot(dir2_rx);
                        const float cos_spec2 = fmaxf(0.0f, refl2.dot(dir2_rx));
                        if (cos_out2 > 0.0f && cos_spec2 > 0.20f) {
                            const float win2 = SmoothstepF(0.0f, 0.12f, cos_out2)
                                             * SmoothstepF(0.20f, 0.35f, cos_spec2);
                            const float lobe2 = powf(cos_spec2, 6.0f) * win2;
                            if (lobe2 > 1e-6f) {
                                const double cos_i2 = fmax(0.0, static_cast<double>(hit2.normal.dot(-refl1)));
                                const ItuMaterialProps mat2 = EvalItuMaterial58GHz(hit2.mat_id, freq_ghz);
                                const FresnelCircularResult f2 = ComputeFresnelCircular(mat2.eps_r, cos_i2);
                                const ComplexD j2 = EvalCircularJones2Bounce(
                                    j_tx, j_rx, f1.gamma_same, f1.gamma_opp, f2.gamma_same, f2.gamma_opp, true);

                                const ChordMarchSummary vis2 = MarchChordSdf(
                                    bricks, hash_table, hash_mask, voxel_m, freq_ghz, lambda_m, p2_safe, rx, false);
                                const double vis_amp2 = pow(10.0, -static_cast<double>(vis2.pen_loss_db) / 20.0);
                                const double rx_pat2  = EvalCloverleafElevationGainAmp(-dir2_rx, rx_ant);

                                const double L2 = static_cast<double>(hit1.t_hit + hit2.t_hit + d2_rx);
                                const double friis2 = lambda_m / (4.0 * kRfPi * fmax(L2, 0.25));
                                const double ph2 = -2.0 * kRfPi * L2 / lambda_m;
                                const ComplexD c2{cos(ph2), sin(ph2)};

                                const ComplexD h2 = j2 * c2 * (friis2 * vis_amp2 * tx_pat_d1 * rx_pat2 * static_cast<double>(lobe2));
                                if (h2.normSq() > 1e-28) {
                                    const double excess_m = fmax(0.0, L2 - static_cast<double>(chord_dist));
                                    tap2.amp_re         = static_cast<float>(h2.re);
                                    tap2.amp_im         = static_cast<float>(h2.im);
                                    tap2.excess_delay_s = static_cast<float>(excess_m / kRfSpeedOfLightMps);
                                    tap2.path_len_m     = static_cast<float>(L2);
                                    tap2.attenuation_db = static_cast<float>(-10.0 * log10(h2.normSq()));
                                    tap2.bounce_count   = 2u;
                                    tap2.valid          = 1u;
                                    tap2.mat_id         = hit2.mat_id;
                                }
                            }
                        }
                    }
                }
            }
        }

        s_taps[tid]  = tap1;
        s_taps2[tid] = tap2;
        if (d_taps) {
            const float p1 = tap1.valid ? (tap1.amp_re * tap1.amp_re + tap1.amp_im * tap1.amp_im) : 0.0f;
            const float p2 = tap2.valid ? (tap2.amp_re * tap2.amp_re + tap2.amp_im * tap2.amp_im) : 0.0f;
            d_taps[tid] = (p2 > p1) ? tap2 : tap1;
        }
    }

    __syncthreads();

    // Thread 0 coherently reduces LOS + all 1-bounce & 2-bounce taps into RfChannelState
    if (tid == 0u && d_out_state) {
        double h_sum_re = 0.0;
        double h_sum_im = 0.0;
        double p_total  = 0.0;
        double p_multipath_isi = 0.0;
        double tau_num  = 0.0;
        double tau2_num = 0.0;

        const double p_los = static_cast<double>(s_taps[0].amp_re) * static_cast<double>(s_taps[0].amp_re)
                           + static_cast<double>(s_taps[0].amp_im) * static_cast<double>(s_taps[0].amp_im);
        double echo_p_sum  = 0.0;
        double echo_p2_sum = 0.0;
        double echo_p2_tau = 0.0;

        auto accum_tap = [&](const RfRayTap& tp, bool is_echo) {
            if (tp.valid == 0u) return;
            const double re = static_cast<double>(tp.amp_re);
            const double im = static_cast<double>(tp.amp_im);
            const double pk = re * re + im * im;
            const double tk = static_cast<double>(tp.excess_delay_s);

            h_sum_re += re;
            h_sum_im += im;
            p_total  += pk;
            tau_num  += pk * tk;
            tau2_num += pk * tk * tk;

            if (is_echo) {
                // Smooth ISI onset window from half-symbol (25 ns) to full-symbol (50 ns) @ 20 MHz BW
                const double isi_w = SmoothstepD(25.0e-9, 50.0e-9, tk);
                p_multipath_isi += isi_w * pk;

                echo_p_sum  += pk;
                echo_p2_sum += pk * pk;
                echo_p2_tau += (pk * pk) * tk;
            }
        };

        accum_tap(s_taps[0], false);
        for (uint32_t k = 1u; k < kRfRayCount; ++k) {
            accum_tap(s_taps[k],  true);
            accum_tap(s_taps2[k], true);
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

        // Smooth power-squared-weighted dominant echo delay [us] & amplitude gain [0..1]
        double dom_echo_p = 0.0;
        double dom_echo_delay_s = 0.0;
        if (echo_p2_sum > 1e-48 && echo_p_sum > 1e-24) {
            dom_echo_p       = echo_p2_sum / echo_p_sum;
            dom_echo_delay_s = echo_p2_tau / echo_p2_sum;
        }
        const double ghost_delay_us = dom_echo_delay_s * 1.0e6;
        const double ghost_gain = (p_los > 1e-24)
                                ? fmin(1.0, sqrt(dom_echo_p / fmax(p_los, 1e-24)))
                                : (dom_echo_p > 1e-24 ? 1.0 : 0.0);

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

    const Vec3f delta = rx - p_sample;
    const float dist = fmaxf(delta.length(), 0.5f);
    const Vec3f ray_dir = (delta.length() > 1e-5f) ? (delta / delta.length()) : Vec3f{1.0f, 0.0f, 0.0f};
    const double freq_ghz = (ctrl->carrier_freq_ghz > 0.1f) ? static_cast<double>(ctrl->carrier_freq_ghz) : kRfDefaultFreqGHz;
    const double lambda_m = kRfSpeedOfLightMps / (freq_ghz * 1.0e9);
    const float fspl_db = static_cast<float>(20.0 * log10(4.0 * kRfPi * static_cast<double>(dist) / lambda_m));

    const float voxel_m = (ctrl->brick_voxel_size_m > 0.0f) ? ctrl->brick_voxel_size_m : 0.25f;
    const uint32_t hash_mask = (ctrl->brick_hash_capacity >= 2u) ? (ctrl->brick_hash_capacity - 1u) : 0u;

    // Smooth trilinear SDF occupancy + midpoint obstruction attenuation (eliminates voxel-face aliasing)
    const SdfSampleResult smp_end = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_m, p_sample);
    const SdfSampleResult smp_mid = SampleSdfTrilinear(bricks, hash_table, hash_mask, voxel_m, (p_sample + rx) * 0.5f);

    float extra_loss = 0.0f;
    if (smp_end.in_brick) extra_loss += 18.0f * SmoothstepF(voxel_m, -voxel_m, smp_end.sdf_m);
    if (smp_mid.in_brick) extra_loss += 14.0f * SmoothstepF(voxel_m, -voxel_m, smp_mid.sdf_m);

    // Include TX/RX dipole/cloverleaf elevation pattern
    const double ant_pow = EvalCloverleafElevationGainPow(ray_dir, ctrl->drone_ant_dir_world)
                         * EvalCloverleafElevationGainPow(-ray_dir, ctrl->pilot_ant_dir_world);
    const float ant_pat_db = static_cast<float>(10.0 * log10(fmax(ant_pow, 1e-6)));

    const float tx_eirp = (ctrl->tx_power_dbm > 0.0f ? ctrl->tx_power_dbm : 24.0f) + kRfTxGainDbi + kRfRxGainDbi;
    const float local_sinr_db = (tx_eirp + ant_pat_db - fspl_db - extra_loss) - kRfNoiseFloorDbm;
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
