// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — JoltPhysics 4 GiB LRU Spatial Chunk Cache
// & 16-32 kHz Swept Blade-Tip / Viscoelastic Whoop-Duct Torus CCD

#include "jolt_world_cache.h"

#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Geometry/Triangle.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/PhysicsMaterialSimple.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace fpv::world {

namespace {

// Thread-safe global JoltPhysics bootstrap guard (ref-counted across instances)
std::mutex g_jolt_init_mutex;
uint32_t   g_jolt_ref_count = 0u;

void AcquireJoltGlobal() {
    std::lock_guard<std::mutex> lock(g_jolt_init_mutex);
    if (g_jolt_ref_count == 0u) {
        JPH::RegisterDefaultAllocator();
        if (JPH::Factory::sInstance == nullptr) {
            JPH::Factory::sInstance = new JPH::Factory();
        }
        JPH::RegisterTypes();
    }
    ++g_jolt_ref_count;
}

void ReleaseJoltGlobal() {
    std::lock_guard<std::mutex> lock(g_jolt_init_mutex);
    if (g_jolt_ref_count > 0u) {
        --g_jolt_ref_count;
        if (g_jolt_ref_count == 0u) {
            JPH::UnregisterTypes();
            delete JPH::Factory::sInstance;
            JPH::Factory::sInstance = nullptr;
        }
    }
}

namespace Layers {
static constexpr JPH::ObjectLayer kNonMoving = 0;
static constexpr JPH::ObjectLayer kMoving    = 1;
} // namespace Layers

namespace BroadPhaseLayers {
static constexpr JPH::BroadPhaseLayer kNonMoving(0);
static constexpr JPH::BroadPhaseLayer kMoving(1);
static constexpr JPH::uint            kNumLayers = 2;
} // namespace BroadPhaseLayers

class WorldBPLayerInterface final : public JPH::BroadPhaseLayerInterface {
public:
    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::kNumLayers; }

    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override {
        return (inLayer == Layers::kNonMoving) ? BroadPhaseLayers::kNonMoving : BroadPhaseLayers::kMoving;
    }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const override {
        switch (static_cast<JPH::BroadPhaseLayer::Type>(inLayer)) {
            case 0: return "STATIC_WORLD";
            case 1: return "MOVING";
            default: return "UNKNOWN";
        }
    }
#endif
};

class WorldObjectVsBPLayerFilter final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer1, JPH::BroadPhaseLayer inLayer2) const override {
        if (inLayer1 == Layers::kNonMoving) {
            return inLayer2 == BroadPhaseLayers::kMoving;
        }
        return true;
    }
};

class WorldObjectLayerPairFilter final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inObj1, JPH::ObjectLayer inObj2) const override {
        if (inObj1 == Layers::kNonMoving) {
            return inObj2 == Layers::kMoving;
        }
        return true;
    }
};

// Custom lightweight PhysicsMaterial carrying ITU-R P.2040-3 material ID
class ItuPhysicsMaterial final : public JPH::PhysicsMaterial {
public:
    explicit ItuPhysicsMaterial(uint8_t itu_id) : itu_mat_id_(itu_id) {}
    uint8_t GetItuMaterialId() const noexcept { return itu_mat_id_; }

private:
    uint8_t itu_mat_id_ = 1u;
};

struct Vec3iHash {
    size_t operator()(const Vec3i& c) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(c.x)) * 73856093ULL ^
                     static_cast<uint64_t>(static_cast<uint32_t>(c.y)) * 19349663ULL ^
                     static_cast<uint64_t>(static_cast<uint32_t>(c.z)) * 83492791ULL;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

inline JPH::Vec3 ToJph(const Vec3f& v) noexcept { return JPH::Vec3(v.x, v.y, v.z); }
inline JPH::RVec3 ToJphR(const Vec3d& v) noexcept {
    return JPH::RVec3(static_cast<JPH::Real>(v.x), static_cast<JPH::Real>(v.y), static_cast<JPH::Real>(v.z));
}
inline JPH::Quat ToJphQ(const Quatd& q) noexcept {
    const Quatd nq = q.normalized();
    return JPH::Quat(static_cast<float>(nq.x), static_cast<float>(nq.y), static_cast<float>(nq.z),
                     static_cast<float>(nq.w));
}
inline Vec3f FromJph(const JPH::Vec3& v) noexcept { return {v.GetX(), v.GetY(), v.GetZ()}; }

inline bool IsFiniteVec3f(const Vec3f& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline bool IsFiniteVec3d(const Vec3d& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline bool IsFiniteQuatd(const Quatd& q) noexcept {
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
}

inline constexpr size_t kMaxRetainedChunkTriangles = 2048u;
inline constexpr size_t kMaxRetainedChunkBoxes     = 256u;

inline bool IsDuplicateLookaheadTriangle(const std::vector<WorldTriangle>& existing,
                                         const WorldTriangle&              cand) noexcept {
    const Vec3f cand_c = (cand.v0 + cand.v1 + cand.v2) * (1.0f / 3.0f);
    const Vec3f cand_n = (cand.v1 - cand.v0).cross(cand.v2 - cand.v0).normalized();
    if (cand_n.lengthSq() < 0.25f) return true; // Degenerate triangle
    constexpr float kDupRadiusSq = 0.15f * 0.15f;
    for (const auto& t : existing) {
        if (t.itu_mat_id != cand.itu_mat_id) continue;
        const Vec3f c = (t.v0 + t.v1 + t.v2) * (1.0f / 3.0f);
        if ((c - cand_c).lengthSq() > kDupRadiusSq) continue;
        const Vec3f n = (t.v1 - t.v0).cross(t.v2 - t.v0).normalized();
        if (n.dot(cand_n) > 0.96f) {
            return true;
        }
    }
    return false;
}

inline bool IsDuplicateBox(const std::vector<WorldBox>& existing, const WorldBox& cand) noexcept {
    constexpr float kCenterTolSq = 0.10f * 0.10f;
    constexpr float kExtTolSq    = 0.05f * 0.05f;
    for (const auto& b : existing) {
        if (b.itu_mat_id != cand.itu_mat_id) continue;
        if ((b.center - cand.center).lengthSq() <= kCenterTolSq &&
            (b.half_extents - cand.half_extents).lengthSq() <= kExtTolSq) {
            return true;
        }
    }
    return false;
}

inline float ComputeRigidBodyEffMass(const Vec3f& r_world,
                                     const Vec3f& dir_world,
                                     const Quatd& q_bw,
                                     float        mass_kg,
                                     const Vec3f& inertia_diag_kgm2) noexcept {
    const float inv_m = 1.0f / std::max(mass_kg, 1e-4f);
    const float ix    = std::max(inertia_diag_kgm2.x, 1e-7f);
    const float iy    = std::max(inertia_diag_kgm2.y, 1e-7f);
    const float iz    = std::max(inertia_diag_kgm2.z, 1e-7f);

    const Vec3f r_cross_d_w = r_world.cross(dir_world);
    const Vec3f r_cross_d_b = ToVec3f(q_bw.rotateInverse(ToVec3d(r_cross_d_w)));
    const float ang_term    = (r_cross_d_b.x * r_cross_d_b.x) / ix +
                              (r_cross_d_b.y * r_cross_d_b.y) / iy +
                              (r_cross_d_b.z * r_cross_d_b.z) / iz;
    return 1.0f / std::max(inv_m + ang_term, 1e-6f);
}

inline Quatd SlerpQuat(const Quatd& a, const Quatd& b, double t) noexcept {
    Quatd qa = a.normalized();
    Quatd qb = b.normalized();
    double dot = qa.w * qb.w + qa.x * qb.x + qa.y * qb.y + qa.z * qb.z;
    if (dot < 0.0) {
        qb  = {-qb.w, -qb.x, -qb.y, -qb.z};
        dot = -dot;
    }
    if (dot > 0.9995) {
        Quatd r{qa.w + t * (qb.w - qa.w), qa.x + t * (qb.x - qa.x),
                qa.y + t * (qb.y - qa.y), qa.z + t * (qb.z - qa.z)};
        return r.normalized();
    }
    const double theta0    = std::acos(std::clamp(dot, -1.0, 1.0));
    const double sin_t0    = std::sin(theta0);
    const double s0        = std::sin((1.0 - t) * theta0) / sin_t0;
    const double s1        = std::sin(t * theta0) / sin_t0;
    return {s0 * qa.w + s1 * qb.w, s0 * qa.x + s1 * qb.x,
            s0 * qa.y + s1 * qb.y, s0 * qa.z + s1 * qb.z};
}

inline void BuildOrthonormalBasis(const Vec3f& axis_in, Vec3f& out_u, Vec3f& out_v, Vec3f& out_w) noexcept {
    out_w = axis_in.normalized();
    if (out_w.lengthSq() < 0.5f) {
        out_w = {0.0f, 0.0f, 1.0f};
    }
    // Right-handed Gram-Schmidt basis so standard rotor axis (0,0,+1) maps psi=0 -> +X, psi=pi/2 -> +Y
    const Vec3f ref = (std::fabs(out_w.x) < 0.9f) ? Vec3f{1.0f, 0.0f, 0.0f} : Vec3f{0.0f, 1.0f, 0.0f};
    out_u = (ref - out_w * ref.dot(out_w)).normalized();
    out_v = out_w.cross(out_u).normalized();
}

inline void RecomputeBladeMassProperties(uint16_t mask,
                                         float    r_hub,
                                         float    r_tip,
                                         float    mean_chord,
                                         float    e_beta,
                                         float    blade_mass,
                                         float&   out_surviving_r,
                                         float&   out_mr,
                                         float&   out_i_beta,
                                         float&   out_i_theta) noexcept {
    const float dr         = (r_tip - r_hub) / static_cast<float>(kBemtStations);
    const float m_station  = blade_mass / static_cast<float>(kBemtStations);
    float       max_r      = r_hub;
    float       mr_sum     = 0.0f;
    float       ib_sum     = 0.0f;
    float       it_sum     = 0.0f;
    bool        any_intact = false;

    for (int i = 0; i < kBemtStations; ++i) {
        if (((mask >> i) & 1u) == 0u) continue;
        any_intact   = true;
        const float r_i  = r_hub + (static_cast<float>(i) + 0.5f) * dr;
        const float r_hi = r_hub + static_cast<float>(i + 1) * dr;
        if (r_hi > max_r) max_r = r_hi;
        mr_sum += m_station * r_i;
        const float rh = std::max(0.0f, r_i - e_beta);
        ib_sum += m_station * rh * rh;
        it_sum += (1.0f / 12.0f) * m_station * mean_chord * mean_chord;
    }

    out_surviving_r = any_intact ? max_r : 0.0f;
    out_mr          = mr_sum;
    out_i_beta      = std::max(ib_sum, 1e-9f);
    out_i_theta     = std::max(it_sum, 1e-11f);
}

struct ChunkCacheEntry {
    Vec3i                     coord{};
    uint64_t                  version    = 0ULL;
    uint64_t                  size_bytes = 0ULL;
    JPH::BodyID               body_id{};
    JPH::ShapeRefC            shape;
    ChunkGeometryDesc         retained_geom; // Preserved for incremental kChunkFlagAppend updates
    std::list<Vec3i>::iterator lru_it;
};

} // namespace

struct JoltWorldCache::Impl {
    uint64_t                   budget_bytes = kDefaultLruBudgetBytes;
    WorldBPLayerInterface      bp_layer_iface;
    WorldObjectVsBPLayerFilter obj_vs_bp_filter;
    WorldObjectLayerPairFilter obj_pair_filter;
    JPH::PhysicsSystem         physics_system;

    // Shared ITU material instances (indices 0..8)
    JPH::PhysicsMaterialList itu_materials;

    // Strict lock hierarchy: ingest_mutex (writers only) -> cache_mutex (shared readers / brief writer swap)
    std::mutex                                          ingest_mutex;
    mutable std::shared_mutex                           cache_mutex;
    std::list<Vec3i>                                    lru_order; // Front = MRU, Back = LRU
    std::unordered_map<Vec3i, ChunkCacheEntry, Vec3iHash> chunks;
    uint64_t                                            used_bytes     = 0ULL;
    uint64_t                                            total_inserts  = 0ULL;
    uint64_t                                            eviction_count = 0ULL;

    mutable std::atomic<uint64_t> blade_queries{0ULL};
    mutable std::atomic<uint64_t> duct_queries{0ULL};
    mutable std::atomic<uint64_t> hull_queries{0ULL};

    Impl(uint64_t budget, uint32_t max_bodies) : budget_bytes(budget) {
        AcquireJoltGlobal();
        const JPH::uint num_bodies = std::max<JPH::uint>(1024u, max_bodies);
        physics_system.Init(num_bodies,
                            0u,     // Default body mutex count
                            num_bodies,
                            4096u,  // Max contact constraints
                            bp_layer_iface,
                            obj_vs_bp_filter,
                            obj_pair_filter);

        itu_materials.resize(9u);
        for (uint8_t m = 0u; m < 9u; ++m) {
            itu_materials[m] = new ItuPhysicsMaterial(m);
        }
    }

    ~Impl() {
        ClearLocked();
        itu_materials.clear();
        ReleaseJoltGlobal();
    }

    void ClearLocked() {
        JPH::BodyInterface& bi = physics_system.GetBodyInterface();
        for (auto& kv : chunks) {
            if (!kv.second.body_id.IsInvalid()) {
                bi.RemoveBody(kv.second.body_id);
                bi.DestroyBody(kv.second.body_id);
            }
        }
        chunks.clear();
        lru_order.clear();
        used_bytes = 0ULL;
    }

    // Compiles immutable Jolt ShapeRefC off-lock from triangles, boxes, convex hulls, and heightfields.
    bool CompileChunkShape(const ChunkGeometryDesc& desc,
                           JPH::ShapeRefC&          out_shape,
                           uint64_t&                out_est_bytes) const {
        struct SubShapeItem {
            JPH::ShapeRefC shape;
            JPH::Vec3      pos;
            JPH::Quat      rot;
        };
        std::vector<SubShapeItem> parts;
        uint64_t est_bytes = sizeof(ChunkCacheEntry);

        // 1. Triangle MeshShape
        if (!desc.triangles.empty()) {
            JPH::TriangleList jph_tris;
            jph_tris.reserve(desc.triangles.size());
            for (const auto& t : desc.triangles) {
                if (!IsFiniteVec3f(t.v0) || !IsFiniteVec3f(t.v1) || !IsFiniteVec3f(t.v2)) continue;
                const JPH::Vec3 v0 = ToJph(t.v0);
                const JPH::Vec3 v1 = ToJph(t.v1);
                const JPH::Vec3 v2 = ToJph(t.v2);
                // Reject degenerate triangles cleanly
                if ((v1 - v0).Cross(v2 - v0).LengthSq() < 1e-12f) continue;
                const uint32_t mat_idx = (t.itu_mat_id < 9u) ? static_cast<uint32_t>(t.itu_mat_id) : 1u;
                jph_tris.emplace_back(v0, v1, v2, mat_idx);
            }
            if (!jph_tris.empty()) {
                JPH::MeshShapeSettings mesh_settings(jph_tris, itu_materials);
                mesh_settings.mActiveEdgeCosThresholdAngle = 0.996195f; // ~5 deg active edge filter
                auto res = mesh_settings.Create();
                if (res.IsValid()) {
                    parts.push_back({res.Get(), JPH::Vec3::sZero(), JPH::Quat::sIdentity()});
                    // Conservative BVH + triangle footprint estimate (~96 bytes/tri + 4 KB header)
                    est_bytes += 4096ULL + static_cast<uint64_t>(jph_tris.size()) * 96ULL;
                }
            }
        }

        // 2. Oriented / Axis-Aligned BoxShapes
        for (const auto& b : desc.boxes) {
            if (!IsFiniteVec3f(b.center) || !IsFiniteVec3f(b.half_extents) || !IsFiniteQuatd(b.rotation)) {
                continue;
            }
            if (b.half_extents.x <= 1e-4f || b.half_extents.y <= 1e-4f || b.half_extents.z <= 1e-4f) {
                continue;
            }
            const uint8_t mat_idx = (b.itu_mat_id < 9u) ? b.itu_mat_id : 1u;
            const float   convex_r = std::min({0.005f, b.half_extents.x * 0.1f, b.half_extents.y * 0.1f,
                                               b.half_extents.z * 0.1f});
            JPH::BoxShapeSettings box_settings(ToJph(b.half_extents), convex_r, itu_materials[mat_idx]);
            auto res = box_settings.Create();
            if (res.IsValid()) {
                parts.push_back({res.Get(), ToJph(b.center), ToJphQ(b.rotation)});
                est_bytes += 256ULL;
            }
        }

        // 3. ConvexHullShapes
        for (const auto& ch : desc.convex_hulls) {
            if (ch.points.size() < 4u || !IsFiniteVec3f(ch.position) || !IsFiniteQuatd(ch.rotation)) continue;
            JPH::Array<JPH::Vec3> pts;
            pts.reserve(ch.points.size());
            for (const auto& p : ch.points) {
                if (IsFiniteVec3f(p)) {
                    pts.push_back(ToJph(p));
                }
            }
            if (pts.size() < 4u) continue;
            const uint8_t mat_idx = (ch.itu_mat_id < 9u) ? ch.itu_mat_id : 1u;
            JPH::ConvexHullShapeSettings hull_settings(pts, 0.005f, itu_materials[mat_idx]);
            auto res = hull_settings.Create();
            if (res.IsValid()) {
                parts.push_back({res.Get(), ToJph(ch.position), ToJphQ(ch.rotation)});
                est_bytes += 512ULL + static_cast<uint64_t>(pts.size()) * 32ULL;
            }
        }

        // 4. HeightFieldShapes (terrain parks/slopes)
        for (const auto& hf : desc.height_fields) {
            if (hf.sample_count < 2u || hf.heights.size() < static_cast<size_t>(hf.sample_count) * hf.sample_count) {
                continue;
            }
            if (!IsFiniteVec3f(hf.offset) || !IsFiniteVec3f(hf.scale) ||
                hf.scale.x <= 1e-6f || hf.scale.y <= 1e-6f || hf.scale.z <= 1e-6f) {
                continue;
            }
            const uint8_t mat_idx = (hf.itu_mat_id < 9u) ? hf.itu_mat_id : 7u;
            const uint32_t n = hf.sample_count;
            const uint32_t cell_count = (n - 1u) * (n - 1u);
            std::vector<JPH::uint8> mat_indices(cell_count, mat_idx);

            if (hf.z_up_terrain) {
                // Jolt HeightField uses local Y as height over local (X, Z):
                // Rotate +90 deg about X so local +Y -> world +Z and local +Z -> world -Y,
                // flipping row index y so world (X, +Y, Z) maps cleanly to height(x, y).
                std::vector<float> flipped(static_cast<size_t>(n) * n);
                for (uint32_t y = 0u; y < n; ++y) {
                    const uint32_t src_y = (n - 1u) - y;
                    for (uint32_t x = 0u; x < n; ++x) {
                        const float h = hf.heights[static_cast<size_t>(src_y) * n + x];
                        flipped[static_cast<size_t>(y) * n + x] = std::isfinite(h) ? h : 0.0f;
                    }
                }
                const JPH::Vec3 hf_scale(hf.scale.x, hf.scale.z, hf.scale.y);
                const JPH::Vec3 hf_local_offset(0.0f, 0.0f, -static_cast<float>(n - 1u) * hf.scale.y);
                JPH::HeightFieldShapeSettings hf_settings(
                    flipped.data(), hf_local_offset, hf_scale, n, mat_indices.data(), itu_materials);
                auto res = hf_settings.Create();
                if (res.IsValid()) {
                    const JPH::Quat rot_x90 = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 0.5f * kPiF);
                    parts.push_back({res.Get(), ToJph(hf.offset), rot_x90});
                    est_bytes += 4096ULL + static_cast<uint64_t>(n) * n * 8ULL;
                }
            } else {
                std::vector<float> clean_h(static_cast<size_t>(n) * n);
                for (size_t i = 0; i < clean_h.size(); ++i) {
                    clean_h[i] = std::isfinite(hf.heights[i]) ? hf.heights[i] : 0.0f;
                }
                JPH::HeightFieldShapeSettings hf_settings(
                    clean_h.data(), ToJph(hf.offset), ToJph(hf.scale), n, mat_indices.data(), itu_materials);
                auto res = hf_settings.Create();
                if (res.IsValid()) {
                    parts.push_back({res.Get(), JPH::Vec3::sZero(), JPH::Quat::sIdentity()});
                    est_bytes += 4096ULL + static_cast<uint64_t>(n) * n * 8ULL;
                }
            }
        }

        if (parts.empty()) {
            return false;
        }

        if (parts.size() == 1u &&
            parts[0].pos.IsNearZero() &&
            parts[0].rot.IsClose(JPH::Quat::sIdentity())) {
            out_shape     = parts[0].shape;
            out_est_bytes = est_bytes;
            return true;
        }

        JPH::StaticCompoundShapeSettings compound_settings;
        for (const auto& p : parts) {
            compound_settings.AddShape(p.pos, p.rot, p.shape);
        }
        auto res = compound_settings.Create();
        if (!res.IsValid()) return false;
        out_shape     = res.Get();
        out_est_bytes = est_bytes + static_cast<uint64_t>(parts.size()) * 64ULL;
        return true;
    }

    uint8_t ResolveMaterialId(const JPH::BodyID& body_id, const JPH::SubShapeID& sub_shape_id) const {
        JPH::BodyLockRead lock(physics_system.GetBodyLockInterface(), body_id);
        if (!lock.Succeeded()) return 1u;
        const JPH::Body& body = lock.GetBody();
        const JPH::PhysicsMaterial* mat = body.GetShape()->GetMaterial(sub_shape_id);
        if (mat != nullptr) {
            if (const auto* itu = dynamic_cast<const ItuPhysicsMaterial*>(mat)) {
                return itu->GetItuMaterialId();
            }
        }
        return 1u;
    }

    Vec3f ResolveWorldNormal(const JPH::BodyID& body_id,
                             const JPH::SubShapeID& sub_shape_id,
                             const JPH::RVec3& hit_pos) const {
        JPH::BodyLockRead lock(physics_system.GetBodyLockInterface(), body_id);
        if (!lock.Succeeded()) return {0.0f, 0.0f, 1.0f};
        const JPH::Vec3 n = lock.GetBody().GetWorldSpaceSurfaceNormal(sub_shape_id, hit_pos);
        return FromJph(n).normalized();
    }

    void EvictToBudgetLocked(const Vec3i* protected_coord) {
        JPH::BodyInterface& bi = physics_system.GetBodyInterface();
        while (used_bytes > budget_bytes && !lru_order.empty()) {
            const Vec3i victim_coord = lru_order.back();
            if (protected_coord != nullptr && victim_coord == *protected_coord && lru_order.size() == 1u) {
                break;
            }
            if (protected_coord != nullptr && victim_coord == *protected_coord) {
                // Move protected chunk to front and evict next oldest
                lru_order.splice(lru_order.begin(), lru_order, std::prev(lru_order.end()));
                continue;
            }
            auto it = chunks.find(victim_coord);
            if (it != chunks.end()) {
                if (!it->second.body_id.IsInvalid()) {
                    bi.RemoveBody(it->second.body_id);
                    bi.DestroyBody(it->second.body_id);
                }
                used_bytes -= std::min(used_bytes, it->second.size_bytes);
                chunks.erase(it);
                ++eviction_count;
            }
            lru_order.pop_back();
        }
    }
    bool InsertOrUpdateWithIngestHeld(const ChunkGeometryDesc& desc) {
        // 1. Compile immutable JPH::Shape completely off cache_mutex (safe for concurrent Core 10 readers)
        JPH::ShapeRefC compiled_shape;
        uint64_t       est_bytes = 0ULL;
        if (!CompileChunkShape(desc, compiled_shape, est_bytes)) {
            return false;
        }

        // 2. Briefly take write lock to swap body in PhysicsSystem and update LRU list
        std::unique_lock<std::shared_mutex> lock(cache_mutex);
        JPH::BodyInterface& bi = physics_system.GetBodyInterface();

        auto it = chunks.find(desc.chunk_coord);
        if (it != chunks.end()) {
            if (!it->second.body_id.IsInvalid()) {
                bi.RemoveBody(it->second.body_id);
                bi.DestroyBody(it->second.body_id);
            }
            used_bytes -= std::min(used_bytes, it->second.size_bytes);
            lru_order.erase(it->second.lru_it);
            chunks.erase(it);
        }

        JPH::BodyCreationSettings bcs(compiled_shape,
                                      JPH::RVec3::sZero(),
                                      JPH::Quat::sIdentity(),
                                      JPH::EMotionType::Static,
                                      Layers::kNonMoving);
        JPH::BodyID bid = bi.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
        if (bid.IsInvalid()) {
            return false;
        }

        lru_order.push_front(desc.chunk_coord);
        ChunkCacheEntry entry{};
        entry.coord         = desc.chunk_coord;
        entry.version       = desc.version;
        entry.size_bytes    = est_bytes;
        entry.body_id       = bid;
        entry.shape         = compiled_shape;
        entry.retained_geom = desc;
        entry.lru_it        = lru_order.begin();

        chunks.emplace(desc.chunk_coord, std::move(entry));
        used_bytes += est_bytes;
        total_inserts++;

        EvictToBudgetLocked(&desc.chunk_coord);
        physics_system.OptimizeBroadPhase();
        return true;
    }

    // Central airframe hull BoxShape CCD — caller MUST already hold shared_lock(cache_mutex).
    AirframeHullSweepResult SweepAirframeHullLocked(const AirframeHullSweepInput& in) const {
        AirframeHullSweepResult res{};
        hull_queries.fetch_add(1ULL, std::memory_order_relaxed);
        if (chunks.empty()) {
            return res;
        }
        if (!IsFiniteVec3d(in.pos_prev_world) || !IsFiniteVec3d(in.pos_curr_world) ||
            !IsFiniteQuatd(in.quat_prev) || !IsFiniteQuatd(in.quat_curr) ||
            !IsFiniteVec3d(in.vel_world) || !IsFiniteVec3d(in.omega_body)) {
            return res;
        }

        const float hx = std::clamp(in.hull_half_extents_m.x, 0.008f, 0.50f);
        const float hy = std::clamp(in.hull_half_extents_m.y, 0.008f, 0.50f);
        const float hz = std::clamp(in.hull_half_extents_m.z, 0.005f, 0.30f);
        const float convex_r = std::min({0.004f, hx * 0.15f, hy * 0.15f, hz * 0.15f});
        JPH::BoxShape hull_box(JPH::Vec3(hx, hy, hz), convex_r);

        const Quatd q_prev = in.quat_prev.normalized();
        const Quatd q_curr = in.quat_curr.normalized();
        const Vec3d p_hull_prev = in.pos_prev_world + q_prev.rotate(ToVec3d(in.hull_offset_body_m));
        const Vec3d p_hull_curr = in.pos_curr_world + q_curr.rotate(ToVec3d(in.hull_offset_body_m));

        const JPH::NarrowPhaseQuery& npq = physics_system.GetNarrowPhaseQuery();

        JPH::CollideShapeSettings col_cfg;
        col_cfg.mBackFaceMode     = JPH::EBackFaceMode::CollideWithBackFaces;
        col_cfg.mActiveEdgeMode   = JPH::EActiveEdgeMode::CollideOnlyWithActive;
        col_cfg.mCollectFacesMode = JPH::ECollectFacesMode::NoFaces;

        JPH::AllHitCollisionCollector<JPH::CollideShapeCollector> pen_col;
        npq.CollideShapeWithInternalEdgeRemoval(
            &hull_box,
            JPH::Vec3::sReplicate(1.0f),
            JPH::RMat44::sRotationTranslation(ToJphQ(q_curr), ToJphR(p_hull_curr)),
            col_cfg,
            ToJphR(p_hull_curr),
            pen_col);

        bool     hit_found   = false;
        bool     swept_hit   = false;
        float    max_pen     = 0.0f;
        Vec3f    contact_pt{};
        Vec3f    contact_n{};
        uint8_t  mat_id      = 1u;
        uint32_t n_contacts  = 0u;

        if (!pen_col.mHits.empty()) {
            // Find deepest valid penetration contact first
            for (const auto& h : pen_col.mHits) {
                const Vec3f n = (-FromJph(h.mPenetrationAxis)).normalized();
                if (n.lengthSq() < 0.25f) continue;
                if (!hit_found || h.mPenetrationDepth > max_pen) {
                    max_pen   = std::max(0.0f, h.mPenetrationDepth);
                    mat_id    = ResolveMaterialId(h.mBodyID2, h.mSubShapeID2);
                    hit_found = true;
                }
            }
            if (hit_found) {
                // Average contacts within 1 mm / 15% of deepest penetration for stable support centroid
                const float tol = std::max(0.001f, max_pen * 0.15f);
                Vec3f pt_sum{};
                Vec3f n_sum{};
                for (const auto& h : pen_col.mHits) {
                    if (h.mPenetrationDepth + tol < max_pen) continue;
                    const Vec3f n = (-FromJph(h.mPenetrationAxis)).normalized();
                    if (n.lengthSq() < 0.25f) continue;
                    pt_sum += ToVec3f(p_hull_curr) + FromJph(h.mContactPointOn2);
                    n_sum  += n;
                    ++n_contacts;
                }
                if (n_contacts > 0u) {
                    contact_pt = pt_sum * (1.0f / static_cast<float>(n_contacts));
                    contact_n  = n_sum.normalized();
                    if (contact_n.lengthSq() < 0.25f) {
                        hit_found = false;
                    }
                } else {
                    hit_found = false;
                }
            }
        }

        // High-speed swept approach cast (catches fast impacts / tunneling across thin patches)
        if (!hit_found) {
            const Vec3f disp = ToVec3f(p_hull_curr - p_hull_prev);
            if (disp.lengthSq() > 1e-12f) {
                JPH::ShapeCastSettings cast_cfg;
                cast_cfg.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
                cast_cfg.mBackFaceModeConvex    = JPH::EBackFaceMode::CollideWithBackFaces;

                JPH::RShapeCast shape_cast(
                    &hull_box,
                    JPH::Vec3::sReplicate(1.0f),
                    JPH::RMat44::sRotationTranslation(ToJphQ(q_prev), ToJphR(p_hull_prev)),
                    ToJph(disp));
                JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> cast_col;
                npq.CastShape(shape_cast, cast_cfg, ToJphR(p_hull_prev), cast_col);
                if (cast_col.HadHit()) {
                    Vec3f n = (-FromJph(cast_col.mHit.mPenetrationAxis)).normalized();
                    if (n.lengthSq() >= 0.25f) {
                        if (n.dot(disp) > 0.0f) {
                            n = -n; // Ensure normal opposes swept approach even on 0-thickness backfaces
                        }
                        hit_found  = true;
                        swept_hit  = true;
                        n_contacts = 1u;
                        max_pen    = std::max(0.0f, cast_col.mHit.mPenetrationDepth);
                        contact_n  = n;
                        contact_pt = ToVec3f(p_hull_prev) + FromJph(cast_col.mHit.mContactPointOn2);
                        mat_id     = ResolveMaterialId(cast_col.mHit.mBodyID2, cast_col.mHit.mSubShapeID2);
                    }
                }
            }
        }

        if (!hit_found) {
            return res;
        }

        const Vec3f vel_w   = ToVec3f(in.vel_world);
        const Vec3f omega_w = ToVec3f(q_curr.rotate(in.omega_body));
        const Vec3f r_arm   = contact_pt - ToVec3f(in.pos_curr_world);
        const Vec3f v_pt    = vel_w + omega_w.cross(r_arm);
        const float vn      = v_pt.dot(contact_n); // < 0 means approaching obstacle
        const float vn_app  = std::max(0.0f, -vn);

        const float m_eff_n = ComputeRigidBodyEffMass(
            r_arm, contact_n, q_curr, in.drone_mass_kg, in.inertia_diag_kgm2);
        const float eff_e = (vn_app > 0.35f) ? std::clamp(in.restitution, 0.0f, 0.90f) : 0.0f;
        const float v_sep = std::min(max_pen * 60.0f, 3.0f);
        const float dv_n  = (vn < 0.0f) ? ((1.0f + eff_e) * vn_app + v_sep)
                                        : std::max(0.0f, v_sep - vn);
        const float j_n   = m_eff_n * dv_n;

        Vec3f j_normal{};
        Vec3f j_fric{};
        if (j_n > 0.0f) {
            j_normal = contact_n * j_n;
            const Vec3f v_tang     = v_pt - contact_n * vn;
            const float v_tang_mag = v_tang.length();
            if (v_tang_mag > 1e-5f) {
                const Vec3f t_dir   = v_tang / v_tang_mag;
                const float m_eff_t = ComputeRigidBodyEffMass(
                    r_arm, t_dir, q_curr, in.drone_mass_kg, in.inertia_diag_kgm2);
                const float mu_k    = std::clamp(in.friction_mu_k, 0.0f, 1.5f);
                const float j_f_mag = std::min(mu_k * j_n, m_eff_t * v_tang_mag);
                j_fric              = -t_dir * j_f_mag;
            }
        }

        const Vec3f j_tot = j_normal + j_fric;
        res.any_contact            = true;
        res.swept_hit              = swept_hit;
        res.contact_point_count    = n_contacts;
        res.itu_mat_id             = mat_id;
        res.max_penetration_m      = max_pen;
        res.impact_speed_mps       = vn_app;
        res.contact_point_world    = contact_pt;
        res.contact_normal_world   = contact_n;
        res.normal_impulse_world   = j_normal;
        res.friction_impulse_world = j_fric;
        res.total_impulse_world    = j_tot;
        res.total_torque_world     = r_arm.cross(j_tot);
        return res;
    }
};

JoltWorldCache::JoltWorldCache(uint64_t lru_budget_bytes, uint32_t max_bodies)
    : impl_(std::make_unique<Impl>(lru_budget_bytes, max_bodies)) {}

JoltWorldCache::~JoltWorldCache() = default;

Vec3i JoltWorldCache::WorldToChunkCoord(const Vec3d& world_pos) noexcept {
    constexpr double inv_chunk = 1.0 / static_cast<double>(kChunkSizeMeters);
    return {static_cast<int32_t>(std::floor(world_pos.x * inv_chunk)),
            static_cast<int32_t>(std::floor(world_pos.y * inv_chunk)),
            static_cast<int32_t>(std::floor(world_pos.z * inv_chunk))};
}

bool JoltWorldCache::InsertOrUpdateChunk(const ChunkGeometryDesc& desc) {
    std::lock_guard<std::mutex> ingest_lock(impl_->ingest_mutex);
    return impl_->InsertOrUpdateWithIngestHeld(desc);
}

bool JoltWorldCache::IngestShmChunk(const fpv::shm::ShmCollisionChunkMsg& msg) {
    if ((msg.flags & fpv::shm::kChunkFlagEvict) != 0u) {
        return EvictChunk(msg.chunk_coord_32m);
    }

    std::lock_guard<std::mutex> ingest_lock(impl_->ingest_mutex);

    ChunkGeometryDesc desc{};
    desc.chunk_coord = msg.chunk_coord_32m;
    desc.version     = msg.chunk_version;

    const bool is_append    = ((msg.flags & fpv::shm::kChunkFlagAppend) != 0u);
    const bool is_lookahead = ((msg.flags & fpv::shm::kChunkFlagLookaheadHit) != 0u);
    bool       existed      = false;

    if (is_append) {
        std::shared_lock<std::shared_mutex> lock(impl_->cache_mutex);
        auto it = impl_->chunks.find(msg.chunk_coord_32m);
        if (it != impl_->chunks.end()) {
            desc         = it->second.retained_geom;
            desc.version = msg.chunk_version;
            existed      = true;
        }
    }

    const uint32_t n_tris  = std::min(msg.num_triangles, fpv::shm::kMaxChunkTriangles);
    const uint32_t n_boxes = std::min(msg.num_boxes, fpv::shm::kMaxChunkBoxes);
    size_t         added_primitives = 0u;

    desc.triangles.reserve(std::min(desc.triangles.size() + n_tris, kMaxRetainedChunkTriangles + n_tris));
    for (uint32_t i = 0u; i < n_tris; ++i) {
        const auto& st = msg.triangles[i];
        if (!IsFiniteVec3f(st.v0) || !IsFiniteVec3f(st.v1) || !IsFiniteVec3f(st.v2)) continue;
        WorldTriangle wt{st.v0, st.v1, st.v2, st.itu_mat_id};
        if (is_append && is_lookahead && IsDuplicateLookaheadTriangle(desc.triangles, wt)) {
            continue;
        }
        desc.triangles.push_back(wt);
        ++added_primitives;
    }
    if (desc.triangles.size() > kMaxRetainedChunkTriangles) {
        const size_t excess = desc.triangles.size() - kMaxRetainedChunkTriangles;
        desc.triangles.erase(desc.triangles.begin(), desc.triangles.begin() + static_cast<std::ptrdiff_t>(excess));
    }

    desc.boxes.reserve(std::min(desc.boxes.size() + n_boxes, kMaxRetainedChunkBoxes + n_boxes));
    for (uint32_t i = 0u; i < n_boxes; ++i) {
        const auto& sb = msg.boxes[i];
        if (!IsFiniteVec3f(sb.center_world_m) || !IsFiniteVec3f(sb.half_extents_m)) continue;
        Quatd q{sb.rot_quat_xyzw[3], sb.rot_quat_xyzw[0], sb.rot_quat_xyzw[1], sb.rot_quat_xyzw[2]};
        if (!IsFiniteQuatd(q) || q.normSq() < 1e-8) q = Quatd::Identity();
        WorldBox wb{sb.center_world_m, sb.half_extents_m, q.normalized(), sb.itu_mat_id};
        if (is_append && is_lookahead && IsDuplicateBox(desc.boxes, wb)) {
            continue;
        }
        desc.boxes.push_back(wb);
        ++added_primitives;
    }
    if (desc.boxes.size() > kMaxRetainedChunkBoxes) {
        const size_t excess = desc.boxes.size() - kMaxRetainedChunkBoxes;
        desc.boxes.erase(desc.boxes.begin(), desc.boxes.begin() + static_cast<std::ptrdiff_t>(excess));
    }

    // If an incremental lookahead patch added zero new geometry to an already cached chunk,
    // touch its LRU recency cleanly without paying for a redundant MeshShape rebuild.
    if (is_append && existed && added_primitives == 0u) {
        std::unique_lock<std::shared_mutex> lock(impl_->cache_mutex);
        auto it = impl_->chunks.find(msg.chunk_coord_32m);
        if (it != impl_->chunks.end()) {
            impl_->lru_order.splice(impl_->lru_order.begin(), impl_->lru_order, it->second.lru_it);
            it->second.version = msg.chunk_version;
        }
        return true;
    }

    return impl_->InsertOrUpdateWithIngestHeld(desc);
}

bool JoltWorldCache::EvictChunk(const Vec3i& chunk_coord) {
    std::lock_guard<std::mutex>         ingest_lock(impl_->ingest_mutex);
    std::unique_lock<std::shared_mutex> lock(impl_->cache_mutex);
    auto it = impl_->chunks.find(chunk_coord);
    if (it == impl_->chunks.end()) return false;

    JPH::BodyInterface& bi = impl_->physics_system.GetBodyInterface();
    if (!it->second.body_id.IsInvalid()) {
        bi.RemoveBody(it->second.body_id);
        bi.DestroyBody(it->second.body_id);
    }
    impl_->used_bytes -= std::min(impl_->used_bytes, it->second.size_bytes);
    impl_->lru_order.erase(it->second.lru_it);
    impl_->chunks.erase(it);
    impl_->eviction_count++;
    return true;
}

void JoltWorldCache::Clear() {
    std::lock_guard<std::mutex>         ingest_lock(impl_->ingest_mutex);
    std::unique_lock<std::shared_mutex> lock(impl_->cache_mutex);
    impl_->ClearLocked();
}

bool JoltWorldCache::ContainsChunk(const Vec3i& chunk_coord) const {
    std::shared_lock<std::shared_mutex> lock(impl_->cache_mutex);
    return impl_->chunks.find(chunk_coord) != impl_->chunks.end();
}

CacheStats JoltWorldCache::GetStats() const {
    std::shared_lock<std::shared_mutex> lock(impl_->cache_mutex);
    CacheStats st{};
    st.chunk_count         = impl_->chunks.size();
    st.memory_used_bytes   = impl_->used_bytes;
    st.memory_budget_bytes = impl_->budget_bytes;
    st.total_inserts       = impl_->total_inserts;
    st.eviction_count      = impl_->eviction_count;
    st.blade_sweep_queries = impl_->blade_queries.load(std::memory_order_relaxed);
    st.duct_sweep_queries  = impl_->duct_queries.load(std::memory_order_relaxed);
    st.hull_sweep_queries  = impl_->hull_queries.load(std::memory_order_relaxed);
    return st;
}

RayHitResult JoltWorldCache::CastRay(const Vec3f& origin, const Vec3f& direction_and_length) const {
    RayHitResult out{};
    if (!IsFiniteVec3f(origin) || !IsFiniteVec3f(direction_and_length)) {
        return out;
    }
    std::shared_lock<std::shared_mutex> lock(impl_->cache_mutex);

    JPH::RRayCast        ray(JPH::RVec3(origin.x, origin.y, origin.z), ToJph(direction_and_length));
    JPH::RayCastSettings settings;
    settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
    settings.mBackFaceModeConvex    = JPH::EBackFaceMode::CollideWithBackFaces;
    settings.mTreatConvexAsSolid    = true;

    JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> collector;
    impl_->physics_system.GetNarrowPhaseQuery().CastRay(ray, settings, collector);
    if (collector.HadHit()) {
        const JPH::RayCastResult& hit = collector.mHit;
        const JPH::RVec3          hp  = ray.GetPointOnRay(hit.mFraction);
        out.hit        = true;
        out.fraction   = hit.mFraction;
        out.position   = {static_cast<float>(hp.GetX()), static_cast<float>(hp.GetY()), static_cast<float>(hp.GetZ())};
        out.normal     = impl_->ResolveWorldNormal(hit.mBodyID, hit.mSubShapeID2, hp);
        out.itu_mat_id = impl_->ResolveMaterialId(hit.mBodyID, hit.mSubShapeID2);
    }
    return out;
}

TerrainHeightResult JoltWorldCache::QueryTerrainHeight(float world_x,
                                                       float world_y,
                                                       float query_top_z,
                                                       float max_depth_m) const {
    TerrainHeightResult out{};
    if (!std::isfinite(world_x) || !std::isfinite(world_y) ||
        !std::isfinite(query_top_z) || !std::isfinite(max_depth_m)) {
        return out;
    }
    const float drop = std::max(1.0f, max_depth_m);
    const RayHitResult ray_hit = CastRay({world_x, world_y, query_top_z}, {0.0f, 0.0f, -drop});
    if (ray_hit.hit) {
        out.hit        = true;
        out.height_z_m = ray_hit.position.z;
        out.normal     = (ray_hit.normal.z < 0.0f) ? (-ray_hit.normal) : ray_hit.normal;
        out.itu_mat_id = ray_hit.itu_mat_id;
    }
    return out;
}

AirframeHullSweepResult JoltWorldCache::SweepAirframeHull32kHz(const AirframeHullSweepInput& in) const {
    std::shared_lock<std::shared_mutex> lock(impl_->cache_mutex);
    return impl_->SweepAirframeHullLocked(in);
}

RotorSweepResult JoltWorldCache::SweepRotors32kHz(const RotorSweepInput& in, BladeDamageState& io_damage) const {
    RotorSweepResult res{};
    impl_->blade_queries.fetch_add(1ULL, std::memory_order_relaxed);

    const uint32_t num_rotors = std::min<uint32_t>(in.num_rotors, kMaxMotors);
    const uint32_t num_blades = std::min<uint32_t>(in.num_blades, kMaxBladesPerRotor);
    const float    r_hub      = std::max(0.0f, in.r_hub_m);
    const float    r_tip      = std::max(r_hub + 1e-4f, in.r_tip_m);
    const float    dr         = (r_tip - r_hub) / static_cast<float>(kBemtStations);

    // Pre-populate current modal inertias & eccentricities (updated below if any blade takes damage)
    for (uint32_t m = 0u; m < num_rotors; ++m) {
        float imb_x = 0.0f;
        float imb_y = 0.0f;
        for (uint32_t b = 0u; b < num_blades; ++b) {
            float surv_r = 0.0f, mr = 0.0f, ib = 0.0f, it = 0.0f;
            RecomputeBladeMassProperties(io_damage.intact_mask[m][b], r_hub, r_tip,
                                         in.mean_chord_m, in.hinge_offset_m, in.blade_mass_kg,
                                         surv_r, mr, ib, it);
            res.modal_i_beta[m][b]  = ib;
            res.modal_i_theta[m][b] = it;
            const float ang         = (kTwoPiF * static_cast<float>(b)) / static_cast<float>(std::max(1u, num_blades));
            imb_x += mr * std::cos(ang);
            imb_y += mr * std::sin(ang);
        }
        res.rotor_imbalance_mr[m] = std::sqrt(imb_x * imb_x + imb_y * imb_y);
    }

    std::shared_lock<std::shared_mutex> lock(impl_->cache_mutex);
    if (impl_->chunks.empty()) {
        return res;
    }

    const JPH::NarrowPhaseQuery& npq = impl_->physics_system.GetNarrowPhaseQuery();
    JPH::RayCastSettings         ray_cfg;
    ray_cfg.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
    ray_cfg.mBackFaceModeConvex    = JPH::EBackFaceMode::CollideWithBackFaces;
    ray_cfg.mTreatConvexAsSolid    = true;

    const Vec3f omega_world = ToVec3f(in.quat_curr.rotate(in.omega_body));
    const Vec3f vel_world_f = ToVec3f(in.vel_world);

    for (uint32_t m = 0u; m < num_rotors; ++m) {
        const Vec3d hub_prev_w = in.pos_prev_world + in.quat_prev.rotate(ToVec3d(in.hub_pos_body[m]));
        const Vec3d hub_curr_w = in.pos_curr_world + in.quat_curr.rotate(ToVec3d(in.hub_pos_body[m]));
        const Vec3d hub_mid_w  = (hub_prev_w + hub_curr_w) * 0.5;
        const float hub_travel = static_cast<float>((hub_curr_w - hub_prev_w).length());

        // Fast broad/narrow bounding sphere early-out around the swept rotor disk
        const float bound_r = r_tip + 0.5f * hub_travel + in.blade_thickness_m + 0.008f;
        JPH::SphereShape bound_sphere(bound_r);
        JPH::CollideShapeSettings broad_cfg;
        broad_cfg.mBackFaceMode = JPH::EBackFaceMode::CollideWithBackFaces;
        JPH::AnyHitCollisionCollector<JPH::CollideShapeCollector> broad_hits;
        npq.CollideShape(&bound_sphere,
                         JPH::Vec3::sReplicate(1.0f),
                         JPH::RMat44::sTranslation(ToJphR(hub_mid_w)),
                         broad_cfg,
                         ToJphR(hub_mid_w),
                         broad_hits);
        if (!broad_hits.HadHit()) {
            continue;
        }

        Vec3f u_body{}, v_body{}, w_body{};
        BuildOrthonormalBasis(in.rotor_axis_body[m], u_body, v_body, w_body);

        const float dpsi = in.psi_curr_rad[m] - in.psi_prev_rad[m];
        const int   n_sub = std::clamp(static_cast<int>(std::ceil(std::fabs(dpsi) / 0.15f)), 1, 8);
        bool        rotor_damaged = false;

        for (uint32_t b = 0u; b < num_blades; ++b) {
            const uint16_t cur_mask = io_damage.intact_mask[m][b];
            if (cur_mask == 0u) continue;

            int highest_intact = -1;
            for (int i = kBemtStations - 1; i >= 0; --i) {
                if (((cur_mask >> i) & 1u) != 0u) {
                    highest_intact = i;
                    break;
                }
            }
            if (highest_intact < 0) continue;

            const float r_max_surv = r_hub + static_cast<float>(highest_intact + 1) * dr;
            const float blade_off  = (kTwoPiF * static_cast<float>(b)) / static_cast<float>(num_blades);

            bool    blade_hit    = false;
            float   min_hit_r    = r_max_surv + 1.0f;
            Vec3f   hit_pos_w{};
            Vec3f   hit_norm_w{};
            Vec3f   hit_er_w{};
            Vec3f   hit_et_w{};
            uint8_t hit_mat_id   = 1u;

            for (int s = 1; s <= n_sub; ++s) {
                const double t0 = static_cast<double>(s - 1) / static_cast<double>(n_sub);
                const double t1 = static_cast<double>(s) / static_cast<double>(n_sub);

                const Vec3d p_pos0 = in.pos_prev_world + (in.pos_curr_world - in.pos_prev_world) * t0;
                const Vec3d p_pos1 = in.pos_prev_world + (in.pos_curr_world - in.pos_prev_world) * t1;
                const Quatd q0     = SlerpQuat(in.quat_prev, in.quat_curr, t0);
                const Quatd q1     = SlerpQuat(in.quat_prev, in.quat_curr, t1);

                const Vec3d h0 = p_pos0 + q0.rotate(ToVec3d(in.hub_pos_body[m]));
                const Vec3d h1 = p_pos1 + q1.rotate(ToVec3d(in.hub_pos_body[m]));

                const float psi0 = in.psi_prev_rad[m] + dpsi * static_cast<float>(t0) + blade_off;
                const float psi1 = in.psi_prev_rad[m] + dpsi * static_cast<float>(t1) + blade_off;

                const Vec3f er0_b = u_body * std::cos(psi0) + v_body * std::sin(psi0);
                const Vec3f er1_b = u_body * std::cos(psi1) + v_body * std::sin(psi1);
                const Vec3f et1_b = -u_body * std::sin(psi1) + v_body * std::cos(psi1);

                const Vec3f er0_w = ToVec3f(q0.rotate(ToVec3d(er0_b)));
                const Vec3f er1_w = ToVec3f(q1.rotate(ToVec3d(er1_b)));
                const Vec3f et1_w = ToVec3f(q1.rotate(ToVec3d(et1_b)));

                // A. Spanwise ray cast from hub out to r_max_surv along blade at sub-angle psi1
                const float span_len = r_max_surv + in.blade_thickness_m;
                JPH::RRayCast span_ray(ToJphR(h1), ToJph(er1_w * span_len));
                JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> span_col;
                npq.CastRay(span_ray, ray_cfg, span_col);
                if (span_col.HadHit()) {
                    const float hit_r = span_col.mHit.mFraction * span_len;
                    if (hit_r < min_hit_r) {
                        blade_hit             = true;
                        min_hit_r             = hit_r;
                        const JPH::RVec3 hp   = span_ray.GetPointOnRay(span_col.mHit.mFraction);
                        hit_pos_w             = {static_cast<float>(hp.GetX()), static_cast<float>(hp.GetY()),
                                                 static_cast<float>(hp.GetZ())};
                        hit_norm_w            = impl_->ResolveWorldNormal(span_col.mHit.mBodyID,
                                                                          span_col.mHit.mSubShapeID2, hp);
                        hit_mat_id            = impl_->ResolveMaterialId(span_col.mHit.mBodyID,
                                                                         span_col.mHit.mSubShapeID2);
                        hit_er_w              = er1_w;
                        hit_et_w              = et1_w;
                    }
                }

                // B. Swept circumferential chord casts for each intact station i = 0..highest_intact
                for (int i = 0; i <= highest_intact; ++i) {
                    if (((cur_mask >> i) & 1u) == 0u) continue;
                    const float r_i = r_hub + (static_cast<float>(i) + 0.5f) * dr;
                    if (r_i >= min_hit_r) break; // Already found an inner hit

                    const Vec3d p0 = h0 + ToVec3d(er0_w * r_i);
                    const Vec3d p1 = h1 + ToVec3d(er1_w * r_i);
                    const Vec3f seg = ToVec3f(p1 - p0);
                    if (seg.lengthSq() < 1e-12f) continue;

                    JPH::RRayCast arc_ray(ToJphR(p0), ToJph(seg));
                    JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> arc_col;
                    npq.CastRay(arc_ray, ray_cfg, arc_col);
                    if (arc_col.HadHit()) {
                        blade_hit           = true;
                        min_hit_r           = r_i;
                        const JPH::RVec3 hp = arc_ray.GetPointOnRay(arc_col.mHit.mFraction);
                        hit_pos_w           = {static_cast<float>(hp.GetX()), static_cast<float>(hp.GetY()),
                                               static_cast<float>(hp.GetZ())};
                        hit_norm_w          = impl_->ResolveWorldNormal(arc_col.mHit.mBodyID,
                                                                        arc_col.mHit.mSubShapeID2, hp);
                        hit_mat_id          = impl_->ResolveMaterialId(arc_col.mHit.mBodyID,
                                                                       arc_col.mHit.mSubShapeID2);
                        hit_er_w            = er1_w;
                        hit_et_w            = et1_w;
                        break; // Innermost station hit for this sub-step found
                    }
                }
            }

            if (!blade_hit || min_hit_r > r_max_surv + in.blade_thickness_m) {
                continue;
            }

            // Compute exact station index and impact velocity
            const int i_hit = std::clamp(static_cast<int>(std::floor((min_hit_r - r_hub) / dr)),
                                         0, highest_intact);
            const Vec3f r_rel_com = hit_pos_w - ToVec3f(in.pos_curr_world);
            const Vec3f v_blade_spin = hit_et_w * (in.omega_rad_s[m] * std::max(r_hub, min_hit_r));
            const Vec3f v_station    = vel_world_f + omega_world.cross(r_rel_com) + v_blade_spin;
            const float impact_speed = v_station.length();

            // Orient contact normal to oppose station approach (pushing drone away from obstacle)
            Vec3f n_push = hit_norm_w;
            if (n_push.dot(v_station) > 0.0f) {
                n_push = -n_push;
            }
            if (n_push.lengthSq() < 0.25f) {
                n_push = (-hit_er_w).normalized();
            }

            const uint16_t old_mask = io_damage.intact_mask[m][b];
            uint16_t       new_mask = old_mask;
            float          bend_rad = 0.0f;

            // Material hardness multiplier (Concrete/Brick/Metal = 1.0, Wood/Foliage = 1.35)
            const float mat_frac_scale = (hit_mat_id == 4u) ? 1.35f : 1.0f;
            const float eff_fracture   = in.fracture_speed_mps * mat_frac_scale;

            if (impact_speed >= eff_fracture) {
                // Shear off station i_hit and all outer stations [i_hit..15] cleanly in __mmask16
                const uint16_t keep_mask = (i_hit == 0) ? 0u : static_cast<uint16_t>((1u << i_hit) - 1u);
                new_mask                 = static_cast<uint16_t>(old_mask & keep_mask);
                io_damage.intact_mask[m][b] = new_mask;

                // Induce residual plastic pitch bend near the fracture root on surviving inner stations
                const float bend_sign = (v_station.dot(ToVec3f(in.quat_curr.rotate(ToVec3d(w_body)))) >= 0.0f) ? -1.0f : 1.0f;
                bend_rad = bend_sign * std::clamp(0.05f + 0.003f * (impact_speed - eff_fracture), 0.05f, 0.25f);
                for (int k = std::max(0, i_hit - 2); k < i_hit; ++k) {
                    const float w_k = (k == i_hit - 1) ? 1.0f : 0.45f;
                    io_damage.delta_theta_bend[m][b][k] =
                        std::clamp(io_damage.delta_theta_bend[m][b][k] + bend_rad * w_k, -0.45f, 0.45f);
                }
                rotor_damaged = true;
            } else if (impact_speed >= in.yield_speed_mps) {
                // Sub-fracture strike: permanent polycarbonate plastic bend without shearing tip
                const float frac = (impact_speed - in.yield_speed_mps) /
                                   std::max(1.0f, eff_fracture - in.yield_speed_mps);
                bend_rad = std::clamp(0.02f + 0.14f * frac, 0.02f, 0.18f);
                for (int k = i_hit; k <= highest_intact; ++k) {
                    io_damage.delta_theta_bend[m][b][k] =
                        std::clamp(io_damage.delta_theta_bend[m][b][k] + bend_rad, -0.45f, 0.45f);
                }
                rotor_damaged = true;
            }

            // Compute physically realistic contact impulse & shaft braking torque
            const uint32_t sheared_stations = static_cast<uint32_t>(highest_intact - i_hit + 1);
            const float    m_struck         = (in.blade_mass_kg / static_cast<float>(kBemtStations)) *
                                              static_cast<float>(sheared_stations);
            const float    m_eff            = std::min(in.drone_mass_kg * 0.25f, m_struck * 6.0f + 0.002f);
            const float    vn_approach      = std::max(0.5f, -v_station.dot(n_push));
            const float    j_mag            = m_eff * (1.25f * vn_approach);
            const Vec3f    j_world          = n_push * j_mag;
            const Vec3f    tau_world        = r_rel_com.cross(j_world);

            // Shaft angular braking opposing current spin direction
            const float spin_sign    = (in.omega_rad_s[m] >= 0.0f) ? 1.0f : -1.0f;
            const float braking_frac = (new_mask != old_mask) ? 0.35f : 0.15f;
            res.rotor_delta_omega[m] -= spin_sign * std::fabs(in.omega_rad_s[m]) * braking_frac;

            res.any_hit = true;
            res.hit_count++;
            res.total_impulse_world += j_world;
            res.total_torque_world += tau_world;

            io_damage.total_impacts++;
            io_damage.damage_epoch++;

            if (res.event_count < 16u) {
                BladeHitEvent& ev        = res.events[res.event_count++];
                ev.motor_idx             = static_cast<uint8_t>(m);
                ev.blade_idx             = static_cast<uint8_t>(b);
                ev.first_damaged_station = static_cast<uint8_t>(i_hit);
                ev.itu_mat_id            = hit_mat_id;
                ev.old_intact_mask       = old_mask;
                ev.new_intact_mask       = new_mask;
                ev.hit_radius_m          = min_hit_r;
                ev.impact_speed_mps      = impact_speed;
                ev.induced_bend_rad      = bend_rad;
                ev.hit_pos_world         = hit_pos_w;
                ev.hit_normal_world      = n_push;
                ev.impulse_world         = j_world;
            }
        }

        if (rotor_damaged) {
            // Recompute per-blade surviving_radius_m, modal inertias (I_beta, I_theta),
            // and net centrifugal imbalance delta(mr) driving 1-omega IMU vibration.
            float mr_b[kMaxBladesPerRotor]{};
            float imb_x = 0.0f;
            float imb_y = 0.0f;
            float mean_mr = 0.0f;

            for (uint32_t b = 0u; b < num_blades; ++b) {
                float surv_r = 0.0f, ib = 0.0f, it = 0.0f;
                RecomputeBladeMassProperties(io_damage.intact_mask[m][b], r_hub, r_tip,
                                             in.mean_chord_m, in.hinge_offset_m, in.blade_mass_kg,
                                             surv_r, mr_b[b], ib, it);
                io_damage.surviving_radius_m[m][b] = surv_r;
                res.modal_i_beta[m][b]             = ib;
                res.modal_i_theta[m][b]            = it;
                mean_mr += mr_b[b];

                const float ang = (kTwoPiF * static_cast<float>(b)) / static_cast<float>(std::max(1u, num_blades));
                imb_x += mr_b[b] * std::cos(ang);
                imb_y += mr_b[b] * std::sin(ang);
            }
            mean_mr /= static_cast<float>(std::max(1u, num_blades));
            for (uint32_t b = 0u; b < num_blades; ++b) {
                io_damage.eccentricity_mr[m][b] = mr_b[b] - mean_mr;
            }
            res.rotor_imbalance_mr[m] = std::sqrt(imb_x * imb_x + imb_y * imb_y);
        }
    }

    // Central airframe hull CCD (already holding shared_lock(cache_mutex))
    if (in.enable_airframe_hull) {
        AirframeHullSweepInput hull_in{};
        hull_in.pos_prev_world      = in.pos_prev_world;
        hull_in.pos_curr_world      = in.pos_curr_world;
        hull_in.quat_prev           = in.quat_prev;
        hull_in.quat_curr           = in.quat_curr;
        hull_in.vel_world           = in.vel_world;
        hull_in.omega_body          = in.omega_body;
        hull_in.dt_s                = in.dt_s;
        hull_in.drone_mass_kg       = in.drone_mass_kg;
        hull_in.inertia_diag_kgm2   = in.inertia_diag_kgm2;
        hull_in.hull_half_extents_m = in.hull_half_extents_m;
        hull_in.hull_offset_body_m  = in.hull_offset_body_m;
        hull_in.restitution         = in.hull_restitution;
        hull_in.friction_mu_k       = in.hull_friction_mu_k;

        const AirframeHullSweepResult h_res = impl_->SweepAirframeHullLocked(hull_in);
        if (h_res.any_contact) {
            res.hull_hit            = true;
            res.hull_itu_mat_id     = h_res.itu_mat_id;
            res.hull_penetration_m  = h_res.max_penetration_m;
            res.hull_contact_normal = h_res.contact_normal_world;
            res.hull_contact_point  = h_res.contact_point_world;
            res.hull_impulse_world  = h_res.total_impulse_world;
            res.hull_torque_world   = h_res.total_torque_world;

            res.any_hit = true;
            res.hit_count += h_res.contact_point_count;
            res.total_impulse_world += h_res.total_impulse_world;
            res.total_torque_world  += h_res.total_torque_world;
        }
    }

    return res;
}

WhoopDuctSweepResult JoltWorldCache::SweepWhoopDucts32kHz(const WhoopDuctSweepInput& in) const {
    WhoopDuctSweepResult res{};
    impl_->duct_queries.fetch_add(1ULL, std::memory_order_relaxed);

    std::shared_lock<std::shared_mutex> lock(impl_->cache_mutex);
    if (impl_->chunks.empty()) {
        return res;
    }

    const uint32_t num_ducts = std::min<uint32_t>(in.num_ducts, kMaxMotors);
    const float    dt_s      = static_cast<float>(std::max(in.dt_s, 1e-6));
    const Vec3f    vel_w     = ToVec3f(in.vel_world);
    const Vec3f    omega_w   = ToVec3f(in.quat_curr.rotate(in.omega_body));

    const JPH::NarrowPhaseQuery& npq = impl_->physics_system.GetNarrowPhaseQuery();

    const float      tube_r = std::max(0.0008f, in.duct_tube_radius_m);
    JPH::SphereShape tube_sphere(tube_r);

    JPH::CollideShapeSettings col_cfg;
    col_cfg.mBackFaceMode           = JPH::EBackFaceMode::CollideWithBackFaces;
    col_cfg.mActiveEdgeMode         = JPH::EActiveEdgeMode::CollideOnlyWithActive;
    col_cfg.mCollectFacesMode       = JPH::ECollectFacesMode::NoFaces;

    JPH::ShapeCastSettings cast_cfg;
    cast_cfg.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
    cast_cfg.mBackFaceModeConvex    = JPH::EBackFaceMode::CollideWithBackFaces;

    constexpr uint32_t kTorusSamples = 12u;
    Vec3f normal_sum{};
    uint32_t normal_samples = 0u;

    for (uint32_t d = 0u; d < num_ducts; ++d) {
        const Vec3d dc_prev_w = in.pos_prev_world + in.quat_prev.rotate(ToVec3d(in.duct_center_body[d]));
        const Vec3d dc_curr_w = in.pos_curr_world + in.quat_curr.rotate(ToVec3d(in.duct_center_body[d]));
        const Vec3d dc_mid_w  = (dc_prev_w + dc_curr_w) * 0.5;
        const float travel    = static_cast<float>((dc_curr_w - dc_prev_w).length());

        // Fast per-duct bounding sphere early-out
        const float bound_r = in.duct_major_radius_m + tube_r + 0.5f * in.duct_height_m + 0.5f * travel + 0.005f;
        JPH::SphereShape duct_bound(bound_r);
        JPH::AnyHitCollisionCollector<JPH::CollideShapeCollector> any_hit;
        npq.CollideShape(&duct_bound,
                         JPH::Vec3::sReplicate(1.0f),
                         JPH::RMat44::sTranslation(ToJphR(dc_mid_w)),
                         col_cfg,
                         ToJphR(dc_mid_w),
                         any_hit);
        if (!any_hit.HadHit()) {
            continue;
        }

        // Sweep & collide N=12 torus centerline spheres around the duct perimeter,
        // keeping the deepest contact on this duct to avoid multi-probe over-stiffness.
        bool  duct_hit     = false;
        bool  is_pen_hit   = false;
        float best_depth   = -1.0f;
        float best_frac    = 2.0f;
        Vec3f best_normal{};
        Vec3f best_point{};

        for (uint32_t k = 0u; k < kTorusSamples; ++k) {
            const float ang = (kTwoPiF * static_cast<float>(k)) / static_cast<float>(kTorusSamples);
            const Vec3f local_off{in.duct_center_body[d].x + in.duct_major_radius_m * std::cos(ang),
                                  in.duct_center_body[d].y + in.duct_major_radius_m * std::sin(ang),
                                  in.duct_center_body[d].z};
            const Vec3d p_prev = in.pos_prev_world + in.quat_prev.rotate(ToVec3d(local_off));
            const Vec3d p_curr = in.pos_curr_world + in.quat_curr.rotate(ToVec3d(local_off));

            // 1. Persistent penetration / wall-ride sliding contact at current pose
            JPH::AllHitCollisionCollector<JPH::CollideShapeCollector> pen_col;
            npq.CollideShapeWithInternalEdgeRemoval(&tube_sphere,
                                                    JPH::Vec3::sReplicate(1.0f),
                                                    JPH::RMat44::sTranslation(ToJphR(p_curr)),
                                                    col_cfg,
                                                    ToJphR(p_curr),
                                                    pen_col);
            for (const auto& h : pen_col.mHits) {
                if (h.mPenetrationDepth > best_depth) {
                    // Jolt mPenetrationAxis points from shape1 (duct sphere) into shape2 (wall);
                    // negate to get normal pointing from wall back into duct!
                    Vec3f n = (-FromJph(h.mPenetrationAxis)).normalized();
                    if (n.lengthSq() < 0.25f) continue;
                    best_depth  = h.mPenetrationDepth;
                    best_normal = n;
                    best_point  = ToVec3f(p_curr) + FromJph(h.mContactPointOn2);
                    duct_hit    = true;
                    is_pen_hit  = true;
                }
            }

            // 2. High-speed swept approach cast (if not already penetrating deeper)
            if (!is_pen_hit) {
                const Vec3f disp = ToVec3f(p_curr - p_prev);
                if (disp.lengthSq() > 1e-12f) {
                    JPH::RShapeCast shape_cast(&tube_sphere,
                                               JPH::Vec3::sReplicate(1.0f),
                                               JPH::RMat44::sTranslation(ToJphR(p_prev)),
                                               ToJph(disp));
                    JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> cast_col;
                    npq.CastShape(shape_cast, cast_cfg, ToJphR(p_prev), cast_col);
                    if (cast_col.HadHit() && cast_col.mHit.mFraction < best_frac) {
                        Vec3f n = (-FromJph(cast_col.mHit.mPenetrationAxis)).normalized();
                        if (n.lengthSq() >= 0.25f) {
                            best_frac   = cast_col.mHit.mFraction;
                            best_depth  = std::max(0.0f, cast_col.mHit.mPenetrationDepth);
                            best_normal = n;
                            best_point  = ToVec3f(p_prev) + FromJph(cast_col.mHit.mContactPointOn2);
                            duct_hit    = true;
                        }
                    }
                }
            }
        }

        if (!duct_hit) continue;

        const Vec3f r_arm = best_point - ToVec3f(in.pos_curr_world);
        const Vec3f v_pt  = vel_w + omega_w.cross(r_arm);
        const float vn    = v_pt.dot(best_normal); // < 0 means approaching wall
        const float vn_approach = std::max(0.0f, -vn);

        // Viscoelastic Kelvin-Voigt normal force + swept impact restitution impulse
        float j_normal_mag = 0.0f;
        if (is_pen_hit && best_depth > 0.0f) {
            const float f_n = std::max(0.0f, in.stiffness_n_per_m * best_depth + in.damping_ns_per_m * vn_approach);
            j_normal_mag    = f_n * dt_s;
        } else if (vn_approach > 1e-4f) {
            const float m_eff = in.drone_mass_kg * 0.5f;
            j_normal_mag      = m_eff * (1.0f + std::clamp(in.restitution, 0.0f, 0.9f)) * vn_approach;
        }

        if (j_normal_mag <= 0.0f) continue;

        const Vec3f j_normal = best_normal * j_normal_mag;

        // Coulomb kinetic friction along tangential wall-ride velocity (mu_k = 0.18)
        const Vec3f v_tang     = v_pt - best_normal * vn;
        const float v_tang_mag = v_tang.length();
        Vec3f       j_fric{};
        if (v_tang_mag > 1e-5f) {
            const float max_stop_j = in.drone_mass_kg * v_tang_mag;
            const float j_f_mag    = std::min(in.mu_k * j_normal_mag, max_stop_j);
            j_fric                 = -(v_tang / v_tang_mag) * j_f_mag;
        }

        const Vec3f j_tot = j_normal + j_fric;
        res.any_contact   = true;
        res.active_duct_mask |= (1u << d);
        res.contact_point_count++;
        res.max_penetration_m = std::max(res.max_penetration_m, std::max(0.0f, best_depth));
        res.total_normal_impulse_world += j_normal;
        res.total_friction_impulse_world += j_fric;
        res.total_impulse_world += j_tot;
        res.total_torque_world += r_arm.cross(j_tot);
        normal_sum += best_normal;
        normal_samples++;
    }

    if (normal_samples > 0u) {
        res.avg_contact_normal = normal_sum.normalized();
        const float jn_len     = res.total_normal_impulse_world.length();
        const float jf_len     = res.total_friction_impulse_world.length();
        res.effective_mu_k     = (jn_len > 1e-12f) ? (jf_len / jn_len) : 0.0f;
    }

    return res;
}

void JoltWorldCache::PopulateHullInputFromPreset(const SimPresetParams& preset, AirframeHullSweepInput& out) noexcept {
    out.drone_mass_kg     = preset.mass_kg;
    out.inertia_diag_kgm2 = preset.inertia_diag_kgm2;

    float arm_x = 0.0f;
    float arm_y = 0.0f;
    for (int m = 0; m < kMaxMotors; ++m) {
        arm_x = std::max(arm_x, std::fabs(preset.motor_pos_body_m[m].x));
        arm_y = std::max(arm_y, std::fabs(preset.motor_pos_body_m[m].y));
    }
    if (arm_x <= 1e-4f) arm_x = 0.080f;
    if (arm_y <= 1e-4f) arm_y = 0.080f;

    const float hx = std::clamp(arm_x * 0.80f, 0.014f, 0.120f);
    const float hy = std::clamp(arm_y * 0.68f, 0.014f, 0.100f);
    const float hz = (preset.has_duct != 0u) ? 0.012f : std::clamp(arm_x * 0.35f, 0.014f, 0.045f);
    out.hull_half_extents_m = {hx, hy, hz};
    out.hull_offset_body_m  = {0.0f, 0.0f, (preset.has_duct != 0u) ? -0.002f : -0.004f};
    out.restitution         = (preset.has_duct != 0u) ? 0.32f : 0.28f;
    out.friction_mu_k       = (preset.has_duct != 0u) ? 0.22f : 0.38f;
}

void JoltWorldCache::PopulateRotorInputFromPreset(const SimPresetParams& preset, RotorSweepInput& out) noexcept {
    out.drone_mass_kg     = preset.mass_kg;
    out.num_rotors        = kMaxMotors;
    out.num_blades        = std::clamp(preset.num_blades, 2u, static_cast<uint32_t>(kMaxBladesPerRotor));
    out.r_hub_m           = preset.hub_radius_m;
    out.r_tip_m           = preset.rotor_radius_m;
    out.mean_chord_m      = preset.mean_chord_m;
    out.hinge_offset_m    = preset.hinge_offset_m;
    out.blade_mass_kg     = preset.blade_mass_kg;
    for (int m = 0; m < kMaxMotors; ++m) {
        out.hub_pos_body[m]    = preset.motor_pos_body_m[m];
        out.rotor_axis_body[m] = {0.0f, 0.0f, 1.0f};
    }

    AirframeHullSweepInput hull_tmp{};
    PopulateHullInputFromPreset(preset, hull_tmp);
    out.enable_airframe_hull = true;
    out.inertia_diag_kgm2    = hull_tmp.inertia_diag_kgm2;
    out.hull_half_extents_m  = hull_tmp.hull_half_extents_m;
    out.hull_offset_body_m   = hull_tmp.hull_offset_body_m;
    out.hull_restitution     = hull_tmp.restitution;
    out.hull_friction_mu_k   = hull_tmp.friction_mu_k;
}

void JoltWorldCache::PopulateDuctInputFromPreset(const SimPresetParams& preset, WhoopDuctSweepInput& out) noexcept {
    out.drone_mass_kg       = preset.mass_kg;
    out.num_ducts           = kMaxMotors;
    out.duct_height_m       = (preset.duct_height_m > 0.0f) ? preset.duct_height_m : 0.011f;
    out.duct_tube_radius_m  = 0.0018f;
    out.duct_major_radius_m = (preset.duct_outer_radius_m > out.duct_tube_radius_m)
                                  ? (preset.duct_outer_radius_m - out.duct_tube_radius_m)
                                  : (preset.rotor_radius_m + 0.002f);
    out.mu_k                = (preset.duct_friction_mu_k > 0.0f) ? preset.duct_friction_mu_k : 0.18f;
    for (int m = 0; m < kMaxMotors; ++m) {
        out.duct_center_body[m] = preset.motor_pos_body_m[m];
    }
}

} // namespace fpv::world
