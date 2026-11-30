// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Cyberpunk 2077 PhysX 3.4.2 Scene 0 Extractor Implementation

#include "physx342_extractor.h"

#include <cmath>
#include <cstring>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace fpv::cp2077 {

namespace {

inline uint16_t ReadLe16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t ReadLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

// Half-to-even (nearbyint) snapping matches REDengine 4's round(pos_xy / 1024.0) * 1024.0 behavior.
inline float SnapTo1024Grid(float coord_m) noexcept {
    constexpr float kInvGrid = 1.0f / kRedEngineOriginGridMeters;
    const float snapped = std::nearbyintf(coord_m * kInvGrid) * kRedEngineOriginGridMeters;
    return (snapped == 0.0f) ? 0.0f : snapped; // Avoid -0.0f
}

} // namespace

Vec3f ComputeRedEnginePhysxOrigin(float prev_player_x, float prev_player_y) noexcept {
    return Vec3f{SnapTo1024Grid(prev_player_x), SnapTo1024Grid(prev_player_y), 0.0f};
}

Vec3f ComputeRedEnginePhysxOrigin(const Vec3f& prev_player_world_pos) noexcept {
    return ComputeRedEnginePhysxOrigin(prev_player_world_pos.x, prev_player_world_pos.y);
}

Vec3f WorldToPhysxLocal(const Vec3f& world_pos, const Vec3f& scene_origin_1024m) noexcept {
    return Vec3f{
        world_pos.x - scene_origin_1024m.x,
        world_pos.y - scene_origin_1024m.y,
        world_pos.z - scene_origin_1024m.z
    };
}

Vec3f PhysxLocalToWorld(const Vec3f& physx_local_pos, const Vec3f& scene_origin_1024m) noexcept {
    return Vec3f{
        physx_local_pos.x + scene_origin_1024m.x,
        physx_local_pos.y + scene_origin_1024m.y,
        physx_local_pos.z + scene_origin_1024m.z
    };
}

void RedEngineOriginTracker::Reset(const Vec3f& initial_player_world_pos) noexcept {
    prev_player_pos_ = initial_player_world_pos;
    current_origin_  = ComputeRedEnginePhysxOrigin(initial_player_world_pos);
    initialized_     = true;
}

Vec3f RedEngineOriginTracker::AdvanceFrame(
    const Vec3f& current_player_world_pos,
    bool* out_origin_shifted) noexcept
{
    if (!initialized_) {
        Reset(current_player_world_pos);
        if (out_origin_shifted) *out_origin_shifted = false;
        return current_origin_;
    }

    // Scene 0 origin lags V's world position by exactly 1 frame in REDengine 4
    const Vec3f next_origin = ComputeRedEnginePhysxOrigin(prev_player_pos_);
    const bool shifted =
        (next_origin.x != current_origin_.x) || (next_origin.y != current_origin_.y);

    current_origin_  = next_origin;
    prev_player_pos_ = current_player_world_pos;
    if (out_origin_shifted) *out_origin_shifted = shifted;
    return current_origin_;
}

bool ShouldExtractPhysxShape(ShapeKind kind, bool is_dynamic_actor, bool is_kinematic_actor) noexcept {
    if (is_dynamic_actor) {
        if (!is_kinematic_actor) {
            // Skip non-kinematic dynamic physics debris
            return false;
        }
        if (kind == ShapeKind::Capsule) {
            // Explicitly skip kinematic character-controller capsules (including V's 2 camera capsules)
            return false;
        }
    }

    switch (kind) {
        case ShapeKind::TriangleMesh:
        case ShapeKind::Box:
        case ShapeKind::ConvexMesh:
        case ShapeKind::HeightField:
            return true;
        case ShapeKind::Capsule:
        case ShapeKind::Sphere:
        case ShapeKind::Plane:
        case ShapeKind::Unknown:
        default:
            return false;
    }
}

PeAuditResult VerifyPeModuleIdentity(
    const uint8_t* module_base,
    size_t max_accessible_bytes,
    uint32_t expected_timestamp,
    uint32_t expected_size_of_image) noexcept
{
    PeAuditResult r{};
    if (!module_base || max_accessible_bytes < 0x40u) {
        return r;
    }
    // Check DOS signature 'MZ'
    if (ReadLe16(module_base) != 0x5A4Du) {
        return r;
    }
    const uint32_t e_lfanew = ReadLe32(module_base + 0x3Cu);
    // Need PE signature (4) + COFF header (20) + Optional Header through SizeOfImage (offset 0x38 + 4 = 0x3C)
    constexpr size_t kMinNtHeaderBytes = 4u + 20u + 0x3Cu;
    if (e_lfanew > max_accessible_bytes || (max_accessible_bytes - e_lfanew) < kMinNtHeaderBytes) {
        return r;
    }

    const uint8_t* nt = module_base + e_lfanew;
    // Check PE signature 'PE\0\0'
    if (ReadLe32(nt) != 0x00004550u) {
        return r;
    }
    const uint8_t* coff = nt + 4u;
    const uint16_t opt_size = ReadLe16(coff + 16u);
    if (opt_size < 0x3Cu) {
        return r;
    }
    const uint8_t* opt = coff + 20u;
    // Require PE32+ (64-bit) magic 0x020B
    if (ReadLe16(opt) != 0x020Bu) {
        return r;
    }

    r.valid_pe         = true;
    r.found_timestamp  = ReadLe32(coff + 4u);
    r.found_image_size = ReadLe32(opt + 0x38u);
    r.timestamp_ok     = (r.found_timestamp == expected_timestamp);
    r.image_size_ok    = (r.found_image_size == expected_size_of_image);
    return r;
}

bool VerifyVtableRva(uintptr_t module_base, uintptr_t vtable_ptr, uint32_t expected_rva) noexcept {
    if (module_base == 0 || vtable_ptr < module_base) {
        return false;
    }
    return (vtable_ptr - module_base) == static_cast<uintptr_t>(expected_rva);
}

#if defined(_WIN32) && REALDRONE_HAS_PHYSX342_HEADERS

namespace {

inline ShapeKind MapPxGeomType(physx::PxGeometryType::Enum t) noexcept {
    switch (t) {
        case physx::PxGeometryType::eTRIANGLEMESH: return ShapeKind::TriangleMesh;
        case physx::PxGeometryType::eBOX:          return ShapeKind::Box;
        case physx::PxGeometryType::eCONVEXMESH:   return ShapeKind::ConvexMesh;
        case physx::PxGeometryType::eHEIGHTFIELD:  return ShapeKind::HeightField;
        case physx::PxGeometryType::eCAPSULE:      return ShapeKind::Capsule;
        case physx::PxGeometryType::eSPHERE:       return ShapeKind::Sphere;
        case physx::PxGeometryType::ePLANE:        return ShapeKind::Plane;
        default:                                   return ShapeKind::Unknown;
    }
}

inline uintptr_t ReadObjectVtable(const void* obj) noexcept {
    if (!obj) return 0;
    uintptr_t vtbl = 0;
    std::memcpy(&vtbl, obj, sizeof(vtbl));
    return vtbl;
}

} // namespace

bool PhysX342SceneExtractor::Initialize(PeAuditResult* out_audit) noexcept {
    Shutdown();

    HMODULE hPhysx = GetModuleHandleW(L"PhysX3_x64.dll");
    if (!hPhysx) {
        return false;
    }

    const auto* base_bytes = reinterpret_cast<const uint8_t*>(hPhysx);
    const PeAuditResult audit = VerifyPeModuleIdentity(
        base_bytes, 4096u, kPhysX3DllTimestamp, kPhysX3DllSizeOfImage);
    if (out_audit) {
        *out_audit = audit;
    }
    if (!audit.passed()) {
        return false;
    }

    using GetPhysicsFn = physx::PxPhysics& (*)();
    auto get_physics = reinterpret_cast<GetPhysicsFn>(GetProcAddress(hPhysx, "PxGetPhysics"));
    if (!get_physics) {
        return false;
    }

    physx3_base_ = reinterpret_cast<uintptr_t>(hPhysx);
    physx::PxPhysics& physics = get_physics();
    if (!VerifyVtableRva(physx3_base_, ReadObjectVtable(&physics), kNpPhysicsVtableRva)) {
        physx3_base_ = 0;
        return false;
    }

    physx::PxScene* scene0 = nullptr;
    if (physics.getScenes(&scene0, 1, 0) != 1 || !scene0) {
        physx3_base_ = 0;
        return false;
    }
    if (!VerifyVtableRva(physx3_base_, ReadObjectVtable(scene0), kNpSceneVtableRva)) {
        physx3_base_ = 0;
        return false;
    }

    scene0_ = scene0;
    return true;
}

void PhysX342SceneExtractor::Shutdown() noexcept {
    scene0_      = nullptr;
    physx3_base_ = 0;
}

uint32_t PhysX342SceneExtractor::ExtractDirtyCellShapes(
    const Vec3f& cell_world_center,
    const Vec3f& scene_origin_1024m,
    float half_extent,
    const ShapeExtractCallback& on_shape) const
{
    if (!scene0_ || !on_shape || half_extent <= 0.0f) {
        return 0u;
    }

    constexpr physx::PxU32 kMaxHits = 2048u;
    physx::PxOverlapHit hit_buf[kMaxHits];
    physx::PxOverlapBuffer buf(hit_buf, kMaxHits);
    SafeQueryFilterData filter{}; // clientId = physx::PX_DEFAULT_CLIENT (0)

    const Vec3f local_center = WorldToPhysxLocal(cell_world_center, scene_origin_1024m);
    const physx::PxTransform query_pose(physx::PxVec3(local_center.x, local_center.y, local_center.z));
    if (!scene0_->overlap(physx::PxBoxGeometry(half_extent, half_extent, half_extent),
                          query_pose, buf, filter)) {
        return 0u;
    }

    uint32_t extracted = 0u;
    for (physx::PxU32 i = 0; i < buf.getNbAnyHits(); ++i) {
        const physx::PxOverlapHit& hit = buf.getAnyHit(i);
        if (!hit.actor || !hit.shape) {
            continue;
        }
        // Guard against unexpected shape subclass vtable layout shift before calling slot 6+
        if (!VerifyVtableRva(physx3_base_, ReadObjectVtable(hit.shape), kNpShapeVtableRva)) {
            continue;
        }

        // Slot-6 ABI-verified call (vendored third_party/physx-3.4.2 PxShape.h)
        const physx::PxU32 ref_count = hit.shape->getReferenceCount();
        if (ref_count == 0u) {
            continue;
        }

        const physx::PxGeometryHolder geom = hit.shape->getGeometry();
        const ShapeKind kind = MapPxGeomType(geom.getType());

        bool is_dynamic   = false;
        bool is_kinematic = false;
        if (const auto* dyn = hit.actor->is<physx::PxRigidDynamic>()) {
            is_dynamic   = true;
            is_kinematic = (dyn->getRigidBodyFlags() & physx::PxRigidBodyFlag::eKINEMATIC) != 0;
        }

        if (!ShouldExtractPhysxShape(kind, is_dynamic, is_kinematic)) {
            continue;
        }

        physx::PxTransform world_pose = physx::PxShapeExt::getGlobalPose(*hit.shape, *hit.actor);
        world_pose.p.x += scene_origin_1024m.x;
        world_pose.p.y += scene_origin_1024m.y;
        world_pose.p.z += scene_origin_1024m.z;

        ExtractedShapeMeta meta{};
        meta.kind             = kind;
        meta.world_pose.position = Vec3f{world_pose.p.x, world_pose.p.y, world_pose.p.z};
        meta.world_pose.orientation = Quatf{world_pose.q.x, world_pose.q.y, world_pose.q.z, world_pose.q.w};
        meta.ref_count_slot6  = static_cast<uint32_t>(ref_count);
        meta.is_kinematic     = is_kinematic;

        if (kind == ShapeKind::Box) {
            const auto& b = geom.box();
            meta.half_extents = Vec3f{b.halfExtents.x, b.halfExtents.y, b.halfExtents.z};
        } else if (kind == ShapeKind::TriangleMesh && geom.triangleMesh().triangleMesh) {
            meta.vertex_count   = geom.triangleMesh().triangleMesh->getNbVertices();
            meta.triangle_count = geom.triangleMesh().triangleMesh->getNbTriangles();
        } else if (kind == ShapeKind::ConvexMesh && geom.convexMesh().convexMesh) {
            meta.vertex_count = geom.convexMesh().convexMesh->getNbVertices();
        }

        on_shape(meta, geom, world_pose);
        ++extracted;
    }

    return extracted;
}

#endif // defined(_WIN32) && REALDRONE_HAS_PHYSX342_HEADERS

} // namespace fpv::cp2077
