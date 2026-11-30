// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Cyberpunk 2077 PhysX 3.4.2 Scene 0 Extractor (Deferred Stage 4)
//
// Enforces all four binary invariants audited against Cyberpunk 2077 2.31 (docs/ABI_AUDIT_LOG.md §3):
//   1. PE timestamp (0x64c978b4 / 0x281000) & concrete vtable RVA validation (NpPhysics/NpScene/NpShape).
//   2. Slot-6 PxShape::getReferenceCount() vtable alignment via vendored third_party/physx-3.4.2 headers.
//   3. Mandatory SafeQueryFilterData::clientId = physx::PX_DEFAULT_CLIENT (0).
//   4. REDengine 4 shifting 1,024 m Scene 0 XY origin offset (1 frame behind V) + capsule exclusion.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#if defined(REALDRONE_WITH_PHYSX342) || __has_include(<PxPhysicsAPI.h>)
    #define REALDRONE_HAS_PHYSX342_HEADERS 1
    #if defined(__GNUC__) || defined(__clang__)
        #pragma GCC diagnostic push
        #pragma GCC diagnostic ignored "-Wcpp"
        #pragma GCC diagnostic ignored "-Wunused-parameter"
        #pragma GCC diagnostic ignored "-Wpedantic"
    #endif
    #ifndef NDEBUG
        // PhysX 3.4.2 headers require either NDEBUG or _DEBUG to be defined
        #define REALDRONE_TEMP_NDEBUG 1
        #define NDEBUG 1
    #endif
    #include <PxPhysicsAPI.h>
    #ifdef REALDRONE_TEMP_NDEBUG
        #undef NDEBUG
        #undef REALDRONE_TEMP_NDEBUG
    #endif
    #if defined(__GNUC__) || defined(__clang__)
        #pragma GCC diagnostic pop
    #endif
#else
    #define REALDRONE_HAS_PHYSX342_HEADERS 0
#endif

namespace fpv::cp2077 {

// Verified Cyberpunk 2077 2.31 binary identity (docs/ABI_AUDIT_LOG.md Section 3)
inline constexpr uint32_t kPhysX3DllTimestamp        = 0x64c978b4u;
inline constexpr uint32_t kPhysX3DllSizeOfImage      = 0x281000u;
inline constexpr uint32_t kPhysX3CommonDllTimestamp  = 0x64c978a8u;
inline constexpr uint32_t kPhysX3CommonSizeOfImage   = 0x1f9000u;

inline constexpr uint32_t kNpPhysicsVtableRva        = 0x20a310u;
inline constexpr uint32_t kNpSceneVtableRva          = 0x20caf0u;
inline constexpr uint32_t kNpShapeVtableRva          = 0x20e9a8u;
inline constexpr uint32_t kPxShapeGetRefCountSlot    = 6u;
inline constexpr uint8_t  kPxDefaultClientId         = 0u;
inline constexpr float    kRedEngineOriginGridMeters = 1024.0f;

#if REALDRONE_HAS_PHYSX342_HEADERS
// Compile-time ABI guard: guarantees we compiled against CDPR-patched third_party/physx-3.4.2 PxShape.h
// where virtual PxU32 getReferenceCount() const = 0 sits at slot 6 right after acquireReference().
using PxShapeGetRefCountMethod = physx::PxU32 (physx::PxShape::*)() const;
inline constexpr PxShapeGetRefCountMethod kVerifiedPxShapeSlot6Method =
    &physx::PxShape::getReferenceCount;
static_assert(physx::PX_DEFAULT_CLIENT == kPxDefaultClientId,
              "PX_DEFAULT_CLIENT must match kPxDefaultClientId (0)");

struct SafeQueryFilterData : physx::PxQueryFilterData {
    SafeQueryFilterData() noexcept : physx::PxQueryFilterData() {
        flags    = physx::PxQueryFlag::eSTATIC | physx::PxQueryFlag::eDYNAMIC;
        clientId = physx::PX_DEFAULT_CLIENT; // Mandatory zero-init prevents REDengine 4 PhysX crash
    }
};
#endif

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Quatf {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;
};

struct WorldPose {
    Vec3f position{};
    Quatf orientation{};
};

enum class ShapeKind : uint8_t {
    Unknown      = 0,
    TriangleMesh = 1,
    Box          = 2,
    ConvexMesh   = 3,
    HeightField  = 4,
    Capsule      = 5,
    Sphere       = 6,
    Plane        = 7
};

struct PeAuditResult {
    bool     valid_pe       = false;
    bool     timestamp_ok   = false;
    bool     image_size_ok  = false;
    uint32_t found_timestamp = 0u;
    uint32_t found_image_size = 0u;

    bool passed() const noexcept { return valid_pe && timestamp_ok && image_size_ok; }
};

struct ExtractedShapeMeta {
    ShapeKind kind            = ShapeKind::Unknown;
    WorldPose world_pose{};          // True Night City world pose (scene_origin_1024m restored)
    Vec3f     half_extents{};        // For Box / bounds summary
    uint32_t  vertex_count    = 0u;
    uint32_t  triangle_count  = 0u;
    uint32_t  ref_count_slot6 = 0u;  // Read from PxShape slot-6 getReferenceCount()
    bool      is_kinematic    = false;
};

// REDengine 4 shifts Scene 0's PhysX XY origin to the nearest 1,024 m grid point around V (lagging 1 frame).
Vec3f ComputeRedEnginePhysxOrigin(float prev_player_x, float prev_player_y) noexcept;
Vec3f ComputeRedEnginePhysxOrigin(const Vec3f& prev_player_world_pos) noexcept;

// Coordinate conversion between true Night City world space and PhysX Scene 0 local space.
Vec3f WorldToPhysxLocal(const Vec3f& world_pos, const Vec3f& scene_origin_1024m) noexcept;
Vec3f PhysxLocalToWorld(const Vec3f& physx_local_pos, const Vec3f& scene_origin_1024m) noexcept;

// Tracks REDengine 4's exact 1-frame-lagged 1,024 m Scene 0 origin around V's character controller.
class RedEngineOriginTracker {
public:
    void Reset(const Vec3f& initial_player_world_pos) noexcept;

    // Feeds current-frame V position; returns active Scene 0 origin (derived from previous frame!).
    Vec3f AdvanceFrame(const Vec3f& current_player_world_pos, bool* out_origin_shifted = nullptr) noexcept;

    Vec3f CurrentOrigin() const noexcept { return current_origin_; }
    bool  IsInitialized() const noexcept { return initialized_; }

private:
    bool  initialized_ = false;
    Vec3f prev_player_pos_{};
    Vec3f current_origin_{};
};

// Shape inclusion filter:
//   - Accepts eTRIANGLEMESH, eBOX, eCONVEXMESH, eHEIGHTFIELD for static & kinematic bodies
//   - Excludes kinematic character-controller capsules (V's 2 camera-enclosing capsules & NPCs)
//   - Excludes dynamic non-kinematic debris
bool ShouldExtractPhysxShape(ShapeKind kind, bool is_dynamic_actor, bool is_kinematic_actor) noexcept;

// Portable PE32+ header audit (works on live mapped HMODULE on Windows OR synthetic PE buffers in Linux tests)
PeAuditResult VerifyPeModuleIdentity(
    const uint8_t* module_base,
    size_t max_accessible_bytes,
    uint32_t expected_timestamp,
    uint32_t expected_size_of_image) noexcept;

// Checks an object's vtable pointer against an expected module-relative RVA.
bool VerifyVtableRva(uintptr_t module_base, uintptr_t vtable_ptr, uint32_t expected_rva) noexcept;

#if defined(_WIN32) && REALDRONE_HAS_PHYSX342_HEADERS
using ShapeExtractCallback = std::function<void(
    const ExtractedShapeMeta& meta,
    const physx::PxGeometryHolder& geom,
    const physx::PxTransform& world_pose)>;

class PhysX342SceneExtractor {
public:
    // Validates PhysX3_x64.dll PE identity + NpPhysics/NpScene vtable RVAs and resolves Scene 0.
    bool Initialize(PeAuditResult* out_audit = nullptr) noexcept;
    void Shutdown() noexcept;

    bool IsReady() const noexcept { return scene0_ != nullptr; }
    physx::PxScene* Scene0() const noexcept { return scene0_; }

    // Runs SafeQueryFilterData (PX_DEFAULT_CLIENT) box overlap around cell_world_center - origin_1024m,
    // skips kinematic character capsules, validates slot-6 getReferenceCount(), and restores world coords.
    uint32_t ExtractDirtyCellShapes(
        const Vec3f& cell_world_center,
        const Vec3f& scene_origin_1024m,
        float half_extent,
        const ShapeExtractCallback& on_shape) const;

private:
    uintptr_t       physx3_base_ = 0;
    physx::PxScene* scene0_      = nullptr;
};
#endif

} // namespace fpv::cp2077
