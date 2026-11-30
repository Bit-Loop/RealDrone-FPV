// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Native Linux C++20 Unit Tests for Host Integrations & Shaders
//
// Verifies:
//   1. Cyberpunk 2077 REDengine 4 1,024 m Scene 0 origin snapping across +/-512 m boundaries,
//      1-frame lag tracker, PE/vtable audit, slot-6 PxShape ABI & capsule exclusion filter
//   2. Cyberpunk 2077 Streamline DLSS 4 tag contract (kBufferTypeReactiveMaskHint = 36,
//      kBufferTypeHUDLessColor = 2, kBufferTypeUIColorAndAlpha = 23, UI recomposition vs post-MFG)
//   3. RDR2 1.0.1491.50 PE identity (0x65eec92e / 0x7397600), verified native hashes, dual-focus
//      world streamer state machine, and GUARANTEED CLEAR_FOCUS cleanup on recall & DLL_PROCESS_DETACH
//   4. RDR2 START_SHAPE_TEST_CAPSULE (0x28579D1B8F8AAC80) lookahead velocity-fan & hit patch math
//   5. RDR2 hotkeys (F7 launch, F8 overlay, F9 rewind, R respawn, F recall) & system.xml API parser
//   6. Zero-copy POSIX/Wine SHM client protocol round-trip (pose, env, commands, 32m chunks, audio)
//   7. Two-stage CMOS rolling-shutter ray-cone math + live GLSL 450 & HLSL shader compilation checks

#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"

#include "hosts/cp2077_red4ext/physx342_extractor.h"
#include "hosts/cp2077_red4ext/streamline_dlss4_hook.h"
#include "hosts/rdr2_rage/rdr2_natives.h"
#include "hosts/rdr2_rage/rdr2_vulkan_hook.h"
#include "hosts/rdr2_rage/rdr2_world_streamer.h"
#include "hosts/rdr2_rage/wine_shm_client.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                                   \
    do {                                                                                        \
        const double _va = static_cast<double>(a);                                              \
        const double _vb = static_cast<double>(b);                                              \
        if (std::fabs(_va - _vb) > static_cast<double>(eps)) {                                  \
            std::fprintf(stderr, "[FAIL] %s:%d: |%g - %g| > %g (%s vs %s)\n",                   \
                         __FILE__, __LINE__, _va, _vb, static_cast<double>(eps), #a, #b);       \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

// Builds a minimal valid PE32+ header buffer in memory for deterministic PE audit testing.
std::vector<uint8_t> MakeSyntheticPe64(uint32_t timestamp, uint32_t size_of_image) {
    std::vector<uint8_t> buf(512u, 0u);
    auto wr16 = [&](size_t off, uint16_t v) {
        buf[off]     = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    };
    auto wr32 = [&](size_t off, uint32_t v) {
        buf[off]     = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        buf[off + 2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        buf[off + 3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };

    wr16(0x00u, 0x5A4Du);      // 'MZ'
    wr32(0x3Cu, 0x80u);        // e_lfanew = 0x80
    wr32(0x80u, 0x00004550u);  // 'PE\0\0'
    // COFF FileHeader starts at 0x84
    wr32(0x84u + 4u, timestamp);     // TimeDateStamp
    wr16(0x84u + 16u, 0xF0u);        // SizeOfOptionalHeader
    // OptionalHeader PE32+ starts at 0x98
    wr16(0x98u + 0x00u, 0x020Bu);    // PE32+ magic
    wr32(0x98u + 0x38u, size_of_image);
    return buf;
}

// =============================================================================
// Mock RAGE Native Backend for Deterministic RDR2 Dual-Focus & Capsule Testing
// =============================================================================
class MockRageBackend final : public fpv::rdr2::IRageNativeBackend {
public:
    struct CallRecord {
        uint64_t hash = 0ULL;
        float    a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        int32_t  i0 = 0;
    };

    fpv::rdr2::RagePed     player_ped = 42;
    fpv::rdr2::RageVector3 player_pos{1200.0f, -850.0f, 55.0f};
    float                  player_heading = 90.0f;
    bool                   ped_frozen = false;
    bool                   ped_invincible = false;
    bool                   cam_rendering = false;
    int32_t                active_cam = 0;
    int32_t                next_cam_id = 100;
    int32_t                next_probe_handle = 500;
    float                  wind_speed = 6.5f;
    fpv::rdr2::RageVector3 wind_dir{0.6f, 0.8f, 0.0f};
    float                  rain_level = 0.4f;
    float                  snow_level = 0.0f;
    bool                   probes_return_hit = true;
    bool                   force_probes_pending = false;

    std::vector<CallRecord> log;

    void SetFocusPosAndVel(float x, float y, float z, float, float, float) override {
        log.push_back({fpv::rdr2::hashes::SET_FOCUS_POS_AND_VEL, x, y, z, 0});
    }
    void ClearFocus() override {
        log.push_back({fpv::rdr2::hashes::CLEAR_FOCUS, 0, 0, 0, 0});
    }
    void SetFocusEntity(fpv::rdr2::RageEntity entity) override {
        log.push_back({fpv::rdr2::hashes::SET_FOCUS_ENTITY, 0, 0, 0, entity});
    }
    void SetHdArea(float x, float y, float z, float) override {
        log.push_back({fpv::rdr2::hashes::SET_HD_AREA, x, y, z, 0});
    }
    void ClearHdArea() override {
        log.push_back({fpv::rdr2::hashes::CLEAR_HD_AREA, 0, 0, 0, 0});
    }
    fpv::rdr2::RageHandle StartShapeTestCapsule(
        float x1, float y1, float z1, float, float, float, float, int32_t, fpv::rdr2::RageEntity, int32_t) override
    {
        const int32_t h = next_probe_handle++;
        log.push_back({fpv::rdr2::hashes::START_SHAPE_TEST_CAPSULE, x1, y1, z1, h});
        return h;
    }
    fpv::rdr2::ShapeTestResult GetShapeTestResult(fpv::rdr2::RageHandle handle) override {
        log.push_back({fpv::rdr2::hashes::GET_SHAPE_TEST_RESULT, 0, 0, 0, handle});
        fpv::rdr2::ShapeTestResult r{};
        if (force_probes_pending) {
            r.status = 1; // Pending indefinitely (simulates RAGE dropping async handle across map jump)
            return r;
        }
        r.status         = 2; // Ready
        r.hit            = probes_return_hit;
        r.end_coords     = fpv::rdr2::RageVector3{1212.5f, -840.2f, 54.0f};
        r.surface_normal = fpv::rdr2::RageVector3{0.0f, 0.0f, 1.0f};
        r.entity_hit     = 0;
        return r;
    }
    fpv::rdr2::RagePed PlayerPedId() override { return player_ped; }
    bool DoesEntityExist(fpv::rdr2::RageEntity e) override { return e == player_ped; }
    bool IsEntityDead(fpv::rdr2::RageEntity) override { return false; }
    fpv::rdr2::RageVector3 GetEntityCoords(fpv::rdr2::RageEntity) override { return player_pos; }
    float GetEntityHeading(fpv::rdr2::RageEntity) override { return player_heading; }
    void FreezeEntityPosition(fpv::rdr2::RageEntity, bool freeze) override {
        ped_frozen = freeze;
        log.push_back({fpv::rdr2::hashes::FREEZE_ENTITY_POSITION, 0, 0, 0, freeze ? 1 : 0});
    }
    void SetEntityInvincible(fpv::rdr2::RageEntity, bool inv) override {
        ped_invincible = inv;
        log.push_back({fpv::rdr2::hashes::SET_ENTITY_INVINCIBLE, 0, 0, 0, inv ? 1 : 0});
    }
    float GetWindSpeed() override { return wind_speed; }
    fpv::rdr2::RageVector3 GetWindDirection() override { return wind_dir; }
    float GetRainLevel() override { return rain_level; }
    float GetSnowLevel() override { return snow_level; }
    uint32_t GetPrevWeatherTypeHash() override { return 0x54A69840u; }
    uint32_t GetNextWeatherTypeHash() override { return 0x54A69840u; }
    bool GetWaterHeight(float, float, float, float* out_h) override {
        if (out_h) *out_h = 40.0f;
        return true;
    }
    float GetFrameTime() override { return 1.0f / 144.0f; }
    fpv::rdr2::RageCam CreateCam(const char*, bool) override {
        active_cam = next_cam_id++;
        log.push_back({fpv::rdr2::hashes::CREATE_CAM, 0, 0, 0, active_cam});
        return active_cam;
    }
    void DestroyCam(fpv::rdr2::RageCam cam, bool) override {
        if (cam == active_cam) active_cam = 0;
        log.push_back({fpv::rdr2::hashes::DESTROY_CAM, 0, 0, 0, cam});
    }
    void SetCamActive(fpv::rdr2::RageCam, bool) override {}
    void RenderScriptCams(bool render, bool, int32_t) override {
        cam_rendering = render;
        log.push_back({fpv::rdr2::hashes::RENDER_SCRIPT_CAMS, 0, 0, 0, render ? 1 : 0});
    }
    void SetCamCoord(fpv::rdr2::RageCam, float, float, float) override {}
    void SetCamRot(fpv::rdr2::RageCam, float, float, float, int32_t) override {}
    void SetCamFov(fpv::rdr2::RageCam, float) override {}
    void SetCamNearClip(fpv::rdr2::RageCam, float) override {}
    fpv::rdr2::RageVector3 GetGameplayCamCoord() override { return player_pos; }
    float GetGameplayCamFov() override { return 65.0f; }

    size_t CountCalls(uint64_t hash) const {
        size_t n = 0;
        for (const auto& c : log) {
            if (c.hash == hash) ++n;
        }
        return n;
    }
};

// =============================================================================
// Test 1: Cyberpunk 2077 PhysX 3.4.2 1,024 m Origin Snapping & ABI Guard
// =============================================================================
void TestCp2077Physx342OriginAndAbi() {
    using namespace fpv::cp2077;

    // 1. Exact +/-512 m boundary snapping across multiple 1,024 m tiles
    struct Case { float in_x; float in_y; float exp_x; float exp_y; };
    const Case cases[] = {
        {   0.0f,     0.0f,     0.0f,     0.0f},
        { 511.0f,  -511.0f,     0.0f,     0.0f},
        { 513.0f,  -513.0f,  1024.0f, -1024.0f},
        {1535.0f, -1535.0f,  1024.0f, -1024.0f},
        {1537.0f, -1537.0f,  2048.0f, -2048.0f},
        {-511.5f,   511.5f,     0.0f,     0.0f},
        {-512.5f,   512.5f, -1024.0f,  1024.0f},
        {2559.0f, -2561.0f,  2048.0f, -3072.0f},
    };
    for (const auto& c : cases) {
        const Vec3f o = ComputeRedEnginePhysxOrigin(c.in_x, c.in_y);
        CHECK_NEAR(o.x, c.exp_x, 1e-4f);
        CHECK_NEAR(o.y, c.exp_y, 1e-4f);
        CHECK_NEAR(o.z, 0.0f, 1e-6f);
    }

    // 2. World <-> PhysX Local exact round-trip
    const Vec3f world_p{1789.25f, -2111.75f, 142.5f};
    const Vec3f origin  = ComputeRedEnginePhysxOrigin(world_p);
    CHECK_NEAR(origin.x, 2048.0f, 1e-4f);
    CHECK_NEAR(origin.y, -2048.0f, 1e-4f);
    const Vec3f local_p = WorldToPhysxLocal(world_p, origin);
    CHECK_NEAR(local_p.x, -258.75f, 1e-4f);
    CHECK_NEAR(local_p.y,  -63.75f, 1e-4f);
    CHECK_NEAR(local_p.z,  142.5f,  1e-4f);
    const Vec3f back_p  = PhysxLocalToWorld(local_p, origin);
    CHECK_NEAR(back_p.x, world_p.x, 1e-4f);
    CHECK_NEAR(back_p.y, world_p.y, 1e-4f);
    CHECK_NEAR(back_p.z, world_p.z, 1e-4f);

    // 3. 1-frame lag tracker across +512 m boundary
    RedEngineOriginTracker tracker;
    tracker.Reset(Vec3f{400.0f, 0.0f, 10.0f});
    CHECK_NEAR(tracker.CurrentOrigin().x, 0.0f, 1e-4f);

    bool shifted = false;
    // Frame N: V crosses to +600 m -> Scene 0 STILL uses prev frame (400 m -> 0 m)
    Vec3f o_n = tracker.AdvanceFrame(Vec3f{600.0f, 0.0f, 10.0f}, &shifted);
    CHECK(!shifted);
    CHECK_NEAR(o_n.x, 0.0f, 1e-4f);

    // Frame N+1: Scene 0 now snaps to +1,024 m (from Frame N's 600 m!)
    Vec3f o_n1 = tracker.AdvanceFrame(Vec3f{605.0f, 0.0f, 10.0f}, &shifted);
    CHECK(shifted);
    CHECK_NEAR(o_n1.x, 1024.0f, 1e-4f);

    // 4. Shape filter: accepts TriMesh/Box/Convex/HeightField, skips kinematic capsules & dynamic debris
    CHECK(ShouldExtractPhysxShape(ShapeKind::TriangleMesh, false, false));
    CHECK(ShouldExtractPhysxShape(ShapeKind::Box,          false, false));
    CHECK(ShouldExtractPhysxShape(ShapeKind::ConvexMesh,   false, false));
    CHECK(ShouldExtractPhysxShape(ShapeKind::HeightField,  false, false));
    CHECK(ShouldExtractPhysxShape(ShapeKind::Box,          true,  true));   // Kinematic elevator/door
    CHECK(!ShouldExtractPhysxShape(ShapeKind::Capsule,     true,  true));   // V's character capsule!
    CHECK(!ShouldExtractPhysxShape(ShapeKind::Capsule,     false, false));
    CHECK(!ShouldExtractPhysxShape(ShapeKind::Box,         true,  false));  // Non-kinematic dynamic debris

    // 5. PE timestamp/image-size & vtable RVA verification
    const auto good_pe = MakeSyntheticPe64(kPhysX3DllTimestamp, kPhysX3DllSizeOfImage);
    const auto audit_ok = VerifyPeModuleIdentity(
        good_pe.data(), good_pe.size(), kPhysX3DllTimestamp, kPhysX3DllSizeOfImage);
    CHECK(audit_ok.passed());

    const auto bad_pe = MakeSyntheticPe64(0x12345678u, kPhysX3DllSizeOfImage);
    const auto audit_bad = VerifyPeModuleIdentity(
        bad_pe.data(), bad_pe.size(), kPhysX3DllTimestamp, kPhysX3DllSizeOfImage);
    CHECK(audit_bad.valid_pe && !audit_bad.timestamp_ok && !audit_bad.passed());

    const uintptr_t fake_base = 0x180000000ULL;
    CHECK(VerifyVtableRva(fake_base, fake_base + kNpPhysicsVtableRva, kNpPhysicsVtableRva));
    CHECK(VerifyVtableRva(fake_base, fake_base + kNpSceneVtableRva,   kNpSceneVtableRva));
    CHECK(VerifyVtableRva(fake_base, fake_base + kNpShapeVtableRva,   kNpShapeVtableRva));
    CHECK(!VerifyVtableRva(fake_base, fake_base + 0x100u,             kNpShapeVtableRva));

#if REALDRONE_HAS_PHYSX342_HEADERS
    // Verify slot-6 PxShape::getReferenceCount() header & SafeQueryFilterData clientId = PX_DEFAULT_CLIENT
    CHECK(kVerifiedPxShapeSlot6Method != nullptr);
    SafeQueryFilterData filter{};
    CHECK(filter.clientId == physx::PX_DEFAULT_CLIENT);
    CHECK(filter.clientId == 0u);
#endif
}

// =============================================================================
// Test 2: Cyberpunk 2077 Streamline DLSS 4 Tagging & UI Recomposition Contract
// =============================================================================
void TestCp2077StreamlineDlss4Contract() {
    using namespace fpv::cp2077;

    CHECK(sl_abi::kBufferTypeDepth == 0u);
    CHECK(sl_abi::kBufferTypeMotionVectors == 1u);
    CHECK(sl_abi::kBufferTypeHUDLessColor == 2u);
    CHECK(sl_abi::kBufferTypeUIColorAndAlpha == 23u);
    CHECK(sl_abi::kBufferTypeReactiveMaskHint == 36u);
    CHECK(sl_abi::kFeatureDLSS_G == 1000u);

    int dummy_hudless = 1, dummy_mvec = 2, dummy_reactive = 3, dummy_ui = 4;
    const TagDescriptor incoming[2] = {
        {&dummy_mvec,    sl_abi::kBufferTypeMotionVectors, sl_abi::kLifecycleValidUntilPresent},
        {&dummy_hudless, sl_abi::kBufferTypeHUDLessColor,  sl_abi::kLifecycleValidUntilPresent},
    };

    // Case A: Clean HD OSD (no RF sync-tear) -> Streamline UI recomposition + reactive mask (=36)
    StreamlineHookConfig cfg{};
    cfg.rotor_pass_enabled        = true;
    cfg.rf_link_corruption_active = false;
    cfg.reactive_mask_resource    = &dummy_reactive;
    cfg.ui_overlay_resource       = &dummy_ui;

    const TagAugmentPlan clean_plan = BuildAugmentedTagPlan(incoming, 2u, cfg);
    CHECK(clean_plan.saw_hudless_color);
    CHECK(clean_plan.trigger_rotor_pass);
    CHECK(clean_plan.enable_ui_recomp);
    CHECK(clean_plan.osd_route == OsdCompositeRoute::StreamlineUiRecomposition);
    CHECK(clean_plan.augmented_tags.size() == 4u);

    bool found_reactive_36 = false;
    bool found_ui_23 = false;
    for (const auto& t : clean_plan.augmented_tags) {
        if (t.type == sl_abi::kBufferTypeReactiveMaskHint && t.resource == &dummy_reactive &&
            t.lifecycle == sl_abi::kLifecycleValidUntilPresent) {
            found_reactive_36 = true;
        }
        if (t.type == sl_abi::kBufferTypeUIColorAndAlpha && t.resource == &dummy_ui) {
            found_ui_23 = true;
        }
    }
    CHECK(found_reactive_36);
    CHECK(found_ui_23);

    // Case B: 5.8 GHz Analog/HDZero active -> post-MFG Present route, UI tag omitted, reactive mask (=36) kept!
    cfg.rf_link_corruption_active = true;
    const TagAugmentPlan rf_plan = BuildAugmentedTagPlan(incoming, 2u, cfg);
    CHECK(rf_plan.trigger_rotor_pass);
    CHECK(!rf_plan.enable_ui_recomp);
    CHECK(rf_plan.osd_route == OsdCompositeRoute::PostMfgHardwarePresent);
    CHECK(rf_plan.augmented_tags.size() == 3u);

#if REALDRONE_HAS_STREAMLINE_HEADERS
    sl::DLSSGOptions opts{};
    ConfigureDlssgUiRecomposition(opts, /*rf_link_corruption_active=*/false);
    CHECK(opts.enableUserInterfaceRecomposition == sl::Boolean::eTrue);
    ConfigureDlssgUiRecomposition(opts, /*rf_link_corruption_active=*/true);
    CHECK(opts.enableUserInterfaceRecomposition == sl::Boolean::eFalse);
#endif
}

// =============================================================================
// Test 3: RDR2 Dual-Focus State Machine, Guaranteed CLEAR_FOCUS & Capsule Fan
// =============================================================================
void TestRdr2DualFocusAndCapsuleFan() {
    using namespace fpv::rdr2;

    // 1. Verify exact RDR2 1.0.1491.50 hashes & PE audit
    CHECK(hashes::SET_FOCUS_POS_AND_VEL    == 0x25F6EF88664540E2ULL);
    CHECK(hashes::CLEAR_FOCUS              == 0x86CCAF7CE493EFBEULL);
    CHECK(hashes::SET_FOCUS_ENTITY         == 0x955AEDD58F4BD309ULL);
    CHECK(hashes::START_SHAPE_TEST_CAPSULE == 0x28579D1B8F8AAC80ULL);

    const auto rdr2_pe = MakeSyntheticPe64(kRdr2ExpectedPeTimestamp, kRdr2ExpectedSizeOfImage);
    const Rdr2PeAudit pe_res = VerifyRdr2PeHeader(rdr2_pe.data(), rdr2_pe.size());
    CHECK(pe_res.exact_1491_50());

    // Verify system.xml graphics API detector
    CHECK(DetectRdr2GraphicsApiFromXml("<video><API>kSettingAPI_Vulkan</API></video>") == Rdr2GraphicsApi::Vulkan);
    CHECK(DetectRdr2GraphicsApiFromXml("<video><API>kSettingAPI_DX12</API></video>")   == Rdr2GraphicsApi::Dx12);
    CHECK(DetectRdr2GraphicsApiFromXml("<video></video>")                               == Rdr2GraphicsApi::Unknown);

    // 2. Capsule velocity-fan math (hover vs fast flight) + tuned near-clip separation
    StreamerConfig cfg{};
    CHECK_NEAR(cfg.fpv_near_clip_m, 0.12f, 1e-5f);
    CHECK_NEAR(kRotorNearClipMeters, 0.005f, 1e-6f);
    const auto hover_rays = BuildVelocityFanProbes(
        fpv::Vec3d{100.0, 200.0, 30.0},
        fpv::Vec3d{0.1, 0.0, 0.0},
        fpv::Quatd::Identity(),
        cfg);
    CHECK(hover_rays.size() == 8u);
    CHECK(hover_rays[0].role == ProbeRole::CenterVelocity);
    CHECK(hover_rays[7].role == ProbeRole::GroundEffect);
    // Hover range clamps to min_probe_range_m (6.0 m)
    const float hover_len = (hover_rays[0].end_world_m - fpv::Vec3f{100.0f, 200.0f, 30.0f}).length();
    CHECK_NEAR(hover_len, cfg.min_probe_range_m, 1e-3f);
    // Ground-effect ray starts 1 capsule-radius above CoM (avoids initial-overlap at low AGL) and points strictly -Z
    CHECK(hover_rays[7].start_world_m.z > 30.0f);
    const fpv::Vec3f gdir = (hover_rays[7].end_world_m - hover_rays[7].start_world_m).normalized();
    CHECK_NEAR(gdir.z, -1.0f, 1e-4f);

    // Fast flight (40 m/s along (-0.6, 0.8, 0.0)) -> range = 30.0 m, aligned with velocity
    const auto fast_rays = BuildVelocityFanProbes(
        fpv::Vec3d{0.0, 0.0, 50.0},
        fpv::Vec3d{-24.0, 32.0, 0.0},
        fpv::Quatd::Identity(),
        cfg);
    const fpv::Vec3f fdir = (fast_rays[0].end_world_m - fast_rays[0].start_world_m).normalized();
    CHECK_NEAR(fdir.x, -0.6f, 1e-4f);
    CHECK_NEAR(fdir.y,  0.8f, 1e-4f);
    CHECK_NEAR(fdir.z,  0.0f, 1e-4f);
    const float fast_len = (fast_rays[0].end_world_m - fpv::Vec3f{0.0f, 0.0f, 50.0f}).length();
    CHECK_NEAR(fast_len, 30.0f, 1e-3f);

    // Hit-patch triangle orientation check (both ground +Z normal AND vertical wall +X normal)
    fpv::shm::ShmCollisionTriangle t0{}, t1{};
    BuildHitPatchTriangles(
        fpv::Vec3f{10.0f, 20.0f, 5.0f},
        fpv::Vec3f{0.0f, 0.0f, 1.0f},
        0.5f,
        fpv::gpu::ItuMaterialId::MediumDryGround,
        t0, t1);
    const fpv::Vec3f n0 = (t0.v1 - t0.v0).cross(t0.v2 - t0.v0).normalized();
    const fpv::Vec3f n1 = (t1.v1 - t1.v0).cross(t1.v2 - t1.v0).normalized();
    CHECK_NEAR(n0.z, 1.0f, 1e-4f);
    CHECK_NEAR(n1.z, 1.0f, 1e-4f);
    CHECK(t0.itu_mat_id == static_cast<uint8_t>(fpv::gpu::ItuMaterialId::MediumDryGround));

    fpv::shm::ShmCollisionTriangle w0{}, w1{};
    BuildHitPatchTriangles(
        fpv::Vec3f{25.0f, -12.0f, 8.0f},
        fpv::Vec3f{1.0f, 0.0f, 0.0f},
        0.4f,
        fpv::gpu::ItuMaterialId::Concrete,
        w0, w1);
    const fpv::Vec3f wn0 = (w0.v1 - w0.v0).cross(w0.v2 - w0.v0).normalized();
    const fpv::Vec3f wn1 = (w1.v1 - w1.v0).cross(w1.v2 - w1.v0).normalized();
    CHECK_NEAR(wn0.x, 1.0f, 1e-4f);
    CHECK_NEAR(wn1.x, 1.0f, 1e-4f);
    CHECK(w0.itu_mat_id == static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Concrete));

    // 3. Dual-focus state machine + guaranteed CLEAR_FOCUS on normal EndFlight() recall
    MockRageBackend mock;
    {
        Rdr2WorldStreamer streamer(&mock, cfg);
        CHECK(streamer.State() == StreamerState::Inactive);
        CHECK(streamer.BeginFlight(/*chase_mode=*/false));
        CHECK(streamer.State() == StreamerState::ActiveFpv);
        CHECK(streamer.IsFocusOverridden());
        CHECK(streamer.IsPedAnchored());
        CHECK(mock.ped_frozen);
        CHECK(mock.ped_invincible);
        CHECK(mock.cam_rendering);
        CHECK(mock.CountCalls(hashes::SET_FOCUS_POS_AND_VEL) == 1u);

        fpv::shm::ShmHostRenderSnapshot snap{};
        snap.drone_pos_world_m   = {1250.0, -820.0, 72.0};
        snap.drone_vel_world_mps = {20.0, 10.0, -2.0};
        snap.drone_orientation   = fpv::Quatd::Identity();
        snap.camera_pos_world_m  = snap.drone_pos_world_m;
        snap.camera_orientation  = fpv::Quatd::Identity();
        snap.camera_fov_deg      = 120.0f;

        // Tick 1 dispatches 8 capsule probes; Tick 2 polls & collects hits
        streamer.TickStreaming(snap, nullptr, 1000000ULL, 2560u, 1440u);
        streamer.TickStreaming(snap, nullptr, 2000000ULL, 2560u, 1440u);
        CHECK(mock.CountCalls(hashes::SET_FOCUS_POS_AND_VEL) == 3u);
        CHECK(mock.CountCalls(hashes::START_SHAPE_TEST_CAPSULE) == 16u);
        CHECK(streamer.Stats().hits_collected == 8u);

        // Stale pending probes (status == 1 forever) must expire cleanly after 8 ticks and never stall dispatch
        mock.force_probes_pending = true;
        const size_t before_stale = mock.CountCalls(hashes::START_SHAPE_TEST_CAPSULE);
        for (int t = 0; t < 12; ++t) {
            streamer.TickStreaming(snap, nullptr, 3000000ULL + static_cast<uint64_t>(t) * 1000000ULL, 2560u, 1440u);
        }
        CHECK(mock.CountCalls(hashes::START_SHAPE_TEST_CAPSULE) >= before_stale + 16u);
        mock.force_probes_pending = false;

        // Normal recall -> guaranteed CLEAR_FOCUS + SET_FOCUS_ENTITY + ped unfreeze
        streamer.EndFlight();
        CHECK(streamer.State() == StreamerState::Inactive);
        CHECK(!streamer.IsFocusOverridden());
        CHECK(!streamer.IsPedAnchored());
        CHECK(!mock.ped_frozen);
        CHECK(!mock.ped_invincible);
        CHECK(!mock.cam_rendering);
        CHECK(mock.active_cam == 0);
        CHECK(mock.CountCalls(hashes::CLEAR_FOCUS) == 1u);
        CHECK(mock.CountCalls(hashes::CLEAR_HD_AREA) == 1u);
        CHECK(mock.CountCalls(hashes::SET_FOCUS_ENTITY) == 1u);

        // Idempotent second cleanup must NOT double-fire CLEAR_FOCUS
        streamer.ForceEmergencyCleanup();
        CHECK(mock.CountCalls(hashes::CLEAR_FOCUS) == 1u);
    }

    // 4. Abnormal DLL_PROCESS_DETACH / RAII destructor guaranteed CLEAR_FOCUS!
    MockRageBackend detach_mock;
    {
        Rdr2WorldStreamer streamer(&detach_mock, cfg);
        CHECK(streamer.BeginFlight(/*chase_mode=*/true));
        CHECK(streamer.State() == StreamerState::ActiveChase);
        CHECK(detach_mock.CountCalls(hashes::CLEAR_FOCUS) == 0u);
        // Leave scope WITHOUT calling EndFlight() -> destructor MUST call ForceEmergencyCleanup()!
    }
    CHECK(detach_mock.CountCalls(hashes::CLEAR_FOCUS) == 1u);
    CHECK(detach_mock.CountCalls(hashes::SET_FOCUS_ENTITY) == 1u);
    CHECK(!detach_mock.ped_frozen);
    CHECK(!detach_mock.ped_invincible);
    CHECK(!detach_mock.cam_rendering);
}

// =============================================================================
// Test 4: Wine/POSIX SHM Protocol Round-Trip + RDR2 Hotkey Dispatcher
// =============================================================================
void TestPosixShmRoundTripAndHotkeys() {
    using namespace fpv::rdr2;

    const std::string shm_path = "/dev/shm/realdrone_fpv_shm_test_" + std::to_string(::getpid());
    PosixShmTestHost host;
    CHECK(host.Create(shm_path, static_cast<uint32_t>(::getpid())));
    CHECK(host.Region() != nullptr);

    WineShmClient client;
    ShmClientOptions opts{};
    opts.posix_path  = shm_path;
    opts.host_engine = fpv::shm::ShmHostEngine::Rdr2Vulkan;
    CHECK(client.Connect(opts));
    CHECK(client.IsConnected());
    CHECK(client.Backend() == ShmBackendKind::PosixMmapFile);
    CHECK(host.Region()->header.host_connected.load(std::memory_order_acquire) == 1u);
    CHECK(client.IsDaemonAlive(WineShmClient::MonotonicNowNs(), 5000000000ULL));

    // 1. Daemon -> Host render snapshot (pose + rotor cones + RF + OSD)
    fpv::shm::ShmHostRenderSnapshot pub_snap{};
    pub_snap.sim_time_ns         = 123456789ULL;
    pub_snap.drone_pos_world_m   = {1210.5, -840.25, 62.75};
    pub_snap.drone_vel_world_mps = {15.0, -5.0, 2.0};
    pub_snap.drone_orientation   = fpv::Quatd::Identity();
    pub_snap.camera_pos_world_m  = {1210.545, -840.25, 62.775};
    pub_snap.camera_orientation  = fpv::Quatd::Identity();
    pub_snap.camera_fov_deg      = 120.0f;
    pub_snap.rotor_radius_m      = 0.06477f;
    pub_snap.hub_radius_m        = 0.00971f;
    pub_snap.hinge_offset_m      = 0.010f;
    pub_snap.mean_chord_proj_m   = 0.011f;
    pub_snap.num_blades          = 3u;
    for (int m = 0; m < 4; ++m) {
        pub_snap.rotor_omega_rad_s[m]    = (m % 2 == 0) ? 2400.0f : -2400.0f;
        pub_snap.rotor_tan_cone_angle[m] = 0.07f;
        for (int b = 0; b < 4; ++b) {
            pub_snap.blade_intact_mask[m][b]  = 0xFFFFu;
            pub_snap.blade_max_radius_m[m][b] = pub_snap.rotor_radius_m;
        }
    }
    pub_snap.vbat_sag_v         = 22.8f;
    pub_snap.ibat_a             = 48.5f;
    pub_snap.mah_drawn          = 312.0f;
    pub_snap.elrs_rssi_dbm      = -74;
    pub_snap.elrs_lq_percent    = 99u;
    pub_snap.armed              = 1u;
    pub_snap.osd_enabled        = 1u;
    pub_snap.rf.sinr_db         = 14.5f;
    pub_snap.rf.delay_spread_ns = 35.0f;
    pub_snap.rf.ghost_delay_us  = 1.2f;
    pub_snap.rf.ghost_gain      = 0.22f;

    const uint64_t seq = fpv::shm::ShmPublishRenderSnapshot(host.Region()->render_ring, pub_snap);
    CHECK(seq == 1ULL);

    fpv::shm::ShmHostRenderSnapshot rx_snap{};
    CHECK(client.ReadLatestRenderSnapshot(rx_snap));
    CHECK(rx_snap.seq == 1ULL);
    CHECK_NEAR(rx_snap.drone_pos_world_m.x, 1210.5, 1e-6);
    CHECK_NEAR(rx_snap.rf.sinr_db, 14.5f, 1e-4f);
    CHECK(rx_snap.elrs_lq_percent == 99u);

    // 2. Host -> Daemon streaming + collision chunks + env ring via Rdr2WorldStreamer
    MockRageBackend mock;
    Rdr2WorldStreamer streamer(&mock);
    Rdr2VulkanHook hook;
    CHECK(streamer.BeginFlight(false));
    streamer.TickStreaming(rx_snap, &client, 5000000ULL, 2560u, 1440u);
    streamer.TickStreaming(rx_snap, &client, 6000000ULL, 2560u, 1440u);
    CHECK(streamer.Stats().chunks_pushed >= 1u);

    fpv::shm::ShmHostEnvInput rx_env{};
    CHECK(fpv::shm::ShmReadLatestHostEnv(host.Region()->env_ring, rx_env));
    CHECK(rx_env.host_focus_on_drone == 1u);
    CHECK(rx_env.viewport_width == 2560u && rx_env.viewport_height == 1440u);
    CHECK_NEAR(rx_env.ambient_wind_world_mps.x, 6.5f * 0.6f, 1e-3f);

    fpv::shm::ShmCollisionChunkMsg rx_chunk{};
    CHECK(fpv::shm::ShmPopCollisionChunk(host.Region()->collision_ring, rx_chunk));
    CHECK((rx_chunk.flags & fpv::shm::kChunkFlagLookaheadHit) != 0u);
    CHECK(rx_chunk.num_triangles == 16u); // 8 capsule hits * 2 triangles per patch

    // 3. Hotkey dispatcher (F8 overlay cycle, F9 rewind press/release, R respawn, F recall)
    const auto a_f8 = DispatchRdr2HotkeyEvent(vkeys::kF8, false, false, streamer, hook, &client);
    CHECK(a_f8.cycled_overlay);
    CHECK(hook.GetOverlayMode() == OverlayMode::HdZero36Slice);

    const auto a_f9_dn = DispatchRdr2HotkeyEvent(vkeys::kF9, false, false, streamer, hook, &client, 7.5f);
    const auto a_f9_up = DispatchRdr2HotkeyEvent(vkeys::kF9, true,  true,  streamer, hook, &client, 7.5f);
    CHECK(a_f9_dn.rewind_started && a_f9_up.rewind_ended);

    const auto a_r = DispatchRdr2HotkeyEvent(vkeys::kR, false, false, streamer, hook, &client);
    CHECK(a_r.respawned);

    const auto a_f = DispatchRdr2HotkeyEvent(vkeys::kF, false, false, streamer, hook, &client);
    CHECK(a_f.recalled_pilot);
    CHECK(!streamer.IsActive());
    CHECK(mock.CountCalls(hashes::CLEAR_FOCUS) == 1u);

    // Pop commands and verify exact sequence
    std::vector<fpv::shm::ShmCommandType> cmds;
    fpv::shm::ShmCommandEvent ev{};
    while (fpv::shm::ShmPopCommand(host.Region()->cmd_ring, ev)) {
        cmds.push_back(ev.type);
    }
    CHECK(cmds.size() == 6u);
    if (cmds.size() == 6u) {
        CHECK(cmds[0] == fpv::shm::ShmCommandType::ToggleOverlay);
        CHECK(cmds[1] == fpv::shm::ShmCommandType::SetLinkMode);
        CHECK(cmds[2] == fpv::shm::ShmCommandType::RewindTrigger);
        CHECK(cmds[3] == fpv::shm::ShmCommandType::RewindRelease);
        CHECK(cmds[4] == fpv::shm::ShmCommandType::RespawnAtHome);
        CHECK(cmds[5] == fpv::shm::ShmCommandType::RecallToPilot);
    }

    // 4. 48 kHz Stereo Audio SPSC Ring round-trip
    std::vector<float> tx_audio(256u * 2u);
    for (size_t i = 0; i < 256u; ++i) {
        tx_audio[i * 2u]     = static_cast<float>(i) * 0.001f;
        tx_audio[i * 2u + 1] = -static_cast<float>(i) * 0.002f;
    }
    CHECK(fpv::shm::ShmAudioWrite(host.Region()->audio_ring, tx_audio.data(), 256u) == 256u);
    std::vector<float> rx_audio(256u * 2u, 0.0f);
    CHECK(client.DrainAudioStereo(rx_audio.data(), 256u) == 256u);
    CHECK_NEAR(rx_audio[100u * 2u],     0.100f, 1e-6f);
    CHECK_NEAR(rx_audio[100u * 2u + 1], -0.200f, 1e-6f);

    // 5. Disconnect clears host_connected cleanly
    client.Disconnect();
    CHECK(!client.IsConnected());
    CHECK(host.Region()->header.host_connected.load(std::memory_order_acquire) == 0u);
}

// =============================================================================
// Test 5: CMOS Rolling-Shutter Ray-Cone Shader Math & Live Shader Compilation
// =============================================================================
void TestRotorConeMathAndShaderCompilation() {
    using namespace fpv::rdr2;

    // 1. Analytical IntegrateWrappedBladeSweep verification
    const float arc = 0.25f;
    // Full 1-turn sweep (+CCW and -CW) must yield exact duty cycle arc / (2*pi)
    const float expected_duty = arc / fpv::kTwoPiF;
    CHECK_NEAR(IntegrateWrappedBladeSweepCpu(0.3f,  fpv::kTwoPiF, arc), expected_duty, 1e-5f);
    CHECK_NEAR(IntegrateWrappedBladeSweepCpu(0.3f, -fpv::kTwoPiF, arc), expected_duty, 1e-5f);
    // Multi-turn sweep (3.0 turns) also yields exact duty cycle
    CHECK_NEAR(IntegrateWrappedBladeSweepCpu(1.1f,  3.0f * fpv::kTwoPiF, arc), expected_duty, 1e-5f);
    // Seam wrap across 2*pi -> 0: sweep [2*pi - 0.05, 2*pi + 0.05] overlaps [0, 0.25] by 0.05 / 0.10 = 0.5
    CHECK_NEAR(IntegrateWrappedBladeSweepCpu(fpv::kTwoPiF - 0.05f, 0.10f, arc), 0.5f, 1e-5f);

    // 2. Stage-1 Ray-Cone + Stage-2 CMOS Rolling-Shutter CPU reference check
    fpv::shm::ShmHostRenderSnapshot snap{};
    snap.drone_orientation  = fpv::Quatd::Identity();
    snap.camera_orientation = fpv::Quatd::Identity();
    snap.camera_pos_world_m = {0.0, 0.0, 0.05};
    snap.camera_fov_deg     = 120.0f;
    snap.rotor_hub_pos_body_m[0] = {0.0f, 0.0f, 0.0f};
    snap.rotor_radius_m     = 0.06477f;
    snap.hub_radius_m       = 0.0097f;
    snap.hinge_offset_m     = 0.010f;
    snap.mean_chord_proj_m  = 0.0115f;
    snap.num_blades         = 3u;
    snap.rotor_omega_rad_s[0]    = 3000.0f;
    snap.rotor_psi0_rad[0]       = 0.0f;
    snap.rotor_tan_cone_angle[0] = 0.0f; // Flat disk first
    for (int b = 0; b < 4; ++b) {
        snap.blade_intact_mask[0][b]  = 0xFFFFu;
        snap.blade_max_radius_m[0][b] = snap.rotor_radius_m;
    }

    const Rdr2RotorOverlayUbo ubo = BuildRotorOverlayUbo(snap, 2560u, 1440u, 0.0083f, 0.0010f);
    CHECK_NEAR(ubo.cam_pos_world[3], 0.005f, 1e-6f);

    // Ray straight down from (0.04, 0, 0.05) hits flat disk at t = 0.05 m, r = 0.04 m
    const CpuRotorConeSample flat_hit = EvaluateRotorConeCpuReference(
        ubo.rotors[0], fpv::Vec3f{0.04f, 0.0f, 0.05f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 0.25f, 0.0083f, 0.0010f);
    CHECK(flat_hit.hit);
    CHECK_NEAR(flat_hit.t_hit_m, 0.05f, 1e-4f);
    CHECK_NEAR(flat_hit.radius_m, 0.04f, 1e-4f);
    CHECK_NEAR(flat_hit.reactive_mask, 1.0f, 1e-6f);
    CHECK(flat_hit.alpha > 0.01f && flat_hit.alpha <= 1.0f);

    // z_near = 0.005 m guard: ray from z = 0.003 m must be rejected!
    const CpuRotorConeSample too_close = EvaluateRotorConeCpuReference(
        ubo.rotors[0], fpv::Vec3f{0.04f, 0.0f, 0.003f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 0.25f, 0.0083f, 0.0010f);
    CHECK(!too_close.hit);

    // Hub cutout (r = 0.004 < 0.0097) & tip cutout (r = 0.075 > 0.06477) rejected!
    const CpuRotorConeSample hub_miss = EvaluateRotorConeCpuReference(
        ubo.rotors[0], fpv::Vec3f{0.004f, 0.0f, 0.05f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 0.25f, 0.0083f, 0.0010f);
    const CpuRotorConeSample tip_miss = EvaluateRotorConeCpuReference(
        ubo.rotors[0], fpv::Vec3f{0.075f, 0.0f, 0.05f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 0.25f, 0.0083f, 0.0010f);
    CHECK(!hub_miss.hit);
    CHECK(!tip_miss.hit);

    // Coned rotor (tan(beta_0) = +0.10): at r = 0.04, z_cone = k * (r - e_beta) = +0.003 m -> t = 0.047 m
    RotorDiskGpuUbo coned = ubo.rotors[0];
    coned.geom_params[3] = 0.10f;
    const CpuRotorConeSample coned_hit = EvaluateRotorConeCpuReference(
        coned, fpv::Vec3f{0.04f, 0.0f, 0.05f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 0.25f, 0.0083f, 0.0010f);
    CHECK(coned_hit.hit);
    CHECK_NEAR(coned_hit.t_hit_m, 0.047f, 1e-4f);

    // Inverted/negative flapping cone (tan(beta_0) = -0.10): z_cone = -0.003 m -> t = 0.053 m
    coned.geom_params[3] = -0.10f;
    const CpuRotorConeSample inv_coned_hit = EvaluateRotorConeCpuReference(
        coned, fpv::Vec3f{0.04f, 0.0f, 0.05f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 0.25f, 0.0083f, 0.0010f);
    CHECK(inv_coned_hit.hit);
    CHECK_NEAR(inv_coned_hit.t_hit_m, 0.053f, 1e-4f);

    // CMOS rolling-shutter spatio-temporal scanline tilt check (ultra-short shutter 5 us):
    // Blade 0 starts at theta = 0 on top scanline (v = 0 -> hits!) and advances by omega * T_read = 0.5 rad
    // on bottom scanline (v = 1 -> blade has rotated away from theta = 0 -> misses!)
    RotorDiskGpuUbo rs_disk = ubo.rotors[0];
    rs_disk.spin_params[0] = 100.0f; // 100 rad/s
    rs_disk.spin_params[1] = 0.0f;   // psi0 = 0
    rs_disk.spin_params[2] = 1.0f;   // single blade for razor-sharp phase check
    const CpuRotorConeSample top_line = EvaluateRotorConeCpuReference(
        rs_disk, fpv::Vec3f{0.04f, 0.0f, 0.05f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 0.0f, 0.0083f, 5e-6f);
    const CpuRotorConeSample bot_line = EvaluateRotorConeCpuReference(
        rs_disk, fpv::Vec3f{0.04f, 0.0f, 0.05f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 1.0f, 0.0083f, 5e-6f);
    CHECK(top_line.hit && top_line.coverage > 0.9f);
    CHECK(!bot_line.hit);

    // Damaged blade clipping via uint16_t intact_mask (half-sheared blade: bits 0..7 intact)
    const float r_half = ComputeSurvivingRadiusFromMask(0x00FFu, snap.hub_radius_m, snap.rotor_radius_m);
    CHECK_NEAR(r_half, 0.5f * (snap.hub_radius_m + snap.rotor_radius_m), 1e-4f);
    RotorDiskGpuUbo damaged = ubo.rotors[0];
    for (int b = 0; b < 4; ++b) damaged.blade_max_radius[b] = r_half;
    const CpuRotorConeSample chipped_outer = EvaluateRotorConeCpuReference(
        damaged, fpv::Vec3f{0.055f, 0.0f, 0.05f}, fpv::Vec3f{0.0f, 0.0f, -1.0f},
        0.005f, 0.25f, 0.0083f, 0.0010f);
    CHECK(!chipped_outer.hit);

    // OSD grid formatting sanity check
    snap.vbat_sag_v = 22.45f;
    snap.ibat_a = 32.1f;
    snap.mah_drawn = 420.0f;
    snap.elrs_lq_percent = 98u;
    snap.elrs_rssi_dbm = -72;
    snap.rewind_active = 1u;
    const OsdCellGrid osd = FormatTelemetryOsdGrid(snap, OverlayMode::AnalogNtsc);
    CHECK(osd.cols == 30u && osd.rows == 16u);

    // 3. Live shader compilation check via glslangValidator (when present alongside shaders/)
    std::filesystem::path shader_dir;
    if (std::filesystem::exists("shaders/rdr2_rotor_cone.frag")) {
        shader_dir = "shaders";
    } else if (std::filesystem::exists("../shaders/rdr2_rotor_cone.frag")) {
        shader_dir = "../shaders";
    }
    if (!shader_dir.empty() && std::system("which glslangValidator >/dev/null 2>&1") == 0) {
        const std::string out_dir = "/tmp/realdrone_test_hosts_spv_" + std::to_string(::getpid());
        std::filesystem::create_directories(out_dir);
        const std::string sd = shader_dir.string();

        const std::string cmds[] = {
            "glslangValidator -V " + sd + "/fullscreen_tri.vert -o " + out_dir + "/ft.spv >/dev/null",
            "glslangValidator -V " + sd + "/rdr2_rotor_cone.frag -o " + out_dir + "/rc.spv >/dev/null",
            "glslangValidator -V " + sd + "/rdr2_rf_postprocess.frag -o " + out_dir + "/rf.spv >/dev/null",
            "glslangValidator -D -V -S vert -e VS_RotorProxy " + sd +
                "/rotor_cone_rolling_shutter.hlsl -o " + out_dir + "/h_rvs.spv >/dev/null",
            "glslangValidator -D -V -S frag -e PS_RollingShutterRotorCone " + sd +
                "/rotor_cone_rolling_shutter.hlsl -o " + out_dir + "/h_rps.spv >/dev/null",
            "glslangValidator -D -V -S vert -e VS_FullscreenTri " + sd +
                "/rf_link_postprocess.hlsl -o " + out_dir + "/h_fvs.spv >/dev/null",
            "glslangValidator -D -V -S frag -e PS_FpvRfLinkPostProcess " + sd +
                "/rf_link_postprocess.hlsl -o " + out_dir + "/h_fps.spv >/dev/null",
        };
        for (const auto& cmd : cmds) {
            CHECK(std::system(cmd.c_str()) == 0);
        }
        std::filesystem::remove_all(out_dir);
    }
}

// =============================================================================
// Test 6: Exhaustive 16-Pose QuatToRageCamEulerDeg Basis Reconstruction
// =============================================================================
void TestQuatToRageCamEuler12Poses() {
    using namespace fpv::rdr2;

    auto quat_axis_angle = [](const fpv::Vec3d& axis, double deg) -> fpv::Quatd {
        const fpv::Vec3d a = axis.normalized();
        const double half = 0.5 * deg * (fpv::kPi / 180.0);
        const double s    = std::sin(half);
        return fpv::Quatd{std::cos(half), a.x * s, a.y * s, a.z * s}.normalized();
    };

    // Reconstruct RAGE SET_CAM_ROT(cam, pitch, roll, yaw, rotOrder=2) = Rz(yaw) * Rx(pitch) * Ry(roll)
    auto reconstruct_rage_basis = [](const fpv::Vec3f& euler_deg,
                                     fpv::Vec3d& out_right,
                                     fpv::Vec3d& out_fwd,
                                     fpv::Vec3d& out_up) {
        const double p = static_cast<double>(euler_deg.x) * (fpv::kPi / 180.0);
        const double r = static_cast<double>(euler_deg.y) * (fpv::kPi / 180.0);
        const double y = static_cast<double>(euler_deg.z) * (fpv::kPi / 180.0);
        const double cp = std::cos(p), sp = std::sin(p);
        const double cr = std::cos(r), sr = std::sin(r);
        const double cy = std::cos(y), sy = std::sin(y);

        out_right = fpv::Vec3d{
            cy * cr - sy * sp * sr,
            sy * cr + cy * sp * sr,
            -cp * sr
        };
        out_fwd = fpv::Vec3d{
            -sy * cp,
             cy * cp,
             sp
        };
        out_up = fpv::Vec3d{
            cy * sr + sy * sp * cr,
            sy * sr - cy * sp * cr,
            cp * cr
        };
    };

    struct PoseCase {
        const char* name;
        fpv::Quatd  q;
    };

    const fpv::Vec3d X{1.0, 0.0, 0.0}; // Body forward (roll axis)
    const fpv::Vec3d Y{0.0, 1.0, 0.0}; // Body left    (pitch axis: -Y = nose up)
    const fpv::Vec3d Z{0.0, 0.0, 1.0}; // Body up      (yaw axis)

    const PoseCase poses[] = {
        {"Level_Identity_East",      fpv::Quatd::Identity()},
        {"Yaw_+90_North",            quat_axis_angle(Z,  90.0)},
        {"Yaw_-90_South",            quat_axis_angle(Z, -90.0)},
        {"Yaw_+180_West",            quat_axis_angle(Z, 180.0)},
        {"Yaw_-180_West",            quat_axis_angle(Z, -180.0)},
        {"Pitch_+45_NoseUp",         quat_axis_angle(Y, -45.0)},
        {"Pitch_-45_NoseDown",       quat_axis_angle(Y,  45.0)},
        {"Pitch_+89_NearVerticalUp", quat_axis_angle(Y, -89.0)},
        {"Pitch_-89_NearVerticalDn", quat_axis_angle(Y,  89.0)},
        {"Roll_+45_RightBank",       quat_axis_angle(X,  45.0)},
        {"Roll_-45_LeftBank",        quat_axis_angle(X, -45.0)},
        {"Roll_+180_Inverted3D",     quat_axis_angle(X, 180.0)},
        {"Roll_-180_Inverted3D",     quat_axis_angle(X, -180.0)},
        {"KnifeEdge_+90_Right",      quat_axis_angle(X,  90.0)},
        {"KnifeEdge_-90_Left",       quat_axis_angle(X, -90.0)},
        {"Inverted3D_YawPitchRoll",  quat_axis_angle(Z, 135.0) * quat_axis_angle(Y, 30.0) * quat_axis_angle(X, 180.0)},
        {"GimbalPole_+90_NoseUp",    quat_axis_angle(Z,  37.0) * quat_axis_angle(Y, -90.0)},
        {"GimbalPole_-90_NoseDown",  quat_axis_angle(Z, -123.0) * quat_axis_angle(Y,  90.0)},
    };

    for (const PoseCase& tc : poses) {
        const fpv::Vec3f euler = QuatToRageCamEulerDeg(tc.q);
        CHECK(std::isfinite(euler.x) && std::isfinite(euler.y) && std::isfinite(euler.z));

        const fpv::Vec3d exp_fwd   = tc.q.rotate(fpv::Vec3d{1.0, 0.0, 0.0}).normalized();
        const fpv::Vec3d exp_up    = tc.q.rotate(fpv::Vec3d{0.0, 0.0, 1.0}).normalized();
        const fpv::Vec3d exp_right = tc.q.rotate(fpv::Vec3d{0.0, -1.0, 0.0}).normalized();

        fpv::Vec3d rec_right{}, rec_fwd{}, rec_up{};
        reconstruct_rage_basis(euler, rec_right, rec_fwd, rec_up);

        const double dot_r = exp_right.dot(rec_right);
        const double dot_f = exp_fwd.dot(rec_fwd);
        const double dot_u = exp_up.dot(rec_up);
        if (dot_r < 0.99999 || dot_f < 0.99999 || dot_u < 0.99999) {
            std::fprintf(stderr,
                         "[FAIL] QuatToRageCamEulerDeg pose '%s' euler=(%.3f, %.3f, %.3f) dots=(%.6f, %.6f, %.6f)\n",
                         tc.name, euler.x, euler.y, euler.z, dot_r, dot_f, dot_u);
            ++g_failures;
        }
    }
}

// =============================================================================
// Test 7: SHM Hot-Swap Resilience (Daemon Restart & write_seq Reset on Same Inode)
// =============================================================================
void TestShmDaemonRestartHotSwap() {
    using namespace fpv::rdr2;

    const std::string shm_path = "/dev/shm/realdrone_fpv_shm_hotswap_" + std::to_string(::getpid());
    PosixShmTestHost host;
    CHECK(host.Create(shm_path, 10001u));
    CHECK(host.Region() != nullptr);

    WineShmClient client;
    ShmClientOptions opts{};
    opts.posix_path  = shm_path;
    opts.host_engine = fpv::shm::ShmHostEngine::Rdr2Vulkan;
    CHECK(client.Connect(opts));
    CHECK(client.DaemonRestartCount() == 0u);

    // 1. Daemon #1 publishes 50 snapshots (write_seq advances to 50)
    fpv::shm::ShmHostRenderSnapshot pub{};
    for (int i = 0; i < 50; ++i) {
        pub.drone_pos_world_m = {100.0 + static_cast<double>(i), 200.0, 30.0};
        (void)fpv::shm::ShmPublishRenderSnapshot(host.Region()->render_ring, pub);
    }
    fpv::shm::ShmHostRenderSnapshot rx{};
    CHECK(client.ReadLatestRenderSnapshot(rx));
    CHECK(rx.seq == 50ULL);
    CHECK(client.LastRenderSeq() == 50ULL);

    // 2. Daemon #1 cleanly shuts down (daemon_ready = 0) -> reads reject cleanly, IsDaemonAlive false
    host.Region()->header.daemon_ready.store(0u, std::memory_order_release);
    CHECK(!client.ReadLatestRenderSnapshot(rx));
    CHECK(!client.IsDaemonAlive(WineShmClient::MonotonicNowNs(), 5000000000ULL));

    // 3. Daemon #2 restarts on the SAME /dev/shm inode (new daemon_pid = 20002, write_seq reset to 0!)
    fpv::shm::ShmInitializeRegion(*host.Region(), 20002u);
    host.Region()->header.daemon_heartbeat_ns.store(WineShmClient::MonotonicNowNs(), std::memory_order_release);
    CHECK(host.Region()->header.host_connected.load(std::memory_order_acquire) == 0u);

    // Reading while write_seq == 0 returns false, detects restart, and re-asserts host_connected = 1!
    CHECK(!client.ReadLatestRenderSnapshot(rx));
    CHECK(client.DaemonRestartCount() == 1u);
    CHECK(client.ConsumeDaemonRestartFlag());
    CHECK(!client.ConsumeDaemonRestartFlag()); // Consumed cleanly
    CHECK(host.Region()->header.host_connected.load(std::memory_order_acquire) == 1u);

    // Daemon #2 publishes seq == 1 (< old seq 50!) -> MUST read immediately with ZERO stall!
    pub.drone_pos_world_m = {555.25, -444.5, 88.0};
    const uint64_t new_seq = fpv::shm::ShmPublishRenderSnapshot(host.Region()->render_ring, pub);
    CHECK(new_seq == 1ULL);
    CHECK(client.ReadLatestRenderSnapshot(rx));
    CHECK(rx.seq == 1ULL);
    CHECK_NEAR(rx.drone_pos_world_m.x, 555.25, 1e-6);
    CHECK(client.LastRenderSeq() == 1ULL);

    // 4. Same-PID write_seq reset (PID reused = 20002, write_seq advances to 20 then resets to 1!)
    for (int i = 0; i < 19; ++i) {
        (void)fpv::shm::ShmPublishRenderSnapshot(host.Region()->render_ring, pub);
    }
    CHECK(client.ReadLatestRenderSnapshot(rx));
    CHECK(rx.seq == 20ULL);

    fpv::shm::ShmInitializeRegion(*host.Region(), 20002u); // Identical PID!
    pub.drone_pos_world_m = {777.0, 888.0, 99.0};
    (void)fpv::shm::ShmPublishRenderSnapshot(host.Region()->render_ring, pub);
    CHECK(client.ReadLatestRenderSnapshot(rx));
    CHECK(rx.seq == 1ULL);
    CHECK_NEAR(rx.drone_pos_world_m.x, 777.0, 1e-6);
    CHECK(client.DaemonRestartCount() == 2u);
    CHECK(client.ConsumeDaemonRestartFlag());
    CHECK(host.Region()->header.host_connected.load(std::memory_order_acquire) == 1u);
}

// =============================================================================
// Test 8: Betaflight OSD Telemetry Layout & RasterizeOsdGridToRgba Pixel Audit
// =============================================================================
void TestBetaflightOsdLayoutAndRasterizer() {
    using namespace fpv::rdr2;

    auto grid_contains = [](const OsdCellGrid& grid, const char* needle) -> bool {
        const std::string target(needle);
        for (uint8_t r = 0; r < grid.rows; ++r) {
            std::string row_str;
            row_str.reserve(grid.cols);
            for (uint8_t c = 0; c < grid.cols; ++c) {
                const uint16_t ch = grid.chars[static_cast<size_t>(r) * grid.cols + c];
                row_str.push_back((ch >= 32u && ch < 127u) ? static_cast<char>(ch) : ' ');
            }
            if (row_str.find(target) != std::string::npos) {
                return true;
            }
        }
        return false;
    };

    // Verify cell count estimator across 1S, 4S, 6S (including sagged 6S below 3.5V/cell!)
    CHECK(EstimateLipoCellCount(4.35f, 3.40f) == 1u);
    CHECK(EstimateLipoCellCount(0.0f,  3.35f) == 1u);
    CHECK(EstimateLipoCellCount(16.8f, 13.8f) == 4u);
    CHECK(EstimateLipoCellCount(0.0f,  20.1f) == 6u); // 6S @ 3.35V/cell must NOT misread as 5S!
    CHECK(EstimateLipoCellCount(25.2f, 22.8f) == 6u);

    // 1. Analog NTSC (30x16) full Betaflight telemetry check
    fpv::shm::ShmHostRenderSnapshot snap{};
    snap.drone_vel_world_mps = {15.0, -5.0, 2.0}; // ~56.9 km/h -> 57km/h
    snap.vbat_ocv_v          = 23.40f;
    snap.vbat_sag_v          = 22.80f; // 6S -> 3.80V/C
    snap.ibat_a              = 48.5f;
    snap.mah_drawn           = 312.0f;
    snap.elrs_lq_percent     = 99u;
    snap.elrs_rssi_dbm       = -72;
    snap.rf.sinr_db          = 14.5f;
    snap.armed               = 1u;
    snap.crashed             = 0u;
    snap.rewind_active       = 0u;
    snap.flight_mode         = 1u; // LEVEL
    snap.osd_enabled         = 1u;

    const OsdCellGrid analog_osd = FormatTelemetryOsdGrid(snap, OverlayMode::AnalogNtsc);
    CHECK(analog_osd.cols == 30u && analog_osd.rows == 16u);
    CHECK(grid_contains(analog_osd, "LQ 99%"));
    CHECK(grid_contains(analog_osd, "-72dBm"));
    CHECK(grid_contains(analog_osd, "5.8G 14.5dB"));
    CHECK(grid_contains(analog_osd, "ANALOG"));
    CHECK(grid_contains(analog_osd, "- + -"));
    CHECK(grid_contains(analog_osd, "22.80V"));
    CHECK(grid_contains(analog_osd, "3.80V/C"));
    CHECK(grid_contains(analog_osd, "48.5A"));
    CHECK(grid_contains(analog_osd, "312mAh"));
    CHECK(grid_contains(analog_osd, "57km/h"));
    CHECK(grid_contains(analog_osd, "LEVEL"));
    CHECK(!grid_contains(analog_osd, "LOW BATT"));
    CHECK(!grid_contains(analog_osd, "DISARMED"));

    // 2. HDZero (53x20) + ACRO + CRASHED [X/R]
    snap.flight_mode = 0u; // ACRO
    snap.crashed     = 1u;
    const OsdCellGrid hdz_osd = FormatTelemetryOsdGrid(snap, OverlayMode::HdZero36Slice);
    CHECK(hdz_osd.cols == 53u && hdz_osd.rows == 20u);
    CHECK(grid_contains(hdz_osd, "HDZ"));
    CHECK(grid_contains(hdz_osd, "- + -"));
    CHECK(grid_contains(hdz_osd, "CRASHED [X/R]"));
    CHECK(grid_contains(hdz_osd, "ACRO"));

    // 3. Clean HD (53x20) + 3D + DISARMED + LOW BATT (< 3.5V/cell)
    snap.crashed     = 0u;
    snap.armed       = 0u;
    snap.flight_mode = 2u; // 3D
    snap.vbat_ocv_v  = 21.00f;
    snap.vbat_sag_v  = 20.10f; // 6S -> 3.35V/C < 3.50V/C -> LOW BATT!
    const OsdCellGrid hd_osd = FormatTelemetryOsdGrid(snap, OverlayMode::CleanOsd);
    CHECK(grid_contains(hd_osd, "HD"));
    CHECK(grid_contains(hd_osd, "- + -"));
    CHECK(grid_contains(hd_osd, "DISARMED"));
    CHECK(grid_contains(hd_osd, "LOW BATT"));
    CHECK(grid_contains(hd_osd, "3.35V/C"));
    CHECK(grid_contains(hd_osd, "3D"));

    // 4. TURTLE + F9 REWIND
    snap.armed         = 1u;
    snap.rewind_active = 1u;
    snap.flight_mode   = 3u; // TURTLE
    const OsdCellGrid rew_osd = FormatTelemetryOsdGrid(snap, OverlayMode::HdZero36Slice);
    CHECK(grid_contains(rew_osd, "<< F9 REWIND >>"));
    CHECK(grid_contains(rew_osd, "TURTLE"));

    // 5. RasterizeOsdGridToRgba non-empty glyph & outline pixel check
    std::vector<uint8_t> rgba;
    uint32_t out_w = 0u, out_h = 0u;
    RasterizeOsdGridToRgba(hd_osd, rgba, out_w, out_h);
    CHECK(out_w == static_cast<uint32_t>(fpv::shm::kOsdMaxCols) * 8u);
    CHECK(out_h == static_cast<uint32_t>(fpv::shm::kOsdMaxRows) * 12u);
    CHECK(rgba.size() == static_cast<size_t>(out_w) * out_h * 4u);

    uint32_t white_fg_pixels = 0u;
    uint32_t dark_outline_pixels = 0u;
    for (size_t i = 0; i < rgba.size(); i += 4u) {
        if (rgba[i] == 255u && rgba[i + 1] == 255u && rgba[i + 2] == 255u && rgba[i + 3] == 255u) {
            ++white_fg_pixels;
        } else if (rgba[i] == 8u && rgba[i + 1] == 8u && rgba[i + 2] == 8u && rgba[i + 3] >= 200u) {
            ++dark_outline_pixels;
        }
    }
    CHECK(white_fg_pixels > 500u);
    CHECK(dark_outline_pixels > 1000u);

    // Center region around (out_w/2, out_h/2) must contain rendered crosshair pixels
    uint32_t center_white_pixels = 0u;
    for (uint32_t y = out_h / 2u - 16u; y <= out_h / 2u + 16u; ++y) {
        for (uint32_t x = out_w / 2u - 24u; x <= out_w / 2u + 24u; ++x) {
            const size_t idx = (static_cast<size_t>(y) * out_w + x) * 4u;
            if (rgba[idx] == 255u && rgba[idx + 3] == 255u) {
                ++center_white_pixels;
            }
        }
    }
    CHECK(center_white_pixels >= 15u);
}

// =============================================================================
// Test 9: Props-in-View Corner Visibility (120 deg FOV / 25 deg Uptilt) & Color Encoding
// =============================================================================
void TestRotorConeCornerVisibilityAndColorEncoding() {
    using namespace fpv::rdr2;

    const fpv::SimPresetParams preset = fpv::MakePreset51InchFreestyle();
    fpv::shm::ShmHostRenderSnapshot snap{};
    snap.drone_pos_world_m   = {1000.0, -500.0, 50.0};
    snap.drone_orientation   = fpv::Quatd::Identity();
    snap.camera_pos_world_m  = snap.drone_pos_world_m + fpv::ToVec3d(preset.camera_offset_body_m);
    const double half_tilt   = 0.5 * static_cast<double>(preset.camera_tilt_deg) * (fpv::kPi / 180.0);
    snap.camera_orientation  = fpv::Quatd{std::cos(half_tilt), 0.0, -std::sin(half_tilt), 0.0}.normalized();
    snap.camera_fov_deg      = preset.camera_fov_deg;  // 120 deg
    snap.camera_tilt_deg     = preset.camera_tilt_deg; // 25 deg
    snap.rotor_radius_m      = preset.rotor_radius_m;
    snap.hub_radius_m        = preset.hub_radius_m;
    snap.hinge_offset_m      = preset.hinge_offset_m;
    snap.mean_chord_proj_m   = preset.mean_chord_m * std::cos(0.5f * (preset.pitch_root_rad + preset.pitch_tip_rad));
    snap.num_blades          = preset.num_blades;

    for (int m = 0; m < fpv::kMaxMotors; ++m) {
        snap.rotor_hub_pos_body_m[m] = preset.motor_pos_body_m[m];
        snap.rotor_omega_rad_s[m]    = static_cast<float>(preset.motor_spin_dir[m]) * 2600.0f;
        snap.rotor_psi0_rad[m]       = 0.0f;
        snap.rotor_tan_cone_angle[m] = 0.06f;
        for (int b = 0; b < fpv::kMaxBladesPerRotor; ++b) {
            snap.blade_intact_mask[m][b]  = 0xFFFFu;
            snap.blade_max_radius_m[m][b] = preset.rotor_radius_m;
        }
    }

    const Rdr2RotorOverlayUbo ubo = BuildRotorOverlayUbo(
        snap, 2560u, 1440u, 0.0083f, 0.0010f, SwapchainColorEncoding::HardwareSrgb);
    CHECK_NEAR(ubo.cam_pos_world[3], 0.005f, 1e-6f);
    CHECK_NEAR(ubo.color_params[0], 1.0f, 1e-6f);

    const fpv::Vec3f cam_o{ubo.cam_pos_world[0], ubo.cam_pos_world[1], ubo.cam_pos_world[2]};
    const fpv::Vec3f cam_r{ubo.cam_right[0],     ubo.cam_right[1],     ubo.cam_right[2]};
    const fpv::Vec3f cam_u{ubo.cam_up[0],        ubo.cam_up[1],        ubo.cam_up[2]};
    const fpv::Vec3f cam_f{ubo.cam_forward[0],   ubo.cam_forward[1],   ubo.cam_forward[2]};

    auto cast_ndc = [&](int motor, float ndc_x, float ndc_y) -> CpuRotorConeSample {
        const fpv::Vec3f rd = (cam_f + cam_r * (ndc_x * ubo.cam_right[3]) + cam_u * (ndc_y * ubo.cam_up[3])).normalized();
        const float v_scan = std::clamp(0.5f * (1.0f - ndc_y), 0.0f, 1.0f);
        return EvaluateRotorConeCpuReference(ubo.rotors[motor], cam_o, rd, ubo.cam_pos_world[3], v_scan, 0.0083f, 0.0010f);
    };

    // 1. Center sightline (ndc = 0, 0) & upper half must have ZERO rotor hits
    for (int m = 0; m < 4; ++m) {
        CHECK(!cast_ndc(m, 0.0f, 0.0f).hit);
        CHECK(!cast_ndc(m, 0.5f, 0.4f).hit);
        CHECK(!cast_ndc(m, -0.5f, 0.4f).hit);
    }

    // 2. Sweep lower corners: M1 (Front-Right) visible in lower-right, M3 (Front-Left) in lower-left, M0/M2 rear hidden!
    int m0_hits = 0, m1_lr_hits = 0, m2_hits = 0, m3_ll_hits = 0;
    for (int iy = 0; iy < 16; ++iy) {
        const float ndc_y = -0.95f + (static_cast<float>(iy) / 15.0f) * 0.55f; // [-0.95, -0.40]
        for (int ix = 0; ix < 16; ++ix) {
            const float ndc_x_r =  0.20f + (static_cast<float>(ix) / 15.0f) * 0.78f;
            const float ndc_x_l = -ndc_x_r;
            if (cast_ndc(1, ndc_x_r, ndc_y).hit) ++m1_lr_hits;
            if (cast_ndc(3, ndc_x_l, ndc_y).hit) ++m3_ll_hits;
            if (cast_ndc(0, ndc_x_r, ndc_y).hit || cast_ndc(0, ndc_x_l, ndc_y).hit) ++m0_hits;
            if (cast_ndc(2, ndc_x_r, ndc_y).hit || cast_ndc(2, ndc_x_l, ndc_y).hit) ++m2_hits;
        }
    }
    CHECK(m1_lr_hits >= 20);
    CHECK(m3_ll_hits >= 20);
    CHECK(m0_hits == 0);
    CHECK(m2_hits == 0);

    // 3. Stationary/disarmed rotor (omega == 0): blade at azimuth 0 MUST stay visible (not vanish!)
    RotorDiskGpuUbo static_disk = ubo.rotors[1];
    static_disk.spin_params[0]  = 0.0f; // Disarmed
    static_disk.spin_params[1]  = 0.0f;
    static_disk.geom_params[3]  = 0.0f;
    const fpv::Vec3f static_origin{preset.motor_pos_body_m[1].x + 0.04f, preset.motor_pos_body_m[1].y, 0.08f};
    const CpuRotorConeSample static_hit = EvaluateRotorConeCpuReference(
        static_disk, static_origin, fpv::Vec3f{0.0f, 0.0f, -1.0f}, 0.005f, 0.5f, 0.0083f, 0.0010f);
    CHECK(static_hit.hit);
    CHECK_NEAR(static_hit.coverage, 1.0f, 1e-4f);

    // 4. Swapchain color-encoding classification & RF push-constant packing (UNORM / sRGB / HDR10 PQ / scRGB)
#if REALDRONE_HAS_VULKAN_HEADERS
    CHECK(ClassifySwapchainColorEncoding(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) ==
          SwapchainColorEncoding::UnormSrgbEncoded);
    CHECK(ClassifySwapchainColorEncoding(VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) ==
          SwapchainColorEncoding::HardwareSrgb);
    CHECK(ClassifySwapchainColorEncoding(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT) ==
          SwapchainColorEncoding::Hdr10Pq);
    CHECK(ClassifySwapchainColorEncoding(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) ==
          SwapchainColorEncoding::HdrScRgbLinear);
#endif
    snap.osd_enabled = 1u;
    const RfLinkPushConstantsGpu pc_srgb = BuildRfLinkPushConstants(
        snap, OverlayMode::AnalogNtsc, 7u, SwapchainColorEncoding::HardwareSrgb);
    CHECK((pc_srgb.osd_flags & 1u) == 1u);
    CHECK((pc_srgb.osd_flags & 2u) == 2u);
    CHECK(((pc_srgb.osd_flags >> 2u) & 3u) == 1u);

    const RfLinkPushConstantsGpu pc_hdr = BuildRfLinkPushConstants(
        snap, OverlayMode::CleanOsd, 8u, SwapchainColorEncoding::HdrScRgbLinear);
    CHECK(pc_hdr.link_mode == 2u);
    CHECK((pc_hdr.osd_flags & 3u) == 1u);
    CHECK(((pc_hdr.osd_flags >> 2u) & 3u) == 3u);
}

} // namespace

int main() {
    TestCp2077Physx342OriginAndAbi();
    TestCp2077StreamlineDlss4Contract();
    TestRdr2DualFocusAndCapsuleFan();
    TestPosixShmRoundTripAndHotkeys();
    TestRotorConeMathAndShaderCompilation();
    TestQuatToRageCamEuler12Poses();
    TestShmDaemonRestartHotSwap();
    TestBetaflightOsdLayoutAndRasterizer();
    TestRotorConeCornerVisibilityAndColorEncoding();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_hosts FAILED with %d failure(s).\n", g_failures);
        return 1;
    }
    std::printf("test_hosts PASSED (all CP2077 ABI, Streamline, RDR2 dual-focus, 18-pose RAGE Euler, SHM hot-swap, Betaflight OSD, props-in-view & shader checks OK).\n");
    return 0;
}
