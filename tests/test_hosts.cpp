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

    // 2. Capsule velocity-fan math (hover vs fast flight)
    StreamerConfig cfg{};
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
    // Ground-effect ray points strictly downward (-Z)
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

    // Hit-patch triangle orientation check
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

} // namespace

int main() {
    TestCp2077Physx342OriginAndAbi();
    TestCp2077StreamlineDlss4Contract();
    TestRdr2DualFocusAndCapsuleFan();
    TestPosixShmRoundTripAndHotkeys();
    TestRotorConeMathAndShaderCompilation();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_hosts FAILED with %d failure(s).\n", g_failures);
        return 1;
    }
    std::printf("test_hosts PASSED (all CP2077 ABI, Streamline, RDR2 dual-focus, SHM & shader checks OK).\n");
    return 0;
}
