// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Red Dead Redemption 2 (1.0.1491.50) Verified RAGE Native Hashes & Backend
//
// Audited directly against:
//   - /run/media/bitloop/DREAD/Red Dead Redemption 2/RDR2.exe
//     (FileVersion 1.0.1491.50, PE_timestamp = 0x65eec92e, SizeOfImage = 0x7397600)
//   - third_party/ScriptHookRDR2-SDK/inc/natives.h & inc/types.h

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #if __has_include(<main.h>)
        #include <main.h>
        #define REALDRONE_HAS_SCRIPTHOOK_RDR2 1
    #else
        #define REALDRONE_HAS_SCRIPTHOOK_RDR2 0
    #endif
#else
    #define REALDRONE_HAS_SCRIPTHOOK_RDR2 0
#endif

namespace fpv::rdr2 {

// Verified RDR2.exe 1.0.1491.50 PE binary identity (docs/ABI_AUDIT_LOG.md Section 7)
inline constexpr uint32_t    kRdr2ExpectedPeTimestamp = 0x65eec92eu;
inline constexpr uint32_t    kRdr2ExpectedSizeOfImage = 0x7397600u;
inline constexpr uint64_t    kRdr2ExpectedFileSize    = 89562608ull;
inline constexpr const char* kRdr2ExpectedVersionStr  = "1.0.1491.50";

// Exact verified RDR2 1.0.1491.50 native hashes (cross-checked with third_party/ScriptHookRDR2-SDK/inc/natives.h)
namespace hashes {
    // Streaming / Dual-Focus World Anchors
    inline constexpr uint64_t SET_FOCUS_POS_AND_VEL = 0x25F6EF88664540E2ull;
    inline constexpr uint64_t CLEAR_FOCUS           = 0x86CCAF7CE493EFBEull;
    inline constexpr uint64_t SET_FOCUS_ENTITY      = 0x955AEDD58F4BD309ull;
    inline constexpr uint64_t SET_HD_AREA           = 0xB88B905AFA35CB4Dull;
    inline constexpr uint64_t CLEAR_HD_AREA         = 0xD83B22434E52728Dull;

    // Shape Tests / World Collision Probes
    inline constexpr uint64_t START_SHAPE_TEST_CAPSULE                         = 0x28579D1B8F8AAC80ull;
    inline constexpr uint64_t START_SHAPE_TEST_LOS_PROBE                       = 0x7EE9F5D83DD4F90Eull;
    inline constexpr uint64_t START_EXPENSIVE_SYNCHRONOUS_SHAPE_TEST_LOS_PROBE = 0x377906D8A31E5586ull;
    inline constexpr uint64_t GET_SHAPE_TEST_RESULT                            = 0xEDE8AC7C5108FB1Dull;

    // Weather / Wind / Atmosphere / Water
    inline constexpr uint64_t GET_WIND_SPEED                 = 0xFFB7E74E041150A4ull;
    inline constexpr uint64_t GET_WIND_DIRECTION             = 0xF703E82F3FE14A5Full;
    inline constexpr uint64_t GET_RAIN_LEVEL                 = 0x931B5F4CC130224Bull;
    inline constexpr uint64_t GET_SNOW_LEVEL                 = 0x1E5D727041BE1709ull;
    inline constexpr uint64_t GET_PREV_WEATHER_TYPE_HASH     = 0x4BEB42AEBCA732E9ull;
    inline constexpr uint64_t GET_NEXT_WEATHER_TYPE_HASH     = 0x51021D36F62AAA83ull;
    inline constexpr uint64_t GET_GROUND_Z_FOR_3D_COORD      = 0x24FA4267BB8D2431ull;
    inline constexpr uint64_t GET_WATER_HEIGHT               = 0xFCA8B23F28813F69ull;
    inline constexpr uint64_t GET_FRAME_TIME                 = 0x5E72022914CE3C38ull;
    inline constexpr uint64_t GET_GAME_TIMER                 = 0x4F67E8ECA7D3F667ull;

    // Player Ped Anchor Helpers
    inline constexpr uint64_t PLAYER_PED_ID          = 0x096275889B8E0EE0ull;
    inline constexpr uint64_t DOES_ENTITY_EXIST      = 0xD42BD6EB2E0F1677ull;
    inline constexpr uint64_t IS_ENTITY_DEAD         = 0x7D5B1F88E7504BBAull;
    inline constexpr uint64_t GET_ENTITY_COORDS      = 0xA86D5F069399F44Dull;
    inline constexpr uint64_t GET_ENTITY_HEADING     = 0xC230DD956E2F5507ull;
    inline constexpr uint64_t GET_ENTITY_VELOCITY    = 0x4805D2B1D8CF94A9ull;
    inline constexpr uint64_t FREEZE_ENTITY_POSITION = 0x7D9EFB7AD6B19754ull;
    inline constexpr uint64_t SET_ENTITY_INVINCIBLE  = 0xA5C38736C426FCB8ull;

    // Scripted FPV / Chase Camera Helpers
    inline constexpr uint64_t CREATE_CAM             = 0xE72CDBA7F0A02DD6ull;
    inline constexpr uint64_t DESTROY_CAM            = 0x4E67E0B6D7FD5145ull;
    inline constexpr uint64_t SET_CAM_ACTIVE         = 0x87295BCA613800C8ull;
    inline constexpr uint64_t RENDER_SCRIPT_CAMS     = 0x33281167E4942E4Full;
    inline constexpr uint64_t SET_CAM_COORD          = 0xF9EE7D419EE49DE6ull;
    inline constexpr uint64_t SET_CAM_ROT            = 0x63DFA6810AD78719ull;
    inline constexpr uint64_t SET_CAM_FOV            = 0x27666E5988D9D429ull;
    inline constexpr uint64_t SET_CAM_NEAR_CLIP      = 0xA924028272A61364ull;
    inline constexpr uint64_t GET_GAMEPLAY_CAM_COORD = 0x595320200B98596Eull;
    inline constexpr uint64_t GET_GAMEPLAY_CAM_ROT   = 0x0252D2B5582957A6ull;
    inline constexpr uint64_t GET_GAMEPLAY_CAM_FOV   = 0xF6A96E5ACEEC6E50ull;
} // namespace hashes

// RAGE shape-test trace flags (bitmask passed to START_SHAPE_TEST_CAPSULE)
namespace shapetest_flags {
    inline constexpr int kIntersectMap      = 1 << 0;  // World static terrain & buildings
    inline constexpr int kIntersectVehicles = 1 << 1;  // Wagons / stagecoaches / trains
    inline constexpr int kIntersectPeds     = 1 << 2;  // Peds / horses
    inline constexpr int kIntersectObjects  = 1 << 4;  // Props / fences / barrels
    inline constexpr int kIntersectWater    = 1 << 5;  // Rivers / lakes
    inline constexpr int kIntersectFoliage  = 1 << 8;  // Trees / branches
    inline constexpr int kDefaultStaticEnv  = kIntersectMap | kIntersectVehicles | kIntersectObjects | kIntersectFoliage;
} // namespace shapetest_flags

// Exact ABI match for ScriptHookRDR2-SDK's 24-byte aligned Vector3 (inc/types.h)
struct RageVector3 {
    alignas(8) float x = 0.0f;
    alignas(8) float y = 0.0f;
    alignas(8) float z = 0.0f;
};
static_assert(sizeof(RageVector3) == 24, "RageVector3 must match ScriptHookRDR2 24-byte ALIGN8 ABI");

using RageEntity = int32_t;
using RagePed    = int32_t;
using RageCam    = int32_t;
using RageHandle = int32_t;

struct ShapeTestResult {
    int32_t     status     = 0;     // 0 = invalid, 1 = pending, 2 = ready
    bool        hit        = false;
    RageVector3 end_coords{};
    RageVector3 surface_normal{};
    RageEntity  entity_hit = 0;
};

struct Rdr2PeAudit {
    bool     valid_pe         = false;
    bool     timestamp_match  = false;
    bool     image_size_match = false;
    uint32_t found_timestamp  = 0u;
    uint32_t found_image_size = 0u;

    bool exact_1491_50() const noexcept {
        return valid_pe && timestamp_match && image_size_match;
    }
};

// Portable PE32+ verification against RDR2.exe 1.0.1491.50 (0x65eec92e / 0x7397600)
inline Rdr2PeAudit VerifyRdr2PeHeader(const uint8_t* dos_base, size_t max_bytes) noexcept {
    auto rd16 = [](const uint8_t* p) -> uint16_t {
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
    };
    auto rd32 = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8u) |
               (static_cast<uint32_t>(p[2]) << 16u) |
               (static_cast<uint32_t>(p[3]) << 24u);
    };

    Rdr2PeAudit r{};
    if (!dos_base || max_bytes < 0x40u || rd16(dos_base) != 0x5A4Du) {
        return r;
    }
    const uint32_t e_lfanew = rd32(dos_base + 0x3Cu);
    constexpr size_t kMinNtBytes = 4u + 20u + 0x3Cu;
    if (e_lfanew > max_bytes || (max_bytes - e_lfanew) < kMinNtBytes) {
        return r;
    }
    const uint8_t* nt = dos_base + e_lfanew;
    if (rd32(nt) != 0x00004550u) {
        return r;
    }
    const uint8_t* coff = nt + 4u;
    const uint16_t opt_size = rd16(coff + 16u);
    const uint8_t* opt = coff + 20u;
    if (opt_size < 0x3Cu || rd16(opt) != 0x020Bu) {
        return r;
    }

    r.valid_pe         = true;
    r.found_timestamp  = rd32(coff + 4u);
    r.found_image_size = rd32(opt + 0x38u);
    r.timestamp_match  = (r.found_timestamp == kRdr2ExpectedPeTimestamp);
    r.image_size_match = (r.found_image_size == kRdr2ExpectedSizeOfImage);
    return r;
}

// Abstract RAGE native backend: implemented by ScriptHookRdr2Backend on Win64 and mock backends in Linux tests.
class IRageNativeBackend {
public:
    virtual ~IRageNativeBackend() = default;

    // Streaming focus
    virtual void SetFocusPosAndVel(float x, float y, float z, float vx, float vy, float vz) = 0;
    virtual void ClearFocus() = 0;
    virtual void SetFocusEntity(RageEntity entity) = 0;
    virtual void SetHdArea(float x, float y, float z, float radius) = 0;
    virtual void ClearHdArea() = 0;

    // Shape tests
    virtual RageHandle StartShapeTestCapsule(
        float x1, float y1, float z1,
        float x2, float y2, float z2,
        float radius, int32_t flags, RageEntity entity_to_ignore, int32_t p9) = 0;
    virtual ShapeTestResult GetShapeTestResult(RageHandle handle) = 0;

    // Player / Entity anchor
    virtual RagePed     PlayerPedId() = 0;
    virtual bool        DoesEntityExist(RageEntity entity) = 0;
    virtual bool        IsEntityDead(RageEntity entity) = 0;
    virtual RageVector3 GetEntityCoords(RageEntity entity) = 0;
    virtual float       GetEntityHeading(RageEntity entity) = 0;
    virtual void        FreezeEntityPosition(RageEntity entity, bool freeze) = 0;
    virtual void        SetEntityInvincible(RageEntity entity, bool invincible) = 0;

    // Weather / Environment
    virtual float       GetWindSpeed() = 0;
    virtual RageVector3 GetWindDirection() = 0;
    virtual float       GetRainLevel() = 0;
    virtual float       GetSnowLevel() = 0;
    virtual uint32_t    GetPrevWeatherTypeHash() = 0;
    virtual uint32_t    GetNextWeatherTypeHash() = 0;
    virtual bool        GetWaterHeight(float x, float y, float z, float* out_height) = 0;
    virtual float       GetFrameTime() = 0;

    // Scripted camera
    virtual RageCam     CreateCam(const char* cam_name, bool active) = 0;
    virtual void        DestroyCam(RageCam cam, bool destroy_if_rendering) = 0;
    virtual void        SetCamActive(RageCam cam, bool active) = 0;
    virtual void        RenderScriptCams(bool render, bool ease, int32_t ease_time_ms) = 0;
    virtual void        SetCamCoord(RageCam cam, float x, float y, float z) = 0;
    virtual void        SetCamRot(RageCam cam, float pitch_deg, float roll_deg, float yaw_deg, int32_t rot_order) = 0;
    virtual void        SetCamFov(RageCam cam, float fov_deg) = 0;
    virtual void        SetCamNearClip(RageCam cam, float near_clip_m) = 0;
    virtual RageVector3 GetGameplayCamCoord() = 0;
    virtual float       GetGameplayCamFov() = 0;
};

#if defined(_WIN32) && REALDRONE_HAS_SCRIPTHOOK_RDR2
// Live Win64 ScriptHookRDR2 backend invoking exact verified 1.0.1491.50 hashes.
class ScriptHookRdr2Backend final : public IRageNativeBackend {
public:
    static Rdr2PeAudit VerifyCurrentProcessPe() noexcept {
        HMODULE hExe = GetModuleHandleW(nullptr);
        if (!hExe) return {};
        return VerifyRdr2PeHeader(reinterpret_cast<const uint8_t*>(hExe), 4096u);
    }

    void SetFocusPosAndVel(float x, float y, float z, float vx, float vy, float vz) override {
        InvokeVoid(hashes::SET_FOCUS_POS_AND_VEL, x, y, z, vx, vy, vz);
    }
    void ClearFocus() override {
        InvokeVoid(hashes::CLEAR_FOCUS);
    }
    void SetFocusEntity(RageEntity entity) override {
        InvokeVoid(hashes::SET_FOCUS_ENTITY, entity);
    }
    void SetHdArea(float x, float y, float z, float radius) override {
        InvokeVoid(hashes::SET_HD_AREA, x, y, z, radius);
    }
    void ClearHdArea() override {
        InvokeVoid(hashes::CLEAR_HD_AREA);
    }

    RageHandle StartShapeTestCapsule(
        float x1, float y1, float z1,
        float x2, float y2, float z2,
        float radius, int32_t flags, RageEntity entity_to_ignore, int32_t p9) override
    {
        return InvokeRet<RageHandle>(
            hashes::START_SHAPE_TEST_CAPSULE,
            x1, y1, z1, x2, y2, z2, radius, flags, entity_to_ignore, p9);
    }

    ShapeTestResult GetShapeTestResult(RageHandle handle) override {
        ShapeTestResult out{};
        BOOL hit_flag = FALSE;
        RageVector3 end_pos{};
        RageVector3 normal{};
        RageEntity hit_ent = 0;
        out.status = InvokeRet<int32_t>(
            hashes::GET_SHAPE_TEST_RESULT,
            handle, &hit_flag, &end_pos, &normal, &hit_ent);
        out.hit            = (hit_flag != FALSE);
        out.end_coords     = end_pos;
        out.surface_normal = normal;
        out.entity_hit     = hit_ent;
        return out;
    }

    RagePed PlayerPedId() override {
        return InvokeRet<RagePed>(hashes::PLAYER_PED_ID);
    }
    bool DoesEntityExist(RageEntity entity) override {
        return InvokeRet<BOOL>(hashes::DOES_ENTITY_EXIST, entity) != FALSE;
    }
    bool IsEntityDead(RageEntity entity) override {
        return InvokeRet<BOOL>(hashes::IS_ENTITY_DEAD, entity) != FALSE;
    }
    RageVector3 GetEntityCoords(RageEntity entity) override {
        return InvokeRet<RageVector3>(hashes::GET_ENTITY_COORDS, entity, TRUE, FALSE);
    }
    float GetEntityHeading(RageEntity entity) override {
        return InvokeRet<float>(hashes::GET_ENTITY_HEADING, entity);
    }
    void FreezeEntityPosition(RageEntity entity, bool freeze) override {
        InvokeVoid(hashes::FREEZE_ENTITY_POSITION, entity, freeze ? TRUE : FALSE);
    }
    void SetEntityInvincible(RageEntity entity, bool invincible) override {
        InvokeVoid(hashes::SET_ENTITY_INVINCIBLE, entity, invincible ? TRUE : FALSE);
    }

    float GetWindSpeed() override {
        return InvokeRet<float>(hashes::GET_WIND_SPEED);
    }
    RageVector3 GetWindDirection() override {
        return InvokeRet<RageVector3>(hashes::GET_WIND_DIRECTION);
    }
    float GetRainLevel() override {
        return InvokeRet<float>(hashes::GET_RAIN_LEVEL);
    }
    float GetSnowLevel() override {
        return InvokeRet<float>(hashes::GET_SNOW_LEVEL);
    }
    uint32_t GetPrevWeatherTypeHash() override {
        return InvokeRet<uint32_t>(hashes::GET_PREV_WEATHER_TYPE_HASH);
    }
    uint32_t GetNextWeatherTypeHash() override {
        return InvokeRet<uint32_t>(hashes::GET_NEXT_WEATHER_TYPE_HASH);
    }
    bool GetWaterHeight(float x, float y, float z, float* out_height) override {
        float h = 0.0f;
        const BOOL ok = InvokeRet<BOOL>(hashes::GET_WATER_HEIGHT, x, y, z, &h);
        if (out_height) *out_height = h;
        return ok != FALSE;
    }
    float GetFrameTime() override {
        return InvokeRet<float>(hashes::GET_FRAME_TIME);
    }

    RageCam CreateCam(const char* cam_name, bool active) override {
        return InvokeRet<RageCam>(hashes::CREATE_CAM, cam_name, active ? TRUE : FALSE);
    }
    void DestroyCam(RageCam cam, bool destroy_if_rendering) override {
        InvokeVoid(hashes::DESTROY_CAM, cam, destroy_if_rendering ? TRUE : FALSE);
    }
    void SetCamActive(RageCam cam, bool active) override {
        InvokeVoid(hashes::SET_CAM_ACTIVE, cam, active ? TRUE : FALSE);
    }
    void RenderScriptCams(bool render, bool ease, int32_t ease_time_ms) override {
        InvokeVoid(hashes::RENDER_SCRIPT_CAMS, render ? TRUE : FALSE, ease ? TRUE : FALSE, ease_time_ms, TRUE, FALSE, 0);
    }
    void SetCamCoord(RageCam cam, float x, float y, float z) override {
        InvokeVoid(hashes::SET_CAM_COORD, cam, x, y, z);
    }
    void SetCamRot(RageCam cam, float pitch_deg, float roll_deg, float yaw_deg, int32_t rot_order) override {
        InvokeVoid(hashes::SET_CAM_ROT, cam, pitch_deg, roll_deg, yaw_deg, rot_order);
    }
    void SetCamFov(RageCam cam, float fov_deg) override {
        InvokeVoid(hashes::SET_CAM_FOV, cam, fov_deg);
    }
    void SetCamNearClip(RageCam cam, float near_clip_m) override {
        InvokeVoid(hashes::SET_CAM_NEAR_CLIP, cam, near_clip_m);
    }
    RageVector3 GetGameplayCamCoord() override {
        return InvokeRet<RageVector3>(hashes::GET_GAMEPLAY_CAM_COORD);
    }
    float GetGameplayCamFov() override {
        return InvokeRet<float>(hashes::GET_GAMEPLAY_CAM_FOV);
    }

private:
    template <typename T>
    static void PushOne(T val) noexcept {
        static_assert(sizeof(T) <= sizeof(UINT64), "Native argument exceeds 64 bits");
        UINT64 slot = 0;
        std::memcpy(&slot, &val, sizeof(T));
        nativePush64(slot);
    }

    static void PushAll() noexcept {}

    template <typename T, typename... Ts>
    static void PushAll(T first, Ts... rest) noexcept {
        PushOne(first);
        PushAll(rest...);
    }

    template <typename... Ts>
    static void InvokeVoid(uint64_t hash, Ts... args) noexcept {
        nativeInit(hash);
        PushAll(args...);
        (void)nativeCall();
    }

    template <typename R, typename... Ts>
    static R InvokeRet(uint64_t hash, Ts... args) noexcept {
        nativeInit(hash);
        PushAll(args...);
        R out{};
        std::memcpy(static_cast<void*>(&out), nativeCall(), sizeof(R));
        return out;
    }
};
#endif // defined(_WIN32) && REALDRONE_HAS_SCRIPTHOOK_RDR2

} // namespace fpv::rdr2
