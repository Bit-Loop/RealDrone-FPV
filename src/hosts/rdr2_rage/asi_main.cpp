// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — ScriptHookRDR2 ASI Entrypoint (`realdrone_rdr2.asi`)
//
// Primary Stage 2 Host Target: Red Dead Redemption 2 (1.0.1491.50, PE_timestamp = 0x65eec92e,
// SizeOfImage = 0x7397600, kSettingAPI_Vulkan 2560x1440 @ 144 Hz, direct nvngx_dlss.dll).
//
// Hotkeys:
//   F7 -> Launch / toggle FPV flight (anchors Arthur, activates SET_FOCUS_POS_AND_VEL)
//   F8 -> Cycle post-TAA Vulkan overlay (Analog NTSC -> HDZero 36-Slice -> Clean OSD -> Off)
//   F9 -> Instant Rewind (press to rewind rolling DDR5 state, release to resume)
//   R  -> Respawn quad at Arthur's home launch pad (repairs blades & resets pose)
//   F  -> Pilot-return / recall (guaranteed CLEAR_FOCUS 0x86CCAF7CE493EFBE + SET_FOCUS_ENTITY)

#include "rdr2_natives.h"
#include "rdr2_vulkan_hook.h"
#include "rdr2_world_streamer.h"
#include "wine_shm_client.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace fpv::rdr2 {

HotkeyActionSummary DispatchRdr2HotkeyEvent(
    uint32_t vk_code,
    bool is_key_up,
    bool was_down_before,
    Rdr2WorldStreamer& streamer,
    Rdr2VulkanHook& hook,
    WineShmClient* shm,
    float rewind_seconds)
{
    HotkeyActionSummary act{};

    // F9 supports both press (trigger rewind) and release (resume from rewound snapshot)
    if (vk_code == vkeys::kF9) {
        if (!is_key_up && !was_down_before) {
            act.rewind_started = true;
            if (shm && shm->IsConnected()) {
                (void)shm->PushCommand(fpv::shm::ShmCommandType::RewindTrigger, 0u, rewind_seconds);
            }
        } else if (is_key_up) {
            act.rewind_ended = true;
            if (shm && shm->IsConnected()) {
                (void)shm->PushCommand(fpv::shm::ShmCommandType::RewindRelease);
            }
        }
        return act;
    }

    // All other hotkeys act on fresh key-down edges only
    if (is_key_up || was_down_before) {
        return act;
    }

    switch (vk_code) {
        case vkeys::kF7: {
            act.toggled_flight = true;
            if (!streamer.IsActive()) {
                if (streamer.BeginFlight(/*chase_mode=*/false)) {
                    hook.SetFlightActive(true);
                    if (shm && shm->IsConnected()) {
                        (void)shm->PushCommand(
                            fpv::shm::ShmCommandType::LaunchDrone,
                            0u,
                            0.0f,
                            streamer.HomePosWorld() + fpv::Vec3d{0.0, 0.0, 1.25});
                    }
                }
            } else {
                streamer.EndFlight();
                hook.SetFlightActive(false);
                if (shm && shm->IsConnected()) {
                    (void)shm->PushCommand(fpv::shm::ShmCommandType::RecallToPilot);
                }
            }
            break;
        }
        case vkeys::kF8: {
            act.cycled_overlay = true;
            const OverlayMode next_mode = CycleOverlayMode(hook.GetOverlayMode());
            hook.SetOverlayMode(next_mode);
            if (shm && shm->IsConnected()) {
                (void)shm->PushCommand(
                    fpv::shm::ShmCommandType::ToggleOverlay,
                    static_cast<uint32_t>(next_mode));
                if (next_mode == OverlayMode::AnalogNtsc || next_mode == OverlayMode::HdZero36Slice) {
                    (void)shm->PushCommand(
                        fpv::shm::ShmCommandType::SetLinkMode,
                        static_cast<uint32_t>(next_mode));
                }
            }
            break;
        }
        case vkeys::kR: {
            if (streamer.IsActive()) {
                act.respawned = true;
                if (shm && shm->IsConnected()) {
                    (void)shm->PushCommand(
                        fpv::shm::ShmCommandType::RespawnAtHome,
                        0u,
                        0.0f,
                        streamer.HomePosWorld() + fpv::Vec3d{0.0, 0.0, 1.25});
                }
            }
            break;
        }
        case vkeys::kF: {
            if (streamer.IsActive() || streamer.IsFocusOverridden()) {
                act.recalled_pilot = true;
                streamer.EndFlight();
                hook.SetFlightActive(false);
                if (shm && shm->IsConnected()) {
                    (void)shm->PushCommand(fpv::shm::ShmCommandType::RecallToPilot);
                }
            }
            break;
        }
        default:
            break;
    }

    return act;
}

} // namespace fpv::rdr2

#if defined(_WIN32) && REALDRONE_HAS_SCRIPTHOOK_RDR2

namespace {

struct QueuedKeyEvent {
    uint32_t vk_code;
    bool     is_up;
    bool     was_down;
};

std::mutex                                g_key_mutex;
std::vector<QueuedKeyEvent>               g_key_queue;
std::atomic<bool>                         g_shutdown_requested{false};
fpv::rdr2::Rdr2PeAudit                    g_pe_audit{};
fpv::rdr2::ScriptHookRdr2Backend          g_native_backend;
std::unique_ptr<fpv::rdr2::WineShmClient> g_shm_client;
std::unique_ptr<fpv::rdr2::Rdr2WorldStreamer> g_world_streamer;
std::unique_ptr<fpv::rdr2::Rdr2VulkanHook>    g_vulkan_hook;

void OnKeyboardMessage(
    DWORD key,
    WORD /*repeats*/,
    BYTE /*scanCode*/,
    BOOL /*isExtended*/,
    BOOL /*isWithAlt*/,
    BOOL wasDownBefore,
    BOOL isUpNow)
{
    std::lock_guard<std::mutex> lock(g_key_mutex);
    g_key_queue.push_back(QueuedKeyEvent{
        static_cast<uint32_t>(key),
        isUpNow != FALSE,
        wasDownBefore != FALSE
    });
}

void ScriptMain() {
    g_shm_client     = std::make_unique<fpv::rdr2::WineShmClient>();
    g_world_streamer = std::make_unique<fpv::rdr2::Rdr2WorldStreamer>(&g_native_backend);
    g_vulkan_hook    = std::make_unique<fpv::rdr2::Rdr2VulkanHook>();

    // Connect zero-copy Wine Z:\dev\shm\realdrone_fpv_shm (or Win32 Named File Mapping fallback)
    fpv::rdr2::ShmClientOptions shm_opts{};
    shm_opts.host_engine = fpv::shm::ShmHostEngine::Rdr2Vulkan;
    (void)g_shm_client->Connect(shm_opts);

    // Arm post-TAA Vulkan vkQueuePresentKHR overlay hook (DXGI Present fallback if DX12)
    (void)g_vulkan_hook->Install(g_shm_client.get(), fpv::rdr2::Rdr2GraphicsApi::Vulkan, "realdrone_shaders");

    uint64_t reconnect_ticks = 0ULL;

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        // Retry zero-copy SHM attach periodically if daemon starts after RDR2.exe
        if (!g_shm_client->IsConnected() && (++reconnect_ticks % 120ULL == 0ULL)) {
            (void)g_shm_client->Connect(shm_opts);
        }

        // Drain queued ScriptHookRDR2 keyboard events on the safe script thread
        std::vector<QueuedKeyEvent> keys;
        {
            std::lock_guard<std::mutex> lock(g_key_mutex);
            keys.swap(g_key_queue);
        }
        for (const QueuedKeyEvent& ev : keys) {
            (void)fpv::rdr2::DispatchRdr2HotkeyEvent(
                ev.vk_code,
                ev.is_up,
                ev.was_down,
                *g_world_streamer,
                *g_vulkan_hook,
                g_shm_client.get());
        }

        if (g_world_streamer->IsActive() && g_shm_client->IsConnected()) {
            fpv::shm::ShmHostRenderSnapshot snap{};
            if (g_shm_client->ReadLatestRenderSnapshot(snap)) {
                const fpv::rdr2::VulkanHookStats vstats = g_vulkan_hook->GetStats();
                const uint32_t vp_w = vstats.swapchain_width  ? vstats.swapchain_width  : 2560u;
                const uint32_t vp_h = vstats.swapchain_height ? vstats.swapchain_height : 1440u;
                g_world_streamer->TickStreaming(
                    snap, g_shm_client.get(), fpv::rdr2::WineShmClient::MonotonicNowNs(), vp_w, vp_h);
            }
        }

        WAIT(0);
    }

    // Guaranteed focus & ped cleanup before thread exit
    if (g_world_streamer) {
        g_world_streamer->ForceEmergencyCleanup();
    }
}

} // namespace

BOOL APIENTRY DllMain(HMODULE hInstance, DWORD reason, LPVOID /*lpReserved*/) {
    switch (reason) {
        case DLL_PROCESS_ATTACH: {
            DisableThreadLibraryCalls(hInstance);
            // Verify RDR2.exe 1.0.1491.50 PE identity (PE_timestamp = 0x65eec92e, SizeOfImage = 0x7397600)
            g_pe_audit = fpv::rdr2::ScriptHookRdr2Backend::VerifyCurrentProcessPe();
            if (!g_pe_audit.valid_pe) {
                return FALSE;
            }
            // Note: Exact timestamp 0x65eec92e enables future RAGE static-bound offsets;
            // patch-proof START_SHAPE_TEST_CAPSULE + native dual-focus streaming still runs cleanly.
            g_shutdown_requested.store(false, std::memory_order_release);
            scriptRegister(hInstance, ScriptMain);
            keyboardHandlerRegister(OnKeyboardMessage);
            break;
        }
        case DLL_PROCESS_DETACH: {
            g_shutdown_requested.store(true, std::memory_order_release);
            keyboardHandlerUnregister(OnKeyboardMessage);
            // GUARANTEED CLEAR_FOCUS (0x86CCAF7CE493EFBE) + ped restoration on DLL unload!
            if (g_world_streamer) {
                g_world_streamer->ForceEmergencyCleanup();
            }
            if (g_vulkan_hook) {
                g_vulkan_hook->Uninstall();
            }
            if (g_shm_client) {
                g_shm_client->Disconnect();
            }
            scriptUnregister(hInstance);
            break;
        }
        default:
            break;
    }
    return TRUE;
}

#endif // defined(_WIN32) && REALDRONE_HAS_SCRIPTHOOK_RDR2
