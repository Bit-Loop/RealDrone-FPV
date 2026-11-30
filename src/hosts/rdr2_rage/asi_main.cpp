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

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

HMODULE                                       g_asi_module = nullptr;
std::string                                   g_asi_dir;
std::mutex                                    g_key_mutex;
std::mutex                                    g_lifecycle_mutex;
std::vector<QueuedKeyEvent>                   g_key_queue;
std::atomic<bool>                             g_shutdown_requested{false};
fpv::rdr2::Rdr2PeAudit                        g_pe_audit{};
fpv::rdr2::ScriptHookRdr2Backend              g_native_backend;
std::unique_ptr<fpv::rdr2::WineShmClient>     g_shm_client;
std::unique_ptr<fpv::rdr2::Rdr2WorldStreamer> g_world_streamer;
std::unique_ptr<fpv::rdr2::Rdr2VulkanHook>    g_vulkan_hook;
std::thread                                   g_early_vk_thread;

void LogAsi(const char* msg) noexcept {
    const std::string log_path = g_asi_dir.empty() ? "realdrone_rdr2.log" : (g_asi_dir + "\\realdrone_rdr2.log");
    FILE* f = std::fopen(log_path.c_str(), "a");
    if (f) {
        std::fprintf(f, "[RealDrone-ASI] %s\n", msg);
        std::fclose(f);
    }
}

std::string ResolveModuleDirectory(HMODULE mod) {
    char buf[MAX_PATH]{};
    const DWORD len = GetModuleFileNameA(mod, buf, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) {
        return ".";
    }
    std::string full(buf, len);
    const size_t pos = full.find_last_of("\\/");
    return (pos != std::string::npos) ? full.substr(0, pos) : ".";
}

struct KeyboardPilotTracker {
    float    throttle_norm = -0.24f; // Starts near gentle hover trim
    bool     armed         = true;
    uint32_t mode_idx      = 0u;     // 0 = LEVEL, 1 = ACRO, 2 = 3D
    bool     prev_space    = false;
    bool     prev_tab      = false;
    bool     ever_touched  = false;

    fpv::rdr2::HostKeyboardPilotState Sample(float dt_s) noexcept {
        auto down = [](int vk) noexcept -> bool {
            return (GetAsyncKeyState(vk) & 0x8000) != 0;
        };

        const bool k_w     = down('W');
        const bool k_s     = down('S');
        const bool k_a     = down('A');
        const bool k_d     = down('D');
        const bool k_up    = down(VK_UP)    || down('I');
        const bool k_down  = down(VK_DOWN)  || down('K');
        const bool k_left  = down(VK_LEFT)  || down('J');
        const bool k_right = down(VK_RIGHT) || down('L');
        const bool k_space = down(VK_SPACE);
        const bool k_tab   = down(VK_TAB);

        if (k_w || k_s || k_a || k_d || k_up || k_down || k_left || k_right || k_space || k_tab) {
            ever_touched = true;
        }
        if (k_space && !prev_space) {
            armed = !armed;
        }
        if (k_tab && !prev_tab) {
            mode_idx = (mode_idx + 1u) % 3u; // LEVEL -> ACRO -> 3D
            if (mode_idx == 2u) {
                throttle_norm = 0.0f; // Center 0% for 3D bidirectional mode
            }
        }
        prev_space = k_space;
        prev_tab   = k_tab;

        const float step = std::clamp(dt_s, 0.001f, 0.05f) * 1.15f;
        if (k_w) throttle_norm = std::min(1.0f,  throttle_norm + step);
        if (k_s) throttle_norm = std::max(-1.0f, throttle_norm - step);

        fpv::rdr2::HostKeyboardPilotState out{};
        out.active       = ever_touched;
        out.axes_aetr[0] = (k_right ? 0.65f : 0.0f) - (k_left ? 0.65f : 0.0f); // Roll (+right)
        out.axes_aetr[1] = (k_up    ? 0.65f : 0.0f) - (k_down ? 0.65f : 0.0f); // Pitch (+nose down)
        out.axes_aetr[2] = throttle_norm;                                       // Throttle
        out.axes_aetr[3] = (k_a     ? 0.65f : 0.0f) - (k_d    ? 0.65f : 0.0f); // Yaw (+left = +omega_z, D = yaw right)
        out.buttons      = (armed ? fpv::shm::kPilotBtnArmed : 0u) |
                           ((mode_idx == 0u) ? fpv::shm::kPilotBtnAngleMode : 0u) |
                           ((mode_idx == 2u) ? fpv::shm::kPilotBtn3DMode : 0u);
        return out;
    }
};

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
    if (!g_vulkan_hook) {
        g_vulkan_hook = std::make_unique<fpv::rdr2::Rdr2VulkanHook>();
    }

    const std::string shader_dir = g_asi_dir + "\\realdrone_shaders";

    // Connect zero-copy Wine Z:\dev\shm\realdrone_fpv_shm (or Win32 Named File Mapping fallback)
    fpv::rdr2::ShmClientOptions shm_opts{};
    shm_opts.host_engine = fpv::shm::ShmHostEngine::Rdr2Vulkan;
    const bool connected_init = g_shm_client->Connect(shm_opts);
    LogAsi(connected_init ? "Connected to native Linux CCD1 SHM bridge." : "SHM daemon not yet open; will auto-retry.");

    // Ensure post-TAA Vulkan vkQueuePresentKHR overlay hook is armed & bound to SHM
    (void)g_vulkan_hook->Install(g_shm_client.get(), fpv::rdr2::Rdr2GraphicsApi::Vulkan, shader_dir);
    g_vulkan_hook->BindShmClient(g_shm_client.get());

    KeyboardPilotTracker kbd_pilot{};
    uint64_t reconnect_ticks = 0ULL;

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        const uint64_t now_ns = fpv::rdr2::WineShmClient::MonotonicNowNs();

        // Retry zero-copy SHM attach periodically if daemon starts after RDR2.exe or recreates inode
        ++reconnect_ticks;
        if (!g_shm_client->IsConnected() && (reconnect_ticks % 120ULL == 0ULL)) {
            if (g_shm_client->Connect(shm_opts)) {
                g_vulkan_hook->BindShmClient(g_shm_client.get());
                LogAsi("Attached to CCD1 SHM bridge on retry.");
                if (g_world_streamer->IsActive()) {
                    (void)g_shm_client->PushCommand(
                        fpv::shm::ShmCommandType::LaunchDrone,
                        0u, 0.0f,
                        g_world_streamer->HomePosWorld() + fpv::Vec3d{0.0, 0.0, 1.25});
                }
            }
        } else if (g_shm_client->IsConnected() && (reconnect_ticks % 180ULL == 0ULL) &&
                   !g_shm_client->IsDaemonAlive(now_ns, 3000000000ULL)) {
            // Daemon stopped or unlinked /dev/shm inode -> safely unbind Present thread before remapping
            g_vulkan_hook->BindShmClient(nullptr);
            if (g_shm_client->Connect(shm_opts)) {
                g_vulkan_hook->BindShmClient(g_shm_client.get());
                LogAsi("Re-attached to restarted CCD1 SHM bridge (new inode).");
                if (g_world_streamer->IsActive()) {
                    (void)g_shm_client->PushCommand(
                        fpv::shm::ShmCommandType::LaunchDrone,
                        0u, 0.0f,
                        g_world_streamer->HomePosWorld() + fpv::Vec3d{0.0, 0.0, 1.25});
                }
            }
        }

        // Drain queued ScriptHookRDR2 keyboard events on the safe script thread
        std::vector<QueuedKeyEvent> keys;
        {
            std::lock_guard<std::mutex> lock(g_key_mutex);
            keys.swap(g_key_queue);
        }
        for (const QueuedKeyEvent& ev : keys) {
            const auto act = fpv::rdr2::DispatchRdr2HotkeyEvent(
                ev.vk_code,
                ev.is_up,
                ev.was_down,
                *g_world_streamer,
                *g_vulkan_hook,
                g_shm_client.get());
            if (act.toggled_flight) {
                LogAsi(g_world_streamer->IsActive() ? "F7: FPV flight LAUNCHED." : "F7: FPV flight ENDED (CLEAR_FOCUS).");
            }
            if (act.recalled_pilot) {
                LogAsi("F: Pilot recall completed (CLEAR_FOCUS).");
            }
        }

        if (g_world_streamer->IsActive() && g_shm_client->IsConnected()) {
            fpv::shm::ShmHostRenderSnapshot snap{};
            const bool have_snap = g_shm_client->ReadLatestRenderSnapshot(snap);
            if (g_shm_client->ConsumeDaemonRestartFlag()) {
                // Same-inode daemon restart reset write_seq & paused state -> re-sync flight session!
                (void)g_shm_client->PushCommand(
                    fpv::shm::ShmCommandType::LaunchDrone,
                    0u, 0.0f,
                    g_world_streamer->HomePosWorld() + fpv::Vec3d{0.0, 0.0, 1.25});
                const auto cur_mode = g_vulkan_hook->GetOverlayMode();
                if (cur_mode == fpv::rdr2::OverlayMode::AnalogNtsc ||
                    cur_mode == fpv::rdr2::OverlayMode::HdZero36Slice) {
                    (void)g_shm_client->PushCommand(
                        fpv::shm::ShmCommandType::SetLinkMode,
                        static_cast<uint32_t>(cur_mode));
                }
                LogAsi("Detected same-inode CCD1 daemon restart — re-synced active FPV flight.");
            }
            if (have_snap) {
                const fpv::rdr2::VulkanHookStats vstats = g_vulkan_hook->GetStats();
                const uint32_t vp_w = vstats.swapchain_width  ? vstats.swapchain_width  : 2560u;
                const uint32_t vp_h = vstats.swapchain_height ? vstats.swapchain_height : 1440u;
                const float dt_s = std::max(0.001f, g_native_backend.GetFrameTime());
                const fpv::rdr2::HostKeyboardPilotState kbd = kbd_pilot.Sample(dt_s);
                g_world_streamer->TickStreaming(
                    snap, g_shm_client.get(), now_ns, vp_w, vp_h, &kbd);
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
            g_asi_module = hInstance;
            g_asi_dir    = ResolveModuleDirectory(hInstance);

            // Verify RDR2.exe 1.0.1491.50 PE identity (PE_timestamp = 0x65eec92e, SizeOfImage = 0x7397600)
            g_pe_audit = fpv::rdr2::ScriptHookRdr2Backend::VerifyCurrentProcessPe();
            if (!g_pe_audit.valid_pe) {
                return FALSE;
            }

            char msg[192]{};
            std::snprintf(msg, sizeof(msg),
                          "Loaded realdrone_rdr2.asi (PE ts=0x%08X size=0x%08X exact1491_50=%s)",
                          g_pe_audit.found_timestamp, g_pe_audit.found_image_size,
                          g_pe_audit.exact_1491_50() ? "YES" : "NO");
            LogAsi(msg);

            g_shutdown_requested.store(false, std::memory_order_release);

            // Arm Vulkan MinHook detours from a detached worker AFTER DllMain releases the
            // Win32 Loader Lock (MH_EnableHook suspends sibling threads, so never run it inside DllMain!).
            g_vulkan_hook = std::make_unique<fpv::rdr2::Rdr2VulkanHook>();
            const std::string shader_dir = g_asi_dir + "\\realdrone_shaders";
            g_early_vk_thread = std::thread([shader_dir]() {
                Sleep(50);
                for (int tries = 0; tries < 6000 && !g_shutdown_requested.load(std::memory_order_acquire); ++tries) {
                    if (GetModuleHandleW(L"vulkan-1.dll") != nullptr) {
                        std::lock_guard<std::mutex> lock(g_lifecycle_mutex);
                        if (!g_shutdown_requested.load(std::memory_order_acquire) && g_vulkan_hook &&
                            g_vulkan_hook->Install(nullptr, fpv::rdr2::Rdr2GraphicsApi::Vulkan, shader_dir)) {
                            LogAsi("Early vulkan-1.dll watcher attached before VkDevice creation.");
                        }
                        break;
                    }
                    Sleep(5);
                }
            });
            g_early_vk_thread.detach();

            scriptRegister(hInstance, ScriptMain);
            keyboardHandlerRegister(OnKeyboardMessage);
            break;
        }
        case DLL_PROCESS_DETACH: {
            g_shutdown_requested.store(true, std::memory_order_release);
            keyboardHandlerUnregister(OnKeyboardMessage);
            std::lock_guard<std::mutex> lock(g_lifecycle_mutex);
            // GUARANTEED CLEAR_FOCUS (0x86CCAF7CE493EFBE) + ped restoration on DLL unload!
            if (g_world_streamer) {
                g_world_streamer->ForceEmergencyCleanup();
            }
            if (g_vulkan_hook) {
                g_vulkan_hook->BindShmClient(nullptr);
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
