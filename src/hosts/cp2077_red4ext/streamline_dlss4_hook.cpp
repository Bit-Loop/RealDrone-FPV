// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Cyberpunk 2077 Streamline DLSS 4 MFG Hook Implementation

#include "streamline_dlss4_hook.h"

#include <mutex>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #if __has_include(<MinHook.h>)
        #include <MinHook.h>
        #define REALDRONE_HAS_MINHOOK 1
    #else
        #define REALDRONE_HAS_MINHOOK 0
    #endif
#else
    #define REALDRONE_HAS_MINHOOK 0
#endif

namespace fpv::cp2077 {

OsdCompositeRoute SelectOsdCompositeRoute(bool rf_link_corruption_active) noexcept {
    return rf_link_corruption_active
        ? OsdCompositeRoute::PostMfgHardwarePresent
        : OsdCompositeRoute::StreamlineUiRecomposition;
}

TagAugmentPlan BuildAugmentedTagPlan(
    const TagDescriptor* incoming_tags,
    uint32_t num_tags,
    const StreamlineHookConfig& cfg)
{
    TagAugmentPlan plan{};
    plan.osd_route      = SelectOsdCompositeRoute(cfg.rf_link_corruption_active);
    plan.enable_ui_recomp = (plan.osd_route == OsdCompositeRoute::StreamlineUiRecomposition);

    plan.augmented_tags.reserve(static_cast<size_t>(num_tags) + 2u);

    const uint32_t safe_num_tags = (incoming_tags != nullptr) ? num_tags : 0u;
    for (uint32_t i = 0; i < safe_num_tags; ++i) {
        const TagDescriptor& t = incoming_tags[i];
        plan.augmented_tags.push_back(t);

        if (t.type == sl_abi::kBufferTypeHUDLessColor && t.resource != nullptr) {
            plan.saw_hudless_color = true;
            plan.hudless_resource  = t.resource;
        } else if (t.type == sl_abi::kBufferTypeReactiveMaskHint) {
            plan.saw_existing_reactive = true;
        } else if (t.type == sl_abi::kBufferTypeUIColorAndAlpha) {
            plan.saw_ui_color_alpha = true;
        }
    }

    if (plan.saw_hudless_color && cfg.rotor_pass_enabled) {
        plan.trigger_rotor_pass = true;
        if (cfg.reactive_mask_resource != nullptr) {
            if (!plan.saw_existing_reactive) {
                // Inject exact sl::kBufferTypeReactiveMaskHint (= 36) with eValidUntilPresent
                plan.augmented_tags.push_back(TagDescriptor{
                    cfg.reactive_mask_resource,
                    sl_abi::kBufferTypeReactiveMaskHint,
                    sl_abi::kLifecycleValidUntilPresent
                });
            } else {
                // Replace existing reactive mask binding with our MAX-blended rotor mask target
                for (auto& tag : plan.augmented_tags) {
                    if (tag.type == sl_abi::kBufferTypeReactiveMaskHint) {
                        tag.resource  = cfg.reactive_mask_resource;
                        tag.lifecycle = sl_abi::kLifecycleValidUntilPresent;
                        break;
                    }
                }
            }
        }
    }

    // Never contaminate HUDLess with OSD: attach clean UI only via kBufferTypeUIColorAndAlpha (= 23)
    if (plan.enable_ui_recomp && !plan.saw_ui_color_alpha && cfg.ui_overlay_resource != nullptr) {
        plan.augmented_tags.push_back(TagDescriptor{
            cfg.ui_overlay_resource,
            sl_abi::kBufferTypeUIColorAndAlpha,
            sl_abi::kLifecycleValidUntilPresent
        });
    }

    return plan;
}

namespace {

std::mutex g_sl_mutex;
StreamlineHookConfig g_active_cfg{};
StreamlineDlss4Hook::RotorPassCallback g_rotor_cb{};
std::atomic<uint64_t> g_set_tag_for_frame_count{0u};
std::atomic<uint64_t> g_set_tag_legacy_count{0u};

#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_STREAMLINE_HEADERS
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
PFun_slSetTagForFrame* g_orig_slSetTagForFrame = nullptr;
PFun_slSetTag*         g_orig_slSetTag         = nullptr;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
PFun_slGetFeatureFunction* g_slGetFeatureFunction = nullptr;
void* g_target_slSetTagForFrame = nullptr;
void* g_target_slSetTag         = nullptr;

sl::Result HandleAugmentedTags(
    const sl::FrameToken* frame,
    const sl::ViewportHandle& viewport,
    const sl::ResourceTag* resources,
    uint32_t num_resources,
    sl::CommandBuffer* cmd_buffer)
{
    StreamlineHookConfig cfg_copy{};
    StreamlineDlss4Hook::RotorPassCallback cb_copy{};
    {
        std::lock_guard<std::mutex> lock(g_sl_mutex);
        cfg_copy = g_active_cfg;
        cb_copy  = g_rotor_cb;
    }

    std::vector<TagDescriptor> descriptors;
    descriptors.reserve(num_resources);
    for (uint32_t i = 0; i < num_resources; ++i) {
        descriptors.push_back(TagDescriptor{
            resources[i].resource,
            static_cast<uint32_t>(resources[i].type),
            static_cast<uint32_t>(resources[i].lifecycle)
        });
    }

    const TagAugmentPlan plan = BuildAugmentedTagPlan(descriptors.data(), num_resources, cfg_copy);
    if (plan.trigger_rotor_pass && cb_copy) {
        cb_copy(plan.hudless_resource, cfg_copy.reactive_mask_resource, cmd_buffer);
    }

    // Build augmented sl::ResourceTag array preserving all original struct metadata
    std::vector<sl::ResourceTag> out_tags;
    out_tags.reserve(plan.augmented_tags.size());
    for (uint32_t i = 0; i < num_resources; ++i) {
        sl::ResourceTag copy = resources[i];
        if (copy.type == sl::kBufferTypeReactiveMaskHint && plan.trigger_rotor_pass && cfg_copy.reactive_mask_resource) {
            copy.resource  = reinterpret_cast<sl::Resource*>(cfg_copy.reactive_mask_resource);
            copy.lifecycle = sl::ResourceLifecycle::eValidUntilPresent;
        }
        out_tags.push_back(copy);
    }

    if (plan.trigger_rotor_pass && !plan.saw_existing_reactive && cfg_copy.reactive_mask_resource) {
        out_tags.emplace_back(
            reinterpret_cast<sl::Resource*>(cfg_copy.reactive_mask_resource),
            sl::kBufferTypeReactiveMaskHint,
            sl::ResourceLifecycle::eValidUntilPresent);
    }
    if (plan.enable_ui_recomp && !plan.saw_ui_color_alpha && cfg_copy.ui_overlay_resource) {
        out_tags.emplace_back(
            reinterpret_cast<sl::Resource*>(cfg_copy.ui_overlay_resource),
            sl::kBufferTypeUIColorAndAlpha,
            sl::ResourceLifecycle::eValidUntilPresent);
    }

    if (frame && g_orig_slSetTagForFrame) {
        return g_orig_slSetTagForFrame(*frame, viewport, out_tags.data(),
                                       static_cast<uint32_t>(out_tags.size()), cmd_buffer);
    }
    if (g_orig_slSetTag) {
        return g_orig_slSetTag(viewport, out_tags.data(),
                               static_cast<uint32_t>(out_tags.size()), cmd_buffer);
    }
    return sl::Result::eErrorNotInitialized;
}

sl::Result Detour_slSetTagForFrame(
    const sl::FrameToken& frame,
    const sl::ViewportHandle& viewport,
    const sl::ResourceTag* resources,
    uint32_t num_resources,
    sl::CommandBuffer* cmd_buffer)
{
    g_set_tag_for_frame_count.fetch_add(1u, std::memory_order_relaxed);
    return HandleAugmentedTags(&frame, viewport, resources, num_resources, cmd_buffer);
}

sl::Result Detour_slSetTag(
    const sl::ViewportHandle& viewport,
    const sl::ResourceTag* tags,
    uint32_t num_tags,
    sl::CommandBuffer* cmd_buffer)
{
    g_set_tag_legacy_count.fetch_add(1u, std::memory_order_relaxed);
    return HandleAugmentedTags(nullptr, viewport, tags, num_tags, cmd_buffer);
}
#endif

} // namespace

bool StreamlineDlss4Hook::Install(const StreamlineHookConfig& cfg, RotorPassCallback on_rotor_pass) {
    {
        std::lock_guard<std::mutex> lock(g_sl_mutex);
        cfg_          = cfg;
        on_rotor_pass_ = on_rotor_pass;
        g_active_cfg  = cfg;
        g_rotor_cb    = std::move(on_rotor_pass);
    }

#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_STREAMLINE_HEADERS
    HMODULE hSl = GetModuleHandleW(L"sl.interposer.dll");
    if (!hSl) {
        return false; // Streamline not loaded (e.g., RDR2 uses direct nvngx_dlss.dll)
    }

    g_slGetFeatureFunction = reinterpret_cast<PFun_slGetFeatureFunction*>(
        reinterpret_cast<void*>(GetProcAddress(hSl, "slGetFeatureFunction")));

    const MH_STATUS init_st = MH_Initialize();
    if (init_st != MH_OK && init_st != MH_ERROR_ALREADY_INITIALIZED) {
        return false;
    }

    bool any_hooked = false;
    if (MH_CreateHookApiEx(L"sl.interposer.dll", "slSetTagForFrame",
                           reinterpret_cast<LPVOID>(&Detour_slSetTagForFrame),
                           reinterpret_cast<LPVOID*>(&g_orig_slSetTagForFrame),
                           &g_target_slSetTagForFrame) == MH_OK) {
        if (MH_EnableHook(g_target_slSetTagForFrame) == MH_OK) {
            any_hooked = true;
        }
    }
    if (MH_CreateHookApiEx(L"sl.interposer.dll", "slSetTag",
                           reinterpret_cast<LPVOID>(&Detour_slSetTag),
                           reinterpret_cast<LPVOID*>(&g_orig_slSetTag),
                           &g_target_slSetTag) == MH_OK) {
        if (MH_EnableHook(g_target_slSetTag) == MH_OK) {
            any_hooked = true;
        }
    }

    installed_.store(any_hooked, std::memory_order_release);
    return any_hooked;
#else
    // On non-Win32 builds (Linux unit test harness), state is configured without Win32 DLL detours.
    installed_.store(false, std::memory_order_release);
    return false;
#endif
}

void StreamlineDlss4Hook::Uninstall() {
#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_STREAMLINE_HEADERS
    if (g_target_slSetTagForFrame) {
        MH_DisableHook(g_target_slSetTagForFrame);
        MH_RemoveHook(g_target_slSetTagForFrame);
        g_target_slSetTagForFrame = nullptr;
        g_orig_slSetTagForFrame   = nullptr;
    }
    if (g_target_slSetTag) {
        MH_DisableHook(g_target_slSetTag);
        MH_RemoveHook(g_target_slSetTag);
        g_target_slSetTag = nullptr;
        g_orig_slSetTag   = nullptr;
    }
#endif
    {
        std::lock_guard<std::mutex> lock(g_sl_mutex);
        g_rotor_cb = nullptr;
    }
    installed_.store(false, std::memory_order_release);
}

void StreamlineDlss4Hook::UpdateConfig(const StreamlineHookConfig& cfg) noexcept {
    std::lock_guard<std::mutex> lock(g_sl_mutex);
    cfg_         = cfg;
    g_active_cfg = cfg;
}

DlssgRuntimeState StreamlineDlss4Hook::QueryRuntimeState() const noexcept {
    DlssgRuntimeState state{};
    state.set_tag_for_frame_calls = g_set_tag_for_frame_count.load(std::memory_order_relaxed);
    state.set_tag_legacy_calls    = g_set_tag_legacy_count.load(std::memory_order_relaxed);

#if defined(_WIN32) && REALDRONE_HAS_MINHOOK && REALDRONE_HAS_STREAMLINE_HEADERS
    if (g_slGetFeatureFunction) {
        void* fn_ptr = nullptr;
        if (g_slGetFeatureFunction(sl::kFeatureDLSS_G, "slDLSSGGetState", fn_ptr) == sl::Result::eOk && fn_ptr) {
            auto get_state = reinterpret_cast<PFun_slDLSSGGetState*>(fn_ptr);
            sl::ViewportHandle vp{0u};
            sl::DLSSGState sl_state{};
            if (get_state(vp, sl_state, nullptr) == sl::Result::eOk) {
                state.dlssg_active               = (sl_state.status == sl::DLSSGStatus::eOk);
                state.dynamic_mfg_supported      = (sl_state.bIsDynamicMFGSupported == sl::Boolean::eTrue);
                state.num_frames_to_generate_max = sl_state.numFramesToGenerateMax;
                state.inputs_completion_fence    = sl_state.inputsProcessingCompletionFence;
                state.last_inputs_fence_value    = sl_state.lastPresentInputsProcessingCompletionFenceValue;
            }
        }
    }
#endif
    return state;
}

} // namespace fpv::cp2077
