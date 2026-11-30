// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — Low-Latency Linux PipeWire / PulseAudio Live Audio Sink

#include "live_audio_sink.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__linux__) && defined(REALDRONE_WITH_PULSEAUDIO)
#include <pulse/error.h>
#include <pulse/simple.h>
#endif

namespace fpv::audio {

LiveAudioSink::~LiveAudioSink() {
    Stop();
}

bool LiveAudioSink::Start(fpv::shm::ShmAudioRing* ring, const LiveAudioConfig& cfg) {
    Stop();
    if (!ring) {
        return false;
    }

#if defined(__linux__) && defined(REALDRONE_WITH_PULSEAUDIO)
    pa_sample_spec ss{};
    ss.format   = PA_SAMPLE_FLOAT32LE;
    ss.rate     = (cfg.sample_rate_hz > 0u) ? cfg.sample_rate_hz : 48000u;
    ss.channels = 2u;

    const uint32_t blk_frames = std::clamp(cfg.block_frames, 64u, 2048u);
    const uint32_t blk_bytes  = blk_frames * 2u * static_cast<uint32_t>(sizeof(float));

    pa_buffer_attr attr{};
    attr.maxlength = blk_bytes * 10u;
    attr.tlength   = blk_bytes * 4u; // ~21.3 ms glitch-free PipeWire buffer
    attr.prebuf    = blk_bytes * 2u;
    attr.minreq    = blk_bytes;
    attr.fragsize  = static_cast<uint32_t>(-1);

    int err = 0;
    pa_simple* s = pa_simple_new(
        nullptr,
        "RealDrone-FPV",
        PA_STREAM_PLAYBACK,
        nullptr,
        cfg.stream_name.c_str(),
        &ss,
        nullptr,
        &attr,
        &err);
    if (!s) {
        backend_name_ = "unavailable";
        return false;
    }

    ring_         = ring;
    cfg_          = cfg;
    cfg_.block_frames = blk_frames;
    pa_handle_    = s;
    backend_name_ = "PipeWire/PulseAudio (48kHz stereo float32)";
    stop_req_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    thread_ = std::thread(&LiveAudioSink::PlaybackThreadMain, this);
    return true;
#else
    (void)cfg;
    backend_name_ = "disabled";
    return false;
#endif
}

void LiveAudioSink::Stop() {
    stop_req_.store(true, std::memory_order_release);
    if (thread_.joinable()) {
        thread_.join();
    }
    running_.store(false, std::memory_order_release);

#if defined(__linux__) && defined(REALDRONE_WITH_PULSEAUDIO)
    if (pa_handle_) {
        pa_simple* s = static_cast<pa_simple*>(pa_handle_);
        int err = 0;
        (void)pa_simple_flush(s, &err);
        pa_simple_free(s);
        pa_handle_ = nullptr;
    }
#endif
    ring_ = nullptr;
}

void LiveAudioSink::PlaybackThreadMain() {
#if defined(__linux__) && defined(REALDRONE_WITH_PULSEAUDIO)
    pa_simple* s = static_cast<pa_simple*>(pa_handle_);
    const uint32_t blk = cfg_.block_frames;
    const float fs_hz  = static_cast<float>((cfg_.sample_rate_hz > 0u) ? cfg_.sample_rate_hz : 48000u);
    std::vector<float> buf(static_cast<std::size_t>(blk) * 2u, 0.0f);

    const float safe_master_gain = std::isfinite(cfg_.master_gain)
                                       ? std::clamp(cfg_.master_gain, 0.0f, 1.5f)
                                       : 1.0f;
    float cur_gain = 0.0f;
    float last_l   = 0.0f;
    float last_r   = 0.0f;
    // ~8 ms click-free mute/unmute & resync ramp
    const float gain_step = std::max(safe_master_gain, 0.1f) / std::max(1.0f, 0.008f * fs_hz);

    while (!stop_req_.load(std::memory_order_acquire)) {
        const uint64_t w_now = ring_->write_frame.load(std::memory_order_acquire);
        const uint64_t r_now = ring_->read_frame.load(std::memory_order_relaxed);
        const uint64_t avail = (w_now >= r_now) ? (w_now - r_now) : 0ULL;

        // If Core 14 jumped far ahead (e.g., after pause), fast-forward cleanly & re-ramp from 0 to avoid pop
        if (avail > static_cast<uint64_t>(blk) * 10ULL) {
            ring_->read_frame.store(w_now - static_cast<uint64_t>(blk) * 3ULL, std::memory_order_release);
            cur_gain = 0.0f;
            continue;
        }

        const bool is_muted = muted_.load(std::memory_order_acquire);

        // Never pad partial reads with hard zeros (zero-gaps create 200 Hz static crackles!).
        // If muted while producer is paused (avail < blk), smoothly decay any residual tail to zero
        // and reset cur_gain so unmuting always ramps up click-free.
        if (avail < static_cast<uint64_t>(blk)) {
            if (is_muted) {
                if (cur_gain > 1e-4f || std::fabs(last_l) > 1e-4f || std::fabs(last_r) > 1e-4f) {
                    const float inv_blk = 1.0f / static_cast<float>(blk);
                    for (uint32_t i = 0; i < blk; ++i) {
                        const float fade = 1.0f - static_cast<float>(i + 1u) * inv_blk;
                        buf[2u * i + 0u] = last_l * fade;
                        buf[2u * i + 1u] = last_r * fade;
                    }
                    last_l   = 0.0f;
                    last_r   = 0.0f;
                    cur_gain = 0.0f;
                    int err  = 0;
                    if (pa_simple_write(s, buf.data(), buf.size() * sizeof(float), &err) < 0) {
                        break;
                    }
                    frames_played_.fetch_add(blk, std::memory_order_relaxed);
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(4));
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            continue;
        }

        const uint32_t popped = fpv::shm::ShmAudioRead(*ring_, buf.data(), blk);
        if (popped < blk) {
            continue;
        }

        const float target_gain = is_muted ? 0.0f : safe_master_gain;
        for (uint32_t i = 0; i < blk; ++i) {
            if (cur_gain < target_gain) {
                cur_gain = std::min(target_gain, cur_gain + gain_step);
            } else if (cur_gain > target_gain) {
                cur_gain = std::max(target_gain, cur_gain - gain_step);
            }
            const float raw_l = std::isfinite(buf[2u * i + 0u]) ? buf[2u * i + 0u] : 0.0f;
            const float raw_r = std::isfinite(buf[2u * i + 1u]) ? buf[2u * i + 1u] : 0.0f;
            const float l     = std::tanh(raw_l * cur_gain);
            const float r     = std::tanh(raw_r * cur_gain);
            buf[2u * i + 0u]  = l;
            buf[2u * i + 1u]  = r;
            last_l            = l;
            last_r            = r;
        }

        int err = 0;
        if (pa_simple_write(s, buf.data(), buf.size() * sizeof(float), &err) < 0) {
            break;
        }
        frames_played_.fetch_add(blk, std::memory_order_relaxed);
    }
#endif
}

} // namespace fpv::audio
