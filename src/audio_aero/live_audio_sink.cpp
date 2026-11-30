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
    attr.maxlength = blk_bytes * 6u;
    attr.tlength   = blk_bytes * 2u; // ~10.6 ms target latency
    attr.prebuf    = static_cast<uint32_t>(-1);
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
    std::vector<float> buf(static_cast<std::size_t>(blk) * 2u, 0.0f);

    float cur_gain = 0.0f;
    const float gain_step = 1.0f / 240.0f; // 5 ms click-free mute/unmute ramp

    while (!stop_req_.load(std::memory_order_acquire)) {
        const uint64_t avail = ring_->write_frame.load(std::memory_order_acquire) -
                               ring_->read_frame.load(std::memory_order_relaxed);
        // If Core 14 jumped far ahead (e.g., after pause), fast-forward to keep latency < 25 ms
        if (avail > static_cast<uint64_t>(blk) * 6ULL) {
            const uint64_t target_r = ring_->write_frame.load(std::memory_order_acquire) -
                                      static_cast<uint64_t>(blk) * 2ULL;
            ring_->read_frame.store(target_r, std::memory_order_release);
        }

        const uint32_t popped = fpv::shm::ShmAudioRead(*ring_, buf.data(), blk);
        if (popped == 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        if (popped < blk) {
            std::memset(buf.data() + static_cast<std::size_t>(popped) * 2u,
                        0,
                        static_cast<std::size_t>(blk - popped) * 2u * sizeof(float));
        }

        const float target_gain = muted_.load(std::memory_order_acquire) ? 0.0f : cfg_.master_gain;
        for (uint32_t i = 0; i < blk; ++i) {
            if (cur_gain < target_gain) {
                cur_gain = std::min(target_gain, cur_gain + gain_step);
            } else if (cur_gain > target_gain) {
                cur_gain = std::max(target_gain, cur_gain - gain_step);
            }
            const float l = std::tanh(buf[2u * i + 0u] * cur_gain * 3.0f);
            const float r = std::tanh(buf[2u * i + 1u] * cur_gain * 3.0f);
            buf[2u * i + 0u] = l;
            buf[2u * i + 1u] = r;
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
