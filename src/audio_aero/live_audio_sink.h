// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — Low-Latency Linux PipeWire / PulseAudio Live Audio Sink
//
// Drains 48 kHz stereo Farassat 1A float32 audio frames from ShmAudioRing on a dedicated
// non-realtime playback thread so Core 14 (FarassatAudioCore14) never blocks on OS audio I/O.

#pragma once

#include "libfpv_hetero/shm_protocol.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>

namespace fpv::audio {

struct LiveAudioConfig {
    uint32_t sample_rate_hz = 48000u;
    uint32_t block_frames   = 256u;  // 5.33 ms @ 48 kHz
    float    master_gain    = 0.70f; // Safe headroom before soft tanh limiter
    std::string stream_name = "RealDrone-FPV Farassat-1A";
};

class LiveAudioSink {
public:
    LiveAudioSink() = default;
    ~LiveAudioSink();

    LiveAudioSink(const LiveAudioSink&)            = delete;
    LiveAudioSink& operator=(const LiveAudioSink&) = delete;

    // Starts draining ring -> host audio device (PipeWire via libpulse-simple on Linux).
    // Returns false cleanly if no audio backend is compiled in or no audio daemon is running.
    bool Start(fpv::shm::ShmAudioRing* ring, const LiveAudioConfig& cfg = {});
    void Stop();

    void SetMuted(bool muted) noexcept { muted_.store(muted, std::memory_order_release); }
    bool IsRunning() const noexcept { return running_.load(std::memory_order_acquire); }
    uint64_t FramesPlayed() const noexcept { return frames_played_.load(std::memory_order_relaxed); }
    const std::string& BackendName() const noexcept { return backend_name_; }

private:
    void PlaybackThreadMain();

    fpv::shm::ShmAudioRing* ring_ = nullptr;
    LiveAudioConfig         cfg_{};
    void*                   pa_handle_ = nullptr;
    std::string             backend_name_ = "none";

    std::atomic<bool>     running_{false};
    std::atomic<bool>     stop_req_{false};
    std::atomic<bool>     muted_{false};
    std::atomic<uint64_t> frames_played_{0ULL};
    std::thread           thread_;
};

} // namespace fpv::audio
