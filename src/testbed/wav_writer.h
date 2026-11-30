// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Standalone 48 kHz Stereo WAV Writer for Farassat 1A Testbed
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace fpv::testbed {

struct AudioWaveformStats {
    std::size_t num_frames = 0;
    double      rms_left = 0.0;
    double      rms_right = 0.0;
    float       peak_abs = 0.0f;
    std::size_t nan_or_inf_count = 0;
    std::size_t zero_crossings_left = 0;
};

inline AudioWaveformStats ComputeStereoStats(std::span<const float> interleaved_lr) noexcept {
    AudioWaveformStats stats{};
    const std::size_t frames = interleaved_lr.size() / 2;
    stats.num_frames = frames;
    if (frames == 0) {
        return stats;
    }

    double sum_sq_l = 0.0;
    double sum_sq_r = 0.0;
    float  prev_l   = interleaved_lr[0];

    for (std::size_t i = 0; i < frames; ++i) {
        const float l = interleaved_lr[2 * i];
        const float r = interleaved_lr[2 * i + 1];
        if (!std::isfinite(l) || !std::isfinite(r)) {
            ++stats.nan_or_inf_count;
            continue;
        }
        sum_sq_l += static_cast<double>(l) * static_cast<double>(l);
        sum_sq_r += static_cast<double>(r) * static_cast<double>(r);
        stats.peak_abs = std::max(stats.peak_abs, std::max(std::fabs(l), std::fabs(r)));
        if (i > 0 && ((prev_l < 0.0f && l >= 0.0f) || (prev_l >= 0.0f && l < 0.0f))) {
            ++stats.zero_crossings_left;
        }
        prev_l = l;
    }

    stats.rms_left  = std::sqrt(sum_sq_l / static_cast<double>(frames));
    stats.rms_right = std::sqrt(sum_sq_r / static_cast<double>(frames));
    return stats;
}

// Writes standard 16-bit PCM stereo RIFF WAVE (48 kHz default) with optional peak normalization.
inline bool WriteStereoWavPcm16(
    const std::string& path,
    std::span<const float> interleaved_lr,
    std::uint32_t sample_rate_hz = 48000u,
    bool normalize_to_minus_1dbfs = true)
{
    const std::size_t num_samples = interleaved_lr.size() & ~std::size_t{1};
    if (num_samples == 0) {
        return false;
    }

    float gain = 1.0f;
    if (normalize_to_minus_1dbfs) {
        float peak = 0.0f;
        for (std::size_t i = 0; i < num_samples; ++i) {
            if (std::isfinite(interleaved_lr[i])) {
                peak = std::max(peak, std::fabs(interleaved_lr[i]));
            }
        }
        if (peak > 1e-9f) {
            // -1 dBFS target (~0.89125f) preserves relative waveform without hard clipping
            gain = 0.89125f / peak;
        }
    }

    std::vector<std::int16_t> pcm(num_samples);
    for (std::size_t i = 0; i < num_samples; ++i) {
        float s = std::isfinite(interleaved_lr[i]) ? (interleaved_lr[i] * gain) : 0.0f;
        s = std::clamp(s, -1.0f, 1.0f);
        const long scaled = std::lround(static_cast<double>(s) * 32767.0);
        pcm[i] = static_cast<std::int16_t>(
            std::clamp<long>(scaled, std::numeric_limits<std::int16_t>::min(),
                             std::numeric_limits<std::int16_t>::max()));
    }

    const std::uint16_t num_channels   = 2u;
    const std::uint16_t bits_per_sample = 16u;
    const std::uint16_t block_align    = static_cast<std::uint16_t>(num_channels * (bits_per_sample / 8u));
    const std::uint32_t byte_rate      = sample_rate_hz * block_align;
    const std::uint32_t data_bytes     = static_cast<std::uint32_t>(pcm.size() * sizeof(std::int16_t));
    const std::uint32_t riff_size      = 36u + data_bytes;

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }

    auto write_u16 = [&](std::uint16_t v) {
        const char b[2] = {
            static_cast<char>(v & 0xFFu),
            static_cast<char>((v >> 8) & 0xFFu)
        };
        out.write(b, 2);
    };
    auto write_u32 = [&](std::uint32_t v) {
        const char b[4] = {
            static_cast<char>(v & 0xFFu),
            static_cast<char>((v >> 8) & 0xFFu),
            static_cast<char>((v >> 16) & 0xFFu),
            static_cast<char>((v >> 24) & 0xFFu)
        };
        out.write(b, 4);
    };

    out.write("RIFF", 4);
    write_u32(riff_size);
    out.write("WAVE", 4);

    out.write("fmt ", 4);
    write_u32(16u);            // PCM fmt chunk size
    write_u16(1u);             // AudioFormat = 1 (PCM)
    write_u16(num_channels);
    write_u32(sample_rate_hz);
    write_u32(byte_rate);
    write_u16(block_align);
    write_u16(bits_per_sample);

    out.write("data", 4);
    write_u32(data_bytes);
    out.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));

    return out.good();
}

} // namespace fpv::testbed
