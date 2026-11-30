// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Copyright (c) 2026 RealDrone-FPV (libfpv-hetero)
//
// Workstream 2.3: Real-Time CPU Farassat Formulation 1A Loading-Noise
// Synthesizer across 4 x Nb x 16 Compact Blade Dipoles using Inertial World-Frame
// dF/dt, Direct + Ground-Reflection Image Observer, (1 - M_r) Doppler Jacobian,
// 4-Tap Cubic Lagrange Forward-Splatting into a 65,536-Sample 48 kHz Stereo
// Circular Ring Buffer (AVX-512 + AVX2 + Scalar Fallback), plus ESC Stator Whine
// & Broadband Trailing-Edge Self-Noise.

#pragma once

#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"
#include "../physics_bemt/bemt_solver.h"
#include "../physics_bemt/rigid_body_imu.h"

#include <cstddef>
#include <cstdint>

namespace fpv::audio {

inline constexpr std::uint32_t kAudioRingSize = fpv::kAudioRingFrames; // 65,536 samples (~1.365 s @ 48 kHz)
inline constexpr std::uint32_t kAudioRingMask = kAudioRingSize - 1u;
inline constexpr double        kSourceRateHz  = static_cast<double>(fpv::kMasterPhysicsHz);   // 64,000 Hz
inline constexpr double        kOutputRateHz  = static_cast<double>(fpv::kAudioSampleRateHz); // 48,000 Hz

struct ObserverPose {
    fpv::Vec3d pos_world_m{0.0, -5.0, 1.7};      // Observer head center [m]
    fpv::Vec3d right_dir_world{1.0, 0.0, 0.0};   // Unit vector pointing to observer's right ear
    double     ear_separation_m        = 0.17;   // Inter-aural head width [m]
    double     ground_z_m              = 0.0;    // Ground reflection plane height [m]
    float      ground_reflection_coeff = 0.72f;  // Acoustic reflection coefficient R_g in [0, 0.95]
    bool       enable_ground_image     = true;
};

struct FarassatConfig {
    float speed_of_sound_mps    = fpv::kSpeedOfSoundMps; // 343.0 m/s
    float min_distance_m        = 0.08f;                 // Near-field singularity guard [m]
    float fullscale_pressure_pa = 3.2f;                  // Pa corresponding to ~0.76 output amplitude (soft-limited)
    float loading_noise_gain    = 1.0f;                  // Farassat 1A tonal + arm-pass + BVI prop bark gain
    float esc_whine_gain        = 0.20f;                 // Brushless stator whine gain (balanced ~12 dB under BPF)
    float broadband_te_gain     = 0.18f;                 // Trailing-edge broadband air-rush gain
    bool  enable_dc_blocker     = true;                  // 20 Hz DC blocker on drain
    bool  enable_soft_limiter   = true;                  // Smooth tanh limiter on drain
};

// Persistent previous-step world-frame dipole vectors & smoothed blade-local loads for click-free dF/dt
struct alignas(64) BladeDipoleHistory {
    alignas(64) float prev_Fx[fpv::kBemtStations];
    alignas(64) float prev_Fy[fpv::kBemtStations];
    alignas(64) float prev_Fz[fpv::kBemtStations];
    alignas(64) float prev_Mx[fpv::kBemtStations];
    alignas(64) float prev_My[fpv::kBemtStations];
    alignas(64) float prev_Mz[fpv::kBemtStations];
    alignas(64) float smooth_dT[fpv::kBemtStations];
    alignas(64) float smooth_dFt[fpv::kBemtStations];
};

struct Farassat1ASynthesizer {
    FarassatConfig     cfg{};
    BladeDipoleHistory hist[fpv::kMaxMotors][fpv::kMaxBladesPerRotor]{};
    fpv::Vec3d         prev_drone_pos_m{0.0, 0.0, 0.0};
    bool               initialized = false;

    std::uint64_t      source_step_64k = 0ULL;
    double             source_time_s   = 0.0;
    std::uint64_t      read_cursor_48k = 0ULL;

    // 65,536-sample 48 kHz stereo circular forward-splat ring (in acoustic Pascals)
    alignas(64) float  ring_L[kAudioRingSize]{};
    alignas(64) float  ring_R[kAudioRingSize]{};

    // Per-motor ESC whine electrical phases, 2-pole broadband filters & propwash bark envelope
    double             esc_elec_phase[fpv::kMaxMotors]{};
    float              bb_lp_state[fpv::kMaxMotors]{};
    float              bb_lp2_state[fpv::kMaxMotors]{};
    float              bb_hp_state[fpv::kMaxMotors]{};
    float              bark_env[fpv::kMaxMotors]{};
    float              bark_lp1[fpv::kMaxMotors]{};
    float              bark_lp2[fpv::kMaxMotors]{};
    float              bark_hp[fpv::kMaxMotors]{};
    std::uint64_t      rng_state = 0x51A7F10A48000ULL;

    // Stereo DC-blocker states on 48 kHz drain (pre-limiter static pressure + post-limiter asymmetry guard)
    float              dc_prev_x_L = 0.0f, dc_prev_y_L = 0.0f;
    float              dc_prev_x_R = 0.0f, dc_prev_y_R = 0.0f;
    float              post_dc_x_L = 0.0f, post_dc_y_L = 0.0f;
    float              post_dc_x_R = 0.0f, post_dc_y_R = 0.0f;

    // Diagnostics
    std::uint64_t      total_splats_accepted = 0ULL;
    std::uint64_t      total_splats_dropped  = 0ULL;
    float              last_peak_pa          = 0.0f;
};

// Initialize / reset synthesizer state & zero 65,536-sample stereo ring buffer
void InitFarassat1A(Farassat1ASynthesizer& synth, const FarassatConfig& cfg = FarassatConfig{}) noexcept;

// Step one 64 kHz (dt = 15.625 us) aeroacoustic emission pass directly from QuadPhysicsEngine64kHz.
// Evaluates all 4 x Nb x 16 compact blade dipoles (direct + ground image, L/R ears) plus
// ESC stator whine & broadband trailing-edge noise, forward-splatting via 4-tap cubic Lagrange.
void StepFarassat1A_64kHz(
    Farassat1ASynthesizer& synth,
    const fpv::aero::QuadPhysicsEngine64kHz& phys,
    const ObserverPose& obs) noexcept;

// Lower-level 64 kHz emission step from explicit state + BladeSpanSoA array (usable on Core 14)
void StepFarassat1A_64kHz(
    Farassat1ASynthesizer& synth,
    const fpv::DroneState6DOF& state,
    const fpv::SimPresetParams& preset,
    const fpv::aero::BladeSpanSoA rotors[fpv::kMaxMotors],
    const ObserverPose& obs) noexcept;

// Number of causally complete 48 kHz stereo frames ready to drain
std::size_t FarassatAvailableFrames48kHz(const Farassat1ASynthesizer& synth) noexcept;

// Drain up to max_frames of normalized interleaved stereo [L0, R0, L1, R1, ...] at 48 kHz
std::size_t FarassatReadStereo48kHz(
    Farassat1ASynthesizer& synth,
    float* out_interleaved_lr,
    std::size_t max_frames) noexcept;

// Drain ready 48 kHz stereo frames directly into canonical lock-free ShmAudioRing
std::size_t FarassatDrainToShmRing(
    Farassat1ASynthesizer& synth,
    fpv::shm::ShmAudioRing& shm_audio_ring,
    std::size_t max_frames = 1024u) noexcept;

// Active compiled SIMD backend label ("AVX-512", "AVX2", or "Scalar")
const char* GetFarassatSimdBackendName() noexcept;

} // namespace fpv::audio
