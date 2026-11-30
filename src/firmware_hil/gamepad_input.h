// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — Hot-Pluggable Linux Gamepad Pilot Input
//
// Supports Xbox One/Series, PlayStation DualSense/DS4, 8BitDo, Switch Pro, and
// generic evdev/joystick controllers via /dev/input/js* with automatic kernel
// axis/button map discovery (JSIOCGAXMAP / JSIOCGBTNMAP), mouse/keyboard
// rejection, Mode 2 FPV stick mapping, and spring-centered hover throttle curve.

#pragma once

#include <cstdint>
#include <string>

#include "libfpv_hetero/firmware_vtable.h"

namespace fpv::hil {

enum class GamepadThrottleMode : uint8_t {
    CenterHover = 0, // Spring-centered stick: center = hover (~24% motor duty on 5.1" 6S), down = 0%, up = 100%
    LinearFull  = 1  // Direct linear mapping: full-down = 0%, center = 50%, full-up = 100%
};

enum class GamepadFlightMode : uint8_t {
    Level  = 0, // Betaflight ANGLE self-leveling mode (AUX2)
    Acro   = 1, // Full rate freestyle ACRO mode
    Mode3D = 2  // True bidirectional 3D thrust (AUX3: center=0%, up=+thrust, down=-inverted thrust)
};

inline const char* GamepadFlightModeName(GamepadFlightMode m) noexcept {
    switch (m) {
        case GamepadFlightMode::Level:  return "LEVEL";
        case GamepadFlightMode::Acro:   return "ACRO";
        case GamepadFlightMode::Mode3D: return "3D";
        default:                        return "ACRO";
    }
}

struct GamepadPilotActions {
    bool              rewind_held      = false; // B / Circle held
    bool              rewind_edge_down = false;
    bool              rewind_edge_up   = false;
    bool              respawn_pressed  = false; // X / Square rising edge
    bool              overlay_pressed  = false; // RB / R1 rising edge
    bool              arm_toggled      = false; // A / Start rising edge
    bool              mode_changed     = false; // Y / LB rising edge
    GamepadFlightMode active_mode      = GamepadFlightMode::Level;
};

struct GamepadConfig {
    GamepadThrottleMode throttle_mode   = GamepadThrottleMode::CenterHover;
    float               hover_norm      = -0.62f; // 19.0% stick -> 23.45% motor duty w/ 5.5% idle (5.1" 6S u_hover=0.223..0.231)
    float               stick_deadband  = 0.06f;  // 6% center deadband for spring-centered sticks
    float               stick_expo      = 0.28f;  // Smooth cubic FPV stick expo
    bool                start_armed     = true;   // Ready to fly once F7 launches drone
    GamepadFlightMode   start_mode      = GamepadFlightMode::Level; // Y / LB cycles LEVEL -> ACRO -> 3D
    bool                invert_roll     = false;
    bool                invert_pitch    = false;
    bool                invert_yaw      = false;
};

// Rejects mice, keyboards, trackpads, and IMU/motion subdevices masquerading as /dev/input/js*.
bool IsLikelyGamepadDeviceName(const std::string& name) noexcept;

// Pure mapping helpers (unit-testable on any platform).
float ApplyGamepadStickCurve(float raw_norm, float deadband, float expo) noexcept;
float MapGamepadThrottle(float raw_up_norm, GamepadThrottleMode mode, float hover_norm) noexcept;
float ComputeGamepadHoverNorm(float target_motor_hover_0_1, float motor_idle_0_1 = 0.055f) noexcept;

class GamepadInput {
public:
    GamepadInput() noexcept;
    explicit GamepadInput(const GamepadConfig& cfg) noexcept;
    ~GamepadInput();

    GamepadInput(const GamepadInput&)            = delete;
    GamepadInput& operator=(const GamepadInput&) = delete;

    void SetConfig(const GamepadConfig& cfg) noexcept;
    const GamepadConfig& GetConfig() const noexcept { return cfg_; }

    // Attempts to open the first genuine gamepad under /dev/input/js0..js15.
    bool Open();
    void Close();

    // Non-blocking drain of pending kernel joystick events; handles disconnect automatically.
    // Returns true if currently connected.
    bool PollOnce(GamepadPilotActions* out_actions = nullptr);

    // Deterministic headless/unit-test injection exercising exact axis mapping & button edge logic.
    void ProcessSyntheticState(const float*         axes,
                               int                  num_axes,
                               const bool*          buttons,
                               int                  num_buttons,
                               GamepadPilotActions* out_actions = nullptr) noexcept;

    // Populate a C11 FpvCrsfPacket (AETR + AUX1 arm + AUX2 angle + AUX3 3D + AUX4 turtle).
    void FillCrsfPacket(FpvCrsfPacket* out_pkt,
                        uint8_t        lq_percent = 100u,
                        uint8_t        rf_mode    = 6u,
                        int8_t         rssi_dbm   = -52,
                        int8_t         snr_db     = 11,
                        uint16_t       tx_mw      = 100u) const noexcept;

    void               GetMappedAetr(float out_aetr[4]) const noexcept;
    bool               IsConnected() const noexcept { return connected_; }
    const std::string& DeviceName() const noexcept { return device_name_; }
    const std::string& DevicePath() const noexcept { return device_path_; }
    bool               IsArmed() const noexcept { return armed_; }
    GamepadFlightMode  FlightMode() const noexcept { return flight_mode_; }
    bool               IsAngleMode() const noexcept { return flight_mode_ == GamepadFlightMode::Level; }
    bool               Is3DMode() const noexcept { return flight_mode_ == GamepadFlightMode::Mode3D; }
    void               SetArmed(bool armed) noexcept { armed_ = armed; }
    void               SetFlightMode(GamepadFlightMode mode) noexcept;

private:
    void ResolveAxisAndButtonMaps();
    void UpdateMappedAxes() noexcept;
    void ProcessButtons(const bool* btn_rise_latched, GamepadPilotActions* out_actions) noexcept;

    GamepadConfig cfg_{};
    int           fd_        = -1;
    bool          connected_ = false;
    std::string   device_name_;
    std::string   device_path_;

    uint8_t num_axes_    = 0u;
    uint8_t num_buttons_ = 0u;

    // Resolved indices into raw_axes_[] / raw_buttons_[]
    int ax_lx_ = 0; // Yaw
    int ax_ly_ = 1; // Throttle
    int ax_rx_ = 3; // Roll
    int ax_ry_ = 4; // Pitch

    int btn_arm_     = 0;  // A / Cross (BTN_SOUTH)
    int btn_start_   = 7;  // Start / Options (BTN_START)
    int btn_angle_   = 3;  // Y / Triangle (BTN_NORTH)
    int btn_lb_      = 4;  // LB / L1 (BTN_TL)
    int btn_rewind_  = 1;  // B / Circle (BTN_EAST)
    int btn_respawn_ = 2;  // X / Square (BTN_WEST)
    int btn_rb_      = 5;  // RB / R1 (BTN_TR)

    float raw_axes_[32]{};
    bool  raw_buttons_[64]{};

    // Mapped AETR normalized [-1..+1]
    float             aetr_[4]{0.0f, 0.0f, -0.62f, 0.0f};
    bool              armed_            = true;
    GamepadFlightMode flight_mode_      = GamepadFlightMode::Level;
    bool              rewind_held_      = false;
    bool              prev_arm_btn_     = false;
    bool              prev_mode_btn_    = false;
    bool              prev_respawn_btn_ = false;
    bool              prev_rb_btn_      = false;
};

} // namespace fpv::hil
