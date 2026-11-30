// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — Hot-Pluggable Linux Gamepad Pilot Input Implementation

#include "gamepad_input.h"
#include "radio_hid_input.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <linux/input-event-codes.h>
#include <linux/joystick.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace fpv::hil {

namespace {

std::string ToLowerAscii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

} // namespace

bool IsLikelyGamepadDeviceName(const std::string& name) noexcept {
    if (name.empty()) {
        return false;
    }
    const std::string low = ToLowerAscii(name);
    // Reject mice, keyboards, trackpads, tablets, consumer control endpoints,
    // and controller motion/IMU/gyro subdevices (e.g., DualSense Motion Sensors, Switch Pro IMU).
    static constexpr const char* kRejectTokens[] = {
        "mouse",
        "keyboard",
        "touchpad",
        "trackpad",
        "trackpoint",
        "trackball",
        "motion sensor",
        "accelerometer",
        "gyroscope",
        "consumer control",
        "system control",
        "stylus",
        "wacom",
        "tablet",
        " imu",
        "-imu",
        "_imu",
        "abko",
        "razer deathadder",
        "logitech g pro"
    };
    for (const char* tok : kRejectTokens) {
        if (low.find(tok) != std::string::npos) {
            return false;
        }
    }
    return true;
}

float ApplyGamepadStickCurve(float raw_norm, float deadband, float expo) noexcept {
    if (!std::isfinite(raw_norm)) {
        return 0.0f;
    }
    const float v  = std::clamp(raw_norm, -1.0f, 1.0f);
    const float db = std::clamp(deadband, 0.0f, 0.35f);
    const float av = std::fabs(v);
    if (av <= db) {
        return 0.0f;
    }
    const float rescaled = (av - db) / std::max(1.0f - db, 1e-4f);
    const float s        = (v < 0.0f) ? -rescaled : rescaled;
    const float e        = std::clamp(expo, 0.0f, 0.85f);
    return std::clamp(s * (1.0f - e) + (s * s * s) * e, -1.0f, 1.0f);
}

float MapGamepadThrottle(float raw_up_norm, GamepadThrottleMode mode, float hover_norm) noexcept {
    if (!std::isfinite(raw_up_norm)) {
        return (mode == GamepadThrottleMode::LinearFull) ? -1.0f : std::clamp(hover_norm, -0.80f, 0.50f);
    }
    const float u = std::clamp(raw_up_norm, -1.0f, 1.0f);
    if (mode == GamepadThrottleMode::LinearFull) {
        return u;
    }
    const float h = std::clamp(hover_norm, -0.80f, 0.50f);
    // Piece-wise smooth curve anchored at center = h:
    //   u = -1 -> -1.0 (0% throttle)
    //   u =  0 ->  h   (hover trim)
    //   u = +1 -> +1.0 (100% full punch)
    if (u >= 0.0f) {
        return std::clamp(h + u * (1.0f - h), -1.0f, 1.0f);
    }
    return std::clamp(h + u * (h + 1.0f), -1.0f, 1.0f);
}

float ComputeGamepadHoverNorm(float target_motor_hover_0_1, float motor_idle_0_1) noexcept {
    const float idle     = std::clamp(std::isfinite(motor_idle_0_1) ? motor_idle_0_1 : 0.055f, 0.0f, 0.30f);
    const float u_hover  = std::clamp(std::isfinite(target_motor_hover_0_1) ? target_motor_hover_0_1 : 0.244f,
                                      idle, 0.95f);
    const float stick_01 = (u_hover - idle) / std::max(1.0f - idle, 1e-4f);
    return std::clamp(2.0f * stick_01 - 1.0f, -0.80f, 0.50f);
}

GamepadInput::GamepadInput() noexcept : GamepadInput(GamepadConfig{}) {}

GamepadInput::GamepadInput(const GamepadConfig& cfg) noexcept
    : cfg_(cfg), armed_(cfg.start_armed), flight_mode_(cfg.start_mode) {
    UpdateMappedAxes();
}

GamepadInput::~GamepadInput() {
    Close();
}

void GamepadInput::SetConfig(const GamepadConfig& cfg) noexcept {
    cfg_ = cfg;
    UpdateMappedAxes();
}

void GamepadInput::SetFlightMode(GamepadFlightMode mode) noexcept {
    flight_mode_ = mode;
    UpdateMappedAxes();
}

void GamepadInput::GetMappedAetr(float out_aetr[4]) const noexcept {
    if (!out_aetr) return;
    for (int i = 0; i < 4; ++i) {
        out_aetr[i] = aetr_[i];
    }
}

void GamepadInput::ResolveAxisAndButtonMaps() {
#if defined(__linux__)
    ax_lx_ = 0;
    ax_ly_ = 1;
    ax_rx_ = (num_axes_ >= 5u) ? 3 : 2;
    ax_ry_ = (num_axes_ >= 5u) ? 4 : 3;

    btn_arm_     = 0;
    btn_rewind_  = 1;
    btn_respawn_ = 2;
    btn_angle_   = 3;
    btn_lb_      = 4;
    btn_rb_      = 5;
    btn_start_   = 7;

    if (fd_ < 0) {
        return;
    }

    uint8_t axmap[ABS_CNT]{};
    if (::ioctl(fd_, JSIOCGAXMAP, axmap) >= 0) {
        int found_lx = -1, found_ly = -1, found_rx = -1, found_ry = -1, found_z = -1, found_rz = -1;
        const int count = std::min<int>(num_axes_, 32);
        for (int i = 0; i < count; ++i) {
            switch (axmap[i]) {
                case ABS_X:  if (found_lx < 0) found_lx = i; break;
                case ABS_Y:  if (found_ly < 0) found_ly = i; break;
                case ABS_RX: if (found_rx < 0) found_rx = i; break;
                case ABS_RY: if (found_ry < 0) found_ry = i; break;
                case ABS_Z:  if (found_z  < 0) found_z  = i; break;
                case ABS_RZ: if (found_rz < 0) found_rz = i; break;
                default: break;
            }
        }
        if (found_lx >= 0) ax_lx_ = found_lx;
        if (found_ly >= 0) ax_ly_ = found_ly;
        // On Xbox / DualSense / Switch Pro Linux drivers, right stick is ABS_RX + ABS_RY.
        // On older HID gamepads without analog triggers, right stick may be ABS_Z + ABS_RZ.
        if (found_rx >= 0 && found_ry >= 0) {
            ax_rx_ = found_rx;
            ax_ry_ = found_ry;
        } else if (found_z >= 0 && found_rz >= 0) {
            ax_rx_ = found_z;
            ax_ry_ = found_rz;
        }
    }

    uint16_t btnmap[KEY_MAX - BTN_MISC + 1]{};
    if (::ioctl(fd_, JSIOCGBTNMAP, btnmap) >= 0) {
        const int count = std::min<int>(num_buttons_, 64);
        for (int i = 0; i < count; ++i) {
            switch (btnmap[i]) {
                case BTN_SOUTH: btn_arm_     = i; break; // A / Cross
                case BTN_EAST:  btn_rewind_  = i; break; // B / Circle
                case BTN_WEST:  btn_respawn_ = i; break; // X / Square
                case BTN_NORTH: btn_angle_   = i; break; // Y / Triangle
                case BTN_TL:    btn_lb_      = i; break; // LB / L1
                case BTN_TR:    btn_rb_      = i; break; // RB / R1
                case BTN_START: btn_start_   = i; break; // Start / Options
                default: break;
            }
        }
    }
#endif
}

bool GamepadInput::Open() {
    Close();
#if defined(__linux__)
    for (int idx = 0; idx < 16; ++idx) {
        char path[64]{};
        std::snprintf(path, sizeof(path), "/dev/input/js%d", idx);
        const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) {
            continue;
        }

        char name_buf[256]{};
        if (::ioctl(fd, JSIOCGNAME(sizeof(name_buf) - 1u), name_buf) < 0) {
            ::close(fd);
            continue;
        }
        name_buf[sizeof(name_buf) - 1u] = '\0';

        uint8_t axes = 0u, buttons = 0u;
        if (::ioctl(fd, JSIOCGAXES, &axes) < 0 || ::ioctl(fd, JSIOCGBUTTONS, &buttons) < 0) {
            ::close(fd);
            continue;
        }

        const std::string dev_name(name_buf);
        if (axes < 4u || buttons < 6u || !IsLikelyGamepadDeviceName(dev_name)) {
            ::close(fd);
            continue;
        }

        fd_          = fd;
        connected_   = true;
        device_name_ = dev_name;
        device_path_ = path;
        num_axes_    = axes;
        num_buttons_ = buttons;
        armed_       = cfg_.start_armed;
        flight_mode_ = cfg_.start_mode;
        std::memset(raw_axes_, 0, sizeof(raw_axes_));
        std::memset(raw_buttons_, 0, sizeof(raw_buttons_));
        ResolveAxisAndButtonMaps();

        // Drain initial synthetic JS_EVENT_INIT state without firing phantom edge triggers
        struct js_event ev{};
        while (true) {
            const ssize_t n = ::read(fd_, &ev, sizeof(ev));
            if (n == static_cast<ssize_t>(sizeof(ev))) {
                const uint8_t type = static_cast<uint8_t>(ev.type & ~JS_EVENT_INIT);
                if (type == JS_EVENT_AXIS && ev.number < 32u) {
                    raw_axes_[ev.number] = std::clamp(static_cast<float>(ev.value) / 32767.0f, -1.0f, 1.0f);
                } else if (type == JS_EVENT_BUTTON && ev.number < 64u) {
                    raw_buttons_[ev.number] = (ev.value != 0);
                }
                continue;
            }
            if (n < 0 && errno == EINTR) {
                continue;
            }
            break;
        }

        auto read_btn = [&](int i) -> bool {
            return (i >= 0 && i < 64) ? raw_buttons_[i] : false;
        };
        rewind_held_      = read_btn(btn_rewind_);
        prev_arm_btn_     = read_btn(btn_arm_) || read_btn(btn_start_);
        prev_mode_btn_    = read_btn(btn_angle_) || read_btn(btn_lb_);
        prev_respawn_btn_ = read_btn(btn_respawn_);
        prev_rb_btn_      = read_btn(btn_rb_);
        UpdateMappedAxes();
        return true;
    }
#endif
    return false;
}

void GamepadInput::Close() {
#if defined(__linux__)
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    connected_        = false;
    rewind_held_      = false;
    prev_arm_btn_     = false;
    prev_mode_btn_    = false;
    prev_respawn_btn_ = false;
    prev_rb_btn_      = false;
    std::memset(raw_axes_, 0, sizeof(raw_axes_));
    std::memset(raw_buttons_, 0, sizeof(raw_buttons_));
    device_name_.clear();
    device_path_.clear();
    UpdateMappedAxes();
}

void GamepadInput::UpdateMappedAxes() noexcept {
    auto read_ax = [&](int idx) -> float {
        if (idx < 0 || idx >= 32) return 0.0f;
        return raw_axes_[idx];
    };

    // Mode 2 standard FPV mapping in body FLU (+X forward, +Y left, +Z up):
    //   Right Stick X (+ax_rx)  -> Roll  (+omega_x = right wing down / roll RIGHT)
    //   Right Stick Y (-ax_ry)  -> Pitch (+omega_y = nose down / pitch FORWARD)
    //   Left Stick Y  (-ax_ly)  -> Throttle (+up; symmetric +/-1 in 3D mode, CenterHover in LEVEL/ACRO)
    //   Left Stick X  (-ax_lx)  -> Yaw   (-omega_z = CW / yaw RIGHT when pushed right!)
    float raw_roll  = read_ax(ax_rx_);
    float raw_pitch = -read_ax(ax_ry_);
    float raw_thr   = -read_ax(ax_ly_);
    float raw_yaw   = -read_ax(ax_lx_);

    if (cfg_.invert_roll)  raw_roll  = -raw_roll;
    if (cfg_.invert_pitch) raw_pitch = -raw_pitch;
    if (cfg_.invert_yaw)   raw_yaw   = -raw_yaw;

    aetr_[0] = ApplyGamepadStickCurve(raw_roll,  cfg_.stick_deadband, cfg_.stick_expo);
    aetr_[1] = ApplyGamepadStickCurve(raw_pitch, cfg_.stick_deadband, cfg_.stick_expo);
    if (flight_mode_ == GamepadFlightMode::Mode3D) {
        // True 3D bidirectional throttle: center = 0% deadband, up = +thrust, down = reverse thrust
        aetr_[2] = ApplyGamepadStickCurve(raw_thr, cfg_.stick_deadband, 0.15f);
    } else {
        aetr_[2] = MapGamepadThrottle(raw_thr, cfg_.throttle_mode, cfg_.hover_norm);
    }
    aetr_[3] = ApplyGamepadStickCurve(raw_yaw,   cfg_.stick_deadband, cfg_.stick_expo);
}

void GamepadInput::ProcessButtons(const bool* btn_rise_latched, GamepadPilotActions* out_actions) noexcept {
    auto read_btn = [&](int idx) -> bool {
        return (idx >= 0 && idx < 64) ? raw_buttons_[idx] : false;
    };
    auto read_latched = [&](int idx) -> bool {
        return (btn_rise_latched && idx >= 0 && idx < 64) ? btn_rise_latched[idx] : false;
    };

    const bool arm_now     = read_btn(btn_arm_) || read_btn(btn_start_);
    const bool mode_now    = read_btn(btn_angle_) || read_btn(btn_lb_);
    const bool rewind_now  = read_btn(btn_rewind_);
    const bool respawn_now = read_btn(btn_respawn_);
    const bool rb_now      = read_btn(btn_rb_);

    const bool arm_edge     = (arm_now && !prev_arm_btn_) ||
                              (!prev_arm_btn_ && (read_latched(btn_arm_) || read_latched(btn_start_)));
    const bool mode_edge    = (mode_now && !prev_mode_btn_) ||
                              (!prev_mode_btn_ && (read_latched(btn_angle_) || read_latched(btn_lb_)));
    const bool respawn_edge = (respawn_now && !prev_respawn_btn_) ||
                              (!prev_respawn_btn_ && read_latched(btn_respawn_));
    const bool rb_edge      = (rb_now && !prev_rb_btn_) ||
                              (!prev_rb_btn_ && read_latched(btn_rb_));

    if (arm_edge) {
        armed_ = !armed_;
    }
    if (mode_edge) {
        // Cycle: LEVEL -> ACRO -> 3D -> LEVEL
        if (flight_mode_ == GamepadFlightMode::Level)       flight_mode_ = GamepadFlightMode::Acro;
        else if (flight_mode_ == GamepadFlightMode::Acro)   flight_mode_ = GamepadFlightMode::Mode3D;
        else                                                flight_mode_ = GamepadFlightMode::Level;
        UpdateMappedAxes();
    }

    if (out_actions) {
        out_actions->rewind_held      = rewind_now;
        out_actions->rewind_edge_down = (rewind_now && !rewind_held_);
        out_actions->rewind_edge_up   = (!rewind_now && rewind_held_);
        out_actions->respawn_pressed  = respawn_edge;
        out_actions->overlay_pressed  = rb_edge;
        out_actions->arm_toggled      = arm_edge;
        out_actions->mode_changed     = mode_edge;
        out_actions->active_mode      = flight_mode_;
    }

    rewind_held_      = rewind_now;
    prev_arm_btn_     = arm_now;
    prev_mode_btn_    = mode_now;
    prev_respawn_btn_ = respawn_now;
    prev_rb_btn_      = rb_now;
}

void GamepadInput::ProcessSyntheticState(const float*         axes,
                                         int                  num_axes,
                                         const bool*          buttons,
                                         int                  num_buttons,
                                         GamepadPilotActions* out_actions) noexcept {
    if (out_actions) {
        *out_actions = GamepadPilotActions{};
    }
    if (axes && num_axes > 0) {
        const int n = std::min(num_axes, 32);
        for (int i = 0; i < n; ++i) {
            raw_axes_[i] = std::isfinite(axes[i]) ? std::clamp(axes[i], -1.0f, 1.0f) : 0.0f;
        }
    }
    if (buttons && num_buttons > 0) {
        const int n = std::min(num_buttons, 64);
        for (int i = 0; i < n; ++i) {
            raw_buttons_[i] = buttons[i];
        }
    }
    UpdateMappedAxes();
    ProcessButtons(nullptr, out_actions);
}

bool GamepadInput::PollOnce(GamepadPilotActions* out_actions) {
    if (out_actions) {
        *out_actions = GamepadPilotActions{};
    }
    if (!connected_) {
        return false;
    }

#if defined(__linux__)
    bool            btn_rise_latched[64]{};
    struct js_event ev{};
    while (true) {
        const ssize_t n = ::read(fd_, &ev, sizeof(ev));
        if (n == static_cast<ssize_t>(sizeof(ev))) {
            const bool    is_init = ((ev.type & JS_EVENT_INIT) != 0u);
            const uint8_t type    = static_cast<uint8_t>(ev.type & ~JS_EVENT_INIT);
            if (type == JS_EVENT_AXIS && ev.number < 32u) {
                raw_axes_[ev.number] = std::clamp(static_cast<float>(ev.value) / 32767.0f, -1.0f, 1.0f);
            } else if (type == JS_EVENT_BUTTON && ev.number < 64u) {
                const bool pressed = (ev.value != 0);
                if (!is_init && pressed && !raw_buttons_[ev.number]) {
                    btn_rise_latched[ev.number] = true;
                }
                raw_buttons_[ev.number] = pressed;
            }
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            break;
        }
        // Device unplugged or I/O error
        Close();
        return false;
    }

    UpdateMappedAxes();
    ProcessButtons(btn_rise_latched, out_actions);
    return true;
#else
    return false;
#endif
}

void GamepadInput::FillCrsfPacket(FpvCrsfPacket* out_pkt,
                                  uint8_t        lq_percent,
                                  uint8_t        rf_mode,
                                  int8_t         rssi_dbm,
                                  int8_t         snr_db,
                                  uint16_t       tx_mw) const noexcept {
    if (!out_pkt) {
        return;
    }
    for (uint32_t c = 0; c < FPV_CRSF_CHANNEL_COUNT; ++c) {
        out_pkt->ch_11bit[c] = FPV_CRSF_CHANNEL_MID;
    }
    out_pkt->ch_11bit[0] = NormalizedToCrsf11Bit(aetr_[0]); // Roll
    out_pkt->ch_11bit[1] = NormalizedToCrsf11Bit(aetr_[1]); // Pitch
    out_pkt->ch_11bit[2] = NormalizedToCrsf11Bit(aetr_[2]); // Throttle
    out_pkt->ch_11bit[3] = NormalizedToCrsf11Bit(aetr_[3]); // Yaw
    out_pkt->ch_11bit[4] = armed_ ? FPV_CRSF_CHANNEL_MAX : FPV_CRSF_CHANNEL_MIN; // AUX1: Arm
    out_pkt->ch_11bit[5] = (flight_mode_ == GamepadFlightMode::Level)
                               ? FPV_CRSF_CHANNEL_MAX : FPV_CRSF_CHANNEL_MIN;    // AUX2: LEVEL
    out_pkt->ch_11bit[6] = (flight_mode_ == GamepadFlightMode::Mode3D)
                               ? FPV_CRSF_CHANNEL_MAX : FPV_CRSF_CHANNEL_MIN;    // AUX3: 3D Bidirectional
    out_pkt->lq_percent  = lq_percent;
    out_pkt->rf_mode     = rf_mode;
    out_pkt->rssi_dbm    = rssi_dbm;
    out_pkt->snr_db      = snr_db;
    out_pkt->tx_power_mw = tx_mw;
}

} // namespace fpv::hil
