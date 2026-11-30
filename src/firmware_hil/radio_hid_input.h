// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — 1,000 Hz Raw USB HID Radio Poller
//
// Polls EdgeTX / OpenTX / ExpressLRS / RadioMaster / FrSky / TBS USB HID
// transmitters at 1,000 Hz via hidapi, Linux /dev/hidraw*, or Win32 HID,
// mapping 16 channels to normalized [-1, +1] and 11-bit CRSF [172..1811]
// with per-channel calibration, smooth deadband, and lock-free seqlock reads.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>

#include "libfpv_hetero/firmware_vtable.h"

namespace fpv::hil {

inline constexpr uint32_t kRadioNumChannels = 16u;
inline constexpr uint16_t kCrsfChannelMin   = 172u;
inline constexpr uint16_t kCrsfChannelMid   = 992u;
inline constexpr uint16_t kCrsfChannelMax   = 1811u;

enum class HidBackend : uint8_t {
    None        = 0,
    HidApi      = 1,
    LinuxHidraw = 2,
    Win32Hid    = 3,
    Synthetic   = 4
};

enum class HidReportFormat : uint8_t {
    AutoDetect           = 0,
    EdgeTx8Axis24Btn11b  = 1, // 8x uint16 [0..2047] + 3B (24 switch buttons)
    EdgeTx16ChUint16     = 2, // 16x uint16 [0..2047] (or [0..65535] via calibration)
    GenericSigned16Bit   = 3  // 16x int16 [-32768..32767]
};

enum class StickChannelOrder : uint8_t {
    AETR = 0, // Roll(0), Pitch(1), Throttle(2), Yaw(3) — Betaflight/CRSF default
    TAER = 1  // Throttle(0), Roll(1), Pitch(2), Yaw(3)
};

struct ChannelCalibration {
    float raw_min    = 0.0f;
    float raw_center = 1024.0f;
    float raw_max    = 2047.0f;
    float deadband   = 0.0f;  // Normalized [0, 0.25] centered deadband
    bool  inverted   = false;
};

struct HidDeviceMatch {
    uint16_t    vid = 0;
    uint16_t    pid = 0;
    std::string path;
    std::string product_name;
};

struct alignas(64) RadioSnapshot {
    float    normalized[kRadioNumChannels]{};
    uint16_t crsf_11bit[kRadioNumChannels]{};
    uint64_t timestamp_ns = 0;
    uint64_t poll_count   = 0;
    bool     connected    = false;
};

// Known FPV transmitter USB VID/PID recognition (EdgeTX/OpenTX/FrSky/RadioMaster/TBS/ELRS)
bool IsKnownFpvRadioVidPid(uint16_t vid, uint16_t pid) noexcept;
// Consumer gamepad vendor IDs excluded from generic HID radio fallback (handled by GamepadInput)
bool IsKnownConsumerGamepadVid(uint16_t vid) noexcept;

// Pure mathematical conversions (exact Betaflight CRSF 11-bit scale: 172..992..1811)
uint16_t NormalizedToCrsf11Bit(float norm) noexcept;
float    Crsf11BitToNormalized(uint16_t crsf) noexcept;
float    ApplyChannelCalibration(float raw_val, const ChannelCalibration& cal) noexcept;

// Parses raw EdgeTX/OpenTX/generic HID report bytes into 16 raw channel values.
bool ParseRadioHidReport(const uint8_t* report,
                         size_t         len,
                         HidReportFormat fmt,
                         float          out_raw[kRadioNumChannels]) noexcept;

class RadioHidInput {
public:
    RadioHidInput();
    ~RadioHidInput();

    RadioHidInput(const RadioHidInput&)            = delete;
    RadioHidInput& operator=(const RadioHidInput&) = delete;

    // Configure channel calibration, stick order, and report format before/during polling.
    void SetChannelCalibration(uint32_t ch, const ChannelCalibration& cal) noexcept;
    ChannelCalibration GetChannelCalibration(uint32_t ch) const noexcept;
    void SetStickOrder(StickChannelOrder order) noexcept;
    void SetReportFormat(HidReportFormat fmt) noexcept;
    void SetTargetPollRateHz(uint32_t hz) noexcept;

    // Open first matching EdgeTX/ELRS USB HID radio (or specific VID/PID if non-zero).
    // Returns true if a physical USB HID device was opened.
    bool Open(uint16_t preferred_vid = 0, uint16_t preferred_pid = 0);

    // Start / stop background 1,000 Hz non-blocking USB HID polling thread.
    bool StartPollingThread();
    void StopPollingThread();
    void Close();

    // Performs one non-blocking poll drain (returns true if a new report was read).
    bool PollOnce();

    // Headless / synthetic test injection paths (exercise exact calibration & CRSF pipeline).
    bool InjectRawHidReport(const uint8_t* report, size_t len, uint64_t timestamp_ns = 0);
    void InjectNormalizedChannels(const float norm[kRadioNumChannels], uint64_t timestamp_ns = 0);

    // Lock-free seqlock snapshot read safe for Core 9 realtime thread.
    RadioSnapshot ReadSnapshot() const noexcept;

    // Populate a C11 FpvCrsfPacket from the latest lock-free snapshot.
    void FillCrsfPacket(FpvCrsfPacket* out_pkt,
                        uint8_t        lq_percent = 100u,
                        uint8_t        rf_mode    = 6u,
                        int8_t         rssi_dbm   = -55,
                        int8_t         snr_db     = 10,
                        uint16_t       tx_mw      = 100u) const noexcept;

    HidBackend ActiveBackend() const noexcept { return backend_; }
    bool       IsOpen() const noexcept { return is_open_.load(std::memory_order_acquire); }
    const HidDeviceMatch& DeviceInfo() const noexcept { return device_info_; }

private:
    void PublishRawChannels(const float raw[kRadioNumChannels], uint64_t timestamp_ns) noexcept;
    void PublishSnapshot(const RadioSnapshot& snap) noexcept;
    void PollThreadMain();
    static uint64_t MonotonicNowNs() noexcept;

    // Platform backend handle
    [[maybe_unused]] void* hid_handle_ = nullptr; // hid_device* (hidapi) or Win32 HANDLE
    [[maybe_unused]] int   hidraw_fd_  = -1;      // Linux /dev/hidraw* fd
    HidBackend     backend_    = HidBackend::None;
    HidDeviceMatch device_info_{};

    ChannelCalibration cal_[kRadioNumChannels]{};
    StickChannelOrder  stick_order_   = StickChannelOrder::AETR;
    HidReportFormat    report_format_ = HidReportFormat::AutoDetect;
    uint32_t           poll_rate_hz_  = 1000u;

    std::atomic<bool>     is_open_{false};
    std::atomic<bool>     running_{false};
    std::thread           poll_thread_;
    std::atomic<uint64_t> poll_counter_{0};

    // Seqlock-protected snapshot (even seq = stable, odd seq = writer active)
    alignas(64) mutable std::atomic<uint64_t> seq_{0};
    alignas(64) RadioSnapshot                 snapshot_{};
};

} // namespace fpv::hil
