// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — 1,000 Hz Raw USB HID Radio Poller

#include "radio_hid_input.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(REALDRONE_WITH_HIDAPI)
#include <hidapi/hidapi.h>
#endif

#if defined(__linux__)
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/hidraw.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <hidsdi.h>
#include <setupapi.h>
#include <mmsystem.h>
#endif

namespace fpv::hil {

namespace {

inline uint16_t ReadLe16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

inline int16_t ReadLeS16(const uint8_t* p) noexcept {
    return static_cast<int16_t>(ReadLe16(p));
}

#if defined(__linux__) && !defined(REALDRONE_WITH_HIDAPI)
// Minimal HID report descriptor scanner checking Usage Page 0x01 (Generic Desktop)
// with Usage 0x04 (Joystick — excluding 0x05 Game Pad which belongs to GamepadInput).
bool DescriptorIsHidJoystick(const uint8_t* desc, uint32_t size) noexcept {
    bool in_generic_desktop = false;
    uint32_t i = 0;
    while (i < size) {
        const uint8_t prefix = desc[i++];
        if (prefix == 0xFEu) {
            // Long item
            if (i + 1u >= size) break;
            const uint8_t data_size = desc[i];
            i += 2u + data_size;
            continue;
        }
        const uint32_t b_size_code = prefix & 0x03u;
        const uint32_t b_size      = (b_size_code == 3u) ? 4u : b_size_code;
        const uint32_t b_type      = (prefix >> 2u) & 0x03u;
        const uint32_t b_tag       = (prefix >> 4u) & 0x0Fu;
        if (i + b_size > size) break;

        uint32_t val = 0;
        for (uint32_t b = 0; b < b_size; ++b) {
            val |= static_cast<uint32_t>(desc[i + b]) << (8u * b);
        }
        i += b_size;

        // Global item (type == 1), tag 0 = Usage Page
        if (b_type == 1u && b_tag == 0u) {
            in_generic_desktop = (val == 0x01u);
        }
        // Local item (type == 2), tag 0 = Usage (0x04 = Joystick only)
        if (b_type == 2u && b_tag == 0u && in_generic_desktop) {
            if (val == 0x04u) {
                return true;
            }
        }
    }
    return false;
}
#endif

} // namespace

bool IsKnownFpvRadioVidPid(uint16_t vid, uint16_t pid) noexcept {
    // OpenTX / EdgeTX / RadioMaster / Jumper USB Joystick (pid.codes 1209:4F54 & 4F55)
    if (vid == 0x1209u && (pid == 0x4F54u || pid == 0x4F55u)) return true;
    // FrSky Taranis / Horus / STM32 USB Joystick
    if (vid == 0x0483u && (pid == 0x5710u || pid == 0x5720u)) return true;
    // TBS Tango 2 / Mambo USB HID Joystick
    if (vid == 0x16D0u && (pid == 0x0F90u || pid == 0x0F91u)) return true;
    // BetaFPV LiteRadio / ExpressLRS USB HID Joystick
    if (vid == 0x0483u && pid == 0x572Au) return true;
    if (vid == 0x1209u && pid == 0x5740u) return true;
    return false;
}

bool IsKnownConsumerGamepadVid(uint16_t vid) noexcept {
    switch (vid) {
        case 0x045Eu: // Microsoft (Xbox 360 / One / Series)
        case 0x054Cu: // Sony (DualShock 4 / DualSense / Edge)
        case 0x057Eu: // Nintendo (Switch Pro / Joy-Con)
        case 0x2DC8u: // 8BitDo
        case 0x28DEu: // Valve (Steam Controller / Steam Deck)
        case 0x046Du: // Logitech (F310/F710 gamepads & gaming mice)
        case 0x0E6Fu: // PDP Xbox controllers
        case 0x20D6u: // PowerA controllers
        case 0x0F0Du: // Hori controllers
        case 0x1532u: // Razer
            return true;
        default:
            return false;
    }
}

uint16_t NormalizedToCrsf11Bit(float norm) noexcept {
    const float clamped = std::clamp(norm, -1.0f, 1.0f);
    // Exact Betaflight CRSF 11-bit mapping:
    //   -1.0f -> 172 (CRSF_CHANNEL_VALUE_1000)
    //    0.0f -> 992 (CRSF_CHANNEL_VALUE_MID)
    //   +1.0f -> 1811 (CRSF_CHANNEL_VALUE_2000)
    // Split around center 992 so 0.0f maps exactly to 992, -1.0f -> 172, +1.0f -> 1811.
    const float scaled = (clamped >= 0.0f)
                             ? (static_cast<float>(kCrsfChannelMid) +
                                clamped * static_cast<float>(kCrsfChannelMax - kCrsfChannelMid))
                             : (static_cast<float>(kCrsfChannelMid) +
                                clamped * static_cast<float>(kCrsfChannelMid - kCrsfChannelMin));
    const int rounded = static_cast<int>(std::lround(scaled));
    return static_cast<uint16_t>(std::clamp<int>(rounded, kCrsfChannelMin, kCrsfChannelMax));
}

float Crsf11BitToNormalized(uint16_t crsf) noexcept {
    const uint16_t c = std::clamp<uint16_t>(crsf, kCrsfChannelMin, kCrsfChannelMax);
    if (c >= kCrsfChannelMid) {
        return static_cast<float>(c - kCrsfChannelMid) /
               static_cast<float>(kCrsfChannelMax - kCrsfChannelMid);
    }
    return -static_cast<float>(kCrsfChannelMid - c) /
           static_cast<float>(kCrsfChannelMid - kCrsfChannelMin);
}

float ApplyChannelCalibration(float raw_val, const ChannelCalibration& cal) noexcept {
    if (!std::isfinite(raw_val)) {
        return 0.0f;
    }
    float norm = 0.0f;
    if (raw_val >= cal.raw_center) {
        const float hi_span = std::max(cal.raw_max - cal.raw_center, 1e-6f);
        norm = (raw_val - cal.raw_center) / hi_span;
    } else {
        const float lo_span = std::max(cal.raw_center - cal.raw_min, 1e-6f);
        norm = (raw_val - cal.raw_center) / lo_span;
    }
    norm = std::clamp(norm, -1.0f, 1.0f);

    if (cal.inverted) {
        norm = -norm;
    }

    const float db = std::clamp(cal.deadband, 0.0f, 0.45f);
    if (db > 0.0f) {
        const float mag = std::fabs(norm);
        if (mag <= db) {
            norm = 0.0f;
        } else {
            const float rescaled = (mag - db) / (1.0f - db);
            norm = (norm < 0.0f) ? -rescaled : rescaled;
        }
    }
    return std::clamp(norm, -1.0f, 1.0f);
}

bool ParseRadioHidReport(const uint8_t*  report,
                         size_t          len,
                         HidReportFormat fmt,
                         float           out_raw[kRadioNumChannels]) noexcept {
    if (!report || !out_raw || len < 8u) return false;

    for (uint32_t i = 0; i < kRadioNumChannels; ++i) {
        out_raw[i] = 1024.0f;
    }

    // Handle optional leading HID Report ID byte (e.g., 20B -> 19B or 33B -> 32B)
    const uint8_t* payload = report;
    size_t         plen    = len;
    if (fmt == HidReportFormat::AutoDetect) {
        if (len == 20u) {
            payload = report + 1u;
            plen    = 19u;
            fmt     = HidReportFormat::EdgeTx8Axis24Btn11b;
        } else if (len == 19u) {
            fmt = HidReportFormat::EdgeTx8Axis24Btn11b;
        } else if (len == 33u) {
            payload = report + 1u;
            plen    = 32u;
            fmt     = HidReportFormat::EdgeTx16ChUint16;
        } else if (len == 32u) {
            fmt = HidReportFormat::EdgeTx16ChUint16;
        } else if (len >= 16u) {
            fmt = HidReportFormat::EdgeTx8Axis24Btn11b;
        } else {
            return false;
        }
    } else if ((fmt == HidReportFormat::EdgeTx8Axis24Btn11b && len == 20u) ||
               ((fmt == HidReportFormat::EdgeTx16ChUint16 || fmt == HidReportFormat::GenericSigned16Bit) &&
                len == 33u)) {
        payload = report + 1u;
        plen    = len - 1u;
    }

    switch (fmt) {
        case HidReportFormat::EdgeTx8Axis24Btn11b: {
            // Standard EdgeTX / OpenTX HID layout:
            //   Bytes 0..2  : 24 button bits (mapped to AUX channels 8..15) OR
            //   Bytes 3..18 : 8 x uint16_t axes [0..2047] (classic OpenTX 19B report)
            // Note: EdgeTX classic sends 3 button bytes first (bytes 0..2), then 8x uint16 axes (bytes 3..18).
            // Some USB stacks send 8x uint16 axes first (bytes 0..15) then 3 button bytes (bytes 16..18).
            // Detect automatically: in classic OpenTX [3B buttons][16B axes], all 8 axes at offset 3 are <= 2047
            // (high 5 bits zero), whereas offset 0 interprets button bytes into axis 0/1.
            bool buttons_first = false;
            if (plen >= 19u) {
                bool     valid_at_3     = true;
                bool     valid_at_0     = true;
                uint32_t mid_like_at_3  = 0u;
                uint32_t mid_like_at_0  = 0u;
                for (uint32_t a = 0; a < 8u; ++a) {
                    const uint16_t v3 = ReadLe16(payload + 3u + a * 2u);
                    const uint16_t v0 = ReadLe16(payload + a * 2u);
                    if (v3 > 2048u) valid_at_3 = false;
                    if (v0 > 2048u) valid_at_0 = false;
                    if (v3 >= 64u && v3 <= 2047u) ++mid_like_at_3;
                    if (v0 >= 64u && v0 <= 2047u) ++mid_like_at_0;
                }
                if (valid_at_3 && !valid_at_0) {
                    buttons_first = true;
                } else if (!valid_at_3 && valid_at_0) {
                    buttons_first = false;
                } else if (valid_at_3 && valid_at_0) {
                    // When all axes sit near 1024 (0x0400), shifted reads produce tiny values (0..7);
                    // classic EdgeTX/OpenTX is buttons-first unless offset 0 clearly holds real sticks.
                    buttons_first = (mid_like_at_3 >= mid_like_at_0);
                }
            }

            const uint8_t* axes_ptr = buttons_first ? (payload + 3u) : payload;
            const uint8_t* btn_ptr  = buttons_first ? payload : (plen >= 19u ? (payload + 16u) : nullptr);

            const uint32_t n_axes = static_cast<uint32_t>(
                std::min<size_t>(8u, (plen - (buttons_first ? 3u : 0u)) / 2u));
            for (uint32_t a = 0; a < n_axes; ++a) {
                out_raw[a] = static_cast<float>(ReadLe16(axes_ptr + a * 2u));
            }
            if (btn_ptr != nullptr) {
                const uint32_t btn_bits = static_cast<uint32_t>(btn_ptr[0]) |
                                          (static_cast<uint32_t>(btn_ptr[1]) << 8u) |
                                          (static_cast<uint32_t>(btn_ptr[2]) << 16u);
                for (uint32_t k = 0; k < 8u; ++k) {
                    const bool pressed = ((btn_bits >> k) & 1u) != 0u;
                    out_raw[8u + k]    = pressed ? 2047.0f : 0.0f;
                }
            }
            return true;
        }
        case HidReportFormat::EdgeTx16ChUint16: {
            if (plen < 32u) return false;
            for (uint32_t ch = 0; ch < kRadioNumChannels; ++ch) {
                out_raw[ch] = static_cast<float>(ReadLe16(payload + ch * 2u));
            }
            return true;
        }
        case HidReportFormat::GenericSigned16Bit: {
            if (plen < 32u) return false;
            for (uint32_t ch = 0; ch < kRadioNumChannels; ++ch) {
                out_raw[ch] = static_cast<float>(ReadLeS16(payload + ch * 2u));
            }
            return true;
        }
        case HidReportFormat::AutoDetect:
            return false;
    }
    return false;
}

RadioHidInput::RadioHidInput() {
    for (uint32_t i = 0; i < kRadioNumChannels; ++i) {
        cal_[i] = ChannelCalibration{};
        // Default throttle low (-1.0), sticks centered (0.0), AUX switches low (-1.0)
        const float def_norm    = (i == 2u || i >= 4u) ? -1.0f : 0.0f;
        snapshot_.normalized[i] = def_norm;
        snapshot_.crsf_11bit[i] = NormalizedToCrsf11Bit(def_norm);
    }
}

RadioHidInput::~RadioHidInput() {
    Close();
}

void RadioHidInput::SetChannelCalibration(uint32_t ch, const ChannelCalibration& cal) noexcept {
    if (ch < kRadioNumChannels) {
        cal_[ch] = cal;
    }
}

ChannelCalibration RadioHidInput::GetChannelCalibration(uint32_t ch) const noexcept {
    return (ch < kRadioNumChannels) ? cal_[ch] : ChannelCalibration{};
}

void RadioHidInput::SetStickOrder(StickChannelOrder order) noexcept {
    stick_order_ = order;
}

void RadioHidInput::SetReportFormat(HidReportFormat fmt) noexcept {
    report_format_ = fmt;
}

void RadioHidInput::SetTargetPollRateHz(uint32_t hz) noexcept {
    poll_rate_hz_ = std::clamp(hz, 100u, 2000u);
}

uint64_t RadioHidInput::MonotonicNowNs() noexcept {
#if defined(__linux__)
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
#elif defined(_WIN32)
    static LARGE_INTEGER freq = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    return static_cast<uint64_t>((static_cast<long double>(now.QuadPart) * 1e9L) /
                                 static_cast<long double>(freq.QuadPart));
#else
    return 0ULL;
#endif
}

bool RadioHidInput::Open(uint16_t preferred_vid, uint16_t preferred_pid) {
    Close();

#if defined(REALDRONE_WITH_HIDAPI)
    if (hid_init() == 0) {
        hid_device_info* devs   = hid_enumerate(preferred_vid, preferred_pid);
        hid_device_info* chosen = nullptr;

        for (hid_device_info* cur = devs; cur != nullptr; cur = cur->next) {
            const bool exact_match = (preferred_vid != 0u && cur->vendor_id == preferred_vid &&
                                      (preferred_pid == 0u || cur->product_id == preferred_pid));
            const bool known_radio = IsKnownFpvRadioVidPid(cur->vendor_id, cur->product_id);
            const bool is_joystick = (preferred_vid == 0u) &&
                                     (cur->usage_page == 0x01u && cur->usage == 0x04u) &&
                                     !IsKnownConsumerGamepadVid(cur->vendor_id);
            if (exact_match || known_radio) {
                chosen = cur;
                break;
            }
            if (!chosen && is_joystick) {
                chosen = cur;
            }
        }

        if (chosen && chosen->path) {
            hid_device* handle = hid_open_path(chosen->path);
            if (handle) {
                hid_set_nonblocking(handle, 1);
                hid_handle_       = handle;
                backend_          = HidBackend::HidApi;
                device_info_.vid  = chosen->vendor_id;
                device_info_.pid  = chosen->product_id;
                device_info_.path = chosen->path;
                if (chosen->product_string) {
                    std::string ascii;
                    for (const wchar_t* w = chosen->product_string; *w != L'\0'; ++w) {
                        ascii.push_back((*w >= 32 && *w < 127) ? static_cast<char>(*w) : '?');
                    }
                    device_info_.product_name = std::move(ascii);
                }
                hid_free_enumeration(devs);
                is_open_.store(true, std::memory_order_release);
                return true;
            }
        }
        hid_free_enumeration(devs);
    }
#elif defined(__linux__)
    DIR* dir = opendir("/dev");
    if (dir != nullptr) {
        int            best_fd    = -1;
        HidDeviceMatch best_match{};
        bool           found_known = false;

        struct dirent* ent = nullptr;
        while ((ent = readdir(dir)) != nullptr) {
            if (std::strncmp(ent->d_name, "hidraw", 6) != 0) continue;
            const std::string dev_path = std::string("/dev/") + ent->d_name;
            const int fd = open(dev_path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) continue;

            struct hidraw_devinfo info {};
            if (ioctl(fd, HIDIOCGRAWINFO, &info) < 0) {
                close(fd);
                continue;
            }

            const uint16_t vid = static_cast<uint16_t>(info.vendor & 0xFFFF);
            const uint16_t pid = static_cast<uint16_t>(info.product & 0xFFFF);

            const bool exact_match = (preferred_vid != 0u && vid == preferred_vid &&
                                      (preferred_pid == 0u || pid == preferred_pid));
            const bool known_radio = IsKnownFpvRadioVidPid(vid, pid);

            bool is_joystick = false;
            if (!exact_match && !known_radio && preferred_vid == 0u && !IsKnownConsumerGamepadVid(vid)) {
                int rdesc_size = 0;
                if (ioctl(fd, HIDIOCGRDESCSIZE, &rdesc_size) >= 0 && rdesc_size > 0 &&
                    rdesc_size <= HID_MAX_DESCRIPTOR_SIZE) {
                    struct hidraw_report_descriptor rdesc {};
                    rdesc.size = static_cast<uint32_t>(rdesc_size);
                    if (ioctl(fd, HIDIOCGRDESC, &rdesc) >= 0) {
                        is_joystick = DescriptorIsHidJoystick(rdesc.value, rdesc.size);
                    }
                }
            }

            if (exact_match || known_radio || (is_joystick && best_fd < 0)) {
                char name_buf[256]{};
                if (ioctl(fd, HIDIOCGRAWNAME(sizeof(name_buf) - 1u), name_buf) < 0) {
                    name_buf[0] = '\0';
                }
                if (best_fd >= 0) close(best_fd);
                best_fd                 = fd;
                best_match.vid          = vid;
                best_match.pid          = pid;
                best_match.path         = dev_path;
                best_match.product_name = name_buf;
                if (exact_match || known_radio) {
                    found_known = true;
                    break;
                }
            } else {
                close(fd);
            }
        }
        closedir(dir);

        if (best_fd >= 0) {
            (void)found_known;
            hidraw_fd_   = best_fd;
            backend_     = HidBackend::LinuxHidraw;
            device_info_ = std::move(best_match);
            is_open_.store(true, std::memory_order_release);
            return true;
        }
    }
#elif defined(_WIN32)
    GUID hid_guid{};
    HidD_GetHidGuid(&hid_guid);
    HDEVINFO dev_info = SetupDiGetClassDevsW(&hid_guid, nullptr, nullptr,
                                             DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
    if (dev_info != INVALID_HANDLE_VALUE) {
        SP_DEVICE_INTERFACE_DATA if_data{};
        if_data.cbSize = sizeof(if_data);
        for (DWORD idx = 0; SetupDiEnumDeviceInterfaces(dev_info, nullptr, &hid_guid, idx, &if_data); ++idx) {
            DWORD req_size = 0;
            SetupDiGetDeviceInterfaceDetailW(dev_info, &if_data, nullptr, 0, &req_size, nullptr);
            if (req_size == 0) continue;
            std::string detail_buf(req_size, '\0');
            auto* detail   = reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_W*>(detail_buf.data());
            detail->cbSize = sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W);
            if (!SetupDiGetDeviceInterfaceDetailW(dev_info, &if_data, detail, req_size, nullptr, nullptr)) {
                continue;
            }
            HANDLE h = CreateFileW(detail->DevicePath, GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                   OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
            if (h == INVALID_HANDLE_VALUE) continue;

            HIDD_ATTRIBUTES attrs{};
            attrs.Size = sizeof(attrs);
            if (HidD_GetAttributes(h, &attrs)) {
                const bool exact_match = (preferred_vid != 0u && attrs.VendorID == preferred_vid &&
                                          (preferred_pid == 0u || attrs.ProductID == preferred_pid));
                const bool known_radio = IsKnownFpvRadioVidPid(attrs.VendorID, attrs.ProductID);
                if (exact_match || known_radio) {
                    hid_handle_      = h;
                    backend_         = HidBackend::Win32Hid;
                    device_info_.vid = attrs.VendorID;
                    device_info_.pid = attrs.ProductID;
                    SetupDiDestroyDeviceInfoList(dev_info);
                    is_open_.store(true, std::memory_order_release);
                    return true;
                }
            }
            CloseHandle(h);
        }
        SetupDiDestroyDeviceInfoList(dev_info);
    }
#else
    (void)preferred_vid;
    (void)preferred_pid;
#endif

    return false;
}

bool RadioHidInput::StartPollingThread() {
    if (!is_open_.load(std::memory_order_acquire)) return false;
    if (running_.exchange(true, std::memory_order_acq_rel)) return true;
    poll_thread_ = std::thread(&RadioHidInput::PollThreadMain, this);
    return true;
}

void RadioHidInput::StopPollingThread() {
    running_.store(false, std::memory_order_release);
    if (poll_thread_.joinable()) {
        poll_thread_.join();
    }
}

void RadioHidInput::Close() {
    StopPollingThread();
    is_open_.store(false, std::memory_order_release);

#if defined(REALDRONE_WITH_HIDAPI)
    if (backend_ == HidBackend::HidApi && hid_handle_ != nullptr) {
        hid_close(static_cast<hid_device*>(hid_handle_));
        hid_handle_ = nullptr;
    }
#endif
#if defined(__linux__)
    if (hidraw_fd_ >= 0) {
        close(hidraw_fd_);
        hidraw_fd_ = -1;
    }
#elif defined(_WIN32)
    if (backend_ == HidBackend::Win32Hid && hid_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(hid_handle_));
        hid_handle_ = nullptr;
    }
#endif
    backend_     = HidBackend::None;
    device_info_ = HidDeviceMatch{};
}

bool RadioHidInput::PollOnce() {
    uint8_t buf[64]{};
    int     last_len = 0;

#if defined(REALDRONE_WITH_HIDAPI)
    if (backend_ == HidBackend::HidApi && hid_handle_ != nullptr) {
        auto* dev = static_cast<hid_device*>(hid_handle_);
        // Drain all queued USB packets so we publish only the freshest 1 kHz report.
        while (true) {
            uint8_t tmp[64]{};
            const int n = hid_read(dev, tmp, sizeof(tmp));
            if (n == 0) break;
            if (n < 0) {
                is_open_.store(false, std::memory_order_release);
                RadioSnapshot disconn = ReadSnapshot();
                disconn.connected     = false;
                PublishSnapshot(disconn);
                return false;
            }
            std::memcpy(buf, tmp, static_cast<size_t>(n));
            last_len = n;
        }
    }
#endif
#if defined(__linux__)
    if (backend_ == HidBackend::LinuxHidraw && hidraw_fd_ >= 0) {
        while (true) {
            uint8_t tmp[64]{};
            const ssize_t n = read(hidraw_fd_, tmp, sizeof(tmp));
            if (n > 0) {
                std::memcpy(buf, tmp, static_cast<size_t>(n));
                last_len = static_cast<int>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
            // Real disconnect / ENODEV
            is_open_.store(false, std::memory_order_release);
            RadioSnapshot disconn = ReadSnapshot();
            disconn.connected     = false;
            PublishSnapshot(disconn);
            return false;
        }
    }
#elif defined(_WIN32)
    if (backend_ == HidBackend::Win32Hid && hid_handle_ != nullptr) {
        OVERLAPPED ov{};
        DWORD      bytes_read = 0;
        if (ReadFile(static_cast<HANDLE>(hid_handle_), buf, sizeof(buf), &bytes_read, &ov)) {
            last_len = static_cast<int>(bytes_read);
        } else if (GetLastError() == ERROR_IO_PENDING) {
            if (WaitForSingleObject(static_cast<HANDLE>(hid_handle_), 1) == WAIT_OBJECT_0 &&
                GetOverlappedResult(static_cast<HANDLE>(hid_handle_), &ov, &bytes_read, FALSE)) {
                last_len = static_cast<int>(bytes_read);
            } else {
                CancelIo(static_cast<HANDLE>(hid_handle_));
            }
        }
    }
#endif

    if (last_len > 0) {
        float raw[kRadioNumChannels]{};
        if (ParseRadioHidReport(buf, static_cast<size_t>(last_len), report_format_, raw)) {
            PublishRawChannels(raw, MonotonicNowNs());
            return true;
        }
    }
    return false;
}

bool RadioHidInput::InjectRawHidReport(const uint8_t* report, size_t len, uint64_t timestamp_ns) {
    float raw[kRadioNumChannels]{};
    if (!ParseRadioHidReport(report, len, report_format_, raw)) {
        return false;
    }
    if (backend_ == HidBackend::None) {
        backend_ = HidBackend::Synthetic;
    }
    PublishRawChannels(raw, timestamp_ns ? timestamp_ns : MonotonicNowNs());
    return true;
}

void RadioHidInput::InjectNormalizedChannels(const float norm[kRadioNumChannels], uint64_t timestamp_ns) {
    if (!norm) return;
    if (backend_ == HidBackend::None) {
        backend_ = HidBackend::Synthetic;
    }
    RadioSnapshot snap{};
    for (uint32_t i = 0; i < kRadioNumChannels; ++i) {
        const float v      = std::clamp(norm[i], -1.0f, 1.0f);
        snap.normalized[i] = v;
        snap.crsf_11bit[i] = NormalizedToCrsf11Bit(v);
    }
    snap.timestamp_ns = timestamp_ns ? timestamp_ns : MonotonicNowNs();
    snap.poll_count   = poll_counter_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    snap.connected    = true;
    PublishSnapshot(snap);
}

void RadioHidInput::PublishRawChannels(const float raw[kRadioNumChannels], uint64_t timestamp_ns) noexcept {
    float calibrated[kRadioNumChannels]{};
    for (uint32_t i = 0; i < kRadioNumChannels; ++i) {
        calibrated[i] = ApplyChannelCalibration(raw[i], cal_[i]);
    }

    RadioSnapshot snap{};
    // Reorder primary 4 sticks into canonical AETR (Roll=0, Pitch=1, Throttle=2, Yaw=3)
    if (stick_order_ == StickChannelOrder::TAER) {
        snap.normalized[0] = calibrated[1]; // Roll
        snap.normalized[1] = calibrated[2]; // Pitch
        snap.normalized[2] = calibrated[0]; // Throttle
        snap.normalized[3] = calibrated[3]; // Yaw
    } else {
        snap.normalized[0] = calibrated[0];
        snap.normalized[1] = calibrated[1];
        snap.normalized[2] = calibrated[2];
        snap.normalized[3] = calibrated[3];
    }
    for (uint32_t i = 4; i < kRadioNumChannels; ++i) {
        snap.normalized[i] = calibrated[i];
    }
    for (uint32_t i = 0; i < kRadioNumChannels; ++i) {
        snap.crsf_11bit[i] = NormalizedToCrsf11Bit(snap.normalized[i]);
    }
    snap.timestamp_ns = timestamp_ns;
    snap.poll_count   = poll_counter_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    snap.connected    = true;
    PublishSnapshot(snap);
}

void RadioHidInput::PublishSnapshot(const RadioSnapshot& snap) noexcept {
    const uint64_t s = seq_.load(std::memory_order_relaxed);
    seq_.store(s + 1u, std::memory_order_relaxed); // odd: writer active
    std::atomic_thread_fence(std::memory_order_release);
    snapshot_ = snap;
    seq_.store(s + 2u, std::memory_order_release); // even: stable
}

RadioSnapshot RadioHidInput::ReadSnapshot() const noexcept {
    RadioSnapshot out{};
    while (true) {
        const uint64_t s0 = seq_.load(std::memory_order_acquire);
        if ((s0 & 1u) != 0u) continue;
        out = snapshot_;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s1 = seq_.load(std::memory_order_relaxed);
        if (s0 == s1) break;
    }
    return out;
}

void RadioHidInput::FillCrsfPacket(FpvCrsfPacket* out_pkt,
                                   uint8_t        lq_percent,
                                   uint8_t        rf_mode,
                                   int8_t         rssi_dbm,
                                   int8_t         snr_db,
                                   uint16_t       tx_mw) const noexcept {
    if (!out_pkt) return;
    const RadioSnapshot snap = ReadSnapshot();
    for (uint32_t i = 0; i < kRadioNumChannels; ++i) {
        out_pkt->ch_11bit[i] = snap.crsf_11bit[i];
    }
    out_pkt->lq_percent  = lq_percent;
    out_pkt->rf_mode     = rf_mode;
    out_pkt->rssi_dbm    = rssi_dbm;
    out_pkt->snr_db      = snr_db;
    out_pkt->tx_power_mw = tx_mw;
}

void RadioHidInput::PollThreadMain() {
    const uint64_t period_ns = 1000000000ULL / std::max(1u, poll_rate_hz_);
#if defined(__linux__)
    struct timespec next_wake {};
    clock_gettime(CLOCK_MONOTONIC, &next_wake);
    while (running_.load(std::memory_order_acquire)) {
        PollOnce();
        next_wake.tv_nsec += static_cast<long>(period_ns);
        while (next_wake.tv_nsec >= 1000000000L) {
            next_wake.tv_nsec -= 1000000000L;
            next_wake.tv_sec += 1;
        }
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_wake, nullptr) == EINTR) {
            if (!running_.load(std::memory_order_acquire)) break;
        }
    }
#elif defined(_WIN32)
    timeBeginPeriod(1);
    while (running_.load(std::memory_order_acquire)) {
        PollOnce();
        Sleep(static_cast<DWORD>(std::max<uint64_t>(1ULL, period_ns / 1000000ULL)));
    }
    timeEndPeriod(1);
#else
    (void)period_ns;
    while (running_.load(std::memory_order_acquire)) {
        PollOnce();
    }
#endif
}

} // namespace fpv::hil
