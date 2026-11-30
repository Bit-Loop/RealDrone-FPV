// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
#include "daemon/blackbox_rewind.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace fpv::daemon {

namespace {

constexpr bool IsPowerOfTwo(uint64_t v) noexcept {
    return v != 0ULL && ((v & (v - 1ULL)) == 0ULL);
}

constexpr uintptr_t AlignUpPtr(uintptr_t addr, std::size_t align) noexcept {
    return (addr + align - 1u) & ~(align - 1u);
}

} // namespace

uint16_t ComputeBlackboxFrameCrc16(const BlackboxFrame8kHz& frame) noexcept {
    // CRC-16/CCITT-FALSE over all bytes preceding crc16
    const auto* bytes    = reinterpret_cast<const uint8_t*>(&frame);
    const std::size_t n  = offsetof(BlackboxFrame8kHz, crc16);
    uint16_t crc         = 0xFFFFu;
    for (std::size_t i = 0; i < n; ++i) {
        crc ^= static_cast<uint16_t>(bytes[i]) << 8;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1);
        }
    }
    return crc;
}

// =============================================================================
// AsyncBlackboxWriter
// =============================================================================
AsyncBlackboxWriter::~AsyncBlackboxWriter() {
    stopAsyncFileWriter();
}

bool AsyncBlackboxWriter::initExternal(uint8_t* buffer, uint64_t capacity_pow2) {
    stopAsyncFileWriter();
    if (!buffer || !IsPowerOfTwo(capacity_pow2)) {
        return false;
    }
    owned_storage_.clear();
    FpvBlackboxRingInit(&ring_, buffer, capacity_pow2);
    total_flushed_.store(0ULL, std::memory_order_relaxed);
    return true;
}

bool AsyncBlackboxWriter::initOwned(uint64_t capacity_pow2) {
    stopAsyncFileWriter();
    if (!IsPowerOfTwo(capacity_pow2)) {
        return false;
    }
    owned_storage_.assign(static_cast<std::size_t>(capacity_pow2), 0u);
    FpvBlackboxRingInit(&ring_, owned_storage_.data(), capacity_pow2);
    total_flushed_.store(0ULL, std::memory_order_relaxed);
    return true;
}

bool AsyncBlackboxWriter::writeRaw(const uint8_t* src, uint32_t len) noexcept {
    return FpvBlackboxWriteBytes(&ring_, src, len);
}

bool AsyncBlackboxWriter::writeFrame8kHz(const BlackboxFrame8kHz& frame) noexcept {
    BlackboxFrame8kHz stamped = frame;
    stamped.magic             = 0x4C424246u; // "FBBL"
    stamped.crc16             = ComputeBlackboxFrameCrc16(stamped);
    return FpvBlackboxWriteBytes(&ring_, reinterpret_cast<const uint8_t*>(&stamped),
                                 static_cast<uint32_t>(sizeof(stamped)));
}

bool AsyncBlackboxWriter::startAsyncFileWriter(const std::string& output_path, uint32_t flush_interval_ms) {
    if (!ring_.data || output_path.empty()) return false;
    if (running_.load(std::memory_order_acquire)) return false;
    // Reap a previously exited flusher thread before spawning a new one
    if (flusher_thread_.joinable()) {
        flusher_thread_.join();
    }

    FILE* fp = std::fopen(output_path.c_str(), "wb");
    if (!fp) return false;

    stop_requested_.store(false, std::memory_order_relaxed);
    running_.store(true, std::memory_order_release);
    flusher_thread_ = std::thread(&AsyncBlackboxWriter::flusherLoop, this, static_cast<void*>(fp), flush_interval_ms);
    return true;
}

void AsyncBlackboxWriter::stopAsyncFileWriter() {
    stop_requested_.store(true, std::memory_order_release);
    if (flusher_thread_.joinable()) {
        flusher_thread_.join();
    }
    running_.store(false, std::memory_order_release);
}

uint32_t AsyncBlackboxWriter::drainTo(uint8_t* dst, uint32_t max_len) noexcept {
    return FpvBlackboxReadBytes(&ring_, dst, max_len);
}

void AsyncBlackboxWriter::flusherLoop(void* file_handle, uint32_t flush_interval_ms) {
    FILE* fp = static_cast<FILE*>(file_handle);
    if (!fp) {
        running_.store(false, std::memory_order_release);
        return;
    }

    constexpr uint32_t kChunkBytes = 65536u;
    std::vector<uint8_t> chunk(kChunkBytes);
    const auto sleep_dur = std::chrono::milliseconds(std::max<uint32_t>(1u, flush_interval_ms));

    auto drain_all = [&]() {
        for (;;) {
            const uint32_t got = FpvBlackboxReadBytes(&ring_, chunk.data(), kChunkBytes);
            if (got == 0u) break;
            const std::size_t wrote = std::fwrite(chunk.data(), 1, got, fp);
            total_flushed_.fetch_add(static_cast<uint64_t>(wrote), std::memory_order_release);
            if (wrote < got) break;
        }
    };

    while (!stop_requested_.load(std::memory_order_acquire)) {
        drain_all();
        std::this_thread::sleep_for(sleep_dur);
    }

    // Final guaranteed drain before closing file
    drain_all();
    std::fflush(fp);
    std::fclose(fp);
    running_.store(false, std::memory_order_release);
}

// =============================================================================
// InstantRewindBuffer
// =============================================================================
bool InstantRewindBuffer::initExternal(void* memory, std::size_t bytes, uint32_t capture_hz) {
    if (!memory || bytes < sizeof(RewindSnapshot)) return false;

    const uintptr_t base    = reinterpret_cast<uintptr_t>(memory);
    const uintptr_t aligned = AlignUpPtr(base, alignof(RewindSnapshot));
    const std::size_t lead  = aligned - base;
    if (lead >= bytes) return false;

    const std::size_t usable_bytes = bytes - lead;
    const std::size_t cap          = usable_bytes / sizeof(RewindSnapshot);
    if (cap == 0) return false;

    owned_slots_.clear();
    slots_               = reinterpret_cast<RewindSnapshot*>(aligned);
    capacity_            = cap;
    capture_hz_          = std::max<uint32_t>(1u, capture_hz);
    capture_interval_ns_ = 1000000000ULL / static_cast<uint64_t>(capture_hz_);
    clear();
    return true;
}

bool InstantRewindBuffer::initOwned(std::size_t capacity_snapshots, uint32_t capture_hz) {
    if (capacity_snapshots == 0) return false;
    owned_slots_.assign(capacity_snapshots, RewindSnapshot{});
    slots_               = owned_slots_.data();
    capacity_            = capacity_snapshots;
    capture_hz_          = std::max<uint32_t>(1u, capture_hz);
    capture_interval_ns_ = 1000000000ULL / static_cast<uint64_t>(capture_hz_);
    clear();
    return true;
}

void InstantRewindBuffer::clear() noexcept {
    head_              = 0;
    count_             = 0;
    last_recorded_ns_  = 0ULL;
    next_snapshot_idx_ = 1ULL;
}

void InstantRewindBuffer::record(const RewindSnapshot& snap) noexcept {
    if (!slots_ || capacity_ == 0) return;

    std::size_t dst_idx = 0;
    if (count_ < capacity_) {
        dst_idx = (head_ + count_) % capacity_;
        count_++;
    } else {
        dst_idx = head_;
        head_   = (head_ + 1u) % capacity_;
    }

    slots_[dst_idx]                = snap;
    slots_[dst_idx].snapshot_index = next_snapshot_idx_++;
    slots_[dst_idx].valid          = 1u;
    last_recorded_ns_              = snap.sim_time_ns;
}

bool InstantRewindBuffer::recordIfDue(const RewindSnapshot& snap) noexcept {
    if (!slots_ || capacity_ == 0) return false;
    if (count_ > 0) {
        if (snap.sim_time_ns < last_recorded_ns_) {
            // Simulation clock jumped backward (e.g., respawn/launch without explicit clear):
            // reset ring so findNearestLogicalIndex's monotonic timestamp invariant never breaks.
            clear();
        } else if ((snap.sim_time_ns - last_recorded_ns_) < capture_interval_ns_) {
            return false;
        }
    }
    record(snap);
    return true;
}

const RewindSnapshot& InstantRewindBuffer::atLogical(std::size_t logical_idx) const noexcept {
    return slots_[(head_ + logical_idx) % capacity_];
}

std::size_t InstantRewindBuffer::findNearestLogicalIndex(uint64_t target_sim_time_ns) const noexcept {
    // Binary search on monotonic sim_time_ns across logical range [0, count_)
    std::size_t lo = 0;
    std::size_t hi = count_ - 1u;
    if (target_sim_time_ns <= atLogical(lo).sim_time_ns) return lo;
    if (target_sim_time_ns >= atLogical(hi).sim_time_ns) return hi;

    while (lo + 1u < hi) {
        const std::size_t mid = lo + (hi - lo) / 2u;
        if (atLogical(mid).sim_time_ns <= target_sim_time_ns) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    const uint64_t d_lo = target_sim_time_ns - atLogical(lo).sim_time_ns;
    const uint64_t d_hi = atLogical(hi).sim_time_ns - target_sim_time_ns;
    return (d_lo <= d_hi) ? lo : hi;
}

bool InstantRewindBuffer::peekBackSeconds(double seconds_back, RewindSnapshot& out_snap) const noexcept {
    if (!slots_ || count_ == 0) return false;
    const uint64_t latest_ns = atLogical(count_ - 1u).sim_time_ns;
    const double clamped_s   = std::max(0.0, seconds_back);
    const uint64_t delta_ns  = static_cast<uint64_t>(clamped_s * 1e9);
    const uint64_t target_ns = (delta_ns >= latest_ns) ? 0ULL : (latest_ns - delta_ns);

    const std::size_t idx = findNearestLogicalIndex(target_ns);
    out_snap              = atLogical(idx);
    return true;
}

bool InstantRewindBuffer::rewindBySeconds(double seconds_back, RewindSnapshot& out_snap) noexcept {
    if (!slots_ || count_ == 0) return false;
    const uint64_t latest_ns = atLogical(count_ - 1u).sim_time_ns;
    const double clamped_s   = std::max(0.0, seconds_back);
    const uint64_t delta_ns  = static_cast<uint64_t>(clamped_s * 1e9);
    const uint64_t target_ns = (delta_ns >= latest_ns) ? 0ULL : (latest_ns - delta_ns);
    return commitRewindTo(target_ns, out_snap);
}

bool InstantRewindBuffer::commitRewindTo(uint64_t target_sim_time_ns, RewindSnapshot& out_snap) noexcept {
    if (!slots_ || count_ == 0) return false;
    const std::size_t idx = findNearestLogicalIndex(target_sim_time_ns);
    out_snap              = atLogical(idx);

    // Truncate future snapshots past the restored cursor so resumed flight forms a clean branch
    count_            = idx + 1u;
    last_recorded_ns_ = out_snap.sim_time_ns;
    return true;
}

uint64_t InstantRewindBuffer::oldestSimTimeNs() const noexcept {
    return (slots_ && count_ > 0) ? atLogical(0).sim_time_ns : 0ULL;
}

uint64_t InstantRewindBuffer::latestSimTimeNs() const noexcept {
    return (slots_ && count_ > 0) ? atLogical(count_ - 1u).sim_time_ns : 0ULL;
}

double InstantRewindBuffer::historyDurationSeconds() const noexcept {
    if (!slots_ || count_ < 2) return 0.0;
    const uint64_t oldest = oldestSimTimeNs();
    const uint64_t latest = latestSimTimeNs();
    return (latest > oldest) ? (static_cast<double>(latest - oldest) * 1e-9) : 0.0;
}

} // namespace fpv::daemon
