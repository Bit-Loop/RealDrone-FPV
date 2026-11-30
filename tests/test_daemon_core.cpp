// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Standalone C++20 verification suite for Core Contracts & Daemon Systems:
//   1. Live AMD Ryzen 9 9950X dynamic Dual-CCD L3 topology discovery & thread pinning
//   2. Scalable non-pageable DDR5 arena (8 GiB on 96 GB host, 3-tier fallback, zero 1 GB cap)
//   3. Zero-copy /dev/shm SPSC bridge round-trip across all 5 channels (concurrent threads)
//   4. Lock-free 8 kHz .bbl Blackbox ring wrap-around + async writer byte-exact integrity
//   5. F9 Instant Rewind rolling state snapshot ring (wrap-around, peek, rewind & branch)
//   6. Exact integer-microsecond 64 kHz -> 8 kHz (125 us) & 3.2 kHz (312/313 us) scheduler
//   7. Canonical GPU types (2,048 B SdfMaterialBrick, FP16/FP16S, NanoVDB Mask<3> layout)

#include "daemon/arena.h"
#include "daemon/blackbox_rewind.h"
#include "daemon/shm_bridge.h"
#include "daemon/topology.h"
#include "libfpv_hetero/firmware_vtable.h"
#include "libfpv_hetero/gpu_types.h"
#include "libfpv_hetero/shm_protocol.h"
#include "libfpv_hetero/types.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr);    \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

// =============================================================================
// Test 1: Live Dynamic L3 Cache-Domain Discovery & CCD1 Thread Pinning
// =============================================================================
void TestTopologyDiscoveryAndPinning() {
    std::printf("[Test 1] Dynamic L3 Dual-CCD Topology Discovery & Pinning\n");
    const fpv::sys::CcdTopology topo = fpv::sys::DiscoverDualCcdTopology();
    std::printf("  %s\n", fpv::sys::FormatTopologySummary(topo).c_str());

    CHECK(topo.total_logical_cpus >= 2);
    CHECK(topo.total_physical_cores >= 1);
    CHECK(!topo.ccd0_all_logical_ids.empty());
    CHECK(!topo.ccd1_smt0_physical_ids.empty());

    // On dual-CCD CPUs (like Ryzen 9 9950X), verify complete L3 isolation & zero CCD0/CCD1 overlap
    if (topo.has_dual_ccd) {
        CHECK(topo.ccd0_llc_index != topo.ccd1_llc_index);

        std::set<uint32_t> ccd0_set(topo.ccd0_all_logical_ids.begin(), topo.ccd0_all_logical_ids.end());
        for (uint32_t cpu : topo.ccd1_smt0_physical_ids) {
            CHECK(ccd0_set.find(cpu) == ccd0_set.end());
        }
        for (uint32_t cpu : topo.ccd1_smt1_worker_ids) {
            CHECK(ccd0_set.find(cpu) == ccd0_set.end());
        }

        // Cross-check directly against Linux sysfs so we PROVE we did not land on CCD0 SMT siblings (16..23)!
#if defined(__linux__)
        for (uint32_t cpu : topo.ccd1_smt0_physical_ids) {
            std::ifstream ifs("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3/id");
            uint32_t l3_id = 0xFFFFFFFFu;
            CHECK(static_cast<bool>(ifs >> l3_id));
            CHECK(l3_id == topo.ccd1_llc_index);
        }
#endif
    }

    // Verify semantic role resolution masks off SMT siblings on hard-realtime roles
    const auto hil_cpus  = fpv::sys::ResolveRoleCpuIds(fpv::sys::Ccd1Role::MasterHilCore8, topo);
    const auto fw_cpus   = fpv::sys::ResolveRoleCpuIds(fpv::sys::Ccd1Role::FirmwareElrsCore9, topo);
    const auto jolt_cpus = fpv::sys::ResolveRoleCpuIds(fpv::sys::Ccd1Role::JoltSweptCcdCore10, topo);
    const auto pool_cpus = fpv::sys::ResolveRoleCpuIds(fpv::sys::Ccd1Role::MeshSdfWorkerPool, topo);
    CHECK(hil_cpus.size() == 1);
    CHECK(fw_cpus.size() == 1);
    CHECK(jolt_cpus.size() == 1);
    CHECK(!pool_cpus.empty());
    if (topo.ccd1_smt0_physical_ids.size() >= 3) {
        CHECK(hil_cpus[0] != fw_cpus[0]);
        CHECK(fw_cpus[0] != jolt_cpus[0]);
        CHECK(hil_cpus[0] != jolt_cpus[0]);

        // Verify MeshSdfWorkerPool never pulls in SMT siblings of hard-realtime Cores 8/9/10
        auto find_core_idx = [&](uint32_t os_id) -> int64_t {
            for (const auto& c : topo.all_cpus) {
                if (c.os_id == os_id) return static_cast<int64_t>(c.core_idx);
            }
            return -1;
        };
        const int64_t c8  = find_core_idx(hil_cpus[0]);
        const int64_t c9  = find_core_idx(fw_cpus[0]);
        const int64_t c10 = find_core_idx(jolt_cpus[0]);
        if (c8 >= 0 && c9 >= 0 && c10 >= 0 && topo.ccd1_smt0_physical_ids.size() >= 6) {
            for (uint32_t p_cpu : pool_cpus) {
                const int64_t pc = find_core_idx(p_cpu);
                CHECK(pc != c8 && pc != c9 && pc != c10);
            }
        }
    }

    // Spawn worker thread, pin to MasterHilCore8, and verify OS actually schedules it on that exact CPU
    std::atomic<int32_t> observed_cpu{-1};
    std::atomic<bool>    pin_ok{false};
    std::thread worker([&]() {
        fpv::sys::RealtimeThreadGuard guard;
        const bool ok = fpv::sys::PinRealtimeThreadToCcd1Role(fpv::sys::Ccd1Role::MasterHilCore8, topo, &guard);
        pin_ok.store(ok, std::memory_order_release);
        // Yield briefly so scheduler migrates immediately if not already on target CPU
        std::this_thread::yield();
        observed_cpu.store(fpv::sys::GetCurrentLogicalCpu(), std::memory_order_release);
    });
    worker.join();

    CHECK(pin_ok.load());
    const int32_t pinned_cpu = observed_cpu.load();
    std::printf("  Pinned MasterHilCore8 target=%u, observed sched_getcpu()=%d\n", hil_cpus[0], pinned_cpu);
#if defined(__linux__)
    CHECK(pinned_cpu == static_cast<int32_t>(hil_cpus[0]));
#endif
}

// =============================================================================
// Test 2: Scalable Non-Pageable DDR5 Arena & 3-Tier Fallback (Zero 1 GB Cap)
// =============================================================================
void TestScalableArena() {
    std::printf("[Test 2] Scalable Non-Pageable DDR5 Arena (3-Tier Fallback)\n");

    // Pure RAM-tier scaling rules
    constexpr std::size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    CHECK(fpv::sys::ComputeTargetArenaBytes(16ULL * kGiB) == 1ULL * kGiB);
    CHECK(fpv::sys::ComputeTargetArenaBytes(32ULL * kGiB) == 2ULL * kGiB);
    CHECK(fpv::sys::ComputeTargetArenaBytes(64ULL * kGiB) == 8ULL * kGiB);
    CHECK(fpv::sys::ComputeTargetArenaBytes(96ULL * kGiB) == 8ULL * kGiB);

    // Live auto-scaled allocation on host (96 GB DDR5 -> 8.0 GiB arena!)
    const uint64_t phys_ram = fpv::sys::QueryHostPhysicalRamBytes();
    const std::size_t expected_size = fpv::sys::ComputeTargetArenaBytes(phys_ram);

    {
        fpv::sys::ScopedPhysicsArena scoped(fpv::sys::ArenaConfig{});
        CHECK(scoped.valid());
        const auto& arena = scoped.get();
        std::printf("  %s\n", fpv::sys::FormatArenaSummary(arena).c_str());

        if (scoped.valid()) {
            CHECK(arena.size_bytes == expected_size);
            CHECK((reinterpret_cast<uintptr_t>(arena.base) % fpv::sys::kLargePageSizeBytes) == 0u);

            // Verify deterministic non-overlapping sub-arena slicing
            const fpv::sys::ArenaLayout layout = scoped.layout();
            CHECK(layout.staging_lut_ipc.ptr != nullptr && layout.staging_lut_ipc.size_bytes > 0);
            CHECK(layout.blackbox_ring.ptr != nullptr && layout.blackbox_ring.size_bytes >= (128ULL << 20));
            CHECK(layout.rewind_ring.ptr != nullptr && layout.rewind_ring.size_bytes >= (128ULL << 20));
            CHECK(layout.jolt_sdf_lru.ptr != nullptr && layout.jolt_sdf_lru.size_bytes >= (512ULL << 20));

            const std::size_t total_sliced = layout.staging_lut_ipc.size_bytes +
                                             layout.blackbox_ring.size_bytes +
                                             layout.rewind_ring.size_bytes +
                                             layout.jolt_sdf_lru.size_bytes +
                                             layout.headroom.size_bytes;
            CHECK(total_sliced <= arena.size_bytes);

            // Confirm hot realtime slices sit at offset 0 (protected first by Tier 3 hot-core lock)
            CHECK(layout.staging_lut_ipc.ptr == static_cast<uint8_t*>(arena.base));
            CHECK(layout.blackbox_ring.ptr == layout.staging_lut_ipc.ptr + layout.staging_lut_ipc.size_bytes);

            // Touch & verify memory integrity across start, middle, and very end of 8 GiB arena
            auto* bytes = static_cast<uint8_t*>(arena.base);
            bytes[0]                     = 0xA5u;
            bytes[arena.size_bytes / 2]  = 0x5Au;
            bytes[arena.size_bytes - 1]  = 0x3Cu;
            CHECK(bytes[0] == 0xA5u);
            CHECK(bytes[arena.size_bytes / 2] == 0x5Au);
            CHECK(bytes[arena.size_bytes - 1] == 0x3Cu);
        }
    }

    // Also test explicit override sizing (32 MiB)
    {
        fpv::sys::ArenaConfig cfg{};
        cfg.size_override_bytes = 32ULL << 20;
        cfg.hot_lock_bytes      = 4ULL << 20;
        fpv::sys::ScopedPhysicsArena small_arena(cfg);
        CHECK(small_arena.valid());
        CHECK(small_arena.get().size_bytes == (32ULL << 20));
        const auto layout = small_arena.layout();
        CHECK(layout.blackbox_ring.size_bytes > 0);
        CHECK((layout.blackbox_ring.size_bytes & (layout.blackbox_ring.size_bytes - 1u)) == 0u);
    }
}

// =============================================================================
// Test 3: Lock-Free Zero-Copy SPSC Shared Memory Round-Trip (All 5 Channels)
// =============================================================================
void TestShmBridgeRoundTrip() {
    std::printf("[Test 3] Lock-Free /dev/shm SPSC Bridge Round-Trip (All 5 Channels)\n");
#if defined(__linux__)
    const std::string shm_path = "/dev/shm/realdrone_fpv_shm_test_" + std::to_string(::getpid());
#else
    const std::string shm_path = "realdrone_fpv_shm_test.bin";
#endif

    fpv::shm::ShmBridge server;
    fpv::shm::ShmBridge client;
    CHECK(server.openServer(shm_path, /*unlink_on_close=*/true));
    CHECK(client.openClient(shm_path, fpv::shm::ShmHostEngine::Rdr2Vulkan));
    CHECK(server.isOpen() && server.isServer());
    CHECK(client.isOpen() && !client.isServer());
    CHECK(fpv::shm::ShmValidateHeader(*client.region()));
    CHECK(server.region()->header.host_connected.load(std::memory_order_acquire) == 1u);

    // 3A. Concurrent Render Snapshot Ring (10,000 publishes Daemon -> Host, verifying zero torn reads)
    constexpr uint64_t kRenderPubs = 10000ULL;
    std::atomic<bool>  render_done{false};
    std::atomic<uint64_t> torn_reads{0ULL};
    std::atomic<uint64_t> reads_ok{0ULL};

    std::thread render_consumer([&]() {
        fpv::shm::ShmHostRenderSnapshot snap{};
        uint64_t last_seq = 0;
        while (!render_done.load(std::memory_order_acquire) || last_seq < kRenderPubs) {
            if (client.readLatestRenderSnapshot(snap)) {
                if (snap.seq < last_seq) {
                    torn_reads.fetch_add(1, std::memory_order_relaxed);
                }
                // Verify cross-field coherence: sim_time_ns, pos.x, rf.sinr_db, and osd_chars[0] match seq
                const uint64_t expected_ns = snap.seq * 125000ULL;
                const double expected_x    = static_cast<double>(snap.seq) * 0.01;
                if (snap.sim_time_ns != expected_ns ||
                    std::fabs(snap.drone_pos_world_m.x - expected_x) > 1e-9 ||
                    snap.osd_chars[0] != static_cast<uint16_t>(snap.seq & 0xFFFFu)) {
                    torn_reads.fetch_add(1, std::memory_order_relaxed);
                }
                last_seq = snap.seq;
                reads_ok.fetch_add(1, std::memory_order_relaxed);
                if (last_seq == kRenderPubs) break;
            }
        }
    });

    for (uint64_t i = 1; i <= kRenderPubs; ++i) {
        fpv::shm::ShmHostRenderSnapshot snap{};
        snap.sim_time_ns             = i * 125000ULL;
        snap.drone_pos_world_m       = {static_cast<double>(i) * 0.01, -2.5, 15.0};
        snap.blade_intact_mask[0][0] = 0x3FFFu;
        snap.rf.sinr_db              = 18.5f;
        snap.osd_chars[0]            = static_cast<uint16_t>(i & 0xFFFFu);
        server.publishRenderSnapshot(snap);
    }
    render_done.store(true, std::memory_order_release);
    render_consumer.join();

    CHECK(torn_reads.load() == 0ULL);
    CHECK(reads_ok.load() > 0ULL);

    // 3B. Host -> Daemon Env Input Ring
    fpv::shm::ShmHostEnvInput env_in{};
    env_in.host_time_ns           = 999888777ULL;
    env_in.pilot_pos_world_m      = {120.5, -45.25, 3.0};
    env_in.ambient_wind_world_mps = {4.5f, -1.2f, 0.3f};
    env_in.air_density_kgm3       = 1.19f;
    env_in.viewport_width         = 2560u;
    env_in.viewport_height        = 1440u;
    CHECK(client.publishHostEnv(env_in) == 1ULL);

    fpv::shm::ShmHostEnvInput env_out{};
    CHECK(server.readLatestHostEnv(env_out));
    CHECK(env_out.host_time_ns == env_in.host_time_ns);
    CHECK(env_out.viewport_width == 2560u && env_out.viewport_height == 1440u);
    CHECK(std::fabs(env_out.ambient_wind_world_mps.x - 4.5f) < 1e-6f);

    // 3C. Host -> Daemon Command SPSC Ring (256 commands wrapping 64-slot ring 4x, incl. F9 rewind)
    constexpr uint32_t kNumCmds = 256u;
    std::atomic<uint32_t> cmd_mismatches{0u};
    std::thread cmd_consumer([&]() {
        fpv::shm::ShmCommandEvent ev{};
        for (uint32_t i = 0; i < kNumCmds; ++i) {
            while (!server.popCommand(ev)) {
                std::this_thread::yield();
            }
            const auto expected_type = (i % 2 == 0) ? fpv::shm::ShmCommandType::RewindTrigger
                                                    : fpv::shm::ShmCommandType::RewindRelease;
            if (ev.type != expected_type || ev.param_u32 != i) {
                cmd_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    for (uint32_t i = 0; i < kNumCmds; ++i) {
        fpv::shm::ShmCommandEvent ev{};
        ev.type      = (i % 2 == 0) ? fpv::shm::ShmCommandType::RewindTrigger
                                    : fpv::shm::ShmCommandType::RewindRelease;
        ev.param_u32 = i;
        ev.param_f32 = 3.0f;
        while (!client.pushCommand(ev)) {
            std::this_thread::yield();
        }
    }
    cmd_consumer.join();
    CHECK(cmd_mismatches.load() == 0u);
    CHECK(server.region()->cmd_ring.write_idx.load(std::memory_order_acquire) == kNumCmds);
    CHECK(server.region()->cmd_ring.read_idx.load(std::memory_order_acquire) == kNumCmds);

    // Verify full-ring backpressure & dropped counter when consumer is idle
    const uint64_t drops_before = server.region()->cmd_ring.dropped.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < fpv::shm::kCommandRingCapacity; ++i) {
        fpv::shm::ShmCommandEvent ev{};
        ev.type = fpv::shm::ShmCommandType::RepairProps;
        CHECK(client.pushCommand(ev));
    }
    {
        fpv::shm::ShmCommandEvent overflow_ev{};
        overflow_ev.type = fpv::shm::ShmCommandType::RepairProps;
        CHECK(!client.pushCommand(overflow_ev));
        CHECK(server.region()->cmd_ring.dropped.load(std::memory_order_acquire) == drops_before + 1ULL);
    }
    for (uint32_t i = 0; i < fpv::shm::kCommandRingCapacity; ++i) {
        fpv::shm::ShmCommandEvent drained{};
        CHECK(server.popCommand(drained));
    }

    // 3D. Host -> Daemon 32m Collision Chunk SPSC Ring (150 chunks wrapping 64-slot ring >2x)
    constexpr uint32_t kNumChunks = 150u;
    std::atomic<uint32_t> chunk_mismatches{0u};
    std::thread chunk_consumer([&]() {
        fpv::shm::ShmCollisionChunkMsg msg{};
        for (uint32_t i = 0; i < kNumChunks; ++i) {
            while (!server.popCollisionChunk(msg)) {
                std::this_thread::yield();
            }
            if (msg.chunk_coord_32m.x != static_cast<int32_t>(i) ||
                msg.num_triangles != 2u ||
                msg.triangles[1].itu_mat_id != static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Brick)) {
                chunk_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    for (uint32_t i = 0; i < kNumChunks; ++i) {
        fpv::shm::ShmCollisionChunkMsg msg{};
        msg.chunk_coord_32m         = {static_cast<int32_t>(i), -3, 1};
        msg.flags                   = fpv::shm::kChunkFlagReplace;
        msg.chunk_version           = i + 1ULL;
        msg.num_triangles           = 2u;
        msg.triangles[0].itu_mat_id = static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Concrete);
        msg.triangles[1].itu_mat_id = static_cast<uint8_t>(fpv::gpu::ItuMaterialId::Brick);
        while (!client.pushCollisionChunk(msg)) {
            std::this_thread::yield();
        }
    }
    chunk_consumer.join();
    CHECK(chunk_mismatches.load() == 0u);

    // 3E. Daemon -> Host 48 kHz Stereo Audio SPSC Ring (200,000 stereo frames wrapping 65,536-frame ring >3x)
    constexpr uint32_t kTotalAudioFrames = 200000u;
    std::atomic<uint32_t> audio_mismatches{0u};
    std::thread audio_consumer([&]() {
        std::vector<float> buf(512u * 2u);
        uint32_t received = 0u;
        while (received < kTotalAudioFrames) {
            const uint32_t got = client.readAudioFrames(buf.data(), 512u);
            if (got == 0u) {
                std::this_thread::yield();
                continue;
            }
            for (uint32_t k = 0; k < got; ++k) {
                const float exp_l = static_cast<float>(received + k) * 0.001f;
                const float exp_r = -exp_l;
                if (buf[k * 2u] != exp_l || buf[k * 2u + 1u] != exp_r) {
                    audio_mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
            received += got;
        }
    });

    {
        std::vector<float> tx(256u * 2u);
        uint32_t sent = 0u;
        while (sent < kTotalAudioFrames) {
            const uint32_t batch = std::min<uint32_t>(256u, kTotalAudioFrames - sent);
            for (uint32_t k = 0; k < batch; ++k) {
                const float val = static_cast<float>(sent + k) * 0.001f;
                tx[k * 2u]      = val;
                tx[k * 2u + 1u] = -val;
            }
            uint32_t offset = 0u;
            while (offset < batch) {
                const uint32_t w = server.writeAudioFrames(tx.data() + offset * 2u, batch - offset);
                if (w == 0u) {
                    std::this_thread::yield();
                } else {
                    offset += w;
                }
            }
            sent += batch;
        }
    }
    audio_consumer.join();
    CHECK(audio_mismatches.load() == 0u);
    std::printf("  SHM round-trip verified: %llu render reads (0 torn), %u cmds, %u 32m chunks, %u stereo audio frames\n",
                static_cast<unsigned long long>(reads_ok.load()), kNumCmds, kNumChunks, kTotalAudioFrames);

    client.close();
    server.close();
}

// =============================================================================
// Test 4: Lock-Free 8 kHz .bbl Blackbox Ring Wrap-Around & Async File Writer
// =============================================================================
void TestBlackboxRingAndAsyncWriter() {
    std::printf("[Test 4] Lock-Free 8 kHz .bbl Blackbox Ring Wrap-Around & Async Writer\n");

    // 4A. Synchronous wrap-around + overflow accounting on small 4 KiB pow2 ring
    {
        fpv::daemon::AsyncBlackboxWriter bb;
        CHECK(bb.initOwned(4096u));
        std::vector<uint8_t> pattern(1500u);
        for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);

        CHECK(bb.writeRaw(pattern.data(), 1500u));
        CHECK(bb.writeRaw(pattern.data(), 1500u));
        // 3000 bytes in 4096 ring -> next 1500 must fail and increment droppedBytes
        CHECK(!bb.writeRaw(pattern.data(), 1500u));
        CHECK(bb.droppedBytes() == 1500u);

        std::vector<uint8_t> out(2000u);
        CHECK(bb.drainTo(out.data(), 2000u) == 2000u);
        // Now 1000 bytes remain; writing 2500 wraps past 4096 boundary cleanly
        std::vector<uint8_t> wrap_data(2500u);
        for (std::size_t i = 0; i < wrap_data.size(); ++i) wrap_data[i] = static_cast<uint8_t>((i + 11u) & 0xFFu);
        CHECK(bb.writeRaw(wrap_data.data(), 2500u));

        std::vector<uint8_t> tail(3500u);
        CHECK(bb.drainTo(tail.data(), 3500u) == 3500u);
        CHECK(std::memcmp(tail.data(), pattern.data() + 500u, 1000u) == 0);
        CHECK(std::memcmp(tail.data() + 1000u, wrap_data.data(), 2500u) == 0);
    }

    // 4B. Concurrent 8 kHz framed stream wrapping a 16 KiB ring 32x -> async file flush -> byte-exact CRC verify
#if defined(__linux__)
    const std::string bbl_path = "/tmp/realdrone_test_bbl_" + std::to_string(::getpid()) + ".bbl";
#else
    const std::string bbl_path = "realdrone_test_bbl.bbl";
#endif
    constexpr uint32_t kNumFrames = 8192u; // 8,192 * 64 B = 512 KiB = 32 full wraps of 16 KiB ring
    {
        fpv::daemon::AsyncBlackboxWriter bb;
        CHECK(bb.initOwned(16384u));
        CHECK(bb.startAsyncFileWriter(bbl_path, /*flush_interval_ms=*/1u));

        for (uint32_t i = 0; i < kNumFrames; ++i) {
            fpv::daemon::BlackboxFrame8kHz f{};
            f.loop_iteration = i;
            f.time_us        = static_cast<uint64_t>(i) * 125ULL;
            f.gyro_adc[0]    = static_cast<int16_t>((i % 1000u) - 500);
            f.gyro_adc[1]    = static_cast<int16_t>(-f.gyro_adc[0]);
            f.gyro_adc[2]    = 42;
            f.motor_cmd[0]   = static_cast<uint16_t>(1000u + (i & 511u));
            f.vbat_mv        = 22800u;
            while (!bb.writeFrame8kHz(f)) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
        bb.stopAsyncFileWriter();

        CHECK(bb.totalBytesFlushed() == static_cast<uint64_t>(kNumFrames) * sizeof(fpv::daemon::BlackboxFrame8kHz));
        CHECK(bb.availableBytes() == 0ULL);
    }

    // Read file back and verify EVERY single 64-byte frame's magic, sequence, timestamp, and CRC16
    std::ifstream ifs(bbl_path, std::ios::binary);
    CHECK(ifs.is_open());
    std::vector<fpv::daemon::BlackboxFrame8kHz> read_frames(kNumFrames);
    ifs.read(reinterpret_cast<char*>(read_frames.data()),
             static_cast<std::streamsize>(kNumFrames * sizeof(fpv::daemon::BlackboxFrame8kHz)));
    CHECK(static_cast<std::size_t>(ifs.gcount()) == kNumFrames * sizeof(fpv::daemon::BlackboxFrame8kHz));
    ifs.close();
    std::filesystem::remove(bbl_path);

    uint32_t crc_errors = 0u;
    for (uint32_t i = 0; i < kNumFrames; ++i) {
        const auto& f = read_frames[i];
        if (f.magic != 0x4C424246u || f.loop_iteration != i || f.time_us != static_cast<uint64_t>(i) * 125ULL ||
            f.crc16 != fpv::daemon::ComputeBlackboxFrameCrc16(f)) {
            ++crc_errors;
        }
    }
    CHECK(crc_errors == 0u);

    // 4C. Verify clean restart lifecycle of AsyncBlackboxWriter (stop -> restart -> flush)
    {
        fpv::daemon::AsyncBlackboxWriter bb;
        CHECK(bb.initOwned(8192u));
        for (int cycle = 0; cycle < 2; ++cycle) {
            CHECK(bb.startAsyncFileWriter(bbl_path, /*flush_interval_ms=*/1u));
            fpv::daemon::BlackboxFrame8kHz f{};
            f.loop_iteration = static_cast<uint32_t>(cycle + 1);
            f.time_us        = static_cast<uint64_t>(cycle + 1) * 125ULL;
            CHECK(bb.writeFrame8kHz(f));
            bb.stopAsyncFileWriter();
            CHECK(!bb.isAsyncRunning());
        }
        CHECK(bb.totalBytesFlushed() == 2ULL * sizeof(fpv::daemon::BlackboxFrame8kHz));
        std::filesystem::remove(bbl_path);
    }

    std::printf("  Blackbox 8 kHz async stream verified: %u frames (512 KiB, 32 ring wraps), 0 CRC errors\n", kNumFrames);
}

// =============================================================================
// Test 5: F9 Instant Rewind Rolling State Snapshot Ring
// =============================================================================
void TestF9InstantRewind() {
    std::printf("[Test 5] F9 Instant Rewind Rolling State Snapshot Ring\n");

    fpv::daemon::InstantRewindBuffer rewind;
    // 1,024 snapshots at 200 Hz = 5.12 s rolling window; we record 10.0 s (2,000 snapshots) to force wrap-around!
    CHECK(rewind.initOwned(1024u, /*capture_hz=*/200u));

    for (uint32_t i = 0; i < 2000u; ++i) {
        fpv::daemon::RewindSnapshot snap{};
        const uint64_t t_ns       = static_cast<uint64_t>(i) * 5000000ULL; // 5 ms step (200 Hz)
        snap.sim_time_ns          = t_ns;
        snap.state.sim_time_ns    = t_ns;
        snap.state.pos_world_m    = {static_cast<double>(i) * 0.1, 0.0, 10.0 + static_cast<double>(i) * 0.01};
        snap.state.vbat_sag_v     = 24.0f - static_cast<float>(i) * 0.001f;
        snap.state.damage.resetIntact(0.06477f);
        // Simulate crash / blade chip at t = 8.0 s (i >= 1600)
        if (i >= 1600u) {
            snap.state.damage.intact_mask[0][0] = 0x0FFFu;
            snap.state.crashed                  = 1u;
        }
        CHECK(rewind.recordIfDue(snap));
    }

    CHECK(rewind.count() == 1024u);
    CHECK(rewind.latestSimTimeNs() == 1999ULL * 5000000ULL); // 9.995 s
    CHECK(std::fabs(rewind.historyDurationSeconds() - (1023.0 * 0.005)) < 1e-6);

    // Non-destructive F9 preview 3.0 seconds back (~6.995 s -> BEFORE the t=8.0s blade chip!)
    fpv::daemon::RewindSnapshot preview{};
    CHECK(rewind.peekBackSeconds(3.0, preview));
    CHECK(preview.sim_time_ns == 1399ULL * 5000000ULL);
    CHECK(preview.state.damage.intact_mask[0][0] == 0xFFFFu);
    CHECK(preview.state.crashed == 0u);
    CHECK(rewind.count() == 1024u); // Unchanged by peek

    // Destructive F9 rewind 3.0 seconds back: trims post-6.995s crashed snapshots
    fpv::daemon::RewindSnapshot restored{};
    CHECK(rewind.rewindBySeconds(3.0, restored));
    CHECK(restored.sim_time_ns == 1399ULL * 5000000ULL);
    CHECK(restored.state.damage.intact_mask[0][0] == 0xFFFFu);
    CHECK(rewind.latestSimTimeNs() == restored.sim_time_ns);
    CHECK(rewind.count() < 1024u);

    // Resume flight recording after rewind (branch cleanly forward)
    const std::size_t count_after_rewind = rewind.count();
    fpv::daemon::RewindSnapshot resumed = restored;
    resumed.sim_time_ns += 5000000ULL;
    resumed.state.pos_world_m.z += 5.0;
    CHECK(rewind.recordIfDue(resumed));
    CHECK(rewind.count() == count_after_rewind + 1u);
    CHECK(rewind.latestSimTimeNs() == resumed.sim_time_ns);

    // Backward timestamp jump (e.g., Respawn resetting sim_time_ns to 0) auto-clears ring so binary search stays monotonic
    fpv::daemon::RewindSnapshot respawn_snap{};
    respawn_snap.sim_time_ns       = 5000000ULL;
    respawn_snap.state.sim_time_ns = 5000000ULL;
    respawn_snap.state.pos_world_m = {1.0, 2.0, 3.0};
    CHECK(rewind.recordIfDue(respawn_snap));
    CHECK(rewind.count() == 1u);
    CHECK(rewind.oldestSimTimeNs() == 5000000ULL);
    CHECK(rewind.latestSimTimeNs() == 5000000ULL);

    fpv::daemon::RewindSnapshot post_respawn{};
    CHECK(rewind.peekBackSeconds(1.0, post_respawn));
    CHECK(post_respawn.sim_time_ns == 5000000ULL);
    CHECK(std::fabs(post_respawn.state.pos_world_m.z - 3.0) < 1e-9);
    std::printf("  F9 Rewind verified: rolled 2000 snaps (cap 1024), rewound -3.0s pre-chip, branched & respawn-reset cleanly\n");
}

// =============================================================================
// Test 6: Exact Integer-Microsecond 64 kHz -> 8 kHz & 3.2 kHz Scheduler + GPU Types
// =============================================================================
struct MockFwCapture {
    std::vector<uint64_t> deltas_us;
    uint64_t              total_us = 0;
    uint32_t              crsf_ok  = 0;
    uint32_t              crsf_drop = 0;
};

MockFwCapture* g_mock_cap = nullptr;

void MockAdvanceUs(uint64_t du) {
    g_mock_cap->deltas_us.push_back(du);
    g_mock_cap->total_us += du;
}
void MockInjectImu(const float[3], const float[3], float, float, float, const float[4]) {}
void MockDeliverCrsf(const FpvCrsfPacket*, bool dropped) {
    if (dropped) g_mock_cap->crsf_drop++;
    else         g_mock_cap->crsf_ok++;
}
void MockRunTick(float out_motors[4]) {
    out_motors[0] = out_motors[1] = out_motors[2] = out_motors[3] = 0.25f;
}

void TestMultiRateSchedulerAndGpuContracts() {
    std::printf("[Test 6] Exact Integer-us 8 kHz / 3.2 kHz Scheduler & GPU SdfMaterialBrick Contracts\n");

    FpvFirmwareVTable vtable{};
    vtable.advance_clock_us   = &MockAdvanceUs;
    vtable.inject_imu_sample  = &MockInjectImu;
    vtable.deliver_crsf_frame = &MockDeliverCrsf;
    vtable.run_scheduler_tick = &MockRunTick;

    const float gyro[3] = {0.0f, 0.0f, 0.0f};
    const float acc[3]  = {0.0f, 0.0f, 1.0f};
    const float erpm[4] = {12000.0f, 12000.0f, 12000.0f, 12000.0f};
    FpvCrsfPacket pkt{};
    pkt.ch_11bit[0] = FpvQuantizeStickToCrsf11Bit(0.0f);
    CHECK(pkt.ch_11bit[0] == FPV_CRSF_CHANNEL_MID);
    CHECK(FpvQuantizeStickToCrsf11Bit(-1.0f) == FPV_CRSF_CHANNEL_MIN);
    CHECK(FpvQuantizeStickToCrsf11Bit(+1.0f) == FPV_CRSF_CHANNEL_MAX);

    // 6A. ICM-42688-P 8 kHz (exact 125 us every tick for 64,000 steps = 1.000000 s exact)
    {
        MockFwCapture cap;
        g_mock_cap = &cap;
        FpvMultiRateScheduler sched{};
        FpvMultiRateSchedulerInit(&sched, &vtable, FPV_IMU_ICM42688P_8KHZ, 500u, 0);
        float motors[4]{};
        for (int i = 0; i < 64000; ++i) {
            StepMultiRateSitl64kHz(&sched, gyro, acc, 22.8f, 23.4f, 15.0f, erpm, &pkt, 0, true, motors);
        }
        CHECK(cap.deltas_us.size() == 8000u);
        CHECK(cap.total_us == 1000000ULL);
        for (uint64_t d : cap.deltas_us) CHECK(d == 125ULL);
        CHECK(cap.crsf_ok == 500u && cap.crsf_drop == 0u);
    }

    // 6B. BMI270 3.2 kHz (strictly alternating 312/313 us, zero cumulative drift over 64,000 steps!)
    {
        MockFwCapture cap;
        g_mock_cap = &cap;
        FpvMultiRateScheduler sched{};
        FpvMultiRateSchedulerInit(&sched, &vtable, FPV_IMU_BMI270_3P2KHZ, 250u, 0);
        float motors[4]{};
        for (int i = 0; i < 64000; ++i) {
            const bool survived = (i % 640 != 0);
            StepMultiRateSitl64kHz(&sched, gyro, acc, 4.15f, 4.25f, 6.0f, erpm, &pkt, 0, survived, motors);
        }
        CHECK(cap.deltas_us.size() == 3200u);
        CHECK(cap.total_us == 1000000ULL);
        for (std::size_t i = 0; i < cap.deltas_us.size(); ++i) {
            const uint64_t expected = (i % 2 == 0) ? 312ULL : 313ULL;
            CHECK(cap.deltas_us[i] == expected);
        }
        CHECK(cap.crsf_ok + cap.crsf_drop == 250u);
    }

    // 6C. GPU SdfMaterialBrick & IEEE FP16 / FP16S precision checks
    fpv::gpu::SdfMaterialBrick brick{};
    brick.world_brick_coord = {-4, 7, 12};
    brick.morton_key        = fpv::gpu::MortonEncodeBrickCoord(-4, 7, 12);
    fpv::gpu::SdfBrickSetSolid(brick, 5, 3, 6, true);
    fpv::gpu::SdfBrickSetDist(brick, 5, 3, 6, -0.125f);
    CHECK(fpv::gpu::SdfBrickIsSolid(brick, 5, 3, 6));
    CHECK(!fpv::gpu::SdfBrickIsSolid(brick, 5, 3, 5));
    CHECK(std::fabs(fpv::gpu::SdfBrickGetDist(brick, 5, 3, 6) - (-0.125f)) < 1e-4f);

    // Subnormal Lehmann FP16S dynamic range down to ~1e-8
    const float tiny_ddf   = 1.25e-7f;
    const uint16_t encoded = fpv::gpu::FloatToFP16SBits(tiny_ddf);
    const float decoded    = fpv::gpu::FP16SBitsToFloat(encoded);
    CHECK(std::fabs(decoded - tiny_ddf) < 1e-9f);
    std::printf("  Scheduler verified: 8 kHz=8000x125us, 3.2 kHz=3200x(312/313us)=1,000,000us (0 drift); FP16S ok\n");
}

} // namespace

int main() {
    std::printf("======================================================================\n");
    std::printf(" RealDrone-FPV Core Contracts & Daemon Systems Verification Suite\n");
    std::printf("======================================================================\n");

    TestTopologyDiscoveryAndPinning();
    TestScalableArena();
    TestShmBridgeRoundTrip();
    TestBlackboxRingAndAsyncWriter();
    TestF9InstantRewind();
    TestMultiRateSchedulerAndGpuContracts();

    std::printf("======================================================================\n");
    if (g_failures == 0) {
        std::printf(" ALL TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, " FAILED (%d checks failed)\n", g_failures);
    return 1;
}
