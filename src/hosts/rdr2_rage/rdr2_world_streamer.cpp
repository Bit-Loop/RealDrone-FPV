// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — RDR2 Dual-Focus World Streamer & Capsule Fan Implementation

#include "rdr2_world_streamer.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace fpv::rdr2 {

namespace {

constexpr float kDegToRad = fpv::kPiF / 180.0f;
constexpr float kRadToDeg = 180.0f / fpv::kPiF;

struct Vec3iHash {
    size_t operator()(const fpv::Vec3i& v) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(v.x)) * 73856093ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(v.y)) * 19349663ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(v.z)) * 83492791ULL;
        return static_cast<size_t>(h);
    }
};

inline fpv::Vec3f RotateDirectionLocal(
    const fpv::Vec3f& fwd,
    const fpv::Vec3f& right,
    const fpv::Vec3f& up,
    float yaw_deg,
    float pitch_deg) noexcept
{
    const float y = yaw_deg * kDegToRad;
    const float p = pitch_deg * kDegToRad;
    const float cp = std::cos(p);
    const float sp = std::sin(p);
    const float cy = std::cos(y);
    const float sy = std::sin(y);
    return (fwd * (cp * cy) + right * (cp * sy) + up * sp).normalized();
}

inline fpv::gpu::ItuMaterialId ClassifyRdr2SurfaceMaterial(
    const fpv::Vec3f& surface_normal,
    const WeatherEnvSample& weather) noexcept
{
    // Upward-facing surfaces are predominantly terrain/ground; vertical surfaces are walls/trees/structures.
    if (surface_normal.z >= 0.75f) {
        return (weather.rain_level_0_1 >= 0.25f || weather.snow_level_0_1 >= 0.25f)
            ? fpv::gpu::ItuMaterialId::WetGround
            : fpv::gpu::ItuMaterialId::MediumDryGround;
    }
    if (surface_normal.z <= -0.75f) {
        return fpv::gpu::ItuMaterialId::WoodFoliage; // Bridges / roof eaves / branches
    }
    return fpv::gpu::ItuMaterialId::Concrete; // Rock faces / masonry / saloon facades
}

} // namespace

fpv::Vec3i WorldToChunkCoord32m(const fpv::Vec3f& world_pos_m) noexcept {
    constexpr float kInv32 = 1.0f / 32.0f;
    return fpv::Vec3i{
        static_cast<int32_t>(std::floor(world_pos_m.x * kInv32)),
        static_cast<int32_t>(std::floor(world_pos_m.y * kInv32)),
        static_cast<int32_t>(std::floor(world_pos_m.z * kInv32))
    };
}

fpv::Vec3f QuatToRageCamEulerDeg(const fpv::Quatd& q_in) noexcept {
    const fpv::Quatd q = q_in.normalized();
    // Body/camera +X forward, +Y left, +Z up -> RAGE camera forward is +Y, right +X, up +Z.
    // Verified RAGE SET_CAM_ROT(cam, pitch, roll, yaw, rotOrder=2) builds Rz(yaw)*Rx(pitch)*Ry(roll),
    // whose 3rd row (world Z of right, fwd, up) is (-cos(p)*sin(r), sin(p), cos(p)*cos(r)).
    // Using atan2(-right.z, up.z) gives exact roll across all +/-180 deg orientations (incl. 3D inverted!).
    const fpv::Vec3d fwd   = q.rotate(fpv::Vec3d{1.0, 0.0, 0.0}).normalized();
    const fpv::Vec3d up    = q.rotate(fpv::Vec3d{0.0, 0.0, 1.0}).normalized();
    const fpv::Vec3d right = fwd.cross(up).normalized();

    const double fz        = std::clamp(fwd.z, -1.0, 1.0);
    const float  pitch_deg = static_cast<float>(std::asin(fz)) * kRadToDeg;
    float        roll_deg  = 0.0f;
    float        yaw_deg   = 0.0f;

    if (std::fabs(fz) < 0.999999) {
        roll_deg = static_cast<float>(std::atan2(-right.z, up.z)) * kRadToDeg;
        yaw_deg  = static_cast<float>(std::atan2(-fwd.x, fwd.y)) * kRadToDeg;
    } else {
        // Straight vertical nose up/down gimbal pole: absorb azimuth cleanly into yaw
        roll_deg = 0.0f;
        yaw_deg  = static_cast<float>(std::atan2(right.y, right.x)) * kRadToDeg;
    }
    return fpv::Vec3f{pitch_deg, roll_deg, yaw_deg};
}

std::vector<CapsuleProbeRay> BuildVelocityFanProbes(
    const fpv::Vec3d& drone_pos_world_m,
    const fpv::Vec3d& drone_vel_world_mps,
    const fpv::Quatd& drone_orientation,
    const StreamerConfig& cfg)
{
    std::vector<CapsuleProbeRay> rays;
    const uint32_t limit = std::max(1u, cfg.max_probes_per_tick);
    rays.reserve(limit);

    const fpv::Vec3f pos   = fpv::ToVec3f(drone_pos_world_m);
    const fpv::Vec3f vel   = fpv::ToVec3f(drone_vel_world_mps);
    const float      speed = vel.length();

    const float range = std::clamp(
        speed * cfg.probe_lookahead_s, cfg.min_probe_range_m, cfg.max_probe_range_m);

    fpv::Vec3f fwd{};
    if (speed > 1.5f) {
        fwd = vel / speed;
    } else {
        fwd = fpv::ToVec3f(drone_orientation.normalized().rotate(fpv::Vec3d{1.0, 0.0, 0.0})).normalized();
        if (fwd.lengthSq() < 1e-6f) {
            fwd = fpv::Vec3f{0.0f, 1.0f, 0.0f};
        }
    }

    const fpv::Vec3f world_up = (std::fabs(fwd.z) < 0.95f)
        ? fpv::Vec3f{0.0f, 0.0f, 1.0f}
        : fpv::Vec3f{1.0f, 0.0f, 0.0f};
    const fpv::Vec3f right = fwd.cross(world_up).normalized();
    const fpv::Vec3f up    = right.cross(fwd).normalized();

    auto add_ray = [&](const fpv::Vec3f& dir, float len, ProbeRole role) {
        if (rays.size() >= limit) return;
        const fpv::Vec3f d = dir.normalized();
        // Start forward/cone probes just outside CoM (0.04 m) so close walls never tunnel;
        // start downward GroundEffect probe 1 capsule-radius ABOVE CoM so low-AGL/landed sweeps
        // avoid RAGE initial-overlap degenerate normals and report accurate ground height.
        const fpv::Vec3f p0 = (role == ProbeRole::GroundEffect)
            ? (pos + fpv::Vec3f{0.0f, 0.0f, cfg.capsule_radius_m})
            : (pos + d * 0.04f);
        const fpv::Vec3f p1 = pos + d * std::max(len, cfg.capsule_radius_m * 3.0f);
        rays.push_back(CapsuleProbeRay{p0, p1, cfg.capsule_radius_m, role});
    };

    // 0: Primary center velocity beam
    add_ray(fwd, range, ProbeRole::CenterVelocity);
    // 1..4: Inner lookahead cone (±18 deg pitch & yaw)
    add_ray(RotateDirectionLocal(fwd, right, up, +18.0f, +10.0f), range * 0.85f, ProbeRole::InnerCone);
    add_ray(RotateDirectionLocal(fwd, right, up, -18.0f, +10.0f), range * 0.85f, ProbeRole::InnerCone);
    add_ray(RotateDirectionLocal(fwd, right, up, +18.0f, -14.0f), range * 0.85f, ProbeRole::InnerCone);
    add_ray(RotateDirectionLocal(fwd, right, up, -18.0f, -14.0f), range * 0.85f, ProbeRole::InnerCone);
    // 5..6: Wide lateral clearance sweep (±40 deg yaw)
    add_ray(RotateDirectionLocal(fwd, right, up, +40.0f, 0.0f),   range * 0.65f, ProbeRole::LateralSweep);
    add_ray(RotateDirectionLocal(fwd, right, up, -40.0f, 0.0f),   range * 0.65f, ProbeRole::LateralSweep);
    // 7: Always-on downward ground-effect probe
    add_ray(fpv::Vec3f{0.0f, 0.0f, -1.0f}, std::min(range, cfg.ground_probe_range_m), ProbeRole::GroundEffect);

    return rays;
}

void BuildHitPatchTriangles(
    const fpv::Vec3f& hit_pos,
    const fpv::Vec3f& surface_normal,
    float half_extent_m,
    fpv::gpu::ItuMaterialId mat_id,
    fpv::shm::ShmCollisionTriangle& out_tri0,
    fpv::shm::ShmCollisionTriangle& out_tri1) noexcept
{
    const float he = std::max(half_extent_m, 0.01f);
    fpv::Vec3f n = surface_normal;
    if (!std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z) || n.lengthSq() < 1e-6f) {
        n = fpv::Vec3f{0.0f, 0.0f, 1.0f};
    } else {
        n = n.normalized();
    }

    const fpv::Vec3f ref = (std::fabs(n.z) < 0.9f)
        ? fpv::Vec3f{0.0f, 0.0f, 1.0f}
        : fpv::Vec3f{1.0f, 0.0f, 0.0f};
    const fpv::Vec3f t1 = ref.cross(n).normalized() * he;
    const fpv::Vec3f t2 = n.cross(t1).normalized() * he;

    const fpv::Vec3f p00 = hit_pos - t1 - t2;
    const fpv::Vec3f p10 = hit_pos + t1 - t2;
    const fpv::Vec3f p11 = hit_pos + t1 + t2;
    const fpv::Vec3f p01 = hit_pos - t1 + t2;

    out_tri0.v0            = p00;
    out_tri0.v1            = p10;
    out_tri0.v2            = p11;
    out_tri0.itu_mat_id    = static_cast<uint8_t>(mat_id);
    out_tri0.surface_flags = 1u;
    out_tri0.reserved      = 0u;

    out_tri1.v0            = p00;
    out_tri1.v1            = p11;
    out_tri1.v2            = p01;
    out_tri1.itu_mat_id    = static_cast<uint8_t>(mat_id);
    out_tri1.surface_flags = 1u;
    out_tri1.reserved      = 0u;
}

Rdr2WorldStreamer::Rdr2WorldStreamer(IRageNativeBackend* backend, StreamerConfig cfg) noexcept
    : backend_(backend), cfg_(cfg)
{}

Rdr2WorldStreamer::~Rdr2WorldStreamer() {
    ForceEmergencyCleanup();
}

bool Rdr2WorldStreamer::BeginFlight(bool chase_mode) {
    if (!backend_) {
        return false;
    }
    if (IsActive()) {
        SetChaseMode(chase_mode);
        return true;
    }

    const RagePed ped = backend_->PlayerPedId();
    if (ped == 0 || !backend_->DoesEntityExist(ped) || backend_->IsEntityDead(ped)) {
        return false;
    }

    player_ped_ = ped;
    const RageVector3 p = backend_->GetEntityCoords(player_ped_);
    home_pos_world_   = fpv::Vec3d{static_cast<double>(p.x), static_cast<double>(p.y), static_cast<double>(p.z)};
    home_heading_deg_ = backend_->GetEntityHeading(player_ped_);

    // Anchor Arthur/John safely at launch position so distant LOD drops never affect the player ped
    backend_->FreezeEntityPosition(player_ped_, true);
    backend_->SetEntityInvincible(player_ped_, true);
    ped_anchored_ = true;

    // Create dedicated scripted FPV/chase camera
    script_cam_ = backend_->CreateCam("DEFAULT_SCRIPTED_CAMERA", true);
    if (script_cam_ != 0) {
        backend_->SetCamCoord(script_cam_, p.x, p.y, p.z + 1.5f);
        backend_->SetCamFov(script_cam_, cfg_.default_fov_deg);
        backend_->SetCamNearClip(script_cam_, cfg_.fpv_near_clip_m);
        backend_->SetCamActive(script_cam_, true);
        backend_->RenderScriptCams(true, false, 0);
    }

    // Engage secondary RAGE streaming focus on launch pad immediately
    backend_->SetFocusPosAndVel(p.x, p.y, p.z + 1.5f, 0.0f, 0.0f, 0.0f);
    backend_->SetHdArea(p.x, p.y, p.z + 1.5f, cfg_.hd_area_radius_m);
    focus_overridden_ = true;
    stats_.focus_updates++;

    state_ = chase_mode ? StreamerState::ActiveChase : StreamerState::ActiveFpv;
    return true;
}

void Rdr2WorldStreamer::SetChaseMode(bool chase_mode) noexcept {
    if (!IsActive()) return;
    state_ = chase_mode ? StreamerState::ActiveChase : StreamerState::ActiveFpv;
}

WeatherEnvSample Rdr2WorldStreamer::SampleWeatherAndWind() const {
    WeatherEnvSample w{};
    if (!backend_) {
        return w;
    }
    w.wind_speed_mps    = std::max(0.0f, backend_->GetWindSpeed());
    const RageVector3 d = backend_->GetWindDirection();
    w.wind_dir          = fpv::Vec3f{d.x, d.y, d.z}.normalized();
    w.wind_world_mps    = w.wind_dir * w.wind_speed_mps;
    w.rain_level_0_1    = std::clamp(backend_->GetRainLevel(), 0.0f, 1.0f);
    w.snow_level_0_1    = std::clamp(backend_->GetSnowLevel(), 0.0f, 1.0f);
    w.prev_weather_hash = backend_->GetPrevWeatherTypeHash();
    w.next_weather_hash = backend_->GetNextWeatherTypeHash();

    // Cold snowy Ambarino air is denser than warm Lemoyne air (ideal-gas approximation)
    w.air_temp_c       = 20.0f - 24.0f * w.snow_level_0_1 - 4.0f * w.rain_level_0_1;
    const float temp_k = std::max(230.0f, w.air_temp_c + 273.15f);
    w.air_density_kgm3 = fpv::kAirDensitySeaLevel * (288.15f / temp_k);
    return w;
}

void Rdr2WorldStreamer::PollAndFlushPendingProbes(const WeatherEnvSample& weather, WineShmClient* shm) {
    if (!backend_ || pending_probes_.empty()) {
        return;
    }

    std::unordered_map<fpv::Vec3i, fpv::shm::ShmCollisionChunkMsg, Vec3iHash> batches;
    std::vector<PendingProbe> still_pending;
    still_pending.reserve(pending_probes_.size());

    constexpr uint8_t kMaxPendingProbeAgeTicks = 8u;
    for (PendingProbe probe : pending_probes_) {
        const ShapeTestResult res = backend_->GetShapeTestResult(probe.handle);
        if (res.status == 1) {
            // Still executing asynchronously inside RAGE physics; expire stale handles so queue never stalls
            if (++probe.age_ticks <= kMaxPendingProbeAgeTicks) {
                still_pending.push_back(probe);
            }
            continue;
        }
        if (res.status == 2 && res.hit) {
            const fpv::Vec3f hit_pos{res.end_coords.x, res.end_coords.y, res.end_coords.z};
            if (!std::isfinite(hit_pos.x) || !std::isfinite(hit_pos.y) || !std::isfinite(hit_pos.z)) {
                continue;
            }
            stats_.hits_collected++;
            fpv::Vec3f hit_n{res.surface_normal.x, res.surface_normal.y, res.surface_normal.z};
            if (!std::isfinite(hit_n.x) || !std::isfinite(hit_n.y) || !std::isfinite(hit_n.z) ||
                hit_n.lengthSq() < 1e-6f) {
                hit_n = fpv::Vec3f{0.0f, 0.0f, 1.0f};
            } else {
                hit_n = hit_n.normalized();
            }
            const fpv::Vec3i chunk_coord = WorldToChunkCoord32m(hit_pos);

            auto& msg = batches[chunk_coord];
            if (msg.num_triangles == 0u && msg.num_boxes == 0u) {
                msg.chunk_coord_32m = chunk_coord;
                msg.flags           = fpv::shm::kChunkFlagAppend | fpv::shm::kChunkFlagLookaheadHit;
                msg.chunk_version   = ++chunk_version_;
            }

            if (msg.num_triangles + 2u <= fpv::shm::kMaxChunkTriangles) {
                const fpv::gpu::ItuMaterialId mat = ClassifyRdr2SurfaceMaterial(hit_n, weather);
                BuildHitPatchTriangles(
                    hit_pos,
                    hit_n,
                    cfg_.hit_patch_half_m,
                    mat,
                    msg.triangles[msg.num_triangles],
                    msg.triangles[msg.num_triangles + 1u]);
                msg.num_triangles += 2u;
            }
        }
    }

    pending_probes_ = std::move(still_pending);

    if (shm && shm->IsConnected()) {
        for (const auto& kv : batches) {
            if (kv.second.num_triangles > 0u || kv.second.num_boxes > 0u) {
                if (shm->PushCollisionChunk(kv.second)) {
                    stats_.chunks_pushed++;
                }
            }
        }
    }
}

void Rdr2WorldStreamer::DispatchLookaheadProbes(const fpv::shm::ShmHostRenderSnapshot& snap) {
    if (!backend_) {
        return;
    }
    // Keep outstanding queue bounded so CCD0 frame time stays flat
    if (pending_probes_.size() >= cfg_.max_probes_per_tick * 2u) {
        return;
    }

    const std::vector<CapsuleProbeRay> rays = BuildVelocityFanProbes(
        snap.drone_pos_world_m, snap.drone_vel_world_mps, snap.drone_orientation, cfg_);

    for (const CapsuleProbeRay& ray : rays) {
        const RageHandle h = backend_->StartShapeTestCapsule(
            ray.start_world_m.x, ray.start_world_m.y, ray.start_world_m.z,
            ray.end_world_m.x,   ray.end_world_m.y,   ray.end_world_m.z,
            ray.radius_m,
            cfg_.shapetest_flags,
            player_ped_,
            7);
        if (h != 0) {
            pending_probes_.push_back(PendingProbe{h, ray.role, 0u});
            stats_.probes_dispatched++;
        }
    }
}

void Rdr2WorldStreamer::TickStreaming(
    const fpv::shm::ShmHostRenderSnapshot& snap,
    WineShmClient* shm,
    uint64_t host_time_ns,
    uint32_t viewport_width,
    uint32_t viewport_height,
    const HostKeyboardPilotState* pilot_kbd)
{
    if (!backend_ || !IsActive()) {
        return;
    }

    // 1. Dual-focus streaming: keep Arthur anchored at home while shifting RAGE focus to predicted quad pos
    const fpv::Vec3d focus_pos =
        snap.drone_pos_world_m + snap.drone_vel_world_mps * static_cast<double>(cfg_.focus_lookahead_s);

    backend_->SetFocusPosAndVel(
        static_cast<float>(focus_pos.x),
        static_cast<float>(focus_pos.y),
        static_cast<float>(focus_pos.z),
        static_cast<float>(snap.drone_vel_world_mps.x),
        static_cast<float>(snap.drone_vel_world_mps.y),
        static_cast<float>(snap.drone_vel_world_mps.z));
    backend_->SetHdArea(
        static_cast<float>(snap.drone_pos_world_m.x),
        static_cast<float>(snap.drone_pos_world_m.y),
        static_cast<float>(snap.drone_pos_world_m.z),
        cfg_.hd_area_radius_m);
    focus_overridden_ = true;
    stats_.focus_updates++;

    // 2. Update scripted FPV or chase camera
    if (script_cam_ != 0) {
        fpv::Vec3d cam_pos = snap.camera_pos_world_m;
        if (state_ == StreamerState::ActiveChase) {
            const fpv::Vec3d back = snap.drone_orientation.rotate(fpv::Vec3d{-1.8, 0.0, 0.45});
            cam_pos = snap.drone_pos_world_m + back;
        }
        const fpv::Vec3f euler_deg = QuatToRageCamEulerDeg(snap.camera_orientation);
        backend_->SetCamCoord(
            script_cam_,
            static_cast<float>(cam_pos.x),
            static_cast<float>(cam_pos.y),
            static_cast<float>(cam_pos.z));
        backend_->SetCamRot(script_cam_, euler_deg.x, euler_deg.y, euler_deg.z, 2);
        if (snap.camera_fov_deg >= 40.0f && snap.camera_fov_deg <= 165.0f) {
            backend_->SetCamFov(script_cam_, snap.camera_fov_deg);
        }
    }

    // 3. Weather/wind telemetry + lookahead capsule fan geometry extraction -> SHM
    const WeatherEnvSample weather = SampleWeatherAndWind();
    PollAndFlushPendingProbes(weather, shm);
    DispatchLookaheadProbes(snap);

    if (shm && shm->IsConnected()) {
        fpv::shm::ShmHostEnvInput env{};
        env.host_time_ns           = host_time_ns;
        env.pilot_pos_world_m      = home_pos_world_;
        const float h_rad          = home_heading_deg_ * kDegToRad;
        env.pilot_forward_world    = fpv::Vec3f{-std::sin(h_rad), std::cos(h_rad), 0.0f};
        env.ambient_wind_world_mps = weather.wind_world_mps;
        env.air_density_kgm3       = weather.air_density_kgm3;
        env.air_temp_c             = weather.air_temp_c;
        env.rain_intensity_0_1     = weather.rain_level_0_1;
        env.host_frame_dt_s        = backend_->GetFrameTime();
        env.cmos_readout_time_s    = cfg_.cmos_readout_time_s;
        env.cmos_exposure_time_s   = cfg_.cmos_exposure_time_s;
        env.viewport_width         = viewport_width;
        env.viewport_height        = viewport_height;
        env.host_paused            = 0u;
        env.host_focus_on_drone    = focus_overridden_ ? 1u : 0u;
        env.active_host_engine     = static_cast<uint32_t>(fpv::shm::ShmHostEngine::Rdr2Vulkan);
        if (pilot_kbd && pilot_kbd->active) {
            env.pilot_input_active = 1u;
            for (int a = 0; a < 4; ++a) env.pilot_axes_aetr[a] = pilot_kbd->axes_aetr[a];
            env.pilot_buttons      = pilot_kbd->buttons;
        } else {
            env.pilot_input_active = 0u;
            env.pilot_buttons      = 0u;
        }

        shm->PublishHostEnv(env);
        shm->UpdateHostHeartbeat(host_time_ns);
        stats_.env_updates++;
    }
}

void Rdr2WorldStreamer::EndFlight() {
    if (state_ == StreamerState::Inactive && !focus_overridden_ && !ped_anchored_ && script_cam_ == 0) {
        return;
    }
    state_ = StreamerState::Recalling;
    ForceEmergencyCleanup();
}

void Rdr2WorldStreamer::ForceEmergencyCleanup() noexcept {
    pending_probes_.clear();

    if (backend_) {
        try {
            RagePed ped = player_ped_;
            if (ped == 0 || !backend_->DoesEntityExist(ped)) {
                ped = backend_->PlayerPedId();
            }

            // GUARANTEED CLEAR_FOCUS (0x86CCAF7CE493EFBE) + SET_FOCUS_ENTITY (0x955AEDD58F4BD309)
            if (focus_overridden_) {
                backend_->ClearHdArea();
                backend_->ClearFocus();
                stats_.clear_focus_calls++;
                if (ped != 0 && backend_->DoesEntityExist(ped)) {
                    backend_->SetFocusEntity(ped);
                }
                focus_overridden_ = false;
            }

            if (script_cam_ != 0) {
                backend_->RenderScriptCams(false, false, 0);
                backend_->SetCamActive(script_cam_, false);
                backend_->DestroyCam(script_cam_, false);
                script_cam_ = 0;
            }

            if (ped_anchored_) {
                if (ped != 0 && backend_->DoesEntityExist(ped)) {
                    backend_->FreezeEntityPosition(ped, false);
                    backend_->SetEntityInvincible(ped, false);
                }
                ped_anchored_ = false;
            }
        } catch (...) {
            focus_overridden_ = false;
            ped_anchored_     = false;
            script_cam_       = 0;
        }
    } else {
        focus_overridden_ = false;
        ped_anchored_     = false;
        script_cam_       = 0;
    }

    state_ = StreamerState::Inactive;
}

} // namespace fpv::rdr2
