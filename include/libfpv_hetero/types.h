// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// Canonical core math, 6-DOF state, blade damage, rotor telemetry, aero feedback,
// and quadcopter preset contracts for RealDrone-FPV (libfpv-hetero).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__)
#define FPV_HD __host__ __device__
#else
#define FPV_HD
#endif

namespace fpv {

// =============================================================================
// Core Physical & Structural Constants
// =============================================================================
inline constexpr int      kMaxMotors            = 4;
inline constexpr int      kMaxBladesPerRotor    = 4;
inline constexpr int      kBemtStations         = 16;
inline constexpr int      kWakeProbeStations    = 64; // 4 rotors x 16 radial stations
inline constexpr uint32_t kMasterPhysicsHz      = 64000u;
inline constexpr uint64_t kMasterPhysicsStepNs  = 15625ULL; // 1e9 / 64000 exact
inline constexpr double   kMasterPhysicsDt      = 1.0 / 64000.0;
inline constexpr uint32_t kAudioSampleRateHz    = 48000u;
inline constexpr uint32_t kAudioRingFrames      = 65536u;

inline constexpr double kPi                     = 3.14159265358979323846;
inline constexpr double kTwoPi                  = 6.28318530717958647692;
inline constexpr float  kPiF                    = 3.14159265358979323846f;
inline constexpr float  kTwoPiF                 = 6.28318530717958647692f;
inline constexpr double kGravityMps2            = 9.80665;
inline constexpr float  kAirDensitySeaLevel     = 1.225f;
inline constexpr float  kAirDynViscosity        = 1.81e-5f;
inline constexpr float  kAirKinViscosity        = 1.5e-5f;
inline constexpr float  kSpeedOfSoundMps        = 343.0f;

// =============================================================================
// Portable Host/Device Math Primitives (Trivially Copyable, Standard Layout)
// =============================================================================
struct Vec3i {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;

    FPV_HD constexpr Vec3i operator+(const Vec3i& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    FPV_HD constexpr Vec3i operator-(const Vec3i& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    FPV_HD constexpr bool  operator==(const Vec3i& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
    FPV_HD constexpr bool  operator!=(const Vec3i& o) const noexcept { return !(*this == o); }
};

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    FPV_HD constexpr Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    FPV_HD constexpr Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    FPV_HD constexpr Vec3f operator-() const noexcept { return {-x, -y, -z}; }
    FPV_HD constexpr Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    FPV_HD constexpr Vec3f operator/(float s) const noexcept {
        const float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }
    FPV_HD constexpr Vec3f& operator+=(const Vec3f& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    FPV_HD constexpr Vec3f& operator-=(const Vec3f& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    FPV_HD constexpr Vec3f& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }

    FPV_HD constexpr float dot(const Vec3f& o) const noexcept { return x * o.x + y * o.y + z * o.z; }
    FPV_HD constexpr Vec3f cross(const Vec3f& o) const noexcept {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    FPV_HD constexpr float lengthSq() const noexcept { return dot(*this); }
    FPV_HD inline float    length() const noexcept { return std::sqrt(lengthSq()); }
    FPV_HD inline Vec3f    normalized(float eps = 1e-12f) const noexcept {
        const float len = length();
        return (len > eps) ? (*this / len) : Vec3f{0.0f, 0.0f, 0.0f};
    }
};

FPV_HD constexpr Vec3f operator*(float s, const Vec3f& v) noexcept { return v * s; }

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    FPV_HD constexpr Vec3d operator+(const Vec3d& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    FPV_HD constexpr Vec3d operator-(const Vec3d& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    FPV_HD constexpr Vec3d operator-() const noexcept { return {-x, -y, -z}; }
    FPV_HD constexpr Vec3d operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
    FPV_HD constexpr Vec3d operator/(double s) const noexcept {
        const double inv = 1.0 / s;
        return {x * inv, y * inv, z * inv};
    }
    FPV_HD constexpr Vec3d& operator+=(const Vec3d& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    FPV_HD constexpr Vec3d& operator-=(const Vec3d& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    FPV_HD constexpr Vec3d& operator*=(double s) noexcept { x *= s; y *= s; z *= s; return *this; }

    FPV_HD constexpr double dot(const Vec3d& o) const noexcept { return x * o.x + y * o.y + z * o.z; }
    FPV_HD constexpr Vec3d  cross(const Vec3d& o) const noexcept {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    FPV_HD constexpr double lengthSq() const noexcept { return dot(*this); }
    FPV_HD inline double    length() const noexcept { return std::sqrt(lengthSq()); }
    FPV_HD inline Vec3d     normalized(double eps = 1e-15) const noexcept {
        const double len = length();
        return (len > eps) ? (*this / len) : Vec3d{0.0, 0.0, 0.0};
    }
};

FPV_HD constexpr Vec3d operator*(double s, const Vec3d& v) noexcept { return v * s; }

FPV_HD constexpr Vec3f ToVec3f(const Vec3d& v) noexcept {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}
FPV_HD constexpr Vec3d ToVec3d(const Vec3f& v) noexcept {
    return {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)};
}

// Hamilton unit quaternion (w, x, y, z) representing body-to-world rotation.
struct Quatd {
    double w = 1.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    FPV_HD static constexpr Quatd Identity() noexcept { return {1.0, 0.0, 0.0, 0.0}; }

    FPV_HD constexpr Quatd conjugate() const noexcept { return {w, -x, -y, -z}; }
    FPV_HD constexpr double normSq() const noexcept { return w * w + x * x + y * y + z * z; }

    FPV_HD inline Quatd normalized() const noexcept {
        const double n = std::sqrt(normSq());
        if (n <= 1e-15) return Identity();
        const double inv = 1.0 / n;
        return {w * inv, x * inv, y * inv, z * inv};
    }

    FPV_HD constexpr Quatd operator*(const Quatd& q) const noexcept {
        return {
            w * q.w - x * q.x - y * q.y - z * q.z,
            w * q.x + x * q.w + y * q.z - z * q.y,
            w * q.y - x * q.z + y * q.w + z * q.x,
            w * q.z + x * q.y - y * q.x + z * q.w
        };
    }

    // Rotate vector from body frame to world frame: q * (0, v) * q^-1
    FPV_HD constexpr Vec3d rotate(const Vec3d& v) const noexcept {
        const Vec3d u{x, y, z};
        const Vec3d t = u.cross(v) * 2.0;
        return v + t * w + u.cross(t);
    }

    // Rotate vector from world frame to body frame: q^-1 * (0, v) * q
    FPV_HD constexpr Vec3d rotateInverse(const Vec3d& v) const noexcept {
        return conjugate().rotate(v);
    }
};

static_assert(sizeof(Vec3i) == 12, "Vec3i must be 12 bytes");
static_assert(sizeof(Vec3f) == 12, "Vec3f must be 12 bytes");
static_assert(sizeof(Vec3d) == 24, "Vec3d must be 24 bytes");
static_assert(sizeof(Quatd) == 32, "Quatd must be 32 bytes");
static_assert(std::is_trivially_copyable_v<Vec3i> && std::is_standard_layout_v<Vec3i>);
static_assert(std::is_trivially_copyable_v<Vec3f> && std::is_standard_layout_v<Vec3f>);
static_assert(std::is_trivially_copyable_v<Vec3d> && std::is_standard_layout_v<Vec3d>);
static_assert(std::is_trivially_copyable_v<Quatd> && std::is_standard_layout_v<Quatd>);

// =============================================================================
// Rotor Damage, Telemetry, 6-DOF State & Aero Feedback Contracts
// =============================================================================
enum class DronePresetClass : uint32_t {
    Whoop31_40mm  = 0,
    Freestyle35In = 1,
    Freestyle51In = 2,
    Custom        = 3
};

enum class BatteryPresetClass : uint32_t {
    Whoop1S_LiHV_BT20 = 0,
    Whoop1S_LiHV_PH20 = 1,
    Freestyle4S_XT30  = 2,
    Freestyle6S_XT60  = 3,
    Custom            = 4
};

// Per-motor, per-blade 16-station structural survival & plastic deformation state.
// Bit i (0..15) in intact_mask[motor][blade] maps directly to AVX-512 __mmask16
// in Workstream 1.3 (0 = sheared/missing station, 1 = intact station).
struct alignas(64) BladeDamageState {
    uint16_t intact_mask[kMaxMotors][kMaxBladesPerRotor];       // 0xFFFF = undamaged
    float    delta_theta_bend[kMaxMotors][kMaxBladesPerRotor][kBemtStations]; // Plastic pitch bend [rad]
    float    surviving_radius_m[kMaxMotors][kMaxBladesPerRotor]; // Outer intact radius [m] for rotor shader
    float    eccentricity_mr[kMaxMotors][kMaxBladesPerRotor];    // Centrifugal imbalance delta(mr) [kg*m]
    uint32_t total_impacts;
    uint32_t damage_epoch;

    inline void resetIntact(float rotor_radius_m) noexcept {
        std::memset(this, 0, sizeof(*this));
        for (int m = 0; m < kMaxMotors; ++m) {
            for (int b = 0; b < kMaxBladesPerRotor; ++b) {
                intact_mask[m][b]        = 0xFFFFu;
                surviving_radius_m[m][b] = rotor_radius_m;
            }
        }
    }
};

// Per-motor kinematic, electrical, thermal, and aeroelastic state.
struct alignas(64) RotorTelemetry {
    float  omega_rad_s[kMaxMotors];      // Signed shaft speed (+CCW, -CW) [rad/s]
    float  rpm[kMaxMotors];              // Unsigned mechanical RPM
    float  erpm[kMaxMotors];             // Electrical RPM (rpm * pole_pairs) for Betaflight RPM filter
    float  azimuth_rad[kMaxMotors];      // Blade 0 azimuth psi_0 [rad] in [0, 2*pi)
    float  mean_beta_rad[kMaxMotors];    // Mean blade flapping cone angle beta_0 [rad]
    float  mean_twist_rad[kMaxMotors];   // Mean 1st-mode torsional twist [rad]
    float  thrust_n[kMaxMotors];         // Instantaneous rotor thrust [N]
    float  torque_nm[kMaxMotors];        // Instantaneous aerodynamic reaction torque [N*m]
    float  motor_current_a[kMaxMotors];  // Winding phase/DC equivalent current [A]
    float  winding_temp_c[kMaxMotors];   // Copper stator temperature [deg C]
    float  throttle_cmd[kMaxMotors];     // Normalized FC motor output [0..1]
    int8_t spin_dir[kMaxMotors];         // +1 = CCW, -1 = CW
    uint32_t pad[3];
};

// Authoritative 64 kHz rigid-body, battery, rotor, and damage state snapshot.
// Used identically by Core 8 physics, F9 Instant Rewind ring, and host snapshots.
struct alignas(64) DroneState6DOF {
    uint64_t         step_64k;
    uint64_t         sim_time_ns;        // Exact integer ns (step_64k * 15625)
    Vec3d            pos_world_m;        // World-space CoM position [m]
    Vec3d            vel_world_mps;      // World-space CoM linear velocity [m/s]
    Quatd            orientation;        // Body-to-world unit quaternion
    Vec3d            omega_body_rad_s;   // Body-frame angular rate [rad/s]
    Vec3d            accel_body_mps2;    // Body-frame specific force (proper acceleration) [m/s^2]
    Vec3d            total_force_world_n;
    Vec3d            total_torque_body_nm;
    float            vbat_sag_v;         // Loaded bus voltage [V]
    float            vbat_ocv_v;         // Unloaded pack OCV [V]
    float            ibat_a;             // Total pack current [A]
    float            soc_0_1;            // Battery state-of-charge [0..1]
    float            v_p1_v;             // 2-RC Thevenin polarization state 1 per cell [V]
    float            v_p2_v;             // 2-RC Thevenin polarization state 2 per cell [V]
    float            cell_temp_c;        // Cell temperature [deg C]
    float            mah_drawn;          // Cumulative consumed capacity [mAh]
    uint32_t         armed;              // 0 = disarmed, 1 = armed
    uint32_t         crashed;            // 0 = airborne/normal, 1 = crash latched
    uint32_t         flight_mode;        // 0 = Acro, 1 = Angle, 2 = Horizon, 3 = Turtle
    uint32_t         reserved;
    RotorTelemetry   rotors;
    BladeDamageState damage;
};

// Compact per-frame aerodynamic, virtual IMU, and diagnostic feedback packet.
struct alignas(64) AeroFeedbackPacket {
    uint64_t step_64k;
    uint64_t sim_time_ns;
    float    gyro_raw_dps[3];            // Unfiltered body + vibration gyro [deg/s]
    float    gyro_aaf_dps[3];            // Silicone grommet + AAF virtual IMU gyro [deg/s]
    float    acc_aaf_g[3];               // Filtered virtual IMU accelerometer [g]
    float    erpm[kMaxMotors];           // Electrical RPM for Betaflight bidirectional DShot telemetry
    float    vbat_sag_v;
    float    vbat_ocv_v;
    float    ibat_a;
    float    total_thrust_n;
    float    total_power_w;
    float    max_tip_mach;
    float    ground_effect_ratio;        // Instantaneous T / T_OGE ratio
    float    substep_exec_us;            // Measured Core 8 execution latency [us]
    Vec3f    net_aero_force_world_n;
    Vec3f    net_aero_torque_body_nm;
    Vec3f    duct_force_body_n;
    Vec3f    duct_moment_body_nm;
};

// Complete physical quadcopter preset parameters (aligned with ARCHITECTURE_AND_MATH.md Section 2.1).
struct alignas(64) SimPresetParams {
    DronePresetClass   preset_class;
    BatteryPresetClass battery_class;
    char               name[64];

    // Rigid body & frame geometry
    float  mass_kg;
    Vec3f  inertia_diag_kgm2;
    Vec3f  motor_pos_body_m[kMaxMotors]; // Betaflight quad-X layout: M0=RR, M1=FR, M2=RL, M3=FL
    int8_t motor_spin_dir[kMaxMotors];   // +1 CCW, -1 CW
    float  drag_area_xyz_m2[3];          // Body Cd*A along body X/Y/Z [m^2]
    float  camera_tilt_deg;
    float  camera_fov_deg;
    Vec3f  camera_offset_body_m;

    // 16-station BEMT & 2-mode blade aeroelastic parameters
    uint32_t num_blades;                 // 2, 3, or 4
    float    rotor_radius_m;             // R [m]
    float    hub_radius_m;               // r_hub = 0.15 * R [m]
    float    hinge_offset_m;             // e_beta [m]
    float    elastic_axis_offset_m;      // e_ea [m]
    float    mean_chord_m;               // c_mean [m]
    float    aspect_ratio;               // AR = R / c_75
    float    pitch_root_rad;             // Geometric twist at root [rad]
    float    pitch_tip_rad;              // Geometric twist at tip [rad]
    float    blade_mass_kg;              // Single blade mass [kg]
    float    k_p_beta;                   // Pitch-flap coupling K_{p,beta}
    float    k_beta;                     // Flapping root stiffness [N*m/rad]
    float    c_beta;                     // Flapping structural damping [N*m*s/rad]
    float    eps_beta;                   // Hinge offset centrifugal stiffening factor
    float    k_theta;                    // Torsional root stiffness [N*m/rad]
    float    c_theta;                    // Torsional structural damping [N*m*s/rad]

    // 360-degree Re-scaled laminar + Viterna-Corrigan polar parameters
    float re_ref;                        // Reference Re at 75% R
    float alpha_stall_ref_rad;           // Stall AoA at re_ref [rad]
    float alpha_zero_lift_rad;           // Zero-lift AoA alpha_0 [rad]
    float cl_stall;                      // C_{L,s}
    float cd_stall;                      // C_{D,s}
    float cd0_ref;                       // Zero-lift drag at re_ref
    float cd_max;                        // Flat-plate drag at 90 deg (1.11 + 0.018*AR)
    float reverse_eff_factor;            // Turtle Mode / reverse flow factor (0.72)

    // Shrouded whoop duct parameters (active when has_duct != 0)
    uint32_t has_duct;
    float    duct_outer_radius_m;
    float    duct_height_m;
    float    duct_tip_gap_m;
    float    duct_lip_radius_m;
    float    duct_sigma_d;               // Ideal diffuser expansion ratio
    float    duct_cm_lip;                // Crosswind lip pitching moment coefficient
    float    duct_friction_mu_k;         // Viscoelastic wall-ride kinetic friction (~0.18)

    // 2-RC Thevenin battery & brushless motor powertrain
    uint32_t series_cells;               // 1S, 4S, 6S, etc.
    uint32_t is_lihv;                    // 1 = 4.35V LiHV, 0 = 4.20V LiPo
    float    cell_v_max;                 // 4.35f or 4.20f
    float    capacity_ah;
    float    r0_cell_ohm;
    float    r_harness_ohm;
    float    tau1_s;
    float    r1_cell_ohm;
    float    tau2_s;
    float    r2_cell_ohm;
    float    motor_kv_rpm_v;
    float    motor_rm_ohm;
    float    motor_i0_a;
    float    motor_inertia_kgm2;
    uint32_t motor_pole_pairs;           // Typically 7 (14-pole) or 6 (12-pole whoop)

    // Virtual IMU & ELRS defaults
    uint32_t imu_model;                  // 0 = ICM-42688-P (8 kHz), 1 = BMI270 (3.2 kHz)
    uint32_t elrs_rate_hz;               // 125..1000 Hz
    float    fc_mount_freq_hz;           // Silicone grommet natural frequency [Hz]
    float    fc_mount_zeta;              // Silicone grommet damping ratio
};

static_assert(std::is_trivially_copyable_v<BladeDamageState> && std::is_standard_layout_v<BladeDamageState>);
static_assert(std::is_trivially_copyable_v<RotorTelemetry> && std::is_standard_layout_v<RotorTelemetry>);
static_assert(std::is_trivially_copyable_v<DroneState6DOF> && std::is_standard_layout_v<DroneState6DOF>);
static_assert(std::is_trivially_copyable_v<AeroFeedbackPacket> && std::is_standard_layout_v<AeroFeedbackPacket>);
static_assert(std::is_trivially_copyable_v<SimPresetParams> && std::is_standard_layout_v<SimPresetParams>);

// =============================================================================
// Canonical Factory Presets (Matching ARCHITECTURE_AND_MATH.md Section 2.1)
// =============================================================================
inline SimPresetParams MakePreset51InchFreestyle() noexcept {
    SimPresetParams p{};
    p.preset_class       = DronePresetClass::Freestyle51In;
    p.battery_class      = BatteryPresetClass::Freestyle6S_XT60;
    std::memcpy(p.name, "5.1in_Freestyle_6S_XT60", 24);

    p.mass_kg            = 0.680f;
    p.inertia_diag_kgm2  = {0.0038f, 0.0042f, 0.0068f};
    const float arm      = 0.080f; // ~225mm wheelbase
    p.motor_pos_body_m[0] = {-arm, -arm, 0.015f}; // M0: Rear-Right
    p.motor_pos_body_m[1] = {+arm, -arm, 0.015f}; // M1: Front-Right
    p.motor_pos_body_m[2] = {-arm, +arm, 0.015f}; // M2: Rear-Left
    p.motor_pos_body_m[3] = {+arm, +arm, 0.015f}; // M3: Front-Left
    p.motor_spin_dir[0]   = +1; // Props-in standard Betaflight Quad-X
    p.motor_spin_dir[1]   = -1;
    p.motor_spin_dir[2]   = -1;
    p.motor_spin_dir[3]   = +1;
    p.drag_area_xyz_m2[0] = 0.014f;
    p.drag_area_xyz_m2[1] = 0.016f;
    p.drag_area_xyz_m2[2] = 0.028f;
    p.camera_tilt_deg     = 25.0f;
    p.camera_fov_deg      = 120.0f;
    p.camera_offset_body_m = {0.045f, 0.0f, 0.025f};

    p.num_blades            = 3u;
    p.rotor_radius_m        = 0.06477f; // 5.1 inch diameter / 2
    p.hub_radius_m          = 0.15f * p.rotor_radius_m;
    p.hinge_offset_m        = 0.010f;
    p.elastic_axis_offset_m = 0.0012f;
    p.mean_chord_m          = 0.01157f;
    p.aspect_ratio          = 5.6f;
    p.pitch_root_rad        = 0.56f;
    p.pitch_tip_rad         = 0.24f;
    p.blade_mass_kg         = 0.0014f;
    p.k_p_beta              = 0.12f;
    p.k_beta                = 0.85f;
    p.c_beta                = 0.0012f;
    p.eps_beta              = 0.18f;
    p.k_theta               = 0.42f;
    p.c_theta               = 0.0005f;

    p.re_ref              = 110000.0f;
    p.alpha_stall_ref_rad = 14.0f * (kPiF / 180.0f);
    p.alpha_zero_lift_rad = -0.035f;
    p.cl_stall            = 1.15f;
    p.cd_stall            = 0.028f;
    p.cd0_ref             = 0.016f;
    p.cd_max              = 1.2108f;
    p.reverse_eff_factor  = 0.72f;

    p.has_duct            = 0u;
    p.duct_friction_mu_k  = 0.18f;

    p.series_cells        = 6u;
    p.is_lihv             = 0u;
    p.cell_v_max          = 4.20f;
    p.capacity_ah         = 1.300f;
    p.r0_cell_ohm         = 0.0048f;
    p.r_harness_ohm       = 0.0016f;
    p.tau1_s              = 0.25f;
    p.r1_cell_ohm         = 0.0020f;
    p.tau2_s              = 5.0f;
    p.r2_cell_ohm         = 0.0035f;
    p.motor_kv_rpm_v      = 1950.0f;
    p.motor_rm_ohm        = 0.058f;
    p.motor_i0_a          = 1.1f;
    p.motor_inertia_kgm2  = 4.8e-6f;
    p.motor_pole_pairs    = 7u;

    p.imu_model           = 0u; // ICM-42688-P 8 kHz
    p.elrs_rate_hz        = 500u;
    p.fc_mount_freq_hz    = 180.0f;
    p.fc_mount_zeta       = 0.22f;
    return p;
}

inline SimPresetParams MakePresetWhoop65mm(bool ph20_legacy = false) noexcept {
    SimPresetParams p{};
    p.preset_class  = DronePresetClass::Whoop31_40mm;
    p.battery_class = ph20_legacy ? BatteryPresetClass::Whoop1S_LiHV_PH20
                                  : BatteryPresetClass::Whoop1S_LiHV_BT20;
    if (ph20_legacy) {
        std::memcpy(p.name, "65mm_Whoop_1S_PH20", 19);
    } else {
        std::memcpy(p.name, "65mm_Whoop_1S_BT20", 19);
    }

    p.mass_kg            = 0.0265f; // 18.2g dry + 8.3g 300mAh 1S LiHV
    p.inertia_diag_kgm2  = {1.4e-5f, 1.5e-5f, 2.5e-5f};
    const float arm      = 0.023f; // 65mm wheelbase
    p.motor_pos_body_m[0] = {-arm, -arm, 0.005f};
    p.motor_pos_body_m[1] = {+arm, -arm, 0.005f};
    p.motor_pos_body_m[2] = {-arm, +arm, 0.005f};
    p.motor_pos_body_m[3] = {+arm, +arm, 0.005f};
    p.motor_spin_dir[0]   = -1; // Props-out typical whoop
    p.motor_spin_dir[1]   = +1;
    p.motor_spin_dir[2]   = +1;
    p.motor_spin_dir[3]   = -1;
    p.drag_area_xyz_m2[0] = 0.0022f;
    p.drag_area_xyz_m2[1] = 0.0022f;
    p.drag_area_xyz_m2[2] = 0.0045f;
    p.camera_tilt_deg     = 20.0f;
    p.camera_fov_deg      = 125.0f;
    p.camera_offset_body_m = {0.015f, 0.0f, 0.012f};

    p.num_blades            = 3u;
    p.rotor_radius_m        = 0.0155f; // 31mm triblade
    p.hub_radius_m          = 0.15f * p.rotor_radius_m;
    p.hinge_offset_m        = 0.0025f;
    p.elastic_axis_offset_m = 0.0003f;
    p.mean_chord_m          = 0.00484f;
    p.aspect_ratio          = 3.2f;
    p.pitch_root_rad        = 0.52f;
    p.pitch_tip_rad         = 0.28f;
    p.blade_mass_kg         = 0.00009f;
    p.k_p_beta              = 0.08f;
    p.k_beta                = 0.035f;
    p.c_beta                = 0.00008f;
    p.eps_beta              = 0.15f;
    p.k_theta               = 0.018f;
    p.c_theta               = 0.00003f;

    p.re_ref              = 15000.0f;
    p.alpha_stall_ref_rad = 11.5f * (kPiF / 180.0f);
    p.alpha_zero_lift_rad = -0.025f;
    p.cl_stall            = 0.78f;
    p.cd_stall            = 0.065f;
    p.cd0_ref             = 0.036f;
    p.cd_max              = 1.1676f;
    p.reverse_eff_factor  = 0.72f;

    p.has_duct            = 1u;
    p.duct_outer_radius_m = 0.0182f;
    p.duct_height_m       = 0.0110f;
    p.duct_tip_gap_m      = 0.0007f;
    p.duct_lip_radius_m   = 0.0020f;
    p.duct_sigma_d        = 1.12f;
    p.duct_cm_lip         = 0.16f;
    p.duct_friction_mu_k  = 0.18f;

    p.series_cells        = 1u;
    p.is_lihv             = 1u;
    p.cell_v_max          = 4.35f;
    p.capacity_ah         = 0.300f;
    if (ph20_legacy) {
        p.r0_cell_ohm   = 0.0310f;
        p.r_harness_ohm = 0.0180f;
        p.tau1_s        = 0.45f;
        p.r1_cell_ohm   = 0.0090f;
        p.tau2_s        = 8.0f;
        p.r2_cell_ohm   = 0.0180f;
    } else {
        p.r0_cell_ohm   = 0.0190f;
        p.r_harness_ohm = 0.0035f;
        p.tau1_s        = 0.35f;
        p.r1_cell_ohm   = 0.0060f;
        p.tau2_s        = 6.0f;
        p.r2_cell_ohm   = 0.0110f;
    }
    p.motor_kv_rpm_v      = 25000.0f;
    p.motor_rm_ohm        = 0.24f;
    p.motor_i0_a          = 0.35f;
    p.motor_inertia_kgm2  = 9.5e-8f;
    p.motor_pole_pairs    = 6u;

    p.imu_model           = 1u; // BMI270 3.2 kHz common on tiny whoop AIOs
    p.elrs_rate_hz        = 500u;
    p.fc_mount_freq_hz    = 240.0f;
    p.fc_mount_zeta       = 0.25f;
    return p;
}

inline SimPresetParams MakePreset35InchFreestyle() noexcept {
    SimPresetParams p     = MakePreset51InchFreestyle();
    p.preset_class        = DronePresetClass::Freestyle35In;
    p.battery_class       = BatteryPresetClass::Freestyle4S_XT30;
    std::memset(p.name, 0, sizeof(p.name));
    std::memcpy(p.name, "3.5in_Freestyle_4S_XT30", 24);

    p.mass_kg             = 0.248f;
    p.inertia_diag_kgm2   = {0.00082f, 0.00090f, 0.00145f};
    const float arm       = 0.056f;
    p.motor_pos_body_m[0] = {-arm, -arm, 0.010f};
    p.motor_pos_body_m[1] = {+arm, -arm, 0.010f};
    p.motor_pos_body_m[2] = {-arm, +arm, 0.010f};
    p.motor_pos_body_m[3] = {+arm, +arm, 0.010f};

    p.rotor_radius_m      = 0.04445f; // 3.5 inch diameter / 2
    p.hub_radius_m        = 0.15f * p.rotor_radius_m;
    p.hinge_offset_m      = 0.0068f;
    p.mean_chord_m        = 0.00926f;
    p.aspect_ratio        = 4.8f;
    p.blade_mass_kg       = 0.00058f;

    p.re_ref              = 55000.0f;
    p.alpha_stall_ref_rad = 13.0f * (kPiF / 180.0f);
    p.cl_stall            = 1.02f;
    p.cd_stall            = 0.038f;
    p.cd0_ref             = 0.022f;
    p.cd_max              = 1.1964f;

    p.series_cells        = 4u;
    p.is_lihv             = 0u;
    p.cell_v_max          = 4.20f;
    p.capacity_ah         = 0.650f;
    p.r0_cell_ohm         = 0.0115f;
    p.r_harness_ohm       = 0.0028f;
    p.tau1_s              = 0.30f;
    p.r1_cell_ohm         = 0.0040f;
    p.tau2_s              = 5.5f;
    p.r2_cell_ohm         = 0.0070f;
    p.motor_kv_rpm_v      = 3800.0f;
    p.motor_rm_ohm        = 0.092f;
    p.motor_i0_a          = 0.75f;
    p.motor_inertia_kgm2  = 1.4e-6f;
    p.imu_model           = 0u;
    return p;
}

} // namespace fpv
