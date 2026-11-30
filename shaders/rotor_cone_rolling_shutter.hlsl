// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Two-Stage CMOS Rolling-Shutter Ray-Coned Rotor Shader (HLSL SM 6.0)
//
// Stage 1: Exact analytical ray-cone intersection (z_near = 0.005 m) with flapping cone angle tan(beta_0).
// Stage 2: Exact spatio-temporal CMOS rolling-shutter exposure integration per blade with per-blade
//          __mmask16 damage radius clipping.
// Outputs:
//   SV_Target0 -> Premultiplied RGBA color into sl::kBufferTypeHUDLessColor (= 2) or post-TAA backbuffer
//   SV_Target1 -> 1.0f reactive mask into sl::kBufferTypeReactiveMaskHint (= 36) (NEVER kBufferTypeScalingReactiveMask)

cbuffer RotorPassCB : register(b0)
{
    float4x4 g_WorldToRotorLocal;   // Transforms world ray into rotor hub frame (Z = thrust axis)
    float4x4 g_WorldToClip;         // World-to-clip matrix for proxy cone geometry (VS_RotorProxy)
    float3   g_CameraPosWorld;
    float    g_RotorRadius;         // R [m]
    float    g_HubRadius;           // r_hub [m]
    float    g_HingeOffset;         // e_beta [m]
    float    g_TanConeAngle;        // tan(mean flapping beta_0) from Workstream 1.3
    float    g_OmegaRadPerSec;      // Signed shaft speed (+CCW, -CW) [rad/s]
    float    g_Psi0AtFrameStart;    // Blade 0 azimuth at t_0 (top scanline v = 0) [rad]
    float    g_ReadoutTimeSec;      // CMOS rolling-shutter readout duration T_read [s]
    float    g_ExposureTimeSec;     // Electronic shutter exposure T_exp [s]
    uint     g_NumBlades;           // N_b (2, 3, or 4)
    float4   g_BladeMaxRadius;      // Per-blade surviving radius r_max[b] from __mmask16 damage
    float4   g_BladeColorTint;      // Polycarbonate blade albedo + base opacity
    float2   g_InvViewportSize;     // (1 / width, 1 / height)
    float    g_MeanChordProj;       // Projected chord c * cos(theta_eff) [m]
    float    g_NearClipMeters;      // Near clip floor (0.005 m for close-up FPV props)
};

static const float TWO_PI = 6.28318530718f;

struct RotorVSIn
{
    float3 worldPos : POSITION;
};

struct RotorVSOut
{
    float4 svPos         : SV_Position;
    float3 worldPosProxy : TEXCOORD0;
};

RotorVSOut VS_RotorProxy(RotorVSIn input)
{
    RotorVSOut o;
    o.worldPosProxy = input.worldPos;
    o.svPos         = mul(float4(input.worldPos, 1.0f), g_WorldToClip);
    return o;
}

// Analytical fraction of exposure sweep [phi0, phi0 + dPhi] overlapping blade [0, bladeArcW]
float IntegrateWrappedBladeSweep(float phi0, float dPhi, float bladeArcW)
{
    float absSweep = abs(dPhi);
    if (absSweep < 1e-5f) {
        float s0 = phi0 - floor(phi0 / TWO_PI) * TWO_PI;
        return (s0 <= bladeArcW) ? 1.0f : 0.0f;
    }

    float fullTurns = floor(absSweep / TWO_PI);
    float remSweep  = absSweep - fullTurns * TWO_PI;

    float s = (dPhi >= 0.0f) ? phi0 : (phi0 + dPhi);
    s = s - floor(s / TWO_PI) * TWO_PI;

    float o1 = max(0.0f, min(s + remSweep, bladeArcW) - max(s, 0.0f));
    float o2 = max(0.0f, min(s + remSweep, TWO_PI + bladeArcW) - max(s, TWO_PI));
    return (fullTurns * bladeArcW + o1 + o2) / absSweep;
}

struct RotorPSOut
{
    float4 color        : SV_Target0; // Premultiplied RGBA into sl::kBufferTypeHUDLessColor (= 2)
    float  reactiveMask : SV_Target1; // Writes 1.0f into sl::kBufferTypeReactiveMaskHint (= 36)
};

RotorPSOut PS_RollingShutterRotorCone(float4 svPos : SV_Position, float3 worldPosProxy : TEXCOORD0)
{
    RotorPSOut o = (RotorPSOut)0;

    float nearMin = max(g_NearClipMeters, 0.005f);
    float3 rayDirW = normalize(worldPosProxy - g_CameraPosWorld);
    float3 ro = mul(float4(g_CameraPosWorld, 1.0f), g_WorldToRotorLocal).xyz;
    float3 rd = mul(float4(rayDirW, 0.0f), g_WorldToRotorLocal).xyz;

    // Stage 1: Exact Ray-Cone Intersection: z + e_beta * k = k * sqrt(x^2 + y^2)
    // Squaring both sides: k^2 * (x^2 + y^2) - (z + e_beta * k)^2 = 0
    float k  = g_TanConeAngle;
    float k2 = k * k;
    float oz = ro.z + g_HingeOffset * k;
    float tHit = -1.0f;

    if (abs(k) < 1e-4f) {
        tHit = (abs(rd.z) > 1e-6f) ? (-ro.z / rd.z) : -1.0f;
    } else {
        float A = k2 * (rd.x * rd.x + rd.y * rd.y) - rd.z * rd.z;
        float B = 2.0f * (k2 * (ro.x * rd.x + ro.y * rd.y) - oz * rd.z);
        float C = k2 * (ro.x * ro.x + ro.y * ro.y) - oz * oz;
        if (abs(A) <= 1e-6f) {
            if (abs(B) > 1e-6f) {
                float tLin = -C / B;
                if (tLin > nearMin && ((oz + tLin * rd.z) * k >= 0.0f)) {
                    tHit = tLin;
                }
            }
        } else {
            float disc = B * B - 4.0f * A * C;
            if (disc >= 0.0f) {
                float sDisc = sqrt(disc);
                float t0 = (-B - sDisc) / (2.0f * A);
                float t1 = (-B + sDisc) / (2.0f * A);
                // Order closest valid positive hit on the physical flapping nappe ((oz + t*rd.z) * k >= 0)
                float tNear = min(t0, t1);
                float tFar  = max(t0, t1);
                if (tNear > nearMin && ((oz + tNear * rd.z) * k >= 0.0f)) {
                    tHit = tNear;
                } else if (tFar > nearMin && ((oz + tFar * rd.z) * k >= 0.0f)) {
                    tHit = tFar;
                }
            }
        }
    }

    if (tHit <= nearMin) {
        discard;
    }

    float3 pLoc = ro + tHit * rd;
    float  r    = length(pLoc.xy);
    if (r < g_HubRadius || r > g_RotorRadius) {
        discard;
    }

    // Stage 2: Exact CMOS Rolling-Shutter Spatio-Temporal Sweep Integration
    float vScanline = saturate(svPos.y * g_InvViewportSize.y);
    float thetaHit  = atan2(pLoc.y, pLoc.x);
    float chordSpan = g_MeanChordProj * (1.18f - 0.55f * (r / max(g_RotorRadius, 1e-4f)));
    float bladeArcW = clamp(chordSpan / max(r, 1e-3f), 0.02f, 1.40f);
    float dPsiExp   = g_OmegaRadPerSec * g_ExposureTimeSec;
    float psiRead   = g_Psi0AtFrameStart + g_OmegaRadPerSec * (vScanline * g_ReadoutTimeSec);

    float coverageSum = 0.0f;
    [unroll]
    for (uint b = 0u; b < 4u; ++b) {
        if (b >= g_NumBlades) {
            break;
        }
        float rMaxB = g_BladeMaxRadius[b];
        if (r > rMaxB) {
            continue;
        }

        float psiBladeStart = psiRead + (TWO_PI * (float)b) / (float)max(g_NumBlades, 1u);
        float relAngle      = thetaHit - psiBladeStart + 0.5f * bladeArcW;
        float tipFeather    = saturate((rMaxB - r) / max(0.03f * g_RotorRadius, 1e-4f));
        coverageSum += tipFeather * IntegrateWrappedBladeSweep(relAngle, -dPsiExp, bladeArcW);
    }

    float alpha = saturate(coverageSum * g_BladeColorTint.a);
    if (alpha < 0.004f) {
        discard;
    }

    float fresnelRim = pow(saturate(1.0f - abs(rd.z)), 3.0f) * 0.25f;
    float3 rgb = g_BladeColorTint.rgb + fresnelRim.xxx;

    o.color        = float4(rgb * alpha, alpha);
    o.reactiveMask = 1.0f; // Tag 1.0f into sl::kBufferTypeReactiveMaskHint (= 36)
    return o;
}
