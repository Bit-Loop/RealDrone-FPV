#version 450
// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — RDR2 Vulkan Post-TAA Two-Stage CMOS Rolling-Shutter Rotor Cone Shader
//
// Targets RDR2 1.0.1491.50 kSettingAPI_Vulkan (2560x1440 @ 144 Hz, TAA High, direct nvngx_dlss.dll,
// NO sl.interposer.dll). Rendered in our vkQueuePresentKHR overlay hook post-TAA / post-DLSS so
// fast 20,000-45,000 RPM rotors are 100% immune to RAGE temporal ghosting, with z_near = 0.005 m.

layout(location = 0) in vec2 v_Uv;

layout(location = 0) out vec4 o_Color; // Premultiplied RGBA (blend: ONE, ONE_MINUS_SRC_ALPHA)

struct RotorDiskGpu
{
    mat4 worldToRotorLocal; // Transforms camera-relative/world ray into rotor hub frame (Z = thrust axis)
    vec4 geomParams;        // x = R [m], y = r_hub [m], z = e_beta [m], w = tan(beta_0)
    vec4 spinParams;        // x = omega [rad/s], y = psi0 [rad], z = numBlades, w = meanChordProj [m]
    vec4 bladeMaxRadius;    // Surviving radius r_max[0..3] from uint16_t intact_mask[m][b]
    vec4 bladeColorTint;    // Linear polycarbonate blade albedo (rgb) + base opacity (a)
};

layout(set = 0, binding = 0, std140) uniform Rdr2RotorOverlayUBO
{
    vec4 camPosWorld;       // xyz = camera world/body origin, w = nearClipMeters (>= 0.005)
    vec4 camRight;          // xyz = camera right basis, w = tanHalfFovX
    vec4 camUp;             // xyz = camera up basis,    w = tanHalfFovY
    vec4 camForward;        // xyz = camera forward,     w = readoutTimeSec
    vec4 timingViewport;    // xy = invViewportSize, z = exposureTimeSec, w = activeRotorCount (1..4)
    vec4 colorParams;       // x = colorSpaceMode (0=UnormSrgb, 1=HwSrgb, 2=Hdr10Pq, 3=HdrScRgb),
                            // y = hdrPaperWhiteNits (default 203.0), zw = reserved
    RotorDiskGpu rotors[4];
} u_Rotor;

const float TWO_PI = 6.28318530718;

vec3 LinearToSrgb(vec3 lin)
{
    vec3 c  = max(lin, vec3(0.0));
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, greaterThan(c, vec3(0.0031308)));
}

vec3 LinearToPq(vec3 linNorm10k)
{
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 y  = clamp(linNorm10k, vec3(0.0), vec3(1.0));
    vec3 ym = pow(y, vec3(m1));
    return pow((c1 + c2 * ym) / (1.0 + c3 * ym), vec3(m2));
}

// Analytical fraction of exposure sweep [phi0, phi0 + dPhi] overlapping blade [0, bladeArcW]
float IntegrateWrappedBladeSweep(float phi0, float dPhi, float bladeArcW)
{
    float absSweep = abs(dPhi);
    if (absSweep < 1e-5) {
        // Stationary / disarmed rotor limit (|omega * T_exp| -> 0): exact static blade indicator
        float s0 = phi0 - floor(phi0 / TWO_PI) * TWO_PI;
        return (s0 <= bladeArcW) ? 1.0 : 0.0;
    }

    float fullTurns = floor(absSweep / TWO_PI);
    float remSweep  = absSweep - fullTurns * TWO_PI;

    float s = (dPhi >= 0.0) ? phi0 : (phi0 + dPhi);
    s = s - floor(s / TWO_PI) * TWO_PI;

    float o1 = max(0.0, min(s + remSweep, bladeArcW) - max(s, 0.0));
    float o2 = max(0.0, min(s + remSweep, TWO_PI + bladeArcW) - max(s, TWO_PI));
    return (fullTurns * bladeArcW + o1 + o2) / absSweep;
}

// Evaluates one rotor disk; returns hit distance tHit (> nearMin) and premultiplied RGBA
bool EvaluateRotorDisk(
    RotorDiskGpu disk,
    vec3 camOrigin,
    vec3 rayDirW,
    float nearMin,
    float vScanline,
    float readoutTimeSec,
    float exposureTimeSec,
    out float outTHit,
    out vec4 outPremulColor)
{
    outTHit = 1e30;
    outPremulColor = vec4(0.0);

    float R            = disk.geomParams.x;
    float rHub         = disk.geomParams.y;
    float eBeta        = disk.geomParams.z;
    float k            = disk.geomParams.w; // tan(beta_0)
    float omega        = disk.spinParams.x;
    float psi0         = disk.spinParams.y;
    int   numBlades    = clamp(int(disk.spinParams.z + 0.5), 1, 4);
    float meanChordPrj = disk.spinParams.w;

    vec3 ro = (disk.worldToRotorLocal * vec4(camOrigin, 1.0)).xyz;
    vec3 rd = (disk.worldToRotorLocal * vec4(rayDirW, 0.0)).xyz;

    // Stage 1: Exact Ray-Cone Intersection: z + e_beta * k = k * sqrt(x^2 + y^2)
    // Squaring both sides: k^2 * (x^2 + y^2) - (z + e_beta * k)^2 = 0
    float k2 = k * k;
    float oz = ro.z + eBeta * k;
    float tHit = -1.0;

    if (abs(k) < 1e-4) {
        tHit = (abs(rd.z) > 1e-6) ? (-ro.z / rd.z) : -1.0;
    } else {
        float A = k2 * (rd.x * rd.x + rd.y * rd.y) - rd.z * rd.z;
        float B = 2.0 * (k2 * (ro.x * rd.x + ro.y * rd.y) - oz * rd.z);
        float C = k2 * (ro.x * ro.x + ro.y * ro.y) - oz * oz;
        if (abs(A) <= 1e-6) {
            if (abs(B) > 1e-6) {
                float tLin = -C / B;
                if (tLin > nearMin && ((oz + tLin * rd.z) * k >= 0.0)) {
                    tHit = tLin;
                }
            }
        } else {
            float disc = B * B - 4.0 * A * C;
            if (disc >= 0.0) {
                float sDisc = sqrt(disc);
                float t0 = (-B - sDisc) / (2.0 * A);
                float t1 = (-B + sDisc) / (2.0 * A);
                float tNear = min(t0, t1);
                float tFar  = max(t0, t1);
                if (tNear > nearMin && ((oz + tNear * rd.z) * k >= 0.0)) {
                    tHit = tNear;
                } else if (tFar > nearMin && ((oz + tFar * rd.z) * k >= 0.0)) {
                    tHit = tFar;
                }
            }
        }
    }

    if (tHit <= nearMin) {
        return false;
    }

    vec3 pLoc = ro + tHit * rd;
    float r = length(pLoc.xy);
    if (r < rHub || r > R) {
        return false;
    }

    // Stage 2: Exact CMOS Rolling-Shutter Spatio-Temporal Sweep Integration
    float thetaHit  = atan(pLoc.y, pLoc.x);
    float chordSpan = meanChordPrj * (1.18 - 0.55 * (r / max(R, 1e-4)));
    float bladeArcW = clamp(chordSpan / max(r, 1e-3), 0.02, 1.40);
    float dPsiExp   = omega * exposureTimeSec;
    float psiRead   = psi0 + omega * (vScanline * readoutTimeSec);

    float coverageSum = 0.0;
    float chipStressGlow = 0.0;
    for (int b = 0; b < 4; ++b) {
        if (b >= numBlades) {
            break;
        }
        float rMaxB = disk.bladeMaxRadius[b];
        if (r > rMaxB) {
            continue;
        }

        float psiBladeStart = psiRead + (TWO_PI * float(b)) / float(numBlades);
        float relAngle      = thetaHit - psiBladeStart + 0.5 * bladeArcW;
        bool  isChipped     = (rMaxB < 0.97 * R);
        float featherWidth  = max((isChipped ? 0.015 : 0.03) * R, 1e-4);
        float tipFeather    = clamp((rMaxB - r) / featherWidth, 0.0, 1.0);
        float bladeCov      = tipFeather * IntegrateWrappedBladeSweep(relAngle, -dPsiExp, bladeArcW);
        coverageSum        += bladeCov;
        if (isChipped && bladeCov > 0.001) {
            // Polycarbonate stress-whitening crease along fractured blade tip
            float distToChip = max(rMaxB - r, 0.0);
            chipStressGlow  += bladeCov * (1.0 - smoothstep(0.0, 0.06 * R, distToChip)) * 0.08;
        }
    }

    float coverage      = clamp(coverageSum, 0.0, 1.0);
    float rNorm         = clamp((r - rHub) / max(R - rHub, 1e-4), 0.0, 1.0);
    float radialDensity = mix(1.0, 0.76, rNorm * rNorm);
    float alpha         = clamp(coverage * disk.bladeColorTint.a * radialDensity, 0.0, 1.0);
    if (alpha < 0.004) {
        return false;
    }

    // Authentic smoky polycarbonate shading in linear optical space (IOR ~1.586, F0 ~0.05)
    vec2  rDir     = pLoc.xy / max(r, 1e-5);
    vec3  coneN    = normalize(vec3(-k * rDir.x, -k * rDir.y, 1.0));
    float cosTheta = abs(dot(normalize(rd), coneN));
    float oneMinus = clamp(1.0 - cosTheta, 0.0, 1.0);
    float fresnel  = 0.05 + 0.95 * pow(oneMinus, 5.0);
    float rimSpec  = pow(oneMinus, 3.0) * 0.22;
    float tipGleam = smoothstep(0.84, 0.98, rNorm) * 0.08 * oneMinus;

    vec3 linRgb = disk.bladeColorTint.rgb + vec3(fresnel * 0.16 + rimSpec + tipGleam + min(chipStressGlow, 0.12));

    outTHit = tHit;
    outPremulColor = vec4(linRgb * alpha, alpha);
    return true;
}

void main()
{
    int activeRotors = clamp(int(u_Rotor.timingViewport.w + 0.5), 0, 4);
    if (activeRotors == 0) {
        discard;
    }

    // Reconstruct world/body ray from Vulkan top-left UV (v_Uv.y = 0 at top scanline)
    vec2 ndc = vec2(v_Uv.x * 2.0 - 1.0, 1.0 - v_Uv.y * 2.0);
    vec3 rayDirW = normalize(
        u_Rotor.camForward.xyz +
        u_Rotor.camRight.xyz * (ndc.x * u_Rotor.camRight.w) +
        u_Rotor.camUp.xyz    * (ndc.y * u_Rotor.camUp.w));

    float nearMin        = max(u_Rotor.camPosWorld.w, 0.005);
    float vScanline      = clamp(gl_FragCoord.y * u_Rotor.timingViewport.y, 0.0, 1.0);
    float readoutTimeSec = u_Rotor.camForward.w;
    float exposureTimeSec = u_Rotor.timingViewport.z;

    float hitDist[4];
    vec4  hitCol[4];
    int   hitCount = 0;

    for (int i = 0; i < 4; ++i) {
        if (i >= activeRotors) {
            break;
        }
        float t = 1e30;
        vec4 col = vec4(0.0);
        if (EvaluateRotorDisk(
                u_Rotor.rotors[i],
                u_Rotor.camPosWorld.xyz,
                rayDirW,
                nearMin,
                vScanline,
                readoutTimeSec,
                exposureTimeSec,
                t,
                col)) {
            hitDist[hitCount] = t;
            hitCol[hitCount]  = col;
            hitCount++;
        }
    }

    if (hitCount == 0) {
        discard;
    }

    // Front-to-back sort (max 4 elements) and premultiplied over-compositing
    for (int i = 0; i < hitCount; ++i) {
        for (int j = i + 1; j < hitCount; ++j) {
            if (hitDist[j] < hitDist[i]) {
                float tmpD = hitDist[i];
                hitDist[i] = hitDist[j];
                hitDist[j] = tmpD;
                vec4 tmpC = hitCol[i];
                hitCol[i] = hitCol[j];
                hitCol[j] = tmpC;
            }
        }
    }

    vec4 accum = vec4(0.0);
    for (int i = 0; i < hitCount; ++i) {
        float oneMinusA = 1.0 - accum.a;
        accum.rgb += oneMinusA * hitCol[i].rgb;
        accum.a   += oneMinusA * hitCol[i].a;
    }

    if (accum.a < 0.004) {
        discard;
    }

    // Encode accumulated linear polycarbonate color to match RDR2's active VkFormat/VkColorSpaceKHR
    // so swapchain blending (ONE, ONE_MINUS_SRC_ALPHA) never double-gammas or washes out blacks.
    int   colorMode      = int(u_Rotor.colorParams.x + 0.5);
    float paperWhiteNits = (u_Rotor.colorParams.y > 10.0) ? u_Rotor.colorParams.y : 203.0;
    vec3  outPremulRgb   = accum.rgb;

    if (colorMode == 0) {
        // UNORM sRGB-encoded SDR swapchain (e.g. B8G8R8A8_UNORM): hardware blends directly in sRGB
        vec3 linRgb  = accum.rgb / max(accum.a, 1e-5);
        outPremulRgb = LinearToSrgb(linRgb) * accum.a;
    } else if (colorMode == 1) {
        // Hardware _SRGB swapchain (e.g. B8G8R8A8_SRGB): hardware blends in linear and OETFs once
        outPremulRgb = accum.rgb;
    } else if (colorMode == 2) {
        // HDR10 ST.2084 PQ swapchain (A2B10G10R10_UNORM + HDR10_ST2084_EXT)
        vec3 linRgb  = accum.rgb / max(accum.a, 1e-5);
        outPremulRgb = LinearToPq(linRgb * (paperWhiteNits / 10000.0)) * accum.a;
    } else {
        // HDR scRGB linear FP16 swapchain (R16G16B16A16_SFLOAT, 1.0 = 80 nits)
        outPremulRgb = accum.rgb * (paperWhiteNits / 80.0);
    }

    o_Color = vec4(outPremulRgb, accum.a);
}
