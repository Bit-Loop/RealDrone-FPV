#version 450
// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — RDR2 Vulkan 5.8 GHz Analog NTSC / HDZero 36-Slice + OSD Shader
//
// Runs post-TAA / post-rotor-cone inside our vkQueuePresentKHR overlay pipeline at 2560x1440 @ 144 Hz.
// Mode 0: Analog 5.8 GHz NTSC/PAL (sync-tear, 63.556 us multipath ghost, chroma loss, snow, FM sparkles)
// Mode 1: HDZero 5.8 GHz Digital (36 progressive scanline slices, zero temporal freeze, subband noise)

layout(location = 0) in vec2 v_Uv;
layout(location = 0) out vec4 o_Color;

layout(set = 0, binding = 0) uniform sampler2D u_SceneTex;
layout(set = 0, binding = 1) uniform sampler2D u_OsdTex;

layout(push_constant) uniform RfLinkPushConstants
{
    float sinrDb;         // Instantaneous 5.8 GHz post-fading SINR [dB]
    float delaySpreadNs;  // Multipath RMS delay spread tau_rms [ns]
    float ghostDelayUs;   // Dominant multipath echo excess delay [us]
    float ghostGain;      // Dominant multipath echo amplitude [0..1]
    uint  linkMode;       // 0 = Analog NTSC/PAL, 1 = HDZero 36-Slice, 2 = Clean Pass-Through + OSD
    uint  frameSeed;      // Per-display-refresh PRNG seed
    uint  osdFlags;       // bit 0: enable OSD, bit 1: OSD pre-RF (Analog MAX7456 style)
    float osdOpacity;     // OSD blend opacity [0..1]
} u_Rf;

float Hash12(vec2 p)
{
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 SampleSceneWithOptionalPreOsd(vec2 uv, bool preOsd)
{
    vec3 rgb = textureLod(u_SceneTex, uv, 0.0).rgb;
    if (preOsd) {
        vec4 osd = textureLod(u_OsdTex, uv, 0.0);
        rgb = mix(rgb, osd.rgb, clamp(osd.a * u_Rf.osdOpacity, 0.0, 1.0));
    }
    return rgb;
}

void main()
{
    bool osdEnabled = (u_Rf.osdFlags & 1u) != 0u;
    bool osdPreRf   = osdEnabled && ((u_Rf.osdFlags & 2u) != 0u);
    bool osdPostRf  = osdEnabled && !osdPreRf;

    if (u_Rf.linkMode >= 2u) {
        vec3 cleanRgb = textureLod(u_SceneTex, v_Uv, 0.0).rgb;
        if (osdEnabled) {
            vec4 osd = textureLod(u_OsdTex, v_Uv, 0.0);
            cleanRgb = mix(cleanRgb, osd.rgb, clamp(osd.a * u_Rf.osdOpacity, 0.0, 1.0));
        }
        o_Color = vec4(clamp(cleanRgb, 0.0, 1.0), 1.0);
        return;
    }

    float lineIdx = floor(gl_FragCoord.y);
    float seedF   = float(u_Rf.frameSeed);
    float lineRnd = Hash12(vec2(lineIdx, seedF));
    float pixRnd  = Hash12(gl_FragCoord.xy + vec2(seedF * 1.7, seedF * 3.1));

    vec3 outRgb;

    if (u_Rf.linkMode == 0u) {
        // Analog 5.8 GHz NTSC/PAL: horizontal sync tear + multipath ghost + FM sparkles + chroma loss
        float lineSinr   = u_Rf.sinrDb - 18.0 * (u_Rf.delaySpreadNs * 0.01) + (lineRnd - 0.5) * 6.0;
        float hSyncShift = (lineSinr < 4.5)
            ? ((lineRnd - 0.5) * 0.14 * clamp((4.5 - lineSinr) * 0.25, 0.0, 1.0))
            : 0.0;

        vec2 uvMain  = vec2(clamp(v_Uv.x + hSyncShift, 0.0, 1.0), v_Uv.y);
        vec2 uvGhost = vec2(clamp(uvMain.x - (u_Rf.ghostDelayUs / 63.556), 0.0, 1.0), v_Uv.y);

        vec3 rgb = SampleSceneWithOptionalPreOsd(uvMain, osdPreRf);
        vec3 gh  = SampleSceneWithOptionalPreOsd(uvGhost, osdPreRf);
        rgb = mix(rgb, rgb + gh * u_Rf.ghostGain, clamp(u_Rf.ghostGain, 0.0, 1.0));

        float luma = dot(rgb, vec3(0.299, 0.587, 0.114));
        rgb = mix(vec3(luma), rgb, smoothstep(-2.0, 9.5, u_Rf.sinrDb));

        float snowWeight = 1.0 - smoothstep(-4.0, 16.0, lineSinr);
        rgb = mix(rgb, vec3(pixRnd), snowWeight * 0.85);

        float sparkleProb = exp(-0.45 * max(0.0, lineSinr + 3.0)) * 0.18;
        if (pixRnd < sparkleProb) {
            rgb = (pixRnd < 0.5 * sparkleProb) ? vec3(1.0) : vec3(0.0);
        }
        outRgb = clamp(rgb, 0.0, 1.0);
    } else {
        // HDZero 5.8 GHz Digital: 36 progressive scanline slices (zero full-frame temporal freeze)
        float sliceId  = floor(v_Uv.y * 36.0);
        float sliceRnd = Hash12(vec2(sliceId, seedF));
        float effSinr  = u_Rf.sinrDb - 12.0 * max(0.0, (u_Rf.delaySpreadNs - 80.0) / 120.0)
                       + (sliceRnd - 0.5) * 5.0;

        if (effSinr < 2.5) {
            vec3 staticBar = vec3(
                Hash12(gl_FragCoord.xy + 11.0),
                Hash12(gl_FragCoord.xy + 23.0),
                Hash12(gl_FragCoord.xy + 37.0));
            outRgb = mix(vec3(staticBar.r), staticBar, 0.35);
        } else {
            vec3 rgb = SampleSceneWithOptionalPreOsd(v_Uv, osdPreRf);
            float subbandNoise = 1.0 - smoothstep(2.5, 9.0, effSinr);
            vec3 noise3 = vec3(
                pixRnd,
                Hash12(gl_FragCoord.yx + 7.0),
                Hash12(gl_FragCoord.xy + 19.0)) - 0.5;
            rgb += noise3 * subbandNoise * 0.75;
            outRgb = clamp(rgb, 0.0, 1.0);
        }
    }

    if (osdPostRf) {
        vec4 osd = textureLod(u_OsdTex, v_Uv, 0.0);
        outRgb = mix(outRgb, osd.rgb, clamp(osd.a * u_Rf.osdOpacity, 0.0, 1.0));
    }

    o_Color = vec4(clamp(outRgb, 0.0, 1.0), 1.0);
}
