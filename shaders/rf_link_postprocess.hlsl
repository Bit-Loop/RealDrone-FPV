// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — 5.8 GHz Analog NTSC / HDZero 36-Slice RF Link Post-Process (HLSL SM 6.0)
//
// Executed post-DLSS-G / post-TAA at native display refresh:
//   g_LinkMode == 0: Analog 5.8 GHz NTSC/PAL (horizontal sync-tear, multipath ghost echo at
//                    63.556 us line period, chroma loss, broadband snow, FM threshold click sparkles)
//   g_LinkMode == 1: HDZero 5.8 GHz Digital (36 progressive scanline slices with zero full-frame
//                    temporal freeze, slice static drops, subband quantization noise)

cbuffer RfLinkCB : register(b0)
{
    float g_SinrDb;         // Instantaneous 5.8 GHz post-fading SINR [dB]
    float g_DelaySpreadNs;  // Multipath RMS delay spread tau_rms [ns]
    float g_GhostDelayUs;   // Dominant multipath echo excess delay [us]
    float g_GhostGain;      // Relative amplitude of dominant multipath echo [0..1]
    uint  g_LinkMode;       // 0 = Analog NTSC/PAL, 1 = HDZero Progressive 36-Slice
    uint  g_FrameSeed;      // Per-display-refresh PRNG seed
    uint  g_OsdFlags;       // bit 0: enable OSD overlay, bit 1: OSD pre-RF (Analog MAX7456)
    float g_OsdOpacity;     // OSD blend opacity [0..1]
};

Texture2D<float4> g_SceneTex    : register(t0);
Texture2D<float4> g_OsdTex      : register(t1);
SamplerState      g_LinearClamp : register(s0);

struct FullscreenVSOut
{
    float4 svPos : SV_Position;
    float2 uv    : TEXCOORD0;
};

FullscreenVSOut VS_FullscreenTri(uint vertexId : SV_VertexID)
{
    FullscreenVSOut o;
    float2 uv = float2((vertexId << 1u) & 2u, vertexId & 2u);
    o.uv    = uv;
    o.svPos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    return o;
}

float Hash12(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return frac((p3.x + p3.y) * p3.z);
}

float3 SampleSceneWithOptionalPreOsd(float2 uv, bool preOsd)
{
    float3 rgb = g_SceneTex.SampleLevel(g_LinearClamp, uv, 0).rgb;
    if (preOsd) {
        float4 osd = g_OsdTex.SampleLevel(g_LinearClamp, uv, 0);
        rgb = lerp(rgb, osd.rgb, saturate(osd.a * g_OsdOpacity));
    }
    return rgb;
}

float4 PS_FpvRfLinkPostProcess(float4 svPos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0
{
    bool osdEnabled = (g_OsdFlags & 1u) != 0u;
    bool osdPreRf   = osdEnabled && ((g_OsdFlags & 2u) != 0u);
    bool osdPostRf  = osdEnabled && !osdPreRf;

    if (g_LinkMode >= 2u) {
        float3 cleanRgb = g_SceneTex.SampleLevel(g_LinearClamp, uv, 0).rgb;
        if (osdEnabled) {
            float4 osd = g_OsdTex.SampleLevel(g_LinearClamp, uv, 0);
            cleanRgb = lerp(cleanRgb, osd.rgb, saturate(osd.a * g_OsdOpacity));
        }
        return float4(saturate(cleanRgb), 1.0f);
    }

    float lineIdx = floor(svPos.y);
    float lineRnd = Hash12(float2(lineIdx, (float)g_FrameSeed));
    float pixRnd  = Hash12(svPos.xy + float2((float)g_FrameSeed * 1.7f, (float)g_FrameSeed * 3.1f));

    float3 outRgb;

    if (g_LinkMode == 0u) {
        // Analog 5.8 GHz NTSC/PAL: horizontal sync tear + multipath ghost + FM sparkles + chroma loss
        float lineSinr   = g_SinrDb - 18.0f * (g_DelaySpreadNs * 0.01f) + (lineRnd - 0.5f) * 6.0f;
        float hSyncShift = (lineSinr < 4.5f)
            ? ((lineRnd - 0.5f) * 0.14f * saturate((4.5f - lineSinr) * 0.25f))
            : 0.0f;

        float2 uvMain  = float2(saturate(uv.x + hSyncShift), uv.y);
        float2 uvGhost = float2(saturate(uvMain.x - (g_GhostDelayUs / 63.556f)), uv.y);

        float3 rgb = SampleSceneWithOptionalPreOsd(uvMain, osdPreRf);
        float3 gh  = SampleSceneWithOptionalPreOsd(uvGhost, osdPreRf);
        rgb = lerp(rgb, rgb + gh * g_GhostGain, saturate(g_GhostGain));

        // NTSC color-burst subcarrier loss at low SINR
        float luma = dot(rgb, float3(0.299f, 0.587f, 0.114f));
        rgb = lerp(luma.xxx, rgb, smoothstep(-2.0f, 9.5f, g_SinrDb));

        // Broadband demodulator snow
        float snowWeight = 1.0f - smoothstep(-4.0f, 16.0f, lineSinr);
        rgb = lerp(rgb, pixRnd.xxx, snowWeight * 0.85f);

        // FM threshold click sparkles (black/white impulse pairs)
        float sparkleProb = exp(-0.45f * max(0.0f, lineSinr + 3.0f)) * 0.18f;
        if (pixRnd < sparkleProb) {
            rgb = (pixRnd < 0.5f * sparkleProb) ? float3(1.0f, 1.0f, 1.0f) : float3(0.0f, 0.0f, 0.0f);
        }
        outRgb = saturate(rgb);
    } else {
        // HDZero 5.8 GHz Digital: 36 progressive scanline slices (zero full-frame temporal freeze)
        float sliceId  = floor(uv.y * 36.0f);
        float sliceRnd = Hash12(float2(sliceId, (float)g_FrameSeed));
        float effSinr  = g_SinrDb - 12.0f * max(0.0f, (g_DelaySpreadNs - 80.0f) / 120.0f)
                       + (sliceRnd - 0.5f) * 5.0f;

        if (effSinr < 2.5f) {
            float3 staticBar = float3(
                Hash12(svPos.xy + 11.0f),
                Hash12(svPos.xy + 23.0f),
                Hash12(svPos.xy + 37.0f));
            outRgb = lerp(staticBar.rrr, staticBar, 0.35f);
        } else {
            float3 rgb = SampleSceneWithOptionalPreOsd(uv, osdPreRf);
            float subbandNoise = 1.0f - smoothstep(2.5f, 9.0f, effSinr);
            float3 noise3 = float3(
                pixRnd,
                Hash12(svPos.yx + 7.0f),
                Hash12(svPos.xy + 19.0f)) - 0.5f;
            rgb += noise3 * subbandNoise * 0.75f;
            outRgb = saturate(rgb);
        }
    }

    if (osdPostRf) {
        float4 osd = g_OsdTex.SampleLevel(g_LinearClamp, uv, 0);
        outRgb = lerp(outRgb, osd.rgb, saturate(osd.a * g_OsdOpacity));
    }

    return float4(saturate(outRgb), 1.0f);
}
