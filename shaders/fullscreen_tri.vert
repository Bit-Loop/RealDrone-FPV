#version 450
// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
// RealDrone-FPV (libfpv-hetero) — Vulkan GLSL 450 Fullscreen Triangle Vertex Shader
//
// Draws a single oversized triangle with gl_VertexIndex in {0, 1, 2} (zero vertex buffer).
// Vulkan clip space is Y-down: v_Uv = (0, 0) corresponds to top-left scanline (vScanline = 0).

layout(location = 0) out vec2 v_Uv;

void main()
{
    vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    v_Uv = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
