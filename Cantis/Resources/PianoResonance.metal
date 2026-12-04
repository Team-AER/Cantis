#include <metal_stdlib>
#include <SwiftUI/SwiftUI_Metal.h>
using namespace metal;

// The harmonic texture contains the actual stereo recording, sampled at 24 Hz
// horizontally and in quarter tones from 55 Hz vertically (low notes first).
[[ stitchable ]] half4 pianoResonance(float2 position, SwiftUI::Layer grain,
                                      float2 size, float seconds, float duration,
                                      float3 levels, texture2d<half> harmonics) {
    constexpr sampler read(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = position / max(float2(1), size);
    float x = uv.x, y = uv.y;
    // Time runs through the surface from left to right. Bend the frequency axis
    // so a sustained note describes a continuous ridge across the window.
    float floorY = 0.79 - 0.46*x + 0.13*sin(7.0*x - 0.45);
    float pitch = (floorY - y) / (0.52 + 0.18*x) + 0.28;
    float noteTime = max(0.0, seconds - (1.0 - x)*1.8);
    float2 location = float2(noteTime / duration, clamp(pitch, 0.0, 1.0));
    float note = float(harmonics.sample(read, location).r);
    float neighbors = float(harmonics.sample(read, location + float2(0,0.016)).r)
                    + float(harmonics.sample(read, location - float2(0,0.016)).r);
    float span = smoothstep(0.0, 0.09, pitch) * (1.0 - smoothstep(0.84, 1.0, pitch));
    float ridge = span * max(0.0, note - 0.31 * neighbors);
    float bed = span * (note * 0.33 + neighbors * 0.19);

    float border = smoothstep(0.0, 0.045, min(min(x, 1.0-x), min(y, 1.0-y)));
    float2 delta = (uv - float2(0.54, 0.54)) * levels.x * 9.0;
    delta += float2(sin(7.3*y+x), cos(5.0*x+2.0*y)) * (2.7*levels.y + 2.0*bed);
    float3 sampleRGB = float3(grain.sample(position + border*delta).rgb);
    float material = dot(sampleRGB,float3(0.24,0.64,0.12));
    float light = max(0.0, material) * (0.32 + 0.24*levels.x + 0.32*levels.z);
    float3 blue = float3(0.09,0.24,0.84);
    float3 silver = float3(0.72,0.84,1.0);
    float3 color = float3(0.022,0.028,0.060) + light * mix(blue, silver, smoothstep(0.32,0.89,material));
    color += bed * float3(0.012,0.062,0.25);
    color += ridge * mix(float3(0.15,0.35,0.86),silver,0.36*levels.z) * (0.65+0.35*x);
    return half4(half3(color),1);
}
