#include <metal_stdlib>
#include <SwiftUI/SwiftUI_Metal.h>
using namespace metal;

// A cover arriving on a jacket, printed the way the pressing prints a sleeve: an edge runs from left to right.
// Ahead of it the stock is untouched (transparent, so the jacket's blank stock or its old print shows through).
// At the edge the image lands as a cobalt halftone, the dots sized by the picture's light; a little behind, the dots
// close into a continuous cobalt monotone; further behind, the full colour resolves. A faint wet sheen rides the edge.

static float coverHash(float2 p) {
    return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453);
}

static float coverNoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(coverHash(i), coverHash(i + float2(1, 0)), u.x),
               mix(coverHash(i + float2(0, 1)), coverHash(i + float2(1, 1)), u.x), u.y);
}

static float coverLuma(half4 c) {
    float a = max(float(c.a), 0.0001);
    return dot(float3(c.rgb) / a, float3(0.299, 0.587, 0.114));
}

[[ stitchable ]] half4 coverDevelop(float2 position, SwiftUI::Layer layer, float2 size, float progress, float cell) {
    float2 uv = position / max(size, float2(1));
    // The edge leans slightly and is ragged like ink taking to paper.
    float lean = (0.5 - uv.y) * 0.10;
    float rag = (coverNoise(position / max(cell * 1.6, 1.0)) - 0.5) * 0.045;
    float x = uv.x + lean + rag;
    // At 0 the edge sits left of the jacket, at 1 the colour has passed its right side.
    float edge = -0.12 + progress * 1.90;
    float printed = smoothstep(edge, edge - 0.05, x);
    if (printed <= 0.0) {
        return half4(0);
    }
    float solid = smoothstep(edge - 0.12, edge - 0.34, x);   // dots close into a continuous tone
    float colour = smoothstep(edge - 0.30, edge - 0.66, x);  // the tone resolves into colour

    half4 here = layer.sample(position);
    float light = coverLuma(here);

    // A halftone screen at 30°, each dot sized by the light at its cell's centre.
    float angle = 0.5236;
    float2x2 turn = float2x2(float2(cos(angle), sin(angle)), float2(-sin(angle), cos(angle)));
    float2 rotated = turn * position;
    float2 centreRotated = (floor(rotated / cell) + 0.5) * cell;
    float2 centre = transpose(turn) * centreRotated;
    float cellLight = coverLuma(layer.sample(centre));
    float radius = sqrt(clamp(cellLight, 0.0, 1.0)) * 0.70 * cell;
    float distanceToCentre = distance(rotated, centreRotated);
    float dotMask = 1.0 - smoothstep(radius - 0.8, radius + 0.8, distanceToCentre);

    // The cobalt monotone: deep navy shadows, the studio's cobalt mid-tones and a pale blue for highlights.
    float3 navy = float3(0.035, 0.07, 0.24);
    float3 cobalt = float3(0.12, 0.36, 1.0);
    float3 pale = float3(0.80, 0.86, 1.0);
    float3 tone = light < 0.5 ? mix(navy, cobalt, light * 2.0) : mix(cobalt, pale, (light - 0.5) * 2.0);
    float3 stock = float3(0.047, 0.047, 0.063);
    float3 dots = mix(stock, mix(cobalt, pale, clamp(cellLight - 0.35, 0.0, 1.0)), dotMask);
    float3 monotone = mix(dots, tone, solid);
    float3 full = float3(here.rgb) / max(float(here.a), 0.0001);
    float3 rgb = mix(monotone, full, colour);

    // Wet ink at the edge catches the light; it only adds, like the pressing's sheen.
    float sheen = smoothstep(edge - 0.10, edge - 0.02, x) * smoothstep(edge + 0.01, edge - 0.02, x);
    rgb += sheen * 0.10;

    float alpha = printed * float(here.a);
    return half4(half3(rgb * alpha), half(alpha));
}
