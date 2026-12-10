#version 450

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform Push {
    vec2 src_size;
    vec2 crop_offset;
    vec2 crop_size;
    vec2 dst_size;
} pc;

float fxaa_luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

vec3 sample_clamped(vec2 uv, vec2 uv_min, vec2 uv_max) {
    return texture(u_tex, clamp(uv, uv_min, uv_max)).rgb;
}

void main() {
    const float EDGE_THRESHOLD_MIN = 0.0312;
    const float EDGE_THRESHOLD_MAX = 0.125;
    const float SUBPIX_QUALITY = 0.75;
    const int ITERATIONS = 8;
    const float QUALITY[8] = float[8](1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);

    vec2 rcp = 1.0 / max(pc.src_size, vec2(1.0));
    vec2 uv_min = (pc.crop_offset + vec2(0.5)) * rcp;
    vec2 uv_max = max(uv_min, (pc.crop_offset + pc.crop_size - vec2(0.5)) * rcp);
    vec2 uv = clamp((pc.crop_offset + v_uv * pc.crop_size) * rcp, uv_min, uv_max);

    vec3 rgbM = sample_clamped(uv, uv_min, uv_max);
    float lumaM = fxaa_luma(rgbM);

    float lumaN = fxaa_luma(sample_clamped(uv + vec2(0.0, -rcp.y), uv_min, uv_max));
    float lumaS = fxaa_luma(sample_clamped(uv + vec2(0.0,  rcp.y), uv_min, uv_max));
    float lumaW = fxaa_luma(sample_clamped(uv + vec2(-rcp.x, 0.0), uv_min, uv_max));
    float lumaE = fxaa_luma(sample_clamped(uv + vec2( rcp.x, 0.0), uv_min, uv_max));

    float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float lumaRange = lumaMax - lumaMin;

    if (lumaRange < max(EDGE_THRESHOLD_MIN, lumaMax * EDGE_THRESHOLD_MAX)) {
        o_color = vec4(rgbM, 1.0);
        return;
    }

    float lumaNW = fxaa_luma(sample_clamped(uv + vec2(-rcp.x, -rcp.y), uv_min, uv_max));
    float lumaNE = fxaa_luma(sample_clamped(uv + vec2( rcp.x, -rcp.y), uv_min, uv_max));
    float lumaSW = fxaa_luma(sample_clamped(uv + vec2(-rcp.x,  rcp.y), uv_min, uv_max));
    float lumaSE = fxaa_luma(sample_clamped(uv + vec2( rcp.x,  rcp.y), uv_min, uv_max));

    float lumaNS = lumaN + lumaS;
    float lumaWE = lumaW + lumaE;
    float subpixRcpRange = 1.0 / lumaRange;
    float subpixNSWE = lumaNS + lumaWE;
    float edgeHorz1 = (-2.0 * lumaM) + lumaNS;
    float edgeVert1 = (-2.0 * lumaM) + lumaWE;

    float lumaNESE = lumaNE + lumaSE;
    float lumaNWNE = lumaNW + lumaNE;
    float edgeHorz2 = (-2.0 * lumaE) + lumaNESE;
    float edgeVert2 = (-2.0 * lumaN) + lumaNWNE;

    float lumaNWSW = lumaNW + lumaSW;
    float lumaSWSE = lumaSW + lumaSE;
    float edgeHorz4 = (abs(edgeHorz1) * 2.0) + abs(edgeHorz2);
    float edgeVert4 = (abs(edgeVert1) * 2.0) + abs(edgeVert2);
    float edgeHorz3 = (-2.0 * lumaW) + lumaNWSW;
    float edgeVert3 = (-2.0 * lumaS) + lumaSWSE;
    float edgeHorz = abs(edgeHorz3) + edgeHorz4;
    float edgeVert = abs(edgeVert3) + edgeVert4;

    bool isHorizontal = (edgeHorz >= edgeVert);
    float subpixNWSWNESE = lumaNWSW + lumaNESE;
    float lengthSign = isHorizontal ? rcp.y : rcp.x;
    float luma1 = isHorizontal ? lumaN : lumaW;
    float luma2 = isHorizontal ? lumaS : lumaE;
    float grad1 = luma1 - lumaM;
    float grad2 = luma2 - lumaM;
    bool is1Steepest = abs(grad1) >= abs(grad2);
    float gradientScaled = 0.25 * max(abs(grad1), abs(grad2));

    if (is1Steepest) {
        lengthSign = -lengthSign;
    }

    float subpixA = (subpixNSWE * 2.0) + subpixNWSWNESE;
    float subpixB = clamp(abs((subpixA * (1.0 / 12.0)) - lumaM) * subpixRcpRange, 0.0, 1.0);
    float subpixC = ((-2.0 * subpixB) + 3.0) * (subpixB * subpixB);
    float subpixOffset = (subpixC * subpixC) * SUBPIX_QUALITY;

    vec2 posB = uv;
    if (isHorizontal) {
        posB.y += lengthSign * 0.5;
    } else {
        posB.x += lengthSign * 0.5;
    }

    vec2 offNP = isHorizontal ? vec2(rcp.x, 0.0) : vec2(0.0, rcp.y);
    vec2 uv1 = posB - offNP;
    vec2 uv2 = posB + offNP;

    float lumaLocalAvg = is1Steepest ? 0.5 * (luma1 + lumaM) : 0.5 * (luma2 + lumaM);
    float lumaEnd1 = fxaa_luma(sample_clamped(uv1, uv_min, uv_max)) - lumaLocalAvg;
    float lumaEnd2 = fxaa_luma(sample_clamped(uv2, uv_min, uv_max)) - lumaLocalAvg;

    bool reached1 = abs(lumaEnd1) >= gradientScaled;
    bool reached2 = abs(lumaEnd2) >= gradientScaled;
    if (!reached1) uv1 -= offNP;
    if (!reached2) uv2 += offNP;

    for (int i = 1; i < ITERATIONS && !(reached1 && reached2); ++i) {
        if (!reached1) {
            lumaEnd1 = fxaa_luma(sample_clamped(uv1, uv_min, uv_max)) - lumaLocalAvg;
            reached1 = abs(lumaEnd1) >= gradientScaled;
            if (!reached1) uv1 -= offNP * QUALITY[i];
        }
        if (!reached2) {
            lumaEnd2 = fxaa_luma(sample_clamped(uv2, uv_min, uv_max)) - lumaLocalAvg;
            reached2 = abs(lumaEnd2) >= gradientScaled;
            if (!reached2) uv2 += offNP * QUALITY[i];
        }
    }

    float dist1 = isHorizontal ? (uv.x - uv1.x) : (uv.y - uv1.y);
    float dist2 = isHorizontal ? (uv2.x - uv.x) : (uv2.y - uv.y);
    bool dir1 = dist1 < dist2;
    float distMin = min(dist1, dist2);
    float spanLength = max(dist1 + dist2, 1e-6);
    float lumaEndMin = dir1 ? lumaEnd1 : lumaEnd2;
    bool goodSpan = ((lumaEndMin < 0.0) != ((lumaM - lumaLocalAvg) < 0.0));
    float pixelOffset = (-distMin / spanLength) + 0.5;
    float finalOffset = max(goodSpan ? pixelOffset : 0.0, subpixOffset);

    vec2 finalUv = uv;
    if (isHorizontal) {
        finalUv.y += finalOffset * lengthSign;
    } else {
        finalUv.x += finalOffset * lengthSign;
    }

    o_color = vec4(sample_clamped(finalUv, uv_min, uv_max), 1.0);
}
