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

float approx_luma(vec3 c) {
    return 0.5 * c.g + 0.25 * (c.r + c.b);
}

vec3 fetch_clamped(vec2 texel_center, vec2 rcp, vec2 uv_min, vec2 uv_max) {
    return texture(u_tex, clamp(texel_center * rcp, uv_min, uv_max)).rgb;
}

void easu_set(inout vec2 dir, inout float len, vec2 pp, bool biS, bool biT, bool biU, bool biV,
              float lA, float lB, float lC, float lD, float lE) {
    float w = 0.0;
    if (biS) w = (1.0 - pp.x) * (1.0 - pp.y);
    if (biT) w = pp.x * (1.0 - pp.y);
    if (biU) w = (1.0 - pp.x) * pp.y;
    if (biV) w = pp.x * pp.y;

    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = max(abs(dc), abs(cb));
    lenX = lenX > 1e-5 ? (1.0 / lenX) : 0.0;
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = clamp(abs(dirX) * lenX, 0.0, 1.0);
    lenX *= lenX;
    len += lenX * w;

    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    lenY = lenY > 1e-5 ? (1.0 / lenY) : 0.0;
    float dirY = lE - lA;
    dir.y += dirY * w;
    lenY = clamp(abs(dirY) * lenY, 0.0, 1.0);
    lenY *= lenY;
    len += lenY * w;
}

void easu_tap(inout vec3 aC, inout float aW, vec2 off, vec2 dir, vec2 len2, float lob, float clp, vec3 c) {
    vec2 v;
    v.x = (off.x * dir.x) + (off.y * dir.y);
    v.y = (off.x * (-dir.y)) + (off.y * dir.x);
    v *= len2;
    float d2 = min(dot(v, v), clp);
    float wB = 0.4 * d2 - 1.0;
    float wA = lob * d2 - 1.0;
    wB *= wB;
    wA *= wA;
    wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0);
    float w = wB * wA;
    aC += c * w;
    aW += w;
}

void main() {
    vec2 rcp = 1.0 / max(pc.src_size, vec2(1.0));
    vec2 uv_min = (pc.crop_offset + vec2(0.5)) * rcp;
    vec2 uv_max = max(uv_min, (pc.crop_offset + pc.crop_size - vec2(0.5)) * rcp);

    vec2 pp = pc.crop_offset + v_uv * pc.crop_size - vec2(0.5);
    vec2 fp = floor(pp);
    vec2 f = pp - fp;
    vec2 base = fp + vec2(0.5);

    vec3 cB = fetch_clamped(base + vec2( 0.0, -1.0), rcp, uv_min, uv_max);
    vec3 cC = fetch_clamped(base + vec2( 1.0, -1.0), rcp, uv_min, uv_max);
    vec3 cE = fetch_clamped(base + vec2(-1.0,  0.0), rcp, uv_min, uv_max);
    vec3 cF = fetch_clamped(base + vec2( 0.0,  0.0), rcp, uv_min, uv_max);
    vec3 cG = fetch_clamped(base + vec2( 1.0,  0.0), rcp, uv_min, uv_max);
    vec3 cH = fetch_clamped(base + vec2( 2.0,  0.0), rcp, uv_min, uv_max);
    vec3 cI = fetch_clamped(base + vec2(-1.0,  1.0), rcp, uv_min, uv_max);
    vec3 cJ = fetch_clamped(base + vec2( 0.0,  1.0), rcp, uv_min, uv_max);
    vec3 cK = fetch_clamped(base + vec2( 1.0,  1.0), rcp, uv_min, uv_max);
    vec3 cL = fetch_clamped(base + vec2( 2.0,  1.0), rcp, uv_min, uv_max);
    vec3 cN = fetch_clamped(base + vec2( 0.0,  2.0), rcp, uv_min, uv_max);
    vec3 cO = fetch_clamped(base + vec2( 1.0,  2.0), rcp, uv_min, uv_max);

    float lB = approx_luma(cB);
    float lC = approx_luma(cC);
    float lE = approx_luma(cE);
    float lF = approx_luma(cF);
    float lG = approx_luma(cG);
    float lH = approx_luma(cH);
    float lI = approx_luma(cI);
    float lJ = approx_luma(cJ);
    float lK = approx_luma(cK);
    float lL = approx_luma(cL);
    float lN = approx_luma(cN);
    float lO = approx_luma(cO);

    vec2 dir = vec2(0.0);
    float len = 0.0;
    easu_set(dir, len, f, true,  false, false, false, lB, lE, lF, lG, lJ);
    easu_set(dir, len, f, false, true,  false, false, lC, lF, lG, lH, lK);
    easu_set(dir, len, f, false, false, true,  false, lF, lI, lJ, lK, lN);
    easu_set(dir, len, f, false, false, false, true,  lG, lJ, lK, lL, lO);

    float dirR = dot(dir, dir);
    if (dirR < 1.0 / 32768.0) {
        dir = vec2(1.0, 0.0);
    } else {
        dir *= inversesqrt(dirR);
    }

    len = len * 0.5;
    len *= len;
    float stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 + ((0.25 - 0.04) - 0.5) * len;
    float clp = 1.0 / lob;

    vec3 aC = vec3(0.0);
    float aW = 0.0;
    easu_tap(aC, aW, vec2( 0.0, -1.0) - f, dir, len2, lob, clp, cB);
    easu_tap(aC, aW, vec2( 1.0, -1.0) - f, dir, len2, lob, clp, cC);
    easu_tap(aC, aW, vec2(-1.0,  1.0) - f, dir, len2, lob, clp, cI);
    easu_tap(aC, aW, vec2( 0.0,  1.0) - f, dir, len2, lob, clp, cJ);
    easu_tap(aC, aW, vec2(-1.0,  0.0) - f, dir, len2, lob, clp, cE);
    easu_tap(aC, aW, vec2( 0.0,  0.0) - f, dir, len2, lob, clp, cF);
    easu_tap(aC, aW, vec2( 1.0,  0.0) - f, dir, len2, lob, clp, cG);
    easu_tap(aC, aW, vec2( 2.0,  0.0) - f, dir, len2, lob, clp, cH);
    easu_tap(aC, aW, vec2( 1.0,  1.0) - f, dir, len2, lob, clp, cK);
    easu_tap(aC, aW, vec2( 2.0,  1.0) - f, dir, len2, lob, clp, cL);
    easu_tap(aC, aW, vec2( 0.0,  2.0) - f, dir, len2, lob, clp, cN);
    easu_tap(aC, aW, vec2( 1.0,  2.0) - f, dir, len2, lob, clp, cO);

    vec3 min4 = min(min(cF, cG), min(cJ, cK));
    vec3 max4 = max(max(cF, cG), max(cJ, cK));
    vec3 color = clamp(aC / max(aW, 1e-5), min4, max4);
    o_color = vec4(color, 1.0);
}
