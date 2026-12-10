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

void main() {
    const float FSR_RCAS_LIMIT = 0.1875;
    const float sharp = exp2(-0.2);

    ivec2 max_p = max(ivec2(0), ivec2(pc.dst_size) - ivec2(1));
    ivec2 p = clamp(ivec2(floor(v_uv * pc.dst_size)), ivec2(0), max_p);

    vec3 b = texelFetch(u_tex, clamp(p + ivec2( 0, -1), ivec2(0), max_p), 0).rgb;
    vec3 d = texelFetch(u_tex, clamp(p + ivec2(-1,  0), ivec2(0), max_p), 0).rgb;
    vec3 e = texelFetch(u_tex, p, 0).rgb;
    vec3 f = texelFetch(u_tex, clamp(p + ivec2( 1,  0), ivec2(0), max_p), 0).rgb;
    vec3 h = texelFetch(u_tex, clamp(p + ivec2( 0,  1), ivec2(0), max_p), 0).rgb;

    float bL = approx_luma(b);
    float dL = approx_luma(d);
    float eL = approx_luma(e);
    float fL = approx_luma(f);
    float hL = approx_luma(h);

    float lMax = max(max(bL, dL), max(eL, max(fL, hL)));
    float lMin = min(min(bL, dL), min(eL, min(fL, hL)));
    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    nz = clamp(abs(nz) / max(lMax - lMin, 1e-5), 0.0, 1.0);
    nz = -0.5 * nz + 1.0;

    vec3 mn4 = min(min(b, d), min(f, h));
    vec3 mx4 = max(max(b, d), max(f, h));

    vec3 hitMin = min(mn4, e) / max(4.0 * mx4, vec3(1e-5));
    vec3 hitMax = (vec3(1.0) - max(mx4, e)) / min(4.0 * mn4 - vec3(4.0), vec3(-1e-5));
    vec3 lobeRGB = max(-hitMin, hitMax);

    float lobe = max(-FSR_RCAS_LIMIT, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * sharp * nz;
    vec3 color = clamp((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 0.0, 1.0);
    o_color = vec4(color, 1.0);
}
