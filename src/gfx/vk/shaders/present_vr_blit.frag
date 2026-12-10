#version 450

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform Push {
    vec2 src_size;
    vec2 crop_offset;
    vec2 crop_size;
    float srgb_decode;
    float gamma_power;
} pc;

vec3 srgb_to_linear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, greaterThan(c, vec3(0.04045)));
}

void main() {
    vec2 rcp = 1.0 / max(pc.src_size, vec2(1.0));
    vec2 uv_min = (pc.crop_offset + vec2(0.5)) * rcp;
    vec2 uv_max = max(uv_min, (pc.crop_offset + pc.crop_size - vec2(0.5)) * rcp);
    vec2 uv = clamp((pc.crop_offset + v_uv * pc.crop_size) * rcp, uv_min, uv_max);
    vec3 rgb = texture(u_tex, uv).rgb;
    if (pc.srgb_decode > 0.5) {
        rgb = srgb_to_linear(clamp(rgb, 0.0, 1.0));
    }
    if (pc.gamma_power > 0.01 && abs(pc.gamma_power - 1.0) > 1e-4) {
        rgb = pow(max(rgb, vec3(0.0)), vec3(pc.gamma_power));
    }
    o_color = vec4(rgb, 1.0);
}
