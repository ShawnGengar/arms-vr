#version 450
// Single-pass OpenXR stereo eye blit: FXAA 3.11 edge smoothing (in perceptual sRGB space) +
// optional subtle RCAS-style contrast-adaptive sharpening (reusing the 4 cardinal samples with
// edge attenuation so sharpening crisps textures without re-introducing stair-stepping),
// followed by exact sRGB->linear decode and VR stereo gamma adjustment.

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform Push {
    vec2 src_size;
    vec2 crop_offset;
    vec2 crop_size;
    float srgb_decode;
    float gamma_power;
    float fxaa_enable;
    float sharpen_amount;
} pc;

float fxaa_luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

float approx_luma(vec3 c) {
    return 0.5 * c.g + 0.25 * (c.r + c.b);
}

vec3 sample_clamped(vec2 uv, vec2 uv_min, vec2 uv_max) {
    return texture(u_tex, clamp(uv, uv_min, uv_max)).rgb;
}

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

    vec3 rgbM = sample_clamped(uv, uv_min, uv_max);
    vec3 rgb = rgbM;

    bool do_fxaa = (pc.fxaa_enable > 0.5);
    bool do_sharp = (pc.sharpen_amount > 0.005);

    if (do_fxaa || do_sharp) {
        vec3 rgbN = sample_clamped(uv + vec2(0.0, -rcp.y), uv_min, uv_max);
        vec3 rgbS = sample_clamped(uv + vec2(0.0,  rcp.y), uv_min, uv_max);
        vec3 rgbW = sample_clamped(uv + vec2(-rcp.x, 0.0), uv_min, uv_max);
        vec3 rgbE = sample_clamped(uv + vec2( rcp.x, 0.0), uv_min, uv_max);

        float edge_blend_amt = 0.0;

        if (do_fxaa) {
            const float EDGE_THRESHOLD_MIN = 0.0312;
            const float EDGE_THRESHOLD_MAX = 0.125;
            const float SUBPIX_QUALITY = 0.75;
            const int ITERATIONS = 8;
            const float QUALITY[8] = float[8](1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);

            float lumaM = fxaa_luma(rgbM);
            float lumaN = fxaa_luma(rgbN);
            float lumaS = fxaa_luma(rgbS);
            float lumaW = fxaa_luma(rgbW);
            float lumaE = fxaa_luma(rgbE);

            float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
            float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
            float lumaRange = lumaMax - lumaMin;

            if (lumaRange >= max(EDGE_THRESHOLD_MIN, lumaMax * EDGE_THRESHOLD_MAX)) {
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

                if (finalOffset > 0.0) {
                    vec2 finalUv = uv;
                    if (isHorizontal) {
                        finalUv.y += finalOffset * lengthSign;
                    } else {
                        finalUv.x += finalOffset * lengthSign;
                    }
                    rgb = sample_clamped(finalUv, uv_min, uv_max);
                    edge_blend_amt = clamp(finalOffset, 0.0, 1.0);
                }
            }
        }

        if (do_sharp) {
            // Subtle RCAS-style contrast-adaptive sharpening in sRGB space using the 4 cardinal neighbors.
            // Attenuated on FXAA-smoothed silhouette edges so textures stay crisp without restoring jaggies.
            const float RCAS_LIMIT = 0.1875;
            float bL = approx_luma(rgbN);
            float dL = approx_luma(rgbW);
            float eL = approx_luma(rgb);
            float fL = approx_luma(rgbE);
            float hL = approx_luma(rgbS);

            float lMax = max(max(bL, dL), max(eL, max(fL, hL)));
            float lMin = min(min(bL, dL), min(eL, min(fL, hL)));
            float nz = 0.25 * (bL + dL + fL + hL) - eL;
            nz = clamp(abs(nz) / max(lMax - lMin, 1e-5), 0.0, 1.0);
            nz = -0.5 * nz + 1.0;

            vec3 mn4 = min(min(rgbN, rgbW), min(rgbE, rgbS));
            vec3 mx4 = max(max(rgbN, rgbW), max(rgbE, rgbS));
            vec3 hitMin = min(mn4, rgb) / max(4.0 * mx4, vec3(1e-5));
            vec3 hitMax = (vec3(1.0) - max(mx4, rgb)) / min(4.0 * mn4 - vec3(4.0), vec3(-1e-5));
            vec3 lobeRGB = max(-hitMin, hitMax);

            float edge_atten = 1.0 - 0.65 * edge_blend_amt;
            float strength = clamp(pc.sharpen_amount, 0.0, 1.0) * edge_atten;
            float lobe = max(-RCAS_LIMIT, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * strength * nz;
            rgb = clamp((lobe * (rgbN + rgbW + rgbE + rgbS) + rgb) / (4.0 * lobe + 1.0), 0.0, 1.0);
        }
    }

    if (pc.srgb_decode > 0.5) {
        rgb = srgb_to_linear(clamp(rgb, 0.0, 1.0));
    }
    if (pc.gamma_power > 0.01 && abs(pc.gamma_power - 1.0) > 1e-4) {
        rgb = pow(max(rgb, vec3(0.0)), vec3(pc.gamma_power));
    }
    o_color = vec4(rgb, 1.0);
}
