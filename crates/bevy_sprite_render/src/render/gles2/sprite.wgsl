// Colors are in gamma 2.2 from the vertex shader on, as the textures are.
#import bevy_render::gles2::{gamma, outline_alpha}
#import bevy_sprite::sprite_view_bindings::view

const TEXT_EFFECT_ALPHA = 1.0;
const TEXT_EFFECT_OUTLINE = 2.0;
const TEXT_EFFECT_OUTLINED_SHADOW = 3.0;

struct VertexInput {
    @builtin(vertex_index) index: u32,
    @location(0) i_model_transpose_col0: vec4<f32>,
    @location(1) i_model_transpose_col1: vec4<f32>,
    @location(2) i_model_transpose_col2: vec4<f32>,
    @location(3) i_color: vec4<f32>,
    @location(4) i_uv_offset_scale: vec4<f32>,
    @location(5) i_text_effect: vec4<u32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) text_effect: f32,
};

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    let corner = vec2<f32>(f32(in.index & 0x1u), f32((in.index & 0x2u) >> 1u));
    let position = vec4(corner, 0.0, 1.0);
    var out: VertexOutput;
    out.clip_position = view.clip_from_world * vec4(
        dot(in.i_model_transpose_col0, position),
        dot(in.i_model_transpose_col1, position),
        dot(in.i_model_transpose_col2, position),
        1.0,
    );
    out.uv = corner * in.i_uv_offset_scale.zw + in.i_uv_offset_scale.xy;
    out.color = vec4(gamma(in.i_color.rgb), in.i_color.a);
    out.text_effect = f32(in.i_text_effect.x);
    return out;
}

@group(1) @binding(0) var sprite_texture: texture_2d<f32>;
@group(1) @binding(1) var sprite_sampler: sampler;
#ifdef ALPHA_PLANE
@group(1) @binding(2) var alpha_plane: texture_2d<f32>;
#endif

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let base_sample = textureSample(sprite_texture, sprite_sampler, in.uv);
#ifdef ALPHA_PLANE
    // Glyphs never have one.
    let alpha = textureSample(alpha_plane, sprite_sampler, in.uv).r;
    var color = in.color * vec4(base_sample.rgb, alpha);
#else
    var color = in.color * base_sample;
    // Most sprites have neither text nor a picture, so one test covers all their kinds.
    if in.text_effect > 0.5 {
        // Pictures come first: one can fill the screen.
        if in.text_effect > TEXT_EFFECT_OUTLINED_SHADOW + 0.5 {
            color = vec4(base_sample.rgb / max(base_sample.a, 0.00001), base_sample.a * in.color.a);
        } else if in.text_effect < TEXT_EFFECT_ALPHA + 0.5 {
            color = vec4(in.color.rgb, in.color.a * base_sample.a);
        } else if in.text_effect < TEXT_EFFECT_OUTLINE + 0.5 {
            color = vec4(in.color.rgb, in.color.a * outline_alpha(base_sample.r));
        } else {
            let coverage = base_sample.a + outline_alpha(base_sample.r) * (1.0 - base_sample.a);
            color = vec4(in.color.rgb, in.color.a * coverage);
        }
    }
#endif

#ifndef SRGB_OUTPUT
    color = vec4(pow(color.rgb, vec3(2.2)), color.a);
#endif
    return color;
}
