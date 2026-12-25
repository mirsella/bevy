// Shows the sprite texture and the UI texture on the window in one pass. Both hold gamma 2.2
// colours and are premultiplied. With IMAGE it copies the sprites into an image that later shaders
// read as gamma 2.2. Where no sprite is, blending shows the camera's clear colour.

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput
#import bevy_render::color_operations::{linear_to_srgb, srgb_to_linear}

@group(0) @binding(0) var sprites: texture_2d<f32>;
@group(0) @binding(1) var ui: texture_2d<f32>;
@group(0) @binding(2) var nearest: sampler;

// The sRGB encoding of a gamma 2.2 colour, about one 8-bit level off and without `pow`.
fn display(color: vec3<f32>) -> vec3<f32> {
    return color * (1.128 - 0.09 * color) - 0.82 * min(color, vec3(0.0475));
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
#ifdef IMAGE
    let sprite = textureSample(sprites, nearest, in.uv);
    // The image's format encodes what it is given, so this decodes.
    return vec4(srgb_to_linear(sprite.rgb), sprite.a);
#else
    let above = textureSample(ui, nearest, in.uv);
    // Most of a battle is without UI.
    if above.a <= 0.0 {
        let sprite = textureSampleLevel(sprites, nearest, in.uv, 0.0);
        return vec4(display(sprite.rgb), sprite.a);
    }
    if above.a >= 1.0 {
        return vec4(display(above.rgb), 1.0);
    }
    let below = textureSampleLevel(sprites, nearest, in.uv, 0.0);
    let light = pow(above.rgb / above.a, vec3(2.2)) * above.a
        + pow(below.rgb, vec3(2.2)) * (1.0 - above.a);
    return vec4(linear_to_srgb(light), 1.0);
#endif
}
