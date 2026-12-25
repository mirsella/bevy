// Shows the sprite texture and the UI texture on the window in one pass. Both hold gamma 2.2
// colours; the UI is premultiplied and the sprites are opaque.

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput
#import bevy_render::color_operations::linear_to_srgb

@group(0) @binding(0) var sprites: texture_2d<f32>;
@group(0) @binding(1) var ui: texture_2d<f32>;
@group(0) @binding(2) var nearest: sampler;

// The sRGB encoding of a gamma 2.2 colour, within 0.6 of one 8-bit level and without `pow`.
fn display(color: vec3<f32>) -> vec3<f32> {
    let dark = min(color, vec3(0.1));
    let rest = color - dark;
    return dark * dark * 7.459 + rest * (1.1123 - 0.09558 * rest);
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let above = textureSample(ui, nearest, in.uv);
    if above.a >= 1.0 {
        return vec4(display(above.rgb), 1.0);
    }
    let below = textureSampleLevel(sprites, nearest, in.uv, 0.0).rgb;
    if above.a <= 0.0 {
        return vec4(display(below), 1.0);
    }
    let light = pow(above.rgb / above.a, vec3(2.2)) * above.a
        + pow(below, vec3(2.2)) * (1.0 - above.a);
    return vec4(linear_to_srgb(light), 1.0);
}
