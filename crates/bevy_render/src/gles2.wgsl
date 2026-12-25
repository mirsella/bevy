// What the ES 2.0 shaders share. They work in gamma 2.2, because textures are sampled as such.
#define_import_path bevy_render::gles2

#import bevy_render::color_operations::{oklab_to_linear_rgb, srgb_to_linear}

fn gamma(color: vec3<f32>) -> vec3<f32> {
    return pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
}

// Glyph atlases store the outline's coverage in an sRGB channel.
fn outline_alpha(red: f32) -> f32 {
    return pow(red, 2.2);
}

// `color_operations.wgsl` explains the next two. This leaves out the color spaces with a hue.
fn to_linear(color: vec4<f32>, space: f32) -> vec4<f32> {
    if space == 1.0 { return vec4(srgb_to_linear(color.rgb), color.a); }
    if space == 2.0 { return vec4(oklab_to_linear_rgb(color.rgb), color.a); }
    return color;
}

fn mix_stops(a: vec4<f32>, b: vec4<f32>, position: f32, hint: f32, space: f32) -> vec4<f32> {
    var t = position;
    if t < hint { t = 0.5 * t / hint; }
    else { t = 0.5 * (1.0 + (t - hint) / (1.0 - hint)); }
    return to_linear(mix(a, b, t), space);
}
