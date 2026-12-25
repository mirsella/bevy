// Works in gamma 2.2, as the texture does. The alpha mode in `flags` is out of reach, so opaque
// materials keep the alpha of their texture. Materials without a texture sample a white one.
// Without `uv_transform`: a coordinate computed here has 16 bits and shows the art beside it.
#import bevy_render::gles2::gamma
#import bevy_sprite::mesh2d_vertex_output::VertexOutput

struct ColorMaterial {
    color: vec4<f32>,
    uv_transform: mat3x3<f32>,
    flags: u32,
    alpha_cutoff: f32,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> material: ColorMaterial;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var texture_sampler: sampler;

@fragment
fn fragment(mesh: VertexOutput) -> @location(0) vec4<f32> {
    var tint = material.color;
#ifdef VERTEX_COLORS
    tint = tint * mesh.color;
#endif
    let sample = textureSample(texture, texture_sampler, mesh.uv);
    var color = vec4(gamma(tint.rgb), tint.a) * sample;
#ifdef MAY_DISCARD
    if color.a < material.alpha_cutoff {
        discard;
    }
    color.a = 1.0;
#endif
#ifndef SRGB_OUTPUT
    color = vec4(pow(color.rgb, vec3(2.2)), color.a);
#endif
    return color;
}
