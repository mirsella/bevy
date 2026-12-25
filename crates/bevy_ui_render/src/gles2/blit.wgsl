// The main texture holds sRGB-encoded colors, and sampling returns them as they are.
#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput
#import bevy_render::color_operations::srgb_to_linear

@group(0) @binding(0) var in_texture: texture_2d<f32>;
@group(0) @binding(1) var in_sampler: sampler;

@fragment
fn fs_main(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let color = textureSample(in_texture, in_sampler, in.uv);
    return vec4(srgb_to_linear(color.rgb), color.a);
}
