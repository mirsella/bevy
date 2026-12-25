// Draws a node from its picture, with the vertices of the shader the picture stands in for.

#import bevy_render::view::View

@group(0) @binding(0) var<uniform> view: View;
@group(1) @binding(0) var picture: texture_2d<f32>;
@group(1) @binding(1) var picture_sampler: sampler;
// From the node's uv to the picture's: a scale, then an offset.
@group(1) @binding(2) var<uniform> place: vec4<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vertex(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VertexOutput {
    var out: VertexOutput;
    out.position = view.clip_from_world * vec4<f32>(position, 1.0);
    out.uv = uv * place.xy + place.zw;
    return out;
}

// The picture holds blended output: display-space color, premultiplied.
@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(picture, picture_sampler, in.uv);
}
