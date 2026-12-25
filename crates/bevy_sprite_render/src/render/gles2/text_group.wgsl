// The atlas gives gamma 2.2, which the group holds too.
#import bevy_render::gles2::{gamma, mix_stops, outline_alpha}

struct Input {
    @builtin(vertex_index) index: u32,
    @location(0) rect: vec4<f32>,
    @location(1) uv: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) coverage: vec4<u32>,
    @location(4) color_end: vec4<f32>,
    @location(5) line: vec4<f32>,
    @location(6) band: vec4<f32>,
}
struct Output {
    @builtin(position) position: vec4<f32>,
    // Then the distance along the gradient line and the kind of coverage.
    @location(0) uv: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) color_end: vec4<f32>,
    // The size of a solid quad, or the interval of a gradient.
    @location(3) band: vec4<f32>,
}
@vertex
fn vertex(in: Input) -> Output {
    let corners = array<vec2<f32>, 6>(vec2(0., 0.), vec2(1., 0.), vec2(0., 1.), vec2(0., 1.), vec2(1., 0.), vec2(1., 1.));
    let point = corners[in.index];
    let position = in.rect.xy + point * in.rect.zw;
    var out: Output;
    out.position = vec4(position * vec2(2., -2.) + vec2(-1., 1.), 0., 1.);
    out.uv = vec4(in.uv.xy + point * in.uv.zw, in.line.x + dot(point, in.line.yz), f32(in.coverage.x));
    out.color = in.color;
    out.color_end = in.color_end;
    out.band = in.band;
    if in.coverage.x == 4u {
        out.band = vec4(bitcast<vec2<f32>>(in.coverage.yz), 0., 0.);
    }
    return out;
}
@fragment
fn clear() -> @location(0) vec4<f32> { return vec4(0.); }
@group(0) @binding(0) var atlas: texture_2d<f32>;
@group(0) @binding(1) var atlas_sampler: sampler;
@fragment
fn fragment(in: Output) -> @location(0) vec4<f32> {
    let coverage = i32(in.uv.w + 0.5);
    let uv = in.uv.xy;
    let sample = textureSample(atlas, atlas_sampler, uv);
    if coverage == 0 { return in.color * sample; }
    if coverage == 1 { return vec4(in.color.rgb, in.color.a * sample.a); }
    if coverage == 4 {
        let edge = clamp(min(uv + vec2(0.5), in.band.xy) - max(uv - vec2(0.5), vec2(0.)), vec2(0.), vec2(1.));
        return vec4(in.color.rgb, in.color.a * edge.x * edge.y);
    }
    if coverage == 5 {
        // Neighboring intervals share their end distances; each fragment belongs to one.
        let distance = in.uv.z;
        if distance < in.band.x || distance >= in.band.y {
            discard;
        }
        let t = (distance - in.band.x) / (in.band.y - in.band.x);
        let fill = mix_stops(in.color, in.color_end, t, in.band.z, floor(in.band.w + 0.5));
        return vec4(gamma(fill.rgb), fill.a * sample.a);
    }
    let outline = outline_alpha(sample.r);
    if coverage == 2 { return vec4(in.color.rgb, in.color.a * outline); }
    return vec4(in.color.rgb, in.color.a * (sample.a + outline * (1. - sample.a)));
}
