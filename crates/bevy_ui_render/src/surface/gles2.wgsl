// Draws one surface, whose paint is a uniform. `surface.wgsl` explains the steps.
#import bevy_render::{gles2::{gamma, mix_stops, to_linear}, view::View}
#import bevy_ui::ui_node::{antialias, sd_inset_rounded_box, sd_rounded_box}

struct Gradient { geometry: vec4<f32>, metadata: vec4<f32> }
struct Stop { color: vec4<f32>, position: vec4<f32> }
struct Paint {
    header: vec4<f32>,
    radius: vec4<f32>,
    border: vec4<f32>,
    background: vec4<f32>,
    border_colors: array<vec4<f32>, 4>,
    gradients: array<Gradient, 4>,
    stops: array<Stop, 16>,
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> paint: Paint;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) point: vec2<f32>,
}
@vertex
fn vertex(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VertexOutput {
    return VertexOutput(view.clip_from_world * vec4(position, 1.0), (uv - 0.5) * paint.header.xy);
}

fn premultiply(color: vec4<f32>) -> vec4<f32> {
    return vec4(color.rgb * color.a, color.a);
}

#ifndef SURFACE_RECT_FILL
#ifndef SURFACE_ROUNDED_FILL
fn sample_gradient(gradient: Gradient, point: vec2<f32>) -> vec4<f32> {
    let offset = point - gradient.geometry.xy;
    var distance = dot(offset, gradient.geometry.zw);
    if gradient.metadata.x == 1.0 {
        distance = length(vec2(offset.x, offset.y * gradient.geometry.z));
    } else if gradient.metadata.x == 2.0 {
        let angle = atan2(-offset.x, offset.y) + 3.141592653589793 - gradient.geometry.z;
        distance = fract(angle / 6.283185307179586) * 6.283185307179586;
    }
    let first = i32(gradient.metadata.z);
    let end = first + i32(gradient.metadata.w);
    let space = gradient.metadata.y;
    var a = Stop(vec4(0.0), vec4(0.0));
    for (var i = 0; i < 16; i += 1) {
        if i >= first && i < end {
            let b = paint.stops[i];
            if distance < b.position.x {
                if i == first { return to_linear(b.color, space); }
                let t = (distance - a.position.x) / (b.position.x - a.position.x);
                return mix_stops(a.color, b.color, t, a.position.y, space);
            }
            a = b;
        }
    }
    return to_linear(a.color, space);
}

fn layers(base: vec4<f32>, first: f32, count: f32, point: vec2<f32>) -> vec4<f32> {
    var color = premultiply(base);
    for (var i = 0; i < 4; i += 1) {
        if f32(i) >= first && f32(i) < first + count {
            let layer = sample_gradient(paint.gradients[i], point);
            color = premultiply(vec4(gamma(layer.rgb), layer.a)) + color * (1.0 - layer.a);
        }
    }
    return color;
}

fn border_color(point: vec2<f32>) -> vec4<f32> {
    let p = clamp(point + paint.header.xy * 0.49999, vec2(0.0), paint.header.xy);
    var best = -1.0;
    var color = paint.border_colors[0];
    if paint.border.x > 0.0 { best = p.x / paint.border.x; }
    if paint.border.y > 0.0 {
        let d = p.y / paint.border.y;
        if best < 0.0 || d < best { best = d; color = paint.border_colors[1]; }
    }
    if paint.border.z > 0.0 {
        let d = (paint.header.x - p.x) / paint.border.z;
        if best < 0.0 || d < best { best = d; color = paint.border_colors[2]; }
    }
    if paint.border.w > 0.0 {
        let d = (paint.header.y - p.y) / paint.border.w;
        if best < 0.0 || d < best { color = paint.border_colors[3]; }
    }
    return color;
}
#endif
#endif

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
#ifdef SURFACE_RECT_FILL
    let q = abs(in.point) - 0.5 * paint.header.xy;
    let distance = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0);
    return premultiply(paint.background) * antialias(distance);
#else
#ifdef SURFACE_ROUNDED_FILL
    return premultiply(paint.background) * antialias(sd_rounded_box(in.point, paint.header.xy, paint.radius));
#else
    let outer = antialias(sd_rounded_box(in.point, paint.header.xy, paint.radius));
    let inner = min(outer, antialias(sd_inset_rounded_box(in.point, paint.header.xy, paint.radius, paint.border)));
    var color = vec4(0.0);
    if inner > 0.0 {
        color += layers(paint.background, 0.0, paint.header.z, in.point) * inner;
    }
    if outer > inner {
        color += layers(border_color(in.point), paint.header.z, paint.header.w, in.point) * (outer - inner);
    }
    return color;
#endif
#endif
}
