#define_import_path bevy_ui::gradient

#import bevy_render::color_operations::{mix_stops, to_linear}
#import bevy_render::maths::PI
#import bevy_ui::paint::read_paint

struct Gradient {
    start: vec2<f32>,
    direction: vec2<f32>,
    kind: u32,
    color_space: u32,
    stops_start: u32,
    stops_count: u32,
}

struct ColorStop {
    color: vec4<f32>,
    point: f32,
    hint: f32,
}

fn load_gradient(address: u32) -> Gradient {
    let geometry = bitcast<vec4<f32>>(read_paint(address));
    let metadata = read_paint(address + 1u);
    return Gradient(geometry.xy, geometry.zw, metadata.x, metadata.y, metadata.z, metadata.w);
}

fn load_stop(address: u32, index: u32) -> ColorStop {
    let color = bitcast<vec4<f32>>(read_paint(address + index * 2u));
    let position = bitcast<vec4<f32>>(read_paint(address + index * 2u + 1u));
    return ColorStop(color, position.x, position.y);
}

fn sample_gradient(index: u32, point: vec2<f32>) -> vec4<f32> {
    let gradient = load_gradient(index);
    let offset = point - gradient.start;
    var distance = dot(offset, gradient.direction);
    if gradient.kind == 1u {
        distance = length(vec2(offset.x, offset.y * gradient.direction.x));
    } else if gradient.kind == 2u {
        let angle = atan2(-offset.x, offset.y) + PI - gradient.direction.x;
        distance = ((angle % (2.0 * PI)) + 2.0 * PI) % (2.0 * PI);
    }
    let last_index = gradient.stops_count - 1u;
    let first = load_stop(gradient.stops_start, 0u);
    let last = load_stop(gradient.stops_start, last_index);
    if distance < first.point { return to_linear(first.color, gradient.color_space); }
    if distance >= last.point || last_index == 0u { return to_linear(last.color, gradient.color_space); }

    // Resolve one segment, including hard stops, rather than rasterizing the node
    // once per segment. Equal-position stops select the color on their right.
    var low = 0u;
    var high = last_index;
    var a = first;
    var b = last;
    while high - low > 1u {
        let mid = low + (high - low) / 2u;
        let stop = load_stop(gradient.stops_start, mid);
        if stop.point <= distance { low = mid; a = stop; }
        else { high = mid; b = stop; }
    }
    let t = (distance - a.point) / (b.point - a.point);
    return mix_stops(a.color, b.color, t, a.hint, gradient.color_space);
}
