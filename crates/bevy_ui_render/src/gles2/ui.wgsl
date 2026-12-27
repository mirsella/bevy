// `ui.wgsl` with its flags as floats, because there are no integer varyings. Textures and tints
// are in gamma 2.2 and are blended like that. The original explains the shapes and the inputs.
#define_import_path bevy_ui::ui_node

#import bevy_render::gles2::{gamma, mix_stops, outline_alpha}
#import bevy_render::view::View

// The bits of `compact_flags`. Each constant is half the reciprocal of its bit: GPUs may round a
// division, but not a product with a power of two.
const TEXTURED = 0.5 / 1.0;
const OUTLINE = 0.5 / 2.0;
const INVERT = 0.5 / 4.0;
const VIEWPORT_TEXTURE = 0.5 / 8.0;
const TEXT_GLYPH = 0.5 / 16.0;
const TEXT_EFFECT_OUTLINE = 0.5 / 32.0;
const TEXT_EFFECT_SHADOW = 0.5 / 64.0;
const PICTURE = 0.5 / 128.0;
const TEXT_GRADIENT = 0.5 / 256.0;

// The flags of shader_flags in lib.rs without the gaps between them. That makes them small enough
// for fragment shaders, whose floats may have no more than 16 bits.
fn compact_flags(flags: u32) -> f32 {
    return f32(flags & 1u) + 2.0 * f32((flags >> 8u) & 1u) + 4.0 * f32((flags >> 12u) & 127u);
}

fn enabled(flags: f32, flag: f32) -> bool {
    return fract(floor(flags + 0.5) * flag) >= 0.5;
}

@group(0) @binding(0) var<uniform> view: View;
@group(1) @binding(0) var sprite_texture: texture_2d<f32>;
@group(1) @binding(1) var sprite_sampler: sampler;

struct VertexOutput {
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) size: vec2<f32>,
    @location(3) flags: f32,
    @location(4) radius: vec4<f32>,
    @location(5) border: vec4<f32>,
    @location(6) point: vec2<f32>,
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vertex(
    @location(0) vertex_position: vec3<f32>,
    @location(1) vertex_uv: vec2<f32>,
    @location(2) vertex_color: vec4<f32>,
    @location(3) flags: u32,
    @location(4) radius: vec4<f32>,
    @location(5) border: vec4<f32>,
    @location(6) size: vec2<f32>,
    @location(7) point: vec2<f32>,
) -> VertexOutput {
    var out: VertexOutput;
    out.uv = vertex_uv;
    out.position = view.clip_from_world * vec4(vertex_position, 1.0);
    out.flags = compact_flags(flags);
    out.color = vertex_color;
    // The stops of gradient glyphs are in their interpolation space.
    if !enabled(out.flags, TEXT_GRADIENT) {
        out.color = vec4(gamma(vertex_color.rgb), vertex_color.a);
    }
#ifdef TEXT_GLYPHS
    // How much the fill, the outline and their overlap count towards coverage.
    let outlined = enabled(out.flags, TEXT_GLYPH) && enabled(out.flags, TEXT_EFFECT_OUTLINE);
    let shadow = enabled(out.flags, TEXT_EFFECT_SHADOW);
    out.radius = vec4(
        select(1.0, 0.0, outlined && !shadow),
        select(0.0, 1.0, outlined),
        select(0.0, 1.0, outlined && shadow),
        0.0,
    );
#else ifdef IMAGE_RECT
    // The distance to each edge. That is less work for the fragments, and more exact: their floats
    // may have 16 bits, which is too few for the difference of a large size and point.
    out.radius = vec4(0.5 * size + point, 0.5 * size - point);
#else
    out.radius = radius;
#endif
    out.size = size;
    out.border = border;
    out.point = point;
    return out;
}

fn sd_rounded_box(point: vec2<f32>, size: vec2<f32>, corner_radii: vec4<f32>) -> f32 {
    let rs = select(corner_radii.xy, corner_radii.wz, 0.0 < point.y);
    let radius = select(rs.x, rs.y, 0.0 < point.x);
    let q = abs(point) - 0.5 * size + radius;
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

fn sd_inset_rounded_box(point: vec2<f32>, size: vec2<f32>, radius: vec4<f32>, inset: vec4<f32>) -> f32 {
    let inner_size = size - inset.xy - inset.zw;
    let inner_center = inset.xy + 0.5 * inner_size - 0.5 * size;
    let r = radius - max(inset.xzzx, inset.yyww);
    let largest = 0.5 * min(inner_size.x, inner_size.y);
    return sd_rounded_box(point - inner_center, inner_size, min(max(r, vec4(0.0)), vec4(largest)));
}

fn antialias(distance: f32) -> f32 {
#ifdef ANTI_ALIAS
    return saturate(0.5 - distance);
#else
    return 1.0 - step(0.0, distance);
#endif
}

fn node_coverage(in: VertexOutput) -> f32 {
    let inner = sd_inset_rounded_box(in.point, in.size, in.radius, in.border);
    if enabled(in.flags, OUTLINE) {
        let outer = sd_rounded_box(in.point, in.size, in.radius);
        let distance = max(outer, -inner);
        // Without a border, both distances are equal and there is no edge to smooth.
        return select(1.0 - step(0.0, distance), antialias(distance), outer < inner);
    }
    return antialias(select(inner, -inner, enabled(in.flags, INVERT)));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(sprite_texture, sprite_sampler, in.uv);
#ifdef TEXT_GLYPHS
    let outline = outline_alpha(texel.r);
    let ink = texel.a * in.radius.x + outline * in.radius.y - texel.a * outline * in.radius.z;
    return vec4(in.color.rgb, in.color.a * ink);
#else ifdef TEXT_PICTURES
    return vec4(texel.rgb / max(texel.a, 0.00001), texel.a * in.color.a);
#else ifdef IMAGE_RECT
    let color = in.color * texel;
#ifdef IMAGE_PIXEL_ALIGNED
    return color;
#else
    let edges = min(in.radius.xy, in.radius.zw);
    return vec4(color.rgb, color.a * antialias(-min(edges.x, edges.y)));
#endif
#else
    if !enabled(in.flags, TEXTURED) {
        return vec4(in.color.rgb, in.color.a * node_coverage(in));
    }
    if enabled(in.flags, PICTURE) {
        var alpha = texel.a * in.color.a;
        if enabled(in.flags, VIEWPORT_TEXTURE) {
            alpha *= node_coverage(in);
        }
        return vec4(texel.rgb / max(texel.a, 0.00001), alpha);
    }
    if enabled(in.flags, TEXT_EFFECT_SHADOW) {
        var ink = texel.a;
        if enabled(in.flags, TEXT_GLYPH) && enabled(in.flags, TEXT_EFFECT_OUTLINE) {
            ink += outline_alpha(texel.r) * (1.0 - ink);
        }
        return vec4(in.color.rgb, in.color.a * ink);
    }
    if enabled(in.flags, TEXT_GLYPH) {
        if enabled(in.flags, TEXT_EFFECT_OUTLINE) {
            return vec4(in.color.rgb, in.color.a * outline_alpha(texel.r));
        }
        if enabled(in.flags, TEXT_GRADIENT) {
            // The varying may be a rounding error away from the color space's ID.
            let space = floor(in.radius.y + 0.5);
            let fill = mix_stops(in.color, in.border, saturate(in.point.x), in.radius.x, space);
            return vec4(gamma(fill.rgb), fill.a * texel.a);
        }
        return vec4(in.color.rgb, in.color.a * texel.a);
    }
    var color = in.color * texel;
    if enabled(in.flags, VIEWPORT_TEXTURE) && texel.a > 0.0 {
        // The premultiplied colors were linear, so the alpha that comes out is in gamma 2.2 too.
        color = vec4(color.rgb / pow(texel.a, 1.0 / 2.2), color.a);
    }
    return vec4(color.rgb, color.a * node_coverage(in));
#endif
}
