#define_import_path bevy_ui::ui_node

#import bevy_render::view::View
#import bevy_render::color_operations::mix_stops

const TEXTURED = 1u;
// Must match shader_flags in lib.rs.
const OUTLINE: u32 = 256u;
const INVERT: u32 = 4096u;
const VIEWPORT_TEXTURE: u32 = 8192u;
const TEXT_GLYPH: u32 = 16384u;
const TEXT_EFFECT_OUTLINE: u32 = 32768u;
const TEXT_EFFECT_SHADOW: u32 = 65536u;
const PICTURE: u32 = 131072u;
const TEXT_GRADIENT: u32 = 262144u;

fn enabled(flags: u32, mask: u32) -> bool {
    return (flags & mask) != 0u;
}

fn manual_srgb(color: vec3<f32>) -> vec3<f32> {
#ifdef MANUAL_SRGB
    return pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
#else
    return color;
#endif
}

@group(0) @binding(0) var<uniform> view: View;

struct VertexOutput {
    @location(0) uv: vec2<f32>,
    // Every vertex of a UI quad carries the same values from here to `border`. All but the
    // `flags` are interpolated all the same, because `flat` inputs are slow on Adreno 5xx.
    // The result can be a rounding error away, so round a value that holds an integer.

    // Tint or text-layer paint.
    @location(1) color: vec4<f32>,

    @location(2) size: vec2<f32>,
    @location(3) @interpolate(flat) flags: u32,
    @location(4) radius: vec4<f32>,    
    @location(5) border: vec4<f32>,    

    // Position relative to the center of the rectangle.
    @location(6) point: vec2<f32>,
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vertex(
    @location(0) vertex_position: vec3<f32>,
    @location(1) vertex_uv: vec2<f32>,
    @location(2) vertex_color: vec4<f32>,
    @location(3) flags: u32,

    // x: top left, y: top right, z: bottom right, w: bottom left.
    @location(4) radius: vec4<f32>,

    // x: left, y: top, z: right, w: bottom.
    @location(5) border: vec4<f32>,
    @location(6) size: vec2<f32>,
    @location(7) point: vec2<f32>,
) -> VertexOutput {
    var out: VertexOutput;
    out.uv = vertex_uv;
    out.position = view.clip_from_world * vec4(vertex_position, 1.0);
    out.color = vertex_color;
    // Solid nodes and text layers have one paint color across each quad.
    // Convert it once per vertex instead of for every covered pixel.
    // Gradient glyphs carry stop colors in their interpolation space instead.
    if (!enabled(flags, TEXTURED) || enabled(flags, TEXT_GLYPH) || enabled(flags, TEXT_EFFECT_SHADOW))
        && !enabled(flags, TEXT_GRADIENT) {
        out.color = vec4(manual_srgb(vertex_color.rgb), vertex_color.a);
    }
    out.flags = flags;
    out.radius = radius;
    out.size = size;
    out.border = border;
    out.point = point;

    return out;
}

@group(1) @binding(0) var sprite_texture: texture_2d<f32>;
@group(1) @binding(1) var sprite_sampler: sampler;

// The returned value is the shortest distance from the given point to the boundary of the rounded 
// box.
// 
// Negative values indicate that the point is inside the rounded box, positive values that the point 
// is outside, and zero is exactly on the boundary.
//
// Arguments: 
//  - `point`        -> The function will return the distance from this point to the closest point on 
//                    the boundary.
//  - `size`         -> The maximum width and height of the box.
//  - `corner_radii` -> The radius of each rounded corner. Ordered counter clockwise starting 
//                    top left:
//                      x: top left, y: top right, z: bottom right, w: bottom left.
fn sd_rounded_box(point: vec2<f32>, size: vec2<f32>, corner_radii: vec4<f32>) -> f32 {
    // If 0.0 < y then select bottom left (w) and bottom right corner radius (z).
    // Else select top left (x) and top right corner radius (y).
    let rs = select(corner_radii.xy, corner_radii.wz, 0.0 < point.y);
    // w and z are swapped above so that both pairs are in left to right order, otherwise this second 
    // select statement would return the incorrect value for the bottom pair.
    let radius = select(rs.x, rs.y, 0.0 < point.x);
    // Vector from the corner closest to the point, to the point.
    let corner_to_point = abs(point) - 0.5 * size;
    // Vector from the center of the radius circle to the point.
    let q = corner_to_point + radius;
    // Length from center of the radius circle to the point, zeros a component if the point is not 
    // within the quadrant of the radius circle that is part of the curved corner.
    let l = length(max(q, vec2(0.0)));
    let m = min(max(q.x, q.y), 0.0);
    return l + m - radius;
}

fn sd_inset_rounded_box(point: vec2<f32>, size: vec2<f32>, radius: vec4<f32>, inset: vec4<f32>) -> f32 {
    let inner_size = size - inset.xy - inset.zw;
    let inner_center = inset.xy + 0.5 * inner_size - 0.5 * size;
    let inner_point = point - inner_center;

    var r = radius;

    // Top left corner.
    r.x = r.x - max(inset.x, inset.y);

    // Top right corner.
    r.y = r.y - max(inset.z, inset.y);

    // Bottom right corner.
    r.z = r.z - max(inset.z, inset.w); 

    // Bottom left corner.
    r.w = r.w - max(inset.x, inset.w);

    let half_size = inner_size * 0.5;
    let min_size = min(half_size.x, half_size.y);

    r = min(max(r, vec4(0.0)), vec4<f32>(min_size));

    return sd_rounded_box(inner_point, inner_size, r);
}

// get alpha for antialiasing for sdf
fn antialias(distance: f32) -> f32 {
    // Using the fwidth(distance) was causing artifacts, so just use the distance.
    return saturate(0.5 - distance);
}

fn outline_coverage(
    point: vec2<f32>,
    size: vec2<f32>,
    radius: vec4<f32>,
    border: vec4<f32>,
) -> f32 {
    // Signed distances. The magnitude is the distance of the point from the edge of the shape.
    // * Negative values indicate that the point is inside the shape.
    // * Zero values indicate the point is on the edge of the shape.
    // * Positive values indicate the point is outside the shape.

    // Signed distance from the exterior boundary.
    let external_distance = sd_rounded_box(point, size, radius);

    // Signed distance from the border's internal edge (the signed distance is negative if the point 
    // is inside the rect but not on the border).
    // If the border size is set to zero, this is the same as the external distance.
    let internal_distance = sd_inset_rounded_box(point, size, radius, border);

    // Signed distance from the border (the intersection of the rect with its border).
    // Points inside the border have negative signed distance. Any point outside the border, whether 
    // outside the outside edge, or inside the inner edge have positive signed distance.
    let border_distance = max(external_distance, -internal_distance);

#ifdef ANTI_ALIAS
    // At external edges with no border, `border_distance` is equal to zero. 
    // This select statement ensures we only perform anti-aliasing where a non-zero width border 
    // is present, otherwise an outline about the external boundary would be drawn even without 
    // a border.
    let t = select(1.0 - step(0.0, border_distance), antialias(border_distance), external_distance < internal_distance);
#else
    let t = 1.0 - step(0.0, border_distance);
#endif

    return t;
}

fn background_coverage(
    point: vec2<f32>,
    size: vec2<f32>,
    radius: vec4<f32>,
    border: vec4<f32>,
    flags: u32,
) -> f32 {
    // When drawing the background only draw the internal area and not the border.
    let internal_distance = sd_inset_rounded_box(point, size, radius, border) * select(1., -1, enabled(flags, INVERT));

#ifdef ANTI_ALIAS
    let t = antialias(internal_distance);
#else
    let t = 1.0 - step(0.0, internal_distance);
#endif

    return t;
}

fn node_coverage(
    point: vec2<f32>,
    size: vec2<f32>,
    radius: vec4<f32>,
    border: vec4<f32>,
    flags: u32,
) -> f32 {
    if enabled(flags, OUTLINE) {
        return outline_coverage(point, size, radius, border);
    }
    return background_coverage(point, size, radius, border, flags);
}

fn draw_uinode(
    color: vec4<f32>,
    point: vec2<f32>,
    size: vec2<f32>,
    radius: vec4<f32>,
    border: vec4<f32>,
    flags: u32,
) -> vec4<f32> {
    // ALPHA_BLENDING expects straight, rather than premultiplied, color.
    return vec4(manual_srgb(color.rgb), saturate(color.a * node_coverage(point, size, radius, border, flags)));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
#ifdef IMAGE_RECT
#ifdef IMAGE_PIXEL_ALIGNED
    // CPU eligibility proves the original edges lie on physical pixel edges
    // with an identity linear transform. Every covered sample has full coverage.
    let color = in.color * textureSample(sprite_texture, sprite_sampler, in.uv);
    return vec4(manual_srgb(color.rgb), saturate(color.a));
#else
    // Same sampling, gamma and edge coverage as a zero-radius, zero-border
    // textured node, without compiling the text/outline/rounded-shape branches.
    let color = in.color * textureSample(sprite_texture, sprite_sampler, in.uv);
    // The quad ends at the shape, so no pixel lies beyond a corner.
    let edges = abs(in.point) - 0.5 * in.size;
    let distance = max(edges.x, edges.y);
#ifdef ANTI_ALIAS
    let coverage = antialias(distance);
#else
    let coverage = 1.0 - step(0.0, distance);
#endif
    return vec4(manual_srgb(color.rgb), saturate(color.a * coverage));
#endif
#else
    // Derivatives must be evaluated before the non-uniform branch. Explicit
    // gradients preserve mip selection for images without sampling solid nodes.
    let uv_dx = dpdx(in.uv);
    let uv_dy = dpdy(in.uv);
    if !enabled(in.flags, TEXTURED) {
        let coverage = node_coverage(in.point, in.size, in.radius, in.border, in.flags);
        return vec4(in.color.rgb, saturate(in.color.a * coverage));
    }

    let base_sample = textureSampleGrad(sprite_texture, sprite_sampler, in.uv, uv_dx, uv_dy);

    if enabled(in.flags, PICTURE) {
        let straight = base_sample.rgb / max(base_sample.a, 0.00001);
        var alpha = base_sample.a * in.color.a;
        if enabled(in.flags, VIEWPORT_TEXTURE) {
            alpha *= node_coverage(in.point, in.size, in.radius, in.border, in.flags);
        }
#ifdef MANUAL_SRGB
        return vec4(straight, alpha);
#else
        return vec4(pow(max(straight, vec3(0.)), vec3(2.2)), alpha);
#endif
    }

    if enabled(in.flags, TEXT_EFFECT_SHADOW) {
        var coverage = base_sample.a;
        if enabled(in.flags, TEXT_GLYPH) && enabled(in.flags, TEXT_EFFECT_OUTLINE) {
            coverage += base_sample.r * (1.0 - coverage);
        }
        return vec4(in.color.rgb, in.color.a * coverage);
    }
    if enabled(in.flags, TEXT_GLYPH) {
        if enabled(in.flags, TEXT_EFFECT_OUTLINE) {
            return vec4(in.color.rgb, in.color.a * base_sample.r);
        }
        if enabled(in.flags, TEXT_GRADIENT) {
            // Stop interval colors: `color` to `border`; `point.x` is the position
            // within the interval and `radius.xy` holds its hint and color space.
            let fill = mix_stops(in.color, in.border, saturate(in.point.x), in.radius.x, u32(in.radius.y + 0.5));
            return vec4(manual_srgb(fill.rgb), fill.a * base_sample.a);
        }
        return vec4(in.color.rgb, in.color.a * base_sample.a);
    }

    var texture_color = base_sample;
    if enabled(in.flags, VIEWPORT_TEXTURE) && texture_color.a > 0.0 {
        texture_color = vec4(texture_color.rgb / texture_color.a, texture_color.a);
    }

    let color = in.color * texture_color;

    return draw_uinode(color, in.point, in.size, in.radius, in.border, in.flags);
#endif
}
