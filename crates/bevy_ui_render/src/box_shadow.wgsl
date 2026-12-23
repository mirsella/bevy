#import bevy_render::view::View;
#import bevy_render::globals::Globals;

#ifdef MANUAL_SRGB
fn linear_to_gamma_2_2(color: vec3<f32>) -> vec3<f32> {
    return pow(max(color, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}
#endif

const PI: f32 = 3.14159265358979323846;
const SAMPLES: i32 = #SHADOW_SAMPLES;

@group(0) @binding(0) var<uniform> view: View;

struct BoxShadowVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) point: vec2<f32>,
    @location(1) color: vec4<f32>,
    // The rest is the same on every vertex, but not `flat`, which is slow on Adreno 5xx.
    @location(2) size: vec2<f32>,
    @location(3) radius: vec4<f32>,    
    @location(4) blur: f32,
    // The half size of the middle that no corner reaches, negative if there is none.
    @location(5) middle: vec2<f32>,
    // The distance from the middle to the edges.
    @location(6) margin: f32,
    // The shadow's alpha at its center.
    @location(7) center_alpha: f32,
}

fn gaussian(x: f32, sigma: f32) -> f32 {
    return exp(-(x * x) / (2. * sigma * sigma)) / (sqrt(2. * PI) * sigma);
}

// Approximates the Gauss error function: https://en.wikipedia.org/wiki/Error_function
fn erf(p: vec2<f32>) -> vec2<f32> {
    let s = sign(p);
    let a = abs(p);
    // fourth degree polynomial approximation for erf
    var result = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
    result = result * result;
    return s - s / (result * result);
}

// returns the closest corner radius based on the signs of the components of p
fn selectCorner(p: vec2<f32>, c: vec4<f32>) -> f32 {
    return mix(mix(c.x, c.y, step(0., p.x)), mix(c.w, c.z, step(0., p.x)), step(0., p.y));
}

fn horizontalRoundedBoxShadow(x: f32, y: f32, blur: f32, corner: f32, half_size: vec2<f32>) -> f32 {
    let d = min(half_size.y - corner - abs(y), 0.);
    let c = half_size.x - corner + sqrt(max(0., corner * corner - d * d));
    let integral = 0.5 + 0.5 * erf((x + vec2(-c, c)) * (sqrt(0.5) / blur));
    return integral.y - integral.x;
}

fn roundedBoxShadow(
    lower: vec2<f32>,
    upper: vec2<f32>,
    point: vec2<f32>,
    blur: f32,
    corners: vec4<f32>,
) -> f32 {
    let center = (lower + upper) * 0.5;
    let half_size = (upper - lower) * 0.5;
    let p = point - center;
    let low = p.y - half_size.y;
    let high = p.y + half_size.y;
    let start = clamp(-3. * blur, low, high);
    let end = clamp(3. * blur, low, high);
    let step = (end - start) / f32(SAMPLES);
    var y = start + step * 0.5;
    var value: f32 = 0.0;
    for (var i = 0; i < SAMPLES; i++) {
        let corner = selectCorner(p, corners);
        value += horizontalRoundedBoxShadow(p.x, p.y - y, blur, corner, half_size) * gaussian(y, blur) * step;
        y += step;
    }
    return value;
}

@vertex
fn vertex(
    @location(0) vertex_position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) vertex_color: vec4<f32>,
    @location(3) size: vec2<f32>,
    @location(4) radius: vec4<f32>,
    @location(5) blur: f32,
    @location(6) bounds: vec2<f32>,
) -> BoxShadowVertexOutput {
    var out: BoxShadowVertexOutput;
    out.position = view.clip_from_world * vec4(vertex_position, 1.0);
    out.point = (uv.xy - 0.5) * bounds;
#ifdef MANUAL_SRGB
    out.color = vec4(linear_to_gamma_2_2(vertex_color.rgb), vertex_color.a);
#else
    out.color = vertex_color;
#endif
    out.size = size;
    out.radius = radius;
    out.blur = max(blur, 0.01);
    // The blur reaches three deviations, so beyond the corners and that distance from the
    // edges, only the nearest edge shapes the shadow.
    let half_size = 0.5 * size;
    out.margin = max(max(max(radius.x, radius.y), max(radius.z, radius.w)), 3.0 * out.blur);
    out.middle = half_size - out.margin;
    if min(out.middle.x, out.middle.y) < 0.0 {
        out.middle = vec2(-1.0);
    }
    out.center_alpha = vertex_color.a
        * roundedBoxShadow(-half_size, half_size, vec2(0.0), out.blur, radius);
    return out;
}

@fragment
fn fragment(
    in: BoxShadowVertexOutput,
) -> @location(0) vec4<f32> {
    let past = max(abs(in.point) - in.middle, vec2(0.0));
    if in.middle.x >= 0.0 && min(past.x, past.y) <= 0.0 {
        // The middle, or beside a straight edge: a blurred line instead of a blurred box.
        let outside = max(past.x, past.y) - in.margin;
        let coverage = 0.5 - 0.5 * erf(vec2(outside * (sqrt(0.5) / in.blur))).x;
        return vec4(in.color.rgb, in.center_alpha * coverage);
    }
    let g = in.color.a * roundedBoxShadow(-0.5 * in.size, 0.5 * in.size, in.point, in.blur, in.radius);
    return vec4(in.color.rgb, g);
}

