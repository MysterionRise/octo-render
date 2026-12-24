// A painted room with a 3D figure in it. The backdrop writes the painting and
// the room's real depth, so the figure is hidden by painted objects through
// the ordinary depth test.
//
// The light is either painted in, or comes as layers: one picture per light in
// the room, which are added up and multiplied with a painting made under even
// light.

const MAX_LAYERS: u32 = 8u;
const MAX_LAMPS: u32 = 8u;
const MAX_FALLS: u32 = 4u;
const PER_FALL: u32 = 4096u;

struct Lamp {
    at: vec4<f32>,             // w: the light layer it belongs to
    strength: vec4<f32>,       // light from 1 m away; w: share the figure sees
}

// A box in which something falls or floats.
struct Fall {
    low: vec4<f32>,            // w: what: 0 rain, 1 snow, 2 a drip, 3 dust
    high: vec4<f32>,           // w: how much, from 0 to 1
}

struct Uniforms {
    view_proj: mat4x4<f32>,
    inverse_view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    light: mat4x4<f32>, // world to both shadow maps
    to_sun: vec4<f32>,
    eye: vec4<f32>,            // w: 1 for an orthographic camera
    forward: vec4<f32>,
    shade: vec4<f32>,          // light on the figure where the sun does not reach; w: fade
    feet: vec4<f32>,           // where the figure stands; w: 0 without one
    ambient: vec4<f32>,        // light layers only: light on the figure from all around
    sun_light: vec4<f32>,      // and from the sun
    counts: vec4<u32>,         // layers, lamps, which layer is the sun
    weights: array<vec4<f32>, MAX_LAYERS>,
    lamps: array<Lamp, MAX_LAMPS>,
    whole_light: mat4x4<f32>,  // world to the shadow map of the whole room
    air_low: vec4<f32>,        // the space inside the room; w: haze
    air_high: vec4<f32>,       // w: seconds
    falls: array<Fall, MAX_FALLS>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var painting: texture_2d<f32>;
@group(0) @binding(2) var room_depth: texture_2d<f32>;
@group(0) @binding(3) var shadowed: texture_2d<f32>;
@group(0) @binding(4) var figure_shadow: texture_depth_2d;
@group(0) @binding(5) var room_shadow: texture_depth_2d;
@group(0) @binding(6) var shadow_sampler: sampler_comparison;
@group(0) @binding(7) var light_layers: texture_2d_array<u32>;
@group(0) @binding(8) var whole_shadow: texture_depth_2d;

// How bright paint gets under this much light. Bright light is held back, so
// that sunlit paint keeps its colour.
fn exposed(light: vec3<f32>) -> vec3<f32> {
    let l = light * 2.2;
    let brightness = dot(l, vec3<f32>(0.2126, 0.7152, 0.0722));
    return l * 1.6 * (1.0 + brightness / 9.0) / (1.0 + brightness);
}

// Share of the sun that reaches `world`: 1 lit, 0 blocked. 3x3 filter.
fn sunlight(map: texture_depth_2d, world: vec3<f32>) -> f32 {
    let p = u.light * vec4<f32>(world, 1.0);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return 1.0;
    }
    let texel = 1.0 / vec2<f32>(textureDimensions(map));
    var sum = 0.0;
    for (var x = -1; x <= 1; x++) {
        for (var y = -1; y <= 1; y++) {
            let at = uv + vec2<f32>(f32(x), f32(y)) * texel;
            sum += textureSampleCompareLevel(map, shadow_sampler, at, p.z);
        }
    }
    return sum / 9.0;
}

// Share of a lamp's light that the figure keeps from `p`. It counts as an
// upright rod with a soft edge, softer the further behind it `p` lies.
fn figure_blocks(p: vec3<f32>, lamp: vec3<f32>) -> f32 {
    let foot = u.feet.xyz + vec3<f32>(0.0, 0.10, 0.0);
    let ray = lamp - p;
    let body = vec3<f32>(0.0, 1.45, 0.0);
    // Closest points of the two lines, at `s` along the ray and `t` up the body.
    let r = p - foot;
    let a = dot(ray, ray);
    let e = dot(body, body);
    let f = dot(body, r);
    let c = dot(ray, r);
    let b = dot(ray, body);
    let denominator = a * e - b * b;
    var s = 0.0;
    if (denominator > 1e-5) {
        s = clamp((b * f - c * e) / denominator, 0.0, 1.0);
    }
    var t = (b * s + f) / e;
    if (t < 0.0) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
    } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
    }
    let gap = distance(p + ray * s, foot + body * t);
    let soft = 0.05 + 0.10 * s * sqrt(a);
    return u.feet.w * (1.0 - smoothstep(0.19 - 0.5 * soft, 0.19 + soft, gap));
}

// All light on the paint at `world`, without what the figure keeps from it.
fn room_light(pixel: vec2<i32>, world: vec3<f32>) -> vec3<f32> {
    var open: array<f32, MAX_LAYERS>;
    var whole: array<f32, MAX_LAYERS>;
    for (var k = 0u; k < u.counts.y; k++) {
        let lamp = u.lamps[k];
        let layer = u32(lamp.at.w);
        let away = lamp.at.xyz - world;
        let share = (lamp.strength.x + lamp.strength.y + lamp.strength.z) / (dot(away, away) + 0.05);
        whole[layer] += share;
        open[layer] += share * (1.0 - figure_blocks(world, lamp.at.xyz));
    }
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < u.counts.x; i++) {
        var light = vec3<f32>(textureLoad(light_layers, pixel, i, 0).rgb) * u.weights[i].rgb;
        // Some of every light arrives by way of the walls, and stays.
        if (i == u.counts.z) {
            light *= mix(0.06, 1.0, sunlight(figure_shadow, world + u.to_sun.xyz * 0.01));
        } else if (whole[i] > 0.0) {
            light *= mix(0.2, 1.0, open[i] / whole[i]);
        }
        sum += light;
    }
    // The floor is darker right around the feet.
    let up = clamp(world.y - u.feet.y, 0.0, 1.0);
    let near = distance(world, u.feet.xyz + vec3<f32>(0.0, up, 0.0));
    return sum * (1.0 - 0.4 * u.feet.w * (1.0 - smoothstep(0.10, 0.50, near)));
}

fn hash(p: vec3<f32>) -> f32 {
    let q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    let r = q + dot(q, q.yzx + 33.33);
    return fract((r.x + r.y) * r.z);
}

fn noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let x00 = mix(hash(i), hash(i + vec3<f32>(1.0, 0.0, 0.0)), w.x);
    let x10 = mix(hash(i + vec3<f32>(0.0, 1.0, 0.0)), hash(i + vec3<f32>(1.0, 1.0, 0.0)), w.x);
    let x01 = mix(hash(i + vec3<f32>(0.0, 0.0, 1.0)), hash(i + vec3<f32>(1.0, 0.0, 1.0)), w.x);
    let x11 = mix(hash(i + vec3<f32>(0.0, 1.0, 1.0)), hash(i + vec3<f32>(1.0, 1.0, 1.0)), w.x);
    return mix(mix(x00, x10, w.y), mix(x01, x11, w.y), w.z);
}

// --- Air --------------------------------------------------------------------

fn towards_eye(world: vec3<f32>) -> vec3<f32> {
    return select(normalize(u.eye.xyz - world), -u.forward.xyz, u.eye.w > 0.5);
}

// One reading of a sun shadow map: 1 lit, 0 blocked.
fn lit_in(map: texture_depth_2d, view: mat4x4<f32>, p: vec3<f32>) -> f32 {
    let q = view * vec4<f32>(p, 1.0);
    let uv = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    let sampled = textureSampleCompareLevel(map, shadow_sampler, uv, q.z);
    return select(sampled, 1.0, any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)));
}

// Whether the sun reaches a point in the air through a window or a door. The
// ceiling is missing only for the viewer, so light over the walls is ignored.
fn in_sunbeam(p: vec3<f32>) -> f32 {
    let d = u.to_sun.xyz;
    let across = select(vec2<f32>(1e-4), d.xz, abs(d.xz) > vec2<f32>(1e-4));
    let wall = select(u.air_low.xz, u.air_high.xz, across > vec2<f32>(0.0));
    let away = (wall - p.xz) / across;
    if (p.y + d.y * max(min(away.x, away.y), 0.0) > u.air_high.y) {
        return 0.0;
    }
    return lit_in(whole_shadow, u.whole_light, p) * lit_in(figure_shadow, u.light, p);
}

// `color` at `world` as seen through the hazy air in front of it.
fn through_air(color: vec3<f32>, world: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
    let haze = u.air_low.w;
    if (haze <= 0.0) {
        return color;
    }
    // The part of the line of sight that is inside the room.
    let way = towards_eye(world) + vec3<f32>(1e-5);
    let a = (u.air_low.xyz - world) / way;
    let b = (u.air_high.xyz - world) / way;
    let first = min(a, b);
    let last = max(a, b);
    let start = max(max(first.x, first.y), max(first.z, 0.0));
    var end = min(last.x, min(last.y, last.z));
    if (u.eye.w < 0.5) {
        end = min(end, distance(u.eye.xyz, world));
    }
    if (end <= start) {
        return color;
    }
    var glow = vec3<f32>(0.0);
    if (u.sun_light.x + u.sun_light.y + u.sun_light.z > 0.0) {
        // Steps start at a different point in every pixel, which hides them.
        let offset = fract(52.98 * fract(dot(floor(pixel), vec2<f32>(0.06711, 0.00584))));
        let step = (end - start) / 24.0;
        let drift = vec3<f32>(0.05, 0.03, 0.02) * u.air_high.w;
        var lit = 0.0;
        for (var i = 0; i < 24; i++) {
            let p = world + way * (start + (f32(i) + offset) * step);
            let beam = in_sunbeam(p);
            if (beam > 0.0) {
                lit += beam * (0.55 + 0.9 * noise(p * 1.7 + drift));
            }
        }
        glow += u.sun_light.rgb * lit * step * 0.025;
    }
    for (var k = 0u; k < u.counts.y; k++) {
        let lamp = u.lamps[k];
        // Lamps in the next room only shine in through the door.
        if (any(lamp.at.xyz < u.air_low.xyz) || any(lamp.at.xyz > u.air_high.xyz)) {
            continue;
        }
        // The light along the line of sight, which passes the lamp at `gap`.
        let to_lamp = lamp.at.xyz - world;
        let middle = dot(to_lamp, way);
        let gap = sqrt(max(dot(to_lamp, to_lamp) - middle * middle, 0.0) + 0.02);
        let sum = (atan((end - middle) / gap) - atan((start - middle) / gap)) / gap;
        glow += lamp.strength.rgb * sum * 0.02;
    }
    return color + max(1.0 - color, vec3<f32>(0.0)) * (1.0 - exp(-glow * haze));
}

// --- Backdrop ---------------------------------------------------------------

struct Backdrop {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vs_backdrop(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32(i & 1u), f32(i >> 1u)) * 2.0;
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_backdrop(@builtin(position) position: vec4<f32>) -> Backdrop {
    let pixel = vec2<i32>(position.xy);
    var color = textureLoad(painting, pixel, 0).rgb;
    let depth = textureLoad(room_depth, pixel, 0).r;
    let shade = textureLoad(shadowed, pixel, 0);

    let size = vec2<f32>(textureDimensions(painting));
    let ndc = vec2<f32>(position.x / size.x * 2.0 - 1.0, 1.0 - position.y / size.y * 2.0);
    let p = u.inverse_view_proj * vec4<f32>(ndc, depth, 1.0);
    let world = p.xyz / p.w;
    if (depth < 1.0 && u.counts.x > 0u) {
        color *= exposed(room_light(pixel, world));
    } else if (depth < 1.0 && shade.a > 0.5) {
        // Only paint that is in the sun can lose it to the figure.
        let blocked = 1.0 - sunlight(figure_shadow, world + u.to_sun.xyz * 0.01);
        color = mix(color, shade.rgb, blocked);
    }
    if (depth < 1.0) {
        color = through_air(color, world, position.xy);
    }
    return Backdrop(vec4<f32>(color * u.shade.w, 1.0), depth);
}

// --- Figure -----------------------------------------------------------------

struct FigureVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) limb: vec2<f32>, // around it, from 0 to 1, and metres along it
    @location(3) @interpolate(flat) slot: u32,
}

@vertex
fn vs_figure(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) texcoord: vec2<f32>,
) -> FigureVertex {
    let world = u.model * vec4<f32>(position, 1.0);
    var out: FigureVertex;
    out.position = u.view_proj * world;
    out.world = world.xyz;
    out.normal = (u.model * vec4<f32>(normal, 0.0)).xyz;
    out.limb = vec2<f32>(fract(texcoord.x), texcoord.y);
    out.slot = u32(texcoord.x);
    return out;
}

@fragment
fn fs_figure(in: FigureVertex) -> @location(0) vec4<f32> {
    // Linear colours in light and in shade: skin, jacket, trousers, shoes,
    // hair, shirt, scarf and leather.
    var lit = array<vec3<f32>, 8>(
        vec3<f32>(0.62, 0.32, 0.18),
        vec3<f32>(0.56, 0.31, 0.055),
        vec3<f32>(0.07, 0.15, 0.20),
        vec3<f32>(0.085, 0.040, 0.035),
        vec3<f32>(0.060, 0.026, 0.024),
        vec3<f32>(0.62, 0.55, 0.44),
        vec3<f32>(0.42, 0.055, 0.035),
        vec3<f32>(0.21, 0.085, 0.035),
    );
    var dark = array<vec3<f32>, 8>(
        vec3<f32>(0.20, 0.06, 0.08),
        vec3<f32>(0.13, 0.045, 0.05),
        vec3<f32>(0.018, 0.028, 0.07),
        vec3<f32>(0.02, 0.012, 0.03),
        vec3<f32>(0.016, 0.010, 0.026),
        vec3<f32>(0.17, 0.13, 0.20),
        vec3<f32>(0.10, 0.012, 0.035),
        vec3<f32>(0.045, 0.018, 0.030),
    );
    let normal = normalize(in.normal);
    let to_eye = towards_eye(in.world);

    // Brush marks run along the limbs and break up the edge of the light.
    let round = in.limb.x * 6.2832;
    let on = vec3<f32>(cos(round) * 0.09, in.limb.y, sin(round) * 0.09);
    let fine = noise(on * vec3<f32>(70.0, 13.0, 70.0));
    let broad = noise(on * vec3<f32>(26.0, 6.0, 26.0) + 7.0);
    let from_room = sunlight(room_shadow, in.world + normal * 0.03);
    let from_figure = sunlight(figure_shadow, in.world + normal * 0.02);
    let facing_sun = dot(normal, u.to_sun.xyz) + (fine - 0.5) * 0.35 + (broad - 0.5) * 0.35;
    let form = smoothstep(0.05, 0.95, facing_sun);
    let sun = min(from_room, from_figure);

    let slot = min(in.slot, 7u);
    // A dark contour, like the ones around the painted objects.
    let contour = mix(0.30, 1.0, smoothstep(0.10, 0.40, dot(normal, to_eye)));
    if (u.counts.x > 0u) {
        var light = u.ambient.rgb * (0.85 + 0.25 * normal.y) + u.sun_light.rgb * form * sun;
        for (var k = 0u; k < u.counts.y; k++) {
            let lamp = u.lamps[k];
            let away = lamp.at.xyz - in.world;
            let facing = dot(normal, normalize(away)) + (fine + broad - 1.0) * 0.35;
            light += lamp.strength.rgb * lamp.strength.w * smoothstep(-0.10, 0.95, facing)
                / (dot(away, away) + 0.05);
        }
        let paint = lit[slot] * mix(0.80, 1.20, fine)
            * mix(vec3<f32>(0.86, 1.0, 1.22), vec3<f32>(1.12, 1.0, 0.82), broad);
        let color = through_air(paint * exposed(light) * contour, in.world, in.position.xy);
        return vec4<f32>(color * u.shade.w, 1.0);
    }
    var color = mix(dark[slot], lit[slot], form) * mix(0.82, 1.20, fine);
    // Cooler and warmer strokes side by side, as in the paint around it.
    color *= mix(vec3<f32>(0.86, 1.0, 1.22), vec3<f32>(1.12, 1.0, 0.82), broad);
    color *= mix(u.shade.rgb, vec3<f32>(1.0), sun);
    return vec4<f32>(color * contour * u.shade.w, 1.0);
}

// --- Rain, snow, drips and dust ---------------------------------------------

struct Speck {
    @builtin(position) position: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) @interpolate(flat) paint: vec4<f32>,
    @location(2) @interpolate(flat) kind: u32,
}

fn hidden() -> Speck {
    return Speck(vec4<f32>(2.0, 2.0, 2.0, 1.0), vec2<f32>(0.0), vec4<f32>(0.0), 0u);
}

// Light on something small at `p` that is lit from all sides.
fn light_in_air(p: vec3<f32>) -> vec3<f32> {
    var light = u.ambient.rgb * 1.3 + u.sun_light.rgb * 0.2;
    for (var k = 0u; k < u.counts.y; k++) {
        let away = u.lamps[k].at.xyz - p;
        light += u.lamps[k].strength.rgb * 0.3 / (dot(away, away) + 0.3);
    }
    return light;
}

@vertex
fn vs_speck(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Speck {
    let fall = u.falls[instance / PER_FALL];
    let n = instance % PER_FALL;
    let kind = u32(fall.low.w + 0.5);
    let amount = fall.high.w;
    let time = u.air_high.w;
    let size = fall.high.xyz - fall.low.xyz;
    let id = vec3<f32>(f32(n), f32(instance / PER_FALL) + 0.5, 0.0);
    let r = vec3<f32>(hash(id), hash(id + vec3<f32>(0.0, 0.0, 11.0)), hash(id + vec3<f32>(0.0, 0.0, 23.0)));
    let s = vec2<f32>(hash(id + vec3<f32>(0.0, 0.0, 37.0)), hash(id + vec3<f32>(0.0, 0.0, 51.0)));
    let corner = vec2<f32>(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
    if (kind != 2u && hash(id + vec3<f32>(0.0, 0.0, 67.0)) >= amount) {
        return hidden();
    }

    let forward = -towards_eye(fall.low.xyz + r * size);
    var right = normalize(cross(forward, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
    var up = cross(right, forward);
    var p = fall.low.xyz + r * size;
    var half = vec2<f32>(0.01);
    var color = vec3<f32>(0.0);
    var alpha = 1.0;
    if (kind == 0u) {
        let wind = vec3<f32>(0.07, 1.0, 0.03);
        p.y = fall.high.y - fract(r.y + time * (6.5 + 2.0 * s.x) / size.y) * size.y;
        p += vec3<f32>(wind.x, 0.0, wind.z) * (p.y - fall.low.y);
        up = normalize(wind);
        right = normalize(cross(forward, up) + vec3<f32>(1e-5, 0.0, 0.0));
        half = vec2<f32>(0.008, 0.10 + 0.10 * s.y);
        color = vec3<f32>(0.75, 0.86, 1.0) * exposed(light_in_air(p) * 1.6);
        alpha = 0.55;
    } else if (kind == 1u) {
        p.y = fall.high.y - fract(r.y + time * (0.45 + 0.4 * s.x) / size.y) * size.y;
        let sway = time * (0.5 + s.y) + r.x * 40.0;
        p += vec3<f32>(sin(sway), 0.0, cos(sway * 0.8)) * 0.10;
        half = vec2<f32>(0.013 + 0.017 * s.y * s.y);
        color = vec3<f32>(0.94, 0.97, 1.0) * exposed(light_in_air(p) * 1.8);
        alpha = 0.92;
    } else if (kind == 2u) {
        // One drop at a time, and the ring it leaves where it lands.
        let since = fract(time / 1.7) * 1.7;
        let landed = sqrt(size.y / 4.9);
        p = fall.high.xyz;
        color = vec3<f32>(0.80, 0.90, 1.0) * exposed(light_in_air(fall.low.xyz) * 1.8);
        if (n == 0u) {
            p.y -= 4.9 * since * since;
            half = vec2<f32>(0.009, 0.012 + 0.012 * since * 4.0);
            alpha = 0.9 * amount;
        } else {
            let age = (since - landed) / 0.6;
            p.y = fall.low.y + 0.004;
            right = vec3<f32>(1.0, 0.0, 0.0);
            up = vec3<f32>(0.0, 0.0, 1.0);
            half = vec2<f32>(0.03 + 0.11 * age);
            alpha = 0.8 * amount * (1.0 - age);
            if (age < 0.0 || age > 1.0) {
                return hidden();
            }
        }
        if (n == 0u && since > landed) {
            return hidden();
        }
    } else {
        let slow = vec3<f32>(0.012, 0.007, 0.010) * (s.x + 0.5);
        p = fall.low.xyz + fract(r + slow * time / size * 3.0) * size;
        p += 0.05 * sin(vec3<f32>(0.31, 0.23, 0.27) * time + r.zxy * 40.0);
        let beam = in_sunbeam(p);
        if (beam < 0.02) {
            return hidden();
        }
        half = vec2<f32>(0.006 + 0.006 * s.y);
        color = exposed(u.sun_light.rgb);
        alpha = beam * (0.35 + 0.35 * sin(time * (0.7 + s.x) + r.y * 40.0));
    }
    let world = p + right * corner.x * half.x + up * corner.y * half.y;
    return Speck(u.view_proj * vec4<f32>(world, 1.0), corner, vec4<f32>(color, alpha), kind | (n << 8u));
}

@fragment
fn fs_speck(in: Speck) -> @location(0) vec4<f32> {
    // Around the room there is nothing, and no weather either.
    let behind = textureLoad(room_depth, vec2<i32>(in.position.xy), 0).r;
    let kind = in.kind & 255u;
    let r = length(in.corner);
    var shape = 1.0 - smoothstep(0.55, 1.0, r);
    if (kind == 0u) {
        shape = (1.0 - in.corner.x * in.corner.x) * (1.0 - in.corner.y * in.corner.y);
    } else if (kind == 2u && in.kind >= 256u) {
        shape = smoothstep(0.55, 0.80, r) * (1.0 - smoothstep(0.80, 1.0, r));
    }
    if (behind >= 1.0 || shape <= 0.0) {
        discard;
    }
    return vec4<f32>(in.paint.rgb * u.shade.w, in.paint.a * shape);
}
