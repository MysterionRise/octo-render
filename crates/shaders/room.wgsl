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
    goal: vec4<f32>,           // x and z of the mark on the floor; z: how strong; w: fog
    falls: array<Fall, MAX_FALLS>,
}

// How rain or snow is painted.
struct FallLook {
    colours: array<vec4<f32>, 3>, // w: kind of mark, share, opacity
    form: vec4<f32>,            // half width and length in m, and the motion
}

// How the figure is painted, and the light, the water and the weather.
struct Look {
    paint: array<vec4<f32>, 10>, // w: the pattern on it, plus 8 times its accent
    accents: array<vec4<f32>, 4>,
    ink: vec4<f32>,             // w: width of the outline in pixels
    shade: vec4<f32>,           // the side away from the light; w: how far
    dab: vec4<f32>,             // length and width in metres, lean, dark edge
    vary: vec4<f32>,            // share and strength of accents, brightness, colour
    more: vec4<f32>,            // 0 for plain paint, contour, mist, 1 for facets
    crisp: vec4<f32>,           // x: how sharp the edge of the shaded side is
    strokes: vec4<f32>,         // of light: kind, two sizes, difference
    lie: vec4<f32>,             // which way they lie: kind, angle, spread
    dark: vec4<f32>,            // what shadows turn to; w: how far
    bright: vec4<f32>,          // and what bright light turns to
    glow: vec4<f32>,            // colour of haze; w: how much of it
    fog: array<vec4<f32>, 2>,
    halo: vec4<f32>,            // rings around lamps: strength, distance, dashes
    water: array<vec4<f32>, 3>, // mirrored, deep, trough; w: strength, size, speed
    rain: FallLook,
    snow: FallLook,
}

const DABS: f32 = 1.0;
const PIECES: f32 = 2.0;
const PLANES: f32 = 3.0;
const WEIGHT: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var painting: texture_2d<f32>;
@group(0) @binding(2) var room_depth: texture_2d<f32>;
@group(0) @binding(3) var shadowed: texture_2d<f32>;
@group(0) @binding(4) var figure_shadow: texture_depth_2d;
@group(0) @binding(5) var room_shadow: texture_depth_2d;
@group(0) @binding(6) var shadow_sampler: sampler_comparison;
@group(0) @binding(7) var light_layers: texture_2d_array<u32>;
@group(0) @binding(8) var whole_shadow: texture_depth_2d;
@group(0) @binding(9) var<uniform> look: Look;
// Per pixel: object, which way it faces, whether it is water.
@group(0) @binding(10) var surfaces: texture_2d<u32>;

// How bright paint gets under this much light. Bright light is held back, so
// that sunlit paint keeps its colour.
fn exposed(light: vec3<f32>) -> vec3<f32> {
    let l = light * 2.2;
    let brightness = dot(l, WEIGHT);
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

struct RoomLight {
    now: vec3<f32>,     // without what the figure keeps from it
    empty: vec3<f32>,   // as if there were no figure
}

// All light on the paint at `world`.
fn room_light(pixel: vec2<i32>, world: vec3<f32>) -> RoomLight {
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
    var empty = vec3<f32>(0.0);
    for (var i = 0u; i < u.counts.x; i++) {
        var light = vec3<f32>(textureLoad(light_layers, pixel, i, 0).rgb) * u.weights[i].rgb;
        empty += light;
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
    let feet = 1.0 - 0.4 * u.feet.w * (1.0 - smoothstep(0.10, 0.50, near));
    return RoomLight(sum * feet, empty);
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

// --- Painted light ----------------------------------------------------------

fn level_of(color: vec3<f32>) -> f32 {
    return dot(color, WEIGHT);
}

// `tint` made as bright as `level`.
fn tinted(tint: vec3<f32>, level: f32) -> vec3<f32> {
    return tint * level / max(level_of(tint), 0.02);
}

// Paint in this light, the way the painter mixes light and shadow. `much` is
// how far that goes: people keep more of their own colours than rooms.
fn toned(paint: vec3<f32>, light: vec3<f32>, much: f32) -> vec3<f32> {
    var e = exposed(light);
    var v = max(level_of(e), 1e-4);
    if (look.strokes.x == PIECES) {
        // Flat pieces, one step of brightness apart, that keep some of the
        // colour of the light.
        let t = log2(v) / look.strokes.y;
        let q = exp2((floor(t) + smoothstep(0.44, 0.56, fract(t)) - 0.05) * look.strokes.y);
        e = mix(vec3<f32>(q), e * q / v, 0.6);
        v = q;
    }
    var color = paint * e;
    let level = level_of(color);
    color = mix(color, tinted(look.dark.rgb, level * 1.1),
        much * look.dark.w * (1.0 - smoothstep(0.10, 0.70, v)));
    return mix(color, tinted(look.bright.rgb, level), much * look.bright.w * smoothstep(0.7, 1.7, v));
}

// A stroke or plane of light on the backdrop.
struct Stroke {
    at: vec2<f32>,   // the pixel that it takes its light from
    id: vec3<f32>,
    cover: f32,      // 1 inside, 0 past its edge
    across: f32,     // from one side to the other, 0 to 1
}

// Which way strokes lie around `position`.
fn lying(position: vec2<f32>) -> f32 {
    if (look.lie.x < 0.5) {
        return look.lie.y;
    }
    // Swirls, and near a lamp what goes around it or away from it.
    let size = vec2<f32>(textureDimensions(painting));
    let swirl = noise(vec3<f32>(position / size.y * 5.0, 3.0)) * 9.0;
    var way = vec2<f32>(cos(swirl), sin(swirl)) * 0.35;
    for (var k = 0u; k < u.counts.y; k++) {
        let lamp = u.lamps[k];
        let p = u.view_proj * vec4<f32>(lamp.at.xyz, 1.0);
        let at = (vec2<f32>(p.x, -p.y) / p.w * 0.5 + 0.5) * size;
        let off = (position - at) / size.y;
        let far = length(off);
        let share = smoothstep(0.02, 0.10, level_of(lamp.strength.rgb))
            * (1.0 - smoothstep(0.10, 0.42, far)) / max(far, 1e-3);
        way += select(vec2<f32>(-off.y, off.x), off, look.lie.x > 1.5) * share;
    }
    return atan2(way.y, way.x);
}

fn dab_at(position: vec2<f32>) -> Stroke {
    let size = look.strokes.yz;
    let cell = size.x * 0.8;
    let p = position / cell;
    let angle = lying(position);
    var best = Stroke(position, vec3<f32>(0.0), 0.0, 0.5);
    var top = -1.0;
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            let c = floor(p) + vec2<f32>(f32(i), f32(j));
            for (var k = 0; k < 4; k++) {
                let id = vec3<f32>(c, f32(k) * 17.0 + 3.0);
                let height = hash(id);
                if (height <= top) {
                    continue;
                }
                let r = vec3<f32>(hash(id + 5.1), hash(id + 9.7), hash(id + 13.3));
                let at = (c + 0.5 + (r.xy - 0.5) * 0.9) * cell;
                let lean = angle + (r.z - 0.5) * 2.0 * look.lie.z;
                let d = position - at;
                let q = vec2<f32>(d.x * cos(lean) + d.y * sin(lean), d.y * cos(lean) - d.x * sin(lean))
                    / (0.5 * size);
                let far = q.x * q.x * q.x * q.x + q.y * q.y;
                if (far < 1.0) {
                    top = height;
                    best = Stroke(at, id, 1.0 - smoothstep(select(0.55, 0.0, look.lie.x > 1.5), 1.0, far), q.y * 0.5 + 0.5);
                }
            }
        }
    }
    return best;
}

fn plane_at(position: vec2<f32>) -> Stroke {
    let cell = look.strokes.y;
    let p = position / cell;
    var best = Stroke(position, vec3<f32>(0.0), 1.0, 0.5);
    var near = 9.0;
    var next = 9.0;
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            let c = floor(p) + vec2<f32>(f32(i), f32(j));
            let id = vec3<f32>(c, 71.0);
            let middle = c + 0.5 + (vec2<f32>(hash(id), hash(id + 5.1)) - 0.5) * 0.95;
            let d = p - middle;
            let far = dot(d, d);
            if (far < near) {
                next = near;
                near = far;
                let way = hash(id + 9.7) * 6.2832;
                best = Stroke(middle * cell, id, 1.0, clamp(dot(d, vec2<f32>(cos(way), sin(way))) + 0.5, 0.0, 1.0));
            } else {
                next = min(next, far);
            }
        }
    }
    // Close to the edge between two planes.
    best.cover = smoothstep(0.0, 1.6 / cell, sqrt(next) - sqrt(near));
    return best;
}

// How much lighter or darker a plane is here than what it lies on.
fn plane_tone(plane: Stroke) -> f32 {
    let step = 1.0 + look.strokes.w * 2.0 * (hash(plane.id + 31.0) - 0.5);
    return step * mix(1.0 - 0.7 * look.strokes.w, 1.0 + 0.7 * look.strokes.w, plane.across)
        * mix(0.80, 1.0, plane.cover);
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

// Rings of dashes around a lamp, that turn slowly. `off` leads from the lamp to
// the line of sight, `far` metres away; that goes the `way` to the eye.
fn halo(off: vec3<f32>, way: vec3<f32>, far: f32, lamp: u32) -> f32 {
    if (look.halo.x <= 0.0) {
        return 1.0;
    }
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), way) + vec3<f32>(1e-5, 0.0, 0.0));
    let up = cross(way, right);
    let ring = far / look.halo.y;
    let row = floor(ring);
    let dashes = 3.0 + round(look.halo.z * row);
    let turn = atan2(dot(off, up), dot(off, right)) / 6.2832;
    let r = hash(vec3<f32>(row, f32(lamp), 5.0));
    let speed = (r - 0.5) * 0.12;
    // Each dash trails outwards a little, like a stroke of the brush.
    let a = fract((turn + r + speed * u.air_high.w) * dashes + 0.35 * fract(ring));
    let f = fract(ring);
    let dash = smoothstep(0.08, 0.22, f) * (1.0 - smoothstep(0.62, 0.80, f))
        * smoothstep(0.04, 0.14, a) * (1.0 - smoothstep(0.66, 0.80, a));
    let strength = look.halo.x * (1.0 - smoothstep(0.9, 1.7, far));
    return mix(1.0, 0.45 + 2.6 * dash, strength);
}

// Fog as thick as `much` over `color`, in this light. A stroke of it is a
// little thicker or thinner than the next.
fn under_fog(color: vec3<f32>, light: vec3<f32>, pixel: vec2<f32>, much: f32) -> vec3<f32> {
    var share = much;
    var tone = 1.0;
    var blend = 0.5; // of its two colours
    if (look.strokes.x == PIECES) {
        // Banks of fog cut out of paper, one on top of the other.
        let t = share * 4.0;
        let bank = floor(t) + smoothstep(0.44, 0.56, fract(t));
        share = bank / 4.0;
        blend = clamp((bank - 1.0) / 2.0, 0.0, 1.0);
    } else if (look.strokes.x == PLANES) {
        // Panes of it, some clear and some dull.
        let pane = plane_at(pixel);
        share *= 0.35 + 0.85 * hash(pane.id + 71.0);
        blend = step(0.55, hash(pane.id + 97.0));
        tone = 0.80 + 0.40 * pane.across;
    } else if (look.strokes.x == DABS) {
        let dab = dab_at(pixel);
        share *= 0.72 + 0.36 * hash(dab.id + 71.0);
        // Patches of one colour and the other, with strays in between.
        let region = noise(vec3<f32>(pixel / 210.0, 6.0));
        blend = smoothstep(0.25, 0.75, mix(region, hash(dab.id + 97.0), 0.35));
        tone = 1.0 + look.strokes.w * 0.6 * (hash(dab.id + 83.0) - 0.5);
    }
    // Painted fog keeps more of its own colour in the light of a lamp.
    let plain = vec3<f32>(dot(light, WEIGHT));
    let lit = mix(light, plain, select(0.0, 0.6, look.strokes.x > 0.5));
    let paint = mix(look.fog[0].rgb, look.fog[1].rgb, blend) * tone;
    return mix(color, paint * exposed(lit), clamp(share, 0.0, 0.96));
}

// `color` at `world` behind the fog, which lies on the ground in banks.
fn through_fog(color: vec3<f32>, world: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
    let fog = u.goal.w;
    if (fog <= 0.0) {
        return color;
    }
    let middle = (u.air_low.xyz + u.air_high.xyz) * 0.5;
    let reach = max(distance(u.air_low.xz, u.air_high.xz) * 0.5, 1.0);
    let far = clamp(dot(world - middle, u.forward.xyz) / reach, -1.0, 1.0);
    let up = max(world.y - u.air_low.y, -0.8);
    let drift = vec3<f32>(0.10, 0.02, 0.06) * u.air_high.w;
    let banks = 0.65 * noise(world * vec3<f32>(0.5, 0.8, 0.5) + drift)
        + 0.35 * noise(world * 1.3 - drift * 1.6);
    let thick = fog * 1.35 * exp(-up / 1.9) * smoothstep(0.15, 0.85, banks) * (1.0 + 0.8 * far)
        + fog * 0.28 * (1.0 + far);
    let light = light_in_air(world + towards_eye(world) * 0.6);
    return under_fog(color, light, pixel, 1.0 - exp(-thick));
}

// The fog around the place, where there is nothing else to see.
fn fog_beyond(color: vec3<f32>, position: vec2<f32>) -> vec3<f32> {
    let fog = u.goal.w;
    if (fog <= 0.0) {
        return color;
    }
    var at = position;
    if (look.strokes.x == DABS) {
        at = dab_at(position).at;
    }
    let size = vec2<f32>(textureDimensions(painting));
    let p = at / size - 0.5;
    // Wisps lie across the picture, a little askew.
    let q = vec2<f32>(p.x * 5.0 + p.y * 2.0, p.y * 9.0 - p.x * 1.6);
    let drift = vec3<f32>(0.05, 0.01, 0.03) * u.air_high.w;
    let cloud = 0.55 * noise(vec3<f32>(q, 4.0) + drift)
        + 0.30 * noise(vec3<f32>(q * 2.3, 8.0) + drift * 1.7)
        + 0.15 * noise(vec3<f32>(q * 5.1, 2.0) + drift * 2.3);
    let edge = length(p * vec2<f32>(1.9, 1.9)) + (cloud - 0.5) * 0.5;
    var much = fog * 0.80 * (1.0 - smoothstep(0.20, 1.05, edge));
    if (look.strokes.x == PIECES) {
        // Thin fog would leave no more than a scrap of paper.
        much *= smoothstep(0.25, 0.40, fog);
    }
    let light = u.ambient.rgb * 0.75 + u.sun_light.rgb * 0.06;
    return under_fog(color, light, position, much);
}

// `color` at `world` as seen through the air in front of it.
fn through_air(color: vec3<f32>, world: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
    return through_haze(through_fog(color, world, pixel), world, pixel);
}

fn through_haze(color: vec3<f32>, world: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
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
        let close = sqrt(max(dot(to_lamp, to_lamp) - middle * middle, 0.0));
        let gap = sqrt(close * close + 0.02);
        let sum = (atan((end - middle) / gap) - atan((start - middle) / gap)) / gap;
        glow += lamp.strength.rgb * sum * 0.02 * halo(world + way * middle - lamp.at.xyz, way, close, k);
    }
    var share = 1.0 - exp(-glow * haze * look.glow.w * look.glow.rgb);
    if (look.strokes.x == PIECES) {
        // A few flat shapes, one inside the other.
        let most = max(max(share.r, share.g), max(share.b, 1e-4));
        let t = most / 0.13;
        share *= (floor(t) + smoothstep(0.42, 0.58, fract(t))) * 0.13 / most;
    }
    return color + max(1.0 - color, vec3<f32>(0.0)) * share;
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

fn world_at(position: vec2<f32>, depth: f32) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(painting));
    let ndc = vec2<f32>(position.x / size.x * 2.0 - 1.0, 1.0 - position.y / size.y * 2.0);
    let p = u.inverse_view_proj * vec4<f32>(ndc, depth, 1.0);
    return p.xyz / p.w;
}

// How hard it drips and rains, from 0 to 1.
fn wetness() -> f32 {
    var most = 0.0;
    for (var i = 0u; i < MAX_FALLS; i++) {
        let kind = u.falls[i].low.w;
        most = max(most, select(0.0, u.falls[i].high.w, kind == 0.0 || kind == 2.0));
    }
    return most;
}

// Water with rings where drops fall, and strokes of what it mirrors that come
// and go.
fn rippling(color: vec3<f32>, world: vec3<f32>, position: vec2<f32>, light: vec3<f32>) -> vec3<f32> {
    let strength = look.water[0].w;
    let time = u.air_high.w * look.water[2].w;
    let p = world.xz / look.water[1].w;
    // Dabs break the rings up into dashes.
    let dashed = look.strokes.x == DABS;
    var rings = 0.0;
    var troughs = 0.0;
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            let c = floor(p) + vec2<f32>(f32(i), f32(j));
            let life = time * 0.35 + hash(vec3<f32>(c, 7.0));
            let age = fract(life);
            let drop = vec3<f32>(c, floor(life) % 64.0);
            let at = c + 0.5 + 0.8 * (vec2<f32>(hash(drop + 11.0), hash(drop + 23.0)) - 0.5);
            let off = p - at;
            let far = length(off);
            let turn = fract(atan2(off.y, off.x) / 6.2832 * 6.0 + hash(drop + 37.0));
            let whole = select(1.0, smoothstep(0.0, 0.08, turn) * (1.0 - smoothstep(0.66, 0.74, turn)), dashed);
            if (hash(drop + 51.0) > 0.65) {
                continue;
            }
            let width = 0.014 + 0.032 * (1.0 - age * age);
            let lasting = smoothstep(0.03, 0.08, age) * (1.0 - smoothstep(0.80, 0.95, age));
            for (var k = 0; k < 2; k++) {
                let radius = age * (0.95 - 0.45 * f32(k));
                let ring = abs(far - radius);
                rings = max(rings, whole * lasting * (1.0 - smoothstep(width * 0.6, width, ring)));
                let trough = abs(far - radius - 1.9 * width);
                troughs = max(troughs, whole * lasting * (1.0 - smoothstep(width * 0.5, width * 0.9, trough)));
            }
        }
    }
    let drops = smoothstep(0.0, 0.2, wetness());
    // Glints in rows across the picture.
    let q = position * 1080.0 / f32(textureDimensions(painting).y) / vec2<f32>(44.0, 6.5);
    let row = floor(q.y);
    let start = hash(vec3<f32>(row, 3.0, 5.0));
    let x = q.x + start * 7.0 + (start - 0.5) * time * 0.3;
    let glint = vec3<f32>(floor(x), row, 13.0);
    let phase = time * 0.35 + hash(glint);
    let r = hash(glint + floor(phase) % 32.0 + 1.0);
    let size = sin(3.1416 * fract(phase));
    let d = vec2<f32>(fract(x) - 0.5, fract(q.y) - 0.5) * 2.0;
    let inside = 1.0 - d.x * d.x - d.y * d.y / max(size * size, 0.01);
    let mirrored = step(r, 0.32) * smoothstep(0.0, 0.25, inside);
    let deep = step(0.70, r) * smoothstep(0.0, 0.25, inside);

    let level = clamp(level_of(exposed(light)), 0.10, 1.3);
    let bristles = 0.85 + 0.3 * noise(vec3<f32>(position.x * 0.06, position.y * 0.9, 2.0));
    var out = mix(color, look.water[1].rgb * level * bristles, 0.65 * strength);
    out = mix(out, look.water[2].rgb * level, strength * 0.7 * max(drops * troughs, deep * 0.6));
    let pale = look.water[0].rgb * max(level * 1.1, 0.22) * bristles;
    return mix(out, pale, strength * max(mirrored * 0.75, rings * drops));
}

// The painting in the light of the room, both by the same painter.
fn repainted(position: vec2<f32>, depth: f32) -> vec3<f32> {
    let pixel = vec2<i32>(position);
    var paint = textureLoad(painting, pixel, 0).rgb;
    let world = world_at(position, depth);
    let surface = textureLoad(surfaces, pixel, 0).rgb;
    var stroke = Stroke(position, vec3<f32>(0.0), 0.0, 0.5);
    if (look.strokes.x == DABS) {
        stroke = dab_at(position);
    } else if (look.strokes.x == PLANES) {
        stroke = plane_at(position);
    } else {
        // Scissors do not cut quite straight.
        let q = position / 24.0;
        let off = vec2<f32>(noise(vec3<f32>(q, 1.0)), noise(vec3<f32>(q, 9.0))) - 0.5;
        stroke = Stroke(position + off * 14.0, vec3<f32>(0.0), 1.0, 0.5);
    }
    // Strokes end where the surface does.
    let limit = vec2<i32>(textureDimensions(painting)) - 1;
    let there = clamp(vec2<i32>(stroke.at), vec2<i32>(0), limit);
    let there_depth = textureLoad(room_depth, there, 0).r;
    let same = there_depth < 1.0 && all(textureLoad(surfaces, there, 0).rgb == surface);
    let at = vec2<f32>(there) + 0.5;
    var from_world = world;
    var air = position;
    var light: vec3<f32>;
    if (look.strokes.x == PLANES) {
        let here = room_light(pixel, world);
        light = here.now;
        if (same) {
            // The figure's shadow keeps its shape across the planes.
            let plane = room_light(there, world_at(at, there_depth)).empty;
            light = mix(light, plane * (here.now + 1e-5) / (here.empty + 1e-5), 0.65);
        }
        paint *= plane_tone(stroke);
    } else {
        if (same) {
            from_world = world_at(at, there_depth);
            light = room_light(there, from_world).now;
            air = at;
        }
        if (!same || stroke.cover < 1.0) {
            light = mix(room_light(pixel, world).now, light, select(0.0, stroke.cover, same));
        }
        if (look.strokes.x == DABS) {
            // Warm and cool, light and dark strokes side by side.
            let r = vec3<f32>(hash(stroke.id + 31.0), hash(stroke.id + 47.0), hash(stroke.id + 59.0)) - 0.5;
            let much = look.strokes.w * stroke.cover;
            paint *= 1.0 + much * r.x + much * 0.7 * vec3<f32>(r.y, 0.25 * r.z, -r.y);
        }
    }
    var color = toned(paint, light, 1.0);
    if (surface.z > 0u) {
        color = rippling(color, world, position, light);
    }
    return through_air(color, from_world, air);
}

// The painting at a pixel, in the light of the room.
fn painted_room(position: vec2<f32>) -> vec3<f32> {
    let pixel = vec2<i32>(position);
    var color = textureLoad(painting, pixel, 0).rgb;
    let depth = textureLoad(room_depth, pixel, 0).r;
    let shade = textureLoad(shadowed, pixel, 0);
    if (depth < 1.0 && u.counts.x > 0u && look.strokes.x > 0.5) {
        return repainted(position, depth);
    }
    let world = world_at(position, depth);
    if (depth < 1.0 && u.counts.x > 0u) {
        color *= exposed(room_light(pixel, world).now);
    } else if (depth < 1.0 && shade.a > 0.5) {
        // Only paint that is in the sun can lose it to the figure.
        let blocked = 1.0 - sunlight(figure_shadow, world + u.to_sun.xyz * 0.01);
        color = mix(color, shade.rgb, blocked);
    }
    if (depth >= 1.0) {
        return fog_beyond(color, position);
    }
    return through_air(color, world, position);
}

// The mark where the figure is going: one of the painter's own, on the floor.
fn with_goal(color: vec3<f32>, position: vec2<f32>, depth: f32) -> vec3<f32> {
    if (u.goal.z <= 0.0 || depth >= 1.0) {
        return color;
    }
    let world = world_at(position, depth);
    let radius = 0.17 * (0.6 + 0.4 * u.goal.z);
    let q = (world.xz - u.goal.xy) / radius;
    if (abs(world.y - u.feet.y) > 0.03 || dot(q, q) > 2.0) {
        return color;
    }
    let pixel = distance(world, world_at(position + vec2<f32>(1.0, 0.0), depth)) / radius;
    let kind = look.snow.colours[0].w;
    if (kind < 0.5) {
        let ring = abs(length(q) - 0.8) - 0.13;
        return mix(color, vec3<f32>(0.85, 0.80, 0.66), u.goal.z * smoothstep(pixel, -pixel, ring));
    }
    let mark = drawn(vec4<f32>(kind, 0.37, 0.0, 1.0), q, pixel);
    var under = color;
    if (look.ink.w > 0.0) {
        // An outline, like that of the figure.
        let wider = drawn(vec4<f32>(kind, 0.37, 0.0, 1.0), q * 0.80, pixel);
        under = mix(color, look.ink.rgb, u.goal.z * wider.x);
    }
    return mix(under, look.accents[0].rgb * mark.y, u.goal.z * mark.x);
}

@fragment
fn fs_backdrop(@builtin(position) position: vec4<f32>) -> Backdrop {
    let depth = textureLoad(room_depth, vec2<i32>(position.xy), 0).r;
    let color = with_goal(painted_room(position.xy), position.xy, depth);
    return Backdrop(vec4<f32>(color * u.shade.w, 1.0), depth);
}

// --- Figure -----------------------------------------------------------------

struct FigureVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) limb: vec2<f32>, // around it, from 0 to 1, and metres along it
    @location(3) @interpolate(flat) slot: u32,
    @location(4) @interpolate(flat) place: vec4<f32>, // limb, facet, -, radius
    @location(5) @interpolate(flat) axis: vec3<f32>,  // direction of the limb
    @location(6) round: vec3<f32>, // outwards from the limb
    @location(7) across: f32,      // from a corner of the facet to the other side
}

struct FigureInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) texcoord: vec2<f32>,
    @location(3) place: vec4<f32>,
    @location(4) axis: vec3<f32>,
    @location(5) round: vec3<f32>,
}

fn placed(in: FigureInput) -> FigureVertex {
    let world = u.model * vec4<f32>(in.position, 1.0);
    var out: FigureVertex;
    out.position = u.view_proj * world;
    out.world = world.xyz;
    out.normal = (u.model * vec4<f32>(in.normal, 0.0)).xyz;
    out.limb = vec2<f32>(fract(in.texcoord.x) * 2.0, in.texcoord.y);
    out.slot = u32(in.texcoord.x);
    out.place = in.place;
    out.axis = (u.model * vec4<f32>(in.axis, 0.0)).xyz;
    out.round = (u.model * vec4<f32>(in.round, 0.0)).xyz;
    out.across = in.place.z;
    return out;
}

@vertex
fn vs_figure(in: FigureInput) -> FigureVertex {
    return placed(in);
}

// Paint in the light that falls on it from the side of `normal`.
fn in_light(paint: vec3<f32>, world: vec3<f32>, normal: vec3<f32>, sun: f32) -> vec3<f32> {
    let form = smoothstep(0.0, 0.9, dot(normal, u.to_sun.xyz));
    if (u.counts.x == 0u) {
        let shaded = mix(vec3<f32>(0.32, 0.28, 0.38), vec3<f32>(1.0), form);
        return paint * shaded * mix(u.shade.rgb, vec3<f32>(1.0), sun);
    }
    var light = u.ambient.rgb * (0.85 + 0.25 * normal.y) + u.sun_light.rgb * form * sun;
    for (var k = 0u; k < u.counts.y; k++) {
        let lamp = u.lamps[k];
        let away = lamp.at.xyz - world;
        light += lamp.strength.rgb * lamp.strength.w
            * smoothstep(-0.10, 0.95, dot(normal, normalize(away))) / (dot(away, away) + 0.05);
    }
    return toned(paint, light, 0.15);
}

// The pattern on a piece of clothing: 1 where it is.
fn patterned(kind: u32, limb: vec2<f32>, place: vec4<f32>) -> f32 {
    let turn = 6.2832 * place.w;
    let facets = look.more.w > 0.5;
    if (kind == 1u) {
        return step(fract(limb.y / 0.062), 0.42);
    } else if (kind == 2u) {
        // Facets are checks by themselves.
        let columns = max(2.0, 2.0 * round(turn / 0.16));
        let odd = floor(limb.x * columns) + floor(limb.y / 0.08);
        return fract(select(odd, place.y, facets) * 0.5) * 2.0;
    } else if (kind == 5u) {
        // The front is a quarter around.
        return step(0.0, cos(6.2832 * limb.x));
    } else if (kind == 6u) {
        return step(abs(fract(limb.x) - 0.25), 0.045);
    } else if (kind == 7u) {
        let columns = max(2.0, round(turn / 0.15));
        let across = limb.x * columns;
        let along = limb.y / 0.17;
        return fract((floor(across + along) + floor(across - along)) * 0.5) * 2.0;
    } else if (kind == 3u) {
        let columns = max(3.0, round(turn / 0.105));
        let row = limb.y / 0.095;
        let at = vec2<f32>(limb.x * columns + 0.5 * fract(floor(row) * 0.5) * 2.0, row);
        let off = (fract(at) - 0.5) * vec2<f32>(turn / columns, 0.095);
        return step(length(off), 0.029);
    }
    let columns = max(3.0, round(turn / 0.07));
    return step(fract(limb.x * columns), 0.4);
}

// The figure in dabs of paint or flat facets, which stay in their places on
// the limbs when it moves. `limb` is as in FigureVertex.
fn marked(in: FigureVertex, limb: vec2<f32>, sun: f32) -> vec3<f32> {
    let slot = min(in.slot, 9u);
    let skin = slot == 0u || slot == 9u;
    let cloth = look.paint[slot];
    var paint = cloth.rgb;
    var normal = normalize(in.normal);
    // What sets this dab or facet apart, and how close to its edge this is.
    var id = vec3<f32>(in.place.x, in.place.y, 5.0);
    var centre = limb;
    var edge = 0.0;
    var bristles = 0.0;
    if (look.dab.x > 0.0) {
        // Dabs lie on a grid around the limb, each a little out of place. The
        // uppermost one that covers this point shows.
        let turn = 6.2832 * in.place.w;
        // Finer ones on thin limbs and on the face.
        let dab = look.dab.xy * clamp(in.place.w / 0.13, 0.5, 1.0) * select(1.0, 0.7, skin);
        let columns = max(3.0, round(turn / (dab.y * 0.75)));
        let cell = vec2<f32>(turn / columns, dab.x * 0.55);
        let p = vec2<f32>(limb.x * columns, limb.y / cell.y);
        var top = -1.0;
        for (var i = -2; i <= 2; i++) {
            for (var j = -2; j <= 2; j++) {
                let c = floor(p) + vec2<f32>(f32(i), f32(j));
                let here = vec3<f32>(c.x - columns * floor(c.x / columns), c.y, in.place.x * 7.0);
                let height = hash(here + 3.7);
                if (height <= top) {
                    continue;
                }
                let r = vec4<f32>(hash(here), hash(here + 11.3), hash(here + 23.1), hash(here + 37.9));
                let middle = c + 0.5 + (r.xy - 0.5) * 0.9;
                let d = (p - middle) * cell;
                let lean = (r.z - 0.5) * 2.0 * look.dab.z;
                let along = d.y * cos(lean) + d.x * sin(lean);
                let beside = d.x * cos(lean) - d.y * sin(lean);
                let size = dab * 0.5 * (0.75 + 0.5 * r.w);
                let q = vec2<f32>(along, beside) / size;
                let far = q.x * q.x * q.x * q.x + q.y * q.y;
                if (far < 1.0) {
                    top = height;
                    id = here + 51.0;
                    centre = vec2<f32>(middle.x / columns, middle.y * cell.y);
                    edge = far;
                    bristles = noise(vec3<f32>(beside * 330.0, along * 16.0, height * 90.0)) - 0.5;
                }
            }
        }
        // All of a dab has the light of its middle.
        let away = (centre.x - limb.x) * 6.2832;
        let axis = in.axis;
        normal = normal * cos(away) - cross(axis, normal) * sin(away)
            + axis * dot(axis, normal) * (1.0 - cos(away));
    }
    let r = vec4<f32>(hash(id), hash(id + 13.7), hash(id + 29.3), hash(id + 43.9));
    let code = u32(cloth.w + 0.5);
    if (code > 0u) {
        paint = mix(paint, look.accents[code / 8u].rgb, patterned(code % 8u, limb, in.place));
    }
    // The painter's own light comes from the upper left, over the shoulder.
    let to_eye = towards_eye(in.world);
    let left = normalize(cross(to_eye, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
    let key = normalize(to_eye * 0.55 + left * 0.75 + vec3<f32>(0.0, 0.55, 0.0));
    let half = mix(0.5, 0.05, look.crisp.x);
    let turned_away = 1.0 - smoothstep(0.25 - half, 0.25 + half, dot(normal, key));
    paint = mix(paint, paint * look.shade.rgb * 1.6, look.shade.w * turned_away);
    if (r.x < look.vary.x * select(1.0, 0.35, skin)) {
        let pure = look.accents[u32(r.y * 3.999)].rgb;
        let weight = vec3<f32>(0.2126, 0.7152, 0.0722);
        let level = clamp((dot(paint, weight) + 0.01) / (dot(pure, weight) + 0.01), 0.25, 1.8);
        paint = mix(paint, pure * level, look.vary.y);
    }
    paint *= 1.0 + look.vary.z * 2.0 * (r.z - 0.5);
    paint += look.vary.w * (r.yzw - 0.5) * dot(paint, vec3<f32>(0.34));
    if (look.more.w > 0.5) {
        // Each facet goes from dark to light, with a line along some.
        paint *= mix(0.80, 1.16, select(in.across, 1.0 - in.across, r.w < 0.5));
        let line = 1.0 - smoothstep(0.0, 1.4, (1.0 - in.across) / max(fwidth(in.across), 1e-4));
        paint = mix(paint, look.ink.rgb, line * step(r.y, 0.55) * 0.8);
    }
    // Bristles leave streaks, and paint piles up at the edge.
    paint *= (1.0 + 0.45 * bristles) * (1.0 - look.dab.w * smoothstep(0.35, 1.0, edge));
    return in_light(max(paint, vec3<f32>(0.0)), in.world, normalize(normal), sun);
}

// The far side of the figure, pushed outwards by the width of a line.
@vertex
fn vs_outline(in: FigureInput) -> FigureVertex {
    var out = placed(in);
    let size = vec2<f32>(textureDimensions(painting));
    let aside = (u.view_proj * vec4<f32>(out.round, 0.0)).xy * size;
    // Lines swell and thin like those of a brush, and are thin on thin things.
    let swell = noise(vec3<f32>(in.position.xy * 9.0, in.place.x));
    let width = look.ink.w * mix(0.55, 1.45, swell) * clamp(in.place.w / 0.045, 0.3, 1.0);
    let push = aside / max(length(aside), 1e-6) * width * 2.0 / size * out.position.w;
    // Around the soles it would disappear into the floor.
    let low = 1.0 - smoothstep(0.05, 0.12, out.world.y - u.feet.y);
    let closer = u.view_proj * vec4<f32>(out.world + towards_eye(out.world) * 0.035 * low, 1.0);
    out.position.z = closer.z / closer.w * out.position.w;
    out.position = vec4<f32>(out.position.xy + push, out.position.zw);
    return out;
}

@fragment
fn fs_outline(in: FigureVertex) -> @location(0) vec4<f32> {
    let color = in_light(look.ink.rgb, in.world, towards_eye(in.world), 1.0);
    return vec4<f32>(through_air(color, in.world, in.position.xy) * u.shade.w, 1.0);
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
    if (look.more.x > 0.5) {
        let sun = min(
            sunlight(room_shadow, in.world + normal * 0.03),
            sunlight(figure_shadow, in.world + normal * 0.02),
        );
        // Four looks at every pixel, or the edges of the dabs would crawl.
        var dx = dpdx(in.limb);
        var dy = dpdy(in.limb);
        dx.x -= round(dx.x);
        dy.x -= round(dy.x);
        var color = marked(in, in.limb + 0.125 * dx + 0.375 * dy, sun);
        color += marked(in, in.limb - 0.125 * dx - 0.375 * dy, sun);
        color += marked(in, in.limb + 0.375 * dx - 0.125 * dy, sun);
        color += marked(in, in.limb - 0.375 * dx + 0.125 * dy, sun);
        let facing = dot(normalize(in.round), to_eye);
        color *= 0.25 * mix(1.0 - look.more.y, 1.0, smoothstep(0.05, 0.40, facing));
        if (look.strokes.x == PLANES && u.counts.x > 0u) {
            // The planes of the room go on through the figure.
            color *= plane_tone(plane_at(in.position.xy));
        }
        color = through_air(color, in.world, in.position.xy);
        if (look.more.z > 0.0) {
            // The figure dissolves into what is behind it, most at its edges.
            let gone = look.more.z + 0.55 * (1.0 - smoothstep(0.0, 0.55, facing));
            color = mix(color, painted_room(in.position.xy), min(gone, 0.9));
        }
        return vec4<f32>(color * u.shade.w, 1.0);
    }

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

    // The eyes are as dark as the hair.
    var slot = select(in.slot, 4u, in.slot == 8u);
    slot = select(slot, 0u, in.slot == 9u);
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
    // How it is painted: kind of mark, a number of its own, how far it bends,
    // and its length relative to its width.
    @location(3) @interpolate(flat) mark: vec4<f32>,
}

fn hidden() -> Speck {
    return Speck(vec4<f32>(2.0, 2.0, 2.0, 1.0), vec2<f32>(0.0), vec4<f32>(0.0), 0u, vec4<f32>(0.0));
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

// What the wind carries out of the box on one side comes in on the other, so it
// never rains or snows through a wall.
fn kept_in(p: vec3<f32>, low: vec3<f32>, size: vec3<f32>) -> vec3<f32> {
    let at = fract((p.xz - low.xz) / max(size.xz, vec2<f32>(1e-3))) * size.xz;
    return vec3<f32>(low.x + at.x, p.y, low.z + at.y);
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
    // The painter's own marks, if there are light and a look to go by.
    let own = look.rain.colours[0].w > 0.5;
    var style = look.rain;
    if (kind == 1u || kind == 3u) {
        style = look.snow;
    }
    if (own && kind < 2u && hash(id + vec3<f32>(0.0, 0.0, 81.0)) >= style.colours[1].w) {
        return hidden();
    }
    var mark = vec4<f32>(0.0);
    let pick = hash(id + vec3<f32>(0.0, 0.0, 93.0));
    let pigment = style.colours[u32(pick * 2.999)].rgb;
    if (own) {
        mark = vec4<f32>(style.colours[0].w, r.z, 0.0, 1.0);
    }
    if (kind == 0u) {
        let wind = vec3<f32>(0.07, 1.0, 0.03) + right * select(0.0, style.form.w, own);
        p.y = fall.high.y - fract(r.y + time * (6.5 + 2.0 * s.x) / size.y) * size.y;
        p += vec3<f32>(wind.x, 0.0, wind.z) * (p.y - fall.low.y);
        p = kept_in(p, fall.low.xyz, size);
        up = normalize(wind);
        right = normalize(cross(forward, up) + vec3<f32>(1e-5, 0.0, 0.0));
        half = vec2<f32>(0.008, 0.10 + 0.10 * s.y);
        color = vec3<f32>(0.75, 0.86, 1.0) * exposed(light_in_air(p) * 1.6);
        alpha = 0.55;
        if (own) {
            half = style.form.xy * (0.7 + 0.6 * s.y);
            color = pigment * clamp(level_of(exposed(light_in_air(p) * 1.6)), 0.35, 1.2);
            alpha = style.colours[2].w;
            mark.z = style.form.z * select(-1.0, 1.0, s.x > 0.5);
        }
    } else if (kind == 1u) {
        p.y = fall.high.y - fract(r.y + time * (0.45 + 0.4 * s.x) / size.y) * size.y;
        let sway = time * (0.5 + s.y) + r.x * 40.0;
        p += vec3<f32>(sin(sway), 0.0, cos(sway * 0.8)) * select(0.10, style.form.z, own);
        p = kept_in(p, fall.low.xyz, size);
        half = vec2<f32>(0.013 + 0.017 * s.y * s.y);
        color = vec3<f32>(0.94, 0.97, 1.0) * exposed(light_in_air(p) * 1.8);
        alpha = 0.92;
        if (own) {
            half = style.form.xy * (0.55 + 0.8 * s.y * s.y);
            color = pigment * clamp(level_of(exposed(light_in_air(p) * 1.8)), 0.30, 1.4);
            alpha = style.colours[2].w;
            let turned = r.z * 6.2832 + time * style.form.w * 2.0 * (s.x - 0.5);
            let across = right;
            right = across * cos(turned) + up * sin(turned);
            up = up * cos(turned) - across * sin(turned);
        }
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
            if (own) {
                half = vec2<f32>(max(style.form.x, 0.015), 0.030 + 0.09 * since);
                color = look.water[0].rgb * clamp(level_of(color), 0.35, 1.2);
                alpha = amount;
            }
        } else {
            let age = (since - landed) / 0.6;
            p.y = fall.low.y + 0.004;
            right = vec3<f32>(1.0, 0.0, 0.0);
            up = vec3<f32>(0.0, 0.0, 1.0);
            half = vec2<f32>(0.03 + 0.11 * age);
            alpha = 0.8 * amount * (1.0 - age);
            if (own) {
                color = look.water[0].rgb * clamp(level_of(color), 0.35, 1.2);
            }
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
        if (beam < 0.02 || level_of(u.sun_light.rgb) <= 0.0) {
            return hidden();
        }
        half = vec2<f32>(0.006 + 0.006 * s.y);
        color = exposed(u.sun_light.rgb);
        if (own) {
            half = vec2<f32>(1.0, min(style.form.y / style.form.x, 1.0)) * (0.009 + 0.010 * s.y);
            color = mix(color, tinted(look.bright.rgb, level_of(color)), 0.6);
        }
        alpha = beam * (0.35 + 0.35 * sin(time * (0.7 + s.x) + r.y * 40.0));
    }
    let world = p + right * corner.x * half.x + up * corner.y * half.y;
    mark.w = half.y / half.x;
    return Speck(u.view_proj * vec4<f32>(world, 1.0), corner, vec4<f32>(color, alpha), kind | (n << 8u), mark);
}

// A mark of the painter: how much of it is at `q`, from -1 to 1 both ways, and
// how bright that is. `pixel` is the size of a pixel there.
fn drawn(mark: vec4<f32>, q: vec2<f32>, pixel: f32) -> vec2<f32> {
    let kind = u32(mark.x + 0.5);
    let own = mark.y * 60.0;
    let long = mark.w > 2.0;
    var inside = 0.0;
    var tone = 1.0;
    var cover = 1.0;
    if (kind == 1u) {
        // Ragged ends, and streaks of bristles.
        let x = q.x - mark.z * (q.y * q.y - 0.4);
        let end = 1.0 - q.y * q.y * q.y * q.y * q.y * q.y;
        inside = 0.70 * end - abs(x) + 0.35 * (noise(vec3<f32>(q.y * 3.0, own, 0.0)) - 0.5);
        tone = 0.72 + 0.56 * noise(vec3<f32>(x * 4.0, q.y * 0.8, own));
    } else if (kind == 2u) {
        if (long) {
            inside = min(0.80 - abs(q.x), (0.94 - abs(q.y + 0.10 * q.x)) * mark.w);
        } else {
            // Leaves with four or five round lobes.
            let lobes = 4.0 + floor(mark.y * 1.999);
            inside = 0.66 + 0.26 * cos(atan2(q.y, q.x) * lobes + own) - length(q);
        }
    } else if (kind == 3u) {
        inside = 1.0 - abs(q.x) - abs(q.y);
        tone = select(0.62, 1.12, q.x > 0.25 * q.y);
    } else if (kind == 4u) {
        inside = 0.62 * (1.0 - q.y * q.y) * (0.75 + 0.5 * noise(vec3<f32>(q.y * 2.0, own, 0.0))) - abs(q.x);
        if (!long) {
            inside = 0.7 - length(q);
        }
    } else if (kind == 5u) {
        let r = length(q);
        return vec2<f32>((1.0 - smoothstep(0.0, 1.0, r)) * (0.6 + 0.8 * noise(vec3<f32>(q * 2.5, own))), 1.0);
    } else {
        // A round star with a ring of dashes around it.
        let r = length(q);
        let dashes = step(fract(atan2(q.y, q.x) / 6.2832 * 7.0 + mark.y), 0.62);
        inside = max(0.40 - r, (0.13 - abs(r - 0.80)) * dashes);
        cover = select(0.75, 1.0, r < 0.5);
    }
    return vec2<f32>(smoothstep(-0.5 * pixel, 0.5 * pixel, inside) * cover, tone);
}

@fragment
fn fs_speck(in: Speck) -> @location(0) vec4<f32> {
    let pixel = max(length(dpdx(in.corner)), 1e-4);
    // Around the room there is nothing, and no weather either.
    let behind = textureLoad(room_depth, vec2<i32>(in.position.xy), 0).r;
    let kind = in.kind & 255u;
    let r = length(in.corner);
    var shape = 1.0 - smoothstep(0.55, 1.0, r);
    var tone = 1.0;
    if (kind == 0u) {
        shape = (1.0 - in.corner.x * in.corner.x) * (1.0 - in.corner.y * in.corner.y);
    } else if (kind == 2u && in.kind >= 256u) {
        shape = smoothstep(0.55, 0.80, r) * (1.0 - smoothstep(0.80, 1.0, r));
    }
    if (in.mark.x > 0.5) {
        if (kind == 2u && in.kind >= 256u) {
            // The ring in strokes, or in one piece if it is cut out.
            let dashes = fract(atan2(in.corner.y, in.corner.x) / 6.2832 * 5.0 + 0.3);
            let whole = look.strokes.x == PIECES;
            shape = step(0.62, r) * step(r, 0.92) * select(step(dashes, 0.72), 1.0, whole);
        } else {
            let mark = drawn(in.mark, in.corner, pixel);
            shape = mark.x;
            tone = mark.y;
        }
    }
    if (behind >= 1.0 || shape <= 0.0) {
        discard;
    }
    return vec4<f32>(in.paint.rgb * tone * u.shade.w, in.paint.a * shape);
}
