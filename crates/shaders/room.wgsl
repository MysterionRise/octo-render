// A painted room with a 3D figure in it. The backdrop writes the painting and
// the room's real depth, so the figure is hidden by painted objects through
// the ordinary depth test.

struct Uniforms {
    view_proj: mat4x4<f32>,
    inverse_view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    figure_light: mat4x4<f32>, // world to the shadow map that holds the figure
    room_light: mat4x4<f32>,   // world to the shadow map that holds the room
    to_sun: vec4<f32>,
    eye: vec4<f32>,            // w: 1 for an orthographic camera
    forward: vec4<f32>,
    shade: vec4<f32>,          // light on the figure where the sun does not reach
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var painting: texture_2d<f32>;
@group(0) @binding(2) var room_depth: texture_2d<f32>;
@group(0) @binding(3) var shadowed: texture_2d<f32>;
@group(0) @binding(4) var figure_shadow: texture_depth_2d;
@group(0) @binding(5) var room_shadow: texture_depth_2d;
@group(0) @binding(6) var shadow_sampler: sampler_comparison;

// Share of the sun that reaches `world`: 1 lit, 0 blocked. 3x3 filter.
fn sunlight(map: texture_depth_2d, light: mat4x4<f32>, world: vec3<f32>) -> f32 {
    let p = light * vec4<f32>(world, 1.0);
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

    // Only paint that is in the sun can lose it to the figure.
    if (depth < 1.0 && shade.a > 0.5) {
        let size = vec2<f32>(textureDimensions(painting));
        let ndc = vec2<f32>(position.x / size.x * 2.0 - 1.0, 1.0 - position.y / size.y * 2.0);
        let p = u.inverse_view_proj * vec4<f32>(ndc, depth, 1.0);
        let world = p.xyz / p.w + u.to_sun.xyz * 0.01;
        let blocked = 1.0 - sunlight(figure_shadow, u.figure_light, world);
        color = mix(color, shade.rgb, blocked);
    }
    return Backdrop(vec4<f32>(color, 1.0), depth);
}

// --- Figure -----------------------------------------------------------------

struct FigureVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) local: vec3<f32>,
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
    out.local = position;
    out.slot = u32(texcoord.x + 0.5);
    return out;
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

@fragment
fn fs_figure(in: FigureVertex) -> @location(0) vec4<f32> {
    // Linear colours in light and in shade: skin, coat, trousers, shoes and hair.
    var lit = array<vec3<f32>, 4>(
        vec3<f32>(0.68, 0.34, 0.18),
        vec3<f32>(0.60, 0.33, 0.06),
        vec3<f32>(0.07, 0.17, 0.21),
        vec3<f32>(0.10, 0.045, 0.045),
    );
    var dark = array<vec3<f32>, 4>(
        vec3<f32>(0.20, 0.06, 0.08),
        vec3<f32>(0.13, 0.045, 0.05),
        vec3<f32>(0.018, 0.028, 0.07),
        vec3<f32>(0.02, 0.012, 0.03),
    );
    let normal = normalize(in.normal);
    let to_eye = select(normalize(u.eye.xyz - in.world), -u.forward.xyz, u.eye.w > 0.5);

    // Brush marks run down the body and break up the edge of the light.
    let fine = noise(in.local * vec3<f32>(70.0, 11.0, 70.0));
    let broad = noise(in.local * vec3<f32>(24.0, 5.0, 24.0) + 7.0);
    let from_room = sunlight(room_shadow, u.room_light, in.world + normal * 0.03);
    let from_figure = sunlight(figure_shadow, u.figure_light, in.world + normal * 0.02);
    let facing_sun = dot(normal, u.to_sun.xyz) + (fine - 0.5) * 0.35 + (broad - 0.5) * 0.35;
    let form = smoothstep(0.05, 0.95, facing_sun);
    let sun = min(from_room, from_figure);

    let slot = min(in.slot, 3u);
    var color = mix(dark[slot], lit[slot], form) * mix(0.82, 1.20, fine);
    // Cooler and warmer strokes side by side, as in the paint around it.
    color *= mix(vec3<f32>(0.86, 1.0, 1.22), vec3<f32>(1.12, 1.0, 0.82), broad);
    color *= mix(u.shade.rgb, vec3<f32>(1.0), sun);
    // A dark contour, like the ones around the painted objects.
    color *= mix(0.30, 1.0, smoothstep(0.10, 0.40, dot(normal, to_eye)));
    return vec4<f32>(color, 1.0);
}
