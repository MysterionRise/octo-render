//! Loads a painted room: the painting plus the passes the painted-room kit
//! exports (`tools/painted-room`). World space here is Y up, in metres.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use glam::{Mat4, Vec2, Vec3, Vec4};
use octo_core::Model;
use serde::Deserialize;

use crate::load_obj;

const FORMAT: &str = "octo-render painted-room passes v1";

/// Fewest pixels of an object that must be lit, and in cast shadow, to trust
/// the shadow colour measured from them.
const MIN_SHADOW_SAMPLES: usize = 200;

/// Longest side of a room image that every supported GPU can hold.
const MAX_SIZE: u32 = 8192;

/// How far a painted shadow's edge may be from the real one, in pixels.
const EDGE_SLACK: usize = 3;

/// Most light layers a room can have; the shader has room for this many.
pub const MAX_LAYERS: usize = 8;

/// Most lamps a room can have, over all its layers.
pub const MAX_LAMPS: usize = 8;
pub const MAX_WEATHER: usize = 3;

/// The fixed camera the room was exported from.
#[derive(Clone, Copy, Debug)]
pub struct RoomCamera {
    /// World to clip space, with wgpu's 0..1 depth range.
    pub view_proj: Mat4,
    pub eye: Vec3,
    pub right: Vec3,
    pub forward: Vec3,
    pub orthographic: bool,
    pub near: f32,
    pub far: f32,
}

impl RoomCamera {
    /// Depth-buffer value of a point `depth` metres in front of the camera.
    pub fn ndc_depth(&self, depth: f32) -> f32 {
        let (n, f) = (self.near, self.far);
        if self.orthographic {
            (depth - n) / (f - n)
        } else {
            f * (depth - n) / (depth * (f - n))
        }
    }
}

pub struct Room {
    pub width: u32,
    pub height: u32,
    /// The painting, sRGB, alpha 255.
    pub painting: Vec<u8>,
    /// Depth-buffer value per pixel; 1.0 where there is no geometry.
    pub depth: Vec<f32>,
    /// The painting as it would look with the sun blocked, sRGB. Alpha is 255
    /// where that applies: where the sun reaches the surface, and in a thin
    /// band past the edge of painted shadows, which are never drawn exactly.
    pub shadowed: Vec<u8>,
    /// Linear factor from lit to shadowed paint, averaged over the objects,
    /// for shading figures.
    pub shadow_tint: Vec3,
    pub camera: RoomCamera,
    pub to_sun: Vec3,
    pub blockout: Model,
    /// The room's lights one by one, for a painting made under even light.
    /// Empty when the light is painted in.
    pub layers: Vec<LightLayer>,
    /// Settings of those lights; at least one if there are any layers.
    pub moods: Vec<Mood>,
    pub title: String,
    pub doors: Vec<Door>,
    /// The space between the walls, floor and (missing) ceiling, if known.
    pub inside: Option<Space>,
    pub weather: Vec<Weather>,
    /// Four numbers per pixel, if there are light layers: which object it
    /// shows, which way that faces, whether it is water, and which of the
    /// doors it belongs to, counted from 1. Strokes of light stay on a surface
    /// that has the same numbers.
    pub surfaces: Vec<u8>,
}

/// An upright box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Space {
    pub low: Vec3,
    pub high: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Falling {
    Rain,
    Snow,
    /// Single drops from a leak, when it rains.
    Drip,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weather {
    pub falling: Falling,
    pub space: Space,
}

/// What is in the air, each from 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Air {
    /// Makes the light itself visible.
    pub haze: f32,
    /// Hides what is far away and close to the ground.
    pub fog: f32,
    /// Specks that show where the sun shines.
    pub dust: f32,
    pub rain: f32,
    pub snow: f32,
}

impl Air {
    pub fn lerp(self, to: Air, t: f32) -> Air {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Air {
            haze: mix(self.haze, to.haze),
            fog: mix(self.fog, to.fog),
            dust: mix(self.dust, to.dust),
            rain: mix(self.rain, to.rain),
            snow: mix(self.snow, to.snow),
        }
    }

    /// Whether anything moves in it.
    pub fn is_clear(&self) -> bool {
        *self == Air::default()
    }
}

/// A line on the floor that leads to another room.
#[derive(Clone, Debug, PartialEq)]
pub struct Door {
    /// The other room's folder.
    pub to: PathBuf,
    /// The middle of the line, and the way out, as x and z.
    pub at: Vec2,
    pub out: Vec2,
    pub width: f32,
    /// The names of objects that one can click on to go there: a boat, say.
    pub by: Vec<String>,
}

impl Door {
    /// Whether a step from `from` to `to` goes out through this door.
    pub fn crossed(&self, from: Vec2, to: Vec2) -> bool {
        let side = |p: Vec2| (p - self.at).dot(self.out);
        let (start, end) = (side(from), side(to));
        if start > 0.0 || end <= 0.0 {
            return false;
        }
        let there = from.lerp(to, start / (start - end));
        (there - self.at).perp_dot(self.out).abs() <= self.width / 2.0
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RoomFile {
    title: String,
    doors: Vec<DoorEntry>,
    inside: Option<SpaceEntry>,
    weather: Vec<WeatherEntry>,
    /// The names of the objects that are water.
    water: Vec<String>,
}

#[derive(Deserialize)]
struct SpaceEntry {
    low: [f32; 3],
    high: [f32; 3],
}

impl SpaceEntry {
    fn build(&self) -> Result<Space, String> {
        let (a, b) = (y_up(self.low), y_up(self.high));
        if !(a.is_finite() && b.is_finite()) {
            return Err("a space has no size".into());
        }
        Ok(Space {
            low: a.min(b),
            high: a.max(b),
        })
    }
}

#[derive(Deserialize)]
struct WeatherEntry {
    falls: Falling,
    #[serde(flatten)]
    space: SpaceEntry,
}

#[derive(Deserialize)]
struct DoorEntry {
    to: String,
    at: [f32; 2],
    out: [f32; 2],
    width: f32,
    #[serde(default)]
    by: Vec<String>,
}

/// What one light, or a group of them, adds to the room. 1.0 is as bright as
/// the even light that the painting shows.
#[derive(Clone, Debug)]
pub struct LightLayer {
    pub name: String,
    /// Linear RGBA per pixel, where 65535 stands for `peak`.
    pub pixels: Vec<u16>,
    pub peak: f32,
    /// The average over the room, for the light that comes from all around.
    /// Where the sun shines directly does not count for the sun's own layer.
    pub mean: Vec3,
    /// How unsteadily it burns, as a share of its brightness.
    pub flicker: f32,
    /// Light on a surface that faces the sun, if this layer is the sun.
    pub sun: Option<Vec3>,
    pub lamps: Vec<Lamp>,
}

#[derive(Clone, Copy, Debug)]
pub struct Lamp {
    pub at: Vec3,
    /// Light on a surface that faces the lamp from 1 m away.
    pub strength: Vec3,
}

#[derive(Clone, Debug)]
pub struct Mood {
    pub name: String,
    /// How strong each layer is, in the order of `Room::layers`.
    pub weights: Vec<Vec3>,
    pub air: Air,
}

#[derive(Deserialize)]
struct LightsFile {
    layers: Vec<LayerEntry>,
    #[serde(default)]
    moods: Vec<MoodEntry>,
}

#[derive(Deserialize)]
struct LayerEntry {
    name: String,
    file: String,
    peak: f32,
    #[serde(default)]
    flicker: f32,
    sun: Option<[f32; 3]>,
    #[serde(default)]
    lamps: Vec<LampEntry>,
}

#[derive(Deserialize)]
struct LampEntry {
    at: [f32; 3],
    strength: [f32; 3],
}

#[derive(Deserialize)]
struct MoodEntry {
    name: String,
    weights: HashMap<String, [f32; 3]>,
    #[serde(default)]
    air: Air,
}

#[derive(Deserialize)]
struct Scene {
    format: String,
    resolution: [u32; 2],
    camera: Camera,
    sun: Option<Sun>,
    depth: DepthRange,
    #[serde(default)]
    ids: Ids,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Ids {
    /// Names by colour, like "#f25555".
    objects: HashMap<String, String>,
}

#[derive(Deserialize)]
struct Camera {
    projection: String,
    clip_start: f32,
    clip_end: f32,
    location: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
    frame_top_left: [f32; 3],
    frame_top_right: [f32; 3],
    frame_bottom_left: [f32; 3],
}

#[derive(Deserialize)]
struct Sun {
    direction_to_light: [f32; 3],
}

#[derive(Deserialize)]
struct DepthRange {
    near: f32,
    far: f32,
}

/// Blender's Z-up axes to the Y-up axes of `blockout.obj`.
fn y_up(v: [f32; 3]) -> Vec3 {
    Vec3::new(v[0], v[2], -v[1])
}

impl Camera {
    fn build(&self) -> Result<RoomCamera, String> {
        let orthographic = match self.projection.as_str() {
            "ortho" => true,
            "persp" => false,
            other => return Err(format!("unsupported camera projection '{other}'")),
        };
        let (right, up, forward) = (y_up(self.right), y_up(self.up), y_up(self.forward));
        let eye = y_up(self.location);
        let (near, far) = (self.clip_start, self.clip_end);
        if !(near > 0.0 && far > near) {
            return Err(format!("bad camera clip range {near}..{far}"));
        }
        // The frame corners include any lens shift, so build the projection
        // from them and not from the lens values.
        let local = |corner: [f32; 3]| {
            let d = y_up(corner) - eye;
            Vec3::new(d.dot(right), d.dot(up), d.dot(forward))
        };
        let top_left = local(self.frame_top_left);
        let top_right = local(self.frame_top_right);
        let bottom_left = local(self.frame_bottom_left);
        let scale = if orthographic { 1.0 } else { 1.0 / top_left.z };
        let (l, r) = (top_left.x * scale, top_right.x * scale);
        let (t, b) = (top_left.y * scale, bottom_left.y * scale);
        if !(r > l && t > b) {
            return Err("the camera frame has no area".into());
        }
        let (w, h, d) = (r - l, t - b, far - near);
        // View space looks along +Z, so depth is simply metres forward.
        let projection = if orthographic {
            Mat4::from_cols(
                Vec4::new(2.0 / w, 0.0, 0.0, 0.0),
                Vec4::new(0.0, 2.0 / h, 0.0, 0.0),
                Vec4::new(0.0, 0.0, 1.0 / d, 0.0),
                Vec4::new(-(r + l) / w, -(t + b) / h, -near / d, 1.0),
            )
        } else {
            Mat4::from_cols(
                Vec4::new(2.0 / w, 0.0, 0.0, 0.0),
                Vec4::new(0.0, 2.0 / h, 0.0, 0.0),
                Vec4::new(-(r + l) / w, -(t + b) / h, far / d, 1.0),
                Vec4::new(0.0, 0.0, -near * far / d, 0.0),
            )
        };
        let view = Mat4::from_cols(
            Vec4::new(right.x, up.x, forward.x, 0.0),
            Vec4::new(right.y, up.y, forward.y, 0.0),
            Vec4::new(right.z, up.z, forward.z, 0.0),
            Vec4::new(-eye.dot(right), -eye.dot(up), -eye.dot(forward), 1.0),
        );
        Ok(RoomCamera {
            view_proj: projection * view,
            eye,
            right,
            forward,
            orthographic,
            near,
            far,
        })
    }
}

fn to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn median(values: &mut [u8]) -> u8 {
    let mid = values.len() / 2;
    *values.select_nth_unstable(mid).1
}

fn to_srgb(v: f32) -> u8 {
    let c = if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0).round().clamp(0.0, 255.0) as u8
}

fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Lay the painting over black, because painters may leave the outside of the
/// room transparent and the colours under transparent pixels mean nothing.
fn flatten(painting: &mut [u8]) {
    for p in painting.chunks_exact_mut(4) {
        let alpha = p[3] as u16;
        for v in &mut p[..3] {
            *v = ((*v as u16 * alpha + 127) / 255) as u8;
        }
        p[3] = 255;
    }
}

/// Paints the sun's shadow over the whole picture, in the colours the painter
/// used for cast shadows. Each object gets its own shadow colour, and lighter
/// strokes stay lighter. Objects without enough lit and shadowed paint to
/// measure are darkened by the average of the others.
///
/// Returns the picture and that average, the linear factor from lit to shadow.
fn paint_shadows(
    painting: &[u8],
    ids: &[u8],
    normals: &[u8],
    lit: &[u8],
    width: usize,
    to_sun: Vec3,
) -> (Vec<u8>, Vec3) {
    #[derive(Default)]
    struct Samples {
        lit: [Vec<u8>; 3],
        shaded: [Vec<u8>; 3],
    }
    let id_at = |i: usize| [ids[i * 3], ids[i * 3 + 1], ids[i * 3 + 2]];
    // normals.png and `to_sun` are compared in Blender's axes.
    let sun = Vec3::new(to_sun.x, -to_sun.z, to_sun.y);
    let neighbours = |i: usize| {
        let x = i % width;
        [
            (x > 0).then(|| i - 1),
            (x + 1 < width).then_some(i + 1),
            i.checked_sub(width),
            Some(i + width).filter(|&j| j < lit.len()),
        ]
        .into_iter()
        .flatten()
    };

    // Measure away from outlines and shadow edges, where the painting has dark
    // contours and may be a few pixels off.
    let mut inner = vec![true; lit.len()];
    for _ in 0..EDGE_SLACK {
        let before = inner.clone();
        for (i, keep) in inner.iter_mut().enumerate() {
            let same = |j: usize| id_at(j) == id_at(i) && (lit[j] > 127) == (lit[i] > 127);
            *keep &= neighbours(i).all(|j| before[j] && same(j));
        }
    }

    let mut objects: HashMap<[u8; 3], Samples> = HashMap::new();
    for i in 0..lit.len() {
        let id = id_at(i);
        if id == [0; 3] || !inner[i] {
            continue;
        }
        let axis = |k: usize| normals[i * 3 + k] as f32 / 127.5 - 1.0;
        // Surfaces turned away from the sun are dark for another reason.
        if Vec3::new(axis(0), axis(1), axis(2)).dot(sun) < 0.1 {
            continue;
        }
        let object = objects.entry(id).or_default();
        let side = if lit[i] > 127 {
            &mut object.lit
        } else {
            &mut object.shaded
        };
        for (k, channel) in side.iter_mut().enumerate() {
            channel.push(painting[i * 4 + k]);
        }
    }

    // Per object: the shadow colour and the brightness of the lit paint.
    let mut shadows: HashMap<[u8; 3], (Vec3, f32)> = HashMap::new();
    let (mut total, mut weight) = (Vec3::ZERO, 0.0);
    for (id, mut object) in objects {
        let samples = object.lit[0].len().min(object.shaded[0].len());
        if samples < MIN_SHADOW_SAMPLES {
            continue;
        }
        let typical = |side: &mut [Vec<u8>; 3]| {
            Vec3::from_array([0, 1, 2].map(|k| to_linear(median(&mut side[k]))))
        };
        let (bright, dark) = (typical(&mut object.lit), typical(&mut object.shaded));
        shadows.insert(id, (dark, luminance(bright).max(1e-3)));
        let factor = dark / bright.max(Vec3::splat(1e-3));
        total += factor.min(Vec3::ONE) * samples as f32;
        weight += samples as f32;
    }
    let average = if weight > 0.0 {
        total / weight
    } else {
        Vec3::splat(0.35)
    };

    // Grow the sunlit area into the shadows next to it, object by object.
    let mut reach: Vec<bool> = lit.iter().map(|&v| v > 127).collect();
    for _ in 0..EDGE_SLACK {
        let before = reach.clone();
        for (i, reached) in reach.iter_mut().enumerate() {
            *reached |= neighbours(i).any(|j| before[j] && id_at(j) == id_at(i));
        }
    }

    let mut out = Vec::with_capacity(lit.len() * 4);
    for (i, &sunlit) in lit.iter().enumerate() {
        let p = &painting[i * 4..i * 4 + 3];
        let paint = Vec3::new(to_linear(p[0]), to_linear(p[1]), to_linear(p[2]));
        let shaded = match shadows.get(&id_at(i)) {
            // Inside a painted shadow, only undo light that spilled into it.
            Some((color, _)) if sunlit <= 127 => *color,
            Some((color, bright)) => *color * (luminance(paint) / bright).sqrt(),
            None => paint * average,
        };
        // A shadow never brightens the paint under it.
        let limit = luminance(paint) / luminance(shaded).max(1e-6);
        let shaded = shaded * limit.min(1.0);
        out.extend([to_srgb(shaded.x), to_srgb(shaded.y), to_srgb(shaded.z)]);
        out.push(if reach[i] { 255 } else { 0 });
    }
    (out, average)
}

/// Give light to the few pixels a render leaves black where nearly everything
/// around them on the same object is lit, such as where two bars of a window run
/// through each other. A stroke of light that started there would be black.
fn fill_specks(pixels: &mut [u16], ids: &[u8], width: usize) {
    const REACH: usize = 3;
    let height = ids.len() / 3 / width;
    let id = |i: usize| &ids[i * 3..i * 3 + 3];
    let level = |i: usize| *pixels[i * 4..i * 4 + 3].iter().max().unwrap() as u32;
    let mut found = Vec::new();
    for i in 0..width * height {
        let (x, y) = (i % width, i / width);
        // Specks have a rim that is not quite black.
        let lit = |near: usize| id(near) == id(i) && level(near) > 4 * level(i);
        let (left, right) = (x.saturating_sub(REACH), (x + REACH).min(width - 1));
        let (top, bottom) = (y.saturating_sub(REACH), (y + REACH).min(height - 1));
        let sides = [
            y * width + left,
            y * width + right,
            top * width + x,
            bottom * width + x,
        ];
        if id(i) == [0; 3] || !sides.into_iter().any(lit) {
            continue;
        }
        let (mut sum, mut bright, mut all) = ([0_u32; 3], 0, 0);
        for near in (top..=bottom).flat_map(|v| (left..=right).map(move |u| v * width + u)) {
            all += (id(near) == id(i)) as u32;
            if lit(near) {
                bright += 1;
                for (s, p) in sum.iter_mut().zip(&pixels[near * 4..]) {
                    *s += *p as u32;
                }
            }
        }
        // Thin shadows are longer than this and stay.
        if bright * 5 >= all * 4 {
            found.push((i, sum.map(|s| (s / bright) as u16)));
        }
    }
    for (i, light) in found {
        pixels[i * 4..i * 4 + 3].copy_from_slice(&light);
    }
}

/// Read `lights.json`, using `open` to read the picture of each layer. `lit`
/// is not 0 where the sun reaches a pixel.
fn load_lights(
    text: &str,
    lit: &[u8],
    open: impl Fn(&str) -> Result<image::DynamicImage, String>,
) -> Result<(Vec<LightLayer>, Vec<Mood>), String> {
    let file: LightsFile = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let lamps: usize = file.layers.iter().map(|l| l.lamps.len()).sum();
    if file.layers.is_empty() {
        return Err("there are no light layers".into());
    }
    if file.layers.len() > MAX_LAYERS || lamps > MAX_LAMPS {
        return Err(format!(
            "{} light layers with {lamps} lamps; at most {MAX_LAYERS} and {MAX_LAMPS} are supported",
            file.layers.len()
        ));
    }
    let light = |v: [f32; 3], what: &str| {
        let fine = v.iter().all(|c| c.is_finite() && *c >= 0.0);
        fine.then(|| Vec3::from_array(v))
            .ok_or_else(|| format!("{what} has a negative or infinite brightness"))
    };
    let mut layers = Vec::new();
    for entry in &file.layers {
        let name = &entry.name;
        let fine = entry.peak.is_finite() && entry.peak >= 0.0;
        if !(fine && (0.0..=1.0).contains(&entry.flicker)) {
            return Err(format!("light layer '{name}' has a bad peak or flicker"));
        }
        let picture = open(&entry.file)?;
        if picture.color().bytes_per_pixel() / picture.color().channel_count() != 2 {
            return Err(format!("'{}' is not a 16-bit picture", entry.file));
        }
        let pixels = picture.into_rgba16().into_raw();
        let (mut sum, mut count) = (glam::DVec3::ZERO, 0.0);
        for (p, lit) in pixels.chunks_exact(4).zip(lit) {
            if p[0] | p[1] | p[2] > 0 && !(entry.sun.is_some() && *lit > 0) {
                sum += glam::DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                count += 1.0;
            }
        }
        let lamps = entry.lamps.iter().map(|lamp| {
            Ok(Lamp {
                at: y_up(lamp.at),
                strength: light(lamp.strength, name)?,
            })
        });
        layers.push(LightLayer {
            name: name.clone(),
            pixels,
            peak: entry.peak,
            mean: (sum / f64::max(count, 1.0) / 65535.0).as_vec3() * entry.peak,
            flicker: entry.flicker,
            sun: entry.sun.map(|v| light(v, name)).transpose()?,
            lamps: lamps.collect::<Result<_, String>>()?,
        });
    }
    let mut moods = Vec::new();
    for mood in &file.moods {
        if let Some(unknown) = mood
            .weights
            .keys()
            .find(|k| layers.iter().all(|l| l.name != **k))
        {
            return Err(format!(
                "mood '{}' sets an unknown light layer '{unknown}'",
                mood.name
            ));
        }
        let Air {
            haze,
            fog,
            dust,
            rain,
            snow,
        } = mood.air;
        if [haze, fog, dust, rain, snow]
            .iter()
            .any(|v| !(0.0..=1.0).contains(v))
        {
            return Err(format!(
                "mood '{}' has haze, fog, dust, rain or snow outside 0 to 1",
                mood.name
            ));
        }
        let weight = |layer: &LightLayer| match mood.weights.get(&layer.name) {
            Some(&v) => light(v, &mood.name),
            None => Ok(Vec3::ONE),
        };
        moods.push(Mood {
            name: mood.name.clone(),
            weights: layers.iter().map(weight).collect::<Result<_, _>>()?,
            air: mood.air,
        });
    }
    if moods.is_empty() {
        moods.push(Mood {
            name: "As rendered".into(),
            weights: vec![Vec3::ONE; layers.len()],
            air: Air::default(),
        });
    }
    Ok((layers, moods))
}

/// Where a room leads and what falls in it, from `room.json`.
#[derive(Default)]
struct Surroundings {
    title: String,
    doors: Vec<Door>,
    inside: Option<Space>,
    weather: Vec<Weather>,
    water: Vec<String>,
}

/// Which surface every pixel shows, for `Room::surfaces`. `ids` and `normals`
/// are the passes, and `water` has the colours of objects that are water.
fn surfaces(
    ids: &[u8],
    normals: &[u8],
    water: &[[u8; 3]],
    doors: &HashMap<[u8; 3], u8>,
) -> Vec<u8> {
    let mut numbers = HashMap::from([([0; 3], 0_u8)]);
    let pixels = ids.chunks_exact(3).zip(normals.chunks_exact(3));
    pixels
        .flat_map(|(id, normal)| {
            let id = [id[0], id[1], id[2]];
            let next = u8::try_from(numbers.len()).unwrap_or(u8::MAX);
            let number = *numbers.entry(id).or_insert(next);
            // Two bits per axis tell flat sides from each other, and cut round
            // things into a few pieces.
            let facing = normal.iter().fold(0, |code, n| code << 2 | n >> 6);
            let door = doors.get(&id).copied().unwrap_or(0);
            // Water has rings on top, not on the side where it is cut off.
            let top = normal[2] >= 192;
            [number, facing, (top && water.contains(&id)) as u8, door]
        })
        .collect()
}

/// Read `room.json`. `folder` is the room's own; the others are next to it.
fn load_surroundings(text: &str, folder: &Path) -> Result<Surroundings, String> {
    let file: RoomFile = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if file.weather.len() > MAX_WEATHER {
        return Err(format!("more than {MAX_WEATHER} places with weather"));
    }
    let door = |entry: &DoorEntry| {
        // Blender's +Y is -Z here.
        let out = Vec2::new(entry.out[0], -entry.out[1]).try_normalize();
        // Only a plain name: a room must not reach into other folders.
        let plain = Path::new(&entry.to).file_name() == Some(entry.to.as_ref());
        match (out, plain) {
            (Some(out), true) => Ok(Door {
                to: folder.with_file_name(&entry.to),
                at: Vec2::new(entry.at[0], -entry.at[1]),
                out,
                width: entry.width,
                by: entry.by.clone(),
            }),
            _ => Err(format!("the door to '{}' leads nowhere", entry.to)),
        }
    };
    let weather = |entry: &WeatherEntry| {
        Ok(Weather {
            falling: entry.falls,
            space: entry.space.build()?,
        })
    };
    Ok(Surroundings {
        doors: file.doors.iter().map(door).collect::<Result<_, _>>()?,
        inside: file.inside.map(|s| s.build()).transpose()?,
        weather: file
            .weather
            .iter()
            .map(weather)
            .collect::<Result<_, String>>()?,
        water: file.water,
        title: file.title,
    })
}

/// Load a painting of the given size, as sRGB with alpha 255.
pub fn load_painting(path: &Path, width: u32, height: u32) -> Result<Vec<u8>, String> {
    let img = image::open(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
    if (img.width(), img.height()) != (width, height) {
        return Err(format!(
            "'{}' is {}x{}, but the passes are {width}x{height}",
            path.display(),
            img.width(),
            img.height()
        ));
    }
    let mut painting = img.into_rgba8().into_raw();
    flatten(&mut painting);
    Ok(painting)
}

/// Load the passes in `passes` and the painting made over them.
///
/// With `relight`, the painting is one made under even light, and the room's
/// own light is loaded separately, to be added when drawing.
pub fn load_room(passes: &Path, painting: &Path, relight: bool) -> Result<Room, String> {
    let open = |path: &Path| {
        image::open(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))
    };
    let scene_path = passes.join("scene.json");
    let text = std::fs::read_to_string(&scene_path)
        .map_err(|e| format!("cannot read '{}': {e}", scene_path.display()))?;
    let scene: Scene = serde_json::from_str(&text)
        .map_err(|e| format!("cannot parse '{}': {e}", scene_path.display()))?;
    if scene.format != FORMAT {
        return Err(format!(
            "'{}' has format '{}', expected '{FORMAT}'",
            scene_path.display(),
            scene.format
        ));
    }
    let [width, height] = scene.resolution;
    if width == 0 || height == 0 || width.max(height) > MAX_SIZE {
        return Err(format!(
            "the passes are {width}x{height}; each side must be 1 to {MAX_SIZE} pixels"
        ));
    }
    let sized = |path: &Path| {
        let img = open(path)?;
        if (img.width(), img.height()) != (width, height) {
            return Err(format!(
                "'{}' is {}x{}, but the passes are {width}x{height}",
                path.display(),
                img.width(),
                img.height()
            ));
        }
        Ok(img)
    };

    let camera = scene.camera.build()?;
    let to_sun = scene
        .sun
        .map(|s| y_up(s.direction_to_light).normalize_or_zero())
        .filter(|d| *d != Vec3::ZERO)
        .ok_or("the room has no sun, so figures cannot be lit to match it")?;

    let DepthRange { near, far } = scene.depth;
    let depth = sized(&passes.join("depth.png"))?
        .into_luma16()
        .into_raw()
        .into_iter()
        .map(|v| match v {
            0 => 1.0,
            v => camera.ndc_depth(near + (v - 1) as f32 / 65534.0 * (far - near)),
        })
        .collect();

    let painting = load_painting(painting, width, height)?;
    let ids = sized(&passes.join("ids.png"))?.into_rgb8().into_raw();
    let normals = sized(&passes.join("normals.png"))?.into_rgb8().into_raw();
    let lit = sized(&passes.join("shadow.png"))?.into_luma8().into_raw();
    let (mut layers, mut moods) = (Vec::new(), Vec::new());
    let (shadowed, shadow_tint) = if relight {
        let path = passes.join("lights.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        (layers, moods) = load_lights(&text, &lit, |file| sized(&passes.join(file)))
            .map_err(|e| format!("'{}': {e}", path.display()))?;
        std::thread::scope(|threads| {
            for layer in &mut layers {
                threads.spawn(|| fill_specks(&mut layer.pixels, &ids, width as usize));
            }
        });
        // The sun is a layer of its own here, so nothing has to be repainted.
        (vec![0; painting.len()], Vec3::ONE)
    } else {
        paint_shadows(&painting, &ids, &normals, &lit, width as usize, to_sun)
    };

    let path = passes.join("room.json");
    let surroundings = match std::fs::read_to_string(&path) {
        Ok(text) => {
            let folder = passes
                .canonicalize()
                .map_err(|e| format!("cannot open '{}': {e}", passes.display()))?;
            load_surroundings(&text, &folder).map_err(|e| format!("'{}': {e}", path.display()))?
        }
        // Rooms from export_passes.py stand alone and have no such file.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Default::default(),
        Err(e) => return Err(format!("cannot read '{}': {e}", path.display())),
    };

    let surfaces = if relight {
        let colour = |name: &String| {
            let found = scene.ids.objects.iter().find(|(_, n)| *n == name);
            let colour =
                found.and_then(|(c, _)| u32::from_str_radix(c.strip_prefix('#')?, 16).ok());
            let [_, r, g, b] = colour
                .ok_or_else(|| format!("'{}': there is no object '{name}'", path.display()))?
                .to_be_bytes();
            Ok::<_, String>([r, g, b])
        };
        let water: Vec<_> = surroundings
            .water
            .iter()
            .map(colour)
            .collect::<Result<_, _>>()?;
        let mut doors = HashMap::new();
        for (door, number) in surroundings.doors.iter().zip(1..) {
            for name in &door.by {
                doors.insert(colour(name)?, number);
            }
        }
        surfaces(&ids, &normals, &water, &doors)
    } else {
        Vec::new()
    };

    let obj = passes.join("blockout.obj");
    let blockout = load_obj(&obj.to_string_lossy())
        .map_err(|e| format!("cannot read '{}': {e}", obj.display()))?;

    Ok(Room {
        width,
        height,
        painting,
        depth,
        shadowed,
        shadow_tint,
        camera,
        to_sun,
        blockout,
        layers,
        moods,
        title: surroundings.title,
        doors: surroundings.doors,
        inside: surroundings.inside,
        weather: surroundings.weather,
        surfaces,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_specks_get_light_but_shadows_stay() {
        let (width, height) = (40, 20);
        // An object on the left, another one on the right.
        let object = |x: usize| if x < 20 { [9, 9, 9] } else { [50, 9, 9] };
        let ids: Vec<u8> = (0..width * height)
            .flat_map(|i| object(i % width))
            .collect();
        let speck = |x: usize, y: usize| (5..8).contains(&x) && (9..11).contains(&y);
        // A shadow two pixels wide, and an object without any light but one pixel.
        let shadow = |x: usize, _: usize| (14..16).contains(&x);
        let mut pixels: Vec<u16> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                let dark = speck(x, y) || shadow(x, y) || x >= 20;
                let rim = speck(x, y) && x == 5;
                let v = match dark {
                    true => 90 * rim as u16,
                    false => 1000 + 10 * y as u16,
                };
                [v, v / 2, v / 4, u16::MAX]
            })
            .collect();
        let before = pixels.clone();
        fill_specks(&mut pixels, &ids, width);
        for i in 0..width * height {
            let (x, y) = (i % width, i / width);
            let (was, now) = (&before[i * 4..i * 4 + 4], &pixels[i * 4..i * 4 + 4]);
            if speck(x, y) {
                assert!((1000..1150).contains(&now[0]), "{now:?} at {x}, {y}");
                assert!(now[1].abs_diff(now[0] / 2) < 5 && now[3] == u16::MAX);
            } else {
                assert_eq!(was, now, "{x}, {y}");
            }
        }
    }

    #[test]
    fn surfaces_tell_objects_sides_and_water_apart() {
        let (wall, pond) = ([200, 90, 90], [90, 90, 200]);
        let ids = [[0; 3], wall, wall, pond, wall].concat();
        // Up is Blender's +Z, the third number.
        let (up, east) = ([128, 128, 255], [255, 128, 128]);
        // The third pixel is off by one step, as in a rounded picture.
        let normals = [[128; 3], up, [129, 128, 254], up, east].concat();
        let doors = HashMap::from([(wall, 2)]);
        let found = surfaces(&ids, &normals, &[pond], &doors);
        let of = |i: usize| &found[i * 4..i * 4 + 4];
        assert_eq!(of(0)[0], 0);
        assert_eq!(of(1), of(2));
        assert_ne!(of(1), of(4), "two sides of the wall");
        assert_ne!(of(1)[0], of(3)[0]);
        assert_eq!([1, 3, 4].map(|i| of(i)[2]), [0, 1, 0]);
        assert_eq!([0, 1, 3].map(|i| of(i)[3]), [0, 2, 0]);
        // Where a pond is cut off, its side shows no rings.
        let cut = surfaces(
            &[pond, pond].concat(),
            &[up, east].concat(),
            &[pond],
            &doors,
        );
        assert_eq!([cut[2], cut[6]], [1, 0]);
    }

    fn camera(projection: &str) -> Camera {
        // Looks along Blender's +Y from (1, -5, 2), with an off-centre frame.
        let at = |x: f32, z: f32| [1.0 + x, -4.0, 2.0 + z];
        Camera {
            projection: projection.into(),
            clip_start: 0.5,
            clip_end: 50.0,
            location: [1.0, -5.0, 2.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            forward: [0.0, 1.0, 0.0],
            frame_top_left: at(-1.0, 1.5),
            frame_top_right: at(3.0, 1.5),
            frame_bottom_left: at(-1.0, -0.5),
        }
    }

    #[test]
    fn frame_corners_land_on_the_edges_of_the_image() {
        for projection in ["ortho", "persp"] {
            let spec = camera(projection);
            let built = spec.build().unwrap();
            for (corner, expected) in [
                (spec.frame_top_left, (-1.0, 1.0)),
                (spec.frame_top_right, (1.0, 1.0)),
                (spec.frame_bottom_left, (-1.0, -1.0)),
            ] {
                let p = built.view_proj.project_point3(y_up(corner));
                assert!(
                    (p.x - expected.0).abs() < 1e-5 && (p.y - expected.1).abs() < 1e-5,
                    "{projection}: {corner:?} projects to {p}"
                );
            }
        }
    }

    #[test]
    fn depth_pass_values_match_the_projection() {
        for projection in ["ortho", "persp"] {
            let built = camera(projection).build().unwrap();
            for depth in [0.5, 3.0, 17.0, 50.0] {
                let point = built.eye + built.forward * depth;
                let z = built.view_proj.project_point3(point).z;
                assert!(
                    (z - built.ndc_depth(depth)).abs() < 1e-5,
                    "{projection} {depth}"
                );
            }
        }
    }

    #[test]
    fn shadows_use_the_painted_shadow_colour_of_each_object() {
        // Object A: lit and cast-shadow paint, and a side turned away from the
        // sun that must be ignored. Object B: no shadow to measure. Object C:
        // many shaded pixels, but only as thin black lines like a contour.
        let n = 300;
        let (up, away) = ([128, 128, 255], [128, 128, 0]);
        let (a, b, c) = ([255, 0, 0], [0, 255, 0], [0, 0, 255]);
        type Pixel = ([u8; 3], [u8; 3], [u8; 3], u8); // paint, id, normal, lit
        let mut px: Vec<Pixel> = Vec::new();
        px.extend(vec![([200, 100, 50], a, up, 255); n]);
        px.extend(vec![([50, 25, 100], a, up, 0); n]);
        px.extend(vec![([0, 0, 0], a, away, 0); 4 * n]);
        px.push(([230, 160, 220], a, up, 255)); // a pale stroke on A
        px.push(([20, 4, 4], a, up, 255)); // a stroke darker than the shadow
        for _ in 0..60 {
            px.extend([([90, 90, 90], c, up, 255); 10]);
            px.extend([([0, 0, 0], c, up, 0); 4]);
        }
        px.extend(vec![([90, 90, 90], b, up, 255); n]);
        let painting: Vec<u8> = px
            .iter()
            .flat_map(|p| [p.0[0], p.0[1], p.0[2], 255])
            .collect();
        let ids: Vec<u8> = px.iter().flat_map(|p| p.1).collect();
        let normals: Vec<u8> = px.iter().flat_map(|p| p.2).collect();
        let lit: Vec<u8> = px.iter().map(|p| p.3).collect();
        let (out, average) = paint_shadows(&painting, &ids, &normals, &lit, px.len(), Vec3::Y);
        let texel = |i: usize| &out[i * 4..i * 4 + 4];
        let bright =
            |c: &[u8]| luminance(Vec3::new(to_linear(c[0]), to_linear(c[1]), to_linear(c[2])));

        assert_eq!(
            texel(0),
            [50, 25, 100, 255],
            "lit paint takes the shadow colour"
        );
        let alpha: Vec<u8> = (n - 1..n + 5).map(|i| texel(i)[3]).collect();
        assert_eq!(alpha, [255, 255, 255, 255, 0, 0], "the edge band");
        assert_eq!(
            texel(n)[..3],
            [50, 25, 100],
            "darkened a painted shadow twice"
        );
        let pale = texel(6 * n);
        assert!(pale[0] > 50 && pale[2] > 100, "strokes vanish: {pale:?}");
        let hue = |c: &[u8]| to_linear(c[2]) / to_linear(c[0]);
        assert!((hue(pale) / hue(texel(0)) - 1.0).abs() < 0.1, "{pale:?}");
        assert!(
            bright(texel(6 * n + 1)) <= bright(&[20, 4, 4]) * 1.1,
            "brightened"
        );

        let factor = |dark: u8, lit: u8| to_linear(dark) / to_linear(lit);
        let expected = Vec3::new(factor(50, 200), factor(25, 100), 1.0);
        assert!((average - expected).abs().max_element() < 1e-5, "{average}");
        let grey = to_linear(90) * expected;
        assert_eq!(
            texel(px.len() - 1)[0],
            to_srgb(grey.x),
            "B uses the average"
        );
        assert_eq!(texel(6 * n + 7)[0], to_srgb(grey.x), "C took its contours");
    }

    #[test]
    fn transparent_paint_shows_black_and_not_what_is_under_it() {
        let mut painting = vec![255, 255, 255, 0, 200, 100, 50, 255, 200, 100, 50, 128];
        flatten(&mut painting);
        assert_eq!(
            painting,
            [0, 0, 0, 255, 200, 100, 50, 255, 100, 50, 25, 255]
        );
    }

    /// Every layer's picture is a bright, a black and a dim pixel, of which the
    /// sun reaches the first two.
    fn lights(text: &str) -> Result<(Vec<LightLayer>, Vec<Mood>), String> {
        load_lights(text, &[255, 255, 0], |_| {
            let pixels = [[65535, 32768, 0], [0, 0, 0], [6554, 0, 0]].concat();
            let picture = image::ImageBuffer::from_raw(3, 1, pixels).unwrap();
            Ok(image::DynamicImage::ImageRgb16(picture))
        })
    }

    #[test]
    fn light_layers_come_with_their_lamps_and_moods() {
        let text = r#"{"layers": [
            {"name": "sun", "file": "a", "peak": 2.0, "sun": [3, 2, 1]},
            {"name": "lamp", "file": "b", "peak": 1.0, "flicker": 0.1,
             "lamps": [{"at": [1, 2, 3], "strength": [0.5, 0.4, 0.3]}]}],
            "moods": [{"name": "Night", "weights": {"sun": [0, 0, 0.5]}, "air": {"rain": 0.5}}]}"#;
        let (layers, moods) = lights(text).unwrap();
        // Black pixels are outside the room and do not count, and neither does
        // direct sunlight.
        assert!(layers[0].mean.distance(Vec3::new(0.2, 0.0, 0.0)) < 1e-3);
        assert!(layers[1].mean.distance(Vec3::new(0.55, 0.25, 0.0)) < 1e-3);
        assert_eq!(layers[0].sun, Some(Vec3::new(3.0, 2.0, 1.0)));
        assert_eq!(layers[1].lamps[0].at, Vec3::new(1.0, 3.0, -2.0));
        assert_eq!(moods[0].weights, [Vec3::new(0.0, 0.0, 0.5), Vec3::ONE]);
        assert_eq!((moods[0].air.rain, moods[0].air.snow), (0.5, 0.0));
        assert!(lights(&text.replace("rain", "frogs")).is_err());

        let plain = r#"{"layers": [{"name": "sky", "file": "a", "peak": 1.0}]}"#;
        assert_eq!(lights(plain).unwrap().1[0].weights, [Vec3::ONE]);
    }

    #[test]
    fn unusable_light_layers_are_errors() {
        let layer = r#"{"name": "sky", "file": "a", "peak": 1.0}"#;
        let lamp = r#"{"at": [0, 0, 0], "strength": [1, 1, 1]}"#;
        let bad = [
            r#"{"layers": 3}"#.to_string(),
            r#"{"layers": []}"#.to_string(),
            format!(r#"{{"layers": [{}]}}"#, [layer; MAX_LAYERS + 1].join(",")),
            format!(
                r#"{{"layers": [{{"name": "l", "file": "a", "peak": 1.0, "lamps": [{}]}}]}}"#,
                [lamp; MAX_LAMPS + 1].join(",")
            ),
            layer
                .replace("1.0", "-1.0")
                .replace('{', r#"{"layers": [{"#)
                + "]}",
            format!(
                r#"{{"layers": [{layer}], "moods": [{{"name": "m", "weights": {{"sun": [1, 1, 1]}}}}]}}"#
            ),
            format!(
                r#"{{"layers": [{layer}], "moods": [{{"name": "m", "weights": {{"sky": [-1, 1, 1]}}}}]}}"#
            ),
        ];
        for text in bad {
            assert!(lights(&text).is_err(), "accepted: {text}");
        }
        for (flicker, air) in [("0.2", "0.5"), ("40", "0"), ("0", "9e99"), ("0", "-0.1")] {
            let text = format!(
                r#"{{"layers": [{{"name": "sky", "file": "a", "peak": 1, "flicker": {flicker}}}],
                "moods": [{{"name": "m", "weights": {{}}, "air": {{"haze": {air}}}}}]}}"#
            );
            assert_eq!(lights(&text).is_ok(), air == "0.5", "{text}");
        }
        let plain = format!(r#"{{"layers": [{layer}]}}"#);
        let coarse = load_lights(&plain, &[0], |_| Ok(image::DynamicImage::new_rgb8(1, 1)));
        assert!(coarse.unwrap_err().contains("16-bit"));
    }

    #[test]
    fn doors_lead_to_neighbouring_rooms_and_one_way_out() {
        let text = r#"{"title": "Lounge", "doors":
            [{"to": "shop", "at": [2, 3], "out": [0, 2], "width": 1}]}"#;
        let found = load_surroundings(text, Path::new("/house/lounge")).unwrap();
        let doors = found.doors;
        assert_eq!(found.title, "Lounge");
        assert_eq!(doors[0].to, Path::new("/house/shop"));
        let step = |x0: f32, y0: f32, x1: f32, y1: f32| {
            // In Blender's axes, like the file.
            doors[0].crossed(Vec2::new(x0, -y0), Vec2::new(x1, -y1))
        };
        assert!(step(2.0, 2.99, 2.1, 3.01), "walking out");
        assert!(!step(2.1, 3.01, 2.0, 2.99), "walking in");
        assert!(!step(3.0, 2.99, 3.0, 3.01), "walking past the door");
        assert!(!step(2.0, 3.01, 2.0, 3.02), "already outside");

        for bad in ["../shop", "/shop", "..", ""] {
            let text = text.replace("shop", bad);
            let found = load_surroundings(&text, Path::new("/house/lounge"));
            assert!(found.is_err(), "{bad}");
        }
        let nowhere = text.replace("[0, 2]", "[0, 0]");
        assert!(load_surroundings(&nowhere, Path::new("/a")).is_err());
    }

    #[test]
    fn weather_comes_with_upright_boxes() {
        let text = r#"{"inside": {"low": [-3, -2, 0], "high": [3, 2, 2.9]}, "weather":
            [{"falls": "rain", "low": [-3, 2, -1], "high": [3, 4, 2.9]}]}"#;
        let read = |text: &str| load_surroundings(text, Path::new("/house/lounge"));
        let found = read(text).unwrap();
        let inside = found.inside.unwrap();
        assert_eq!(inside.low, Vec3::new(-3.0, 0.0, -2.0));
        assert_eq!(inside.high, Vec3::new(3.0, 2.9, 2.0));
        assert_eq!(found.weather[0].falling, Falling::Rain);
        assert_eq!(found.weather[0].space.low, Vec3::new(-3.0, -1.0, -4.0));

        assert!(read(&text.replace("rain", "frogs")).is_err());
        let one = r#"{"falls": "snow", "low": [0, 0, 0], "high": [1, 1, 1]}"#;
        let many = [one; MAX_WEATHER + 1].join(",");
        assert!(read(&format!(r#"{{"weather": [{many}]}}"#)).is_err());
        assert!(read("{}").unwrap().weather.is_empty());
    }

    #[test]
    fn a_missing_or_foreign_folder_is_an_error() {
        let dir = std::env::temp_dir().join(format!("octo-room-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let painting = dir.join("painting.png");
        assert!(load_room(&dir, &painting, false)
            .err()
            .unwrap()
            .contains("scene.json"));
        std::fs::write(dir.join("scene.json"), "{\"format\": \"other\"}").unwrap();
        assert!(load_room(&dir, &painting, false).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
