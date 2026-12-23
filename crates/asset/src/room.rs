//! Loads a painted room: the painting plus the passes the painted-room kit
//! exports (`tools/painted-room`). World space here is Y up, in metres.

use std::collections::HashMap;
use std::path::Path;

use glam::{Mat4, Vec3, Vec4};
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
}

#[derive(Deserialize)]
struct Scene {
    format: String,
    resolution: [u32; 2],
    camera: Camera,
    sun: Option<Sun>,
    depth: DepthRange,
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

/// Load the passes in `passes` and the painting made over them.
pub fn load_room(passes: &Path, painting: &Path) -> Result<Room, String> {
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

    let mut painting = sized(painting)?.into_rgba8().into_raw();
    flatten(&mut painting);
    let ids = sized(&passes.join("ids.png"))?.into_rgb8().into_raw();
    let normals = sized(&passes.join("normals.png"))?.into_rgb8().into_raw();
    let lit = sized(&passes.join("shadow.png"))?.into_luma8().into_raw();
    let (shadowed, shadow_tint) =
        paint_shadows(&painting, &ids, &normals, &lit, width as usize, to_sun);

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
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn a_missing_or_foreign_folder_is_an_error() {
        let dir = std::env::temp_dir().join(format!("octo-room-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let painting = dir.join("painting.png");
        assert!(load_room(&dir, &painting)
            .err()
            .unwrap()
            .contains("scene.json"));
        std::fs::write(dir.join("scene.json"), "{\"format\": \"other\"}").unwrap();
        assert!(load_room(&dir, &painting).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
