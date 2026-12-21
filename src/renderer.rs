use glam::{Mat4, Vec2, Vec3, Vec4};
use image::{imageops::flip_vertical_in_place, ImageBuffer, Rgb, RgbImage};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::str::FromStr;

const EPSILON: f32 = 1e-6;
const DEFAULT_BACKGROUND: Rgb<u8> = Rgb([18, 20, 24]);

/// Default direction from the scene toward the light, in world space:
/// upper right, in front of the model.
pub const DEFAULT_LIGHT_DIR: Vec3 = Vec3::new(1.0, 1.0, 1.0);

/// Fraction of direct diffuse light that remains inside a shadow.
const SHADOW_FLOOR: f32 = 0.35;

/// Fraction of the drawable frame (per side) left empty around the
/// normalized model, so default renders keep a margin.
const FRAME_MARGIN: f32 = 0.08;

/// Generated vertex normals smooth across an edge only when the two faces'
/// normals differ by less than this angle; sharper edges stay hard.
pub const SMOOTHING_CREASE_DEGREES: f32 = 60.0;

fn default_light_dir() -> Vec3 {
    DEFAULT_LIGHT_DIR.normalize()
}

/// Parsed face vertex: indices into vertex/texcoord/normal arrays (0-based).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceVertex {
    pub v: usize,
    pub vt: Option<usize>,
    pub vn: Option<usize>,
}

/// A parsed OBJ model.
#[derive(Clone, Debug)]
pub struct Model {
    pub vertices: Vec<Vec3>,
    pub texcoords: Vec<Vec2>,
    pub normals: Vec<Vec3>,
    pub faces: Vec<[FaceVertex; 3]>,
    pub materials: Vec<ObjMaterial>,
    pub face_materials: Vec<Option<usize>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObjMaterial {
    pub name: String,
    pub material: Material,
    pub diffuse_map: Option<PathBuf>,
    pub normal_map: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelBounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl ModelBounds {
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn radius(self) -> f32 {
        self.max.distance(self.center()).max(EPSILON)
    }
}

impl Model {
    /// Load an OBJ model with triangulated polygon faces and non-panicking errors.
    pub fn load(filename: impl AsRef<Path>) -> Result<Self, String> {
        load_obj(filename.as_ref())
    }

    /// Compatibility wrapper for older examples and benchmarks.
    pub fn from_file(filename: &str) -> Self {
        Self::load(filename)
            .unwrap_or_else(|err| panic!("failed to load OBJ '{}': {}", filename, err))
    }

    pub fn bounds(&self) -> Option<ModelBounds> {
        let mut iter = self.vertices.iter().copied();
        let first = iter.next()?;
        let mut min = first;
        let mut max = first;
        for v in iter {
            min = min.min(v);
            max = max.max(v);
        }
        Some(ModelBounds { min, max })
    }

    /// Geometric normal of a face. Faces wound counter-clockwise when seen
    /// from outside get an outward normal, which is the OBJ convention and
    /// what authored `vn` normals use.
    pub fn face_normal(&self, face_idx: usize) -> Vec3 {
        let face = self.faces[face_idx];
        let v0 = self.vertices[face[0].v];
        let v1 = self.vertices[face[1].v];
        let v2 = self.vertices[face[2].v];
        safe_normal((v1 - v0).cross(v2 - v0), Vec3::Z)
    }

    /// Give every face vertex that has no `vn` a smooth normal, using a
    /// crease angle: the normals of faces sharing the vertex's position are
    /// averaged, weighted by each face's angle at that corner, but only for
    /// faces within `SMOOTHING_CREASE_DEGREES` of this face. Sharper edges
    /// stay hard. Vertices with identical coordinates are welded, so meshes
    /// with duplicated seam vertices still shade smoothly across the seam.
    pub fn generate_missing_normals(&mut self) {
        self.generate_missing_normals_with_groups(None);
    }

    /// As `generate_missing_normals`, but when the OBJ file declared
    /// smoothing groups (`s`), they decide instead of the crease angle: a
    /// face smooths only with faces of its own group, and a face in no group
    /// (`s off` or `s 0`) stays flat. `groups` is indexed by face.
    fn generate_missing_normals_with_groups(&mut self, groups: Option<&[Option<u32>]>) {
        if self.faces.iter().flatten().all(|fv| fv.vn.is_some()) {
            return;
        }
        // Adding +0.0 turns -0.0 into +0.0, so "-0.000000" and "0.000000"
        // copies of a seam vertex weld together.
        let key = |v: Vec3| {
            [
                (v.x + 0.0).to_bits(),
                (v.y + 0.0).to_bits(),
                (v.z + 0.0).to_bits(),
            ]
        };
        let face_normals: Vec<Vec3> = (0..self.faces.len())
            .map(|face_idx| self.face_normal(face_idx))
            .collect();

        // Every face corner at each welded position, with its angle weight.
        let mut corners: HashMap<[u32; 3], Vec<(usize, f32)>> = HashMap::new();
        for (face_idx, face) in self.faces.iter().enumerate() {
            let p = face.map(|fv| self.vertices[fv.v]);
            for i in 0..3 {
                let (u, v) = (p[(i + 1) % 3] - p[i], p[(i + 2) % 3] - p[i]);
                let scale = u.length() * v.length();
                // Zero-area and sliver faces have no reliable normal: skip them.
                let angle = if scale > 0.0 && u.cross(v).length() > 1e-6 * scale {
                    (u.dot(v) / scale).clamp(-1.0, 1.0).acos()
                } else {
                    0.0
                };
                if angle.is_finite() && angle > 0.0 {
                    corners
                        .entry(key(p[i]))
                        .or_default()
                        .push((face_idx, angle));
                }
            }
        }

        let cos_crease = SMOOTHING_CREASE_DEGREES.to_radians().cos();
        let group_of = |face_idx: usize| groups.map(|g| g.get(face_idx).copied().flatten());
        let mut generated: HashMap<[u32; 3], usize> = HashMap::new();
        for face_idx in 0..self.faces.len() {
            let own = face_normals[face_idx];
            for vert_idx in 0..3 {
                if self.faces[face_idx][vert_idx].vn.is_some() {
                    continue;
                }
                let normal = match group_of(face_idx) {
                    // Smoothing groups declared, and this face is in none.
                    Some(None) => own,
                    own_group => {
                        let position = key(self.vertices[self.faces[face_idx][vert_idx].v]);
                        let sum = corners
                            .get(&position)
                            .into_iter()
                            .flatten()
                            .filter(|&&(other, _)| match own_group {
                                Some(group) => group_of(other) == Some(group),
                                None => face_normals[other].dot(own) >= cos_crease,
                            })
                            .map(|&(other, angle)| face_normals[other] * angle)
                            .sum::<Vec3>();
                        safe_normal(sum, own)
                    }
                };
                let normal_idx = *generated.entry(key(normal)).or_insert_with(|| {
                    self.normals.push(normal);
                    self.normals.len() - 1
                });
                self.faces[face_idx][vert_idx].vn = Some(normal_idx);
            }
        }
    }

    pub fn vertex_normal(&self, face_idx: usize, vert_idx: usize) -> Vec3 {
        let fv = self.faces[face_idx][vert_idx];
        fv.vn
            .map(|ni| safe_normal(self.normals[ni], self.face_normal(face_idx)))
            .unwrap_or_else(|| self.face_normal(face_idx))
    }
}

/// Legacy OBJ reader for backwards compatibility with benchmarks.
pub fn read_waveform_obj_file(filename: &str) -> (Vec<Vec3>, Vec<[i32; 3]>) {
    let model = Model::from_file(filename);
    let faces: Vec<[i32; 3]> = model
        .faces
        .iter()
        .map(|f| {
            [
                (f[0].v + 1) as i32,
                (f[1].v + 1) as i32,
                (f[2].v + 1) as i32,
            ]
        })
        .collect();
    (model.vertices, faces)
}

fn load_obj(path: &Path) -> Result<Model, String> {
    let file = File::open(path)
        .map_err(|err| format!("failed to open OBJ '{}': {}", path.display(), err))?;
    let reader = BufReader::new(file);

    let mut vertices = Vec::new();
    let mut texcoords = Vec::new();
    let mut normals = Vec::new();
    let mut faces = Vec::new();
    let mut mtllibs = Vec::new();
    let mut current_material: Option<String> = None;
    let mut face_material_names = Vec::new();
    // Smoothing groups (`s`): None is `s off` / `s 0`. Only used when the
    // file declares at least one.
    let mut current_group: Option<u32> = None;
    let mut declares_groups = false;
    let mut face_groups = Vec::new();

    for (line_idx, line_result) in reader.lines().enumerate() {
        let line_num = line_idx + 1;
        let line = line_result.map_err(|err| {
            format!(
                "{}:{}: failed to read line: {}",
                path.display(),
                line_num,
                err
            )
        })?;
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }

        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };

        match kind {
            "v" => {
                let x = parse_f32(parts.next(), path, line_num, "vertex x")?;
                let y = parse_f32(parts.next(), path, line_num, "vertex y")?;
                let z = parse_f32(parts.next(), path, line_num, "vertex z")?;
                vertices.push(Vec3::new(x, y, z));
            }
            "vt" => {
                let u = parse_f32(parts.next(), path, line_num, "texcoord u")?;
                let v = parse_f32(parts.next(), path, line_num, "texcoord v")?;
                texcoords.push(Vec2::new(u, v));
            }
            "vn" => {
                let x = parse_f32(parts.next(), path, line_num, "normal x")?;
                let y = parse_f32(parts.next(), path, line_num, "normal y")?;
                let z = parse_f32(parts.next(), path, line_num, "normal z")?;
                normals.push(safe_normal(Vec3::new(x, y, z), Vec3::Z));
            }
            "mtllib" => {
                let mtl = parts.next().ok_or_else(|| {
                    format!(
                        "{}:{}: mtllib requires a file path",
                        path.display(),
                        line_num
                    )
                })?;
                let base = path.parent().unwrap_or_else(|| Path::new(""));
                mtllibs.push(base.join(mtl));
            }
            "usemtl" => {
                let name = parts.next().ok_or_else(|| {
                    format!(
                        "{}:{}: usemtl requires a material name",
                        path.display(),
                        line_num
                    )
                })?;
                current_material = Some(name.to_string());
            }
            "s" => {
                declares_groups = true;
                current_group = parts
                    .next()
                    .and_then(|value| value.parse::<u32>().ok())
                    .filter(|&group| group != 0);
            }
            "f" => {
                let face_verts = parts
                    .map(|part| {
                        parse_face_vertex(
                            part,
                            vertices.len(),
                            texcoords.len(),
                            normals.len(),
                            path,
                            line_num,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if face_verts.len() < 3 {
                    return Err(format!(
                        "{}:{}: face has {} vertices; at least 3 are required",
                        path.display(),
                        line_num,
                        face_verts.len()
                    ));
                }
                for i in 1..face_verts.len() - 1 {
                    faces.push([face_verts[0], face_verts[i], face_verts[i + 1]]);
                    face_material_names.push(current_material.clone());
                    face_groups.push(current_group);
                }
            }
            _ => {}
        }
    }

    if vertices.is_empty() {
        return Err(format!("{}: OBJ contains no vertices", path.display()));
    }
    if faces.is_empty() {
        return Err(format!(
            "{}: OBJ contains no renderable faces",
            path.display()
        ));
    }

    let materials = load_mtl_libraries(&mtllibs)?;
    let material_indices = materials
        .iter()
        .enumerate()
        .map(|(idx, material)| (material.name.clone(), idx))
        .collect::<HashMap<_, _>>();
    let face_materials = face_material_names
        .into_iter()
        .map(|name| name.and_then(|name| material_indices.get(&name).copied()))
        .collect();

    let mut model = Model {
        vertices,
        texcoords,
        normals,
        faces,
        materials,
        face_materials,
    };
    model.generate_missing_normals_with_groups(declares_groups.then_some(face_groups.as_slice()));
    Ok(model)
}

fn load_mtl_libraries(paths: &[PathBuf]) -> Result<Vec<ObjMaterial>, String> {
    let mut materials = Vec::new();
    for path in paths {
        materials.extend(load_mtl(path)?);
    }
    Ok(materials)
}

fn load_mtl(path: &Path) -> Result<Vec<ObjMaterial>, String> {
    let file = File::open(path)
        .map_err(|err| format!("failed to open MTL '{}': {}", path.display(), err))?;
    let reader = BufReader::new(file);
    let mut materials = Vec::new();
    let mut current: Option<ObjMaterial> = None;
    let base = path.parent().unwrap_or_else(|| Path::new(""));

    for (line_idx, line_result) in reader.lines().enumerate() {
        let line_num = line_idx + 1;
        let line = line_result.map_err(|err| {
            format!(
                "{}:{}: failed to read line: {}",
                path.display(),
                line_num,
                err
            )
        })?;
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }

        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };

        match kind {
            "newmtl" => {
                if let Some(material) = current.take() {
                    materials.push(material);
                }
                let name = parts.next().ok_or_else(|| {
                    format!(
                        "{}:{}: newmtl requires a material name",
                        path.display(),
                        line_num
                    )
                })?;
                current = Some(ObjMaterial {
                    name: name.to_string(),
                    material: Material::default(),
                    diffuse_map: None,
                    normal_map: None,
                });
            }
            "Kd" => {
                let rgb = parse_mtl_rgb(&mut parts, path, line_num, "Kd")?;
                if let Some(material) = &mut current {
                    material.material.base_color = rgb;
                }
            }
            "Ka" => {
                let ambient = parse_mtl_scalar_or_rgb(&mut parts, path, line_num, "Ka")?;
                if let Some(material) = &mut current {
                    material.material.ambient = ambient;
                }
            }
            "Ks" => {
                let specular = parse_mtl_scalar_or_rgb(&mut parts, path, line_num, "Ks")?;
                if let Some(material) = &mut current {
                    material.material.specular = specular;
                }
            }
            "Ns" => {
                let shininess = parse_f32(parts.next(), path, line_num, "Ns")?;
                if let Some(material) = &mut current {
                    material.material.shininess = shininess.max(1.0);
                }
            }
            "d" => {
                let alpha = parse_f32(parts.next(), path, line_num, "d")?;
                if let Some(material) = &mut current {
                    material.material.alpha = alpha.clamp(0.0, 1.0);
                }
            }
            "Tr" => {
                let transparency = parse_f32(parts.next(), path, line_num, "Tr")?;
                if let Some(material) = &mut current {
                    material.material.alpha = (1.0 - transparency).clamp(0.0, 1.0);
                }
            }
            "map_Kd" => {
                if let Some(material) = &mut current {
                    material.diffuse_map = Some(base.join(parse_texture_map_path(parts)));
                }
            }
            "map_Bump" | "map_bump" | "bump" | "norm" | "map_Kn" => {
                if let Some(material) = &mut current {
                    material.normal_map = Some(base.join(parse_texture_map_path(parts)));
                }
            }
            _ => {}
        }
    }

    if let Some(material) = current {
        materials.push(material);
    }

    Ok(materials)
}

fn parse_mtl_rgb<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    path: &Path,
    line_num: usize,
    label: &str,
) -> Result<Rgb<u8>, String> {
    let r = parse_f32(parts.next(), path, line_num, label)?;
    let g = parse_f32(parts.next(), path, line_num, label)?;
    let b = parse_f32(parts.next(), path, line_num, label)?;
    Ok(Rgb([
        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
    ]))
}

fn parse_mtl_scalar_or_rgb<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    path: &Path,
    line_num: usize,
    label: &str,
) -> Result<f32, String> {
    let first = parse_f32(parts.next(), path, line_num, label)?;
    let rest = parts
        .map(|part| {
            part.parse::<f32>().map_err(|err| {
                format!(
                    "{}:{}: invalid {} value '{}': {}",
                    path.display(),
                    line_num,
                    label,
                    part,
                    err
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if rest.is_empty() {
        Ok(first.max(0.0))
    } else {
        let sum = first + rest.iter().copied().sum::<f32>();
        Ok((sum / (rest.len() as f32 + 1.0)).max(0.0))
    }
}

fn parse_texture_map_path<'a>(parts: impl Iterator<Item = &'a str>) -> PathBuf {
    let tokens = parts.collect::<Vec<_>>();
    let path = tokens
        .iter()
        .rev()
        .find(|token| !token.starts_with('-'))
        .copied()
        .unwrap_or("");
    PathBuf::from(path)
}

fn parse_f32(
    value: Option<&str>,
    path: &Path,
    line_num: usize,
    label: &str,
) -> Result<f32, String> {
    let value =
        value.ok_or_else(|| format!("{}:{}: missing {} value", path.display(), line_num, label))?;
    value.parse::<f32>().map_err(|err| {
        format!(
            "{}:{}: invalid {} value '{}': {}",
            path.display(),
            line_num,
            label,
            value,
            err
        )
    })
}

fn parse_face_vertex(
    value: &str,
    vertex_count: usize,
    texcoord_count: usize,
    normal_count: usize,
    path: &Path,
    line_num: usize,
) -> Result<FaceVertex, String> {
    let parts: Vec<&str> = value.split('/').collect();
    let v = resolve_obj_index(
        parts.first().copied().unwrap_or(""),
        vertex_count,
        path,
        line_num,
        "vertex",
    )?;
    let vt = match parts.get(1).copied() {
        Some("") | None => None,
        Some(raw) => Some(resolve_obj_index(
            raw,
            texcoord_count,
            path,
            line_num,
            "texcoord",
        )?),
    };
    let vn = match parts.get(2).copied() {
        Some("") | None => None,
        Some(raw) => Some(resolve_obj_index(
            raw,
            normal_count,
            path,
            line_num,
            "normal",
        )?),
    };
    Ok(FaceVertex { v, vt, vn })
}

fn resolve_obj_index(
    raw: &str,
    count: usize,
    path: &Path,
    line_num: usize,
    label: &str,
) -> Result<usize, String> {
    let index = raw.parse::<isize>().map_err(|err| {
        format!(
            "{}:{}: invalid {} index '{}': {}",
            path.display(),
            line_num,
            label,
            raw,
            err
        )
    })?;

    let resolved = if index > 0 {
        (index - 1) as usize
    } else if index < 0 {
        let relative = (-index) as usize;
        if relative > count {
            return Err(format!(
                "{}:{}: {} index '{}' references before the first item",
                path.display(),
                line_num,
                label,
                raw
            ));
        }
        count - relative
    } else {
        return Err(format!(
            "{}:{}: OBJ {} indices are 1-based; 0 is invalid",
            path.display(),
            line_num,
            label
        ));
    };

    if resolved >= count {
        return Err(format!(
            "{}:{}: {} index '{}' resolves to {}, but only {} {} values exist",
            path.display(),
            line_num,
            label,
            raw,
            resolved,
            count,
            label
        ));
    }

    Ok(resolved)
}

/// Normalize `v`, or return `fallback` when `v` is zero or not finite. The
/// test is relative, so vectors from tiny models still normalize.
fn safe_normal(v: Vec3, fallback: Vec3) -> Vec3 {
    v.try_normalize().unwrap_or(fallback)
}

fn put_pixel_checked(image: &mut RgbImage, x: i32, y: i32, colour: Rgb<u8>) {
    if x >= 0 && y >= 0 && x < image.width() as i32 && y < image.height() as i32 {
        *image.get_pixel_mut(x as u32, y as u32) = colour;
    }
}

fn write_fragment_checked(
    image: &mut RgbImage,
    x: i32,
    y: i32,
    fragment: Fragment,
    render_state: RenderState,
) {
    if x < 0 || y < 0 || x >= image.width() as i32 || y >= image.height() as i32 {
        return;
    }
    let dst = *image.get_pixel(x as u32, y as u32);
    *image.get_pixel_mut(x as u32, y as u32) =
        blend_fragment(dst, fragment, render_state.blend_mode);
}

pub fn blend_fragment(dst: Rgb<u8>, src: Fragment, blend_mode: BlendMode) -> Rgb<u8> {
    match blend_mode {
        BlendMode::Off => src.colour,
        BlendMode::Alpha => {
            let a = src.alpha.clamp(0.0, 1.0);
            Rgb([
                (src.colour[0] as f32 * a + dst[0] as f32 * (1.0 - a)).round() as u8,
                (src.colour[1] as f32 * a + dst[1] as f32 * (1.0 - a)).round() as u8,
                (src.colour[2] as f32 * a + dst[2] as f32 * (1.0 - a)).round() as u8,
            ])
        }
        BlendMode::Additive => {
            let a = src.alpha.clamp(0.0, 1.0);
            Rgb([
                (dst[0] as f32 + src.colour[0] as f32 * a).clamp(0.0, 255.0) as u8,
                (dst[1] as f32 + src.colour[1] as f32 * a).clamp(0.0, 255.0) as u8,
                (dst[2] as f32 + src.colour[2] as f32 * a).clamp(0.0, 255.0) as u8,
            ])
        }
    }
}

pub fn draw_line(
    mut x1: i32,
    mut y1: i32,
    mut x2: i32,
    mut y2: i32,
    image: &mut RgbImage,
    colour: Rgb<u8>,
) {
    let mut steep = false;
    if i32::abs(x1 - x2) < i32::abs(y1 - y2) {
        steep = true;
        std::mem::swap(&mut x1, &mut y1);
        std::mem::swap(&mut x2, &mut y2);
    }
    if x1 > x2 {
        std::mem::swap(&mut x1, &mut x2);
        std::mem::swap(&mut y1, &mut y2);
    }

    let dx = x2 - x1;
    let derror2 = i32::abs(y2 - y1) * 2;
    let mut error2 = 0;
    let mut y = y1;
    for x in x1..=x2 {
        if steep {
            put_pixel_checked(image, y, x, colour);
        } else {
            put_pixel_checked(image, x, y, colour);
        }
        error2 += derror2;
        if dx != 0 && error2 > dx {
            y += if y2 > y1 { 1 } else { -1 };
            error2 -= dx * 2;
        }
    }
}

fn draw_line_with_state(
    mut x1: i32,
    mut y1: i32,
    mut x2: i32,
    mut y2: i32,
    image: &mut RgbImage,
    colour: Rgb<u8>,
    render_state: RenderState,
) {
    if !render_state.color_write {
        return;
    }

    let mut steep = false;
    if i32::abs(x1 - x2) < i32::abs(y1 - y2) {
        steep = true;
        std::mem::swap(&mut x1, &mut y1);
        std::mem::swap(&mut x2, &mut y2);
    }
    if x1 > x2 {
        std::mem::swap(&mut x1, &mut x2);
        std::mem::swap(&mut y1, &mut y2);
    }

    let dx = x2 - x1;
    let derror2 = i32::abs(y2 - y1) * 2;
    let mut error2 = 0;
    let mut y = y1;
    for x in x1..=x2 {
        let (px, py) = if steep { (y, x) } else { (x, y) };
        if render_state
            .scissor
            .map(|scissor| scissor.contains(px, py))
            .unwrap_or(true)
        {
            put_pixel_checked(image, px, py, colour);
        }
        error2 += derror2;
        if dx != 0 && error2 > dx {
            y += if y2 > y1 { 1 } else { -1 };
            error2 -= dx * 2;
        }
    }
}

pub fn perspective_correct_barycentric(bc: Vec3, reciprocal_w: [f32; 3]) -> Vec3 {
    let weighted = Vec3::new(
        bc.x * reciprocal_w[0],
        bc.y * reciprocal_w[1],
        bc.z * reciprocal_w[2],
    );
    let sum = weighted.x + weighted.y + weighted.z;
    if sum.abs() < EPSILON {
        bc
    } else {
        weighted / sum
    }
}

pub fn triangle(v0: Vec2, v1: Vec2, v2: Vec2, image: &mut RgbImage, colour: Rgb<u8>) {
    let (width, height) = image.dimensions();
    let min_x = v0.x.min(v1.x).min(v2.x).floor().max(0.0) as i32;
    let max_x = v0.x.max(v1.x).max(v2.x).ceil().min(width as f32 - 1.0) as i32;
    let min_y = v0.y.min(v1.y).min(v2.y).floor().max(0.0) as i32;
    let max_y = v0.y.max(v1.y).max(v2.y).ceil().min(height as f32 - 1.0) as i32;
    let Some(coverage) = TriangleCoverage::new(v0, v1, v2) else {
        return;
    };

    for x in min_x..=max_x {
        for y in min_y..=max_y {
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            if coverage.barycentric(p).is_some() {
                put_pixel_checked(image, x, y, colour);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TriangleCoverage {
    a: Vec2,
    b: Vec2,
    c: Vec2,
    sign: f32,
    inv_area: f32,
    top_left: [bool; 3],
}

impl TriangleCoverage {
    fn new(a: Vec2, b: Vec2, c: Vec2) -> Option<Self> {
        let area = edge_function(a, b, c);
        if area.abs() < EPSILON {
            return None;
        }
        Some(Self {
            a,
            b,
            c,
            sign: if area > 0.0 { 1.0 } else { -1.0 },
            inv_area: 1.0 / area,
            top_left: [
                is_top_left_edge(b, c),
                is_top_left_edge(c, a),
                is_top_left_edge(a, b),
            ],
        })
    }

    fn barycentric(&self, p: Vec2) -> Option<Vec3> {
        let e0 = edge_function(self.b, self.c, p);
        let e1 = edge_function(self.c, self.a, p);
        let e2 = edge_function(self.a, self.b, p);
        if edge_is_inside(e0 * self.sign, self.top_left[0])
            && edge_is_inside(e1 * self.sign, self.top_left[1])
            && edge_is_inside(e2 * self.sign, self.top_left[2])
        {
            Some(Vec3::new(
                e0 * self.inv_area,
                e1 * self.inv_area,
                e2 * self.inv_area,
            ))
        } else {
            None
        }
    }
}

#[cfg(test)]
fn point_in_triangle_top_left(a: Vec2, b: Vec2, c: Vec2, p: Vec2) -> bool {
    TriangleCoverage::new(a, b, c)
        .and_then(|coverage| coverage.barycentric(p))
        .is_some()
}

fn edge_function(a: Vec2, b: Vec2, p: Vec2) -> f32 {
    (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x)
}

fn is_top_left_edge(a: Vec2, b: Vec2) -> bool {
    let edge = b - a;
    edge.y > 0.0 || (edge.y.abs() < EPSILON && edge.x < 0.0)
}

fn edge_is_inside(value: f32, top_left: bool) -> bool {
    value > EPSILON || (top_left && value.abs() <= EPSILON)
}

// --- Transformation matrices ---

pub fn viewport(x: f32, y: f32, w: f32, h: f32, depth: f32) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(w / 2.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, h / 2.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, depth / 2.0, 0.0),
        Vec4::new(x + w / 2.0, y + h / 2.0, depth / 2.0, 1.0),
    )
}

pub fn projection(coeff: f32) -> Mat4 {
    let mut m = Mat4::IDENTITY;
    *m.col_mut(2) = Vec4::new(0.0, 0.0, 1.0, coeff);
    m
}

pub fn lookat(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let z = safe_normal(eye - center, Vec3::Z);
    let x = safe_normal(up.cross(z), Vec3::X);
    let y = safe_normal(z.cross(x), Vec3::Y);

    let mut m = Mat4::IDENTITY;
    for i in 0..3 {
        *m.col_mut(i) = Vec4::new(x[i], y[i], z[i], 0.0);
    }
    m.col_mut(3)[0] = -x.dot(eye);
    m.col_mut(3)[1] = -y.dot(eye);
    m.col_mut(3)[2] = -z.dot(eye);
    m
}

pub fn transform_point(m: &Mat4, v: Vec3) -> Vec3 {
    let v4 = *m * Vec4::new(v.x, v.y, v.z, 1.0);
    Vec3::new(v4.x / v4.w, v4.y / v4.w, v4.z / v4.w)
}

pub fn transform_vector(m: &Mat4, v: Vec3) -> Vec3 {
    let v4 = *m * Vec4::new(v.x, v.y, v.z, 0.0);
    Vec3::new(v4.x, v4.y, v4.z)
}

fn transform_homogeneous(m: &Mat4, v: Vec3) -> Vec4 {
    *m * Vec4::new(v.x, v.y, v.z, 1.0)
}

// --- Shader system ---

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fragment {
    pub colour: Rgb<u8>,
    pub alpha: f32,
}

impl Fragment {
    pub fn new(colour: Rgb<u8>, alpha: f32) -> Self {
        Fragment {
            colour,
            alpha: alpha.clamp(0.0, 1.0),
        }
    }

    pub fn opaque(colour: Rgb<u8>) -> Self {
        Fragment { colour, alpha: 1.0 }
    }
}

/// Shader trait: vertex shader transforms vertices, fragment shader computes pixel colors.
pub trait Shader {
    /// Process vertex `vert_idx` (0..3) of face `face_idx`. Returns screen-space position.
    fn vertex(&mut self, face_idx: usize, vert_idx: usize) -> Vec3;
    /// Compute fragment color given barycentric coordinates. Return None to discard.
    fn fragment(&self, bc: Vec3) -> Option<Fragment>;
    /// Called before a face's vertices with that face's material (OBJ `usemtl`).
    /// Shaders that ignore materials can keep the default no-op.
    fn set_material(&mut self, _material: Material) {}
}

/// Rasterize a triangle using a shader, with z-buffer.
pub fn triangle_shader(
    screen_coords: &[Vec3; 3],
    shader: &dyn Shader,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
) {
    triangle_shader_perspective(screen_coords, [1.0, 1.0, 1.0], shader, zbuffer, image);
}

/// Rasterize with perspective-correct interpolation for fragment varyings.
pub fn triangle_shader_perspective(
    screen_coords: &[Vec3; 3],
    reciprocal_w: [f32; 3],
    shader: &dyn Shader,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
) {
    triangle_shader_perspective_with_state(
        screen_coords,
        reciprocal_w,
        shader,
        zbuffer,
        image,
        DepthState::default(),
    );
}

pub fn triangle_shader_perspective_with_state(
    screen_coords: &[Vec3; 3],
    reciprocal_w: [f32; 3],
    shader: &dyn Shader,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
    depth_state: DepthState,
) {
    let state = RenderState {
        depth: depth_state,
        ..RenderState::default()
    };
    triangle_shader_perspective_with_render_state(
        screen_coords,
        identity_source_barycentric(),
        reciprocal_w,
        shader,
        zbuffer,
        image,
        state,
    );
}

/// Rasterize one (possibly clipped) primitive.
///
/// `reciprocal_w` holds 1/w of the primitive's own vertices, and
/// `source_barycentric` places each of those vertices inside the original,
/// unclipped face. Barycentrics are first made perspective-correct within
/// the primitive and only then mapped back to the source face, so varyings
/// stay correct when clipping has replaced a face's vertices.
fn triangle_shader_perspective_with_render_state(
    screen_coords: &[Vec3; 3],
    source_barycentric: [Vec3; 3],
    reciprocal_w: [f32; 3],
    shader: &dyn Shader,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
    render_state: RenderState,
) {
    let (width, height) = image.dimensions();
    let v0 = screen_coords[0];
    let v1 = screen_coords[1];
    let v2 = screen_coords[2];
    let Some(coverage) = TriangleCoverage::new(v0.truncate(), v1.truncate(), v2.truncate()) else {
        return;
    };

    let Some((min_x, max_x, min_y, max_y)) =
        raster_bounds(screen_coords, width, height, render_state.scissor)
    else {
        return;
    };

    for x in min_x..=max_x {
        for y in min_y..=max_y {
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            if let Some(bc) = coverage.barycentric(p) {
                let z = bc.x * v0.z + bc.y * v1.z + bc.z * v2.z;
                let idx = x as usize + y as usize * width as usize;
                if depth_passes(z, zbuffer[idx], render_state.depth) {
                    let corrected = perspective_correct_barycentric(bc, reciprocal_w);
                    let source_bc = source_barycentric[0] * corrected.x
                        + source_barycentric[1] * corrected.y
                        + source_barycentric[2] * corrected.z;
                    if let Some(fragment) = shader.fragment(source_bc) {
                        if render_state.depth.write_enabled {
                            zbuffer[idx] = z;
                        }
                        if render_state.color_write {
                            write_fragment_checked(image, x, y, fragment, render_state);
                        }
                    }
                }
            }
        }
    }
}

/// Rasterize a filled triangle with z-buffer support (non-shader version).
pub fn triangle_zbuf(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
    colour: Rgb<u8>,
) {
    triangle_zbuf_with_state(v0, v1, v2, zbuffer, image, colour, DepthState::default());
}

pub fn triangle_zbuf_with_state(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
    colour: Rgb<u8>,
    depth_state: DepthState,
) {
    let state = RenderState {
        depth: depth_state,
        ..RenderState::default()
    };
    triangle_zbuf_with_render_state(v0, v1, v2, zbuffer, image, Fragment::opaque(colour), state);
}

fn triangle_zbuf_with_render_state(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
    fragment: Fragment,
    render_state: RenderState,
) {
    let (width, height) = image.dimensions();
    let coords = [v0, v1, v2];
    let Some(coverage) = TriangleCoverage::new(v0.truncate(), v1.truncate(), v2.truncate()) else {
        return;
    };
    let Some((min_x, max_x, min_y, max_y)) =
        raster_bounds(&coords, width, height, render_state.scissor)
    else {
        return;
    };

    for x in min_x..=max_x {
        for y in min_y..=max_y {
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            if let Some(bc) = coverage.barycentric(p) {
                let z = bc.x * v0.z + bc.y * v1.z + bc.z * v2.z;
                let idx = x as usize + y as usize * width as usize;
                if depth_passes(z, zbuffer[idx], render_state.depth) {
                    if render_state.depth.write_enabled {
                        zbuffer[idx] = z;
                    }
                    if render_state.color_write {
                        write_fragment_checked(image, x, y, fragment, render_state);
                    }
                }
            }
        }
    }
}

fn depth_passes(z: f32, current: f32, depth_state: DepthState) -> bool {
    !depth_state.test_enabled || z > current
}

fn identity_source_barycentric() -> [Vec3; 3] {
    [Vec3::X, Vec3::Y, Vec3::Z]
}

fn raster_bounds(
    screen_coords: &[Vec3; 3],
    width: u32,
    height: u32,
    scissor: Option<ScissorRect>,
) -> Option<(i32, i32, i32, i32)> {
    let mut min_x = screen_coords[0]
        .x
        .min(screen_coords[1].x)
        .min(screen_coords[2].x)
        .floor()
        .max(0.0) as i32;
    let mut max_x = screen_coords[0]
        .x
        .max(screen_coords[1].x)
        .max(screen_coords[2].x)
        .ceil()
        .min(width as f32 - 1.0) as i32;
    let mut min_y = screen_coords[0]
        .y
        .min(screen_coords[1].y)
        .min(screen_coords[2].y)
        .floor()
        .max(0.0) as i32;
    let mut max_y = screen_coords[0]
        .y
        .max(screen_coords[1].y)
        .max(screen_coords[2].y)
        .ceil()
        .min(height as f32 - 1.0) as i32;

    if let Some(scissor) = scissor {
        if scissor.width == 0 || scissor.height == 0 {
            return None;
        }
        min_x = min_x.max(scissor.x as i32);
        min_y = min_y.max(scissor.y as i32);
        max_x = max_x.min((scissor.x + scissor.width - 1) as i32);
        max_y = max_y.min((scissor.y + scissor.height - 1) as i32);
    }

    (min_x <= max_x && min_y <= max_y).then_some((min_x, max_x, min_y, max_y))
}

// --- Built-in shaders ---
//
// Lighting is evaluated in view space: the eye sits at the origin, normals
// are moved by the inverse transpose of the model-view matrix, and
// `light_dir` is the direction from the surface toward the light, already
// rotated into view space by `render_model`.

/// Diffuse (n.l) and Blinn-Phong specular terms for one surface point. All
/// vectors are in view space; `light` points from the surface to the light.
fn blinn_phong(normal: Vec3, light: Vec3, view_pos: Vec3, shininess: f32) -> (f32, f32) {
    let n_dot_l = normal.dot(light);
    if n_dot_l <= 0.0 {
        return (0.0, 0.0);
    }
    let to_eye = safe_normal(-view_pos, Vec3::Z);
    let half = safe_normal(light + to_eye, normal);
    let specular = normal.dot(half).max(0.0).powf(shininess.max(1.0));
    (n_dot_l, specular)
}

fn normal_matrix(model_view: Mat4) -> Mat4 {
    model_view.inverse().transpose()
}

fn interpolate<T>(values: [T; 3], bc: Vec3) -> T
where
    T: Copy + std::ops::Mul<f32, Output = T> + std::ops::Add<Output = T>,
{
    values[0] * bc.x + values[1] * bc.y + values[2] * bc.z
}

/// Gouraud shader: per-vertex diffuse and specular lighting interpolated
/// across the triangle.
pub struct GouraudShader<'a> {
    pub model: &'a Model,
    pub transform: Mat4,
    pub model_view: Mat4,
    /// Direction toward the light, in view space.
    pub light_dir: Vec3,
    pub material: Material,
    pub varying_intensity: [f32; 3],
    pub varying_specular: [f32; 3],
    normal_matrix: Mat4,
}

impl<'a> GouraudShader<'a> {
    pub fn new(
        model: &'a Model,
        transform: Mat4,
        model_view: Mat4,
        light_dir: Vec3,
        material: Material,
    ) -> Self {
        GouraudShader {
            model,
            transform,
            model_view,
            light_dir: safe_normal(light_dir, default_light_dir()),
            material,
            varying_intensity: [0.0; 3],
            varying_specular: [0.0; 3],
            normal_matrix: normal_matrix(model_view),
        }
    }
}

impl Shader for GouraudShader<'_> {
    fn vertex(&mut self, face_idx: usize, vert_idx: usize) -> Vec3 {
        let face = &self.model.faces[face_idx];
        let v = self.model.vertices[face[vert_idx].v];
        let normal = self.model.vertex_normal(face_idx, vert_idx);
        let n = safe_normal(transform_vector(&self.normal_matrix, normal), Vec3::Z);
        let view_pos = transform_point(&self.model_view, v);
        let (diffuse, specular) = blinn_phong(n, self.light_dir, view_pos, self.material.shininess);
        self.varying_intensity[vert_idx] = diffuse;
        self.varying_specular[vert_idx] = specular;

        transform_point(&self.transform, v)
    }

    fn fragment(&self, bc: Vec3) -> Option<Fragment> {
        let colour = shade_material(
            self.material.base_color,
            self.material,
            interpolate(self.varying_intensity, bc),
            interpolate(self.varying_specular, bc),
        );
        Some(Fragment::new(colour, self.material.alpha))
    }

    fn set_material(&mut self, material: Material) {
        self.material = material;
    }
}

/// Texture-mapped shader with Gouraud lighting and optional diffuse texture.
pub struct TextureShader<'a> {
    pub model: &'a Model,
    pub transform: Mat4,
    pub model_view: Mat4,
    /// Direction toward the light, in view space.
    pub light_dir: Vec3,
    pub diffuse: Option<&'a RgbImage>,
    pub diffuse_mipmaps: Option<&'a [RgbImage]>,
    pub sampler: TextureSampler,
    pub material: Material,
    pub varying_intensity: [f32; 3],
    pub varying_specular: [f32; 3],
    pub varying_uv: [Vec2; 3],
    pub varying_screen_pos: [Vec2; 3],
    normal_matrix: Mat4,
}

impl<'a> TextureShader<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'a Model,
        transform: Mat4,
        model_view: Mat4,
        light_dir: Vec3,
        diffuse: Option<&'a RgbImage>,
        diffuse_mipmaps: Option<&'a [RgbImage]>,
        sampler: TextureSampler,
        material: Material,
    ) -> Self {
        TextureShader {
            model,
            transform,
            model_view,
            light_dir: safe_normal(light_dir, default_light_dir()),
            diffuse,
            diffuse_mipmaps,
            sampler,
            material,
            varying_intensity: [0.0; 3],
            varying_specular: [0.0; 3],
            varying_uv: [Vec2::ZERO; 3],
            varying_screen_pos: [Vec2::ZERO; 3],
            normal_matrix: normal_matrix(model_view),
        }
    }
}

impl Shader for TextureShader<'_> {
    fn vertex(&mut self, face_idx: usize, vert_idx: usize) -> Vec3 {
        let face = &self.model.faces[face_idx];
        let v = self.model.vertices[face[vert_idx].v];

        self.varying_uv[vert_idx] = face[vert_idx]
            .vt
            .map(|ti| self.model.texcoords[ti])
            .unwrap_or(Vec2::ZERO);

        let normal = self.model.vertex_normal(face_idx, vert_idx);
        let n = safe_normal(transform_vector(&self.normal_matrix, normal), Vec3::Z);
        let view_pos = transform_point(&self.model_view, v);
        let (diffuse, specular) = blinn_phong(n, self.light_dir, view_pos, self.material.shininess);
        self.varying_intensity[vert_idx] = diffuse;
        self.varying_specular[vert_idx] = specular;

        let screen = transform_point(&self.transform, v);
        self.varying_screen_pos[vert_idx] = screen.truncate();
        screen
    }

    fn fragment(&self, bc: Vec3) -> Option<Fragment> {
        let base = if let Some(tex) = self.diffuse {
            tint_rgb(
                sample_texture_with_mipmaps(
                    tex,
                    self.diffuse_mipmaps,
                    interpolate(self.varying_uv, bc),
                    self.sampler,
                    triangle_lod(
                        self.varying_uv,
                        self.varying_screen_pos,
                        tex.width(),
                        tex.height(),
                    ),
                ),
                self.material.base_color,
            )
        } else {
            self.material.base_color
        };
        Some(Fragment::new(
            shade_material(
                base,
                self.material,
                interpolate(self.varying_intensity, bc),
                interpolate(self.varying_specular, bc),
            ),
            self.material.alpha,
        ))
    }

    fn set_material(&mut self, material: Material) {
        self.material = material;
    }
}

/// Normal mapping shader: per-pixel lighting with a tangent-space normal map,
/// built on the interpolated vertex normal.
pub struct NormalMapShader<'a> {
    pub model: &'a Model,
    pub transform: Mat4,
    pub model_view: Mat4,
    /// Direction toward the light, in view space.
    pub light_dir: Vec3,
    pub diffuse: Option<&'a RgbImage>,
    pub normal_map: &'a RgbImage,
    pub diffuse_mipmaps: Option<&'a [RgbImage]>,
    pub normal_mipmaps: Option<&'a [RgbImage]>,
    pub sampler: TextureSampler,
    pub material: Material,
    pub varying_uv: [Vec2; 3],
    pub varying_pos: [Vec3; 3],
    pub varying_normal: [Vec3; 3],
    pub varying_view_pos: [Vec3; 3],
    pub varying_screen_pos: [Vec2; 3],
    normal_matrix: Mat4,
}

impl<'a> NormalMapShader<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'a Model,
        transform: Mat4,
        model_view: Mat4,
        light_dir: Vec3,
        diffuse: Option<&'a RgbImage>,
        normal_map: &'a RgbImage,
        diffuse_mipmaps: Option<&'a [RgbImage]>,
        normal_mipmaps: Option<&'a [RgbImage]>,
        sampler: TextureSampler,
        material: Material,
    ) -> Self {
        NormalMapShader {
            model,
            transform,
            model_view,
            light_dir: safe_normal(light_dir, default_light_dir()),
            diffuse,
            normal_map,
            diffuse_mipmaps,
            normal_mipmaps,
            sampler,
            material,
            varying_uv: [Vec2::ZERO; 3],
            varying_pos: [Vec3::ZERO; 3],
            varying_normal: [Vec3::Z; 3],
            varying_view_pos: [Vec3::ZERO; 3],
            varying_screen_pos: [Vec2::ZERO; 3],
            normal_matrix: normal_matrix(model_view),
        }
    }

    /// Perturb the interpolated surface normal (model space) by the
    /// tangent-space normal-map sample, using the triangle's UV gradients.
    fn mapped_normal(&self, surface_normal: Vec3, tangent_normal: Vec3) -> Vec3 {
        let dp1 = self.varying_pos[1] - self.varying_pos[0];
        let dp2 = self.varying_pos[2] - self.varying_pos[0];
        let duv1 = self.varying_uv[1] - self.varying_uv[0];
        let duv2 = self.varying_uv[2] - self.varying_uv[0];
        let det = duv1.x * duv2.y - duv1.y * duv2.x;
        if det.abs() < 1e-10 {
            return surface_normal;
        }
        let inv_det = 1.0 / det;
        let raw_tangent = (dp1 * duv2.y - dp2 * duv1.y) * inv_det;
        let raw_bitangent = (dp2 * duv1.x - dp1 * duv2.x) * inv_det;
        // Gram-Schmidt against the smooth normal, keeping the UV handedness.
        let tangent = safe_normal(
            raw_tangent - surface_normal * surface_normal.dot(raw_tangent),
            Vec3::X,
        );
        let mut bitangent = surface_normal.cross(tangent);
        if bitangent.dot(raw_bitangent) < 0.0 {
            bitangent = -bitangent;
        }
        safe_normal(
            tangent * tangent_normal.x
                + bitangent * tangent_normal.y
                + surface_normal * tangent_normal.z,
            surface_normal,
        )
    }
}

impl Shader for NormalMapShader<'_> {
    fn vertex(&mut self, face_idx: usize, vert_idx: usize) -> Vec3 {
        let face = &self.model.faces[face_idx];
        let v = self.model.vertices[face[vert_idx].v];
        self.varying_pos[vert_idx] = v;
        self.varying_normal[vert_idx] = self.model.vertex_normal(face_idx, vert_idx);
        self.varying_view_pos[vert_idx] = transform_point(&self.model_view, v);
        self.varying_uv[vert_idx] = face[vert_idx]
            .vt
            .map(|ti| self.model.texcoords[ti])
            .unwrap_or(Vec2::ZERO);

        let screen = transform_point(&self.transform, v);
        self.varying_screen_pos[vert_idx] = screen.truncate();
        screen
    }

    fn fragment(&self, bc: Vec3) -> Option<Fragment> {
        let uv = interpolate(self.varying_uv, bc);

        let normal_lod = triangle_lod(
            self.varying_uv,
            self.varying_screen_pos,
            self.normal_map.width(),
            self.normal_map.height(),
        );
        let np = sample_texture_with_mipmaps(
            self.normal_map,
            self.normal_mipmaps,
            uv,
            self.sampler,
            normal_lod,
        );
        let tangent_normal = Vec3::new(
            np[0] as f32 / 255.0 * 2.0 - 1.0,
            np[1] as f32 / 255.0 * 2.0 - 1.0,
            np[2] as f32 / 255.0 * 2.0 - 1.0,
        );

        let face_normal = safe_normal(
            (self.varying_pos[1] - self.varying_pos[0])
                .cross(self.varying_pos[2] - self.varying_pos[0]),
            Vec3::Z,
        );
        let surface_normal = safe_normal(interpolate(self.varying_normal, bc), face_normal);
        let model_normal = self.mapped_normal(surface_normal, tangent_normal);
        let n = safe_normal(transform_vector(&self.normal_matrix, model_normal), Vec3::Z);
        let (diffuse, specular) = blinn_phong(
            n,
            self.light_dir,
            interpolate(self.varying_view_pos, bc),
            self.material.shininess,
        );

        let base = self
            .diffuse
            .map(|tex| {
                tint_rgb(
                    sample_texture_with_mipmaps(
                        tex,
                        self.diffuse_mipmaps,
                        uv,
                        self.sampler,
                        triangle_lod(
                            self.varying_uv,
                            self.varying_screen_pos,
                            tex.width(),
                            tex.height(),
                        ),
                    ),
                    self.material.base_color,
                )
            })
            .unwrap_or(self.material.base_color);
        Some(Fragment::new(
            shade_material(base, self.material, diffuse, specular),
            self.material.alpha,
        ))
    }

    fn set_material(&mut self, material: Material) {
        self.material = material;
    }
}

/// Normal visualization shader for debug output and no-texture assets.
pub struct NormalDebugShader<'a> {
    pub model: &'a Model,
    pub transform: Mat4,
    pub model_view: Mat4,
    pub varying_normal: [Vec3; 3],
    normal_matrix: Mat4,
}

impl<'a> NormalDebugShader<'a> {
    pub fn new(model: &'a Model, transform: Mat4, model_view: Mat4) -> Self {
        NormalDebugShader {
            model,
            transform,
            model_view,
            varying_normal: [Vec3::Z; 3],
            normal_matrix: normal_matrix(model_view),
        }
    }
}

impl Shader for NormalDebugShader<'_> {
    fn vertex(&mut self, face_idx: usize, vert_idx: usize) -> Vec3 {
        let face = &self.model.faces[face_idx];
        let v = self.model.vertices[face[vert_idx].v];
        let normal = self.model.vertex_normal(face_idx, vert_idx);
        self.varying_normal[vert_idx] =
            safe_normal(transform_vector(&self.normal_matrix, normal), Vec3::Z);
        transform_point(&self.transform, v)
    }

    fn fragment(&self, bc: Vec3) -> Option<Fragment> {
        let normal = safe_normal(interpolate(self.varying_normal, bc), Vec3::Z);
        Some(Fragment::opaque(Rgb([
            ((normal.x * 0.5 + 0.5) * 255.0) as u8,
            ((normal.y * 0.5 + 0.5) * 255.0) as u8,
            ((normal.z * 0.5 + 0.5) * 255.0) as u8,
        ])))
    }
}

// --- Shadow mapping ---

/// Depth-only shader for building shadow maps (renders from light's POV).
pub struct DepthShader<'a> {
    pub model: &'a Model,
    pub transform: Mat4,
}

impl Shader for DepthShader<'_> {
    fn vertex(&mut self, face_idx: usize, vert_idx: usize) -> Vec3 {
        let v = self.model.vertices[self.model.faces[face_idx][vert_idx].v];
        transform_point(&self.transform, v)
    }

    fn fragment(&self, _bc: Vec3) -> Option<Fragment> {
        Some(Fragment::opaque(Rgb([255, 255, 255])))
    }
}

/// Shadow-mapped Gouraud shader: combines Gouraud shading with shadow map lookup.
pub struct ShadowShader<'a> {
    pub model: &'a Model,
    pub transform: Mat4,
    pub model_view: Mat4,
    pub shadow_transform: Mat4,
    /// Direction toward the light, in view space.
    pub light_dir: Vec3,
    pub shadow_buffer: &'a [f32],
    pub shadow_width: u32,
    pub shadow_height: u32,
    pub shadow_options: ShadowOptions,
    pub material: Material,
    pub varying_intensity: [f32; 3],
    pub varying_specular: [f32; 3],
    pub varying_world_pos: [Vec3; 3],
    normal_matrix: Mat4,
}

impl<'a> ShadowShader<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'a Model,
        transform: Mat4,
        model_view: Mat4,
        shadow_transform: Mat4,
        light_dir: Vec3,
        shadow_buffer: &'a [f32],
        shadow_width: u32,
        shadow_height: u32,
        shadow_options: ShadowOptions,
        material: Material,
    ) -> Self {
        ShadowShader {
            model,
            transform,
            model_view,
            shadow_transform,
            light_dir: safe_normal(light_dir, default_light_dir()),
            shadow_buffer,
            shadow_width,
            shadow_height,
            shadow_options,
            material,
            varying_intensity: [0.0; 3],
            varying_specular: [0.0; 3],
            varying_world_pos: [Vec3::ZERO; 3],
            normal_matrix: normal_matrix(model_view),
        }
    }
}

impl Shader for ShadowShader<'_> {
    fn vertex(&mut self, face_idx: usize, vert_idx: usize) -> Vec3 {
        let face = &self.model.faces[face_idx];
        let v = self.model.vertices[face[vert_idx].v];
        self.varying_world_pos[vert_idx] = v;

        let normal = self.model.vertex_normal(face_idx, vert_idx);
        let n = safe_normal(transform_vector(&self.normal_matrix, normal), Vec3::Z);
        let view_pos = transform_point(&self.model_view, v);
        let (diffuse, specular) = blinn_phong(n, self.light_dir, view_pos, self.material.shininess);
        self.varying_intensity[vert_idx] = diffuse;
        self.varying_specular[vert_idx] = specular;

        transform_point(&self.transform, v)
    }

    fn fragment(&self, bc: Vec3) -> Option<Fragment> {
        let intensity = interpolate(self.varying_intensity, bc);
        let specular = interpolate(self.varying_specular, bc);

        // Surfaces turned away from the light get no direct light to block.
        let visibility = if intensity > 0.0 || specular > 0.0 {
            let world_pos = interpolate(self.varying_world_pos, bc);
            sample_shadow(
                self.shadow_buffer,
                self.shadow_width,
                self.shadow_height,
                transform_point(&self.shadow_transform, world_pos),
                self.shadow_options,
            )
        } else {
            1.0
        };

        Some(Fragment::new(
            shade_material(
                self.material.base_color,
                self.material,
                intensity * (SHADOW_FLOOR + (1.0 - SHADOW_FLOOR) * visibility),
                specular * visibility,
            ),
            self.material.alpha,
        ))
    }

    fn set_material(&mut self, material: Material) {
        self.material = material;
    }
}

/// Fraction of the light that reaches `shadow_coord` (shadow-map screen
/// space): 1 is fully lit, 0 fully in shadow.
fn sample_shadow(
    shadow_buffer: &[f32],
    width: u32,
    height: u32,
    shadow_coord: Vec3,
    options: ShadowOptions,
) -> f32 {
    // Texel (sx, sy) covers [sx, sx + 1) x [sy, sy + 1).
    let sx = shadow_coord.x.floor() as i32;
    let sy = shadow_coord.y.floor() as i32;

    match options.filter {
        ShadowFilter::None => sample_shadow_tap(
            shadow_buffer,
            width,
            height,
            sx,
            sy,
            shadow_coord.z,
            options.bias,
        ),
        ShadowFilter::Pcf => {
            let mut lit = 0.0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    lit += sample_shadow_tap(
                        shadow_buffer,
                        width,
                        height,
                        sx + dx,
                        sy + dy,
                        shadow_coord.z,
                        options.bias,
                    );
                }
            }
            lit / 9.0
        }
    }
}

fn sample_shadow_tap(
    shadow_buffer: &[f32],
    width: u32,
    height: u32,
    sx: i32,
    sy: i32,
    receiver_z: f32,
    bias: f32,
) -> f32 {
    if sx < 0 || sx >= width as i32 || sy < 0 || sy >= height as i32 {
        return 1.0;
    }
    let idx = sx as usize + sy as usize * width as usize;
    // Larger depth is nearer the light.
    if shadow_buffer[idx].is_finite() && shadow_buffer[idx] > receiver_z + bias {
        0.0
    } else {
        1.0
    }
}

// --- Ambient Occlusion ---

/// Compute screen-space ambient occlusion from the z-buffer.
/// Returns an occlusion map (0.0 = fully occluded, 1.0 = no occlusion).
pub fn compute_ssao(
    zbuffer: &[f32],
    width: u32,
    height: u32,
    radius: i32,
    num_samples: usize,
) -> Vec<f32> {
    let mut ao = vec![1.0f32; width as usize * height as usize];

    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let idx = x as usize + y as usize * width as usize;
            let z = zbuffer[idx];
            if !z.is_finite() {
                continue;
            }

            // Local depth slope, so samples are compared against the
            // surface's tangent plane and an open tilted surface is not
            // mistaken for an occluded one. Of the two one-sided differences
            // the smaller is used, so a depth jump to another surface on one
            // side does not tilt the plane.
            let depth_at = |sx: i32, sy: i32| -> Option<f32> {
                if sx < 0 || sx >= width as i32 || sy < 0 || sy >= height as i32 {
                    return None;
                }
                let d = zbuffer[sx as usize + sy as usize * width as usize];
                d.is_finite().then_some(d)
            };
            let slope = |before: Option<f32>, after: Option<f32>| match (before, after) {
                (Some(b), Some(a)) => {
                    let (backward, forward) = (z - b, a - z);
                    if backward.abs() <= forward.abs() {
                        backward
                    } else {
                        forward
                    }
                }
                (None, Some(a)) => a - z,
                (Some(b), None) => z - b,
                (None, None) => 0.0,
            };
            let gx = slope(depth_at(x - 1, y), depth_at(x + 1, y));
            let gy = slope(depth_at(x, y - 1), depth_at(x, y + 1));

            let mut occlusion = 0.0f32;
            let mut samples = 0;
            let step = ((2 * radius) as f32 / num_samples.max(1) as f32).max(1.0) as usize;
            for dy in (-radius..=radius).step_by(step) {
                for dx in (-radius..=radius).step_by(step) {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let sx = x + dx;
                    let sy = y + dy;
                    if sx < 0 || sx >= width as i32 || sy < 0 || sy >= height as i32 {
                        continue;
                    }
                    let sidx = sx as usize + sy as usize * width as usize;
                    let sz = zbuffer[sidx];
                    let tangent_plane = z + gx * dx as f32 + gy * dy as f32;
                    // Larger depth is nearer: a sample above the plane occludes.
                    if sz.is_finite() && sz > tangent_plane + 0.5 {
                        occlusion += 1.0;
                    }
                    samples += 1;
                }
            }

            if samples > 0 {
                ao[idx] = 1.0 - occlusion / samples as f32;
            }
        }
    }

    ao
}

/// Apply ambient occlusion to an image.
pub fn apply_ssao(image: &mut RgbImage, ao: &[f32], width: u32, height: u32) {
    for y in 0..height {
        for x in 0..width {
            let idx = x as usize + y as usize * width as usize;
            let factor = ao[idx].clamp(0.0, 1.0);
            let pixel = image.get_pixel_mut(x, y);
            pixel[0] = (pixel[0] as f32 * factor) as u8;
            pixel[1] = (pixel[1] as f32 * factor) as u8;
            pixel[2] = (pixel[2] as f32 * factor) as u8;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    Wireframe,
    Flat,
    Gouraud,
    Texture,
    NormalMap,
    NormalDebug,
    Shadow,
    Ssao,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CullMode {
    Off,
    Front,
    Back,
}

impl CullMode {
    pub fn as_str(self) -> &'static str {
        match self {
            CullMode::Off => "off",
            CullMode::Front => "front",
            CullMode::Back => "back",
        }
    }
}

impl FromStr for CullMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "off" => Ok(CullMode::Off),
            "front" => Ok(CullMode::Front),
            "back" => Ok(CullMode::Back),
            _ => Err(format!(
                "unknown cull mode '{}'; expected one of: off, front, back",
                value
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontFace {
    Ccw,
    Cw,
}

impl FrontFace {
    pub fn as_str(self) -> &'static str {
        match self {
            FrontFace::Ccw => "ccw",
            FrontFace::Cw => "cw",
        }
    }
}

impl FromStr for FrontFace {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ccw" => Ok(FrontFace::Ccw),
            "cw" => Ok(FrontFace::Cw),
            _ => Err(format!(
                "unknown front-face '{}'; expected one of: ccw, cw",
                value
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillMode {
    Solid,
    Wireframe,
}

impl FillMode {
    pub fn as_str(self) -> &'static str {
        match self {
            FillMode::Solid => "solid",
            FillMode::Wireframe => "wireframe",
        }
    }
}

impl FromStr for FillMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "solid" => Ok(FillMode::Solid),
            "wireframe" => Ok(FillMode::Wireframe),
            _ => Err(format!(
                "unknown fill mode '{}'; expected one of: solid, wireframe",
                value
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureWrap {
    Repeat,
    Clamp,
}

impl TextureWrap {
    pub fn as_str(self) -> &'static str {
        match self {
            TextureWrap::Repeat => "repeat",
            TextureWrap::Clamp => "clamp",
        }
    }
}

impl FromStr for TextureWrap {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "repeat" => Ok(TextureWrap::Repeat),
            "clamp" => Ok(TextureWrap::Clamp),
            _ => Err(format!(
                "unknown texture wrap '{}'; expected one of: repeat, clamp",
                value
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureFilter {
    Nearest,
    Linear,
    Mipmap,
}

impl TextureFilter {
    pub fn as_str(self) -> &'static str {
        match self {
            TextureFilter::Nearest => "nearest",
            TextureFilter::Linear => "linear",
            TextureFilter::Mipmap => "mipmap",
        }
    }
}

impl FromStr for TextureFilter {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "nearest" => Ok(TextureFilter::Nearest),
            "linear" => Ok(TextureFilter::Linear),
            "mipmap" | "mip" | "trilinear" => Ok(TextureFilter::Mipmap),
            _ => Err(format!(
                "unknown texture filter '{}'; expected one of: nearest, linear, mipmap",
                value
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureSampler {
    pub wrap: TextureWrap,
    pub filter: TextureFilter,
}

impl Default for TextureSampler {
    fn default() -> Self {
        TextureSampler {
            wrap: TextureWrap::Repeat,
            filter: TextureFilter::Nearest,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthState {
    pub test_enabled: bool,
    pub write_enabled: bool,
}

impl Default for DepthState {
    fn default() -> Self {
        DepthState {
            test_enabled: true,
            write_enabled: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScissorRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl ScissorRect {
    pub fn contains(self, x: i32, y: i32) -> bool {
        let x = x as i64;
        let y = y as i64;
        let min_x = self.x as i64;
        let min_y = self.y as i64;
        let max_x = min_x + self.width as i64;
        let max_y = min_y + self.height as i64;
        x >= min_x && x < max_x && y >= min_y && y < max_y
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub base_color: Rgb<u8>,
    pub ambient: f32,
    pub diffuse: f32,
    pub specular: f32,
    pub shininess: f32,
    pub alpha: f32,
}

impl Default for Material {
    fn default() -> Self {
        Material {
            base_color: Rgb([220, 220, 220]),
            ambient: 0.1,
            diffuse: 1.0,
            specular: 0.0,
            shininess: 32.0,
            alpha: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    Off,
    Alpha,
    Additive,
}

impl BlendMode {
    pub fn as_str(self) -> &'static str {
        match self {
            BlendMode::Off => "off",
            BlendMode::Alpha => "alpha",
            BlendMode::Additive => "additive",
        }
    }
}

impl FromStr for BlendMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "off" => Ok(BlendMode::Off),
            "alpha" => Ok(BlendMode::Alpha),
            "additive" | "add" => Ok(BlendMode::Additive),
            _ => Err(format!(
                "unknown blend mode '{}'; expected one of: off, alpha, additive",
                value
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowFilter {
    None,
    Pcf,
}

impl ShadowFilter {
    pub fn as_str(self) -> &'static str {
        match self {
            ShadowFilter::None => "none",
            ShadowFilter::Pcf => "pcf",
        }
    }
}

impl FromStr for ShadowFilter {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "none" => Ok(ShadowFilter::None),
            "pcf" => Ok(ShadowFilter::Pcf),
            _ => Err(format!(
                "unknown shadow filter '{}'; expected one of: none, pcf",
                value
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowOptions {
    pub size: u32,
    pub bias: f32,
    pub filter: ShadowFilter,
}

impl Default for ShadowOptions {
    fn default() -> Self {
        ShadowOptions {
            size: 0,
            bias: 4.0,
            filter: ShadowFilter::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderState {
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub depth: DepthState,
    pub fill_mode: FillMode,
    pub scissor: Option<ScissorRect>,
    pub clear_color: Rgb<u8>,
    pub clear_depth: f32,
    pub color_write: bool,
    pub blend_mode: BlendMode,
}

impl Default for RenderState {
    fn default() -> Self {
        RenderState {
            cull_mode: CullMode::Off,
            front_face: FrontFace::Ccw,
            depth: DepthState::default(),
            fill_mode: FillMode::Solid,
            scissor: None,
            clear_color: DEFAULT_BACKGROUND,
            clear_depth: f32::NEG_INFINITY,
            color_write: true,
            blend_mode: BlendMode::Off,
        }
    }
}

impl RenderMode {
    pub fn as_str(self) -> &'static str {
        match self {
            RenderMode::Wireframe => "wireframe",
            RenderMode::Flat => "flat",
            RenderMode::Gouraud => "gouraud",
            RenderMode::Texture => "texture",
            RenderMode::NormalMap => "normal-map",
            RenderMode::NormalDebug => "normal-debug",
            RenderMode::Shadow => "shadow",
            RenderMode::Ssao => "ssao",
        }
    }

    pub fn all() -> &'static [&'static str] {
        &[
            "wireframe",
            "flat",
            "gouraud",
            "texture",
            "normal-map",
            "normal-debug",
            "shadow",
            "ssao",
        ]
    }
}

impl FromStr for RenderMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "wireframe" => Ok(RenderMode::Wireframe),
            "flat" => Ok(RenderMode::Flat),
            "gouraud" => Ok(RenderMode::Gouraud),
            "texture" => Ok(RenderMode::Texture),
            "normal-map" => Ok(RenderMode::NormalMap),
            "normal-debug" | "normal" | "normals" => Ok(RenderMode::NormalDebug),
            "shadow" => Ok(RenderMode::Shadow),
            "ssao" | "ao" => Ok(RenderMode::Ssao),
            _ => Err(format!(
                "unknown shader '{}'; expected one of: {}",
                value,
                RenderMode::all().join(", ")
            )),
        }
    }
}

/// Default camera position in normalized scene space (the model is scaled
/// to a bounding radius of 2 around the origin).
pub const DEFAULT_CAMERA_EYE: Vec3 = Vec3::new(0.0, 0.25, 3.0);

#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub mode: RenderMode,
    pub camera_eye: Option<Vec3>,
    /// Direction from the scene toward the light, in world space.
    pub light_dir: Vec3,
    pub debug_outputs: bool,
    pub render_state: RenderState,
    pub texture: Option<RgbImage>,
    pub texture_mipmaps: Vec<RgbImage>,
    pub normal_map: Option<RgbImage>,
    pub normal_map_mipmaps: Vec<RgbImage>,
    pub texture_sampler: TextureSampler,
    /// Material for faces that have no entry in `face_materials`.
    pub material: Material,
    /// Materials indexed like `Model::materials`. When non-empty, each face
    /// is drawn with the entry its `usemtl` selected; when empty, every face
    /// uses `material`.
    pub face_materials: Vec<Material>,
    pub shadow: ShadowOptions,
    pub near_plane: f32,
    pub far_plane: f32,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions {
            width: 1024,
            height: 1024,
            mode: RenderMode::Shadow,
            camera_eye: None,
            light_dir: default_light_dir(),
            debug_outputs: false,
            render_state: RenderState::default(),
            texture: None,
            texture_mipmaps: Vec::new(),
            normal_map: None,
            normal_map_mipmaps: Vec::new(),
            texture_sampler: TextureSampler::default(),
            material: Material::default(),
            face_materials: Vec::new(),
            shadow: ShadowOptions::default(),
            near_plane: 0.01,
            far_plane: 1000.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DebugImages {
    pub depth: Option<RgbImage>,
    pub shadow: Option<RgbImage>,
    pub normals: Option<RgbImage>,
    pub ao: Option<RgbImage>,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderStats {
    pub width: u32,
    pub height: u32,
    pub vertices: usize,
    pub triangles: usize,
    pub mode: RenderMode,
}

#[derive(Clone, Debug)]
pub struct RenderOutput {
    pub image: RgbImage,
    pub zbuffer: Vec<f32>,
    pub debug: DebugImages,
    pub stats: RenderStats,
}

struct RenderTransforms {
    transform: Mat4,
    model_view: Mat4,
    view_to_clip: Mat4,
    clip_to_screen: Mat4,
    /// Direction toward the light, rotated into the camera's view space.
    light_dir_view: Vec3,
    light_transform: Mat4,
    light_model_view: Mat4,
    light_view_to_clip: Mat4,
    light_clip_to_screen: Mat4,
}

/// Raster settings for one pass: render state, clip range and the materials
/// that faces are drawn with.
struct PassSettings<'a> {
    render_state: RenderState,
    near_plane: f32,
    far_plane: f32,
    material: Material,
    face_materials: &'a [Material],
}

impl<'a> PassSettings<'a> {
    fn main(options: &'a RenderOptions) -> Self {
        PassSettings {
            render_state: options.render_state,
            near_plane: options.near_plane,
            far_plane: options.far_plane,
            material: options.material,
            face_materials: &options.face_materials,
        }
    }

    /// The shadow pass writes depth only. It ignores the main pass's culling,
    /// scissor, depth flags, clear depth and blending, which describe how the
    /// camera image is drawn, not what blocks the light.
    fn shadow(options: &RenderOptions) -> PassSettings<'static> {
        PassSettings {
            render_state: RenderState {
                color_write: false,
                ..RenderState::default()
            },
            near_plane: options.near_plane,
            far_plane: options.far_plane,
            material: Material::default(),
            face_materials: &[],
        }
    }

    fn material_for_face(&self, model: &Model, face_idx: usize) -> Material {
        model
            .face_materials
            .get(face_idx)
            .copied()
            .flatten()
            .and_then(|idx| self.face_materials.get(idx).copied())
            .unwrap_or(self.material)
    }
}

pub fn render_model(model: &Model, options: &RenderOptions) -> RenderOutput {
    let width = options.width.max(1);
    let height = options.height.max(1);
    let (shadow_width, shadow_height) = shadow_dimensions(options, width, height);
    let transforms = build_transforms(model, options, width, height, shadow_width, shadow_height);
    let pass = PassSettings::main(options);
    let mut image = ImageBuffer::from_pixel(width, height, options.render_state.clear_color);
    let mut zbuffer = vec![options.render_state.clear_depth; width as usize * height as usize];
    let mut debug = DebugImages::default();

    if options.mode == RenderMode::Wireframe
        || options.render_state.fill_mode == FillMode::Wireframe
    {
        render_wireframe(model, &transforms, &pass, &mut image);
    } else {
        match options.mode {
            RenderMode::Wireframe => unreachable!("wireframe mode is handled before solid modes"),
            RenderMode::Flat => render_flat(model, &transforms, &pass, &mut zbuffer, &mut image),
            RenderMode::Gouraud => {
                let mut shader = GouraudShader::new(
                    model,
                    transforms.transform,
                    transforms.model_view,
                    transforms.light_dir_view,
                    options.material,
                );
                render_shader(
                    model,
                    &transforms,
                    &mut shader,
                    &mut zbuffer,
                    &mut image,
                    &pass,
                );
            }
            RenderMode::Texture => {
                let checker = checker_texture(128);
                let diffuse = options
                    .texture
                    .as_ref()
                    .or_else(|| (!model.texcoords.is_empty()).then_some(&checker));
                let generated_mipmaps = if options.texture_sampler.filter == TextureFilter::Mipmap
                    && options.texture_mipmaps.is_empty()
                {
                    diffuse.map(build_mipmaps)
                } else {
                    None
                };
                let diffuse_mipmaps = if !options.texture_mipmaps.is_empty() {
                    Some(options.texture_mipmaps.as_slice())
                } else {
                    generated_mipmaps.as_deref()
                };
                let mut shader = TextureShader::new(
                    model,
                    transforms.transform,
                    transforms.model_view,
                    transforms.light_dir_view,
                    diffuse,
                    diffuse_mipmaps,
                    options.texture_sampler,
                    options.material,
                );
                render_shader(
                    model,
                    &transforms,
                    &mut shader,
                    &mut zbuffer,
                    &mut image,
                    &pass,
                );
            }
            RenderMode::NormalMap => {
                let neutral_normal_map = neutral_normal_map(2);
                let normal_map = options.normal_map.as_ref().unwrap_or(&neutral_normal_map);
                let diffuse = options.texture.as_ref();
                let generated_diffuse_mipmaps = if options.texture_sampler.filter
                    == TextureFilter::Mipmap
                    && options.texture_mipmaps.is_empty()
                {
                    diffuse.map(build_mipmaps)
                } else {
                    None
                };
                let generated_normal_mipmaps = if options.texture_sampler.filter
                    == TextureFilter::Mipmap
                    && options.normal_map_mipmaps.is_empty()
                {
                    Some(build_mipmaps(normal_map))
                } else {
                    None
                };
                let diffuse_mipmaps = if !options.texture_mipmaps.is_empty() {
                    Some(options.texture_mipmaps.as_slice())
                } else {
                    generated_diffuse_mipmaps.as_deref()
                };
                let normal_mipmaps = if !options.normal_map_mipmaps.is_empty() {
                    Some(options.normal_map_mipmaps.as_slice())
                } else {
                    generated_normal_mipmaps.as_deref()
                };
                let mut shader = NormalMapShader::new(
                    model,
                    transforms.transform,
                    transforms.model_view,
                    transforms.light_dir_view,
                    diffuse,
                    normal_map,
                    diffuse_mipmaps,
                    normal_mipmaps,
                    options.texture_sampler,
                    options.material,
                );
                render_shader(
                    model,
                    &transforms,
                    &mut shader,
                    &mut zbuffer,
                    &mut image,
                    &pass,
                );
            }
            RenderMode::NormalDebug => {
                let mut shader =
                    NormalDebugShader::new(model, transforms.transform, transforms.model_view);
                render_shader(
                    model,
                    &transforms,
                    &mut shader,
                    &mut zbuffer,
                    &mut image,
                    &pass,
                );
            }
            RenderMode::Shadow | RenderMode::Ssao => {
                let shadow_zbuffer =
                    render_shadow_map(model, &transforms, shadow_width, shadow_height, options);
                if options.debug_outputs {
                    debug.shadow = Some(zbuffer_to_image(
                        &shadow_zbuffer,
                        shadow_width,
                        shadow_height,
                    ));
                }

                let mut shader = ShadowShader::new(
                    model,
                    transforms.transform,
                    transforms.model_view,
                    transforms.light_transform,
                    transforms.light_dir_view,
                    &shadow_zbuffer,
                    shadow_width,
                    shadow_height,
                    options.shadow,
                    options.material,
                );
                render_shader(
                    model,
                    &transforms,
                    &mut shader,
                    &mut zbuffer,
                    &mut image,
                    &pass,
                );

                if options.mode == RenderMode::Ssao {
                    let ao = compute_ssao(&zbuffer, width, height, 5, 8);
                    if options.debug_outputs {
                        debug.ao = Some(ao_to_image(&ao, width, height));
                    }
                    apply_ssao(&mut image, &ao, width, height);
                }
            }
        }
    }

    if options.debug_outputs && debug.normals.is_none() {
        debug.normals = Some(render_normal_debug(
            model,
            &transforms,
            width,
            height,
            &pass,
        ));
    }
    if options.debug_outputs && debug.depth.is_none() {
        debug.depth = Some(zbuffer_to_image(&zbuffer, width, height));
    }

    flip_vertical_in_place(&mut image);
    flip_debug_images(&mut debug);

    RenderOutput {
        image,
        zbuffer,
        debug,
        stats: RenderStats {
            width,
            height,
            vertices: model.vertices.len(),
            triangles: model.faces.len(),
            mode: options.mode,
        },
    }
}

/// Scale clip-space x and y so one view-space unit covers the same number of
/// pixels horizontally and vertically, and the normalized model fits inside
/// the shorter side with a `FRAME_MARGIN` border. Clipping then happens at
/// the image edges, not at the margin.
fn frame_fit(width: u32, height: u32) -> Mat4 {
    let (width, height) = (width.max(1) as f32, height.max(1) as f32);
    let short_side = width.min(height);
    let fill = 1.0 - 2.0 * FRAME_MARGIN;
    Mat4::from_scale(Vec3::new(
        fill * short_side / width,
        fill * short_side / height,
        1.0,
    ))
}

fn build_transforms(
    model: &Model,
    options: &RenderOptions,
    width: u32,
    height: u32,
    shadow_width: u32,
    shadow_height: u32,
) -> RenderTransforms {
    let bounds = model.bounds().unwrap_or(ModelBounds {
        min: Vec3::splat(-1.0),
        max: Vec3::splat(1.0),
    });
    let model_center = bounds.center();
    let model_scale = 2.0 / bounds.radius();
    let model_matrix =
        Mat4::from_scale(Vec3::splat(model_scale)) * Mat4::from_translation(-model_center);

    let eye = options.camera_eye.unwrap_or(DEFAULT_CAMERA_EYE);
    let center = Vec3::ZERO;
    let up = Vec3::Y;
    let view = lookat(eye, center, up);
    let distance = eye.distance(center).max(1.0);
    let view_to_clip = frame_fit(width, height) * projection(-1.0 / distance);
    let clip_to_screen = viewport(0.0, 0.0, width as f32, height as f32, 255.0);
    let transform = clip_to_screen * view_to_clip * view * model_matrix;
    let model_view = view * model_matrix;

    let light_dir = safe_normal(options.light_dir, default_light_dir());
    let light_dir_view = safe_normal(transform_vector(&view, light_dir), Vec3::Z);
    let light_eye = light_dir * 3.0;
    let light_view = lookat(light_eye, center, up);
    let light_view_to_clip = frame_fit(shadow_width, shadow_height)
        * projection(-1.0 / light_eye.distance(center).max(1.0));
    let light_clip_to_screen = viewport(0.0, 0.0, shadow_width as f32, shadow_height as f32, 255.0);
    let light_transform = light_clip_to_screen * light_view_to_clip * light_view * model_matrix;
    let light_model_view = light_view * model_matrix;
    RenderTransforms {
        transform,
        model_view,
        view_to_clip,
        clip_to_screen,
        light_dir_view,
        light_transform,
        light_model_view,
        light_view_to_clip,
        light_clip_to_screen,
    }
}

fn render_wireframe(
    model: &Model,
    transforms: &RenderTransforms,
    pass: &PassSettings,
    image: &mut RgbImage,
) {
    let colour = Rgb([235, 238, 245]);
    for face_idx in 0..model.faces.len() {
        for primitive in clipped_primitives_for_face(
            model,
            transforms,
            face_idx,
            pass.near_plane,
            pass.far_plane,
        ) {
            if should_cull_screen_triangle_with_front_face(
                &primitive.screen_coords,
                pass.render_state.cull_mode,
                pass.render_state.front_face,
            ) {
                continue;
            }
            for edge in [(0, 1), (1, 2), (2, 0)] {
                draw_line_with_state(
                    primitive.screen_coords[edge.0].x.round() as i32,
                    primitive.screen_coords[edge.0].y.round() as i32,
                    primitive.screen_coords[edge.1].x.round() as i32,
                    primitive.screen_coords[edge.1].y.round() as i32,
                    image,
                    colour,
                    pass.render_state,
                );
            }
        }
    }
}

/// One colour per face: the face normal lit at the face's centroid.
fn render_flat(
    model: &Model,
    transforms: &RenderTransforms,
    pass: &PassSettings,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
) {
    let normal_matrix = normal_matrix(transforms.model_view);
    for face_idx in 0..model.faces.len() {
        let material = pass.material_for_face(model, face_idx);
        let centroid = model.faces[face_idx]
            .iter()
            .map(|fv| model.vertices[fv.v])
            .sum::<Vec3>()
            / 3.0;
        let normal = safe_normal(
            transform_vector(&normal_matrix, model.face_normal(face_idx)),
            Vec3::Z,
        );
        let (diffuse, specular) = blinn_phong(
            normal,
            transforms.light_dir_view,
            transform_point(&transforms.model_view, centroid),
            material.shininess,
        );
        let shaded = shade_material(material.base_color, material, diffuse, specular);
        for primitive in clipped_primitives_for_face(
            model,
            transforms,
            face_idx,
            pass.near_plane,
            pass.far_plane,
        ) {
            if should_cull_screen_triangle_with_front_face(
                &primitive.screen_coords,
                pass.render_state.cull_mode,
                pass.render_state.front_face,
            ) {
                continue;
            }
            triangle_zbuf_with_render_state(
                primitive.screen_coords[0],
                primitive.screen_coords[1],
                primitive.screen_coords[2],
                zbuffer,
                image,
                Fragment::new(shaded, material.alpha),
                pass.render_state,
            );
        }
    }
}

fn render_shader<S: Shader>(
    model: &Model,
    transforms: &RenderTransforms,
    shader: &mut S,
    zbuffer: &mut [f32],
    image: &mut RgbImage,
    pass: &PassSettings,
) {
    for face_idx in 0..model.faces.len() {
        shader.set_material(pass.material_for_face(model, face_idx));
        for vert_idx in 0..3 {
            shader.vertex(face_idx, vert_idx);
        }
        for primitive in clipped_primitives_for_face(
            model,
            transforms,
            face_idx,
            pass.near_plane,
            pass.far_plane,
        ) {
            if should_cull_screen_triangle_with_front_face(
                &primitive.screen_coords,
                pass.render_state.cull_mode,
                pass.render_state.front_face,
            ) {
                continue;
            }
            triangle_shader_perspective_with_render_state(
                &primitive.screen_coords,
                primitive.source_barycentric,
                primitive.reciprocal_w,
                shader,
                zbuffer,
                image,
                pass.render_state,
            );
        }
    }
}

fn should_cull_screen_triangle_with_front_face(
    screen_coords: &[Vec3; 3],
    cull_mode: CullMode,
    front_face: FrontFace,
) -> bool {
    if cull_mode == CullMode::Off {
        return false;
    }

    let a = screen_coords[0].truncate();
    let b = screen_coords[1].truncate();
    let c = screen_coords[2].truncate();
    let signed_area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let front_facing = match front_face {
        FrontFace::Ccw => signed_area > 0.0,
        FrontFace::Cw => signed_area < 0.0,
    };

    match cull_mode {
        CullMode::Off => false,
        CullMode::Front => front_facing,
        CullMode::Back => !front_facing,
    }
}

#[derive(Clone, Copy, Debug)]
struct ClippedVertex {
    view_pos: Vec3,
    clip_pos: Vec4,
    source_bc: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct ClippedPrimitive {
    screen_coords: [Vec3; 3],
    /// Where each emitted vertex sits inside the original face.
    source_barycentric: [Vec3; 3],
    /// 1/w of each emitted vertex, for perspective-correct interpolation.
    reciprocal_w: [f32; 3],
}

fn clipped_primitives_for_face(
    model: &Model,
    transforms: &RenderTransforms,
    face_idx: usize,
    near_plane: f32,
    far_plane: f32,
) -> Vec<ClippedPrimitive> {
    let face = model.faces[face_idx];
    let triangle = [
        clipped_vertex_for_source(model.vertices[face[0].v], transforms, Vec3::X),
        clipped_vertex_for_source(model.vertices[face[1].v], transforms, Vec3::Y),
        clipped_vertex_for_source(model.vertices[face[2].v], transforms, Vec3::Z),
    ];

    clip_varying_triangle_against_frustum(triangle, near_plane, far_plane)
        .into_iter()
        .map(|tri| ClippedPrimitive {
            screen_coords: std::array::from_fn(|i| {
                clip_position_to_screen(tri[i].clip_pos, transforms.clip_to_screen)
            }),
            source_barycentric: std::array::from_fn(|i| tri[i].source_bc),
            reciprocal_w: std::array::from_fn(|i| {
                let w = tri[i].clip_pos.w;
                if w.abs() > EPSILON {
                    1.0 / w
                } else {
                    1.0 / EPSILON
                }
            }),
        })
        .collect()
}

fn clipped_vertex_for_source(
    model_pos: Vec3,
    transforms: &RenderTransforms,
    source_bc: Vec3,
) -> ClippedVertex {
    let view_pos = transform_point(&transforms.model_view, model_pos);
    let clip_pos = transform_homogeneous(&transforms.view_to_clip, view_pos);
    ClippedVertex {
        view_pos,
        clip_pos,
        source_bc,
    }
}

fn clip_position_to_screen(clip_pos: Vec4, clip_to_screen: Mat4) -> Vec3 {
    let w = if clip_pos.w.abs() > EPSILON {
        clip_pos.w
    } else {
        EPSILON
    };
    transform_point(
        &clip_to_screen,
        Vec3::new(clip_pos.x / w, clip_pos.y / w, clip_pos.z / w),
    )
}

fn clip_varying_triangle_against_frustum(
    triangle: [ClippedVertex; 3],
    near: f32,
    far: f32,
) -> Vec<[ClippedVertex; 3]> {
    let mut polygon = triangle.to_vec();
    for plane in FrustumPlane::ALL {
        polygon = clip_polygon_against_frustum_plane(&polygon, plane, near, far);
        if polygon.len() < 3 {
            return Vec::new();
        }
    }
    triangulate_clipped_polygon(&polygon)
}

#[derive(Clone, Copy, Debug)]
enum FrustumPlane {
    Left,
    Right,
    Bottom,
    Top,
    Near,
    Far,
}

impl FrustumPlane {
    const ALL: [FrustumPlane; 6] = [
        FrustumPlane::Left,
        FrustumPlane::Right,
        FrustumPlane::Bottom,
        FrustumPlane::Top,
        FrustumPlane::Near,
        FrustumPlane::Far,
    ];
}

fn frustum_plane_distance(vertex: ClippedVertex, plane: FrustumPlane, near: f32, far: f32) -> f32 {
    match plane {
        FrustumPlane::Left => vertex.clip_pos.x + vertex.clip_pos.w,
        FrustumPlane::Right => vertex.clip_pos.w - vertex.clip_pos.x,
        FrustumPlane::Bottom => vertex.clip_pos.y + vertex.clip_pos.w,
        FrustumPlane::Top => vertex.clip_pos.w - vertex.clip_pos.y,
        FrustumPlane::Near => -vertex.view_pos.z - near.max(EPSILON),
        FrustumPlane::Far => far.max(near.max(EPSILON)) + vertex.view_pos.z,
    }
}

fn clip_polygon_against_frustum_plane(
    polygon: &[ClippedVertex],
    plane: FrustumPlane,
    near: f32,
    far: f32,
) -> Vec<ClippedVertex> {
    let mut output = Vec::with_capacity(polygon.len() + 1);
    for i in 0..polygon.len() {
        let current = polygon[i];
        let next = polygon[(i + 1) % polygon.len()];
        let current_distance = frustum_plane_distance(current, plane, near, far);
        let next_distance = frustum_plane_distance(next, plane, near, far);
        let current_inside = current_distance >= -EPSILON;
        let next_inside = next_distance >= -EPSILON;

        match (current_inside, next_inside) {
            (true, true) => output.push(next),
            (true, false) => output.push(intersect_frustum_vertex(
                current,
                next,
                current_distance,
                next_distance,
            )),
            (false, true) => {
                output.push(intersect_frustum_vertex(
                    current,
                    next,
                    current_distance,
                    next_distance,
                ));
                output.push(next);
            }
            (false, false) => {}
        }
    }
    output
}

fn intersect_frustum_vertex(
    a: ClippedVertex,
    b: ClippedVertex,
    distance_a: f32,
    distance_b: f32,
) -> ClippedVertex {
    let denom = distance_a - distance_b;
    let t = if denom.abs() > EPSILON {
        (distance_a / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ClippedVertex {
        view_pos: a.view_pos + (b.view_pos - a.view_pos) * t,
        clip_pos: a.clip_pos + (b.clip_pos - a.clip_pos) * t,
        source_bc: a.source_bc + (b.source_bc - a.source_bc) * t,
    }
}

fn triangulate_clipped_polygon(polygon: &[ClippedVertex]) -> Vec<[ClippedVertex; 3]> {
    if polygon.len() < 3 {
        return Vec::new();
    }
    let mut triangles = Vec::with_capacity(polygon.len() - 2);
    for i in 1..polygon.len() - 1 {
        triangles.push([polygon[0], polygon[i], polygon[i + 1]]);
    }
    triangles
}

#[cfg(test)]
fn clip_varying_triangle_against_near_plane(
    triangle: [ClippedVertex; 3],
    near: f32,
) -> Vec<[ClippedVertex; 3]> {
    let near_z = -near.max(EPSILON);
    let mut polygon = Vec::with_capacity(4);

    for i in 0..3 {
        let current = triangle[i];
        let next = triangle[(i + 1) % 3];
        let current_inside = current.view_pos.z <= near_z;
        let next_inside = next.view_pos.z <= near_z;

        match (current_inside, next_inside) {
            (true, true) => polygon.push(next),
            (true, false) => polygon.push(intersect_clipped_vertex(current, next, near_z)),
            (false, true) => {
                polygon.push(intersect_clipped_vertex(current, next, near_z));
                polygon.push(next);
            }
            (false, false) => {}
        }
    }

    match polygon.len() {
        0..=2 => Vec::new(),
        3 => vec![[polygon[0], polygon[1], polygon[2]]],
        4 => vec![
            [polygon[0], polygon[1], polygon[2]],
            [polygon[0], polygon[2], polygon[3]],
        ],
        _ => unreachable!("triangle clipping can produce at most four vertices"),
    }
}

#[cfg(test)]
fn intersect_clipped_vertex(a: ClippedVertex, b: ClippedVertex, near_z: f32) -> ClippedVertex {
    let t = (near_z - a.view_pos.z) / (b.view_pos.z - a.view_pos.z);
    ClippedVertex {
        view_pos: a.view_pos + (b.view_pos - a.view_pos) * t,
        clip_pos: a.clip_pos + (b.clip_pos - a.clip_pos) * t,
        source_bc: a.source_bc + (b.source_bc - a.source_bc) * t,
    }
}

/// Clip a view-space triangle against the near plane.
///
/// This helper follows the conventional camera convention where visible geometry
/// is at negative view-space z values and the near plane is `z = -near`.
pub fn clip_triangle_against_near_plane(triangle: [Vec3; 3], near: f32) -> Vec<[Vec3; 3]> {
    let near_z = -near.max(EPSILON);
    let mut polygon = Vec::with_capacity(4);

    for i in 0..3 {
        let current = triangle[i];
        let next = triangle[(i + 1) % 3];
        let current_inside = current.z <= near_z;
        let next_inside = next.z <= near_z;

        match (current_inside, next_inside) {
            (true, true) => polygon.push(next),
            (true, false) => polygon.push(intersect_near(current, next, near_z)),
            (false, true) => {
                polygon.push(intersect_near(current, next, near_z));
                polygon.push(next);
            }
            (false, false) => {}
        }
    }

    match polygon.len() {
        0..=2 => Vec::new(),
        3 => vec![[polygon[0], polygon[1], polygon[2]]],
        4 => vec![
            [polygon[0], polygon[1], polygon[2]],
            [polygon[0], polygon[2], polygon[3]],
        ],
        _ => unreachable!("triangle clipping can produce at most four vertices"),
    }
}

fn intersect_near(a: Vec3, b: Vec3, near_z: f32) -> Vec3 {
    let t = (near_z - a.z) / (b.z - a.z);
    a + (b - a) * t
}

fn render_shadow_map(
    model: &Model,
    transforms: &RenderTransforms,
    width: u32,
    height: u32,
    options: &RenderOptions,
) -> Vec<f32> {
    let pass = PassSettings::shadow(options);
    let mut shadow_image = ImageBuffer::new(width, height);
    let mut shadow_zbuffer = vec![pass.render_state.clear_depth; width as usize * height as usize];
    let mut depth_shader = DepthShader {
        model,
        transform: transforms.light_transform,
    };
    let shadow_transforms = RenderTransforms {
        transform: transforms.light_transform,
        model_view: transforms.light_model_view,
        view_to_clip: transforms.light_view_to_clip,
        clip_to_screen: transforms.light_clip_to_screen,
        light_dir_view: Vec3::Z,
        light_transform: transforms.light_transform,
        light_model_view: transforms.light_model_view,
        light_view_to_clip: transforms.light_view_to_clip,
        light_clip_to_screen: transforms.light_clip_to_screen,
    };
    render_shader(
        model,
        &shadow_transforms,
        &mut depth_shader,
        &mut shadow_zbuffer,
        &mut shadow_image,
        &pass,
    );
    shadow_zbuffer
}

fn render_normal_debug(
    model: &Model,
    transforms: &RenderTransforms,
    width: u32,
    height: u32,
    pass: &PassSettings,
) -> RgbImage {
    let mut image = ImageBuffer::from_pixel(width, height, DEFAULT_BACKGROUND);
    let mut zbuffer = vec![f32::NEG_INFINITY; width as usize * height as usize];
    let mut shader = NormalDebugShader::new(model, transforms.transform, transforms.model_view);
    render_shader(
        model,
        transforms,
        &mut shader,
        &mut zbuffer,
        &mut image,
        pass,
    );
    image
}

fn shadow_dimensions(options: &RenderOptions, width: u32, height: u32) -> (u32, u32) {
    if options.shadow.size == 0 {
        (width, height)
    } else {
        let size = options.shadow.size.max(1);
        (size, size)
    }
}

fn checker_texture(size: u32) -> RgbImage {
    ImageBuffer::from_fn(size, size, |x, y| {
        let tile = ((x / 16) + (y / 16)) % 2;
        if tile == 0 {
            Rgb([238, 238, 238])
        } else {
            Rgb([80, 110, 180])
        }
    })
}

fn neutral_normal_map(size: u32) -> RgbImage {
    ImageBuffer::from_pixel(size.max(1), size.max(1), Rgb([128, 128, 255]))
}

pub fn sample_texture(texture: &RgbImage, uv: Vec2, sampler: TextureSampler) -> Rgb<u8> {
    sample_texture_with_mipmaps(texture, None, uv, sampler, 0.0)
}

pub fn sample_texture_with_mipmaps(
    texture: &RgbImage,
    mipmaps: Option<&[RgbImage]>,
    uv: Vec2,
    sampler: TextureSampler,
    lod: f32,
) -> Rgb<u8> {
    if sampler.filter == TextureFilter::Mipmap {
        if let Some(levels) = mipmaps {
            if !levels.is_empty() {
                let level = lod
                    .round()
                    .clamp(0.0, (levels.len().saturating_sub(1)) as f32)
                    as usize;
                let mut sampler = sampler;
                sampler.filter = TextureFilter::Linear;
                return sample_texture_level(&levels[level], uv, sampler);
            }
        }
    }
    sample_texture_level(texture, uv, sampler)
}

/// Sample one texture level. Texel `i` covers `[i / size, (i + 1) / size)`
/// in UV space with its centre at `(i + 0.5) / size`; v = 1 is the top row.
fn sample_texture_level(texture: &RgbImage, uv: Vec2, sampler: TextureSampler) -> Rgb<u8> {
    let (tw, th) = texture.dimensions();
    if tw == 0 || th == 0 {
        return Rgb([0, 0, 0]);
    }
    let (u, v) = match sampler.wrap {
        TextureWrap::Repeat => (uv.x.rem_euclid(1.0), uv.y.rem_euclid(1.0)),
        TextureWrap::Clamp => (uv.x.clamp(0.0, 1.0), uv.y.clamp(0.0, 1.0)),
    };
    // Continuous texel coordinates, row 0 at the top of the image.
    let x = u * tw as f32;
    let y = (1.0 - v) * th as f32;
    let texel = |ix: i64, iy: i64| {
        let (ix, iy) = match sampler.wrap {
            TextureWrap::Repeat => (ix.rem_euclid(tw as i64), iy.rem_euclid(th as i64)),
            TextureWrap::Clamp => (ix.clamp(0, tw as i64 - 1), iy.clamp(0, th as i64 - 1)),
        };
        *texture.get_pixel(ix as u32, iy as u32)
    };
    match sampler.filter {
        TextureFilter::Nearest => texel(x.floor() as i64, y.floor() as i64),
        TextureFilter::Linear | TextureFilter::Mipmap => {
            let x = x - 0.5;
            let y = y - 0.5;
            let (x0, y0) = (x.floor() as i64, y.floor() as i64);
            let (tx, ty) = (x - x.floor(), y - y.floor());
            let top = lerp_rgb(texel(x0, y0), texel(x0 + 1, y0), tx);
            let bottom = lerp_rgb(texel(x0, y0 + 1), texel(x0 + 1, y0 + 1), tx);
            lerp_rgb(top, bottom, ty)
        }
    }
}

pub fn build_mipmaps(texture: &RgbImage) -> Vec<RgbImage> {
    let mut levels = vec![texture.clone()];
    while levels.last().unwrap().width() > 1 || levels.last().unwrap().height() > 1 {
        let previous = levels.last().unwrap();
        let next_width = (previous.width() / 2).max(1);
        let next_height = (previous.height() / 2).max(1);
        let next = ImageBuffer::from_fn(next_width, next_height, |x, y| {
            let sx = x * 2;
            let sy = y * 2;
            let samples = [
                *previous.get_pixel(sx.min(previous.width() - 1), sy.min(previous.height() - 1)),
                *previous.get_pixel(
                    (sx + 1).min(previous.width() - 1),
                    sy.min(previous.height() - 1),
                ),
                *previous.get_pixel(
                    sx.min(previous.width() - 1),
                    (sy + 1).min(previous.height() - 1),
                ),
                *previous.get_pixel(
                    (sx + 1).min(previous.width() - 1),
                    (sy + 1).min(previous.height() - 1),
                ),
            ];
            average_rgb(&samples)
        });
        levels.push(next);
    }
    levels
}

fn average_rgb(samples: &[Rgb<u8>; 4]) -> Rgb<u8> {
    Rgb([
        (samples.iter().map(|p| p[0] as u16).sum::<u16>() / 4) as u8,
        (samples.iter().map(|p| p[1] as u16).sum::<u16>() / 4) as u8,
        (samples.iter().map(|p| p[2] as u16).sum::<u16>() / 4) as u8,
    ])
}

fn triangle_lod(uv: [Vec2; 3], screen: [Vec2; 3], texture_width: u32, texture_height: u32) -> f32 {
    let screen_area = edge_function(screen[0], screen[1], screen[2])
        .abs()
        .max(1.0);
    let uv_area = edge_function(uv[0], uv[1], uv[2]).abs().max(EPSILON);
    let texel_area = uv_area * texture_width.max(1) as f32 * texture_height.max(1) as f32;
    (texel_area / screen_area).max(1.0).log2() * 0.5
}

fn lerp_rgb(a: Rgb<u8>, b: Rgb<u8>, t: f32) -> Rgb<u8> {
    let t = t.clamp(0.0, 1.0);
    Rgb([
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round() as u8,
    ])
}

fn tint_rgb(pixel: Rgb<u8>, tint: Rgb<u8>) -> Rgb<u8> {
    Rgb([
        (pixel[0] as u16 * tint[0] as u16 / 255) as u8,
        (pixel[1] as u16 * tint[1] as u16 / 255) as u8,
        (pixel[2] as u16 * tint[2] as u16 / 255) as u8,
    ])
}

/// Combine ambient, diffuse and specular light into an 8-bit colour.
/// `diffuse_intensity` is n.l and `specular_term` the already-raised
/// Blinn-Phong factor; both are scaled by the material's coefficients.
fn shade_material(
    base: Rgb<u8>,
    material: Material,
    diffuse_intensity: f32,
    specular_term: f32,
) -> Rgb<u8> {
    let diffuse = diffuse_intensity.max(0.0) * material.diffuse.max(0.0);
    let specular = specular_term.max(0.0) * material.specular.max(0.0);
    let factor = (material.ambient.max(0.0) + diffuse).clamp(0.0, 1.0);
    Rgb([
        (base[0] as f32 * factor + 255.0 * specular).clamp(0.0, 255.0) as u8,
        (base[1] as f32 * factor + 255.0 * specular).clamp(0.0, 255.0) as u8,
        (base[2] as f32 * factor + 255.0 * specular).clamp(0.0, 255.0) as u8,
    ])
}

pub fn zbuffer_to_image(zbuffer: &[f32], width: u32, height: u32) -> RgbImage {
    let finite_values = zbuffer.iter().copied().filter(|z| z.is_finite());
    let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
    for z in finite_values {
        min_z = min_z.min(z);
        max_z = max_z.max(z);
    }
    if !min_z.is_finite() || !max_z.is_finite() || (max_z - min_z).abs() < EPSILON {
        return ImageBuffer::from_pixel(width, height, Rgb([0, 0, 0]));
    }

    ImageBuffer::from_fn(width, height, |x, y| {
        let idx = x as usize + y as usize * width as usize;
        let z = zbuffer[idx];
        if z.is_finite() {
            let v = ((z - min_z) / (max_z - min_z) * 255.0) as u8;
            Rgb([v, v, v])
        } else {
            Rgb([0, 0, 0])
        }
    })
}

pub fn ao_to_image(ao: &[f32], width: u32, height: u32) -> RgbImage {
    ImageBuffer::from_fn(width, height, |x, y| {
        let idx = x as usize + y as usize * width as usize;
        let v = (ao[idx].clamp(0.0, 1.0) * 255.0) as u8;
        Rgb([v, v, v])
    })
}

fn flip_debug_images(debug: &mut DebugImages) {
    if let Some(image) = &mut debug.depth {
        flip_vertical_in_place(image);
    }
    if let Some(image) = &mut debug.shadow {
        flip_vertical_in_place(image);
    }
    if let Some(image) = &mut debug.normals {
        flip_vertical_in_place(image);
    }
    if let Some(image) = &mut debug.ao {
        flip_vertical_in_place(image);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A file-name stem no other test, in this run or a concurrent one,
    /// uses. Tests run in parallel, and on macOS the system clock only
    /// resolves microseconds, so a timestamp alone can collide.
    fn unique_temp_id() -> String {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        format!(
            "{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )
    }

    fn temp_obj(contents: &str) -> String {
        let id = unique_temp_id();
        let path = std::env::temp_dir().join(format!("octo-render-test-{id}.obj"));
        fs::write(&path, contents).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn temp_asset_pair(obj_contents: &str, mtl_contents: &str) -> String {
        let id = unique_temp_id();
        let dir = std::env::temp_dir();
        let obj_path = dir.join(format!("octo-render-test-{id}.obj"));
        let mtl_path = dir.join(format!("octo-render-test-{id}.mtl"));
        let obj_contents =
            obj_contents.replace("{MTL}", mtl_path.file_name().unwrap().to_str().unwrap());
        fs::write(&obj_path, obj_contents).unwrap();
        fs::write(&mtl_path, mtl_contents).unwrap();
        obj_path.to_string_lossy().into_owned()
    }

    fn tiny_model() -> Model {
        Model {
            vertices: vec![
                Vec3::new(-0.6, -0.6, 0.0),
                Vec3::new(0.6, -0.6, 0.0),
                Vec3::new(0.0, 0.6, 0.0),
            ],
            texcoords: Vec::new(),
            normals: vec![Vec3::new(0.0, 0.0, 1.0)],
            faces: vec![[
                FaceVertex {
                    v: 0,
                    vt: None,
                    vn: Some(0),
                },
                FaceVertex {
                    v: 1,
                    vt: None,
                    vn: Some(0),
                },
                FaceVertex {
                    v: 2,
                    vt: None,
                    vn: Some(0),
                },
            ]],
            materials: Vec::new(),
            face_materials: vec![None],
        }
    }

    fn clip_test_vertex(clip_pos: Vec4, source_bc: Vec3) -> ClippedVertex {
        ClippedVertex {
            view_pos: Vec3::new(clip_pos.x, clip_pos.y, -1.0),
            clip_pos,
            source_bc,
        }
    }

    #[test]
    fn obj_loader_triangulates_quads_and_resolves_negative_indices() {
        let path = temp_obj(
            "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f -4 -3 -2 -1
",
        );
        let model = Model::load(path).unwrap();
        assert_eq!(model.vertices.len(), 4);
        assert_eq!(model.faces.len(), 2);
        assert_eq!(model.faces[0][0].v, 0);
        assert_eq!(model.faces[1][2].v, 3);
    }

    #[test]
    fn obj_loader_reports_malformed_input() {
        let path = temp_obj("v 0 nope 0\nf 1 2 3\n");
        let err = Model::load(path).unwrap_err();
        assert!(err.contains("invalid vertex y value"));
    }

    #[test]
    fn obj_loader_parses_uvs_and_normals() {
        let path = temp_obj(
            "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 -1
f 1/1/1 2/2/1 3/3/1
",
        );
        let model = Model::load(path).unwrap();
        assert_eq!(model.texcoords.len(), 3);
        assert_eq!(model.normals.len(), 1);
        assert_eq!(model.faces[0][1].vt, Some(1));
        assert_eq!(model.faces[0][2].vn, Some(0));
    }

    #[test]
    fn obj_loader_parses_mtl_materials_and_face_assignments() {
        let path = temp_asset_pair(
            "\
mtllib {MTL}
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 -1
usemtl painted
f 1/1/1 2/2/1 3/3/1
",
            "\
newmtl painted
Kd 0.25 0.50 0.75
Ka 0.10 0.10 0.10
Ks 0.20 0.20 0.20
Ns 64
d 0.5
map_Kd checker.ppm
map_Bump normal-checker.ppm
",
        );
        let model = Model::load(path).unwrap();
        assert_eq!(model.materials.len(), 1);
        assert_eq!(model.materials[0].name, "painted");
        assert_eq!(model.materials[0].material.base_color, Rgb([64, 128, 191]));
        assert_eq!(model.materials[0].material.alpha, 0.5);
        assert!(model.materials[0].diffuse_map.is_some());
        assert!(model.materials[0].normal_map.is_some());
        assert_eq!(model.face_materials, vec![Some(0)]);
    }

    #[test]
    fn draw_line_includes_both_endpoints() {
        let red = Rgb([255, 0, 0]);
        let mut image = ImageBuffer::from_pixel(4, 1, Rgb([0, 0, 0]));
        draw_line(0, 0, 2, 0, &mut image, red);
        assert_eq!(*image.get_pixel(0, 0), red);
        assert_eq!(*image.get_pixel(1, 0), red);
        assert_eq!(*image.get_pixel(2, 0), red);
        assert_eq!(*image.get_pixel(3, 0), Rgb([0, 0, 0]));
    }

    #[test]
    fn triangle_covers_expected_pixels() {
        let red = Rgb([255, 0, 0]);
        let mut image = ImageBuffer::from_pixel(4, 4, Rgb([0, 0, 0]));
        triangle(
            Vec2::new(0.0, 0.0),
            Vec2::new(3.0, 0.0),
            Vec2::new(0.0, 3.0),
            &mut image,
            red,
        );
        assert_eq!(*image.get_pixel(1, 1), red);
        assert_eq!(*image.get_pixel(3, 3), Rgb([0, 0, 0]));
    }

    #[test]
    fn top_left_rule_assigns_shared_edge_to_one_triangle() {
        let p = Vec2::new(1.5, 1.5);
        let first = point_in_triangle_top_left(
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 2.0),
            p,
        );
        let second = point_in_triangle_top_left(
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 2.0),
            Vec2::new(0.0, 2.0),
            p,
        );
        assert_ne!(first, second);
    }

    #[test]
    fn zbuffer_keeps_nearest_written_triangle() {
        let red = Rgb([255, 0, 0]);
        let green = Rgb([0, 255, 0]);
        let mut image = ImageBuffer::from_pixel(4, 4, Rgb([0, 0, 0]));
        let mut zbuffer = vec![f32::NEG_INFINITY; 16];
        triangle_zbuf(
            Vec3::new(0.0, 0.0, 0.1),
            Vec3::new(3.0, 0.0, 0.1),
            Vec3::new(0.0, 3.0, 0.1),
            &mut zbuffer,
            &mut image,
            red,
        );
        triangle_zbuf(
            Vec3::new(0.0, 0.0, 0.2),
            Vec3::new(3.0, 0.0, 0.2),
            Vec3::new(0.0, 3.0, 0.2),
            &mut zbuffer,
            &mut image,
            green,
        );
        assert_eq!(*image.get_pixel(1, 1), green);
    }

    #[test]
    fn depth_state_can_disable_test_and_writes() {
        let red = Rgb([255, 0, 0]);
        let green = Rgb([0, 255, 0]);
        let mut image = ImageBuffer::from_pixel(4, 4, Rgb([0, 0, 0]));
        let mut zbuffer = vec![0.5; 16];

        triangle_zbuf_with_state(
            Vec3::new(0.0, 0.0, 0.1),
            Vec3::new(3.0, 0.0, 0.1),
            Vec3::new(0.0, 3.0, 0.1),
            &mut zbuffer,
            &mut image,
            red,
            DepthState {
                test_enabled: false,
                write_enabled: false,
            },
        );
        assert_eq!(*image.get_pixel(1, 1), red);
        assert_eq!(zbuffer[5], 0.5);

        triangle_zbuf_with_state(
            Vec3::new(0.0, 0.0, 0.6),
            Vec3::new(3.0, 0.0, 0.6),
            Vec3::new(0.0, 3.0, 0.6),
            &mut zbuffer,
            &mut image,
            green,
            DepthState::default(),
        );
        assert_eq!(*image.get_pixel(1, 1), green);
        assert_eq!(zbuffer[5], 0.6);
    }

    #[test]
    fn viewport_maps_origin_to_center() {
        let vp = viewport(0.0, 0.0, 100.0, 80.0, 255.0);
        let p = transform_point(&vp, Vec3::ZERO);
        assert!((p.x - 50.0).abs() < EPSILON);
        assert!((p.y - 40.0).abs() < EPSILON);
        assert!((p.z - 127.5).abs() < EPSILON);
    }

    #[test]
    fn ssao_output_is_deterministic_and_bounded() {
        let zbuffer = vec![1.0, 1.0, 1.0, 1.0, 0.0, 2.0, 1.0, 1.0, 1.0];
        let ao = compute_ssao(&zbuffer, 3, 3, 1, 4);
        assert_eq!(ao.len(), 9);
        assert!(ao.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(ao[4] < 1.0);
    }

    #[test]
    fn culling_classifies_screen_space_winding() {
        let ccw = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        assert!(should_cull_screen_triangle_with_front_face(
            &ccw,
            CullMode::Front,
            FrontFace::Ccw
        ));
        assert!(!should_cull_screen_triangle_with_front_face(
            &ccw,
            CullMode::Back,
            FrontFace::Ccw
        ));
        assert!(!should_cull_screen_triangle_with_front_face(
            &ccw,
            CullMode::Off,
            FrontFace::Ccw
        ));
        assert!(!should_cull_screen_triangle_with_front_face(
            &ccw,
            CullMode::Front,
            FrontFace::Cw
        ));
        assert!(should_cull_screen_triangle_with_front_face(
            &ccw,
            CullMode::Back,
            FrontFace::Cw
        ));
    }

    #[test]
    fn texture_sampling_supports_repeat_and_clamp_wrap() {
        let tex = ImageBuffer::from_fn(2, 2, |x, y| match (x, y) {
            (0, 0) => Rgb([255, 0, 0]),
            (1, 0) => Rgb([0, 255, 0]),
            (0, 1) => Rgb([0, 0, 255]),
            _ => Rgb([255, 255, 255]),
        });
        let repeated = sample_texture(
            &tex,
            Vec2::new(1.25, 0.25),
            TextureSampler {
                wrap: TextureWrap::Repeat,
                filter: TextureFilter::Nearest,
            },
        );
        let clamped = sample_texture(
            &tex,
            Vec2::new(1.25, 0.25),
            TextureSampler {
                wrap: TextureWrap::Clamp,
                filter: TextureFilter::Nearest,
            },
        );
        assert_ne!(repeated, clamped);
    }

    #[test]
    fn texture_sampling_supports_linear_filtering() {
        let tex = ImageBuffer::from_fn(2, 2, |x, y| match (x, y) {
            (0, 0) => Rgb([0, 0, 0]),
            (1, 0) => Rgb([100, 0, 0]),
            (0, 1) => Rgb([0, 100, 0]),
            _ => Rgb([100, 100, 0]),
        });
        let nearest = sample_texture(
            &tex,
            Vec2::new(0.5, 0.5),
            TextureSampler {
                wrap: TextureWrap::Clamp,
                filter: TextureFilter::Nearest,
            },
        );
        let linear = sample_texture(
            &tex,
            Vec2::new(0.5, 0.5),
            TextureSampler {
                wrap: TextureWrap::Clamp,
                filter: TextureFilter::Linear,
            },
        );
        assert_ne!(nearest, linear);
        assert_eq!(linear, Rgb([50, 50, 0]));
    }

    #[test]
    fn mipmap_generation_and_sampling_are_deterministic() {
        let tex = ImageBuffer::from_fn(4, 4, |x, y| {
            Rgb([(x * 40) as u8, (y * 40) as u8, ((x + y) * 20) as u8])
        });
        let mipmaps = build_mipmaps(&tex);
        assert_eq!(mipmaps.len(), 3);
        assert_eq!(mipmaps[0].dimensions(), (4, 4));
        assert_eq!(mipmaps[1].dimensions(), (2, 2));
        assert_eq!(mipmaps[2].dimensions(), (1, 1));
        let sampled = sample_texture_with_mipmaps(
            &tex,
            Some(&mipmaps),
            Vec2::new(0.25, 0.75),
            TextureSampler {
                wrap: TextureWrap::Clamp,
                filter: TextureFilter::Mipmap,
            },
            1.0,
        );
        // uv (0.25, 0.75) is the centre of level 1's top-left texel, the
        // average of level 0's (0,0,0), (40,0,20), (0,40,20) and (40,40,40).
        assert_eq!(sampled, Rgb([20, 20, 20]));
    }

    #[test]
    fn near_plane_clip_splits_crossing_triangle() {
        let clipped = clip_triangle_against_near_plane(
            [
                Vec3::new(-1.0, -1.0, -2.0),
                Vec3::new(1.0, -1.0, -2.0),
                Vec3::new(0.0, 1.0, 0.5),
            ],
            0.1,
        );
        assert_eq!(clipped.len(), 2);
        assert!(clipped
            .iter()
            .flatten()
            .all(|vertex| vertex.z <= -0.1 + EPSILON));
    }

    #[test]
    fn near_plane_clip_preserves_source_barycentric_coordinates() {
        let clipped = clip_varying_triangle_against_near_plane(
            [
                ClippedVertex {
                    view_pos: Vec3::new(-1.0, -1.0, -2.0),
                    clip_pos: Vec4::new(-1.0, -1.0, -2.0, 1.0),
                    source_bc: Vec3::X,
                },
                ClippedVertex {
                    view_pos: Vec3::new(1.0, -1.0, -2.0),
                    clip_pos: Vec4::new(1.0, -1.0, -2.0, 1.0),
                    source_bc: Vec3::Y,
                },
                ClippedVertex {
                    view_pos: Vec3::new(0.0, 1.0, 0.5),
                    clip_pos: Vec4::new(0.0, 1.0, 0.5, 1.0),
                    source_bc: Vec3::Z,
                },
            ],
            0.1,
        );
        assert_eq!(clipped.len(), 2);
        assert!(clipped.iter().flatten().all(|vertex| {
            (vertex.source_bc.x + vertex.source_bc.y + vertex.source_bc.z - 1.0).abs() < EPSILON
        }));
    }

    #[test]
    fn frustum_clip_rejects_fully_outside_triangle() {
        let clipped = clip_varying_triangle_against_frustum(
            [
                clip_test_vertex(Vec4::new(-3.0, 0.0, 0.0, 1.0), Vec3::X),
                clip_test_vertex(Vec4::new(-2.5, 0.5, 0.0, 1.0), Vec3::Y),
                clip_test_vertex(Vec4::new(-2.5, -0.5, 0.0, 1.0), Vec3::Z),
            ],
            0.1,
            10.0,
        );
        assert!(clipped.is_empty());
    }

    #[test]
    fn frustum_clip_preserves_varyings_when_crossing_multiple_planes() {
        let clipped = clip_varying_triangle_against_frustum(
            [
                clip_test_vertex(Vec4::new(-2.0, 0.0, 0.0, 1.0), Vec3::X),
                clip_test_vertex(Vec4::new(0.0, 2.0, 0.0, 1.0), Vec3::Y),
                clip_test_vertex(Vec4::new(0.4, 0.4, 0.0, 1.0), Vec3::Z),
            ],
            0.1,
            10.0,
        );
        assert!(!clipped.is_empty());
        for vertex in clipped.iter().flatten() {
            assert!(vertex.clip_pos.x + vertex.clip_pos.w >= -EPSILON);
            assert!(vertex.clip_pos.w - vertex.clip_pos.x >= -EPSILON);
            assert!(vertex.clip_pos.y + vertex.clip_pos.w >= -EPSILON);
            assert!(vertex.clip_pos.w - vertex.clip_pos.y >= -EPSILON);
            assert!(
                (vertex.source_bc.x + vertex.source_bc.y + vertex.source_bc.z - 1.0).abs()
                    < EPSILON
            );
        }
    }

    #[test]
    fn blend_modes_apply_alpha_and_additive_math() {
        let dst = Rgb([100, 20, 10]);
        let src = Fragment::new(Rgb([200, 100, 50]), 0.5);
        assert_eq!(
            blend_fragment(dst, src, BlendMode::Alpha),
            Rgb([150, 60, 30])
        );
        assert_eq!(
            blend_fragment(dst, src, BlendMode::Additive),
            Rgb([200, 70, 35])
        );
        assert_eq!(blend_fragment(dst, src, BlendMode::Off), src.colour);
    }

    #[test]
    fn scissor_limits_raster_output() {
        let clear = Rgb([3, 4, 5]);
        let options = RenderOptions {
            width: 64,
            height: 64,
            mode: RenderMode::Flat,
            camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
            light_dir: Vec3::new(0.0, 0.0, 1.0),
            render_state: RenderState {
                clear_color: clear,
                scissor: Some(ScissorRect {
                    x: 24,
                    y: 24,
                    width: 8,
                    height: 8,
                }),
                ..RenderState::default()
            },
            ..RenderOptions::default()
        };
        let output = render_model(&tiny_model(), &options);
        let changed = output
            .image
            .pixels()
            .filter(|pixel| **pixel != clear)
            .count();
        assert!(changed > 0);
        assert!(changed <= 8 * 8);
    }

    #[test]
    fn color_write_can_be_disabled_while_depth_writes_continue() {
        let clear = Rgb([9, 8, 7]);
        let options = RenderOptions {
            width: 32,
            height: 32,
            mode: RenderMode::Flat,
            camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
            light_dir: Vec3::new(0.0, 0.0, 1.0),
            render_state: RenderState {
                clear_color: clear,
                color_write: false,
                ..RenderState::default()
            },
            ..RenderOptions::default()
        };
        let output = render_model(&tiny_model(), &options);
        assert!(output.image.pixels().all(|pixel| *pixel == clear));
        assert!(output.zbuffer.iter().any(|z| z.is_finite()));
    }

    #[test]
    fn normal_map_mode_uses_supplied_normal_texture() {
        let options = RenderOptions {
            width: 32,
            height: 32,
            mode: RenderMode::NormalMap,
            camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
            light_dir: Vec3::new(0.0, 0.0, 1.0),
            normal_map: Some(neutral_normal_map(2)),
            ..RenderOptions::default()
        };
        let output = render_model(&tiny_model(), &options);
        assert_eq!(output.image.dimensions(), (32, 32));
        assert!(output
            .image
            .pixels()
            .any(|pixel| *pixel != DEFAULT_BACKGROUND));
    }

    #[test]
    fn shadow_options_control_debug_shadow_map_size() {
        let options = RenderOptions {
            width: 64,
            height: 64,
            mode: RenderMode::Shadow,
            camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
            light_dir: Vec3::new(0.0, 0.0, 1.0),
            debug_outputs: true,
            shadow: ShadowOptions {
                size: 32,
                bias: 2.0,
                filter: ShadowFilter::Pcf,
            },
            ..RenderOptions::default()
        };
        let output = render_model(&tiny_model(), &options);
        assert_eq!(output.debug.shadow.as_ref().unwrap().dimensions(), (32, 32));
    }

    #[test]
    fn debug_outputs_include_depth_normals_shadow_and_ao() {
        let options = RenderOptions {
            width: 64,
            height: 64,
            mode: RenderMode::Ssao,
            camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
            light_dir: Vec3::new(0.0, 0.0, 1.0),
            debug_outputs: true,
            ..RenderOptions::default()
        };
        let output = render_model(&tiny_model(), &options);
        assert_eq!(output.debug.depth.as_ref().unwrap().dimensions(), (64, 64));
        assert_eq!(
            output.debug.normals.as_ref().unwrap().dimensions(),
            (64, 64)
        );
        assert_eq!(output.debug.shadow.as_ref().unwrap().dimensions(), (64, 64));
        assert_eq!(output.debug.ao.as_ref().unwrap().dimensions(), (64, 64));
    }

    #[test]
    fn perspective_correct_barycentric_weights_by_reciprocal_w() {
        let corrected = perspective_correct_barycentric(Vec3::splat(1.0 / 3.0), [1.0, 0.5, 0.25]);
        assert!(corrected.x > corrected.y);
        assert!(corrected.y > corrected.z);
        assert!((corrected.x + corrected.y + corrected.z - 1.0).abs() < EPSILON);
    }

    // --- Golden images: one or more per render mode ---
    //
    // Goldens live in tests/golden/. After an intended change to rendering,
    // regenerate them with `UPDATE_GOLDENS=1 cargo test -p octo-render --lib golden`
    // and inspect every changed image before committing it.

    /// Channel difference allowed per pixel.
    const GOLDEN_TOLERANCE: u8 = 2;
    /// Share of pixels allowed past the tolerance, for silhouette pixels whose
    /// coverage can flip with last-bit float differences between platforms.
    const GOLDEN_OUTLIER_FRACTION: f32 = 0.0025;

    fn assert_matches_golden(name: &str, actual: &RgbImage) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/golden")
            .join(format!("{name}.png"));
        if std::env::var_os("UPDATE_GOLDENS").is_some() {
            actual.save(&path).unwrap();
            return;
        }
        let expected = image::open(&path)
            .unwrap_or_else(|err| {
                panic!(
                    "cannot read golden {}: {err}; regenerate with UPDATE_GOLDENS=1",
                    path.display()
                )
            })
            .to_rgb8();
        assert_eq!(actual.dimensions(), expected.dimensions(), "{name}: size");
        let mut outliers = Vec::new();
        for (idx, (a, e)) in actual.pixels().zip(expected.pixels()).enumerate() {
            let delta = (0..3).map(|c| a[c].abs_diff(e[c])).max().unwrap();
            if delta > GOLDEN_TOLERANCE {
                outliers.push((idx, delta, *a, *e));
            }
        }
        let allowed = (actual.len() as f32 / 3.0 * GOLDEN_OUTLIER_FRACTION).floor() as usize;
        assert!(
            outliers.len() <= allowed,
            "{name}: {} pixels differ by more than {GOLDEN_TOLERANCE} (at most {allowed} allowed); first: {:?}",
            outliers.len(),
            outliers.first()
        );
    }

    fn teapot() -> Model {
        Model::load("resources/teapot.obj").unwrap()
    }

    fn golden_options(mode: RenderMode, size: u32) -> RenderOptions {
        RenderOptions {
            width: size,
            height: size,
            mode,
            ..RenderOptions::default()
        }
    }

    #[test]
    fn golden_wireframe_teapot() {
        let output = render_model(&teapot(), &golden_options(RenderMode::Wireframe, 64));
        assert_matches_golden("wireframe-teapot-64", &output.image);
    }

    #[test]
    fn golden_flat_teapot() {
        let output = render_model(&teapot(), &golden_options(RenderMode::Flat, 64));
        assert_matches_golden("flat-teapot-64", &output.image);
    }

    #[test]
    fn golden_flat_triangle() {
        let options = RenderOptions {
            camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
            light_dir: Vec3::new(0.0, 0.0, 1.0),
            ..golden_options(RenderMode::Flat, 64)
        };
        let output = render_model(&tiny_model(), &options);
        assert_matches_golden("flat-triangle-64", &output.image);
    }

    #[test]
    fn golden_gouraud_teapot() {
        let output = render_model(&teapot(), &golden_options(RenderMode::Gouraud, 64));
        assert_matches_golden("gouraud-teapot-64", &output.image);
    }

    #[test]
    fn golden_normal_debug_teapot() {
        let output = render_model(&teapot(), &golden_options(RenderMode::NormalDebug, 64));
        assert_matches_golden("normal-debug-teapot-64", &output.image);
    }

    #[test]
    fn golden_shadow_teapot() {
        let output = render_model(&teapot(), &golden_options(RenderMode::Shadow, 64));
        assert_matches_golden("shadow-teapot-64", &output.image);
    }

    #[test]
    fn golden_shadow_pcf_teapot() {
        let options = RenderOptions {
            shadow: ShadowOptions {
                filter: ShadowFilter::Pcf,
                ..ShadowOptions::default()
            },
            ..golden_options(RenderMode::Shadow, 64)
        };
        let output = render_model(&teapot(), &options);
        assert_matches_golden("shadow-pcf-teapot-64", &output.image);
    }

    #[test]
    fn golden_ssao_teapot() {
        let output = render_model(&teapot(), &golden_options(RenderMode::Ssao, 64));
        assert_matches_golden("ssao-teapot-64", &output.image);
    }

    #[test]
    fn golden_normal_map_quad() {
        let options = RenderOptions {
            light_dir: Vec3::new(1.0, 1.0, 1.0),
            texture: Some(image::open("resources/checker.ppm").unwrap().to_rgb8()),
            normal_map: Some(
                image::open("resources/normal-checker.ppm")
                    .unwrap()
                    .to_rgb8(),
            ),
            texture_sampler: TextureSampler {
                wrap: TextureWrap::Repeat,
                filter: TextureFilter::Linear,
            },
            ..golden_options(RenderMode::NormalMap, 64)
        };
        let model = Model::load("resources/textured-quad.obj").unwrap();
        let output = render_model(&model, &options);
        assert_matches_golden("normal-map-quad-64", &output.image);
    }

    #[test]
    fn golden_mtl_textured_quad() {
        let output = render_material_quad(TextureFilter::Nearest, BlendMode::Off, None);
        assert_matches_golden("material-quad-32", &output);
    }

    #[test]
    fn golden_alpha_blended_quad() {
        let output = render_material_quad(TextureFilter::Nearest, BlendMode::Alpha, Some(0.45));
        assert_matches_golden("material-quad-alpha-32", &output);
    }

    #[test]
    fn golden_mipmapped_quad_is_minified() {
        // A 64x64 one-texel checker drawn about 20 px wide: the selected mip
        // level is well above 0, so this golden differs from bilinear.
        let mut model = empty_model();
        push_quad(
            &mut model,
            [
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            Some(Vec3::Z),
            None,
        );
        let fine = ImageBuffer::from_fn(64, 64, |x, y| {
            if (x + y) % 2 == 0 {
                Rgb([240, 240, 240])
            } else {
                Rgb([40, 70, 140])
            }
        });
        let render = |filter: TextureFilter| {
            render_model(
                &model,
                &RenderOptions {
                    camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
                    light_dir: Vec3::Z,
                    texture_mipmaps: build_mipmaps(&fine),
                    texture: Some(fine.clone()),
                    texture_sampler: TextureSampler {
                        wrap: TextureWrap::Repeat,
                        filter,
                    },
                    ..golden_options(RenderMode::Texture, 24)
                },
            )
            .image
        };
        let mipmapped = render(TextureFilter::Mipmap);
        assert!(mipmapped != render(TextureFilter::Linear));
        assert_matches_golden("fine-checker-mipmap-24", &mipmapped);
    }

    fn render_material_quad(
        filter: TextureFilter,
        blend_mode: BlendMode,
        alpha_override: Option<f32>,
    ) -> RgbImage {
        let model = Model::load("resources/material-quad.obj").unwrap();
        let material = model.materials.first().unwrap();
        let texture = image::open(material.diffuse_map.as_ref().unwrap())
            .unwrap()
            .to_rgb8();
        let texture_mipmaps = if filter == TextureFilter::Mipmap {
            build_mipmaps(&texture)
        } else {
            Vec::new()
        };
        let mut material_state = material.material;
        if let Some(alpha) = alpha_override {
            material_state.alpha = alpha;
        }
        let mut render_state = RenderState {
            blend_mode,
            ..RenderState::default()
        };
        if blend_mode != BlendMode::Off {
            render_state.depth = DepthState {
                test_enabled: false,
                write_enabled: false,
            };
        }
        let options = RenderOptions {
            width: 32,
            height: 32,
            mode: RenderMode::Texture,
            light_dir: Vec3::new(0.0, 0.0, 1.0),
            texture: Some(texture),
            texture_mipmaps,
            texture_sampler: TextureSampler {
                wrap: TextureWrap::Clamp,
                filter,
            },
            material: material_state,
            render_state,
            ..RenderOptions::default()
        };
        render_model(&model, &options).image
    }

    // --- Regression tests for the December 2026 audit findings ---

    fn empty_model() -> Model {
        Model {
            vertices: Vec::new(),
            texcoords: Vec::new(),
            normals: Vec::new(),
            faces: Vec::new(),
            materials: Vec::new(),
            face_materials: Vec::new(),
        }
    }

    /// Append a UV-mapped quad. `corners` run counter-clockwise when seen
    /// from the side the quad faces.
    fn push_quad(
        model: &mut Model,
        corners: [Vec3; 4],
        normal: Option<Vec3>,
        material: Option<usize>,
    ) {
        let base_v = model.vertices.len();
        let base_t = model.texcoords.len();
        model.vertices.extend(corners);
        model.texcoords.extend([
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ]);
        let vn = normal.map(|n| {
            model.normals.push(n.normalize());
            model.normals.len() - 1
        });
        let fv = |i: usize| FaceVertex {
            v: base_v + i,
            vt: Some(base_t + i),
            vn,
        };
        model.faces.push([fv(0), fv(1), fv(2)]);
        model.faces.push([fv(0), fv(2), fv(3)]);
        model.face_materials.extend([material, material]);
    }

    /// Unit sphere with outward-facing (counter-clockwise) triangles.
    fn sphere_model(rings: usize, segments: usize, with_normals: bool) -> Model {
        let mut vertices = Vec::new();
        for r in 0..=rings {
            let theta = std::f32::consts::PI * r as f32 / rings as f32;
            for s in 0..segments {
                let phi = std::f32::consts::TAU * s as f32 / segments as f32;
                vertices.push(Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ));
            }
        }
        let idx = |r: usize, s: usize| r * segments + s % segments;
        let mut faces = Vec::new();
        for r in 0..rings {
            for s in 0..segments {
                for [a, b, c] in [
                    [idx(r, s), idx(r + 1, s), idx(r, s + 1)],
                    [idx(r, s + 1), idx(r + 1, s), idx(r + 1, s + 1)],
                ] {
                    let (pa, pb, pc) = (vertices[a], vertices[b], vertices[c]);
                    let n = (pb - pa).cross(pc - pa);
                    if n.length_squared() < 1e-12 {
                        continue;
                    }
                    let [a, b, c] = if n.dot(pa + pb + pc) >= 0.0 {
                        [a, b, c]
                    } else {
                        [a, c, b]
                    };
                    faces.push([a, b, c].map(|v| FaceVertex {
                        v,
                        vt: None,
                        vn: with_normals.then_some(v),
                    }));
                }
            }
        }
        let normals = if with_normals {
            vertices.iter().map(|v| v.normalize()).collect()
        } else {
            Vec::new()
        };
        let face_materials = vec![None; faces.len()];
        Model {
            vertices,
            texcoords: Vec::new(),
            normals,
            faces,
            materials: Vec::new(),
            face_materials,
        }
    }

    /// Round-trip a model through the OBJ loader (positions and faces only).
    fn reload_without_normals(model: &Model) -> Model {
        let mut text = String::new();
        for v in &model.vertices {
            text.push_str(&format!("v {} {} {}\n", v.x, v.y, v.z));
        }
        for face in &model.faces {
            text.push_str(&format!(
                "f {} {} {}\n",
                face[0].v + 1,
                face[1].v + 1,
                face[2].v + 1
            ));
        }
        Model::load(temp_obj(&text)).unwrap()
    }

    fn render_with(
        model: &Model,
        mode: RenderMode,
        size: (u32, u32),
        camera: Vec3,
        light: Vec3,
        material: Material,
    ) -> RgbImage {
        render_model(
            model,
            &RenderOptions {
                width: size.0,
                height: size.1,
                mode,
                camera_eye: Some(camera),
                light_dir: light,
                material,
                ..RenderOptions::default()
            },
        )
        .image
    }

    fn luminance(pixel: &Rgb<u8>) -> f32 {
        0.2126 * pixel[0] as f32 + 0.7152 * pixel[1] as f32 + 0.0722 * pixel[2] as f32
    }

    /// Brightness-weighted centroid of the non-background pixels, relative to
    /// the image centre, with +y pointing up.
    fn brightness_offset(image: &RgbImage) -> Vec2 {
        let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
        for (x, y, pixel) in image.enumerate_pixels() {
            if *pixel == DEFAULT_BACKGROUND {
                continue;
            }
            let w = luminance(pixel);
            sx += w * (x as f32 + 0.5);
            sy += w * (y as f32 + 0.5);
            sw += w;
        }
        assert!(sw > 0.0, "image has no lit pixels");
        Vec2::new(
            sx / sw - image.width() as f32 / 2.0,
            image.height() as f32 / 2.0 - sy / sw,
        )
    }

    fn foreground_bounds(image: &RgbImage) -> (u32, u32) {
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (u32::MAX, 0, u32::MAX, 0);
        for (x, y, pixel) in image.enumerate_pixels() {
            if *pixel != DEFAULT_BACKGROUND {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
        assert!(min_x <= max_x, "image is empty");
        (max_x - min_x + 1, max_y - min_y + 1)
    }

    fn unlit_material() -> Material {
        Material {
            ambient: 0.0,
            ..Material::default()
        }
    }

    #[test]
    fn every_lit_mode_lights_the_side_facing_the_light() {
        let with_normals = sphere_model(24, 48, true);
        let without_normals = reload_without_normals(&sphere_model(24, 48, false));
        let light = Vec3::new(1.0, 1.0, 1.0);
        let camera = Vec3::new(0.0, 0.0, 3.0);
        for (name, model, mode) in [
            ("flat", &without_normals, RenderMode::Flat),
            ("gouraud with vn", &with_normals, RenderMode::Gouraud),
            ("gouraud without vn", &without_normals, RenderMode::Gouraud),
            ("texture", &with_normals, RenderMode::Texture),
            ("normal-map", &with_normals, RenderMode::NormalMap),
            ("shadow", &without_normals, RenderMode::Shadow),
        ] {
            let image = render_with(model, mode, (96, 96), camera, light, unlit_material());
            let offset = brightness_offset(&image);
            assert!(
                offset.x > 3.0 && offset.y > 3.0,
                "{name}: brightness centroid at {offset:?}, expected the upper right"
            );
        }
    }

    #[test]
    fn light_direction_stays_fixed_in_world_space_when_the_camera_moves() {
        let model = sphere_model(24, 48, true);
        for mode in [RenderMode::Flat, RenderMode::Gouraud, RenderMode::Shadow] {
            let front = render_with(
                &model,
                mode,
                (96, 96),
                Vec3::new(0.0, 0.0, 3.0),
                Vec3::X,
                unlit_material(),
            );
            let back = render_with(
                &model,
                mode,
                (96, 96),
                Vec3::new(0.0, 0.0, -3.0),
                Vec3::X,
                unlit_material(),
            );
            let (front, back) = (brightness_offset(&front), brightness_offset(&back));
            assert!(front.x > 3.0, "{mode:?} from +z: lit side at {front:?}");
            assert!(back.x < -3.0, "{mode:?} from -z: lit side at {back:?}");
        }
    }

    #[test]
    fn shadow_map_does_not_darken_a_convex_surface_facing_the_light() {
        let model = sphere_model(32, 64, true);
        let camera = Vec3::new(0.0, 0.0, 3.0);
        let light = Vec3::new(1.0, 1.0, 1.0);
        let material = Material {
            ambient: 0.1,
            ..Material::default()
        };
        let lit = render_with(
            &model,
            RenderMode::Gouraud,
            (128, 128),
            camera,
            light,
            material,
        );
        let shadowed = render_with(
            &model,
            RenderMode::Shadow,
            (128, 128),
            camera,
            light,
            material,
        );
        let (mut considered, mut darkened) = (0, 0);
        for (a, b) in lit.pixels().zip(shadowed.pixels()) {
            // Skip the background and the terminator band, where n.l < 0.2.
            if *a == DEFAULT_BACKGROUND || luminance(a) < 0.3 * 220.0 {
                continue;
            }
            considered += 1;
            if luminance(b) + 2.0 < luminance(a) {
                darkened += 1;
            }
        }
        assert!(considered > 1000, "only {considered} lit pixels");
        assert!(
            darkened * 100 <= considered * 2,
            "{darkened} of {considered} lit pixels are in shadow"
        );
    }

    #[test]
    fn an_occluder_casts_its_shadow_away_from_the_light() {
        let mut model = empty_model();
        let ground = [
            Vec3::new(-3.0, 0.0, -3.0),
            Vec3::new(-3.0, 0.0, 3.0),
            Vec3::new(3.0, 0.0, 3.0),
            Vec3::new(3.0, 0.0, -3.0),
        ];
        let occluder = [
            Vec3::new(-0.5, 1.0, -0.5),
            Vec3::new(-0.5, 1.0, 0.5),
            Vec3::new(0.5, 1.0, 0.5),
            Vec3::new(0.5, 1.0, -0.5),
        ];
        push_quad(&mut model, ground, Some(Vec3::Y), None);
        push_quad(&mut model, occluder, Some(Vec3::Y), None);
        let camera = Vec3::new(0.0, 2.5, 2.5);
        let light = Vec3::new(1.0, 1.0, 0.0);
        let material = Material {
            ambient: 0.2,
            ..Material::default()
        };
        let size = (128, 128);
        let lit = render_with(&model, RenderMode::Gouraud, size, camera, light, material);
        let shadowed = render_with(&model, RenderMode::Shadow, size, camera, light, material);
        let (mut count, mut sum_x) = (0, 0.0);
        for ((x, _, a), b) in lit.enumerate_pixels().zip(shadowed.pixels()) {
            if *a != DEFAULT_BACKGROUND && luminance(b) + 10.0 < luminance(a) {
                count += 1;
                sum_x += x as f32 + 0.5;
            }
        }
        assert!(count > 50, "only {count} shadowed pixels");
        let centroid_x = sum_x / count as f32 - size.0 as f32 / 2.0;
        assert!(
            centroid_x < -5.0,
            "shadow centroid is {centroid_x} px from the centre; the light is on the +x side"
        );
    }

    #[test]
    fn unlit_surfaces_are_drawn_and_hide_what_is_behind_them() {
        let mut model = empty_model();
        // Back quad faces the camera and the light.
        push_quad(
            &mut model,
            [
                Vec3::new(-1.0, -1.0, -0.5),
                Vec3::new(1.0, -1.0, -0.5),
                Vec3::new(1.0, 1.0, -0.5),
                Vec3::new(-1.0, 1.0, -0.5),
            ],
            Some(Vec3::Z),
            None,
        );
        // Front quad faces away from the camera and the light.
        push_quad(
            &mut model,
            [
                Vec3::new(-1.0, -1.0, 0.5),
                Vec3::new(-1.0, 1.0, 0.5),
                Vec3::new(1.0, 1.0, 0.5),
                Vec3::new(1.0, -1.0, 0.5),
            ],
            Some(-Vec3::Z),
            None,
        );
        for mode in [
            RenderMode::Flat,
            RenderMode::Gouraud,
            RenderMode::Texture,
            RenderMode::NormalMap,
            RenderMode::Shadow,
        ] {
            let image = render_with(
                &model,
                mode,
                (64, 64),
                Vec3::new(0.0, 0.0, 3.0),
                Vec3::Z,
                unlit_material(),
            );
            let centre = image.get_pixel(32, 32);
            assert!(
                luminance(centre) < 10.0,
                "{mode:?}: centre pixel {centre:?} shows the lit quad behind the unlit one"
            );
        }
    }

    #[test]
    fn non_square_output_keeps_square_pixels() {
        let model = sphere_model(24, 48, true);
        for size in [(128, 64), (64, 128)] {
            let image = render_with(
                &model,
                RenderMode::Flat,
                size,
                Vec3::new(0.0, 0.0, 3.0),
                Vec3::Z,
                Material::default(),
            );
            let (w, h) = foreground_bounds(&image);
            assert!(
                w.abs_diff(h) <= 2,
                "sphere drawn {w}x{h} px in a {}x{} image",
                size.0,
                size.1
            );
        }
    }

    #[test]
    fn clipping_does_not_change_the_attributes_of_surviving_pixels() {
        let mut model = empty_model();
        push_quad(
            &mut model,
            [
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            Some(Vec3::Z),
            None,
        );
        let ramp = ImageBuffer::from_fn(32, 32, |x, y| Rgb([(x * 8) as u8, (y * 8) as u8, 128]));
        let render = |near_plane: f32, far_plane: f32| {
            render_model(
                &model,
                &RenderOptions {
                    width: 128,
                    height: 128,
                    mode: RenderMode::Texture,
                    camera_eye: Some(Vec3::new(2.6, 0.0, 1.5)),
                    light_dir: Vec3::Z,
                    texture: Some(ramp.clone()),
                    texture_sampler: TextureSampler {
                        wrap: TextureWrap::Clamp,
                        filter: TextureFilter::Nearest,
                    },
                    material: Material {
                        base_color: Rgb([255, 255, 255]),
                        ambient: 1.0,
                        diffuse: 0.0,
                        ..Material::default()
                    },
                    near_plane,
                    far_plane,
                    ..RenderOptions::default()
                },
            )
            .image
        };
        let reference = render(0.01, 1000.0);
        for (name, clipped) in [("far", render(0.01, 3.0)), ("near", render(2.6, 1000.0))] {
            let (mut shared, mut changed) = (0, 0);
            for (a, b) in reference.pixels().zip(clipped.pixels()) {
                if *a == DEFAULT_BACKGROUND || *b == DEFAULT_BACKGROUND {
                    continue;
                }
                shared += 1;
                if (0..3).any(|c| a[c].abs_diff(b[c]) > 8) {
                    changed += 1;
                }
            }
            assert!(shared > 500, "{name} plane: only {shared} shared pixels");
            assert!(
                changed * 100 <= shared,
                "{name} plane: clipping changed {changed} of {shared} surviving pixels"
            );
        }
    }

    #[test]
    fn specular_and_shininess_change_the_image() {
        let model = sphere_model(24, 48, true);
        let camera = Vec3::new(0.0, 0.0, 3.0);
        let matte = Material {
            ambient: 0.1,
            ..Material::default()
        };
        let glossy = Material {
            specular: 0.8,
            shininess: 32.0,
            ..matte
        };
        for mode in [
            RenderMode::Flat,
            RenderMode::Gouraud,
            RenderMode::Texture,
            RenderMode::NormalMap,
            RenderMode::Shadow,
        ] {
            let a = render_with(&model, mode, (64, 64), camera, Vec3::Z, matte);
            let b = render_with(&model, mode, (64, 64), camera, Vec3::Z, glossy);
            let (a, b) = (
                luminance(a.get_pixel(32, 32)),
                luminance(b.get_pixel(32, 32)),
            );
            assert!(
                b > a + 20.0,
                "{mode:?}: centre {a} without specular, {b} with"
            );
        }
    }

    #[test]
    fn gouraud_is_smooth_on_models_loaded_without_normals() {
        let model = reload_without_normals(&sphere_model(16, 32, false));
        let camera = Vec3::new(0.0, 0.0, 3.0);
        let light = Vec3::new(1.0, 1.0, 1.0);
        let material = Material::default();
        let flat = render_with(&model, RenderMode::Flat, (96, 96), camera, light, material);
        let smooth = render_with(
            &model,
            RenderMode::Gouraud,
            (96, 96),
            camera,
            light,
            material,
        );
        let distinct = |image: &RgbImage| {
            image
                .pixels()
                .map(|p| (p[0], p[1], p[2]))
                .collect::<std::collections::HashSet<_>>()
                .len()
        };
        assert!(
            distinct(&smooth) > 2 * distinct(&flat),
            "gouraud has {} colours, flat {}",
            distinct(&smooth),
            distinct(&flat)
        );
    }

    #[test]
    fn generated_normals_weld_duplicated_seam_vertices() {
        // A shallow roof: two faces 40 degrees apart meeting along x = 0, each
        // with its own copy of the shared edge; one copy spells zero as -0.0,
        // as resources/teapot.obj does.
        let model = Model::load(temp_obj(
            "\
v 0 0 1
v 0 1 1
v -1 0 0.64
v -0.0 0 1
v -0.0 1 1
v 1 0 0.64
f 1 2 3
f 4 6 5
",
        ))
        .unwrap();
        let shared_a = model.vertex_normal(0, 0);
        let shared_b = model.vertex_normal(1, 0);
        assert!(
            (shared_a - shared_b).length() < 1e-6,
            "seam normals differ: {shared_a:?} vs {shared_b:?}"
        );
        // The welded normal is the average of the two faces' normals.
        assert!((shared_a - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-6);
    }

    #[test]
    fn generated_normals_do_not_depend_on_model_scale() {
        let teapot = teapot();
        let scaled = |factor: f32| {
            let mut model = teapot.clone();
            for v in &mut model.vertices {
                *v *= factor;
            }
            reload_without_normals(&model)
        };
        let camera = DEFAULT_CAMERA_EYE;
        let light = default_light_dir();
        let render = |model: &Model| {
            render_with(
                model,
                RenderMode::Gouraud,
                (96, 96),
                camera,
                light,
                Material::default(),
            )
        };
        let (reference, small) = (render(&scaled(1.0)), render(&scaled(0.01)));
        let differing = reference
            .pixels()
            .zip(small.pixels())
            .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 2))
            .count();
        assert!(
            differing <= 23,
            "{differing} pixels differ between the teapot at scale 1 and at scale 0.01"
        );
    }

    #[test]
    fn generated_normals_keep_hard_edges_and_honour_smoothing_groups() {
        let cube = |smoothing: &str| {
            Model::load(temp_obj(&format!(
                "\
v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
{smoothing}
f 5 6 7 8
f 2 1 4 3
f 6 2 3 7
f 1 5 8 4
f 8 7 3 4
f 1 2 6 5
"
            )))
            .unwrap()
        };
        let assert_flat = |model: &Model, label: &str| {
            for face_idx in 0..model.faces.len() {
                for vert_idx in 0..3 {
                    let n = model.vertex_normal(face_idx, vert_idx);
                    assert!(
                        (n - model.face_normal(face_idx)).length() < 1e-5,
                        "{label}: face {face_idx} corner {vert_idx} has normal {n:?}"
                    );
                }
            }
        };
        // No smoothing groups: the cube's 90 degree edges exceed the crease angle.
        assert_flat(&cube(""), "no groups");
        // `s off` asks for flat faces explicitly.
        assert_flat(&cube("s off"), "s off");
        // `s 1` smooths everything in group 1; angle weighting makes every
        // corner normal the exact diagonal, however the quads are split.
        let smooth = cube("s 1");
        for face_idx in 0..smooth.faces.len() {
            for vert_idx in 0..3 {
                let p = smooth.vertices[smooth.faces[face_idx][vert_idx].v];
                let n = smooth.vertex_normal(face_idx, vert_idx);
                assert!(
                    (n - p.normalize()).length() < 1e-5,
                    "s 1: corner {p:?} has normal {n:?}"
                );
            }
        }
    }

    #[test]
    fn ssao_does_not_darken_the_near_side_of_a_depth_step() {
        // Left half far (z = 0), right half near (z = 50): the near surface is
        // the occluder and must stay open; the far side beside it is occluded.
        let (w, h) = (40u32, 21u32);
        let zbuffer = (0..h)
            .flat_map(|_| (0..w).map(|x| if x < 20 { 0.0 } else { 50.0 }))
            .collect::<Vec<f32>>();
        let ao = compute_ssao(&zbuffer, w, h, 5, 8);
        let at = |x: u32| ao[(x + 10 * w) as usize];
        assert!(at(20) > 0.99, "near edge darkened to {}", at(20));
        assert!(
            at(19) < 0.8,
            "far side next to the step not occluded: {}",
            at(19)
        );
    }

    #[test]
    fn shadow_pass_ignores_the_main_pass_scissor_and_depth_write_state() {
        let model = sphere_model(16, 32, true);
        let shadow_map = |render_state: RenderState| {
            render_model(
                &model,
                &RenderOptions {
                    width: 64,
                    height: 64,
                    mode: RenderMode::Shadow,
                    debug_outputs: true,
                    render_state,
                    ..RenderOptions::default()
                },
            )
            .debug
            .shadow
            .unwrap()
        };
        let reference = shadow_map(RenderState::default());
        for (name, state) in [
            (
                "depth write off",
                RenderState {
                    depth: DepthState {
                        test_enabled: true,
                        write_enabled: false,
                    },
                    ..RenderState::default()
                },
            ),
            (
                "scissor",
                RenderState {
                    scissor: Some(ScissorRect {
                        x: 0,
                        y: 0,
                        width: 8,
                        height: 8,
                    }),
                    ..RenderState::default()
                },
            ),
            (
                "cull front",
                RenderState {
                    cull_mode: CullMode::Front,
                    ..RenderState::default()
                },
            ),
        ] {
            assert!(
                shadow_map(state) == reference,
                "{name} changed the shadow map"
            );
        }
    }

    #[test]
    fn usemtl_assigns_a_material_to_each_face() {
        let mut model = empty_model();
        push_quad(
            &mut model,
            [
                Vec3::new(-2.0, -1.0, 0.0),
                Vec3::new(-0.1, -1.0, 0.0),
                Vec3::new(-0.1, 1.0, 0.0),
                Vec3::new(-2.0, 1.0, 0.0),
            ],
            Some(Vec3::Z),
            Some(0),
        );
        push_quad(
            &mut model,
            [
                Vec3::new(0.1, -1.0, 0.0),
                Vec3::new(2.0, -1.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
                Vec3::new(0.1, 1.0, 0.0),
            ],
            Some(Vec3::Z),
            Some(1),
        );
        let lit = |base_color| Material {
            base_color,
            ambient: 1.0,
            diffuse: 0.0,
            ..Material::default()
        };
        let red = Rgb([250, 0, 0]);
        let green = Rgb([0, 250, 0]);
        for mode in [
            RenderMode::Flat,
            RenderMode::Gouraud,
            RenderMode::Texture,
            RenderMode::NormalMap,
            RenderMode::Shadow,
        ] {
            let image = render_model(
                &model,
                &RenderOptions {
                    width: 64,
                    height: 64,
                    mode,
                    camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
                    light_dir: Vec3::Z,
                    face_materials: vec![lit(red), lit(green)],
                    ..RenderOptions::default()
                },
            )
            .image;
            // Texture mode tints the built-in checker by each face's base
            // colour, so match on hue, not on an exact value.
            let reds = image
                .pixels()
                .filter(|p| p[0] > 40 && p[1] == 0 && p[2] == 0)
                .count();
            let greens = image
                .pixels()
                .filter(|p| p[1] > 40 && p[0] == 0 && p[2] == 0)
                .count();
            assert!(
                reds > 200 && greens > 200,
                "{mode:?}: {reds} red and {greens} green pixels"
            );
        }
    }

    #[test]
    fn ssao_leaves_tilted_planes_open_and_darkens_creases() {
        let (w, h) = (32u32, 32u32);
        let depth = |f: &dyn Fn(f32, f32) -> f32| {
            (0..h)
                .flat_map(|y| (0..w).map(move |x| (x as f32, y as f32)))
                .map(|(x, y)| f(x, y))
                .collect::<Vec<_>>()
        };
        let centre = (16 + 16 * w) as usize;
        // A steeply tilted plane is open: nothing rises above it.
        let tilted = depth(&|x, y| 0.8 * x + 0.3 * y);
        let ao = compute_ssao(&tilted, w, h, 5, 8);
        assert!(ao[centre] > 0.99, "tilted plane occluded: {}", ao[centre]);
        // A V-shaped valley along x = 16: both walls rise toward the viewer
        // (larger z is nearer), so the bottom of the crease is occluded.
        let valley = depth(&|x, _| 0.8 * (x - 16.0).abs());
        let ao = compute_ssao(&valley, w, h, 5, 8);
        assert!(ao[centre] < 0.8, "crease not occluded: {}", ao[centre]);
    }

    #[test]
    fn texture_sampling_uses_texel_centres() {
        let tex = ImageBuffer::from_fn(4, 1, |x, _| Rgb([(x * 60) as u8, 0, 0]));
        let sample = |u: f32, wrap: TextureWrap, filter: TextureFilter| {
            sample_texture(&tex, Vec2::new(u, 0.5), TextureSampler { wrap, filter })[0]
        };
        // u in [0, 0.25) is the first texel.
        assert_eq!(sample(0.2, TextureWrap::Clamp, TextureFilter::Nearest), 0);
        assert_eq!(sample(0.3, TextureWrap::Clamp, TextureFilter::Nearest), 60);
        assert_eq!(
            sample(0.99, TextureWrap::Clamp, TextureFilter::Nearest),
            180
        );
        // A texel centre returns that texel exactly.
        assert_eq!(sample(0.375, TextureWrap::Clamp, TextureFilter::Linear), 60);
        // Clamp holds the edge texel; repeat blends across the seam.
        assert_eq!(sample(0.0, TextureWrap::Clamp, TextureFilter::Linear), 0);
        assert_eq!(sample(0.0, TextureWrap::Repeat, TextureFilter::Linear), 90);
    }

    #[test]
    fn mipmap_filter_uses_coarser_levels_when_the_texture_is_minified() {
        let mut model = empty_model();
        push_quad(
            &mut model,
            [
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            Some(Vec3::Z),
            None,
        );
        let fine = ImageBuffer::from_fn(64, 64, |x, y| {
            if (x + y) % 2 == 0 {
                Rgb([255, 255, 255])
            } else {
                Rgb([0, 0, 0])
            }
        });
        let render = |filter: TextureFilter| {
            render_model(
                &model,
                &RenderOptions {
                    width: 24,
                    height: 24,
                    mode: RenderMode::Texture,
                    camera_eye: Some(Vec3::new(0.0, 0.0, 3.0)),
                    light_dir: Vec3::Z,
                    texture: Some(fine.clone()),
                    texture_mipmaps: build_mipmaps(&fine),
                    texture_sampler: TextureSampler {
                        wrap: TextureWrap::Repeat,
                        filter,
                    },
                    material: Material {
                        base_color: Rgb([255, 255, 255]),
                        ambient: 1.0,
                        diffuse: 0.0,
                        ..Material::default()
                    },
                    ..RenderOptions::default()
                },
            )
            .image
        };
        let spread = |image: &RgbImage| {
            let values = image
                .pixels()
                .filter(|p| **p != DEFAULT_BACKGROUND)
                .map(|p| p[0] as i32)
                .collect::<Vec<_>>();
            values.iter().max().unwrap() - values.iter().min().unwrap()
        };
        let (nearest, mipmap) = (
            render(TextureFilter::Nearest),
            render(TextureFilter::Mipmap),
        );
        assert!(
            spread(&nearest) > 200,
            "nearest spread {}",
            spread(&nearest)
        );
        assert!(spread(&mipmap) < 60, "mipmap spread {}", spread(&mipmap));
    }
}
