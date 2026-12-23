//! Where a figure can stand, worked out from the blockout geometry.

use std::collections::HashMap;

use glam::{Vec2, Vec3};
use octo_core::Model;

const CELL: f32 = 0.05;
/// Obstacles lower than this can be stepped over.
const STEP: f32 = 0.15;

pub struct WalkMap {
    /// Height of the floor: the level with the most upward-facing area.
    pub floor_y: f32,
    origin: Vec2,
    columns: usize,
    rows: usize,
    floor: Vec<bool>,
    blocked: Vec<bool>,
    radius: f32,
}

impl WalkMap {
    /// `radius` and `height` describe the figure, in metres.
    pub fn new(blockout: &Model, radius: f32, height: f32) -> Self {
        let triangles: Vec<[Vec3; 3]> = blockout
            .faces
            .iter()
            .map(|f| f.map(|v| blockout.vertices[v.v]))
            .collect();

        let mut levels: HashMap<i32, f32> = HashMap::new();
        for [a, b, c] in &triangles {
            let cross = (*b - *a).cross(*c - *a);
            if cross.y > 0.99 * cross.length() && cross.y > 0.0 {
                *levels.entry((a.y * 100.0).round() as i32).or_default() += cross.y;
            }
        }
        let floor_y = levels
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
            .map_or(0.0, |(level, _)| *level as f32 / 100.0);

        let (mut low, mut high) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for p in triangles.iter().flatten() {
            low = low.min(Vec2::new(p.x, p.z));
            high = high.max(Vec2::new(p.x, p.z));
        }
        let size = (high - low).max(Vec2::ZERO);
        let mut map = WalkMap {
            floor_y,
            origin: low,
            columns: (size.x / CELL).ceil() as usize + 1,
            rows: (size.y / CELL).ceil() as usize + 1,
            floor: Vec::new(),
            blocked: Vec::new(),
            radius,
        };
        map.floor = vec![false; map.columns * map.rows];
        map.blocked = vec![false; map.columns * map.rows];

        // Mark cells by sampling every triangle more finely than a cell.
        for [a, b, c] in &triangles {
            let longest = (*b - *a).length().max((*c - *a).length());
            let n = (longest / (CELL * 0.45)).ceil().max(1.0) as usize;
            for i in 0..=n {
                for j in 0..=n - i {
                    let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                    let p = *a + (*b - *a) * u + (*c - *a) * v;
                    let Some(cell) = map.cell(p.x, p.z) else {
                        continue;
                    };
                    let above = p.y - floor_y;
                    if above.abs() < 0.02 {
                        map.floor[cell] = true;
                    } else if above > STEP && above < height {
                        map.blocked[cell] = true;
                    }
                }
            }
        }
        map.fill_solids(&triangles, height);
        map
    }

    /// Block the cells inside closed objects, whose surfaces may be further
    /// from the middle than the figure is wide.
    fn fill_solids(&mut self, triangles: &[[Vec3; 3]], height: f32) {
        // Where a vertical line through each cell crosses the surfaces, and
        // whether it enters or leaves an object there on its way up.
        let mut crossings: Vec<Vec<(f32, bool)>> = vec![Vec::new(); self.blocked.len()];
        // Off the middle of the cell, to avoid running along shared edges.
        let offset = Vec2::new(0.4637, 0.5291);
        for [a, b, c] in triangles {
            let [pa, pb, pc] = [a, b, c].map(|p| (Vec2::new(p.x, p.z) - self.origin) / CELL);
            let area = (pb - pa).perp_dot(pc - pa);
            if area.abs() < 1e-6 {
                continue; // vertical
            }
            let low = (pa.min(pb).min(pc) - offset).ceil().max(Vec2::ZERO);
            let high = (pa.max(pb).max(pc) - offset).floor();
            for row in low.y as usize..(high.y + 1.0).max(0.0) as usize {
                for column in low.x as usize..(high.x + 1.0).max(0.0) as usize {
                    let p = Vec2::new(column as f32, row as f32) + offset;
                    let v = (p - pa).perp_dot(pc - pa) / area;
                    let w = (pb - pa).perp_dot(p - pa) / area;
                    if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
                        let y = a.y + (b.y - a.y) * v + (c.y - a.y) * w;
                        // Positive area in x and z means the face looks down.
                        crossings[row * self.columns + column].push((y, area > 0.0));
                    }
                }
            }
        }
        let (low, high) = (self.floor_y + STEP, self.floor_y + height);
        for (cell, line) in crossings.iter_mut().enumerate() {
            line.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (mut inside, mut from) = (0, 0.0);
            for &(y, enters) in line.iter() {
                if inside > 0 && from < high && y > low {
                    self.blocked[cell] = true;
                }
                inside = if enters {
                    inside + 1
                } else {
                    (inside - 1).max(0)
                };
                from = y;
            }
        }
    }

    fn cell(&self, x: f32, z: f32) -> Option<usize> {
        let c = ((x - self.origin.x) / CELL).floor();
        let r = ((z - self.origin.y) / CELL).floor();
        let inside = c >= 0.0 && r >= 0.0 && c < self.columns as f32 && r < self.rows as f32;
        inside.then(|| r as usize * self.columns + c as usize)
    }

    /// Whether the whole figure fits here: floor below it, nothing in the way.
    pub fn is_free(&self, at: Vec2) -> bool {
        let reach = (self.radius / CELL).ceil() as i32;
        for dr in -reach..=reach {
            for dc in -reach..=reach {
                let offset = Vec2::new(dc as f32, dr as f32) * CELL;
                if offset.length() > self.radius {
                    continue;
                }
                let p = at + offset;
                match self.cell(p.x, p.y) {
                    Some(cell) if self.floor[cell] && !self.blocked[cell] => {}
                    _ => return false,
                }
            }
        }
        true
    }

    /// Move by `delta`, sliding along whatever is in the way.
    pub fn walk(&self, from: Vec2, delta: Vec2) -> Vec2 {
        let tries = [delta, Vec2::new(delta.x, 0.0), Vec2::new(0.0, delta.y)];
        tries
            .into_iter()
            .filter(|d| *d != Vec2::ZERO)
            .map(|d| from + d)
            .find(|p| self.is_free(*p))
            .unwrap_or(from)
    }

    /// The free spot nearest to `wanted`, or `None` if the room has none.
    pub fn nearest_free(&self, wanted: Vec2) -> Option<Vec2> {
        if self.is_free(wanted) {
            return Some(wanted);
        }
        (0..self.rows * self.columns)
            .map(|i| {
                let cell = Vec2::new((i % self.columns) as f32, (i / self.columns) as f32);
                self.origin + (cell + 0.5) * CELL
            })
            .filter(|p| self.is_free(*p))
            .min_by(|a, b| {
                a.distance_squared(wanted)
                    .total_cmp(&b.distance_squared(wanted))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use octo_core::FaceVertex;

    /// A 4 x 4 m floor at y = 0 with a 1 m box in the middle, `top` high.
    fn room(top: f32) -> Model {
        let mut model = Model {
            vertices: vec![],
            texcoords: vec![],
            normals: vec![],
            faces: vec![],
        };
        let mut quad = |corners: [[f32; 3]; 4]| {
            let base = model.vertices.len();
            model.vertices.extend(corners.map(Vec3::from));
            let at = |i: usize| FaceVertex {
                v: base + i,
                vt: None,
                vn: None,
            };
            model.faces.push([at(0), at(1), at(2)]);
            model.faces.push([at(0), at(2), at(3)]);
        };
        let flat = |h: f32, y: f32| [[-h, y, h], [h, y, h], [h, y, -h], [-h, y, -h]];
        quad(flat(2.0, 0.0));
        quad(flat(0.5, top));
        let mut under = flat(0.5, 0.0);
        under.reverse();
        let h = 0.5;
        for [(x0, z0), (x1, z1)] in [
            [(-h, h), (h, h)],
            [(h, h), (h, -h)],
            [(h, -h), (-h, -h)],
            [(-h, -h), (-h, h)],
        ] {
            quad([[x0, 0.0, z0], [x1, 0.0, z1], [x1, top, z1], [x0, top, z0]]);
        }
        quad(under);
        model
    }

    #[test]
    fn furniture_and_the_edge_of_the_floor_block_the_figure() {
        let map = WalkMap::new(&room(0.8), 0.2, 1.75);
        assert_eq!(map.floor_y, 0.0);
        assert!(map.is_free(Vec2::new(1.2, 0.0)));
        assert!(!map.is_free(Vec2::new(0.6, 0.0)), "touching the box");
        assert!(!map.is_free(Vec2::ZERO), "inside the box");
        assert!(!map.is_free(Vec2::new(1.95, 0.0)), "over the edge");
        assert!(!map.is_free(Vec2::new(9.0, 9.0)), "outside the room");
    }

    #[test]
    fn the_inside_of_a_tall_object_is_not_free() {
        let map = WalkMap::new(&room(3.0), 0.2, 1.75);
        assert!(!map.is_free(Vec2::ZERO));
        assert!(!map.is_free(Vec2::new(0.13, -0.21)));
        let near = map.nearest_free(Vec2::ZERO).unwrap();
        assert!(near.abs().max_element() > 0.65, "{near}");
        // A solid that starts above the figure's head leaves the floor free.
        let mut raised = room(3.0);
        for v in &mut raised.vertices[4..] {
            v.y = v.y.max(2.0);
        }
        assert!(WalkMap::new(&raised, 0.2, 1.75).is_free(Vec2::ZERO));
    }

    #[test]
    fn low_steps_and_high_shelves_do_not_block() {
        assert!(WalkMap::new(&room(0.1), 0.2, 1.75).is_free(Vec2::new(0.6, 0.0)));
        let mut shelf = room(2.2);
        shelf.faces.truncate(4); // keep the floor and the raised top only
        assert!(WalkMap::new(&shelf, 0.2, 1.75).is_free(Vec2::ZERO));
    }

    #[test]
    fn walking_into_a_box_slides_along_it() {
        let map = WalkMap::new(&room(0.8), 0.2, 1.75);
        let mut at = Vec2::new(0.9, 0.0);
        for _ in 0..40 {
            at = map.walk(at, Vec2::new(-0.03, 0.03));
            assert!(map.is_free(at));
        }
        assert!(at.x > 0.65 || at.y > 0.65, "went through the box: {at}");
        assert!(at.y > 0.8, "did not slide: {at}");
        let near = map.nearest_free(Vec2::ZERO).unwrap();
        assert!(map.is_free(near) && near.length() < 0.95, "{near}");
    }
}
