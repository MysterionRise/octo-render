//! Walking by mouse: what a click in the picture means, and the way there.

use glam::{Vec2, Vec3};
use octo_asset::room::{Door, Room};
use octo_renderer::gait::{Body, PUSH_OFF};
use octo_renderer::walk::WalkMap;

/// How high a doorway is, for the mouse.
const DOORWAY: f32 = 2.1;
/// How far below the floor the way behind a door may lie, such as stairs.
const STAIRS: f32 = 0.6;
/// How far behind a door things still belong to it.
const BEHIND: f32 = 2.5;
/// Where the figure lines up with a door, in metres in front of it.
const IN_FRONT: f32 = 0.35;
/// How far past a door the figure heads, to be sure to go through.
const PAST: f32 = 0.6;
/// The figure gives up after so many seconds without getting closer.
const PATIENCE: f32 = 1.5;
/// Before that, it looks for a new way up to so many times.
const PLANS: u32 = 6;

/// What the mouse points at.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    /// A spot on the floor, or below something that stands or hangs there.
    Spot(Vec2),
    Door(Door),
}

impl Target {
    /// What is at `pixel` of the room's picture. Outside the room, that is
    /// nothing.
    pub fn at(room: &Room, floor_y: f32, pixel: Vec2) -> Option<Self> {
        let size = Vec2::new(room.width as f32, room.height as f32);
        if pixel.min_element() < 0.0 || pixel.x >= size.x || pixel.y >= size.y {
            return None;
        }
        let index = pixel.y as usize * room.width as usize + pixel.x as usize;
        let depth = room.depth[index];
        let ndc = pixel / size * Vec2::new(2.0, -2.0) + Vec2::new(-1.0, 1.0);
        let unproject = room.camera.view_proj.inverse();
        let world = |z: f32| unproject.project_point3(ndc.extend(z));
        let seen = (depth < 1.0).then(|| world(depth));
        let (near, far) = (world(0.0), world(1.0));

        let flat = |p: Vec3| Vec2::new(p.x, p.z);
        // Something that leads there, such as a ladder or a boat.
        if let Some(&number @ 1..) = room.surfaces.get(index * 4 + 3) {
            let door = room.doors.get(number as usize - 1)?;
            return Some(Target::Door(door.clone()));
        }
        let door = room.doors.iter().find(|door| {
            let past = |p: Vec3| (flat(p) - door.at).dot(door.out);
            let aside = |p: Vec3| (flat(p) - door.at).perp_dot(door.out).abs();
            let wide = door.width / 2.0;
            // The mat or the passage behind the door.
            if seen.is_some_and(|p| {
                (0.02..BEHIND).contains(&past(p))
                    && (-STAIRS..DOORWAY).contains(&(p.y - floor_y))
                    && aside(p) < wide + 0.1
            }) {
                return true;
            }
            // The doorway itself, seen from inside the room with nothing in
            // front of it.
            let (start, end) = (past(near), past(far));
            if start >= 0.0 || end <= 0.0 {
                return false;
            }
            let hit = near.lerp(far, start / (start - end));
            let height = hit.y - floor_y;
            let hidden = room.camera.view_proj.project_point3(hit).z > depth + 1e-4;
            aside(hit) < wide && (-0.05..DOORWAY).contains(&height) && !hidden
        });
        match door {
            Some(door) => Some(Target::Door(door.clone())),
            None => seen.map(|p| Target::Spot(flat(p))),
        }
    }

    /// Where on the floor it is.
    pub fn spot(&self) -> Vec2 {
        match self {
            Target::Spot(at) => *at,
            Target::Door(door) => door.at,
        }
    }
}

/// A figure's way to where the mouse sent it.
#[derive(Clone, Debug)]
pub struct Journey {
    /// The points still to walk to, the next one last.
    points: Vec<Vec2>,
    /// The door that it leads through at the end.
    pub door: Option<Door>,
    /// The shortest way that was left so far, and for how long.
    left: f32,
    waited: f32,
    /// Whether the way to the next point is so narrow that the figure stopped.
    narrow: bool,
    /// How often it had to look for a new way.
    plans: u32,
}

impl Journey {
    /// `None` if the figure is there already.
    pub fn new(map: &WalkMap, from: Vec2, target: &Target) -> Option<Self> {
        let mut points = match target {
            Target::Spot(at) => map.route(from, *at),
            Target::Door(door) => {
                // Not every door has room behind it: some lead up a ladder.
                let behind = |start: Vec2| {
                    let room = (1..=10).rev().map(|i| door.out * PAST * i as f32 / 10.0);
                    let mut ends = room.map(|past| door.at + past);
                    ends.find(|end| map.is_clear(start, *end) && door.crossed(start, *end))
                };
                // Whoever stands in front of it already goes straight on.
                let near = (from - door.at).dot(door.out) > -IN_FRONT;
                if let Some(end) = behind(from).filter(|_| near) {
                    vec![end]
                } else {
                    let before = door.at - door.out * IN_FRONT;
                    let mut points = map.route(from, before);
                    points.push(behind(before).unwrap_or(door.at + door.out * PAST));
                    points
                }
            }
        };
        points.reverse();
        (!points.is_empty()).then_some(Journey {
            points,
            door: match target {
                Target::Spot(_) => None,
                Target::Door(door) => Some(door.clone()),
            },
            left: f32::INFINITY,
            waited: 0.0,
            narrow: false,
            plans: 0,
        })
    }

    /// Where it ends.
    pub fn end(&self) -> Vec2 {
        self.points[0]
    }

    /// Move `body` along by `dt` seconds. Returns false at the end of the way,
    /// where the body still has to come to a stop.
    pub fn walk(&mut self, body: &mut Body, map: &WalkMap, dt: f32) -> bool {
        let Some(way) = self.steer(map, body.at, body.velocity, dt) else {
            return false;
        };
        if self.narrow {
            body.squeeze(way, map, dt);
        } else {
            body.walk(way, Some(map), dt);
        }
        true
    }

    /// The direction to walk in from `at`, or `None` at the end of the way.
    fn steer(&mut self, map: &WalkMap, at: Vec2, velocity: Vec2, dt: f32) -> Option<Vec2> {
        // Head for the next point but one as soon as the way there is easy.
        while let [.., after, next] = self.points[..] {
            let close = at.distance(next);
            // Only the last step of the way to a door may lead out.
            let inside = self.points.len() > 2 || self.door.is_none();
            let stays = !inside || !map.leads_out(at, after);
            let there = close < 0.03 || close < 0.12 && stays && map.is_clear(at, after);
            let easy = stays && map.is_easy(at, after);
            if !(there || easy) {
                break;
            }
            self.points.pop();
            self.narrow = false;
        }
        let next = *self.points.last()?;
        let braking = velocity.length_squared() / (2.0 * PUSH_OFF);
        if self.points.len() == 1 && self.door.is_none() && at.distance(next) < 0.04 + braking {
            return None;
        }
        let rest: f32 = self.points.windows(2).map(|p| p[0].distance(p[1])).sum();
        let left = at.distance(next) + rest;
        if left < self.left - 0.02 {
            (self.left, self.waited) = (left, 0.0);
        } else {
            self.waited += dt;
            self.narrow |= self.waited > 0.2;
        }
        if self.waited > 0.3 && left < 0.16 && self.door.is_none() {
            return None; // as good as there
        }
        if self.waited > 0.5 && self.plans < PLANS {
            // It was pushed off its way. Look for a new one from here.
            self.plans += 1;
            (self.left, self.waited) = (f32::INFINITY, 0.0);
            let end = usize::from(self.door.is_some());
            let mut points = map.route(at, self.points[end.min(self.points.len() - 1)]);
            points.reverse();
            self.points.truncate(end);
            self.points.extend(points);
            return Some(self.points.last()? - at);
        }
        (self.waited < PATIENCE).then_some(next - at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;
    use octo_asset::room::RoomCamera;
    use octo_core::{FaceVertex, Model};
    use std::f32::consts::PI;

    const SIZE: u32 = 200;

    /// A room 6 m wide and deep, seen from the corner at +X and +Z, with a box
    /// of 1.6 x 1 x 0.8 m in the middle. A door in the wall at the back leads
    /// to -Z, and one at the front to +Z.
    fn room() -> Room {
        let eye = Vec3::new(10.0, 10.0, 10.0);
        let forward = -eye.normalize();
        let (near, far) = (1.0, 40.0);
        let camera = RoomCamera {
            view_proj: Mat4::orthographic_rh(-5.0, 5.0, -5.0, 5.0, near, far)
                * Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y),
            eye,
            right: forward.cross(Vec3::Y).normalize(),
            forward,
            orthographic: true,
            near,
            far,
        };
        let mut blockout = Model {
            vertices: vec![],
            texcoords: vec![],
            normals: vec![],
            faces: vec![],
        };
        let mut quad = |corners: [[f32; 3]; 4]| {
            let first = blockout.vertices.len();
            blockout.vertices.extend(corners.map(Vec3::from));
            let at = |i| FaceVertex {
                v: first + i,
                vt: None,
                vn: None,
            };
            blockout.faces.push([at(0), at(1), at(2)]);
            blockout.faces.push([at(0), at(2), at(3)]);
        };
        let level =
            |x: f32, y: f32, z0: f32, z1: f32| [[-x, y, z1], [x, y, z1], [x, y, z0], [-x, y, z0]];
        // The floor, and what leads out of both doors.
        quad(level(3.0, 0.0, -3.0, 3.0));
        quad(level(0.5, 0.0, -4.0, -3.0));
        quad(level(0.5, 0.0, 3.0, 4.0));
        // The wall at the back, on both sides of the door and above it.
        for [x0, x1, y0] in [[-3.0, -0.5, 0.0], [0.5, 3.0, 0.0], [-0.5, 0.5, 2.0]] {
            quad([
                [x0, y0, -3.0],
                [x1, y0, -3.0],
                [x1, 2.6, -3.0],
                [x0, 2.6, -3.0],
            ]);
        }
        quad(level(0.8, 1.0, -0.4, 0.4));
        for z in [-0.4, 0.4] {
            quad([[-0.8, 0.0, z], [0.8, 0.0, z], [0.8, 1.0, z], [-0.8, 1.0, z]]);
        }
        for x in [-0.8, 0.8] {
            quad([[x, 0.0, 0.4], [x, 0.0, -0.4], [x, 1.0, -0.4], [x, 1.0, 0.4]]);
        }
        let door = |z: f32| Door {
            to: "/next".into(),
            at: Vec2::new(0.0, z),
            out: Vec2::new(0.0, z.signum()),
            width: 1.0,
            by: vec![],
        };
        let mut room = Room {
            width: SIZE,
            height: SIZE,
            painting: vec![],
            depth: vec![1.0; (SIZE * SIZE) as usize],
            shadowed: vec![],
            shadow_tint: Vec3::ONE,
            camera,
            to_sun: Vec3::Y,
            blockout,
            layers: vec![],
            moods: vec![],
            title: String::new(),
            doors: vec![door(-3.0), door(3.0)],
            inside: None,
            weather: vec![],
            surfaces: vec![],
        };
        // Draw the depths.
        for face in &room.blockout.faces {
            let [a, b, c] = face.map(|v| screen(&room, room.blockout.vertices[v.v]));
            let area = (b - a).truncate().perp_dot((c - a).truncate());
            for (i, depth) in room.depth.iter_mut().enumerate() {
                let p = Vec2::new((i as u32 % SIZE) as f32, (i as u32 / SIZE) as f32) + 0.5;
                let v = (p - a.truncate()).perp_dot((c - a).truncate()) / area;
                let w = (b - a).truncate().perp_dot(p - a.truncate()) / area;
                if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
                    *depth = depth.min(a.z + (b.z - a.z) * v + (c.z - a.z) * w);
                }
            }
        }
        room
    }

    /// The pixel where `p` is in the picture, and its depth.
    fn screen(room: &Room, p: Vec3) -> Vec3 {
        let ndc = room.camera.view_proj.project_point3(p);
        let half = SIZE as f32 / 2.0;
        Vec3::new((ndc.x + 1.0) * half, (1.0 - ndc.y) * half, ndc.z)
    }

    fn at(room: &Room, x: f32, y: f32, z: f32) -> Option<Target> {
        Target::at(room, 0.0, screen(room, Vec3::new(x, y, z)).truncate())
    }

    #[test]
    fn a_click_finds_the_floor_and_what_stands_on_it() {
        let room = room();
        for (x, y, z) in [(2.0, 0.0, 1.0), (-1.5, 0.0, 2.0), (0.3, 1.0, 0.1)] {
            let Some(Target::Spot(spot)) = at(&room, x, y, z) else {
                panic!("nothing at {x},{y},{z}");
            };
            assert!(spot.distance(Vec2::new(x, z)) < 0.12, "{x},{z} is {spot}");
        }
        assert_eq!(Target::at(&room, 0.0, Vec2::splat(2.0)), None);
        assert_eq!(Target::at(&room, 0.0, Vec2::new(-3.0, 90.0)), None);
        assert_eq!(Target::at(&room, 0.0, Vec2::splat(SIZE as f32)), None);
    }

    #[test]
    fn a_click_on_a_doorway_or_behind_it_finds_the_door() {
        let room = room();
        let door = |target: Option<Target>| match target {
            Some(Target::Door(door)) => Some(door.at.y),
            _ => None,
        };
        // Through the opening, one sees the passage, or nothing at all.
        for (x, y, z) in [(0.0, 1.0, -3.0), (0.2, 1.8, -3.0), (0.0, 0.0, -3.5)] {
            assert_eq!(door(at(&room, x, y, z)), Some(-3.0), "{x},{y},{z}");
        }
        assert_eq!(door(at(&room, 0.0, 0.0, 3.5)), Some(3.0));
        // Next to the doors, above them, and on this side of them. There is no
        // wall around the one at the front, and the floor shows through it.
        for (x, y, z) in [
            (-0.9, 1.0, -3.0),
            (0.0, 2.3, -3.0),
            (0.0, 0.0, -2.5),
            (0.0, 0.0, 2.5),
            (-1.2, 0.0, 1.6),
        ] {
            assert_eq!(door(at(&room, x, y, z)), None, "{x},{y},{z}");
        }
        // Something in front of the opening, such as a screen, is not the door.
        let mut screened = self::room();
        let opening = screen(&room, Vec3::new(0.0, 1.0, -3.0));
        let pixel = opening.y as usize * SIZE as usize + opening.x as usize;
        screened.depth[pixel] = opening.z - 0.02;
        assert_eq!(door(at(&screened, 0.0, 1.0, -3.0)), None);
        // Nor is a roof or a wall far above the way out, or water below it.
        for y in [2.6, -1.5] {
            let mut room = self::room();
            let above = screen(&room, Vec3::new(0.0, y, -3.6));
            let pixel = above.y as usize * SIZE as usize + above.x as usize;
            room.depth[pixel] = above.z;
            assert_eq!(door(at(&room, 0.0, y, -3.6)), None, "{y} m up");
        }
    }

    /// Walk from `from` to `target`. Returns where the figure stops and how
    /// long it takes.
    fn walk(map: &WalkMap, from: Vec2, target: &Target) -> (Vec2, f32) {
        let mut body = Body::new(from, 0.0);
        let mut journey = Journey::new(map, from, target).expect("no way");
        for i in 0..1800 {
            if !journey.walk(&mut body, map, 1.0 / 60.0) {
                if body.velocity == Vec2::ZERO {
                    return (body.at, i as f32 / 60.0);
                }
                body.walk(Vec2::ZERO, Some(map), 1.0 / 60.0);
            }
        }
        panic!("still under way to {target:?} at {}", body.at);
    }

    #[test]
    fn the_figure_squeezes_through_a_gap_that_is_wide_enough() {
        // Two boxes, 0.6 m apart, for a figure 0.4 m wide.
        let mut room = room();
        for v in &mut room.blockout.vertices[20..] {
            v.z *= 7.0; // the box in the middle reaches from wall to wall
        }
        let mut twin: Vec<Vec3> = room.blockout.vertices[20..].to_vec();
        for (v, twin) in room.blockout.vertices[20..].iter_mut().zip(&mut twin) {
            (v.z, twin.z) = (v.z.max(0.3), twin.z.min(-0.3));
        }
        let shift = room.blockout.vertices.len() - 20;
        let faces: Vec<_> = room.blockout.faces[10..].to_vec();
        room.blockout.vertices.extend(twin);
        room.blockout.faces.extend(faces.into_iter().map(|face| {
            face.map(|v| FaceVertex {
                v: v.v + shift,
                ..v
            })
        }));
        let map = WalkMap::new(&room.blockout, &room.camera, 0.2, 1.75);
        let (left, right) = (Vec2::new(-2.0, 1.0), Vec2::new(2.0, -1.0));
        let (end, seconds) = walk(&map, left, &Target::Spot(right));
        assert!(end.distance(right) < 0.15, "ends at {end}");
        assert!(seconds < 8.0, "takes {seconds} s");
    }

    #[test]
    fn the_figure_gets_where_it_is_sent() {
        let room = room();
        let map = WalkMap::new(&room.blockout, &room.camera, 0.2, 1.75);
        let spots = [
            Vec2::new(0.0, 1.5),
            Vec2::new(0.0, -1.5),
            Vec2::new(-2.6, -2.6),
            Vec2::new(2.6, 0.0),
            Vec2::new(-1.1, 0.0),
            Vec2::new(0.4, 0.7),
        ];
        for from in spots {
            for to in spots {
                if from == to {
                    continue;
                }
                let (end, seconds) = walk(&map, from, &Target::Spot(to));
                assert!(end.distance(to) < 0.17, "{from} to {to} ends at {end}");
                assert!(seconds < 9.0, "{from} to {to} takes {seconds} s");
            }
        }
        // To the box means next to it, and to a door means through it.
        let (end, _) = walk(&map, Vec2::new(0.2, 2.0), &Target::Spot(Vec2::ZERO));
        assert!((0.6..0.8).contains(&end.y) && end.x.abs() < 0.8, "{end}");
        assert!(gets_through(&map, &room.doors[0]));
    }

    /// Whether a click on the door leads through it.
    fn gets_through(map: &WalkMap, door: &Door) -> bool {
        let from = Vec2::new(0.0, 1.5);
        let mut journey = Journey::new(map, from, &Target::Door(door.clone())).unwrap();
        let mut body = Body::new(from, 0.0);
        (0..900).any(|_| {
            let before = body.at;
            journey.walk(&mut body, map, 1.0 / 60.0);
            door.crossed(before, body.at)
        })
    }

    #[test]
    fn a_click_on_what_belongs_to_a_door_finds_it() {
        let mut room = room();
        let box_at = screen(&room, Vec3::new(0.3, 1.0, 0.1)).truncate();
        let find = |room: &Room| Target::at(room, 0.0, box_at);
        assert!(matches!(find(&room), Some(Target::Spot(_))));
        // The box is now a boat that leads where the second door does.
        room.surfaces = vec![0; (SIZE * SIZE * 4) as usize];
        let pixel = box_at.y as usize * SIZE as usize + box_at.x as usize;
        room.surfaces[pixel * 4 + 3] = 2;
        assert_eq!(find(&room), Some(Target::Door(room.doors[1].clone())));
    }

    #[test]
    fn a_door_with_little_room_behind_it_can_be_used() {
        // One that leads up a ladder at the wall, off the opening in it.
        let room = room();
        let map = WalkMap::new(&room.blockout, &room.camera, 0.2, 1.75);
        let mut ladder = room.doors[0].clone();
        ladder.at = Vec2::new(-1.6, -2.65);
        assert!(!map.is_free(ladder.at + ladder.out * 0.2));
        assert!(gets_through(&map, &ladder));
        // Whoever stands right in front of it does not step back first.
        let from = ladder.at - ladder.out * 0.1;
        let mut journey = Journey::new(&map, from, &Target::Door(ladder.clone())).unwrap();
        let mut body = Body::new(from, PI);
        for _ in 0..300 {
            let before = body.at;
            journey.walk(&mut body, &map, 1.0 / 60.0);
            if ladder.crossed(before, body.at) {
                return;
            }
            assert!((body.at - before).dot(ladder.out) >= 0.0, "at {before}");
        }
        panic!("stays at {}", body.at);
    }

    #[test]
    fn the_way_to_a_spot_leads_around_a_door() {
        // One in the middle of the floor, with a way around it on both sides.
        let mut room = room();
        room.doors[1].at = Vec2::new(0.0, 1.5);
        let door = &room.doors[1];
        let mut map = WalkMap::new(&room.blockout, &room.camera, 0.2, 1.75);
        map.doors.clone_from(&room.doors);
        for (from, to) in [([0.2, 0.9], [0.1, 2.75]), ([-2.0, 0.8], [0.9, 2.7])] {
            let (from, to) = (Vec2::from(from), Vec2::from(to));
            let mut body = Body::new(from, 0.0);
            let mut journey = Journey::new(&map, from, &Target::Spot(to)).unwrap();
            for _ in 0..900 {
                let before = body.at;
                if !journey.walk(&mut body, &map, 1.0 / 60.0) {
                    break;
                }
                assert!(!door.crossed(before, body.at), "at {before} to {to}");
            }
            assert!(body.at.distance(to) < 0.25, "{from} to {to}: {}", body.at);
        }
    }
}
