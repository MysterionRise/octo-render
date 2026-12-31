//! Where a figure can stand, worked out from the blockout geometry.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use glam::{Vec2, Vec3};
use octo_asset::room::{Door, RoomCamera};
use octo_core::Model;

use crate::gait::SPEED;

const CELL: f32 = 0.05;
/// Obstacles lower than this can be stepped over.
const STEP: f32 = 0.15;
/// Rooms larger than twice this, such as ones that stand on a wide ground
/// plane, only get a map of the part the camera looks at. In metres.
const REACH: f32 = 25.0;
/// How gently the figure slows down in front of a wall, in metres per second
/// each second.
const EASE: f32 = 2.0;
/// How far from a wall it begins to turn along it.
const MARGIN: f32 = 0.45;
/// The share of the way that has to lead along a wall for it to be followed.
const ALONG: f32 = 0.4;
/// The cells of a slanted wall are a staircase. This much of it counts as one
/// wall, in metres of distance.
const BLUR: f32 = 0.15;
/// A route keeps this much further from everything than it has to, in metres,
/// unless that makes it more than `DETOUR` times as long.
const ROOM: f32 = 0.12;
const DETOUR: f32 = 3.0;
/// Routes are looked for on a grid of every so many cells.
const STRIDE: usize = 2;
/// They end this far from a door that they do not lead through, in metres, so
/// that the figure is not carried out while it comes to a stop.
const SILL: f32 = 0.12;
/// Nor do they lead to anywhere closer behind it than this.
const BEHIND: f32 = 1.0;
/// The map knows how far everything is from each cell up to this distance.
const FAR: f32 = 0.5;

pub struct WalkMap {
    /// Height of the floor: the level with the most upward-facing area that
    /// the camera can look down on.
    pub floor_y: f32,
    origin: Vec2,
    columns: usize,
    rows: usize,
    floor: Vec<bool>,
    blocked: Vec<bool>,
    /// How far the middle of each cell is from the nearest one where nobody can
    /// stand, or from the edge of the map; at most `FAR`.
    clearance: Vec<f32>,
    radius: f32,
    /// The doors of the room. No route leads out by one of them.
    pub doors: Vec<Door>,
}

impl WalkMap {
    /// `radius` and `height` describe the figure, in metres.
    pub fn new(blockout: &Model, camera: &RoomCamera, radius: f32, height: f32) -> Self {
        let triangles: Vec<[Vec3; 3]> = blockout
            .faces
            .iter()
            .map(|f| f.map(|v| blockout.vertices[v.v]))
            .filter(|t| t.iter().all(|p| p.is_finite()))
            .collect();

        let mut levels: HashMap<i32, f32> = HashMap::new();
        for [a, b, c] in &triangles {
            let cross = (*b - *a).cross(*c - *a);
            // The top of a ceiling above the camera is not a floor.
            let below = camera.orthographic || a.y < camera.eye.y;
            if cross.y > 0.99 * cross.length() && cross.y > 0.0 && below {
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
        let centre = view_centre(camera, floor_y);
        for axis in 0..2 {
            if high[axis] - low[axis] > 2.0 * REACH {
                low[axis] = low[axis].max(centre[axis] - REACH);
                high[axis] = high[axis].min(centre[axis] + REACH);
            }
        }
        let size = (high - low).max(Vec2::ZERO);
        let mut map = WalkMap {
            floor_y,
            origin: low,
            columns: (size.x / CELL).ceil() as usize + 1,
            rows: (size.y / CELL).ceil() as usize + 1,
            floor: Vec::new(),
            blocked: Vec::new(),
            clearance: Vec::new(),
            radius,
            doors: Vec::new(),
        };
        map.floor = vec![false; map.columns * map.rows];
        map.blocked = vec![false; map.columns * map.rows];

        // Mark cells by sampling every triangle more finely than a cell.
        for [a, b, c] in &pieces(&triangles, low, high) {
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
        map.measure();
        map
    }

    /// Work out `clearance`.
    fn measure(&mut self) {
        let (columns, rows) = (self.columns as i32, self.rows as i32);
        let taken = |x: i32, y: i32| {
            let cell = (y * columns + x) as usize;
            !self.floor[cell] || self.blocked[cell]
        };
        let inside = |x: i32, y: i32| (0..columns).contains(&x) && (0..rows).contains(&y);
        let around = |x: i32, y: i32, reach: i32| {
            let next = move |v| (-reach..=reach).map(move |u| (x + u, y + v));
            (-reach..=reach).flat_map(next)
        };
        let edge = |at: i32, cells: i32| at.min(cells - 1 - at) as f32 + 0.5;
        let mut found: Vec<f32> = (0..rows)
            .flat_map(|y| (0..columns).map(move |x| edge(x, columns).min(edge(y, rows))))
            .map(|cells| (cells * CELL).min(FAR))
            .collect();
        let reach = (FAR / CELL) as i32 + 1;
        for (x, y) in (0..rows).flat_map(|y| (0..columns).map(move |x| (x, y))) {
            if !taken(x, y) {
                continue;
            }
            found[(y * columns + x) as usize] = 0.0;
            // The nearest one to a free cell is always one that borders on it.
            if !around(x, y, 1).any(|(u, v)| inside(u, v) && !taken(u, v)) {
                continue;
            }
            for (u, v) in around(x, y, reach).filter(|(u, v)| inside(*u, *v)) {
                let gap = Vec2::new((u - x).abs() as f32, (v - y).abs() as f32) - 0.5;
                let distance = gap.max(Vec2::ZERO).length() * CELL;
                let known = &mut found[(v * columns + u) as usize];
                *known = known.min(distance);
            }
        }
        self.clearance = found;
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
            let last = Vec2::new(self.columns as f32, self.rows as f32) - 1.0;
            let high = high.min(last);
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
        self.has_room(at, self.radius)
    }

    fn has_room(&self, at: Vec2, radius: f32) -> bool {
        // From the middle of a cell to its corner, and a little.
        const OFF: f32 = 0.708 * CELL + 1e-4;
        match self.cell(at.x, at.y).map(|cell| self.clearance[cell]) {
            None => false,
            Some(clear) if clear >= radius + OFF => true,
            Some(clear) if clear < FAR && clear + OFF < radius => false,
            Some(_) => self.has_room_exactly(at, radius),
        }
    }

    fn has_room_exactly(&self, at: Vec2, radius: f32) -> bool {
        let at = (at - self.origin) / CELL;
        let radius = radius / CELL;
        let (low, high) = ((at - radius).floor(), (at + radius).floor());
        if low.min_element() < 0.0 || high.x >= self.columns as f32 || high.y >= self.rows as f32 {
            return false;
        }
        for row in low.y as usize..=high.y as usize {
            for column in low.x as usize..=high.x as usize {
                let corner = Vec2::new(column as f32, row as f32);
                let nearest = at.clamp(corner, corner + 1.0);
                let cell = row * self.columns + column;
                let free = self.floor[cell] && !self.blocked[cell];
                if !free && nearest.distance(at) < radius {
                    return false;
                }
            }
        }
        true
    }

    /// Move by `delta`, sliding along whatever is in the way.
    pub fn walk(&self, from: Vec2, delta: Vec2) -> Vec2 {
        let free = |d: Vec2| self.is_free(from + d).then_some(from + d);
        if let Some(to) = free(delta) {
            return to;
        }
        // Most walls are square to the axes, and these steps follow them.
        for along in [Vec2::new(delta.x, 0.0), Vec2::new(0.0, delta.y)] {
            if along.length() > 0.3 * delta.length() {
                if let Some(to) = free(along) {
                    return to;
                }
            }
        }
        // Turn away from anything else. A way open on both sides means that
        // the figure walks straight into something, and it stops there.
        for degrees in [15.0_f32, 30.0, 45.0, 60.0] {
            let turn = Vec2::from_angle(degrees.to_radians());
            let step = delta * turn.x;
            match (
                free(turn.rotate(step)),
                free(Vec2::new(turn.x, -turn.y).rotate(step)),
            ) {
                (Some(_), Some(_)) => return from,
                (Some(to), None) | (None, Some(to)) => return to,
                (None, None) => {}
            }
        }
        from
    }

    /// Where a figure at `at` goes when it wants to go in `direction`: the part
    /// of it that leads into a wall fades out on the way there, so that the
    /// figure has turned along the wall when it reaches it. That is `None`
    /// straight at a wall and in a corner. The other number is the share of
    /// its full speed at which it can still stop.
    pub fn way(&self, at: Vec2, direction: Vec2) -> (Option<Vec2>, f32) {
        let near = self.obstacles(at, self.radius + MARGIN);
        // Which way, and how fast: it turns early, but only slows down late.
        let (mut way, mut pace) = (direction, direction);
        let mut first: Option<Vec2> = None;
        // The nearest wall, and in a corner the other one.
        for _ in 0..2 {
            let others = near
                .iter()
                .filter(|(away, distance)| first.is_none_or(|n| away.dot(n) < 0.5 * distance));
            let Some(closest) = others.clone().map(|o| o.1).min_by(f32::total_cmp) else {
                break;
            };
            let normal = others
                .map(|(away, distance)| *away * (closest + BLUR - distance).max(0.0))
                .sum::<Vec2>()
                .normalize_or_zero();
            let gap = (closest - self.radius).max(0.0);
            let most = (2.0 * EASE * gap).sqrt() / SPEED;
            pace += normal * (-pace.dot(normal) - most).max(0.0);
            let close = 1.0 - (gap / MARGIN).min(1.0);
            way += normal * (-way.dot(normal)).max(0.0) * close;
            first = Some(normal);
        }
        let along = way.length() >= ALONG;
        (along.then_some(way), pace.length().min(1.0))
    }

    /// The way from every cell within `reach` where nobody can stand to `at`,
    /// and its length.
    fn obstacles(&self, at: Vec2, reach: f32) -> Vec<(Vec2, f32)> {
        let at = (at - self.origin) / CELL;
        let reach = reach / CELL;
        let (low, high) = ((at - reach).floor(), (at + reach).floor());
        let mut found = Vec::new();
        for row in low.y as i32..=high.y as i32 {
            for column in low.x as i32..=high.x as i32 {
                let inside = (0..self.columns as i32).contains(&column)
                    && (0..self.rows as i32).contains(&row);
                if inside {
                    let cell = row as usize * self.columns + column as usize;
                    if self.floor[cell] && !self.blocked[cell] {
                        continue;
                    }
                }
                let corner = Vec2::new(column as f32, row as f32);
                let away = at - at.clamp(corner, corner + 1.0);
                if away.length() < reach {
                    found.push((away * CELL, away.length() * CELL));
                }
            }
        }
        found
    }

    /// How hard it is to stand here: 1 with room to spare, more in a narrow
    /// place, and `None` where the figure does not fit.
    fn effort(&self, at: Vec2) -> Option<f32> {
        if !self.is_free(at) {
            None
        } else if self.has_room(at, self.radius + ROOM) {
            Some(1.0)
        } else {
            Some(DETOUR)
        }
    }

    /// The effort of walking straight from `a` to `b`, if nothing is in the way.
    fn straight(&self, a: Vec2, b: Vec2) -> Option<f32> {
        let length = a.distance(b);
        let steps = (length / (0.6 * CELL)).ceil().max(1.0) as usize;
        let mut sum = 0.0;
        for i in 0..steps {
            sum += self.effort(a.lerp(b, (i as f32 + 0.5) / steps as f32))?;
        }
        Some(sum * length / steps as f32)
    }

    /// Whether the figure can walk straight from `a` to `b`.
    pub fn is_clear(&self, a: Vec2, b: Vec2) -> bool {
        self.straight(a, b).is_some()
    }

    /// Whether it can do that with room to spare on both sides.
    pub fn is_easy(&self, a: Vec2, b: Vec2) -> bool {
        let effort = self.straight(a, b);
        effort.is_some_and(|e| e <= 1.001 * a.distance(b)) && self.is_free(b)
    }

    /// Whether the straight way from `a` to `b` leads out by a door, too close to
    /// it, or into what lies right behind it.
    pub fn leads_out(&self, a: Vec2, b: Vec2) -> bool {
        self.doors.iter().any(|door| {
            // Metres past the door, and to the side of it.
            let seen = |p: Vec2| {
                Vec2::new(
                    (p - door.at).dot(door.out),
                    (p - door.at).perp_dot(door.out),
                )
            };
            let (a, b) = (seen(a), seen(b));
            let side = door.width / 2.0 + SILL;
            let (low, high) = (Vec2::new(-SILL, -side), Vec2::new(BEHIND, side));
            if a.cmpgt(low).all() && a.cmplt(high).all() {
                // Whoever stands there already can still go back in.
                return b.x > a.x;
            }
            // Between which shares of the way it is in there.
            let (mut enters, mut leaves) = (0.0_f32, 1.0_f32);
            for axis in 0..2 {
                let way = b[axis] - a[axis];
                if way.abs() < 1e-6 {
                    if a[axis] <= low[axis] || a[axis] >= high[axis] {
                        return false;
                    }
                    continue;
                }
                let (one, other) = ((low[axis] - a[axis]) / way, (high[axis] - a[axis]) / way);
                enters = enters.max(one.min(other));
                leaves = leaves.min(one.max(other));
            }
            enters < leaves
        })
    }

    /// The way from `from` to `to` around whatever is in between, as the points
    /// to walk to one after the other. If nobody can get to `to` within this
    /// room, it leads as close to it as possible. It is empty if the figure is
    /// there already.
    pub fn route(&self, from: Vec2, to: Vec2) -> Vec<Vec2> {
        if self.is_easy(from, to) && !self.leads_out(from, to) {
            return vec![to];
        }
        let (columns, rows) = (self.columns.div_ceil(STRIDE), self.rows.div_ceil(STRIDE));
        let size = CELL * STRIDE as f32;
        let point = |node: usize| {
            let at = Vec2::new((node % columns) as f32, (node / columns) as f32);
            self.origin + (at + 0.5) * size
        };
        // The figure stands between the nodes: begin at those it can go to.
        let near = ((from - self.origin) / size).floor();
        let mut cost = vec![f32::INFINITY; columns * rows];
        let mut before = vec![usize::MAX; columns * rows];
        let mut effort: Vec<Option<Option<f32>>> = vec![None; columns * rows];
        let mut open = BinaryHeap::new();
        // Whole numbers of a tenth of a millimetre have an order.
        let rank = |cost: f32, at: Vec2| Reverse(((cost + at.distance(to)) * 1e4) as u64);
        for row in near.y as i64 - 1..=near.y as i64 + 1 {
            for column in near.x as i64 - 1..=near.x as i64 + 1 {
                if (0..columns as i64).contains(&column) && (0..rows as i64).contains(&row) {
                    let node = row as usize * columns + column as usize;
                    let first = self.straight(from, point(node));
                    if let Some(first) = first.filter(|_| !self.leads_out(from, point(node))) {
                        cost[node] = first;
                        open.push((rank(first, point(node)), node));
                    }
                }
            }
        }
        // The node closest to the end; of several, the one with a short way.
        let mut best: Option<(f32, usize)> = None;
        let mut done = vec![false; columns * rows];
        while let Some((_, node)) = open.pop() {
            if std::mem::replace(&mut done[node], true) {
                continue;
            }
            let at = point(node);
            let left = at.distance(to);
            let worth = left + 0.05 * cost[node];
            if best.is_none_or(|(w, _)| worth < w) {
                best = Some((worth, node));
            }
            if left < size && self.is_clear(at, to) && !self.leads_out(at, to) {
                best = Some((0.0, node));
                break;
            }
            let (column, row) = ((node % columns) as i64, (node / columns) as i64);
            for (dx, dy) in [
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ] {
                let (x, y) = (column + dx, row + dy);
                if !(0..columns as i64).contains(&x) || !(0..rows as i64).contains(&y) {
                    continue;
                }
                let next = y as usize * columns + x as usize;
                if done[next] {
                    continue;
                }
                let there = point(next);
                let Some(hard) = *effort[next].get_or_insert_with(|| self.effort(there)) else {
                    continue;
                };
                // Between two free nodes there may still be a thin post.
                if !self.is_free(at.midpoint(there)) || self.leads_out(at, there) {
                    continue;
                }
                let through = cost[node] + hard * at.distance(there);
                if through < cost[next] {
                    cost[next] = through;
                    before[next] = node;
                    open.push((rank(through, there), next));
                }
            }
        }
        let Some((_, mut node)) = best else {
            return Vec::new();
        };
        let mut points = Vec::new();
        let last = point(node);
        if self.is_free(to) && self.is_clear(last, to) && !self.leads_out(last, to) {
            points.push(to);
        }
        while node != usize::MAX {
            points.push(point(node));
            node = before[node];
        }
        points.push(from);
        points.reverse();
        let mut route = self.shorten(&points);
        if route.last().is_some_and(|end| end.distance(from) < 0.05) {
            route.clear();
        }
        route
    }

    /// Leave out the points that only follow the grid. The first one is where
    /// the figure stands, and is left out as well.
    fn shorten(&self, points: &[Vec2]) -> Vec<Vec2> {
        // The effort from the first point to each of them.
        let mut sums = vec![0.0];
        for pair in points.windows(2) {
            let step = self.straight(pair[0], pair[1]);
            sums.push(sums[sums.len() - 1] + step.unwrap_or(pair[0].distance(pair[1]) * DETOUR));
        }
        let mut short = Vec::new();
        let mut here = 0;
        while here + 1 < points.len() {
            let easier = |next: &usize| {
                let direct = self.straight(points[here], points[*next]);
                direct.is_some_and(|d| d <= sums[*next] - sums[here] + 1e-3)
                    && !self.leads_out(points[here], points[*next])
            };
            here = (here + 2..points.len())
                .rev()
                .find(easier)
                .unwrap_or(here + 1);
            short.push(points[here]);
        }
        short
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

/// The point of the floor in the middle of the picture, or one in front of the
/// camera if it looks along the floor or away from it.
fn view_centre(camera: &RoomCamera, floor_y: f32) -> Vec2 {
    let unproject = camera.view_proj.inverse();
    let [near, far] = [0.0, 1.0].map(|z| unproject.project_point3(Vec3::new(0.0, 0.0, z)));
    let ray = (far - near).normalize_or_zero();
    let mut distance = (floor_y - near.y) / ray.y;
    if !(0.0..f32::INFINITY).contains(&distance) {
        distance = REACH / 2.0;
    }
    if !camera.orthographic {
        distance = distance.min(REACH / 2.0);
    }
    let p = near + ray * distance;
    Vec2::new(p.x, p.z)
}

/// The triangles that reach into the area from `low` to `high`, with large
/// ones cut up so that little of them lies outside it.
fn pieces(triangles: &[[Vec3; 3]], low: Vec2, high: Vec2) -> Vec<[Vec3; 3]> {
    const LARGEST: f32 = 16.0;
    let mut open = triangles.to_vec();
    let mut done = Vec::new();
    while let Some([a, b, c]) = open.pop() {
        let (min, max) = (a.min(b).min(c), a.max(b).max(c));
        if max.x < low.x || min.x > high.x || max.z < low.y || min.z > high.y {
            continue;
        }
        // Turn the triangle so that its longest side runs from `a` to `b`.
        let sides = [a.distance(b), b.distance(c), c.distance(a)];
        let (a, b, c) = if sides[0] >= sides[1] && sides[0] >= sides[2] {
            (a, b, c)
        } else if sides[1] >= sides[2] {
            (b, c, a)
        } else {
            (c, a, b)
        };
        if a.distance(b) <= LARGEST {
            done.push([a, b, c]);
        } else {
            let middle = (a + b) / 2.0;
            open.extend([[a, middle, c], [middle, b, c]]);
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gait::{Body, Gait};
    use glam::Mat4;
    use octo_core::FaceVertex;
    use std::f32::consts::PI;

    fn camera(eye: Vec3, target: Vec3, orthographic: bool) -> RoomCamera {
        let forward = (target - eye).normalize();
        let (near, far) = (0.1, 100.0);
        let projection = if orthographic {
            Mat4::orthographic_rh(-3.0, 3.0, -3.0, 3.0, near, far)
        } else {
            Mat4::perspective_rh(1.0, 1.0, near, far)
        };
        RoomCamera {
            view_proj: projection * Mat4::look_at_rh(eye, target, Vec3::Y),
            eye,
            right: forward.cross(Vec3::Y).normalize(),
            forward,
            orthographic,
            near,
            far,
        }
    }

    fn map_of(blockout: &Model) -> WalkMap {
        let above = camera(Vec3::new(5.0, 6.0, 5.0), Vec3::ZERO, true);
        WalkMap::new(blockout, &above, 0.2, 1.75)
    }

    fn add_quad(model: &mut Model, corners: [[f32; 3]; 4]) {
        let base = model.vertices.len();
        model.vertices.extend(corners.map(Vec3::from));
        let at = |i: usize| FaceVertex {
            v: base + i,
            vt: None,
            vn: None,
        };
        model.faces.push([at(0), at(1), at(2)]);
        model.faces.push([at(0), at(2), at(3)]);
    }

    /// The corners of a level square, `2 * h` wide and facing up.
    fn flat(h: f32, y: f32) -> [[f32; 3]; 4] {
        [[-h, y, h], [h, y, h], [h, y, -h], [-h, y, -h]]
    }

    fn only(corners: [[f32; 3]; 4]) -> Model {
        let mut model = Model {
            vertices: vec![],
            texcoords: vec![],
            normals: vec![],
            faces: vec![],
        };
        add_quad(&mut model, corners);
        model
    }

    /// A 4 x 4 m floor at y = 0 with a 1 m box in the middle, `top` high.
    fn room(top: f32) -> Model {
        let mut model = only(flat(2.0, 0.0));
        let mut quad = |corners| add_quad(&mut model, corners);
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
        let map = map_of(&room(0.8));
        assert_eq!(map.floor_y, 0.0);
        assert!(map.is_free(Vec2::new(1.2, 0.0)));
        assert!(!map.is_free(Vec2::new(0.6, 0.0)), "touching the box");
        assert!(!map.is_free(Vec2::ZERO), "inside the box");
        assert!(!map.is_free(Vec2::new(1.95, 0.0)), "over the edge");
        assert!(!map.is_free(Vec2::new(9.0, 9.0)), "outside the room");
    }

    #[test]
    fn the_inside_of_a_tall_object_is_not_free() {
        let map = map_of(&room(3.0));
        assert!(!map.is_free(Vec2::ZERO));
        assert!(!map.is_free(Vec2::new(0.13, -0.21)));
        let near = map.nearest_free(Vec2::ZERO).unwrap();
        assert!(near.abs().max_element() > 0.65, "{near}");
        // A solid that starts above the figure's head leaves the floor free.
        let mut raised = room(3.0);
        for v in &mut raised.vertices[4..] {
            v.y = v.y.max(2.0);
        }
        assert!(map_of(&raised).is_free(Vec2::ZERO));
    }

    #[test]
    fn low_steps_and_high_shelves_do_not_block() {
        assert!(map_of(&room(0.1)).is_free(Vec2::new(0.6, 0.0)));
        let mut shelf = room(2.2);
        shelf.faces.truncate(4); // keep the floor and the raised top only
        assert!(map_of(&shelf).is_free(Vec2::ZERO));
    }

    #[test]
    fn walking_into_a_box_slides_along_it() {
        let map = map_of(&room(0.8));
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

    #[test]
    fn the_figure_keeps_its_full_width_from_walls() {
        // Walls at different places in the cells of the map.
        for wall in [0.5, 0.511, 0.522, 0.533, 0.544] {
            let mut model = only(flat(2.0, 0.0));
            let at = |y: f32, z: f32| [wall, y, z];
            add_quad(
                &mut model,
                [at(0.0, -2.0), at(0.0, 2.0), at(2.0, 2.0), at(2.0, -2.0)],
            );
            let map = map_of(&model);
            for side in [-1.0, 1.0] {
                let gap = (0..500)
                    .map(|i| i as f32 * 0.001)
                    .find(|gap| map.is_free(Vec2::new(wall + side * gap, 0.13)))
                    .expect("no room beside the wall");
                let fits = 0.2 - 1e-4..0.2 + CELL + 2e-3;
                assert!(fits.contains(&gap), "{gap} m from the wall at {wall}");
            }
        }
    }

    #[test]
    fn a_slanted_wall_is_followed_but_not_when_walking_straight_at_it() {
        // A wall from (-1.5, 0.5) to (0.5, -1.5), at 45 degrees to the axes.
        let mut model = only(flat(2.0, 0.0));
        let (from, to) = ([-1.5, 0.0, 0.5], [0.5, 0.0, -1.5]);
        let raised = |[x, _, z]: [f32; 3]| [x, 2.0, z];
        add_quad(&mut model, [from, to, raised(to), raised(from)]);
        let map = map_of(&model);
        let go = |mut at: Vec2, delta: Vec2, steps: usize| {
            for _ in 0..steps {
                at = map.walk(at, delta);
                assert!(map.is_free(at));
                assert!(at.x + at.y > -1.0, "went through the wall: {at}");
            }
            at
        };
        let start = Vec2::new(-0.3, 0.3);
        for delta in [Vec2::new(0.0, -0.023), Vec2::new(-0.023, 0.0)] {
            let end = go(start, delta, 90);
            let along = (end - start).dot(Vec2::new(1.0, -1.0).normalize());
            assert!(along.abs() > 0.5, "stuck at {end} with {delta}");
        }
        let straight = Vec2::splat(-0.023 / 2.0_f32.sqrt());
        let there = go(start, straight, 90);
        let later = go(there, straight, 1);
        assert!(
            there.distance(later) < 1e-6,
            "jitters from {there} to {later}"
        );
        assert!((there - start).perp_dot(straight).abs() < 1e-3, "{there}");
    }

    #[test]
    fn walls_neither_stop_the_legs_dead_nor_cross_them() {
        // A box in the middle, and a slanted wall across a corner.
        let mut model = room(1.0);
        let (from, to) = ([-1.9, 0.0, -0.6], [-0.6, 0.0, -1.9]);
        let raised = |[x, _, z]: [f32; 3]| [x, 2.0, z];
        add_quad(&mut model, [from, to, raised(to), raised(from)]);
        let map = map_of(&model);
        let dt = 1.0 / 60.0;
        let starts = [
            (-1.0, 1.0),
            (1.2, 1.0),
            (1.0, -1.2),
            (-0.8, 0.2),
            (0.0, 1.5),
        ];
        for (x, y) in starts {
            for eighth in 0..16 {
                let direction = Vec2::from_angle(eighth as f32 * PI / 8.0);
                let mut body = Body::new(map.nearest_free(Vec2::new(x, y)).unwrap(), 0.0);
                let mut gait = Gait::new(body.at, 0.0);
                for i in 0..240 {
                    let before = body.velocity.length();
                    body.walk(direction, Some(&map), dt);
                    gait.update(body.at, body.velocity, body.heading, dt);
                    let what = format!("from {x} {y}, way {eighth}, frame {i}");
                    assert!(map.is_free(body.at), "into a wall {what}");
                    let lost = before - body.velocity.length();
                    assert!(lost < 0.31, "stops dead, {lost} m/s {what}");
                    let at = Vec3::new(body.at.x, 0.0, body.at.y);
                    let [left, right] = gait.pose(at, body.heading).feet;
                    let gap = right.ankle.x - left.ankle.x;
                    assert!(gap > 0.03, "feet {gap} apart {what}");
                }
            }
        }
    }

    #[test]
    fn the_figure_turns_along_a_wall_before_it_gets_there_and_not_back() {
        let map = map_of(&only(flat(2.0, 0.0)));
        let mut body = Body::new(Vec2::new(0.5, -1.5), PI / 4.0);
        let mut reached = false;
        for i in 0..300 {
            body.walk(Vec2::ONE, Some(&map), 1.0 / 60.0);
            // The figure can go as far as 1.8, and heading 0 is along the edge.
            if !reached && body.at.x > 1.76 {
                reached = true;
                assert!(body.heading < 0.35, "heads for the edge: {body:?}");
                assert!(body.velocity.x < 0.45, "bumps into the edge: {body:?}");
            }
            if reached {
                assert!(body.heading.abs() < 0.4, "turns back, frame {i}: {body:?}");
            }
        }
        assert!(body.at.min_element() > 1.65, "stops early: {body:?}");
    }

    #[test]
    fn in_a_corner_the_figure_stops_for_good() {
        let map = map_of(&only(flat(2.0, 0.0)));
        for degrees in (5..90).step_by(5) {
            let direction = Vec2::from_angle((degrees as f32).to_radians());
            for start in [Vec2::ZERO, Vec2::new(1.2, 0.0), Vec2::new(0.3, 1.1)] {
                let mut body = Body::new(start, 0.0);
                let mut stood = false;
                for i in 0..600 {
                    body.walk(direction, Some(&map), 1.0 / 60.0);
                    let still = i > 60 && body.velocity == Vec2::ZERO;
                    let what = format!("at {degrees} degrees from {start}, frame {i}: {body:?}");
                    assert!(still || !stood, "sets off again {what}");
                    assert!(still || i < 420, "still walks {what}");
                    stood = still;
                }
                // It does not follow a wall that it walks nearly straight at.
                let short = body.at.min_element() < 1.6;
                let diagonal = (30..=60).contains(&degrees);
                assert!(!diagonal || !short, "stops short of the corner: {body:?}");
            }
        }
    }

    #[test]
    fn the_figure_goes_up_to_a_wall_and_stops_there() {
        let map = map_of(&room(1.0));
        let mut body = Body::new(Vec2::new(0.0, 1.8), PI);
        for _ in 0..180 {
            body.walk(Vec2::NEG_Y, Some(&map), 1.0 / 60.0);
        }
        // The box ends at 0.5, and the figure reaches 0.2 further.
        assert!((0.7..0.8).contains(&body.at.y), "stops at {}", body.at);
        assert_eq!(body.velocity, Vec2::ZERO);
        let stood = body.clone();
        body.walk(Vec2::NEG_Y, Some(&map), 1.0 / 60.0);
        assert_eq!((body.at, body.heading), (stood.at, stood.heading));
    }

    #[test]
    fn the_top_of_a_ceiling_is_not_the_floor() {
        let mut model = only(flat(2.0, 0.0));
        add_quad(&mut model, flat(2.5, 3.0));
        let inside = camera(Vec3::new(0.0, 2.0, 1.9), Vec3::ZERO, false);
        let map = WalkMap::new(&model, &inside, 0.2, 1.75);
        assert_eq!(map.floor_y, 0.0);
        assert!(map.is_free(Vec2::ZERO));
    }

    #[test]
    fn broken_coordinates_are_skipped() {
        let mut model = room(0.8);
        for bad in [f32::NAN, f32::INFINITY] {
            add_quad(&mut model, [[bad, 0.0, 0.0]; 4]);
            add_quad(&mut model, [[0.0; 3], [bad; 3], [1.0, 0.0, 0.0], [0.0; 3]]);
        }
        let map = map_of(&model);
        assert!(map.is_free(Vec2::new(1.2, 0.0)) && !map.is_free(Vec2::ZERO));
    }

    #[test]
    fn a_wide_ground_plane_is_mapped_only_where_the_camera_looks() {
        let mut model = only(flat(1000.0, 0.0));
        add_quad(
            &mut model,
            [
                [299.0, 0.0, 0.0],
                [301.0, 0.0, 0.0],
                [301.0, 2.0, 0.0],
                [299.0, 2.0, 0.0],
            ],
        );
        let there = Vec3::new(300.0, 0.0, 0.0);
        for orthographic in [true, false] {
            let camera = camera(there + Vec3::new(4.0, 5.0, 4.0), there, orthographic);
            let map = WalkMap::new(&model, &camera, 0.2, 1.75);
            assert!(map.columns.max(map.rows) <= (2.0 * REACH / CELL) as usize + 2);
            assert!(map.is_free(Vec2::new(300.0, 1.0)));
            assert!(!map.is_free(Vec2::new(300.0, 0.0)), "in the wall");
            assert!(!map.is_free(Vec2::ZERO), "far out of the picture");
        }
    }

    #[test]
    fn the_quick_test_for_room_gives_the_same_answers_as_the_exact_one() {
        // A box, a post and a slanted wall on a floor.
        let mut model = room(1.0);
        for [x0, z0, x1, z1] in [[-1.6, 1.0, -1.5, 1.0], [0.7, 1.9, 1.9, 0.8]] {
            add_quad(
                &mut model,
                [[x0, 0.0, z0], [x1, 0.0, z1], [x1, 2.0, z1], [x0, 2.0, z0]],
            );
        }
        let map = map_of(&model);
        let mut answers = [0, 0];
        for i in 0..20_000 {
            // Spread evenly, and a little over the edges.
            let spread = |step: f64| (i as f64 * step).fract() as f32 - 0.5;
            let at = Vec2::new(spread(0.618_034), spread(0.754_878)) * 7.0;
            for radius in [0.05, 0.2, 0.32, 0.47, 0.7] {
                let quick = map.has_room(at, radius);
                assert_eq!(quick, map.has_room_exactly(at, radius), "{at}, {radius}");
                answers[quick as usize] += 1;
            }
        }
        assert!(answers.iter().all(|n| *n > 10_000), "{answers:?}");
    }

    /// Every leg of a route is clear, and it ends near `end`.
    fn check_route(map: &WalkMap, from: Vec2, to: Vec2, end: Vec2) -> f32 {
        let route = map.route(from, to);
        let mut at = from;
        let mut length = 0.0;
        for &next in &route {
            assert!(map.is_clear(at, next), "blocked from {at} to {next}");
            length += at.distance(next);
            at = next;
        }
        assert!(at.distance(end) < 0.12, "{from} to {to} ends at {at}");
        length
    }

    #[test]
    fn a_route_leads_around_what_is_in_the_way() {
        let map = map_of(&room(1.0));
        let (left, right) = (Vec2::new(-1.5, 0.0), Vec2::new(1.5, 0.1));
        let length = check_route(&map, left, right, right);
        // Around the corners at 0.5 + 0.2 m, with some room to spare.
        assert!((3.2..4.2).contains(&length), "{length} m");
        assert!(map.route(left, right).len() <= 5, "follows the grid");
        // On a clear way there is nothing but its end.
        let ahead = Vec2::new(-1.5, 1.5);
        assert_eq!(map.route(left, ahead), [ahead]);
        assert!(map.route(left, left + 0.01).len() <= 1);
    }

    #[test]
    fn a_route_to_something_solid_ends_next_to_it() {
        let map = map_of(&room(1.0));
        // On the near side of the box, and at the edge of the floor.
        check_route(&map, Vec2::new(-1.5, 0.0), Vec2::ZERO, Vec2::new(-0.7, 0.0));
        let outside = Vec2::new(5.0, 1.0);
        check_route(&map, Vec2::new(1.5, 1.0), outside, Vec2::new(1.8, 1.0));
    }

    #[test]
    fn a_route_does_not_lead_through_a_gap_that_is_too_narrow() {
        // A wall across the floor with a gap at its end, for a figure 0.4 m wide.
        let through = |gap: f32| {
            let mut model = only(flat(2.0, 0.0));
            for z in [-0.05, 0.05] {
                let x = 2.0 - gap;
                add_quad(
                    &mut model,
                    [[-2.0, 0.0, z], [x, 0.0, z], [x, 2.0, z], [-2.0, 2.0, z]],
                );
            }
            let map = map_of(&model);
            let (from, to) = (Vec2::new(-1.0, -1.0), Vec2::new(-1.0, 1.0));
            map.route(from, to).last().unwrap().distance(to) < 0.1
        };
        assert!(through(0.6));
        assert!(!through(0.3));
    }
}
