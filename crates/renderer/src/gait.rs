//! Walking. Each foot stays where it was put until it takes the next step, so
//! nothing slides when the figure starts, stops, turns or brushes a wall.

use std::f32::consts::{PI, TAU};

use glam::{FloatExt, Vec2, Vec3};

use crate::figure::{FigurePose, FootPose, FLAT, FOOT, HEEL, HIP, LONGEST, STANDING, TOE};
use crate::walk::WalkMap;

/// The walking speed that the steps are made for, in metres per second.
pub const SPEED: f32 = 1.4;
/// Metres walked in two steps at that speed.
const CYCLE: f32 = 1.35;
/// Share of the cycle that each foot spends on the floor.
const STANCE: f32 = 0.6;
/// How far in front of the hip the heel lands.
const REACH: f32 = 0.293;
/// How far a foot may be from its place under the hip while standing.
const SETTLED: f32 = 0.03;
/// How far to its own side of the other foot a foot lands, at least.
const APART: f32 = 0.13;
/// How far a foot may point outwards and inwards from the way the body faces.
/// Beyond that, it turns on its ball with the heel up, or the leg would twist.
const TOE_OUT: f32 = 0.70;
const TOE_IN: f32 = 0.35;
/// How far the heel tips up for that, and how fast.
const TIPPED: f32 = 0.16;
const TIP_SPEED: f32 = 3.0;
/// How far beside the body a foot may stay before the steps get quicker, and
/// how much quicker they get. More than this looks like pattering.
const ASIDE: f32 = 0.18;
const HASTE: f32 = 0.6;

#[derive(Clone, Copy, Debug)]
struct Foot {
    /// The ankle over the floor, when the foot is flat.
    ground: Vec2,
    heading: f32,
    /// The ankle now; it moves while the foot rolls.
    ankle: Vec3,
    pitch: f32,
    /// How far the heel is tipped up to turn on the ball of the foot.
    tipped: f32,
    /// Where the foot left the floor, while it is in the air.
    left: Option<(Vec3, f32, f32)>,
}

impl Foot {
    /// Where the ankle is when the foot is on the floor with this pitch.
    fn on_floor(&self, pitch: f32) -> Vec3 {
        let (roll, y) = rolled(pitch);
        let place = self.ground + ahead(self.heading) * roll;
        Vec3::new(place.x, y, place.y)
    }

    /// Turn on the floor so that the leg is not twisted under a body that faces
    /// `heading`. `side` is -1 for the left foot and 1 for the right one.
    fn pivot(&mut self, heading: f32, side: f32, dt: f32) {
        let twist = turn(heading, self.heading) * side;
        let to = twist.clamp(-TOE_IN, TOE_OUT);
        let turning = (twist - to).abs() > 1e-4;
        let tip = if turning { TIPPED } else { 0.0 };
        self.tipped += (tip - self.tipped).clamp(-TIP_SPEED * dt, TIP_SPEED * dt);
        if !turning {
            return;
        }
        let heading = heading + to * side;
        // On the heel while the toe is still up, and on the ball after that.
        if self.pitch <= FLAT + 0.01 {
            let ball = FOOT * FLAT.cos();
            self.ground += (ahead(self.heading) - ahead(heading)) * ball;
        }
        self.heading = heading;
    }
}

/// Metres per second that the body gains or loses in a second.
pub const PUSH_OFF: f32 = 6.0;
/// The same when something is in the way.
const BRAKE: f32 = 12.0;
/// How fast the body turns at most, in radians per second.
const TURN: f32 = 2.6;
/// How fast it turns for every radian that it is off its way, and how fast it
/// takes up a turn. Without these, it follows every bump of a wall.
const FOLLOW: f32 = 7.0;
const TWIST: f32 = 60.0;
/// The share of its full speed that it keeps in a right-angled turn.
const CORNER: f32 = 0.2;
/// The share of its full speed below which it stops at what is in the way.
const OPEN: f32 = 0.35;

/// The body of a figure that is walked around a room.
#[derive(Clone, Debug)]
pub struct Body {
    pub at: Vec2,
    pub velocity: Vec2,
    pub heading: f32,
    /// How fast it turns, in radians per second.
    spin: f32,
    direction: Vec2,
    /// Whether it has walked in `direction`.
    walked: bool,
}

impl Body {
    /// Standing at `at`.
    pub fn new(at: Vec2, heading: f32) -> Self {
        Body {
            at,
            velocity: Vec2::ZERO,
            heading,
            spin: 0.0,
            direction: Vec2::ZERO,
            walked: false,
        }
    }

    /// Walk for `dt` seconds towards `direction`, or stop if that is zero. The
    /// body always walks the way it faces, and slows down to turn: legs that go
    /// sideways cross each other. It follows the walls of `map`, if any.
    pub fn walk(&mut self, direction: Vec2, map: Option<&WalkMap>, dt: f32) {
        let direction = direction.normalize_or_zero();
        let (way, pace) = map.map_or((Some(direction), 1.0), |map| map.way(self.at, direction));
        self.advance(direction, way, pace, map, dt);
    }

    /// Walk towards `direction` where that is known to be clear, however narrow
    /// it is: with walls close on both sides, `walk` would rather stop.
    pub fn squeeze(&mut self, direction: Vec2, map: &WalkMap, dt: f32) {
        let direction = direction.normalize_or_zero();
        self.advance(direction, Some(direction), 0.6, Some(map), dt);
    }

    /// Go towards `direction` by way of `way`, at `pace` times the full speed.
    fn advance(
        &mut self,
        direction: Vec2,
        way: Option<Vec2>,
        pace: f32,
        map: Option<&WalkMap>,
        dt: f32,
    ) {
        let dt = dt.max(1e-4);
        if direction != self.direction {
            (self.direction, self.walked) = (direction, false);
        }
        let stopped = pace < OPEN;
        self.walked |= self.velocity.length() > 0.2 * SPEED;

        let (mut wanted, mut spin) = (0.0, 0.0);
        if direction != Vec2::ZERO {
            let to = way.filter(|_| !stopped).unwrap_or(direction);
            let mut off = turn(self.heading, to.x.atan2(to.y));
            // Face what is in the way, but do not turn back to it at the end
            // of a wall.
            if to == direction && self.walked && way.is_none() && off.abs() < 1.2 {
                off = 0.0;
            }
            if off.abs() < 1e-3 && self.spin.abs() < 0.05 {
                self.heading += off;
                self.spin = 0.0;
            } else {
                spin = (off * FOLLOW.min(1.0 / dt)).clamp(-TURN, TURN);
            }
            if !stopped {
                // Slow down to turn, but walk around a corner rather than stop
                // at it, in an arc that is small enough to arrive anywhere.
                let around = CORNER * (1.0 - (off.abs() - 1.6) / 0.5).clamp(0.0, 1.0);
                wanted = SPEED * pace * (off.cos() + 0.1).clamp(around, 1.0);
            }
        }
        self.spin += (spin - self.spin).clamp(-TWIST * dt, TWIST * dt);
        self.heading += self.spin * dt;

        let ahead = ahead(self.heading);
        let speed = self.velocity.dot(ahead).max(0.0);
        let speed = speed + (wanted - speed).clamp(-PUSH_OFF * dt, PUSH_OFF * dt);
        let next = map.map_or(self.at + ahead * speed * dt, |map| {
            map.walk(self.at, ahead * speed * dt)
        });
        // Whatever it still brushes against slows it down, but not at once.
        let step = next - self.at;
        let along = step.dot(ahead);
        if along >= 0.5 * step.length() {
            self.at = next;
        }
        let speed = speed.min((along / dt).max(speed - BRAKE * dt));
        // The first of many short frames adds less than this.
        self.velocity = if speed.max(wanted) > 0.02 {
            ahead * speed
        } else {
            Vec2::ZERO
        };
    }
}

/// The legs of a figure whose body is moved by someone else.
#[derive(Clone, Debug)]
pub struct Gait {
    /// Left and right.
    feet: [Foot; 2],
    /// Where the right foot is in its cycle, from one landing to the next.
    cycle: f32,
    stepping: bool,
    /// From 0, standing, to 1, walking.
    stride: f32,
    height: f32,
    velocity: Vec2,
    heading: f32,
    /// How fast the body turns, in radians per second.
    spin: f32,
    lean: Vec2,
}

fn ahead(heading: f32) -> Vec2 {
    Vec2::new(heading.sin(), heading.cos())
}

/// The figure's right hand side, in the axes of the floor.
fn beside(heading: f32) -> Vec2 {
    Vec2::new(heading.cos(), -heading.sin())
}

/// The turn from `from` to `to` the short way round.
pub fn turn(from: f32, to: f32) -> f32 {
    (to - from + PI).rem_euclid(TAU) - PI
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A curve from `a` to `b` that starts with slope `va` and ends with `vb`.
fn curve((a, va): (f32, f32), (b, vb): (f32, f32), t: f32) -> f32 {
    let (t2, t3) = (t * t, t * t * t);
    a * (2.0 * t3 - 3.0 * t2 + 1.0)
        + va * (t3 - 2.0 * t2 + t)
        + b * (3.0 * t2 - 2.0 * t3)
        + vb * (t3 - t2)
}

/// The pitch at which a foot lands, and at which it leaves the floor.
const LANDING: f32 = 0.350;
const PUSH: f32 = -1.049;
/// When the heel lifts, and how fast it turns the foot by the time the toe
/// leaves the floor, in radians per cycle.
const HEEL_OFF: f32 = 0.418;
const PUSH_SPEED: f32 = -7.05;

// The numbers in the next functions are fitted to how far people bend their
// knees when they walk, without a jolt when a foot lands or leaves the floor.

/// The pitch of a foot on the floor in a full step, at `u` of the cycle.
fn rolling(u: f32) -> f32 {
    if u < HEEL_OFF {
        LANDING.lerp(FLAT, smooth(u / 0.1))
    } else {
        let push = STANCE - HEEL_OFF;
        let t = ((u - HEEL_OFF) / push).min(1.0);
        curve((FLAT, 0.0), (PUSH, PUSH_SPEED * push), t)
    }
}

/// The height of the hips in a full step: lowest when a foot lands, highest
/// over the foot on the floor.
fn hips(cycle: f32) -> f32 {
    let w = (cycle + 0.017) * 2.0 * TAU;
    0.8428 - 0.0235 * w.cos() - 0.0048 * (2.0 * w).cos()
}

/// The ankle of a foot on the floor: how far in front of its flat place, and
/// how high. It turns around the heel when the toe is up, and otherwise around
/// the toe, neither of which moves.
fn rolled(pitch: f32) -> (f32, f32) {
    if pitch >= FLAT {
        (0.0, HEEL)
    } else {
        (FOOT * (FLAT.cos() - pitch.cos()), TOE - FOOT * pitch.sin())
    }
}

/// A foot in the air, `t` of the way: how much of the distance is behind it,
/// its height and its pitch, in a full step.
fn flying(t: f32) -> (f32, f32, f32) {
    let (roll, y) = rolled(PUSH);
    let start = REACH - CYCLE * STANCE + roll;
    let body = CYCLE * (1.0 - STANCE);
    // Carry on from the push, and land at the speed of the floor.
    let spin = PUSH_SPEED * (1.0 - STANCE);
    let (up, level) = PUSH.sin_cos();
    let z = curve((start, FOOT * up * spin - body), (REACH, -body), t) + body * t;
    (
        (z - start) / (REACH + body - start),
        curve((y, 0.052 - FOOT * level * spin), (HEEL, -0.10), t),
        curve((PUSH, spin), (LANDING, -1.000), t),
    )
}

impl Gait {
    /// Standing at `at`.
    pub fn new(at: Vec2, heading: f32) -> Self {
        let foot = |side: f32| {
            let ground = at + beside(heading) * HIP * side;
            Foot {
                ground,
                heading,
                ankle: Vec3::new(ground.x, HEEL, ground.y),
                pitch: FLAT,
                tipped: 0.0,
                left: None,
            }
        };
        Gait {
            feet: [foot(-1.0), foot(1.0)],
            cycle: 0.0,
            stepping: false,
            stride: 0.0,
            height: STANDING,
            velocity: Vec2::ZERO,
            heading,
            spin: 0.0,
            lean: Vec2::ZERO,
        }
    }

    /// Move the legs along with a body that is now at `at`, going at
    /// `velocity`. Returns whether they are still moving.
    pub fn update(&mut self, at: Vec2, velocity: Vec2, heading: f32, dt: f32) -> bool {
        let pace = (velocity.length() / SPEED).min(1.0);
        let moving = pace > 0.02;
        let home = |side: f32| at + beside(heading) * HIP * side;
        let sides = [-1.0_f32, 1.0];
        let settled = |foot: &Foot, side: f32| {
            foot.left.is_none()
                && foot.ground.distance(home(side)) < SETTLED
                && turn(foot.heading, heading).abs() < 0.12
        };
        let spin = turn(self.heading, heading) / dt.max(1e-4);
        self.spin = self.spin.lerp(spin, (20.0 * dt).min(1.0));
        self.heading = heading;
        let mut rest = [0, 1].map(|i| settled(&self.feet[i], sides[i]));
        if !self.stepping && (moving || rest != [true; 2]) {
            // Begin with the foot that is furthest behind or out of place, or
            // that opens the turn.
            let behind = [0, 1].map(|i| {
                let off = home(sides[i]) - self.feet[i].ground;
                let opens = (spin * sides[i]).clamp(-1.0, 1.0) * 0.2;
                off.length() + off.dot(velocity.normalize_or_zero()) + opens
            });
            let first = if behind[0] > behind[1] { 0.5 } else { 0.0 };
            self.cycle = STANCE + first;
            self.stepping = true;
        }

        let ease = if moving { 5.0 * dt } else { -4.0 * dt };
        self.stride = (self.stride + ease).clamp(0.0, pace.max(self.stride - 4.0 * dt));
        let push = (velocity - self.velocity) / dt.max(1e-4) * 0.012;
        self.velocity = velocity;
        self.lean = self
            .lean
            .lerp(push.clamp_length_max(0.12), (8.0 * dt).min(1.0));

        if self.stepping {
            // Hurry when the body gets away from a foot on the floor, sooner if
            // that is left beside it in a turn.
            let strain = |f: &Foot| {
                let off = f.ground - at;
                let aside = off.dot(beside(heading)).abs();
                ((off.length() - 0.50) * 8.0).max((aside - ASIDE) * 10.0)
            };
            let down = self.feet.iter().filter(|f| f.left.is_none());
            let hurry = down.map(strain).fold(0.0, f32::max).min(HASTE);
            let rate = SPEED / CYCLE * (1.0 + hurry);
            self.cycle = (self.cycle + rate * dt).rem_euclid(1.0);
            for i in 0..2 {
                let u = (self.cycle + [0.5, 0.0][i]).rem_euclid(1.0);
                let other = Some(self.feet[1 - i]).filter(|f| f.left.is_none());
                let foot = &mut self.feet[i];
                // How far `place` is too close to the other foot, or across it.
                let crossed = |place: Vec2, heading: f32| {
                    let out = beside(heading) * sides[i];
                    let gap = other.map_or(APART, |f| (place - f.ground).dot(out));
                    out * (APART - gap).max(0.0)
                };
                // The place and heading for a foot that lands `after` seconds
                // from now, on a body that goes on turning as it does.
                let lands_at = |after: f32| {
                    let turned = (self.spin * (after + 0.06)).clamp(-0.2, 0.2);
                    // It points into the turn, for the body to turn over it.
                    let lead = (self.spin * 0.16 * sides[i]).clamp(-TOE_IN * 0.8, TOE_OUT * 0.8);
                    let to = heading + lead * sides[i];
                    let way = |angle: f32| Vec2::from_angle(-angle).rotate(velocity);
                    let place = at
                        + way(turned / 2.0) * after
                        + way(turned) * (REACH / SPEED)
                        + beside(heading + turned) * HIP * sides[i];
                    (place + crossed(place, heading + turned), to)
                };
                if u >= STANCE && foot.left.is_none() && (moving || !rest[i]) {
                    // It finished its push a little before this frame.
                    let pushed = FLAT.lerp(PUSH, self.stride).min(foot.pitch);
                    foot.left = Some((foot.on_floor(pushed), pushed, foot.heading));
                } else if u < STANCE && foot.left.is_some() {
                    foot.left = None;
                    if foot.ankle.y < HEEL + 1e-3 {
                        // It touched the floor in the last frame.
                        foot.ground = Vec2::new(foot.ankle.x, foot.ankle.z);
                    } else {
                        // It landed a little before this frame.
                        (foot.ground, foot.heading) = lands_at(-u / rate);
                    }
                }
                if let Some((from, pitch, faced)) = foot.left {
                    let t = ((u - STANCE) / (1.0 - STANCE)).clamp(0.0, 1.0);
                    let (done, y, p) = flying(t);
                    let (_, y0, p0) = flying(0.0);
                    // Small steps stay flatter and lower.
                    let size = self.stride.max(0.35);
                    let from_here = 1.0 - smooth(t / 0.6);
                    foot.pitch = FLAT.lerp(p, size) + (pitch - FLAT.lerp(p0, size)) * from_here;
                    let y = HEEL.lerp(y, size) + (from.y - HEEL.lerp(y0, size)) * from_here;
                    let clear = 0.012 * (t * PI).sin();
                    let y = y
                        .max(TOE - FOOT * foot.pitch.sin() + clear)
                        .max(HEEL + clear);
                    let (to, facing) = lands_at((1.0 - u) / rate);
                    let place = Vec2::new(from.x, from.z).lerp(to, done);
                    // Go around the other leg, not through it.
                    let place = place + crossed(place, heading) * (t * PI).sin();
                    foot.ankle = Vec3::new(place.x, y, place.y);
                    foot.heading = faced + turn(faced, facing) * smooth(t);
                }
            }
            rest = [0, 1].map(|i| settled(&self.feet[i], sides[i]));
            if !moving && rest == [true; 2] {
                self.stepping = false;
            }
        }

        // Feet on the floor roll from heel to toe, further if the leg would
        // otherwise be too short.
        let wanted = STANDING.lerp(hips(self.cycle), self.stride);
        self.height = wanted.min(self.height + 0.5 * dt).max(wanted - 0.10);
        for (i, side) in sides.into_iter().enumerate() {
            let u = (self.cycle + [0.5, 0.0][i]).rem_euclid(1.0);
            let hip = home(side);
            let height = self.height;
            let foot = &mut self.feet[i];
            if foot.left.is_some() {
                foot.tipped = 0.0;
                continue;
            }
            foot.pivot(heading, side, dt);
            let joint = Vec3::new(hip.x, height, hip.y);
            let short = |pitch: f32| foot.on_floor(pitch).distance(joint) > LONGEST;
            let mut pitch = if self.stepping && u < STANCE {
                FLAT.lerp(rolling(u), self.stride)
            } else {
                FLAT
            };
            // A foot rolls back down no faster than this.
            if pitch > foot.pitch && foot.pitch < FLAT {
                pitch = pitch.min(foot.pitch + 5.0 * dt);
            }
            pitch = pitch.min(pitch.max(FLAT) - foot.tipped);
            let in_front = (hip - foot.ground).dot(ahead(foot.heading)) > 0.0;
            if in_front && short(pitch) {
                let (mut enough, mut less) = (-1.25, pitch);
                for _ in 0..12 {
                    let middle = 0.5 * (enough + less);
                    if short(middle) {
                        less = middle;
                    } else {
                        enough = middle;
                    }
                }
                pitch = enough;
            }
            foot.ankle = foot.on_floor(pitch);
            foot.pitch = pitch;
        }
        // What the feet cannot make up for, the knees do.
        for (foot, side) in self.feet.iter().zip(sides) {
            let hip = home(side);
            let far = hip.distance_squared(Vec2::new(foot.ankle.x, foot.ankle.z));
            let most = foot.ankle.y + (LONGEST * LONGEST - far).max(0.04).sqrt();
            self.height = self.height.min(most);
        }
        self.stepping || self.stride > 0.0 || self.height < STANDING - 1e-4
    }

    /// The figure with its feet where they are, and its body at `at`.
    pub fn pose(&self, at: Vec3, heading: f32) -> FigurePose {
        let local = |v: Vec2| Vec2::new(v.dot(beside(heading)), v.dot(ahead(heading)));
        let feet = self.feet.map(|foot| {
            let place = local(Vec2::new(foot.ankle.x - at.x, foot.ankle.z - at.z));
            FootPose {
                ankle: Vec3::new(place.x, foot.ankle.y, place.y),
                turn: turn(heading, foot.heading),
                pitch: foot.pitch,
            }
        });
        FigurePose {
            position: at,
            heading,
            feet,
            hips: self.height,
            phase: self.cycle * TAU,
            stride: self.stride,
            lean: local(self.lean),
            breath: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::figure::{legs, SHIN, THIGH};

    const DT: f32 = 1.0 / 60.0;

    /// Steers a body through `plan`, a list of seconds and directions, and
    /// returns its pose in every frame.
    fn walk(plan: &[(f32, Vec2)]) -> Vec<FigurePose> {
        let mut body = Body::new(Vec2::ZERO, 0.0);
        let mut gait = Gait::new(body.at, 0.0);
        let mut poses = vec![gait.pose(Vec3::ZERO, 0.0)];
        for &(seconds, direction) in plan {
            for _ in 0..(seconds / DT) as usize {
                body.walk(direction, None, DT);
                gait.update(body.at, body.velocity, body.heading, DT);
                let at = Vec3::new(body.at.x, 0.0, body.at.y);
                poses.push(gait.pose(at, body.heading));
            }
        }
        poses
    }

    #[test]
    fn a_body_walks_as_far_on_any_display() {
        for hz in [30.0, 60.0, 144.0, 360.0, 1000.0] {
            let mut body = Body::new(Vec2::ZERO, 0.0);
            for _ in 0..(2.0 * hz) as usize {
                body.walk(Vec2::Y, None, 1.0 / hz);
            }
            // Two seconds, less what it takes to get up to speed.
            assert!(
                (body.at.y - 2.64).abs() < 0.04,
                "{} m at {hz} Hz",
                body.at.y
            );
            for _ in 0..hz as usize {
                body.walk(Vec2::ZERO, None, 1.0 / hz);
            }
            assert_eq!(body.velocity, Vec2::ZERO, "still moving at {hz} Hz");
        }
    }

    fn plans() -> Vec<Vec<(f32, Vec2)>> {
        let (z, x) = (Vec2::Y, Vec2::X);
        let mut plans = vec![
            vec![(3.0, z), (1.5, Vec2::ZERO)],
            vec![(1.0, z), (1.5, x), (1.2, z), (1.5, Vec2::ZERO)],
            vec![(1.3, z), (1.6, -z), (1.1, z), (1.5, Vec2::ZERO)],
            vec![(1.0, x), (0.4, Vec2::ZERO), (1.0, -x), (1.5, Vec2::ZERO)],
            vec![
                (0.5, z),
                (0.2, x),
                (0.2, z),
                (0.2, -x),
                (0.5, -z),
                (1.5, Vec2::ZERO),
            ],
        ];
        // Taps on the keys of every length.
        plans.extend((1..12).map(|i| vec![(i as f32 * 0.09, x), (1.8, Vec2::ZERO)]));
        plans
    }

    /// The points where a foot can touch the floor, in the room's axes, with
    /// their height above it.
    fn soles(pose: &FigurePose) -> [[(Vec2, f32); 2]; 2] {
        let to_room = |p: Vec3| {
            let at = Vec2::new(pose.position.x, pose.position.z);
            at + beside(pose.heading) * p.x + ahead(pose.heading) * p.z
        };
        legs(pose).map(|leg| {
            [
                (to_room(leg.ankle), leg.ankle.y - HEEL),
                (to_room(leg.toe), leg.toe.y - TOE),
            ]
        })
    }

    #[test]
    fn a_foot_on_the_floor_never_slides() {
        for (n, plan) in plans().iter().enumerate() {
            let poses = walk(plan);
            for (i, pair) in poses.windows(2).enumerate() {
                let mut down = 0;
                for (a, b) in soles(&pair[0]).iter().zip(soles(&pair[1])) {
                    let touching = |k: usize| a[k].1 < 1e-4 && b[k].1 < 1e-4;
                    for k in 0..2 {
                        assert!(b[k].1 > -1e-4, "under the floor, plan {n} frame {i}");
                        if touching(k) {
                            let slide = a[k].0.distance(b[k].0);
                            assert!(slide < 2e-3, "slides {slide}, plan {n} frame {i}");
                        }
                    }
                    down += (touching(0) || touching(1)) as usize;
                }
                assert!(down > 0, "both feet in the air, plan {n} frame {i}");
            }
        }
    }

    #[test]
    fn stopping_ends_with_both_feet_under_the_hips() {
        for (n, plan) in plans().iter().enumerate() {
            let last = *walk(plan).last().unwrap();
            for (foot, side) in last.feet.iter().zip([-1.0, 1.0]) {
                let off = Vec2::new(foot.ankle.x - HIP * side, foot.ankle.z);
                assert!(off.length() < SETTLED + 1e-3, "{off} off, plan {n}");
                assert!(foot.turn.abs() < 0.13 && (foot.pitch - FLAT).abs() < 1e-3);
            }
            assert!((last.hips - STANDING).abs() < 0.005, "crouches, plan {n}");
        }
    }

    #[test]
    fn legs_keep_their_length_and_do_not_jump() {
        for (n, plan) in plans().iter().enumerate() {
            let poses = walk(plan);
            let mut last = legs(&poses[0]);
            for (i, pose) in poses.iter().enumerate() {
                let now = legs(pose);
                for (a, b) in last.iter().zip(&now) {
                    let (thigh, shin) = (b.knee - b.hip, b.ankle - b.knee);
                    assert!((thigh.length() - THIGH).abs() < 2e-3, "plan {n} frame {i}");
                    assert!((shin.length() - SHIN).abs() < 2e-3, "plan {n} frame {i}");
                    for (p, q) in [(a.hip, b.hip), (a.knee, b.knee), (a.ankle, b.ankle)] {
                        let jump = p.distance(q);
                        assert!(jump < 0.09, "jumps {jump}, plan {n} frame {i}");
                    }
                }
                assert!(
                    pose.hips > 0.70,
                    "sinks to {}, plan {n} frame {i}",
                    pose.hips
                );
                last = now;
            }
        }
    }

    #[test]
    fn turning_neither_crosses_the_feet_nor_walks_sideways() {
        let x = Vec2::X;
        let mut plans = plans();
        // Left and right in turn, for taps of every length.
        for i in 1..8 {
            let seconds = i as f32 * 0.09;
            plans.push([(seconds, x), (seconds, -x)].repeat(6));
        }
        for (n, plan) in plans.iter().enumerate() {
            for (i, pair) in walk(plan).windows(2).enumerate() {
                let [left, right] = pair[1].feet;
                let gap = right.ankle.x - left.ankle.x;
                assert!(gap > 0.03, "feet {gap} apart, plan {n} frame {i}");
                for (foot, side) in [(left, -1.0), (right, 1.0)] {
                    let (out, twist) = (foot.ankle.x.abs(), foot.turn * side);
                    assert!(out < 0.36, "{out} to the side, plan {n} frame {i}");
                    let natural = (-0.55..0.90).contains(&twist);
                    assert!(natural, "twisted by {twist}, plan {n} frame {i}");
                }
                let step = pair[1].position - pair[0].position;
                let sideways = Vec2::new(step.x, step.z).dot(beside(pair[1].heading));
                assert!(sideways.abs() < 1e-3, "goes sideways, plan {n} frame {i}");
            }
        }
    }

    #[test]
    fn walking_swings_the_feet_clear_and_bends_the_knees() {
        let poses = walk(&[(4.0, Vec2::Y)]);
        let (mut most, mut lift, mut ahead) = (0.0_f32, 0.0_f32, 0.0_f32);
        for pose in &poses[60..] {
            for leg in legs(pose) {
                let (thigh, shin) = (leg.knee - leg.hip, leg.ankle - leg.knee);
                let bend = thigh.z.atan2(-thigh.y) - shin.z.atan2(-shin.y);
                assert!(bend > -1e-3, "the knee bends backwards by {bend}");
                most = most.max(bend);
                lift = lift.max((leg.ankle.y - HEEL).min(leg.toe.y - TOE));
                ahead = ahead.max(leg.ankle.z);
            }
        }
        assert!((0.8..1.3).contains(&most), "knees bend by {most}");
        assert!(lift > 0.04, "the swinging foot only clears {lift} m");
        assert!((ahead - REACH).abs() < 0.03, "steps {ahead} m ahead");
    }

    #[test]
    fn a_step_is_smooth_and_its_standing_leg_nearly_straight() {
        let poses = walk(&[(4.0, Vec2::Y)]);
        let bends: Vec<f32> = poses[60..]
            .iter()
            .map(|pose| {
                let leg = legs(pose)[1];
                (leg.knee - leg.hip).angle_between(leg.ankle - leg.knee)
            })
            .collect();
        for w in bends.windows(3) {
            let jolt = (w[2] - 2.0 * w[1] + w[0]).abs();
            assert!(jolt < 0.10, "the knee jolts by {jolt}");
        }
        for w in poses[60..].windows(3) {
            let jolt = (w[2].hips - 2.0 * w[1].hips + w[0].hips).abs();
            assert!(jolt < 0.004, "the hips jolt by {jolt} m");
        }
        // Between the other foot's leaving the floor and this heel's lifting.
        for (pose, bend) in poses[60..].iter().zip(&bends) {
            if (0.12..0.45).contains(&(pose.phase / TAU)) {
                assert!(*bend < 0.45, "crouches, the knee bent by {bend}");
            }
        }
    }

    #[test]
    fn a_figure_that_stands_still_is_still() {
        let mut gait = Gait::new(Vec2::ZERO, 1.0);
        assert!(!gait.update(Vec2::ZERO, Vec2::ZERO, 1.0, DT));
        gait.update(Vec2::X * 0.02, Vec2::X * SPEED, 1.0, DT);
        let still = (0..180).position(|_| !gait.update(Vec2::X * 0.02, Vec2::ZERO, 1.0, DT));
        assert!(still.is_some(), "never comes to rest");
    }
}
