//! A simple jointed figure, 1.75 m tall, posed by code.

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{FloatExt, Vec2, Vec3};

use crate::mesh::Vertex;

/// Palette slots, stored in `texcoord.x` and read by `room.wgsl`.
const SKIN: f32 = 0.0;
const COAT: f32 = 1.0;
const TROUSERS: f32 = 2.0;
const DARK: f32 = 3.0;

/// Metres walked in two steps. Moving the figure by exactly this much for each
/// turn of `phase` keeps its feet from sliding on the floor.
pub const CYCLE: f32 = 1.35;
/// How far the figure's elbows reach to either side, in metres.
pub const HALF_WIDTH: f32 = 0.305;

/// Share of the cycle that each foot spends on the floor.
const STANCE: f32 = 0.6;
/// How far in front of the hip the heel lands.
const REACH: f32 = 0.29;

const THIGH: f32 = 0.42;
const SHIN: f32 = 0.41;
/// Ankle to toe, and the radius of the shoe at each end.
const FOOT: f32 = 0.15;
const HEEL: f32 = 0.048;
const TOE: f32 = 0.036;

/// The jacket's hem: its height below the hip joints, half its width, and its
/// depth relative to the width.
const HEM: (f32, f32, f32) = (0.07, 0.20, 0.86);

const SEGMENTS: u32 = 16;
const CAP_ROWS: u32 = 5;

#[derive(Default)]
struct Builder {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Builder {
    /// A rounded limb from `a` to `b`. `flat` squashes it front to back.
    fn limb(&mut self, a: (Vec3, f32), b: (Vec3, f32), flat: f32, slot: f32) {
        self.limb_with_hem(a, b, flat, 1.0, slot);
    }

    /// The same with the rounding at `a` squashed by `hem`; near 0 cuts it flat.
    fn limb_with_hem(
        &mut self,
        (a, ra): (Vec3, f32),
        (b, rb): (Vec3, f32),
        flat: f32,
        hem: f32,
        slot: f32,
    ) {
        let axis = (b - a).normalize_or(Vec3::Y);
        // Any side direction works, but keep it on X so that `flat` acts on Z.
        let side = (Vec3::X - axis * axis.x).normalize_or(Vec3::Z);
        let front = side.cross(axis);
        let first = self.vertices.len() as u32;
        let rows = 2 * (CAP_ROWS + 1);
        for row in 0..rows {
            let (centre, radius, t, round) = if row <= CAP_ROWS {
                (a, ra, row as f32 / CAP_ROWS as f32 - 1.0, hem)
            } else {
                (b, rb, (row - CAP_ROWS - 1) as f32 / CAP_ROWS as f32, 1.0)
            };
            let (sin, cos) = (t * FRAC_PI_2).sin_cos();
            for segment in 0..=SEGMENTS {
                let (s, c) = (segment as f32 / SEGMENTS as f32 * TAU).sin_cos();
                let ring = side * c * cos + front * s * cos * flat;
                let normal = side * c * cos + front * s * cos / flat + axis * sin / round;
                self.vertices.push(Vertex {
                    position: (centre + (ring + axis * sin * round) * radius).into(),
                    normal: normal.normalize().into(),
                    texcoord: Vec2::new(slot, 0.0).into(),
                });
            }
        }
        let stride = SEGMENTS + 1;
        for row in 0..rows - 1 {
            for segment in 0..SEGMENTS {
                let i = first + row * stride + segment;
                self.indices
                    .extend([i, i + stride, i + 1, i + 1, i + stride, i + stride + 1]);
            }
        }
    }
}

/// The joints of one leg. The hip is above the origin and +Z is forward.
#[derive(Clone, Copy, Debug)]
struct Leg {
    hip: Vec3,
    knee: Vec3,
    ankle: Vec3,
    toe: Vec3,
}

/// A direction in the walking plane: 0 points down, positive leans forward.
fn swing(angle: f32) -> Vec3 {
    Vec3::new(0.0, -angle.cos(), angle.sin())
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

/// The pitch of a foot flat on the floor; the heel is thicker than the toe.
fn flat_pitch() -> f32 {
    ((TOE - HEEL) / FOOT).asin()
}

/// Where a walking foot is at `u`, 0..1 from one landing of its heel to the
/// next: the ankle's distance in front of the hip, its height, and the foot's
/// pitch (positive lifts the toe).
fn foot(u: f32) -> (f32, f32, f32) {
    const LANDING: f32 = 0.30;
    const PUSH: f32 = -0.90;
    let flat = flat_pitch();
    if u < STANCE {
        // On the floor: the body moves over it, so it moves back steadily.
        let ground = REACH - CYCLE * u;
        if u < 0.3 {
            return (ground, HEEL, LANDING.lerp(flat, smooth(u / 0.1)));
        }
        // The heel lifts and the foot turns around the toe, which stays put.
        let pitch = flat.lerp(PUSH, smooth((u - 0.3) / 0.36));
        let ankle = ground + FOOT * (flat.cos() - pitch.cos());
        return (ankle, TOE - FOOT * pitch.sin(), pitch);
    }
    // In the air: carry on from the push, and land at the speed of the floor.
    let (z, y, pitch) = foot(STANCE.next_down());
    let t = (u - STANCE) / (1.0 - STANCE);
    let floor_speed = -CYCLE * (1.0 - STANCE);
    (
        curve((z, -0.15), (REACH, floor_speed), t),
        curve((y, 0.22), (HEEL, -0.10), t),
        curve((pitch, -0.5), (LANDING, 0.0), t),
    )
}

/// Place the feet first, then the hips as high as both legs allow, then bend
/// the knees to fit. Left leg first.
fn legs(phase: f32, stride: f32) -> [Leg; 2] {
    let u = phase / TAU;
    let feet = [0.5, 0.0].map(|offset| {
        let (z, y, pitch) = foot((u + offset).rem_euclid(1.0));
        let pitch = flat_pitch().lerp(pitch, stride);
        // Halfway between standing and walking, keep the toe above the floor.
        let y = HEEL.lerp(y, stride).max(TOE - FOOT * pitch.sin());
        (z * stride, y, pitch)
    });

    let longest = (THIGH + SHIN) * 0.995;
    let walking = 0.838 - 0.017 * ((u - 0.01) * 2.0 * TAU).cos();
    let height = feet
        .iter()
        .map(|(z, y, _)| y + (longest * longest - z * z).sqrt())
        .fold((HEEL + longest).lerp(walking, stride), f32::min);

    [(-1.0, feet[0]), (1.0, feet[1])].map(|(side, (z, y, pitch))| {
        let hip = Vec3::new(0.09 * side, height, 0.0);
        let ankle = Vec3::new(hip.x, y, z);
        let span = ankle - hip;
        let d = span.length();
        let lean = span.z.atan2(-span.y);
        let bend = ((THIGH * THIGH + d * d - SHIN * SHIN) / (2.0 * THIGH * d)).acos();
        Leg {
            hip,
            knee: hip + swing(lean + bend) * THIGH,
            ankle,
            toe: ankle + swing(pitch + FRAC_PI_2) * FOOT,
        }
    })
}

/// Build the figure standing at the origin and facing +Z.
///
/// `phase` runs 0..TAU over two steps, starting as the right heel lands, and
/// `stride` goes from 0 (standing still) to 1 (walking).
pub fn build(phase: f32, stride: f32) -> (Vec<Vertex>, Vec<u32>) {
    let mut body = Builder::default();
    let legs = legs(phase, stride);
    let hips = legs[0].hip.y;

    for (leg, side) in legs.iter().zip([-1.0_f32, 1.0]) {
        body.limb((leg.hip, 0.082), (leg.knee, 0.062), 1.0, TROUSERS);
        body.limb((leg.knee, 0.062), (leg.ankle, 0.045), 1.0, TROUSERS);
        body.limb((leg.ankle, HEEL), (leg.toe, TOE), 1.0, DARK);

        // Each arm swings against the leg on its side.
        let arm = -0.40 * stride * phase.cos() * side;
        let elbow_bend = 0.18 + 0.35 * stride;
        let shoulder = Vec3::new(0.185 * side, hips + 0.47, 0.0);
        let out = Vec3::X * side * 0.24;
        let elbow = shoulder + (swing(arm) + out).normalize() * 0.28;
        let wrist = elbow + swing(arm + elbow_bend) * 0.24;
        body.limb((shoulder, 0.068), (elbow, 0.052), 1.0, COAT);
        body.limb((elbow, 0.052), (wrist, 0.043), 1.0, COAT);
        let hand = wrist + swing(arm + elbow_bend) * 0.06;
        body.limb((wrist, 0.036), (hand, 0.038), 1.0, SKIN);
    }

    let up = |y: f32, z: f32| Vec3::new(0.0, hips + y, z);
    let shoulder = |side: f32| (up(0.475, 0.0) + Vec3::X * 0.155 * side, 0.078);
    body.limb(shoulder(-1.0), shoulder(1.0), 1.0, COAT);
    let (drop, width, depth) = HEM;
    let waist = (up(0.12, 0.0), 0.150);
    body.limb_with_hem((up(-drop, 0.0), width), waist, depth, 0.12, COAT);
    body.limb(waist, (up(0.41, 0.0), 0.185), 0.70, COAT);
    body.limb((up(0.52, 0.0), 0.055), (up(0.63, 0.01), 0.050), 1.0, SKIN);
    body.limb((up(0.69, 0.015), 0.085), (up(0.75, 0.01), 0.092), 1.0, SKIN);
    body.limb(
        (up(0.70, -0.045), 0.082),
        (up(0.772, -0.018), 0.092),
        1.0,
        DARK,
    );
    (body.vertices, body.indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_figure_stands_on_the_floor_with_outward_faces_in_every_pose() {
        for (phase, stride) in [(0.0, 0.0), (0.0, 1.0), (1.3, 1.0), (4.0, 0.6), (3.6, 0.3)] {
            let (vertices, indices) = build(phase, stride);
            let ys = vertices.iter().map(|v| v.position[1]);
            let (low, high) = ys.fold((f32::MAX, f32::MIN), |(l, h), y| (l.min(y), h.max(y)));
            assert!((-1e-5..3e-3).contains(&low), "feet at {low}");
            assert!((1.65..1.85).contains(&high), "height {high}");
            let widths = vertices.iter().map(|v| v.position[0].abs());
            let width = widths.fold(0.0, f32::max);
            assert!((HALF_WIDTH - 0.02..HALF_WIDTH).contains(&width), "{width}");
            for t in indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(vertices[t[k] as usize].position));
                let face = (b - a).cross(c - a);
                if face.length() < 1e-7 {
                    continue; // the poles of the caps
                }
                let normal: Vec3 = [0, 1, 2]
                    .map(|k| Vec3::from(vertices[t[k] as usize].normal))
                    .iter()
                    .sum();
                assert!(face.dot(normal) > 0.0, "inward face at {a}");
            }
        }
    }

    const STEPS: usize = 240;

    /// The legs through one cycle of walking, with the distance walked.
    fn walk() -> Vec<(f32, [Leg; 2])> {
        (0..=STEPS)
            .map(|i| i as f32 / STEPS as f32)
            .map(|u| (u * CYCLE, legs(u * TAU, 1.0)))
            .collect()
    }

    #[test]
    fn a_foot_on_the_floor_stays_where_it_was_put() {
        let walk = walk();
        let mut planted = 0;
        for pair in walk.windows(2) {
            let ((before, a), (after, b)) = (&pair[0], &pair[1]);
            let mut touching = false;
            for (a, b) in a.iter().zip(b) {
                for (p, q, radius) in [(a.ankle, b.ankle, HEEL), (a.toe, b.toe, TOE)] {
                    assert!(q.y > radius - 1e-4, "foot under the floor at {after}");
                    if p.y < radius + 1e-4 && q.y < radius + 1e-4 {
                        let slide = (q.z + after) - (p.z + before);
                        assert!(slide.abs() < 1e-4, "slides {slide} m at {after}");
                        touching = true;
                        planted += 1;
                    }
                }
            }
            assert!(touching, "both feet in the air at {after}");
        }
        assert!(planted > STEPS, "only {planted} planted moments");
    }

    #[test]
    fn walking_legs_bend_at_the_knee_and_lift_the_foot() {
        let (mut most, mut lift) = (0.0_f32, 0.0_f32);
        let mut last: Option<[Leg; 2]> = None;
        for (_, legs) in walk() {
            for leg in legs {
                let (thigh, shin) = (leg.knee - leg.hip, leg.ankle - leg.knee);
                assert!((thigh.length() - THIGH).abs() < 1e-4);
                assert!((shin.length() - SHIN).abs() < 1e-4);
                assert!((leg.toe - leg.ankle).length() - FOOT < 1e-4);
                // A knee folds the shin back, never forward.
                let bend = thigh.z.atan2(-thigh.y) - shin.z.atan2(-shin.y);
                assert!((0.0..1.3).contains(&bend), "knee at {bend}");
                most = most.max(bend);
                lift = lift.max((leg.ankle.y - HEEL).min(leg.toe.y - TOE));
            }
            if let Some(last) = last {
                for (a, b) in last.iter().zip(&legs) {
                    for (p, q) in [(a.hip, b.hip), (a.knee, b.knee), (a.toe, b.toe)] {
                        assert!(p.distance(q) < 0.025, "jumps from {p} to {q}");
                    }
                }
            }
            last = Some(legs);
        }
        assert!(most > 0.8, "the swinging knee only bends by {most}");
        assert!(lift > 0.04, "the swinging foot only clears {lift} m");
    }

    #[test]
    fn the_trousers_stay_inside_the_jacket() {
        let (drop, width, depth) = HEM;
        for i in 0..48 {
            let phase = i as f32 / 48.0 * TAU;
            for stride in [0.0, 0.5, 1.0] {
                let hem = legs(phase, stride)[0].hip.y - drop;
                for v in build(phase, stride).0 {
                    let [x, y, z] = v.position;
                    if v.texcoord[0] == TROUSERS && y > hem {
                        // The jacket narrows from the hem to the waist.
                        let t = (y - hem) / (drop + 0.12);
                        let r = width.lerp(0.150, t);
                        let out = (x / r).hypot(z / (r * depth));
                        assert!(out < 1.0, "trousers at {x} {y} {z}, phase {phase}");
                    }
                }
            }
        }
    }
}
