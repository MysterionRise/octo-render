//! A jointed figure, 1.75 m tall, modelled and posed by code.

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{Quat, Vec2, Vec3};

use crate::mesh::Vertex;

/// Palette slots. `texcoord.x` is the slot plus how far around the limb a
/// vertex is, from 0 to 1, and `texcoord.y` how far along it, for `room.wgsl`.
const SKIN: f32 = 0.0;
const COAT: f32 = 1.0;
const TROUSERS: f32 = 2.0;
const SHOES: f32 = 3.0;
const HAIR: f32 = 4.0;
const SHIRT: f32 = 5.0;
const SCARF: f32 = 6.0;
const LEATHER: f32 = 7.0;

/// How far the figure's elbows reach to either side, in metres.
pub const HALF_WIDTH: f32 = 0.305;

pub(crate) const THIGH: f32 = 0.42;
pub(crate) const SHIN: f32 = 0.41;
/// Ankle to toe, and the radius of the shoe at each end.
pub(crate) const FOOT: f32 = 0.15;
pub(crate) const HEEL: f32 = 0.048;
pub(crate) const TOE: f32 = 0.036;
/// The pitch of a foot flat on the floor; the heel is thicker than the toe.
pub(crate) const FLAT: f32 = -0.080_086;
/// The hips' distance from the middle.
pub(crate) const HIP: f32 = 0.09;
/// Hip to ankle with a leg that is all but straight.
pub(crate) const LONGEST: f32 = (THIGH + SHIN) * 0.995;
/// Height of the hips above the floor when standing.
pub(crate) const STANDING: f32 = HEEL + LONGEST - 0.003;

/// The jacket's hem: its height below the hip joints, half its width, and its
/// depth relative to the width.
const HEM: (f32, f32, f32) = (0.07, 0.20, 0.86);

/// A foot in the figure's own axes: the hips are above the origin and +Z is
/// forward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootPose {
    pub ankle: Vec3,
    /// How far the foot points away from forward, around the vertical axis.
    pub turn: f32,
    /// Positive lifts the toe.
    pub pitch: f32,
}

/// Where the figure is and how it is posed. `Gait` makes these.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FigurePose {
    pub position: Vec3,
    /// Turn around the vertical axis in radians; 0 faces +Z.
    pub heading: f32,
    /// Left and right.
    pub feet: [FootPose; 2],
    /// Height of the hips above the floor.
    pub hips: f32,
    /// Runs 0..TAU over two steps, starting as the right heel lands.
    pub phase: f32,
    /// From 0, standing still, to 1, walking.
    pub stride: f32,
    /// How far the shoulders are pushed to the right and forward.
    pub lean: Vec2,
    /// How full the lungs are, from -1 to 1.
    pub breath: f32,
}

impl Default for FigurePose {
    fn default() -> Self {
        let foot = |side: f32| FootPose {
            ankle: Vec3::new(HIP * side, HEEL, 0.0),
            turn: 0.0,
            pitch: FLAT,
        };
        FigurePose {
            position: Vec3::ZERO,
            heading: 0.0,
            feet: [foot(-1.0), foot(1.0)],
            hips: STANDING,
            phase: 0.0,
            stride: 0.0,
            lean: Vec2::ZERO,
            breath: 0.0,
        }
    }
}

const SEGMENTS: u32 = 16;
const CAP_ROWS: u32 = 5;

#[derive(Default)]
struct Builder {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    /// So that no two limbs get the same brush strokes.
    limbs: f32,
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
        self.limbs += 1.0;
        let along = |p: Vec3| (p - a).dot(axis) + self.limbs * 3.0;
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
                let position = centre + (ring + axis * sin * round) * radius;
                let around = 0.001 + 0.998 * segment as f32 / SEGMENTS as f32;
                self.vertices.push(Vertex {
                    position: position.into(),
                    normal: normal.normalize().into(),
                    texcoord: Vec2::new(slot + around, along(position)).into(),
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

/// The joints of one leg, in the figure's own axes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Leg {
    pub hip: Vec3,
    pub knee: Vec3,
    pub ankle: Vec3,
    pub toe: Vec3,
}

/// A direction in the walking plane: 0 points down, positive leans forward.
fn swing(angle: f32) -> Vec3 {
    Vec3::new(0.0, -angle.cos(), angle.sin())
}

/// How far the hips shift over the foot that carries the weight.
fn sway(pose: &FigurePose) -> f32 {
    0.016 * pose.stride * (pose.phase - 0.3 * TAU).cos()
}

/// Bend the knees so that the legs fit between the hips and the feet.
pub(crate) fn legs(pose: &FigurePose) -> [Leg; 2] {
    [0, 1].map(|i| {
        let foot = pose.feet[i];
        let side = i as f32 * 2.0 - 1.0;
        let hip = Vec3::new(HIP * side + sway(pose), pose.hips, 0.0);
        let ankle = foot.ankle;
        let span = ankle - hip;
        let d = span.length().clamp(0.1, THIGH + SHIN - 1e-4);
        let down = span.normalize_or(Vec3::NEG_Y);
        // The knee points between where the body and the foot point.
        let (sin, cos) = (foot.turn * 0.5).sin_cos();
        let front = Vec3::new(sin, 0.0, cos);
        let front = (front - down * front.dot(down)).normalize_or(Vec3::Z);
        let bend = ((THIGH * THIGH + d * d - SHIN * SHIN) / (2.0 * THIGH * d)).clamp(-1.0, 1.0);
        let knee = hip + (down * bend + front * (1.0 - bend * bend).sqrt()) * THIGH;
        let (sin, cos) = foot.turn.sin_cos();
        let (up, level) = foot.pitch.sin_cos();
        Leg {
            hip,
            knee,
            ankle,
            toe: ankle + Vec3::new(sin * level, up, cos * level) * FOOT,
        }
    })
}

/// Build the figure standing at the origin and facing +Z.
pub fn build(pose: &FigurePose) -> (Vec<Vertex>, Vec<u32>) {
    let mut body = Builder::default();
    let (stride, phase) = (pose.stride, pose.phase);

    for leg in legs(pose) {
        body.limb((leg.hip, 0.078), (leg.knee, 0.060), 1.0, TROUSERS);
        body.limb((leg.knee, 0.060), (leg.ankle, 0.045), 1.0, TROUSERS);
        body.limb((leg.ankle, HEEL), (leg.toe, TOE), 1.0, SHOES);
        let cuff = leg.ankle + (leg.knee - leg.ankle) * 0.10;
        let above = leg.ankle + (leg.knee - leg.ankle) * 0.20;
        body.limb((cuff, 0.056), (above, 0.056), 1.0, TROUSERS);
    }

    // Everything above the hips: it leans, twists against the legs and
    // breathes. `y` is measured from the hips.
    let twist = 0.10 * stride * phase.cos();
    let lean = pose.lean + Vec2::new(0.0, 0.035 * stride);
    let place = |p: Vec3| {
        let up = p.y.max(0.0);
        let turned = Quat::from_rotation_y(twist * (up / 0.45).min(1.0)) * p;
        let bent = Vec3::new(lean.x, 0.0, lean.y) * up;
        turned + bent + Vec3::new(sway(pose), pose.hips, 0.0)
    };
    let at = |x: f32, y: f32, z: f32| place(Vec3::new(x, y, z));
    let chest = 0.004 * pose.breath;

    let (drop, width, depth) = HEM;
    let waist = (at(0.0, 0.12, 0.0), 0.150);
    body.limb_with_hem((at(0.0, -drop, 0.0), width), waist, depth, 0.12, COAT);
    body.limb(waist, (at(0.0, 0.41, 0.0), 0.183 + chest), 0.70, COAT);
    let shoulders = [-1.0, 1.0].map(|side| (at(0.150 * side, 0.475 + chest, -0.005), 0.076));
    body.limb(shoulders[0], shoulders[1], 1.0, COAT);
    // The open jacket: a shirt that narrows downwards between two lapels.
    body.limb(
        (at(0.0, 0.17, 0.086), 0.034),
        (at(0.0, 0.47, 0.056 + chest), 0.086),
        1.0,
        SHIRT,
    );
    for side in [-1.0, 1.0] {
        body.limb(
            (at(0.034 * side, 0.16, 0.100), 0.020),
            (at(0.086 * side, 0.50, 0.080 + chest), 0.026),
            1.0,
            COAT,
        );
        body.limb(
            (at(0.105 * side, 0.045, 0.128), 0.016),
            (at(0.160 * side, 0.050, 0.092), 0.016),
            1.0,
            COAT,
        );
    }
    // A scarf, wound once with one end hanging down.
    body.limb(
        (at(-0.022, 0.538, 0.012), 0.078),
        (at(0.022, 0.548, 0.012), 0.078),
        1.0,
        SCARF,
    );
    let flutter = 0.02 * stride;
    body.limb(
        (at(0.026, 0.525, 0.100), 0.030),
        (at(0.044, 0.31 + flutter, 0.150 + flutter), 0.034),
        0.6,
        SCARF,
    );

    for (side, shoulder) in [-1.0_f32, 1.0].into_iter().zip(shoulders) {
        // Each arm swings against the leg on its side.
        let arm = -0.42 * stride * phase.cos() * side - 0.02;
        let bend = 0.20 + 0.35 * stride;
        let shoulder = shoulder.0 + Vec3::X * side * 0.030;
        let out = Vec3::X * side * 0.20;
        let elbow = shoulder + (swing(arm) + out).normalize() * 0.28;
        let wrist = elbow + (swing(arm + bend) - out * 0.25).normalize() * 0.23;
        body.limb((shoulder, 0.066), (elbow, 0.051), 1.0, COAT);
        body.limb((elbow, 0.051), (wrist, 0.043), 1.0, COAT);
        let along = (wrist - elbow).normalize();
        body.limb((wrist - along * 0.02, 0.048), (wrist, 0.048), 1.0, COAT);
        let hand = wrist + along * 0.075;
        body.limb((wrist, 0.030), (hand, 0.034), 0.8, SKIN);
        let thumb = Vec3::new(-0.010 * side, 0.0, 0.032);
        body.limb(
            (wrist + along * 0.03 + thumb * 0.6, 0.012),
            (hand + thumb, 0.011),
            1.0,
            SKIN,
        );
    }

    // The satchel hangs behind the right hip, from the left shoulder.
    let strap = [
        (-0.112, 0.553, 0.000),
        (-0.092, 0.495, 0.100),
        (-0.030, 0.360, 0.152),
        (0.050, 0.220, 0.138),
        (0.130, 0.090, 0.122),
        (0.190, -0.010, 0.000),
        (0.140, 0.100, -0.114),
        (0.040, 0.260, -0.130),
        (-0.050, 0.400, -0.134),
        (-0.096, 0.495, -0.100),
        (-0.112, 0.553, 0.000),
    ]
    .map(|(x, y, z)| at(x, y, z));
    for pair in strap.windows(2) {
        body.limb((pair[0], 0.013), (pair[1], 0.013), 1.0, LEATHER);
    }
    let bounce = 0.008 * stride * (2.0 * phase).sin();
    let bag = |x: f32, y: f32, z: f32| at(0.195 + x, -0.10 + y + bounce, -0.075 + z);
    // Lying on its side, a limb is flattened up and down: 2 makes it tall.
    body.limb(
        (bag(0.0, -0.025, -0.095), 0.043),
        (bag(0.0, -0.025, 0.095), 0.043),
        2.1,
        LEATHER,
    );
    body.limb(
        (bag(0.012, 0.022, -0.098), 0.038),
        (bag(0.012, 0.022, 0.098), 0.038),
        1.3,
        SHOES,
    );

    head(&mut body, at);
    (body.vertices, body.indices)
}

fn head(body: &mut Builder, at: impl Fn(f32, f32, f32) -> Vec3) {
    // Neck, skull, cheeks and jaw.
    body.limb(
        (at(0.0, 0.52, 0.0), 0.050),
        (at(0.0, 0.64, 0.012), 0.048),
        1.0,
        SKIN,
    );
    body.limb(
        (at(0.0, 0.70, 0.016), 0.079),
        (at(0.0, 0.757, 0.006), 0.086),
        1.0,
        SKIN,
    );
    body.limb(
        (at(0.0, 0.642, 0.052), 0.037),
        (at(0.0, 0.70, 0.038), 0.064),
        1.0,
        SKIN,
    );
    body.limb(
        (at(0.0, 0.722, 0.096), 0.010),
        (at(0.0, 0.690, 0.114), 0.015),
        1.0,
        SKIN,
    );
    for side in [-1.0, 1.0] {
        body.limb(
            (at(0.080 * side, 0.690, 0.0), 0.014),
            (at(0.084 * side, 0.715, -0.004), 0.018),
            1.0,
            SKIN,
        );
        // Eyes in shadow under the brows.
        body.limb(
            (at(0.026 * side, 0.714, 0.087), 0.0090),
            (at(0.040 * side, 0.713, 0.0815), 0.0090),
            1.0,
            HAIR,
        );
        body.limb(
            (at(0.018 * side, 0.737, 0.092), 0.0070),
            (at(0.050 * side, 0.739, 0.079), 0.0060),
            1.0,
            HAIR,
        );
        // Hair over the ears.
        body.limb(
            (at(0.068 * side, 0.715, -0.030), 0.030),
            (at(0.060 * side, 0.785, 0.010), 0.040),
            1.0,
            HAIR,
        );
    }
    body.limb(
        (at(-0.017, 0.658, 0.0855), 0.0065),
        (at(0.017, 0.658, 0.0855), 0.0065),
        1.0,
        SCARF,
    );
    // Hair: the back of the head, a parting to one side, and a knot.
    body.limb(
        (at(0.0, 0.690, -0.042), 0.076),
        (at(0.0, 0.775, -0.020), 0.092),
        1.0,
        HAIR,
    );
    body.limb(
        (at(-0.045, 0.812, 0.040), 0.040),
        (at(0.010, 0.826, 0.030), 0.044),
        1.0,
        HAIR,
    );
    body.limb(
        (at(0.030, 0.822, 0.030), 0.040),
        (at(0.062, 0.785, 0.034), 0.030),
        1.0,
        HAIR,
    );
    body.limb(
        (at(0.0, 0.735, -0.130), 0.034),
        (at(0.0, 0.775, -0.128), 0.040),
        1.0,
        HAIR,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gait::{Gait, SPEED};

    /// Standing, setting off, walking, turning around and stopping.
    fn poses() -> Vec<FigurePose> {
        let dt = 1.0 / 30.0;
        let (mut at, mut heading) = (Vec2::ZERO, 0.0_f32);
        let mut gait = Gait::new(at, heading);
        let mut poses = vec![FigurePose::default()];
        for i in 0..120 {
            let speed = if i < 80 { SPEED } else { 0.0 };
            if (40..60).contains(&i) {
                heading += 5.0 * dt;
            }
            let velocity = Vec2::new(heading.sin(), heading.cos()) * speed;
            at += velocity * dt;
            gait.update(at, velocity, heading, dt);
            poses.push(gait.pose(Vec3::new(at.x, 0.0, at.y), heading));
        }
        poses
    }

    #[test]
    fn a_flat_foot_has_the_pitch_of_its_sole() {
        assert!((FLAT - ((TOE - HEEL) / FOOT).asin()).abs() < 1e-5);
    }

    #[test]
    fn the_figure_stands_on_the_floor_with_outward_faces_in_every_pose() {
        for pose in poses().iter().step_by(5) {
            let (vertices, indices) = build(pose);
            let ys = vertices.iter().map(|v| v.position[1]);
            let (low, high) = ys.fold((f32::MAX, f32::MIN), |(l, h), y| (l.min(y), h.max(y)));
            assert!((-1e-4..3e-3).contains(&low), "feet at {low}");
            assert!((1.60..1.80).contains(&high), "height {high}");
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

    #[test]
    fn the_figure_is_as_wide_as_the_walls_expect() {
        let (vertices, _) = build(&FigurePose::default());
        let widths = vertices.iter().map(|v| v.position[0].abs());
        let width = widths.fold(0.0, f32::max);
        assert!((HALF_WIDTH - 0.03..HALF_WIDTH).contains(&width), "{width}");
    }

    #[test]
    fn the_trousers_stay_inside_the_jacket() {
        let (drop, width, depth) = HEM;
        for pose in poses() {
            let hem = pose.hips - drop;
            for v in build(&pose).0 {
                let [x, y, z] = v.position;
                if v.texcoord[0].floor() == TROUSERS && y > hem {
                    // The jacket narrows from the hem to the waist.
                    let t = (y - hem) / (drop + 0.12);
                    let r = width + (0.150 - width) * t;
                    let out = ((x - sway(&pose)) / r).hypot(z / (r * depth));
                    assert!(out < 0.98, "trousers at {x} {y} {z}: {pose:?}");
                }
            }
        }
    }
}
