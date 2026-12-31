//! A jointed figure, 1.75 m tall, modelled and posed by code.

use std::f32::consts::{FRAC_PI_2, TAU};

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec2, Vec3};

use crate::look::Shape;
use crate::mesh::Vertex;

/// Palette slots. `texcoord.x` is the slot plus half of how far around the limb
/// a vertex is, which goes on a little past 1 where facets do, and `texcoord.y`
/// how far along it, for `room.wgsl`.
const SKIN: f32 = 0.0;
const COAT: f32 = 1.0;
const TROUSERS: f32 = 2.0;
const SHOES: f32 = 3.0;
const HAIR: f32 = 4.0;
const SHIRT: f32 = 5.0;
const SCARF: f32 = 6.0;
const LEATHER: f32 = 7.0;
const EYES: f32 = 8.0;
const FACE: f32 = 9.0;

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

/// What painting a vertex in brush strokes or facets takes, besides `Vertex`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Mark {
    /// The number of the limb and that of the facet, how far across the facet
    /// the vertex is, and the radius of the limb.
    pub place: [f32; 4],
    /// The direction of the limb.
    pub axis: [f32; 3],
    /// Outwards from the limb, also where facets are flat.
    pub round: [f32; 3],
}

impl Mark {
    const ATTRIBS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        3 => Float32x4,
        4 => Float32x3,
        5 => Float32x3,
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Mark>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// The figure as triangles.
#[derive(Default)]
pub(crate) struct Body {
    pub vertices: Vec<Vertex>,
    /// One for each vertex.
    pub marks: Vec<Mark>,
    pub indices: Vec<u32>,
    /// The triangles that get an outline: all but the small things in the face.
    pub outlined: Vec<u32>,
}

#[derive(Default)]
struct Builder {
    body: Body,
    facets: Option<(u32, f32)>,
    /// So that no two limbs get the same brush strokes.
    limbs: f32,
    /// Leave the next limbs without an outline.
    fine: bool,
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
        // Keep the side on X so that `flat` acts on Z. A limb that lies along X
        // itself takes Z, or its skin would spin around with every step.
        let along_x = axis.x.abs() > 0.9;
        let hint = if along_x { Vec3::Z } else { Vec3::X };
        let side = (hint - axis * axis.dot(hint)).normalize();
        let front = side.cross(axis);
        self.limbs += 1.0;
        let limb = self.limbs;
        let radius = ra.max(rb);
        // A point on the surface: `t` goes from -1 to 0 over the rounding at
        // `a`, then on to `b` by 1, and over the rounding there by 2.
        let point = |t: f32, around: f32| {
            let along = t.clamp(0.0, 1.0);
            let (centre, r) = (a + (b - a) * along, ra + (rb - ra) * along);
            let (cap, round) = if t < 0.0 { (t, hem) } else { (t - along, 1.0) };
            let (sin, cos) = (cap * FRAC_PI_2).sin_cos();
            let (s, c) = (around * TAU).sin_cos();
            let ring = side * c * cos + front * s * cos * flat;
            let normal = side * c * cos + front * s * cos / flat + axis * sin / round;
            let position = centre + (ring + axis * sin * round) * r;
            let texcoord = Vec2::new(slot + 0.5 * around, (position - a).dot(axis) + limb * 3.0);
            Vertex {
                position: position.into(),
                normal: normal.normalize().into(),
                texcoord: texcoord.into(),
            }
        };
        let body = &mut self.body;
        let start = body.indices.len();
        let first = body.vertices.len() as u32;
        if let Some((sides, length)) = self.facets {
            // Rings that are turned against each other by half a facet, with
            // triangles between them.
            let rows = ((b - a).length() / length).round().clamp(1.0, 8.0) as u32;
            let rings: Vec<f32> = [-1.0, -0.5]
                .into_iter()
                .chain((0..=rows).map(|i| i as f32 / rows as f32))
                .chain([1.5, 2.0])
                .collect();
            let corner = |ring: usize, i: u32| {
                let turn = 0.5 * (ring % 2) as f32;
                point(rings[ring], (i as f32 + turn) / sides as f32)
            };
            let mut facet = 0.0;
            for ring in 0..rings.len() - 1 {
                // The corner of the next ring between `i` and `i + 1`.
                let between = (ring % 2) as u32;
                for i in 0..sides {
                    let (p, q) = (corner(ring, i), corner(ring, i + 1));
                    let r = corner(ring + 1, i + between);
                    let s = corner(ring + 1, i + between + 1);
                    for corners in [[p, r, q], [q, r, s]] {
                        facet += 1.0;
                        let [x, y, z] = corners.map(|v| Vec3::from(v.position));
                        let normal = (y - x).cross(z - x);
                        if normal.length() < 1e-7 {
                            continue; // at the poles
                        }
                        for (k, v) in corners.into_iter().enumerate() {
                            body.indices.push(body.vertices.len() as u32);
                            body.marks.push(Mark {
                                place: [limb, facet, if k == 0 { 0.0 } else { 1.0 }, radius],
                                axis: axis.into(),
                                round: v.normal,
                            });
                            body.vertices.push(Vertex {
                                normal: normal.normalize().into(),
                                ..v
                            });
                        }
                    }
                }
            }
        } else {
            let caps = (0..=CAP_ROWS).map(|i| i as f32 / CAP_ROWS as f32);
            let rings = caps.clone().map(|t| t - 1.0).chain(caps.map(|t| t + 1.0));
            for t in rings {
                for segment in 0..=SEGMENTS {
                    let v = point(t, segment as f32 / SEGMENTS as f32);
                    body.marks.push(Mark {
                        place: [limb, 0.0, 0.0, radius],
                        axis: axis.into(),
                        round: v.normal,
                    });
                    body.vertices.push(v);
                }
            }
            let stride = SEGMENTS + 1;
            for row in 0..2 * CAP_ROWS + 1 {
                for segment in 0..SEGMENTS {
                    let i = first + row * stride + segment;
                    body.indices
                        .extend([i, i + stride, i + 1, i + 1, i + stride, i + stride + 1]);
                }
            }
        }
        if !self.fine {
            body.outlined.extend_from_slice(&body.indices[start..]);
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
pub(crate) fn build(pose: &FigurePose, shape: &Shape) -> Body {
    let mut body = Builder {
        facets: shape.facets,
        ..Builder::default()
    };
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
    // breathes, but the head keeps facing forward. `y` is measured from the
    // hips.
    let twist = 0.10 * stride * phase.cos();
    let lean = pose.lean + Vec2::new(0.0, 0.035 * stride);
    let place = |p: Vec3| {
        let up = p.y.max(0.0);
        let share = (up / 0.45).min(1.0) * ((0.64 - up) / 0.09).clamp(0.0, 1.0);
        let turned = Quat::from_rotation_y(twist * share) * p;
        let bent = Vec3::new(lean.x, 0.0, lean.y) * up;
        turned + bent + Vec3::new(sway(pose), pose.hips, 0.0)
    };
    let slim = shape.width;
    let at = |x: f32, y: f32, z: f32| place(Vec3::new(x * slim, y, z * slim));
    let chest = 0.004 * pose.breath;

    let (drop, width, depth) = HEM;
    let width = width * (0.4 + 0.6 * slim); // the hips stay wide enough for the legs
    let waist = (at(0.0, 0.12, 0.0), 0.150 * slim);
    body.limb_with_hem((at(0.0, -drop, 0.0), width), waist, depth, 0.12, COAT);
    body.limb(
        waist,
        (at(0.0, 0.41, 0.0), (0.183 + chest) * slim),
        0.70,
        COAT,
    );
    let shoulders = [-1.0, 1.0].map(|side| {
        let (x, y) = (0.150 - 0.2 * shape.slope, 0.475 + chest - shape.slope);
        (at(x * side, y, -0.005), 0.076 * slim)
    });
    body.limb(shoulders[0], shoulders[1], 1.0, COAT);
    if shape.slope > 0.0 {
        for (x, _) in shoulders {
            let neck = (at(0.0, 0.525, -0.005), 0.050 * slim);
            body.limb((x + Vec3::Y * 0.030, 0.050 * slim), neck, 1.0, COAT);
        }
    }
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
    let (low, wide) = if shape.neck > 0.0 {
        (0.020, 0.066) // leaves the long neck free
    } else {
        (0.0, 0.078)
    };
    body.limb(
        (at(-0.022, 0.538 - low, 0.012), wide),
        (at(0.022, 0.548 - low, 0.012), wide),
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
        let forward = -phase.cos() * side;
        let arm = 0.40 * stride * forward - 0.02;
        // The elbow bends as the arm comes forward, and opens on the way back.
        let bend = 0.20 + stride * (0.14 + 0.18 * forward);
        let shoulder = shoulder.0 + Vec3::X * side * 0.030;
        let out = Vec3::X * side * 0.17;
        let elbow = shoulder + (swing(arm) + out).normalize() * 0.28;
        let wrist = elbow + (swing(arm + bend) - out * 0.25).normalize() * 0.23;
        let thick = 0.3 + 0.7 * slim;
        body.limb((shoulder, 0.066 * thick), (elbow, 0.051 * thick), 1.0, COAT);
        body.limb((elbow, 0.051 * thick), (wrist, 0.043 * thick), 1.0, COAT);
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

    // The head sits on the neck, which may be longer, and leans to one side.
    let base = Vec3::new(0.0, 0.62, 0.012);
    let (wide, long) = shape.face;
    let tilt = Quat::from_rotation_z(shape.tilt);
    let above = |x: f32, y: f32, z: f32| {
        let p = (Vec3::new(x, y, z) - base) * Vec3::new(wide, long, wide);
        let p = base + tilt * p + Vec3::Y * shape.neck;
        place(p)
    };
    let thin = if shape.neck > 0.0 { 0.84 } else { 1.0 };
    body.limb(
        (at(0.0, 0.52, 0.0), 0.050 * thin),
        (above(0.0, 0.64, 0.012), 0.048 * thin),
        1.0,
        SKIN,
    );
    head(&mut body, above, wide, shape.mask);
    body.body
}

/// `wide` scales the thickness of everything.
fn head(body: &mut Builder, at: impl Fn(f32, f32, f32) -> Vec3, wide: f32, mask: bool) {
    let mut limb = |(a, ra): (Vec3, f32), (b, rb): (Vec3, f32), flat: f32, slot: f32| {
        // Outlines would hide the small things in the face.
        body.fine = ra.max(rb) < 0.02;
        body.limb((a, ra * wide), (b, rb * wide), flat, slot);
    };
    // Skull, cheeks and jaw.
    limb(
        (at(0.0, 0.70, 0.016), 0.079),
        (at(0.0, 0.757, 0.006), 0.086),
        1.0,
        FACE,
    );
    limb(
        (at(0.0, 0.642, 0.052), 0.037),
        (at(0.0, 0.70, 0.038), 0.064),
        1.0,
        FACE,
    );
    // The nose, in one line with the brow on a mask.
    let bridge = if mask {
        (0.738, 0.0075)
    } else {
        (0.722, 0.010)
    };
    limb(
        (at(0.0, 0.690, 0.114), 0.015),
        (at(0.0, bridge.0, 0.096), bridge.1),
        1.0,
        FACE,
    );
    for side in [-1.0, 1.0] {
        limb(
            (at(0.080 * side, 0.690, 0.0), 0.014),
            (at(0.084 * side, 0.715, -0.004), 0.018),
            1.0,
            FACE,
        );
        if mask {
            // Dark almonds with something pale and blank in them.
            limb(
                (at(0.020 * side, 0.713, 0.088), 0.0130),
                (at(0.058 * side, 0.717, 0.0690), 0.0095),
                1.0,
                HAIR,
            );
            limb(
                (at(0.026 * side, 0.713, 0.0965), 0.0095),
                (at(0.050 * side, 0.716, 0.0830), 0.0075),
                1.0,
                EYES,
            );
        } else {
            // Eyes in shadow under the brows.
            limb(
                (at(0.026 * side, 0.714, 0.087), 0.0090),
                (at(0.040 * side, 0.713, 0.0815), 0.0090),
                1.0,
                EYES,
            );
        }
        limb(
            (at(0.020 * side, 0.7475, 0.091), 0.0060),
            (at(0.052 * side, 0.7390, 0.078), 0.0055),
            1.0,
            HAIR,
        );
        // Hair over the ears.
        limb(
            (at(0.068 * side, 0.715, -0.030), 0.030),
            (at(0.060 * side, 0.785, 0.010), 0.040),
            1.0,
            HAIR,
        );
    }
    limb(
        (at(-0.017, 0.658, 0.0855), 0.0065),
        (at(0.017, 0.658, 0.0855), 0.0065),
        1.0,
        SCARF,
    );
    // Hair: the back of the head, a parting to one side, and a knot.
    limb(
        (at(0.0, 0.690, -0.042), 0.076),
        (at(0.0, 0.775, -0.020), 0.092),
        1.0,
        HAIR,
    );
    limb(
        (at(-0.045, 0.812, 0.040), 0.040),
        (at(0.010, 0.826, 0.030), 0.044),
        1.0,
        HAIR,
    );
    limb(
        (at(0.030, 0.822, 0.030), 0.040),
        (at(0.062, 0.785, 0.034), 0.030),
        1.0,
        HAIR,
    );
    limb(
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
    use crate::look::{LOOKS, PLAIN};

    fn build(pose: &FigurePose) -> (Vec<Vertex>, Vec<u32>) {
        let body = super::build(pose, &PLAIN.shape);
        (body.vertices, body.indices)
    }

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
    fn no_part_of_the_skin_jumps_while_the_figure_walks() {
        // Brush marks and facets have their places on the skin, by vertex.
        let mut gait = Gait::new(Vec2::ZERO, 0.0);
        let (dt, mut z) = (1.0 / 240.0, 0.0);
        let mut before: Option<Vec<Vec3>> = None;
        for step in 0..480 {
            z += SPEED * dt;
            gait.update(Vec2::new(0.0, z), Vec2::Y * SPEED, 0.0, dt);
            let (vertices, _) = build(&gait.pose(Vec3::ZERO, 0.0));
            let skin: Vec<_> = vertices.iter().map(|v| Vec3::from(v.position)).collect();
            if let Some(before) = before {
                let moved = before.iter().zip(&skin).map(|(a, b)| a.distance(*b));
                let most = moved.fold(0.0, f32::max);
                assert!(most < 0.04, "{most} m in step {step}");
            }
            before = Some(skin);
        }
    }

    #[test]
    fn every_look_has_a_sound_body_that_fits_between_the_walls() {
        for look in &LOOKS {
            for pose in poses().iter().step_by(30) {
                let body = super::build(pose, &look.shape);
                assert_eq!(body.marks.len(), body.vertices.len());
                assert!(
                    body.outlined.len().is_multiple_of(3)
                        && body.outlined.len() < body.indices.len()
                );
                let xyz = body.vertices.iter().map(|v| Vec3::from(v.position));
                let low = xyz.clone().map(|p| p.y).fold(f32::MAX, f32::min);
                assert!((-1e-3..0.02).contains(&low), "{:?}: {low}", look.styles);
                if pose.stride == 0.0 {
                    let width = xyz.map(|p| p.x.abs()).fold(0.0, f32::max);
                    assert!(width < HALF_WIDTH, "{:?}: {width}", look.styles);
                }
                for t in body.indices.chunks_exact(3) {
                    let corner = |k: usize| Vec3::from(body.vertices[t[k] as usize].position);
                    let face = (corner(1) - corner(0)).cross(corner(2) - corner(0));
                    // The poles have no area, and only facets have one normal.
                    let round: Vec3 = (0..3)
                        .map(|k| Vec3::from(body.marks[t[k] as usize].round))
                        .sum();
                    let out = face.normalize_or_zero().dot(round.normalize_or_zero());
                    assert!(
                        face.length() < 1e-7 || out > 0.0,
                        "{:?}: inward",
                        look.styles
                    );
                }
            }
        }
    }

    #[test]
    fn the_mask_has_a_longer_neck_and_face() {
        let top = |shape: &Shape| {
            let body = super::build(&FigurePose::default(), shape);
            let ys = body.vertices.iter().map(|v| v.position[1]);
            ys.fold(0.0, f32::max)
        };
        let mask = LOOKS.iter().find(|l| l.shape.mask).unwrap();
        assert!(top(&mask.shape) > top(&PLAIN.shape) + 0.1);
    }

    #[test]
    fn the_figure_is_as_wide_as_the_walls_expect() {
        let (vertices, _) = build(&FigurePose::default());
        let widths = vertices.iter().map(|v| v.position[0].abs());
        let width = widths.fold(0.0, f32::max);
        assert!((HALF_WIDTH - 0.03..HALF_WIDTH).contains(&width), "{width}");
    }

    #[test]
    fn the_head_faces_forward_while_the_shoulders_turn() {
        // How far the vertices of `slot` in this range of heights have moved
        // backwards on one side and forwards on the other.
        let turned = |pose: &FigurePose, slot: f32, low: f32, high: f32| {
            let still = FigurePose {
                phase: 0.25 * TAU,
                ..*pose
            };
            let (now, then) = (build(pose).0, build(&still).0);
            let vertices = now.iter().zip(&then).filter(|(v, _)| {
                let up = v.position[1] - pose.hips;
                v.texcoord[0].floor() == slot && (low..high).contains(&up)
            });
            vertices
                .map(|(v, w)| (v.position[2] - w.position[2]).abs())
                .fold(0.0, f32::max)
        };
        let pose = FigurePose {
            stride: 1.0,
            ..FigurePose::default()
        };
        assert!(turned(&pose, HAIR, 0.66, 0.90) < 1e-4, "the head turns");
        assert!(
            turned(&pose, COAT, 0.42, 0.55) > 0.01,
            "the shoulders do not"
        );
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
