//! A simple jointed figure, 1.75 m tall, posed by code.

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{Vec2, Vec3};

use crate::mesh::Vertex;

/// Palette slots, stored in `texcoord.x` and read by `room.wgsl`.
const SKIN: f32 = 0.0;
const COAT: f32 = 1.0;
const TROUSERS: f32 = 2.0;
const DARK: f32 = 3.0;

const SEGMENTS: u32 = 16;
const CAP_ROWS: u32 = 5;

#[derive(Default)]
struct Builder {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Builder {
    /// A rounded limb from `a` to `b`. `flat` squashes it front to back.
    fn limb(&mut self, (a, ra): (Vec3, f32), (b, rb): (Vec3, f32), flat: f32, slot: f32) {
        let axis = (b - a).normalize_or(Vec3::Y);
        // Any side direction works, but keep it on X so that `flat` acts on Z.
        let side = (Vec3::X - axis * axis.x).normalize_or(Vec3::Z);
        let front = side.cross(axis);
        let first = self.vertices.len() as u32;
        let rows = 2 * (CAP_ROWS + 1);
        for row in 0..rows {
            let (centre, radius, t) = if row <= CAP_ROWS {
                (a, ra, row as f32 / CAP_ROWS as f32 - 1.0)
            } else {
                (b, rb, (row - CAP_ROWS - 1) as f32 / CAP_ROWS as f32)
            };
            let (sin, cos) = (t * FRAC_PI_2).sin_cos();
            for segment in 0..=SEGMENTS {
                let (s, c) = (segment as f32 / SEGMENTS as f32 * TAU).sin_cos();
                let ring = side * c * cos + front * s * cos * flat;
                let normal = side * c * cos + front * s * cos / flat + axis * sin;
                self.vertices.push(Vertex {
                    position: (centre + (ring + axis * sin) * radius).into(),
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

/// Build the figure standing at the origin and facing +Z.
///
/// `phase` runs 0..TAU over two steps, and `stride` goes from 0 (standing
/// still) to 1 (walking).
pub fn build(phase: f32, stride: f32) -> (Vec<Vertex>, Vec<u32>) {
    let mut body = Builder::default();
    // A direction in the walking plane: 0 points down, positive leans forward.
    let swing = |angle: f32| Vec3::new(0.0, -angle.cos(), angle.sin());

    for side in [-1.0_f32, 1.0] {
        let step = phase + if side > 0.0 { 0.0 } else { TAU / 2.0 };
        let thigh = 0.45 * stride * step.sin();
        let knee_bend = 0.75 * stride * step.cos().max(0.0);
        let hip = Vec3::new(0.095 * side, 0.90, 0.0);
        let knee = hip + swing(thigh) * 0.42;
        let ankle = knee + swing(thigh - knee_bend) * 0.41;
        body.limb((hip, 0.085), (knee, 0.062), 1.0, TROUSERS);
        body.limb((knee, 0.062), (ankle, 0.045), 1.0, TROUSERS);
        let toe = ankle + swing(thigh - knee_bend + FRAC_PI_2) * 0.15;
        body.limb((ankle, 0.048), (toe, 0.036), 1.0, DARK);

        let arm = -0.40 * stride * step.sin();
        let elbow_bend = 0.18 + 0.35 * stride;
        let shoulder = Vec3::new(0.185 * side, 1.37, 0.0);
        let out = Vec3::X * side * 0.14;
        let elbow = shoulder + (swing(arm) + out).normalize() * 0.28;
        let wrist = elbow + swing(arm + elbow_bend) * 0.24;
        body.limb((shoulder, 0.068), (elbow, 0.052), 1.0, COAT);
        body.limb((elbow, 0.052), (wrist, 0.043), 1.0, COAT);
        let hand = wrist + swing(arm + elbow_bend) * 0.06;
        body.limb((wrist, 0.036), (hand, 0.038), 1.0, SKIN);
    }

    let up = |y: f32, z: f32| Vec3::new(0.0, y, z);
    let shoulder = |side: f32| (Vec3::new(0.155 * side, 1.375, 0.0), 0.078);
    body.limb(shoulder(-1.0), shoulder(1.0), 1.0, COAT);
    body.limb((up(0.74, 0.0), 0.195), (up(1.02, 0.0), 0.145), 0.80, COAT);
    body.limb((up(1.02, 0.0), 0.145), (up(1.31, 0.0), 0.185), 0.66, COAT);
    body.limb((up(1.42, 0.0), 0.055), (up(1.53, 0.01), 0.050), 1.0, SKIN);
    body.limb((up(1.59, 0.015), 0.085), (up(1.65, 0.01), 0.092), 1.0, SKIN);
    body.limb(
        (up(1.60, -0.045), 0.082),
        (up(1.672, -0.018), 0.092),
        1.0,
        DARK,
    );

    // Keep the lower foot on the floor while the legs swing.
    let lowest = body
        .vertices
        .iter()
        .map(|v| v.position[1])
        .fold(f32::INFINITY, f32::min);
    for v in &mut body.vertices {
        v.position[1] -= lowest;
    }
    (body.vertices, body.indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_figure_stands_on_the_floor_with_outward_faces_in_every_pose() {
        for (phase, stride) in [(0.0, 0.0), (0.0, 1.0), (1.3, 1.0), (4.0, 0.6)] {
            let (vertices, indices) = build(phase, stride);
            let ys = vertices.iter().map(|v| v.position[1]);
            let (low, high) = ys.fold((f32::MAX, f32::MIN), |(l, h), y| (l.min(y), h.max(y)));
            assert!(low.abs() < 1e-5, "feet at {low}");
            assert!((1.65..1.85).contains(&high), "height {high}");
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
}
