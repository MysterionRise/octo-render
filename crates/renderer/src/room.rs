//! Draws a painted room with one 3D figure in it.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use octo_asset::room::Room;
use octo_gpu::GpuTexture;
use wgpu::util::DeviceExt;

use crate::figure;
use crate::framebuffer::Framebuffer;
use crate::mesh::{GpuMesh, Vertex};
use crate::shadow::{ShadowPass, ShadowUniforms};

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const SAMPLES: u32 = 4;

/// Half the width of the area around the figure that the shadow maps cover, in
/// metres. Only what lies between the figure and the sun matters.
const FIGURE_REACH: f32 = 1.3;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RoomUniforms {
    view_proj: [[f32; 4]; 4],
    inverse_view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    light: [[f32; 4]; 4],
    to_sun: [f32; 4],
    eye: [f32; 4],
    forward: [f32; 4],
    shade: [f32; 4],
}

/// Where the figure is and how it is posed.
#[derive(Clone, Copy, Debug, Default)]
pub struct FigurePose {
    pub position: Vec3,
    /// Turn around the vertical axis in radians; 0 faces +Z.
    pub heading: f32,
    pub phase: f32,
    pub stride: f32,
}

pub struct RoomRenderer {
    pub width: u32,
    pub height: u32,
    /// The finished picture, the same size as the painting.
    pub picture: wgpu::Texture,
    pub picture_view: wgpu::TextureView,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    backdrop: wgpu::RenderPipeline,
    figure: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    // One shadow map each, because a figure must shade the painting without
    // the room's own shadows, which are already painted in.
    figure_shadow: ShadowPass,
    room_shadow: ShadowPass,
    blockout: GpuMesh,
    camera: octo_asset::room::RoomCamera,
    to_sun: Vec3,
    light_distance: f32,
    shade: Vec3,
}

/// World to clip space for the sun, covering the area around `centre`.
fn light_matrix(to_sun: Vec3, centre: Vec3, distance: f32) -> Mat4 {
    let up = if to_sun.y.abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let view = Mat4::look_at_rh(centre + to_sun * distance, centre, up);
    let r = FIGURE_REACH;
    Mat4::orthographic_rh(-r, r, -r, r, 0.0, 2.0 * distance) * view
}

impl RoomRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, room: &Room) -> Self {
        let (width, height) = (room.width, room.height);
        let painting =
            GpuTexture::from_rgba(device, queue, &room.painting, width, height, "Painting");
        let depth = data_texture(
            device,
            queue,
            (width, height),
            wgpu::TextureFormat::R32Float,
            bytemuck::cast_slice(&room.depth),
        );
        let shadowed = GpuTexture::from_rgba(
            device,
            queue,
            &room.shadowed,
            width,
            height,
            "Shadowed Painting",
        );

        let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in &room.blockout.vertices {
            low = low.min(*v);
            high = high.max(*v);
        }
        // Far enough back to have the whole room in front of the light.
        let light_distance = (high - low).length().max(2.0 * FIGURE_REACH);

        let figure_shadow = ShadowPass::new(device, Some(wgpu::Face::Back));
        // Walls are often single planes, and block the sun from both sides.
        let room_shadow = ShadowPass::new(device, None);
        let blockout = GpuMesh::from_model(device, &room.blockout);

        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Room Uniforms"),
            size: std::mem::size_of::<RoomUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let float = wgpu::TextureSampleType::Float { filterable: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Room Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture(1, float),
                texture(2, float),
                texture(3, float),
                texture(4, wgpu::TextureSampleType::Depth),
                texture(5, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let views = [
            &painting.view,
            &depth,
            &shadowed.view,
            &figure_shadow.depth_view,
            &room_shadow.depth_view,
        ];
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniforms.as_entire_binding(),
        }];
        entries.extend(
            views
                .iter()
                .zip(1..)
                .map(|(view, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }),
        );
        entries.push(wgpu::BindGroupEntry {
            binding: 6,
            resource: wgpu::BindingResource::Sampler(&figure_shadow.comparison_sampler),
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Room Bind Group"),
            layout: &layout,
            entries: &entries,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Room Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/room.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Room Pipeline Layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |label, vertex, fragment, buffers: &[_], cull_mode, depth_compare| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    targets: &[Some(COLOR_FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Framebuffer::DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            })
        };
        let backdrop = pipeline(
            "Room Backdrop",
            "vs_backdrop",
            "fs_backdrop",
            &[],
            None,
            wgpu::CompareFunction::Always,
        );
        let figure = pipeline(
            "Room Figure",
            "vs_figure",
            "fs_figure",
            &[Vertex::layout()],
            Some(wgpu::Face::Back),
            wgpu::CompareFunction::Less,
        );

        let target = |label, format, sample_count, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent(width, height),
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        };
        let none = wgpu::TextureUsages::empty();
        let picture = target(
            "Room Picture",
            COLOR_FORMAT,
            1,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let color_view =
            target("Room Color", COLOR_FORMAT, SAMPLES, none).create_view(&Default::default());
        let depth_view = target("Room Depth", Framebuffer::DEPTH_FORMAT, SAMPLES, none)
            .create_view(&Default::default());

        RoomRenderer {
            width,
            height,
            picture_view: picture.create_view(&Default::default()),
            picture,
            color_view,
            depth_view,
            backdrop,
            figure,
            uniforms,
            bind_group,
            figure_shadow,
            room_shadow,
            blockout,
            camera: room.camera,
            to_sun: room.to_sun,
            light_distance,
            // Paint shadows are close to black in some channels. Keep some of
            // their colour, but leave the figure readable.
            shade: room.shadow_tint.min(Vec3::splat(0.6)) * 0.5 + 0.12,
        }
    }

    /// Draw one frame into `picture`. Without a figure it is the painting.
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pose: Option<&FigurePose>,
    ) {
        let at = pose.copied().unwrap_or_default();
        let model = Mat4::from_translation(at.position) * Mat4::from_rotation_y(at.heading);
        let centre = at.position + Vec3::Y * 0.9;
        let light = light_matrix(self.to_sun, centre, self.light_distance);
        let eye = self.camera.eye;
        let orthographic = if self.camera.orthographic { 1.0 } else { 0.0 };
        let uniforms = RoomUniforms {
            view_proj: self.camera.view_proj.to_cols_array_2d(),
            inverse_view_proj: self.camera.view_proj.inverse().to_cols_array_2d(),
            model: model.to_cols_array_2d(),
            light: light.to_cols_array_2d(),
            to_sun: self.to_sun.extend(0.0).into(),
            eye: eye.extend(orthographic).into(),
            forward: self.camera.forward.extend(0.0).into(),
            shade: self.shade.extend(0.0).into(),
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let mesh = pose.map(|p| {
            let (vertices, indices) = figure::build(p.phase, p.stride);
            GpuMesh::from_buffers(device, &vertices, &indices)
        });
        let meshes: Vec<&GpuMesh> = mesh.iter().collect();
        let shadow = |model: Mat4| ShadowUniforms {
            light_view_proj: light.to_cols_array_2d(),
            model: model.to_cols_array_2d(),
        };
        self.figure_shadow
            .render(encoder, queue, &shadow(model), &meshes);
        self.room_shadow
            .render(encoder, queue, &shadow(Mat4::IDENTITY), &[&self.blockout]);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Room Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.color_view,
                resolve_target: Some(&self.picture_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.backdrop);
        pass.draw(0..3, 0..1);
        if let Some(mesh) = &mesh {
            pass.set_pipeline(&self.figure);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    /// Draw one frame and return it as sRGB RGBA rows, top row first.
    pub fn render_to_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pose: Option<&FigurePose>,
    ) -> Vec<u8> {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.render(device, queue, &mut encoder, pose);
        read_pixels(device, queue, encoder, &self.picture)
    }
}

/// Finish `encoder` and read back a texture with four bytes per pixel.
fn read_pixels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    texture: &wgpu::Texture,
) -> Vec<u8> {
    let (width, height) = (texture.width(), texture.height());
    let row = (width * 4) as usize;
    let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Room Readback"),
        size: (padded * height as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded as u32),
                rows_per_image: None,
            },
        },
        extent(width, height),
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| {
        result.expect("Failed to read the picture back from the GPU");
    });
    device.poll(wgpu::Maintain::Wait);
    let mapped = slice.get_mapped_range();
    mapped
        .chunks_exact(padded)
        .flat_map(|line| &line[..row])
        .copied()
        .collect()
}

fn extent(width: u32, height: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

fn data_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
    data: &[u8],
) -> wgpu::TextureView {
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("Room Data"),
            size: extent(width, height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        data,
    );
    texture.create_view(&Default::default())
}

/// Shows a picture in a window, as large as fits without changing its shape.
pub struct PresentPass {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    picture: (u32, u32),
}

impl PresentPass {
    pub fn new(device: &wgpu::Device, room: &RoomRenderer, surface: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Present Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/present.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Present Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(surface.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Present Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&room.picture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        PresentPass {
            pipeline,
            bind_group,
            picture: (room.width, room.height),
        }
    }

    pub fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        window: (u32, u32),
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Present Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        let (x, y, w, h) = fit(self.picture, window);
        pass.set_viewport(x, y, w, h, 0.0, 1.0);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// The largest centred rectangle of the picture's shape inside the window.
fn fit(picture: (u32, u32), window: (u32, u32)) -> (f32, f32, f32, f32) {
    let (pw, ph) = (picture.0 as f32, picture.1 as f32);
    let (ww, wh) = (window.0 as f32, window.1 as f32);
    let scale = (ww / pw).min(wh / ph);
    let (w, h) = ((pw * scale).min(ww), (ph * scale).min(wh));
    ((ww - w) / 2.0, (wh - h) / 2.0, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use octo_asset::room::RoomCamera;
    use octo_core::{FaceVertex, Model};

    const SIZE: u32 = 128;
    const PAINT: [u8; 4] = [200, 120, 80, 255];

    /// Looks along -Z at a 4 x 4 m view of a wall 3 m behind the origin.
    /// With `slab`, the right half is hidden by something 2 m in front of it.
    fn room(slab: bool, in_sun: bool) -> Room {
        let eye = Vec3::new(0.0, 1.0, 10.0);
        let (near, far) = (1.0, 21.0);
        let camera = RoomCamera {
            view_proj: Mat4::orthographic_rh(-2.0, 2.0, -2.0, 2.0, near, far)
                * Mat4::look_at_rh(eye, Vec3::Y, Vec3::Y),
            eye,
            right: Vec3::X,
            forward: Vec3::NEG_Z,
            orthographic: true,
            near,
            far,
        };
        let pixels = (SIZE * SIZE) as usize;
        let depth = |i: usize| {
            let right_half = i as u32 % SIZE >= SIZE / 2;
            camera.ndc_depth(if slab && right_half { 8.0 } else { 13.0 })
        };
        Room {
            width: SIZE,
            height: SIZE,
            painting: PAINT.repeat(pixels),
            depth: (0..pixels).map(depth).collect(),
            shadowed: [60, 30, 90, if in_sun { 255 } else { 0 }].repeat(pixels),
            shadow_tint: Vec3::new(0.25, 0.25, 1.0),
            camera,
            to_sun: Vec3::new(0.3, 0.1, 1.0).normalize(),
            blockout: Model {
                vertices: vec![Vec3::splat(-3.0), Vec3::splat(3.0)],
                texcoords: vec![],
                normals: vec![],
                faces: vec![],
            },
        }
    }

    /// Pixels that differ from the painting by more than rounding.
    fn changed(room: &Room, pose: Option<&FigurePose>) -> Option<Vec<(u32, u32, [u8; 3])>> {
        let Some((device, queue)) = pollster::block_on(octo_gpu::headless()) else {
            eprintln!("no GPU here: skipping");
            return None;
        };
        let pixels =
            RoomRenderer::new(&device, &queue, room).render_to_pixels(&device, &queue, pose);
        let differs = |p: &[u8]| (0..3).any(|k| p[k].abs_diff(PAINT[k]) > 1);
        let at = |(i, p): (usize, &[u8])| (i as u32 % SIZE, i as u32 / SIZE, [p[0], p[1], p[2]]);
        Some(
            pixels
                .chunks_exact(4)
                .enumerate()
                .filter(|(_, p)| differs(p))
                .map(at)
                .collect(),
        )
    }

    #[test]
    fn an_empty_room_is_exactly_the_painting() {
        if let Some(diff) = changed(&room(true, true), None) {
            assert!(diff.is_empty(), "{} pixels changed", diff.len());
        }
    }

    #[test]
    fn painted_objects_in_front_hide_the_figure() {
        let pose = FigurePose::default();
        let Some(open) = changed(&room(false, false), Some(&pose)) else {
            return;
        };
        let hidden = changed(&room(true, false), Some(&pose)).unwrap();
        let half = SIZE / 2;
        assert!(open.iter().any(|p| p.0 >= half), "no right half to hide");
        assert!(hidden.iter().all(|p| p.0 < half), "shows through the slab");
        let left = |set: &[(u32, u32, [u8; 3])]| set.iter().filter(|p| p.0 < half).count();
        assert_eq!(left(&open), left(&hidden));
        assert!(left(&hidden) > 200);
    }

    #[test]
    fn the_figure_shades_only_paint_that_is_in_the_sun() {
        let pose = FigurePose::default();
        let Some(sunny) = changed(&room(false, true), Some(&pose)) else {
            return;
        };
        let shaded = changed(&room(false, false), Some(&pose)).unwrap();
        // The sun is to the right, so the shadow lands 0.9 m to the left of
        // the figure and 0.3 m lower: x = -0.9, y = 0.7 at chest height.
        let pixel = |x: f32, y: f32| {
            let scale = SIZE as f32 / 4.0;
            (((x + 2.0) * scale) as u32, ((3.0 - y) * scale) as u32)
        };
        let (x, y) = pixel(-0.9, 0.9);
        let find =
            |set: &[(u32, u32, [u8; 3])]| set.iter().find(|p| (p.0, p.1) == (x, y)).map(|p| p.2);
        let shadow = find(&sunny).expect("no shadow on the wall");
        let off = [60, 30, 90]
            .iter()
            .zip(shadow)
            .any(|(a, b)| b.abs_diff(*a) > 1);
        assert!(!off, "shadow colour {shadow:?}");
        assert_eq!(find(&shaded), None, "darkened paint that has no sun");
    }

    #[test]
    fn a_single_sided_wall_shades_the_figure_from_both_sides() {
        let brightness = |corners: &[usize]| {
            let mut room = room(false, false);
            // A 6 x 6 m wall 2 m in front of the figure, towards the sun.
            room.blockout.vertices = [(-3.0, -2.0), (3.0, -2.0), (3.0, 4.0), (-3.0, 4.0)]
                .map(|(x, y)| Vec3::new(x, y, 2.0))
                .to_vec();
            let at = |&v: &usize| FaceVertex {
                v,
                vt: None,
                vn: None,
            };
            room.blockout.faces = corners
                .chunks_exact(3)
                .map(|t| [at(&t[0]), at(&t[1]), at(&t[2])])
                .collect();
            let figure = changed(&room, Some(&FigurePose::default()))?;
            let sum: u32 = figure.iter().flat_map(|p| p.2).map(u32::from).sum();
            Some(sum as f32 / figure.len() as f32)
        };
        let Some(open) = brightness(&[]) else {
            return;
        };
        let front = brightness(&[0, 1, 2, 0, 2, 3]).unwrap();
        let back = brightness(&[0, 2, 1, 0, 3, 2]).unwrap();
        assert!(front < 0.8 * open, "facing the sun: {front} of {open}");
        assert!(back < 0.8 * open, "facing the figure: {back} of {open}");
    }

    #[test]
    fn the_window_shows_the_picture_between_black_bars() {
        let Some((device, queue)) = pollster::block_on(octo_gpu::headless()) else {
            return;
        };
        let mut room = room(false, true);
        // Mark the top left quarter, to catch a flipped picture.
        for i in 0..(SIZE * SIZE) as usize {
            if i as u32 % SIZE < SIZE / 2 && i as u32 / SIZE < SIZE / 2 {
                room.painting[i * 4..i * 4 + 3].copy_from_slice(&[10, 200, 30]);
            }
        }
        let renderer = RoomRenderer::new(&device, &queue, &room);
        let window = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent(3 * SIZE, 2 * SIZE),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let present = PresentPass::new(&device, &renderer, COLOR_FORMAT);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(&device, &queue, &mut encoder, None);
        let view = window.create_view(&Default::default());
        present.render(&mut encoder, &view, (3 * SIZE, 2 * SIZE));
        let pixels = read_pixels(&device, &queue, encoder, &window);
        let at = |x: u32, y: u32| {
            let i = ((y * 3 * SIZE + x) * 4) as usize;
            [pixels[i], pixels[i + 1], pixels[i + 2]]
        };
        let near = |a: [u8; 3], b: [u8; 3]| (0..3).all(|k| a[k].abs_diff(b[k]) <= 1);
        let paint = [PAINT[0], PAINT[1], PAINT[2]];
        assert_eq!(at(SIZE / 2 - 2, SIZE), [0, 0, 0], "left bar");
        assert_eq!(at(5 * SIZE / 2 + 2, SIZE), [0, 0, 0], "right bar");
        assert!(near(at(SIZE / 2 + 4, 4), [10, 200, 30]), "top left");
        assert!(near(at(5 * SIZE / 2 - 4, 4), paint), "top right");
        assert!(near(at(SIZE / 2 + 4, 2 * SIZE - 4), paint), "bottom left");
    }

    #[test]
    fn the_picture_keeps_its_shape_in_any_window() {
        assert_eq!(fit((1920, 1080), (1920, 1080)), (0.0, 0.0, 1920.0, 1080.0));
        assert_eq!(fit((1920, 1080), (960, 1000)), (0.0, 230.0, 960.0, 540.0));
        assert_eq!(
            fit((1920, 1080), (3000, 1080)),
            (540.0, 0.0, 1920.0, 1080.0)
        );
    }
}
