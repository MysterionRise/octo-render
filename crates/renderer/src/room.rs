//! Draws a painted room with one 3D figure in it.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use octo_asset::room::{Air, Falling, LightLayer, Room, Space, MAX_LAMPS, MAX_LAYERS, MAX_WEATHER};
use octo_gpu::GpuTexture;
use wgpu::util::DeviceExt;

use crate::figure::{self, Mark};
use crate::framebuffer::Framebuffer;
use crate::look::{Look, LookUniforms, PLAIN};
use crate::mesh::{GpuMesh, Vertex};
use crate::shadow::{ShadowPass, ShadowUniforms};

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const SAMPLES: u32 = 4;

/// Half the width of the area around the figure that the shadow maps cover, in
/// metres. Only what lies between the figure and the sun matters.
const FIGURE_REACH: f32 = 1.3;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct LampUniforms {
    at: [f32; 4],
    strength: [f32; 4],
}

/// The weather, and dust.
const MAX_FALLS: usize = MAX_WEATHER + 1;
/// The most specks in one place, as in the shader.
const PER_FALL: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct FallUniforms {
    low: [f32; 4],
    high: [f32; 4],
}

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
    feet: [f32; 4],
    ambient: [f32; 4],
    sun_light: [f32; 4],
    counts: [u32; 4],
    weights: [[f32; 4]; MAX_LAYERS],
    lamps: [LampUniforms; MAX_LAMPS],
    whole_light: [[f32; 4]; 4],
    air_low: [f32; 4],
    air_high: [f32; 4],
    mark: [f32; 4],
    falls: [FallUniforms; MAX_FALLS],
}

/// Specks that fall or float in a part of the room.
struct Fall {
    /// What falls; dust if it is none of the weather.
    falling: Option<Falling>,
    space: Space,
    count: u32,
}

impl Fall {
    fn new(falling: Option<Falling>, space: Space) -> Self {
        let size = space.high - space.low;
        // Specks per cubic metre.
        let density = match falling {
            Some(Falling::Rain) => 25.0,
            Some(Falling::Snow) => 9.0,
            Some(Falling::Drip) => 0.0,
            None => 25.0,
        };
        let count = match falling {
            Some(Falling::Drip) => 2, // the drop and its ring
            _ => ((size.x * size.y * size.z * density) as u32).min(PER_FALL),
        };
        Fall {
            falling,
            space,
            count,
        }
    }

    fn amount(&self, air: &Air) -> f32 {
        match self.falling {
            Some(Falling::Rain | Falling::Drip) => air.rain,
            Some(Falling::Snow) => air.snow,
            None => air.dust,
        }
    }

    /// The number that the shader knows it by.
    fn code(&self) -> f32 {
        match self.falling {
            Some(Falling::Rain) => 0.0,
            Some(Falling::Snow) => 1.0,
            Some(Falling::Drip) => 2.0,
            None => 3.0,
        }
    }
}

pub use crate::figure::FigurePose;

/// What to draw in one frame.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    pub pose: Option<&'a FigurePose>,
    /// How the figure is painted.
    pub look: &'a Look,
    /// How strong each light layer is; missing ones are 1.
    pub weights: &'a [Vec3],
    /// 1 shows the room and 0 is black, for going from room to room.
    pub fade: f32,
    /// Haze, dust and weather. They need light layers to be lit by.
    pub air: Air,
    /// Moves what is in the air, in seconds.
    pub time: f32,
    /// A mark on the floor where the figure is going, as x and z, and how
    /// strong it is, from 0 to 1.
    pub mark: (Vec2, f32),
}

impl Default for Frame<'_> {
    fn default() -> Self {
        Frame {
            pose: None,
            look: &PLAIN,
            weights: &[],
            fade: 1.0,
            air: Air::default(),
            time: 0.0,
            mark: (Vec2::ZERO, 0.0),
        }
    }
}

pub struct RoomRenderer {
    pub width: u32,
    pub height: u32,
    /// The finished picture, the same size as the painting.
    pub picture: wgpu::Texture,
    pub picture_view: wgpu::TextureView,
    painting: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    backdrop: wgpu::RenderPipeline,
    figure: wgpu::RenderPipeline,
    outline: wgpu::RenderPipeline,
    specks: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    look: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    // One shadow map each, because a figure must shade the painting without
    // the room's own shadows, which are already painted in.
    figure_shadow: ShadowPass,
    room_shadow: ShadowPass,
    whole_light: Mat4,
    inside: Option<Space>,
    falls: Vec<Fall>,
    blockout: GpuMesh,
    camera: octo_asset::room::RoomCamera,
    to_sun: Vec3,
    light_distance: f32,
    shade: Vec3,
    /// The light layers, without their pictures.
    layers: Vec<LightLayer>,
    triangles: Vec<[Vec3; 3]>,
}

/// World to clip space for the sun, covering `reach` metres around `centre`.
fn light_matrix(to_sun: Vec3, centre: Vec3, reach: f32, distance: f32) -> Mat4 {
    let up = if to_sun.y.abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let view = Mat4::look_at_rh(centre + to_sun * distance, centre, up);
    let r = reach;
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

        // The sun and the room never move, so one shadow map of all of it is
        // enough for the light in the air.
        let whole_shadow = ShadowPass::new(device, None);
        let reach = ((high - low).length() / 2.0).max(1.0);
        let whole_light = if room.blockout.vertices.is_empty() {
            Mat4::IDENTITY
        } else {
            light_matrix(room.to_sun, (low + high) / 2.0, reach, light_distance)
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        let matrices = ShadowUniforms {
            light_view_proj: whole_light.to_cols_array_2d(),
            model: Mat4::IDENTITY.to_cols_array_2d(),
        };
        whole_shadow.render(&mut encoder, queue, &matrices, &[&blockout]);
        queue.submit([encoder.finish()]);

        let mut falls: Vec<Fall> = room
            .weather
            .iter()
            .map(|w| Fall::new(Some(w.falling), w.space))
            .collect();
        falls.extend(room.inside.map(|space| Fall::new(None, space)));

        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Room Uniforms"),
            size: std::mem::size_of::<RoomUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let look = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Look Uniforms"),
            size: std::mem::size_of::<LookUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let buffer = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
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
                buffer(0),
                buffer(9),
                // The outline of the figure asks for its size, to be some pixels
                // wide.
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ..texture(1, float)
                },
                texture(2, float),
                texture(3, float),
                // The specks of dust look up in the vertex shader whether they
                // are in the sun.
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ..texture(4, wgpu::TextureSampleType::Depth)
                },
                texture(5, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ..texture(8, wgpu::TextureSampleType::Depth)
                },
                texture(10, wgpu::TextureSampleType::Uint),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let light_layers = layer_texture(device, queue, (width, height), &room.layers);
        // Without surfaces, a stroke of light may lie anywhere.
        let (size, surfaces): (_, &[u8]) = match room.surfaces.as_slice() {
            [] => ((1, 1), &[0; 4]),
            data => ((width, height), data),
        };
        let format = wgpu::TextureFormat::Rgba8Uint;
        let surfaces = data_texture(device, queue, size, format, surfaces);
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
        entries.push(wgpu::BindGroupEntry {
            binding: 9,
            resource: look.as_entire_binding(),
        });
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
        entries.push(wgpu::BindGroupEntry {
            binding: 8,
            resource: wgpu::BindingResource::TextureView(&whole_shadow.depth_view),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 7,
            resource: wgpu::BindingResource::TextureView(&light_layers),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 10,
            resource: wgpu::BindingResource::TextureView(&surfaces),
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
        // What is blended over the picture does not hide anything behind it.
        let pipeline = |label, vertex, fragment, buffers: &[_], cull_mode, depth_compare, blend| {
            let strip = blend == Some(wgpu::BlendState::ALPHA_BLENDING);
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
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: if strip {
                        wgpu::PrimitiveTopology::TriangleStrip
                    } else {
                        wgpu::PrimitiveTopology::TriangleList
                    },
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Framebuffer::DEPTH_FORMAT,
                    depth_write_enabled: blend.is_none(),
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
            None,
        );
        let figure = pipeline(
            "Room Figure",
            "vs_figure",
            "fs_figure",
            &[Vertex::layout(), Mark::layout()],
            Some(wgpu::Face::Back),
            wgpu::CompareFunction::Less,
            None,
        );
        // The far side of a figure that is a little thicker shows all around it.
        let outline = pipeline(
            "Room Figure Outline",
            "vs_outline",
            "fs_outline",
            &[Vertex::layout(), Mark::layout()],
            Some(wgpu::Face::Front),
            wgpu::CompareFunction::Less,
            None,
        );
        let specks = pipeline(
            "Room Specks",
            "vs_speck",
            "fs_speck",
            &[],
            None,
            wgpu::CompareFunction::Less,
            Some(wgpu::BlendState::ALPHA_BLENDING),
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
            painting: painting.texture,
            color_view,
            depth_view,
            backdrop,
            figure,
            outline,
            specks,
            uniforms,
            look,
            bind_group,
            figure_shadow,
            room_shadow,
            whole_light,
            inside: room.inside,
            falls,
            blockout,
            camera: room.camera,
            to_sun: room.to_sun,
            light_distance,
            // Paint shadows are close to black in some channels. Keep some of
            // their colour, but leave the figure readable.
            shade: room.shadow_tint.min(Vec3::splat(0.6)) * 0.5 + 0.12,
            layers: room
                .layers
                .iter()
                .map(|layer| LightLayer {
                    pixels: Vec::new(),
                    ..layer.clone()
                })
                .collect(),
            triangles: room
                .blockout
                .faces
                .iter()
                .map(|f| f.map(|v| room.blockout.vertices[v.v]))
                .collect(),
        }
    }

    /// How much of the figure a lamp reaches past the room's walls and
    /// furniture, from 0 to 1.
    fn lamp_reaches(&self, feet: Vec3, lamp: Vec3) -> f32 {
        let across = (lamp - feet).cross(Vec3::Y).normalize_or_zero() * 0.2;
        let points = [0.35, 0.95, 1.55].map(|up| feet + Vec3::Y * up);
        let points = points.iter().flat_map(|&p| [p - across, p, p + across]);
        let open = points.filter(|&p| {
            // Stop short of the lamp, which hangs in a shade or on a pole.
            let ray = lamp - p;
            let ray = ray * (1.0 - 0.2 / ray.length().max(0.2));
            !self.triangles.iter().any(|t| crosses(p, ray, t))
        });
        open.count() as f32 / 9.0
    }

    /// Show another evenly lit painting of the same room, given like
    /// `Room::painting`.
    pub fn repaint(&self, queue: &wgpu::Queue, painting: &[u8]) {
        queue.write_texture(
            self.painting.as_image_copy(),
            painting,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: None,
            },
            self.painting.size(),
        );
    }

    /// Draw one frame into `picture`. A default frame is the painting, under
    /// all of the room's light layers.
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame,
    ) {
        let Frame { pose, weights, .. } = *frame;
        let at = pose.copied().unwrap_or_default();
        let model = Mat4::from_translation(at.position) * Mat4::from_rotation_y(at.heading);
        let centre = at.position + Vec3::Y * 0.9;
        let light = light_matrix(self.to_sun, centre, FIGURE_REACH, self.light_distance);
        let eye = self.camera.eye;
        let orthographic = if self.camera.orthographic { 1.0 } else { 0.0 };
        let mut layer_weights = [[0.0; 4]; MAX_LAYERS];
        let mut lamps = [LampUniforms::default(); MAX_LAMPS];
        let (mut lamp_count, mut sun_layer) = (0, u32::MAX);
        let (mut ambient, mut sun_light) = (Vec3::ZERO, Vec3::ZERO);
        for (i, layer) in self.layers.iter().enumerate() {
            let weight = weights.get(i).copied().unwrap_or(Vec3::ONE);
            layer_weights[i] = (weight * layer.peak / 65535.0).extend(0.0).into();
            // The average includes what falls on surfaces directly from a lamp,
            // which the figure gets from the lamp itself.
            let share = if layer.lamps.is_empty() { 1.0 } else { 0.5 };
            ambient += layer.mean * weight * share;
            if let Some(sun) = layer.sun {
                sun_layer = i as u32;
                sun_light = sun * weight;
            }
            for lamp in &layer.lamps {
                let seen = pose.map_or(0.0, |p| self.lamp_reaches(p.position, lamp.at));
                lamps[lamp_count] = LampUniforms {
                    at: lamp.at.extend(i as f32).into(),
                    strength: (lamp.strength * weight).extend(seen).into(),
                };
                lamp_count += 1;
            }
        }
        let present = if pose.is_some() { 1.0 } else { 0.0 };
        let lit = !self.layers.is_empty();
        let space = self.inside.filter(|_| lit).unwrap_or(Space {
            low: Vec3::ZERO,
            high: Vec3::ZERO,
        });
        let mut falls = [FallUniforms::default(); MAX_FALLS];
        for (slot, fall) in falls.iter_mut().zip(&self.falls) {
            *slot = FallUniforms {
                low: fall.space.low.extend(fall.code()).into(),
                high: fall.space.high.extend(fall.amount(&frame.air)).into(),
            };
        }
        let uniforms = RoomUniforms {
            view_proj: self.camera.view_proj.to_cols_array_2d(),
            inverse_view_proj: self.camera.view_proj.inverse().to_cols_array_2d(),
            model: model.to_cols_array_2d(),
            light: light.to_cols_array_2d(),
            to_sun: self.to_sun.extend(0.0).into(),
            eye: eye.extend(orthographic).into(),
            forward: self.camera.forward.extend(0.0).into(),
            shade: self.shade.extend(frame.fade).into(),
            feet: at.position.extend(present).into(),
            ambient: ambient.extend(0.0).into(),
            sun_light: sun_light.extend(0.0).into(),
            counts: [self.layers.len() as u32, lamp_count as u32, sun_layer, 0],
            weights: layer_weights,
            lamps,
            whole_light: self.whole_light.to_cols_array_2d(),
            air_low: space.low.extend(frame.air.haze).into(),
            air_high: space.high.extend(frame.time).into(),
            mark: [frame.mark.0.x, frame.mark.0.y, frame.mark.1, frame.air.fog],
            falls,
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let look = LookUniforms::from(frame.look);
        queue.write_buffer(&self.look, 0, bytemuck::bytes_of(&look));

        let body = pose.map(|p| figure::build(p, &frame.look.shape));
        let mesh = body
            .as_ref()
            .map(|b| GpuMesh::from_buffers(device, &b.vertices, &b.indices));
        let extra = |label, contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let marks = body.as_ref().map(|b| {
            let contents = bytemuck::cast_slice(&b.marks);
            extra("Figure Marks", contents, wgpu::BufferUsages::VERTEX)
        });
        let outlined = body.as_ref().filter(|_| frame.look.outline > 0.0).map(|b| {
            let contents = bytemuck::cast_slice(&b.outlined);
            let buffer = extra("Figure Outline", contents, wgpu::BufferUsages::INDEX);
            (buffer, b.outlined.len() as u32)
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
        if let (Some(mesh), Some(marks)) = (&mesh, &marks) {
            pass.set_pipeline(&self.figure);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, marks.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            if let Some((indices, count)) = &outlined {
                pass.set_pipeline(&self.outline);
                pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..*count, 0, 0..1);
            }
        }
        pass.set_pipeline(&self.specks);
        for (first, fall) in (0..).step_by(PER_FALL as usize).zip(&self.falls) {
            if lit && fall.count > 0 && fall.amount(&frame.air) > 0.0 {
                pass.draw(0..4, first..first + fall.count);
            }
        }
    }

    /// Draw one frame and return it as sRGB RGBA rows, top row first.
    pub fn render_to_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &Frame,
    ) -> Vec<u8> {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.render(device, queue, &mut encoder, frame);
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

/// Whether the line from `start` along `ray` meets a triangle, from any side.
fn crosses(start: Vec3, ray: Vec3, [a, b, c]: &[Vec3; 3]) -> bool {
    let (ab, ac) = (*b - *a, *c - *a);
    let p = ray.cross(ac);
    let det = ab.dot(p);
    if det.abs() < 1e-9 {
        return false;
    }
    let from = start - *a;
    let q = from.cross(ab);
    let (v, w, t) = (from.dot(p) / det, ray.dot(q) / det, ac.dot(q) / det);
    v >= 0.0 && w >= 0.0 && v + w <= 1.0 && (0.0..=1.0).contains(&t)
}

/// The pictures of all light layers in one texture; a single empty one for a
/// room whose light is painted in.
fn layer_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: (u32, u32),
    layers: &[LightLayer],
) -> wgpu::TextureView {
    let (width, height) = if layers.is_empty() { (1, 1) } else { size };
    let mut data: Vec<u16> = layers.iter().flat_map(|l| &l.pixels).copied().collect();
    if layers.is_empty() {
        data = vec![0; 4];
    }
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("Light Layers"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layers.len().max(1) as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&data),
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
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

    /// The pixel of the picture at `position` in the window. Next to the
    /// picture, that is outside it.
    pub fn pixel(&self, position: Vec2, window: (u32, u32)) -> Vec2 {
        let (x, y, w, h) = fit(self.picture, window);
        let size = Vec2::new(self.picture.0 as f32, self.picture.1 as f32);
        (position - Vec2::new(x, y)) / Vec2::new(w, h) * size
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
    use crate::look::Strokes;
    use octo_asset::room::RoomCamera;
    use octo_core::{FaceVertex, Model};

    const SIZE: u32 = 128;
    const PAINT: [u8; 4] = [200, 120, 80, 255];

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let gpu = pollster::block_on(octo_gpu::headless());
        if gpu.is_none() {
            eprintln!("no GPU here: skipping");
        }
        gpu
    }

    /// Needs no GPU, unlike the tests that draw.
    #[test]
    fn the_shaders_are_valid() {
        use wgpu::naga::{front::wgsl, valid};
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../shaders");
        let mut count = 0;
        for file in std::fs::read_dir(folder).unwrap() {
            let path = file.unwrap().path();
            let text = std::fs::read_to_string(&path).unwrap();
            let module = wgsl::parse_str(&text)
                .unwrap_or_else(|e| panic!("{}: {}", path.display(), e.emit_to_string(&text)));
            let (flags, extras) = (valid::ValidationFlags::all(), valid::Capabilities::empty());
            if let Err(e) = valid::Validator::new(flags, extras).validate(&module) {
                panic!("{}: {}", path.display(), e.emit_to_string(&text));
            }
            count += 1;
        }
        assert!(count >= 5, "only {count} shaders");
    }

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
            layers: vec![],
            moods: vec![],
            title: String::new(),
            doors: vec![],
            inside: None,
            weather: vec![],
            surfaces: vec![],
        }
    }

    /// Pixels that differ from the painting by more than rounding.
    fn changed(room: &Room, pose: Option<&FigurePose>) -> Option<Vec<(u32, u32, [u8; 3])>> {
        let (device, queue) = gpu()?;
        let pixels = RoomRenderer::new(&device, &queue, room).render_to_pixels(
            &device,
            &queue,
            &Frame {
                pose,
                ..Default::default()
            },
        );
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
    fn a_room_can_be_repainted() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let room = room(true, true);
        let renderer = RoomRenderer::new(&device, &queue, &room);
        let other: Vec<u8> = (0..SIZE * SIZE)
            .flat_map(|i| [(i % 200) as u8, 90, 160, 255])
            .collect();
        for painting in [&other, &room.painting] {
            renderer.repaint(&queue, painting);
            let shown = renderer.render_to_pixels(&device, &queue, &Frame::default());
            let far = |(a, b): (&u8, &u8)| a.abs_diff(*b) > 1;
            assert!(!shown.iter().zip(painting).any(far));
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

    /// The open room with one light layer that gives every pixel light 1.0.
    fn relit(lamp: Option<Vec3>, sun: Option<Vec3>) -> Room {
        let mut room = room(false, false);
        room.layers = vec![LightLayer {
            name: "light".into(),
            pixels: vec![65535; (SIZE * SIZE * 4) as usize],
            peak: 1.0,
            mean: Vec3::ONE,
            flicker: 0.0,
            sun,
            lamps: lamp
                .map(|at| octo_asset::room::Lamp {
                    at,
                    strength: Vec3::ONE,
                })
                .into_iter()
                .collect(),
        }];
        room
    }

    /// The room's picture under one weight, as brightness per pixel in 0..1.
    fn brightness(room: &Room, pose: Option<&FigurePose>, weight: f32) -> Option<Vec<f32>> {
        let (device, queue) = gpu()?;
        let renderer = RoomRenderer::new(&device, &queue, room);
        let frame = Frame {
            pose,
            weights: &[Vec3::splat(weight)],
            ..Default::default()
        };
        let pixels = renderer.render_to_pixels(&device, &queue, &frame);
        let sum = |p: &[u8]| (p[0] as f32 + p[1] as f32 + p[2] as f32) / 765.0;
        Some(pixels.chunks_exact(4).map(sum).collect())
    }

    #[test]
    fn light_layers_brighten_and_darken_the_painting() {
        let room = relit(None, None);
        let Some(dark) = brightness(&room, None, 0.0) else {
            return;
        };
        assert!(dark.iter().all(|&v| v == 0.0), "paint shows without light");
        let levels = [0.1, 0.5, 1.0, 3.0].map(|w| brightness(&room, None, w).unwrap()[0]);
        assert!(levels.windows(2).all(|w| w[0] < w[1]), "{levels:?}");
        assert!(levels[3] < 1.0, "strong light burns the paint out");
    }

    /// The figure in this look, `x` metres to the right of the middle.
    fn in_look(look: &Look, x: f32) -> Option<Vec<[u8; 3]>> {
        let (device, queue) = gpu()?;
        let renderer = RoomRenderer::new(&device, &queue, &relit(None, None));
        let pose = FigurePose {
            position: Vec3::X * x,
            ..FigurePose::default()
        };
        let frame = Frame {
            pose: Some(&pose),
            look,
            ..Default::default()
        };
        let pixels = renderer.render_to_pixels(&device, &queue, &frame);
        Some(pixels.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect())
    }

    /// The share of pixels that differ clearly.
    fn difference(a: &[[u8; 3]], b: &[[u8; 3]]) -> f32 {
        let far = |(p, q): &(&[u8; 3], &[u8; 3])| (0..3).any(|k| p[k].abs_diff(q[k]) > 12);
        a.iter().zip(b).filter(far).count() as f32 / a.len() as f32
    }

    #[test]
    fn every_look_paints_the_figure_differently() {
        let Some(plain) = in_look(&PLAIN, 0.0) else {
            return;
        };
        let mut seen = vec![("plain", plain)];
        for look in &crate::look::LOOKS {
            // The strokes of light on the room would differ without a figure.
            let figure_only = Look {
                light: PLAIN.light,
                ..*look
            };
            let picture = in_look(&figure_only, 0.0).unwrap();
            for (name, other) in &seen {
                let share = difference(&picture, other);
                assert!(share > 0.02, "{:?} is like {name}: {share}", look.styles);
            }
            seen.push((look.styles[0], picture));
        }
    }

    #[test]
    fn brush_marks_and_facets_move_with_the_figure() {
        // 16 pixels to the right in a picture of 4 m, away from the shadow
        // around the feet.
        let step = 16;
        let metres = step as f32 * 4.0 / SIZE as f32;
        for style in ["monet", "cubist", "cubist-bold", "matisse", "starry"] {
            // The strokes of light on the room stay where they are.
            let look = &Look {
                light: PLAIN.light,
                ..*Look::of(style)
            };
            let Some(here) = in_look(look, 0.0) else {
                return;
            };
            let there = in_look(look, metres).unwrap();
            let rows = here
                .chunks_exact(SIZE as usize)
                .zip(there.chunks_exact(SIZE as usize));
            let changed: f32 = rows
                .map(|(a, b)| difference(&a[..SIZE as usize - step], &b[step..]))
                .sum();
            assert!(changed / (SIZE as f32) < 0.002, "{style}: {changed}");
        }
    }

    const PAINTERS: [&str; 10] = [
        "monet",
        "turner",
        "cubist",
        "cubist-bold",
        "gauguin",
        "modigliani",
        "flowing-dabs",
        "matisse",
        "starry",
        "arles",
    ];

    /// The room without the figure, in this look.
    fn empty_in_look(room: &Room, look: &Look, air: Air, time: f32) -> Option<Vec<[u8; 3]>> {
        let (device, queue) = gpu()?;
        let frame = Frame {
            look,
            air,
            time,
            ..Default::default()
        };
        let pixels =
            RoomRenderer::new(&device, &queue, room).render_to_pixels(&device, &queue, &frame);
        Some(pixels.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect())
    }

    /// Two walls side by side, with light on the left one only.
    fn lit_and_dark() -> Room {
        let mut room = relit(None, None);
        let left = |i: usize| (i as u32 % SIZE) < SIZE / 2;
        for (i, light) in room.layers[0].pixels.chunks_exact_mut(4).enumerate() {
            light.fill(if left(i) { 65535 } else { 0 });
        }
        room.surfaces = (0..(SIZE * SIZE) as usize)
            .flat_map(|i| [if left(i) { 1 } else { 2 }, 1, 0, 0])
            .collect();
        room
    }

    #[test]
    fn strokes_of_light_end_where_their_surface_does() {
        let (walls, mut one_wall) = (lit_and_dark(), lit_and_dark());
        one_wall.surfaces.clear();
        let spilt = |room: &Room, style: &str| {
            let mut look = *Look::of(style);
            if let Strokes::Planes(size) = &mut look.light.strokes {
                // A whole plane does not fit in this small picture.
                *size = 24.0;
            }
            let picture = empty_in_look(room, &look, Air::default(), 0.0)?;
            let dark = picture.iter().enumerate().filter(|(i, _)| column(*i) > 0.0);
            Some(dark.filter(|(_, p)| p.iter().any(|&v| v > 2)).count())
        };
        for style in PAINTERS {
            let Some(over) = spilt(&walls, style) else {
                return;
            };
            assert_eq!(over, 0, "{style}: light on the dark wall");
            // On one wall the edge of the light is painted, not ruled.
            assert!(spilt(&one_wall, style).unwrap() > 20, "{style}: no strokes");
        }
    }

    #[test]
    fn only_water_moves() {
        let mut room = relit(None, None);
        let wet = |i: usize| i as u32 / SIZE >= SIZE / 2;
        room.surfaces = (0..(SIZE * SIZE) as usize)
            .flat_map(|i| [1, 1, u8::from(wet(i)), 0])
            .collect();
        for style in PAINTERS.into_iter().chain(["loose-oil"]) {
            let at = |time| empty_in_look(&room, Look::of(style), Air::default(), time);
            let Some(before) = at(1.0) else {
                return;
            };
            let after = at(4.0).unwrap();
            let moved = |water: bool| {
                let pairs = before.iter().zip(&after).enumerate();
                pairs
                    .filter(|(i, (a, b))| wet(*i) == water && a != b)
                    .count()
            };
            assert_eq!(moved(false), 0, "{style}: dry paint moves");
            assert_eq!(moved(true) > 100, style != "loose-oil", "{style}");
        }
    }

    #[test]
    fn each_painter_has_their_own_light_and_weather() {
        let mut lit = relit(Some(Vec3::new(0.8, 1.0, -2.0)), None);
        for (i, light) in lit.layers[0].pixels.chunks_exact_mut(4).enumerate() {
            light.fill((65535.0 * (column(i) + 2.0) / 4.0) as u16);
        }
        let stormy = |falling| {
            let mut room = relit(None, None);
            room.weather = vec![octo_asset::room::Weather {
                falling,
                space: Space {
                    low: Vec3::new(-2.0, -1.0, -2.0),
                    high: Vec3::new(2.0, 3.0, 0.0),
                },
            }];
            room
        };
        let (rainy, snowy) = (stormy(Falling::Rain), stormy(Falling::Snow));
        let rain = Air {
            rain: 1.0,
            ..Default::default()
        };
        let snow = Air {
            snow: 1.0,
            ..Default::default()
        };
        // Both Cubists break the light into planes, only of another size. Rain
        // and snow are seen in plain light, which is the same for all.
        for (what, room, air, least) in [
            ("light", &lit, Air::default(), 0.02),
            ("rain", &rainy, rain, 0.01),
            ("snow", &snowy, snow, 0.01),
        ] {
            let mut pictures = vec![];
            for style in PAINTERS.into_iter().chain(["loose-oil"]) {
                let look = Look::of(style);
                let light = if what == "light" { look } else { &PLAIN }.light;
                let look = Look { light, ..*look };
                let Some(picture) = empty_in_look(room, &look, air, 3.0) else {
                    return;
                };
                pictures.push((style, picture));
            }
            for (i, (a, first)) in pictures.iter().enumerate() {
                for (b, second) in &pictures[..i] {
                    let share = difference(first, second);
                    assert!(share > least, "{what} of {a} and {b}: {share}");
                }
            }
        }
    }

    #[test]
    fn a_mark_on_the_floor_shows_where_the_figure_goes() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        // The view from above of a floor at y = 0.
        let mut room = relit(None, None);
        let eye = Vec3::Y * 10.0;
        room.camera.view_proj = Mat4::orthographic_rh(-2.0, 2.0, -2.0, 2.0, 1.0, 21.0)
            * Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::NEG_Z);
        (room.camera.eye, room.camera.forward) = (eye, Vec3::NEG_Y);
        room.depth.fill(room.camera.ndc_depth(10.0));
        let renderer = RoomRenderer::new(&device, &queue, &room);
        // The figure stands in a corner, out of the way.
        let pose = FigurePose {
            position: Vec3::new(-1.5, 0.0, -1.5),
            ..FigurePose::default()
        };
        for style in PAINTERS.into_iter().chain(["loose-oil"]) {
            let picture = |strength: f32| -> Vec<[u8; 3]> {
                let frame = Frame {
                    pose: Some(&pose),
                    look: Look::of(style),
                    mark: (Vec2::new(1.0, 0.5), strength),
                    ..Default::default()
                };
                let pixels = renderer.render_to_pixels(&device, &queue, &frame);
                pixels.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect()
            };
            let (bare, marked) = (picture(0.0), picture(1.0));
            let mut count = 0;
            for (i, (a, b)) in bare.iter().zip(&marked).enumerate() {
                if (0..3).any(|k| a[k].abs_diff(b[k]) > 12) {
                    count += 1;
                    let z = ((i as u32 / SIZE) as f32 + 0.5) * 4.0 / SIZE as f32 - 2.0;
                    let off = Vec2::new(column(i), z).distance(Vec2::new(1.0, 0.5));
                    assert!(off < 0.3, "{style}: {off} m from the goal");
                }
            }
            assert!(count > 25, "{style}: only {count} pixels");
        }
    }

    #[test]
    fn a_painting_with_its_own_light_stays_as_it_is_in_every_look() {
        for style in PAINTERS {
            let (room, look) = (room(true, true), Look::of(style));
            let Some(picture) = empty_in_look(&room, look, Air::default(), 2.0) else {
                return;
            };
            let far = |p: &[u8; 3]| (0..3).any(|k| p[k].abs_diff(PAINT[k]) > 1);
            assert!(!picture.iter().any(far), "{style}");
        }
    }

    #[test]
    fn outlines_surround_the_figure_only_in_looks_that_have_them() {
        // How much of the picture the figure takes up.
        let size = |look: &Look| {
            let picture = in_look(look, 0.0)?;
            Some(difference(&picture, &vec![picture[0]; picture.len()]))
        };
        let look = Look::of("matisse");
        let Some(with) = size(look) else {
            return;
        };
        let without = size(&Look {
            outline: 0.0,
            ..*look
        })
        .unwrap();
        assert!(with > without + 0.01, "{with} against {without}");
    }

    #[test]
    fn mist_lets_the_painting_show_through_the_figure() {
        let look = Look::of("turner");
        let Some(misty) = in_look(look, 0.0) else {
            return;
        };
        let clear = in_look(&Look { mist: 0.0, ..*look }, 0.0).unwrap();
        // The corner is bare wall, and the middle column goes up the figure.
        let wall = misty[0].map(f32::from);
        let away = |picture: &[[u8; 3]]| -> f32 {
            let column = (40..90).map(|y| picture[y * SIZE as usize + SIZE as usize / 2]);
            column
                .map(|p| {
                    (0..3)
                        .map(|k| (f32::from(p[k]) - wall[k]).abs())
                        .sum::<f32>()
                })
                .sum()
        };
        let (misty, clear) = (away(&misty), away(&clear));
        assert!(misty < 0.8 * clear, "{misty} against {clear}");
    }

    #[test]
    fn the_figure_keeps_a_lamps_light_from_the_wall_behind_it() {
        // The lamp is 2 m in front of the figure's chest and 1 m to its right,
        // the wall 3 m behind it: the shadow falls 1.5 m to the left.
        let room = relit(Some(Vec3::new(1.0, 0.9, 2.0)), None);
        let Some(bare) = brightness(&room, None, 1.0) else {
            return;
        };
        let with = brightness(&room, Some(&FigurePose::default()), 1.0).unwrap();
        let at = |x: f32, y: f32| {
            let scale = SIZE as f32 / 4.0;
            (((3.0 - y) * scale) as u32 * SIZE + ((x + 2.0) * scale) as u32) as usize
        };
        let ratio = |x: f32, y: f32| with[at(x, y)] / bare[at(x, y)];
        assert!(ratio(-1.5, 0.9) < 0.75, "no shadow: {}", ratio(-1.5, 0.9));
        assert!(ratio(1.5, 0.9) > 0.98, "lit side: {}", ratio(1.5, 0.9));
    }

    #[test]
    fn walls_keep_a_lamps_light_from_the_figure() {
        let figure = |wall: bool| {
            let mut room = relit(Some(Vec3::new(0.0, 0.9, 4.0)), None);
            room.layers[0].mean = Vec3::splat(0.05);
            // A 6 x 6 m wall between the figure and the lamp.
            if wall {
                room.blockout.vertices = [(-3.0, -2.0), (3.0, -2.0), (3.0, 4.0), (-3.0, 4.0)]
                    .map(|(x, y)| Vec3::new(x, y, 2.0))
                    .to_vec();
                let at = |v| FaceVertex {
                    v,
                    vt: None,
                    vn: None,
                };
                room.blockout.faces = vec![[at(0), at(1), at(2)], [at(0), at(2), at(3)]];
            }
            let picture = brightness(&room, Some(&FigurePose::default()), 1.0)?;
            // The middle of the chest, 1.2 m up.
            Some(picture[((3.0 - 1.2) * 32.0) as usize * SIZE as usize + SIZE as usize / 2])
        };
        let Some(open) = figure(false) else {
            return;
        };
        let walled = figure(true).unwrap();
        assert!(
            walled < 0.8 * open,
            "{walled} behind a wall, {open} without"
        );
    }

    #[test]
    fn the_figure_shades_the_sun_layer() {
        let room = relit(None, Some(Vec3::ONE));
        let Some(bare) = brightness(&room, None, 1.0) else {
            return;
        };
        let with = brightness(&room, Some(&FigurePose::default()), 1.0).unwrap();
        // As in the_figure_shades_only_paint_that_is_in_the_sun.
        let i = ((3.0 - 0.9) * 32.0) as usize * SIZE as usize + ((2.0 - 0.9) * 32.0) as usize;
        assert!(with[i] < 0.6 * bare[i], "{} of {}", with[i], bare[i]);
    }

    /// The open room with a red light from everywhere, a green sun, and a blue
    /// lamp 1 m to the left and 2 m in front of the figure.
    fn three_lights() -> Room {
        let mut room = relit(Some(Vec3::new(-1.0, 0.9, 2.0)), Some(Vec3::ONE));
        let both = room.layers.remove(0);
        room.layers = [Vec3::X, Vec3::Y, Vec3::Z]
            .into_iter()
            .enumerate()
            .map(|(i, colour)| {
                let pixel = (colour * 65535.0).extend(65535.0).to_array();
                LightLayer {
                    pixels: pixel.map(|v| v as u16).repeat((SIZE * SIZE) as usize),
                    mean: colour * 0.2,
                    sun: both.sun.filter(|_| i == 1).map(|v| v * colour),
                    lamps: if i == 2 { both.lamps.clone() } else { vec![] },
                    ..both.clone()
                }
            })
            .collect();
        room
    }

    /// The light in each pixel of `room`, but for a common factor.
    fn light_in(room: &Room, frame: &Frame) -> Option<Vec<Vec3>> {
        let (device, queue) = gpu()?;
        let renderer = RoomRenderer::new(&device, &queue, room);
        let pixels = renderer.render_to_pixels(&device, &queue, frame);
        let linear = |v: u8| (v as f32 / 255.0).powf(2.2);
        let paint = Vec3::from_array([PAINT[0], PAINT[1], PAINT[2]].map(linear));
        let light = |p: &[u8]| Vec3::from_array([p[0], p[1], p[2]].map(linear)) / paint;
        Some(pixels.chunks_exact(4).map(light).collect())
    }

    fn pixel(x: f32, y: f32) -> usize {
        let scale = SIZE as f32 / 4.0;
        (((3.0 - y) * scale) as u32 * SIZE + ((x + 2.0) * scale) as u32) as usize
    }

    #[test]
    fn every_light_has_its_own_picture_and_strength() {
        let room = three_lights();
        for on in 0..8_u32 {
            let weights =
                [0, 1, 2].map(|i| Vec3::splat((on >> i & 1) as f32 * (0.05 + 0.05 * i as f32)));
            let frame = Frame {
                weights: &weights,
                ..Default::default()
            };
            let Some(light) = light_in(&room, &frame) else {
                return;
            };
            let light = light[pixel(0.5, 1.0)];
            let sum = light.element_sum().max(1e-6);
            let wanted = Vec3::new(weights[0].x, weights[1].y, weights[2].z);
            let wanted = wanted / wanted.element_sum().max(1e-6);
            let off = (light / sum - wanted).abs().max_element();
            assert!(off < 0.03, "{light} for {weights:?}");
        }
    }

    #[test]
    fn the_figure_keeps_each_light_from_its_own_places() {
        let room = three_lights();
        let pose = FigurePose::default();
        let frame = |pose| Frame {
            pose,
            weights: &[Vec3::ONE; 3],
            ..Default::default()
        };
        let Some(bare) = light_in(&room, &frame(None)) else {
            return;
        };
        let with = light_in(&room, &frame(Some(&pose))).unwrap();
        // What is left of the sun and the lamp, next to the light from
        // everywhere. The sun's shadow falls to the left, the lamp's to the
        // right.
        let left = |x: f32, y: f32| {
            let [with, bare] = [&with, &bare].map(|p| p[pixel(x, y)] / p[pixel(x, y)].x);
            with / bare
        };
        let (sun, lamp) = (left(-0.9, 0.9), left(1.5, 0.9));
        assert!(sun.y < 0.3 && sun.z > 0.9, "in the sun's shadow: {sun}");
        assert!(lamp.z < 0.6 && lamp.y > 0.9, "in the lamp's: {lamp}");
    }

    #[test]
    fn a_wall_keeps_the_sun_layer_from_the_figure() {
        let mut room = three_lights();
        let chest = |room: &Room| {
            let pose = FigurePose::default();
            let frame = Frame {
                pose: Some(&pose),
                weights: &[Vec3::ONE; 3],
                ..Default::default()
            };
            Some(light_in(room, &frame)?[pixel(0.02, 1.2)])
        };
        let Some(open) = chest(&room) else {
            return;
        };
        let wall = half_open().blockout;
        room.blockout = wall;
        for v in &mut room.blockout.vertices {
            v.x += 4.0; // now past the way to the sun
        }
        let shaded = chest(&room).unwrap();
        let share = (shaded.y / shaded.x) / (open.y / open.x);
        assert!(share < 0.8, "{shaded} behind a wall, {open} without");
    }

    #[test]
    fn a_dark_picture_hides_the_weather_too() {
        let mut room = relit(None, None);
        room.weather = vec![octo_asset::room::Weather {
            falling: Falling::Snow,
            space: Space {
                low: Vec3::new(-2.0, -1.0, -2.0),
                high: Vec3::new(2.0, 3.0, 0.0),
            },
        }];
        let pose = FigurePose::default();
        let average = |fade: f32| {
            let frame = Frame {
                pose: Some(&pose),
                fade,
                air: Air {
                    snow: 1.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let light = light_in(&room, &frame)?;
            Some(light.iter().map(|l| l.x).sum::<f32>() / light.len() as f32)
        };
        let Some(bright) = average(1.0) else {
            return;
        };
        let half = average(0.5).unwrap() / bright;
        assert!((0.45..0.55).contains(&half), "{half} of the light");
        assert_eq!(average(0.0), Some(0.0));
    }

    /// How much brighter each pixel is with something in the air, in 0..1.
    fn with_air(room: &Room, air: Air) -> Option<Vec<f32>> {
        with_air_at(room, air, 3.0, None)
    }

    fn with_air_at(
        room: &Room,
        air: Air,
        time: f32,
        pose: Option<&FigurePose>,
    ) -> Option<Vec<f32>> {
        let (device, queue) = gpu()?;
        let renderer = RoomRenderer::new(&device, &queue, room);
        let picture = |air: Air| {
            let frame = Frame {
                air,
                time,
                pose,
                ..Default::default()
            };
            renderer.render_to_pixels(&device, &queue, &frame)
        };
        let sum = |p: &[u8]| p[..3].iter().map(|&v| v as f32).sum::<f32>() / 765.0;
        let (bare, full) = (picture(Air::default()), picture(air));
        let pairs = bare.chunks_exact(4).zip(full.chunks_exact(4));
        Some(pairs.map(|(a, b)| sum(b) - sum(a)).collect())
    }

    fn column(i: usize) -> f32 {
        ((i as u32 % SIZE) as f32 + 0.5) * 4.0 / SIZE as f32 - 2.0
    }

    #[test]
    fn rain_and_snow_fall_only_where_they_should() {
        let air = Air {
            rain: 1.0,
            ..Default::default()
        };
        let mut room = relit(None, None);
        room.weather = vec![octo_asset::room::Weather {
            falling: Falling::Rain,
            space: Space {
                low: Vec3::new(-2.0, -1.0, -2.0),
                high: Vec3::new(-0.5, 3.0, 0.0),
            },
        }];
        let Some(rain) = with_air(&room, air) else {
            return;
        };
        let wet = |change: &[f32]| {
            let changed = change.iter().enumerate().filter(|(_, v)| v.abs() > 0.02);
            changed.map(|(i, _)| column(i)).collect::<Vec<_>>()
        };
        let drops = wet(&rain);
        assert!(drops.len() > 200, "{} pixels of rain", drops.len());
        // The wind blows it a little to the right.
        assert!(drops.iter().all(|&x| x < -0.1), "rain in the dry half");

        let snow = Air {
            snow: 1.0,
            ..Default::default()
        };
        assert!(wet(&with_air(&room, snow).unwrap()).is_empty(), "it snows");
        room.weather[0].falling = Falling::Snow;
        assert!(wet(&with_air(&room, snow).unwrap()).len() > 100);

        // Behind something painted, and where nothing is painted at all.
        for depth in [room.camera.ndc_depth(8.0), 1.0] {
            room.depth.fill(depth);
            assert!(wet(&with_air(&room, snow).unwrap()).is_empty(), "{depth}");
        }
    }

    #[test]
    fn no_painters_wind_blows_rain_or_snow_out_of_its_place() {
        // As in the lounge, where it rains just outside the wall.
        let space = Space {
            low: Vec3::new(-1.0, -1.0, -2.0),
            high: Vec3::new(0.0, 3.0, 0.0),
        };
        for (falling, air) in [(Falling::Rain, [1.0, 0.0]), (Falling::Snow, [0.0, 1.0])] {
            let mut room = relit(None, None);
            room.weather = vec![octo_asset::room::Weather { falling, space }];
            let [rain, snow] = air;
            for style in PAINTERS.into_iter().chain(["loose-oil"]) {
                let look = Look {
                    light: PLAIN.light,
                    ..*Look::of(style)
                };
                let picture = |rain, snow| {
                    let air = Air {
                        rain,
                        snow,
                        ..Default::default()
                    };
                    empty_in_look(&room, &look, air, 3.0)
                };
                let Some(dry) = picture(0.0, 0.0) else {
                    return;
                };
                let wet = picture(rain, snow).unwrap();
                let marks: Vec<f32> = dry
                    .iter()
                    .zip(&wet)
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(i, _)| column(i))
                    .collect();
                assert!(marks.len() > 50, "{style}: {} pixels", marks.len());
                // Half a mark may stick out.
                let outside = marks.iter().filter(|x| !(-1.13..0.13).contains(*x));
                let outside = outside.count();
                assert_eq!(outside, 0, "{falling:?} in {style}");
            }
        }
    }

    #[test]
    fn each_kind_of_weather_has_its_own_place() {
        let weather = |falling, low: [f32; 3], high: [f32; 3]| octo_asset::room::Weather {
            falling,
            space: Space {
                low: low.into(),
                high: high.into(),
            },
        };
        let mut room = relit(None, None);
        room.weather = vec![
            weather(Falling::Rain, [-2.0, -1.0, -2.0], [-0.8, 3.0, 0.0]),
            weather(Falling::Snow, [0.8, -1.0, -2.0], [2.0, 3.0, 0.0]),
            // In the middle of a column of pixels, since a drop is thinner than one.
            weather(Falling::Drip, [0.1094, 0.0, 0.0], [0.1094, 2.0, 0.0]),
        ];
        let (rain, snow) = (
            Air {
                rain: 1.0,
                ..Default::default()
            },
            Air {
                snow: 1.0,
                ..Default::default()
            },
        );
        let wet = |air: Air, time: f32| {
            let change = with_air_at(&room, air, time, None)?;
            let changed = change.iter().enumerate().filter(|(_, v)| v.abs() > 0.02);
            Some(changed.map(|(i, _)| column(i)).collect::<Vec<_>>())
        };
        let Some(flakes) = wet(snow, 3.0) else {
            return;
        };
        assert!(flakes.len() > 40, "{} pixels of snow", flakes.len());
        assert!(flakes.iter().all(|&x| x > 0.5), "it snows where it rains");
        // The drop falls for 0.64 seconds. This camera cannot see its ring.
        for (time, falling) in [(0.3, true), (0.55, true), (1.4, false)] {
            let drops = wet(rain, time).unwrap();
            let drip = drops.iter().filter(|x| (**x - 0.1).abs() < 0.3).count();
            assert_eq!(drip > 0, falling, "{drip} pixels of the drip at {time} s");
            assert!(drops.iter().all(|&x| x < 0.5), "it rains where it snows");
        }
    }

    #[test]
    fn fog_lies_on_the_ground_and_hides_what_is_far_away() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        // A slope that rises to the right, seen from above.
        let mut room = relit(None, None);
        room.inside = Some(Space {
            low: Vec3::new(-2.0, 0.0, -2.0),
            high: Vec3::new(2.0, 3.0, 2.0),
        });
        let eye = Vec3::Y * 10.0;
        room.camera.view_proj = Mat4::orthographic_rh(-2.0, 2.0, -2.0, 2.0, 1.0, 21.0)
            * Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::NEG_Z);
        (room.camera.eye, room.camera.forward) = (eye, Vec3::NEG_Y);
        let height = |i: usize| (column(i) + 2.0) * 0.75;
        for i in 0..room.depth.len() {
            // The upper quarter shows nothing at all.
            let empty = i < room.depth.len() / 4;
            room.depth[i] = if empty {
                1.0
            } else {
                room.camera.ndc_depth(10.0 - height(i))
            };
        }
        // The same room with a dark and with a light painting.
        let renderers = [60, 170].map(|grey| {
            room.painting = [grey, grey, grey, 255].repeat(room.depth.len());
            RoomRenderer::new(&device, &queue, &room)
        });
        for style in PAINTERS.into_iter().chain(["loose-oil"]) {
            let mut look = *Look::of(style);
            // The picture is small.
            match &mut look.light.strokes {
                Strokes::Planes(size) => *size = 9.0,
                Strokes::Dabs(length, width, _) => (*length, *width) = (8.0, 4.0),
                _ => {}
            }
            let pictures = |fog: f32| {
                let frame = Frame {
                    air: Air {
                        fog,
                        ..Default::default()
                    },
                    look: &look,
                    ..Default::default()
                };
                renderers
                    .each_ref()
                    .map(|r| r.render_to_pixels(&device, &queue, &frame))
            };
            let (clear, foggy) = (pictures(0.0), pictures(1.0));
            // How much of the painting still shows where `part` is true: what
            // is left of the difference between the two.
            let left = |part: &dyn Fn(usize) -> bool| {
                let sum = |[dark, light]: &[Vec<u8>; 2]| {
                    let pixels = (0..room.depth.len()).filter(|&i| part(i));
                    let off = |i: usize| light[i * 4].abs_diff(dark[i * 4]) as f32;
                    pixels.map(off).sum::<f32>()
                };
                sum(&foggy) / sum(&clear)
            };
            let seen = |i: usize| room.depth[i] < 1.0;
            let low = left(&|i| seen(i) && height(i) < 0.8);
            let high = left(&|i| seen(i) && height(i) > 2.2);
            println!("{style}: {low} below, {high} above");
            assert!(low < 0.85 * high, "{style}: {low} below, {high} above");
            assert!(high < 0.95, "{style}: {high} above");
            // And there is fog around the room, where there was nothing.
            let sum = |picture: &[u8]| {
                let pixels = (0..room.depth.len()).filter(|&i| !seen(i));
                pixels.map(|i| picture[i * 4] as f32).sum::<f32>()
            };
            let beyond = (sum(&foggy[0]) - sum(&clear[0])) / (room.depth.len() / 4) as f32;
            assert!(beyond > 1.0, "{style}: {beyond} around the room");
        }
    }

    #[test]
    fn a_lamp_glows_in_the_haze_of_its_own_room() {
        let haze = Air {
            haze: 1.0,
            ..Default::default()
        };
        let glow = |x: f32| {
            let mut room = relit(Some(Vec3::new(x, 1.0, 0.0)), None);
            room.inside = Some(Space {
                low: Vec3::new(-0.5, -1.0, -3.0),
                high: Vec3::new(2.0, 3.0, 2.8),
            });
            Some(with_air(&room, haze)?.into_iter().fold(0.0, f32::max))
        };
        let Some(inside) = glow(1.0) else {
            return;
        };
        assert!(inside > 0.02, "no glow: {inside}");
        assert!(glow(-1.0).unwrap() < 1e-3, "the lamp next door glows");
    }

    #[test]
    fn the_figure_stands_in_the_sunbeams() {
        let haze = Air {
            haze: 1.0,
            ..Default::default()
        };
        let room = half_open();
        let Some(empty) = with_air(&room, haze) else {
            return;
        };
        let with = with_air_at(&room, haze, 3.0, Some(&FigurePose::default())).unwrap();
        // Here the wall is in the sun, but not all of the air in front of it.
        let sum = |glow: &[f32]| {
            let rows = (0..10).map(|i| 0.7 + 0.05 * i as f32);
            rows.map(|y| glow[pixel(-0.45, y)]).sum::<f32>()
        };
        let share = sum(&with) / sum(&empty);
        assert!(share < 0.85, "{share} of the beam is left");
    }

    /// The sun shines in from behind the viewer, past a wall that covers the
    /// left half of the picture 2.9 m in front of the figure.
    fn half_open() -> Room {
        let mut room = relit(None, Some(Vec3::splat(4.0)));
        room.inside = Some(Space {
            low: Vec3::new(-2.0, -1.0, -3.0),
            high: Vec3::new(2.0, 3.0, 2.8),
        });
        room.blockout.vertices = [(-9.0, -5.0), (0.0, -5.0), (0.0, 9.0), (-9.0, 9.0)]
            .map(|(x, y)| Vec3::new(x, y, 2.9))
            .to_vec();
        let at = |v| FaceVertex {
            v,
            vt: None,
            vn: None,
        };
        room.blockout.faces = vec![[at(0), at(1), at(2)], [at(0), at(2), at(3)]];
        room
    }

    #[test]
    fn haze_shows_the_beam_that_comes_through_the_opening() {
        let air = Air {
            haze: 1.0,
            ..Default::default()
        };
        let mut room = half_open();
        let Some(glow) = with_air(&room, air) else {
            return;
        };
        // In a room that ends 1.5 m earlier, a quarter less of the way is hazy.
        room.inside.as_mut().unwrap().low.z = -1.5;
        let shorter = with_air(&room, air).unwrap();
        let sum = |glow: &[f32]| {
            (0..20)
                .map(|i| glow[pixel(1.5, 0.05 * i as f32)])
                .sum::<f32>()
        };
        let share = sum(&shorter) / sum(&glow);
        assert!((0.6..0.9).contains(&share), "haze outside: {share}");
        let near = |x: f32, y: f32| {
            let row = ((3.0 - y) * 32.0) as usize;
            let pixels = (0..SIZE as usize).map(|i| (row * SIZE as usize) + i);
            let close: Vec<f32> = pixels
                .filter(|&i| (column(i) - x).abs() < 0.15)
                .map(|i| glow[i])
                .collect();
            close.iter().sum::<f32>() / close.len() as f32
        };
        assert!(near(1.5, 1.0) > 0.03, "no beam: {}", near(1.5, 1.0));
        assert!(near(-1.9, 1.0).abs() < 0.004, "light behind the wall");
        // The sun is low; under the ceiling its light cannot come from above.
        assert!(near(1.5, 2.95) < 0.5 * near(1.5, 1.0), "no ceiling");
    }

    #[test]
    fn dust_shows_only_in_the_sun() {
        let air = Air {
            dust: 1.0,
            ..Default::default()
        };
        let Some(dust) = with_air(&half_open(), air) else {
            return;
        };
        let count = |lit: bool| {
            let there = |i: usize| {
                if lit {
                    column(i) > 0.5
                } else {
                    column(i) < -1.8
                }
            };
            let specks = dust.iter().enumerate();
            specks.filter(|&(i, v)| *v > 0.01 && there(i)).count()
        };
        assert!(count(true) > 30, "{} specks in the sun", count(true));
        assert_eq!(count(false), 0);
        // In a mood without the sun there is none to see, not even as dark dots.
        let mut night = half_open();
        for layer in &mut night.layers {
            if layer.sun.is_some() {
                layer.sun = Some(Vec3::ZERO);
            }
        }
        assert!(with_air(&night, air).unwrap().iter().all(|v| *v == 0.0));
    }

    #[test]
    fn the_window_shows_the_picture_between_black_bars() {
        let Some((device, queue)) = gpu() else {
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
        renderer.render(&device, &queue, &mut encoder, &Frame::default());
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
