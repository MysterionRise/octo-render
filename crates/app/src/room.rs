//! Room mode: walk a 3D figure around a painted room.

use std::collections::HashSet;
use std::f32::consts::{PI, TAU};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use glam::{Vec2, Vec3};
use octo_asset::room::{load_room, Room, RoomCamera};
use octo_gpu::GpuContext;
use octo_renderer::walk::WalkMap;
use octo_renderer::{figure, room::FigurePose};
use octo_renderer::{PresentPass, RoomRenderer};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

pub const USAGE: &str = "\
Usage:
  octo-app                      orbit the sample models
  octo-app --room DIR [options] walk a 3D figure around a painted room

Room options:
  --room DIR        folder written by tools/painted-room/export_passes.py
  --painting FILE   the painting (default: DIR/colour.png, the plain render)
  --at X,Y          where the figure starts, in Blender's metres
  --facing DEG      which way it faces, turning from Blender's +X towards +Y
  --shot FILE       save one PNG and exit, without opening a window
  --empty           leave the figure out of the --shot picture

Keys: WASD or the arrow keys walk, Esc quits.";

const HEIGHT: f32 = 1.75;
const SPEED: f32 = 1.4; // metres per second
const TURN: f32 = 10.0; // radians per second

#[derive(Debug, Default, PartialEq)]
pub struct Options {
    room: PathBuf,
    painting: Option<PathBuf>,
    at: Option<Vec2>,
    facing: Option<f32>,
    shot: Option<PathBuf>,
    empty: bool,
}

impl Options {
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut options = Options::default();
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| format!("{flag} needs a value (see --help)"))
            };
            let number = |text: &str| {
                text.trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("{flag}: '{text}' is not a number"))
            };
            match flag.as_str() {
                "--room" => options.room = value()?.into(),
                "--painting" => options.painting = Some(value()?.into()),
                "--at" => {
                    let text = value()?;
                    let (x, y) = text
                        .split_once(',')
                        .ok_or_else(|| format!("--at: '{text}' is not X,Y"))?;
                    // Blender's +Y is -Z here.
                    options.at = Some(Vec2::new(number(x)?, -number(y)?));
                }
                "--facing" => options.facing = Some(number(value()?)?.to_radians()),
                "--shot" => options.shot = Some(value()?.into()),
                "--empty" => options.empty = true,
                other => return Err(format!("unknown option '{other}' (see --help)")),
            }
        }
        if options.room.as_os_str().is_empty() {
            return Err("--room DIR is missing (see --help)".into());
        }
        if options.empty && options.shot.is_none() {
            return Err("--empty only works with --shot".into());
        }
        Ok(options)
    }
}

/// The figure's movement, separate from the window so it can be tested.
struct Walker {
    map: WalkMap,
    at: Vec2,
    heading: f32,
    phase: f32,
    stride: f32,
}

impl Walker {
    fn new(room: &Room, at: Option<Vec2>, facing: Option<f32>) -> Result<Self, String> {
        let map = WalkMap::new(&room.blockout, &room.camera, figure::HALF_WIDTH, HEIGHT);
        let wanted = at.unwrap_or(Vec2::ZERO);
        let start = map
            .nearest_free(wanted)
            .ok_or("there is no floor in this room where the figure fits")?;
        if at.is_some() && start != wanted {
            eprintln!(
                "note: the figure does not fit at {:.2},{:.2}; using {:.2},{:.2}",
                wanted.x, -wanted.y, start.x, -start.y
            );
        }
        // By default the figure faces the viewer.
        let back = -room.camera.forward;
        let heading = facing.map_or(back.x.atan2(back.z), |angle| angle + PI / 2.0);
        Ok(Walker {
            map,
            at: start,
            heading,
            phase: 0.0,
            stride: 0.0,
        })
    }

    /// Advance by `dt` seconds towards `direction`, a floor direction or zero.
    /// Returns whether anything on screen changes.
    fn update(&mut self, direction: Vec2, dt: f32) -> bool {
        let before = (self.at, self.heading, self.stride);
        let mut moved = 0.0;
        if let Some(d) = direction.try_normalize() {
            let next = self.map.walk(self.at, d * SPEED * dt);
            moved = next.distance(self.at);
            self.at = next;
            let turn = (d.x.atan2(d.y) - self.heading + PI).rem_euclid(TAU) - PI;
            self.heading += turn.clamp(-TURN * dt, TURN * dt);
        }
        // Ease the legs in and out, and stand still when walking into a wall.
        let walking = moved > SPEED * dt * 0.2;
        let ease = if walking { 6.0 * dt } else { -6.0 * dt };
        self.stride = (self.stride + ease).clamp(0.0, 1.0);
        self.phase = (self.phase + moved / figure::CYCLE * TAU) % TAU;
        before != (self.at, self.heading, self.stride)
    }

    fn pose(&self) -> FigurePose {
        FigurePose {
            position: Vec3::new(self.at.x, self.map.floor_y, self.at.y),
            heading: self.heading,
            phase: self.phase,
            stride: self.stride,
        }
    }
}

/// The floor direction for the held keys: up walks away from the viewer.
fn direction(camera: &RoomCamera, held: &HashSet<KeyCode>) -> Vec2 {
    let any = |keys: [KeyCode; 2]| keys.iter().any(|k| held.contains(k)) as i32 as f32;
    let across =
        any([KeyCode::KeyD, KeyCode::ArrowRight]) - any([KeyCode::KeyA, KeyCode::ArrowLeft]);
    let away = any([KeyCode::KeyW, KeyCode::ArrowUp]) - any([KeyCode::KeyS, KeyCode::ArrowDown]);
    let floor = |v: Vec3| Vec2::new(v.x, v.z).normalize_or_zero();
    // Looking straight down, `forward` has no floor direction; use its normal.
    let right = floor(camera.right);
    floor_or(floor(camera.forward), right) * away + right * across
}

fn floor_or(forward: Vec2, right: Vec2) -> Vec2 {
    if forward == Vec2::ZERO {
        Vec2::new(right.y, -right.x)
    } else {
        forward
    }
}

pub fn run(options: Options) -> Result<(), String> {
    let default = options.room.join("colour.png");
    let painting = options.painting.as_ref().unwrap_or(&default);
    let room = load_room(&options.room, painting)?;
    let walker = Walker::new(&room, options.at, options.facing)?;

    if let Some(path) = &options.shot {
        let (device, queue) =
            pollster::block_on(octo_gpu::headless()).ok_or("no Metal or Vulkan GPU found")?;
        let renderer = RoomRenderer::new(&device, &queue, &room);
        let pose = walker.pose();
        let pose = (!options.empty).then_some(&pose);
        let pixels = renderer.render_to_pixels(&device, &queue, pose);
        return image::save_buffer(
            path,
            &pixels,
            room.width,
            room.height,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("cannot write '{}': {e}", path.display()));
    }

    let event_loop = EventLoop::new().map_err(|e| format!("cannot open a window: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = RoomApp {
        room,
        walker,
        held: HashSet::new(),
        last: Instant::now(),
        moving: false,
        view: None,
    };
    event_loop.run_app(&mut app).map_err(|e| e.to_string())
}

struct View {
    window: Arc<Window>,
    gpu: GpuContext,
    renderer: RoomRenderer,
    present: PresentPass,
}

struct RoomApp {
    room: Room,
    walker: Walker,
    held: HashSet<KeyCode>,
    last: Instant,
    /// Whether the previous frame moved the figure, so `last` is its time.
    moving: bool,
    view: Option<View>,
}

impl ApplicationHandler for RoomApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.view.is_some() {
            return;
        }
        let (w, h) = (self.room.width as f64, self.room.height as f64);
        let scale = (1280.0 / w).min(800.0 / h);
        let attributes = WindowAttributes::default()
            .with_title("Octo Render: painted room")
            .with_inner_size(LogicalSize::new(w * scale, h * scale));
        let window = Arc::new(event_loop.create_window(attributes).unwrap());
        let gpu = pollster::block_on(GpuContext::new(window.clone()));
        let renderer = RoomRenderer::new(&gpu.device, &gpu.queue, &self.room);
        let present = PresentPass::new(&gpu.device, &renderer, gpu.surface_format);
        window.request_redraw();
        self.view = Some(View {
            window,
            gpu,
            renderer,
            present,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(view) = &mut self.view else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                view.gpu.resize(size.width, size.height);
                view.window.request_redraw();
            }
            WindowEvent::Focused(false) => self.held.clear(),
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(key) = event.physical_key else {
                    return;
                };
                if key == KeyCode::Escape {
                    event_loop.exit();
                }
                if event.state == ElementState::Pressed {
                    self.held.insert(key);
                } else {
                    self.held.remove(&key);
                }
                view.window.request_redraw();
            }
            WindowEvent::RedrawRequested => self.draw(),
            _ => {}
        }
    }
}

impl RoomApp {
    fn draw(&mut self) {
        let Some(view) = &self.view else {
            return;
        };
        let now = Instant::now();
        // After standing still, the time since the last frame means nothing.
        let elapsed = if self.moving {
            (now - self.last).as_secs_f32().min(0.05)
        } else {
            1.0 / 60.0
        };
        self.last = now;
        let wanted = direction(&self.room.camera, &self.held);
        self.moving = self.walker.update(wanted, elapsed);

        let gpu = &view.gpu;
        let frame = match gpu.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.surface_config);
                view.window.request_redraw();
                return;
            }
            Err(e) => {
                log::error!("Surface error: {e:?}");
                // A missed frame. Nothing else would ask for the next one.
                if e == wgpu::SurfaceError::Timeout {
                    view.window.request_redraw();
                }
                return;
            }
        };
        let target = frame.texture.create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let pose = self.walker.pose();
        view.renderer
            .render(&gpu.device, &gpu.queue, &mut encoder, Some(&pose));
        let window = (gpu.surface_config.width, gpu.surface_config.height);
        view.present.render(&mut encoder, &target, window);
        gpu.queue.submit([encoder.finish()]);
        frame.present();
        if self.moving {
            view.window.request_redraw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;
    use octo_core::{FaceVertex, Model};

    fn parse(line: &str) -> Result<Options, String> {
        let args: Vec<String> = line.split_whitespace().map(String::from).collect();
        Options::parse(&args)
    }

    #[test]
    fn options_are_checked() {
        let options = parse("--room r --painting p.png --at 1.5,-2 --facing 90 --shot s.png");
        let options = options.unwrap();
        assert_eq!(options.at, Some(Vec2::new(1.5, 2.0)));
        assert!((options.facing.unwrap() - PI / 2.0).abs() < 1e-6);
        for bad in [
            "--at 1,2",
            "--room",
            "--room r --at 1",
            "--room r --at 1,x",
            "--room r --at nan,0",
            "--room r --size 3",
            "--room r --empty",
        ] {
            assert!(parse(bad).is_err(), "accepted: {bad}");
        }
    }

    /// An empty 6 x 6 m floor, seen from the south-east like the demo room.
    fn walker() -> (Walker, RoomCamera) {
        let corners = [(-3.0, 3.0), (3.0, 3.0), (3.0, -3.0), (-3.0, -3.0)];
        let at = |v| FaceVertex {
            v,
            vt: None,
            vn: None,
        };
        let blockout = Model {
            vertices: corners.map(|(x, z)| Vec3::new(x, 0.0, z)).to_vec(),
            texcoords: vec![],
            normals: vec![],
            faces: vec![[at(0), at(1), at(2)], [at(0), at(2), at(3)]],
        };
        let forward = Vec3::new(-1.0, -0.8, -1.0).normalize();
        let camera = RoomCamera {
            view_proj: Mat4::IDENTITY,
            eye: -forward * 10.0,
            right: forward.cross(Vec3::Y).normalize(),
            forward,
            orthographic: true,
            near: 1.0,
            far: 20.0,
        };
        let room = Room {
            width: 1,
            height: 1,
            painting: vec![0; 4],
            depth: vec![1.0],
            shadowed: vec![0; 4],
            shadow_tint: Vec3::ONE,
            camera,
            to_sun: Vec3::Y,
            blockout,
        };
        (Walker::new(&room, None, None).unwrap(), camera)
    }

    #[test]
    fn keys_walk_along_the_screen_and_turn_the_figure() {
        let (mut walker, camera) = walker();
        for (key, along) in [
            (KeyCode::KeyW, camera.forward),
            (KeyCode::ArrowDown, -camera.forward),
            (KeyCode::KeyD, camera.right),
            (KeyCode::ArrowLeft, -camera.right),
        ] {
            let start = walker.at;
            let wanted = direction(&camera, &HashSet::from([key]));
            for _ in 0..60 {
                assert!(walker.update(wanted, 1.0 / 60.0));
            }
            let step = walker.at - start;
            assert!((step.length() - SPEED).abs() < 0.01, "{key:?} {step}");
            let along = Vec2::new(along.x, along.z).normalize();
            assert!(step.normalize().dot(along) > 0.999, "{key:?} {step}");
            let faces = Vec2::new(walker.heading.sin(), walker.heading.cos());
            assert!(faces.dot(along) > 0.999, "{key:?} faces {faces}");
        }
        let opposite = HashSet::from([KeyCode::KeyA, KeyCode::ArrowRight]);
        assert_eq!(direction(&camera, &opposite), Vec2::ZERO);
    }

    #[test]
    fn the_figure_comes_to_rest_and_stays_on_the_floor() {
        let (mut walker, _) = walker();
        for _ in 0..600 {
            walker.update(Vec2::X, 1.0 / 60.0);
        }
        assert!(walker.at.x > 2.5 && walker.at.x < 3.0, "{}", walker.at);
        assert_eq!(walker.stride, 0.0, "legs still moving against the edge");
        assert!(!walker.update(Vec2::ZERO, 1.0 / 60.0), "keeps redrawing");
    }
}
