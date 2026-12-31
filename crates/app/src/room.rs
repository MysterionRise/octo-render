//! Room mode: walk a 3D figure around a painted room.

use std::collections::HashSet;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Vec2, Vec3};
use octo_asset::room::{load_painting, load_room, Air, Door, LightLayer, Mood, Room, RoomCamera};
use octo_gpu::GpuContext;
use octo_renderer::walk::WalkMap;
use octo_renderer::{
    figure,
    gait::{Body, Gait, SPEED},
    look::Look,
    room::{FigurePose, Frame},
};
use octo_renderer::{PresentPass, RoomRenderer};

use crate::click::{Journey, Target};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorIcon, Window, WindowAttributes, WindowId};

pub const USAGE: &str = "\
Usage:
  octo-app                      orbit the sample models
  octo-app --room DIR [options] walk a 3D figure around a painted room

Room options:
  --room DIR        folder written by tools/painted-room/export_passes.py
  --painting FILE   the painting (default: DIR/colour.png, the plain render)
  --relight         the painting is evenly lit: add the room's own light to it
                    (default painting: DIR/painting.png, the first style, or
                    DIR/colour-even.png)
  --style NAME      with --relight: start in this style, one of DIR/styles/*.png
  --styles A,B,...  with --relight: only these styles, on the keys 1, 2, ... in
                    this order. Starts in the first, unless --style is given
  --mood NAME       the light to start with (default: the room's first one)
  --at X,Y          where the figure starts, in Blender's metres
  --facing DEG      which way it faces, turning from Blender's +X towards +Y
  --shot FILE       save one PNG and exit, without opening a window
  --empty           leave the figure out of the --shot picture
  --route STEPS     walk by script: \"X,Y\" goes there in a straight line, in the
                    room the figure is in by then, \"click:X,Y\" clicks on that
                    pixel of the picture, and \"wait:S\" stands for S seconds.
                    With --relight, \"light\" changes the light and \"style:N\"
                    the style, like the key N
  --film FILE       with --route: save raw RGBA frames, 30 per second, and
                    exit; - writes them to standard output, for ffmpeg

Click on the floor to walk there, or on a doorway to walk through it. Hold the
button to lead the figure along.

Keys: WASD or the arrow keys walk, L changes the light, 1 to 9 pick a style,
0 goes back to each room's own painting, Esc quits.";

const HEIGHT: f32 = 1.75;
const FADE: f32 = 4.0; // seconds from one mood to the next
const DOOR: f32 = 0.35; // seconds to fade out of a room, and into the next
const STEP: f32 = 1.0 / 60.0; // seconds between the frames of a script
/// How often the mouse sends the figure somewhere else while it leads it along.
const LEAD: Duration = Duration::from_millis(100);

#[derive(Debug, Default, PartialEq)]
pub struct Options {
    room: PathBuf,
    painting: Option<PathBuf>,
    relight: bool,
    style: Option<String>,
    styles: Vec<String>,
    mood: Option<String>,
    at: Option<Vec2>,
    facing: Option<f32>,
    shot: Option<PathBuf>,
    empty: bool,
    route: Vec<Leg>,
    film: Option<PathBuf>,
}

/// One step of a script.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Leg {
    Walk(Vec2),
    /// A mouse click at this pixel of the picture.
    Click(Vec2),
    Wait(f32),
    Light,
    Style(usize),
}

impl Leg {
    fn parse(text: &str) -> Option<Leg> {
        let number = |text: &str| text.parse::<f32>().ok().filter(|v| v.is_finite());
        if text == "light" {
            Some(Leg::Light)
        } else if let Some(n) = text.strip_prefix("style:") {
            n.parse().ok().map(Leg::Style)
        } else if let Some(seconds) = text.strip_prefix("wait:") {
            number(seconds).filter(|s| *s >= 0.0).map(Leg::Wait)
        } else if let Some(pixel) = text.strip_prefix("click:") {
            let (x, y) = pixel.split_once(',')?;
            Some(Leg::Click(Vec2::new(number(x)?, number(y)?)))
        } else {
            let (x, y) = text.split_once(',')?;
            // Blender's +Y is -Z here.
            Some(Leg::Walk(Vec2::new(number(x)?, -number(y)?)))
        }
    }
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
                "--relight" => options.relight = true,
                "--style" => options.style = Some(value()?.clone()),
                "--styles" => {
                    let names = value()?.split(',').map(|n| n.trim().to_string());
                    options.styles = names.collect();
                }
                "--mood" => options.mood = Some(value()?.clone()),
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
                "--film" => options.film = Some(value()?.into()),
                "--route" => {
                    let leg = |text| {
                        Leg::parse(text).ok_or_else(|| {
                            format!("--route: '{text}' is not X,Y, click:X,Y, wait:SECONDS, light or style:N")
                        })
                    };
                    options.route = value()?
                        .split_whitespace()
                        .map(leg)
                        .collect::<Result<_, _>>()?;
                }
                other => return Err(format!("unknown option '{other}' (see --help)")),
            }
        }
        if options.room.as_os_str().is_empty() {
            return Err("--room DIR is missing (see --help)".into());
        }
        if options.mood.is_some() && !options.relight {
            return Err("--mood only works with --relight".into());
        }
        if options.style.is_some() && !options.relight {
            return Err("--style only works with --relight".into());
        }
        if !options.styles.is_empty() && !options.relight {
            return Err("--styles only works with --relight".into());
        }
        if options.empty && options.shot.is_none() {
            return Err("--empty only works with --shot".into());
        }
        if options.film.is_some() == options.route.is_empty() {
            return Err("--route and --film only work together".into());
        }
        if options.film.is_some() && options.shot.is_some() {
            return Err("--shot and --film do not work together".into());
        }
        let relit = |leg: &Leg| matches!(leg, Leg::Light | Leg::Style(_));
        if !options.relight && options.route.iter().any(relit) {
            return Err("--route: light and style:N only work with --relight".into());
        }
        Ok(options)
    }
}

/// The figure's movement, separate from the window so it can be tested.
struct Walker {
    map: WalkMap,
    body: Body,
    gait: Gait,
}

impl Walker {
    fn new(room: &Room, at: Option<Vec2>, facing: Option<f32>) -> Result<Self, String> {
        let mut map = WalkMap::new(&room.blockout, &room.camera, figure::HALF_WIDTH, HEIGHT);
        map.doors.clone_from(&room.doors);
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
            body: Body::new(start, heading),
            gait: Gait::new(start, heading),
        })
    }

    /// Advance by `dt` seconds towards `direction`, a floor direction or zero.
    /// Returns whether anything on screen changes.
    fn update(&mut self, direction: Vec2, dt: f32) -> bool {
        let faced = self.body.heading;
        self.body.walk(direction, Some(&self.map), dt);
        self.moved(faced, dt)
    }

    /// The same along `journey`. Returns whether that goes on.
    fn follow(&mut self, journey: &mut Journey, dt: f32) -> bool {
        let Body {
            at: before,
            heading: faced,
            ..
        } = self.body;
        let on = journey.walk(&mut self.body, &self.map, dt);
        let after = self.body.at;
        let carried_out = |door: &Door| door.crossed(before, after);
        if journey.door.is_none() && self.map.doors.iter().any(carried_out) {
            // Its turn is too wide. It turns on the spot instead.
            (self.body.at, self.body.velocity) = (before, Vec2::ZERO);
        }
        if on {
            self.moved(faced, dt);
        }
        on
    }

    /// Let the legs follow the body, which faced `faced` before.
    fn moved(&mut self, faced: f32, dt: f32) -> bool {
        let Body {
            at,
            velocity,
            heading,
            ..
        } = self.body;
        let stepping = self.gait.update(at, velocity, heading, dt);
        stepping || velocity != Vec2::ZERO || heading != faced
    }

    /// Stand at `at`, or as close to it as the figure fits.
    fn appear(&mut self, at: Vec2, heading: f32) {
        let at = self.map.nearest_free(at).unwrap_or(self.body.at);
        self.body = Body::new(at, heading);
        self.gait = Gait::new(at, heading);
    }

    fn pose(&self) -> FigurePose {
        let at = Vec3::new(self.body.at.x, self.map.floor_y, self.body.at.y);
        self.gait.pose(at, self.body.heading)
    }
}

/// The strength of each light layer: moods that fade into each other, and
/// lamps and fires that never burn quite steadily.
struct Lights {
    moods: Vec<Mood>,
    flicker: Vec<f32>,
    /// The mood shown, or the one the light is changing to.
    mood: usize,
    from: (Vec<Vec3>, Air),
    /// How far the change has come, from 0 to 1.
    fade: f32,
    /// In seconds. An `f32` would stop counting single frames after a day.
    time: f64,
}

impl Lights {
    fn new(layers: &[LightLayer], moods: &[Mood], name: Option<&str>) -> Result<Self, String> {
        let mood = match name {
            None => 0,
            Some(name) => moods
                .iter()
                .position(|m| m.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| {
                    let names: Vec<_> = moods.iter().map(|m| m.name.as_str()).collect();
                    format!("no mood '{name}' here; there is {}", names.join(", "))
                })?,
        };
        Ok(Lights {
            moods: moods.to_vec(),
            flicker: layers.iter().map(|l| l.flicker).collect(),
            mood,
            from: moods.first().map_or_else(Default::default, |_| {
                (moods[mood].weights.clone(), moods[mood].air)
            }),
            fade: 1.0,
            time: 0.0,
        })
    }

    /// The light without its flicker.
    fn steady(&self) -> Vec<Vec3> {
        let Some(mood) = self.moods.get(self.mood) else {
            return vec![];
        };
        let pairs = self.from.0.iter().zip(&mood.weights);
        pairs.map(|(a, b)| a.lerp(*b, self.eased())).collect()
    }

    fn air(&self) -> Air {
        let mood = self.moods.get(self.mood);
        mood.map_or(Air::default(), |m| self.from.1.lerp(m.air, self.eased()))
    }

    fn eased(&self) -> f32 {
        self.fade * self.fade * (3.0 - 2.0 * self.fade)
    }

    /// Start fading to the next mood, from however the room is lit now.
    fn next(&mut self) {
        if self.moods.len() > 1 {
            self.from = (self.steady(), self.air());
            self.fade = 0.0;
            self.mood = (self.mood + 1) % self.moods.len();
        }
    }

    /// Advance by `dt` seconds. Returns whether the light or anything in the
    /// air goes on changing.
    fn update(&mut self, dt: f32) -> bool {
        self.fade = (self.fade + dt / FADE).min(1.0);
        self.time += dt as f64;
        let burning = |(w, f): (&Vec3, &f32)| *f > 0.0 && w.max_element() > 0.0;
        self.fade < 1.0
            || !self.air().is_clear()
            || self.steady().iter().zip(&self.flicker).any(burning)
    }

    fn weights(&self) -> Vec<Vec3> {
        let mut weights = self.steady();
        for (i, weight) in weights.iter_mut().enumerate() {
            // Waves that never line up look like a fire, and not like a pulse.
            let t = (self.time + 17.0 * i as f64) as f32;
            let waves = [(2.3, 0.4), (5.9, 0.3), (11.7, 0.2), (19.1, 0.1)];
            let wave: f32 = waves.iter().map(|(f, a)| a * (t * f + f).sin()).sum();
            *weight *= 1.0 + self.flicker[i] * wave;
        }
        weights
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

/// The painting to show for a room when none is given.
fn default_painting(room: &Path, relight: bool) -> PathBuf {
    let finished = room.join("painting.png");
    if !relight {
        room.join("colour.png")
    } else if finished.exists() {
        finished
    } else if let Some(style) = styles(room).first() {
        style_file(room, style)
    } else {
        room.join("colour-even.png")
    }
}

fn style_file(room: &Path, style: &str) -> PathBuf {
    room.join("styles").join(format!("{style}.png"))
}

/// The styles that a room was painted in, in the order of their keys.
fn styles(room: &Path) -> Vec<String> {
    let files = std::fs::read_dir(room.join("styles"));
    let paths = files.into_iter().flatten().flatten().map(|f| f.path());
    let pictures = paths.filter(|p| p.extension().is_some_and(|e| e == "png"));
    let names = pictures.filter_map(|p| Some(p.file_stem()?.to_str()?.to_string()));
    let mut names: Vec<_> = names.filter(|n| !n.starts_with('.')).collect();
    names.sort();
    names
}

/// A style's name without the letter that puts it in order.
fn plain(style: &str) -> &str {
    match style.split_once('-') {
        Some((letter, name)) if letter.len() == 1 => name,
        _ => style,
    }
}

/// How to paint the figure to go with this painting.
fn look_of(painting: &Path) -> &'static Look {
    let name = painting.file_stem().unwrap_or_default();
    Look::of(plain(&name.to_string_lossy()))
}

/// A loaded room, and the figure and the light in it.
struct Place {
    folder: PathBuf,
    room: Room,
    walker: Walker,
    lights: Lights,
    /// The painting to show while no style is chosen.
    painting: PathBuf,
    /// The style that the renderer shows.
    shown: Option<String>,
    /// How the figure is painted to go with it.
    look: &'static Look,
}

/// Load the first room, then all rooms that its doors lead to, and so on. A
/// door to a room that cannot be shown stays closed.
fn load_places(options: &Options) -> Result<Vec<Place>, String> {
    let load = |folder: &Path, painting: &Path| load_room(folder, painting, options.relight);
    let painting = options
        .painting
        .clone()
        .unwrap_or_else(|| default_painting(&options.room, options.relight));
    let room = load(&options.room, &painting)?;
    let folder = options.room.canonicalize().map_err(|e| e.to_string())?;
    let mut places = vec![Place {
        walker: Walker::new(&room, options.at, options.facing)?,
        lights: Lights::new(&room.layers, &room.moods, options.mood.as_deref())?,
        folder,
        room,
        look: look_of(&painting),
        painting,
        shown: None,
    }];
    if options.shot.is_some() {
        return Ok(places);
    }
    let mut broken: Vec<PathBuf> = Vec::new();
    loop {
        let mut wanted: Vec<PathBuf> = Vec::new();
        for door in places.iter().flat_map(|p| &p.room.doors) {
            let known = places.iter().any(|p| p.folder == door.to)
                || wanted.contains(&door.to)
                || broken.contains(&door.to);
            if !known {
                wanted.push(door.to.clone());
            }
        }
        if wanted.is_empty() {
            for note in close_doors(&mut places) {
                eprintln!("note: {note}");
            }
            return Ok(places);
        }
        let found: Vec<Result<Place, String>> = std::thread::scope(|scope| {
            let loads: Vec<_> = wanted
                .iter()
                .map(|folder| {
                    scope.spawn(move || {
                        let painting = default_painting(folder, options.relight);
                        let room = load(folder, &painting)?;
                        Ok(Place {
                            walker: Walker::new(&room, None, None)?,
                            lights: Lights::new(&room.layers, &room.moods, None)?,
                            folder: folder.clone(),
                            room,
                            look: look_of(&painting),
                            painting,
                            shown: None,
                        })
                    })
                })
                .collect();
            let join =
                |t: std::thread::ScopedJoinHandle<_>| t.join().expect("loading a room failed");
            loads.into_iter().map(join).collect()
        });
        for (folder, place) in wanted.into_iter().zip(found) {
            match place {
                Ok(place) => places.push(place),
                Err(e) => {
                    eprintln!("note: {e}");
                    broken.push(folder);
                }
            }
        }
    }
}

/// Take away the doors that lead to no room, or to one without a door back, and
/// tell the walkers about the others. Returns what to say about them.
fn close_doors(places: &mut [Place]) -> Vec<String> {
    let mut notes = Vec::new();
    let known: Vec<(PathBuf, Vec<PathBuf>)> = places
        .iter()
        .map(|p| {
            let doors = p.room.doors.iter().map(|d| d.to.clone());
            (p.folder.clone(), doors.collect())
        })
        .collect();
    for place in places {
        let folder = &place.folder;
        // The new number of every door, by its old one. 0 is none.
        let mut numbers = vec![0];
        let mut kept = 0;
        place.room.doors.retain(|door| {
            let target = known.iter().find(|(to, _)| *to == door.to);
            let open = target.is_some_and(|(_, back)| back.contains(folder));
            if !open {
                notes.push(format!(
                    "the door from {} to {} stays closed{}",
                    folder.display(),
                    door.to.display(),
                    target.map_or("", |_| ", because no door leads back")
                ));
            }
            kept += open as u8;
            numbers.push(if open { kept } else { 0 });
            open
        });
        for surface in place.room.surfaces.chunks_exact_mut(4) {
            surface[3] = numbers[surface[3] as usize];
        }
        place.walker.map.doors.clone_from(&place.room.doors);
    }
    notes
}

/// Where a figure appears that left the room `from` in the direction `out`:
/// just inside the door that leads back, facing away from it. Of several such
/// doors, that is the one opposite.
fn arrival<'a>(doors: &'a [Door], from: &Path, out: Vec2) -> Option<(Vec2, f32, &'a Door)> {
    let back = doors.iter().filter(|d| d.to == from);
    let door = back.min_by(|a, b| a.out.dot(out).total_cmp(&b.out.dot(out)))?;
    let heading = (-door.out.x).atan2(-door.out.y);
    Some((door.at - door.out * 0.35, heading, door))
}

/// Going from one room to the next: the picture fades out, and in again.
#[derive(Default)]
struct Passage {
    /// The room to go to, until the picture is dark.
    to: Option<usize>,
    /// Where the door is, and which way it leads.
    at: Vec2,
    out: Vec2,
    dark: f32,
}

impl Passage {
    /// Advance by `dt` seconds. Returns the room to change to, once.
    fn update(&mut self, dt: f32) -> Option<usize> {
        if self.to.is_none() {
            self.dark = (self.dark - dt / DOOR).max(0.0);
            return None;
        }
        self.dark = (self.dark + dt / DOOR).min(1.0);
        if self.dark < 1.0 {
            return None;
        }
        self.to.take()
    }
}

/// All rooms, and the figure on its way through them.
struct World {
    places: Vec<Place>,
    /// The room the figure is in.
    here: usize,
    passage: Passage,
    /// Where the mouse sent the figure, and the mark there.
    journey: Option<Journey>,
    mark: (Vec2, f32),
    /// All styles that any room was painted in, and the chosen one.
    styles: Vec<String>,
    style: Option<String>,
}

impl World {
    fn new(places: Vec<Place>) -> Self {
        let mut styles: Vec<_> = places.iter().flat_map(|p| styles(&p.folder)).collect();
        styles.sort();
        styles.dedup();
        World {
            places,
            here: 0,
            passage: Passage::default(),
            journey: None,
            mark: (Vec2::ZERO, 0.0),
            styles,
            style: None,
        }
    }

    /// A style by its name, with or without its letter.
    fn find(&self, name: &str) -> Result<String, String> {
        let known = |s: &&String| *s == name || plain(s) == name;
        self.styles.iter().find(known).cloned().ok_or_else(|| {
            let names: Vec<_> = self.styles.iter().map(|s| plain(s)).collect();
            format!("no style '{name}'; there is: {}", names.join(", "))
        })
    }

    fn choose(&mut self, name: &str) -> Result<(), String> {
        self.style = Some(self.find(name)?);
        Ok(())
    }

    /// Put only these styles on the keys, in this order, and choose the first.
    fn focus(&mut self, names: &[String]) -> Result<(), String> {
        let found = names.iter().map(|n| self.find(n));
        self.styles = found.collect::<Result<_, _>>()?;
        self.style = self.styles.first().cloned();
        Ok(())
    }

    /// Which key picks which style.
    fn keys(&self) -> String {
        let keys = self.styles.iter().take(9).enumerate();
        let keys = keys.map(|(i, s)| format!("{} {}", i + 1, plain(s)));
        keys.collect::<Vec<_>>().join(", ")
    }

    /// Choose a style by its key, from 1. 0 is the painting of the start.
    /// Returns whether there is such a style.
    fn pick(&mut self, key: usize) -> bool {
        match key.checked_sub(1).map(|i| self.styles.get(i)) {
            None => self.style = None,
            Some(None) => return false,
            Some(style) => self.style = style.cloned(),
        }
        true
    }

    /// Give `renderer`, that of the current room, the painting in the chosen
    /// style, unless it shows it already.
    fn repaint(&mut self, renderer: &RoomRenderer, queue: &wgpu::Queue) -> Result<(), String> {
        let place = &mut self.places[self.here];
        if place.shown == self.style {
            return Ok(());
        }
        // Even if this fails: the next frame should not try again.
        place.shown = self.style.clone();
        let file = self.style.as_ref().map(|s| style_file(&place.folder, s));
        let file = file.filter(|f| f.exists());
        let file = file.as_ref().unwrap_or(&place.painting);
        let painting = load_painting(file, renderer.width, renderer.height)?;
        renderer.repaint(queue, &painting);
        place.look = look_of(file);
        Ok(())
    }

    /// The window's title: the room, its light and its style.
    fn title(&self) -> String {
        let place = self.place();
        let mood = place.lights.moods.get(place.lights.mood);
        let style = self.style.as_ref().map(|s| plain(s).replace('-', " "));
        let parts = [
            "Octo Render",
            &place.room.title,
            mood.map_or("", |m| &m.name),
            style.as_deref().unwrap_or(""),
        ];
        let known: Vec<_> = parts.into_iter().filter(|p| !p.is_empty()).collect();
        known.join(" - ")
    }

    fn place(&self) -> &Place {
        &self.places[self.here]
    }

    /// What is at `pixel` of the current room's picture.
    fn target(&self, pixel: Vec2) -> Option<Target> {
        let place = self.place();
        Target::at(&place.room, place.walker.map.floor_y, pixel)
    }

    /// Send the figure to `target`.
    fn go(&mut self, target: &Target) {
        if self.passage.to.is_some() {
            return;
        }
        // On the way through this door already: go on, instead of lining up
        // with it again at every move of the mouse.
        if let (
            Some(Journey {
                door: Some(door), ..
            }),
            Target::Door(wanted),
        ) = (&self.journey, target)
        {
            if door == wanted {
                return;
            }
        }
        let walker = &self.places[self.here].walker;
        self.journey = Journey::new(&walker.map, walker.body.at, target);
        if let Some(journey) = &self.journey {
            // The mark lies where the figure can get to.
            let end = match target {
                Target::Spot(_) => journey.end(),
                Target::Door(_) => target.spot(),
            };
            self.mark = (end, 1.0);
        }
    }

    /// Advance by `dt` seconds, with the figure going in the floor direction
    /// `wanted`, or else to where the mouse sent it. Returns whether anything
    /// on screen goes on changing.
    fn step(&mut self, mut wanted: Vec2, dt: f32) -> bool {
        let place = &mut self.places[self.here];
        if self.passage.to.is_some() {
            // Walk on through the door until it is dark.
            wanted = self.passage.out;
            self.journey = None;
        } else if wanted != Vec2::ZERO {
            self.journey = None;
        }
        if self.journey.is_none() {
            self.mark.1 = (self.mark.1 - dt / 0.3).max(0.0);
        }
        let before = place.walker.body.at;
        let led = self.journey.as_mut();
        let walking = if led.is_some_and(|journey| place.walker.follow(journey, dt)) {
            true
        } else {
            self.journey = None;
            place.walker.update(wanted, dt)
        };
        let changing = place.lights.update(dt);
        let after = place.walker.body.at;
        let door = place.room.doors.iter().find(|d| d.crossed(before, after));
        if let Some(Door { to, at, out, .. }) = door.cloned() {
            self.passage.to = self.places.iter().position(|p| p.folder == to);
            (self.passage.at, self.passage.out) = (at, out);
        }
        if let Some(next) = self.passage.update(dt) {
            let from = self.places[self.here].folder.clone();
            self.here = next;
            self.mark.1 = 0.0;
            let place = &mut self.places[next];
            if let Some((at, heading, _)) = arrival(&place.room.doors, &from, self.passage.out) {
                place.walker.appear(at, heading);
            }
        }
        let passing = self.passage.to.is_some() || self.passage.dark > 0.0;
        walking || changing || passing || self.journey.is_some() || self.mark.1 > 0.0
    }

    /// Calls `draw` with what the current room looks like now.
    fn show<T>(&self, draw: impl FnOnce(&Frame) -> T) -> T {
        let place = self.place();
        let time = place.lights.time as f32;
        let pose = FigurePose {
            breath: (1.7 * time).sin(),
            ..place.walker.pose()
        };
        draw(&Frame {
            pose: Some(&pose),
            look: place.look,
            weights: &place.lights.weights(),
            fade: 1.0 - self.passage.dark,
            air: place.lights.air(),
            time,
            mark: self.mark,
        })
    }
}

/// Follows a script.
struct Guide<'a> {
    route: std::slice::Iter<'a, Leg>,
    leg: Option<&'a Leg>,
    /// How long the current leg has taken, and how long it may take.
    seconds: f32,
    limit: f32,
    /// The room it started in, and whether it leads out of that by the door
    /// that the figure is going through.
    room: usize,
    out: bool,
}

impl<'a> Guide<'a> {
    fn new(route: &'a [Leg]) -> Self {
        let mut route = route.iter();
        Guide {
            leg: route.next(),
            route,
            seconds: 0.0,
            limit: 0.0,
            room: 0,
            out: false,
        }
    }

    /// Move `world` along by `dt` seconds. Returns false at the end.
    fn step(&mut self, world: &mut World, dt: f32) -> Result<bool, String> {
        if world.passage.to.is_some() {
            // On the way out, the figure walks by itself.
            let Passage { at, out, .. } = world.passage;
            self.out = match self.leg {
                Some(Leg::Walk(to)) => (*to - at).dot(out) > 0.0,
                Some(Leg::Click(_)) => self.seconds > 0.0,
                _ => false,
            };
            world.step(Vec2::ZERO, dt);
            return Ok(true);
        }
        if world.here != self.room && !self.out {
            // Carried out by its last steps: this leg begins here.
            (self.room, self.seconds) = (world.here, 0.0);
        }
        let mut wanted = Vec2::ZERO;
        while let Some(leg) = self.leg {
            let done = match *leg {
                Leg::Light => {
                    world.places[world.here].lights.next();
                    true
                }
                Leg::Style(n) => {
                    if !world.pick(n) {
                        return Err(format!("--route: there is no style {n}"));
                    }
                    true
                }
                Leg::Wait(seconds) => self.seconds >= seconds,
                Leg::Click(pixel) => {
                    if self.seconds == 0.0 && world.here == self.room {
                        let target = world.target(pixel).ok_or_else(|| {
                            format!("--route: nothing to click on at {},{}", pixel.x, pixel.y)
                        })?;
                        world.go(&target);
                    }
                    world.journey.is_none()
                }
                Leg::Walk(to) => {
                    let at = world.place().walker.body.at;
                    wanted = to - at;
                    if self.seconds == 0.0 {
                        // Twice as long as it takes on a clear way.
                        self.limit = 15.0 + 2.0 * wanted.length() / SPEED;
                    }
                    if self.seconds > self.limit {
                        return Err(format!(
                            "the figure cannot get to {:.2},{:.2} from {:.2},{:.2} in {}",
                            to.x,
                            -to.y,
                            at.x,
                            -at.y,
                            world.place().folder.display()
                        ));
                    }
                    // Not yet there if there is still a door on the way.
                    let mut doors = world.place().room.doors.iter();
                    let there = wanted.length() < 0.15 && !doors.any(|d| d.crossed(at, to));
                    there || world.here != self.room
                }
            };
            if !done {
                break;
            }
            wanted = Vec2::ZERO;
            self.leg = self.route.next();
            self.seconds = 0.0;
            self.room = world.here;
        }
        self.seconds += dt;
        world.step(wanted, dt);
        Ok(self.leg.is_some())
    }
}

/// Follow the script and write every second frame of it to `out`.
fn film(world: &mut World, route: &[Leg], mut out: impl std::io::Write) -> Result<(), String> {
    let (device, queue) =
        pollster::block_on(octo_gpu::headless()).ok_or("no Metal or Vulkan GPU found")?;
    let rooms = world.places.iter();
    let rooms: Vec<_> = rooms
        .map(|p| RoomRenderer::new(&device, &queue, &p.room))
        .collect();
    let size = (rooms[0].width, rooms[0].height);
    if rooms.iter().any(|r| (r.width, r.height) != size) {
        return Err("the rooms' pictures differ in size".into());
    }
    let mut guide = Guide::new(route);
    let mut frames = 0;
    loop {
        let renderer = &rooms[world.here];
        world.repaint(renderer, &queue)?;
        let pixels = world.show(|frame| renderer.render_to_pixels(&device, &queue, frame));
        out.write_all(&pixels)
            .map_err(|e| format!("cannot write the film: {e}"))?;
        frames += 1;
        if !(guide.step(world, STEP)? && guide.step(world, STEP)?) {
            break;
        }
    }
    let (width, height) = size;
    eprintln!("{frames} frames of {width}x{height}, RGBA, 30 per second");
    out.flush()
        .map_err(|e| format!("cannot write the film: {e}"))
}

pub fn run(options: Options) -> Result<(), String> {
    let mut world = World::new(load_places(&options)?);
    if !options.styles.is_empty() {
        world.focus(&options.styles)?;
    }
    if let Some(style) = &options.style {
        world.choose(style)?;
    }

    for leg in &options.route {
        if let Leg::Style(n @ 1..) = leg {
            if *n > world.styles.len() {
                return Err(format!("--route: there is no style {n}"));
            }
        }
    }
    if let Some(path) = &options.film {
        if path.as_os_str() == "-" {
            return film(&mut world, &options.route, std::io::stdout().lock());
        }
        let file = std::fs::File::create(path)
            .map_err(|e| format!("cannot write '{}': {e}", path.display()))?;
        return film(&mut world, &options.route, std::io::BufWriter::new(file));
    }

    if let Some(path) = &options.shot {
        let (device, queue) =
            pollster::block_on(octo_gpu::headless()).ok_or("no Metal or Vulkan GPU found")?;
        let renderer = RoomRenderer::new(&device, &queue, &world.place().room);
        world.repaint(&renderer, &queue)?;
        let Place {
            room,
            walker,
            lights,
            look,
            ..
        } = world.place();
        let pose = walker.pose();
        let frame = Frame {
            pose: (!options.empty).then_some(&pose),
            look,
            weights: &lights.steady(),
            air: lights.air(),
            time: 10.0,
            ..Default::default()
        };
        let pixels = renderer.render_to_pixels(&device, &queue, &frame);
        return image::save_buffer(
            path,
            &pixels,
            room.width,
            room.height,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("cannot write '{}': {e}", path.display()));
    }

    if options.relight && !world.styles.is_empty() {
        println!("Styles: {}", world.keys());
    }
    let event_loop = EventLoop::new().map_err(|e| format!("cannot open a window: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = RoomApp {
        world,
        relight: options.relight,
        held: HashSet::new(),
        mouse: Vec2::ZERO,
        pressed: false,
        aim: None,
        sent: None,
        last: Instant::now(),
        moving: false,
        view: None,
    };
    event_loop.run_app(&mut app).map_err(|e| e.to_string())
}

struct View {
    window: Arc<Window>,
    gpu: GpuContext,
    /// One of each per room, in the order of `World::places`.
    rooms: Vec<(RoomRenderer, PresentPass)>,
}

/// The number on a key.
fn digit(key: KeyCode) -> Option<usize> {
    use KeyCode::*;
    let keys = [
        Digit0, Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
    ];
    keys.iter().position(|k| *k == key)
}

struct RoomApp {
    world: World,
    /// Styles are lit evenly, so they only look right with the room's light.
    relight: bool,
    held: HashSet<KeyCode>,
    /// Where the mouse is in the window, and whether its button leads the
    /// figure along.
    mouse: Vec2,
    pressed: bool,
    /// Where to send the figure with the next frame, and when that was done
    /// last. A mouse moves more often than there is time to plan a way.
    aim: Option<Target>,
    sent: Option<Instant>,
    last: Instant,
    /// Whether the previous frame changed anything, so `last` is its time.
    moving: bool,
    view: Option<View>,
}

impl ApplicationHandler for RoomApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.view.is_some() {
            return;
        }
        let first = &self.world.place().room;
        let (w, h) = (first.width as f64, first.height as f64);
        let scale = (1280.0 / w).min(800.0 / h);
        let attributes = WindowAttributes::default()
            .with_title(self.world.title())
            .with_inner_size(LogicalSize::new(w * scale, h * scale));
        let window = Arc::new(event_loop.create_window(attributes).unwrap());
        let gpu = pollster::block_on(GpuContext::new(window.clone()));
        let draw = |place: &Place| {
            let renderer = RoomRenderer::new(&gpu.device, &gpu.queue, &place.room);
            let present = PresentPass::new(&gpu.device, &renderer, gpu.surface_format);
            (renderer, present)
        };
        let rooms = self.world.places.iter().map(draw).collect();
        window.request_redraw();
        self.view = Some(View { window, gpu, rooms });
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
            WindowEvent::Focused(false) => {
                self.held.clear();
                self.pressed = false;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.mouse = Vec2::new(position.x as f32, position.y as f32);
                self.point();
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.pressed = state == ElementState::Pressed;
                self.sent = None; // this one counts at once
                self.point();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(key) = event.physical_key else {
                    return;
                };
                if key == KeyCode::Escape {
                    event_loop.exit();
                }
                if event.state == ElementState::Pressed {
                    if key == KeyCode::KeyL && !event.repeat {
                        let here = self.world.here;
                        self.world.places[here].lights.next();
                        view.window.set_title(&self.world.title());
                    }
                    if let Some(n) = digit(key) {
                        if self.relight && self.world.pick(n) {
                            view.window.set_title(&self.world.title());
                        }
                    }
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
    /// Show what the mouse points at, and send the figure there while the
    /// button is down.
    fn point(&mut self) {
        let Some(view) = &self.view else {
            return;
        };
        let window = (
            view.gpu.surface_config.width,
            view.gpu.surface_config.height,
        );
        let present = &view.rooms[self.world.here].1;
        let target = self.world.target(present.pixel(self.mouse, window));
        view.window.set_cursor(match target {
            Some(Target::Door(_)) => CursorIcon::Pointer,
            _ => CursorIcon::Default,
        });
        if target.is_some() && self.pressed {
            self.aim = target;
            view.window.request_redraw();
        }
    }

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
        if self.sent.is_none_or(|sent| now - sent >= LEAD) {
            if let Some(target) = self.aim.take() {
                self.world.go(&target);
                self.sent = Some(now);
            }
        }
        let wanted = direction(&self.world.place().room.camera, &self.held);
        let before = self.world.here;
        self.moving = self.world.step(wanted, elapsed);
        if self.world.here != before {
            view.window.set_title(&self.world.title());
            (self.pressed, self.aim) = (false, None);
        }
        let entered = self.world.here != before;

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
        let (renderer, present) = &view.rooms[self.world.here];
        if let Err(e) = self.world.repaint(renderer, &gpu.queue) {
            eprintln!("{e}");
        }
        self.world
            .show(|picture| renderer.render(&gpu.device, &gpu.queue, &mut encoder, picture));
        let window = (gpu.surface_config.width, gpu.surface_config.height);
        present.render(&mut encoder, &target, window);
        gpu.queue.submit([encoder.finish()]);
        frame.present();
        if self.moving || self.aim.is_some() {
            view.window.request_redraw();
        }
        if entered {
            // The mouse now points at something else.
            self.point();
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
            "--room r --mood night",
            "--room r --style gouache",
            "--room r --styles gouache,monet",
            "--room r --route 1,2",
            "--room r --film f",
            "--room r --film f --route 1;2",
            "--room r --film f --route light",
            "--room r --film f --route style:2",
            "--room r --film f --route 1,2 --shot s.png",
        ] {
            assert!(parse(bad).is_err(), "accepted: {bad}");
        }
    }

    fn lights(flicker: f32) -> Lights {
        let layer = LightLayer {
            name: "lamp".into(),
            pixels: vec![],
            peak: 1.0,
            mean: Vec3::ONE,
            flicker,
            sun: None,
            lamps: vec![],
        };
        let mood = |name: &str, w: f32| Mood {
            name: name.into(),
            weights: vec![Vec3::splat(w)],
            air: Air::default(),
        };
        let moods = [mood("Day", 0.0), mood("Night", 1.0)];
        let layers = [layer];
        assert!(Lights::new(&layers, &moods, Some("noon")).is_err());
        let night = Lights::new(&layers, &moods, Some("night")).unwrap();
        assert_eq!(night.steady(), [Vec3::ONE]);
        Lights::new(&layers, &moods, None).unwrap()
    }

    #[test]
    fn moods_fade_without_a_jump_even_when_interrupted() {
        let mut lights = lights(0.0);
        assert!(!lights.update(0.1), "steady light keeps redrawing");
        let mut last = lights.weights()[0].x;
        assert_eq!(last, 0.0);
        lights.next();
        for i in 0..600 {
            if i == 60 {
                lights.next(); // back to day after one second
            }
            lights.update(1.0 / 60.0);
            let now = lights.weights()[0].x;
            assert!((now - last).abs() < 0.01, "jump from {last} to {now}");
            last = now;
        }
        assert_eq!((last, lights.mood), (0.0, 0));
        assert!(!lights.update(0.1), "keeps redrawing after the fade");
    }

    #[test]
    fn weather_fades_in_with_the_mood_and_keeps_moving() {
        let mut lights = lights(0.0);
        lights.moods[1].air.rain = 1.0;
        assert!(!lights.update(0.1), "a clear day keeps redrawing");
        lights.next();
        lights.update(FADE / 2.0);
        assert!((lights.air().rain - 0.5).abs() < 1e-3);
        lights.update(FADE);
        assert_eq!(lights.air().rain, 1.0);
        assert!(lights.update(0.1), "the rain stands still");
    }

    #[test]
    fn fires_flicker_only_while_they_burn() {
        let mut lights = lights(0.2);
        assert!(!lights.update(1.0), "an unlit fire keeps redrawing");
        lights.next();
        lights.update(FADE);
        let mut seen = vec![];
        for _ in 0..600 {
            assert!(lights.update(1.0 / 60.0));
            seen.push(lights.weights()[0].x);
        }
        let low = seen.iter().copied().fold(f32::MAX, f32::min);
        let high = seen.iter().copied().fold(f32::MIN, f32::max);
        assert!((0.8..0.95).contains(&low), "{low}");
        assert!((1.05..1.2).contains(&high), "{high}");
    }

    /// A 6 x 6 m floor without walls, seen from the south-east like the demo
    /// room.
    fn floor() -> Room {
        floor_of(3.0)
    }

    fn floor_of(half: f32) -> Room {
        let corners = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)];
        let corners = corners.map(|(x, z)| (x * half, z * half));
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
        Room {
            width: 1,
            height: 1,
            painting: vec![0; 4],
            depth: vec![1.0],
            shadowed: vec![0; 4],
            shadow_tint: Vec3::ONE,
            camera,
            to_sun: Vec3::Y,
            blockout,
            layers: vec![],
            moods: vec![],
            title: String::new(),
            doors: vec![],
            inside: None,
            weather: vec![],
            surfaces: vec![],
        }
    }

    fn walker() -> (Walker, RoomCamera) {
        let room = floor();
        (Walker::new(&room, None, None).unwrap(), room.camera)
    }

    fn door(to: &str, x: f32) -> Door {
        Door {
            to: to.into(),
            at: Vec2::new(x, 0.5),
            out: Vec2::new(x.signum(), 0.0),
            width: 1.0,
            by: vec![],
        }
    }

    fn place(folder: &str, doors: Vec<Door>) -> Place {
        let room = Room { doors, ..floor() };
        Place {
            folder: folder.into(),
            walker: Walker::new(&room, None, None).unwrap(),
            lights: Lights::new(&[], &[], None).unwrap(),
            room,
            painting: PathBuf::new(),
            shown: None,
            look: look_of(Path::new("")),
        }
    }

    /// Two rooms: the right door of /a is the left door of /b.
    fn world() -> World {
        World::new(vec![
            place("/a", vec![door("/b", 2.0)]),
            place("/b", vec![door("/a", -2.0)]),
        ])
    }

    #[test]
    fn a_script_walks_into_the_next_room_and_back() {
        let legs = "0,-0.5 2.3,-0.5 wait:0.5 1,1 light -2.3,-0.5 -1,0";
        let legs: Vec<_> = legs.split(' ').map(|l| Leg::parse(l).unwrap()).collect();
        let (mut world, mut guide) = (world(), Guide::new(&legs));
        let mut visits = vec![0];
        let mut last = world.place().walker.body.at;
        while guide.step(&mut world, STEP).unwrap() {
            let at = world.place().walker.body.at;
            if *visits.last().unwrap() == world.here {
                assert!(at.distance(last) < 0.03, "jumps from {last} to {at}");
            } else {
                assert_eq!(world.passage.dark, 1.0, "the change is visible");
                assert!((at.x.abs() - 1.65).abs() < 1e-3, "arrives at {at}");
                visits.push(world.here);
            }
            last = at;
        }
        assert_eq!(visits, [0, 1, 0]);
        assert!(last.distance(Vec2::new(-1.0, 0.0)) < 0.3, "ends at {last}");
        for _ in 0..120 {
            world.step(Vec2::ZERO, STEP);
        }
        assert!(!world.step(Vec2::ZERO, STEP), "keeps redrawing");
    }

    /// Follow the script `legs` to its end.
    fn follow(world: &mut World, legs: &str) -> usize {
        let legs: Vec<_> = legs.split(' ').map(|l| Leg::parse(l).unwrap()).collect();
        let mut guide = Guide::new(&legs);
        (0..5000)
            .find(|_| !guide.step(world, STEP).unwrap())
            .expect("the script does not end")
    }

    #[test]
    fn a_script_goes_on_behind_a_door_that_its_last_step_ended_at() {
        // The door is at x = 2. The figure ends a step a little early, and
        // goes on a little before it turns.
        for x in ["1.9", "1.97", "2.02", "2.1", "2.14", "2.3"] {
            let mut world = world();
            follow(&mut world, &format!("{x},-0.5 1,1"));
            let at = world.place().walker.body.at;
            assert!(at.distance(Vec2::new(1.0, -1.0)) < 0.3, "{x} ends at {at}");
            let through = x.parse::<f32>().unwrap() > 2.0;
            assert!(!through || world.here == 1, "{x} does not go through");
        }
        // Even if it stands so close to the door that it is as good as there.
        let mut world = world();
        world.places[0]
            .walker
            .appear(Vec2::new(1.95, 0.5), PI / 2.0);
        follow(&mut world, "2.05,-0.5 wait:1");
        assert_eq!(world.here, 1);
    }

    #[test]
    fn a_scripted_click_that_leads_through_a_door_is_done_there() {
        // A click with a door on every pixel, so one in the next room would
        // lead back.
        let mut world = world();
        for place in &mut world.places {
            place.room.surfaces = [0, 0, 0, 1].repeat(place.room.depth.len());
        }
        follow(&mut world, "click:0,0 wait:1");
        assert_eq!(world.here, 1);
    }

    #[test]
    fn a_script_waits_and_changes_the_light_and_the_style() {
        let mut world = world();
        let mood = |name: &str| Mood {
            name: name.into(),
            weights: vec![],
            air: Air::default(),
        };
        world.places[0].lights = Lights::new(&[], &[mood("Day"), mood("Night")], None).unwrap();
        world.styles = vec!["a-oil".into(), "b-ink".into()];
        let frames = follow(&mut world, "wait:0.5 light style:2 wait:1");
        assert!((88..=92).contains(&frames), "{frames} frames");
        assert_eq!(world.title(), "Octo Render - Night - ink");
    }

    #[test]
    fn a_script_has_time_for_a_long_way() {
        let room = floor_of(13.0);
        let mut world = world();
        world.places[0].walker = Walker::new(&room, Some(Vec2::splat(-12.0)), None).unwrap();
        world.places[0].room = room;
        follow(&mut world, "12,-12");
        assert!(world.place().walker.body.at.distance(Vec2::splat(12.0)) < 0.3);
    }

    #[test]
    fn the_figure_walks_on_until_the_picture_is_dark() {
        let mut world = world();
        world.places[0].walker.appear(Vec2::new(1.0, 0.5), PI / 2.0);
        let mut last = Vec2::ZERO;
        while world.here == 0 {
            last = world.place().walker.body.at;
            // The key is let go at the door.
            let key = if last.x < 2.0 { Vec2::X } else { Vec2::ZERO };
            world.step(key, STEP);
        }
        assert!(last.x > 2.35, "stops at {last}");
    }

    #[test]
    fn a_click_leads_into_the_next_room_and_ends_there() {
        let mut world = world();
        world.go(&Target::Door(door("/b", 2.0)));
        assert_eq!(world.mark, (Vec2::new(2.0, 0.5), 1.0));
        let frames = (0..900).find(|_| !world.step(Vec2::ZERO, STEP));
        assert!(frames.is_some(), "keeps redrawing");
        assert_eq!((world.here, world.mark.1), (1, 0.0));
        assert!(world.journey.is_none(), "goes on in the next room");
        let at = world.place().walker.body.at;
        assert!((at.x + 1.65).abs() < 0.3, "walks on to {at}");
    }

    #[test]
    fn a_click_on_a_spot_never_leads_out_of_the_room() {
        // The floor goes on behind the door, at x = 2.
        for from in [Vec2::ZERO, Vec2::new(1.65, 0.5), Vec2::new(1.95, 0.5)] {
            for x in [1.8, 1.95, 2.0, 2.05, 2.3, 2.7, 5.0] {
                for z in [-0.4, 0.1, 0.5, 0.9, 1.4] {
                    let mut world = world();
                    world.places[0].walker.appear(from, PI / 2.0);
                    world.go(&Target::Spot(Vec2::new(x, z)));
                    let end = (0..1800).find(|_| !world.step(Vec2::ZERO, STEP));
                    assert!(end.is_some(), "never gets from {from} to {x},{z}");
                    assert_eq!(world.here, 0, "from {from} to {x},{z}");
                }
            }
        }
    }

    #[test]
    fn the_button_held_on_a_door_leads_through_it() {
        for start in [Vec2::new(-1.0, -1.0), Vec2::new(1.5, 1.0)] {
            let mut world = world();
            world.places[0].walker.appear(start, 0.0);
            // The mouse is never quite still, and each move counts again.
            let through = (0..600).find(|i| {
                if i % 6 == 0 {
                    world.go(&Target::Door(door("/b", 2.0)));
                }
                world.step(Vec2::ZERO, STEP);
                world.here == 1
            });
            assert!(through.is_some(), "from {start}");
        }
        // Right in front of the door, the figure does not step back first.
        let mut world = world();
        world.places[0].walker.appear(Vec2::new(1.8, 0.6), PI / 2.0);
        world.go(&Target::Door(door("/b", 2.0)));
        while world.passage.to.is_none() {
            let before = world.place().walker.body.at.x;
            world.step(Vec2::ZERO, STEP);
            assert!(world.place().walker.body.at.x >= before, "turns back");
        }
        // On the way through, clicks no longer count.
        world.go(&Target::Spot(Vec2::ZERO));
        assert!(world.journey.is_none_or(|j| j.end() != Vec2::ZERO));
    }

    #[test]
    fn a_key_takes_over_from_the_mouse() {
        let mut world = world();
        world.go(&Target::Spot(Vec2::new(1.5, 1.5)));
        for _ in 0..30 {
            world.step(Vec2::ZERO, STEP);
        }
        assert!(world.journey.is_some() && world.mark.1 == 1.0);
        world.step(Vec2::NEG_X, STEP);
        assert!(world.journey.is_none());
        for _ in 0..60 {
            world.step(Vec2::NEG_X, STEP);
        }
        let at = world.place().walker.body.at;
        assert!(at.x < 0.3 && world.mark.1 == 0.0, "still goes to {at}");
    }

    #[test]
    fn of_two_doors_between_the_same_rooms_the_opposite_one_leads_back() {
        let doors = |to: &str| vec![door(to, -2.0), door(to, 2.0)];
        let mut world = World::new(vec![place("/a", doors("/b")), place("/b", doors("/a"))]);
        world.places[0].walker.appear(Vec2::new(1.0, 0.5), PI / 2.0);
        while world.here == 0 {
            let before = world.place().walker.body.at.x;
            world.step(Vec2::X, STEP);
            let after = world.places[0].walker.body.at.x;
            assert!(after >= before, "turns around in the door");
        }
        let at = world.place().walker.body.at;
        assert_eq!(at, Vec2::new(-1.65, 0.5));
    }

    #[test]
    fn doors_that_lead_nowhere_or_not_back_stay_closed() {
        let mut places = vec![
            place("/a", vec![door("/b", 2.0), door("/gone", -2.0)]),
            place("/b", vec![door("/a", -2.0), door("/c", 2.0)]),
            place("/c", vec![]),
        ];
        let notes = close_doors(&mut places);
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert!(notes[0].contains("/gone") && notes[1].contains("no door leads back"));
        let open = places.iter().map(|p| p.room.doors.len());
        assert_eq!(open.collect::<Vec<_>>(), [1, 1, 0]);
    }

    #[test]
    fn a_closed_door_leaves_what_belongs_to_the_others_alone() {
        let mut places = vec![
            place("/a", vec![door("/gone", -2.0), door("/b", 2.0)]),
            place("/b", vec![door("/a", -2.0)]),
        ];
        // Three pixels: nothing, the closed door's ladder, and a boat to /b.
        let room = &mut places[0].room;
        (room.width, room.depth) = (3, vec![0.5; 3]);
        room.surfaces = [[1, 0, 0, 0], [2, 0, 0, 1], [3, 0, 0, 2]].concat();
        close_doors(&mut places);
        let world = World::new(places);
        let at = |x: f32| world.target(Vec2::new(x, 0.0));
        assert!(matches!(at(0.0), Some(Target::Spot(_))), "{:?}", at(0.0));
        assert!(matches!(at(1.0), Some(Target::Spot(_))), "{:?}", at(1.0));
        assert_eq!(at(2.0), Some(Target::Door(door("/b", 2.0))));
    }

    #[test]
    fn the_figure_is_painted_like_the_room() {
        let look = |file: &str| look_of(Path::new(file));
        assert_eq!(look("rooms/lounge/styles/l-monet.png"), Look::of("monet"));
        assert_eq!(look("monet.png"), Look::of("monet"));
        assert_ne!(
            look("rooms/lounge/styles/l-monet.png"),
            look("m-turner.png")
        );
        assert_eq!(look("rooms/monet/colour-even.png"), Look::of(""));
    }

    #[test]
    fn styles_have_keys_in_order_and_names() {
        let dir = std::env::temp_dir().join(format!("octo-styles-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("styles")).unwrap();
        assert_eq!(default_painting(&dir, true), dir.join("colour-even.png"));
        for file in [
            "b-gouache.png",
            "a-loose-oil.png",
            "a-loose-oil.json",
            ".x.png",
        ] {
            std::fs::write(dir.join("styles").join(file), "").unwrap();
        }
        assert_eq!(styles(&dir), ["a-loose-oil", "b-gouache"]);
        assert_eq!(
            default_painting(&dir, true),
            style_file(&dir, "a-loose-oil")
        );
        assert_eq!(default_painting(&dir, false), dir.join("colour.png"));

        let mut world = world();
        world.styles = styles(&dir);
        assert!(world.pick(2) && world.style.as_deref() == Some("b-gouache"));
        assert!(!world.pick(3) && world.style.is_some());
        assert!(world.pick(0) && world.style.is_none());
        world.choose("loose-oil").unwrap();
        assert_eq!(world.title(), "Octo Render - loose oil");
        assert!(world
            .choose("oil")
            .unwrap_err()
            .contains("loose-oil, gouache"));
        assert_eq!(digit(KeyCode::Digit9), Some(9));

        // Only some of them on the keys, in an order of their own.
        world.styles.push("c-monet".into());
        assert_eq!(world.keys(), "1 loose-oil, 2 gouache, 3 monet");
        assert!(world.focus(&["monet".into(), "oil".into()]).is_err());
        assert_eq!(world.styles.len(), 3, "a wrong name changes nothing");
        let options = parse("--room r --relight --styles monet,loose-oil").unwrap();
        world.focus(&options.styles).unwrap();
        assert_eq!(world.style.as_deref(), Some("c-monet"));
        assert_eq!(world.keys(), "1 monet, 2 loose-oil");
        assert!(world.pick(2) && world.style.as_deref() == Some("a-loose-oil"));
        assert!(!world.pick(3) && world.choose("gouache").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_script_that_cannot_go_on_says_so() {
        let legs = [Leg::Walk(Vec2::new(9.0, -3.0))];
        let (mut world, mut guide) = (world(), Guide::new(&legs));
        let stuck = (0..2000).find_map(|_| guide.step(&mut world, STEP).err());
        assert!(stuck.unwrap().contains("cannot get to 9.00"));
        for bad in ["1", "1,", "wait", "wait:-1", "wait:x", "1,nan", "lights"] {
            assert_eq!(Leg::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn along_a_wall_the_figure_faces_the_way_it_goes() {
        for (x, y) in [(1.0, 0.5), (1.0, -0.8), (-0.5, 1.0), (-1.0, -1.0)] {
            let (mut walker, _) = walker();
            let wanted = Vec2::new(x, y);
            for i in 0..900 {
                let before = walker.body.at;
                walker.update(wanted, STEP);
                let step = walker.body.at - before;
                let ahead = Vec2::new(walker.body.heading.sin(), walker.body.heading.cos());
                let along = step.dot(ahead);
                assert!(
                    along >= 0.84 * step.length(),
                    "sideways, {wanted} frame {i}"
                );
            }
            // It slides along the edge of the floor into the corner.
            let corner = walker.body.at * Vec2::new(x.signum(), y.signum());
            assert!(corner.min_element() > 2.5, "stuck at {}", walker.body.at);
        }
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
            let wanted = direction(&camera, &HashSet::from([key]));
            for _ in 0..90 {
                assert!(walker.update(wanted, 1.0 / 60.0));
            }
            // After turning around and picking up speed.
            let start = walker.body.at;
            for _ in 0..60 {
                walker.update(wanted, 1.0 / 60.0);
            }
            let step = walker.body.at - start;
            let along = Vec2::new(along.x, along.z).normalize();
            assert!(step.normalize().dot(along) > 0.999, "{key:?} {step}");
            let faces = Vec2::new(walker.body.heading.sin(), walker.body.heading.cos());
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
        assert!(
            walker.body.at.x > 2.5 && walker.body.at.x < 3.0,
            "{}",
            walker.body.at
        );
        assert_eq!(walker.pose().stride, 0.0, "legs moving against the edge");
        assert!(!walker.update(Vec2::ZERO, 1.0 / 60.0), "keeps redrawing");
    }

    #[test]
    fn going_through_a_door_leads_to_the_one_that_leads_back() {
        let (mut walker, _) = walker();
        let doors = [door("/a", 2.0), door("/b", -2.0)];
        assert!(arrival(&doors, Path::new("/c"), Vec2::X).is_none());
        let (at, heading, back) = arrival(&doors, Path::new("/b"), Vec2::X).unwrap();
        walker.appear(at, heading);
        assert_eq!(walker.body.at, Vec2::new(-1.65, 0.5));
        // Walking straight on goes into the room; turning back goes out.
        let ahead = Vec2::new(heading.sin(), heading.cos());
        assert!(ahead.distance(Vec2::X) < 1e-5);
        let mut leaves = |way: Vec2, frames: usize| {
            (0..frames).any(|_| {
                let before = walker.body.at;
                walker.update(way, 1.0 / 60.0);
                back.crossed(before, walker.body.at)
            })
        };
        assert!(!leaves(ahead, 60));
        assert!(!leaves(-ahead, 60));
        assert!(leaves(-ahead, 120));
    }

    #[test]
    fn the_picture_is_dark_when_the_room_changes() {
        let mut passage = Passage::default();
        assert_eq!(passage.update(0.1), None);
        assert_eq!(passage.dark, 0.0);
        passage.to = Some(2);
        let mut changes = vec![];
        for _ in 0..120 {
            if let Some(room) = passage.update(1.0 / 60.0) {
                changes.push((room, passage.dark));
            }
        }
        assert_eq!(changes, [(2, 1.0)]);
        assert_eq!(passage.dark, 0.0);
    }
}
