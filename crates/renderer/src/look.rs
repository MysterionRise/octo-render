//! How the figure, the light, the water and the weather are painted, to match
//! the style of the painting around them.

use bytemuck::{Pod, Zeroable};

/// What parts of the figure have a colour of their own, as in `figure.rs`.
pub const SLOTS: usize = 10;

/// A pattern on a piece of clothing, in one of the look's accent colours.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pattern {
    /// Around the limb.
    Stripes(usize),
    Checks(usize),
    Dots(usize),
    /// Along the limb.
    Lines(usize),
    /// One side of it.
    Half(usize),
    /// A band down the front.
    Band(usize),
    /// Standing on their corners, like on a harlequin.
    Diamonds(usize),
}

/// The outline of a brush mark, for whatever falls or floats.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mark {
    /// Without a visible edge, like out of a camera.
    Soft = 0,
    /// A dab of a bristle brush.
    Dab = 1,
    /// Cut out of paper with scissors.
    Paper = 2,
    /// A splinter with a light and a dark side.
    Shard = 3,
    /// A line drawn with a thin brush.
    Line = 4,
    /// Rubbed out with a rag.
    Smear = 5,
    /// A star with a ring of dashes.
    Star = 6,
}

/// How light lies on things.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Strokes {
    Smooth,
    /// In dabs of this length and width in pixels.
    Dabs(f32, f32, Lie),
    /// In flat pieces with a sharp edge. Each is brighter than the last by this
    /// many stops.
    Pieces(f32),
    /// In planes about this many pixels wide, that cut through everything.
    Planes(f32),
}

/// Which way dabs of light lie.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lie {
    /// At this angle from the horizontal, more or less: both in radians.
    Slant(f32, f32),
    /// Around the nearest lamp, and in swirls away from it.
    Around,
    /// Away from the nearest lamp.
    Rays,
}

/// How the light in the room is painted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub strokes: Strokes,
    /// Difference between one stroke and the next.
    pub vary: f32,
    /// What colour shadows and bright light turn to, and how far.
    pub dark: (u32, f32),
    pub bright: (u32, f32),
    /// The colour of haze, and how much of it there is.
    pub glow: (u32, f32),
    /// The two colours that fog is mixed from.
    pub fog: [u32; 2],
    /// Rings of dashes around lamps: how strong, how far apart in metres, and
    /// how many dashes more in every ring.
    pub halo: (f32, f32, f32),
}

/// How puddles are painted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Water {
    /// What it mirrors, its depth, and the troughs of its ripples.
    pub colours: [u32; 3],
    pub strength: f32,
    /// Size of the rings that drops make, in metres.
    pub ripples: f32,
    pub speed: f32,
}

/// How rain or snow is painted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fall {
    pub mark: Mark,
    /// Half the width and half the length of one, in metres.
    pub size: (f32, f32),
    pub colours: [u32; 3],
    /// How many of them there are, and how well they cover what is behind.
    pub share: f32,
    pub opacity: f32,
    /// For rain, how far marks bend and how much they slant; for snow, how far
    /// flakes swirl in metres and how fast they spin.
    pub motion: (f32, f32),
}

/// The build of the figure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// Flat facets instead of round limbs: how many around a limb, and how long
    /// they are in metres.
    pub facets: Option<(u32, f32)>,
    /// How much longer the neck is, in metres.
    pub neck: f32,
    /// How wide and how long the face is.
    pub face: (f32, f32),
    /// How far the head leans to one side, in radians.
    pub tilt: f32,
    /// How far the shoulders slope, in metres.
    pub slope: f32,
    /// Blank almond eyes and a long nose.
    pub mask: bool,
    /// How wide the body is.
    pub width: f32,
}

const NATURAL: Shape = Shape {
    facets: None,
    neck: 0.0,
    face: (1.0, 1.0),
    tilt: 0.0,
    slope: 0.0,
    mask: false,
    width: 1.0,
};

/// Colours are written like in a stylesheet: 0xRRGGBB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// The styles it belongs to.
    pub styles: &'static [&'static str],
    pub shape: Shape,
    /// Skin, jacket, trousers, shoes, hair, shirt, scarf, leather, eyes and
    /// face.
    pub paint: [u32; SLOTS],
    pub accents: [u32; 4],
    /// Which clothes have a pattern, by their place in `paint`.
    pub patterns: &'static [(usize, Pattern)],
    pub ink: u32,
    /// Width of the outlines in pixels; 0 for none.
    pub outline: f32,
    /// What the side away from the light turns to, and how far.
    pub shade: (u32, f32),
    /// Length and width of a dab of paint in metres; 0 for none.
    pub dab: (f32, f32),
    /// How far dabs lean from the line of the limb, in radians.
    pub spread: f32,
    /// How dark the edge of a dab is.
    pub rim: f32,
    /// Share of dabs or facets in an accent colour, and how pure that is.
    pub accent: (f32, f32),
    /// Difference between dabs or facets in brightness and in colour.
    pub vary: (f32, f32),
    /// How much the edges of the figure darken.
    pub contour: f32,
    /// How far the painting behind it shows through.
    pub mist: f32,
    /// How sharp the edge of the shaded side is, from 0 to 1.
    pub crisp: f32,
    pub light: Light,
    pub water: Water,
    pub rain: Fall,
    pub snow: Fall,
}

/// Smooth paint in the colours of the first paintings. The shader has these
/// built in, so most of what is here does not matter.
pub const PLAIN: Look = Look {
    styles: &[],
    shape: NATURAL,
    paint: [
        0xd39a76, 0xc4973c, 0x4a6c7b, 0x532f35, 0x45302f, 0xcfc3b0, 0xad4235, 0x7e523a, 0x45302f,
        0xd39a76,
    ],
    accents: [0; 4],
    patterns: &[],
    ink: 0,
    outline: 0.0,
    shade: (0, 0.0),
    dab: (0.0, 0.0),
    spread: 0.0,
    rim: 0.0,
    accent: (0.0, 0.0),
    vary: (0.0, 0.0),
    contour: 0.0,
    mist: 0.0,
    crisp: 0.0,
    light: Light {
        strokes: Strokes::Smooth,
        vary: 0.0,
        dark: (0, 0.0),
        bright: (0, 0.0),
        glow: (0xffffff, 1.0),
        fog: [0xd0d0d0, 0xd0d0d0],
        halo: (0.0, 1.0, 0.0),
    },
    water: Water {
        colours: [0; 3],
        strength: 0.0,
        ripples: 1.0,
        speed: 0.0,
    },
    rain: STILL,
    snow: STILL,
};

const STILL: Fall = Fall {
    mark: Mark::Soft,
    size: (0.01, 0.01),
    colours: [0xffffff; 3],
    share: 1.0,
    opacity: 1.0,
    motion: (0.0, 0.0),
};

pub(crate) const LOOKS: [Look; 10] = [
    Look {
        styles: &["monet"],
        paint: [
            0xeeb89c, 0xf2cf78, 0x7d8cd6, 0x665a9c, 0x6d5c92, 0xc8bebc, 0xe4707c, 0xb48c98,
            0x6d5c92, 0xeeb89c,
        ],
        accents: [0xe88fb4, 0x7f97ea, 0xf4d06a, 0x74c9a2],
        shade: (0x7a70cc, 0.55),
        dab: (0.120, 0.040),
        spread: 0.7,
        rim: 0.10,
        accent: (0.26, 0.45),
        vary: (0.20, 0.12),
        contour: 0.15,
        light: Light {
            strokes: Strokes::Dabs(26.0, 11.0, Lie::Slant(0.1, 0.5)),
            vary: 0.24,
            dark: (0x5a4fb4, 0.45),
            bright: (0xffdca8, 0.35),
            glow: (0xffd8c4, 1.0),
            fog: [0xb4a8d8, 0xf0c8bc],
            halo: (0.0, 1.0, 0.0),
        },
        water: Water {
            colours: [0xf0b4cc, 0x4a6ac4, 0x3a8a70],
            strength: 0.9,
            ripples: 0.42,
            speed: 0.8,
        },
        rain: Fall {
            mark: Mark::Dab,
            size: (0.013, 0.075),
            colours: [0xd4ccf8, 0x9cb4ec, 0xecc8dc],
            share: 0.8,
            opacity: 0.8,
            motion: (0.0, 0.03),
        },
        snow: Fall {
            mark: Mark::Dab,
            size: (0.034, 0.024),
            colours: [0xfcf6ff, 0xf4cede, 0xb8ccfa],
            share: 0.9,
            opacity: 0.95,
            motion: (0.12, 0.3),
        },
        ..PLAIN
    },
    Look {
        styles: &["turner"],
        paint: [
            0xe6b484, 0xd6953a, 0x5c6e7c, 0x4a3026, 0x4c2e22, 0xccb684, 0xb8351c, 0x7c4c2a,
            0x4c2e22, 0xe6b484,
        ],
        accents: [0xfff2c4, 0xb8321c, 0x7f95a8, 0xf2b84a],
        shade: (0x7a4428, 0.55),
        dab: (0.200, 0.060),
        spread: 0.5,
        rim: 0.04,
        accent: (0.16, 0.5),
        vary: (0.18, 0.06),
        mist: 0.34,
        light: Light {
            strokes: Strokes::Dabs(46.0, 26.0, Lie::Rays),
            vary: 0.10,
            dark: (0x6e3e24, 0.45),
            bright: (0xffcc60, 0.60),
            glow: (0xffc464, 2.2),
            fog: [0xf4d490, 0xc8a888],
            halo: (0.0, 1.0, 0.0),
        },
        water: Water {
            colours: [0xffdc90, 0x8c6c48, 0x4c3222],
            strength: 0.75,
            ripples: 0.60,
            speed: 0.5,
        },
        rain: Fall {
            mark: Mark::Smear,
            size: (0.040, 0.42),
            colours: [0xf0dcb0, 0xc8b898, 0xa8a090],
            share: 0.45,
            opacity: 0.40,
            motion: (0.0, 0.22),
        },
        snow: Fall {
            mark: Mark::Smear,
            size: (0.075, 0.045),
            colours: [0xfff4d8, 0xf0dcb8, 0xd8ccc0],
            share: 0.8,
            opacity: 0.65,
            motion: (0.40, 0.4),
        },
        ..PLAIN
    },
    Look {
        styles: &["cubist"],
        shape: Shape {
            facets: Some((4, 0.21)),
            face: (1.08, 1.16),
            slope: 0.015,
            width: 0.96,
            ..NATURAL
        },
        paint: [
            0xd2ae80, 0xb48c4c, 0x5c6c76, 0x2f2a28, 0x2c2522, 0xb4a688, 0x943c2a, 0x705238,
            0x17120f, 0xdcbc90,
        ],
        accents: [0x8f3b2a, 0xd8b878, 0x4b6076, 0x6a5a48],
        patterns: &[(9, Pattern::Half(3))],
        ink: 0x120f12,
        outline: 2.6,
        shade: (0x4a4440, 0.6),
        accent: (0.14, 0.45),
        vary: (0.34, 0.03),
        light: Light {
            strokes: Strokes::Planes(120.0),
            vary: 0.26,
            dark: (0x3c4854, 0.40),
            bright: (0xe8cc98, 0.25),
            glow: (0xf0d8a0, 1.1),
            fog: [0x94a0a4, 0xd0b88c],
            halo: (0.0, 1.0, 0.0),
        },
        water: Water {
            colours: [0xdcd4bc, 0x5c6c74, 0x1c1a18],
            strength: 0.85,
            ripples: 0.50,
            speed: 0.7,
        },
        rain: Fall {
            mark: Mark::Shard,
            size: (0.016, 0.17),
            colours: [0xe4dcc4, 0x8c9ca4, 0x2c2a28],
            share: 0.45,
            opacity: 0.95,
            motion: (0.0, 0.10),
        },
        snow: Fall {
            mark: Mark::Shard,
            size: (0.036, 0.042),
            colours: [0xf4ecd8, 0xc8c0ac, 0x90a0a8],
            share: 0.6,
            opacity: 0.95,
            motion: (0.10, 1.2),
        },
        ..PLAIN
    },
    Look {
        styles: &["cubist-bold"],
        shape: Shape {
            facets: Some((4, 0.30)),
            face: (1.14, 1.16),
            ..NATURAL
        },
        paint: [
            0xf2b48c, 0xf0c23a, 0x2f5fb0, 0x1c1a22, 0x1c1a22, 0xc8bca4, 0xd8392b, 0x1f7a5a,
            0x120f12, 0xf4b894,
        ],
        accents: [0xd8392b, 0x1c1a22, 0x7fa4d8, 0xc8bca4],
        patterns: &[
            (1, Pattern::Diamonds(0)),
            (5, Pattern::Stripes(1)),
            (9, Pattern::Half(2)),
        ],
        ink: 0x120f12,
        outline: 3.6,
        shade: (0x6a6a80, 0.35),
        vary: (0.16, 0.01),
        light: Light {
            strokes: Strokes::Planes(170.0),
            vary: 0.20,
            dark: (0x2a4494, 0.45),
            bright: (0xfff0b0, 0.30),
            glow: (0xffe89c, 1.1),
            fog: [0x7898d8, 0xf0b0b8],
            halo: (0.0, 1.0, 0.0),
        },
        water: Water {
            colours: [0xf4efe0, 0x2f5fb0, 0x1c1a22],
            strength: 0.9,
            ripples: 0.55,
            speed: 0.7,
        },
        rain: Fall {
            mark: Mark::Shard,
            size: (0.024, 0.16),
            colours: [0xf4efe0, 0x4a80d8, 0x1c1a22],
            share: 0.35,
            opacity: 1.0,
            motion: (0.0, 0.12),
        },
        snow: Fall {
            mark: Mark::Shard,
            size: (0.052, 0.058),
            colours: [0xfaf6ea, 0x8cb4ec, 0xf6d458],
            share: 0.4,
            opacity: 1.0,
            motion: (0.10, 1.0),
        },
        ..PLAIN
    },
    Look {
        styles: &["matisse"],
        paint: [
            0xf4a284, 0xf8c62e, 0x2450b0, 0x1b7f70, 0x151a34, 0xccc2ae, 0xee7fa0, 0x1f8a78,
            0x151a34, 0xf6a88c,
        ],
        accents: [0xe8452c, 0x2450b0, 0xf8f1de, 0x5fae78],
        patterns: &[(5, Pattern::Stripes(1)), (9, Pattern::Band(3))],
        ink: 0x151a34,
        outline: 3.4,
        shade: (0xc89095, 0.85),
        dab: (0.260, 0.110),
        spread: 0.3,
        rim: 0.02,
        vary: (0.05, 0.01),
        crisp: 1.0,
        light: Light {
            strokes: Strokes::Pieces(1.15),
            vary: 0.05,
            dark: (0x2c3aa4, 0.60),
            bright: (0xfff4dc, 0.20),
            glow: (0xffe478, 1.0),
            fog: [0xa8d4ec, 0xf4b8c8],
            halo: (0.0, 1.0, 0.0),
        },
        water: Water {
            colours: [0xf8f1de, 0x1f78c8, 0x151a34],
            strength: 1.0,
            ripples: 0.60,
            speed: 0.6,
        },
        rain: Fall {
            mark: Mark::Paper,
            size: (0.021, 0.12),
            colours: [0xf8f1de, 0x3a6ae0, 0x151a34],
            share: 0.30,
            opacity: 1.0,
            motion: (0.0, 0.14),
        },
        snow: Fall {
            mark: Mark::Paper,
            size: (0.062, 0.062),
            colours: [0xffffff, 0xf8f1de, 0xc4dcff],
            share: 0.28,
            opacity: 1.0,
            motion: (0.12, 0.7),
        },
        ..PLAIN
    },
    Look {
        styles: &["gauguin"],
        paint: [
            0xc07a42, 0xf2b21c, 0x3b4fa8, 0x4a2030, 0x1d1430, 0xc4b490, 0xe0567f, 0x2e8f6a,
            0x1d1430, 0xc07a42,
        ],
        accents: [0xf2b21c, 0xe0567f, 0x2e8f6a, 0x3b4fa8],
        ink: 0x13244a,
        outline: 3.2,
        shade: (0x6a4a80, 0.45),
        dab: (0.200, 0.044),
        spread: 0.25,
        rim: 0.05,
        accent: (0.05, 0.4),
        vary: (0.10, 0.04),
        light: Light {
            strokes: Strokes::Pieces(0.95),
            vary: 0.06,
            dark: (0x4c2c70, 0.50),
            bright: (0xffb440, 0.35),
            glow: (0xffb858, 0.9),
            fog: [0xe8a898, 0x9088c0],
            halo: (0.0, 1.0, 0.0),
        },
        water: Water {
            colours: [0xf0a0b8, 0x2c6a88, 0x13244a],
            strength: 0.95,
            ripples: 0.55,
            speed: 0.5,
        },
        rain: Fall {
            mark: Mark::Line,
            size: (0.016, 0.16),
            colours: [0xe8d8c0, 0x6a8ac8, 0x13244a],
            share: 0.45,
            opacity: 0.95,
            motion: (0.0, 0.10),
        },
        snow: Fall {
            mark: Mark::Paper,
            size: (0.042, 0.042),
            colours: [0xfff4e4, 0xf8c8d0, 0xf6dc90],
            share: 0.4,
            opacity: 1.0,
            motion: (0.10, 0.4),
        },
        ..PLAIN
    },
    Look {
        styles: &["modigliani"],
        shape: Shape {
            facets: None,
            neck: 0.095,
            face: (0.86, 1.50),
            tilt: 0.17,
            slope: 0.060,
            mask: true,
            width: 0.84,
        },
        paint: [
            0xdc9460, 0xa8783a, 0x3c5458, 0x26120e, 0x4a2418, 0xb4a686, 0x9c3c24, 0x5a3422,
            0x7c9ca2, 0xe29a64,
        ],
        accents: [0xb5482a, 0xe2b472, 0x5f7f86, 0x3a2a26],
        ink: 0x24130f,
        outline: 2.6,
        shade: (0x8a4a30, 0.6),
        dab: (0.090, 0.036),
        spread: 1.3,
        rim: 0.05,
        accent: (0.12, 0.35),
        vary: (0.20, 0.08),
        light: Light {
            strokes: Strokes::Dabs(34.0, 15.0, Lie::Slant(0.8, 1.3)),
            vary: 0.13,
            dark: (0x4c2618, 0.50),
            bright: (0xe8b070, 0.40),
            glow: (0xe8b478, 0.7),
            fog: [0x98a898, 0xc8a088],
            halo: (0.0, 1.0, 0.0),
        },
        water: Water {
            colours: [0xd0bc94, 0x4c6864, 0x24130f],
            strength: 0.75,
            ripples: 0.48,
            speed: 0.4,
        },
        rain: Fall {
            mark: Mark::Line,
            size: (0.012, 0.15),
            colours: [0xd0bc9c, 0x7c8c8c, 0x3c241c],
            share: 0.45,
            opacity: 0.9,
            motion: (0.0, 0.05),
        },
        snow: Fall {
            mark: Mark::Dab,
            size: (0.026, 0.021),
            colours: [0xf0e4cc, 0xdcc4a4, 0xb0c0b8],
            share: 0.7,
            opacity: 0.9,
            motion: (0.08, 0.2),
        },
        ..PLAIN
    },
    Look {
        styles: &["starry"],
        paint: [
            0xe0ae68, 0xf6cc3c, 0x2248a8, 0x15183c, 0x3a2430, 0xb8c4a0, 0xe0702c, 0x8a6a2a,
            0x15183c, 0xe0ae68,
        ],
        accents: [0xfff0a0, 0x2f6fd0, 0x62b79c, 0xd07a24],
        ink: 0x0d1640,
        outline: 2.6,
        shade: (0x3a5aa8, 0.6),
        dab: (0.190, 0.036),
        spread: 0.30,
        rim: 0.30,
        accent: (0.36, 0.8),
        vary: (0.44, 0.14),
        light: Light {
            strokes: Strokes::Dabs(46.0, 13.0, Lie::Around),
            vary: 0.36,
            dark: (0x1c3c9c, 0.60),
            bright: (0xffd044, 0.45),
            glow: (0xffd860, 1.3),
            fog: [0x4870c0, 0x98b8d8],
            halo: (1.0, 0.16, 7.0),
        },
        water: Water {
            colours: [0xf4dc64, 0x2450b4, 0x0d1640],
            strength: 0.95,
            ripples: 0.50,
            speed: 0.9,
        },
        rain: Fall {
            mark: Mark::Dab,
            size: (0.019, 0.13),
            colours: [0xf0e8a4, 0x6ca4ec, 0x2c5cc0],
            share: 0.5,
            opacity: 1.0,
            motion: (0.55, 0.08),
        },
        snow: Fall {
            mark: Mark::Star,
            size: (0.062, 0.062),
            colours: [0xfff4bc, 0xf4f4ff, 0x9cc4f4],
            share: 0.38,
            opacity: 1.0,
            motion: (0.30, 0.5),
        },
        ..PLAIN
    },
    Look {
        styles: &["arles"],
        paint: [
            0xe6a878, 0xecbc3c, 0x4a7cae, 0x3c1d14, 0xa8482a, 0xc0c8b4, 0xc8402c, 0x7a4a2a,
            0x1c3040, 0xe6a878,
        ],
        accents: [0xf2d060, 0x7fae6a, 0x86b2d6, 0xd9703a],
        ink: 0x1c3040,
        outline: 3.0,
        shade: (0x6a88a0, 0.5),
        dab: (0.230, 0.036),
        spread: 0.10,
        rim: 0.18,
        accent: (0.16, 0.5),
        vary: (0.26, 0.08),
        light: Light {
            strokes: Strokes::Dabs(52.0, 11.0, Lie::Slant(-1.2, 0.20)),
            vary: 0.24,
            dark: (0x3a6c84, 0.45),
            bright: (0xffe070, 0.35),
            glow: (0xffdc64, 1.1),
            fog: [0x88c4d0, 0xe8dca0],
            halo: (0.65, 0.19, 9.0),
        },
        water: Water {
            colours: [0xf2e090, 0x4c88b4, 0x1c3040],
            strength: 0.9,
            ripples: 0.46,
            speed: 0.7,
        },
        rain: Fall {
            mark: Mark::Line,
            size: (0.012, 0.24),
            colours: [0x1c3040, 0xe4ece4, 0x6c9cbc],
            share: 0.6,
            opacity: 0.95,
            motion: (0.0, 0.16),
        },
        snow: Fall {
            mark: Mark::Dab,
            size: (0.036, 0.024),
            colours: [0xfcfaf0, 0xc4dcec, 0xf4e4b0],
            share: 0.7,
            opacity: 1.0,
            motion: (0.14, 0.4),
        },
        ..PLAIN
    },
    Look {
        styles: &["flowing-dabs", "short-dabs", "broad-dabs"],
        paint: [
            0xd89c70, 0xd89c30, 0x3e6688, 0x532f35, 0x45302f, 0xb8aa90, 0xb83e2e, 0x7e523a,
            0x2a2030, 0xd89c70,
        ],
        accents: [0xe8b83a, 0x2f63b8, 0x5f8f3c, 0xd9702c],
        ink: 0x16204a,
        outline: 2.4,
        shade: (0x4a4a78, 0.5),
        dab: (0.230, 0.056),
        spread: 0.35,
        rim: 0.30,
        accent: (0.20, 0.6),
        vary: (0.26, 0.08),
        light: Light {
            strokes: Strokes::Dabs(54.0, 21.0, Lie::Around),
            vary: 0.30,
            dark: (0x2c3c80, 0.50),
            bright: (0xffc850, 0.40),
            glow: (0xffd070, 1.1),
            fog: [0x88a0c8, 0xd8d0a8],
            halo: (0.6, 0.20, 7.0),
        },
        water: Water {
            colours: [0xe8c860, 0x34609c, 0x16204a],
            strength: 0.9,
            ripples: 0.50,
            speed: 0.8,
        },
        rain: Fall {
            mark: Mark::Dab,
            size: (0.022, 0.12),
            colours: [0xdce0d0, 0x7ca0d0, 0x2f5298],
            share: 0.5,
            opacity: 1.0,
            motion: (0.35, 0.08),
        },
        snow: Fall {
            mark: Mark::Dab,
            size: (0.046, 0.028),
            colours: [0xfcf8ec, 0xb8d0ec, 0xf0dca0],
            share: 0.6,
            opacity: 1.0,
            motion: (0.20, 0.4),
        },
        ..PLAIN
    },
];

impl Look {
    /// The look for a style. Those without one of their own get `PLAIN`.
    pub fn of(style: &str) -> &'static Look {
        let found = LOOKS.iter().find(|l| l.styles.contains(&style));
        found.unwrap_or(&PLAIN)
    }
}

/// The same for the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct LookUniforms {
    /// `w` is the pattern: its kind plus 8 times its accent colour.
    paint: [[f32; 4]; SLOTS],
    accents: [[f32; 4]; 4],
    ink: [f32; 4],
    shade: [f32; 4],
    dab: [f32; 4],
    vary: [f32; 4],
    more: [f32; 4],
    /// The edge of the shaded side, and three spare numbers.
    crisp: [f32; 4],
    /// The kind of strokes, their two sizes, and how much they vary.
    strokes: [f32; 4],
    /// The kind of lie, its angle and spread.
    lie: [f32; 4],
    dark: [f32; 4],
    bright: [f32; 4],
    glow: [f32; 4],
    fog: [[f32; 4]; 2],
    halo: [f32; 4],
    /// `w` is the strength, the size of ripples and the speed.
    water: [[f32; 4]; 3],
    rain: FallUniforms,
    snow: FallUniforms,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FallUniforms {
    /// `w` is the kind of mark, the share and the opacity.
    colours: [[f32; 4]; 3],
    /// Half width, half length and motion.
    form: [f32; 4],
}

impl From<&Fall> for FallUniforms {
    fn from(fall: &Fall) -> Self {
        let [a, b, c] = fall.colours;
        FallUniforms {
            colours: [
                linear(a, fall.mark as u32 as f32),
                linear(b, fall.share),
                linear(c, fall.opacity),
            ],
            form: [fall.size.0, fall.size.1, fall.motion.0, fall.motion.1],
        }
    }
}

impl From<&Look> for LookUniforms {
    fn from(look: &Look) -> Self {
        let mut paint = look.paint.map(|c| linear(c, 0.0));
        for &(slot, pattern) in look.patterns {
            let (kind, accent) = match pattern {
                Pattern::Stripes(a) => (1, a),
                Pattern::Checks(a) => (2, a),
                Pattern::Dots(a) => (3, a),
                Pattern::Lines(a) => (4, a),
                Pattern::Half(a) => (5, a),
                Pattern::Band(a) => (6, a),
                Pattern::Diamonds(a) => (7, a),
            };
            paint[slot][3] = (kind + 8 * accent) as f32;
        }
        let painted = if *look == PLAIN { 0.0 } else { 1.0 };
        let facets = if look.shape.facets.is_some() {
            1.0
        } else {
            0.0
        };
        let light = &look.light;
        let strokes = match light.strokes {
            Strokes::Smooth => [0.0; 3],
            Strokes::Dabs(length, width, _) => [1.0, length, width],
            Strokes::Pieces(stops) => [2.0, stops, 0.0],
            Strokes::Planes(size) => [3.0, size, 0.0],
        };
        let lie = match light.strokes {
            Strokes::Dabs(_, _, Lie::Slant(angle, spread)) => [0.0, angle, spread, 0.0],
            Strokes::Dabs(_, _, Lie::Around) => [1.0, 0.0, 0.35, 0.0],
            Strokes::Dabs(_, _, Lie::Rays) => [2.0, 0.0, 0.25, 0.0],
            _ => [0.0; 4],
        };
        let [mirrored, deep, trough] = look.water.colours;
        LookUniforms {
            paint,
            accents: look.accents.map(|c| linear(c, 0.0)),
            ink: linear(look.ink, look.outline),
            shade: linear(look.shade.0, look.shade.1),
            dab: [look.dab.0, look.dab.1, look.spread, look.rim],
            vary: [look.accent.0, look.accent.1, look.vary.0, look.vary.1],
            more: [painted, look.contour, look.mist, facets],
            crisp: [look.crisp, 0.0, 0.0, 0.0],
            strokes: [strokes[0], strokes[1], strokes[2], light.vary],
            lie,
            dark: linear(light.dark.0, light.dark.1),
            bright: linear(light.bright.0, light.bright.1),
            glow: linear(light.glow.0, light.glow.1),
            fog: light.fog.map(|c| linear(c, 0.0)),
            halo: [light.halo.0, light.halo.1, light.halo.2, 0.0],
            water: [
                linear(mirrored, look.water.strength),
                linear(deep, look.water.ripples),
                linear(trough, look.water.speed),
            ],
            rain: (&look.rain).into(),
            snow: (&look.snow).into(),
        }
    }
}

/// A colour as the shader calculates with it, and a fourth number.
fn linear(colour: u32, w: f32) -> [f32; 4] {
    let channel = |shift: u32| {
        let c = (colour >> shift & 0xff) as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    [channel(16), channel(8), channel(0), w]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn styles_find_their_look() {
        assert_eq!(Look::of("monet").styles, ["monet"]);
        assert_eq!(Look::of("cubist-bold").styles, ["cubist-bold"]);
        assert_eq!(Look::of("flowing-dabs"), Look::of("broad-dabs"));
        for other in ["loose-oil", "Monet", "lounge-a", ""] {
            assert_eq!(*Look::of(other), PLAIN, "{other}");
        }
    }

    #[test]
    fn every_style_has_one_look_that_the_shader_can_paint() {
        let mut styles: Vec<_> = LOOKS.iter().flat_map(|l| l.styles).collect();
        let all = styles.len();
        styles.sort();
        styles.dedup();
        assert_eq!(styles.len(), all, "two looks for one style");
        for look in &LOOKS {
            let u = LookUniforms::from(look);
            assert_eq!(u.more[0], 1.0, "{:?} is painted plainly", look.styles);
            let mut colours = u.paint.iter().chain(&u.accents).chain([&u.ink, &u.shade]);
            assert!(colours.all(|c| c[..3].iter().all(|v| (0.0..=1.0).contains(v))));
            for &(slot, pattern) in look.patterns {
                let code = u.paint[slot][3] as usize;
                let (Pattern::Stripes(a)
                | Pattern::Checks(a)
                | Pattern::Dots(a)
                | Pattern::Lines(a)
                | Pattern::Half(a)
                | Pattern::Band(a)
                | Pattern::Diamonds(a)) = pattern;
                assert!(a < 4 && code / 8 == a && (1..=7).contains(&(code % 8)));
            }
        }
    }

    #[test]
    fn colours_are_turned_into_light() {
        assert_eq!(linear(0xff0000, 2.0), [1.0, 0.0, 0.0, 2.0]);
        assert!((linear(0x808080, 0.0)[1] - 0.2159).abs() < 1e-3);
    }
}
