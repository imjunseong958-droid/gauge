//! How a generator draws its picture. A crate implements [`PictureSource`]
//! for each generator it has and lists them; the compositor finds them by
//! id, as it finds effects ([`crate::effect`]), so a new generator changes
//! that crate and the catalog, not the compositor.

use crate::{Image, Rect};
use gauge_model::{Catalog, Clip, Content, Effect, FxDef, Params, Rgba, Time, Value};

/// Where and when a generator draws.
#[derive(Clone, Copy, Debug)]
pub struct SourceRun {
    /// Clip time.
    pub at: Time,
    /// The canvas's size, in the picture's pixels: the sequence's canvas at
    /// the scale drawn. A size in frame heights is of its height.
    pub size: (usize, usize),
    /// How far the picture reaches past the canvas on each side, across and
    /// down, in its pixels: nothing but for a clip in depth, whose outline
    /// may go past the frame and still be seen. The canvas is in its middle.
    pub beyond: (usize, usize),
}

impl SourceRun {
    /// A run on a picture the size of the canvas.
    pub fn new(at: Time, size: (usize, usize)) -> Self {
        Self {
            at,
            size,
            beyond: (0, 0),
        }
    }

    /// The picture's size: the canvas and what it reaches past it.
    pub fn picture(&self) -> (usize, usize) {
        (
            self.size.0 + 2 * self.beyond.0,
            self.size.1 + 2 * self.beyond.1,
        )
    }

    /// The middle of the canvas, in the picture's pixels.
    pub fn middle(&self) -> [f64; 2] {
        [
            self.size.0 as f64 / 2.0 + self.beyond.0 as f64,
            self.size.1 as f64 / 2.0 + self.beyond.1 as f64,
        ]
    }
}

/// A generator drawn on a transparent picture of the canvas and as far past
/// it as [`SourceRun::beyond`] says, premultiplied linear light.
pub trait PictureSource: Sync {
    /// Its id in the catalog, as a document names it (`gen=shape@1`).
    fn id(&self) -> &'static str;

    /// The picture drawn directly from generator `params` and optional `effects` (e.g.
    /// `shape.outline`), without requiring an NLE [`Clip`] wrapper.
    fn draw_params(&self, params: &Params, effects: &[Effect], run: &SourceRun) -> Image;

    /// The picture of `clip`, which holds the generator's parameters.
    fn draw(&self, clip: &Clip, run: &SourceRun) -> Image {
        static EMPTY: std::sync::LazyLock<Params> = std::sync::LazyLock::new(Params::new);
        let params = match &clip.content {
            Content::Generator { params, .. } => params,
            _ => &EMPTY,
        };
        self.draw_params(params, &clip.effects, run)
    }

    /// Where in that picture `params` draws, without requiring a [`Clip`] wrapper.
    fn extent_params(
        &self,
        _params: &Params,
        _effects: &[Effect],
        _run: &SourceRun,
    ) -> Option<Extent> {
        None
    }

    /// Where in that picture `clip` draws, where its numbers say so with nothing drawn: none
    /// for a generator whose picture has to be drawn to know, and for one that draws nothing
    /// then. It is for one who measures where a clip is and has no use for its picture.
    fn extent(&self, clip: &Clip, run: &SourceRun) -> Option<Extent> {
        static EMPTY: std::sync::LazyLock<Params> = std::sync::LazyLock::new(Params::new);
        let params = match &clip.content {
            Content::Generator { params, .. } => params,
            _ => &EMPTY,
        };
        self.extent_params(params, &clip.effects, run)
    }
}

/// Where a generator draws in its picture, as its numbers say it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extent {
    /// The box around what it draws, in the picture's pixels.
    pub rect: Rect,
    /// Whether what it draws fills that box, as a rectangle with square corners does and an
    /// ellipse does not.
    pub filled: bool,
}

/// Parameters at a moment, each its default where it is not given.
pub struct Reading<'a> {
    pub params: Option<&'a Params>,
    pub def: Option<&'a FxDef>,
    pub time: Time,
}

impl<'a> Reading<'a> {
    /// The parameters of generator `name` at `time`, read directly from `params`.
    pub fn params(params: &'a Params, name: &str, time: Time) -> Self {
        Self {
            params: Some(params),
            def: Catalog::builtin().fx(name),
            time,
        }
    }

    /// The parameters of generator `name` at `time`, from its clip.
    pub fn generator(clip: &'a Clip, name: &str, time: Time) -> Self {
        let params = match &clip.content {
            Content::Generator { params, .. } => Some(params),
            _ => None,
        };
        Self {
            params,
            def: Catalog::builtin().fx(name),
            time,
        }
    }

    fn value(&self, name: &str) -> Option<Value> {
        match self.params?.get(name) {
            Some(param) => Some(param.value_at(self.time)),
            None => self
                .def
                .and_then(|def| def.find(name))
                .map(|def| def.default.clone()),
        }
    }

    pub fn number(&self, name: &str) -> f64 {
        self.value(name)
            .and_then(|value| value.as_number())
            .unwrap_or(0.0)
    }

    /// A color as premultiplied linear light; transparent when it has none.
    pub fn color(&self, name: &str) -> [f32; 4] {
        match self.value(name) {
            Some(Value::Color(color)) => premultiplied(color),
            _ => [0.0; 4],
        }
    }

    pub fn word(&self, name: &str) -> String {
        match self.value(name) {
            Some(Value::Enum(word) | Value::Text(word)) => word,
            _ => String::new(),
        }
    }

    pub fn on(&self, name: &str) -> bool {
        matches!(self.value(name), Some(Value::Bool(true)))
    }
}

/// A color as premultiplied linear light.
pub fn premultiplied(color: Rgba) -> [f32; 4] {
    let decode = crate::color::decode_table();
    let alpha = f32::from(color.a) / 255.0;
    [
        decode[usize::from(color.r)] * alpha,
        decode[usize::from(color.g)] * alpha,
        decode[usize::from(color.b)] * alpha,
        alpha,
    ]
}
