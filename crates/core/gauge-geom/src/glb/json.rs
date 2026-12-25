//! What of a glTF file's JSON more than one of Gauge's readers reads, as glTF names it: its
//! scenes, nodes, meshes and their primitives' attributes and morph targets, skins, and the
//! accessors, buffer views and buffers the numbers are in. What only one reader reads
//! (materials, pictures, cameras, animations, extras of its own) it reads beside this, with
//! the same rules ([`as_said`] and on).
//!
//! Each field reads on its own, as when the JSON was read by key. A field the file leaves out,
//! says as `null`, or says as a value of another kind (`"mesh": "0"`) reads as one left out; an
//! object said as anything but an object says nothing of what it would hold; and in a list,
//! each item reads on its own. So what a file says wrong fails it where it is used, and not
//! where it is read: a part no node shows fails nothing.

use std::collections::BTreeMap;

use serde::de::{DeserializeOwned, Deserializer, IgnoredAny};
use serde::Deserialize;
use serde_json::Value as Json;

use super::{Component, Elements, Error, Shape};

/// The parts of a file's JSON its readers share.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Document {
    /// The scene it opens on.
    #[serde(deserialize_with = "as_said")]
    pub scene: Option<usize>,
    #[serde(deserialize_with = "each_said")]
    pub scenes: Vec<Scene>,
    #[serde(deserialize_with = "each_said")]
    pub nodes: Vec<Node>,
    #[serde(deserialize_with = "each_said")]
    pub meshes: Vec<Mesh>,
    #[serde(deserialize_with = "each_said")]
    pub accessors: Vec<Accessor>,
    #[serde(deserialize_with = "each_said")]
    pub buffer_views: Vec<BufferView>,
    #[serde(deserialize_with = "each_said")]
    pub buffers: Vec<Buffer>,
    #[serde(deserialize_with = "each_said")]
    pub skins: Vec<Skin>,
}

impl Document {
    /// A file's JSON as these types: JSON that is no object holds none of them.
    pub fn of(json: &Json) -> Self {
        object_of(json)
    }

    /// The nodes the file has that node `node` names as its children, as it names them.
    pub fn under(&self, node: usize) -> impl Iterator<Item = usize> + '_ {
        let children = self
            .nodes
            .get(node)
            .and_then(|node| node.children.as_deref());
        let nodes = self.nodes.len();
        children
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(move |child| *child < nodes)
    }

    /// The node each node is under: the last that names it among its children.
    pub fn parents(&self) -> Vec<Option<usize>> {
        let mut parents = vec![None; self.nodes.len()];
        for node in 0..self.nodes.len() {
            for child in self.under(node) {
                parents[child] = Some(node);
            }
        }
        parents
    }

    /// Every node once, each after the one it is under: those under none as the file lists
    /// them, then theirs, a level at a time. Nodes that are no tree (one under itself, or
    /// named twice) are [`Error::Ring`]: so where this is `Ok`, the way up `parents` from any
    /// node ends.
    pub fn order(&self, parents: &[Option<usize>]) -> Result<Vec<usize>, Error> {
        let order = self.with_all_under(self.tops(parents));
        // As many as the file has is not each of them once: one named twice makes up the
        // count for one in a ring, which nothing under no other leads to.
        let mut listed = vec![false; self.nodes.len()];
        let each_once = order.len() == self.nodes.len()
            && order
                .iter()
                .all(|node| !std::mem::replace(&mut listed[*node], true));
        if each_once {
            Ok(order)
        } else {
            Err(Error::Ring)
        }
    }

    /// The nodes of the scene it opens on with all under them, a level at a time: the
    /// scene's as it lists them, or, where it names no scene, those under no other.
    pub fn shown(&self, parents: &[Option<usize>]) -> Vec<usize> {
        let scene = self.scenes.get(self.scene.unwrap_or(0));
        let roots = match scene.and_then(|scene| scene.nodes.as_ref()) {
            Some(roots) => roots
                .iter()
                .copied()
                .filter(|root| *root < self.nodes.len())
                .collect(),
            None => self.tops(parents),
        };
        self.with_all_under(roots)
    }

    fn tops(&self, parents: &[Option<usize>]) -> Vec<usize> {
        (0..self.nodes.len())
            .filter(|node| parents[*node].is_none())
            .collect()
    }

    /// `nodes` and then all under them, stopping once more are listed than the file has.
    fn with_all_under(&self, mut nodes: Vec<usize>) -> Vec<usize> {
        let mut next = 0;
        while next < nodes.len() && nodes.len() <= self.nodes.len() {
            nodes.extend(self.under(nodes[next]));
            next += 1;
        }
        nodes
    }

    /// The bytes of buffer view `view`, from `buffers`, the file's buffers in order.
    pub fn view<'a, B: AsRef<[u8]>>(
        &self,
        view: Option<usize>,
        buffers: &'a [B],
    ) -> Result<&'a [u8], Error> {
        let view = view
            .and_then(|view| self.buffer_views.get(view))
            .ok_or(Error::NoView)?;
        let buffer = view
            .buffer
            .and_then(|buffer| buffers.get(buffer))
            .ok_or(Error::NoBuffer)?
            .as_ref();
        let end = view
            .byte_offset
            .checked_add(view.byte_length)
            .ok_or(Error::ViewPastBuffer)?;
        buffer
            .get(view.byte_offset..end)
            .ok_or(Error::ViewPastBuffer)
    }

    /// Accessor `index`.
    pub fn accessor(&self, index: Named) -> Result<&Accessor, Error> {
        index
            .0
            .and_then(|index| self.accessors.get(index))
            .ok_or(Error::NoAccessor)
    }

    /// The bytes `accessor`'s elements are read from, from its first, held to `bound`, and how
    /// far apart its view says they are. A view's or an accessor's offset that sums past what
    /// a number holds is past any end.
    pub fn bytes<'a, B: AsRef<[u8]>>(
        &self,
        accessor: &Accessor,
        buffers: &'a [B],
        bound: Bound,
    ) -> Result<(&'a [u8], usize), Error> {
        let view = accessor
            .buffer_view
            .and_then(|view| self.buffer_views.get(view))
            .ok_or(Error::NoView)?;
        let buffer = view
            .buffer
            .and_then(|buffer| buffers.get(buffer))
            .ok_or(Error::NoBuffer)?
            .as_ref();
        let start = view.byte_offset.checked_add(accessor.byte_offset);
        let bytes = match bound {
            Bound::View => {
                let end = view
                    .byte_offset
                    .checked_add(view.byte_length)
                    .ok_or(Error::ViewPastBuffer)?;
                let start = start
                    .filter(|start| *start <= end)
                    .ok_or(Error::StartPastView)?;
                buffer.get(start..end).ok_or(Error::ViewPastBuffer)?
            }
            Bound::Buffer if accessor.count == 0 => &[],
            Bound::Buffer => start
                .and_then(|start| buffer.get(start..))
                .ok_or(Error::BufferEndsEarly)?,
        };
        Ok((bytes, view.byte_stride))
    }

    /// The elements of accessor `index`, each held to `bound` in its buffer in `buffers`.
    pub fn elements<'a, B: AsRef<[u8]>>(
        &self,
        index: Named,
        buffers: &'a [B],
        bound: Bound,
    ) -> Result<Elements<'a>, Error> {
        let accessor = self.accessor(index)?;
        if accessor.sparse.is_some() {
            return Err(Error::Sparse);
        }
        let component = Component::of(accessor.component_type).ok_or(Error::NoComponentType)?;
        let across = accessor.shape.ok_or(Error::NoShape)?.across();
        let (bytes, stride) = self.bytes(accessor, buffers, bound)?;
        Elements::new(
            bytes,
            accessor.count,
            stride,
            component,
            across,
            accessor.normalized,
        )
        .map_err(|error| match bound {
            Bound::View => error,
            Bound::Buffer => Error::BufferEndsEarly,
        })
    }
}

/// What an accessor's elements are held to lie within.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// Its buffer view, which lies within its buffer, as glTF has it: an accessor that starts
    /// past its view's end is [`Error::StartPastView`] and one whose elements run past it
    /// [`Error::PastView`], and a view that runs past its buffer [`Error::ViewPastBuffer`].
    View,
    /// Its buffer alone, from its view's start: the view's length is not read, and an accessor
    /// of no elements is empty wherever it starts. Past the buffer is
    /// [`Error::BufferEndsEarly`]. As Gauge's compositor has always read them.
    Buffer,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Scene {
    /// The nodes it shows with all they hold, where it says.
    #[serde(deserialize_with = "indices_said")]
    pub nodes: Option<Vec<usize>>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Node {
    /// Its place, a column at a time, where it gives it whole.
    #[serde(deserialize_with = "as_said")]
    pub matrix: Option<[f64; 16]>,
    #[serde(deserialize_with = "as_said")]
    pub translation: Option<[f64; 3]>,
    /// A turn as a quaternion: x, y, z, w.
    #[serde(deserialize_with = "as_said")]
    pub rotation: Option<[f64; 4]>,
    #[serde(deserialize_with = "as_said")]
    pub scale: Option<[f64; 3]>,
    #[serde(deserialize_with = "indices_said")]
    pub children: Option<Vec<usize>>,
    #[serde(deserialize_with = "as_said")]
    pub mesh: Option<usize>,
    #[serde(deserialize_with = "as_said")]
    pub skin: Option<usize>,
    /// How much of each morph target its mesh has at rest.
    #[serde(deserialize_with = "as_said")]
    pub weights: Option<Vec<f64>>,
    #[serde(deserialize_with = "as_said")]
    pub camera: Option<usize>,
    #[serde(deserialize_with = "as_said")]
    pub name: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Mesh {
    #[serde(deserialize_with = "each_said")]
    pub primitives: Vec<Primitive>,
    /// How much of each morph target it has at rest, where its node does not say.
    #[serde(deserialize_with = "as_said")]
    pub weights: Option<Vec<f64>>,
    /// Optional mesh extras holding `targetNames` for named morph targets.
    #[serde(deserialize_with = "object_said")]
    pub extras: MeshExtras,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct MeshExtras {
    #[serde(deserialize_with = "as_said")]
    pub target_names: Option<Vec<String>>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Primitive {
    /// What its corners make: 4 triangles, 5 a strip of them, 6 a fan, and less, points and
    /// lines.
    #[serde(deserialize_with = "as_said")]
    pub mode: Option<u64>,
    #[serde(deserialize_with = "object_said")]
    pub attributes: Attributes,
    pub indices: Option<Named>,
    #[serde(deserialize_with = "as_said")]
    pub material: Option<usize>,
    #[serde(deserialize_with = "each_said")]
    pub targets: Vec<Morph>,
}

impl Primitive {
    /// How its corners make triangles, where they make any: points and lines make none.
    pub fn triangles(&self) -> Option<Triangles> {
        match self.mode.unwrap_or(4) {
            4 => Some(Triangles::List),
            5 => Some(Triangles::Strip),
            6 => Some(Triangles::Fan),
            _ => None,
        }
    }
}

/// How a primitive's corners make triangles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Triangles {
    /// Three at a time.
    List,
    /// Each with the two before it, every other one's last two the other way round, so
    /// that all face as the first does.
    Strip,
    /// The first with each two that follow one another.
    Fan,
}

impl Triangles {
    /// The triangles `corners` make, in the order a primitive names them: corners too few
    /// for one more make none.
    pub fn of(self, corners: &[u32]) -> Vec<[u32; 3]> {
        match self {
            Self::List => corners.as_chunks::<3>().0.to_vec(),
            Self::Strip => corners
                .windows(3)
                .enumerate()
                .map(|(at, three)| {
                    if at & 1 == 1 {
                        [three[0], three[2], three[1]]
                    } else {
                        [three[0], three[1], three[2]]
                    }
                })
                .collect(),
            Self::Fan => corners
                .windows(2)
                .skip(1)
                .map(|pair| [corners[0], pair[0], pair[1]])
                .collect(),
        }
    }
}

/// What a primitive's corners have, each in the accessor named.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Attributes {
    #[serde(rename = "POSITION")]
    pub position: Option<Named>,
    #[serde(rename = "NORMAL")]
    pub normal: Option<Named>,
    /// The first four bones that move each corner.
    #[serde(rename = "JOINTS_0")]
    pub joints: Option<Named>,
    /// How much each of those bones moves it.
    #[serde(rename = "WEIGHTS_0")]
    pub weights: Option<Named>,
    #[serde(rename = "COLOR_0")]
    pub color: Option<Named>,
    /// The rest, by name: among them each corner's places on a picture, `TEXCOORD_0` and on.
    #[serde(flatten)]
    rest: BTreeMap<String, Option<Named>>,
}

impl Attributes {
    /// Where each corner is on a picture, by which of its places that is.
    pub fn texcoord(&self, set: u64) -> Option<Named> {
        self.rest.get(&format!("TEXCOORD_{set}")).copied().flatten()
    }
}

/// A morph target: how far it takes each corner of its primitive.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Morph {
    #[serde(rename = "POSITION")]
    pub position: Option<Named>,
}

/// An accessor as something names it: by its number, where it names it by one. Named by
/// anything else, it is one that is missing, which is not the same as one not named.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Named(pub Option<usize>);

impl<'de> Deserialize<'de> for Named {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let told = Json::deserialize(deserializer)?;
        Ok(Self(
            told.as_u64().and_then(|index| usize::try_from(index).ok()),
        ))
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Accessor {
    #[serde(deserialize_with = "as_said")]
    pub buffer_view: Option<usize>,
    #[serde(deserialize_with = "as_said")]
    pub byte_offset: usize,
    /// What each number is, as OpenGL numbers its kinds: 5126 a float ([`Component`]).
    #[serde(deserialize_with = "as_said")]
    pub component_type: u64,
    /// How many numbers an element is: none for a type that is not read.
    #[serde(rename = "type", deserialize_with = "text_said")]
    pub shape: Option<Shape>,
    #[serde(deserialize_with = "as_said")]
    pub count: usize,
    /// Whether its whole numbers are shares of the most they can hold.
    #[serde(deserialize_with = "as_said")]
    pub normalized: bool,
    /// What it changes of its view's numbers, which is not read: anything but `null`.
    pub sparse: Option<IgnoredAny>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct BufferView {
    #[serde(deserialize_with = "as_said")]
    pub buffer: Option<usize>,
    #[serde(deserialize_with = "as_said")]
    pub byte_offset: usize,
    #[serde(deserialize_with = "as_said")]
    pub byte_length: usize,
    /// How far apart its elements are, where that is more than an element's size.
    #[serde(deserialize_with = "as_said")]
    pub byte_stride: usize,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Buffer {
    /// Where its bytes are, or the bytes themselves: in a `.glb`, the first has none.
    #[serde(deserialize_with = "as_said")]
    pub uri: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Skin {
    /// The nodes that are its bones.
    #[serde(deserialize_with = "indices_said")]
    pub joints: Option<Vec<usize>>,
    /// Where each bone was when the mesh was bound to it, undone.
    pub inverse_bind_matrices: Option<Named>,
}

/// A field as said, or its default where what is said is not of its type.
pub fn as_said<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(
    deserializer: D,
) -> Result<T, D::Error> {
    Ok(serde_json::from_value(Json::deserialize(deserializer)?).unwrap_or_default())
}

/// A field said by name, as [`as_said`] reads one, but only from a text: a name read from
/// anything else, as from an object of one key (`{"STEP": null}`), is no name.
pub fn text_said<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(
    deserializer: D,
) -> Result<T, D::Error> {
    Ok(match Json::deserialize(deserializer)? {
        text @ Json::String(_) => serde_json::from_value(text).unwrap_or_default(),
        _ => T::default(),
    })
}

/// An object, each of its fields read on its own ([`object`]).
pub fn object_said<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(
    deserializer: D,
) -> Result<T, D::Error> {
    Ok(object(Json::deserialize(deserializer)?))
}

/// A list of objects, each read on its own ([`object`]): an item said otherwise is still one,
/// of its default. What is not a list is empty.
pub fn each_said<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    Ok(match Json::deserialize(deserializer)? {
        Json::Array(items) => items.into_iter().map(object).collect(),
        _ => Vec::new(),
    })
}

/// What a list names by number, leaving out what it names otherwise: none where it is no list.
pub fn indices_said<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<usize>>, D::Error> {
    Ok(match Json::deserialize(deserializer)? {
        Json::Array(items) => Some(
            items
                .iter()
                .filter_map(Json::as_u64)
                .filter_map(|index| usize::try_from(index).ok())
                .collect(),
        ),
        _ => None,
    })
}

/// An object's fields, each read on its own. What is no object says none of them: a type
/// would otherwise read a list as its fields in order.
pub fn object<T: DeserializeOwned + Default>(value: Json) -> T {
    match value {
        Json::Object(_) => serde_json::from_value(value).unwrap_or_default(),
        _ => T::default(),
    }
}

/// [`object`], of JSON that is not given up to it.
pub fn object_of<T: DeserializeOwned + Default>(value: &Json) -> T {
    match value {
        Json::Object(_) => T::deserialize(value).unwrap_or_default(),
        _ => T::default(),
    }
}
