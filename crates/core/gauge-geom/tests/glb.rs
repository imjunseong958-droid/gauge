//! `gauge_geom::glb`: what any bytes give, a `.glb` written and read back, and the files and
//! accessors that do not read, each refused with why and none read by a length it does not
//! have.

use gauge_geom::glb::json::{Bound, Document, Named, Triangles};
use gauge_geom::glb::{self, Component, Elements, Error, Glb};
use proptest::prelude::*;
use serde_json::json;

/// A `.glb` of `json` and `bin` as written by hand, with lengths as given.
fn by_hand(
    total: u32,
    json_kind: &[u8; 4],
    json: &[u8],
    chunks: &[(u32, &[u8; 4], &[u8])],
) -> Vec<u8> {
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(total.to_le_bytes());
    bytes.extend((json.len() as u32).to_le_bytes());
    bytes.extend(json_kind);
    bytes.extend(json);
    for (length, kind, chunk) in chunks {
        bytes.extend(length.to_le_bytes());
        bytes.extend(*kind);
        bytes.extend(*chunk);
    }
    bytes
}

#[test]
fn a_file_that_is_no_whole_glb_is_refused_and_says_why() {
    let json = br#"{"asset":{"version":"2.0"}}"#;
    let whole = glb::write(json, &[1, 2, 3, 4]);
    let with = |change: &dyn Fn(&mut Vec<u8>)| {
        let mut bytes = whole.clone();
        change(&mut bytes);
        bytes
    };
    let end = whole.len() as u32;
    let cases: Vec<(&str, Vec<u8>, Error)> = vec![
        ("nothing", Vec::new(), Error::TooShort { length: 0 }),
        (
            "a header cut short",
            whole[..10].to_vec(),
            Error::TooShort { length: 10 },
        ),
        (
            "another file's first bytes",
            with(&|bytes| bytes[..4].copy_from_slice(b"PK\x03\x04")),
            Error::NotGlb,
        ),
        (
            "version 1",
            with(&|bytes| bytes[4..8].copy_from_slice(&1u32.to_le_bytes())),
            Error::Version(1),
        ),
        (
            "a length past its end",
            with(&|bytes| bytes[8..12].copy_from_slice(&(end + 1).to_le_bytes())),
            Error::CutShort {
                said: u64::from(end) + 1,
                has: u64::from(end),
            },
        ),
        (
            "its buffer first",
            with(&|bytes| bytes[16..20].copy_from_slice(b"BIN\0")),
            Error::FirstNotJson,
        ),
        (
            "a JSON chunk past its end",
            with(&|bytes| bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes())),
            Error::JsonPastEnd {
                chunk: u32::MAX,
                total: u64::from(end),
            },
        ),
        (
            "a buffer chunk past its end",
            by_hand(
                60,
                b"JSON",
                &[json.as_slice(), b" "].concat(),
                &[(u32::MAX, b"BIN\0", &[0; 4])],
            ),
            Error::ChunkPastEnd {
                at: 48,
                chunk: u32::MAX,
                total: 60,
            },
        ),
    ];
    for (what, bytes, why) in cases {
        assert_eq!(Glb::parse(&bytes), Err(why), "{what}");
    }
}

#[test]
fn a_glb_gives_its_json_its_first_buffer_and_nothing_past_its_length() {
    let json = br#"{"a":1}"#;
    // An unknown chunk between, a second buffer after, and bytes past the length it says.
    let mut bytes = by_hand(
        12 + 8 + 8 + 8 + 4 + 8 + 4 + 8 + 4,
        b"JSON",
        &[json.as_slice(), b" "].concat(),
        &[
            (4, b"XTRA", &[9; 4]),
            (4, b"BIN\0", &[1, 2, 3, 4]),
            (4, b"BIN\0", &[5, 6, 7, 8]),
        ],
    );
    bytes.extend([0xFF; 7]);
    let read = Glb::parse(&bytes).expect("a .glb");
    assert_eq!(read.json, b"{\"a\":1} ");
    assert_eq!(read.bin, Some(&[1u8, 2, 3, 4][..]));
    // And with none, it has none.
    let none = glb::write(json, &[]);
    assert_eq!(Glb::parse(&none).unwrap().bin, None);
}

#[test]
fn a_glb_read_by_its_bytes_reads_whatever_its_header_says_while_its_chunks_are_within_them() {
    let json = br#"{"a":1} "#;
    let whole = glb::write(br#"{"a":1}"#, &[1, 2, 3, 4]);
    let with = |at: usize, word: &[u8; 4]| {
        let mut bytes = whole.clone();
        bytes[at..at + 4].copy_from_slice(word);
        bytes
    };
    let read = Glb {
        json,
        bin: Some(&[1, 2, 3, 4]),
    };
    for (what, bytes) in [
        ("whole", whole.clone()),
        ("a length past its end", with(8, &u32::MAX.to_le_bytes())),
        (
            "a length short of its buffer",
            with(8, &28u32.to_le_bytes()),
        ),
        ("a length inside its buffer", with(8, &38u32.to_le_bytes())),
        ("a length inside its JSON", with(8, &4u32.to_le_bytes())),
        ("version 1", with(4, &1u32.to_le_bytes())),
    ] {
        assert_eq!(Glb::by_file(&bytes), Ok(read), "{what}");
    }
    // The last of each kind is the one read, past any of another kind.
    let twice = by_hand(
        0,
        b"JSON",
        b"{}  ",
        &[
            (4, b"BIN\0", &[1, 2, 3, 4]),
            (4, b"XTRA", &[9; 4]),
            (8, b"JSON", json),
            (4, b"BIN\0", &[5, 6, 7, 8]),
        ],
    );
    assert_eq!(
        Glb::by_file(&twice),
        Ok(Glb {
            json,
            bin: Some(&[5, 6, 7, 8]),
        })
    );
    let refused: Vec<(&str, Vec<u8>, Error)> = vec![
        (
            "another file's first bytes",
            with(0, b"PK\x03\x04"),
            Error::NotGlb,
        ),
        (
            "its header and no chunk",
            whole[..16].to_vec(),
            Error::NoJson,
        ),
        ("no JSON chunk", with(16, b"XTRA"), Error::NoJson),
        (
            "a JSON chunk past its end",
            with(12, &u32::MAX.to_le_bytes()),
            Error::EndsEarly,
        ),
        (
            "a buffer chunk cut short",
            whole[..whole.len() - 1].to_vec(),
            Error::EndsEarly,
        ),
    ];
    for (what, bytes, why) in refused {
        assert_eq!(Glb::by_file(&bytes), Err(why), "{what}");
    }
    // Its chunks one by one, to the one cut short, and none after.
    let cut = &whole[..whole.len() - 1];
    let kinds: Vec<_> = glb::chunks(cut)
        .map(|chunk| chunk.map(|chunk| chunk.kind))
        .collect();
    assert_eq!(kinds, [Ok(glb::JSON), Err(Error::EndsEarly)]);
}

/// A file of nodes that name these children, and nothing else.
fn nodes_naming(children: &[Vec<usize>]) -> Document {
    let nodes: Vec<_> = children
        .iter()
        .map(|named| json!({"children": named}))
        .collect();
    Document::of(&json!({"nodes": nodes}))
}

/// Whether nodes naming these children are a tree or trees, by glTF's own rule: no node is
/// named twice, and the way up from each ends.
fn trees(children: &[Vec<usize>]) -> bool {
    let nodes = children.len();
    let mut named = vec![0; nodes];
    let mut above = vec![None; nodes];
    for (node, names) in children.iter().enumerate() {
        for &child in names.iter().filter(|child| **child < nodes) {
            named[child] += 1;
            above[child] = Some(node);
        }
    }
    named.iter().all(|times| *times <= 1)
        && (0..nodes).all(|node| {
            // A way up that ends has fewer steps than there are nodes.
            (0..nodes).try_fold(node, |at, _| above[at]).is_none()
        })
}

/// Checks the order [`Document::order`] gives nodes naming `children`: trees in an order
/// that is each node once, each after the one it is under, a level at a time; anything else
/// refused as a ring. Says whether they were trees.
fn ordered_or_refused(children: &[Vec<usize>]) -> bool {
    let doc = nodes_naming(children);
    let nodes = children.len();
    let parents = doc.parents();
    let trees = trees(children);
    match doc.order(&parents) {
        Err(error) => {
            assert_eq!(error, Error::Ring, "{children:?}");
            assert!(!trees, "trees were refused: {children:?}");
        }
        Ok(order) => {
            assert!(trees, "nodes that are no tree were ordered: {children:?}");
            let mut place = vec![None; nodes];
            for (at, node) in order.iter().enumerate() {
                assert_eq!(place[*node].replace(at), None, "{children:?}: twice");
            }
            assert_eq!(order.len(), nodes, "{children:?}");
            for node in 0..nodes {
                assert!(parents[node].is_none_or(|parent| place[parent] < place[node]));
            }
            // Those under none as the file lists them, then theirs as they name them.
            let mut want: Vec<usize> = (0..nodes).filter(|node| parents[*node].is_none()).collect();
            let mut next = 0;
            while next < want.len() {
                want.extend(children[want[next]].iter().filter(|child| **child < nodes));
                next += 1;
            }
            assert_eq!(order, want, "{children:?}");
            // A file with no scene shows them all, in that order.
            assert_eq!(doc.shown(&parents), order, "{children:?}");
        }
    }
    trees
}

#[test]
fn nodes_are_ordered_each_after_the_one_it_is_under_or_refused_as_a_ring() {
    // Every file of up to three nodes that each name up to two children, one past the
    // file's nodes among them.
    let (mut read, mut refused) = (0, 0);
    for nodes in 0..=3usize {
        let mut named: Vec<Vec<usize>> = vec![Vec::new()];
        for first in 0..=nodes {
            named.push(vec![first]);
            named.extend((0..=nodes).map(|second| vec![first, second]));
        }
        let mut choice = vec![0; nodes];
        loop {
            let children: Vec<Vec<usize>> = choice.iter().map(|at| named[*at].clone()).collect();
            if ordered_or_refused(&children) {
                read += 1;
            } else {
                refused += 1;
            }
            let Some(turn) = choice.iter().position(|at| at + 1 < named.len()) else {
                break;
            };
            choice[..turn].fill(0);
            choice[turn] += 1;
        }
    }
    assert_eq!(read + refused, 1 + 7 + 169 + 9261);
    assert!(
        read > 100 && refused > 100,
        "{read} read, {refused} refused"
    );

    // As many names as nodes is not each node once: node 1 named twice makes up the count
    // for node 2, under itself, which nothing leads to.
    assert!(!ordered_or_refused(&[vec![1, 1], vec![], vec![2]]));
    assert!(!ordered_or_refused(&[vec![2], vec![2], vec![], vec![3]]));
    // A file that lists each node before the one it is under is read from its last.
    let upward: Vec<Vec<usize>> = (0..2000usize)
        .map(|node| node.checked_sub(1).into_iter().collect())
        .collect();
    assert!(ordered_or_refused(&upward));
    assert_eq!(
        nodes_naming(&upward)
            .order(&nodes_naming(&upward).parents())
            .unwrap(),
        (0..2000).rev().collect::<Vec<_>>()
    );
    // Rings as long as a file is, and a node that names itself over and over, end.
    let ring: Vec<Vec<usize>> = (0..20_000).map(|node| vec![(node + 1) % 20_000]).collect();
    assert!(!ordered_or_refused(&ring));
    let mut tailed = ring.clone();
    tailed.push(vec![0]);
    assert!(!ordered_or_refused(&tailed));
    assert!(!ordered_or_refused(&[vec![0; 20_000]]));
    assert!(!ordered_or_refused(&[vec![1; 20_000], vec![]]));
}

/// Trees of up to nine nodes, listed in any order, and what one or two more names make of
/// them: a node named twice, a ring, or a name past the file's nodes.
fn named_children() -> impl Strategy<Value = Vec<Vec<usize>>> {
    (1usize..10).prop_flat_map(|nodes| {
        (
            Just((0..nodes).collect::<Vec<usize>>()).prop_shuffle(),
            proptest::collection::vec(
                proptest::option::weighted(0.8, any::<prop::sample::Index>()),
                nodes,
            ),
            proptest::collection::vec((0..nodes, 0..nodes + 1), 0..3),
        )
            .prop_map(move |(listed, above, more)| {
                let mut children = vec![Vec::new(); nodes];
                // Each hangs under one before it, or under none.
                for (node, above) in above.iter().enumerate().skip(1) {
                    if let Some(above) = above {
                        children[listed[above.index(node)]].push(listed[node]);
                    }
                }
                for (from, to) in more {
                    children[from].push(to);
                }
                children
            })
    })
}

proptest! {
    #[test]
    fn any_nodes_are_ordered_as_trees_or_refused_as_a_ring(children in named_children()) {
        ordered_or_refused(&children);
    }
}

#[test]
fn a_scene_shows_the_nodes_it_names_and_all_under_them() {
    let nodes = json!([
        {"children": [3]}, {}, {"children": [0, 9]}, {}, {"children": [1]},
    ]);
    let shown = |more: serde_json::Value| {
        let mut file = json!({"nodes": nodes});
        for (key, value) in more.as_object().unwrap() {
            file[key] = value.clone();
        }
        let doc = Document::of(&file);
        doc.shown(&doc.parents())
    };
    // No scene: those under no other as the file lists them, then theirs.
    assert_eq!(shown(json!({})), [2, 4, 0, 1, 3]);
    assert_eq!(shown(json!({"scenes": [{}]})), [2, 4, 0, 1, 3]);
    // The scene it opens on, or its first: the nodes it names that the file has, as it
    // names them, with all under them.
    let scenes = json!([{"nodes": [4, 7, 0]}, {"nodes": [2]}, {"nodes": []}]);
    assert_eq!(shown(json!({"scenes": scenes})), [4, 0, 1, 3]);
    assert_eq!(shown(json!({"scenes": scenes, "scene": 1})), [2, 0, 3]);
    assert_eq!(shown(json!({"scenes": scenes, "scene": 2})), [0usize; 0]);
    // A scene the file has not shows what a file with no scene does.
    assert_eq!(
        shown(json!({"scenes": scenes, "scene": 5})),
        [2, 4, 0, 1, 3]
    );
    // The node each is under is the last that names it.
    let twice = Document::of(&json!({"nodes": [{"children": [2]}, {"children": [2, 1]}, {}]}));
    assert_eq!(twice.parents(), [None, Some(1), Some(1)]);
    // A scene on a ring ends.
    let ring = Document::of(&json!({
        "scenes": [{"nodes": [0]}],
        "nodes": [{"children": [1]}, {"children": [0]}],
    }));
    assert!(ring.shown(&ring.parents()).len() <= 4);
}

#[test]
fn a_primitives_corners_make_the_triangles_its_mode_says() {
    let primitive = |mode: serde_json::Value| {
        let file = json!({"meshes": [{"primitives": [{"mode": mode}]}]});
        Document::of(&file).meshes[0].primitives[0].triangles()
    };
    assert_eq!(primitive(json!(null)), Some(Triangles::List));
    assert_eq!(primitive(json!("5")), Some(Triangles::List));
    assert_eq!(primitive(json!(4)), Some(Triangles::List));
    assert_eq!(primitive(json!(5)), Some(Triangles::Strip));
    assert_eq!(primitive(json!(6)), Some(Triangles::Fan));
    // Points, lines, a loop and a strip of them, and what glTF has no name for.
    for mode in [0, 1, 2, 3, 7, u64::MAX] {
        assert_eq!(primitive(json!(mode)), None, "mode {mode}");
    }

    let corners = [7, 8, 9, 10, 11, 12, 13];
    assert_eq!(Triangles::List.of(&corners), [[7, 8, 9], [10, 11, 12]]);
    // glTF 2.0 §3.7.2.1: every other triangle of a strip names its last two the other way.
    assert_eq!(
        Triangles::Strip.of(&corners),
        [
            [7, 8, 9],
            [8, 10, 9],
            [9, 10, 11],
            [10, 12, 11],
            [11, 12, 13]
        ]
    );
    assert_eq!(
        Triangles::Fan.of(&corners),
        [[7, 8, 9], [7, 9, 10], [7, 10, 11], [7, 11, 12], [7, 12, 13]]
    );
    for triangles in [Triangles::List, Triangles::Strip, Triangles::Fan] {
        for few in 0..3 {
            assert_eq!(
                triangles.of(&corners[..few]),
                [[0u32; 3]; 0],
                "{triangles:?}"
            );
        }
        assert_eq!(triangles.of(&corners[..3]), [[7, 8, 9]], "{triangles:?}");
    }
}

/// A file's buffers, in order.
type Buffers<'a> = &'a [&'a [u8]];

/// A file of one buffer of `bin` with `accessors` onto `views` of it.
fn document(views: serde_json::Value, accessors: serde_json::Value) -> Document {
    Document::of(&json!({
        "buffers": [{"byteLength": 64}],
        "bufferViews": views,
        "accessors": accessors,
    }))
}

#[test]
fn an_accessor_that_does_not_read_is_refused_and_says_why() {
    let bin = [0u8; 64];
    let view = json!([{"buffer": 0, "byteOffset": 0, "byteLength": 48}]);
    let floats = |more: serde_json::Value| {
        let mut accessor =
            json!({"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"});
        for (key, value) in more.as_object().unwrap() {
            accessor[key] = value.clone();
        }
        json!([accessor])
    };
    let (one, empty, none): (Buffers, Buffers, Buffers) = (&[&bin], &[&[]], &[]);
    let cases: Vec<(&str, Document, Buffers, Named, Error)> = vec![
        (
            "not named by a number",
            document(view.clone(), floats(json!({}))),
            one,
            Named(None),
            Error::NoAccessor,
        ),
        (
            "not in the file",
            document(view.clone(), floats(json!({}))),
            one,
            Named(Some(1)),
            Error::NoAccessor,
        ),
        (
            "one element past its view",
            document(view.clone(), floats(json!({"count": 5}))),
            one,
            Named(Some(0)),
            Error::PastView,
        ),
        (
            "past its view by its offset",
            document(view.clone(), floats(json!({"byteOffset": 4}))),
            one,
            Named(Some(0)),
            Error::PastView,
        ),
        (
            "an offset past its view",
            document(view.clone(), floats(json!({"byteOffset": 1_000_000}))),
            one,
            Named(Some(0)),
            Error::StartPastView,
        ),
        (
            "so many that count times stride overflows",
            document(view.clone(), floats(json!({"count": u64::MAX}))),
            one,
            Named(Some(0)),
            Error::PastView,
        ),
        (
            "a stride that overflows",
            document(
                json!([{"buffer": 0, "byteLength": 48, "byteStride": u64::MAX}]),
                floats(json!({"count": 2})),
            ),
            one,
            Named(Some(0)),
            Error::PastView,
        ),
        (
            "a view past its buffer",
            document(
                json!([{"buffer": 0, "byteOffset": 32, "byteLength": 48}]),
                floats(json!({})),
            ),
            one,
            Named(Some(0)),
            Error::ViewPastBuffer,
        ),
        (
            "a view whose end overflows",
            document(
                json!([{"buffer": 0, "byteOffset": u64::MAX, "byteLength": 48}]),
                floats(json!({})),
            ),
            one,
            Named(Some(0)),
            Error::ViewPastBuffer,
        ),
        (
            "a view of a buffer of no bytes",
            document(view.clone(), floats(json!({}))),
            empty,
            Named(Some(0)),
            Error::ViewPastBuffer,
        ),
        (
            "a view of a buffer the file does not have",
            document(view.clone(), floats(json!({}))),
            none,
            Named(Some(0)),
            Error::NoBuffer,
        ),
        (
            "no view",
            document(view.clone(), floats(json!({"bufferView": null}))),
            one,
            Named(Some(0)),
            Error::NoView,
        ),
        (
            "sparse, with indices past its count",
            document(
                view.clone(),
                floats(
                    json!({"sparse": {"count": 1, "indices": {"bufferView": 0, "componentType": 5125}, "values": {"bufferView": 0}}}),
                ),
            ),
            one,
            Named(Some(0)),
            Error::Sparse,
        ),
        (
            "a component of no kind",
            document(view.clone(), floats(json!({"componentType": 5124}))),
            one,
            Named(Some(0)),
            Error::NoComponentType,
        ),
        (
            "a type that is not read",
            document(view.clone(), floats(json!({"type": "MAT3"}))),
            one,
            Named(Some(0)),
            Error::NoShape,
        ),
    ];
    for (what, doc, buffers, accessor, why) in cases {
        assert_eq!(
            doc.elements(accessor, buffers, Bound::View).err(),
            Some(why),
            "{what}"
        );
    }
}

#[test]
fn an_accessor_held_to_its_buffer_reads_past_its_view_and_not_past_its_buffer() {
    let bin = [0u8; 64];
    let one: Buffers = &[&bin];
    let doc = |view: serde_json::Value, more: serde_json::Value| {
        let mut accessor =
            json!({"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"});
        for (key, value) in more.as_object().unwrap() {
            accessor[key] = value.clone();
        }
        document(json!([view]), json!([accessor]))
    };
    let view = json!({"buffer": 0, "byteLength": 48});
    let reads = [
        ("within its view", doc(view.clone(), json!({})), 4),
        (
            "longer than its view",
            doc(view.clone(), json!({"count": 5})),
            5,
        ),
        (
            "within its buffer, its view past it",
            doc(
                json!({"buffer": 0, "byteOffset": 16, "byteLength": 64}),
                json!({}),
            ),
            4,
        ),
        (
            "its view of no length",
            doc(json!({"buffer": 0}), json!({})),
            4,
        ),
        (
            "none, past its view",
            doc(view.clone(), json!({"count": 0, "byteOffset": 1_000})),
            0,
        ),
        (
            "none, its view past its buffer",
            doc(
                json!({"buffer": 0, "byteOffset": u64::MAX}),
                json!({"count": 0}),
            ),
            0,
        ),
    ];
    for (what, doc, count) in reads {
        let read = doc.elements(Named(Some(0)), one, Bound::Buffer);
        assert_eq!(read.map(|read| read.len()), Ok(count), "{what}");
    }
    let refused = [
        (
            "one element past its buffer",
            doc(view.clone(), json!({"count": 6})),
            Error::BufferEndsEarly,
        ),
        (
            "a start past its buffer",
            doc(view.clone(), json!({"byteOffset": 64})),
            Error::BufferEndsEarly,
        ),
        (
            "a start that overflows",
            doc(
                json!({"buffer": 0, "byteOffset": u64::MAX}),
                json!({"byteOffset": 1}),
            ),
            Error::BufferEndsEarly,
        ),
        (
            "so many that count times stride overflows",
            doc(view.clone(), json!({"count": u64::MAX})),
            Error::BufferEndsEarly,
        ),
        (
            "no view",
            doc(view.clone(), json!({"bufferView": 1})),
            Error::NoView,
        ),
        (
            "no buffer",
            doc(json!({"buffer": 1}), json!({})),
            Error::NoBuffer,
        ),
    ];
    for (what, doc, why) in refused {
        let read = doc.elements(Named(Some(0)), one, Bound::Buffer);
        assert_eq!(read.err(), Some(why), "{what}");
    }
}

#[test]
fn an_accessor_reads_its_elements_at_their_stride_as_its_kind_says() {
    // Two corners of a position and a normal each, then two shorts read as shares.
    let mut bin = Vec::new();
    for value in [
        1.0f32, 2.0, 3.0, 0.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0, 1.0, 0.0,
    ] {
        bin.extend(value.to_le_bytes());
    }
    bin.extend(65535u16.to_le_bytes());
    bin.extend(0u16.to_le_bytes());
    bin.extend((-32767i16).to_le_bytes());
    bin.extend((-32768i16).to_le_bytes());
    let doc = document(
        json!([
            {"buffer": 0, "byteLength": 48, "byteStride": 24},
            {"buffer": 0, "byteOffset": 48, "byteLength": 8},
        ]),
        json!([
            {"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 2, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 2, "type": "SCALAR", "normalized": true},
            {"bufferView": 1, "byteOffset": 4, "componentType": 5122, "count": 2, "type": "SCALAR", "normalized": true},
        ]),
    );
    let buffers = [bin.as_slice()];
    let read = |index: usize, normalize: bool| {
        doc.elements(Named(Some(index)), &buffers, Bound::View)
            .unwrap()
            .numbers(normalize)
    };
    assert_eq!(read(0, false), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(read(1, false), [0.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    assert_eq!(read(2, true), [1.0, 0.0]);
    assert_eq!(read(2, false), [65535.0, 0.0]);
    assert_eq!(read(3, true), [-1.0, -1.0]);
    let shorts = doc.elements(Named(Some(2)), &buffers, Bound::View).unwrap();
    assert!(shorts.normalized() && shorts.component() == Component::U16);
    assert_eq!(
        shorts
            .iter()
            .map(|element| shorts.component().index(element))
            .collect::<Vec<_>>(),
        [Some(65535), Some(0)]
    );
}

proptest! {
    /// Any bytes give a `.glb`'s JSON and buffer within the length its header says, or are
    /// refused: none panic.
    #[test]
    fn any_bytes_read_within_their_length_or_are_refused(
        bytes in proptest::collection::vec(any::<u8>(), 0..96),
        header in proptest::option::of((0u32..120, 0u32..120, 0u32..120)),
    ) {
        let mut bytes = bytes;
        if let Some((total, json, bin)) = header {
            // Most random bytes are refused at the magic: make some of them nearly whole.
            let mut head = b"glTF".to_vec();
            head.extend(2u32.to_le_bytes());
            head.extend(total.to_le_bytes());
            head.extend(json.to_le_bytes());
            head.extend(b"JSON");
            let at = 20 + json as usize;
            if bytes.len() + 20 >= at + 8 {
                let mut rest = bytes.clone();
                rest.splice(json as usize..json as usize, bin.to_le_bytes().into_iter().chain(*b"BIN\0"));
                bytes = rest;
            }
            head.extend(bytes);
            bytes = head;
        }
        if let Ok(read) = Glb::parse(&bytes) {
            let total = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            let within = |part: &[u8]| {
                let start = part.as_ptr() as usize - bytes.as_ptr() as usize;
                start + part.len() <= total
            };
            prop_assert!(within(read.json));
            prop_assert!(read.bin.is_none_or(within));
        }
    }

    /// A `.glb` written reads back as its JSON and buffer, padded to four bytes.
    #[test]
    fn a_glb_written_reads_back(
        json in proptest::collection::vec(any::<u8>(), 0..40),
        bin in proptest::collection::vec(any::<u8>(), 0..40),
    ) {
        let file = glb::write(&json, &bin);
        prop_assert_eq!(file.len() % 4, 0);
        let read = Glb::parse(&file).unwrap();
        prop_assert_eq!(&read.json[..json.len()], &json[..]);
        prop_assert!(read.json[json.len()..].iter().all(|byte| *byte == b' '));
        prop_assert_eq!(read.json.len(), json.len().next_multiple_of(4));
        match read.bin {
            None => prop_assert!(bin.is_empty()),
            Some(read) => {
                prop_assert_eq!(&read[..bin.len()], &bin[..]);
                prop_assert!(read[bin.len()..].iter().all(|byte| *byte == 0));
            }
        }
    }

    /// Elements are each within their bytes, or refused: never read past them.
    #[test]
    fn elements_lie_within_their_bytes_or_are_refused(
        length in 0usize..64,
        count in prop_oneof![0usize..20, Just(usize::MAX)],
        stride in prop_oneof![0usize..40, Just(usize::MAX)],
        component in prop_oneof![
            Just(Component::I8), Just(Component::U8), Just(Component::I16),
            Just(Component::U16), Just(Component::U32), Just(Component::F32),
        ],
        across in prop_oneof![Just(1usize), Just(2), Just(3), Just(4), Just(16)],
    ) {
        let bytes = vec![7u8; length];
        if let Ok(elements) = Elements::new(&bytes, count, stride, component, across, true) {
            prop_assert_eq!(elements.iter().count(), count);
            prop_assert!(elements.iter().all(|element| element.len() == component.width() * across));
            prop_assert_eq!(elements.numbers(true).len(), count * across);
        }
        // Those of them that lie whole within the bytes: as many as one more would not.
        let prefix = Elements::prefix(&bytes, count, stride, component, across, true);
        prop_assert!(prefix.len() <= count);
        prop_assert!(Elements::new(&bytes, prefix.len(), stride, component, across, true).is_ok());
        prop_assert!(
            prefix.len() == count
                || Elements::new(&bytes, prefix.len() + 1, stride, component, across, true).is_err()
        );
        prop_assert!(prefix.iter().all(|element| element.len() == component.width() * across));
    }
}

/// One accessor of a mesh as it is generated: its kind, how many numbers an element is, whether
/// it is normalized, and its numbers, each as written.
#[derive(Clone, Debug)]
struct Generated {
    component: Component,
    across: usize,
    normalized: bool,
    /// Each number's bits, as many as its kind holds.
    bits: Vec<u32>,
}

impl Generated {
    /// The number `bits` are, as glTF says a reader takes it: a float as it is, a whole number
    /// as it is or, normalized, `max(c / most, -1)`.
    fn number(&self, bits: u32) -> f64 {
        let (value, most) = match self.component {
            Component::I8 => (f64::from(bits as u8 as i8), 127.0),
            Component::U8 => (f64::from(bits as u8), 255.0),
            Component::I16 => (f64::from(bits as u16 as i16), 32767.0),
            Component::U16 => (f64::from(bits as u16), 65535.0),
            Component::U32 => (f64::from(bits), 4294967295.0),
            Component::F32 => return f64::from(f32::from_bits(bits)),
        };
        if self.normalized {
            (value / most).max(-1.0)
        } else {
            value
        }
    }

    fn gl(&self) -> u32 {
        match self.component {
            Component::I8 => 5120,
            Component::U8 => 5121,
            Component::I16 => 5122,
            Component::U16 => 5123,
            Component::U32 => 5125,
            Component::F32 => 5126,
        }
    }
}

/// glTF's name for an element of `across` numbers.
fn shape(across: usize) -> &'static str {
    match across {
        1 => "SCALAR",
        2 => "VEC2",
        3 => "VEC3",
        4 => "VEC4",
        _ => "MAT4",
    }
}

/// Up to three accessors of one count (at least one) of elements, each of any kind, across and
/// normalization; finite floats.
fn generated() -> impl Strategy<Value = (usize, Vec<Generated>)> {
    let kind = prop_oneof![
        Just(Component::I8),
        Just(Component::U8),
        Just(Component::I16),
        Just(Component::U16),
        Just(Component::U32),
        Just(Component::F32),
    ];
    let across = prop_oneof![Just(1usize), Just(2), Just(3), Just(4), Just(16)];
    (1usize..6).prop_flat_map(move |count| {
        let one = (kind.clone(), across.clone(), any::<bool>()).prop_flat_map(
            move |(component, across, normalized)| {
                let number = match component {
                    Component::F32 => (-1e6f32..1e6).prop_map(f32::to_bits).boxed(),
                    _ => any::<u32>().boxed(),
                };
                proptest::collection::vec(number, count * across).prop_map(move |bits| Generated {
                    component,
                    across,
                    normalized: normalized && component != Component::F32,
                    bits,
                })
            },
        );
        (Just(count), proptest::collection::vec(one, 1..4))
    })
}

proptest! {
    /// Any bytes give chunks within them, or are refused: none panic.
    #[test]
    fn any_bytes_read_by_their_chunks_or_are_refused(
        bytes in proptest::collection::vec(any::<u8>(), 0..96),
    ) {
        let mut bytes = bytes;
        bytes.splice(0..0, *b"glTF");
        let _ = glb::chunks(&bytes).count();
        let _ = Glb::by_file(&bytes);
    }

    /// A mesh written as glTF writes one, its accessors packed side by side in one view at a
    /// stride padded to four bytes and more, or each in a view of its own after padding,
    /// reads back as exactly the numbers written, by a `.glb` read either way and an accessor
    /// held to either bound.
    #[test]
    fn a_mesh_written_well_reads_back_as_its_numbers(
        (count, accessors) in generated(),
        interleaved in any::<bool>(),
        pad in 0usize..3,
        lead in 0usize..3,
    ) {
        let size = |told: &Generated| told.component.width() * told.across;
        let write = |bin: &mut Vec<u8>, told: &Generated, element: usize| {
            for &bits in &told.bits[element * told.across..][..told.across] {
                bin.extend(&bits.to_le_bytes()[..told.component.width()]);
            }
        };
        let mut bin = vec![0xAB; lead * 4];
        let (mut views, mut json) = (Vec::new(), Vec::new());
        if interleaved {
            let mut offsets = Vec::new();
            let mut stride = 0usize;
            for told in &accessors {
                // Each element starts on its kind's width, as glTF says.
                stride = stride.next_multiple_of(told.component.width());
                offsets.push(stride);
                stride += size(told);
            }
            let stride = stride.next_multiple_of(4) + 4 * pad;
            let start = bin.len();
            for element in 0..count {
                for (told, offset) in accessors.iter().zip(&offsets) {
                    bin.resize(start + element * stride + offset, 0xCD);
                    write(&mut bin, told, element);
                }
            }
            bin.resize(start + count * stride, 0xCD);
            views.push(json!({"buffer": 0, "byteOffset": start, "byteLength": count * stride, "byteStride": stride}));
            for (told, offset) in accessors.iter().zip(&offsets) {
                json.push(json!({"bufferView": 0, "byteOffset": offset, "componentType": told.gl(), "count": count, "type": shape(told.across), "normalized": told.normalized}));
            }
        } else {
            for told in &accessors {
                bin.resize(bin.len().next_multiple_of(4) + 4 * pad, 0xCD);
                let start = bin.len();
                for element in 0..count {
                    write(&mut bin, told, element);
                }
                views.push(json!({"buffer": 0, "byteOffset": start, "byteLength": bin.len() - start}));
                json.push(json!({"bufferView": views.len() - 1, "componentType": told.gl(), "count": count, "type": shape(told.across), "normalized": told.normalized}));
            }
        }
        let text = json!({"buffers": [{"byteLength": bin.len()}], "bufferViews": views, "accessors": json}).to_string();
        let file = glb::write(text.as_bytes(), &bin);
        for read in [Glb::parse(&file).unwrap(), Glb::by_file(&file).unwrap()] {
            let doc = Document::of(&serde_json::from_slice(read.json).unwrap());
            let buffers = [read.bin.unwrap_or_default()];
            for bound in [Bound::View, Bound::Buffer] {
                for (index, told) in accessors.iter().enumerate() {
                    let elements = doc.elements(Named(Some(index)), &buffers, bound).unwrap();
                    prop_assert_eq!(elements.len(), count);
                    prop_assert_eq!(elements.component(), told.component);
                    prop_assert_eq!(elements.across(), told.across);
                    let want: Vec<u64> = told.bits.iter().map(|bits| told.number(*bits).to_bits()).collect();
                    let got: Vec<u64> = elements.numbers(told.normalized).iter().map(|n| n.to_bits()).collect();
                    prop_assert_eq!(got, want);
                }
            }
        }
    }
}
