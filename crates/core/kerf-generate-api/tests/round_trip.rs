//! What Kerf writes of the API reads back as what it wrote.

use kerf_generate_api::{GenerateRequest, ModelSpec, Moves, Region, Signal};
use proptest::prelude::*;
use serde_json::{Map, Value};

fn file() -> impl Strategy<Value = String> {
    "/[a-z ]{1,8}/[a-z]{1,8}\\.(mp4|png)"
}

fn name() -> impl Strategy<Value = String> {
    "[a-z][a-z0-9_]{0,8}"
}

fn number() -> impl Strategy<Value = f64> {
    (0u32..10_000).prop_map(|whole| f64::from(whole) / 16.0)
}

fn request() -> impl Strategy<Value = GenerateRequest> {
    (
        (name(), ".{0,40}", proptest::option::of(file())),
        proptest::collection::vec((name(), file()), 0..3),
        (
            proptest::option::of(file()),
            proptest::collection::vec(file(), 0..3),
            proptest::option::of(number()),
            proptest::option::of((1u32..4000, 1u32..4000)),
            proptest::option::of(any::<u64>()),
        ),
        (
            proptest::collection::vec(
                (name(), number(), proptest::collection::vec(number(), 0..4)),
                0..2,
            ),
            proptest::collection::vec((".{0,10}", file()), 0..2),
            proptest::collection::btree_map(name(), ".{0,10}", 0..3),
            proptest::option::of(number()),
        ),
    )
        .prop_map(
            |(
                (model, prompt, guide),
                guides,
                (first, references, seconds, size, seed),
                (signals, regions, more, from),
            )| {
                // A JSON object holds a guide's name once.
                let mut guides = guides;
                guides.sort_by(|a, b| a.0.cmp(&b.0));
                guides.dedup_by(|a, b| a.0 == b.0);
                GenerateRequest {
                    version: 1,
                    model,
                    prompt,
                    guide,
                    guides,
                    first,
                    last: None,
                    references,
                    seconds,
                    size: size.map(|(width, height)| [width, height]),
                    seed,
                    signals: signals
                        .into_iter()
                        .map(|(name, rate, values)| Signal { name, rate, values })
                        .collect(),
                    moves: vec![Moves {
                        name: "crate".into(),
                        rate: 16.0,
                        frame: (640, 360),
                        places: vec![Some([0.5, 0.25, 0.125, 0.0625]), None],
                    }],
                    regions: regions
                        .into_iter()
                        .map(|(prompt, mask)| Region { prompt, mask })
                        .collect(),
                    more,
                    out: "out.mp4".into(),
                    from,
                }
            },
        )
}

fn spec() -> impl Strategy<Value = ModelSpec> {
    (
        proptest::option::of(".{0,20}"),
        proptest::option::of((1u32..4000, 1u32..4000)),
        proptest::option::of(number().prop_filter("above 0", |n| *n > 0.0)),
        proptest::option::of(number().prop_filter("above 0", |n| *n > 0.0)),
        proptest::option::of((
            proptest::sample::subsequence(
                vec![
                    "guide",
                    "first",
                    "last",
                    "ref",
                    "signal",
                    "moves",
                    "regions",
                    "guide_depth",
                ],
                0..4,
            ),
            // What a later Kerf may hand a model, which this one keeps as said.
            proptest::collection::vec(name(), 0..2),
        )),
        proptest::collection::btree_map(name(), number(), 0..3),
        proptest::collection::btree_map("x_[a-z]{1,6}", ".{0,6}", 0..2),
    )
        .prop_map(
            |(about, size, rate, seconds, reads, more, other)| ModelSpec {
                about,
                size,
                rate,
                seconds,
                reads: reads.map(|(known, later)| {
                    known.into_iter().map(str::to_owned).chain(later).collect()
                }),
                more: more
                    .into_iter()
                    .map(|(k, v)| (k, Value::from(v)))
                    .collect::<Map<_, _>>(),
                other: other
                    .into_iter()
                    .map(|(k, v)| (k, Value::from(v)))
                    .collect::<Map<_, _>>(),
            },
        )
}

proptest! {
    #[test]
    fn a_request_reads_back_as_it_was_written(request in request()) {
        let written = request.file().unwrap();
        let read: GenerateRequest = serde_json::from_slice(&written).unwrap();
        prop_assert_eq!(&read, &request);
        prop_assert_eq!(read.files(), request.files());
    }

    #[test]
    fn what_a_model_takes_reads_back_as_it_was_said(spec in spec()) {
        let read = ModelSpec::parse(&serde_json::to_value(&spec).unwrap()).unwrap();
        prop_assert_eq!(&read, &spec);
    }
}

/// A model that says it reads something this Kerf never hands it, as a later Kerf may, is read
/// with the name kept as it said it; a name that cannot be a read at all is refused.
#[test]
fn a_model_that_reads_what_this_kerf_does_not_hand_is_still_read() {
    let later = serde_json::json!({"reads": ["guide", "guide_depth", "audio_bed"]});
    let spec = ModelSpec::parse(&later).expect("it is read");
    assert_eq!(spec.unknown_reads(), ["audio_bed"]);

    for wrong in [
        serde_json::json!(["Guide Depth"]),
        serde_json::json!(["guide", 3]),
        serde_json::json!("guide"),
    ] {
        let said = ModelSpec::parse(&serde_json::json!({ "reads": wrong }));
        assert!(said.is_err(), "{wrong} read as {said:?}");
    }
}

mod posterior_v2 {
    //! Posterior v2 as Kerf writes it reads back as written: halves, Stream C deltas, and
    //! every container, bit for bit.

    use kerf_generate_api::kpb2::{
        self, Container, CrossTimeHoldout, Data, HoldoutTarget, Kind, Kpb2Error, Kpb2Manifest,
        PartialExposure, RequestManifest, ResponseManifest, TensorOut, ALIGN,
    };
    use kerf_generate_api::posterior::{
        f16_from_f32, f32_from_f16, merge_diff, merge_patch, tensor_spec, Camera, Clock,
        Continuity, Dtype, Intrinsics, Pose, StreamC, VisibleEntity,
    };
    use proptest::prelude::*;
    use serde_json::{Map, Value};

    type Tensor = (String, Dtype, [u32; 4], Vec<u8>);

    fn stream_c(frame: u32, continuity: Continuity) -> StreamC {
        StreamC {
            camera: Camera {
                intrinsics: Intrinsics {
                    fx: 50.0,
                    fy: 50.0,
                    cx: 2.0,
                    cy: 1.0,
                    width: 4,
                    height: 2,
                },
                world_from_camera: Pose {
                    rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                    translation_m: [0.0, 0.0, -f64::from(frame)],
                },
                focus_distance_m: Some(3.5),
                f_stop: None,
                shutter_s: Some(0.02),
            },
            clock: Clock {
                time_flicks: i64::from(frame) * 29_400_000,
                dt_flicks: 29_400_000,
                speed_ratio: 1.0,
                shot_id: "s1".into(),
                continuity,
                transition_alpha: None,
            },
            lighting: Default::default(),
            entities: vec![VisibleEntity {
                inst_id: 7,
                velocity: Default::default(),
                dirty: frame == 0,
                ref_hash: None,
            }],
            audio_window: None,
            paired_refs: Vec::new(),
            policy: Default::default(),
            extra: Map::new(),
        }
    }

    /// A tensor of the catalog, or of a model's own, and bytes of its shape.
    fn tensor() -> impl Strategy<Value = Tensor> {
        let named = prop_oneof![
            Just("direct_radiance"),
            Just("depth"),
            Just("world_xyz"),
            Just("entity_id"),
            Just("obs_count"),
            Just("exposure_mask"),
            Just("x_model_own"),
        ];
        (named, 1u32..3, 1u32..5, 1u32..6, 1u32..5, any::<u64>()).prop_map(
            |(name, frames, height, width, channels, seed)| {
                let (dtype, channels) = match tensor_spec(name) {
                    Some(spec) => (spec.dtype, spec.channels),
                    None => (Dtype::U16, channels),
                };
                let shape = [frames, height, width, channels];
                let length = kpb2::byte_length(dtype, shape).unwrap() as usize;
                let mut state = seed | 1;
                let bytes = (0..length)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect();
                (name.to_owned(), dtype, shape, bytes)
            },
        )
    }

    fn file(tensors: &[Tensor], frames: u32) -> (Kpb2Manifest, Vec<u8>) {
        let manifest = Kpb2Manifest {
            frames,
            size: [4, 2],
            tensors: Vec::new(),
            stream_c: (0..frames)
                .map(|frame| stream_c(frame, Continuity::Continuous))
                .collect(),
            cross_time_holdout: None,
            extra: Map::new(),
        };
        let out: Vec<TensorOut<'_>> = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| TensorOut {
                name,
                dtype: *dtype,
                shape: *shape,
                data: Data::Inline(bytes),
            })
            .collect();
        let bytes = kpb2::encode(
            Kind::File,
            0,
            Continuity::Continuous,
            kpb2::manifest_object(&manifest).unwrap(),
            &out,
            true,
        )
        .unwrap();
        (manifest, bytes)
    }

    fn unique(tensors: Vec<Tensor>) -> Vec<Tensor> {
        let mut seen = Vec::new();
        tensors
            .into_iter()
            .filter(|(name, ..)| {
                let first = !seen.contains(name);
                seen.push(name.clone());
                first
            })
            .collect()
    }

    /// A JSON value with no `null` inside an object, which a merge patch cannot say.
    fn json() -> impl Strategy<Value = Value> {
        let leaf = prop_oneof![
            any::<bool>().prop_map(Value::from),
            (-1000i64..1000).prop_map(Value::from),
            "[a-z]{0,4}".prop_map(Value::from),
        ];
        leaf.prop_recursive(3, 24, 4, |inner| {
            prop_oneof![
                proptest::collection::vec(inner.clone(), 0..3).prop_map(Value::from),
                proptest::collection::btree_map("[a-c]", inner, 0..4)
                    .prop_map(|members| Value::Object(members.into_iter().collect())),
            ]
        })
    }

    #[test]
    fn every_half_reads_back_as_the_same_half() {
        for half in 0..=u16::MAX {
            let float = f32_from_f16(half);
            if float.is_nan() {
                assert!(f32_from_f16(f16_from_f32(float)).is_nan(), "{half:#06x}");
            } else {
                assert_eq!(f16_from_f32(float), half, "{half:#06x} read as {float}");
            }
        }
    }

    proptest! {
        #[test]
        fn a_float_becomes_its_nearest_half(value in -70_000.0f32..70_000.0) {
            let half = f16_from_f32(value);
            let near = f64::from(f32_from_f16(half));
            for other in [half.wrapping_sub(1), half.wrapping_add(1), half ^ 0x8000] {
                let far = f64::from(f32_from_f16(other));
                if far.is_finite() && near.is_finite() {
                    prop_assert!(
                        (f64::from(value) - near).abs() <= (f64::from(value) - far).abs(),
                        "{} became {} and {} is nearer", value, near, far
                    );
                }
            }
        }

        #[test]
        fn a_stream_c_delta_makes_the_old_into_the_new(old in json(), new in json()) {
            let mut made = old.clone();
            merge_patch(&mut made, &merge_diff(&old, &new));
            prop_assert_eq!(made, new);
        }

        #[test]
        fn a_file_reads_back_bit_for_bit_with_every_tensor_on_64_bytes(
            tensors in proptest::collection::vec(tensor(), 0..5),
            frames in 1u32..3,
        ) {
            let tensors = unique(tensors);
            let (manifest, bytes) = file(&tensors, frames);
            prop_assert_eq!(bytes.len() as u64 % ALIGN, 0);
            let read = Container::parse(&bytes, Kind::File).unwrap();
            read.verify_hashes().unwrap();
            prop_assert_eq!(read.entries.len(), tensors.len());
            for (name, dtype, shape, data) in &tensors {
                let view = read.tensor(name).unwrap();
                prop_assert_eq!(view.entry.dtype, *dtype);
                prop_assert_eq!(view.entry.shape, *shape);
                prop_assert_eq!(view.data.unwrap(), &data[..]);
                let at = read.header.data_offset + view.entry.offset.unwrap();
                prop_assert_eq!(at % ALIGN, 0);
                // In place: the tensor's bytes are the file's own, not a copy.
                prop_assert_eq!(view.data.unwrap().as_ptr(), bytes[at as usize..].as_ptr());
            }
            let said: Kpb2Manifest = read.manifest_as().unwrap();
            prop_assert_eq!(said.stream_c, manifest.stream_c);
            // Written again from what was read, it is the same bytes.
            let again: Vec<TensorOut<'_>> = read
                .tensors()
                .map(|view| TensorOut {
                    name: &view.entry.name,
                    dtype: view.entry.dtype,
                    shape: view.entry.shape,
                    data: Data::Inline(view.data.unwrap()),
                })
                .collect();
            let rewritten = kpb2::encode(
                Kind::File,
                0,
                Continuity::Continuous,
                read.manifest.clone(),
                &again,
                true,
            )
            .unwrap();
            prop_assert_eq!(rewritten, bytes);
        }

        #[test]
        fn a_changed_container_is_read_or_refused_and_never_panics(
            which in 0usize..3,
            leaf in any::<prop::sample::Index>(),
            value in leaf_value(),
            change_manifest in any::<bool>(),
            header in proptest::option::of((0usize..HEADER_FIELDS.len(), any::<u64>())),
            flips in proptest::collection::vec((any::<prop::sample::Index>(), 1u8..=255), 0..4),
            cut in proptest::option::of(any::<prop::sample::Index>()),
        ) {
            let (kind, written) = written().swap_remove(which);
            let mut bytes = if change_manifest {
                with_manifest_leaf(&written, kind, &leaf, value)
            } else {
                written
            };
            if let Some((field, said)) = header {
                let (at, width) = HEADER_FIELDS[field];
                bytes[at..at + width].copy_from_slice(&said.to_le_bytes()[..width]);
            }
            for (at, flip) in &flips {
                let at = at.index(bytes.len());
                bytes[at] ^= flip;
            }
            if let Some(cut) = cut {
                bytes.truncate(cut.index(bytes.len() + 1));
            }
            read_every_way(&bytes, kind);
        }
    }

    /// Where the header's fields are, and how many bytes each is.
    const HEADER_FIELDS: [(usize, usize); 9] = [
        (4, 4),
        (8, 8),
        (16, 8),
        (24, 8),
        (32, 8),
        (40, 8),
        (48, 8),
        (56, 1),
        (60, 4),
    ];

    /// A value a manifest might be changed to hold.
    fn leaf_value() -> impl Strategy<Value = Value> {
        prop_oneof![
            any::<u64>().prop_map(Value::from),
            any::<i64>().prop_map(Value::from),
            (-2i64..80).prop_map(Value::from),
            any::<f64>().prop_map(
                |value| serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
            ),
            "[a-z_0-9]{0,10}".prop_map(Value::from),
            Just(Value::Null),
            any::<bool>().prop_map(Value::from),
            Just(serde_json::json!([0, 1, 2, 3])),
            Just(serde_json::json!([u32::MAX, u32::MAX, u32::MAX, u32::MAX])),
            Just(serde_json::json!([])),
            Just(serde_json::json!({})),
        ]
    }

    /// One container of each kind as Kerf writes it: a training file with a holdout, a request
    /// frame naming a slab, and a response frame.
    fn written() -> Vec<(Kind, Vec<u8>)> {
        let mut source: Vec<i32> = vec![-1; 3 * 8];
        source[8..16].copy_from_slice(&[0, 2, 0, 2, -1, 0, -1, 2]);
        let file = holdout_file(&source, vec![0, 2]);
        let radiance: Vec<u8> = (0..24u8).collect();
        let slab = kpb2::sha256(b"a plate");
        let request = kpb2::encode(
            Kind::Request,
            3,
            Continuity::Cut,
            kpb2::manifest_object(&RequestManifest {
                stream_c: serde_json::to_value(stream_c(3, Continuity::Cut)).unwrap(),
                tensors: Vec::new(),
                extra: Map::new(),
            })
            .unwrap(),
            &[
                TensorOut {
                    name: "direct_radiance",
                    dtype: Dtype::F16,
                    shape: [1, 1, 4, 3],
                    data: Data::Inline(&radiance),
                },
                TensorOut {
                    name: "footage_rgb",
                    dtype: Dtype::F16,
                    shape: [1, 1, 4, 3],
                    data: Data::Slab(&slab),
                },
            ],
            false,
        )
        .unwrap();
        let response = kpb2::encode(
            Kind::Response,
            3,
            Continuity::Cut,
            kpb2::manifest_object(&ResponseManifest {
                elapsed_ms: 1.5,
                observed_consistency_rms: Some(0.0),
                error: None,
                surface_memory_delta: None,
                tensors: Vec::new(),
                extra: Map::new(),
            })
            .unwrap(),
            &[TensorOut {
                name: "hdr_linear_rgb",
                dtype: Dtype::F16,
                shape: [1, 1, 4, 3],
                data: Data::Inline(&radiance),
            }],
            true,
        )
        .unwrap();
        vec![
            (Kind::File, file),
            (Kind::Request, request),
            (Kind::Response, response),
        ]
    }

    /// Every place in `value` a leaf is, as a JSON pointer.
    fn leaves(value: &Value, at: String, found: &mut Vec<String>) {
        match value {
            Value::Object(members) => {
                for (key, member) in members {
                    leaves(member, format!("{at}/{key}"), found);
                }
            }
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    leaves(item, format!("{at}/{index}"), found);
                }
            }
            _ => {}
        }
        found.push(at);
    }

    /// `written` with one place of its manifest (its tensor entries too) holding `value`, the
    /// header and the data moved to fit, as a writer that wrote it so would have.
    fn with_manifest_leaf(
        written: &[u8],
        kind: Kind,
        leaf: &prop::sample::Index,
        value: Value,
    ) -> Vec<u8> {
        let read = Container::parse(written, kind).unwrap();
        let mut manifest: Value = read.manifest_as().unwrap();
        let mut found = Vec::new();
        leaves(&manifest, String::new(), &mut found);
        let at = &found[leaf.index(found.len())];
        match manifest.pointer_mut(at) {
            Some(place) => *place = value,
            None => manifest = value,
        }
        let text = serde_json::to_vec(&manifest).unwrap();
        let data = &written[read.header.data_offset as usize..];
        let data_offset = (64 + text.len() as u64).div_ceil(ALIGN) * ALIGN;
        let mut bytes = written[..64].to_vec();
        bytes.extend_from_slice(&text);
        bytes.resize(data_offset as usize, 0);
        bytes.extend_from_slice(data);
        let total = bytes.len() as u64;
        bytes[8..16].copy_from_slice(&total.to_le_bytes());
        bytes[24..32].copy_from_slice(&(text.len() as u64).to_le_bytes());
        bytes[32..40].copy_from_slice(&data_offset.to_le_bytes());
        bytes
    }

    /// Everything Kerf reads of a container of `kind`, done to `bytes`: each is an answer or a
    /// refusal, never a panic.
    fn read_every_way(bytes: &[u8], kind: Kind) {
        let _ = kpb2::split(bytes, kind);
        let Ok(read) = Container::parse(bytes, kind) else {
            return;
        };
        let _ = read.verify_hashes();
        for view in read.tensors() {
            for index in 0..view.entry.length as usize + 2 {
                let _ = view.float(index);
                let _ = view.integer(index);
            }
            let _ = view.frame_len();
        }
        match kind {
            Kind::File => {
                let _ = read.manifest_as::<Kpb2Manifest>();
                let _ = kpb2::verify_cross_time_holdout(&read);
            }
            Kind::Request => {
                let _ = read.manifest_as::<RequestManifest>();
            }
            Kind::Response => {
                let _ = read.manifest_as::<ResponseManifest>();
                let _ = kpb2::decode_responses(bytes);
            }
        }
    }

    #[test]
    fn a_cut_or_changed_file_is_refused_and_never_misread() {
        let tensors = vec![
            (
                "direct_radiance".to_owned(),
                Dtype::F16,
                [2, 2, 4, 3],
                (0..96u8).collect::<Vec<_>>(),
            ),
            (
                "depth".to_owned(),
                Dtype::F32,
                [2, 2, 4, 1],
                (0..64u8).collect::<Vec<_>>(),
            ),
        ];
        let (_, bytes) = file(&tensors, 2);
        for length in 0..bytes.len() {
            assert!(
                Container::parse(&bytes[..length], Kind::File).is_err(),
                "a file cut to {length} bytes was read"
            );
        }
        let read = Container::parse(&bytes, Kind::File).unwrap();
        let data: Vec<std::ops::Range<usize>> = read
            .tensors()
            .map(|view| {
                let at = (read.header.data_offset + view.entry.offset.unwrap()) as usize;
                at..at + view.entry.length as usize
            })
            .collect();
        for at in 0..bytes.len() {
            let mut changed = bytes.clone();
            changed[at] ^= 0x5a;
            let read = Container::parse(&changed, Kind::File);
            if data.iter().any(|range| range.contains(&at)) {
                assert!(
                    matches!(
                        read.map(|read| read.verify_hashes()),
                        Ok(Err(Kpb2Error::Hash { .. }))
                    ),
                    "a changed tensor byte at {at} passed"
                );
            }
        }
        // Another version, and a flag this Kerf does not read, are refused, not misread.
        let mut later = bytes.clone();
        later[4..8].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            Container::parse(&later, Kind::File).unwrap_err(),
            Kpb2Error::UnknownVersion(3)
        );
        let mut flagged = bytes.clone();
        flagged[60] = 1;
        assert_eq!(
            Container::parse(&flagged, Kind::File).unwrap_err(),
            Kpb2Error::UnknownFlags(1)
        );
        // A file is not a frame, nor a frame a file.
        assert!(matches!(
            Container::parse(&bytes, Kind::Request),
            Err(Kpb2Error::Magic { .. })
        ));
    }

    #[test]
    fn frames_after_one_another_read_back_each_with_its_seq_id_and_continuity() {
        let radiance: Vec<u8> = (0..24u8).collect();
        let slab = kpb2::sha256(b"a plate sent once");
        let mut body = Vec::new();
        let mut last = Value::Null;
        let sent = [
            (10, Continuity::Continuous),
            (11, Continuity::Cut),
            (12, Continuity::DragPreview),
        ];
        for (seq_id, continuity) in sent {
            let now = serde_json::to_value(stream_c(seq_id as u32, continuity)).unwrap();
            let manifest = RequestManifest {
                stream_c: merge_diff(&last, &now),
                tensors: Vec::new(),
                extra: Map::new(),
            };
            last = now;
            kpb2::write(
                &mut body,
                Kind::Request,
                seq_id,
                continuity,
                kpb2::manifest_object(&manifest).unwrap(),
                &[
                    TensorOut {
                        name: "direct_radiance",
                        dtype: Dtype::F16,
                        shape: [1, 1, 4, 3],
                        data: Data::Inline(&radiance),
                    },
                    TensorOut {
                        name: "footage_rgb",
                        dtype: Dtype::F16,
                        shape: [1, 1, 4, 3],
                        data: Data::Slab(&slab),
                    },
                ],
                false,
            )
            .unwrap();
        }
        let frames = kpb2::split(&body, Kind::Request).unwrap();
        let mut whole = Value::Null;
        for (frame, (seq_id, continuity)) in frames.iter().zip(sent) {
            assert_eq!(frame.header.seq_id, seq_id);
            assert_eq!(frame.header.continuity, continuity);
            let manifest: RequestManifest = frame.manifest_as().unwrap();
            merge_patch(&mut whole, &manifest.stream_c);
            let read: StreamC = serde_json::from_value(whole.clone()).unwrap();
            assert_eq!(read, stream_c(seq_id as u32, continuity));
            assert_eq!(
                frame.tensor("direct_radiance").unwrap().data,
                Some(&radiance[..])
            );
            let footage = frame.tensor("footage_rgb").unwrap();
            assert_eq!(footage.entry.slab.as_ref(), Some(&slab));
            assert_eq!(footage.data, None);
        }
        // Bytes left over after the last frame are refused.
        body.extend_from_slice(&[0; 8]);
        assert!(kpb2::split(&body, Kind::Request).is_err());
    }

    /// A training file of three 4×2 frames whose frame 1 is held out, observed from frames 0
    /// and 2 as `source` says, with the pixel at index 6 of frame 1 hidden.
    fn holdout_file(source: &[i32], anchors: Vec<u32>) -> Vec<u8> {
        holdout_file_saying(source, anchors, Some(kpb2::HOLDOUT_OBSERVATION_VERSION))
    }

    /// [`holdout_file`], its observations of `version`, or of none said, as a file written
    /// before a holdout said what its observations are.
    fn holdout_file_saying(source: &[i32], anchors: Vec<u32>, version: Option<u32>) -> Vec<u8> {
        let mut mask = vec![255u8; 3 * 8];
        mask[8 + 6] = 0;
        let manifest = Kpb2Manifest {
            frames: 3,
            size: [4, 2],
            tensors: Vec::new(),
            stream_c: (0..3)
                .map(|frame| stream_c(frame, Continuity::Continuous))
                .collect(),
            cross_time_holdout: Some(CrossTimeHoldout {
                targets: vec![HoldoutTarget { frame: 1, anchors }],
                target_tensor: "target_rgb".into(),
                source_tensor: "obs_source_frame".into(),
                exposure: PartialExposure {
                    method: "patches".into(),
                    keep_ratio: 0.75,
                    seed: 7,
                    mask_tensor: Some("exposure_mask".into()),
                },
                observation_version: kpb2::HOLDOUT_OBSERVATION_VERSION,
            }),
            extra: Map::new(),
        };
        let target = vec![0u8; 3 * 8 * 3 * 2];
        let source: Vec<u8> = source.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = |name, dtype, channels, data| TensorOut {
            name,
            dtype,
            shape: [3, 2, 4, channels],
            data: Data::Inline(data),
        };
        let mut manifest = kpb2::manifest_object(&manifest).unwrap();
        let holdout = manifest["cross_time_holdout"].as_object_mut().unwrap();
        match version {
            Some(version) => holdout.insert("observation_version".into(), version.into()),
            None => holdout.remove("observation_version"),
        };
        kpb2::encode(
            Kind::File,
            0,
            Continuity::Continuous,
            manifest,
            &[
                tensor("target_rgb", Dtype::F16, 3, &target),
                tensor("obs_source_frame", Dtype::I32, 1, &source),
                tensor("exposure_mask", Dtype::U8, 1, &mask),
            ],
            true,
        )
        .unwrap()
    }

    fn verify(file: &[u8]) -> Result<kpb2::HoldoutReport, String> {
        kpb2::verify_cross_time_holdout(&Container::parse(file, Kind::File).unwrap())
    }

    #[test]
    fn a_holdout_is_verified_to_never_show_a_frame_itself() {
        let mut source: Vec<i32> = vec![-1; 3 * 8];
        source[8..16].copy_from_slice(&[0, 2, 0, 2, -1, 0, -1, 2]);
        let report = verify(&holdout_file(&source, vec![0, 2])).unwrap();
        assert_eq!(
            (report.targets, report.observed, report.unobserved),
            (1, 6, 2)
        );

        let mut leaking = source.clone();
        leaking[8 + 3] = 1;
        let said = verify(&holdout_file(&leaking, vec![0, 2])).unwrap_err();
        assert!(
            said.contains("pixel (3, 0) of target frame 1 is observed from frame 1 itself"),
            "{said}"
        );

        let said = verify(&holdout_file(&source, vec![0, 1])).unwrap_err();
        assert!(said.contains("names anchor 1"), "{said}");

        let mut hidden = source.clone();
        hidden[8 + 6] = 2;
        let said = verify(&holdout_file(&hidden, vec![0, 2])).unwrap_err();
        assert!(
            said.contains("is hidden and still carries an observation"),
            "{said}"
        );
    }

    #[test]
    fn a_holdout_whose_observations_are_of_another_version_is_refused() {
        let mut source: Vec<i32> = vec![-1; 3 * 8];
        source[8..16].copy_from_slice(&[0, 2, 0, 2, -1, 0, -1, 2]);
        verify(&holdout_file(&source, vec![0, 2])).unwrap();
        // A file of before says no version, and is of version 1: its precision is +inf where
        // a pixel is observed, which is no precision here.
        let before = holdout_file_saying(&source, vec![0, 2], None);
        let manifest: Kpb2Manifest = Container::parse(&before, Kind::File)
            .unwrap()
            .manifest_as()
            .unwrap();
        assert_eq!(manifest.cross_time_holdout.unwrap().observation_version, 1);
        let said = verify(&before).unwrap_err();
        assert!(
            said.contains("of version 1, and this Kerf reads version 2"),
            "{said}"
        );
        let later = holdout_file_saying(&source, vec![0, 2], Some(3));
        let said = verify(&later).unwrap_err();
        assert!(said.contains("of version 3"), "{said}");
    }

    /// A reader that hands a body on in pieces of the sizes `pieces` says, over and over.
    struct Pieces<'a> {
        body: &'a [u8],
        pieces: Vec<usize>,
        at: usize,
    }

    impl std::io::Read for Pieces<'_> {
        fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
            let piece = self.pieces[self.at % self.pieces.len()].max(1);
            self.at += 1;
            let length = piece.min(into.len()).min(self.body.len());
            into[..length].copy_from_slice(&self.body[..length]);
            self.body = &self.body[length..];
            Ok(length)
        }
    }

    proptest! {
        /// A body of frames read as it comes, in pieces of any size, is the frames it was, each
        /// whole as soon as its own bytes are in; one cut short ends in an error after the
        /// frames wholly before the cut, never in a frame misread.
        #[test]
        fn frames_read_as_they_come_are_the_frames_sent(
            tensors in prop::collection::vec(tensor(), 1..4),
            count in 1u64..5,
            pieces in prop::collection::vec(1usize..200, 1..6),
            cut in any::<prop::sample::Index>(),
        ) {
            let tensors: Vec<Tensor> = unique(tensors)
                .into_iter()
                .map(|(name, dtype, shape, bytes)| {
                    let shape = [1, shape[1], shape[2], shape[3]];
                    let length = kpb2::byte_length(dtype, shape).unwrap() as usize;
                    (name, dtype, shape, bytes[..length].to_vec())
                })
                .collect();
            let mut body = Vec::new();
            for seq_id in 0..count {
                let out: Vec<TensorOut<'_>> = tensors
                    .iter()
                    .map(|(name, dtype, shape, bytes)| TensorOut {
                        name,
                        dtype: *dtype,
                        shape: *shape,
                        data: Data::Inline(bytes),
                    })
                    .collect();
                let manifest = ResponseManifest {
                    elapsed_ms: seq_id as f64,
                    observed_consistency_rms: None,
                    error: None,
                    surface_memory_delta: None,
                    tensors: Vec::new(),
                    extra: Map::new(),
                };
                kpb2::write(
                    &mut body,
                    Kind::Response,
                    seq_id,
                    Continuity::Continuous,
                    kpb2::manifest_object(&manifest).unwrap(),
                    &out,
                    true,
                )
                .unwrap();
            }
            let whole: Vec<Vec<u8>> = kpb2::split(&body, Kind::Response)
                .unwrap()
                .iter()
                .map(|frame| frame.bytes.to_vec())
                .collect();
            let mut reader = Pieces { body: &body, pieces: pieces.clone(), at: 0 };
            let mut read = Vec::new();
            while let Some(frame) = kpb2::read_next(&mut reader, u64::MAX).unwrap() {
                read.push(frame);
            }
            prop_assert_eq!(&read, &whole);
            // Cut anywhere: every frame wholly before the cut, then an error unless the cut
            // falls between frames.
            let at = cut.index(body.len());
            let mut reader = Pieces { body: &body[..at], pieces, at: 0 };
            let mut before = 0;
            let ended_well = loop {
                match kpb2::read_next(&mut reader, u64::MAX) {
                    Ok(Some(frame)) => {
                        prop_assert_eq!(&frame, &whole[before]);
                        before += 1;
                    }
                    Ok(None) => break true,
                    Err(_) => break false,
                }
            };
            let ends: Vec<usize> = whole
                .iter()
                .scan(0, |end, frame| {
                    *end += frame.len();
                    Some(*end)
                })
                .collect();
            prop_assert_eq!(before, ends.iter().filter(|end| **end <= at).count());
            prop_assert_eq!(ended_well, at == 0 || ends.contains(&at));
            // One longer than the reader takes is refused before its bytes are read.
            let mut reader = Pieces { body: &body, pieces: vec![64], at: 0 };
            prop_assert!(kpb2::read_next(&mut reader, whole[0].len() as u64 - 1).is_err());
        }
    }

    /// A header that says its frame is a terabyte, then a stream that ends: the frame is cut
    /// short, and costs the bytes that came, never the bytes the header said (a reader that
    /// believed it would ask for a terabyte, and abort the test).
    #[test]
    fn a_header_that_says_more_than_comes_is_cut_short_not_believed() {
        let manifest = ResponseManifest {
            elapsed_ms: 0.0,
            observed_consistency_rms: None,
            error: None,
            surface_memory_delta: None,
            tensors: Vec::new(),
            extra: Map::new(),
        };
        let mut frame = Vec::new();
        kpb2::write(
            &mut frame,
            Kind::Response,
            0,
            Continuity::Continuous,
            kpb2::manifest_object(&manifest).unwrap(),
            &[],
            true,
        )
        .unwrap();
        let more = 1u64 << 40;
        // The container's length and its data's, each a terabyte longer.
        for at in [8usize, 40] {
            let said = u64::from_le_bytes(frame[at..at + 8].try_into().unwrap()) + more;
            frame[at..at + 8].copy_from_slice(&said.to_le_bytes());
        }
        let mut reader = Pieces {
            body: &frame,
            pieces: vec![7],
            at: 0,
        };
        let error = kpb2::read_next(&mut reader, u64::MAX).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof, "{error}");
        // Where the reader takes less than the header says, it is refused before any is read.
        let mut reader = Pieces {
            body: &frame,
            pieces: vec![7],
            at: 0,
        };
        let error = kpb2::read_next(&mut reader, 1 << 20).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "{error}");
    }

    mod session {
        //! A live session's rules hold whatever the frames, the answers and the failures:
        //! what goes as a slab, which frame may follow on, and the order frames come back in.

        use super::stream_c;
        use kerf_generate_api::kpb2::{
            FrameRequest, FrameResponse, PacketData, PacketTensor, ResponseManifest,
        };
        use kerf_generate_api::posterior::{Continuity, Dtype};
        use kerf_generate_api::session::{Delivery, Outcome, Placement, SlabLedger, StreamState};
        use kerf_generate_api::Sha256;
        use proptest::prelude::*;
        use serde_json::Map;
        use std::collections::HashMap;

        /// Bytes `index`, of a few lengths: a frame's tensors are drawn from them, so that they
        /// repeat.
        fn content(index: usize) -> Vec<u8> {
            let length = [8, 64, 200, 1000, 3, 500][index % 6];
            vec![index as u8; length]
        }

        fn frame(contents: &[usize], continuity: Continuity) -> FrameRequest {
            FrameRequest {
                seq_id: 99,
                stream_c: stream_c(0, continuity),
                tensors: contents
                    .iter()
                    .enumerate()
                    .map(|(at, index)| PacketTensor {
                        name: format!("t{at}"),
                        dtype: Dtype::U8,
                        shape: [1, 1, 1, content(*index).len() as u32],
                        data: PacketData::Inline(content(*index)),
                    })
                    .collect(),
            }
        }

        /// Each tensor's placement, said without its bytes.
        fn decided(placed: &[Placement]) -> Vec<(u8, Option<Sha256>)> {
            placed
                .iter()
                .map(|placement| match placement {
                    Placement::Inline => (0, None),
                    Placement::Upload { sha256, .. } => (1, Some(sha256.clone())),
                    Placement::Held(sha256) => (2, Some(sha256.clone())),
                })
                .collect()
        }

        fn frames() -> impl Strategy<Value = Vec<Vec<usize>>> {
            prop::collection::vec(prop::collection::vec(0usize..6, 1..4), 0..24)
        }

        proptest! {
            /// Where each tensor goes is decided by the frames up to it alone: a session
            /// replayed to any frame decides that far as it did.
            #[test]
            fn a_prefix_replayed_decides_as_it_did(frames in frames(), round_trip in 0u64..3000) {
                let decide = |frames: &[Vec<usize>]| {
                    let mut ledger = SlabLedger::new(round_trip);
                    frames
                        .iter()
                        .map(|contents| {
                            decided(&ledger.place(&mut frame(contents, Continuity::Continuous)))
                        })
                        .collect::<Vec<_>>()
                };
                let whole = decide(&frames);
                for end in 0..=frames.len() {
                    prop_assert_eq!(&decide(&frames[..end]), &whole[..end]);
                }
            }

            /// Bytes go as a slab once at most, are named only once sent, and before that go in
            /// frames for less than a round trip and their own length: never more than the
            /// break-even rule spends. The frames, their slabs read back, are the frames.
            #[test]
            fn bytes_go_as_a_slab_once_and_are_named_only_once_sent(
                frames in frames(),
                round_trip in 0u64..3000,
            ) {
                let mut ledger = SlabLedger::new(round_trip);
                let mut slabs: HashMap<Sha256, Vec<u8>> = HashMap::new();
                let mut inline: HashMap<Vec<u8>, u64> = HashMap::new();
                for contents in &frames {
                    let asked = frame(contents, Continuity::Continuous);
                    let mut sent = asked.clone();
                    let placed = ledger.place(&mut sent);
                    for ((placement, tensor), was) in placed.iter().zip(&sent.tensors).zip(&asked.tensors) {
                        let bytes = was.bytes().unwrap().to_vec();
                        match placement {
                            Placement::Inline => {
                                prop_assert_eq!(tensor.bytes(), Some(&bytes[..]));
                                *inline.entry(bytes.clone()).or_insert(0) += bytes.len() as u64;
                                prop_assert!(inline[&bytes] < round_trip + bytes.len() as u64);
                            }
                            Placement::Upload { sha256, bytes: uploaded } => {
                                prop_assert!(
                                    slabs.insert(sha256.clone(), uploaded.clone()).is_none(),
                                    "slab {} sent twice",
                                    sha256
                                );
                                prop_assert_eq!(uploaded, &bytes);
                                prop_assert_eq!(&tensor.data, &PacketData::Slab(sha256.clone()));
                            }
                            Placement::Held(sha256) => {
                                prop_assert_eq!(slabs.get(sha256), Some(&bytes), "named before it was sent");
                                prop_assert_eq!(&tensor.data, &PacketData::Slab(sha256.clone()));
                            }
                        }
                    }
                    if round_trip == 0 {
                        prop_assert!(!placed.contains(&Placement::Inline));
                    }
                }
            }
        }

        /// What a driver does to a session.
        #[derive(Clone, Debug)]
        enum Step {
            /// Send a frame the engine says follows on so.
            Offer(Continuity),
            /// The answers to the frames waiting come, each made (0), refused (1) or never
            /// (else), in an order.
            Answer(Vec<u8>, u64),
            /// The chain breaks where the driver alone sees it.
            Break,
        }

        fn steps() -> impl Strategy<Value = Vec<Step>> {
            prop::collection::vec(
                prop_oneof![
                    4 => prop::sample::select(Continuity::ALL.to_vec()).prop_map(Step::Offer),
                    2 => (prop::collection::vec(0u8..3, 0..8), any::<u64>())
                        .prop_map(|(fates, order)| Step::Answer(fates, order)),
                    1 => Just(Step::Break),
                ],
                0..40,
            )
        }

        fn answer(seq_id: u64, refused: bool) -> FrameResponse {
            FrameResponse {
                seq_id,
                manifest: ResponseManifest {
                    elapsed_ms: 0.0,
                    observed_consistency_rms: None,
                    error: refused.then(|| "refused".to_owned()),
                    surface_memory_delta: None,
                    tensors: Vec::new(),
                    extra: Map::new(),
                },
                tensors: Vec::new(),
            }
        }

        /// `items` shuffled by `seed`.
        fn shuffled<T>(mut items: Vec<T>, mut seed: u64) -> Vec<T> {
            for at in (1..items.len()).rev() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                items.swap(at, (seed % (at as u64 + 1)) as usize);
            }
            items
        }

        /// The answers `fates` says for the frames `waiting`, handed to `state` in an order,
        /// then the rest given up: what reached the caller.
        fn answered(
            state: &mut StreamState,
            waiting: &[u64],
            fates: &[u8],
            order: u64,
        ) -> Vec<Delivery> {
            let answers: Vec<FrameResponse> = waiting
                .iter()
                .enumerate()
                .filter_map(|(at, seq_id)| match fates.get(at).copied().unwrap_or(2) {
                    0 => Some(answer(*seq_id, false)),
                    1 => Some(answer(*seq_id, true)),
                    _ => None,
                })
                .collect();
            let mut handed = Vec::new();
            for made in shuffled(answers, order | 1) {
                handed.extend(state.receive(made).unwrap());
            }
            handed.extend(state.unanswered("no answer came"));
            handed
        }

        proptest! {
            /// No frame is sent as following on from a frame the model does not hold as the
            /// engine drew it: the first of a session, a frame after a drag's, after a frame
            /// dropped, or after a break. Every other frame is sent as the engine said, and
            /// nothing is made to follow on that the engine did not say does.
            #[test]
            fn no_frame_of_a_broken_chain_is_sent_as_following_on(steps in steps()) {
                let mut state = StreamState::new();
                let mut waiting = Vec::new();
                let mut last: Option<Continuity> = None;
                let mut broken = true;
                for step in steps {
                    match step {
                        Step::Offer(asked) => {
                            let mut sent = frame(&[0], asked);
                            let said = state.admit(&mut sent, 0);
                            prop_assert_eq!(said.asked, asked);
                            prop_assert_eq!(sent.stream_c.clock.continuity, said.continuity);
                            prop_assert_eq!(sent.seq_id, said.seq_id);
                            let follows = matches!(
                                asked,
                                Continuity::Continuous | Continuity::Cut | Continuity::EditDelta
                            );
                            let held = !broken
                                && last.is_some_and(|before| before != Continuity::DragPreview);
                            let expected = if follows && !held { Continuity::Seek } else { asked };
                            prop_assert_eq!(said.continuity, expected, "after {:?}, broken {}", last, broken);
                            waiting.push(said.seq_id);
                            last = Some(said.continuity);
                            broken = false;
                        }
                        Step::Answer(fates, order) => {
                            let handed = answered(&mut state, &waiting, &fates, order);
                            if handed
                                .iter()
                                .any(|delivery| matches!(delivery.outcome, Outcome::Dropped(_)))
                            {
                                broken = true;
                            }
                            waiting.clear();
                        }
                        Step::Break => {
                            state.break_continuity();
                            broken = true;
                        }
                    }
                }
            }

            /// Every frame sent reaches the caller once, in the order it was sent: made where its
            /// first answer made it, dropped where that answer refused it or none came. An answer
            /// for a frame already handed on is counted late and never handed on; one for a
            /// frame never sent is refused.
            #[test]
            fn frames_come_back_once_each_in_the_order_sent(
                arrivals in prop::collection::vec((0u64..12, any::<bool>()), 0..30),
                order in any::<u64>(),
                count in 0u64..12,
            ) {
                let mut state = StreamState::new();
                for tag in 0..count {
                    state.admit(&mut frame(&[0], Continuity::Continuous), tag as i64);
                }
                let arrivals: Vec<(u64, bool)> = shuffled(arrivals, order | 1)
                    .into_iter()
                    .filter(|(seq_id, _)| *seq_id < count)
                    .collect();
                let mut handed = Vec::new();
                for (seq_id, refused) in &arrivals {
                    handed.extend(state.receive(answer(*seq_id, *refused)).unwrap());
                }
                handed.extend(state.unanswered("no answer came"));
                let numbers: Vec<u64> = handed.iter().map(|delivery| delivery.sent.seq_id).collect();
                prop_assert_eq!(numbers, (0..count).collect::<Vec<_>>());
                let mut first: HashMap<u64, bool> = HashMap::new();
                for (seq_id, refused) in &arrivals {
                    first.entry(*seq_id).or_insert(*refused);
                }
                for delivery in &handed {
                    prop_assert_eq!(delivery.sent.tag, delivery.sent.seq_id as i64);
                    match (first.get(&delivery.sent.seq_id), &delivery.outcome) {
                        (Some(false), Outcome::Made(made)) => {
                            prop_assert_eq!(made.seq_id, delivery.sent.seq_id)
                        }
                        (Some(true), Outcome::Dropped(why)) => prop_assert_eq!(why, "refused"),
                        (None, Outcome::Dropped(why)) => prop_assert_eq!(why, "no answer came"),
                        (said, outcome) => prop_assert!(false, "{:?} came for {:?}", outcome, said),
                    }
                }
                prop_assert_eq!(state.late(), (arrivals.len() - first.len()) as u64);
                // An answer after its frame was given up: dropped, and counted.
                if count > 0 {
                    prop_assert_eq!(state.receive(answer(0, false)).unwrap(), Vec::new());
                    prop_assert_eq!(state.late(), (arrivals.len() - first.len()) as u64 + 1);
                }
                prop_assert!(state.receive(answer(count, false)).is_err());
                prop_assert_eq!(state.waiting(), 0);
            }
        }
    }
}
