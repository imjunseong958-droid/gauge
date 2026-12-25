//! Offline `.gpb2` container and Posterior v2 catalog contract invariants.

use gauge_generate_api::gpb2::{
    self, Container, CrossTimeHoldout, Data, Gpb2Manifest, HoldoutTarget, Kind, PartialExposure,
    ResponseManifest, TensorOut,
};
use gauge_generate_api::posterior::{
    self, f16_from_f32, AudioSource, AudioWindow, Camera, Clock, Continuity, Dtype, Intrinsics,
    Light, LightKind, Lighting, Mode, PairedRef, Pose, PosteriorPolicy, StreamC, Twist,
    VisibleEntity, CATALOG,
};
use gauge_generate_api::Sha256;
use serde_json::{json, Map, Value};

fn sha(digit: char) -> Sha256 {
    Sha256::parse(&digit.to_string().repeat(64)).unwrap()
}

fn stream_c(frame: u32, continuity: Continuity) -> StreamC {
    StreamC {
        camera: Camera {
            intrinsics: Intrinsics {
                fx: 4.5,
                fy: 4.5,
                cx: 2.0,
                cy: 1.0,
                width: 4,
                height: 2,
            },
            world_from_camera: Pose {
                rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                translation_m: [0.25 * f64::from(frame), 0.0, -3.0],
            },
            focus_distance_m: Some(3.0),
            f_stop: Some(2.8),
            shutter_s: Some(0.02),
        },
        clock: Clock {
            time_flicks: i64::from(frame) * 29_400_000,
            dt_flicks: 29_400_000,
            speed_ratio: 1.0,
            shot_id: if continuity == Continuity::Cut || frame > 2 {
                "s2".into()
            } else {
                "s1".into()
            },
            continuity,
            transition_alpha: None,
        },
        lighting: Lighting {
            lights: vec![Light {
                kind: LightKind::Directional,
                radiance: [3.0, 2.5, 2.0],
                position_m: None,
                direction: Some([0.0, 1.0, 0.0]),
                cone_deg: None,
                size_m: None,
                inst_id: None,
            }],
            sh: Some([[0.5, 0.5, 0.5]; 9]),
        },
        entities: vec![VisibleEntity {
            inst_id: 7,
            velocity: Twist {
                angular: [0.0, 0.5, 0.0],
                linear: [0.25, 0.0, 0.0],
            },
            dirty: frame == 0,
            ref_hash: None,
        }],
        audio_window: Some(AudioWindow {
            start_flicks: i64::from(frame) * 29_400_000,
            duration_flicks: 29_400_000,
            sample_rate: 48_000,
            channels: 2,
            pcm: None,
            features: None,
            sources: vec![AudioSource {
                inst_id: Some(7),
                position_m: [0.0, 0.0, 0.0],
            }],
        }),
        paired_refs: vec![PairedRef {
            ref_rgb: sha('1'),
            ref_canonical_xyz: sha('2'),
            ref_mask: None,
            entity_id: Some(7),
            size: [4, 2],
        }],
        policy: PosteriorPolicy {
            mode: Mode::Forward,
            preserve_observed_min_precision: Some(4.0),
            use_metric_nyquist_gating: true,
            structure_switch_ratio: Some(0.5),
            extra: Map::from_iter([
                ("guidance".to_owned(), json!(2.5)),
                ("tolerance".to_owned(), json!(1e-5)),
            ]),
        },
        extra: Map::new(),
    }
}

fn halves(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| f16_from_f32(value).to_le_bytes())
        .collect()
}

#[derive(Clone)]
struct Holdout {
    targets: Value,
    source: Vec<i32>,
    mask: Vec<u8>,
    mask_name: &'static str,
    mask_dtype: Dtype,
    mask_channels: u32,
    precision: Vec<f32>,
    anisotropy: Vec<f32>,
    version: Option<u32>,
    alpha: Vec<f32>,
    footage: Vec<f32>,
    light: Vec<f32>,
    target: Vec<f32>,
}

const PIXELS: usize = 8;

impl Holdout {
    fn held_out() -> Self {
        let mut source = vec![-1i32; 3 * PIXELS];
        source[PIXELS..2 * PIXELS].copy_from_slice(&[0, 2, 0, 2, -1, 0, -1, 2]);
        let mut mask = vec![255u8; 3 * PIXELS];
        mask[PIXELS + 6] = 0;
        let carries = |at: usize| source[at] >= 0 || !(PIXELS..2 * PIXELS).contains(&at);
        let precision = (0..3 * PIXELS)
            .map(|at| if carries(at) { 8.0 } else { 0.0 })
            .collect();
        let anisotropy = (0..3 * PIXELS * 3)
            .map(|at| match (carries(at / 3), at % 3) {
                (false, _) => 0.0,
                (true, 1) => 0.5,
                (true, _) => 8.0,
            })
            .collect();
        let alpha = (0..3 * PIXELS)
            .map(|at| if carries(at) { 1.0 } else { 0.0 })
            .collect();
        let footage: Vec<f32> = (0..3 * PIXELS * 3)
            .map(|at| {
                if carries(at / 3) {
                    0.25 * (at % 4 + 1) as f32
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            targets: json!([{"frame": 1, "anchors": [0, 2]}]),
            source,
            mask,
            mask_name: "exposure_mask",
            mask_dtype: Dtype::U8,
            mask_channels: 1,
            precision,
            anisotropy,
            version: Some(gpb2::HOLDOUT_OBSERVATION_VERSION),
            alpha,
            light: footage.clone(),
            footage,
            target: (0..3 * PIXELS * 3).map(|at| at as f32 / 16.0).collect(),
        }
    }

    fn changed(mut self, change: impl FnOnce(&mut Self)) -> Self {
        change(&mut self);
        self
    }

    fn file(&self) -> Vec<u8> {
        let manifest = Gpb2Manifest {
            frames: 3,
            size: [4, 2],
            tensors: Vec::new(),
            stream_c: Vec::new(),
            cross_time_holdout: Some(CrossTimeHoldout {
                targets: Vec::new(),
                target_tensor: "target_rgb".into(),
                source_tensor: "obs_source_frame".into(),
                exposure: PartialExposure {
                    method: "patches".into(),
                    keep_ratio: 0.75,
                    seed: 7,
                    mask_tensor: Some(self.mask_name.into()),
                },
                observation_version: gpb2::HOLDOUT_OBSERVATION_VERSION,
            }),
            extra: Map::new(),
        };
        let mut manifest = gpb2::manifest_object(&manifest).unwrap();
        manifest["cross_time_holdout"]["targets"] = self.targets.clone();
        match self.version {
            Some(version) => {
                manifest["cross_time_holdout"]["observation_version"] = json!(version);
            }
            None => {
                let holdout = manifest["cross_time_holdout"].as_object_mut().unwrap();
                holdout.remove("observation_version");
            }
        }
        let mask: Vec<u8> = self
            .mask
            .iter()
            .flat_map(|value| std::iter::repeat_n(*value, self.mask_channels as usize))
            .flat_map(|value| match self.mask_dtype {
                Dtype::U8 => vec![value],
                _ => f16_from_f32(f32::from(value)).to_le_bytes().to_vec(),
            })
            .collect();
        let source: Vec<u8> = self.source.iter().flat_map(|v| v.to_le_bytes()).collect();
        let precision: Vec<u8> = self
            .precision
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let anisotropy = halves(self.anisotropy.iter().copied());
        let alpha = halves(self.alpha.iter().copied());
        let footage = halves(self.footage.iter().copied());
        let light = halves(self.light.iter().copied());
        let target = halves(self.target.iter().copied());
        let tensor = |name, dtype, channels, data| TensorOut {
            name,
            dtype,
            shape: [3, 2, 4, channels],
            data: Data::Inline(data),
        };
        gpb2::encode(
            Kind::File,
            0,
            Continuity::Continuous,
            manifest,
            &[
                tensor("direct_radiance", Dtype::F16, 3, &light),
                tensor("footage_rgb", Dtype::F16, 3, &footage),
                tensor("footage_alpha", Dtype::F16, 1, &alpha),
                tensor("precision", Dtype::F32, 1, &precision),
                tensor("anisotropy", Dtype::F16, 3, &anisotropy),
                tensor("target_rgb", Dtype::F16, 3, &target),
                tensor("obs_source_frame", Dtype::I32, 1, &source),
                tensor(self.mask_name, self.mask_dtype, self.mask_channels, &mask),
            ],
            true,
        )
        .unwrap()
    }
}

#[test]
fn offline_gpb2_contract_exposes_container_and_catalog_without_http() {
    let contract = gpb2::contract();
    assert_eq!(contract["posterior"], posterior::POSTERIOR_VERSION);
    assert_eq!(
        contract["container"]["format_version"],
        gpb2::FORMAT_VERSION
    );
    assert_eq!(
        contract["container"]["holdout_observation_version"],
        gpb2::HOLDOUT_OBSERVATION_VERSION
    );
    assert_eq!(contract["container"]["header_len"], gpb2::HEADER_LEN);
    assert_eq!(contract["container"]["align"], gpb2::ALIGN);
    assert_eq!(contract["container"]["magic"]["file"], "GPB2");
    assert_eq!(contract["container"]["magic"]["request"], "GPRQ");
    assert_eq!(contract["container"]["magic"]["response"], "GPRS");
    assert!(contract.get("paths").is_none());
    assert!(contract.get("transports").is_none());
    assert!(contract.get("version_header").is_none());
    assert!(contract.get("provider_protocol").is_none());

    let catalog = contract["catalog"].as_array().unwrap();
    assert_eq!(catalog.len(), CATALOG.len());
    for spec in CATALOG {
        assert!(posterior::well_formed_name(spec.name), "{}", spec.name);
        assert_eq!(posterior::tensor_spec(spec.name), Some(spec));
        assert!(spec.channels > 0, "{}", spec.name);
    }
}

#[test]
fn offline_gpb2_file_and_response_containers_round_trip() {
    let source: Vec<i32> = [vec![-1; 8], vec![0, 0, -1, 0, 0, -1, 0, 0]].concat();
    let radiance: Vec<f32> = (0..24)
        .map(|i| match source[8 + i / 3] < 0 {
            true => 0.0,
            false => i as f32 / 8.0,
        })
        .collect();
    let depth: Vec<f32> = (0..16).map(|i| 1.0 + i as f32 / 4.0).collect();
    let ids: Vec<u32> = (0..16).map(|i| if i % 2 == 0 { 7 } else { 0 }).collect();
    let mask: Vec<u8> = [vec![255; 8], vec![255, 255, 255, 255, 255, 0, 255, 255]].concat();
    let target: Vec<f32> = (0..48).map(|i| i as f32 / 16.0).collect();
    let radiance_bytes = halves(radiance.iter().copied().chain(radiance.iter().copied()));
    let depth_bytes: Vec<u8> = depth.iter().flat_map(|v| v.to_le_bytes()).collect();
    let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let source_bytes: Vec<u8> = source.iter().flat_map(|v| v.to_le_bytes()).collect();
    let target_bytes = halves(target.iter().copied());
    let manifest = Gpb2Manifest {
        frames: 2,
        size: [4, 2],
        tensors: Vec::new(),
        stream_c: vec![
            stream_c(0, Continuity::Continuous),
            stream_c(1, Continuity::Continuous),
        ],
        cross_time_holdout: Some(CrossTimeHoldout {
            targets: vec![HoldoutTarget {
                frame: 1,
                anchors: vec![0],
            }],
            target_tensor: "target_rgb".into(),
            source_tensor: "obs_source_frame".into(),
            exposure: PartialExposure {
                method: "patches".into(),
                keep_ratio: 0.75,
                seed: 7,
                mask_tensor: Some("exposure_mask".into()),
            },
            observation_version: gpb2::HOLDOUT_OBSERVATION_VERSION,
        }),
        extra: Map::new(),
    };
    let tensor = |name, dtype, channels, data| TensorOut {
        name,
        dtype,
        shape: [2, 2, 4, channels],
        data: Data::Inline(data),
    };
    let bytes = gpb2::encode(
        Kind::File,
        0,
        Continuity::Continuous,
        gpb2::manifest_object(&manifest).unwrap(),
        &[
            tensor("direct_radiance", Dtype::F16, 3, &radiance_bytes),
            tensor("depth", Dtype::F32, 1, &depth_bytes),
            tensor("entity_id", Dtype::U32, 1, &id_bytes),
            tensor("target_rgb", Dtype::F16, 3, &target_bytes),
            tensor("obs_source_frame", Dtype::I32, 1, &source_bytes),
            tensor("exposure_mask", Dtype::U8, 1, &mask),
        ],
        true,
    )
    .unwrap();
    let parsed = Container::parse(&bytes, Kind::File).unwrap();
    parsed.verify_hashes().unwrap();
    let report = gpb2::verify_cross_time_holdout(&parsed).unwrap();
    assert_eq!(
        (report.targets, report.observed, report.unobserved),
        (1, 6, 2)
    );

    let response = ResponseManifest {
        elapsed_ms: 1.5,
        observed_consistency_rms: Some(0.0),
        error: None,
        surface_memory_delta: None,
        tensors: Vec::new(),
        extra: Map::new(),
    };
    let rgb = halves((0..24).map(|i| i as f32 / 4.0));
    let confidence = halves((0..8).map(|i| i as f32 / 8.0));
    let answer = gpb2::encode(
        Kind::Response,
        1,
        Continuity::Continuous,
        gpb2::manifest_object(&response).unwrap(),
        &[
            TensorOut {
                name: "hdr_linear_rgb",
                dtype: Dtype::F16,
                shape: [1, 2, 4, 3],
                data: Data::Inline(&rgb),
            },
            TensorOut {
                name: "confidence",
                dtype: Dtype::F16,
                shape: [1, 2, 4, 1],
                data: Data::Inline(&confidence),
            },
        ],
        true,
    )
    .unwrap();
    let decoded = gpb2::decode_responses(&answer).unwrap();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].seq_id, 1);
    assert!(decoded[0].tensor("hdr_linear_rgb").is_some());
}

#[test]
fn cross_time_holdout_invariants_reject_all_leak_cases() {
    let held_out = Holdout::held_out;
    let cases = [
        ("held_out", held_out(), Some([1, 6, 2])),
        (
            "observed_from_itself",
            held_out().changed(|it| it.source[PIXELS + 3] = 1),
            None,
        ),
        (
            "hidden_but_observed",
            held_out().changed(|it| it.source[PIXELS + 6] = 2),
            None,
        ),
        (
            "labelled_unobserved_but_its_footage_is_the_target",
            held_out().changed(|it| {
                for pixel in PIXELS..2 * PIXELS {
                    it.source[pixel] = -1;
                    it.mask[pixel] = 255;
                    it.precision[pixel] = 8.0;
                    it.alpha[pixel] = 1.0;
                    for channel in pixel * 3..pixel * 3 + 3 {
                        it.footage[channel] = it.target[channel];
                        it.light[channel] = 0.0;
                    }
                }
            }),
            None,
        ),
        (
            "hidden_with_precision",
            held_out().changed(|it| it.precision[PIXELS + 6] = 8.0),
            None,
        ),
        (
            "hidden_with_anisotropy",
            held_out().changed(|it| it.anisotropy[(PIXELS + 6) * 3 + 2] = 8.0),
            None,
        ),
        (
            "unobserved_with_anisotropy",
            held_out().changed(|it| it.anisotropy[(PIXELS + 4) * 3] = 8.0),
            None,
        ),
        (
            "observations_of_version_1",
            held_out().changed(|it| {
                it.version = None;
                for pixel in PIXELS..2 * PIXELS {
                    if it.source[pixel] >= 0 {
                        it.precision[pixel] = f32::INFINITY;
                    }
                }
            }),
            None,
        ),
        (
            "observations_of_no_version_said",
            held_out().changed(|it| it.version = None),
            None,
        ),
        (
            "observations_of_a_later_version",
            held_out().changed(|it| {
                it.version = Some(gpb2::HOLDOUT_OBSERVATION_VERSION + 1);
            }),
            None,
        ),
        (
            "observed_with_infinite_precision",
            held_out().changed(|it| it.precision[PIXELS + 3] = f32::INFINITY),
            None,
        ),
        (
            "observed_with_no_precision",
            held_out().changed(|it| it.precision[PIXELS + 3] = 0.0),
            None,
        ),
        (
            "observed_with_infinite_anisotropy",
            held_out().changed(|it| it.anisotropy[(PIXELS + 3) * 3 + 1] = f32::INFINITY),
            None,
        ),
        (
            "observed_with_anisotropy_that_is_no_number",
            held_out().changed(|it| it.anisotropy[(PIXELS + 3) * 3] = f32::NAN),
            None,
        ),
        (
            "hidden_with_alpha",
            held_out().changed(|it| it.alpha[PIXELS + 6] = 1.0),
            None,
        ),
        (
            "unobserved_with_footage",
            held_out().changed(|it| it.footage[(PIXELS + 4) * 3] = 0.5),
            None,
        ),
        (
            "unobserved_with_light",
            held_out().changed(|it| it.light[(PIXELS + 4) * 3 + 1] = 0.5),
            None,
        ),
        (
            "hidden_with_light",
            held_out().changed(|it| it.light[(PIXELS + 6) * 3] = 0.25),
            None,
        ),
        (
            "labelled_unobserved_but_its_light_is_the_target",
            held_out().changed(|it| {
                for pixel in PIXELS..2 * PIXELS {
                    it.source[pixel] = -1;
                    it.mask[pixel] = 255;
                    it.precision[pixel] = 0.0;
                    it.alpha[pixel] = 0.0;
                    for channel in pixel * 3..pixel * 3 + 3 {
                        it.footage[channel] = 0.0;
                        it.light[channel] = it.target[channel];
                    }
                }
            }),
            None,
        ),
        (
            "no_targets",
            held_out().changed(|it| it.targets = json!([])),
            None,
        ),
        (
            "negative_target",
            held_out().changed(|it| it.targets = json!([{"frame": -1, "anchors": [0]}])),
            None,
        ),
        (
            "mask_not_u8",
            held_out().changed(|it| {
                it.mask_name = "x_exposure_mask";
                it.mask_dtype = Dtype::F16;
            }),
            None,
        ),
        (
            "mask_of_two_channels",
            held_out().changed(|it| {
                it.mask_name = "x_exposure_mask";
                it.mask_channels = 2;
            }),
            None,
        ),
    ];

    for (name, case, expected) in cases {
        let file = case.file();
        let said = gpb2::verify_cross_time_holdout(&Container::parse(&file, Kind::File).unwrap());
        match (said, expected) {
            (Ok(report), Some(counted)) => {
                assert_eq!(
                    [
                        u64::from(report.targets),
                        report.observed,
                        report.unobserved
                    ],
                    counted,
                    "{name}"
                );
            }
            (Err(_), None) => {}
            (said, _) => panic!("{name}: unexpected verdict {said:?}"),
        }
    }
}
