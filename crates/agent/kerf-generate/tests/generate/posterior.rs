//! A render model's server, spoken to in Posterior v2 as Kerf speaks to it: found in the
//! generation file, refused with a key it did not make, and with its key run through
//! capabilities, slabs, a session with a cut, and a file in batch.

use kerf_generate::posterior::{client, probe, PosteriorClient, ProbeOptions};
use kerf_generate::settings::Settings;
use kerf_generate::Generator;
use kerf_generate_api::session::{OracleContext, PosteriorOracle};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
fn a_server_is_a_render_models_whether_or_not_it_says_its_protocol() {
    let settings = Settings::parse(
        r#"{"providers": {
            "pod": {"url": "https://a.dev"},
            "live": {"url": "https://b.dev/", "protocol": "posterior-v2"}
        }}"#,
    )
    .unwrap();
    assert_eq!(
        settings.posterior_providers().collect::<Vec<_>>(),
        [("live", "https://b.dev"), ("pod", "https://a.dev")]
    );
    for (written, why) in [
        (
            r#"{"providers": {"live": {"url": "https://b.dev", "protocol": "posterior-v3"}}}"#,
            "a server speaks",
        ),
        (
            r#"{"providers": {"live": {"url": "https://b.dev", "protocol": "generation-v1"}}}"#,
            "which this Kerf speaks no more",
        ),
        (
            r#"{"providers": {"live": {"run": ["a", "{out}"], "protocol": "posterior-v2"}}}"#,
            "a `protocol` is said of a server",
        ),
    ] {
        let said = Settings::parse(written).unwrap_err();
        assert!(
            said.contains("provider `live`") && said.contains(why),
            "{said}"
        );
    }
    // It is no model a `generate` step can name, and who names one is told why.
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("generation.json");
    std::fs::write(
        &file,
        r#"{"providers": {"live": {"url": "http://127.0.0.1:9"}}}"#,
    )
    .unwrap();
    let generator = Generator::read(&file).unwrap();
    let catalog = kerf_generate_api::Generator::catalog(&generator);
    assert_eq!(catalog.models.len(), 0);
    let said = catalog.find("live").unwrap_err().to_string();
    assert!(
        said.contains("(`live`) draws frames live and makes no file"),
        "{said}"
    );
}

/// Kerf's reference render server, `services/kerf-gen`, on a free port of this machine, with a key it
/// takes; stopped when it is dropped. `None` where there is no Python.
struct Server {
    child: std::process::Child,
    url: String,
    key: String,
}

impl Server {
    #[expect(
        clippy::disallowed_methods,
        reason = "a test starts the server it speaks to, and kills it when it is done with it"
    )]
    fn start(data: &Path) -> Option<Self> {
        use std::io::BufRead;
        let script =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../services/kerf-gen/kerf-gen");
        let python = |words: &[&str]| {
            let mut command = Command::new("python3");
            command.arg(&script).args(words).arg("--data").arg(data);
            command
        };
        let Ok(added) = python(&["key", "add"]).output() else {
            eprintln!("skipping: no python3 to run the reference server");
            return None;
        };
        assert!(added.status.success(), "{added:?}");
        let key = String::from_utf8(added.stdout).unwrap().trim().to_owned();
        let mut child = python(&["serve", "--listen", "127.0.0.1:0"])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("the server starts");
        let mut first = String::new();
        std::io::BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut first)
            .unwrap();
        let url = first
            .trim()
            .strip_prefix("listening on ")
            .unwrap_or_else(|| panic!("the server said {first:?}"))
            .to_owned();
        Some(Self { child, url, key })
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A server of one session that refuses its `refuse`-th chunk (counting from 1), and keeps the
/// Stream C each frame it took came to, as it applies each merge patch over the last.
fn session_server(refuse: usize) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
    use kerf_generate_api::kpb2::{self, Kind, RequestManifest, ResponseManifest};
    use std::io::{BufRead, BufReader, Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let kept = seen.clone();
    std::thread::spawn(move || {
        let mut state = Value::Null;
        let mut chunks = 0;
        for stream in listener.incoming() {
            let Ok(stream) = stream else { return };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut stream = stream;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let path = line.split(' ').nth(1).unwrap_or_default().to_owned();
                let mut length = 0;
                loop {
                    let mut header = String::new();
                    reader.read_line(&mut header).unwrap();
                    if header.trim().is_empty() {
                        break;
                    }
                    if let Some((name, value)) = header.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let (status, kind, answer) = if path == "/v2/sessions" {
                    (
                        "201 Created",
                        "application/json",
                        br#"{"session_id": "s1", "chunk_frames": 4}"#.to_vec(),
                    )
                } else {
                    chunks += 1;
                    if chunks == refuse {
                        ("503 Busy", "text/plain", b"busy".to_vec())
                    } else {
                        let mut answer = Vec::new();
                        for frame in kpb2::split(&body, Kind::Request).unwrap() {
                            let manifest: RequestManifest = frame.manifest_as().unwrap();
                            kerf_generate_api::posterior::merge_patch(
                                &mut state,
                                &manifest.stream_c,
                            );
                            kept.lock().unwrap().push(state.clone());
                            let made = ResponseManifest {
                                elapsed_ms: 0.0,
                                observed_consistency_rms: None,
                                error: None,
                                surface_memory_delta: None,
                                tensors: Vec::new(),
                                extra: Default::default(),
                            };
                            kpb2::write(
                                &mut answer,
                                Kind::Response,
                                frame.header.seq_id,
                                frame.header.continuity,
                                kpb2::manifest_object(&made).unwrap(),
                                &[],
                                true,
                            )
                            .unwrap();
                        }
                        ("200 OK", "application/x-kerf-posterior-frames", answer)
                    }
                };
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\r\n",
                    answer.len()
                )
                .unwrap();
                stream.write_all(&answer).unwrap();
            }
        }
    });
    (url, seen)
}

/// A frame whose camera stands `x` metres along.
fn frame_at(seq_id: u64, x: f64) -> kerf_generate_api::kpb2::FrameRequest {
    kerf_generate_api::kpb2::FrameRequest {
        seq_id,
        stream_c: serde_json::from_value(serde_json::json!({
            "camera": {
                "intrinsics": {"fx": 2.0, "fy": 2.0, "cx": 2.0, "cy": 1.0, "width": 4, "height": 2},
                "world_from_camera": {"rotation_wxyz": [1.0, 0.0, 0.0, 0.0], "translation_m": [x, 0.0, 0.0]}
            },
            "clock": {
                "time_flicks": seq_id * 29_400_000, "dt_flicks": 29_400_000, "speed_ratio": 1.0,
                "shot_id": "s1", "continuity": "continuous"
            },
            "policy": {"mode": "forward"}
        }))
        .unwrap(),
        tensors: Vec::new(),
    }
}

/// A chunk the server did not take, sent again, reaches it as it was meant: the Stream C it was
/// to carry is not taken as sent already.
#[test]
fn a_chunk_sent_again_after_a_refusal_carries_its_own_camera() {
    let (url, seen) = session_server(2);
    let live = PosteriorClient::new("live", &url, "kg_test");
    let mut session = live
        .open(&kerf_generate_api::posterior::SessionOpen {
            model: "m".into(),
            size: [4, 2],
            chunk_frames: 4,
            prompt: None,
            paired_refs: Vec::new(),
            extra: Default::default(),
        })
        .unwrap();
    session.step(&[frame_at(0, 1.0)]).unwrap();
    assert!(session.step(&[frame_at(1, 2.0)]).is_err());
    session.step(&[frame_at(1, 2.0)]).unwrap();
    let at: Vec<Value> = seen
        .lock()
        .unwrap()
        .iter()
        .map(|stream_c| stream_c["camera"]["world_from_camera"]["translation_m"][0].clone())
        .collect();
    assert_eq!(at, [1.0, 2.0]);
}

#[test]
fn a_render_model_is_spoken_to_with_its_key_through_a_session_and_a_file() {
    let folder = tempfile::tempdir().unwrap();
    let Some(server) = Server::start(&folder.path().join("server")) else {
        return;
    };

    // A key it did not make is refused on every route, with where to set the key, and the
    // key said nowhere.
    let wrong = "kg_not-the-servers-key-0123456789";
    let refused = PosteriorClient::new("live", &server.url, wrong);
    let plate = b"a plate";
    let session = kerf_generate_api::posterior::SessionOpen {
        model: "kerf-reference".into(),
        size: [4, 2],
        chunk_frames: 1,
        prompt: None,
        paired_refs: Vec::new(),
        extra: Default::default(),
    };
    let said = [
        refused.capabilities().map(|_| ()).unwrap_err(),
        refused
            .has_slab(&kerf_generate_api::kpb2::sha256(plate))
            .map(|_| ())
            .unwrap_err(),
        refused.put_slab(plate).map(|_| ()).unwrap_err(),
        refused.open(&session).map(|_| ()).unwrap_err(),
        refused.posterior(b"KPB2", None).map(|_| ()).unwrap_err(),
    ];
    for said in said {
        assert!(
            said.contains("did not take the key: set it in Settings ▸ Generation"),
            "{said}"
        );
        assert!(!said.contains(wrong), "{said}");
    }

    // The one server in the person's file, which a program beside it is not, and its key the
    // one the host gave.
    let file = folder.path().join("generation.json");
    std::fs::write(
        &file,
        format!(
            r#"{{"providers": {{"pod": {{"run": ["true", "{{out}}"]}}, "live": {{"url": "{}"}}}}}}"#,
            server.url
        ),
    )
    .unwrap();
    Generator::use_file(&file);
    kerf_generate::give_key("live", Some(&server.key));
    let live = client(None).unwrap();
    assert_eq!(live.provider(), "live");
    assert!(client(Some("pod"))
        .unwrap_err()
        .contains("no Posterior v2 server"));
    assert!(!format!("{live:?}").contains(&server.key));

    let oracle: &dyn PosteriorOracle = &live;
    let ctx = OracleContext::default();
    let capabilities = oracle.capabilities(&ctx).unwrap();
    assert_eq!(capabilities.posterior, 2);
    assert!(
        capabilities.disagreements().is_empty(),
        "{:?}",
        capabilities.disagreements()
    );
    let first = oracle.put_slab(plate, &ctx).unwrap();
    let again = oracle.put_slab(plate, &ctx).unwrap();
    assert!(first.sent && !again.sent);
    assert_eq!(live.get_slab(&first.sha256).unwrap(), plate);

    let report = probe(
        &live,
        &ProbeOptions {
            frames: 6,
            cut_at: Some(3),
            ..Default::default()
        },
    )
    .unwrap();
    let report = serde_json::to_value(&report).unwrap();
    assert!(!report.to_string().contains(&server.key));
    assert_eq!(report["slabs"][1]["sent"], false);
    let frames = report["session"]["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 6);
    let flushed: Vec<bool> = frames
        .iter()
        .map(|frame| {
            frame["model_says"]["reference"]["flushed"]
                .as_bool()
                .unwrap()
        })
        .collect();
    assert_eq!(flushed, [false, false, false, true, false, false]);
    let short: Vec<u64> = frames
        .iter()
        .map(|frame| {
            frame["model_says"]["reference"]["short_term_frames"]
                .as_u64()
                .unwrap()
        })
        .collect();
    assert_eq!(short, [1, 2, 3, 1, 2, 3]);
    for frame in frames {
        assert_eq!(frame["observed_pixels_kept"], 32);
        assert_eq!(frame["observed_consistency_rms"], 0.0);
    }
    assert_eq!(report["session"]["closed"]["frames"], 6);
    assert_eq!(report["batch"]["observed_pixels_kept"], 6 * 32);
}

/// What happens to a frame at an in-process render model's side.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fate {
    Made,
    /// Made: a picture that is the footage it was sent.
    Kept,
    /// Made: a picture with one observed pixel another colour, said to be all as it was sent.
    Repainted,
    Refused,
    Unanswered,
}

type WireFrame = (
    u64,
    kerf_generate_api::posterior::Continuity,
    kerf_generate_api::posterior::StreamC,
    Vec<(String, Vec<u8>)>,
);

/// What an in-process render model's side was sent, as it read it off the wire: each frame's
/// number, continuity, whole Stream C and tensors, slabs read for those named.
#[derive(Default)]
struct Wire {
    slabs: std::collections::HashMap<kerf_generate_api::Sha256, Vec<u8>>,
    puts: usize,
    opened: usize,
    /// The paired references each session was opened with.
    refs: Vec<Vec<kerf_generate_api::posterior::PairedRef>>,
    closed: usize,
    chunks: usize,
    frames: Vec<WireFrame>,
}

/// A render model's side in this process that reads frames as a server does: each chunk written
/// as the client writes it, read back, each delta merged and each slab read, and answered as
/// `fate` says of the frame's number in its session, the chunks `refuse` names (counting from 1
/// over every session) not taken. A frame that names a slab it does not hold is answered as not
/// made. Where `lose` says, it loses every slab as that chunk comes; where `takes` says, it
/// says it takes those chunks.
struct InProcess {
    wire: std::sync::Mutex<Wire>,
    fate: fn(u64) -> Fate,
    refuse: &'static [usize],
    lose: Option<usize>,
    takes: Option<Vec<u32>>,
}

impl InProcess {
    fn new(fate: fn(u64) -> Fate, refuse: &'static [usize]) -> Self {
        Self {
            wire: Default::default(),
            fate,
            refuse,
            lose: None,
            takes: None,
        }
    }
}

struct InProcessSession<'a> {
    model: &'a InProcess,
    encoder: kerf_generate_api::kpb2::FrameEncoder,
    stream_c: Value,
}

impl PosteriorOracle for InProcess {
    fn descriptor(&self) -> kerf_generate_api::session::OracleDescriptor {
        kerf_generate_api::session::OracleDescriptor {
            id: "in-process".into(),
            name: "in process".into(),
            kind: kerf_generate_api::session::OracleBackendKind::LocalModel,
            deterministic: true,
            version: "2".into(),
        }
    }

    fn capabilities(
        &self,
        _: &OracleContext,
    ) -> kerf_generate_api::session::OracleResult<kerf_generate_api::posterior::Capabilities> {
        let contract: Value = serde_json::from_str(include_str!(
            "../../../../../services/kerf-gen/tests/contract_v2.json"
        ))
        .unwrap();
        let mut capabilities: kerf_generate_api::posterior::Capabilities =
            serde_json::from_value(contract["capabilities"].clone()).unwrap();
        if let Some(takes) = &self.takes {
            for model in &mut capabilities.models {
                model.supported_chunk_frames = takes.clone();
            }
        }
        Ok(capabilities)
    }

    fn put_slab(
        &self,
        bytes: &[u8],
        _: &OracleContext,
    ) -> kerf_generate_api::session::OracleResult<kerf_generate_api::session::SlabPut> {
        let sha256 = kerf_generate_api::kpb2::sha256(bytes);
        let mut wire = self.wire.lock().unwrap();
        let sent = !wire.slabs.contains_key(&sha256);
        if sent {
            wire.puts += 1;
            wire.slabs.insert(sha256.clone(), bytes.to_vec());
        }
        Ok(kerf_generate_api::session::SlabPut { sha256, sent })
    }

    fn open_session(
        &self,
        open: &kerf_generate_api::posterior::SessionOpen,
        _: &OracleContext,
    ) -> kerf_generate_api::session::OracleResult<
        Box<dyn kerf_generate_api::session::PosteriorSession + '_>,
    > {
        let mut wire = self.wire.lock().unwrap();
        wire.opened += 1;
        // A session is opened with references whose slabs were sent, as a server refuses
        // one that names a slab it does not hold.
        for named in &open.paired_refs {
            let slabs = [Some(&named.ref_rgb), Some(&named.ref_canonical_xyz)];
            for sha256 in slabs.into_iter().chain([named.ref_mask.as_ref()]).flatten() {
                assert!(wire.slabs.contains_key(sha256), "no slab {sha256}");
            }
        }
        wire.refs.push(open.paired_refs.clone());
        drop(wire);
        assert!([1, 4, 8].contains(&open.chunk_frames));
        Ok(Box::new(InProcessSession {
            model: self,
            encoder: Default::default(),
            stream_c: Value::Null,
        }))
    }

    fn posterior(
        &self,
        _: &[u8],
        _: Option<&str>,
        _: &OracleContext,
    ) -> kerf_generate_api::session::OracleResult<Vec<u8>> {
        Err(kerf_generate_api::session::OracleError::Unavailable(
            "no batch here".into(),
        ))
    }
}

impl kerf_generate_api::session::PosteriorSession for InProcessSession<'_> {
    fn id(&self) -> &str {
        "in-process"
    }

    fn chunk_frames(&self) -> u32 {
        8
    }

    fn step(
        &mut self,
        frames: &[kerf_generate_api::kpb2::FrameRequest],
        _: &OracleContext,
    ) -> kerf_generate_api::session::OracleResult<Vec<kerf_generate_api::kpb2::FrameResponse>> {
        use kerf_generate_api::kpb2::{self, Kind, RequestManifest, ResponseManifest};
        let mut wire = self.model.wire.lock().unwrap();
        wire.chunks += 1;
        if self.model.refuse.contains(&wire.chunks) {
            return Err(kerf_generate_api::session::OracleError::Backend(
                "503 busy".into(),
            ));
        }
        if Some(wire.chunks) == self.model.lose {
            wire.slabs.clear();
        }
        let body = self.encoder.encode(frames).unwrap();
        let mut answers = Vec::new();
        for frame in kpb2::split(&body, Kind::Request).unwrap() {
            let manifest: RequestManifest = frame.manifest_as().unwrap();
            kerf_generate_api::posterior::merge_patch(&mut self.stream_c, &manifest.stream_c);
            let tensors: Result<Vec<(String, Vec<u8>)>, String> = frame
                .tensors()
                .map(|view| {
                    let bytes = match (&view.entry.slab, view.data) {
                        (Some(slab), None) => wire
                            .slabs
                            .get(slab)
                            .ok_or_else(|| format!("no slab {slab} for `{}`", view.entry.name))?
                            .clone(),
                        (None, Some(bytes)) => bytes.to_vec(),
                        _ => unreachable!(),
                    };
                    Ok((view.entry.name.clone(), bytes))
                })
                .collect();
            let seq_id = frame.header.seq_id;
            let no_slab = |why: String| kerf_generate_api::kpb2::FrameResponse {
                seq_id,
                manifest: ResponseManifest {
                    elapsed_ms: 0.0,
                    observed_consistency_rms: None,
                    error: Some(why),
                    surface_memory_delta: None,
                    tensors: Vec::new(),
                    extra: Default::default(),
                },
                tensors: Vec::new(),
            };
            let tensors = match tensors {
                Ok(tensors) => tensors,
                Err(why) => {
                    answers.push(no_slab(why));
                    continue;
                }
            };
            wire.frames.push((
                seq_id,
                frame.header.continuity,
                serde_json::from_value(self.stream_c.clone()).unwrap(),
                tensors,
            ));
            let fate = (self.model.fate)(seq_id);
            let picture = matches!(fate, Fate::Kept | Fate::Repainted).then(|| {
                let sent = frame.tensor("footage_rgb").unwrap();
                let mut bytes = sent.data.unwrap().to_vec();
                if fate == Fate::Repainted {
                    bytes[0] ^= 1;
                }
                kpb2::PacketTensor {
                    name: "hdr_linear_rgb".to_owned(),
                    dtype: sent.entry.dtype,
                    shape: sent.entry.shape,
                    data: kpb2::PacketData::Inline(bytes),
                }
            });
            if fate != Fate::Unanswered {
                answers.push(kerf_generate_api::kpb2::FrameResponse {
                    seq_id,
                    manifest: ResponseManifest {
                        elapsed_ms: 0.0,
                        observed_consistency_rms: picture.as_ref().map(|_| 0.0),
                        error: (fate == Fate::Refused).then(|| "not made".to_owned()),
                        surface_memory_delta: None,
                        tensors: Vec::new(),
                        extra: Default::default(),
                    },
                    tensors: picture.into_iter().collect(),
                });
            }
        }
        Ok(answers)
    }

    fn close(
        self: Box<Self>,
        _: &OracleContext,
    ) -> kerf_generate_api::session::OracleResult<kerf_generate_api::posterior::SessionClosed> {
        self.model.wire.lock().unwrap().closed += 1;
        Ok(kerf_generate_api::posterior::SessionClosed {
            closed: "in-process".into(),
            frames: 0,
        })
    }
}

/// A room around a box and a ball that moves, lit, seen by a camera that moves and then by
/// another: a cut at frame 3.
fn moving_scene() -> kerf_model::Project {
    let text = concat!(
        "kerf 1\nproject name=\"t\"\nsequence s1 rate=24 size=64x36 audio=48000\n",
        "  track V1 video\n    clip room gen=mesh@1 at=0f dur=8f role=shell\n",
        "      set kind=box width=4 length=5 height=2.5 z=0.5 color=#8899aa\n",
        "  track V2 video\n    clip crate gen=mesh@1 at=0f dur=8f\n",
        "      set kind=box width=0.4 length=0.4 height=0.4 z=0.4 x=-0.1 color=#cc7733 rotate_y=30\n",
        "  track V3 video\n    clip orb gen=mesh@1 at=0f dur=8f\n",
        "      set kind=sphere width=0.3 length=0.3 height=0.3 y=0.1 color=#44aa66 x={0f:0.15 7f:0.25} z={0f:0.2 7f:0.4}\n",
        "  track V4 video\n    clip key gen=light@1 at=0f dur=8f\n",
        "      set kind=directional x=1 y=-1 z=0.5 intensity=1.5\n",
        "  track V5 video\n    clip cam1 gen=camera@1 at=0f dur=3f\n",
        "      set x={0f:-0.05 2f:0.0} pan={0f:-4 2f:0} fov=50\n",
        "    clip cam2 gen=camera@1 at=3f dur=5f\n",
        "      set x={3f:0.02 7f:0.06} pan={3f:2 7f:6} tilt=-4 fov=50\n",
    );
    kerf_lang::parse_document(text, kerf_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

fn packet_options() -> kerf_engine::render::kpb2::PacketOptions {
    kerf_engine::render::kpb2::PacketOptions {
        accel: kerf_engine::compose::Accel::Never,
        ..Default::default()
    }
}

type Streamed = (
    Result<kerf_generate::live::LiveReport, String>,
    Vec<kerf_generate_api::session::Delivery>,
);

/// Stream `asks` of `project` through `model`, with what came back.
fn streamed(
    project: &kerf_model::Project,
    model: &InProcess,
    asks: &[kerf_generate::live::Ask],
    options: &kerf_generate::live::LiveOptions,
) -> Streamed {
    let mut packets = kerf_engine::render::kpb2::Packets::new(
        project,
        kerf_model::Catalog::builtin(),
        &packet_options(),
    )
    .unwrap();
    let size = packets.size();
    let mut came = Vec::new();
    let report = kerf_generate::live::drive(
        model,
        project,
        &kerf_model::Id::new("s1").unwrap(),
        size,
        asks,
        &mut |frame| packets.request(frame),
        options,
        &OracleContext::default(),
        &mut |delivery, _| came.push(delivery.clone()),
    );
    (report, came)
}

/// Train and serve are one: a frame streamed live reaches the model, tensor for tensor and byte
/// for byte, with the Stream C a `.kpb2` file packs for it, its slabs read back.
#[test]
fn a_frame_streamed_is_the_frame_a_file_packs() {
    use kerf_engine::render::kpb2::{pack, PackOptions};
    use kerf_generate::live::{Ask, LiveOptions};
    use kerf_generate_api::kpb2::{Container, Kind, Kpb2Manifest};
    let project = moving_scene();
    let folder = tempfile::tempdir().unwrap();
    let out = folder.path().join("shot.kpb2");
    pack(
        &project,
        kerf_model::Catalog::builtin(),
        &PackOptions {
            packets: packet_options(),
            frames: Some(0..8),
            holdout: None,
            target: None,
        },
        &out,
    )
    .unwrap();
    let bytes = std::fs::read(&out).unwrap();
    let file = Container::parse(&bytes, Kind::File).unwrap();
    let manifest: Kpb2Manifest = file.manifest_as().unwrap();
    // Every tensor sent as a slab, and every tensor in its frame: either way the same bytes.
    for round_trip_bytes in [0, u64::MAX] {
        let model = InProcess::new(|_| Fate::Made, &[]);
        let asks: Vec<Ask> = (0..8).map(Ask::play).collect();
        let options = LiveOptions {
            chunk: Some(4),
            round_trip_bytes,
            ..Default::default()
        };
        let (report, came) = streamed(&project, &model, &asks, &options);
        let report = report.unwrap();
        assert_eq!(came.len(), 8);
        let wire = model.wire.lock().unwrap();
        assert_eq!(wire.frames.len(), 8);
        for (k, (seq_id, continuity, stream_c, tensors)) in wire.frames.iter().enumerate() {
            assert_eq!(*seq_id, k as u64);
            assert_eq!(stream_c, &manifest.stream_c[k], "frame {k}'s Stream C");
            assert_eq!(*continuity, manifest.stream_c[k].clock.continuity);
            let names: Vec<&str> = tensors.iter().map(|(name, _)| name.as_str()).collect();
            let packed: Vec<&str> = file.entries.iter().map(|e| e.name.as_str()).collect();
            assert_eq!(names, packed);
            for (name, bytes) in tensors {
                let whole = file.tensor(name).unwrap().data.unwrap();
                let one = whole.len() / 8;
                assert_eq!(
                    bytes[..],
                    whole[k * one..(k + 1) * one],
                    "frame {k}'s `{name}`"
                );
            }
        }
        match round_trip_bytes {
            0 => assert_eq!(report.slabs.inline, 0),
            _ => assert_eq!((report.slabs.sent, wire.puts), (0, 0)),
        }
    }
}

/// A model held to what was filmed that changes one pixel of it makes no frame, though it says it
/// changed none; held to nothing, it may.
#[test]
fn a_model_that_repaints_what_was_filmed_makes_no_frame() {
    use kerf_generate::live::{drive, Ask, LiveOptions};
    use kerf_generate_api::kpb2::{PacketTensor, EVERY_OBSERVED_PIXEL};
    use kerf_generate_api::posterior::Dtype;
    let project = still_scene();
    let sequence = kerf_model::Id::new("s1").unwrap();
    let mut packets = kerf_engine::render::kpb2::Packets::new(
        &project,
        kerf_model::Catalog::builtin(),
        &packet_options(),
    )
    .unwrap();
    let size = packets.size();
    let shape = |channels| [1, size[1], size[0], channels];
    let pixels = (size[0] * size[1]) as usize;
    let model = InProcess::new(
        |frame| match frame {
            0 => Fate::Kept,
            _ => Fate::Repainted,
        },
        &[],
    );
    for least in [Some(EVERY_OBSERVED_PIXEL), None] {
        let report = drive(
            &model,
            &project,
            &sequence,
            size,
            &[Ask::play(0), Ask::play(1)],
            &mut |frame| {
                let mut request = packets.request(frame);
                request.stream_c.policy.preserve_observed_min_precision = least;
                request.stream_c.policy.use_metric_nyquist_gating = false;
                let own = ["footage_rgb", "precision"];
                request.tensors.retain(|t| !own.contains(&t.name.as_str()));
                let (film, known) = (vec![0.25; 3 * pixels], vec![2.0; pixels]);
                request.tensors.extend([
                    PacketTensor::floats("footage_rgb", Dtype::F16, shape(3), &film),
                    PacketTensor::floats("precision", Dtype::F32, shape(1), &known),
                ]);
                request
            },
            &LiveOptions {
                round_trip_bytes: u64::MAX,
                ..Default::default()
            },
            &OracleContext::default(),
            &mut |_, _| (),
        )
        .unwrap();
        let [kept, repainted] = &report.frames[..] else {
            panic!("{:?}", report.frames);
        };
        assert!(kept.made, "{kept:?}");
        assert_eq!(kept.observed_pixels_kept, least.map(|_| pixels as u64));
        assert_eq!(repainted.made, least.is_none(), "{repainted:?}");
        if least.is_some() {
            let why = repainted.dropped.as_deref().unwrap();
            assert!(why.contains("the model changed it"), "{why}");
        }
    }
}

/// A frame is sent with the continuity the engine says, made a seek wherever the model cannot
/// hold what it would follow on from: a seek of the playhead, a cut where the camera changes,
/// a frame asked for again of an edited document, a drag's frame and the one after it.
#[test]
fn a_playheads_seeks_cuts_edits_and_drags_reach_the_model() {
    use kerf_generate::live::{Ask, LiveOptions};
    use kerf_generate_api::posterior::Continuity::*;
    let project = moving_scene();
    let at = |frame, revision, drag| Ask {
        frame,
        revision,
        drag,
    };
    let asks = [
        Ask::play(0),
        Ask::play(1),
        Ask::play(2),
        Ask::play(3),
        Ask::play(1),
        Ask::play(2),
        at(2, 1, false),
        at(3, 1, true),
        at(4, 1, false),
        at(5, 1, false),
        at(6, 2, false),
    ];
    let model = InProcess::new(|_| Fate::Made, &[]);
    let options = LiveOptions {
        chunk: Some(4),
        ..Default::default()
    };
    let (report, came) = streamed(&project, &model, &asks, &options);
    let report = report.unwrap();
    let sent: Vec<_> = report.frames.iter().map(|frame| frame.sent).collect();
    assert_eq!(
        sent,
        [
            Seek,
            Continuous,
            Continuous,
            Cut,
            Seek,
            Continuous,
            EditDelta,
            DragPreview,
            Seek,
            Continuous,
            Seek
        ]
    );
    let wire = model.wire.lock().unwrap();
    let on_wire: Vec<_> = wire.frames.iter().map(|frame| frame.1).collect();
    assert_eq!(on_wire, sent);
    let frames: Vec<i64> = came.iter().map(|delivery| delivery.sent.tag).collect();
    assert_eq!(frames, [0, 1, 2, 3, 1, 2, 2, 3, 4, 5, 6]);
}

/// A frame the model does not make, or does not answer, comes back as dropped in its place, and
/// the frame after it is sent as a seek; a chunk not taken comes back dropped, and the frames
/// after it go to a session opened again.
#[test]
fn a_frame_dropped_comes_back_in_its_place_and_breaks_the_chain() {
    use kerf_generate::live::{Ask, LiveOptions};
    use kerf_generate_api::posterior::Continuity::*;
    use kerf_generate_api::session::Outcome;
    let project = moving_scene();
    let asks: Vec<Ask> = (0..8).map(Ask::play).collect();
    let options = LiveOptions {
        chunk: Some(4),
        ..Default::default()
    };
    // Frame 2 refused, frame 3 not answered at all.
    let model = InProcess::new(
        |seq_id| match seq_id {
            2 => Fate::Refused,
            3 => Fate::Unanswered,
            _ => Fate::Made,
        },
        &[],
    );
    let (report, came) = streamed(&project, &model, &asks, &options);
    let report = report.unwrap();
    let made: Vec<bool> = came
        .iter()
        .map(|delivery| matches!(delivery.outcome, Outcome::Made(_)))
        .collect();
    assert_eq!(made, [true, true, false, false, true, true, true, true]);
    assert_eq!(report.frames[2].dropped.as_deref(), Some("not made"));
    assert!(report.frames[3]
        .dropped
        .as_deref()
        .unwrap()
        .contains("ended without it"));
    let sent: Vec<_> = report.frames.iter().map(|frame| frame.sent).collect();
    assert_eq!(
        sent,
        [Seek, Continuous, Continuous, Cut, Seek, Continuous, Continuous, Continuous]
    );

    // The second chunk not taken: its frames dropped, and a new session for the rest.
    let model = InProcess::new(|_| Fate::Made, &[2]);
    let asks: Vec<Ask> = (0..8).chain(0..4).map(Ask::play).collect();
    let (report, came) = streamed(&project, &model, &asks, &options);
    let report = report.unwrap();
    assert_eq!(report.sessions, 2);
    assert_eq!(model.wire.lock().unwrap().opened, 2);
    let tags: Vec<i64> = came.iter().map(|delivery| delivery.sent.tag).collect();
    assert_eq!(tags, [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]);
    for frame in &report.frames[4..8] {
        let why = frame.dropped.as_deref().unwrap();
        assert!(why.contains("503 busy"), "{why}");
    }
    assert_eq!(report.frames[8].seq_id, 0);
    assert_eq!(report.frames[8].sent, Seek);
}

/// A room and a box, lit, seen by a camera that does not move: every frame the same, but that
/// one no frame came before says so in its motion and in what is new.
fn still_scene() -> kerf_model::Project {
    let text = concat!(
        "kerf 1\nproject name=\"t\"\nsequence s1 rate=24 size=64x36 audio=48000\n",
        "  track V1 video\n    clip room gen=mesh@1 at=0f dur=8f role=shell\n",
        "      set kind=box width=4 length=5 height=2.5 z=0.5 color=#8899aa\n",
        "  track V2 video\n    clip crate gen=mesh@1 at=0f dur=8f\n",
        "      set kind=box width=0.4 length=0.4 height=0.4 z=0.4 x=-0.1 color=#cc7733\n",
        "  track V3 video\n    clip key gen=light@1 at=0f dur=8f\n",
        "      set kind=directional x=1 y=-1 z=0.5 intensity=1.5\n",
        "  track V4 video\n    clip cam gen=camera@1 at=0f dur=8f\n      set fov=50\n",
    );
    kerf_lang::parse_document(text, kerf_model::Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project
}

/// A server that loses its slabs in the middle of a drive (restarted, or its store emptied)
/// answers the frames that name them as not made; the slabs are then asked for again and sent
/// again, and the frames after are made.
#[test]
fn a_server_that_loses_its_slabs_is_sent_them_again() {
    use kerf_generate::live::{Ask, LiveOptions};
    use kerf_generate_api::session::Outcome;
    let project = still_scene();
    let model = InProcess {
        lose: Some(2),
        ..InProcess::new(|_| Fate::Made, &[])
    };
    let asks: Vec<Ask> = (0..8).chain(0..4).map(Ask::play).collect();
    let options = LiveOptions {
        chunk: Some(4),
        round_trip_bytes: 0,
        ..Default::default()
    };
    let (report, came) = streamed(&project, &model, &asks, &options);
    let report = report.unwrap();
    let made: Vec<bool> = came
        .iter()
        .map(|delivery| matches!(delivery.outcome, Outcome::Made(_)))
        .collect();
    assert_eq!(made, [[true; 4], [false; 4], [true; 4]].concat());
    for frame in &report.frames[4..8] {
        let why = frame.dropped.as_deref().unwrap();
        assert!(why.contains("no slab"), "{why}");
    }
    let wire = model.wire.lock().unwrap();
    // The first frame names two slabs no other does: how it moved, and what of it is new.
    let slabs = wire.frames[0].3.len() + 2;
    assert_eq!(wire.slabs.len(), slabs);
    // Every slab sent once before the loss, and once after it.
    assert_eq!(wire.puts, 2 * slabs);
    assert_eq!(report.slabs.sent, 2 * slabs as u64);
    assert_eq!(report.sessions, 1);
}

/// A session's paired references are sent as slabs before it is opened and named as it opens,
/// as is a session opened after a chunk was not taken, and every frame names them.
#[test]
fn a_sessions_references_are_sent_before_it_opens() {
    use kerf_engine::render::kpb2::{PacketOptions, Packets, RefAsk};
    use kerf_generate::live::{Ask, LiveOptions, LiveRef};
    let project = moving_scene();
    let mut packets = Packets::new(
        &project,
        kerf_model::Catalog::builtin(),
        &PacketOptions {
            refs: vec![RefAsk {
                frame: 2,
                clip: "orb".to_owned(),
            }],
            ..packet_options()
        },
    )
    .unwrap();
    let said: Vec<_> = packets
        .refs()
        .iter()
        .map(|held| held.said.clone())
        .collect();
    let options = LiveOptions {
        chunk: Some(4),
        refs: packets
            .refs()
            .iter()
            .map(|held| LiveRef {
                said: held.said.clone(),
                slabs: held.slabs().map(<[u8]>::to_vec).collect(),
            })
            .collect(),
        ..Default::default()
    };
    // The second chunk is not taken: a session is opened again, with them again.
    let model = InProcess::new(|_| Fate::Made, &[2]);
    let asks: Vec<Ask> = (0..8).map(Ask::play).collect();
    let size = packets.size();
    let report = kerf_generate::live::drive(
        &model,
        &project,
        &kerf_model::Id::new("s1").unwrap(),
        size,
        &asks,
        &mut |frame| packets.request(frame),
        &options,
        &OracleContext::default(),
        &mut |_, _| {},
    )
    .unwrap();
    assert_eq!(report.sessions, 2);
    let wire = model.wire.lock().unwrap();
    assert_eq!(wire.refs, [said.clone(), said.clone()]);
    for bytes in packets.refs()[0].slabs() {
        let sha256 = kerf_generate_api::kpb2::sha256(bytes);
        assert_eq!(wire.slabs.get(&sha256).map(Vec::as_slice), Some(bytes));
    }
    assert!(!wire.frames.is_empty());
    for (_, _, stream_c, _) in &wire.frames {
        assert_eq!(stream_c.paired_refs, said);
    }
}

/// A drive that ends in an error closes every session it opened.
#[test]
fn a_drive_that_ends_in_an_error_still_closes_its_session() {
    use kerf_generate::live::{Ask, LiveOptions};
    let project = moving_scene();
    let model = InProcess::new(|_| Fate::Made, &[1, 2, 3]);
    let asks: Vec<Ask> = (0..8).chain(0..4).map(Ask::play).collect();
    let options = LiveOptions {
        chunk: Some(4),
        ..Default::default()
    };
    let (report, came) = streamed(&project, &model, &asks, &options);
    let error = report.unwrap_err();
    assert!(error.contains("3 chunks in a row"), "{error}");
    assert_eq!(came.len(), 12);
    let wire = model.wire.lock().unwrap();
    assert_eq!(wire.opened, 3);
    assert_eq!(wire.closed, 3);
}

/// A chunk of no frames is refused, though the server lists one; with none asked, the server's
/// other chunks are taken.
#[test]
fn a_chunk_of_no_frames_is_refused() {
    use kerf_generate::live::{Ask, LiveOptions};
    let project = moving_scene();
    let asks: Vec<Ask> = (0..4).map(Ask::play).collect();
    let model = InProcess {
        takes: Some(vec![0, 4]),
        ..InProcess::new(|_| Fate::Made, &[])
    };
    let options = LiveOptions {
        chunk: Some(0),
        ..Default::default()
    };
    let (report, came) = streamed(&project, &model, &asks, &options);
    let error = report.unwrap_err();
    assert!(error.contains("takes [4] frames at once, not 0"), "{error}");
    assert!(came.is_empty());
    let (report, came) = streamed(&project, &model, &asks, &LiveOptions::default());
    assert_eq!(report.unwrap().chunk_frames, 4);
    assert_eq!(came.len(), 4);
}
