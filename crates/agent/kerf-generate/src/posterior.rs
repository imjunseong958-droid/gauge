//! A render model's server that speaks Posterior v2 (`{"url": "https://…", "protocol":
//! "posterior-v2"}`): what it serves, slabs sent to it once, sessions whose frames it answers as
//! they come, and `.kpb2` files in batch ([`kerf_generate_api::posterior`]).
//!
//! Its key is found as a generation server's is ([`crate::key`]): the system's keychain under
//! `generation/<provider>`, else one the host gave, else `KERF_GENERATION_KEY`. Every request
//! carries it as `Authorization: Bearer <key>`, with `X-Kerf-Posterior-Version: 2`; nothing
//! Kerf says or writes holds it.
//!
//! A session's frames go one `POST /v2/sessions/{id}/stream` a chunk, on a connection the
//! client keeps alive, and come back in its answer, each handed on as it is read rather than
//! when the answer ends ([`Session::stream`]). The frames are the same container a
//! WebSocket or an HTTP/2 stream would carry, one message each ([`kerf_generate_api::kpb2`]),
//! so another transport changes this file alone.

use crate::endpoint::{agent, refused, KEY_ENV};
use crate::settings::{Protocol, Settings};
use crate::Generator;
use kerf_generate_api::kpb2::{
    self, decode_responses, verify_posterior_consistency_with_policy, Container, FrameEncoder,
    FrameRequest, FrameResponse, Kind, Kpb2Manifest, PacketData, PacketTensor, TensorOut,
};
use kerf_generate_api::posterior::{
    f16_from_f32, path, Camera, Capabilities, Clock, Continuity, Dtype, Intrinsics, Mode, Pose,
    PosteriorPolicy, SessionClosed, SessionOpen, SessionOpened, SlabStored, StreamC, VisibleEntity,
    FRAMES_CONTENT_TYPE, KPB2_CONTENT_TYPE, POSTERIOR_VERSION, PROVIDER_PROTOCOL, VERSION_HEADER,
};
use kerf_generate_api::session::{
    OracleBackendKind, OracleContext, OracleDescriptor, OracleError, OracleResult, PosteriorOracle,
    PosteriorSession, SlabPut,
};
use kerf_generate_api::{Sha256, AUTHORIZATION};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::time::{Duration, Instant};

/// The most bytes a file or a slab is read to. A session's answers are read to what its frames
/// can be ([`kpb2::most_response_frame`]).
const MOST_ANSWER: u64 = 1 << 32;

/// A Posterior v2 server, with the key it is spoken to with.
pub struct PosteriorClient {
    provider: String,
    url: String,
    key: String,
    agent: ureq::Agent,
}

impl std::fmt::Debug for PosteriorClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The key is never said, not even here.
        formatter
            .debug_struct("PosteriorClient")
            .field("provider", &self.provider)
            .field("url", &self.url)
            .finish_non_exhaustive()
    }
}

/// The Posterior v2 provider of the person's `generation.json` ([`Generator::default_file`]):
/// the one named, or the only one there is.
pub fn client(provider: Option<&str>) -> Result<PosteriorClient, String> {
    let file = Generator::default_file();
    let settings = Settings::read(&file)?;
    let servers: Vec<(&str, &str)> = settings.posterior_providers().collect();
    let (name, url) = match provider {
        Some(name) => match servers.iter().find(|(said, _)| *said == name) {
            Some(found) => *found,
            None if settings.providers().any(|(said, _)| said == name) => {
                return Err(format!(
                    "provider `{name}` of {} is no Posterior v2 server: give it \"protocol\": \"{PROVIDER_PROTOCOL}\"",
                    file.display()
                ));
            }
            None => {
                return Err(format!(
                    "{} sets up no provider `{name}`: add {{\"providers\": {{\"{name}\": {{\"url\": \"https://…\", \"protocol\": \"{PROVIDER_PROTOCOL}\"}}}}}}",
                    file.display()
                ));
            }
        },
        None => match servers.as_slice() {
            [only] => *only,
            [] => {
                return Err(format!(
                    "{} sets up no Posterior v2 server: add {{\"providers\": {{\"<name>\": {{\"url\": \"https://…\", \"protocol\": \"{PROVIDER_PROTOCOL}\"}}}}}}",
                    file.display()
                ));
            }
            several => {
                return Err(format!(
                    "{} sets up several Posterior v2 servers ({}): name one",
                    file.display(),
                    several
                        .iter()
                        .map(|(name, _)| *name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        },
    };
    debug_assert_eq!(settings.protocol(name), Protocol::PosteriorV2);
    let key = crate::key(name).ok_or_else(|| {
        format!("provider `{name}` has no key: set it in Settings ▸ Generation, or in {KEY_ENV}")
    })?;
    Ok(PosteriorClient::new(name, url, &key))
}

impl PosteriorClient {
    /// The server of provider `provider` at `url`, spoken to with `key`.
    pub fn new(provider: &str, url: &str, key: &str) -> Self {
        Self {
            provider: provider.to_owned(),
            url: url.trim_end_matches('/').to_owned(),
            key: key.to_owned(),
            agent: agent(Some(Duration::from_secs(120))),
        }
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    fn at(&self, path: &str) -> String {
        format!("{}{path}", self.url)
    }

    fn unreached(&self, error: ureq::Error) -> String {
        format!("cannot reach {}: {error}", self.url)
    }

    /// Why the server refused, from its answer: the key, or what it says.
    fn refused(&self, response: &mut ureq::http::Response<ureq::Body>) -> String {
        refused(&self.url, response)
    }

    fn get(&self, path: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        self.agent
            .get(self.at(path))
            .header(AUTHORIZATION, format!("Bearer {}", self.key))
            .header(VERSION_HEADER, POSTERIOR_VERSION.to_string())
    }

    fn head(&self, path: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        self.agent
            .head(self.at(path))
            .header(AUTHORIZATION, format!("Bearer {}", self.key))
            .header(VERSION_HEADER, POSTERIOR_VERSION.to_string())
    }

    fn delete(&self, path: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        self.agent
            .delete(self.at(path))
            .header(AUTHORIZATION, format!("Bearer {}", self.key))
            .header(VERSION_HEADER, POSTERIOR_VERSION.to_string())
    }

    fn post(&self, path: &str) -> ureq::RequestBuilder<ureq::typestate::WithBody> {
        self.agent
            .post(self.at(path))
            .header(AUTHORIZATION, format!("Bearer {}", self.key))
            .header(VERSION_HEADER, POSTERIOR_VERSION.to_string())
    }

    fn put(&self, path: &str) -> ureq::RequestBuilder<ureq::typestate::WithBody> {
        self.agent
            .put(self.at(path))
            .header(AUTHORIZATION, format!("Bearer {}", self.key))
            .header(VERSION_HEADER, POSTERIOR_VERSION.to_string())
    }

    /// What the server serves. One that speaks another version is refused.
    pub fn capabilities(&self) -> Result<Capabilities, String> {
        let mut answer = self
            .get(path::CAPABILITIES)
            .call()
            .map_err(|error| self.unreached(error))?;
        if !answer.status().is_success() {
            return Err(self.refused(&mut answer));
        }
        let said: Capabilities = answer.body_mut().read_json().map_err(|error| {
            format!(
                "{} said what it serves in a way Kerf does not read: {error}",
                self.url
            )
        })?;
        if said.posterior != POSTERIOR_VERSION {
            return Err(format!(
                "{} speaks Posterior v{}, and this Kerf speaks v{POSTERIOR_VERSION}: use a Kerf and a server of one version",
                self.url, said.posterior
            ));
        }
        Ok(said)
    }

    /// Whether the server holds slab `sha256`.
    pub fn has_slab(&self, sha256: &Sha256) -> Result<bool, String> {
        let mut answer = self
            .head(&path::slab(sha256))
            .call()
            .map_err(|error| self.unreached(error))?;
        match answer.status().as_u16() {
            200 => Ok(true),
            404 => Ok(false),
            _ => Err(self.refused(&mut answer)),
        }
    }

    /// Have the server hold `bytes` as a slab: asked first whether it does, and sent only
    /// where it does not.
    pub fn put_slab(&self, bytes: &[u8]) -> Result<SlabPut, String> {
        let sha256 = kpb2::sha256(bytes);
        if self.has_slab(&sha256)? {
            return Ok(SlabPut {
                sha256,
                sent: false,
            });
        }
        let mut answer = self
            .put(&path::slab(&sha256))
            .header("Content-Type", "application/octet-stream")
            .send(bytes)
            .map_err(|error| self.unreached(error))?;
        if !answer.status().is_success() {
            return Err(self.refused(&mut answer));
        }
        let SlabStored { sha256: kept } = answer
            .body_mut()
            .read_json()
            .map_err(|error| format!("{} did not say which slab it kept: {error}", self.url))?;
        if kept != sha256 {
            return Err(format!("{} kept slab {kept} for {sha256}", self.url));
        }
        Ok(SlabPut { sha256, sent: true })
    }

    /// Slab `sha256`, checked to be the bytes it names.
    pub fn get_slab(&self, sha256: &Sha256) -> Result<Vec<u8>, String> {
        let mut answer = self
            .get(&path::slab(sha256))
            .call()
            .map_err(|error| self.unreached(error))?;
        if !answer.status().is_success() {
            return Err(self.refused(&mut answer));
        }
        let bytes = answer
            .body_mut()
            .with_config()
            .limit(MOST_ANSWER)
            .read_to_vec()
            .map_err(|error| self.unreached(error))?;
        if kpb2::sha256(&bytes) != *sha256 {
            return Err(format!(
                "the slab {} sent is not {sha256}: it came cut short, or changed on the way",
                self.url
            ));
        }
        Ok(bytes)
    }

    /// A session as `open` asks.
    pub fn open(&self, open: &SessionOpen) -> Result<Session<'_>, String> {
        let mut answer = self
            .post(path::SESSIONS)
            .send_json(open)
            .map_err(|error| self.unreached(error))?;
        if !answer.status().is_success() {
            return Err(self.refused(&mut answer));
        }
        let SessionOpened {
            session_id,
            chunk_frames,
            ..
        } = answer.body_mut().read_json().map_err(|error| {
            format!(
                "{} did not say what it named the session: {error}",
                self.url
            )
        })?;
        if chunk_frames == 0 {
            return Err(format!(
                "{} opened a session that takes no frames at once",
                self.url
            ));
        }
        Ok(Session {
            client: self,
            id: session_id,
            chunk_frames,
            encoder: FrameEncoder::new(),
            most_frame: kpb2::most_response_frame(open.size),
        })
    }

    /// What `model` (or the server's one) makes of the `.kpb2` file `file`, as a `.kpb2` file,
    /// checked to read.
    pub fn posterior(&self, file: &[u8], model: Option<&str>) -> Result<Vec<u8>, String> {
        let mut request = self.post(path::POSTERIOR);
        if let Some(model) = model {
            request = request.query("model", model);
        }
        let mut answer = request
            .header("Content-Type", KPB2_CONTENT_TYPE)
            .send(file)
            .map_err(|error| self.unreached(error))?;
        if !answer.status().is_success() {
            return Err(self.refused(&mut answer));
        }
        let made = answer
            .body_mut()
            .with_config()
            .limit(MOST_ANSWER)
            .read_to_vec()
            .map_err(|error| self.unreached(error))?;
        let read = Container::parse(&made, Kind::File)
            .map_err(|error| format!("{} answered a file Kerf does not read: {error}", self.url))?;
        read.verify_hashes()
            .map_err(|error| format!("{} answered a file Kerf does not read: {error}", self.url))?;
        Ok(made)
    }
}

/// An open session of a [`PosteriorClient`].
pub struct Session<'a> {
    client: &'a PosteriorClient,
    id: String,
    chunk_frames: u32,
    encoder: FrameEncoder,
    /// The most bytes one frame of its answers is read to: what a frame of its size can be.
    most_frame: u64,
}

impl Session<'_> {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn chunk_frames(&self) -> u32 {
        self.chunk_frames
    }

    /// Send `frames` (at most [`Session::chunk_frames`]), and the server's answer once it took
    /// them.
    fn send(
        &mut self,
        frames: &[FrameRequest],
    ) -> Result<ureq::http::Response<ureq::Body>, String> {
        if frames.is_empty() || frames.len() > self.chunk_frames as usize {
            return Err(format!(
                "a session's step carries 1 to {} frames, not {}",
                self.chunk_frames,
                frames.len()
            ));
        }
        let client = self.client;
        // The Stream C the server holds moves on only once it took the frames: a chunk it did
        // not take is sent again as a patch over what it does hold.
        let mut encoder = self.encoder.clone();
        let body = encoder
            .encode(frames)
            .map_err(|error| format!("the frames cannot be written: {error}"))?;
        let mut answer = client
            .post(&path::stream(&self.id))
            .header("Content-Type", FRAMES_CONTENT_TYPE)
            .send(&body[..])
            .map_err(|error| client.unreached(error))?;
        if !answer.status().is_success() {
            return Err(client.refused(&mut answer));
        }
        self.encoder = encoder;
        Ok(answer)
    }

    /// The model's frames for `frames`, each handed to `made` as soon as it is whole, in the
    /// order the server sends them, before the frames after it arrive. An error is a chunk the
    /// server did not take. Once it took it, an answer that breaks off or that Kerf does not
    /// read ends the reading, and is said: none where the answer came whole.
    pub fn stream(
        &mut self,
        frames: &[FrameRequest],
        made: &mut dyn FnMut(FrameResponse),
    ) -> Result<Option<String>, String> {
        let mut answer = self.send(frames)?;
        let url = &self.client.url;
        let most_frame = self.most_frame;
        let most = most_frame.saturating_mul(frames.len() as u64);
        let mut reader = answer.body_mut().with_config().limit(most).reader();
        loop {
            let frame = match kpb2::read_next(&mut reader, most_frame) {
                Ok(Some(frame)) => frame,
                Ok(None) => return Ok(None),
                Err(error) => return Ok(Some(format!("{url} broke off its answer: {error}"))),
            };
            match decode_responses(&frame) {
                Ok(answered) => answered.into_iter().for_each(&mut *made),
                Err(error) => {
                    return Ok(Some(format!(
                        "{url} answered a frame Kerf does not read: {error}"
                    )));
                }
            }
        }
    }

    /// The model's frames for `frames`, in order: at most [`Session::chunk_frames`] at once.
    pub fn step(&mut self, frames: &[FrameRequest]) -> Result<Vec<FrameResponse>, String> {
        let client = self.client;
        let most = self.most_frame.saturating_mul(frames.len() as u64);
        let made = self
            .send(frames)?
            .body_mut()
            .with_config()
            .limit(most)
            .read_to_vec()
            .map_err(|error| client.unreached(error))?;
        let answered = decode_responses(&made).map_err(|error| {
            format!("{} answered frames Kerf does not read: {error}", client.url)
        })?;
        let sent: Vec<u64> = frames.iter().map(|frame| frame.seq_id).collect();
        let got: Vec<u64> = answered.iter().map(|frame| frame.seq_id).collect();
        if sent != got {
            return Err(format!(
                "{} answered frames {got:?} for frames {sent:?}",
                client.url
            ));
        }
        Ok(answered)
    }

    /// Close the session.
    pub fn close(self) -> Result<SessionClosed, String> {
        let client = self.client;
        let mut answer = client
            .delete(&path::session(&self.id))
            .call()
            .map_err(|error| client.unreached(error))?;
        if !answer.status().is_success() {
            return Err(client.refused(&mut answer));
        }
        answer
            .body_mut()
            .read_json()
            .map_err(|error| format!("{} did not say it closed the session: {error}", client.url))
    }
}

fn oracle_error(why: String) -> OracleError {
    OracleError::Backend(why)
}

impl PosteriorOracle for PosteriorClient {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: format!("posterior.{}", self.provider),
            name: format!("Posterior v2 at {}", self.url),
            kind: OracleBackendKind::RemoteApi,
            deterministic: false,
            version: POSTERIOR_VERSION.to_string(),
        }
    }

    fn capabilities(&self, ctx: &OracleContext) -> OracleResult<Capabilities> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        PosteriorClient::capabilities(self).map_err(OracleError::Unavailable)
    }

    fn put_slab(&self, bytes: &[u8], ctx: &OracleContext) -> OracleResult<SlabPut> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        PosteriorClient::put_slab(self, bytes).map_err(oracle_error)
    }

    fn open_session(
        &self,
        open: &SessionOpen,
        ctx: &OracleContext,
    ) -> OracleResult<Box<dyn PosteriorSession + '_>> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        Ok(Box::new(self.open(open).map_err(oracle_error)?))
    }

    fn posterior(
        &self,
        kpb2: &[u8],
        model: Option<&str>,
        ctx: &OracleContext,
    ) -> OracleResult<Vec<u8>> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        PosteriorClient::posterior(self, kpb2, model).map_err(oracle_error)
    }
}

impl PosteriorSession for Session<'_> {
    fn id(&self) -> &str {
        &self.id
    }

    fn chunk_frames(&self) -> u32 {
        self.chunk_frames
    }

    fn step(
        &mut self,
        frames: &[FrameRequest],
        ctx: &OracleContext,
    ) -> OracleResult<Vec<FrameResponse>> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        Session::step(self, frames).map_err(oracle_error)
    }

    fn stream(
        &mut self,
        frames: &[FrameRequest],
        ctx: &OracleContext,
        made: &mut dyn FnMut(FrameResponse),
    ) -> OracleResult<Option<String>> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        Session::stream(self, frames, made).map_err(oracle_error)
    }

    fn close(self: Box<Self>, ctx: &OracleContext) -> OracleResult<SessionClosed> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        Session::close(*self).map_err(oracle_error)
    }
}

/// What [`probe`] does: the model, the size of its frames, how many, and which is a cut.
#[derive(Clone, Debug)]
pub struct ProbeOptions {
    /// The model, or the first that does `forward`.
    pub model: Option<String>,
    pub size: [u32; 2],
    pub frames: u32,
    /// The frame that is a cut; none for none.
    pub cut_at: Option<u32>,
    /// Pixels whose precision is this or more are observed, and are to come back unchanged.
    pub min_precision: f64,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self {
            model: None,
            size: [16, 8],
            frames: 6,
            cut_at: Some(3),
            min_precision: 4.0,
        }
    }
}

/// What [`probe`] found, as `kerf posterior probe` prints it.
#[derive(Clone, Debug, Serialize)]
pub struct ProbeReport {
    pub provider: String,
    pub url: String,
    pub posterior: u32,
    pub model: String,
    pub models: Vec<String>,
    pub transports: Vec<String>,
    /// Where Kerf and the server read a tensor differently: none for a server Kerf speaks to.
    pub disagreements: Vec<String>,
    /// The footage plate, sent twice: the second time it is held already, and nothing is sent.
    pub slabs: Vec<Value>,
    pub session: Value,
    pub batch: Value,
}

/// A frame of a small scene the probe sends: a gradient the engine drew, footage over it (a
/// slab), observed on the left quarter, one entity, and Stream B's required tensors.
fn probe_frame(
    frame: u32,
    size: [u32; 2],
    continuity: Continuity,
    shot: u32,
    footage: &Sha256,
    min_precision: f64,
) -> FrameRequest {
    let [width, height] = size;
    let pixels = width as usize * height as usize;
    let shape = |channels| [1, height, width, channels];
    let mut radiance = Vec::with_capacity(pixels * 3);
    let mut precision = Vec::with_capacity(pixels);
    let mut world = Vec::with_capacity(pixels * 3);
    for row in 0..height {
        for column in 0..width {
            let across = column as f32 / width as f32;
            radiance.extend([across + frame as f32 * 0.125, 0.5, 1.0 - across]);
            precision.push(if column < width / 4 { 8.0 } else { 0.5 });
            world.extend([column as f32 * 0.01, row as f32 * 0.01, 3.0]);
        }
    }
    let half = width as f64 / 2.0;
    FrameRequest {
        seq_id: u64::from(frame),
        stream_c: StreamC {
            camera: Camera {
                intrinsics: Intrinsics {
                    fx: half,
                    fy: half,
                    cx: half,
                    cy: height as f64 / 2.0,
                    width,
                    height,
                },
                world_from_camera: Pose::IDENTITY,
                focus_distance_m: None,
                f_stop: None,
                shutter_s: None,
            },
            clock: Clock {
                time_flicks: i64::from(frame) * 29_400_000,
                dt_flicks: 29_400_000,
                speed_ratio: 1.0,
                shot_id: format!("shot{shot}"),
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
            policy: PosteriorPolicy {
                mode: Mode::Forward,
                preserve_observed_min_precision: Some(min_precision),
                ..Default::default()
            },
            extra: Map::new(),
        },
        tensors: vec![
            PacketTensor::floats("direct_radiance", Dtype::F16, shape(3), &radiance),
            PacketTensor {
                name: "footage_rgb".into(),
                dtype: Dtype::F16,
                shape: shape(3),
                data: PacketData::Slab(footage.clone()),
            },
            PacketTensor::floats("footage_alpha", Dtype::F16, shape(1), &vec![0.5; pixels]),
            PacketTensor::floats("precision", Dtype::F32, shape(1), &precision),
            PacketTensor::floats("depth", Dtype::F32, shape(1), &vec![3.0; pixels]),
            PacketTensor::floats("world_xyz", Dtype::F32, shape(3), &world),
            PacketTensor::floats("canonical_xyz", Dtype::F32, shape(3), &world),
            PacketTensor::integers("entity_id", Dtype::U32, shape(1), &vec![7; pixels]),
        ],
    }
}

/// Run a small scene through the server as Kerf would: what it serves, the footage plate sent
/// as a slab (and again, when nothing is sent), a session of `options.frames` frames with a cut
/// at `options.cut_at`, closed, and the same frames as one `.kpb2` file. Every frame's observed
/// pixels are checked to come back as observed.
pub fn probe(client: &PosteriorClient, options: &ProbeOptions) -> Result<ProbeReport, String> {
    let capabilities = client.capabilities()?;
    let model = match &options.model {
        Some(name) => capabilities
            .model(name)
            .ok_or_else(|| format!("{} serves no model `{name}`", client.url()))?,
        None => capabilities
            .models
            .iter()
            .find(|model| model.modes.contains(&Mode::Forward))
            .ok_or_else(|| format!("{} serves no model that does `forward`", client.url()))?,
    };
    let [width, height] = options.size;
    let pixels = width as usize * height as usize;
    let footage: Vec<f32> = (0..pixels * 3).map(|at| (at % 7) as f32 / 4.0).collect();
    let footage_bytes: Vec<u8> = footage
        .iter()
        .flat_map(|value| f16_from_f32(*value).to_le_bytes())
        .collect();
    let first = client.put_slab(&footage_bytes)?;
    let again = client.put_slab(&footage_bytes)?;
    let slabs = vec![
        json!({"sha256": first.sha256, "sent": first.sent}),
        json!({"sha256": again.sha256, "sent": again.sent}),
    ];
    if again.sent {
        return Err("the footage plate was sent twice: the server did not keep it".to_owned());
    }
    let mut shot = 0;
    let frames: Vec<FrameRequest> = (0..options.frames)
        .map(|frame| {
            let continuity = if Some(frame) == options.cut_at {
                shot += 1;
                Continuity::Cut
            } else {
                Continuity::Continuous
            };
            probe_frame(
                frame,
                options.size,
                continuity,
                shot,
                &first.sha256,
                options.min_precision,
            )
        })
        .collect();
    let precision: Vec<f32> = (0..pixels)
        .map(|pixel| {
            if pixel % (width as usize) < (width / 4) as usize {
                8.0
            } else {
                0.5
            }
        })
        .collect();
    // The largest chunk of 4 frames or fewer the model takes, else the smallest it takes.
    let takes = || model.supported_chunk_frames.iter().copied();
    let chunk = takes()
        .filter(|chunk| (1..=4).contains(chunk))
        .max()
        .or_else(|| takes().filter(|chunk| *chunk > 0).min())
        .ok_or_else(|| format!("model `{}` says no chunk of frames it takes", model.name))?;
    let mut session = client.open(&SessionOpen {
        model: model.name.clone(),
        size: options.size,
        chunk_frames: chunk,
        prompt: None,
        paired_refs: Vec::new(),
        extra: Map::new(),
    })?;
    let session_id = session.id().to_owned();
    let mut answered = Vec::new();
    for chunk_frames in frames.chunks(session.chunk_frames() as usize) {
        let started = Instant::now();
        let made = session.step(chunk_frames)?;
        let round_trip_ms = started.elapsed().as_secs_f64() * 1000.0;
        for (sent, made) in chunk_frames.iter().zip(made) {
            if let Some(error) = &made.manifest.error {
                return Err(format!("frame {} was not made: {error}", sent.seq_id));
            }
            let rgb = made
                .tensor("hdr_linear_rgb")
                .and_then(PacketTensor::bytes)
                .ok_or_else(|| format!("frame {} came back with no hdr_linear_rgb", sent.seq_id))?;
            let aniso = sent
                .tensors
                .iter()
                .find(|t| t.name == "anisotropy")
                .and_then(PacketTensor::to_floats);
            let observed = verify_posterior_consistency_with_policy(
                &footage_bytes,
                &precision,
                aniso.as_deref(),
                options.min_precision,
                sent.stream_c.policy.use_metric_nyquist_gating,
                rgb,
            )
            .map_err(|why| format!("frame {}: {why}", sent.seq_id))?;
            answered.push(json!({
                "seq_id": made.seq_id,
                "continuity": sent.stream_c.clock.continuity,
                "elapsed_ms": made.manifest.elapsed_ms,
                "round_trip_ms": round_trip_ms,
                "observed_consistency_rms": made.manifest.observed_consistency_rms,
                "observed_pixels_kept": observed,
                "tensors": made.tensors.iter().map(|tensor| &tensor.name).collect::<Vec<_>>(),
                "model_says": made.manifest.extra,
            }));
        }
    }
    let closed = session.close()?;
    let session = json!({
        "session_id": session_id,
        "chunk_frames": chunk,
        "frames": answered,
        "closed": closed,
    });

    // The same frames as one file, every tensor stacked over the frames, the plate inline.
    let mut stacked: Vec<(String, Dtype, u32, Vec<u8>)> = Vec::new();
    for frame in &frames {
        for tensor in &frame.tensors {
            let bytes = match &tensor.data {
                PacketData::Inline(bytes) => bytes.clone(),
                PacketData::Slab(_) => footage_bytes.clone(),
            };
            match stacked.iter_mut().find(|(name, ..)| *name == tensor.name) {
                Some((.., held)) => held.extend(bytes),
                None => stacked.push((tensor.name.clone(), tensor.dtype, tensor.shape[3], bytes)),
            }
        }
    }
    let manifest = Kpb2Manifest {
        frames: options.frames,
        size: options.size,
        tensors: Vec::new(),
        stream_c: frames.iter().map(|frame| frame.stream_c.clone()).collect(),
        cross_time_holdout: None,
        extra: Map::new(),
    };
    let tensors: Vec<TensorOut<'_>> = stacked
        .iter()
        .map(|(name, dtype, channels, bytes)| TensorOut {
            name,
            dtype: *dtype,
            shape: [options.frames, height, width, *channels],
            data: kpb2::Data::Inline(bytes),
        })
        .collect();
    let file = kpb2::encode(
        Kind::File,
        0,
        Continuity::Continuous,
        kpb2::manifest_object(&manifest).map_err(|error| error.to_string())?,
        &tensors,
        true,
    )
    .map_err(|error| format!("the file cannot be written: {error}"))?;
    let started = Instant::now();
    let made = client.posterior(&file, Some(&model.name))?;
    let round_trip_ms = started.elapsed().as_secs_f64() * 1000.0;
    let read = Container::parse(&made, Kind::File).map_err(|error| error.to_string())?;
    let rgb = read
        .tensor("hdr_linear_rgb")
        .and_then(|view| view.data)
        .ok_or("the file came back with no hdr_linear_rgb")?;
    let frame_bytes = pixels * 6;
    let mut kept = 0;
    for (frame, sent) in frames.iter().enumerate().take(options.frames as usize) {
        let made = rgb
            .get(frame * frame_bytes..(frame + 1) * frame_bytes)
            .ok_or("the file came back with fewer frames than it was sent")?;
        let aniso = sent
            .tensors
            .iter()
            .find(|t| t.name == "anisotropy")
            .and_then(PacketTensor::to_floats);
        kept += verify_posterior_consistency_with_policy(
            &footage_bytes,
            &precision,
            aniso.as_deref(),
            options.min_precision,
            sent.stream_c.policy.use_metric_nyquist_gating,
            made,
        )
        .map_err(|why| format!("frame {frame} of the file: {why}"))?;
    }
    let batch = json!({
        "bytes_sent": file.len(),
        "bytes_answered": made.len(),
        "round_trip_ms": round_trip_ms,
        "tensors": read.entries.iter().map(|entry| json!({"name": entry.name, "shape": entry.shape})).collect::<Vec<_>>(),
        "observed_pixels_kept": kept,
    });
    Ok(ProbeReport {
        provider: client.provider().to_owned(),
        url: client.url().to_owned(),
        posterior: capabilities.posterior,
        model: model.name.clone(),
        models: capabilities
            .models
            .iter()
            .map(|model| model.name.clone())
            .collect(),
        transports: capabilities.transports.clone(),
        disagreements: capabilities.disagreements(),
        slabs,
        session,
        batch,
    })
}

/// What `kerf posterior contract` prints: Posterior v2 as this Kerf speaks it.
pub fn contract() -> Value {
    use kerf_generate_api::posterior::{transport, CATALOG};
    json!({
        "posterior": POSTERIOR_VERSION,
        "version_header": VERSION_HEADER,
        "provider_protocol": PROVIDER_PROTOCOL,
        "container": {
            "format_version": kpb2::FORMAT_VERSION,
            "header_len": kpb2::HEADER_LEN,
            "align": kpb2::ALIGN,
            "magic": {
                "file": String::from_utf8_lossy(&Kind::File.magic()),
                "request": String::from_utf8_lossy(&Kind::Request.magic()),
                "response": String::from_utf8_lossy(&Kind::Response.magic()),
            },
        },
        "content_types": {"frames": FRAMES_CONTENT_TYPE, "kpb2": KPB2_CONTENT_TYPE},
        "paths": {
            "capabilities": path::CAPABILITIES,
            "slab": path::slab(&Sha256::parse(&"0".repeat(64)).expect("64 hex digits")).replace(&"0".repeat(64), "{sha256}"),
            "sessions": path::SESSIONS,
            "session": path::session("{id}"),
            "stream": path::stream("{id}"),
            "posterior": path::POSTERIOR,
        },
        "transports": [transport::HTTP_SLAB, transport::HTTP_FRAMES, transport::HTTP_BUNDLE],
        "catalog": CATALOG,
    })
}
