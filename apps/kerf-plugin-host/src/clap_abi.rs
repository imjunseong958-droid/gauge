//! Native CLAP 1.2 C ABI host implementation (`clap_entry`, `clap_plugin_factory`,
//! `CLAP_PRESET_DISCOVERY_FACTORY_ID`, `clap.params`, `clap.state`, `clap.latency`,
//! `clap.remote-controls`, `clap.preset-load`, and full audio + MIDI/MPE/automation `process`).

#![expect(
    unsafe_code,
    reason = "CLAP 1.2 plugins expose a standard C ABI loaded via dlopen/dlsym"
)]

use crate::dynlib::DynLib;
use kerf_audio::midi::ScheduledMidiKind;
use kerf_audio::plugin::{
    PluginDescriptor, PluginFormat, PluginInstance, PluginKind, PluginMidiEvent, PluginParamInfo,
    PluginPresetMeta, RemoteControlPage,
};
use kerf_audio::CHANNELS;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::ptr;

const CLAP_NAME_SIZE: usize = 256;
const CLAP_PATH_SIZE: usize = 1024;
const CLAP_REMOTE_CONTROLS_COUNT: usize = 8;

const CLAP_PARAM_IS_STEPPED: u32 = 1 << 0;
const CLAP_CORE_EVENT_SPACE_ID: u16 = 0;

const CLAP_EVENT_NOTE_ON: u16 = 0;
const CLAP_EVENT_NOTE_OFF: u16 = 1;
const CLAP_EVENT_NOTE_EXPRESSION: u16 = 4;
const CLAP_EVENT_PARAM_VALUE: u16 = 5;
const CLAP_EVENT_MIDI: u16 = 10;

const CLAP_NOTE_EXPRESSION_BRIGHTNESS: i32 = 3;
const CLAP_NOTE_EXPRESSION_TUNING: i32 = 4;
const CLAP_NOTE_EXPRESSION_PRESSURE: i32 = 5;

const CLAP_PRESET_DISCOVERY_LOCATION_FILE: u32 = 0;
const CLAP_PRESET_DISCOVERY_LOCATION_PLUGIN: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct ClapVersion {
    major: u32,
    minor: u32,
    revision: u32,
}

const CLAP_VERSION_1_2_0: ClapVersion = ClapVersion {
    major: 1,
    minor: 2,
    revision: 0,
};

#[repr(C)]
struct ClapPluginEntry {
    clap_version: ClapVersion,
    init: Option<unsafe extern "C" fn(plugin_path: *const c_char) -> bool>,
    deinit: Option<unsafe extern "C" fn()>,
    get_factory: Option<unsafe extern "C" fn(factory_id: *const c_char) -> *const c_void>,
}

#[repr(C)]
struct ClapPluginDescriptor {
    clap_version: ClapVersion,
    id: *const c_char,
    name: *const c_char,
    vendor: *const c_char,
    url: *const c_char,
    manual_url: *const c_char,
    support_url: *const c_char,
    version: *const c_char,
    description: *const c_char,
    features: *const *const c_char,
}

#[repr(C)]
struct ClapPluginFactory {
    get_plugin_count: Option<unsafe extern "C" fn(factory: *const ClapPluginFactory) -> u32>,
    get_plugin_descriptor: Option<
        unsafe extern "C" fn(
            factory: *const ClapPluginFactory,
            index: u32,
        ) -> *const ClapPluginDescriptor,
    >,
    create_plugin: Option<
        unsafe extern "C" fn(
            factory: *const ClapPluginFactory,
            host: *const ClapHost,
            plugin_id: *const c_char,
        ) -> *const ClapPlugin,
    >,
}

#[repr(C)]
struct ClapHost {
    clap_version: ClapVersion,
    host_data: *mut c_void,
    name: *const c_char,
    vendor: *const c_char,
    url: *const c_char,
    version: *const c_char,
    get_extension: Option<
        unsafe extern "C" fn(host: *const ClapHost, extension_id: *const c_char) -> *const c_void,
    >,
    request_restart: Option<unsafe extern "C" fn(host: *const ClapHost)>,
    request_process: Option<unsafe extern "C" fn(host: *const ClapHost)>,
    request_callback: Option<unsafe extern "C" fn(host: *const ClapHost)>,
}

#[repr(C)]
struct ClapPlugin {
    desc: *const ClapPluginDescriptor,
    plugin_data: *mut c_void,
    init: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> bool>,
    destroy: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
    activate: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            sample_rate: f64,
            min_frames_count: u32,
            max_frames_count: u32,
        ) -> bool,
    >,
    deactivate: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
    start_processing: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> bool>,
    stop_processing: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
    reset: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
    process:
        Option<unsafe extern "C" fn(plugin: *const ClapPlugin, process: *const ClapProcess) -> i32>,
    get_extension:
        Option<unsafe extern "C" fn(plugin: *const ClapPlugin, id: *const c_char) -> *const c_void>,
    on_main_thread: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
}

#[repr(C)]
struct ClapParamInfo {
    id: u32,
    flags: u32,
    cookie: *mut c_void,
    name: [c_char; CLAP_NAME_SIZE],
    module: [c_char; CLAP_PATH_SIZE],
    min_value: f64,
    max_value: f64,
    default_value: f64,
}

#[repr(C)]
struct ClapPluginParams {
    count: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> u32>,
    get_info: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            param_index: u32,
            param_info: *mut ClapParamInfo,
        ) -> bool,
    >,
    get_value: Option<
        unsafe extern "C" fn(plugin: *const ClapPlugin, param_id: u32, out_value: *mut f64) -> bool,
    >,
    value_to_text: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            param_id: u32,
            value: f64,
            out_buffer: *mut c_char,
            out_buffer_capacity: u32,
        ) -> bool,
    >,
    text_to_value: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            param_id: u32,
            param_value_text: *const c_char,
            out_value: *mut f64,
        ) -> bool,
    >,
    flush: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            in_events: *const ClapInputEvents,
            out_events: *const ClapOutputEvents,
        ),
    >,
}

#[repr(C)]
struct ClapIstream {
    ctx: *mut c_void,
    read: unsafe extern "C" fn(stream: *const ClapIstream, buffer: *mut c_void, size: u64) -> i64,
}

#[repr(C)]
struct ClapOstream {
    ctx: *mut c_void,
    write:
        unsafe extern "C" fn(stream: *const ClapOstream, buffer: *const c_void, size: u64) -> i64,
}

#[repr(C)]
struct ClapPluginState {
    save:
        Option<unsafe extern "C" fn(plugin: *const ClapPlugin, stream: *const ClapOstream) -> bool>,
    load:
        Option<unsafe extern "C" fn(plugin: *const ClapPlugin, stream: *const ClapIstream) -> bool>,
}

#[repr(C)]
struct ClapPluginLatency {
    get: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> u32>,
}

#[repr(C)]
struct ClapRemoteControlsPage {
    section_name: [c_char; CLAP_NAME_SIZE],
    page_id: u32,
    page_name: [c_char; CLAP_NAME_SIZE],
    param_ids: [u32; CLAP_REMOTE_CONTROLS_COUNT],
    is_for_preset: bool,
}

#[repr(C)]
struct ClapPluginRemoteControls {
    count: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> u32>,
    get: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            page_index: u32,
            page: *mut ClapRemoteControlsPage,
        ) -> bool,
    >,
}

#[repr(C)]
struct ClapPluginPresetLoad {
    from_location: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            location_kind: u32,
            location: *const c_char,
            load_key: *const c_char,
        ) -> bool,
    >,
}

#[repr(C)]
struct ClapPluginAudioPorts {
    count: Option<unsafe extern "C" fn(plugin: *const ClapPlugin, is_input: bool) -> u32>,
    get: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            index: u32,
            is_input: bool,
            info: *mut c_void,
        ) -> bool,
    >,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClapEventHeader {
    size: u32,
    time: u32,
    space_id: u16,
    event_type: u16,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClapEventNote {
    header: ClapEventHeader,
    note_id: i32,
    port_index: i16,
    channel: i16,
    key: i16,
    velocity: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClapEventNoteExpression {
    header: ClapEventHeader,
    expression_id: i32,
    note_id: i32,
    port_index: i16,
    channel: i16,
    key: i16,
    value: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClapEventParamValue {
    header: ClapEventHeader,
    param_id: u32,
    cookie: *mut c_void,
    note_id: i32,
    port_index: i16,
    channel: i16,
    key: i16,
    value: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClapEventMidi {
    header: ClapEventHeader,
    port_index: u16,
    data: [u8; 3],
}

#[repr(C)]
struct ClapInputEvents {
    ctx: *mut c_void,
    size: unsafe extern "C" fn(list: *const ClapInputEvents) -> u32,
    get: unsafe extern "C" fn(list: *const ClapInputEvents, index: u32) -> *const ClapEventHeader,
}

#[repr(C)]
struct ClapOutputEvents {
    ctx: *mut c_void,
    try_push:
        unsafe extern "C" fn(list: *const ClapOutputEvents, event: *const ClapEventHeader) -> bool,
}

#[repr(C)]
struct ClapAudioBuffer {
    data32: *mut *mut f32,
    data64: *mut *mut f64,
    channel_count: u32,
    latency: u32,
    constant_mask: u64,
}

#[repr(C)]
struct ClapProcess {
    steady_time: i64,
    frames_count: u32,
    transport: *const c_void,
    audio_inputs: *const ClapAudioBuffer,
    audio_outputs: *mut ClapAudioBuffer,
    audio_inputs_count: u32,
    audio_outputs_count: u32,
    in_events: *const ClapInputEvents,
    out_events: *const ClapOutputEvents,
}

// ============================================================================
// CLAP Preset Discovery C ABI (Headless Factory/User Preset Indexing)
// ============================================================================

#[repr(C)]
struct ClapUniversalPluginId {
    abi: *const c_char,
    id: *const c_char,
}

#[repr(C)]
struct ClapPresetDiscoveryLocation {
    flags: u32,
    name: *const c_char,
    kind: u32,
    location: *const c_char,
}

#[repr(C)]
struct ClapPresetDiscoveryFiletype {
    name: *const c_char,
    description: *const c_char,
    file_extension: *const c_char,
}

#[repr(C)]
struct ClapPresetDiscoverySoundpack {
    flags: u32,
    id: *const c_char,
    name: *const c_char,
    description: *const c_char,
    homepage_url: *const c_char,
    vendor: *const c_char,
    image_path: *const c_char,
    release_timestamp: i64,
}

#[repr(C)]
struct ClapPresetDiscoveryMetadataReceiver {
    receiver_data: *mut c_void,
    on_error: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            os_error: i32,
            error_message: *const c_char,
        ),
    >,
    begin_preset: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            name: *const c_char,
            load_key: *const c_char,
        ) -> bool,
    >,
    add_plugin_id: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            plugin_id: *const ClapUniversalPluginId,
        ),
    >,
    set_soundpack_id: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            soundpack_id: *const c_char,
        ),
    >,
    set_flags: Option<
        unsafe extern "C" fn(receiver: *const ClapPresetDiscoveryMetadataReceiver, flags: u32),
    >,
    add_creator: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            creator: *const c_char,
        ),
    >,
    set_description: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            description: *const c_char,
        ),
    >,
    set_timestamps: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            creation_time: i64,
            modification_time: i64,
        ),
    >,
    add_feature: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            feature: *const c_char,
        ),
    >,
    add_extra_info: Option<
        unsafe extern "C" fn(
            receiver: *const ClapPresetDiscoveryMetadataReceiver,
            key: *const c_char,
            value: *const c_char,
        ),
    >,
}

#[repr(C)]
struct ClapPresetDiscoveryIndexer {
    clap_version: ClapVersion,
    name: *const c_char,
    vendor: *const c_char,
    url: *const c_char,
    version: *const c_char,
    indexer_data: *mut c_void,
    declare_filetype: Option<
        unsafe extern "C" fn(
            indexer: *const ClapPresetDiscoveryIndexer,
            filetype: *const ClapPresetDiscoveryFiletype,
        ) -> bool,
    >,
    declare_location: Option<
        unsafe extern "C" fn(
            indexer: *const ClapPresetDiscoveryIndexer,
            location: *const ClapPresetDiscoveryLocation,
        ) -> bool,
    >,
    declare_soundpack: Option<
        unsafe extern "C" fn(
            indexer: *const ClapPresetDiscoveryIndexer,
            soundpack: *const ClapPresetDiscoverySoundpack,
        ) -> bool,
    >,
    get_extension: Option<
        unsafe extern "C" fn(
            indexer: *const ClapPresetDiscoveryIndexer,
            extension_id: *const c_char,
        ) -> *const c_void,
    >,
}

#[repr(C)]
struct ClapPresetDiscoveryProviderDescriptor {
    clap_version: ClapVersion,
    id: *const c_char,
    name: *const c_char,
    vendor: *const c_char,
}

#[repr(C)]
struct ClapPresetDiscoveryProvider {
    desc: *const ClapPresetDiscoveryProviderDescriptor,
    provider_data: *mut c_void,
    init: Option<unsafe extern "C" fn(provider: *const ClapPresetDiscoveryProvider) -> bool>,
    destroy: Option<unsafe extern "C" fn(provider: *const ClapPresetDiscoveryProvider)>,
    get_metadata: Option<
        unsafe extern "C" fn(
            provider: *const ClapPresetDiscoveryProvider,
            location_kind: u32,
            location: *const c_char,
            metadata_receiver: *const ClapPresetDiscoveryMetadataReceiver,
        ) -> bool,
    >,
    get_extension: Option<
        unsafe extern "C" fn(
            provider: *const ClapPresetDiscoveryProvider,
            extension_id: *const c_char,
        ) -> *const c_void,
    >,
}

#[repr(C)]
struct ClapPresetDiscoveryFactory {
    count: Option<unsafe extern "C" fn(factory: *const ClapPresetDiscoveryFactory) -> u32>,
    get_descriptor: Option<
        unsafe extern "C" fn(
            factory: *const ClapPresetDiscoveryFactory,
            index: u32,
        ) -> *const ClapPresetDiscoveryProviderDescriptor,
    >,
    create: Option<
        unsafe extern "C" fn(
            factory: *const ClapPresetDiscoveryFactory,
            indexer: *const ClapPresetDiscoveryIndexer,
            provider_id: *const c_char,
        ) -> *const ClapPresetDiscoveryProvider,
    >,
}

// ============================================================================
// Event Queue Storage for `ClapInputEvents`
// ============================================================================

enum StoredClapEvent {
    Note(ClapEventNote),
    NoteExpr(ClapEventNoteExpression),
    Param(ClapEventParamValue),
    Midi(ClapEventMidi),
}

impl StoredClapEvent {
    fn header_ptr(&self) -> *const ClapEventHeader {
        match self {
            Self::Note(e) => ptr::addr_of!(e.header),
            Self::NoteExpr(e) => ptr::addr_of!(e.header),
            Self::Param(e) => ptr::addr_of!(e.header),
            Self::Midi(e) => ptr::addr_of!(e.header),
        }
    }
}

unsafe extern "C" fn clap_in_events_size(list: *const ClapInputEvents) -> u32 {
    // SAFETY: `list.ctx` points to a live `Vec<StoredClapEvent>` for the duration of `process`.
    let events = unsafe { &*((*list).ctx.cast::<Vec<StoredClapEvent>>()) };
    events.len() as u32
}

unsafe extern "C" fn clap_in_events_get(
    list: *const ClapInputEvents,
    index: u32,
) -> *const ClapEventHeader {
    // SAFETY: `list.ctx` points to a live `Vec<StoredClapEvent>`; bounds checked via `.get()`.
    let events = unsafe { &*((*list).ctx.cast::<Vec<StoredClapEvent>>()) };
    events
        .get(index as usize)
        .map_or(ptr::null(), StoredClapEvent::header_ptr)
}

unsafe extern "C" fn clap_out_events_push(
    _list: *const ClapOutputEvents,
    _event: *const ClapEventHeader,
) -> bool {
    true
}

unsafe extern "C" fn host_get_extension(
    _host: *const ClapHost,
    _ext_id: *const c_char,
) -> *const c_void {
    ptr::null()
}
unsafe extern "C" fn host_noop(_host: *const ClapHost) {}

// ============================================================================
// Native CLAP Plugin Instance Wrapper
// ============================================================================

#[derive(Clone)]
struct ClapParamBinding {
    id: u32,
    cookie: *mut c_void,
    min: f64,
    max: f64,
    stepped: bool,
}

pub struct ClapPluginHost {
    _lib: DynLib,
    entry: *const ClapPluginEntry,
    _host: Box<ClapHost>,
    plugin: *const ClapPlugin,
    params_ext: *const ClapPluginParams,
    state_ext: *const ClapPluginState,
    latency_ext: *const ClapPluginLatency,
    preset_load_ext: *const ClapPluginPresetLoad,
    desc: PluginDescriptor,
    param_bindings: Vec<ClapParamBinding>,
    param_norm: Vec<f32>,
    pending_param_events: Vec<ClapEventParamValue>,
    in_l: Vec<f32>,
    in_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    steady_time: i64,
    has_audio_in: bool,
    has_audio_out: bool,
    activated: bool,
    processing: bool,
}

// SAFETY: `ClapPluginHost` is owned exclusively by the single worker thread inside
// `kerf-plugin-host` and is never shared concurrently across threads.
unsafe impl Send for ClapPluginHost {}

impl ClapPluginHost {
    pub fn load(
        plugin_path: &Path,
        requested_plugin_id: &str,
        sample_rate: u32,
    ) -> Result<Self, String> {
        let lib = DynLib::open_plugin(plugin_path)?;
        let entry_ptr = lib
            .symbol("clap_entry")
            .ok_or_else(|| format!("missing `clap_entry` symbol in {}", plugin_path.display()))?
            .cast::<ClapPluginEntry>();

        let c_path = CString::new(lib.binary_path().to_string_lossy().as_bytes())
            .map_err(|_| "invalid C path for clap_entry::init".to_owned())?;
        // SAFETY: `entry_ptr` points to the plugin's exported `clap_plugin_entry_t`.
        let entry = unsafe { &*entry_ptr };
        if let Some(init_fn) = entry.init {
            // SAFETY: Calling standard CLAP entry `init(path)` once before factory lookup.
            if !unsafe { init_fn(c_path.as_ptr()) } {
                return Err("clap_entry::init returned false".to_owned());
            }
        }
        let deinit_entry = || {
            if let Some(deinit_fn) = entry.deinit {
                // SAFETY: Balancing successful `entry.init` on early error exit.
                unsafe { deinit_fn() };
            }
        };

        let Some(get_factory) = entry.get_factory else {
            deinit_entry();
            return Err("clap_entry::get_factory is null".to_owned());
        };
        let factory_id = c"clap.plugin-factory";
        // SAFETY: `factory_id` is a valid NUL-terminated static C string.
        let factory_ptr = unsafe { get_factory(factory_id.as_ptr()) }.cast::<ClapPluginFactory>();
        if factory_ptr.is_null() {
            deinit_entry();
            return Err("CLAP plugin does not expose `clap.plugin-factory`".to_owned());
        }
        // SAFETY: `factory_ptr` is non-null and valid for the lifetime of `entry`.
        let factory = unsafe { &*factory_ptr };
        let (Some(count_fn), Some(desc_fn), Some(create_fn)) = (
            factory.get_plugin_count,
            factory.get_plugin_descriptor,
            factory.create_plugin,
        ) else {
            deinit_entry();
            return Err("CLAP plugin factory is missing required function pointers".to_owned());
        };

        // SAFETY: Standard CLAP factory enumeration.
        let plugin_count = unsafe { count_fn(factory_ptr) };
        if plugin_count == 0 {
            deinit_entry();
            return Err("CLAP plugin factory exposes 0 plugins".to_owned());
        }

        // Match exact `requested_plugin_id` (or pick index 0 only when `requested_plugin_id` is empty).
        let mut chosen_desc: Option<*const ClapPluginDescriptor> = None;
        let mut available_ids = Vec::new();
        for i in 0..plugin_count {
            // SAFETY: `i < plugin_count`.
            let d = unsafe { desc_fn(factory_ptr, i) };
            if d.is_null() {
                continue;
            }
            // SAFETY: `d` is non-null.
            let cid = unsafe { cstr_to_string((*d).id) };
            if cid == requested_plugin_id || requested_plugin_id.is_empty() {
                chosen_desc = Some(d);
                break;
            }
            available_ids.push(cid);
        }
        let Some(desc_ptr) = chosen_desc else {
            deinit_entry();
            return Err(format!(
                "CLAP plugin `{requested_plugin_id}` not found in {} (available: {:?})",
                plugin_path.display(),
                available_ids
            ));
        };
        // SAFETY: `desc_ptr` is a valid descriptor from `factory`.
        let raw_desc = unsafe { &*desc_ptr };
        let id_str = unsafe { cstr_to_string(raw_desc.id) };
        let name_str = unsafe { cstr_to_string(raw_desc.name) };
        let vendor_str = unsafe { cstr_to_string(raw_desc.vendor) };
        let mut tags = vec!["clap".to_owned()];
        let mut kind = PluginKind::Effect;
        if !raw_desc.features.is_null() {
            let mut cur = raw_desc.features;
            for _ in 0..64 {
                // SAFETY: CLAP `features` is a NULL-terminated array of C strings.
                let fptr = unsafe { *cur };
                if fptr.is_null() {
                    break;
                }
                let feat = unsafe { cstr_to_string(fptr) }.to_ascii_lowercase();
                if feat == "instrument" || feat == "synthesizer" || feat == "sampler" {
                    kind = PluginKind::Instrument;
                }
                tags.push(feat);
                // SAFETY: Advancing within NULL-terminated feature array.
                cur = unsafe { cur.add(1) };
            }
        }

        let host = Box::new(ClapHost {
            clap_version: CLAP_VERSION_1_2_0,
            host_data: ptr::null_mut(),
            name: c"Kerf Plugin Host".as_ptr(),
            vendor: c"Kerf".as_ptr(),
            url: c"https://github.com/imjunseong958-droid/industrial-kerf".as_ptr(),
            version: c"0.1.8".as_ptr(),
            get_extension: Some(host_get_extension),
            request_restart: Some(host_noop),
            request_process: Some(host_noop),
            request_callback: Some(host_noop),
        });

        let Ok(c_id) = CString::new(id_str.as_str()) else {
            deinit_entry();
            return Err("invalid CLAP id".to_owned());
        };
        // SAFETY: `host` is boxed at a stable address and kept alive inside `ClapPluginHost`.
        let plugin_ptr = unsafe { create_fn(factory_ptr, &*host, c_id.as_ptr()) };
        if plugin_ptr.is_null() {
            deinit_entry();
            return Err(format!("CLAP create_plugin(`{id_str}`) returned null"));
        }
        // SAFETY: `plugin_ptr` is non-null.
        let plugin = unsafe { &*plugin_ptr };
        if let Some(init_fn) = plugin.init {
            // SAFETY: Calling `plugin->init(plugin)` before querying extensions.
            if !unsafe { init_fn(plugin_ptr) } {
                if let Some(destroy_fn) = plugin.destroy {
                    // SAFETY: Clean up failed init.
                    unsafe { destroy_fn(plugin_ptr) };
                }
                deinit_entry();
                return Err(format!("CLAP plugin `{id_str}` init() returned false"));
            }
        }

        let get_ext = |ext_id: &CStr| -> *const c_void {
            plugin
                .get_extension
                // SAFETY: Valid plugin pointer & static CStr extension ID.
                .map_or(ptr::null(), |f| unsafe { f(plugin_ptr, ext_id.as_ptr()) })
        };

        let params_ext = get_ext(c"clap.params").cast::<ClapPluginParams>();
        let state_ext = get_ext(c"clap.state").cast::<ClapPluginState>();
        let latency_ext = get_ext(c"clap.latency").cast::<ClapPluginLatency>();
        let audio_ports_ext = get_ext(c"clap.audio-ports").cast::<ClapPluginAudioPorts>();
        let remote_ext = {
            let p2 = get_ext(c"clap.remote-controls/2");
            if !p2.is_null() {
                p2
            } else {
                get_ext(c"clap.remote-controls")
            }
        }
        .cast::<ClapPluginRemoteControls>();
        let preset_load_ext = {
            let p2 = get_ext(c"clap.preset-load/2");
            if !p2.is_null() {
                p2
            } else {
                get_ext(c"clap.preset-load")
            }
        }
        .cast::<ClapPluginPresetLoad>();

        // Query declared audio input/output ports (falling back to instrument=0 in, effect=1 in).
        let (has_audio_in, has_audio_out) = if !audio_ports_ext.is_null() {
            // SAFETY: `audio_ports_ext` returned by `get_extension("clap.audio-ports")`.
            let aext = unsafe { &*audio_ports_ext };
            if let Some(cnt_fn) = aext.count {
                // SAFETY: Standard CLAP audio-ports count query on main thread.
                let in_cnt = unsafe { cnt_fn(plugin_ptr, true) };
                let out_cnt = unsafe { cnt_fn(plugin_ptr, false) };
                (in_cnt > 0, out_cnt > 0)
            } else {
                (kind != PluginKind::Instrument, true)
            }
        } else {
            (kind != PluginKind::Instrument, true)
        };

        // Enumerate parameters with module/group hierarchy and normalized defaults.
        let mut param_infos = Vec::new();
        let mut param_bindings = Vec::new();
        let mut param_norm = Vec::new();
        let mut id_to_index = std::collections::HashMap::new();
        let mut module_to_group = std::collections::HashMap::new();
        let mut next_group = 1u32;

        if !params_ext.is_null() {
            // SAFETY: `params_ext` returned by plugin `get_extension("clap.params")`.
            let pext = unsafe { &*params_ext };
            if let (Some(cnt_fn), Some(info_fn)) = (pext.count, pext.get_info) {
                // SAFETY: Standard CLAP params enumeration.
                let n = unsafe { cnt_fn(plugin_ptr) };
                for idx in 0..n {
                    let mut raw = ClapParamInfo {
                        id: 0,
                        flags: 0,
                        cookie: ptr::null_mut(),
                        name: [0; CLAP_NAME_SIZE],
                        module: [0; CLAP_PATH_SIZE],
                        min_value: 0.0,
                        max_value: 1.0,
                        default_value: 0.0,
                    };
                    // SAFETY: `raw` is properly initialized stack storage.
                    if !unsafe { info_fn(plugin_ptr, idx, &mut raw) } {
                        continue;
                    }
                    let pname = cbuf_to_string(&raw.name);
                    let module = cbuf_to_string(&raw.module);
                    let group_id = if module.is_empty() {
                        0
                    } else {
                        *module_to_group.entry(module.clone()).or_insert_with(|| {
                            let g = next_group;
                            next_group += 1;
                            g
                        })
                    };
                    let min_v = raw.min_value;
                    let max_v = if raw.max_value > raw.min_value {
                        raw.max_value
                    } else {
                        raw.min_value + 1.0
                    };
                    let stepped = (raw.flags & CLAP_PARAM_IS_STEPPED) != 0;
                    let discrete_steps = if stepped {
                        ((max_v - min_v).round() as u32).max(1)
                    } else {
                        0
                    };
                    let mut current_v = raw.default_value;
                    if let Some(gv_fn) = pext.get_value {
                        // SAFETY: Querying live initial parameter value.
                        let _ = unsafe { gv_fn(plugin_ptr, raw.id, &mut current_v) };
                    }
                    let norm_default =
                        ((raw.default_value - min_v) / (max_v - min_v)).clamp(0.0, 1.0) as f32;
                    let norm_cur = ((current_v - min_v) / (max_v - min_v)).clamp(0.0, 1.0) as f32;

                    id_to_index.insert(raw.id, param_bindings.len());
                    param_bindings.push(ClapParamBinding {
                        id: raw.id,
                        cookie: raw.cookie,
                        min: min_v,
                        max: max_v,
                        stepped,
                    });
                    param_norm.push(norm_cur);
                    param_infos.push(PluginParamInfo {
                        id: raw.id,
                        name: pname,
                        default: norm_default,
                        min: 0.0,
                        max: 1.0,
                        discrete_steps,
                        group_id,
                        module,
                    });
                }
            }
        }

        // Enumerate author-curated `clap.remote-controls` macro pages!
        let mut remote_pages = Vec::new();
        if !remote_ext.is_null() {
            // SAFETY: `remote_ext` returned by plugin `get_extension`.
            let rext = unsafe { &*remote_ext };
            if let (Some(cnt_fn), Some(get_fn)) = (rext.count, rext.get) {
                // SAFETY: Standard CLAP remote-controls enumeration.
                let page_count = unsafe { cnt_fn(plugin_ptr) }.min(32);
                for p in 0..page_count {
                    let mut page = ClapRemoteControlsPage {
                        section_name: [0; CLAP_NAME_SIZE],
                        page_id: 0,
                        page_name: [0; CLAP_NAME_SIZE],
                        param_ids: [u32::MAX; CLAP_REMOTE_CONTROLS_COUNT],
                        is_for_preset: false,
                    };
                    // SAFETY: `page` is valid initialized stack storage.
                    if unsafe { get_fn(plugin_ptr, p, &mut page) } {
                        let indices: Vec<usize> = page
                            .param_ids
                            .iter()
                            .filter(|&&pid| pid != u32::MAX)
                            .filter_map(|pid| id_to_index.get(pid).copied())
                            .collect();
                        if !indices.is_empty() {
                            let pname = cbuf_to_string(&page.page_name);
                            remote_pages.push(RemoteControlPage {
                                id: page.page_id,
                                name: if pname.is_empty() {
                                    format!("Page {}", p + 1)
                                } else {
                                    pname
                                },
                                param_indices: indices,
                            });
                        }
                    }
                }
            }
        }

        // Activate & start processing at host sample rate.
        let mut activated = false;
        let mut processing = false;
        if let Some(act_fn) = plugin.activate {
            // SAFETY: Activating CLAP plugin with bounded frame range [1, 16384].
            if !unsafe { act_fn(plugin_ptr, f64::from(sample_rate), 1, 16_384) } {
                if let Some(destroy_fn) = plugin.destroy {
                    // SAFETY: Clean up initialized plugin on failed activate().
                    unsafe { destroy_fn(plugin_ptr) };
                }
                deinit_entry();
                return Err(format!("CLAP plugin `{id_str}` activate() returned false"));
            }
            activated = true;
        }
        if let Some(start_fn) = plugin.start_processing {
            // SAFETY: Entering CLAP audio processing state.
            processing = unsafe { start_fn(plugin_ptr) };
        }

        let desc = PluginDescriptor {
            id: id_str,
            name: name_str,
            vendor: vendor_str,
            format: PluginFormat::Clap,
            kind,
            path: Some(plugin_path.to_string_lossy().into_owned()),
            tags,
            params: param_infos,
            remote_pages,
        };

        Ok(Self {
            _lib: lib,
            entry: entry_ptr,
            _host: host,
            plugin: plugin_ptr,
            params_ext,
            state_ext,
            latency_ext,
            preset_load_ext,
            desc,
            param_bindings,
            param_norm,
            pending_param_events: Vec::new(),
            in_l: Vec::new(),
            in_r: Vec::new(),
            out_l: Vec::new(),
            out_r: Vec::new(),
            steady_time: 0,
            has_audio_in,
            has_audio_out,
            activated,
            processing,
        })
    }

    pub fn load_preset(
        &mut self,
        location_kind: &str,
        location: &str,
        load_key: Option<&str>,
    ) -> Result<Vec<f32>, String> {
        if self.preset_load_ext.is_null() {
            return Err("CLAP plugin does not implement `clap.preset-load`".to_owned());
        }
        // SAFETY: `preset_load_ext` is non-null.
        let ext = unsafe { &*self.preset_load_ext };
        let from_loc = ext
            .from_location
            .ok_or_else(|| "clap.preset-load::from_location is null".to_owned())?;
        let kind_u32 = match location_kind {
            "plugin" => CLAP_PRESET_DISCOVERY_LOCATION_PLUGIN,
            _ => CLAP_PRESET_DISCOVERY_LOCATION_FILE,
        };
        let c_loc = CString::new(location).map_err(|_| "invalid preset location".to_owned())?;
        let c_key = load_key.and_then(|k| CString::new(k).ok());
        let key_ptr = c_key.as_ref().map_or(ptr::null(), |k| k.as_ptr());
        let loc_ptr = if location.is_empty() && kind_u32 == CLAP_PRESET_DISCOVERY_LOCATION_PLUGIN {
            ptr::null()
        } else {
            c_loc.as_ptr()
        };
        // SAFETY: Calling `from_location` on the main thread with valid C strings.
        let ok = unsafe { from_loc(self.plugin, kind_u32, loc_ptr, key_ptr) };
        if !ok {
            return Err(format!("CLAP preset-load failed for `{location}`"));
        }
        self.pending_param_events.clear();
        self.refresh_param_cache();
        Ok(self.param_norm.clone())
    }

    fn refresh_param_cache(&mut self) {
        if self.params_ext.is_null() {
            return;
        }
        // SAFETY: `params_ext` is non-null.
        let pext = unsafe { &*self.params_ext };
        let Some(gv_fn) = pext.get_value else {
            return;
        };
        for (i, bind) in self.param_bindings.iter().enumerate() {
            let mut val = 0.0f64;
            // SAFETY: Querying live value for valid parameter ID.
            if unsafe { gv_fn(self.plugin, bind.id, &mut val) } {
                let norm = ((val - bind.min) / (bind.max - bind.min)).clamp(0.0, 1.0) as f32;
                self.param_norm[i] = norm;
            }
        }
    }

    fn denormalize(&self, index: usize, norm: f32) -> f64 {
        let bind = &self.param_bindings[index];
        let raw = bind.min + f64::from(norm.clamp(0.0, 1.0)) * (bind.max - bind.min);
        if bind.stepped {
            raw.round().clamp(bind.min, bind.max)
        } else {
            raw
        }
    }

    /// Flush queued parameter events ONLY when the plugin is not actively processing,
    /// per the CLAP 1.2 contract (during active processing, queued events are delivered
    /// sample-accurately in the next `plugin->process()` call's `in_events`).
    fn flush_pending_params(&mut self) {
        if self.processing || self.pending_param_events.is_empty() || self.params_ext.is_null() {
            return;
        }
        // SAFETY: `params_ext` is non-null and `!self.processing`.
        let pext = unsafe { &*self.params_ext };
        let Some(flush_fn) = pext.flush else {
            return;
        };
        let mut stored: Vec<StoredClapEvent> = self
            .pending_param_events
            .drain(..)
            .map(StoredClapEvent::Param)
            .collect();
        let in_ev = ClapInputEvents {
            ctx: (&mut stored as *mut Vec<StoredClapEvent>).cast(),
            size: clap_in_events_size,
            get: clap_in_events_get,
        };
        let out_ev = ClapOutputEvents {
            ctx: ptr::null_mut(),
            try_push: clap_out_events_push,
        };
        // SAFETY: `in_ev` and `out_ev` live for the duration of `flush`.
        unsafe { flush_fn(self.plugin, &in_ev, &out_ev) };
    }
}

impl Drop for ClapPluginHost {
    fn drop(&mut self) {
        // SAFETY: Teardown follows exact CLAP lifecycle order: stop_processing -> deactivate -> destroy -> deinit.
        unsafe {
            let plugin = &*self.plugin;
            if self.processing
                && let Some(stop_fn) = plugin.stop_processing
            {
                stop_fn(self.plugin);
            }
            if self.activated
                && let Some(deact_fn) = plugin.deactivate
            {
                deact_fn(self.plugin);
            }
            if let Some(destroy_fn) = plugin.destroy {
                destroy_fn(self.plugin);
            }
            if let Some(deinit_fn) = (*self.entry).deinit {
                deinit_fn();
            }
        }
    }
}

impl PluginInstance for ClapPluginHost {
    fn descriptor(&self) -> &PluginDescriptor {
        &self.desc
    }

    fn param_count(&self) -> usize {
        self.param_norm.len()
    }

    fn get_param(&self, index: usize) -> f32 {
        self.param_norm.get(index).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if index >= self.param_bindings.len() {
            return;
        }
        let clamped = value.clamp(0.0, 1.0);
        self.param_norm[index] = clamped;
        let bind = &self.param_bindings[index];
        let val = self.denormalize(index, clamped);
        self.pending_param_events.push(ClapEventParamValue {
            header: ClapEventHeader {
                size: std::mem::size_of::<ClapEventParamValue>() as u32,
                time: 0,
                space_id: CLAP_CORE_EVENT_SPACE_ID,
                event_type: CLAP_EVENT_PARAM_VALUE,
                flags: 0,
            },
            param_id: bind.id,
            cookie: bind.cookie,
            note_id: -1,
            port_index: -1,
            channel: -1,
            key: -1,
            value: val,
        });
        if !self.processing {
            self.flush_pending_params();
        }
    }

    fn set_all_params(&mut self, values: &[f32]) {
        self.pending_param_events.clear();
        for (i, &v) in values.iter().enumerate().take(self.param_bindings.len()) {
            let clamped = v.clamp(0.0, 1.0);
            self.param_norm[i] = clamped;
            let bind = &self.param_bindings[i];
            let val = self.denormalize(i, clamped);
            self.pending_param_events.push(ClapEventParamValue {
                header: ClapEventHeader {
                    size: std::mem::size_of::<ClapEventParamValue>() as u32,
                    time: 0,
                    space_id: CLAP_CORE_EVENT_SPACE_ID,
                    event_type: CLAP_EVENT_PARAM_VALUE,
                    flags: 0,
                },
                param_id: bind.id,
                cookie: bind.cookie,
                note_id: -1,
                port_index: -1,
                channel: -1,
                key: -1,
                value: val,
            });
        }
        if !self.processing {
            self.flush_pending_params();
        }
    }

    fn latency_samples(&self) -> usize {
        if self.latency_ext.is_null() {
            return 0;
        }
        // SAFETY: `latency_ext` is non-null.
        let ext = unsafe { &*self.latency_ext };
        // SAFETY: Calling `clap_plugin_latency::get`.
        ext.get.map_or(0, |f| unsafe { f(self.plugin) as usize })
    }

    fn reset(&mut self) {
        // SAFETY: Calling standard CLAP `plugin->reset(plugin)`.
        unsafe {
            if let Some(reset_fn) = (*self.plugin).reset {
                reset_fn(self.plugin);
            }
        }
        self.steady_time = 0;
    }

    fn refresh_state_chunk(&mut self) -> Result<Vec<u8>, String> {
        // If parameter changes are still queued while processing is active, temporarily stop
        // processing so `params->flush()` obeys CLAP 1.2 threading/state rules before `state->save`.
        if !self.pending_param_events.is_empty() {
            let was_processing = self.processing;
            if was_processing {
                // SAFETY: Stopping processing cleanly on the worker thread before flushing params.
                unsafe {
                    if let Some(stop_fn) = (*self.plugin).stop_processing {
                        stop_fn(self.plugin);
                    }
                }
                self.processing = false;
            }
            self.flush_pending_params();
            if was_processing {
                // SAFETY: Resuming processing after flushing queued params.
                unsafe {
                    if let Some(start_fn) = (*self.plugin).start_processing {
                        self.processing = start_fn(self.plugin);
                    }
                }
            }
        }
        Ok(self.get_state_chunk())
    }

    fn get_state_chunk(&self) -> Vec<u8> {
        if self.state_ext.is_null() {
            return Vec::new();
        }
        unsafe extern "C" fn write_cb(
            stream: *const ClapOstream,
            buffer: *const c_void,
            size: u64,
        ) -> i64 {
            if buffer.is_null() {
                return -1;
            }
            // SAFETY: `stream.ctx` points to our local `Vec<u8>`.
            let dst = unsafe { &mut *((*stream).ctx.cast::<Vec<u8>>()) };
            // SAFETY: `buffer` is valid for `size` bytes per CLAP ostream contract.
            let slice = unsafe { std::slice::from_raw_parts(buffer.cast::<u8>(), size as usize) };
            dst.extend_from_slice(slice);
            size as i64
        }
        let mut out = Vec::new();
        let ostream = ClapOstream {
            ctx: (&mut out as *mut Vec<u8>).cast(),
            write: write_cb,
        };
        // SAFETY: `state_ext` is non-null; `ostream` lives through `save`.
        let ext = unsafe { &*self.state_ext };
        if let Some(save_fn) = ext.save {
            let _ = unsafe { save_fn(self.plugin, &ostream) };
        }
        out
    }

    fn set_state_chunk(&mut self, chunk: &[u8]) -> Result<(), String> {
        if self.state_ext.is_null() {
            return Err("CLAP plugin does not implement `clap.state`".to_owned());
        }
        struct ReadCursor<'a> {
            data: &'a [u8],
            pos: usize,
        }
        unsafe extern "C" fn read_cb(
            stream: *const ClapIstream,
            buffer: *mut c_void,
            size: u64,
        ) -> i64 {
            if buffer.is_null() {
                return -1;
            }
            // SAFETY: `stream.ctx` points to our local `ReadCursor`.
            let cur = unsafe { &mut *((*stream).ctx.cast::<ReadCursor<'_>>()) };
            let rem = cur.data.len().saturating_sub(cur.pos);
            let n = rem.min(size as usize);
            if n > 0 {
                // SAFETY: `buffer` is writable for at least `n` bytes.
                unsafe {
                    ptr::copy_nonoverlapping(
                        cur.data.as_ptr().add(cur.pos),
                        buffer.cast::<u8>(),
                        n,
                    );
                }
                cur.pos += n;
            }
            n as i64
        }
        let mut cursor = ReadCursor {
            data: chunk,
            pos: 0,
        };
        let istream = ClapIstream {
            ctx: (&mut cursor as *mut ReadCursor<'_>).cast(),
            read: read_cb,
        };
        // SAFETY: `state_ext` is non-null; `istream` lives through `load`.
        let ext = unsafe { &*self.state_ext };
        let load_fn = ext
            .load
            .ok_or_else(|| "clap.state::load is null".to_owned())?;
        if !unsafe { load_fn(self.plugin, &istream) } {
            return Err("CLAP plugin rejected state chunk".to_owned());
        }
        // Discard any pre-load parameter edits that were queued for the next `process()` call
        // so they cannot clobber the state we just restored.
        self.pending_param_events.clear();
        self.refresh_param_cache();
        Ok(())
    }

    fn process(&mut self, events: &[PluginMidiEvent], audio_inout: &mut [f32]) {
        let frames = audio_inout.len() / CHANNELS;
        if frames == 0 {
            return;
        }
        // De-interleave stereo input and prepare stereo planar output buffers.
        self.in_l.resize(frames, 0.0);
        self.in_r.resize(frames, 0.0);
        self.out_l.resize(frames, 0.0);
        self.out_r.resize(frames, 0.0);
        for s in 0..frames {
            self.in_l[s] = audio_inout[s * 2];
            self.in_r[s] = audio_inout[s * 2 + 1];
            self.out_l[s] = 0.0;
            self.out_r[s] = 0.0;
        }

        let mut stored_events: Vec<StoredClapEvent> = Vec::with_capacity(events.len() + 8);
        for ev in self.pending_param_events.drain(..) {
            stored_events.push(StoredClapEvent::Param(ev));
        }
        for ev in events {
            let t = (ev.sample_offset as u32).min(frames.saturating_sub(1) as u32);
            match ev.kind {
                ScheduledMidiKind::NoteOn {
                    channel,
                    pitch,
                    velocity,
                } => {
                    stored_events.push(StoredClapEvent::Note(ClapEventNote {
                        header: ClapEventHeader {
                            size: std::mem::size_of::<ClapEventNote>() as u32,
                            time: t,
                            space_id: CLAP_CORE_EVENT_SPACE_ID,
                            event_type: CLAP_EVENT_NOTE_ON,
                            flags: 0,
                        },
                        note_id: -1,
                        port_index: 0,
                        channel: i16::from(channel),
                        key: i16::from(pitch),
                        velocity: f64::from(velocity) / 127.0,
                    }));
                }
                ScheduledMidiKind::NoteOff { channel, pitch } => {
                    stored_events.push(StoredClapEvent::Note(ClapEventNote {
                        header: ClapEventHeader {
                            size: std::mem::size_of::<ClapEventNote>() as u32,
                            time: t,
                            space_id: CLAP_CORE_EVENT_SPACE_ID,
                            event_type: CLAP_EVENT_NOTE_OFF,
                            flags: 0,
                        },
                        note_id: -1,
                        port_index: 0,
                        channel: i16::from(channel),
                        key: i16::from(pitch),
                        velocity: 0.0,
                    }));
                }
                ScheduledMidiKind::ControlChange {
                    channel,
                    controller,
                    value,
                } => {
                    let v7 = (value.clamp(0.0, 1.0) * 127.0).round() as u8;
                    stored_events.push(StoredClapEvent::Midi(ClapEventMidi {
                        header: ClapEventHeader {
                            size: std::mem::size_of::<ClapEventMidi>() as u32,
                            time: t,
                            space_id: CLAP_CORE_EVENT_SPACE_ID,
                            event_type: CLAP_EVENT_MIDI,
                            flags: 0,
                        },
                        port_index: 0,
                        data: [0xB0 | (channel & 0x0F), controller & 0x7F, v7 & 0x7F],
                    }));
                }
                ScheduledMidiKind::PitchBend { channel, value } => {
                    let raw14 = ((value.clamp(-1.0, 1.0) * 8191.0).round() as i32 + 8192)
                        .clamp(0, 16383) as u16;
                    stored_events.push(StoredClapEvent::Midi(ClapEventMidi {
                        header: ClapEventHeader {
                            size: std::mem::size_of::<ClapEventMidi>() as u32,
                            time: t,
                            space_id: CLAP_CORE_EVENT_SPACE_ID,
                            event_type: CLAP_EVENT_MIDI,
                            flags: 0,
                        },
                        port_index: 0,
                        data: [
                            0xE0 | (channel & 0x0F),
                            (raw14 & 0x7F) as u8,
                            ((raw14 >> 7) & 0x7F) as u8,
                        ],
                    }));
                }
                ScheduledMidiKind::Aftertouch {
                    channel,
                    pitch,
                    pressure,
                } => {
                    let v7 = (pressure.clamp(0.0, 1.0) * 127.0).round() as u8;
                    let data = match pitch {
                        Some(p) => [0xA0 | (channel & 0x0F), p & 0x7F, v7],
                        None => [0xD0 | (channel & 0x0F), v7, 0],
                    };
                    stored_events.push(StoredClapEvent::Midi(ClapEventMidi {
                        header: ClapEventHeader {
                            size: std::mem::size_of::<ClapEventMidi>() as u32,
                            time: t,
                            space_id: CLAP_CORE_EVENT_SPACE_ID,
                            event_type: CLAP_EVENT_MIDI,
                            flags: 0,
                        },
                        port_index: 0,
                        data,
                    }));
                }
                ScheduledMidiKind::ProgramChange {
                    channel, program, ..
                } => {
                    stored_events.push(StoredClapEvent::Midi(ClapEventMidi {
                        header: ClapEventHeader {
                            size: std::mem::size_of::<ClapEventMidi>() as u32,
                            time: t,
                            space_id: CLAP_CORE_EVENT_SPACE_ID,
                            event_type: CLAP_EVENT_MIDI,
                            flags: 0,
                        },
                        port_index: 0,
                        data: [0xC0 | (channel & 0x0F), program & 0x7F, 0],
                    }));
                }
                ScheduledMidiKind::NoteExpression {
                    channel,
                    pitch,
                    tuning_semitones,
                    brightness,
                    pressure,
                } => {
                    let push_expr = |dst: &mut Vec<StoredClapEvent>, expr_id: i32, val: f64| {
                        dst.push(StoredClapEvent::NoteExpr(ClapEventNoteExpression {
                            header: ClapEventHeader {
                                size: std::mem::size_of::<ClapEventNoteExpression>() as u32,
                                time: t,
                                space_id: CLAP_CORE_EVENT_SPACE_ID,
                                event_type: CLAP_EVENT_NOTE_EXPRESSION,
                                flags: 0,
                            },
                            expression_id: expr_id,
                            note_id: -1,
                            port_index: 0,
                            channel: i16::from(channel),
                            key: i16::from(pitch),
                            value: val,
                        }));
                    };
                    push_expr(
                        &mut stored_events,
                        CLAP_NOTE_EXPRESSION_TUNING,
                        f64::from(tuning_semitones),
                    );
                    push_expr(
                        &mut stored_events,
                        CLAP_NOTE_EXPRESSION_BRIGHTNESS,
                        f64::from(brightness),
                    );
                    push_expr(
                        &mut stored_events,
                        CLAP_NOTE_EXPRESSION_PRESSURE,
                        f64::from(pressure),
                    );
                }
                ScheduledMidiKind::ParamAutomation { param_index, value } => {
                    let idx = param_index as usize;
                    if idx < self.param_bindings.len() {
                        let clamped = value.clamp(0.0, 1.0);
                        self.param_norm[idx] = clamped;
                        let bind = &self.param_bindings[idx];
                        let val = self.denormalize(idx, clamped);
                        stored_events.push(StoredClapEvent::Param(ClapEventParamValue {
                            header: ClapEventHeader {
                                size: std::mem::size_of::<ClapEventParamValue>() as u32,
                                time: t,
                                space_id: CLAP_CORE_EVENT_SPACE_ID,
                                event_type: CLAP_EVENT_PARAM_VALUE,
                                flags: 0,
                            },
                            param_id: bind.id,
                            cookie: bind.cookie,
                            note_id: -1,
                            port_index: -1,
                            channel: -1,
                            key: -1,
                            value: val,
                        }));
                    }
                }
            }
        }

        let mut in_ptrs = [self.in_l.as_mut_ptr(), self.in_r.as_mut_ptr()];
        let mut out_ptrs = [self.out_l.as_mut_ptr(), self.out_r.as_mut_ptr()];
        let audio_in = ClapAudioBuffer {
            data32: in_ptrs.as_mut_ptr(),
            data64: ptr::null_mut(),
            channel_count: 2,
            latency: 0,
            constant_mask: 0,
        };
        let mut audio_out = ClapAudioBuffer {
            data32: out_ptrs.as_mut_ptr(),
            data64: ptr::null_mut(),
            channel_count: 2,
            latency: 0,
            constant_mask: 0,
        };
        let in_events = ClapInputEvents {
            ctx: (&mut stored_events as *mut Vec<StoredClapEvent>).cast(),
            size: clap_in_events_size,
            get: clap_in_events_get,
        };
        let out_events = ClapOutputEvents {
            ctx: ptr::null_mut(),
            try_push: clap_out_events_push,
        };
        let proc_ctx = ClapProcess {
            steady_time: self.steady_time,
            frames_count: frames as u32,
            transport: ptr::null(),
            audio_inputs: if self.has_audio_in {
                &audio_in
            } else {
                ptr::null()
            },
            audio_outputs: if self.has_audio_out {
                &mut audio_out
            } else {
                ptr::null_mut()
            },
            audio_inputs_count: u32::from(self.has_audio_in),
            audio_outputs_count: u32::from(self.has_audio_out),
            in_events: &in_events,
            out_events: &out_events,
        };

        // SAFETY: All planar buffers and event lists outlive `plugin->process`.
        unsafe {
            if let Some(proc_fn) = (*self.plugin).process {
                let _ = proc_fn(self.plugin, &proc_ctx);
            }
        }
        self.steady_time += frames as i64;

        for s in 0..frames {
            let l = self.out_l[s];
            let r = self.out_r[s];
            audio_inout[s * 2] = if l.is_finite() { l } else { 0.0 };
            audio_inout[s * 2 + 1] = if r.is_finite() { r } else { 0.0 };
        }
    }
}

// ============================================================================
// Headless CLAP Preset Discovery (`CLAP_PRESET_DISCOVERY_FACTORY_ID`)
// ============================================================================

struct DiscoveryState {
    locations: Vec<(u32, String)>,
    soundpacks: std::collections::HashMap<String, String>,
}

struct ReceiverState {
    location_kind: String,
    location: String,
    presets: Vec<PluginPresetMeta>,
    soundpacks: std::collections::HashMap<String, String>,
}

unsafe extern "C" fn idx_declare_filetype(
    _indexer: *const ClapPresetDiscoveryIndexer,
    _ft: *const ClapPresetDiscoveryFiletype,
) -> bool {
    true
}

unsafe extern "C" fn idx_declare_location(
    indexer: *const ClapPresetDiscoveryIndexer,
    loc: *const ClapPresetDiscoveryLocation,
) -> bool {
    if indexer.is_null() || loc.is_null() {
        return false;
    }
    // SAFETY: `indexer_data` points to `DiscoveryState`.
    let state = unsafe { &mut *((*indexer).indexer_data.cast::<DiscoveryState>()) };
    // SAFETY: `loc` is non-null.
    let loc_ref = unsafe { &*loc };
    let loc_str = unsafe { cstr_to_string(loc_ref.location) };
    state.locations.push((loc_ref.kind, loc_str));
    true
}

unsafe extern "C" fn idx_declare_soundpack(
    indexer: *const ClapPresetDiscoveryIndexer,
    sp: *const ClapPresetDiscoverySoundpack,
) -> bool {
    if indexer.is_null() || sp.is_null() {
        return false;
    }
    // SAFETY: `indexer_data` points to `DiscoveryState`.
    let state = unsafe { &mut *((*indexer).indexer_data.cast::<DiscoveryState>()) };
    // SAFETY: `sp` is non-null.
    let sp_ref = unsafe { &*sp };
    let id = unsafe { cstr_to_string(sp_ref.id) };
    let name = unsafe { cstr_to_string(sp_ref.name) };
    state.soundpacks.insert(id, name);
    true
}

unsafe extern "C" fn idx_get_extension(
    _indexer: *const ClapPresetDiscoveryIndexer,
    _ext: *const c_char,
) -> *const c_void {
    ptr::null()
}

unsafe extern "C" fn rcv_on_error(
    _r: *const ClapPresetDiscoveryMetadataReceiver,
    _err: i32,
    _msg: *const c_char,
) {
}

unsafe extern "C" fn rcv_begin_preset(
    r: *const ClapPresetDiscoveryMetadataReceiver,
    name: *const c_char,
    load_key: *const c_char,
) -> bool {
    if r.is_null() {
        return false;
    }
    // SAFETY: `receiver_data` points to `ReceiverState`.
    let state = unsafe { &mut *((*r).receiver_data.cast::<ReceiverState>()) };
    let pname = unsafe { cstr_to_string(name) };
    let key = if load_key.is_null() {
        None
    } else {
        let s = unsafe { cstr_to_string(load_key) };
        (!s.is_empty()).then_some(s)
    };
    let pid = format!(
        "clap_preset:{}:{}:{}",
        state.location,
        key.as_deref().unwrap_or(&pname),
        state.presets.len()
    );
    state.presets.push(PluginPresetMeta {
        preset_id: pid,
        name: pname,
        plugin_id: String::new(),
        location_kind: state.location_kind.clone(),
        location: state.location.clone(),
        load_key: key,
        tags: Vec::new(),
        creator: String::new(),
        soundpack: String::new(),
    });
    true
}

unsafe extern "C" fn rcv_add_plugin_id(
    r: *const ClapPresetDiscoveryMetadataReceiver,
    plugin_id: *const ClapUniversalPluginId,
) {
    if r.is_null() || plugin_id.is_null() {
        return;
    }
    // SAFETY: `receiver_data` points to `ReceiverState`.
    let state = unsafe { &mut *((*r).receiver_data.cast::<ReceiverState>()) };
    if let Some(cur) = state.presets.last_mut()
        && cur.plugin_id.is_empty()
    {
        // SAFETY: `plugin_id` is non-null.
        cur.plugin_id = unsafe { cstr_to_string((*plugin_id).id) };
    }
}

unsafe extern "C" fn rcv_set_soundpack_id(
    r: *const ClapPresetDiscoveryMetadataReceiver,
    sp_id: *const c_char,
) {
    if r.is_null() || sp_id.is_null() {
        return;
    }
    // SAFETY: `receiver_data` points to `ReceiverState`.
    let state = unsafe { &mut *((*r).receiver_data.cast::<ReceiverState>()) };
    let sid = unsafe { cstr_to_string(sp_id) };
    let resolved = state.soundpacks.get(&sid).cloned().unwrap_or(sid);
    if let Some(cur) = state.presets.last_mut() {
        cur.soundpack = resolved;
    }
}

unsafe extern "C" fn rcv_set_flags(_r: *const ClapPresetDiscoveryMetadataReceiver, _flags: u32) {}

unsafe extern "C" fn rcv_add_creator(
    r: *const ClapPresetDiscoveryMetadataReceiver,
    creator: *const c_char,
) {
    if r.is_null() || creator.is_null() {
        return;
    }
    // SAFETY: `receiver_data` points to `ReceiverState`.
    let state = unsafe { &mut *((*r).receiver_data.cast::<ReceiverState>()) };
    if let Some(cur) = state.presets.last_mut() {
        let c = unsafe { cstr_to_string(creator) };
        if cur.creator.is_empty() {
            cur.creator = c;
        }
    }
}

unsafe extern "C" fn rcv_set_description(
    _r: *const ClapPresetDiscoveryMetadataReceiver,
    _desc: *const c_char,
) {
}

unsafe extern "C" fn rcv_set_timestamps(
    _r: *const ClapPresetDiscoveryMetadataReceiver,
    _c: i64,
    _m: i64,
) {
}

unsafe extern "C" fn rcv_add_feature(
    r: *const ClapPresetDiscoveryMetadataReceiver,
    feature: *const c_char,
) {
    if r.is_null() || feature.is_null() {
        return;
    }
    // SAFETY: `receiver_data` points to `ReceiverState`.
    let state = unsafe { &mut *((*r).receiver_data.cast::<ReceiverState>()) };
    if let Some(cur) = state.presets.last_mut() {
        let feat = unsafe { cstr_to_string(feature) }.to_ascii_lowercase();
        if !feat.is_empty() && !cur.tags.contains(&feat) {
            cur.tags.push(feat);
        }
    }
}

unsafe extern "C" fn rcv_add_extra_info(
    _r: *const ClapPresetDiscoveryMetadataReceiver,
    _k: *const c_char,
    _v: *const c_char,
) {
}

/// Enumerate factory/user presets exported via CLAP `CLAP_PRESET_DISCOVERY_FACTORY_ID`
/// without creating any audio DSP plugin instances.
pub fn discover_clap_presets(plugin_path: &Path) -> Result<Vec<PluginPresetMeta>, String> {
    let lib = DynLib::open_plugin(plugin_path)?;
    let entry_ptr = lib
        .symbol("clap_entry")
        .ok_or_else(|| format!("missing `clap_entry` in {}", plugin_path.display()))?
        .cast::<ClapPluginEntry>();
    let c_path = CString::new(lib.binary_path().to_string_lossy().as_bytes())
        .map_err(|_| "invalid C path".to_owned())?;

    // SAFETY: Standard CLAP entry init + preset-discovery factory query.
    let entry = unsafe { &*entry_ptr };
    if let Some(init_fn) = entry.init
        && !unsafe { init_fn(c_path.as_ptr()) }
    {
        return Err("clap_entry::init failed during preset discovery".to_owned());
    }

    let mut all_presets = Vec::new();
    if let Some(get_factory) = entry.get_factory {
        let fptr = {
            // SAFETY: Query CLAP 1.2 preset-discovery factory v2, falling back to v1.
            let p2 = unsafe { get_factory(c"clap.preset-discovery-factory/2".as_ptr()) };
            if !p2.is_null() {
                p2
            } else {
                unsafe { get_factory(c"clap.preset-discovery-factory".as_ptr()) }
            }
        }
        .cast::<ClapPresetDiscoveryFactory>();

        if !fptr.is_null() {
            // SAFETY: `fptr` is non-null.
            let factory = unsafe { &*fptr };
            if let (Some(cnt_fn), Some(desc_fn), Some(create_fn)) =
                (factory.count, factory.get_descriptor, factory.create)
            {
                // SAFETY: Enumerating providers.
                let n_prov = unsafe { cnt_fn(fptr) };
                for i in 0..n_prov {
                    // SAFETY: `i < n_prov`.
                    let pdesc = unsafe { desc_fn(fptr, i) };
                    if pdesc.is_null() {
                        continue;
                    }
                    let mut dstate = DiscoveryState {
                        locations: Vec::new(),
                        soundpacks: std::collections::HashMap::new(),
                    };
                    let indexer = ClapPresetDiscoveryIndexer {
                        clap_version: CLAP_VERSION_1_2_0,
                        name: c"Kerf Sound Atlas".as_ptr(),
                        vendor: c"Kerf".as_ptr(),
                        url: c"https://github.com/imjunseong958-droid/industrial-kerf".as_ptr(),
                        version: c"0.1.8".as_ptr(),
                        indexer_data: (&mut dstate as *mut DiscoveryState).cast(),
                        declare_filetype: Some(idx_declare_filetype),
                        declare_location: Some(idx_declare_location),
                        declare_soundpack: Some(idx_declare_soundpack),
                        get_extension: Some(idx_get_extension),
                    };
                    // SAFETY: Creating provider with valid `indexer` and `pdesc->id`.
                    let prov_ptr = unsafe { create_fn(fptr, &indexer, (*pdesc).id) };
                    if prov_ptr.is_null() {
                        continue;
                    }
                    // SAFETY: `prov_ptr` is non-null.
                    let prov = unsafe { &*prov_ptr };
                    let ok_init = prov
                        .init
                        // SAFETY: Calling provider `init` to collect declared locations.
                        .is_none_or(|f| unsafe { f(prov_ptr) });
                    if ok_init && let Some(get_meta_fn) = prov.get_metadata {
                        for (loc_kind, loc_str) in &dstate.locations {
                            let kind_label = if *loc_kind == CLAP_PRESET_DISCOVERY_LOCATION_PLUGIN {
                                "plugin"
                            } else {
                                "file"
                            };
                            let mut rstate = ReceiverState {
                                location_kind: kind_label.to_owned(),
                                location: loc_str.clone(),
                                presets: Vec::new(),
                                soundpacks: dstate.soundpacks.clone(),
                            };
                            let receiver = ClapPresetDiscoveryMetadataReceiver {
                                receiver_data: (&mut rstate as *mut ReceiverState).cast(),
                                on_error: Some(rcv_on_error),
                                begin_preset: Some(rcv_begin_preset),
                                add_plugin_id: Some(rcv_add_plugin_id),
                                set_soundpack_id: Some(rcv_set_soundpack_id),
                                set_flags: Some(rcv_set_flags),
                                add_creator: Some(rcv_add_creator),
                                set_description: Some(rcv_set_description),
                                set_timestamps: Some(rcv_set_timestamps),
                                add_feature: Some(rcv_add_feature),
                                add_extra_info: Some(rcv_add_extra_info),
                            };
                            let c_loc = CString::new(loc_str.as_str()).ok();
                            let loc_ptr = if loc_str.is_empty()
                                && *loc_kind == CLAP_PRESET_DISCOVERY_LOCATION_PLUGIN
                            {
                                ptr::null()
                            } else {
                                c_loc.as_ref().map_or(ptr::null(), |c| c.as_ptr())
                            };
                            // SAFETY: Invoking provider `get_metadata` with live `receiver`.
                            let _ = unsafe { get_meta_fn(prov_ptr, *loc_kind, loc_ptr, &receiver) };
                            all_presets.extend(rstate.presets);
                        }
                    }
                    if let Some(destroy_fn) = prov.destroy {
                        // SAFETY: Destroying provider cleanly before deinit.
                        unsafe { destroy_fn(prov_ptr) };
                    }
                }
            }
        }
    }

    if let Some(deinit_fn) = entry.deinit {
        // SAFETY: Paired with `entry.init`.
        unsafe { deinit_fn() };
    }
    Ok(all_presets)
}

unsafe fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        // SAFETY: Caller guarantees `ptr` is a valid NUL-terminated C string.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

fn cbuf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
