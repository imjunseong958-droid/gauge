//! End-to-end integration tests for `kerf-plugin-host`:
//! 1. Compiles a real native C shared library implementing the CLAP 1.2 C ABI (`clap_entry`,
//!    `clap.plugin-factory`, `clap.preset-discovery-factory/2`, `clap.params`,
//!    `clap.remote-controls/2`, `clap.latency`, `clap.state`, `clap.preset-load/2`, and full
//!    MIDI + pitch-bend + automation `process`) and exercises it over `SubprocessPluginBridge`
//!    with zero-copy `mmap` SHM-v2, Whitney-stratified Stiff Macro extraction, bit-exact state
//!    chunk round-tripping, and real `abort()` crash isolation + stateful respawn!
//! 2. Verifies binary `.vstpreset` (`VST3` + `Comp` + `Info` XML + `List`) and Native Instruments
//!    `.nksf` (RIFF `NIKS` + `NISI` MessagePack + `.previews/*.ogg`) scraping through
//!    `discover_plugin_presets`.

#[cfg(unix)]
use kerf_audio::atlas::{extract_fingerprint, extract_stiff_macros};
#[cfg(unix)]
use kerf_audio::midi::{MidiClip, MidiNote, MidiPitchBend};
#[cfg(unix)]
use kerf_audio::plugin::{render_midi_clip, PluginInstance};
use kerf_audio::plugin_bridge::discover_plugin_presets;
#[cfg(unix)]
use kerf_audio::plugin_bridge::SubprocessPluginBridge;
use std::fs;
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::process::Command;

fn host_cmd() -> Vec<String> {
    vec![env!("CARGO_BIN_EXE_kerf-plugin-host").to_owned()]
}

#[cfg(unix)]
const TEST_CLAP_C: &str = r#"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CLAP_NAME_SIZE 256
#define CLAP_PATH_SIZE 1024
#define CLAP_REMOTE_CONTROLS_COUNT 8
#define CLAP_PARAM_IS_STEPPED (1u << 0)

#define CLAP_EVENT_NOTE_ON 0
#define CLAP_EVENT_NOTE_OFF 1
#define CLAP_EVENT_PARAM_VALUE 5
#define CLAP_EVENT_MIDI 10

#define CLAP_PRESET_LOCATION_PLUGIN 1

typedef struct { uint32_t major, minor, revision; } clap_version_t;

typedef struct {
    clap_version_t clap_version;
    const char *id, *name, *vendor, *url, *manual_url, *support_url, *version, *description;
    const char *const *features;
} clap_plugin_descriptor_t;

typedef struct clap_host clap_host_t;
typedef struct clap_plugin clap_plugin_t;

typedef struct {
    uint32_t size;
    uint32_t time;
    uint16_t space_id;
    uint16_t type;
    uint32_t flags;
} clap_event_header_t;

typedef struct {
    clap_event_header_t header;
    int32_t note_id;
    int16_t port_index, channel, key;
    double velocity;
} clap_event_note_t;

typedef struct {
    clap_event_header_t header;
    uint32_t param_id;
    void *cookie;
    int32_t note_id;
    int16_t port_index, channel, key;
    double value;
} clap_event_param_value_t;

typedef struct {
    clap_event_header_t header;
    uint16_t port_index;
    uint8_t data[3];
} clap_event_midi_t;

typedef struct clap_input_events {
    void *ctx;
    uint32_t (*size)(const struct clap_input_events *list);
    const clap_event_header_t *(*get)(const struct clap_input_events *list, uint32_t index);
} clap_input_events_t;

typedef struct clap_output_events {
    void *ctx;
    bool (*try_push)(const struct clap_output_events *list, const clap_event_header_t *ev);
} clap_output_events_t;

typedef struct {
    float **data32;
    double **data64;
    uint32_t channel_count;
    uint32_t latency;
    uint64_t constant_mask;
} clap_audio_buffer_t;

typedef struct {
    int64_t steady_time;
    uint32_t frames_count;
    const void *transport;
    const clap_audio_buffer_t *audio_inputs;
    clap_audio_buffer_t *audio_outputs;
    uint32_t audio_inputs_count;
    uint32_t audio_outputs_count;
    const clap_input_events_t *in_events;
    const clap_output_events_t *out_events;
} clap_process_t;

struct clap_plugin {
    const clap_plugin_descriptor_t *desc;
    void *plugin_data;
    bool (*init)(const clap_plugin_t *plugin);
    void (*destroy)(const clap_plugin_t *plugin);
    bool (*activate)(const clap_plugin_t *plugin, double sample_rate, uint32_t min_f, uint32_t max_f);
    void (*deactivate)(const clap_plugin_t *plugin);
    bool (*start_processing)(const clap_plugin_t *plugin);
    void (*stop_processing)(const clap_plugin_t *plugin);
    void (*reset)(const clap_plugin_t *plugin);
    int32_t (*process)(const clap_plugin_t *plugin, const clap_process_t *process);
    const void *(*get_extension)(const clap_plugin_t *plugin, const char *id);
    void (*on_main_thread)(const clap_plugin_t *plugin);
};

typedef struct {
    uint32_t id;
    uint32_t flags;
    void *cookie;
    char name[CLAP_NAME_SIZE];
    char module[CLAP_PATH_SIZE];
    double min_value;
    double max_value;
    double default_value;
} clap_param_info_t;

typedef struct {
    uint32_t (*count)(const clap_plugin_t *plugin);
    bool (*get_info)(const clap_plugin_t *plugin, uint32_t param_index, clap_param_info_t *info);
    bool (*get_value)(const clap_plugin_t *plugin, uint32_t param_id, double *out_value);
    bool (*value_to_text)(const clap_plugin_t *plugin, uint32_t param_id, double val, char *buf, uint32_t cap);
    bool (*text_to_value)(const clap_plugin_t *plugin, uint32_t param_id, const char *txt, double *out_val);
    void (*flush)(const clap_plugin_t *plugin, const clap_input_events_t *in, const clap_output_events_t *out);
} clap_plugin_params_t;

typedef struct clap_istream {
    void *ctx;
    int64_t (*read)(const struct clap_istream *stream, void *buffer, uint64_t size);
} clap_istream_t;

typedef struct clap_ostream {
    void *ctx;
    int64_t (*write)(const struct clap_ostream *stream, const void *buffer, uint64_t size);
} clap_ostream_t;

typedef struct {
    bool (*save)(const clap_plugin_t *plugin, const clap_ostream_t *stream);
    bool (*load)(const clap_plugin_t *plugin, const clap_istream_t *stream);
} clap_plugin_state_t;

typedef struct {
    uint32_t (*get)(const clap_plugin_t *plugin);
} clap_plugin_latency_t;

typedef struct {
    char section_name[CLAP_NAME_SIZE];
    uint32_t page_id;
    char page_name[CLAP_NAME_SIZE];
    uint32_t param_ids[CLAP_REMOTE_CONTROLS_COUNT];
    bool is_for_preset;
} clap_remote_controls_page_t;

typedef struct {
    uint32_t (*count)(const clap_plugin_t *plugin);
    bool (*get)(const clap_plugin_t *plugin, uint32_t page_index, clap_remote_controls_page_t *page);
} clap_plugin_remote_controls_t;

typedef struct {
    bool (*from_location)(const clap_plugin_t *plugin, uint32_t kind, const char *loc, const char *key);
} clap_plugin_preset_load_t;

typedef struct {
    uint32_t (*get_plugin_count)(const void *factory);
    const clap_plugin_descriptor_t *(*get_plugin_descriptor)(const void *factory, uint32_t index);
    const clap_plugin_t *(*create_plugin)(const void *factory, const clap_host_t *host, const char *plugin_id);
} clap_plugin_factory_t;

/* Preset discovery structs matching CLAP 1.2 */
typedef struct { const char *abi; const char *id; } clap_universal_plugin_id_t;
typedef struct { uint32_t flags; const char *name; uint32_t kind; const char *location; } clap_pd_location_t;
typedef struct { uint32_t flags; const char *id, *name, *desc, *url, *vendor, *img; int64_t ts; } clap_pd_soundpack_t;

typedef struct clap_pd_receiver {
    void *receiver_data;
    void (*on_error)(const struct clap_pd_receiver *, int32_t, const char *);
    bool (*begin_preset)(const struct clap_pd_receiver *, const char *name, const char *load_key);
    void (*add_plugin_id)(const struct clap_pd_receiver *, const clap_universal_plugin_id_t *);
    void (*set_soundpack_id)(const struct clap_pd_receiver *, const char *);
    void (*set_flags)(const struct clap_pd_receiver *, uint32_t);
    void (*add_creator)(const struct clap_pd_receiver *, const char *);
    void (*set_description)(const struct clap_pd_receiver *, const char *);
    void (*set_timestamps)(const struct clap_pd_receiver *, int64_t, int64_t);
    void (*add_feature)(const struct clap_pd_receiver *, const char *);
    void (*add_extra_info)(const struct clap_pd_receiver *, const char *, const char *);
} clap_pd_receiver_t;

typedef struct clap_pd_indexer {
    clap_version_t clap_version;
    const char *name, *vendor, *url, *version;
    void *indexer_data;
    bool (*declare_filetype)(const struct clap_pd_indexer *, const void *);
    bool (*declare_location)(const struct clap_pd_indexer *, const clap_pd_location_t *);
    bool (*declare_soundpack)(const struct clap_pd_indexer *, const clap_pd_soundpack_t *);
    const void *(*get_extension)(const struct clap_pd_indexer *, const char *);
} clap_pd_indexer_t;

typedef struct {
    clap_version_t clap_version;
    const char *id, *name, *vendor;
} clap_pd_provider_desc_t;

typedef struct clap_pd_provider {
    const clap_pd_provider_desc_t *desc;
    void *provider_data;
    bool (*init)(const struct clap_pd_provider *);
    void (*destroy)(const struct clap_pd_provider *);
    bool (*get_metadata)(const struct clap_pd_provider *, uint32_t kind, const char *loc, const clap_pd_receiver_t *);
    const void *(*get_extension)(const struct clap_pd_provider *, const char *);
} clap_pd_provider_t;

typedef struct {
    uint32_t (*count)(const void *factory);
    const clap_pd_provider_desc_t *(*get_descriptor)(const void *factory, uint32_t index);
    const clap_pd_provider_t *(*create)(const void *factory, const clap_pd_indexer_t *indexer, const char *id);
} clap_pd_factory_t;

typedef struct {
    clap_version_t clap_version;
    bool (*init)(const char *plugin_path);
    void (*deinit)(void);
    const void *(*get_factory)(const char *factory_id);
} clap_plugin_entry_t;

typedef struct {
    double sr;
    double params[4]; /* 0: brightness/harm_drive, 1: amp_gain, 2: waveform (stepped 0..2), 3: crash_trigger */
    double phase;
    double freq;
    double pitch_bend_semi;
    double env;
    bool gate;
} synth_state_t;

static const char *const s_features[] = { "instrument", "synthesizer", "stereo", NULL };

static const clap_plugin_descriptor_t s_desc = {
    { 1, 2, 0 },
    "com.kerf.test_clap",
    "Kerf Native Test CLAP",
    "Kerf Audio",
    "https://example.invalid",
    "",
    "",
    "1.0.0",
    "Native C CLAP 1.2 integration test instrument",
    s_features,
};

static uint32_t params_count(const clap_plugin_t *p) { (void)p; return 4; }

static bool params_get_info(const clap_plugin_t *p, uint32_t idx, clap_param_info_t *info) {
    (void)p;
    memset(info, 0, sizeof(*info));
    if (idx == 0) {
        info->id = 100;
        strncpy(info->name, "Brightness", CLAP_NAME_SIZE - 1);
        strncpy(info->module, "Main", CLAP_PATH_SIZE - 1);
        info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.35;
        return true;
    }
    if (idx == 1) {
        info->id = 101;
        strncpy(info->name, "Gain", CLAP_NAME_SIZE - 1);
        strncpy(info->module, "Main", CLAP_PATH_SIZE - 1);
        info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.65;
        return true;
    }
    if (idx == 2) {
        info->id = 102;
        info->flags = CLAP_PARAM_IS_STEPPED;
        strncpy(info->name, "Waveform", CLAP_NAME_SIZE - 1);
        strncpy(info->module, "Osc", CLAP_PATH_SIZE - 1);
        info->min_value = 0.0; info->max_value = 2.0; info->default_value = 0.0;
        return true;
    }
    if (idx == 3) {
        info->id = 103;
        strncpy(info->name, "CrashTrigger", CLAP_NAME_SIZE - 1);
        strncpy(info->module, "Debug", CLAP_PATH_SIZE - 1);
        info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.0;
        return true;
    }
    return false;
}

static bool params_get_value(const clap_plugin_t *p, uint32_t id, double *out) {
    synth_state_t *st = (synth_state_t *)p->plugin_data;
    if (id < 100 || id > 103) return false;
    *out = st->params[id - 100];
    return true;
}

static void apply_param_ev(synth_state_t *st, const clap_event_param_value_t *ev) {
    if (ev->param_id >= 100 && ev->param_id <= 103) {
        st->params[ev->param_id - 100] = ev->value;
    }
}

static void params_flush(const clap_plugin_t *p, const clap_input_events_t *in, const clap_output_events_t *out) {
    (void)out;
    synth_state_t *st = (synth_state_t *)p->plugin_data;
    uint32_t n = in->size(in);
    for (uint32_t i = 0; i < n; ++i) {
        const clap_event_header_t *h = in->get(in, i);
        if (h && h->type == CLAP_EVENT_PARAM_VALUE) {
            apply_param_ev(st, (const clap_event_param_value_t *)h);
        }
    }
}

static const clap_plugin_params_t s_params_ext = {
    params_count, params_get_info, params_get_value, NULL, NULL, params_flush
};

static bool state_save(const clap_plugin_t *p, const clap_ostream_t *s) {
    synth_state_t *st = (synth_state_t *)p->plugin_data;
    uint8_t buf[4 + 4 * sizeof(double)];
    memcpy(buf, "CLP1", 4);
    memcpy(buf + 4, st->params, 4 * sizeof(double));
    return s->write(s, buf, sizeof(buf)) == (int64_t)sizeof(buf);
}

static bool state_load(const clap_plugin_t *p, const clap_istream_t *s) {
    synth_state_t *st = (synth_state_t *)p->plugin_data;
    uint8_t buf[4 + 4 * sizeof(double)];
    if (s->read(s, buf, sizeof(buf)) != (int64_t)sizeof(buf)) return false;
    if (memcmp(buf, "CLP1", 4) != 0) return false;
    memcpy(st->params, buf + 4, 4 * sizeof(double));
    return true;
}

static const clap_plugin_state_t s_state_ext = { state_save, state_load };

static uint32_t latency_get(const clap_plugin_t *p) { (void)p; return 32; }
static const clap_plugin_latency_t s_latency_ext = { latency_get };

static uint32_t remote_count(const clap_plugin_t *p) { (void)p; return 1; }
static bool remote_get(const clap_plugin_t *p, uint32_t idx, clap_remote_controls_page_t *page) {
    (void)p;
    if (idx != 0) return false;
    memset(page, 0, sizeof(*page));
    strncpy(page->section_name, "Perf", CLAP_NAME_SIZE - 1);
    page->page_id = 1;
    strncpy(page->page_name, "Macros", CLAP_NAME_SIZE - 1);
    for (int i = 0; i < CLAP_REMOTE_CONTROLS_COUNT; ++i) page->param_ids[i] = 0xFFFFFFFFu;
    page->param_ids[0] = 100;
    page->param_ids[1] = 101;
    page->is_for_preset = false;
    return true;
}
static const clap_plugin_remote_controls_t s_remote_ext = { remote_count, remote_get };

static bool preset_from_location(const clap_plugin_t *p, uint32_t kind, const char *loc, const char *key) {
    (void)kind; (void)loc;
    synth_state_t *st = (synth_state_t *)p->plugin_data;
    if (!key) return false;
    if (strcmp(key, "brass") == 0) {
        st->params[0] = 0.25; st->params[1] = 0.70; st->params[2] = 0.0; st->params[3] = 0.0;
        return true;
    }
    if (strcmp(key, "pluck") == 0) {
        st->params[0] = 0.90; st->params[1] = 0.85; st->params[2] = 1.0; st->params[3] = 0.0;
        return true;
    }
    return false;
}
static const clap_plugin_preset_load_t s_preset_load_ext = { preset_from_location };

static bool plugin_init(const clap_plugin_t *p) { (void)p; return true; }
static void plugin_destroy(const clap_plugin_t *p) {
    free(p->plugin_data);
    free((void *)p);
}
static bool plugin_activate(const clap_plugin_t *p, double sr, uint32_t min_f, uint32_t max_f) {
    (void)min_f; (void)max_f;
    synth_state_t *st = (synth_state_t *)p->plugin_data;
    st->sr = sr > 0.0 ? sr : 48000.0;
    return true;
}
static void plugin_deactivate(const clap_plugin_t *p) { (void)p; }
static bool plugin_start(const clap_plugin_t *p) { (void)p; return true; }
static void plugin_stop(const clap_plugin_t *p) { (void)p; }
static void plugin_reset(const clap_plugin_t *p) {
    synth_state_t *st = (synth_state_t *)p->plugin_data;
    st->phase = 0.0;
    st->pitch_bend_semi = 0.0;
    st->env = 0.0;
    st->gate = false;
}

static int32_t plugin_process(const clap_plugin_t *p, const clap_process_t *proc) {
    synth_state_t *st = (synth_state_t *)p->plugin_data;
    uint32_t ev_n = proc->in_events ? proc->in_events->size(proc->in_events) : 0;
    uint32_t ev_i = 0;

    float *out_l = proc->audio_outputs[0].data32[0];
    float *out_r = proc->audio_outputs[0].data32[1];

    for (uint32_t f = 0; f < proc->frames_count; ++f) {
        while (ev_i < ev_n) {
            const clap_event_header_t *h = proc->in_events->get(proc->in_events, ev_i);
            if (!h || h->time > f) break;
            if (h->type == CLAP_EVENT_NOTE_ON) {
                const clap_event_note_t *n = (const clap_event_note_t *)h;
                st->freq = 440.0 * pow(2.0, ((double)n->key - 69.0) / 12.0);
                st->gate = true;
                st->env = n->velocity > 0.0 ? n->velocity : 0.8;
            } else if (h->type == CLAP_EVENT_NOTE_OFF) {
                st->gate = false;
            } else if (h->type == CLAP_EVENT_PARAM_VALUE) {
                apply_param_ev(st, (const clap_event_param_value_t *)h);
            } else if (h->type == CLAP_EVENT_MIDI) {
                const clap_event_midi_t *m = (const clap_event_midi_t *)h;
                if ((m->data[0] & 0xF0) == 0xE0) {
                    int raw = ((int)m->data[2] << 7) | (int)m->data[1];
                    st->pitch_bend_semi = ((double)(raw - 8192) / 8192.0) * 2.0;
                }
            }
            ++ev_i;
        }

        if (st->params[3] > 0.95) {
            abort();
        }

        if (!st->gate) {
            st->env *= 0.9992;
        }
        double f_hz = st->freq * pow(2.0, st->pitch_bend_semi / 12.0);
        st->phase += 6.283185307179586 * f_hz / st->sr;
        if (st->phase > 6.283185307179586) st->phase -= 6.283185307179586;

        double bright = st->params[0];
        double gain = 0.15 + 0.65 * st->params[1];
        int wave = (int)llround(st->params[2]);
        double s = sin(st->phase)
                 + bright * 0.55 * sin(3.0 * st->phase)
                 + bright * 0.30 * sin(5.0 * st->phase);
        if (wave == 1) {
            s += 0.35 * sin(2.0 * st->phase);
        } else if (wave >= 2) {
            s = tanh(s * 2.2);
        }
        float v = (float)(s * gain * st->env * 0.45);
        out_l[f] = v;
        out_r[f] = v * 0.95f;
    }
    return 1; /* CLAP_PROCESS_CONTINUE */
}

static const void *plugin_get_extension(const clap_plugin_t *p, const char *id) {
    (void)p;
    if (strcmp(id, "clap.params") == 0) return &s_params_ext;
    if (strcmp(id, "clap.state") == 0) return &s_state_ext;
    if (strcmp(id, "clap.latency") == 0) return &s_latency_ext;
    if (strcmp(id, "clap.remote-controls/2") == 0) return &s_remote_ext;
    if (strcmp(id, "clap.preset-load/2") == 0) return &s_preset_load_ext;
    return NULL;
}

static void plugin_on_main_thread(const clap_plugin_t *p) { (void)p; }

static uint32_t factory_count(const void *f) { (void)f; return 1; }
static const clap_plugin_descriptor_t *factory_desc(const void *f, uint32_t idx) {
    (void)f;
    return idx == 0 ? &s_desc : NULL;
}
static const clap_plugin_t *factory_create(const void *f, const clap_host_t *host, const char *id) {
    (void)f; (void)host;
    if (strcmp(id, s_desc.id) != 0) return NULL;
    synth_state_t *st = (synth_state_t *)calloc(1, sizeof(synth_state_t));
    st->sr = 48000.0;
    st->params[0] = 0.35;
    st->params[1] = 0.65;
    st->params[2] = 0.0;
    st->params[3] = 0.0;
    st->freq = 261.6256;
    clap_plugin_t *p = (clap_plugin_t *)calloc(1, sizeof(clap_plugin_t));
    p->desc = &s_desc;
    p->plugin_data = st;
    p->init = plugin_init;
    p->destroy = plugin_destroy;
    p->activate = plugin_activate;
    p->deactivate = plugin_deactivate;
    p->start_processing = plugin_start;
    p->stop_processing = plugin_stop;
    p->reset = plugin_reset;
    p->process = plugin_process;
    p->get_extension = plugin_get_extension;
    p->on_main_thread = plugin_on_main_thread;
    return p;
}

static const clap_plugin_factory_t s_plugin_factory = {
    factory_count, factory_desc, factory_create
};

/* Preset Discovery Provider */
static const clap_pd_provider_desc_t s_pd_desc = {
    { 1, 2, 0 }, "com.kerf.test_clap.presets", "Kerf Test Presets", "Kerf Audio"
};

static bool pd_init(const clap_pd_provider_t *prov) {
    const clap_pd_indexer_t *idx = (const clap_pd_indexer_t *)prov->provider_data;
    clap_pd_soundpack_t sp = { 0, "factory_core", "Kerf Factory Core", "", "", "Kerf Audio", "", 0 };
    idx->declare_soundpack(idx, &sp);
    clap_pd_location_t loc = { 0, "Factory", CLAP_PRESET_LOCATION_PLUGIN, NULL };
    idx->declare_location(idx, &loc);
    return true;
}

static void pd_destroy(const clap_pd_provider_t *prov) { free((void *)prov); }

static bool pd_get_metadata(const clap_pd_provider_t *prov, uint32_t kind, const char *loc, const clap_pd_receiver_t *rcv) {
    (void)prov; (void)kind; (void)loc;
    clap_universal_plugin_id_t uid = { "clap", "com.kerf.test_clap" };

    if (rcv->begin_preset(rcv, "Warm Brass", "brass")) {
        rcv->add_plugin_id(rcv, &uid);
        rcv->set_soundpack_id(rcv, "factory_core");
        rcv->add_creator(rcv, "Kerf Lab");
        rcv->add_feature(rcv, "brass");
        rcv->add_feature(rcv, "warm");
    }
    if (rcv->begin_preset(rcv, "Bright Pluck", "pluck")) {
        rcv->add_plugin_id(rcv, &uid);
        rcv->set_soundpack_id(rcv, "factory_core");
        rcv->add_creator(rcv, "Kerf Lab");
        rcv->add_feature(rcv, "pluck");
        rcv->add_feature(rcv, "bright");
    }
    return true;
}

static uint32_t pd_factory_count(const void *f) { (void)f; return 1; }
static const clap_pd_provider_desc_t *pd_factory_desc(const void *f, uint32_t i) {
    (void)f; return i == 0 ? &s_pd_desc : NULL;
}
static const clap_pd_provider_t *pd_factory_create(const void *f, const clap_pd_indexer_t *idx, const char *id) {
    (void)f; (void)id;
    clap_pd_provider_t *p = (clap_pd_provider_t *)calloc(1, sizeof(clap_pd_provider_t));
    p->desc = &s_pd_desc;
    p->provider_data = (void *)idx;
    p->init = pd_init;
    p->destroy = pd_destroy;
    p->get_metadata = pd_get_metadata;
    return p;
}

static const clap_pd_factory_t s_pd_factory = {
    pd_factory_count, pd_factory_desc, pd_factory_create
};

static bool entry_init(const char *path) { (void)path; return true; }
static void entry_deinit(void) {}
static const void *entry_get_factory(const char *factory_id) {
    if (strcmp(factory_id, "clap.plugin-factory") == 0) return &s_plugin_factory;
    if (strcmp(factory_id, "clap.preset-discovery-factory/2") == 0) return &s_pd_factory;
    return NULL;
}

__attribute__((visibility("default")))
const clap_plugin_entry_t clap_entry = {
    { 1, 2, 0 }, entry_init, entry_deinit, entry_get_factory
};
"#;

#[cfg(unix)]
#[expect(
    clippy::disallowed_methods,
    reason = "integration test invokes cc once to compile a temporary C .clap shared library"
)]
fn compile_test_clap(dir: &Path) -> std::path::PathBuf {
    let src = dir.join("test_synth.c");
    let out = dir.join("test_synth.clap");
    fs::write(&src, TEST_CLAP_C).expect("write test CLAP C source");
    let status = Command::new("cc")
        .args([
            "-shared",
            "-fPIC",
            "-O2",
            "-o",
            out.to_str().unwrap(),
            src.to_str().unwrap(),
            "-lm",
        ])
        .status()
        .expect("invoke C compiler for test .clap");
    assert!(status.success(), "cc failed building test_synth.clap");
    out
}

#[cfg(unix)]
#[test]
fn real_c_clap_plugin_discovery_shm_v2_presets_macros_state_and_crash_recovery() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clap_path = compile_test_clap(tmp.path());
    let clap_str = clap_path.to_string_lossy().into_owned();
    let cmd = host_cmd();

    // 1. Headless CLAP preset discovery (CLAP_PRESET_DISCOVERY_FACTORY_ID) without DSP boot.
    let presets = discover_plugin_presets(&cmd, &clap_str).expect("discover CLAP presets");
    assert_eq!(presets.len(), 2, "expected 2 factory presets");
    assert_eq!(presets[0].name, "Warm Brass");
    assert_eq!(presets[0].load_key.as_deref(), Some("brass"));
    assert_eq!(presets[0].soundpack, "Kerf Factory Core");
    assert_eq!(presets[0].creator, "Kerf Lab");
    assert!(presets[0].tags.contains(&"brass".to_owned()));
    assert_eq!(presets[1].name, "Bright Pluck");
    assert_eq!(presets[1].load_key.as_deref(), Some("pluck"));

    // 2. Spawn supervised out-of-process worker & verify SHM-v2 + descriptor introspection.
    let mut bridge = SubprocessPluginBridge::spawn(
        cmd.clone(),
        "com.kerf.test_clap".to_owned(),
        Some(clap_str.clone()),
    )
    .expect("spawn kerf-plugin-host with real .clap");
    assert!(
        bridge.uses_shm(),
        "native kerf-plugin-host must negotiate zero-copy SHM-v2"
    );
    assert_eq!(bridge.latency_samples(), 32);
    assert_eq!(bridge.param_count(), 4);
    assert_eq!(bridge.descriptor().remote_pages.len(), 1);
    assert_eq!(
        bridge.descriptor().remote_pages[0].param_indices,
        vec![0, 1]
    );
    assert_eq!(
        bridge.descriptor().params[2].discrete_steps,
        2,
        "CLAP_PARAM_IS_STEPPED must map to discrete_steps"
    );

    // 3. Render MIDI clip with pitch bend under default vs loaded `"pluck"` preset.
    let mut clip = MidiClip {
        name: "test_riff".to_owned(),
        ..MidiClip::default()
    };
    clip.notes.push(MidiNote {
        pitch: 60,
        velocity: 110,
        beat: 0.0,
        duration_beats: 0.75,
        channel: 0,
    });
    clip.pitch_bends.push(MidiPitchBend {
        beat: 0.35,
        value: 0.75,
        channel: 0,
    });

    let default_pcm = render_midi_clip(&mut bridge, &clip, 0.1);
    let default_rms = (default_pcm
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / default_pcm.len() as f64)
        .sqrt();
    assert!(
        default_rms > 0.05,
        "native CLAP synth should render audible stereo audio (rms={default_rms})"
    );

    // Load native preset `"pluck"` via `clap.preset-load/2`.
    bridge
        .load_preset("plugin", "", Some("pluck"))
        .expect("load CLAP preset `pluck`");
    assert!(
        (bridge.get_param(0) - 0.90).abs() < 1e-3,
        "pluck preset should raise brightness to 0.90, got {}",
        bridge.get_param(0)
    );
    bridge.reset();
    let pluck_pcm = render_midi_clip(&mut bridge, &clip, 0.1);
    let fp_default = extract_fingerprint(&default_pcm);
    let fp_pluck = extract_fingerprint(&pluck_pcm);
    assert!(
        fp_pluck.brightness > fp_default.brightness + 0.03,
        "bright pluck preset should shift spectral brightness upward ({} vs {})",
        fp_pluck.brightness,
        fp_default.brightness
    );

    // 4. Opaque CLAP state chunk save/load bit-exact round-trip.
    let saved_chunk = bridge.fetch_state_chunk().expect("fetch CLAP state chunk");
    assert!(
        saved_chunk.starts_with(b"CLP1"),
        "expected CLP1 magic in native state chunk"
    );
    bridge.set_param(0, 0.05);
    bridge.set_param(1, 0.10);
    bridge
        .set_state_chunk(&saved_chunk)
        .expect("restore CLAP state chunk");
    bridge.reset();
    let restored_pcm = render_midi_clip(&mut bridge, &clip, 0.1);
    let max_diff = pluck_pcm
        .iter()
        .zip(restored_pcm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "CLAP state chunk round-trip must reproduce identical audio (max_diff={max_diff})"
    );

    // 5. Whitney-stratified Stiff Macro extraction over live native CLAP plugin.
    let basis = extract_stiff_macros(&mut bridge, 2, 0.12);
    assert_eq!(
        basis.discrete_gates.len(),
        1,
        "stepped Waveform switch must be isolated in discrete_gates"
    );
    assert_eq!(basis.discrete_gates[0].param_index, 2);
    assert!(
        !basis.axes.is_empty() && basis.axes[0].eigenvalue > 0.0,
        "expected non-zero continuous stiff macro direction"
    );

    // 6. Real native C `abort()` crash isolation + stateful respawn recovery!
    bridge
        .set_state_chunk(&saved_chunk)
        .expect("cache clean state");
    bridge.set_param(3, 1.0); // arm crash_trigger > 0.95 (does NOT overwrite saved_chunk!)
    let mut crash_buf = vec![0.25f32; 256 * 2];
    bridge.process(&[], &mut crash_buf);
    assert!(
        bridge.has_crashed(),
        "bridge must detect real native SIGABRT crash"
    );
    assert!(
        crash_buf.iter().all(|&s| s == 0.0),
        "crashed process block must output safe silence"
    );

    bridge
        .respawn_with_state()
        .expect("respawn crashed native CLAP host with cached state");
    assert!(!bridge.has_crashed());
    assert!(bridge.uses_shm());
    bridge.reset();
    let recovered_pcm = render_midi_clip(&mut bridge, &clip, 0.1);
    let rec_diff = pluck_pcm
        .iter()
        .zip(recovered_pcm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        rec_diff < 1e-6,
        "respawned CLAP plugin must restore bit-identical audio from saved state (diff={rec_diff})"
    );
}

fn build_synthetic_vstpreset(class_id: &str, comp: &[u8], info_xml: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"VST3");
    out.extend_from_slice(&1u32.to_le_bytes());
    let mut cid = [0u8; 32];
    let cid_b = class_id.as_bytes();
    cid[..cid_b.len().min(32)].copy_from_slice(&cid_b[..cid_b.len().min(32)]);
    out.extend_from_slice(&cid);
    let list_off_pos = out.len();
    out.extend_from_slice(&0i64.to_le_bytes()); // placeholder

    let comp_off = out.len() as i64;
    out.extend_from_slice(comp);
    let info_off = out.len() as i64;
    out.extend_from_slice(info_xml.as_bytes());

    let list_off = out.len() as i64;
    out[list_off_pos..list_off_pos + 8].copy_from_slice(&list_off.to_le_bytes());
    out.extend_from_slice(b"List");
    out.extend_from_slice(&2u32.to_le_bytes());
    // Entry 1: Comp
    out.extend_from_slice(b"Comp");
    out.extend_from_slice(&comp_off.to_le_bytes());
    out.extend_from_slice(&(comp.len() as i64).to_le_bytes());
    // Entry 2: Info
    out.extend_from_slice(b"Info");
    out.extend_from_slice(&info_off.to_le_bytes());
    out.extend_from_slice(&(info_xml.len() as i64).to_le_bytes());
    out
}

fn mp_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    assert!(b.len() < 32);
    out.push(0xA0 | (b.len() as u8));
    out.extend_from_slice(b);
}

fn build_synthetic_nksf() -> Vec<u8> {
    // MessagePack map with 6 entries: name, author, uuid, bankchain, types, modes
    let mut mp = Vec::new();
    mp.push(0x86); // fixmap(6)
    mp_str(&mut mp, "name");
    mp_str(&mut mp, "Glass Pad");
    mp_str(&mut mp, "author");
    mp_str(&mut mp, "Kerf Sound");
    mp_str(&mut mp, "uuid");
    mp_str(&mut mp, "abc-123-nks");
    mp_str(&mut mp, "bankchain");
    mp.push(0x92); // fixarray(2)
    mp_str(&mut mp, "Kontakt");
    mp_str(&mut mp, "Factory");
    mp_str(&mut mp, "types");
    mp.push(0x91); // fixarray(1)
    mp.push(0x92); // nested type pair ["Synth Pad", "Airy"]
    mp_str(&mut mp, "Synth Pad");
    mp_str(&mut mp, "Airy");
    mp_str(&mut mp, "modes");
    mp.push(0x91);
    mp_str(&mut mp, "Analog");

    let mut nisi_payload = Vec::new();
    nisi_payload.extend_from_slice(&1u32.to_le_bytes()); // NISI version header
    nisi_payload.extend_from_slice(&mp);

    let mut riff = Vec::new();
    riff.extend_from_slice(b"RIFF");
    let riff_size = (4 + 8 + nisi_payload.len() + (nisi_payload.len() & 1)) as u32;
    riff.extend_from_slice(&riff_size.to_le_bytes());
    riff.extend_from_slice(b"NIKS");
    riff.extend_from_slice(b"NISI");
    riff.extend_from_slice(&(nisi_payload.len() as u32).to_le_bytes());
    riff.extend_from_slice(&nisi_payload);
    if (nisi_payload.len() & 1) == 1 {
        riff.push(0);
    }
    riff
}

#[test]
fn vstpreset_and_nksf_metadata_discovery_through_host() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cmd = host_cmd();

    // 1. Synthetic Steinberg `.vstpreset`
    let vst_path = tmp.path().join("Dark_Lead.vstpreset");
    let info_xml = concat!(
        "<MetaInfo>",
        "<Attribute id=\"MusicalCategory\" value=\"Synth Lead|Mono\"/>",
        "<Attribute id=\"MusicalCharacter\" value=\"Dark|Analog\"/>",
        "<Attribute id=\"PlugInName\" value=\"KerfVst\"/>",
        "<Attribute id=\"Author\" value=\"Kerf Designer\"/>",
        "</MetaInfo>",
    );
    let vst_bytes = build_synthetic_vstpreset(
        "ABCDEF0123456789ABCDEF0123456789",
        b"RAW_COMP_STATE",
        info_xml,
    );
    fs::write(&vst_path, vst_bytes).expect("write .vstpreset");

    let vst_presets = discover_plugin_presets(&cmd, &vst_path.to_string_lossy())
        .expect("discover .vstpreset through kerf-plugin-host");
    assert_eq!(vst_presets.len(), 1);
    assert_eq!(vst_presets[0].name, "Dark_Lead");
    assert_eq!(vst_presets[0].creator, "Kerf Designer");
    assert_eq!(
        vst_presets[0].load_key.as_deref(),
        Some("ABCDEF0123456789ABCDEF0123456789")
    );
    assert!(vst_presets[0].tags.contains(&"synth lead".to_owned()));
    assert!(vst_presets[0].tags.contains(&"dark".to_owned()));
    assert!(vst_presets[0].tags.contains(&"kerfvst".to_owned()));

    // 2. Synthetic Native Instruments `.nksf` + companion `.previews/<file>.ogg`
    let nks_path = tmp.path().join("Glass_Pad.nksf");
    let preview_dir = tmp.path().join(".previews");
    fs::create_dir_all(&preview_dir).expect("create .previews dir");
    let preview_ogg = preview_dir.join("Glass_Pad.nksf.ogg");
    fs::write(&preview_ogg, b"OggS_stub_preview").expect("write stub preview ogg");
    fs::write(&nks_path, build_synthetic_nksf()).expect("write .nksf");

    let nks_presets = discover_plugin_presets(&cmd, &nks_path.to_string_lossy())
        .expect("discover .nksf through kerf-plugin-host");
    assert_eq!(nks_presets.len(), 1);
    assert_eq!(nks_presets[0].name, "Glass Pad");
    assert_eq!(nks_presets[0].preset_id, "nks:abc-123-nks");
    assert_eq!(nks_presets[0].creator, "Kerf Sound");
    assert_eq!(nks_presets[0].soundpack, "Kontakt / Factory");
    assert_eq!(
        nks_presets[0].load_key.as_deref(),
        Some(preview_ogg.to_string_lossy().as_ref())
    );
    assert!(nks_presets[0].tags.contains(&"has_preview_ogg".to_owned()));
    assert!(nks_presets[0].tags.contains(&"synth pad".to_owned()));
    assert!(nks_presets[0].tags.contains(&"analog".to_owned()));
}
