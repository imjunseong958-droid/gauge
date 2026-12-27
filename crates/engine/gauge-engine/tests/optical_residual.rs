//! End-to-end Tier-2 optical residual integration tests through `gauge-engine` -> `gauge-compose` -> `gauge-gpu` -> `gauge-glint`.

use gauge_engine::compose::{Accel, ComposeOptions, Compositor};
use gauge_engine::{OpticalBackendKind, OpticalMode};
use gauge_model::{Catalog, Time};

const SIMPLE_DOC: &str = concat!(
    "gauge 1\n",
    "project name=\"optical_test\"\n",
    "sequence s1 rate=24 size=32x24 audio=48000\n",
    "  world seconds=1\n",
    "    physics\n",
    "      sensor cam kind=camera pos=0,0,2 q=1,0,0,0 fov=45\n",
    "      visual_mesh c1 pos=0,0,-1 q=1,0,0,0 scale=1,1,1 color=0.25,0.5,0.75 unlit=true graph=\"{\\\"nodes\\\":[{\\\"id\\\":\\\"b\\\",\\\"op\\\":\\\"seed_box\\\",\\\"size\\\":[4.0,4.0,0.1],\\\"divs\\\":[1,1,1]}],\\\"output\\\":\\\"b\\\"}\"\n",
    "    output\n",
    "      cut c0 observer=cam out=0 dur=705600000 world=0\n",
);

#[test]
fn unified_backends_registers_glint_loader_and_refines_through_compositor() {
    gauge_engine::init_unified_backends();

    let manifest = gauge_engine::optical_residual_manifest();
    let json = serde_json::to_value(&manifest).expect("manifest json");
    assert!(
        json.get("oracle").is_some(),
        "manifest missing oracle: {json}"
    );

    // Build two GLINT 0003 capsules on disk: zero-init and non-zero.
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut cfg = gauge_glint::GlintConfig::sized(8, 1);
    cfg.init_noise_sigma = 0.0;

    let zero_path = tmp.path().join("glint_zero.gmdl");
    let zero_cap =
        gauge_glint::build_glint_0003_capsule("gauge.glint.e2e.zero", &cfg, true, false, 13)
            .expect("zero capsule");
    std::fs::write(&zero_path, zero_cap.to_bytes().expect("bytes")).expect("write zero");

    let active_path = tmp.path().join("glint_active.gmdl");
    let active_cap =
        gauge_glint::build_glint_0003_capsule("gauge.glint.e2e.active", &cfg, false, false, 17)
            .expect("active capsule");
    std::fs::write(&active_path, active_cap.to_bytes().expect("bytes")).expect("write active");

    // Loader resolves explicit path overrides without coupling callers to gauge-glint.
    let resolved = gauge_engine::resolve_optical_residual(&OpticalMode::Path(active_path.clone()))
        .expect("load override");
    assert_eq!(
        resolved.descriptor().kind,
        OpticalBackendKind::EmbeddedGlint
    );
    assert_eq!(resolved.descriptor().id, "gauge.glint.e2e.active");
    assert!(resolved.is_active());

    let project = gauge_lang::parse_document(SIMPLE_DOC, Catalog::builtin())
        .expect("parse doc")
        .project;

    let comp_off = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            glint: OpticalMode::Off,
            ..Default::default()
        },
    )
    .expect("comp off");

    let comp_zero = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            glint: OpticalMode::Path(zero_path),
            glint_nfe: Some(2),
            ..Default::default()
        },
    )
    .expect("comp zero");

    let comp_active = Compositor::new(
        &project,
        Catalog::builtin(),
        &ComposeOptions {
            accel: Accel::Never,
            glint: OpticalMode::Path(active_path.clone()),
            glint_nfe: Some(2),
            ..Default::default()
        },
    )
    .expect("comp active");

    // Cache key invalidation: active GLINT must not collide with ZeroModel frame_key.
    let k_off = comp_off.frame_key(Time::ZERO, 1.0).expect("key off");
    let k_active = comp_active.frame_key(Time::ZERO, 1.0).expect("key active");
    assert_ne!(
        k_off, k_active,
        "GLINT active frame_key must differ from ZeroModel"
    );

    // Zero-Init Homotopy through full Compositor matches OpticalMode::Off bit-for-bit.
    let f_off = comp_off.frame(Time::ZERO, 1.0);
    let f_zero = comp_zero.frame(Time::ZERO, 1.0);
    assert_eq!(
        f_off.rgba, f_zero.rgba,
        "zero-init GLINT must match ZeroModel bit-exactly"
    );

    // Non-zero GLINT refines the frame cleanly (producing a distinct valid picture).
    let f_active = comp_active.frame(Time::ZERO, 1.0);
    assert_eq!((f_active.width, f_active.height), (32, 24));
    assert_ne!(
        f_off.rgba, f_active.rgba,
        "non-zero GLINT should refine picture"
    );

    // Zero-Copy GPU compositor path when GPU (or GAUGE_GPU=software) is available.
    if gauge_gpu::shared().is_some() {
        let comp_gpu = Compositor::new(
            &project,
            Catalog::builtin(),
            &ComposeOptions {
                accel: Accel::Always,
                glint: OpticalMode::Path(active_path),
                glint_nfe: Some(2),
                ..Default::default()
            },
        )
        .expect("comp gpu");
        let f_gpu = comp_gpu.frame(Time::ZERO, 1.0);
        assert_eq!((f_gpu.width, f_gpu.height), (32, 24));
        assert_ne!(
            f_off.rgba, f_gpu.rgba,
            "Zero-Copy GPU GLINT should refine picture"
        );
    }
}
