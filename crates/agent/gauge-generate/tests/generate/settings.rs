//! The generation file as Settings ▸ Models changes it: what the person wrote there that is
//! not changed stays as they wrote it.

use gauge_generate::settings::{LocalModelsSettings, ProviderSettings, Settings};

#[test]
fn local_models_settings_round_trip_and_preserve_unknown_keys() {
    let written = r#"{
  "providers": {
    "previs": { "run": ["vork", "render", "{ref}", "--out", "{out}"], "takes": { "reads": ["ref"] } }
  },
  "note": "mine"
}"#;
    let mut settings = Settings::parse(written).unwrap();
    assert_eq!(settings.local_models(), &LocalModelsSettings::default());
    settings.set_local_models(LocalModelsSettings {
        geode: Some(" /tmp/custom_geode.gmdl ".to_owned()),
        glint: Some("/tmp/custom_glint.gmdl".to_owned()),
        zero_model: true,
    });
    let read = Settings::parse(&settings.text()).unwrap();
    let providers: Vec<(&str, &ProviderSettings)> = read.providers().collect();
    assert_eq!(providers.len(), 1);
    assert!(matches!(
        providers[0],
        ("previs", ProviderSettings::Command { run, takes: Some(_) }) if run[0] == "vork"
    ));
    assert_eq!(
        read.local_models(),
        &LocalModelsSettings {
            geode: Some("/tmp/custom_geode.gmdl".to_owned()),
            glint: Some("/tmp/custom_glint.gmdl".to_owned()),
            zero_model: true,
        }
    );
    assert!(settings.text().contains("\"note\": \"mine\""));

    // Resetting to defaults clears the `models` key while keeping providers and notes.
    settings.set_local_models(LocalModelsSettings::default());
    let read = Settings::parse(&settings.text()).unwrap();
    assert_eq!(read.local_models(), &LocalModelsSettings::default());
    assert!(!settings.text().contains("\"models\""));
    assert!(settings.text().contains("\"note\": \"mine\""));

    settings.remove("previs");
    let read = Settings::parse(&settings.text()).unwrap();
    assert_eq!(read.providers().count(), 0);
}

#[test]
fn invalid_providers_and_legacy_http_endpoints_are_refused() {
    for (written, why) in [
        (r#"{"providers": {"pod": {}}}"#, "no `run`"),
        (
            r#"{"providers": {"pod": {"url": "https://x.dev"}}}"#,
            "no longer supported",
        ),
        (
            r#"{"providers": {"pod": {"url": "https://x.dev", "run": ["a", "{out}"]}}}"#,
            "no longer supported",
        ),
        (
            r#"{"providers": {"cli": {"run": ["a", "b"]}}}"#,
            "names neither `{request}` nor `{out}`",
        ),
        (
            r#"{"providers": {"cli": {"run": ["a", "{out}"], "takes": {"rate": 0}}}}"#,
            "`rate` in `takes`",
        ),
        (
            r#"{"providers": {"cli": {"run": ["a", "{out}"], "takes": {"reads": ["guide", "gude_depth"]}}}}"#,
            "names `gude_depth`",
        ),
        (r#"{"providers": ["pod"]}"#, "`providers` is not an object"),
    ] {
        let refused = Settings::parse(written).unwrap_err();
        assert!(refused.contains(why), "{written}: {refused}");
    }
}
