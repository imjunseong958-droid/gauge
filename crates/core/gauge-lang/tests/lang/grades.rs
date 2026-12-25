//! Effect stacks on a clip, as a document says them: plain `fx` lines, in order, each with
//! `kernel.fx@1` parameters (`op`, `stdlib`, `mix`, `p0..p7`) which may animate.

use gauge_lang::{apply_script, parse_document, print_document, PrintOptions};
use gauge_model::{Catalog, Project};

fn document(fx: &str) -> String {
    format!(
        "gauge 1\nproject name=\"t\"\nmedia m1 path=\"a.mov\" rate=24 dur=00:10:00:00 video=1920x1080\nsequence s1 rate=24 size=1920x1080 audio=48000\n  track V1 video\n    clip c1 media=m1 src=0f at=0f dur=48f\n      {fx}\n"
    )
}

fn read(fx: &str) -> Project {
    parse_document(&document(fx), Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{fx}: {errors:?}"))
        .project
}

/// What a document with `fx` is refused for.
fn refused(fx: &str) -> String {
    let errors = parse_document(&document(fx), Catalog::builtin())
        .map(|_| ())
        .expect_err(fx);
    errors
        .iter()
        .map(|error| error.message.as_str())
        .collect::<Vec<_>>()
        .join("; ")
}

fn printed(project: &Project) -> String {
    print_document(project, Catalog::builtin(), PrintOptions::default())
}

fn run(project: &Project, script: &str) -> Project {
    apply_script(project, Catalog::builtin(), script)
        .unwrap_or_else(|errors| panic!("{script}: {errors:?}"))
        .project
}

fn ops(project: &Project) -> Vec<String> {
    project
        .clip("c1")
        .unwrap()
        .effects
        .iter()
        .map(|effect| match effect.params.get("op") {
            Some(gauge_model::Param::Static(gauge_model::Value::Enum(op))) => op.clone(),
            _ => "map".to_owned(),
        })
        .collect()
}

#[test]
fn scripts_build_and_reorder_a_kernel_stack() {
    let plain = read("set opacity=1");
    let built = run(
        &plain,
        "fx c1 add kernel.fx@1 op=bloom mix=0.6\nfx c1 add kernel.fx@1 op=blur\nfx c1 set 2 mix={0f:0 24f:1:ease}",
    );
    assert_eq!(ops(&built), ["bloom", "blur"]);
    assert!(
        printed(&built).contains("fx kernel.fx@1 op=blur mix={0f:0 24f:1:ease}\n"),
        "{}",
        printed(&built)
    );
    let moved = run(&built, "fx c1 move 2 to=1");
    assert_eq!(ops(&moved), ["blur", "bloom"]);
    let back = parse_document(&printed(&moved), Catalog::builtin())
        .unwrap()
        .project;
    assert_eq!(moved, back);
}

#[test]
fn kernel_fx_params_are_validated_against_catalog() {
    for fx in [
        "fx kernel.fx@1 mix=2.5",
        "fx kernel.fx@1 mix=-0.5",
        "fx kernel.fx@1 mix={0f:0 24f:1.5}",
        "fx kernel.fx@1 mix={0f:-0.1 24f:1}",
    ] {
        assert!(refused(fx).contains("mix"), "{fx}: {}", refused(fx));
    }
    for (fx, why) in [
        ("fx kernel.fx@1 mix=strong", "expects a number"),
        ("fx kernel.fx@1 mix=#ffffff", "expects a number"),
        ("fx kernel.fx@1 mix={24f:0 0f:1}", "increasing time order"),
        ("fx kernel.fx@1 op=unknown_op", "must be one of"),
        ("fx kernel.fx@1 op={0f:0 24f:1}", "cannot be animated"),
        ("fx kernel.fx@1 strength=1", "strength"),
    ] {
        assert!(refused(fx).contains(why), "{fx}: {}", refused(fx));
    }
    // In a stack, the one that is wrong is refused.
    let stack = "fx kernel.fx@1 mix=1\n      fx kernel.fx@1 mix=2";
    assert!(refused(stack).contains("mix"), "{}", refused(stack));
}

#[test]
fn all_kernel_fx_operators_and_animated_params_round_trip() {
    for op in [
        "map",
        "blur",
        "unsharp",
        "bloom",
        "bokeh",
        "sdf_outline",
        "surface",
    ] {
        let fx = format!("fx kernel.fx@1 op={op} p0={{0f:0 24f:1:ease}} mix=0.8");
        let project = read(&fx);
        let text = printed(&project);
        let again = parse_document(&text, Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{text}: {errors:?}"))
            .project;
        assert_eq!(project, again);
    }
}
