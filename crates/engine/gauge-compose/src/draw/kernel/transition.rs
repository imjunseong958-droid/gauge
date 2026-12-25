//! A `kernel.transition`: the program that mixes two pictures, and the third picture it may
//! read beside them.

use super::*;

/// Resolve the DSL source string and optional stdlib definition for `kernel.transition`.
fn resolve_transition_source(
    params: &Params,
) -> std::result::Result<(String, Option<&'static StdlibKernel>), String> {
    let code = static_text(params, "code").unwrap_or("").trim();
    if !code.is_empty() {
        return Ok((code.to_owned(), None));
    }
    let stdlib_id = static_text(params, "stdlib")
        .unwrap_or("transition.dissolve")
        .trim();
    let id = if stdlib_id.is_empty() {
        "transition.dissolve"
    } else {
        stdlib_id
    };
    let def = stdlib::get(id).ok_or_else(|| {
        format!("unknown transition kernel stdlib `{id}` (try e.g. `transition.radial_wave`, `transition.luma_wipe`)")
    })?;
    if def.kind != stdlib::StdlibKind::Transition {
        return Err(format!(
            "stdlib `{id}` is not a transition kernel (use `transition.*` with `kernel.transition@1`)"
        ));
    }
    Ok((def.code.to_owned(), Some(def)))
}

/// Compile (or fetch from cache) a transition's source: `sample(aux, uv)` in it reads a third
/// picture, not `b`.
pub(in crate::draw) fn compile_transition_cached(
    source: String,
) -> std::result::Result<Arc<CompiledProgram>, String> {
    compile_cached_as((KernelDomain::Image, true), &[source])
}

/// A transition's program, and the stdlib kernel it is where it names one.
pub(in crate::draw) fn transition_program(
    params: &Params,
) -> std::result::Result<(Arc<CompiledProgram>, Option<&'static StdlibKernel>), String> {
    let (src, def) = resolve_transition_source(params)?;
    Ok((compile_transition_cached(src)?, def))
}

/// The track a transition reads as its third picture: the one its `aux` names, where its
/// program samples `aux` at all.
pub(in crate::draw) fn transition_track(params: &Params) -> Option<&str> {
    let id = aux_track(params)?;
    let (program, _) = transition_program(params).ok()?;
    program.inputs().contains(InputMask::THIRD).then_some(id)
}

/// What a transition's program is run with at progress `u` (`0..1`).
fn transition_uniforms(
    params: &Params,
    def: Option<&'static StdlibKernel>,
    u: f32,
    at: Time,
    (audio, onset): ([f32; 4], f32),
) -> ProgramUniforms {
    ProgramUniforms {
        time: at.seconds() as f32,
        progress: u,
        onset,
        mix: 1.0,
        audio,
        stages: vec![eval_stage_params(params, def, at)],
    }
}

/// The third picture of a transition whose pictures are `b` and the track's `third`: a
/// transition that names no track reads `b` there, as `aux` read it before one could be named.
fn third_of<'a, P>(params: &Params, b: &'a P, third: Option<&'a P>) -> Option<&'a P> {
    match aux_track(params) {
        Some(_) => third,
        None => Some(b),
    }
}

/// Evaluate a `kernel.transition` on CPU mixing `a` and `b` at progress `u` (`0..1`), `third`
/// being the picture of the track its `aux` names.
pub(in crate::draw) fn run_transition_cpu(
    params: &Params,
    (a, b, third): (&Image, &Image, Option<&Image>),
    u: f32,
    at: Time,
    audio: ([f32; 4], f32),
) -> Option<Image> {
    let (program, def) = transition_program(params).ok()?;
    let uniforms = transition_uniforms(params, def, u, at, audio);
    let mut out = a.clone();
    run_program_cpu(
        &mut out,
        &program,
        &uniforms,
        (Some(b), third_of(params, b, third)),
        (None, None, None, None),
    );
    Some(out)
}

/// Execute a `kernel.transition` on GPU mixing `a` (`src`) and `b` (`aux`) at progress `u`,
/// `third` being the picture of the track its `aux` names.
pub(in crate::draw) fn run_transition_gpu(
    frame: &mut GpuFrame<'static>,
    params: &Params,
    (a, b, third): (&GpuPicture, &GpuPicture, Option<&GpuPicture>),
    u: f32,
    at: Time,
    audio: ([f32; 4], f32),
) -> Option<GpuPicture> {
    let (program, def) = transition_program(params).ok()?;
    let uniforms = transition_uniforms(params, def, u, at, audio);
    run_program_gpu(
        frame,
        a,
        &program,
        &uniforms,
        (Some(b), third_of(params, b, third)),
        (None, None, None, None),
    )
}
