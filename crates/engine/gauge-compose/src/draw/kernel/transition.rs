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

fn check_output_optical(
    errors: &mut Vec<KernelCompileError>,
    seq_id: &str,
    owner: &str,
    op: &gauge_model::world::OutputKernelOp,
) {
    if !op.enabled {
        return;
    }
    let effect = op.to_optical_effect();
    let kop = kernel_op(&effect.params);
    if !matches!(kop, KernelOp::Map | KernelOp::Surface) {
        return;
    }
    let code = op.code.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let stdlib_id = static_text(&effect.params, "stdlib")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let src = if let Some(c) = code {
        c.to_owned()
    } else if let Some(sid) = stdlib_id {
        if gauge_kernel::stdlib::get(sid).is_none() {
            // Non-stdlib declarative optical op kind (e.g. `color_grade`): skip DSL validation.
            return;
        }
        let resolved = match kop {
            KernelOp::Surface => three_d::surface::resolve_surface_source(&effect.params),
            _ => resolve_fx_source(&effect.params),
        };
        match resolved {
            Ok((s, _)) => s,
            Err(err) => {
                errors.push(KernelCompileError {
                    sequence: seq_id.to_owned(),
                    entity: op.id.clone(),
                    message: format!("{owner} `{}` (`kernel.fx`): {err}", op.id),
                });
                return;
            }
        }
    } else {
        return;
    };
    let compiled = match kop {
        KernelOp::Surface => three_d::surface::compile_surface_cached(&[src]),
        _ => compile_cached(&[src]),
    };
    if let Err(err) = compiled {
        errors.push(KernelCompileError {
            sequence: seq_id.to_owned(),
            entity: op.id.clone(),
            message: format!("{owner} `{}` (`kernel.fx`): {err}", op.id),
        });
    }
}

fn check_output_audio(
    errors: &mut Vec<KernelCompileError>,
    seq_id: &str,
    owner: &str,
    op: &gauge_model::world::OutputKernelOp,
) {
    if !op.enabled || op.kind.as_str() != "audio.kernel" {
        return;
    }
    let code = op.code.as_deref().unwrap_or("").trim();
    if code.is_empty() {
        errors.push(KernelCompileError {
            sequence: seq_id.to_owned(),
            entity: op.id.clone(),
            message: format!(
                "{owner} `{}` (`audio.kernel`): empty `code` expression",
                op.id
            ),
        });
        return;
    }
    if let Err(err) = CompiledProgram::compile_audio(code) {
        errors.push(KernelCompileError {
            sequence: seq_id.to_owned(),
            entity: op.id.clone(),
            message: format!("{owner} `{}` (`audio.kernel`): {err}", op.id),
        });
    }
}

/// Compile-check every inline Kernel DSL `code` inside a sequence's Layer-E `World.output`
/// (optical `map`/`surface`, `transition_code`, and `audio.kernel`).
pub(super) fn validate_output_kernels(
    sequence: &gauge_model::Sequence,
    errors: &mut Vec<KernelCompileError>,
) {
    let seq_id = sequence.id.as_str();
    if let Some(phys) = sequence.world.as_ref().and_then(|w| w.physics.as_deref()) {
        for domain in &phys.domains {
            let gauge_model::world::PhysicsDomainSpec::VisualMesh { id, props, .. } = domain else {
                continue;
            };
            let Some(shader) = props
                .as_deref()
                .and_then(|p| p.surface_shader.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            if let Some(def) = gauge_kernel::stdlib::get(shader) {
                if def.kind != gauge_kernel::stdlib::StdlibKind::Surface {
                    errors.push(KernelCompileError {
                        sequence: seq_id.to_owned(),
                        entity: id.clone(),
                        message: format!(
                            "visual_mesh `{id}` (`surface`): stdlib `{shader}` is not a 3D surface shader"
                        ),
                    });
                }
            } else if let Err(err) = three_d::surface::compile_surface_cached(&[shader.to_owned()])
            {
                errors.push(KernelCompileError {
                    sequence: seq_id.to_owned(),
                    entity: id.clone(),
                    message: format!("visual_mesh `{id}` (`surface`): {err}"),
                });
            }
        }
    }
    let Some(graph) = sequence.world.as_ref().and_then(|w| w.output.as_deref()) else {
        return;
    };

    for op in &graph.optical_ops {
        check_output_optical(errors, seq_id, "output optical_op", op);
    }
    for op in &graph.audio_ops {
        check_output_audio(errors, seq_id, "output audio_op", op);
    }
    for cut in &graph.cuts {
        let cut_opt = format!("output cut `{}` optical_op", cut.id);
        for op in &cut.optical_ops {
            check_output_optical(errors, seq_id, &cut_opt, op);
        }
        let cut_aud = format!("output cut `{}` audio_op", cut.id);
        for op in &cut.audio_ops {
            check_output_audio(errors, seq_id, &cut_aud, op);
        }
        if let Some(code) = cut
            .transition_code
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Err(err) = compile_transition_cached(code.to_owned()) {
                errors.push(KernelCompileError {
                    sequence: seq_id.to_owned(),
                    entity: cut.id.clone(),
                    message: format!("output cut `{}` (`kernel.transition`): {err}", cut.id),
                });
            }
        } else if let Some(tr_id) = cut
            .transition
            .as_deref()
            .map(str::trim)
            .filter(|s| s.starts_with("transition."))
        {
            match gauge_kernel::stdlib::get(tr_id) {
                Some(def) if def.kind == gauge_kernel::stdlib::StdlibKind::Transition => {
                    if let Err(err) = compile_transition_cached(def.code.to_owned()) {
                        errors.push(KernelCompileError {
                            sequence: seq_id.to_owned(),
                            entity: cut.id.clone(),
                            message: format!(
                                "output cut `{}` (`kernel.transition`): {err}",
                                cut.id
                            ),
                        });
                    }
                }
                _ => {
                    errors.push(KernelCompileError {
                        sequence: seq_id.to_owned(),
                        entity: cut.id.clone(),
                        message: format!(
                            "output cut `{}` (`kernel.transition`): unknown transition stdlib `{tr_id}`",
                            cut.id
                        ),
                    });
                }
            }
        }
    }
    for ov in &graph.overlays {
        let ov_lbl = format!("output overlay `{}` effect", ov.id);
        for op in &ov.effects {
            check_output_optical(errors, seq_id, &ov_lbl, op);
        }
    }
}
