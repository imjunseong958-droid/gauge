//! Programmable unified kernel runtime (`kernel.fx` and `kernel.transition`) inside `kerf-compose`.
//!
//! Connects [`kerf_kernel::program::CompiledProgram`] and [`kerf_kernel::stdlib`] to both the
//! CPU compositor (`rayon` row-parallel `f32`) and GPU compositor (`wgpu` compute shaders via
//! 4-binding [`kerf_gpu::kernel_layout`] and 8-binding [`kerf_gpu::aov_kernel_layout`]).
//!
//! Supports the unified 7-operator basis of `kernel.fx@1`:
//! - `op="map"` (default): E-Graph-fused pure Kernel DSL (`code` / `stdlib`), composing adjacent
//!   stages as an operator monoid via [`CompiledProgram::compose`].
//! - `op="blur"`: multiscale variance-matched Dual Kawase pyramid blur.
//! - `op="unsharp"`: Dual Kawase pyramid unsharp mask with threshold gating.
//! - `op="bloom"`: multiscale HDR anamorphic optical bloom (`BloomSpec`).
//! - `op="bokeh"`: SVD low-rank polygonal aperture bokeh convolution (`LowRankPsf`).
//! - `op="sdf_outline"`: Jump-Flooding signed-distance alpha outline.
//! - `op="surface"`: E-Graph-fused 3D manifold Surface shader (`KernelDomain::Surface`, with lazy
//!   DEC cotangent mean curvature) evaluated per-vertex on `gen=mesh@1` clips.

use super::*;
use kerf_draw::effect::{EffectRun, Files, PictureEffect};
use kerf_gpu::{wgpu, Frame as GpuFrame, Gpu, Picture as GpuPicture};
use kerf_kernel::program::{
    CompiledProgram, CpuScratch, EvalContext, ImageView, InputMask, KernelDomain, ProgramUniforms,
    StageParams, MAX_COMPOSED_STAGES,
};
use kerf_kernel::stdlib::{self, StdlibKernel};
use kerf_raster::pyramid::{self, BloomSpec, LowRankPsf};
use std::sync::{Mutex, OnceLock, PoisonError};

/// Catalog id of the programmable clip/camera kernel effect.
pub(crate) const KERNEL_FX: &str = "kernel.fx";
/// Catalog id of the programmable binary transition.
pub(crate) const KERNEL_TRANSITION: &str = "kernel.transition";

/// 4-plane CPU camera AOV bundle: `(depth, normal, velocity, ids)`.
pub(super) type CpuAovs<'a> = (
    Option<&'a Image>,
    Option<&'a Image>,
    Option<&'a Image>,
    Option<&'a Image>,
);

/// 4-plane GPU camera AOV bundle: `(depth, normal, velocity, ids)`.
pub(super) type GpuAovs<'a> = (
    Option<&'a GpuPicture>,
    Option<&'a GpuPicture>,
    Option<&'a GpuPicture>,
    Option<&'a GpuPicture>,
);

/// The 8 operators of `kernel.fx@1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KernelOp {
    Map,
    Blur,
    Unsharp,
    Bloom,
    Bokeh,
    SdfOutline,
    Surface,
    Lut,
}

/// Read the `op` parameter of `kernel.fx@1`, defaulting to [`KernelOp::Map`].
pub(super) fn kernel_op(params: &Params) -> KernelOp {
    match params.get("op") {
        Some(Param::Static(Value::Enum(s) | Value::Text(s))) => match s.as_str() {
            "blur" => KernelOp::Blur,
            "unsharp" => KernelOp::Unsharp,
            "bloom" => KernelOp::Bloom,
            "bokeh" => KernelOp::Bokeh,
            "sdf_outline" => KernelOp::SdfOutline,
            "surface" => KernelOp::Surface,
            "lut" => KernelOp::Lut,
            _ => KernelOp::Map,
        },
        _ => KernelOp::Map,
    }
}

/// True when `effects` contains at least one enabled effect that runs post-raster in 2D (i.e. not
/// a 3D manifold `kernel.fx@1 op=surface` shader).
pub(super) fn has_non_surface_effects(effects: &[Effect]) -> bool {
    effects.iter().any(|fx| {
        fx.enabled && !(fx.fx.as_str() == KERNEL_FX && kernel_op(&fx.params) == KernelOp::Surface)
    })
}

/// Whether `effect` leaves its picture untouched at clip time `at`.
///
/// A `kernel.fx` effect is untouched only when `mix <= 0.0`, when it is a default no-op
/// `op=map` / `op=surface` with empty `code` and empty `stdlib`, or when `op=lut` has no `file`.
pub(crate) fn leaves_alone(effect: &Effect, at: Time) -> bool {
    if effect.fx.as_str() != KERNEL_FX {
        return false;
    }
    if eval_mix(&effect.params, at) <= 0.0 {
        return true;
    }
    match kernel_op(&effect.params) {
        KernelOp::Map | KernelOp::Surface => {
            let code = static_text(&effect.params, "code").unwrap_or("").trim();
            let stdlib = static_text(&effect.params, "stdlib").unwrap_or("").trim();
            code.is_empty() && stdlib.is_empty()
        }
        KernelOp::Lut => static_text(&effect.params, "file")
            .unwrap_or("")
            .trim()
            .is_empty(),
        _ => false,
    }
}

/// Static `PictureEffect` implementation registered in [`crate::domains::effect`].
pub(crate) struct KernelEffect;

pub(crate) static KERNEL_EFFECT: KernelEffect = KernelEffect;

impl PictureEffect for KernelEffect {
    fn id(&self) -> &'static str {
        KERNEL_FX
    }

    fn prepare(&self, effect: &Effect, _files: &mut Files) -> std::result::Result<(), String> {
        match kernel_op(&effect.params) {
            KernelOp::Map => {
                let (src, _) = resolve_fx_source(&effect.params)?;
                compile_cached(&[src])?;
            }
            KernelOp::Surface => {
                let (src, _) = three_d::surface::resolve_surface_source(&effect.params)?;
                three_d::surface::compile_surface_cached(&[src])?;
            }
            KernelOp::Lut => {
                let file = static_text(&effect.params, "file").unwrap_or("").trim();
                if !file.is_empty() {
                    load_lut_cached(file)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn apply(&self, picture: &mut Image, effect: &Effect, run: &EffectRun<'_>) {
        if leaves_alone(effect, run.at) {
            return;
        }
        let op = kernel_op(&effect.params);
        if op == KernelOp::Surface {
            // Surface shaders execute natively on the 3D mesh manifold in `three_d::surface`.
            return;
        }
        if op != KernelOp::Map {
            run_non_map_op_cpu(picture, effect, op, run.at, run.per_source);
            return;
        }
        let Ok((src, stdlib_def)) = resolve_fx_source(&effect.params) else {
            return;
        };
        let Ok(program) = compile_cached(&[src]) else {
            return;
        };
        let stage = eval_stage_params(&effect.params, stdlib_def, run.at);
        let mix = eval_mix(&effect.params, run.at);
        let uniforms = ProgramUniforms {
            time: run.at.seconds() as f32,
            progress: 0.0,
            onset: 0.0,
            mix,
            audio: [0.0; 4],
            stages: vec![stage],
        };
        run_program_cpu(picture, &program, &uniforms, None, (None, None, None, None));
    }
}

/// Resolve the DSL source string and optional stdlib definition for `kernel.fx`.
pub(super) fn resolve_fx_source(
    params: &Params,
) -> std::result::Result<(String, Option<&'static StdlibKernel>), String> {
    let code = static_text(params, "code").unwrap_or("").trim();
    if !code.is_empty() {
        return Ok((code.to_owned(), None));
    }
    let stdlib_id = static_text(params, "stdlib").unwrap_or("").trim();
    if !stdlib_id.is_empty() {
        let def = stdlib::get(stdlib_id).ok_or_else(|| {
            format!("unknown kernel stdlib `{stdlib_id}` (try e.g. `optics.depth_fog`, `optics.chromatic`, `grade.filmic`)")
        })?;
        if !matches!(
            def.kind,
            stdlib::StdlibKind::Optics | stdlib::StdlibKind::Effect
        ) {
            return Err(format!(
                "stdlib `{stdlib_id}` is not a 2D `kernel.fx op=map` kernel (use `op=surface` for `surface.*` or `kernel.transition@1` for `transition.*`)"
            ));
        }
        return Ok((def.code.to_owned(), Some(def)));
    }
    Ok(("color".to_owned(), None))
}

/// Resolve the DSL source string and optional stdlib definition for `kernel.transition`.
pub(super) fn resolve_transition_source(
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

pub(super) fn static_text_param<'a>(params: &'a Params, name: &str) -> Option<&'a str> {
    static_text(params, name)
}

fn static_text<'a>(params: &'a Params, name: &str) -> Option<&'a str> {
    match params.get(name)? {
        Param::Static(Value::Text(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn eval_number(params: &Params, name: &str, default: f32, at: Time) -> f32 {
    match params.get(name) {
        Some(param) => match param.value_at(at) {
            Value::Number(v) => v as f32,
            _ => default,
        },
        None => default,
    }
}

fn eval_color_linear(params: &Params, name: &str, default: [f32; 4], at: Time) -> [f32; 4] {
    match params.get(name) {
        Some(param) => match param.value_at(at) {
            Value::Color(c) => [
                kerf_color::srgb_to_linear(f32::from(c.r) / 255.0),
                kerf_color::srgb_to_linear(f32::from(c.g) / 255.0),
                kerf_color::srgb_to_linear(f32::from(c.b) / 255.0),
                f32::from(c.a) / 255.0,
            ],
            _ => default,
        },
        None => default,
    }
}

pub(super) fn eval_mix(params: &Params, at: Time) -> f32 {
    eval_number(params, "mix", 1.0, at).clamp(0.0, 1.0)
}

pub(super) fn eval_stage_params(
    params: &Params,
    stdlib_def: Option<&StdlibKernel>,
    at: Time,
) -> StageParams {
    const NAMES: [&str; 8] = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"];
    let defaults = stdlib_def.map_or([0.0; 8], |d| d.defaults);
    let p = std::array::from_fn(|i| eval_number(params, NAMES[i], defaults[i], at));
    let c0 = eval_color_linear(params, "c0", [1.0, 1.0, 1.0, 1.0], at);
    let c1 = eval_color_linear(params, "c1", [0.0, 0.0, 0.0, 1.0], at);
    StageParams { p, c0, c1 }
}

/// How many chains of one domain are kept compiled: past it, that domain's are all let go.
const MAX_COMPILED_CACHE: usize = 256;

/// Compile (or fetch from cache) a single or fused multi-stage [`CompiledProgram`] of `domain`:
/// the one place a chain of kernel sources is kept compiled, whatever it is drawn over.
pub(super) fn compile_cached_in(
    domain: KernelDomain,
    sources: &[String],
) -> std::result::Result<Arc<CompiledProgram>, String> {
    type Chains = HashMap<Vec<String>, Arc<CompiledProgram>>;
    static CACHE: OnceLock<Mutex<HashMap<KernelDomain, Chains>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.get(&domain).and_then(|chains| chains.get(sources)) {
            return Ok(Arc::clone(hit));
        }
    }
    let refs: Vec<&str> = sources.iter().map(String::as_str).collect();
    let compiled =
        Arc::new(CompiledProgram::compose_in_domain(domain, &refs).map_err(|e| e.to_string())?);
    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    let chains = guard.entry(domain).or_default();
    if chains.len() >= MAX_COMPILED_CACHE {
        chains.clear();
    }
    chains.insert(sources.to_vec(), Arc::clone(&compiled));
    Ok(compiled)
}

/// Compile (or fetch from cache) a single or fused multi-stage image [`CompiledProgram`].
pub(super) fn compile_cached(
    sources: &[String],
) -> std::result::Result<Arc<CompiledProgram>, String> {
    compile_cached_in(KernelDomain::Image, sources)
}

/// Union of [`InputMask`] flags required by a clip's `kernel.fx` (`op=map`) effects.
pub(super) fn required_inputs(effects: &[Effect]) -> InputMask {
    let mut mask = InputMask::EMPTY;
    for effect in effects {
        if !effect.enabled || effect.fx.as_str() != KERNEL_FX {
            continue;
        }
        if kernel_op(&effect.params) != KernelOp::Map {
            continue;
        }
        if let Ok((src, _)) = resolve_fx_source(&effect.params)
            && let Ok(prog) = compile_cached(&[src])
        {
            mask = mask.union(prog.inputs());
        }
    }
    mask
}

/// Read the optional `aux` video track parameter of `kernel.fx@1`.
pub(super) fn aux_track(params: &Params) -> Option<&str> {
    static_text(params, "aux")
        .map(str::trim)
        .filter(|id| !id.is_empty())
}

/// Prepare maximal fused batches of consecutive `kernel.fx` (`op=map`) effects.
///
/// Adjacent stages with `mix == 1.0`, matching `aux` track bindings, and where stages `1..K` are
/// pointwise in `color` are composed into one [`CompiledProgram`] via [`CompiledProgram::compose`],
/// eliminating intermediate passes and enabling cross-stage E-Graph color-gauge cancellation.
pub(super) struct FusedKernelBatch {
    pub(super) program: Arc<CompiledProgram>,
    pub(super) uniforms: ProgramUniforms,
    pub(super) aux: Option<String>,
}

pub(super) fn fuse_kernel_run(
    effects: &[Effect],
    at: Time,
    audio: [f32; 4],
    onset: f32,
) -> Option<Vec<FusedKernelBatch>> {
    let mut batches = Vec::new();
    let mut i = 0;
    while i < effects.len() {
        let (src0, std0) = resolve_fx_source(&effects[i].params).ok()?;
        let mut program = compile_cached(std::slice::from_ref(&src0)).ok()?;
        let mix0 = eval_mix(&effects[i].params, at);
        let aux0 = aux_track(&effects[i].params);
        let stage0 = eval_stage_params(&effects[i].params, std0, at);

        let mut sources = vec![src0];
        let mut stages = vec![stage0];
        let mut j = i + 1;

        // Only fuse subsequent stages when stage 0 has full mix (1.0), the `aux` track binding
        // matches, and each next stage is pointwise in `color` and also has mix == 1.0.
        // Speculatively compile before extending so hitting an IR/loop cap flushes the valid
        // prefix instead of failing the whole run.
        if (mix0 - 1.0).abs() <= 1e-6 {
            while j < effects.len() && sources.len() < MAX_COMPOSED_STAGES {
                if aux_track(&effects[j].params) != aux0 {
                    break;
                }
                let mix_j = eval_mix(&effects[j].params, at);
                if (mix_j - 1.0).abs() > 1e-6 {
                    break;
                }
                let (src_j, std_j) = resolve_fx_source(&effects[j].params).ok()?;
                let prog_j = compile_cached(std::slice::from_ref(&src_j)).ok()?;
                if !prog_j.inputs().is_pointwise_in_color() {
                    break;
                }
                sources.push(src_j);
                match compile_cached(&sources) {
                    Ok(composed) => {
                        program = composed;
                        stages.push(eval_stage_params(&effects[j].params, std_j, at));
                        j += 1;
                    }
                    Err(_) => {
                        sources.pop();
                        break;
                    }
                }
            }
        }

        batches.push(FusedKernelBatch {
            program,
            uniforms: ProgramUniforms {
                time: at.seconds() as f32,
                progress: 0.0,
                onset,
                mix: if sources.len() == 1 { mix0 } else { 1.0 },
                audio,
                stages,
            },
            aux: aux0.map(str::to_owned),
        });
        i = j;
    }
    Some(batches)
}

/// Evaluate a [`CompiledProgram`] on CPU over `picture` in parallel rows, optionally reading
/// secondary `aux` and 3D AOV planes (`depth`, `normal`, `velocity`, `ids`).
pub(super) fn run_program_cpu(
    picture: &mut Image,
    program: &CompiledProgram,
    uniforms: &ProgramUniforms,
    aux: Option<&Image>,
    aovs: CpuAovs<'_>,
) {
    let (w, h) = (picture.w, picture.h);
    if w == 0 || h == 0 {
        return;
    }
    let packed = uniforms.pack();
    let row_len = w * 4;
    if program.inputs().is_pointwise_in_color() {
        let ctx = EvalContext {
            color: ImageView::new(&[], w, h),
            aux: aux.map(|img| ImageView::new(&img.px, img.w, img.h)),
            depth: aovs.0.map(|img| ImageView::new(&img.px, img.w, img.h)),
            normal: aovs.1.map(|img| ImageView::new(&img.px, img.w, img.h)),
            velocity: aovs.2.map(|img| ImageView::new(&img.px, img.w, img.h)),
            ids: aovs.3.map(|img| ImageView::new(&img.px, img.w, img.h)),
            uniforms,
        };
        picture
            .px
            .par_chunks_mut(row_len)
            .enumerate()
            .for_each_init(CpuScratch::new, |scratch, (y, row)| {
                for x in 0..w {
                    let base = x * 4;
                    let src_px = [row[base], row[base + 1], row[base + 2], row[base + 3]];
                    let px =
                        program.eval_pixel_in_place_scratch(src_px, &ctx, &packed, x, y, scratch);
                    row[base..base + 4].copy_from_slice(&px);
                }
            });
        return;
    }
    let src_px = picture.px.clone();
    let ctx = EvalContext {
        color: ImageView::new(&src_px, w, h),
        aux: aux.map(|img| ImageView::new(&img.px, img.w, img.h)),
        depth: aovs.0.map(|img| ImageView::new(&img.px, img.w, img.h)),
        normal: aovs.1.map(|img| ImageView::new(&img.px, img.w, img.h)),
        velocity: aovs.2.map(|img| ImageView::new(&img.px, img.w, img.h)),
        ids: aovs.3.map(|img| ImageView::new(&img.px, img.w, img.h)),
        uniforms,
    };
    picture
        .px
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each_init(CpuScratch::new, |scratch, (y, row)| {
            for x in 0..w {
                let px = program.eval_pixel_scratch(&ctx, &packed, x, y, scratch);
                let base = x * 4;
                row[base..base + 4].copy_from_slice(&px);
            }
        });
}

/// Evaluate a `kernel.transition` on CPU mixing `a` and `b` at progress `u` (`0..1`).
pub(super) fn run_transition_cpu(
    params: &Params,
    a: &Image,
    b: &Image,
    u: f32,
    at: Time,
    (audio, onset): ([f32; 4], f32),
) -> Option<Image> {
    let (src, stdlib_def) = resolve_transition_source(params).ok()?;
    let program = compile_cached(&[src]).ok()?;
    let stage = eval_stage_params(params, stdlib_def, at);
    let uniforms = ProgramUniforms {
        time: at.seconds() as f32,
        progress: u,
        onset,
        mix: 1.0,
        audio,
        stages: vec![stage],
    };
    let mut out = a.clone();
    run_program_cpu(
        &mut out,
        &program,
        &uniforms,
        Some(b),
        (None, None, None, None),
    );
    Some(out)
}

/// Execute a mixed list of `kernel.fx` effects (any combination of `op=map` and non-`map` ops)
/// on CPU, fusing contiguous `op=map` runs via [`fuse_kernel_run`].
#[expect(
    clippy::too_many_arguments,
    reason = "CPU kernel runner takes picture, effects, time, scale, audio, onset, AOVs, and aux-track resolver"
)]
pub(super) fn run_effects_cpu(
    picture: &mut Image,
    effects: &[Effect],
    time: Time,
    scale: f64,
    audio: [f32; 4],
    onset: f32,
    aovs: CpuAovs<'_>,
    mut resolve_aux: impl FnMut(&str) -> Option<Image>,
) {
    let mut index = 0usize;
    while index < effects.len() {
        let effect = &effects[index];
        if leaves_alone(effect, time) {
            index += 1;
            continue;
        }
        let op = kernel_op(&effect.params);
        if op == KernelOp::Surface {
            index += 1;
            continue;
        }
        if op == KernelOp::Map {
            let mut run = Vec::new();
            let mut end = index;
            while end < effects.len() {
                if leaves_alone(&effects[end], time) {
                    end += 1;
                    continue;
                }
                let next_op = kernel_op(&effects[end].params);
                if next_op == KernelOp::Surface {
                    end += 1;
                    continue;
                }
                if next_op != KernelOp::Map {
                    break;
                }
                run.push(effects[end].clone());
                end += 1;
            }
            if !run.is_empty()
                && let Some(batches) = fuse_kernel_run(&run, time, audio, onset)
            {
                for batch in &batches {
                    let aux_img = if batch.program.inputs().contains(InputMask::AUX) {
                        batch.aux.as_deref().and_then(&mut resolve_aux)
                    } else {
                        None
                    };
                    run_program_cpu(
                        picture,
                        &batch.program,
                        &batch.uniforms,
                        aux_img.as_ref(),
                        aovs,
                    );
                }
            }
            index = end;
        } else {
            run_non_map_op_cpu(picture, effect, op, time, scale);
            index += 1;
        }
    }
}

// ------------------------------------------------------------------------- Non-map kernel ops (CPU + GPU)

const UNSHARP_COMBINE_CODE: &str = r#"
let b = sample(aux, uv);
let d = color.xyz - b.xyz;
let mag = max(abs(d.x), max(abs(d.y), abs(d.z)));
let gate = step(p2, mag) * step(1e-5, color.w);
vec4(max(color.xyz + d * (p0 * gate), vec3(0.0)), color.w)
"#;

fn unsharp_program() -> Option<Arc<CompiledProgram>> {
    compile_cached(&[UNSHARP_COMBINE_CODE.to_owned()]).ok()
}

fn bloom_spec(params: &Params, at: Time, scale: f64) -> BloomSpec {
    let c0 = eval_color_linear(params, "c0", [1.0, 1.0, 1.0, 1.0], at);
    BloomSpec {
        threshold: eval_number(params, "p0", 1.0, at).max(0.0),
        knee: eval_number(params, "p1", 0.5, at).max(0.0),
        intensity: eval_number(params, "p2", 0.5, at).max(0.0),
        radius: eval_number(params, "p3", 24.0, at).max(0.0) * scale as f32,
        scatter: eval_number(params, "p5", 0.65, at).clamp(0.0, 0.95),
        anamorphic: eval_number(params, "p4", 0.0, at).clamp(0.0, 1.0),
        tint: [c0[0], c0[1], c0[2]],
    }
}

fn blend_mix_cpu(dst: &mut Image, wet: &Image, mix: f32) {
    if (mix - 1.0).abs() <= 1e-6 {
        dst.px.copy_from_slice(&wet.px);
        return;
    }
    if mix <= 0.0 {
        return;
    }
    dst.px
        .par_chunks_mut(4)
        .zip(wet.px.par_chunks(4))
        .for_each(|(d, w)| {
            for k in 0..4 {
                d[k] += (w[k] - d[k]) * mix;
            }
        });
}

fn blend_mix_gpu(
    frame: &mut GpuFrame<'static>,
    orig: GpuPicture,
    wet: GpuPicture,
    mix: f32,
) -> GpuPicture {
    if (mix - 1.0).abs() <= 1e-6 {
        frame.release(orig);
        return wet;
    }
    if mix <= 0.0 {
        frame.release(wet);
        return orig;
    }
    let out = frame.between(orig, &wet, mix);
    frame.release(wet);
    out
}

/// Execute a non-`map` `kernel.fx` operator (`blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`) on CPU.
pub(super) fn run_non_map_op_cpu(
    picture: &mut Image,
    effect: &Effect,
    op: KernelOp,
    at: Time,
    scale: f64,
) {
    if picture.w == 0 || picture.h == 0 {
        return;
    }
    let params = &effect.params;
    let mix = eval_mix(params, at);
    if mix <= 0.0 {
        return;
    }
    match op {
        KernelOp::Map | KernelOp::Surface => {}
        KernelOp::Blur => {
            let sigma = eval_number(params, "p0", 0.0, at).max(0.0) * scale as f32;
            let repeat_edge = eval_number(params, "p1", 1.0, at) >= 0.5;
            if sigma <= 0.25 {
                return;
            }
            let blurred = pyramid::dual_kawase_blur(picture, sigma, repeat_edge);
            blend_mix_cpu(picture, &blurred, mix);
        }
        KernelOp::Unsharp => {
            let amount = eval_number(params, "p0", 1.0, at);
            let sigma = eval_number(params, "p1", 1.5, at).max(0.5) * scale as f32;
            let threshold = eval_number(params, "p2", 0.0, at).max(0.0);
            if amount.abs() <= 1e-6 {
                return;
            }
            let Some(prog) = unsharp_program() else {
                return;
            };
            let blurred = pyramid::dual_kawase_blur(picture, sigma, true);
            let uniforms = ProgramUniforms {
                time: at.seconds() as f32,
                progress: 0.0,
                onset: 0.0,
                mix,
                audio: [0.0; 4],
                stages: vec![StageParams {
                    p: [amount, sigma, threshold, 0.0, 0.0, 0.0, 0.0, 0.0],
                    c0: [1.0; 4],
                    c1: [0.0, 0.0, 0.0, 1.0],
                }],
            };
            run_program_cpu(
                picture,
                &prog,
                &uniforms,
                Some(&blurred),
                (None, None, None, None),
            );
        }
        KernelOp::Bloom => {
            let spec = bloom_spec(params, at, scale);
            if spec.intensity <= 0.0 || spec.radius <= 0.25 {
                return;
            }
            let bloomed = pyramid::anamorphic_bloom(picture, spec);
            blend_mix_cpu(picture, &bloomed, mix);
        }
        KernelOp::Bokeh => {
            let radius = (eval_number(params, "p0", 6.0, at).max(0.0) * scale as f32).min(48.0);
            let blades = eval_number(params, "p1", 6.0, at).round().clamp(3.0, 16.0) as usize;
            let angle_rad = eval_number(params, "p2", 0.0, at).to_radians();
            let repeat_edge = eval_number(params, "p3", 1.0, at) >= 0.5;
            if radius < 0.5 {
                return;
            }
            let Some(psf) = cached_bokeh_psf(radius, blades, angle_rad) else {
                return;
            };
            let out = pyramid::convolve_low_rank_psf(picture, &psf, repeat_edge);
            blend_mix_cpu(picture, &out, mix);
        }
        KernelOp::SdfOutline => {
            let raw_w = eval_number(params, "p0", 4.0, at) * scale as f32;
            let width_px = if raw_w.is_finite() {
                raw_w.clamp(0.0, 512.0)
            } else {
                0.0
            };
            let color = eval_color_linear(params, "c0", [1.0, 1.0, 1.0, 1.0], at);
            if width_px <= 0.0 || color[3] <= 0.0 {
                return;
            }
            let crop = Rect::new(0.0, 0.0, picture.w as f64, picture.h as f64);
            let field = bevel::distance_field(picture, crop, f64::from(width_px), 1.0);
            picture
                .px
                .par_chunks_mut(4)
                .zip(field.par_iter())
                .for_each(|(px, &dist)| {
                    let out_a = if dist >= 0.0 {
                        color[3]
                    } else {
                        (width_px + 0.5 + dist).clamp(0.0, 1.0) * color[3]
                    };
                    let inv = (1.0 - px[3]).max(0.0);
                    let wet = [
                        px[0] + color[0] * out_a * inv,
                        px[1] + color[1] * out_a * inv,
                        px[2] + color[2] * out_a * inv,
                        px[3] + out_a * inv,
                    ];
                    for k in 0..4 {
                        px[k] += (wet[k] - px[k]) * mix;
                    }
                });
        }
        KernelOp::Lut => {
            let file = static_text(params, "file").unwrap_or("").trim();
            if file.is_empty() {
                return;
            }
            let Ok(loaded) = load_lut_cached(file) else {
                return;
            };
            let linear_input = eval_number(params, "p0", 0.0, at) >= 0.5;
            picture.px.par_chunks_mut(4).for_each(|px| {
                let a = px[3];
                if a <= 1e-6 {
                    return;
                }
                let inv_a = 1.0 / a;
                let mut rgb = [px[0] * inv_a, px[1] * inv_a, px[2] * inv_a];
                if !linear_input {
                    rgb = rgb.map(|v| kerf_color::linear_to_srgb(v.max(0.0)));
                }
                let mut mapped = loaded.lut.apply(rgb);
                if !linear_input {
                    mapped = mapped.map(|v| kerf_color::srgb_to_linear(v.max(0.0)));
                }
                let wet = [mapped[0] * a, mapped[1] * a, mapped[2] * a];
                for k in 0..3 {
                    px[k] += (wet[k] - px[k]) * mix;
                }
            });
        }
    }
}

/// Execute a non-`map` `kernel.fx` operator (`blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`, `lut`) on GPU.
pub(super) fn run_non_map_op_gpu(
    frame: &mut GpuFrame<'static>,
    picture: GpuPicture,
    effect: &Effect,
    op: KernelOp,
    at: Time,
    scale: f64,
) -> Option<GpuPicture> {
    let params = &effect.params;
    let mix = eval_mix(params, at);
    if mix <= 0.0 {
        return Some(picture);
    }
    match op {
        KernelOp::Map | KernelOp::Surface => Some(picture),
        KernelOp::Blur => {
            let sigma = eval_number(params, "p0", 0.0, at).max(0.0) * scale as f32;
            let repeat_edge = eval_number(params, "p1", 1.0, at) >= 0.5;
            if sigma <= 0.25 {
                return Some(picture);
            }
            if (mix - 1.0).abs() <= 1e-6 {
                frame.dual_kawase_blur(picture, sigma, repeat_edge)
            } else {
                let orig = frame.copy(&picture);
                let blurred = frame.dual_kawase_blur(picture, sigma, repeat_edge)?;
                Some(blend_mix_gpu(frame, orig, blurred, mix))
            }
        }
        KernelOp::Unsharp => {
            let amount = eval_number(params, "p0", 1.0, at);
            let sigma = eval_number(params, "p1", 1.5, at).max(0.5) * scale as f32;
            let threshold = eval_number(params, "p2", 0.0, at).max(0.0);
            if amount.abs() <= 1e-6 {
                return Some(picture);
            }
            let prog = unsharp_program()?;
            let copy = frame.copy(&picture);
            let blurred = frame.dual_kawase_blur(copy, sigma, true)?;
            let uniforms = ProgramUniforms {
                time: at.seconds() as f32,
                progress: 0.0,
                onset: 0.0,
                mix,
                audio: [0.0; 4],
                stages: vec![StageParams {
                    p: [amount, sigma, threshold, 0.0, 0.0, 0.0, 0.0, 0.0],
                    c0: [1.0; 4],
                    c1: [0.0, 0.0, 0.0, 1.0],
                }],
            };
            let out = run_program_gpu(
                frame,
                &picture,
                &prog,
                &uniforms,
                Some(&blurred),
                (None, None, None, None),
            )?;
            frame.release(blurred);
            frame.release(picture);
            Some(out)
        }
        KernelOp::Bloom => {
            let spec = bloom_spec(params, at, scale);
            if spec.intensity <= 0.0 || spec.radius <= 0.25 {
                return Some(picture);
            }
            if (mix - 1.0).abs() <= 1e-6 {
                frame.anamorphic_bloom(picture, spec)
            } else {
                let orig = frame.copy(&picture);
                let bloomed = frame.anamorphic_bloom(picture, spec)?;
                Some(blend_mix_gpu(frame, orig, bloomed, mix))
            }
        }
        KernelOp::Bokeh => {
            let radius = (eval_number(params, "p0", 6.0, at).max(0.0) * scale as f32).min(48.0);
            let blades = eval_number(params, "p1", 6.0, at).round().clamp(3.0, 16.0) as usize;
            let angle_rad = eval_number(params, "p2", 0.0, at).to_radians();
            let repeat_edge = eval_number(params, "p3", 1.0, at) >= 0.5;
            if radius < 0.5 {
                return Some(picture);
            }
            let psf = cached_bokeh_psf(radius, blades, angle_rad)?;
            if (mix - 1.0).abs() <= 1e-6 {
                frame.convolve_low_rank_psf(picture, &psf, repeat_edge)
            } else {
                let orig = frame.copy(&picture);
                let convolved = frame.convolve_low_rank_psf(picture, &psf, repeat_edge)?;
                Some(blend_mix_gpu(frame, orig, convolved, mix))
            }
        }
        KernelOp::SdfOutline => {
            let raw_w = eval_number(params, "p0", 4.0, at) * scale as f32;
            let width_px = if raw_w.is_finite() {
                raw_w.clamp(0.0, 512.0)
            } else {
                0.0
            };
            let color = eval_color_linear(params, "c0", [1.0, 1.0, 1.0, 1.0], at);
            if width_px <= 0.0 || color[3] <= 0.0 {
                return Some(picture);
            }
            run_sdf_outline_gpu(frame, picture, width_px, color, mix)
        }
        KernelOp::Lut => {
            let file = static_text(params, "file").unwrap_or("").trim();
            if file.is_empty() {
                return Some(picture);
            }
            let loaded = load_lut_cached(file).ok()?;
            let linear_input = eval_number(params, "p0", 0.0, at) >= 0.5;
            run_lut_gpu(frame, picture, &loaded, mix, linear_input)
        }
    }
}

// ------------------------------------------------------------------------- CPU Bokeh PSF

fn cached_bokeh_psf(radius: f32, blades: usize, angle_rad: f32) -> Option<Arc<LowRankPsf>> {
    type Key = (u32, usize, u32);
    static PSF_CACHE: OnceLock<Mutex<HashMap<Key, Arc<LowRankPsf>>>> = OnceLock::new();
    let key: Key = (radius.to_bits(), blades, angle_rad.to_bits());
    let cache = PSF_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.get(&key) {
            return Some(Arc::clone(hit));
        }
    }
    let (k, w, h) = pyramid::polygonal_bokeh_psf(radius, blades, angle_rad);
    let psf = Arc::new(LowRankPsf::decompose(&k, w, h, 3)?);
    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if guard.len() >= 64 {
        guard.clear();
    }
    guard.insert(key, Arc::clone(&psf));
    Some(psf)
}

// ------------------------------------------------------------------------- GPU JFA SDF Outline

const SDF_OUTLINE_WGSL: &str = r#"
struct SdfUniforms {
    params: vec4<f32>,
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SdfUniforms;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var aux: texture_2d<f32>;

fn alpha_at(dims: vec2<i32>, p: vec2<i32>) -> f32 {
    if p.x < 0 || p.y < 0 || p.x >= dims.x || p.y >= dims.y {
        return 0.0;
    }
    return textureLoad(src, p, 0).w;
}

@compute @workgroup_size(16, 16)
fn sdf_seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(src));
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    if p.x >= dims.x || p.y >= dims.y {
        return;
    }
    let here = alpha_at(dims, p);
    let at = vec2<f32>(f32(p.x) + 0.5, f32(p.y) + 0.5);
    var best = vec2<f32>(-1e6, -1e6);
    var best_d2 = dot(best - at, best - at);
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(1, 0),
        vec2<i32>(-1, 0),
        vec2<i32>(0, 1),
        vec2<i32>(0, -1),
    );
    for (var i = 0; i < 4; i = i + 1) {
        let d = offsets[i];
        let there = alpha_at(dims, p + d);
        if (here >= 0.5) == (there >= 0.5) {
            continue;
        }
        let along = (here - 0.5) / (here - there);
        let met = at + vec2<f32>(f32(d.x), f32(d.y)) * along;
        let diff = met - at;
        let d2 = dot(diff, diff);
        if d2 < best_d2 {
            best = met;
            best_d2 = d2;
        }
    }
    textureStore(dst, p, vec4<f32>(best.x, best.y, 0.0, 0.0));
}

@compute @workgroup_size(16, 16)
fn sdf_jump(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(src));
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    if p.x >= dims.x || p.y >= dims.y {
        return;
    }
    let step_px = i32(u.params.x);
    let at = vec2<f32>(f32(p.x) + 0.5, f32(p.y) + 0.5);
    var best = textureLoad(src, p, 0).xy;
    var best_d2 = dot(best - at, best - at);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let np = p + vec2<i32>(dx * step_px, dy * step_px);
            if np.x < 0 || np.y < 0 || np.x >= dims.x || np.y >= dims.y {
                continue;
            }
            let cand = textureLoad(src, np, 0).xy;
            let diff = cand - at;
            let d2 = dot(diff, diff);
            if d2 < best_d2 {
                best = cand;
                best_d2 = d2;
            }
        }
    }
    textureStore(dst, p, vec4<f32>(best.x, best.y, 0.0, 0.0));
}

@compute @workgroup_size(16, 16)
fn sdf_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(src));
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    if p.x >= dims.x || p.y >= dims.y {
        return;
    }
    let px = textureLoad(src, p, 0);
    let seed = textureLoad(aux, p, 0).xy;
    let at = vec2<f32>(f32(p.x) + 0.5, f32(p.y) + 0.5);
    let width_px = u.params.x;
    let far = u.params.y;
    let mix_amt = u.params.z;
    let raw_dist = min(length(seed - at), far);
    let dist = select(-raw_dist, raw_dist, px.w >= 0.5);
    let out_a = select(
        clamp(width_px + 0.5 + dist, 0.0, 1.0) * u.color.w,
        u.color.w,
        dist >= 0.0,
    );
    let inv = max(1.0 - px.w, 0.0);
    let wet = vec4<f32>(
        px.x + u.color.x * out_a * inv,
        px.y + u.color.y * out_a * inv,
        px.z + u.color.z * out_a * inv,
        px.w + out_a * inv,
    );
    textureStore(dst, p, mix(px, wet, mix_amt));
}
"#;

struct SdfOutlinePipelines {
    layout: Arc<wgpu::BindGroupLayout>,
    seed: Arc<wgpu::ComputePipeline>,
    jump: Arc<wgpu::ComputePipeline>,
    composite: Arc<wgpu::ComputePipeline>,
}

fn sdf_outline_pipelines(gpu: &Gpu) -> Option<Arc<SdfOutlinePipelines>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<SdfOutlinePipelines>>>> = OnceLock::new();
    let device_key = std::ptr::from_ref(gpu) as usize;
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.get(&device_key) {
            return Some(Arc::clone(hit));
        }
    }
    let built = gpu
        .build(|device| {
            let layout = kerf_gpu::kernel_layout(device);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("kerf-sdf-outline"),
                source: wgpu::ShaderSource::Wgsl(SDF_OUTLINE_WGSL.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("kerf-sdf-outline"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let make = |entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            (
                layout,
                make("sdf_seed"),
                make("sdf_jump"),
                make("sdf_composite"),
            )
        })
        .ok()?;
    let entry = Arc::new(SdfOutlinePipelines {
        layout: Arc::new(built.0),
        seed: Arc::new(built.1),
        jump: Arc::new(built.2),
        composite: Arc::new(built.3),
    });
    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    guard.insert(device_key, Arc::clone(&entry));
    Some(entry)
}

fn pack_sdf_uniforms(params: [f32; 4], color: [f32; 4]) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    for (i, v) in params.iter().chain(color.iter()).enumerate() {
        bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
    }
    bytes
}

fn run_sdf_outline_gpu(
    frame: &mut GpuFrame<'static>,
    picture: GpuPicture,
    width_px: f32,
    color: [f32; 4],
    mix: f32,
) -> Option<GpuPicture> {
    let pipes = sdf_outline_pipelines(frame.gpu())?;
    let (w, h) = (picture.w, picture.h);
    let groups = (w.div_ceil(16), h.div_ceil(16));
    let first = bevel::first_jump(f64::from(width_px));
    let far = bevel::reach(first);

    let mut cur = frame.take(w, h);
    let seed_u = pack_sdf_uniforms([0.0; 4], color);
    frame.dispatch(
        &pipes.seed,
        &pipes.layout,
        &seed_u,
        (&picture.view, &cur.view, None),
        groups,
    );
    for jump in bevel::jumps(first) {
        let next = frame.take(w, h);
        let jump_u = pack_sdf_uniforms([jump as f32, 0.0, 0.0, 0.0], color);
        frame.dispatch(
            &pipes.jump,
            &pipes.layout,
            &jump_u,
            (&cur.view, &next.view, None),
            groups,
        );
        frame.release(cur);
        cur = next;
    }
    let dst = frame.take(w, h);
    let comp_u = pack_sdf_uniforms([width_px, far, mix, 0.0], color);
    frame.dispatch(
        &pipes.composite,
        &pipes.layout,
        &comp_u,
        (&picture.view, &dst.view, Some(&cur.view)),
        groups,
    );
    frame.release(cur);
    frame.release(picture);
    Some(dst)
}

// ------------------------------------------------------------------------- 3D LUT (.cube / .3dl)

struct LoadedLut {
    cache_key: String,
    lut: kerf_color::lut::Lut,
    gpu_size: u32,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    packed_2d: Image,
}

fn load_lut_cached(path: &str) -> std::result::Result<Arc<LoadedLut>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("could not read LUT `{path}`: {e}"))?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0u128, |d| d.as_nanos());
    let len = meta.len();
    type Key = (String, u128, u64);
    static CACHE: OnceLock<Mutex<HashMap<Key, Arc<LoadedLut>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (path.to_owned(), mtime_ns, len);
    {
        let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.get(&key) {
            return Ok(Arc::clone(hit));
        }
    }
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("could not read LUT `{path}`: {e}"))?;
    let format = kerf_color::lut::LutFormat::from_path(path);
    let lut = kerf_color::lut::Lut::parse(&text, format)
        .map_err(|e| format!("invalid LUT `{path}`: {e}"))?;
    // Pack into a 2D rgba32float atlas of (N*N, N) so it fits within wgpu's 8192 max 2D size
    // and binds directly on kerf_gpu::kernel_layout's `aux` binding (binding 3).
    const MAX_GPU_LUT_SIZE: usize = 65;
    let (domain_min, domain_max) = lut.input_domain();
    let target_size = lut
        .cube
        .as_ref()
        .map_or(33, |c| c.size.clamp(2, MAX_GPU_LUT_SIZE));
    let cube = lut.baked_cube_in_domain(target_size, domain_min, domain_max)?;
    let n = cube.size;
    let mut packed_2d = Image::new(n * n, n);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let rgb = cube.at(r, g, b);
                let x = b * n + r;
                let idx = (g * (n * n) + x) * 4;
                packed_2d.px[idx] = rgb[0];
                packed_2d.px[idx + 1] = rgb[1];
                packed_2d.px[idx + 2] = rgb[2];
                packed_2d.px[idx + 3] = 1.0;
            }
        }
    }
    let loaded = Arc::new(LoadedLut {
        cache_key: format!("lut3d|{path}|{mtime_ns}|{len}|{n}"),
        lut,
        gpu_size: n as u32,
        domain_min,
        domain_max,
        packed_2d,
    });
    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if guard.len() >= 64 {
        guard.clear();
    }
    guard.insert(key, Arc::clone(&loaded));
    Ok(loaded)
}

const LUT_3D_WGSL: &str = r#"
struct LutUniforms {
    params: vec4<f32>,     // (size, mix, linear_flag, 0)
    domain_min: vec4<f32>, // (r_min, g_min, b_min, 0)
    domain_max: vec4<f32>, // (r_max, g_max, b_max, 0)
};

@group(0) @binding(0) var<uniform> u: LutUniforms;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var lut_tex: texture_2d<f32>;

fn lin_to_srgb_c(c: f32) -> f32 {
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn srgb_to_lin_c(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn lut_at(r: i32, g: i32, b: i32, n: i32) -> vec3<f32> {
    return textureLoad(lut_tex, vec2<i32>(b * n + r, g), 0).xyz;
}

fn eval_tetrahedral(rgb: vec3<f32>, n: i32) -> vec3<f32> {
    let span = max(u.domain_max.xyz - u.domain_min.xyz, vec3<f32>(1e-12));
    let t = clamp((rgb - u.domain_min.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));
    let scale = f32(n - 1);
    let pos = t * scale;
    let hi_lim = n - 1;
    let r0 = min(i32(floor(pos.x)), hi_lim);
    let g0 = min(i32(floor(pos.y)), hi_lim);
    let b0 = min(i32(floor(pos.z)), hi_lim);
    let r1 = min(r0 + 1, hi_lim);
    let g1 = min(g0 + 1, hi_lim);
    let b1 = min(b0 + 1, hi_lim);
    let fr = pos.x - f32(r0);
    let fg = pos.y - f32(g0);
    let fb = pos.z - f32(b0);

    let c000 = lut_at(r0, g0, b0, n);
    let c111 = lut_at(r1, g1, b1, n);
    if (fr >= fg) {
        if (fg >= fb) {
            return (1.0 - fr) * c000 + (fr - fg) * lut_at(r1, g0, b0, n)
                + (fg - fb) * lut_at(r1, g1, b0, n) + fb * c111;
        } else if (fr >= fb) {
            return (1.0 - fr) * c000 + (fr - fb) * lut_at(r1, g0, b0, n)
                + (fb - fg) * lut_at(r1, g0, b1, n) + fg * c111;
        } else {
            return (1.0 - fb) * c000 + (fb - fr) * lut_at(r0, g0, b1, n)
                + (fr - fg) * lut_at(r1, g0, b1, n) + fg * c111;
        }
    } else {
        if (fb >= fg) {
            return (1.0 - fb) * c000 + (fb - fg) * lut_at(r0, g0, b1, n)
                + (fg - fr) * lut_at(r0, g1, b1, n) + fr * c111;
        } else if (fb >= fr) {
            return (1.0 - fg) * c000 + (fg - fb) * lut_at(r0, g1, b0, n)
                + (fb - fr) * lut_at(r0, g1, b1, n) + fr * c111;
        } else {
            return (1.0 - fg) * c000 + (fg - fr) * lut_at(r0, g1, b0, n)
                + (fr - fb) * lut_at(r1, g1, b0, n) + fb * c111;
        }
    }
}

@compute @workgroup_size(16, 16)
fn lut_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    let px = textureLoad(src, p, 0);
    let a = px.w;
    if (a <= 1e-6) {
        textureStore(dst, p, px);
        return;
    }
    let inv_a = 1.0 / a;
    var rgb = px.xyz * inv_a;
    let linear_flag = u.params.z >= 0.5;
    if (!linear_flag) {
        let c = max(rgb, vec3<f32>(0.0));
        rgb = vec3<f32>(lin_to_srgb_c(c.x), lin_to_srgb_c(c.y), lin_to_srgb_c(c.z));
    }
    var mapped = eval_tetrahedral(rgb, i32(u.params.x));
    if (!linear_flag) {
        let m = max(mapped, vec3<f32>(0.0));
        mapped = vec3<f32>(srgb_to_lin_c(m.x), srgb_to_lin_c(m.y), srgb_to_lin_c(m.z));
    }
    let wet = vec4<f32>(mapped * a, a);
    textureStore(dst, p, mix(px, wet, u.params.y));
}
"#;

struct LutPipeline {
    layout: Arc<wgpu::BindGroupLayout>,
    pipe: Arc<wgpu::ComputePipeline>,
}

fn lut_pipeline(gpu: &Gpu) -> Option<Arc<LutPipeline>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<LutPipeline>>>> = OnceLock::new();
    let device_key = std::ptr::from_ref(gpu) as usize;
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.get(&device_key) {
            return Some(Arc::clone(hit));
        }
    }
    let built = gpu
        .build(|device| {
            let layout = kerf_gpu::kernel_layout(device);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("kerf-lut3d"),
                source: wgpu::ShaderSource::Wgsl(LUT_3D_WGSL.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("kerf-lut3d"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("lut_main"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("lut_main"),
                compilation_options: Default::default(),
                cache: None,
            });
            (layout, pipe)
        })
        .ok()?;
    let entry = Arc::new(LutPipeline {
        layout: Arc::new(built.0),
        pipe: Arc::new(built.1),
    });
    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    guard.insert(device_key, Arc::clone(&entry));
    Some(entry)
}

fn run_lut_gpu(
    frame: &mut GpuFrame<'static>,
    picture: GpuPicture,
    loaded: &LoadedLut,
    mix: f32,
    linear_input: bool,
) -> Option<GpuPicture> {
    let pipe = lut_pipeline(frame.gpu())?;
    let lut_pic = frame.image_kept(&loaded.cache_key, || loaded.packed_2d.clone());
    let (w, h) = (picture.w, picture.h);
    let dst = frame.take(w, h);
    let mut uniforms = [0u8; 48];
    let vals = [
        loaded.gpu_size as f32,
        mix,
        if linear_input { 1.0 } else { 0.0 },
        0.0,
        loaded.domain_min[0],
        loaded.domain_min[1],
        loaded.domain_min[2],
        0.0,
        loaded.domain_max[0],
        loaded.domain_max[1],
        loaded.domain_max[2],
        0.0,
    ];
    for (i, v) in vals.iter().enumerate() {
        uniforms[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
    }
    frame.dispatch(
        &pipe.pipe,
        &pipe.layout,
        &uniforms,
        (&picture.view, &dst.view, Some(&lut_pic.view)),
        (w.div_ceil(16), h.div_ceil(16)),
    );
    frame.release(picture);
    Some(dst)
}

// ------------------------------------------------------------------------- GPU Pipeline Cache & Dispatch

struct CachedGpuProgram {
    pipeline: Arc<wgpu::ComputePipeline>,
    layout: Arc<wgpu::BindGroupLayout>,
    aov: bool,
}

type GpuProgramCache = Mutex<HashMap<(usize, (u64, u64), bool), Arc<CachedGpuProgram>>>;

fn gpu_program_pipeline(gpu: &Gpu, program: &CompiledProgram) -> Option<Arc<CachedGpuProgram>> {
    static GPU_CACHE: OnceLock<GpuProgramCache> = OnceLock::new();
    let device_key = std::ptr::from_ref(gpu) as usize;
    let aov = program.inputs().needs_aov_layout();
    let key = (device_key, program.fingerprint(), aov);

    let cache = GPU_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.get(&key) {
            return Some(Arc::clone(hit));
        }
    }

    let shader = program.wgsl_cached();
    let built = gpu
        .build(|device| {
            let layout = if aov {
                kerf_gpu::aov_kernel_layout(device)
            } else {
                kerf_gpu::kernel_layout(device)
            };
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("kerf-program-kernel"),
                source: wgpu::ShaderSource::Wgsl(shader.wgsl.as_str().into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("kerf-program-kernel"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("fused"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("fused"),
                compilation_options: Default::default(),
                cache: None,
            });
            (pipeline, layout)
        })
        .ok()?;
    let entry = Arc::new(CachedGpuProgram {
        pipeline: Arc::new(built.0),
        layout: Arc::new(built.1),
        aov,
    });
    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if guard.len() >= 256 {
        guard.clear();
    }
    guard.insert(key, Arc::clone(&entry));
    Some(entry)
}

fn pack_uniform_bytes(uniforms: &ProgramUniforms) -> Vec<u8> {
    let slots = uniforms.pack_padded();
    let mut bytes = Vec::with_capacity(slots.len() * 16);
    for v in slots {
        for f in v {
            bytes.extend_from_slice(&f.to_ne_bytes());
        }
    }
    bytes
}

/// Execute a [`CompiledProgram`] on GPU reading `src`, optional `aux`, and optional 3D AOV
/// textures (`depth`, `normal`, `velocity`, `ids`), returning the newly written output [`GpuPicture`].
pub(super) fn run_program_gpu(
    frame: &mut GpuFrame<'static>,
    src: &GpuPicture,
    program: &CompiledProgram,
    uniforms: &ProgramUniforms,
    aux: Option<&GpuPicture>,
    aovs: GpuAovs<'_>,
) -> Option<GpuPicture> {
    let cached = gpu_program_pipeline(frame.gpu(), program)?;
    let dst = frame.take(src.w, src.h);
    let bytes = pack_uniform_bytes(uniforms);
    let groups = (src.w.div_ceil(16), src.h.div_ceil(16));
    if cached.aov {
        frame.dispatch_aov(
            &cached.pipeline,
            &cached.layout,
            &bytes,
            (&src.view, &dst.view, aux.map(|p| &p.view)),
            (
                aovs.0.map(|p| &p.view),
                aovs.1.map(|p| &p.view),
                aovs.2.map(|p| &p.view),
                aovs.3.map(|p| &p.view),
            ),
            groups,
        );
    } else {
        frame.dispatch(
            &cached.pipeline,
            &cached.layout,
            &bytes,
            (&src.view, &dst.view, aux.map(|p| &p.view)),
            groups,
        );
    }
    Some(dst)
}

/// Execute a `kernel.transition` on GPU mixing `a` (`src`) and `b` (`aux`) at progress `u`.
pub(super) fn run_transition_gpu(
    frame: &mut GpuFrame<'static>,
    params: &Params,
    a: &GpuPicture,
    b: &GpuPicture,
    u: f32,
    at: Time,
    (audio, onset): ([f32; 4], f32),
) -> Option<GpuPicture> {
    let (src, stdlib_def) = resolve_transition_source(params).ok()?;
    let program = compile_cached(&[src]).ok()?;
    let stage = eval_stage_params(params, stdlib_def, at);
    let uniforms = ProgramUniforms {
        time: at.seconds() as f32,
        progress: u,
        onset,
        mix: 1.0,
        audio,
        stages: vec![stage],
    };
    run_program_gpu(
        frame,
        a,
        &program,
        &uniforms,
        Some(b),
        (None, None, None, None),
    )
}

/// True if the `kernel.fx` or `kernel.transition` parameter block compiles to a program that
/// reads `audio` or `onset` reactive uniforms.
pub(super) fn params_read_audio(params: &Params, is_transition: bool) -> bool {
    if is_transition {
        let Ok((src, _)) = resolve_transition_source(params) else {
            return false;
        };
        return compile_cached(&[src])
            .map(|prog| prog.inputs().contains(InputMask::AUDIO))
            .unwrap_or(false);
    }
    match kernel_op(params) {
        KernelOp::Map => {
            let Ok((src, _)) = resolve_fx_source(params) else {
                return false;
            };
            compile_cached(&[src])
                .map(|prog| prog.inputs().contains(InputMask::AUDIO))
                .unwrap_or(false)
        }
        KernelOp::Surface => {
            let Ok((src, _)) = three_d::surface::resolve_surface_source(params) else {
                return false;
            };
            three_d::surface::compile_surface_cached(&[src])
                .map(|prog| prog.inputs().contains(InputMask::AUDIO))
                .unwrap_or(false)
        }
        _ => false,
    }
}

/// Sample audio envelopes `(audio=[rms, bass, mid, high], onset)` for a sequence at `at`.
pub(super) fn sequence_audio_at(sequence: &SequencePlan, at: Time) -> ([f32; 4], f32) {
    let Some(table) = &sequence.audio_table else {
        return ([0.0; 4], 0.0);
    };
    let t = at.seconds();
    let mut bands = [0.0f32; 4];
    let mut onset = 0.0f32;
    for sound in &sequence.sounds {
        let id = sound.id.as_str();
        bands[0] = bands[0].max(table.sample(id, kerf_model::AudioBand::Audio, t) as f32);
        bands[1] = bands[1].max(table.sample(id, kerf_model::AudioBand::Bass, t) as f32);
        bands[2] = bands[2].max(table.sample(id, kerf_model::AudioBand::Mid, t) as f32);
        bands[3] = bands[3].max(table.sample(id, kerf_model::AudioBand::High, t) as f32);
        onset = onset.max(table.sample(id, kerf_model::AudioBand::Onset, t) as f32);
    }
    (bands, onset)
}

/// A Kernel DSL compile failure discovered during static project validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelCompileError {
    /// Sequence containing the clip or transition.
    pub sequence: String,
    /// Clip id (for `kernel.fx`) or transition id (for `kernel.transition`).
    pub entity: String,
    /// Human-readable error including entity context and byte offset from `kerf-kernel`.
    pub message: String,
}

/// Compile-check every inline `code` expression on `kernel.fx` (`op=map` and `op=surface`) and
/// `kernel.transition` across all sequences in `project`.
///
/// Unknown `stdlib` ids are validated by `kerf_model::validate`; this function focuses on
/// compiling inline Kernel DSL `code` so syntax, type, and limit errors surface at check/edit
/// time instead of failing silently at render time.
pub fn validate_kernels(project: &kerf_model::Project) -> Vec<KernelCompileError> {
    fn check_audio_kernel(
        errors: &mut Vec<KernelCompileError>,
        sequence_id: &str,
        owner_label: &str,
        entity: &str,
        index: usize,
        effect: &kerf_model::Effect,
    ) {
        if !effect.enabled || effect.fx.as_str() != "audio.kernel" {
            return;
        }
        let code = static_text(&effect.params, "code").unwrap_or("").trim();
        if code.is_empty() {
            errors.push(KernelCompileError {
                sequence: sequence_id.to_owned(),
                entity: entity.to_owned(),
                message: format!(
                    "{owner_label} effect #{} (`audio.kernel`): empty `code` expression",
                    index + 1
                ),
            });
            return;
        }
        if let Err(err) = kerf_kernel::program::CompiledProgram::compile_audio(code) {
            errors.push(KernelCompileError {
                sequence: sequence_id.to_owned(),
                entity: entity.to_owned(),
                message: format!(
                    "{owner_label} effect #{} (`audio.kernel`): {err}",
                    index + 1
                ),
            });
        }
    }

    let mut errors = Vec::new();
    for sequence in &project.sequences {
        for bus in &sequence.buses {
            for (index, effect) in bus.effects.iter().enumerate() {
                check_audio_kernel(
                    &mut errors,
                    sequence.id.as_str(),
                    &format!("bus `{}`", bus.id),
                    bus.id.as_str(),
                    index,
                    effect,
                );
            }
        }
        for track in &sequence.tracks {
            if !track.enabled {
                continue;
            }
            for (index, effect) in track.effects.iter().enumerate() {
                check_audio_kernel(
                    &mut errors,
                    sequence.id.as_str(),
                    &format!("track `{}`", track.id),
                    track.id.as_str(),
                    index,
                    effect,
                );
            }
            for clip in &track.clips {
                if !clip.enabled {
                    continue;
                }
                for (index, effect) in clip.effects.iter().enumerate() {
                    if effect.fx.as_str() == "audio.kernel" {
                        check_audio_kernel(
                            &mut errors,
                            sequence.id.as_str(),
                            &format!("clip `{}`", clip.id),
                            clip.id.as_str(),
                            index,
                            effect,
                        );
                        continue;
                    }
                    if !effect.enabled || effect.fx.as_str() != KERNEL_FX {
                        continue;
                    }
                    let op = kernel_op(&effect.params);
                    if !matches!(op, KernelOp::Map | KernelOp::Surface) {
                        continue;
                    }
                    let code = static_text(&effect.params, "code").unwrap_or("").trim();
                    if code.is_empty() {
                        continue;
                    }
                    let compiled = match op {
                        KernelOp::Surface => {
                            three_d::surface::compile_surface_cached(&[code.to_owned()])
                        }
                        _ => compile_cached(&[code.to_owned()]),
                    };
                    if let Err(err) = compiled {
                        errors.push(KernelCompileError {
                            sequence: sequence.id.to_string(),
                            entity: clip.id.to_string(),
                            message: format!(
                                "clip `{}` effect #{} (`kernel.fx`): {err}",
                                clip.id,
                                index + 1
                            ),
                        });
                    }
                }
            }
            for transition in &track.transitions {
                if transition.fx.as_str() != KERNEL_TRANSITION {
                    continue;
                }
                let code = static_text(&transition.params, "code").unwrap_or("").trim();
                if code.is_empty() {
                    continue;
                }
                if let Err(err) = compile_cached(&[code.to_owned()]) {
                    errors.push(KernelCompileError {
                        sequence: sequence.id.to_string(),
                        entity: transition.id.to_string(),
                        message: format!(
                            "transition `{}` (`kernel.transition`): {err}",
                            transition.id
                        ),
                    });
                }
            }
        }
    }
    errors
}

/// The 3D scene passes a kernel program reads, by the names its DSL gives them.
fn scene_passes_read(inputs: InputMask) -> Vec<&'static str> {
    [
        (InputMask::DEPTH, "depth"),
        (InputMask::NORMAL, "normal"),
        (InputMask::VELOCITY, "velocity"),
        (InputMask::IDS, "ids"),
    ]
    .into_iter()
    .filter(|(flag, _)| inputs.contains(*flag))
    .map(|(_, name)| name)
    .collect()
}

fn passes_said(passes: &[&str]) -> String {
    passes
        .iter()
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Every `kernel.fx` (`op=map`) on a clip that is not a `gen=camera` clip, every
/// `kernel.fx` (`op=surface`) on a clip that is not a `gen=mesh` clip, and every
/// `kernel.transition` whose program reads a 3D scene pass (`depth`, `normal`, `velocity`,
/// `ids`), inline or through its `stdlib` kernel.
///
/// Only a camera's effects are given those passes: anywhere else the program reads an empty
/// scene on every pixel (depth 0, that is as far as can be; a normal facing the camera; no
/// motion; no ids), so it applies uniformly as if the whole frame were background, without a
/// word: a depth fog washes the whole clip over, a depth multiply turns it black. Footage carries
/// no depth of its own, so an effect that means to read it is told so here. Similarly,
/// `op=surface` executes on a 3D mesh manifold and has no effect on non-mesh clips. Programs that
/// do not compile are [`validate_kernels`]'s to say.
pub fn kernel_scene_warnings(project: &kerf_model::Project) -> Vec<KernelCompileError> {
    let reads = |source: (String, Option<&'static StdlibKernel>)| {
        compile_cached(&[source.0])
            .map(|program| scene_passes_read(program.inputs()))
            .unwrap_or_default()
    };
    let mut warnings = Vec::new();
    for sequence in &project.sequences {
        for track in &sequence.tracks {
            if !track.enabled {
                continue;
            }
            for clip in &track.clips {
                if !clip.enabled {
                    continue;
                }
                let is_camera = matches!(
                    &clip.content,
                    kerf_model::Content::Generator { fx, .. } if fx == "camera"
                );
                let is_mesh = matches!(
                    &clip.content,
                    kerf_model::Content::Generator { fx, .. } if fx == "mesh"
                );
                for (index, effect) in clip.effects.iter().enumerate() {
                    if !effect.enabled || effect.fx.as_str() != KERNEL_FX {
                        continue;
                    }
                    match kernel_op(&effect.params) {
                        KernelOp::Map if !is_camera => {
                            let Ok(source) = resolve_fx_source(&effect.params) else {
                                continue;
                            };
                            let passes = reads(source);
                            if passes.is_empty() {
                                continue;
                            }
                            warnings.push(KernelCompileError {
                                sequence: sequence.id.to_string(),
                                entity: clip.id.to_string(),
                                message: format!(
                                    "clip `{}` effect #{} (`kernel.fx`) reads {}, which only a `gen=camera@1` clip's effects are given; on this clip it reads an empty scene everywhere (depth 0 = as far as can be, a normal facing the camera, no motion, no ids), so the effect applies uniformly as if the whole frame were background. Footage has no depth of its own: put the effect on a camera over a 3D scene",
                                    clip.id,
                                    index + 1,
                                    passes_said(&passes)
                                ),
                            });
                        }
                        KernelOp::Surface if !is_mesh => {
                            warnings.push(KernelCompileError {
                                sequence: sequence.id.to_string(),
                                entity: clip.id.to_string(),
                                message: format!(
                                    "clip `{}` effect #{} (`kernel.fx op=surface`) runs on 3D mesh manifolds and has no effect on non-mesh clips; attach it to a `gen=mesh@1` clip (or use `op=map` for 2D/camera shaders)",
                                    clip.id,
                                    index + 1
                                ),
                            });
                        }
                        _ => {}
                    }
                }
            }
            for transition in &track.transitions {
                if transition.fx.as_str() != KERNEL_TRANSITION {
                    continue;
                }
                let Ok(source) = resolve_transition_source(&transition.params) else {
                    continue;
                };
                let passes = reads(source);
                if passes.is_empty() {
                    continue;
                }
                warnings.push(KernelCompileError {
                    sequence: sequence.id.to_string(),
                    entity: transition.id.to_string(),
                    message: format!(
                        "transition `{}` (`kernel.transition`) reads {}, which a transition is never given (its only images are `a` and `b`); it reads an empty scene everywhere (depth 0 = as far as can be, a normal facing the camera, no motion, no ids)",
                        transition.id,
                        passes_said(&passes)
                    ),
                });
            }
        }
    }
    warnings
}
