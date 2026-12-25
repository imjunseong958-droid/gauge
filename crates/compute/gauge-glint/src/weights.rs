//! `.gmdl` v2 weight loader, typed layer weights, deterministic capsule builder, and one-shot
//! GPU storage-buffer slab upload (`GlintGpuWeights`) for `gauge-glint`.

use crate::generated::{GlintConfig, GLINT_MODEL_FAMILY, GLINT_MODEL_VERSION, GLINT_MODES};
use gauge_gmdl::{ModelCapsule, TensorDType};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

/// GroupNorm affine parameters `[channels]` for `groups` groups (`eps = 1e-5`).
#[derive(Clone, Debug)]
pub struct GroupNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub groups: usize,
    pub channels: usize,
}

/// Dense linear layer `y = x W^T + b`, `weight` row-major `[out_dim, in_dim]`.
#[derive(Clone, Debug)]
pub struct LinearWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

/// 2D convolution weights `[out_ch, in_ch, k, k]` and bias `[out_ch]`.
#[derive(Clone, Debug)]
pub struct Conv2dWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub out_ch: usize,
    pub in_ch: usize,
    pub k: usize,
}

/// `MetricAdaResBlock` weights (`norm1 -> SiLU -> conv1 -> norm2*(1+s)+b -> SiLU -> conv2 + x`).
#[derive(Clone, Debug)]
pub struct AdaResBlockWeights {
    pub norm1: GroupNormWeights,
    pub conv1: Conv2dWeights,
    pub ada: LinearWeights,
    pub norm2: GroupNormWeights,
    pub conv2: Conv2dWeights,
}

/// `SpectralFnoBlock2d` weights (`w_x`, `w_y` shape `[G, Cg, Cg, M, 2]`, 1x1 `bypass`, `norm`).
#[derive(Clone, Debug)]
pub struct SpectralFnoWeights {
    pub w_x: Vec<f32>,
    pub w_y: Vec<f32>,
    pub bypass: Conv2dWeights,
    pub norm: GroupNormWeights,
    pub channels: usize,
    pub groups: usize,
    pub modes: usize,
}

/// `CanonicalRefFusion` weights (`ref_enc.{0,2,4}`, `q_proj`, `k_proj`, `v_proj`, `out_proj`, `log_sigma`).
#[derive(Clone, Debug)]
pub struct CanonicalRefWeights {
    pub log_sigma: f32,
    pub ref_enc0: Conv2dWeights,
    pub ref_enc2: Conv2dWeights,
    pub ref_enc4: Conv2dWeights,
    pub q_proj: Conv2dWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub out_proj: Conv2dWeights,
    pub feat_dim: usize,
    pub ref_dim: usize,
}

/// Complete host-side parsed FP32 weights for GLINT 0003+.
#[derive(Clone, Debug)]
pub struct GlintWeights {
    pub model_id: String,
    pub version: String,
    pub cfg: GlintConfig,
    pub digest_sha256: [u8; 32],
    pub time_mlp_1: LinearWeights,
    pub time_mlp_3: LinearWeights,
    /// `[6, time_dim]` row-major embedding table.
    pub mode_emb: Vec<f32>,
    pub stem: Conv2dWeights,
    pub enc0: AdaResBlockWeights,
    pub down1: Conv2dWeights,
    pub enc1: AdaResBlockWeights,
    pub down2: Conv2dWeights,
    pub enc2: AdaResBlockWeights,
    pub ref_fusion: Option<CanonicalRefWeights>,
    pub down3: Conv2dWeights,
    pub mid1: AdaResBlockWeights,
    pub mid_fno: Option<SpectralFnoWeights>,
    pub mid2: AdaResBlockWeights,
    pub up2_proj: Conv2dWeights,
    pub dec2: AdaResBlockWeights,
    pub up1_proj: Conv2dWeights,
    pub dec1: AdaResBlockWeights,
    pub up0_proj: Conv2dWeights,
    pub dec0: AdaResBlockWeights,
    /// Extra blocks for `cfg.depth > 1`, keyed by level name (`enc0`, `enc1`, `enc2`, `mid2`,
    /// `dec2`, `dec1`, `dec0`).
    pub deeper: HashMap<String, Vec<AdaResBlockWeights>>,
    pub mem_head: Conv2dWeights,
    pub out_proj: Conv2dWeights,
    /// Packed 64B-aligned F32 slab bytes + per-tensor `f32` word offsets for one-shot GPU upload.
    pub gpu_slab_bytes: Vec<u8>,
    pub gpu_word_offsets: HashMap<String, u32>,
}

/// GPU-resident single-allocation storage buffer holding all GLINT FP32 weights.
pub struct GlintGpuWeights {
    pub slab: wgpu::Buffer,
    pub word_offsets: HashMap<String, u32>,
}

impl GlintGpuWeights {
    pub fn upload(gpu: &gauge_gpu::Gpu, weights: &GlintWeights) -> Self {
        let contents = if weights.gpu_slab_bytes.is_empty() {
            &[0u8; 64][..]
        } else {
            &weights.gpu_slab_bytes[..]
        };
        let slab = gpu
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-glint-weight-slab"),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            });
        Self {
            slab,
            word_offsets: weights.gpu_word_offsets.clone(),
        }
    }

    #[inline]
    pub fn offset(&self, name: &str) -> Option<u32> {
        self.word_offsets.get(name).copied()
    }
}

/// Group count matching Python `MetricAdaResBlock` / `SpectralFnoBlock2d` (`min(8, c)` dividing `c`).
pub const fn group_count(channels: usize, max_groups: usize) -> usize {
    let mut g = if channels < max_groups {
        channels
    } else {
        max_groups
    };
    while g > 1 && !channels.is_multiple_of(g) {
        g -= 1;
    }
    if g == 0 {
        1
    } else {
        g
    }
}

fn load_tensor(
    capsule: &ModelCapsule,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let vals = capsule.tensor_f32(name).map_err(|e| e.to_string())?;
    if vals.len() != expected_len {
        return Err(format!(
            "GLINT tensor '{name}' has {} elements, expected {expected_len}",
            vals.len()
        ));
    }
    Ok(vals)
}

fn load_group_norm(
    capsule: &ModelCapsule,
    prefix: &str,
    channels: usize,
    groups: usize,
) -> Result<GroupNormWeights, String> {
    let weight = load_tensor(capsule, &format!("{prefix}.weight"), channels)?;
    let bias = load_tensor(capsule, &format!("{prefix}.bias"), channels)?;
    Ok(GroupNormWeights {
        weight,
        bias,
        groups,
        channels,
    })
}

fn load_linear(
    capsule: &ModelCapsule,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<LinearWeights, String> {
    let weight = load_tensor(capsule, &format!("{prefix}.weight"), out_dim * in_dim)?;
    let bias = load_tensor(capsule, &format!("{prefix}.bias"), out_dim)?;
    Ok(LinearWeights {
        weight,
        bias,
        out_dim,
        in_dim,
    })
}

fn load_conv2d(
    capsule: &ModelCapsule,
    prefix: &str,
    out_ch: usize,
    in_ch: usize,
    k: usize,
) -> Result<Conv2dWeights, String> {
    let weight = load_tensor(capsule, &format!("{prefix}.weight"), out_ch * in_ch * k * k)?;
    let bias = load_tensor(capsule, &format!("{prefix}.bias"), out_ch)?;
    Ok(Conv2dWeights {
        weight,
        bias,
        out_ch,
        in_ch,
        k,
    })
}

fn load_ada_res_block(
    capsule: &ModelCapsule,
    prefix: &str,
    channels: usize,
    cond_dim: usize,
) -> Result<AdaResBlockWeights, String> {
    let groups = group_count(channels, 8);
    Ok(AdaResBlockWeights {
        norm1: load_group_norm(capsule, &format!("{prefix}.norm1"), channels, groups)?,
        conv1: load_conv2d(capsule, &format!("{prefix}.conv1"), channels, channels, 3)?,
        ada: load_linear(capsule, &format!("{prefix}.ada"), channels * 2, cond_dim)?,
        norm2: load_group_norm(capsule, &format!("{prefix}.norm2"), channels, groups)?,
        conv2: load_conv2d(capsule, &format!("{prefix}.conv2"), channels, channels, 3)?,
    })
}

impl GlintWeights {
    /// Parse and validate all GLINT 0003+ weights from a verified [`ModelCapsule`].
    pub fn from_capsule(capsule: &ModelCapsule) -> Result<Self, String> {
        if !capsule.manifest.family.is_empty()
            && !capsule
                .manifest
                .family
                .eq_ignore_ascii_case(GLINT_MODEL_FAMILY)
        {
            return Err(format!(
                "expected .gmdl family `{GLINT_MODEL_FAMILY}`, got `{}`",
                capsule.manifest.family
            ));
        }
        let cfg = capsule
            .config_as::<GlintConfig>()
            .map_err(|e| e.to_string())?
            .unwrap_or_default();
        if cfg.base_dim == 0 || cfg.depth == 0 || cfg.time_dim == 0 {
            return Err(format!(
                "invalid GlintConfig dimensions: base_dim={}, depth={}, time_dim={}",
                cfg.base_dim, cfg.depth, cfg.time_dim
            ));
        }
        let d0 = cfg.base_dim;
        let d1 = cfg.base_dim * 2;
        let d2 = cfg.base_dim * 3;
        let d3 = cfg.base_dim * 4;
        let td = cfg.time_dim;
        let stem_in = cfg.stem_in_channels();
        let out_ch = cfg.out_channels();

        let time_mlp_1 = load_linear(capsule, "time_mlp.1", td, td)?;
        let time_mlp_3 = load_linear(capsule, "time_mlp.3", td, td)?;
        let mode_emb = load_tensor(capsule, "mode_emb.weight", GLINT_MODES.len() * td)?;

        let stem = load_conv2d(capsule, "stem", d0, stem_in, 3)?;
        let enc0 = load_ada_res_block(capsule, "enc0", d0, td)?;
        let down1 = load_conv2d(capsule, "down1", d1, d0, 3)?;
        let enc1 = load_ada_res_block(capsule, "enc1", d1, td)?;
        let down2 = load_conv2d(capsule, "down2", d2, d1, 3)?;
        let enc2 = load_ada_res_block(capsule, "enc2", d2, td)?;

        let ref_fusion = if cfg.use_canonical_refs {
            let log_sigma_vec = load_tensor(capsule, "ref_fusion.log_sigma", 1)?;
            let rd = cfg.ref_dim;
            Some(CanonicalRefWeights {
                log_sigma: log_sigma_vec[0],
                ref_enc0: load_conv2d(capsule, "ref_fusion.ref_enc.0", rd, 3, 3)?,
                ref_enc2: load_conv2d(capsule, "ref_fusion.ref_enc.2", rd, rd, 3)?,
                ref_enc4: load_conv2d(capsule, "ref_fusion.ref_enc.4", rd, rd, 3)?,
                q_proj: load_conv2d(capsule, "ref_fusion.q_proj", rd, d2, 1)?,
                k_proj: load_linear(capsule, "ref_fusion.k_proj", rd, rd)?,
                v_proj: load_linear(capsule, "ref_fusion.v_proj", d2, rd)?,
                out_proj: load_conv2d(capsule, "ref_fusion.out_proj", d2, d2, 1)?,
                feat_dim: d2,
                ref_dim: rd,
            })
        } else {
            None
        };

        let down3 = load_conv2d(capsule, "down3", d3, d2, 3)?;
        let mid1 = load_ada_res_block(capsule, "mid1", d3, td)?;
        let mid_fno = if cfg.use_fno_bottleneck {
            let groups = group_count(d3, 8);
            let cg = d3 / groups;
            let modes = cfg.fno_modes.max(2);
            let spec_len = groups * cg * cg * modes * 2;
            Some(SpectralFnoWeights {
                w_x: load_tensor(capsule, "mid_fno.w_x", spec_len)?,
                w_y: load_tensor(capsule, "mid_fno.w_y", spec_len)?,
                bypass: load_conv2d(capsule, "mid_fno.bypass", d3, d3, 1)?,
                norm: load_group_norm(capsule, "mid_fno.norm", d3, groups)?,
                channels: d3,
                groups,
                modes,
            })
        } else {
            None
        };
        let mid2 = load_ada_res_block(capsule, "mid2", d3, td)?;

        let up2_proj = load_conv2d(capsule, "up2_proj", d2, d3 + d2, 1)?;
        let dec2 = load_ada_res_block(capsule, "dec2", d2, td)?;
        let up1_proj = load_conv2d(capsule, "up1_proj", d1, d2 + d1, 1)?;
        let dec1 = load_ada_res_block(capsule, "dec1", d1, td)?;
        let up0_proj = load_conv2d(capsule, "up0_proj", d0, d1 + d0, 1)?;
        let dec0 = load_ada_res_block(capsule, "dec0", d0, td)?;

        let mut deeper = HashMap::new();
        if cfg.depth > 1 {
            for (name, ch) in [
                ("enc0", d0),
                ("enc1", d1),
                ("enc2", d2),
                ("mid2", d3),
                ("dec2", d2),
                ("dec1", d1),
                ("dec0", d0),
            ] {
                let mut blocks = Vec::with_capacity(cfg.depth - 1);
                for idx in 0..(cfg.depth - 1) {
                    blocks.push(load_ada_res_block(
                        capsule,
                        &format!("deeper.{name}.{idx}"),
                        ch,
                        td,
                    )?);
                }
                deeper.insert(name.to_owned(), blocks);
            }
        }

        let mem_head = load_conv2d(capsule, "mem_head", cfg.mem_dim, d0, 3)?;
        let out_proj = load_conv2d(capsule, "out_proj", out_ch, d0, 3)?;

        let (gpu_slab_bytes, gpu_word_offsets) =
            capsule.pack_f32_slab().map_err(|e| e.to_string())?;

        Ok(Self {
            model_id: capsule.manifest.model_id.clone(),
            version: capsule.manifest.version.clone(),
            cfg,
            digest_sha256: capsule.digest_sha256,
            time_mlp_1,
            time_mlp_3,
            mode_emb,
            stem,
            enc0,
            down1,
            enc1,
            down2,
            enc2,
            ref_fusion,
            down3,
            mid1,
            mid_fno,
            mid2,
            up2_proj,
            dec2,
            up1_proj,
            dec1,
            up0_proj,
            dec0,
            deeper,
            mem_head,
            out_proj,
            gpu_slab_bytes,
            gpu_word_offsets,
        })
    }

    /// True when `out_proj` weights and biases are identically zero (Zero-Init Homotopy check).
    pub fn is_zero_out_proj(&self) -> bool {
        self.out_proj.weight.iter().all(|&v| v == 0.0)
            && self.out_proj.bias.iter().all(|&v| v == 0.0)
    }
}

/// Deterministic SplitMix64 generator for constructing test `.gmdl` capsules.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

struct CapsuleEmitter {
    b: Option<gauge_gmdl::ModelCapsuleBuilder>,
    rng: SplitMix64,
    dtype: TensorDType,
}

impl CapsuleEmitter {
    fn add(&mut self, name: &str, shape: &[u32], vals: &[f32]) {
        let Some(b) = self.b.take() else {
            return;
        };
        self.b = Some(if self.dtype == TensorDType::F16 {
            b.add_tensor_f16_from_f32(name, shape.to_vec(), vals)
        } else {
            b.add_tensor_f32(name, shape.to_vec(), vals)
        });
    }

    fn rand_vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.rng.next_signed(scale)).collect()
    }

    fn emit_linear(&mut self, prefix: &str, out_d: usize, in_d: usize) {
        let s = 0.25 / (in_d as f32).sqrt();
        let w = self.rand_vec(out_d * in_d, s);
        let bi = self.rand_vec(out_d, 0.05);
        self.add(
            &format!("{prefix}.weight"),
            &[out_d as u32, in_d as u32],
            &w,
        );
        self.add(&format!("{prefix}.bias"), &[out_d as u32], &bi);
    }

    fn emit_conv(&mut self, prefix: &str, oc: usize, ic: usize, k: usize, zeros: bool) {
        let n = oc * ic * k * k;
        let (w, bi) = if zeros {
            (vec![0.0; n], vec![0.0; oc])
        } else {
            let s = 0.25 / ((ic * k * k) as f32).sqrt();
            (self.rand_vec(n, s), self.rand_vec(oc, 0.05))
        };
        self.add(
            &format!("{prefix}.weight"),
            &[oc as u32, ic as u32, k as u32, k as u32],
            &w,
        );
        self.add(&format!("{prefix}.bias"), &[oc as u32], &bi);
    }

    fn emit_gn(&mut self, prefix: &str, c: usize) {
        self.add(&format!("{prefix}.weight"), &[c as u32], &vec![1.0; c]);
        self.add(&format!("{prefix}.bias"), &[c as u32], &vec![0.0; c]);
    }

    fn emit_res(&mut self, prefix: &str, c: usize, td: usize) {
        self.emit_gn(&format!("{prefix}.norm1"), c);
        self.emit_conv(&format!("{prefix}.conv1"), c, c, 3, false);
        self.emit_linear(&format!("{prefix}.ada"), c * 2, td);
        self.emit_gn(&format!("{prefix}.norm2"), c);
        self.emit_conv(&format!("{prefix}.conv2"), c, c, 3, false);
    }
}

/// Construct a valid, SHA-256-signed GLINT 0003 `.gmdl` capsule in pure Rust for testing and
/// verification (optionally zero-initializing `out_proj` & `mem_head` for Zero-Init Homotopy).
pub fn build_glint_0003_capsule(
    model_id: &str,
    cfg: &GlintConfig,
    zero_out_proj: bool,
    f16_weights: bool,
    seed: u64,
) -> Result<ModelCapsule, String> {
    let b = ModelCapsule::builder(model_id, GLINT_MODEL_VERSION, GLINT_MODEL_FAMILY)
        .with_config(cfg)
        .with_metadata("generation", "3")
        .with_metadata("modality", "optical");

    let mut em = CapsuleEmitter {
        b: Some(b),
        rng: SplitMix64(seed.wrapping_add(1)),
        dtype: if f16_weights {
            TensorDType::F16
        } else {
            TensorDType::F32
        },
    };

    let d0 = cfg.base_dim;
    let d1 = cfg.base_dim * 2;
    let d2 = cfg.base_dim * 3;
    let d3 = cfg.base_dim * 4;
    let td = cfg.time_dim;
    let stem_in = cfg.stem_in_channels();
    let out_ch = cfg.out_channels();

    em.emit_linear("time_mlp.1", td, td);
    em.emit_linear("time_mlp.3", td, td);
    let me = em.rand_vec(GLINT_MODES.len() * td, 0.2);
    em.add(
        "mode_emb.weight",
        &[GLINT_MODES.len() as u32, td as u32],
        &me,
    );

    em.emit_conv("stem", d0, stem_in, 3, false);
    em.emit_res("enc0", d0, td);
    em.emit_conv("down1", d1, d0, 3, false);
    em.emit_res("enc1", d1, td);
    em.emit_conv("down2", d2, d1, 3, false);
    em.emit_res("enc2", d2, td);

    if cfg.use_canonical_refs {
        let rd = cfg.ref_dim;
        em.add("ref_fusion.log_sigma", &[], &[-2.5]);
        em.emit_conv("ref_fusion.ref_enc.0", rd, 3, 3, false);
        em.emit_conv("ref_fusion.ref_enc.2", rd, rd, 3, false);
        em.emit_conv("ref_fusion.ref_enc.4", rd, rd, 3, false);
        em.emit_conv("ref_fusion.q_proj", rd, d2, 1, false);
        em.emit_linear("ref_fusion.k_proj", rd, rd);
        em.emit_linear("ref_fusion.v_proj", d2, rd);
        em.emit_conv("ref_fusion.out_proj", d2, d2, 1, false);
    }

    em.emit_conv("down3", d3, d2, 3, false);
    em.emit_res("mid1", d3, td);
    if cfg.use_fno_bottleneck {
        let g = group_count(d3, 8);
        let cg = d3 / g;
        let m = cfg.fno_modes.max(2);
        let n = g * cg * cg * m * 2;
        let s = 0.2 / ((cg * 2) as f32).sqrt();
        let wx = em.rand_vec(n, s);
        let wy = em.rand_vec(n, s);
        em.add(
            "mid_fno.w_x",
            &[g as u32, cg as u32, cg as u32, m as u32, 2],
            &wx,
        );
        em.add(
            "mid_fno.w_y",
            &[g as u32, cg as u32, cg as u32, m as u32, 2],
            &wy,
        );
        em.emit_conv("mid_fno.bypass", d3, d3, 1, false);
        em.emit_gn("mid_fno.norm", d3);
    }
    em.emit_res("mid2", d3, td);

    em.emit_conv("up2_proj", d2, d3 + d2, 1, false);
    em.emit_res("dec2", d2, td);
    em.emit_conv("up1_proj", d1, d2 + d1, 1, false);
    em.emit_res("dec1", d1, td);
    em.emit_conv("up0_proj", d0, d1 + d0, 1, false);
    em.emit_res("dec0", d0, td);

    if cfg.depth > 1 {
        for (name, ch) in [
            ("enc0", d0),
            ("enc1", d1),
            ("enc2", d2),
            ("mid2", d3),
            ("dec2", d2),
            ("dec1", d1),
            ("dec0", d0),
        ] {
            for idx in 0..(cfg.depth - 1) {
                em.emit_res(&format!("deeper.{name}.{idx}"), ch, td);
            }
        }
    }

    em.emit_conv("mem_head", cfg.mem_dim, d0, 3, zero_out_proj);
    em.emit_conv("out_proj", out_ch, d0, 3, zero_out_proj);

    em.b.ok_or_else(|| "capsule builder missing".to_owned())?
        .build()
        .map_err(|e| e.to_string())
}
