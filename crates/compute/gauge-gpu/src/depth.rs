//! Clips in depth on the GPU, as `gauge-compose/src/draw/three_d.rs` draws them on the CPU, which stays
//! the reference. The compositor works out the scene's numbers in 64 bits, measured from the eye, and
//! hands them over; [`Frame::depth_scene`] makes what stands in a light's way into buffers, since one
//! kernel has to read any number of pictures; and [`Frame::project`] draws a clip through them.

use super::*;
use std::sync::atomic::AtomicU32;

/// How long a side a buffer's size goes up to, so that a frame's buffers come back for the next one
/// when what they hold changes a little.
const BUFFER_STEP: u64 = 1 << 20;
/// What a [`Pool`] keeps of buffers between frames.
const POOL_BUFFER_BYTES: u64 = 768 << 20;
/// How many clips cross at most in one single `by_depth` tile-grid pass (matching `MOST_LAYERS` in `by_depth.wgsl`).
pub const MOST_LAYERS: usize = 32;
/// Sentinel `clip` id passed to [`Frame::shade_gbuffer`] when multiple opaque meshes are packed
/// into one Z-buffered G-buffer (`albedo.a = ((clip_id << 3) | hits) as f32`).
pub const BATCHED_CLIP: u32 = u32::MAX;
/// How wide a screen tile of [`Frame::bin_meshes`] may be, in pixels, as shifts: 16, 8 or 4.
pub const RASTER_TILE_SHIFTS: [u32; 3] = [4, 3, 2];
/// The most tile-list nodes a tile narrower than 16 pixels is taken for (64 MiB of them), so
/// that a scene of many wide triangles, which lie in every narrow tile they cover, stays within
/// what a device binds.
const MOST_FINE_NODES: u64 = 1 << 23;
/// What linking one node into its tile's list costs, in steps of a pixel along a list.
const BIN_STEPS: u64 = 16;

/// The tile width, as a shift, that draws triangles soonest: `nodes` is how many tile-list
/// nodes they take at each of [`RASTER_TILE_SHIFTS`].
///
/// Every pixel of a tile walks the tile's whole list, so a frame walks `nodes * 4^shift` steps
/// and links `nodes` nodes. Small triangles lie in about one tile each whatever its width, so
/// narrow tiles divide their walk by up to sixteen (a 500k-triangle mesh at 1280x720: 158M
/// steps at 16 pixels, 16M at 4); wide triangles gain nothing from them and pay for the nodes.
/// The picture is the same at every width: a tile only says which triangles a pixel looks at,
/// and a pixel settles ties by the triangle's own number.
pub fn raster_tile_shift(nodes: [u64; 3]) -> u32 {
    let cost = |shift: u32, nodes: u64| nodes.saturating_mul((1u64 << (2 * shift)) + BIN_STEPS);
    let [widest, narrower @ ..] = RASTER_TILE_SHIFTS;
    let mut best = (widest, cost(widest, nodes[0]));
    for (shift, nodes) in narrower.into_iter().zip(&nodes[1..]) {
        let costs = cost(shift, *nodes);
        if *nodes <= MOST_FINE_NODES && costs < best.1 {
            best = (shift, costs);
        }
    }
    best.0
}

/// Floats per projected triangle in [`Frame::bin_meshes`] for Picture / Ids / Depth / Normals.
pub const RASTER_STRIDE: u32 = 24;
/// Floats per projected triangle in [`Frame::bin_meshes`] when next-frame camera-space positions
/// are appended for [`GuideMode::Motion`].
pub const RASTER_MOTION_STRIDE: u32 = 36;
/// Floats per projected triangle in [`Frame::bin_meshes`] when per-vertex linear colors, UVs, and
/// mipmap LOD are appended for textured / vertex-colored glTF albedo rasterization.
pub const RASTER_ALBEDO_STRIDE: u32 = 40;
/// Floats per projected triangle in [`Frame::bin_meshes`] when BOTH next-frame motion positions
/// (`24..36`) and glTF albedo attributes (`36..52`) are appended for shared multi-AOV binning.
pub const RASTER_ALBEDO_MOTION_STRIDE: u32 = 52;
/// Floats per part material in [`Frame::bin_meshes`], which a triangle names by the 1-based slot
/// in the high bits of its float 23 (`mat_slot = owns >> 4`, 0 for the clip's own material and no
/// baked specular or extended PBR maps). `raster_lit` reads slot `k` at `(k - 1) * 28` past the
/// triangles:
///
/// | floats | what |
/// |---|---|
/// | 0..4 | roughness, metallic, the clip's emissive, cel bands: what a lit part is lit with |
/// | 4..7 | the part's own emissive color (`emissiveFactor * emissiveStrength`) |
/// | 7 | flags: bit 0 = explicit PBR, bit 1 = single-sided, bit 2 = `alphaMode=MASK`, bit 3 = has any extended PBR map |
/// | 8 | baked specular picture's first mip level in the texture atlas, plus 1; 0 for none |
/// | 9 | baked specular picture's wrap bits |
/// | 10, 11 | baked specular lobe gain and exponent |
/// | 12..15 | unit direction toward the baked specular light, in world axes |
/// | 15 | linear base-color alpha factor (`baseColorFactor[3]`, default `1.0`) |
/// | 16 | `alphaCutoff` for `alphaMode=MASK` (default `0.5`) |
/// | 17, 18, 19 | `normalTexture` first mip level + 1 (`0` = none), wrap bits, scale |
/// | 20, 21 | `metallicRoughnessTexture` first mip level + 1 (`0` = none), wrap bits (`G=rough, B=metal`) |
/// | 22, 23 | `emissiveTexture` first mip level + 1 (`0` = none), wrap bits (sRGB × `emissive_rgb`) |
/// | 24, 25, 26 | `occlusionTexture` first mip level + 1 (`0` = none), wrap bits, strength (`R=occ`, indirect only) |
/// | 27 | unused, 0 |
pub const RASTER_MATERIAL_FLOATS: usize = 28;

const MAX_TEX_CACHE_ENTRIES: usize = 8;
const MAX_TEX_CACHE_BYTES: u64 = 256 << 20;

struct RasterTexCache {
    entries: Vec<(u64, u64, wgpu::Buffer)>,
    total_bytes: u64,
}

impl RasterTexCache {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
        }
    }

    fn get_or_upload(&mut self, device: &wgpu::Device, key: u64, bytes: &[u8]) -> wgpu::Buffer {
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| *k == key) {
            let entry = self.entries.remove(pos);
            let buf = entry.2.clone();
            self.entries.push(entry);
            return buf;
        }
        let size = bytes.len() as u64;
        while !self.entries.is_empty()
            && (self.entries.len() >= MAX_TEX_CACHE_ENTRIES
                || self.total_bytes.saturating_add(size) > MAX_TEX_CACHE_BYTES)
        {
            let (_, evicted, _) = self.entries.remove(0);
            self.total_bytes = self.total_bytes.saturating_sub(evicted);
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gauge-raster-tex"),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        if size <= MAX_TEX_CACHE_BYTES {
            self.entries.push((key, size, buf.clone()));
            self.total_bytes += size;
        }
        buf
    }
}

/// The kernels of this module, built the first time a frame in depth may need them.
pub struct Kernels {
    project_layout: wgpu::BindGroupLayout,
    raster_project_layout: wgpu::BindGroupLayout,
    raster_read_layout: wgpu::BindGroupLayout,
    flat: wgpu::ComputePipeline,
    solid: wgpu::ComputePipeline,
    gbuffer: wgpu::ComputePipeline,
    /// `vis_raster.wgsl`: the one walk of the tile lists, into the visibility buffer.
    vis_layout: wgpu::BindGroupLayout,
    vis_pipeline_layout: wgpu::PipelineLayout,
    vis_raster: wgpu::ComputePipeline,
    /// `vis_raster` reading the alpha of `alphaMode=MASK` parts, built the first time triangles
    /// have one.
    vis_raster_masked: OnceLock<wgpu::ComputePipeline>,
    /// `shade_pbr` of `depth.wgsl` as most meshes need it.
    shade_pbr_basic: wgpu::ComputePipeline,
    shade_pbr_layout: wgpu::PipelineLayout,
    /// `shade_pbr` with baked specular pictures read, built the first time triangles have one.
    shade_pbr_baked: OnceLock<wgpu::ComputePipeline>,
    /// `shade_pbr` with extended glTF PBR maps (and baked specular), built the first time
    /// triangles have one.
    shade_pbr_ext: OnceLock<wgpu::ComputePipeline>,
    /// `vis_emit.wgsl`, built the first time lossless AOVs are asked for.
    vis_emit_layout: wgpu::BindGroupLayout,
    vis_emit_pipeline_layout: wgpu::PipelineLayout,
    vis_emit: OnceLock<wgpu::ComputePipeline>,
    raster_bin_layout: wgpu::BindGroupLayout,
    raster_clear: wgpu::ComputePipeline,
    raster_bin: wgpu::ComputePipeline,
    raster_guide_layout: wgpu::BindGroupLayout,
    raster_guide: wgpu::ComputePipeline,
    prep_layout: wgpu::BindGroupLayout,
    alpha_of: wgpu::ComputePipeline,
    table_rows: wgpu::ComputePipeline,
    table_columns: wgpu::ComputePipeline,
    radiance: wgpu::ComputePipeline,
    irradiance: wgpu::ComputePipeline,
    by_depth_layout: wgpu::BindGroupLayout,
    by_depth: wgpu::ComputePipeline,
    distance_layout: wgpu::BindGroupLayout,
    outline: wgpu::ComputePipeline,
    jump: wgpu::ComputePipeline,
    signed_distance: wgpu::ComputePipeline,
    eroded: wgpu::ComputePipeline,
    outline_border: wgpu::ComputePipeline,
    ink_contour: wgpu::ComputePipeline,
    dilate_depth: wgpu::ComputePipeline,
    /// What a kernel writes depth to when nobody wants it.
    no_depth: wgpu::TextureView,
    /// What a kernel reads and writes in place of a texture it does not use.
    no_distance: wgpu::TextureView,
    no_places: wgpu::TextureView,
    no_picture: wgpu::TextureView,
    /// Dummy 16-byte storage buffer bound when a rasterized scene has no glTF albedo textures.
    no_tex: wgpu::Buffer,
    /// Bounded GPU buffer cache for immutable per-glTF packed mipmap texture atlases.
    tex_cache: Mutex<RasterTexCache>,
}

/// `depth.wgsl` with what the mesh rasterizer's passes share before it.
pub(crate) fn depth_source() -> String {
    format!(
        "{}{}{}",
        include_str!("raster_common.wgsl"),
        include_str!("raster_tex.wgsl"),
        include_str!("depth.wgsl")
    )
}

/// `depth.wgsl` specialized with `BAKED_SPECULAR = true` (zero overhead on `shade_pbr_basic`).
pub(crate) fn baked_depth_source() -> String {
    depth_source().replacen(
        "const BAKED_SPECULAR: bool = false;",
        "const BAKED_SPECULAR: bool = true;",
        1,
    )
}

/// `depth.wgsl` specialized with `BAKED_SPECULAR = true` and `EXTENDED_MAT = true` for glTF 2.0
/// PBR texture maps (`normal`, `metallicRoughness`, `emissive`, `occlusion`).
pub(crate) fn extended_depth_source() -> String {
    baked_depth_source().replacen(
        "const EXTENDED_MAT: bool = false;",
        "const EXTENDED_MAT: bool = true;",
        1,
    )
}

/// `vis_raster.wgsl` with what it shares with the passes that read what it makes.
pub(crate) fn vis_raster_source() -> String {
    format!(
        "{}{}{}",
        include_str!("raster_common.wgsl"),
        include_str!("raster_tex.wgsl"),
        include_str!("vis_raster.wgsl")
    )
}

/// `vis_raster.wgsl` specialized with `MASKED = true`, for parts with `alphaMode=MASK`.
pub(crate) fn masked_vis_raster_source() -> String {
    vis_raster_source().replacen(
        "const MASKED: bool = false;",
        "const MASKED: bool = true;",
        1,
    )
}

/// `raster_guide.wgsl` with the triangle reading it shares with `vis_raster.wgsl`.
pub(crate) fn raster_guide_source() -> String {
    format!(
        "{}{}",
        include_str!("raster_common.wgsl"),
        include_str!("raster_guide.wgsl")
    )
}

/// `vis_emit.wgsl` with the triangle reading it shares with `vis_raster.wgsl`.
pub(crate) fn vis_emit_source() -> String {
    format!(
        "{}{}",
        include_str!("raster_common.wgsl"),
        include_str!("vis_emit.wgsl")
    )
}

pub(crate) fn by_depth_source() -> String {
    format!(
        "{}{}",
        include_str!("picture.wgsl"),
        include_str!("by_depth.wgsl")
    )
}

/// The kernel `entry` of `source`, for one built the first time a frame needs it.
fn lazy_pipeline(
    gpu: &Gpu,
    label: &str,
    source: String,
    layout: &wgpu::PipelineLayout,
    entry: &str,
) -> wgpu::ComputePipeline {
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    gpu.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let pipelines = |label: &str, source: String, layout: &wgpu::BindGroupLayout| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            (module, pipeline_layout)
        };
        let pipeline = |(module, layout): &(wgpu::ShaderModule, wgpu::PipelineLayout),
                        entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let project_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-depth"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                storage_entry(2, WORKING_FORMAT),
                storage_entry(3, wgpu::TextureFormat::R32Float),
                buffer_entry(4, true),
                buffer_entry(5, true),
                buffer_entry(6, true),
                buffer_entry(7, true),
                buffer_entry(8, true),
                texture_entry(9),
            ],
        });
        let project = pipelines("gauge-depth", depth_source(), &project_layout);
        let raster_project_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gauge-raster-project"),
                entries: &[
                    uniform_entry(0),
                    storage_entry(2, WORKING_FORMAT),
                    storage_entry(3, wgpu::TextureFormat::R32Float),
                    buffer_entry(4, true),
                    buffer_entry(5, true),
                    buffer_entry(6, true),
                    buffer_entry(7, true),
                ],
            });
        let raster_read_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gauge-raster-read"),
                entries: &[
                    buffer_entry(0, true),
                    buffer_entry(1, true),
                    buffer_entry(2, true),
                ],
            });
        let shade_pbr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-shade-pbr"),
            bind_group_layouts: &[Some(&raster_project_layout), Some(&raster_read_layout)],
            immediate_size: 0,
        });
        let shade_pbr_basic = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shade_pbr_basic"),
            layout: Some(&shade_pbr_layout),
            module: &project.0,
            entry_point: Some("shade_pbr"),
            compilation_options: Default::default(),
            cache: None,
        });
        let vis_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-vis-raster"),
            entries: &[
                uniform_entry(0),
                buffer_entry(1, true),
                buffer_entry(2, true),
                buffer_entry(3, true),
                buffer_entry(4, true),
                buffer_entry(5, false),
            ],
        });
        let vis_mod = pipelines("gauge-vis-raster", vis_raster_source(), &vis_layout);
        let vis_emit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-vis-emit"),
            entries: &[
                uniform_entry(0),
                buffer_entry(1, true),
                buffer_entry(2, true),
                buffer_entry(3, true),
                buffer_entry(4, false),
            ],
        });
        let raster_bin_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-raster-bin"),
            entries: &[
                uniform_entry(0),
                buffer_entry(1, true),
                buffer_entry(2, false),
                buffer_entry(3, false),
            ],
        });
        let raster_bin_mod = pipelines(
            "gauge-raster-bin",
            include_str!("raster_bin.wgsl").to_owned(),
            &raster_bin_layout,
        );
        let raster_guide_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gauge-raster-guide"),
                entries: &[
                    uniform_entry(0),
                    buffer_entry(1, true),
                    buffer_entry(2, true),
                    buffer_entry(4, true),
                    storage_entry(5, WORKING_FORMAT),
                    storage_entry(6, wgpu::TextureFormat::R32Float),
                ],
            });
        let raster_guide_mod = pipelines(
            "gauge-raster-guide",
            raster_guide_source(),
            &raster_guide_layout,
        );
        let prep_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-depth-prep"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                buffer_entry(2, false),
                buffer_entry(3, false),
            ],
        });
        let prep = pipelines(
            "gauge-depth-prep",
            include_str!("depth_prep.wgsl").to_owned(),
            &prep_layout,
        );
        let by_depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-by-depth"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                storage_entry(2, WORKING_FORMAT),
                texture_entry(3),
                texture_entry(4),
                buffer_entry(5, true),
                storage_entry(6, wgpu::TextureFormat::R32Float),
                texture_entry(7),
            ],
        });
        let by_depth = pipelines("gauge-by-depth", by_depth_source(), &by_depth_layout);
        let distance_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-distance"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                texture_entry(2),
                storage_entry(3, wgpu::TextureFormat::Rg32Float),
                storage_entry(4, wgpu::TextureFormat::R32Float),
                storage_entry(5, WORKING_FORMAT),
            ],
        });
        let distance = pipelines(
            "gauge-distance",
            include_str!("distance.wgsl").to_owned(),
            &distance_layout,
        );
        let tiny = |format, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("gauge-tiny"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let both = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let no_depth = tiny(wgpu::TextureFormat::R32Float, both);
        let no_places = tiny(wgpu::TextureFormat::Rg32Float, both);
        let no_distance = tiny(wgpu::TextureFormat::R32Float, both);
        let no_picture = tiny(WORKING_FORMAT, both);
        let no_tex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gauge-raster-no-tex"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self {
            flat: pipeline(&project, "flat"),
            solid: pipeline(&project, "solid"),
            gbuffer: pipeline(&project, "gbuffer"),
            vis_raster: pipeline(&vis_mod, "vis_raster"),
            vis_pipeline_layout: vis_mod.1.clone(),
            vis_layout,
            vis_raster_masked: OnceLock::new(),
            shade_pbr_basic,
            shade_pbr_layout,
            shade_pbr_baked: OnceLock::new(),
            shade_pbr_ext: OnceLock::new(),
            vis_emit_pipeline_layout: device.create_pipeline_layout(
                &wgpu::PipelineLayoutDescriptor {
                    label: Some("gauge-vis-emit"),
                    bind_group_layouts: &[Some(&vis_emit_layout)],
                    immediate_size: 0,
                },
            ),
            vis_emit_layout,
            vis_emit: OnceLock::new(),
            project_layout,
            raster_project_layout,
            raster_read_layout,
            raster_clear: pipeline(&raster_bin_mod, "raster_clear"),
            raster_bin: pipeline(&raster_bin_mod, "raster_bin"),
            raster_bin_layout,
            raster_guide: pipeline(&raster_guide_mod, "raster_guide"),
            raster_guide_layout,
            alpha_of: pipeline(&prep, "alpha_of"),
            table_rows: pipeline(&prep, "table_rows"),
            table_columns: pipeline(&prep, "table_columns"),
            radiance: pipeline(&prep, "radiance"),
            irradiance: pipeline(&prep, "irradiance"),
            prep_layout,
            by_depth: pipeline(&by_depth, "by_depth"),
            by_depth_layout,
            outline: pipeline(&distance, "outline"),
            jump: pipeline(&distance, "jump"),
            signed_distance: pipeline(&distance, "signed_distance"),
            eroded: pipeline(&distance, "eroded"),
            outline_border: pipeline(&distance, "outline_border"),
            ink_contour: pipeline(&distance, "ink_contour"),
            dilate_depth: pipeline(&distance, "dilate_depth"),
            distance_layout,
            no_depth,
            no_distance,
            no_places,
            no_picture,
            no_tex,
            tex_cache: Mutex::new(RasterTexCache::new()),
        }
    }
}

impl Gpu {
    /// The kernels for clips in depth, built on first asking: a shader this long takes its time, which
    /// a frame with none should not have to wait for.
    pub fn depth_kernels(&self) -> Option<&Kernels> {
        self.depth
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(kernels) => Some(kernels),
                Err(error) => {
                    eprintln!("gauge-gpu: clips in depth stay on the CPU: {error}");
                    None
                }
            })
            .as_ref()
    }
}

/// What kind of light a [`Light`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind {
    Ambient = 0,
    Point = 1,
    Directional = 2,
    Environment = 3,
    /// Order-2 real Spherical Harmonics light with 27 linear RGB coefficients `[r0..r8, g0..g8, b0..b8]`
    /// evaluated against the unnormalized polynomial basis
    /// `[1, ny, nz, nx, nx*ny, ny*nz, 3*nz*nz - 1, nx*nz, nx*nx - ny*ny]`.
    Sh = 4,
    /// Cone-attenuated spotlight with 5 floats `[aim_x, aim_y, aim_z, cos_inner, cos_outer]`
    /// packed into `floats` with zero WGSL struct changes.
    Spot = 5,
}

/// A light, with the world measured from the eye.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    pub kind: LightKind,
    /// A point's place, or the way back along a directional's light.
    pub place: [f32; 3],
    pub color: [f32; 3],
    pub shadow: f32,
    /// A point's radius or a directional's spread.
    pub wide: f32,
}

/// How a scene is seen and lit, with the world measured from the eye.
#[derive(Clone, Debug)]
pub struct Seen {
    pub right: [f32; 3],
    pub down: [f32; 3],
    pub forward: [f32; 3],
    pub focal: f32,
    pub center: [f32; 2],
    /// How near is seen, in pixels.
    pub near: f32,
    pub lights: Vec<Light>,
    /// Where on a light of radius 1 each of its rays goes.
    pub spiral: Vec<[f32; 2]>,
    /// How far across each ray's share of a light of radius 1 is.
    pub share: f32,
    /// Per-clip PBR material parameters indexed by `clip_id`: `[roughness, metallic, emissive, 0.0]`.
    pub materials: Vec<[f32; 4]>,
    /// Order-2 Spherical Harmonics payloads `(light_index, [[r0..r8], [g0..g8], [b0..b8]])` for
    /// `LightKind::Sh` entries in `lights`, packed into `floats` with zero WGSL struct changes.
    pub sh_lights: Vec<(usize, [[f32; 9]; 3])>,
    /// Spotlight cone payloads `(light_index, [aim_x, aim_y, aim_z, cos_inner, cos_outer])` for
    /// `LightKind::Spot` entries in `lights`, packed into `floats`.
    pub spot_lights: Vec<(usize, [f32; 5])>,
}

/// A plane in the world, measured from the eye.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub origin: [f32; 3],
    pub normal: [f32; 3],
    /// What goes from a place on the plane, measured from its origin, to a picture's `u` and `v`.
    pub to_u: [f32; 3],
    pub to_v: [f32; 3],
    /// Which way its picture goes across and down, a unit long.
    pub across: [f32; 3],
    pub down: [f32; 3],
    /// How many of its pixels a pixel of the world is along each.
    pub per_across: f32,
    pub per_down: f32,
}

/// A clip's picture as what stands in a light's way.
pub struct Caster<'p> {
    /// Told apart from the clip being drawn, whose shadow does not fall on itself.
    pub clip: u32,
    pub picture: &'p Picture,
    /// Known to be opaque all over, which needs nothing read of it.
    pub opaque: bool,
    pub opacity: f32,
    pub crop: [f32; 4],
    /// A flat clip has one, and a solid's planes through its depth one each.
    pub planes: Vec<Plane>,
}

/// A light all around, and the picture it is.
pub struct Environment<'p> {
    pub light: usize,
    pub picture: &'p Picture,
}

/// GPU-resident lock-free tile-binned 3D mesh triangles ready for one or more simultaneous
/// shading/guide/AOV passes ([`Frame::raster_lit`], [`Frame::raster_guide`],
/// [`Frame::vis_emit_aovs`]).
///
/// The first of those passes in a frame walks the tile lists once into a 2x2 MSAA visibility
/// buffer (`vis_raster.wgsl`), which a clone shares, and every pass reads that: however many
/// passes are drawn of them, the lists are walked once.
#[derive(Clone)]
pub struct BinnedMeshes {
    tris: wgpu::Buffer,
    heads: wgpu::Buffer,
    nodes: wgpu::Buffer,
    textures: Option<wgpu::Buffer>,
    pub size: (u32, u32),
    tiles_x: u32,
    tile_shift: u32,
    stride: u32,
    /// How many floats the triangles take, before their part materials.
    tris_floats: usize,
    max_nodes: u32,
    part_mat_off: u32,
    part_mat_count: u32,
    /// Whether a material among them has a baked specular picture.
    baked_specular: bool,
    /// Whether a material among them has extended glTF 2.0 PBR maps.
    extended_mat: bool,
    /// Whether a material among them has `alphaMode=MASK`.
    masked: bool,
    /// The visibility buffer, once made: per pixel, row by row, the triangle each of its four
    /// subsamples sees, or `u32::MAX`, in as many bands of rows as bindings must hold it.
    vis: Arc<OnceLock<Vec<Band>>>,
    /// How many times the tile lists were walked.
    walks: Arc<AtomicU32>,
}

/// Rows `y0..y0 + rows` of a per-pixel buffer of the mesh passes.
///
/// A frame whose buffer one storage binding cannot hold (16 bytes a pixel for the visibility
/// buffer, 64 for the AOVs: a DCI 4K frame's visibility buffer alone is 141.6 MB, over the
/// 128 MiB some devices bind) is made in bands of rows that each fit, rather than not on the
/// GPU. A band is a whole number of 16-row workgroups but the frame's last, so no workgroup of
/// one runs into the next.
#[derive(Clone)]
struct Band {
    y0: u32,
    rows: u32,
    buffer: wgpu::Buffer,
}

/// What [`Frame::vis_emit_aovs`] made, on the GPU until [`Frame::read_surface_aovs`].
pub struct SurfaceAovsOnGpu {
    bands: Vec<Band>,
    pub size: (u32, u32),
}

impl SurfaceAovsOnGpu {
    /// Number of horizontal storage-buffer bands holding the 64-byte/pixel surface AOVs.
    #[inline]
    pub fn band_count(&self) -> usize {
        self.bands.len()
    }

    /// Inspect band `index` as `(y0, rows, storage_buffer)` for Zero-Copy GPU compute shaders.
    #[inline]
    pub fn band(&self, index: usize) -> Option<(u32, u32, &wgpu::Buffer)> {
        self.bands.get(index).map(|b| (b.y0, b.rows, &b.buffer))
    }
}

impl BinnedMeshes {
    /// How many times the tile lists of these triangles have been walked: one once any pass has
    /// been drawn of them, however many there are, and none before.
    #[cfg(test)]
    pub(crate) fn tile_walks(&self) -> u32 {
        self.walks.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
thread_local! {
    /// A smaller binding than the device's, for the mesh passes' per-pixel buffers on this
    /// thread: lets a test band a small frame.
    pub(crate) static BAND_BYTES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The most bytes a per-pixel buffer of the mesh passes may take in one band: what a storage
/// binding holds and a buffer may be.
fn band_bytes(gpu: &Gpu) -> u64 {
    let limits = gpu.device.limits();
    let most = whole_steps(
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size),
    );
    #[cfg(test)]
    let most = BAND_BYTES
        .with(|cell| cell.get())
        .map_or(most, |b| b.min(most));
    most
}

/// `most` bytes in whole buffer steps. A working buffer is made a whole number of steps long and
/// bound whole, so a band filled to a limit that is not one (Vulkan and DX12 give `2^31 - 1`)
/// would be bound a step past it, which the device refuses.
fn whole_steps(most: u64) -> u64 {
    if most < BUFFER_STEP {
        return most;
    }
    most / BUFFER_STEP * BUFFER_STEP
}

/// How many rows of `w` pixels of `per_pixel` bytes a band of at most `most` bytes holds: all
/// `h`, or else a whole number of 16-row workgroups, or `None` where not even 16 rows fit.
fn band_rows((w, h): (u32, u32), per_pixel: u64, most: u64) -> Option<u32> {
    let fit = most / (u64::from(w) * per_pixel);
    if fit >= u64::from(h) {
        return Some(h);
    }
    let rows = (fit / 16 * 16) as u32;
    (rows > 0).then_some(rows)
}

/// The bands of `rows` rows (the last maybe fewer) of rows `y0..y1`.
fn bands_of(y0: u32, y1: u32, rows: u32) -> impl Iterator<Item = (u32, u32)> {
    (y0..y1)
        .step_by(rows as usize)
        .map(move |at| (at, rows.min(y1 - at)))
}

/// Which AI-render guide pass [`Frame::raster_guide`] emits from a [`BinnedMeshes`] tile grid.
#[derive(Clone, Copy, Debug)]
pub enum GuideMode {
    /// Per-clip flat ID color matte (hard-edged when `hard` is true).
    Ids { hard: bool },
    /// Linearized nearness depth pass (`unit / (unit + ahead)`).
    Depth { near_unit: f32 },
    /// Camera-space unit surface normals encoded to `[0, 1]` linear RGB.
    Normals,
    /// Two-frame perspective-correct screen-space motion vectors.
    Motion {
        next_focal: f32,
        next_center: [f32; 2],
        next_near: f32,
        most_motion: f32,
    },
    /// Untextured neutral grey studio-shaded proxy clay pass (Workbench clay).
    Clay,
}

/// One stackless BVH node in a GPU [`MeshCaster`], in eye-relative coordinates.
#[derive(Clone, Copy, Debug)]
pub struct BvhBox {
    pub least: [f32; 3],
    pub most: [f32; 3],
    /// Leaf triangle range `[tri_start, tri_start + tri_count)` (`tri_count == 0` for interior).
    pub tri_start: u32,
    pub tri_count: u32,
    /// Next node index to jump to when a ray misses this AABB.
    pub after: u32,
}

/// A 3D mesh shadow caster encoded as a flat stackless BVH of eye-relative triangles.
#[derive(Clone, Debug)]
pub struct MeshCaster {
    pub clip: u32,
    pub opacity: f32,
    pub boxes: Vec<BvhBox>,
    /// Triangles as `[corner, edge1, edge2]` in eye-relative pixel coordinates.
    pub triangles: Vec<[[f32; 3]; 3]>,
}

/// A scene with what it reads made ready, for [`Frame::project`].
#[derive(Clone)]
pub struct Scene {
    seen: wgpu::Buffer,
    casters: wgpu::Buffer,
    floats: wgpu::Buffer,
    tables: wgpu::Buffer,
}

/// How a clip is drawn by [`Frame::project`].
pub struct Project<'p> {
    /// The picture, read at `by` of the size the plane has it at.
    pub picture: &'p Picture,
    pub by: f32,
    pub clip: u32,
    pub plane: Plane,
    /// The plane of its back, when it has a depth, and whether its picture is known to be opaque.
    pub back: Option<([f32; 3], bool)>,
    pub crop: [f32; 4],
    /// Its bevel, when it has one.
    pub bevel: Option<Bevel<'p>>,
}

/// A solid's bevel, in the pixels its picture is read at.
pub struct Bevel<'p> {
    pub distance: &'p Distance,
    pub width: f32,
    pub depth: f32,
    pub round: bool,
    /// How much wider across a pixel of its picture is than the mean of its sides, and narrower down.
    pub stretch: f32,
    /// As many steps as it asks of a ray to go through it, however little that goes across.
    pub least_steps: f32,
}

/// How far each pixel of a picture is from its outline, for a bevel.
#[derive(Clone)]
pub struct Distance {
    view: wgpu::TextureView,
}

/// Pictures of clips that cross, tiled in a `cols × rows` 2D grid, with how far off each is at
/// each pixel.
pub struct Layers {
    pictures: Picture,
    depths: wgpu::Texture,
    depths_view: wgpu::TextureView,
    w: u32,
    h: u32,
    cols: u32,
    rows: u32,
    laid: Vec<[u8; 16]>,
}

/// Where [`Frame::project`] writes how far off a clip is at each pixel.
#[derive(Clone)]
pub struct Depths {
    pub(super) texture: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) first_col: u32,
    pub(super) first_row: u32,
}

/// What a kernel of `distance.wgsl` writes.
enum DistanceOut<'v> {
    Places(&'v wgpu::TextureView),
    Distance(&'v wgpu::TextureView),
    Picture(&'v wgpu::TextureView),
}

impl Layers {
    fn tile_origin(&self, slot: u32) -> (u32, u32) {
        ((slot % self.cols) * self.w, (slot / self.cols) * self.h)
    }

    /// Those laid so far hide and are not drawn: what is behind one of them at a pixel is drawn
    /// by as much less of the pixel as it covers (`by_depth.wgsl`).
    pub fn hide(&mut self) {
        for layer in &mut self.laid {
            layer[8..12].copy_from_slice(&1u32.to_le_bytes());
        }
    }

    /// Where the next one's depth goes.
    pub fn next_depths(&self) -> Depths {
        let (first_col, first_row) = self.tile_origin(self.laid.len() as u32);
        Depths {
            texture: self.depths.clone(),
            view: self.depths_view.clone(),
            w: self.w,
            h: self.h,
            first_col,
            first_row,
        }
    }
}

fn push(out: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn push_whole(out: &mut Vec<u8>, values: &[u32]) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn push_way(out: &mut Vec<u8>, way: [f32; 3], last: f32) {
    push(out, &[way[0], way[1], way[2], last]);
}

fn aabb_union(a: ([f32; 3], [f32; 3]), b: ([f32; 3], [f32; 3])) -> ([f32; 3], [f32; 3]) {
    (
        [a.0[0].min(b.0[0]), a.0[1].min(b.0[1]), a.0[2].min(b.0[2])],
        [a.1[0].max(b.1[0]), a.1[1].max(b.1[1]), a.1[2].max(b.1[2])],
    )
}

fn aabb_half_area(least: [f32; 3], most: [f32; 3]) -> f32 {
    let dx = (most[0] - least[0]).max(0.0);
    let dy = (most[1] - least[1]).max(0.0);
    let dz = (most[2] - least[2]).max(0.0);
    dx * dy + dy * dz + dz * dx
}

struct TlasEntry {
    mesh: u32,
    root_bounds_f: u32,
    least: [f32; 3],
    most: [f32; 3],
    center: [f32; 3],
}

struct TlasNode {
    bounds_f: u32,
    mesh: u32,
    is_leaf: u32,
    after: u32,
}

/// Build an exact-SAH stackless top-level BVH (TLAS) over mesh root AABBs so shadow rays and
/// soft-shadow light beams prune whole groups of meshes in O(log M) instead of O(M).
fn build_mesh_tlas(
    entries: &mut [TlasEntry],
    mesh_floats: &mut Vec<u8>,
    cur_f: &mut u64,
    out: &mut Vec<TlasNode>,
) {
    if entries.is_empty() {
        return;
    }
    if entries.len() == 1 {
        let idx = out.len() as u32;
        out.push(TlasNode {
            bounds_f: entries[0].root_bounds_f,
            mesh: entries[0].mesh,
            is_leaf: 1,
            after: idx + 1,
        });
        return;
    }
    let mut bounds = (entries[0].least, entries[0].most);
    for entry in &entries[1..] {
        bounds = aabb_union(bounds, (entry.least, entry.most));
    }
    let my_idx = out.len();
    let bounds_f = *cur_f as u32;
    push(mesh_floats, &bounds.0);
    push(mesh_floats, &bounds.1);
    *cur_f += 6;
    out.push(TlasNode {
        bounds_f,
        mesh: 0,
        is_leaf: 0,
        after: 0,
    });

    let n = entries.len();
    let mut best_axis = 0usize;
    let mut best_split = n / 2;
    let mut best_cost = f32::INFINITY;
    let mut left_areas = vec![0.0f32; n];
    for axis in 0..3 {
        entries.sort_by(|a, b| a.center[axis].total_cmp(&b.center[axis]));
        let mut prefix = (entries[0].least, entries[0].most);
        left_areas[0] = aabb_half_area(prefix.0, prefix.1);
        for i in 1..(n - 1) {
            prefix = aabb_union(prefix, (entries[i].least, entries[i].most));
            left_areas[i] = aabb_half_area(prefix.0, prefix.1);
        }
        let mut suffix = (entries[n - 1].least, entries[n - 1].most);
        for split in (1..n).rev() {
            if split < n - 1 {
                suffix = aabb_union(suffix, (entries[split].least, entries[split].most));
            }
            let cost = split as f32 * left_areas[split - 1]
                + (n - split) as f32 * aabb_half_area(suffix.0, suffix.1);
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split = split;
            }
        }
    }
    entries.sort_by(|a, b| a.center[best_axis].total_cmp(&b.center[best_axis]));
    let (left, right) = entries.split_at_mut(best_split);
    build_mesh_tlas(left, mesh_floats, cur_f, out);
    build_mesh_tlas(right, mesh_floats, cur_f, out);
    out[my_idx].after = out.len() as u32;
}

/// How many u32s a picture's summed table takes.
fn table_size(w: u32, h: u32) -> u64 {
    u64::from(w + 1) * u64::from(h + 1)
}

impl Frame<'_> {
    /// A buffer the frame's kernels may read and write, whatever was in it.
    pub(super) fn working_buffer(&mut self, bytes: u64) -> wgpu::Buffer {
        let size = bytes.max(16).next_multiple_of(BUFFER_STEP);
        let kept = self.gpu.pool().buffers.get_mut(&size).and_then(Vec::pop);
        let buffer = kept.unwrap_or_else(|| {
            self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-depth"),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        self.used_buffers.push(buffer.clone());
        buffer
    }

    /// Run a kernel of `depth_prep.wgsl`, in `groups` of 64 invocations.
    fn prep(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        kernels: &Kernels,
        (picture, at): (&Picture, u64),
        (floats, table): (&wgpu::Buffer, &wgpu::Buffer),
        invocations: u32,
    ) {
        let mut uniforms = Vec::with_capacity(16);
        push_whole(&mut uniforms, &[picture.w, picture.h, at as u32, 0]);
        let buffer = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-uniforms"),
                contents: &uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-depth-prep"),
                layout: &kernels.prep_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&picture.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: floats.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: table.as_entire_binding(),
                    },
                ],
            });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-depth-prep"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(invocations.div_ceil(64), 1, 1);
    }

    /// Write `picture`'s summed table into `table` from `at`.
    fn make_table(
        &mut self,
        kernels: &Kernels,
        picture: &Picture,
        at: u64,
        (floats, table): (&wgpu::Buffer, &wgpu::Buffer),
    ) {
        self.prep(
            &kernels.table_rows,
            kernels,
            (picture, at),
            (floats, table),
            picture.h,
        );
        self.prep(
            &kernels.table_columns,
            kernels,
            (picture, at),
            (floats, table),
            picture.w + 1,
        );
    }

    /// Make ready what a scene reads: the pictures of what stands in a light's way, as far as its
    /// lights read them, how much light comes from those it has all around, and any 3D mesh BVH
    /// shadow casters.
    pub fn depth_scene(
        &mut self,
        seen: &Seen,
        casters: &[Caster<'_>],
        environments: &[Environment<'_>],
        meshes: &[MeshCaster],
    ) -> Option<Scene> {
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let reads_alpha = seen
            .lights
            .iter()
            .any(|light| light.shadow > 0.0 && light.wide <= 0.0);
        let reads_table = seen
            .lights
            .iter()
            .any(|light| light.shadow > 0.0 && light.wide > 0.0);
        // Two tables' worth to a light all around: what comes from each way, then what reaches each.
        let cells = 32u64 * 16 * 4;
        let mut float_at = cells * 2 * environments.len() as u64;
        let mut table_at = 0u64;
        let mut places = Vec::with_capacity(casters.len());
        for caster in casters {
            let (w, h) = (caster.picture.w, caster.picture.h);
            let alpha = float_at;
            if reads_alpha && !caster.opaque {
                float_at += u64::from(w) * u64::from(h);
            }
            let table = table_at;
            if reads_table && !caster.opaque {
                table_at += table_size(w, h);
            }
            places.push((alpha, table));
        }

        // Pack mesh BVH casters right after plane caster floats/tables, followed by a 2-level SAH
        // stackless TLAS over mesh root AABBs.
        let mesh_float_start = float_at;
        let mesh_table_start = table_at;
        let mut mesh_floats: Vec<u8> = Vec::new();
        let mut mesh_tables: Vec<u8> = Vec::new();
        let mut tlas_start = 0u32;
        let mut tlas_count = 0u32;
        if !meshes.is_empty() {
            // Reserve 4 u32s per mesh caster header at `mesh_table_start`.
            let header_u32s = meshes.len() as u64 * 4;
            let mut cur_f = mesh_float_start;
            let mut cur_t = mesh_table_start + header_u32s;
            let mut body_tables: Vec<u8> = Vec::new();
            let mut tlas_entries: Vec<TlasEntry> = Vec::with_capacity(meshes.len());
            for (mesh_index, mesh) in meshes.iter().enumerate() {
                let opacity_f = cur_f as u32;
                push(&mut mesh_floats, &[mesh.opacity]);
                cur_f += 1;

                let tri_base_f = cur_f as u32;
                for tri in &mesh.triangles {
                    for v in tri {
                        push(&mut mesh_floats, v);
                    }
                }
                cur_f += mesh.triangles.len() as u64 * 9;

                let box_start_t = cur_t as u32;
                let mut root_bounds_f = None;
                for b in &mesh.boxes {
                    let bounds_f = cur_f as u32;
                    if root_bounds_f.is_none() {
                        root_bounds_f = Some(bounds_f);
                    }
                    push(&mut mesh_floats, &b.least);
                    push(&mut mesh_floats, &b.most);
                    cur_f += 6;
                    push_whole(
                        &mut body_tables,
                        &[bounds_f, tri_base_f + b.tri_start * 9, b.tri_count, b.after],
                    );
                    cur_t += 4;
                }
                if let (Some(root_bounds_f), Some(root)) = (root_bounds_f, mesh.boxes.first()) {
                    tlas_entries.push(TlasEntry {
                        mesh: mesh_index as u32,
                        root_bounds_f,
                        least: root.least,
                        most: root.most,
                        center: [
                            0.5 * (root.least[0] + root.most[0]),
                            0.5 * (root.least[1] + root.most[1]),
                            0.5 * (root.least[2] + root.most[2]),
                        ],
                    });
                }
                push_whole(
                    &mut mesh_tables,
                    &[mesh.clip, box_start_t, mesh.boxes.len() as u32, opacity_f],
                );
            }
            if !tlas_entries.is_empty() {
                let mut tlas_nodes = Vec::with_capacity(tlas_entries.len() * 2);
                build_mesh_tlas(
                    &mut tlas_entries,
                    &mut mesh_floats,
                    &mut cur_f,
                    &mut tlas_nodes,
                );
                tlas_start = cur_t as u32;
                tlas_count = tlas_nodes.len() as u32;
                for node in &tlas_nodes {
                    push_whole(
                        &mut body_tables,
                        &[node.bounds_f, node.mesh, node.is_leaf, node.after],
                    );
                    cur_t += 4;
                }
            }
            mesh_tables.extend_from_slice(&body_tables);
            float_at = cur_f;
            table_at = cur_t;
        }

        let mat_float_start = float_at;
        let mat_count = seen.materials.len() as u32;
        float_at += u64::from(mat_count) * 4;

        let sh_float_start = float_at;
        let mut sh_offsets: Vec<(usize, u32)> = Vec::with_capacity(seen.sh_lights.len());
        let mut sh_floats: Vec<f32> = Vec::with_capacity(seen.sh_lights.len() * 27);
        for &(light_idx, coeffs) in &seen.sh_lights {
            sh_offsets.push((light_idx, float_at as u32));
            for ch in coeffs {
                sh_floats.extend_from_slice(&ch);
            }
            float_at += 27;
        }
        let spot_float_start = float_at;
        let mut spot_offsets: Vec<(usize, u32)> = Vec::with_capacity(seen.spot_lights.len());
        let mut spot_floats: Vec<f32> = Vec::with_capacity(seen.spot_lights.len() * 5);
        for &(light_idx, params) in &seen.spot_lights {
            spot_offsets.push((light_idx, float_at as u32));
            spot_floats.extend_from_slice(&params);
            float_at += 5;
        }

        let most = gpu.device.limits().max_storage_buffer_binding_size;
        if float_at * 4 > most || table_at * 4 > most {
            return None;
        }
        let floats = self.working_buffer(float_at * 4);
        let tables = self.working_buffer(table_at * 4);
        if !mesh_floats.is_empty() {
            gpu.queue
                .write_buffer(&floats, mesh_float_start * 4, &mesh_floats);
        }
        if !seen.materials.is_empty() {
            gpu.queue.write_buffer(
                &floats,
                mat_float_start * 4,
                bytemuck::cast_slice(&seen.materials),
            );
        }
        if !sh_floats.is_empty() {
            gpu.queue.write_buffer(
                &floats,
                sh_float_start * 4,
                bytemuck::cast_slice(&sh_floats),
            );
        }
        if !spot_floats.is_empty() {
            gpu.queue.write_buffer(
                &floats,
                spot_float_start * 4,
                bytemuck::cast_slice(&spot_floats),
            );
        }
        if !mesh_tables.is_empty() {
            gpu.queue
                .write_buffer(&tables, mesh_table_start * 4, &mesh_tables);
        }
        for (place, environment) in environments.iter().enumerate() {
            let at = place as u64 * cells * 2;
            let both = (&floats, &tables);
            let picture = (environment.picture, at);
            self.prep(&kernels.radiance, kernels, picture, both, 32 * 16);
            self.prep(&kernels.irradiance, kernels, picture, both, 32 * 16);
        }
        let mut stand_ins = Vec::new();
        let mut count = 0u32;
        for (caster, (alpha, table)) in casters.iter().zip(&places) {
            let (w, h) = (caster.picture.w, caster.picture.h);
            if !caster.opaque {
                let both = (&floats, &tables);
                if reads_alpha {
                    let at = (caster.picture, *alpha);
                    self.prep(&kernels.alpha_of, kernels, at, both, h);
                }
                if reads_table {
                    self.make_table(kernels, caster.picture, *table, both);
                }
            }
            for plane in &caster.planes {
                count += 1;
                push_whole(
                    &mut stand_ins,
                    &[
                        caster.clip,
                        u32::from(caster.opaque),
                        *alpha as u32,
                        *table as u32,
                        w,
                        h,
                        u32::from(reads_table && !caster.opaque),
                        0,
                    ],
                );
                push(&mut stand_ins, &caster.crop);
                push_way(&mut stand_ins, plane.origin, caster.opacity);
                push_way(&mut stand_ins, plane.normal, 0.0);
                push_way(&mut stand_ins, plane.to_u, 0.0);
                push_way(&mut stand_ins, plane.to_v, 0.0);
                push_way(&mut stand_ins, plane.across, plane.per_across);
                push_way(&mut stand_ins, plane.down, plane.per_down);
            }
        }
        if stand_ins.is_empty() {
            stand_ins.resize(144, 0);
        }
        let mut scene = Vec::with_capacity(448 + seen.lights.len() * 48);
        push_way(&mut scene, seen.right, seen.focal);
        push_way(&mut scene, seen.down, seen.center[0]);
        push_way(&mut scene, seen.forward, seen.center[1]);
        push_whole(
            &mut scene,
            &[
                seen.lights.len() as u32,
                count,
                meshes.len() as u32,
                mesh_table_start as u32,
            ],
        );
        push_whole(
            &mut scene,
            &[tlas_start, tlas_count, mat_float_start as u32, mat_count],
        );
        push(&mut scene, &[seen.near, seen.share, 0.0, 0.0]);
        for on in &seen.spiral {
            push(&mut scene, on);
        }
        for (index, light) in seen.lights.iter().enumerate() {
            push_way(&mut scene, light.place, light.shadow);
            push_way(&mut scene, light.color, light.wide);
            if light.kind == LightKind::Sh || light.kind == LightKind::Spot {
                let offsets = if light.kind == LightKind::Sh {
                    &sh_offsets
                } else {
                    &spot_offsets
                };
                let off = offsets
                    .iter()
                    .find(|&&(li, _)| li == index)
                    .map(|&(_, o)| o);
                push_whole(
                    &mut scene,
                    &[
                        light.kind as u32,
                        off.unwrap_or(0),
                        u32::from(off.is_some()),
                        0,
                    ],
                );
            } else {
                let table = environments
                    .iter()
                    .position(|environment| environment.light == index);
                // Unconvolved radiance sits at `place * cells * 2`; diffuse irradiance sits at `+ cells`.
                let rad_at = table.map_or(0, |place| place as u64 * cells * 2);
                let at = table.map_or(0, |place| place as u64 * cells * 2 + cells);
                push_whole(
                    &mut scene,
                    &[
                        light.kind as u32,
                        at as u32,
                        u32::from(table.is_some()),
                        rad_at as u32,
                    ],
                );
            }
        }
        if seen.lights.is_empty() {
            scene.resize(scene.len() + 48, 0);
        }
        let init = |label: &str, contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        Some(Scene {
            seen: init("gauge-depth-scene", &scene),
            casters: init("gauge-depth-casters", &stand_ins),
            floats,
            tables,
        })
    }

    /// Draw a clip in depth on a picture of `size`, transparent around it, writing how far off it is at
    /// each pixel to `depths` when asked to.
    pub fn project(
        &mut self,
        scene: &Scene,
        clip: &Project<'_>,
        size: (u32, u32),
        depths: Option<&Depths>,
    ) -> Option<Picture> {
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let picture = clip.picture;
        let own = match clip.back {
            Some((_, false)) => {
                let table = self.working_buffer(table_size(picture.w, picture.h) * 4);
                let floats = self.working_buffer(16);
                self.make_table(kernels, picture, 0, (&floats, &table));
                table
            }
            _ => self.working_buffer(16),
        };
        let summed = matches!(clip.back, Some((_, false)));
        let plane = &clip.plane;
        let mut uniforms = Vec::with_capacity(192);
        push_whole(
            &mut uniforms,
            &[
                size.0,
                size.1,
                picture.w,
                picture.h,
                clip.clip,
                u32::from(depths.is_some()),
                depths.map_or(0, |depths| depths.first_row),
                u32::from(summed),
            ],
        );
        push(&mut uniforms, &clip.crop);
        push_way(&mut uniforms, plane.origin, clip.by);
        push_way(
            &mut uniforms,
            clip.back.map_or(plane.origin, |back| back.0),
            0.0,
        );
        push_way(&mut uniforms, plane.normal, 0.0);
        push_way(
            &mut uniforms,
            plane.across,
            clip.bevel.as_ref().map_or(0.0, |bevel| bevel.least_steps),
        );
        push_way(&mut uniforms, plane.down, 0.0);
        push_way(&mut uniforms, plane.to_u, 0.0);
        push_way(&mut uniforms, plane.to_v, 0.0);
        let numbers = clip.bevel.as_ref().map_or([0.0, 0.0, 0.0, 1.0], |bevel| {
            [
                bevel.width,
                bevel.depth,
                f32::from(u8::from(bevel.round)),
                bevel.stretch,
            ]
        });
        push(&mut uniforms, &numbers);
        push_whole(
            &mut uniforms,
            &[depths.map_or(0, |depths| depths.first_col), 0, 0, 0],
        );
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-uniforms"),
                contents: &uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let out = self.take(size.0, size.1);
        let depth = depths.map_or(&kernels.no_depth, |depths| &depths.view);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-depth"),
            layout: &kernels.project_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&picture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scene.seen.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: scene.casters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: scene.floats.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: scene.tables.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: own.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(
                        clip.bevel
                            .as_ref()
                            .map_or(&kernels.no_distance, |bevel| &bevel.distance.view),
                    ),
                },
            ],
        });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-depth"),
                timestamp_writes: None,
            });
        pass.set_pipeline(if clip.back.is_some() {
            &kernels.solid
        } else {
            &kernels.flat
        });
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(size.0.div_ceil(16), size.1.div_ceil(16), 1);
        drop(pass);
        Some(out)
    }

    /// Deferred GPU shading for a tight-cropped 3D mesh G-buffer (`albedo` RGBA32F + `gbuf`
    /// `(nx, ny, nz, ahead)` RGBA32F) anchored at canvas pixel `origin`, evaluating all scene
    /// lights, plane + mesh BVH shadows, and environment IBL on GPU.
    ///
    /// Uploads `albedo` and `gbuf` directly as read-only textures (avoiding extra VRAM copies).
    /// Pass [`BATCHED_CLIP`] for `clip` when shading a combined multi-mesh Z-buffered G-buffer.
    #[expect(
        clippy::too_many_arguments,
        reason = "deferred mesh shading binds scene, cropped albedo/gbuf images, origin, clip id, canvas size, and optional depth target"
    )]
    pub fn shade_gbuffer(
        &mut self,
        scene: &Scene,
        albedo: &Image,
        gbuf: &Image,
        origin: (u32, u32),
        clip: u32,
        size: (u32, u32),
        depths: Option<&Depths>,
    ) -> Option<Picture> {
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let (aw, ah) = (albedo.w as u32, albedo.h as u32);
        let albedo_tex = self.upload(
            WORKING_FORMAT,
            (aw, ah),
            bytemuck::cast_slice(&albedo.px),
            aw * 16,
        );
        let gbuf_tex = self.upload(
            WORKING_FORMAT,
            (aw, ah),
            bytemuck::cast_slice(&gbuf.px),
            aw * 16,
        );
        let albedo_view = albedo_tex.create_view(&Default::default());
        let gbuf_view = gbuf_tex.create_view(&Default::default());
        let own = self.working_buffer(16);
        let mut uniforms = Vec::with_capacity(192);
        push_whole(
            &mut uniforms,
            &[
                size.0,
                size.1,
                aw,
                ah,
                clip,
                u32::from(depths.is_some()),
                depths.map_or(0, |d| d.first_row),
                0,
            ],
        );
        push(
            &mut uniforms,
            &[
                origin.0 as f32,
                origin.1 as f32,
                (origin.0 + aw) as f32,
                (origin.1 + ah) as f32,
            ],
        );
        uniforms.resize(176, 0);
        push_whole(&mut uniforms, &[depths.map_or(0, |d| d.first_col), 0, 0, 0]);
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-gbuffer-uniforms"),
                contents: &uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let out = self.take(size.0, size.1);
        let depth_view = depths.map_or(&kernels.no_depth, |d| &d.view);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-gbuffer"),
            layout: &kernels.project_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scene.seen.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: scene.casters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: scene.floats.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: scene.tables.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: own.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&gbuf_view),
                },
            ],
        });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-gbuffer"),
                timestamp_writes: None,
            });
        pass.set_pipeline(&kernels.gbuffer);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(size.0.div_ceil(16), size.1.div_ceil(16), 1);
        drop(pass);
        Some(out)
    }

    /// Upload projected 3D triangles (plus optional packed mipmapped glTF albedo textures) and
    /// build lock-free screen-tile linked lists on GPU, a tile `1 << tile_shift` pixels wide
    /// (one of [`RASTER_TILE_SHIFTS`], as [`raster_tile_shift`] picks): `tiles` is `(tile_shift,
    /// max_nodes)`.
    ///
    /// `max_nodes` must be at least the sum of `(tx1 - tx0 + 1) * (ty1 - ty0 + 1)` across all
    /// triangles, in tiles of that width, so `raster_bin` cannot overflow. When `textures` has a non-zero `cache_key`, its
    /// immutable GPU storage buffer is reused across frames from a bounded LRU cache.
    /// `part_materials` go into the same buffer right after the triangles, each laid out as
    /// [`RASTER_MATERIAL_FLOATS`] says.
    pub fn bin_meshes(
        &mut self,
        tris: &[f32],
        stride: u32,
        size: (u32, u32),
        (tile_shift, max_nodes): (u32, u32),
        textures: Option<(&[u32], u64)>,
        part_materials: &[[f32; RASTER_MATERIAL_FLOATS]],
    ) -> Option<BinnedMeshes> {
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let (w, h) = (size.0.max(1), size.1.max(1));
        let [widest, .., narrowest] = RASTER_TILE_SHIFTS;
        let tile_shift = tile_shift.clamp(narrowest, widest);
        let tiles_x = w.div_ceil(1 << tile_shift);
        let tiles_y = h.div_ceil(1 << tile_shift);
        let tile_count = tiles_x * tiles_y;
        let stride = stride.max(RASTER_STRIDE);
        let num_tris = (tris.len() / stride as usize) as u32;
        let max_nodes = max_nodes.max(1);
        if part_materials.len() >= (1 << 19) {
            return None;
        }
        let part_mat_off = tris.len() as u32;
        let part_mat_count = if tris.is_empty() {
            0
        } else {
            part_materials.len() as u32
        };

        let most = gpu.device.limits().max_storage_buffer_binding_size;
        let tris_bytes: &[u8] = if tris.is_empty() {
            bytemuck::cast_slice(&[0.0f32; 4])
        } else {
            bytemuck::cast_slice(tris)
        };
        let mat_bytes: &[u8] = bytemuck::cast_slice(part_materials);
        let total_tris_bytes = if tris.is_empty() {
            tris_bytes.len() as u64
        } else {
            (tris_bytes.len() + mat_bytes.len()) as u64
        };
        let heads_bytes = u64::from(tile_count + 1) * 4;
        let nodes_bytes = u64::from(max_nodes) * 8;
        if total_tris_bytes > most || heads_bytes > most || nodes_bytes > most {
            return None;
        }
        let tex_buf = match textures {
            Some((words, key)) if !words.is_empty() => {
                let bytes: &[u8] = bytemuck::cast_slice(words);
                if bytes.len() as u64 > most {
                    return None;
                }
                if key != 0 {
                    let mut cache = kernels.tex_cache.lock().unwrap_or_else(|e| e.into_inner());
                    Some(cache.get_or_upload(&gpu.device, key, bytes))
                } else {
                    let buf = self.working_buffer(bytes.len() as u64);
                    gpu.queue.write_buffer(&buf, 0, bytes);
                    Some(buf)
                }
            }
            _ => None,
        };
        let tris_buf = self.working_buffer(total_tris_bytes);
        gpu.queue.write_buffer(&tris_buf, 0, tris_bytes);
        if !tris.is_empty() && !mat_bytes.is_empty() {
            gpu.queue
                .write_buffer(&tris_buf, tris_bytes.len() as u64, mat_bytes);
        }
        let heads = self.working_buffer(heads_bytes);
        let nodes = self.working_buffer(nodes_bytes);

        let mut uniforms = Vec::with_capacity(32);
        push_whole(
            &mut uniforms,
            &[
                w, h, tiles_x, tiles_y, num_tris, max_nodes, tile_count, stride, tile_shift, 0, 0,
                0,
            ],
        );
        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-raster-bin-u"),
                contents: &uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-raster-bin"),
            layout: &kernels.raster_bin_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tris_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: heads.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: nodes.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-raster-clear"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.raster_clear);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((tile_count + 1).div_ceil(64), 1, 1);
        }
        if num_tris > 0 {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-raster-bin"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.raster_bin);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(num_tris.div_ceil(64), 1, 1);
        }
        Some(BinnedMeshes {
            tris: tris_buf,
            heads,
            nodes,
            textures: tex_buf,
            size: (w, h),
            tiles_x,
            tile_shift,
            stride,
            tris_floats: tris.len(),
            max_nodes,
            part_mat_off,
            part_mat_count,
            baked_specular: part_mat_count > 0 && part_materials.iter().any(|slot| slot[8] > 0.5),
            extended_mat: part_mat_count > 0
                && part_materials
                    .iter()
                    .any(|slot| (((slot[7] + 0.5) as u32) & 8) != 0),
            masked: part_mat_count > 0
                && part_materials
                    .iter()
                    .any(|slot| (((slot[7] + 0.5) as u32) & 4) != 0),
            vis: Arc::default(),
            walks: Arc::default(),
        })
    }

    /// The visibility buffer of `binned`, made the first time a pass of them asks for it.
    fn visibility(&mut self, binned: &BinnedMeshes) -> Option<Vec<Band>> {
        if let Some(vis) = binned.vis.get() {
            return Some(vis.clone());
        }
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let (w, h) = binned.size;
        let rows = band_rows((w, h), 16, band_bytes(gpu))?;
        let tex = binned.textures.as_ref().unwrap_or(&kernels.no_tex);
        let pipeline = if binned.masked {
            kernels.vis_raster_masked.get_or_init(|| {
                lazy_pipeline(
                    gpu,
                    "vis_raster_masked",
                    masked_vis_raster_source(),
                    &kernels.vis_pipeline_layout,
                    "vis_raster",
                )
            })
        } else {
            &kernels.vis_raster
        };
        let mut bands = Vec::new();
        for (y0, rows) in bands_of(0, h, rows) {
            let buffer = self.working_buffer(u64::from(w) * u64::from(rows) * 16);
            let mut uniforms = Vec::with_capacity(48);
            push_whole(
                &mut uniforms,
                &[
                    w,
                    h,
                    binned.tiles_x,
                    binned.stride,
                    binned.max_nodes,
                    binned.tile_shift,
                    binned.part_mat_off,
                    binned.part_mat_count,
                    y0,
                    0,
                    0,
                    0,
                ],
            );
            let u_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-vis-raster-u"),
                    contents: &uniforms,
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-vis-raster"),
                layout: &kernels.vis_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: binned.tris.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: binned.heads.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: binned.nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: tex.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buffer.as_entire_binding(),
                    },
                ],
            });
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-vis-raster"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), rows.div_ceil(16), 1);
            drop(pass);
            bands.push(Band { y0, rows, buffer });
        }
        binned.walks.fetch_add(1, Ordering::Relaxed);
        Some(binned.vis.get_or_init(|| bands).clone())
    }

    /// Shade all GPU-binned 3D meshes at 2×2 MSAA (with direct lighting, hard/soft BVH shadows,
    /// environment IBL, and per-subsample multi-mesh silhouettes): `shade_pbr` of what the
    /// visibility buffer says each subsample sees, built with only the material features these
    /// triangles have (`shade_pbr_{basic,baked,ext}`).
    pub fn raster_lit(
        &mut self,
        binned: &BinnedMeshes,
        scene: &Scene,
        depths: Option<&Depths>,
    ) -> Option<Picture> {
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let vis = self.visibility(binned)?;
        let (w, h) = binned.size;
        let mut uniforms = Vec::with_capacity(192);
        push_whole(
            &mut uniforms,
            &[
                w,
                h,
                binned.tiles_x,
                binned.stride,
                BATCHED_CLIP,
                u32::from(depths.is_some()),
                depths.map_or(0, |d| d.first_row),
                0,
            ],
        );
        uniforms.resize(176, 0);
        push_whole(
            &mut uniforms,
            &[
                depths.map_or(0, |d| d.first_col),
                binned.part_mat_off,
                binned.part_mat_count,
                0,
            ],
        );
        let out = self.take(w, h);
        let depth_view = depths.map_or(&kernels.no_depth, |d| &d.view);
        let tex_binding = binned.textures.as_ref().unwrap_or(&kernels.no_tex);
        let pipeline = if binned.extended_mat {
            kernels.shade_pbr_ext.get_or_init(|| {
                lazy_pipeline(
                    gpu,
                    "shade_pbr_ext",
                    extended_depth_source(),
                    &kernels.shade_pbr_layout,
                    "shade_pbr",
                )
            })
        } else if binned.baked_specular {
            kernels.shade_pbr_baked.get_or_init(|| {
                lazy_pipeline(
                    gpu,
                    "shade_pbr_baked",
                    baked_depth_source(),
                    &kernels.shade_pbr_layout,
                    "shade_pbr",
                )
            })
        } else {
            &kernels.shade_pbr_basic
        };
        for band in &vis {
            uniforms[188..192].copy_from_slice(&band.y0.to_le_bytes());
            let u_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-raster-lit-u"),
                    contents: &uniforms,
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let group0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-raster-lit-0"),
                layout: &kernels.raster_project_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&out.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scene.seen.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: scene.casters.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: scene.floats.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: scene.tables.as_entire_binding(),
                    },
                ],
            });
            let group1 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-raster-lit-1"),
                layout: &kernels.raster_read_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: binned.tris.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: band.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tex_binding.as_entire_binding(),
                    },
                ],
            });
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-shade-pbr"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group0, &[]);
            pass.set_bind_group(1, &group1, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), band.rows.div_ceil(16), 1);
        }
        Some(out)
    }

    /// An AI-render guide pass (`Ids`, `Depth`, `Normals`, `Clay`, or `Motion`) of a
    /// [`BinnedMeshes`] tile grid on GPU, made of its visibility buffer.
    pub fn raster_guide(
        &mut self,
        binned: &BinnedMeshes,
        seen: &Seen,
        mode: GuideMode,
        id_colors: &[[f32; 4]],
        depths: Option<&Depths>,
    ) -> Option<Picture> {
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let vis = self.visibility(binned)?;
        let (w, h) = binned.size;
        let (mode_id, near_unit, next_focal, next_cx, next_cy, next_near, most_motion, hard) =
            match mode {
                GuideMode::Ids { hard } => (0u32, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, hard),
                GuideMode::Depth { near_unit } => (1u32, near_unit, 1.0, 0.0, 0.0, 0.0, 1.0, false),
                GuideMode::Normals => (2u32, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, false),
                GuideMode::Motion {
                    next_focal,
                    next_center,
                    next_near,
                    most_motion,
                } => (
                    3u32,
                    1.0,
                    next_focal,
                    next_center[0],
                    next_center[1],
                    next_near,
                    most_motion,
                    false,
                ),
                GuideMode::Clay => (4u32, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, false),
            };
        let mut uniforms = Vec::with_capacity(128);
        push_whole(
            &mut uniforms,
            &[
                w,
                h,
                0,
                binned.stride,
                mode_id,
                u32::from(depths.is_some()),
                depths.map_or(0, |d| d.first_row),
                depths.map_or(0, |d| d.first_col),
            ],
        );
        push_way(&mut uniforms, seen.right, seen.focal);
        push_way(&mut uniforms, seen.down, seen.center[0]);
        push_way(&mut uniforms, seen.forward, seen.center[1]);
        push(&mut uniforms, &[near_unit, next_focal, next_cx, next_cy]);
        push(
            &mut uniforms,
            &[next_near, most_motion, if hard { 1.0 } else { 0.0 }, 0.0],
        );
        let color_slice: &[[f32; 4]] = if id_colors.is_empty() {
            &[[0.0; 4]]
        } else {
            id_colors
        };
        let color_bytes = bytemuck::cast_slice(color_slice);
        let color_buf = self.working_buffer(color_bytes.len() as u64);
        gpu.queue.write_buffer(&color_buf, 0, color_bytes);

        let out = self.take(w, h);
        let depth_view = depths.map_or(&kernels.no_depth, |d| &d.view);
        for band in &vis {
            uniforms[8..12].copy_from_slice(&band.y0.to_le_bytes());
            let u_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-raster-guide-u"),
                    contents: &uniforms,
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-raster-guide"),
                layout: &kernels.raster_guide_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: binned.tris.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: band.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: color_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&out.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-raster-guide"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.raster_guide);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), band.rows.div_ceil(16), 1);
        }
        Some(out)
    }

    /// Every lossless AOV of a [`BinnedMeshes`] tile grid from one read of its visibility buffer
    /// (`vis_emit.wgsl`): depth, camera-space normals, unclamped motion, world and canonical
    /// places in 32-bit floats and entity, primitive and triangle numbers in 32-bit integers, as
    /// [`gauge_raster::zbuf::SurfacePixel`] says, made on the CPU by
    /// [`gauge_raster::zbuf::surface_aovs`]. Read them back with [`Frame::read_surface_aovs`].
    ///
    /// `canonical` holds [`gauge_raster::zbuf::CANON_FLOATS`] floats for each of the binned
    /// triangles, in their order; motion is known where the triangles carry next-frame corners
    /// and `camera` has a next frame.
    pub fn vis_emit_aovs(
        &mut self,
        binned: &BinnedMeshes,
        canonical: Option<&[f32]>,
        camera: &gauge_raster::zbuf::SurfaceCamera,
    ) -> Option<SurfaceAovsOnGpu> {
        use gauge_raster::zbuf::{CANON_FLOATS, SURFACE_AOV_WORDS};
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let (w, h) = binned.size;
        let most = band_bytes(gpu);
        let rows = band_rows((w, h), SURFACE_AOV_WORDS as u64 * 4, most)?;
        let canonical = canonical.filter(|c| !c.is_empty());
        if canonical.is_some_and(|c| (c.len() * 4) as u64 > most) {
            return None;
        }
        if let Some(c) = canonical {
            let triangles = binned.tris_floats / binned.stride as usize;
            if c.len() != triangles * CANON_FLOATS {
                return None;
            }
        }
        let vis = self.visibility(binned)?;
        let canon = match canonical {
            Some(c) => {
                let buffer = self.working_buffer((c.len() * 4) as u64);
                gpu.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(c));
                buffer
            }
            None => kernels.no_tex.clone(),
        };
        let motion = (binned.stride == RASTER_MOTION_STRIDE
            || binned.stride == RASTER_ALBEDO_MOTION_STRIDE)
            && camera.next.is_some();
        let next = camera.next.unwrap_or(gauge_raster::zbuf::NextCamera {
            focal: 1.0,
            center: [0.0; 2],
            near: 0.0,
        });
        let mut uniforms = Vec::with_capacity(112);
        push_whole(
            &mut uniforms,
            &[
                w,
                h,
                binned.stride,
                u32::from(motion) | u32::from(canonical.is_some()) << 1,
            ],
        );
        push_way(&mut uniforms, camera.right, camera.focal);
        push_way(&mut uniforms, camera.down, camera.center[0]);
        push_way(&mut uniforms, camera.forward, camera.center[1]);
        push_way(&mut uniforms, camera.eye, 1.0 / camera.height);
        push(
            &mut uniforms,
            &[next.focal, next.center[0], next.center[1], next.near],
        );
        let pipeline = kernels.vis_emit.get_or_init(|| {
            lazy_pipeline(
                gpu,
                "vis_emit_aovs",
                vis_emit_source(),
                &kernels.vis_emit_pipeline_layout,
                "vis_emit_aovs",
            )
        });
        let words = SURFACE_AOV_WORDS as u64;
        let mut bands = Vec::new();
        // The visibility buffer's bands are whole 16-row workgroups but the last, and so are these,
        // so each lies within one of them.
        for seen in &vis {
            for (y0, rows) in bands_of(seen.y0, seen.y0 + seen.rows, rows) {
                let buffer = self.working_buffer(u64::from(w) * u64::from(rows) * words * 4);
                uniforms.truncate(96);
                push_whole(&mut uniforms, &[seen.y0, y0, 0, 0]);
                let u_buf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("gauge-vis-emit-u"),
                        contents: &uniforms,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gauge-vis-emit"),
                    layout: &kernels.vis_emit_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: binned.tris.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: seen.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: canon.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: buffer.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = self
                    .encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-vis-emit"),
                        timestamp_writes: None,
                    });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(w.div_ceil(16), rows.div_ceil(16), 1);
                drop(pass);
                bands.push(Band { y0, rows, buffer });
            }
        }
        Some(SurfaceAovsOnGpu {
            bands,
            size: (w, h),
        })
    }

    /// Submit the frame and read back the visibility buffer of `binned`, made now if no pass has
    /// made it yet, as [`gauge_raster::zbuf::visibility`] makes it on the CPU: per pixel, row by
    /// row, the triangle each of its four subsamples sees, in reading order, or `u32::MAX`.
    pub fn read_visibility(mut self, binned: &BinnedMeshes) -> Option<Vec<u32>> {
        let bands = self.visibility(binned)?;
        self.read_bands(binned.size.0, &bands, 16)
    }

    /// Submit the frame and read back what [`Frame::vis_emit_aovs`] made.
    pub fn read_surface_aovs(
        mut self,
        aovs: &SurfaceAovsOnGpu,
    ) -> Option<gauge_raster::zbuf::SurfaceAovs> {
        let (w, h) = aovs.size;
        let words = self.read_bands(
            w,
            &aovs.bands,
            gauge_raster::zbuf::SURFACE_AOV_WORDS as u64 * 4,
        )?;
        Some(gauge_raster::zbuf::SurfaceAovs {
            w: w as usize,
            h: h as usize,
            words,
        })
    }

    /// Submit the frame and read back `bands` of `w` pixels of `per_pixel` bytes, one after the
    /// other, as 32-bit words: each through a buffer of its own, which a device must be able to
    /// make as a band is no bigger than [`band_bytes`].
    fn read_bands(&mut self, w: u32, bands: &[Band], per_pixel: u64) -> Option<Vec<u32>> {
        let stagings: Vec<_> = bands
            .iter()
            .map(|band| {
                let bytes = u64::from(w) * u64::from(band.rows) * per_pixel;
                let staging = self.staging(bytes);
                self.encoder
                    .copy_buffer_to_buffer(&band.buffer, 0, &staging, 0, bytes);
                (staging, bytes as usize)
            })
            .collect();
        let count = stagings.len();
        let mut words = Vec::new();
        for (at, (staging, bytes)) in stagings.into_iter().enumerate() {
            let read = |data: &[u8]| {
                data[..bytes]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect::<Vec<u32>>()
            };
            words.extend(if at + 1 == count {
                self.submit_and_map(staging, read)?
            } else {
                self.read_midway(staging, read)?
            });
        }
        Some(words)
    }

    /// Run a kernel of `distance.wgsl`.
    fn distance_pass(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        (picture, step): (&Picture, u32),
        (crop, far): ([f32; 4], [f32; 4]),
        read_in: Option<&wgpu::TextureView>,
        out: DistanceOut<'_>,
    ) {
        let gpu = self.gpu;
        let Some(kernels) = gpu.depth_kernels() else {
            return;
        };
        let mut uniforms = Vec::with_capacity(48);
        push_whole(&mut uniforms, &[picture.w, picture.h, step, 0]);
        push(&mut uniforms, &crop);
        push(&mut uniforms, &far);
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-uniforms"),
                contents: &uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let (places, distance, taken_in) = match out {
            DistanceOut::Places(places) => (places, &kernels.no_distance, &kernels.no_picture),
            DistanceOut::Distance(distance) => (&kernels.no_places, distance, &kernels.no_picture),
            DistanceOut::Picture(picture) => (&kernels.no_places, &kernels.no_distance, picture),
        };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-distance"),
            layout: &kernels.distance_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                view(1, &picture.view),
                view(2, read_in.unwrap_or(&gpu.dummy)),
                view(3, places),
                view(4, distance),
                view(5, taken_in),
            ],
        });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-distance"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(picture.w.div_ceil(16), picture.h.div_ceil(16), 1);
    }

    /// How far each pixel of `picture` is from the outline of its alpha within `crop`, by `jumps` from
    /// `bevel::distance_field`, out to `far`.
    pub fn distance(
        &mut self,
        picture: &Picture,
        crop: [f32; 4],
        jumps: &[u32],
        far: f32,
        stretch: f32,
    ) -> Option<Distance> {
        let key = picture
            .kept
            .as_ref()
            .map(|kept| format!("{kept}|distance|{crop:?}|{jumps:?}|{far}|{stretch}"));
        if let Some(key) = &key {
            // One this frame is making is there for its own later commands.
            let making = self.fields_to_keep.iter().find(|(made, ..)| made == key);
            if let Some((.., distance)) = making {
                return Some(distance.clone());
            }
            if let Some(Kept::Distance(distance)) = self.gpu.kept().get(key) {
                return Some(distance);
            }
        }
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let working = |frame: &mut Self, format| {
            let key = (picture.w, picture.h, format, usage);
            let texture = frame.gpu.texture(key);
            frame.used.push((key, texture.clone()));
            texture.create_view(&Default::default())
        };
        // A picture that stays has a field that stays, in a texture of its own.
        let bytes = picture.w as usize * picture.h as usize * 4;
        let keep = key
            .as_deref()
            .filter(|key| self.gpu.kept().wants(key, bytes));
        let distance = match keep {
            Some(_) => gpu
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("gauge-kept-distance"),
                    size: wgpu::Extent3d {
                        width: picture.w,
                        height: picture.h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default()),
            None => working(self, wgpu::TextureFormat::R32Float),
        };
        let mut read = working(self, wgpu::TextureFormat::Rg32Float);
        let mut write = working(self, wgpu::TextureFormat::Rg32Float);
        let numbers = (crop, [far, 0.0, stretch, 1.0 / stretch]);
        self.distance_pass(
            &kernels.outline,
            (picture, 0),
            numbers,
            None,
            DistanceOut::Places(&read),
        );
        for jump in jumps {
            self.distance_pass(
                &kernels.jump,
                (picture, *jump),
                numbers,
                Some(&read),
                DistanceOut::Places(&write),
            );
            std::mem::swap(&mut read, &mut write);
        }
        self.distance_pass(
            &kernels.signed_distance,
            (picture, 0),
            numbers,
            Some(&read),
            DistanceOut::Distance(&distance),
        );
        let distance = Distance { view: distance };
        if let Some(key) = keep {
            self.fields_to_keep
                .push((key.to_owned(), bytes, distance.clone()));
        }
        Some(distance)
    }

    /// `picture` with its outline taken in by `inset` pixels.
    pub fn eroded(
        &mut self,
        picture: &Picture,
        distance: &Distance,
        inset: f32,
    ) -> Option<Picture> {
        let kernels = self.gpu.depth_kernels()?;
        let out = self.take(picture.w, picture.h);
        self.distance_pass(
            &kernels.eroded,
            (picture, 0),
            ([0.0; 4], [0.0, inset, 1.0, 1.0]),
            Some(&distance.view),
            DistanceOut::Picture(&out.view),
        );
        Some(out)
    }

    /// `picture` composited over an anti-aliased outer contour of `width` pixels in premultiplied
    /// linear `color`, driven by the signed Euclidean distance field `distance`.
    pub fn outline_border(
        &mut self,
        picture: &Picture,
        distance: &Distance,
        width: f32,
        color: [f32; 4],
    ) -> Option<Picture> {
        let kernels = self.gpu.depth_kernels()?;
        let out = self.take(picture.w, picture.h);
        self.distance_pass(
            &kernels.outline_border,
            (picture, 0),
            (color, [0.0, width, 1.0, 1.0]),
            Some(&distance.view),
            DistanceOut::Picture(&out.view),
        );
        Some(out)
    }

    /// Apply native 3D anime ink contours (interior normal-crease / suggestive-contour ink from
    /// `normals` plus an anti-aliased outer silhouette contour of pixel radius `width` in
    /// premultiplied linear `color`).
    pub fn ink_contour(
        &mut self,
        picture: &Picture,
        normals: Option<&Picture>,
        width: f32,
        color: [f32; 4],
    ) -> Option<Picture> {
        let kernels = self.gpu.depth_kernels()?;
        let out = self.take(picture.w, picture.h);
        let has_normals = u32::from(normals.is_some());
        self.distance_pass(
            &kernels.ink_contour,
            (picture, has_normals),
            (color, [0.0, width, 1.0, 1.0]),
            normals.map(|n| &n.view),
            DistanceOut::Picture(&out.view),
        );
        Some(out)
    }

    /// Dilate foreground depth from `src` into `dst` by `width` pixels so outer 3D ink halos
    /// preserve depth ordering in multi-layer `by_depth` compositing.
    pub fn dilate_depth(
        &mut self,
        picture: &Picture,
        src: &Depths,
        dst: &Depths,
        width: f32,
    ) -> Option<()> {
        let kernels = self.gpu.depth_kernels()?;
        self.distance_pass(
            &kernels.dilate_depth,
            (picture, 0),
            (
                [
                    dst.first_col as f32,
                    dst.first_row as f32,
                    src.first_col as f32,
                    src.first_row as f32,
                ],
                [0.0, width, 1.0, 1.0],
            ),
            Some(&src.view),
            DistanceOut::Distance(&dst.view),
        );
        Some(())
    }

    fn take_r32(&mut self, w: u32, h: u32) -> wgpu::Texture {
        if let Some(texture) = self.working_r32.get_mut(&(w, h)).and_then(Vec::pop) {
            return texture;
        }
        let key = (
            w,
            h,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
        );
        let texture = self.gpu.texture(key);
        self.used.push((key, texture.clone()));
        texture
    }

    fn release_r32(&mut self, w: u32, h: u32, texture: wgpu::Texture) {
        self.working_r32.entry((w, h)).or_default().push(texture);
    }

    /// Room for how far off one clip at a time is on a canvas of `(w, h)`.
    pub fn depths(&mut self, (w, h): (u32, u32)) -> Depths {
        let texture = self.take_r32(w, h);
        Depths {
            view: texture.create_view(&Default::default()),
            texture,
            w,
            h,
            first_col: 0,
            first_row: 0,
        }
    }

    /// Return a standalone [`Depths`] texture for reuse later in the same frame.
    pub fn release_depths(&mut self, depths: Depths) {
        self.release_r32(depths.w, depths.h, depths.texture);
    }

    /// Room for `count` clips that cross on a canvas of `(w, h)`.
    ///
    /// Stacks vertically while `h * count` fits in the device's max 2D texture dimension, and
    /// spills across a `cols × rows` 2D tile grid beyond that so up to [`MOST_LAYERS`] (32)
    /// crossing layers composite in a single exact `by_depth` pass.
    pub fn depth_layers(&mut self, (w, h): (u32, u32), count: u32) -> Layers {
        let max_dim = self.gpu.max_texture_dimension();
        let max_rows = (max_dim / h.max(1)).max(1);
        let max_cols = (max_dim / w.max(1)).max(1);
        let (cols, rows) = if count <= max_rows {
            (1, count.max(1))
        } else {
            let cols = count.div_ceil(max_rows).min(max_cols).max(1);
            let rows = count.div_ceil(cols).min(max_rows).max(1);
            (cols, rows)
        };
        let depths = self.take_r32(w * cols, h * rows);
        let depths_view = depths.create_view(&Default::default());
        Layers {
            pictures: self.take(w * cols, h * rows),
            depths,
            depths_view,
            w,
            h,
            cols,
            rows,
            laid: Vec::new(),
        }
    }

    /// Copy a standalone depth buffer (`src`) into the next tile slot of `layers`.
    pub fn copy_depths(&mut self, layers: &Layers, src: &Depths) {
        let (x, y) = layers.tile_origin(layers.laid.len() as u32);
        self.encoder.copy_texture_to_texture(
            src.texture.as_image_copy(),
            wgpu::TexelCopyTextureInfo {
                texture: &layers.depths,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: layers.w,
                height: layers.h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// How far off the next of `layers` is at each pixel, where it was drawn off the GPU:
    /// `depths` row by row, as wide as the canvas and as tall, in place of what
    /// [`Frame::project`] would write. A mesh is drawn so.
    pub fn lay_depths(&mut self, layers: &Layers, depths: &[f32], w: u32) {
        let h = layers
            .h
            .min((depths.len() as u32).checked_div(w).unwrap_or(0));
        if w == 0 || h == 0 {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&depths[..(w as usize) * (h as usize)]);
        let drawn = self.upload(wgpu::TextureFormat::R32Float, (w, h), bytes, w * 4);
        let (x, y) = layers.tile_origin(layers.laid.len() as u32);
        self.encoder.copy_texture_to_texture(
            drawn.as_image_copy(),
            wgpu::TexelCopyTextureInfo {
                texture: &layers.depths,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// `picture` as the next of `layers`, which is the tile its [`Frame::project`] wrote depth to.
    pub fn lay(&mut self, layers: &mut Layers, picture: &Picture, opacity: f32, mode: Blend) {
        let (x, y) = layers.tile_origin(layers.laid.len() as u32);
        self.encoder.copy_texture_to_texture(
            picture.texture.as_image_copy(),
            wgpu::TexelCopyTextureInfo {
                texture: &layers.pictures.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: picture.w,
                height: picture.h,
                depth_or_array_layers: 1,
            },
        );
        let mut layer = [0u8; 16];
        layer[..4].copy_from_slice(&opacity.to_le_bytes());
        layer[4..8].copy_from_slice(&(mode as u32).to_le_bytes());
        layers.laid.push(layer);
    }

    /// `layers` over `canvas`, at each pixel in the order of their depth there, the nearest last.
    /// When `hard`, a pixel along the crossing line belongs wholly to whichever covers more of it.
    ///
    /// `without` is the canvas as it would be with none of the layers that hide
    /// ([`Layers::hide`]) ever laid: what is behind one of them and shows through it, where it
    /// covers part of a pixel, is seen over that and not over the layer that hides it
    /// (`by_depth.wgsl`). With none, what is behind one is drawn by as much less as it covers.
    pub fn by_depth(
        &mut self,
        canvas: Picture,
        layers: Layers,
        hard: bool,
        without: Option<&Picture>,
    ) -> Option<Picture> {
        self.by_depth_into(canvas, layers, hard, None, without)
    }

    /// [`Self::by_depth`], optionally writing each pixel's nearest contributing depth into
    /// `depth_out` so arbitrarily large crossing runs can be composited in bounded VRAM chunks.
    pub fn by_depth_into(
        &mut self,
        canvas: Picture,
        layers: Layers,
        hard: bool,
        depth_out: Option<&Depths>,
        without: Option<&Picture>,
    ) -> Option<Picture> {
        let gpu = self.gpu;
        let kernels = gpu.depth_kernels()?;
        let Layers {
            pictures,
            depths,
            depths_view,
            w,
            h,
            cols,
            rows,
            laid,
        } = layers;
        if laid.is_empty() {
            self.release(pictures);
            self.release_r32(w * cols, h * rows, depths);
            return Some(canvas);
        }
        let contents: Vec<u8> = laid.into_iter().flatten().collect();
        let list = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-by-depth"),
                contents: &contents,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let uniforms = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-uniforms"),
                contents: &Uniforms {
                    a: [
                        u32::from(hard),
                        u32::from(depth_out.is_some()),
                        cols,
                        u32::from(without.is_some()),
                    ],
                    ..Uniforms::default()
                }
                .bytes(),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let out = self.take(canvas.w, canvas.h);
        let depth_target = depth_out.map_or(&kernels.no_depth, |d| &d.view);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-by-depth"),
            layout: &kernels.by_depth_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&canvas.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&pictures.view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&depths_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: list.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(depth_target),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    // Not read where there is none: the canvas, for something to bind.
                    resource: wgpu::BindingResource::TextureView(
                        without.map_or(&canvas.view, |without| &without.view),
                    ),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-by-depth"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.by_depth);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(canvas.w.div_ceil(16), canvas.h.div_ceil(16), 1);
        }
        self.release(canvas);
        self.release(pictures);
        self.release_r32(w * cols, h * rows, depths);
        Some(out)
    }
}

impl Gpu {
    /// Keep a frame's buffers for the next one, as far as they are worth keeping.
    pub(super) fn keep_buffers(&self, buffers: Vec<wgpu::Buffer>) {
        let mut pool = self.pool();
        for buffer in buffers {
            pool.buffers.entry(buffer.size()).or_default().push(buffer);
        }
        let held: u64 = pool
            .buffers
            .values()
            .flatten()
            .map(wgpu::Buffer::size)
            .sum();
        if held > POOL_BUFFER_BYTES {
            pool.buffers.clear();
        }
    }
}

#[cfg(test)]
mod band_tests {
    use super::{band_rows, whole_steps, BUFFER_STEP};

    #[test]
    fn a_band_made_a_whole_buffer_long_still_fits_the_binding() {
        // What Vulkan and DX12 give (`2^31 - 1`), a software driver (`2^27`), and ones between.
        let limits = [(1u64 << 31) - 1, 1 << 27, (1 << 28) - 1, (1 << 30) + 12_345];
        for limit in limits {
            for w in [1u32, 640, 1920, 4096, 7680, 11_520] {
                for per_pixel in [16u64, 64] {
                    let Some(rows) = band_rows((w, u32::MAX), per_pixel, whole_steps(limit)) else {
                        continue;
                    };
                    let bound =
                        (u64::from(w) * u64::from(rows) * per_pixel).next_multiple_of(BUFFER_STEP);
                    assert!(
                        bound <= limit,
                        "{rows} rows of {w} at {per_pixel} B are bound {bound} B long, past {limit}"
                    );
                }
            }
        }
    }
}
