// GPU-native 16x16 tile-binned `gen=particles@1` splatter matching `gauge_motion::Emitter::splat`:
// composites alive particles in exact oldest-first Porter-Duff `over` order directly into VRAM.

struct ParticleUniforms {
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
};

struct Particle {
    pos_rad: vec4<f32>, // x, y, radius, inner
    color: vec4<f32>,   // premultiplied linear r, g, b, a
};

@group(0) @binding(0) var<uniform> u: ParticleUniforms;
@group(0) @binding(1) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<storage, read> particles: array<Particle>;
@group(0) @binding(3) var<storage, read> tile_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> tile_refs: array<u32>;

@compute @workgroup_size(16, 16)
fn particles_draw(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u.width || id.y >= u.height {
        return;
    }
    let tx = id.x >> 4u;
    let ty = id.y >> 4u;
    let tile_idx = ty * u.tiles_x + tx;
    let start = tile_offsets[tile_idx];
    let end = tile_offsets[tile_idx + 1u];

    var pixel = vec4<f32>(0.0);
    if start < end {
        let px = f32(id.x) + 0.5;
        let py = f32(id.y) + 0.5;
        for (var ti = start; ti < end; ti++) {
            let pt = particles[tile_refs[ti]];
            let dx = px - pt.pos_rad.x;
            let dy = py - pt.pos_rad.y;
            let r = pt.pos_rad.z;
            let reach = r + 1.0;
            let d2 = dx * dx + dy * dy;
            if d2 >= reach * reach {
                continue;
            }
            let d = sqrt(d2);
            let edge = clamp(r - d + 0.5, 0.0, 1.0);
            let inner = pt.pos_rad.w;
            var fade = 1.0;
            if d > inner && r > inner {
                let t = clamp((d - inner) / (r - inner), 0.0, 1.0);
                fade = 1.0 - t * t * (3.0 - 2.0 * t);
            }
            let cov = edge * fade;
            if cov > 0.0 {
                let keep = 1.0 - pt.color.a * cov;
                pixel = pt.color * cov + pixel * keep;
            }
        }
    }

    textureStore(dst, vec2<i32>(id.xy), pixel);
}
