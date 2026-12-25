// Phase 6 True Compact Sparse 8^3 GridBrickPool Compute Kernels:
// - ZERO dense nx*ny*nz allocation (scales seamlessly to 512^3 and 1024^3 domains).
// - O(1) brick-table indirection (`block_index` + `blocks_flat`) bit-identical to
//   `gauge_geom::vdb::SparseVolume` and `volume.wgsl` for zero-copy DDA raymarching handoff.
// - Strictly 5 storage buffers (<= 8 WebGPU/OpenCL limit), zero atomics, OpenCL-C portable.

struct BrickPoolUniforms {
    // nx, ny, nz, active_brick_count
    dims: vec4<u32>,
    // bnx, bny, bnz, flags
    block_dims: vec4<u32>,
    // dt_inv_dx, decay_or_alpha, background, inv_denom
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BrickPoolUniforms;
@group(0) @binding(1) var<storage, read> block_index: array<u32>;
@group(0) @binding(2) var<storage, read> active_bricks: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vel_flat: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> src_blocks: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst_blocks: array<f32>;

const EMPTY_SLOT: u32 = 0xffffffffu;

fn bp_lookup_voxel(ix: i32, iy: i32, iz: i32) -> f32 {
    let cx = clamp(ix, 0, i32(u.dims.x) - 1);
    let cy = clamp(iy, 0, i32(u.dims.y) - 1);
    let cz = clamp(iz, 0, i32(u.dims.z) - 1);
    let bx = u32(cx) >> 3u;
    let by = u32(cy) >> 3u;
    let bz = u32(cz) >> 3u;
    let bid = bx + u.block_dims.x * (by + u.block_dims.y * bz);
    let slot = block_index[bid];
    if slot == EMPTY_SLOT {
        return u.params.z;
    }
    let lx = u32(cx) & 7u;
    let ly = u32(cy) & 7u;
    let lz = u32(cz) & 7u;
    return src_blocks[slot * 512u + lx + 8u * (ly + 8u * lz)];
}

fn bp_lookup_vel(ix: i32, iy: i32, iz: i32) -> vec3<f32> {
    let cx = clamp(ix, 0, i32(u.dims.x) - 1);
    let cy = clamp(iy, 0, i32(u.dims.y) - 1);
    let cz = clamp(iz, 0, i32(u.dims.z) - 1);
    let bx = u32(cx) >> 3u;
    let by = u32(cy) >> 3u;
    let bz = u32(cz) >> 3u;
    let bid = bx + u.block_dims.x * (by + u.block_dims.y * bz);
    let slot = block_index[bid];
    if slot == EMPTY_SLOT {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let lx = u32(cx) & 7u;
    let ly = u32(cy) & 7u;
    let lz = u32(cz) & 7u;
    return vel_flat[slot * 512u + lx + 8u * (ly + 8u * lz)].xyz;
}

fn bp_sample_scalar_tri(x: f32, y: f32, z: f32) -> f32 {
    let cx = clamp(x, 0.0, f32(u.dims.x - 1u));
    let cy = clamp(y, 0.0, f32(u.dims.y - 1u));
    let cz = clamp(z, 0.0, f32(u.dims.z - 1u));
    let i0 = i32(floor(cx));
    let j0 = i32(floor(cy));
    let k0 = i32(floor(cz));
    let i1 = min(i0 + 1, i32(u.dims.x) - 1);
    let j1 = min(j0 + 1, i32(u.dims.y) - 1);
    let k1 = min(k0 + 1, i32(u.dims.z) - 1);
    let tx = cx - f32(i0);
    let ty = cy - f32(j0);
    let tz = cz - f32(k0);

    let c000 = bp_lookup_voxel(i0, j0, k0);
    let c100 = bp_lookup_voxel(i1, j0, k0);
    let c010 = bp_lookup_voxel(i0, j1, k0);
    let c110 = bp_lookup_voxel(i1, j1, k0);
    let c001 = bp_lookup_voxel(i0, j0, k1);
    let c101 = bp_lookup_voxel(i1, j0, k1);
    let c011 = bp_lookup_voxel(i0, j1, k1);
    let c111 = bp_lookup_voxel(i1, j1, k1);

    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

fn bp_sample_vel_tri(x: f32, y: f32, z: f32) -> vec3<f32> {
    let cx = clamp(x, 0.0, f32(u.dims.x - 1u));
    let cy = clamp(y, 0.0, f32(u.dims.y - 1u));
    let cz = clamp(z, 0.0, f32(u.dims.z - 1u));
    let i0 = i32(floor(cx));
    let j0 = i32(floor(cy));
    let k0 = i32(floor(cz));
    let i1 = min(i0 + 1, i32(u.dims.x) - 1);
    let j1 = min(j0 + 1, i32(u.dims.y) - 1);
    let k1 = min(k0 + 1, i32(u.dims.z) - 1);
    let tx = cx - f32(i0);
    let ty = cy - f32(j0);
    let tz = cz - f32(k0);

    let c000 = bp_lookup_vel(i0, j0, k0);
    let c100 = bp_lookup_vel(i1, j0, k0);
    let c010 = bp_lookup_vel(i0, j1, k0);
    let c110 = bp_lookup_vel(i1, j1, k0);
    let c001 = bp_lookup_vel(i0, j0, k1);
    let c101 = bp_lookup_vel(i1, j0, k1);
    let c011 = bp_lookup_vel(i0, j1, k1);
    let c111 = bp_lookup_vel(i1, j1, k1);

    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

// Dispatched as (active_brick_count, 8, 1) with @workgroup_size(4, 4, 4).
@compute @workgroup_size(4, 4, 4)
fn brick_pool_advect_scalar(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bidx = wid.x;
    if bidx >= u.dims.w {
        return;
    }
    let b = active_bricks[bidx];
    let sub = wid.y;
    let lx = (sub & 1u) * 4u + lid.x;
    let ly = ((sub >> 1u) & 1u) * 4u + lid.y;
    let lz = ((sub >> 2u) & 1u) * 4u + lid.z;
    let i = b.x * 8u + lx;
    let j = b.y * 8u + ly;
    let k = b.z * 8u + lz;
    if i >= u.dims.x || j >= u.dims.y || k >= u.dims.z {
        return;
    }
    let pos = vec3<f32>(f32(i), f32(j), f32(k));
    let dt_h = u.params.x;
    let v0 = bp_sample_vel_tri(pos.x, pos.y, pos.z);
    let mid = pos - 0.5 * dt_h * v0;
    let vm = bp_sample_vel_tri(mid.x, mid.y, mid.z);
    let src = pos - dt_h * vm;
    let val = bp_sample_scalar_tri(src.x, src.y, src.z);
    let slot = b.w;
    dst_blocks[slot * 512u + lx + 8u * (ly + 8u * lz)] = val * u.params.y;
}

// Cross-brick 7-point 3D Jacobi diffusion step directly on compact 8^3 brick pool.
@compute @workgroup_size(4, 4, 4)
fn brick_pool_jacobi_diffuse(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bidx = wid.x;
    if bidx >= u.dims.w {
        return;
    }
    let b = active_bricks[bidx];
    let sub = wid.y;
    let lx = (sub & 1u) * 4u + lid.x;
    let ly = ((sub >> 1u) & 1u) * 4u + lid.y;
    let lz = ((sub >> 2u) & 1u) * 4u + lid.z;
    let i = i32(b.x * 8u + lx);
    let j = i32(b.y * 8u + ly);
    let k = i32(b.z * 8u + lz);
    if u32(i) >= u.dims.x || u32(j) >= u.dims.y || u32(k) >= u.dims.z {
        return;
    }
    let slot = b.w;
    let local_idx = slot * 512u + lx + 8u * (ly + 8u * lz);
    let center = src_blocks[local_idx];
    let nbr = bp_lookup_voxel(i - 1, j, k)
        + bp_lookup_voxel(i + 1, j, k)
        + bp_lookup_voxel(i, j - 1, k)
        + bp_lookup_voxel(i, j + 1, k)
        + bp_lookup_voxel(i, j, k - 1)
        + bp_lookup_voxel(i, j, k + 1);
    dst_blocks[local_idx] = (center + u.params.y * nbr) * u.params.w;
}
