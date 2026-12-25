// Lock-free screen-tile binning for GPU compute 3D guide rasterization. A tile is `1 << u.tile.x`
// pixels wide, which the host picks for the triangles it sends (`raster_tile_shift`).
//
// Invariant: `max_nodes` is sized on the host to the exact sum of tile-overlap AABBs across all
// triangles, so `atomicAdd` node allocation never overflows and every triangle covering any
// subsample of a tile is linked into `tile_head[tile_id]`.

struct BinU {
    size: vec4<u32>,   // canvas w, h, tiles_x, tiles_y
    counts: vec4<u32>, // num_tris, max_nodes, tile_count, tri_stride
    tile: vec4<u32>,   // a tile's width in pixels as a shift, then unused
};

@group(0) @binding(0) var<uniform> u: BinU;
@group(0) @binding(1) var<storage, read> tris: array<f32>;
@group(0) @binding(2) var<storage, read_write> tile_head: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> nodes: array<u32>;

// 1-based node indices: `0u` means empty list, so even untouched zeroed memory terminates
// immediately and `nodes[(node - 1u) * 2u .. +1u]` stores `(tri_index, prev_node)`.
const EMPTY: u32 = 0u;

@compute @workgroup_size(64)
fn raster_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    let tile_count = u.counts.z;
    if idx <= tile_count {
        atomicStore(&tile_head[idx], 0u);
    }
}

@compute @workgroup_size(64)
fn raster_bin(@builtin(global_invocation_id) id: vec3<u32>) {
    let ti = id.x;
    if ti >= u.counts.x {
        return;
    }
    let stride = u.counts.w;
    let base = ti * stride;
    let ax = tris[base];
    let ay = tris[base + 1u];
    let bx = tris[base + 3u];
    let by = tris[base + 4u];
    let cx = tris[base + 6u];
    let cy = tris[base + 7u];
    let area = tris[base + 22u];
    if area <= 1e-12 {
        return;
    }

    let sub_w = f32(u.size.x * 2u);
    let sub_h = f32(u.size.y * 2u);
    let min_x = min(min(ax, bx), cx);
    let max_x = max(max(ax, bx), cx);
    let min_y = min(min(ay, by), cy);
    let max_y = max(max(ay, by), cy);
    if max_x < 0.5 || max_y < 0.5 || min_x >= sub_w || min_y >= sub_h {
        return;
    }

    let sx0 = u32(max(floor(min_x - 0.5), 0.0));
    let sx1 = min(u32(max(ceil(max_x - 0.5), 0.0)), u.size.x * 2u - 1u);
    let sy0 = u32(max(floor(min_y - 0.5), 0.0));
    let sy1 = min(u32(max(ceil(max_y - 0.5), 0.0)), u.size.y * 2u - 1u);
    if sx0 > sx1 || sy0 > sy1 {
        return;
    }

    // A tile is twice as many subsample units wide as it is pixels.
    let sub_shift = u.tile.x + 1u;
    let tile_last = f32((1u << sub_shift) - 1u);
    let tx0 = sx0 >> sub_shift;
    let tx1 = min(sx1 >> sub_shift, u.size.z - 1u);
    let ty0 = sy0 >> sub_shift;
    let ty1 = min(sy1 >> sub_shift, u.size.w - 1u);

    // Pineda half-space edge normals for exact conservative tile-rectangle rejection:
    // e0(x, y) = -(cy - by) * (x - bx) + (cx - bx) * (y - by)
    let a0 = -(cy - by);
    let b0 = cx - bx;
    let a1 = -(ay - cy);
    let b1 = ax - cx;
    let a2 = -(by - ay);
    let b2 = bx - ax;
    let cull_tiles = (tx1 - tx0) + (ty1 - ty0) >= 2u;

    let tiles_x = u.size.z;
    let max_nodes = u.counts.y;
    let counter_slot = u.counts.z;

    for (var ty = ty0; ty <= ty1; ty++) {
        let tile_y_min = f32(ty << sub_shift) + 0.5;
        let tile_y_max = tile_y_min + tile_last;
        let ry0 = select(tile_y_min, tile_y_max, b0 >= 0.0);
        let ry1 = select(tile_y_min, tile_y_max, b1 >= 0.0);
        let ry2 = select(tile_y_min, tile_y_max, b2 >= 0.0);
        let row_off = ty * tiles_x;
        for (var tx = tx0; tx <= tx1; tx++) {
            if cull_tiles {
                let tile_x_min = f32(tx << sub_shift) + 0.5;
                let tile_x_max = tile_x_min + tile_last;
                let rx0 = select(tile_x_min, tile_x_max, a0 >= 0.0);
                if a0 * (rx0 - bx) + b0 * (ry0 - by) < -1e-4 {
                    continue;
                }
                let rx1 = select(tile_x_min, tile_x_max, a1 >= 0.0);
                if a1 * (rx1 - cx) + b1 * (ry1 - cy) < -1e-4 {
                    continue;
                }
                let rx2 = select(tile_x_min, tile_x_max, a2 >= 0.0);
                if a2 * (rx2 - ax) + b2 * (ry2 - ay) < -1e-4 {
                    continue;
                }
            }
            let slot = atomicAdd(&tile_head[counter_slot], 1u);
            if slot < max_nodes {
                let node = slot + 1u;
                let tile_id = row_off + tx;
                let prev = atomicExchange(&tile_head[tile_id], node);
                nodes[slot * 2u] = ti;
                nodes[slot * 2u + 1u] = prev;
            }
        }
    }
}
