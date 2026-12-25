// Sparse 8^3-blocked 3D DDA volumetric raymarcher matching `gauge-compose/src/draw/three_d/volume.rs`.
// Evaluates empty-block skipping Amanatides-Woo DDA, trilinear block sampling, Beer-Lambert optical
// extinction, Henyey-Greenstein scattering, 8-step shadow rays, and Planck blackbody emission,
// outputting both premultiplied linear RGBA and exact camera-forward Z-depth in pixels.

struct VolumeUniforms {
    // nx, ny, nz, bx_n
    dims_rho: vec4<u32>,
    // by_n, bz_n, width, height
    blocks_rho: vec4<u32>,
    // has_temp (0/1), shade_mode (0=Picture, 1=FlatId, 2=Depth), shadow_steps, unused
    flags: vec4<u32>,
    // tnx, tny, tnz, tbx_n
    dims_temp: vec4<u32>,
    // tby_n, tbz_n, unused, unused
    blocks_temp: vec4<u32>,
    // origin.xyz, voxel_size
    rho_origin_vox: vec4<f32>,
    // temp_origin.xyz, temp_voxel_size
    temp_origin_vox: vec4<f32>,
    // cam.right.xyz, cam.center.x
    cam_right_cx: vec4<f32>,
    // cam.down.xyz, cam.center.y
    cam_down_cy: vec4<f32>,
    // cam.forward.xyz, cam.focal
    cam_fwd_focal: vec4<f32>,
    // eye_vol.xyz, near_times_height
    eye_vol_near: vec4<f32>,
    // world_to_vol matrix row 0, micro_step
    w2v_row0: vec4<f32>,
    // world_to_vol matrix row 1, extinction
    w2v_row1: vec4<f32>,
    // world_to_vol matrix row 2, phase_g
    w2v_row2: vec4<f32>,
    // light_dir_vol.xyz, cam_height
    light_dir_h: vec4<f32>,
    // key_color.xyz, blackbody_scale
    key_color: vec4<f32>,
    // ambient.xyz, blackbody_t0
    ambient_t0: vec4<f32>,
    // smoke_albedo.xyz, rho_background
    albedo: vec4<f32>,
    // flat_id_color.xyz, temp_background
    flat_id: vec4<f32>,
    // fnx, fny, fnz, has_fluence (0/1)
    dims_fluence: vec4<u32>,
    // fluence_origin.xyz, fluence_voxel_size
    fluence_origin_vox: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: VolumeUniforms;
@group(0) @binding(1) var<storage, read> rho_index: array<u32>;
@group(0) @binding(2) var<storage, read> rho_blocks: array<f32>;
@group(0) @binding(3) var<storage, read> temp_index: array<u32>;
@group(0) @binding(4) var<storage, read> temp_blocks: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_rgba: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_depth: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_aov: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> fluence_grid: array<vec4<f32>>;

const EMPTY_BLOCK: u32 = 0xffffffffu;
const DEPTH_INF: f32 = 1e30;

fn get_rho_voxel(ix: i32, iy: i32, iz: i32) -> f32 {
    if ix < 0 || iy < 0 || iz < 0 {
        return u.albedo.w;
    }
    let ux = u32(ix);
    let uy = u32(iy);
    let uz = u32(iz);
    if ux >= u.dims_rho.x || uy >= u.dims_rho.y || uz >= u.dims_rho.z {
        return u.albedo.w;
    }
    let bx = ux >> 3u;
    let by = uy >> 3u;
    let bz = uz >> 3u;
    let bidx = bx + u.dims_rho.w * (by + u.blocks_rho.x * bz);
    let slot = rho_index[bidx];
    if slot == EMPTY_BLOCK {
        return u.albedo.w;
    }
    let lx = ux & 7u;
    let ly = uy & 7u;
    let lz = uz & 7u;
    let local = lx + (ly << 3u) + (lz << 6u);
    return rho_blocks[slot * 512u + local];
}

fn sample_rho(pos: vec3<f32>) -> f32 {
    let inv_h = 1.0 / max(u.rho_origin_vox.w, 1e-6);
    let gx = (pos.x - u.rho_origin_vox.x) * inv_h - 0.5;
    let gy = (pos.y - u.rho_origin_vox.y) * inv_h - 0.5;
    let gz = (pos.z - u.rho_origin_vox.z) * inv_h - 0.5;
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let iz = i32(floor(gz));
    let fx = gx - f32(ix);
    let fy = gy - f32(iy);
    let fz = gz - f32(iz);

    let c000 = get_rho_voxel(ix, iy, iz);
    let c100 = get_rho_voxel(ix + 1, iy, iz);
    let c010 = get_rho_voxel(ix, iy + 1, iz);
    let c110 = get_rho_voxel(ix + 1, iy + 1, iz);
    let c001 = get_rho_voxel(ix, iy, iz + 1);
    let c101 = get_rho_voxel(ix + 1, iy, iz + 1);
    let c011 = get_rho_voxel(ix, iy + 1, iz + 1);
    let c111 = get_rho_voxel(ix + 1, iy + 1, iz + 1);

    let c00 = c000 + (c100 - c000) * fx;
    let c10 = c010 + (c110 - c010) * fx;
    let c01 = c001 + (c101 - c001) * fx;
    let c11 = c011 + (c111 - c011) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    return c0 + (c1 - c0) * fz;
}

fn get_temp_voxel(ix: i32, iy: i32, iz: i32) -> f32 {
    if u.flags.x == 0u || ix < 0 || iy < 0 || iz < 0 {
        return u.flat_id.w;
    }
    let ux = u32(ix);
    let uy = u32(iy);
    let uz = u32(iz);
    if ux >= u.dims_temp.x || uy >= u.dims_temp.y || uz >= u.dims_temp.z {
        return u.flat_id.w;
    }
    let bx = ux >> 3u;
    let by = uy >> 3u;
    let bz = uz >> 3u;
    let bidx = bx + u.dims_temp.w * (by + u.blocks_temp.x * bz);
    let slot = temp_index[bidx];
    if slot == EMPTY_BLOCK {
        return u.flat_id.w;
    }
    let lx = ux & 7u;
    let ly = uy & 7u;
    let lz = uz & 7u;
    let local = lx + (ly << 3u) + (lz << 6u);
    return temp_blocks[slot * 512u + local];
}

fn sample_temp(pos: vec3<f32>) -> f32 {
    if u.flags.x == 0u {
        return 0.0;
    }
    let inv_h = 1.0 / max(u.temp_origin_vox.w, 1e-6);
    let gx = (pos.x - u.temp_origin_vox.x) * inv_h - 0.5;
    let gy = (pos.y - u.temp_origin_vox.y) * inv_h - 0.5;
    let gz = (pos.z - u.temp_origin_vox.z) * inv_h - 0.5;
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let iz = i32(floor(gz));
    let fx = gx - f32(ix);
    let fy = gy - f32(iy);
    let fz = gz - f32(iz);

    let c000 = get_temp_voxel(ix, iy, iz);
    let c100 = get_temp_voxel(ix + 1, iy, iz);
    let c010 = get_temp_voxel(ix, iy + 1, iz);
    let c110 = get_temp_voxel(ix + 1, iy + 1, iz);
    let c001 = get_temp_voxel(ix, iy, iz + 1);
    let c101 = get_temp_voxel(ix + 1, iy, iz + 1);
    let c011 = get_temp_voxel(ix, iy + 1, iz + 1);
    let c111 = get_temp_voxel(ix + 1, iy + 1, iz + 1);

    let c00 = c000 + (c100 - c000) * fx;
    let c10 = c010 + (c110 - c010) * fx;
    let c01 = c001 + (c101 - c001) * fx;
    let c11 = c011 + (c111 - c011) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    return c0 + (c1 - c0) * fz;
}

fn is_rho_block_active(bx: u32, by: u32, bz: u32) -> bool {
    if bx >= u.dims_rho.w || by >= u.blocks_rho.x || bz >= u.blocks_rho.y {
        return false;
    }
    let idx = bx + u.dims_rho.w * (by + u.blocks_rho.x * bz);
    return rho_index[idx] != EMPTY_BLOCK;
}

fn is_temp_block_active(bx: u32, by: u32, bz: u32) -> bool {
    if u.flags.x == 0u || bx >= u.dims_temp.w || by >= u.blocks_temp.x || bz >= u.blocks_temp.y {
        return false;
    }
    let idx = bx + u.dims_temp.w * (by + u.blocks_temp.x * bz);
    return temp_index[idx] != EMPTY_BLOCK;
}

fn sample_fluence(pos: vec3<f32>) -> vec3<f32> {
    if u.dims_fluence.w == 0u || u.dims_fluence.x == 0u || u.dims_fluence.y == 0u || u.dims_fluence.z == 0u {
        return u.ambient_t0.xyz;
    }
    let inv_h = 1.0 / max(u.fluence_origin_vox.w, 1e-6);
    let gx = (pos.x - u.fluence_origin_vox.x) * inv_h - 0.5;
    let gy = (pos.y - u.fluence_origin_vox.y) * inv_h - 0.5;
    let gz = (pos.z - u.fluence_origin_vox.z) * inv_h - 0.5;
    let nx = i32(u.dims_fluence.x);
    let ny = i32(u.dims_fluence.y);
    let nz = i32(u.dims_fluence.z);
    let x0 = clamp(i32(floor(gx)), 0, nx - 1);
    let y0 = clamp(i32(floor(gy)), 0, ny - 1);
    let z0 = clamp(i32(floor(gz)), 0, nz - 1);
    let x1 = clamp(x0 + 1, 0, nx - 1);
    let y1 = clamp(y0 + 1, 0, ny - 1);
    let z1 = clamp(z0 + 1, 0, nz - 1);
    let tx = clamp(gx - f32(x0), 0.0, 1.0);
    let ty = clamp(gy - f32(y0), 0.0, 1.0);
    let tz = clamp(gz - f32(z0), 0.0, 1.0);
    let unx = u.dims_fluence.x;
    let uny = u.dims_fluence.y;

    let c000 = fluence_grid[(u32(z0) * uny + u32(y0)) * unx + u32(x0)].xyz;
    let c100 = fluence_grid[(u32(z0) * uny + u32(y0)) * unx + u32(x1)].xyz;
    let c010 = fluence_grid[(u32(z0) * uny + u32(y1)) * unx + u32(x0)].xyz;
    let c110 = fluence_grid[(u32(z0) * uny + u32(y1)) * unx + u32(x1)].xyz;
    let c001 = fluence_grid[(u32(z1) * uny + u32(y0)) * unx + u32(x0)].xyz;
    let c101 = fluence_grid[(u32(z1) * uny + u32(y0)) * unx + u32(x1)].xyz;
    let c011 = fluence_grid[(u32(z1) * uny + u32(y1)) * unx + u32(x0)].xyz;
    let c111 = fluence_grid[(u32(z1) * uny + u32(y1)) * unx + u32(x1)].xyz;

    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

fn intersect_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let enter = max(max(max(tmin.x, tmin.y), tmin.z), 0.0);
    let exit = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(enter, exit);
}

fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-5);
    return (1.0 - g2) / (12.5663706 * denom * sqrt(denom));
}

// Exact match to `blackbody_linear_rec709` in `gauge-compose/src/draw/three_d/volume.rs`.
fn blackbody_linear_rec709(kelvin: f32, threshold_kelvin: f32, scale: f32) -> vec3<f32> {
    if kelvin <= threshold_kelvin || scale <= 0.0 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let t = clamp(kelvin, 800.0, 12000.0) * 0.01;
    var r = 1.0;
    if t > 66.0 {
        r = clamp(329.69873 * pow(max(t - 60.0, 1e-5), -0.13320476) / 255.0, 0.0, 1.0);
    }
    var g = 0.0;
    if t <= 66.0 {
        g = clamp((99.4708 * log(max(t, 1e-5)) - 161.11957) / 255.0, 0.0, 1.0);
    } else {
        g = clamp(288.12216 * pow(max(t - 60.0, 1e-5), -0.07551485) / 255.0, 0.0, 1.0);
    }
    var b = 0.0;
    if t >= 66.0 {
        b = 1.0;
    } else if t > 19.0 {
        b = clamp((138.51773 * log(max(t - 10.0, 1e-5)) - 305.0448) / 255.0, 0.0, 1.0);
    }
    let excess = clamp((kelvin - threshold_kelvin) / 400.0, 0.0, 1.0);
    let ramp = excess * excess * (3.0 - 2.0 * excess);
    let k2 = (kelvin / 2000.0) * (kelvin / 2000.0);
    let gain = scale * ramp * k2 * k2;
    let lr = select(0.0, pow(max(r, 1e-7), 2.2), r > 0.0);
    let lg = select(0.0, pow(max(g, 1e-7), 2.2), g > 0.0);
    let lb = select(0.0, pow(max(b, 1e-7), 2.2), b > 0.0);
    return vec3<f32>(lr * gain, lg * gain, lb * gain);
}

// Academy AP1/D60 Bradford-adapted linear Rec.709 -> ACEScg matrix matching `gauge_color::spaces::gamut_matrix`.
fn rec709_to_acescg(c: vec3<f32>) -> vec3<f32> {
    return max(
        vec3<f32>(
            0.6130974 * c.x + 0.3395231 * c.y + 0.0473795 * c.z,
            0.0701937 * c.x + 0.9163539 * c.y + 0.0134524 * c.z,
            0.0206156 * c.x + 0.1095698 * c.y + 0.8698146 * c.z,
        ),
        vec3<f32>(0.0, 0.0, 0.0),
    );
}

fn safe_inv(v: f32) -> f32 {
    if abs(v) > 1e-8 {
        return 1.0 / v;
    }
    return select(-1e12, 1e12, v >= 0.0);
}

fn shadow_transmittance(
    start: vec3<f32>,
    light_dir: vec3<f32>,
    inv_light: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    extinction: f32,
) -> f32 {
    if u.flags.z == 0u {
        return 1.0;
    }
    let hit = intersect_aabb(start, inv_light, bmin, bmax);
    if hit.y <= hit.x {
        return 1.0;
    }
    let dist = max(hit.y, 0.0);
    if dist <= 1e-5 {
        return 1.0;
    }
    let steps = u.flags.z;
    let dt = dist / f32(steps);
    var od = 0.0;
    for (var s = 0u; s < steps; s++) {
        let t = (f32(s) + 0.5) * dt;
        let p = start + light_dir * t;
        let rho = sample_rho(p);
        if rho > 1e-5 {
            od += rho * extinction * dt;
            if od > 7.0 {
                return 0.0;
            }
        }
    }
    return exp(-od);
}

@compute @workgroup_size(8, 8, 1)
fn raymarch_sparse_volume(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.blocks_rho.z;
    let h = u.blocks_rho.w;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let shade_mode = u.flags.y;
    var opaque_d = DEPTH_INF;
    if u.flags.w != 0u {
        opaque_d = out_depth[idx];
    }
    out_rgba[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out_depth[idx] = DEPTH_INF;
    if shade_mode == 3u {
        out_aov[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let sx = f32(gid.x) + 0.5 - u.cam_right_cx.w;
    let sy = f32(gid.y) + 0.5 - u.cam_down_cy.w;
    let ray_world_raw = u.cam_right_cx.xyz * sx + u.cam_down_cy.xyz * sy + u.cam_fwd_focal.xyz * u.cam_fwd_focal.w;
    let ray_len = length(ray_world_raw);
    if ray_len <= 1e-9 {
        return;
    }
    let ray_world = ray_world_raw / ray_len;
    let ahead_per_world_unit = dot(ray_world, u.cam_fwd_focal.xyz);
    if ahead_per_world_unit <= 1e-6 {
        return;
    }

    let dir_vol_raw = vec3<f32>(
        dot(u.w2v_row0.xyz, ray_world),
        dot(u.w2v_row1.xyz, ray_world),
        dot(u.w2v_row2.xyz, ray_world),
    );
    let vol_units_per_world_unit = length(dir_vol_raw);
    if vol_units_per_world_unit <= 1e-9 {
        return;
    }
    let dir_vol = dir_vol_raw / vol_units_per_world_unit;
    let eye_vol = u.eye_vol_near.xyz;
    let t_min_vol = (u.eye_vol_near.w / ahead_per_world_unit) * vol_units_per_world_unit;
    let t_max_vol = select(
        DEPTH_INF,
        (opaque_d / ahead_per_world_unit) * vol_units_per_world_unit,
        opaque_d < 1e29 && opaque_d > 0.0,
    );

    let vox = u.rho_origin_vox.w;
    let bmin = u.rho_origin_vox.xyz;
    let bmax = bmin + vec3<f32>(f32(u.dims_rho.x), f32(u.dims_rho.y), f32(u.dims_rho.z)) * vox;
    let inv_dir = vec3<f32>(safe_inv(dir_vol.x), safe_inv(dir_vol.y), safe_inv(dir_vol.z));
    let hit = intersect_aabb(eye_vol, inv_dir, bmin, bmax);
    if hit.y <= hit.x {
        return;
    }
    let t_start = max(hit.x, t_min_vol) + 1e-5;
    let t_end = min(hit.y, t_max_vol);
    if t_end <= t_start {
        return;
    }

    let block_size = vox * 8.0;
    let inv_bs = 1.0 / max(block_size, 1e-6);
    let bx_n = i32(u.dims_rho.w);
    let by_n = i32(u.blocks_rho.x);
    let bz_n = i32(u.blocks_rho.y);

    let p0 = eye_vol + dir_vol * t_start;
    var bx = clamp(i32(floor((p0.x - bmin.x) * inv_bs)), 0, bx_n - 1);
    var by = clamp(i32(floor((p0.y - bmin.y) * inv_bs)), 0, by_n - 1);
    var bz = clamp(i32(floor((p0.z - bmin.z) * inv_bs)), 0, bz_n - 1);

    let step_x = select(-1, 1, dir_vol.x >= 0.0);
    let step_y = select(-1, 1, dir_vol.y >= 0.0);
    let step_z = select(-1, 1, dir_vol.z >= 0.0);

    var t_max_x = 1e30;
    var t_delta_x = 1e30;
    if abs(dir_vol.x) > 1e-8 {
        let next_b = bmin.x + f32(bx + select(0, 1, step_x > 0)) * block_size;
        t_max_x = (next_b - eye_vol.x) / dir_vol.x;
        t_delta_x = abs(block_size / dir_vol.x);
    }
    var t_max_y = 1e30;
    var t_delta_y = 1e30;
    if abs(dir_vol.y) > 1e-8 {
        let next_b = bmin.y + f32(by + select(0, 1, step_y > 0)) * block_size;
        t_max_y = (next_b - eye_vol.y) / dir_vol.y;
        t_delta_y = abs(block_size / dir_vol.y);
    }
    var t_max_z = 1e30;
    var t_delta_z = 1e30;
    if abs(dir_vol.z) > 1e-8 {
        let next_b = bmin.z + f32(bz + select(0, 1, step_z > 0)) * block_size;
        t_max_z = (next_b - eye_vol.z) / dir_vol.z;
        t_delta_z = abs(block_size / dir_vol.z);
    }

    let light_dir = u.light_dir_h.xyz;
    let inv_light = vec3<f32>(safe_inv(light_dir.x), safe_inv(light_dir.y), safe_inv(light_dir.z));
    let phase = henyey_greenstein(dot(dir_vol, light_dir), u.w2v_row2.w);
    let micro_step = u.w2v_row0.w;
    let extinction = u.w2v_row1.w;

    var transmittance = 1.0;
    var rad = vec3<f32>(0.0, 0.0, 0.0);
    var weighted_t = 0.0;
    var weight_sum = 0.0;
    var scatter_weighted_t = 0.0;
    var scatter_weight_sum = 0.0;
    var integrated_density = 0.0;
    var integrated_emission = 0.0;
    var t_cur = t_start;

    for (var dda_it = 0u; dda_it < 512u; dda_it++) {
        if transmittance < 1e-3 || t_cur >= t_end {
            break;
        }
        if bx < 0 || by < 0 || bz < 0 || bx >= bx_n || by >= by_n || bz >= bz_n {
            break;
        }

        let next_t = min(min(t_max_x, t_max_y), t_max_z);
        let t_exit = min(next_t, t_end);

        let ubx = u32(bx);
        let uby = u32(by);
        let ubz = u32(bz);
        let active_rho = is_rho_block_active(ubx, uby, ubz);
        let active_temp = is_temp_block_active(ubx, uby, ubz);

        if (active_rho || active_temp) && t_exit > t_cur {
            var tm = t_cur + 0.5 * micro_step;
            for (var ms = 0u; ms < 256u; ms++) {
                if tm >= t_exit || transmittance < 1e-3 {
                    break;
                }
                let seg = min(t_exit - (tm - 0.5 * micro_step), micro_step);
                let pos = eye_vol + dir_vol * tm;
                var rho = 0.0;
                if active_rho {
                    rho = max(sample_rho(pos), 0.0);
                }
                var emit = vec3<f32>(0.0, 0.0, 0.0);
                if active_temp {
                    emit = blackbody_linear_rec709(sample_temp(pos), u.ambient_t0.w, u.key_color.w);
                    if shade_mode == 3u {
                        emit = rec709_to_acescg(emit);
                    }
                }
                if rho > 1e-5 || emit.x > 0.0 || emit.y > 0.0 || emit.z > 0.0 {
                    let step_t = exp(-rho * extinction * seg);
                    let absorbed = 1.0 - step_t;
                    let sw = transmittance * absorbed;
                    if shade_mode == 0u || shade_mode == 3u {
                        var sh = 1.0;
                        if rho > 1e-5 {
                            sh = shadow_transmittance(pos, light_dir, inv_light, bmin, bmax, extinction);
                        }
                        let indirect_in = sample_fluence(pos);
                        let li = u.key_color.xyz * (sh * phase) + indirect_in;
                        rad += u.albedo.xyz * li * sw + emit * (transmittance * seg);
                    }
                    if shade_mode == 3u {
                        let emit_lum = 0.2722287 * emit.x + 0.6740818 * emit.y + 0.0536895 * emit.z;
                        integrated_emission += transmittance * emit_lum * seg;
                        integrated_density += rho * seg;
                        scatter_weighted_t += sw * tm;
                        scatter_weight_sum += sw;
                    }
                    let w_hit = sw + (emit.x + emit.y + emit.z) * 0.1 * seg;
                    weighted_t += w_hit * tm;
                    weight_sum += w_hit;
                    transmittance *= step_t;
                }
                tm += micro_step;
            }
        }

        t_cur = t_exit;
        if t_max_x <= t_max_y && t_max_x <= t_max_z {
            bx += step_x;
            t_max_x += t_delta_x;
        } else if t_max_y <= t_max_z {
            by += step_y;
            t_max_y += t_delta_y;
        } else {
            bz += step_z;
            t_max_z += t_delta_z;
        }
    }

    let alpha = clamp(1.0 - transmittance, 0.0, 1.0);
    if shade_mode == 3u {
        let mean_t = select(0.0, scatter_weighted_t / scatter_weight_sum, scatter_weight_sum > 1e-6);
        let cam_z = (mean_t / vol_units_per_world_unit) * ahead_per_world_unit;
        out_rgba[idx] = vec4<f32>(rad.x, rad.y, rad.z, alpha);
        out_depth[idx] = select(DEPTH_INF, cam_z, scatter_weight_sum > 1e-6);
        out_aov[idx] = vec4<f32>(cam_z, integrated_density, integrated_emission, 0.0);
        return;
    }

    let has_emit = rad.x > 1e-4 || rad.y > 1e-4 || rad.z > 1e-4;
    if alpha <= 1e-3 && !has_emit {
        return;
    }
    let mean_t_vol = select(t_min_vol, weighted_t / weight_sum, weight_sum > 1e-6);
    let ahead_px = (mean_t_vol / vol_units_per_world_unit) * ahead_per_world_unit;
    out_depth[idx] = ahead_px;

    if shade_mode == 1u {
        out_rgba[idx] = vec4<f32>(u.flat_id.xyz * alpha, alpha);
    } else if shade_mode == 2u {
        let norm_d = clamp(ahead_px / max(u.light_dir_h.w * 4.0, 1.0), 0.0, 1.0);
        out_rgba[idx] = vec4<f32>(norm_d * alpha, norm_d * alpha, norm_d * alpha, alpha);
    } else {
        let out_a = max(alpha, clamp(max(max(rad.x, rad.y), rad.z), 0.0, 1.0));
        out_rgba[idx] = vec4<f32>(rad.x, rad.y, rad.z, out_a);
    }
}
