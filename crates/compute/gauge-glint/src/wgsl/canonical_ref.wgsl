// GLINT 1/4x CanonicalRefFusion (Nearest-Neighbor Query Downsampler + 3D Euclidean RBF + Feature Cross-Attention).

struct DownsampleQueryParams {
    in_w: u32,
    in_h: u32,
    fw: u32,
    fh: u32,
    target_eid: u32,
    has_entity_id: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dqp: DownsampleQueryParams;
@group(0) @binding(1) var<storage, read> full_xyz: array<f32>;
@group(0) @binding(2) var<storage, read> full_ent: array<u32>;
@group(0) @binding(3) var<storage, read_write> ds_xyz: array<f32>;
@group(0) @binding(4) var<storage, read_write> ds_mask: array<u32>;

fn is_fin_ref(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

@compute @workgroup_size(16, 16, 1)
fn downsample_canon_query(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dqp.fw || gid.y >= dqp.fh) {
        return;
    }
    let hw_in = dqp.in_w * dqp.in_h;
    let fhw = dqp.fw * dqp.fh;
    let dst = gid.y * dqp.fw + gid.x;
    let sy = (gid.y * dqp.in_h) / max(dqp.fh, 1u);
    let sx = (gid.x * dqp.in_w) / max(dqp.fw, 1u);
    let src = sy * dqp.in_w + sx;

    let x = full_xyz[src];
    let y = full_xyz[hw_in + src];
    let z = full_xyz[2u * hw_in + src];
    let fin = is_fin_ref(x) && is_fin_ref(y) && is_fin_ref(z);
    ds_xyz[dst] = select(0.0, x, fin);
    ds_xyz[fhw + dst] = select(0.0, y, fin);
    ds_xyz[2u * fhw + dst] = select(0.0, z, fin);

    var ent_ok = true;
    if (dqp.has_entity_id != 0u && dqp.target_eid > 0u) {
        ent_ok = full_ent[src] == dqp.target_eid;
    }
    ds_mask[dst] = select(0u, 1u, fin && ent_ok);
}

struct RefParams {
    fh: u32,
    fw: u32,
    feat_dim: u32,
    ref_dim: u32,
    num_tokens: u32,
    inv_2sig2: f32,
    scale_qk: f32,
    accumulate: u32,
};

@group(0) @binding(0) var<uniform> rp: RefParams;
@group(0) @binding(1) var<storage, read> q_xyz: array<f32>;     // [3, fh*fw]
@group(0) @binding(2) var<storage, read> q_feat: array<f32>;    // [ref_dim, fh*fw]
@group(0) @binding(3) var<storage, read> q_mask: array<u32>;    // [fh*fw] (0/1)
@group(0) @binding(4) var<storage, read> ref_xyz: array<f32>;   // [num_tokens, 4] (x,y,z,valid)
@group(0) @binding(5) var<storage, read> k_tok: array<f32>;     // [num_tokens, ref_dim]
@group(0) @binding(6) var<storage, read> v_tok: array<f32>;     // [num_tokens, feat_dim]
@group(0) @binding(7) var<storage, read_write> fused_out: array<f32>; // [feat_dim, fh*fw]

@compute @workgroup_size(16, 16, 1)
fn canonical_ref_attend(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rp.fw || gid.y >= rp.fh) {
        return;
    }
    let fhw = rp.fh * rp.fw;
    let q_idx = gid.y * rp.fw + gid.x;
    if (q_mask[q_idx] == 0u || rp.num_tokens == 0u) {
        if (rp.accumulate == 0u) {
            for (var ch: u32 = 0u; ch < rp.feat_dim; ch = ch + 1u) {
                fused_out[ch * fhw + q_idx] = 0.0;
            }
        }
        return;
    }

    let qx = q_xyz[q_idx];
    let qy = q_xyz[fhw + q_idx];
    let qz = q_xyz[2u * fhw + q_idx];

    var max_logit: f32 = -1e30;
    var min_dist2: f32 = 1e6;
    for (var t: u32 = 0u; t < rp.num_tokens; t = t + 1u) {
        let valid = ref_xyz[t * 4u + 3u] > 0.5;
        var logit: f32 = -1e4;
        if (valid) {
            let dx = qx - ref_xyz[t * 4u];
            let dy = qy - ref_xyz[t * 4u + 1u];
            let dz = qz - ref_xyz[t * 4u + 2u];
            let d2 = dx * dx + dy * dy + dz * dz;
            min_dist2 = min(min_dist2, d2);
            var qk: f32 = 0.0;
            for (var r: u32 = 0u; r < rp.ref_dim; r = r + 1u) {
                qk = qk + q_feat[r * fhw + q_idx] * k_tok[t * rp.ref_dim + r];
            }
            logit = -d2 * rp.inv_2sig2 + qk * rp.scale_qk;
        }
        max_logit = max(max_logit, logit);
    }

    var sum_exp: f32 = 0.0;
    for (var t: u32 = 0u; t < rp.num_tokens; t = t + 1u) {
        let valid = ref_xyz[t * 4u + 3u] > 0.5;
        var logit: f32 = -1e4;
        if (valid) {
            let dx = qx - ref_xyz[t * 4u];
            let dy = qy - ref_xyz[t * 4u + 1u];
            let dz = qz - ref_xyz[t * 4u + 2u];
            let d2 = dx * dx + dy * dy + dz * dz;
            var qk: f32 = 0.0;
            for (var r: u32 = 0u; r < rp.ref_dim; r = r + 1u) {
                qk = qk + q_feat[r * fhw + q_idx] * k_tok[t * rp.ref_dim + r];
            }
            logit = -d2 * rp.inv_2sig2 + qk * rp.scale_qk;
        }
        sum_exp = sum_exp + exp(logit - max_logit);
    }

    let inv_sum = 1.0 / max(sum_exp, 1e-24);
    let geo_gate = exp(-min_dist2 * rp.inv_2sig2);

    for (var ch: u32 = 0u; ch < rp.feat_dim; ch = ch + 1u) {
        var acc: f32 = 0.0;
        for (var t: u32 = 0u; t < rp.num_tokens; t = t + 1u) {
            if (ref_xyz[t * 4u + 3u] > 0.5) {
                let dx = qx - ref_xyz[t * 4u];
                let dy = qy - ref_xyz[t * 4u + 1u];
                let dz = qz - ref_xyz[t * 4u + 2u];
                let d2 = dx * dx + dy * dy + dz * dz;
                var qk: f32 = 0.0;
                for (var r: u32 = 0u; r < rp.ref_dim; r = r + 1u) {
                    qk = qk + q_feat[r * fhw + q_idx] * k_tok[t * rp.ref_dim + r];
                }
                let logit = -d2 * rp.inv_2sig2 + qk * rp.scale_qk;
                let w = exp(logit - max_logit) * inv_sum;
                acc = acc + w * v_tok[t * rp.feat_dim + ch];
            }
        }
        let val = geo_gate * acc;
        let out_idx = ch * fhw + q_idx;
        if (rp.accumulate != 0u) {
            fused_out[out_idx] = fused_out[out_idx] + val;
        } else {
            fused_out[out_idx] = val;
        }
    }
}
