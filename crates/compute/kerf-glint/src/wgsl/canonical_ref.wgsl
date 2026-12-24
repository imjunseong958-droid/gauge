// GLINT 1/4x CanonicalRefFusion (3D Euclidean RBF + Feature Cross-Attention).

struct RefParams {
    fh: u32,
    fw: u32,
    feat_dim: u32,
    ref_dim: u32,
    num_tokens: u32,
    inv_2sig2: f32,
    scale_qk: f32,
    _pad: u32,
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
        for (var ch: u32 = 0u; ch < rp.feat_dim; ch = ch + 1u) {
            fused_out[ch * fhw + q_idx] = 0.0;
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
        fused_out[ch * fhw + q_idx] = geo_gate * acc;
    }
}
