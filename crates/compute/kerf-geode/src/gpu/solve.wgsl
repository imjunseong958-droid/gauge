// Conjugate gradients on a graph's scalar system, with everything they need in the GPU's memory:
// the system, a GEODE V-cycle, the vectors and the numbers each step is
// decided by. An iteration is the same dispatches every time; those after the last find that
// said and do nothing.

struct Params {
    // What each kernel reads and writes: where it starts in `vectors`, or in `values` or `index`.
    a: u32,
    b: u32,
    c: u32,
    to: u32,
    rows: u32,
    columns: u32,
    diagonal: u32,
    couplings: u32,
    count: u32,
    summed: u32, // numbers a partial sum adds
    limit: f32,  // the square of what may be left
    x: f32,
    y: f32,
    z: f32,
    spare0: u32,
    spare1: u32,
}

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> index: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> vectors: array<f32>;
@group(0) @binding(4) var<storage, read_write> scalars: array<f32>;

const RZ: u32 = 0u;
const PQ: u32 = 1u;
const RR: u32 = 2u;
const RZ_NEXT: u32 = 3u;
const ALPHA: u32 = 4u;
const BETA: u32 = 5u;
const OVER: u32 = 6u;
const STEPS: u32 = 7u;
const PARTIALS: u32 = 8u;

fn element(gid: vec3<u32>, groups: vec3<u32>) -> u32 {
    return gid.y * groups.x * 64u + gid.x;
}

fn idle(i: u32) -> bool {
    return i >= u.count || scalars[OVER] > 0.0;
}

// x a + y b + z W c, a number at a time.
@compute @workgroup_size(64)
fn combine(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let i = element(gid, groups);
    if (idle(i)) {
        return;
    }
    var sum = u.z * values[u.diagonal + i] * vectors[u.c + i];
    if (u.x != 0.0) {
        sum += u.x * vectors[u.a + i];
    }
    if (u.y != 0.0) {
        sum += u.y * vectors[u.b + i];
    }
    vectors[u.to + i] = sum;
}

// x a + y M c.
@compute @workgroup_size(64)
fn multiply(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let i = element(gid, groups);
    if (idle(i)) {
        return;
    }
    var sum = values[u.diagonal + i] * vectors[u.c + i];
    let end = index[u.rows + i + 1u];
    for (var k = index[u.rows + i]; k < end; k++) {
        sum += values[u.couplings + k] * vectors[u.c + index[u.columns + k]];
    }
    sum *= u.y;
    if (u.x != 0.0) {
        sum += u.x * vectors[u.a + i];
    }
    vectors[u.to + i] = sum;
}

// Each coarse node's fine ones, weighed and summed.
@compute @workgroup_size(64)
fn restrict_down(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let i = element(gid, groups);
    if (idle(i)) {
        return;
    }
    var sum = 0.0;
    let end = index[u.rows + i + 1u];
    for (var k = index[u.rows + i]; k < end; k++) {
        let child = index[u.columns + k];
        sum += values[u.diagonal + child] * vectors[u.a + child];
    }
    vectors[u.to + i] = sum;
}

@compute @workgroup_size(64)
fn prolong_up(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let i = element(gid, groups);
    if (idle(i)) {
        return;
    }
    vectors[u.to + i] = values[u.diagonal + i] * vectors[u.a + index[u.columns + i]];
}

// A small matrix, all of it.
@compute @workgroup_size(64)
fn dense(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let i = element(gid, groups);
    if (idle(i)) {
        return;
    }
    var sum = 0.0;
    for (var k = 0u; k < u.count; k++) {
        sum += values[u.diagonal + i * u.count + k] * vectors[u.a + k];
    }
    vectors[u.to + i] = sum;
}

@compute @workgroup_size(64)
fn partial_sums(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let part = element(gid, groups);
    let first = part * u.summed;
    if (first >= u.count || scalars[OVER] > 0.0) {
        return;
    }
    var sum = 0.0;
    for (var i = first; i < min(first + u.summed, u.count); i++) {
        sum += vectors[u.a + i] * vectors[u.b + i];
    }
    scalars[PARTIALS + part] = sum;
}

@compute @workgroup_size(1)
fn whole_sum() {
    if (scalars[OVER] > 0.0) {
        return;
    }
    let parts = (u.count + u.summed - 1u) / u.summed;
    var sum = 0.0;
    for (var i = 0u; i < parts; i++) {
        sum += scalars[PARTIALS + i];
    }
    scalars[u.to] = sum;
}

// Nothing may be divided by, or gone along, that is not above 0.
fn sound(value: f32) -> bool {
    return value > 0.0 && value < 3.0e38;
}

@compute @workgroup_size(1)
fn how_far() {
    if (scalars[OVER] > 0.0) {
        return;
    }
    if (sound(scalars[PQ]) && sound(scalars[RZ])) {
        scalars[ALPHA] = scalars[RZ] / scalars[PQ];
        scalars[STEPS] += 1.0;
    } else {
        scalars[OVER] = 1.0;
    }
}

@compute @workgroup_size(64)
fn go(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let i = element(gid, groups);
    if (idle(i)) {
        return;
    }
    vectors[u.a + i] += scalars[ALPHA] * vectors[u.b + i];
    vectors[u.to + i] -= scalars[ALPHA] * vectors[u.c + i];
}

@compute @workgroup_size(1)
fn enough() {
    if (scalars[OVER] == 0.0 && !(scalars[RR] > u.limit)) {
        scalars[OVER] = 1.0;
    }
}

@compute @workgroup_size(1)
fn which_way() {
    if (scalars[OVER] > 0.0) {
        return;
    }
    if (sound(scalars[RZ_NEXT])) {
        scalars[BETA] = scalars[RZ_NEXT] / scalars[RZ];
        scalars[RZ] = scalars[RZ_NEXT];
    } else {
        scalars[OVER] = 1.0;
    }
}

@compute @workgroup_size(64)
fn turn(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let i = element(gid, groups);
    if (idle(i)) {
        return;
    }
    vectors[u.to + i] = vectors[u.a + i] + scalars[BETA] * vectors[u.to + i];
}
