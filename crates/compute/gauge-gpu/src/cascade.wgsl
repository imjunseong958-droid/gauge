// The light many scatterings leave in a volume, solved without its fields leaving the GPU.
//
// It answers `J = T J + j0`: `T` is one sweep of three radiance cascades over the volume's cells
// (gauge-sim's `rc3d_sweep_moments_rgb`, ray for ray), and the solve is flexible GCR over
// diffusion, one multigrid V-cycle a step. The scalars of the solve stay here as well, so all
// of it is recorded at once: a step after the one that met the tolerance finds that said and
// does nothing.

struct Params {
    dims: vec4<u32>,   // the cells each way, and how many there are
    grid: vec4<u32>,   // of a multigrid level: its cells each way, and where its numbers start
    coarse: vec4<u32>, // of the level under it
    slots: vec4<u32>,  // the vector read, the vector written, the step, the flags
    span: vec4<u32>,   // invocations in a row of groups, in all; numbers a partial sum adds; colour
    scale: vec4<f32>,  // a cell's side, how far a ray may go, the tolerance squared, a cell's volume
    albedo: vec4<f32>,
    sky: vec4<f32>,
    ground: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: Params;
// To a cell: its extinction, its clumping, how much gets through each of its six faces, how much
// of the light beyond each seeps in, how much seeps out in all.
@group(0) @binding(1) var<storage, read> cells: array<f32>;
// Vectors of three channels, each a channel after another.
@group(0) @binding(2) var<storage, read_write> vectors: array<f32>;
// Each cell's source and extinction, then the rays of the middle cascade, then of the far one.
@group(0) @binding(3) var<storage, read_write> light: array<vec4<f32>>;
// Of each level and channel: the diagonal, what couples a cell to the next along x, y and z, the
// right side, and the answer.
@group(0) @binding(4) var<storage, read_write> levels: array<f32>;
@group(0) @binding(5) var<storage, read> dirs: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> scalars: array<f32>;

const WITH_EXTERNAL: u32 = 1u; // the light from outside the volume and what it emits
const LEFT_OVER: u32 = 2u;     // write `v - T v`, not `T v`
const ALWAYS: u32 = 4u;        // even where the solve is done
const CLUMPED: u32 = 8u;
const WALLED: u32 = 16u;
const SEEPING: u32 = 64u;
const BLENDED: u32 = 32u;      // rays to each probe above, not between them, where light gets far

const PER_CELL: u32 = 16u;

const RHS2: u32 = 0u;
const LEFT2: u32 = 1u;
const DONE: u32 = 2u;
const STEPS: u32 = 3u;
const ALPHA: u32 = 4u;
const MET: u32 = 5u;
const WINDOW: u32 = 8u;
const NORMS: u32 = 8u;
const BETAS: u32 = 16u;
const DOTS: u32 = 24u;
const PARTIALS: u32 = 40u;
const FIRST_BASIS: u32 = 4u;

const DIAGONAL: u32 = 0u;
const COUPLING: u32 = 1u;
const RIGHT: u32 = 4u;
const ANSWER: u32 = 5u;
const FIELDS: u32 = 6u;

fn has(flag: u32) -> bool {
    return (u.slots.w & flag) != 0u;
}

fn item(gid: vec3<u32>) -> u32 {
    return gid.y * u.span.x + gid.x;
}

fn idle(id: u32) -> bool {
    return id >= u.span.y || (scalars[MET] > 0.0 && !has(ALWAYS));
}

fn at_slot(slot: u32, channel: u32, cell: u32) -> u32 {
    return (slot * 3u + channel) * u.dims.w + cell;
}

fn read3(slot: u32, cell: u32) -> vec3<f32> {
    return vec3<f32>(
        vectors[at_slot(slot, 0u, cell)],
        vectors[at_slot(slot, 1u, cell)],
        vectors[at_slot(slot, 2u, cell)],
    );
}

// ---------------------------------------------------------------- the sweep

@compute @workgroup_size(64)
fn source(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let sigma = cells[id * PER_CELL];
    var emitted = sigma * u.albedo.xyz * read3(u.slots.x, id);
    if (has(WITH_EXTERNAL)) {
        emitted += read3(2u, id);
    }
    light[id] = vec4<f32>(emitted, sigma);
}

struct Traced {
    light: vec3<f32>,
    through: f32,
    left: bool, // the volume, rather than ended in it
}

// `(1 - exp(-sigma d)) / sigma`, which `1 - exp` in single precision loses where little is in the
// way.
fn held(sigma: f32, d: f32, passed: f32) -> f32 {
    let depth = sigma * d;
    if (depth < 0.02) {
        return d * (1.0 - depth * (0.5 - depth * (1.0 / 6.0 - depth / 24.0)));
    }
    return (1.0 - passed) / sigma;
}

fn trace(p0: vec3<f32>, p1: vec3<f32>) -> Traced {
    var out: Traced;
    out.light = vec3<f32>(0.0);
    out.through = 1.0;
    out.left = false;
    let way = p1 - p0;
    let far = length(way);
    if (far <= 1e-6) {
        return out;
    }
    let d = way / far;
    let limit = vec3<f32>(u.dims.xyz);
    var enter = 0.0;
    var leave = far;
    for (var a = 0u; a < 3u; a++) {
        if (abs(d[a]) < 1e-7) {
            if (p0[a] < 0.0 || p0[a] > limit[a]) {
                out.left = true;
                return out;
            }
            continue;
        }
        let ta = -p0[a] / d[a];
        let tb = (limit[a] - p0[a]) / d[a];
        enter = max(enter, min(ta, tb));
        if (max(ta, tb) < leave) {
            leave = max(ta, tb);
            out.left = true;
        }
        if (enter > leave) {
            out.left = true;
            return out;
        }
    }
    if (leave <= enter + 1e-6) {
        return out;
    }
    let inside = p0 + d * (enter + min(1e-4, 0.25 * (leave - enter)));
    var cell = clamp(vec3<i32>(floor(inside)), vec3<i32>(0), vec3<i32>(u.dims.xyz) - vec3<i32>(1));
    var step = vec3<i32>(-1);
    var gap = vec3<f32>(1e30);
    var next = vec3<f32>(1e30);
    for (var a = 0u; a < 3u; a++) {
        if (d[a] > 0.0) {
            step[a] = 1;
        }
        if (abs(d[a]) > 1e-7) {
            gap[a] = 1.0 / abs(d[a]);
            next[a] = (f32(cell[a] + max(step[a], 0)) - p0[a]) / d[a];
        }
    }
    let clumped = has(CLUMPED);
    let walled = has(WALLED);
    var now = enter;
    // Of a clumped volume, light goes two ways, each through its own share of what is there.
    var lit_a = vec3<f32>(0.0);
    var lit_b = vec3<f32>(0.0);
    var pass_a = 1.0;
    var pass_b = 1.0;
    var depth = 0.0;
    var clumps = 0.0;
    let most = u.dims.x + u.dims.y + u.dims.z + 3u;
    for (var i = 0u; i < most; i++) {
        if (now >= leave - 1e-6) {
            break;
        }
        var axis = 2u;
        if (next.x <= next.y && next.x <= next.z) {
            axis = 0u;
        } else if (next.y <= next.z) {
            axis = 1u;
        }
        let until = min(next[axis], leave);
        let length = max(until - now, 0.0) * u.scale.x;
        now = until;
        let id = (u32(cell.z) * u.dims.y + u32(cell.y)) * u.dims.x + u32(cell.x);
        let here = light[id];
        if (clumped) {
            let beta = cells[id * PER_CELL + 1u];
            let wide = 1.0 + beta + sqrt(beta * (1.0 + beta));
            let da = length * (1.0 + beta) / wide;
            let db = length * wide;
            let ea = exp(-here.w * da);
            let eb = exp(-here.w * db);
            // Each way's share of the source is what it holds over what it goes through.
            lit_a += pass_a * held(here.w, da, ea) * here.xyz;
            lit_b += pass_b * held(here.w, db, eb) * here.xyz;
            pass_a *= ea;
            pass_b *= eb;
            depth += here.w * length;
            clumps += beta * here.w * length;
        } else {
            let e = exp(-here.w * length);
            lit_a += pass_a * held(here.w, length, e) * here.xyz;
            pass_a *= e;
            pass_b = pass_a;
        }
        if (next[axis] > leave + 1e-4) {
            break;
        }
        if (walled) {
            let through = cells[id * PER_CELL + 2u + 2u * axis + u32(max(step[axis], 0))];
            pass_a *= through;
            pass_b *= through;
        }
        if (pass_a < 1e-12 && pass_b < 1e-12) {
            pass_a = 0.0;
            pass_b = 0.0;
            out.left = false;
            break;
        }
        cell[axis] += step[axis];
        next[axis] += gap[axis];
        if (cell[axis] < 0 || cell[axis] >= i32(u.dims[axis])) {
            out.left = true;
            break;
        }
    }
    if (clumped) {
        var mean = 0.0;
        if (depth > 1e-12) {
            mean = clamp(clumps / depth, 0.0, 2.0);
        }
        let lean = 0.5 * sqrt(mean / (1.0 + mean));
        out.light = (0.5 + lean) * lit_a + (0.5 - lean) * lit_b;
        out.through = (0.5 + lean) * pass_a + (0.5 - lean) * pass_b;
    } else {
        out.light = lit_a;
        out.through = pass_a;
    }
    return out;
}

fn around(d: vec3<f32>) -> vec3<f32> {
    if (!has(WITH_EXTERNAL)) {
        return vec3<f32>(0.0);
    }
    if (d.y >= 0.0) {
        return u.sky.xyz;
    }
    return u.ground.xyz;
}

fn probe(id: u32, across: vec3<u32>, spacing: f32) -> vec3<f32> {
    let place = vec3<u32>(id % across.x, (id / across.x) % across.y, id / (across.x * across.y));
    return (vec3<f32>(place) + vec3<f32>(0.5)) * spacing;
}

@compute @workgroup_size(64)
fn far_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let origin = probe(id / 128u, u.dims.xyz >> vec3<u32>(2u), 4.0);
    let d = dirs[40u + id % 128u].xyz;
    let ray = trace(origin + 6.0 * d, origin + u.scale.y * d);
    var lit = ray.light;
    if (ray.left) {
        lit += ray.through * around(d);
    }
    light[u.dims.w * 5u + id] = vec4<f32>(lit, ray.through);
}

// The light toward direction `a` of a probe of cascade `level` (0 or 1) at `from`: along each of
// the four finer directions in it, what is met on the way to the probes of the cascade above, and
// what those see beyond.
fn gather(origin: vec3<f32>, a: u32, level: u32) -> vec4<f32> {
    let above = level + 1u;
    let spacing = f32(1u << above);
    let across = u.dims.xyz >> vec3<u32>(above);
    let start = select(1.5, 0.0, level == 0u);
    let end = select(6.0, 1.5, level == 0u);
    let own = dirs[select(8u, 0u, level == 0u) + a].xyz;
    let first_dir = select(40u, 8u, level == 0u);
    let first_ray = u.dims.w * select(5u, 1u, level == 0u);
    let rays = select(128u, 32u, level == 0u);
    let walled = has(WALLED);

    let place = origin / spacing - vec3<f32>(0.5);
    let low = clamp(vec3<i32>(floor(place)), vec3<i32>(0), vec3<i32>(across) - vec3<i32>(1));
    let along = clamp(place - vec3<f32>(low), vec3<f32>(0.0), vec3<f32>(1.0));
    var to_each = walled;
    if (!walled && has(BLENDED)) {
        let at = min(vec3<u32>(floor(origin)), u.dims.xyz - vec3<u32>(1u));
        let sigma = cells[((at.z * u.dims.y + at.y) * u.dims.x + at.x) * PER_CELL];
        to_each = sigma * u.scale.x * f32(1u << level) < 1.5;
    }

    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let finer = a * 4u + k;
        let d = dirs[first_dir + finer].xyz;
        let p0 = origin + start * select(d, own, walled);
        var ray: Traced;
        if (!to_each) {
            ray = trace(p0, origin + end * d);
        }
        for (var corner = 0u; corner < 8u; corner++) {
            let high = vec3<u32>(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
            let w3 = select(vec3<f32>(1.0) - along, along, high == vec3<u32>(1u));
            let weight = 0.25 * w3.x * w3.y * w3.z;
            if (weight <= 1e-9) {
                continue;
            }
            let up = min(vec3<u32>(low) + high, across - vec3<u32>(1u));
            if (to_each) {
                ray = trace(p0, (vec3<f32>(up) + vec3<f32>(0.5)) * spacing + end * d);
            }
            var beyond = vec4<f32>(around(d), 0.0);
            if (!ray.left) {
                let index = (up.z * across.y + up.y) * across.x + up.x;
                beyond = light[first_ray + index * rays + finer];
            }
            sum += weight * vec4<f32>(ray.light + ray.through * beyond.xyz, ray.through * beyond.w);
        }
    }
    return sum;
}

@compute @workgroup_size(64)
fn middle_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let origin = probe(id / 32u, u.dims.xyz >> vec3<u32>(1u), 2.0);
    light[u.dims.w + id] = gather(origin, id % 32u, 1u);
}

// `swept`, the light a sweep brings a cell, with what seeps between it and those about it: rays
// start in the middle of a cell, and out of a thick one hardly any gets.
fn seeped(id: u32, swept: vec3<f32>) -> vec3<f32> {
    let first = id * PER_CELL + 8u;
    let all = cells[first + 6u];
    if (all <= 0.0) {
        return swept;
    }
    let place = place_of(u.dims, id);
    var sum = swept;
    var stride = 1u;
    for (var a = 0u; a < 3u; a++) {
        for (var up = 0u; up < 2u; up++) {
            var beyond = vec3<f32>(0.0);
            if (up == 1u && place[a] + 1u < u.dims[a]) {
                beyond = read3(u.slots.x, id + stride);
            } else if (up == 0u && place[a] > 0u) {
                beyond = read3(u.slots.x, id - stride);
            } else if (has(WITH_EXTERNAL)) {
                beyond = 0.5 * (u.sky.xyz + u.ground.xyz);
                if (a == 1u) {
                    beyond = select(u.ground.xyz, u.sky.xyz, up == 1u);
                }
            }
            sum += cells[first + 2u * a + up] * beyond;
        }
        stride *= u.dims[a];
    }
    return sum / (1.0 + all);
}

@compute @workgroup_size(64)
fn near_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let origin = probe(id, u.dims.xyz, 1.0);
    var sum = vec3<f32>(0.0);
    for (var a = 0u; a < 8u; a++) {
        sum += gather(origin, a, 0u).xyz;
    }
    sum *= 0.125;
    if (has(SEEPING)) {
        sum = seeped(id, sum);
    }
    if (has(LEFT_OVER)) {
        sum = read3(u.slots.x, id) - sum;
    }
    for (var c = 0u; c < 3u; c++) {
        vectors[at_slot(u.slots.y, c, id)] = sum[c];
    }
}

// ---------------------------------------------------------------- diffusion, by multigrid

fn stored(grid: vec4<u32>, channel: u32, field: u32, cell: u32) -> u32 {
    return grid.w + (channel * FIELDS + field) * grid.x * grid.y * grid.z + cell;
}

fn cell_at(grid: vec4<u32>, place: vec3<u32>) -> u32 {
    return (place.z * grid.y + place.y) * grid.x + place.x;
}

fn place_of(grid: vec4<u32>, id: u32) -> vec3<u32> {
    return vec3<u32>(id % grid.x, (id / grid.x) % grid.y, id / (grid.x * grid.y));
}

// What the cells about it give a cell of `u.grid`.
fn from_around(channel: u32, place: vec3<u32>, id: u32) -> f32 {
    var sum = 0.0;
    var stride = 1u;
    for (var a = 0u; a < 3u; a++) {
        let coupling = COUPLING + a;
        if (place[a] + 1u < u.grid[a]) {
            sum += levels[stored(u.grid, channel, coupling, id)]
                * levels[stored(u.grid, channel, ANSWER, id + stride)];
        }
        if (place[a] > 0u) {
            sum += levels[stored(u.grid, channel, coupling, id - stride)]
                * levels[stored(u.grid, channel, ANSWER, id - stride)];
        }
        stride *= u.grid[a];
    }
    return sum;
}

// The operator of the level under: what eight cells lose and give as one. Light spreads between
// cells twice as wide half as readily as their faces sum to, since it has twice as far to go.
@compute @workgroup_size(64)
fn coarsen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (id >= u.span.y) {
        return;
    }
    let place = place_of(u.coarse, id);
    for (var channel = 0u; channel < 3u; channel++) {
        var kept = 0.0;
        var coupling = vec3<f32>(0.0);
        var from_below = vec3<f32>(0.0);
        for (var child = 0u; child < 8u; child++) {
            let high = vec3<u32>(child & 1u, (child >> 1u) & 1u, child >> 2u);
            let fine = 2u * place + high;
            let cell = cell_at(u.grid, fine);
            var own = levels[stored(u.grid, channel, DIAGONAL, cell)];
            var stride = 1u;
            for (var a = 0u; a < 3u; a++) {
                let up = levels[stored(u.grid, channel, COUPLING + a, cell)];
                own -= up;
                if (high[a] == 1u) {
                    coupling[a] += 0.5 * up;
                }
                if (fine[a] > 0u) {
                    let down = levels[stored(u.grid, channel, COUPLING + a, cell - stride)];
                    own -= down;
                    if (high[a] == 0u) {
                        from_below[a] += 0.5 * down;
                    }
                }
                stride *= u.grid[a];
            }
            kept += max(own, 0.0);
        }
        for (var a = 0u; a < 3u; a++) {
            levels[stored(u.coarse, channel, COUPLING + a, id)] = coupling[a];
            kept += coupling[a] + from_below[a];
        }
        levels[stored(u.coarse, channel, DIAGONAL, id)] = kept;
    }
}

@compute @workgroup_size(64)
fn pose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let scattered = cells[id * PER_CELL] * u.scale.w * u.albedo.xyz * read3(u.slots.x, id);
    for (var c = 0u; c < 3u; c++) {
        levels[stored(u.grid, c, RIGHT, id)] = scattered[c];
        levels[stored(u.grid, c, ANSWER, id)] = 0.0;
    }
}

// Each cell of one colour of a checkerboard, answered by the cells of the other about it.
@compute @workgroup_size(64)
fn smooth_colour(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let place = place_of(u.grid, id);
    if (((place.x + place.y + place.z) & 1u) != u.span.w) {
        return;
    }
    for (var c = 0u; c < 3u; c++) {
        let diagonal = levels[stored(u.grid, c, DIAGONAL, id)];
        if (diagonal > 0.0) {
            levels[stored(u.grid, c, ANSWER, id)] =
                (levels[stored(u.grid, c, RIGHT, id)] + from_around(c, place, id)) / diagonal;
        }
    }
}

@compute @workgroup_size(64)
fn restrict_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let place = place_of(u.coarse, id);
    for (var c = 0u; c < 3u; c++) {
        var sum = 0.0;
        for (var child = 0u; child < 8u; child++) {
            let fine = 2u * place + vec3<u32>(child & 1u, (child >> 1u) & 1u, child >> 2u);
            let cell = cell_at(u.grid, fine);
            sum += levels[stored(u.grid, c, RIGHT, cell)] + from_around(c, fine, cell)
                - levels[stored(u.grid, c, DIAGONAL, cell)]
                    * levels[stored(u.grid, c, ANSWER, cell)];
        }
        levels[stored(u.coarse, c, RIGHT, id)] = sum;
        levels[stored(u.coarse, c, ANSWER, id)] = 0.0;
    }
}

@compute @workgroup_size(64)
fn prolong_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let parent = cell_at(u.coarse, place_of(u.grid, id) / vec3<u32>(2u));
    for (var c = 0u; c < 3u; c++) {
        levels[stored(u.grid, c, ANSWER, id)] += levels[stored(u.coarse, c, ANSWER, parent)];
    }
}

// The direction a step goes: what is left, and what diffusion says that scatters into.
@compute @workgroup_size(64)
fn direct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    for (var c = 0u; c < 3u; c++) {
        vectors[at_slot(u.slots.y, c, id)] =
            vectors[at_slot(u.slots.x, c, id)] + levels[stored(u.grid, c, ANSWER, id)];
    }
}

// ---------------------------------------------------------------- the solve

fn basis(kept: u32) -> u32 {
    return FIRST_BASIS + 2u * kept;
}

// The vectors whose products with the step's own a step needs: itself, what is left, what is left
// with itself, and each kept from before.
@compute @workgroup_size(64)
fn products(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let all = 3u * u.dims.w;
    let parts = (all + u.span.z - 1u) / u.span.z;
    let which = id / parts;
    let own = basis(u.slots.z % WINDOW) + 1u;
    var a = own;
    var b = own;
    if (which == 1u) {
        b = 1u;
    } else if (which == 2u) {
        a = 1u;
        b = 1u;
    } else if (which > 2u) {
        let kept = which - 3u;
        if (kept >= u.slots.z || kept == u.slots.z % WINDOW) {
            scalars[PARTIALS + id] = 0.0;
            return;
        }
        b = basis(kept) + 1u;
    }
    let first = (id % parts) * u.span.z;
    var sum = 0.0;
    for (var i = first; i < min(first + u.span.z, all); i++) {
        sum += vectors[a * all + i] * vectors[b * all + i];
    }
    scalars[PARTIALS + id] = sum;
}

@compute @workgroup_size(64)
fn sums(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (idle(id)) {
        return;
    }
    let parts = (3u * u.dims.w + u.span.z - 1u) / u.span.z;
    var sum = 0.0;
    for (var i = 0u; i < parts; i++) {
        sum += scalars[PARTIALS + id * parts + i];
    }
    scalars[DOTS + id] = sum;
}

@compute @workgroup_size(1)
fn decide() {
    scalars[DONE] = scalars[MET];
    if (scalars[DONE] > 0.0) {
        return;
    }
    let kept = u.slots.z % WINDOW;
    let left = scalars[DOTS + 2u];
    if (u.slots.z == 0u) {
        scalars[RHS2] = left;
    }
    var norm = scalars[DOTS];
    for (var j = 0u; j < WINDOW; j++) {
        var beta = 0.0;
        if (j < u.slots.z && j != kept && scalars[NORMS + j] > 0.0) {
            beta = scalars[DOTS + 3u + j] / scalars[NORMS + j];
            norm -= beta * beta * scalars[NORMS + j];
        }
        scalars[BETAS + j] = beta;
    }
    var alpha = 0.0;
    if (norm > 1e-6 * scalars[DOTS]) {
        alpha = scalars[DOTS + 1u] / norm;
    } else {
        norm = 0.0;
    }
    scalars[NORMS + kept] = norm;
    scalars[ALPHA] = alpha;
    let after = max(left - alpha * scalars[DOTS + 1u], 0.0);
    scalars[LEFT2] = after;
    scalars[STEPS] += 1.0;
    // Nothing left to go along ends it as well.
    if (after <= u.scale.z * scalars[RHS2] || alpha == 0.0) {
        scalars[MET] = 1.0;
    }
}

@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (id >= u.span.y || scalars[DONE] > 0.0) {
        return;
    }
    let all = 3u * u.dims.w;
    let kept = u.slots.z % WINDOW;
    let z = basis(kept) * all + id;
    let w = z + all;
    var along = vectors[z];
    var gives = vectors[w];
    for (var j = 0u; j < min(u.slots.z, WINDOW); j++) {
        let beta = scalars[BETAS + j];
        if (j != kept) {
            along -= beta * vectors[basis(j) * all + id];
            gives -= beta * vectors[(basis(j) + 1u) * all + id];
        }
    }
    vectors[z] = along;
    vectors[w] = gives;
    vectors[id] += scalars[ALPHA] * along;
    vectors[all + id] -= scalars[ALPHA] * gives;
}

// Less than no light is none.
@compute @workgroup_size(64)
fn positive(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = item(gid);
    if (id < u.span.y) {
        vectors[id] = max(vectors[id], 0.0);
    }
}
