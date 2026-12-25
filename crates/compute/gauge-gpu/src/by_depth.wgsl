
// Clips in depth that cross, over `src` (`three_d::composite_by_depth`). Appended to `picture.wgsl`
// for its blend modes: `aux` holds the clips' pictures one below another, and `depths` how far along
// the camera's way each is at each pixel.

struct Layer {
    opacity: f32,
    blend: u32,
    // It is not drawn, and what is behind it at a pixel is drawn by as much less of the pixel as
    // it covers.
    hides: u32,
    unused: u32,
};

@group(0) @binding(4) var depths: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> layers: array<Layer>;
@group(0) @binding(6) var depth_out: texture_storage_2d<r32float, write>;
// `src` as it would be with none of the layers that hide ever laid, read where `u.a.w` says
// there is one: what is behind one of them and shows through it is seen over this, not over the
// layer that hides it, which `src` has in it already (`three_d::composite_by_depth`).
@group(0) @binding(7) var without: texture_2d<f32>;

const SAME_DEPTH: f32 = 0.01;
const MOST_LAYERS: u32 = 32u;
const NOT_THERE: f32 = 1e29;

fn tile_origin(layer: u32, size: vec2<i32>, cols: u32) -> vec2<i32> {
    let col = i32(layer % cols);
    let row = i32(layer / cols);
    return vec2(col * size.x, row * size.y);
}

fn depth_of(layer: u32, x: i32, y: i32, size: vec2<i32>, cols: u32) -> f32 {
    let o = tile_origin(layer, size, cols);
    return textureLoad(depths, vec2(x + o.x, y + o.y), 0).r;
}

// `cover`: how much of a pixel the nearer of two planes covers in front of the farther.
fn cover(far: u32, near: u32, x: i32, y: i32, size: vec2<i32>, cols: u32) -> f32 {
    let df_here = depth_of(far, x, y, size, cols);
    let dn_here = depth_of(near, x, y, size, cols);
    let here = df_here - dn_here;
    let w = size.x;
    let h = size.y;
    var change_across = 0.0;
    if x + 1 < w {
        let df_a = depth_of(far, x + 1, y, size, cols);
        let dn_a = depth_of(near, x + 1, y, size, cols);
        if df_a < NOT_THERE && dn_a < NOT_THERE {
            change_across = abs((df_a - dn_a) - here);
        }
    } else if x > 0 {
        let df_a = depth_of(far, x - 1, y, size, cols);
        let dn_a = depth_of(near, x - 1, y, size, cols);
        if df_a < NOT_THERE && dn_a < NOT_THERE {
            change_across = abs((df_a - dn_a) - here);
        }
    }
    var change_down = 0.0;
    if y + 1 < h {
        let df_d = depth_of(far, x, y + 1, size, cols);
        let dn_d = depth_of(near, x, y + 1, size, cols);
        if df_d < NOT_THERE && dn_d < NOT_THERE {
            change_down = abs((df_d - dn_d) - here);
        }
    } else if y > 0 {
        let df_d = depth_of(far, x, y - 1, size, cols);
        let dn_d = depth_of(near, x, y - 1, size, cols);
        if df_d < NOT_THERE && dn_d < NOT_THERE {
            change_down = abs((df_d - dn_d) - here);
        }
    }
    let change = change_across + change_down;
    if change < 1e-3 {
        return 1.0;
    }
    return min(0.5 + max(here, 0.0) / change, 1.0);
}

@compute @workgroup_size(16, 16)
fn by_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let size = vec2<i32>(textureDimensions(dst));
    let x = i32(id.x);
    let y = i32(id.y);
    let cols = max(u.a.z, 1u);
    let count = min(arrayLength(&layers), MOST_LAYERS);
    var here: array<u32, 32>;
    var held = 0u;
    for (var index = 0u; index < count; index++) {
        let o = tile_origin(index, size, cols);
        if textureLoad(aux, vec2(x + o.x, y + o.y), 0).a <= 0.0 {
            continue;
        }
        // Past all that is farther, and at the same depth past those too, so that clips that do not
        // differ stack as their tracks do.
        let depth = depth_of(index, x, y, size, cols);
        var place = held;
        for (var other = 0u; other < held; other++) {
            if depth_of(here[other], x, y, size, cols) < depth - SAME_DEPTH {
                place = other;
                break;
            }
        }
        for (var moved = held; moved > place; moved--) {
            here[moved] = here[moved - 1u];
        }
        here[place] = index;
        held += 1u;
    }
    var out = textureLoad(src, vec2(x, y), 0);
    // What is under those that hide, and the layers laid so far over it.
    let held_out = u.a.w != 0u && u.a.x == 0u;
    var under = vec4(0.0);
    if held_out {
        under = textureLoad(without, vec2(x, y), 0);
    }
    var top_d = 1e30;
    // The one drawn before, which is the one the next shares a pixel with.
    var before = MOST_LAYERS;
    for (var place = 0u; place < held; place++) {
        let index = here[place];
        if layers[index].hides != 0u {
            continue;
        }
        var shared_by = 1.0;
        if before < MOST_LAYERS {
            shared_by = cover(before, index, x, y, size, cols);
        }
        before = index;
        // How much of the pixel is seen of it past those that hide: each takes as much of it as
        // it covers of the pixel in front of it. Hard, none of it is seen past one that is
        // nearer, and all of it past one that is farther.
        var seen = 1.0;
        // Of those that hide and cover any of the pixel: how many, how much of the pixel is
        // before them all, and whether each is before all of this one.
        var hiders = 0u;
        var clear = 1.0;
        var all_before = true;
        for (var other = 0u; other < held; other++) {
            let hider = here[other];
            if layers[hider].hides == 0u {
                continue;
            }
            let nearer = other > place;
            if u.a.x != 0u {
                if nearer {
                    seen = 0.0;
                }
                continue;
            }
            var front = 0.0;
            if nearer {
                front = cover(index, hider, x, y, size, cols);
            } else {
                front = 1.0 - cover(hider, index, x, y, size, cols);
            }
            let ho = tile_origin(hider, size, cols);
            let alpha = textureLoad(aux, vec2(x + ho.x, y + ho.y), 0).a;
            let covers = clamp(alpha * layers[hider].opacity, 0.0, 1.0);
            seen *= 1.0 - covers * front;
            if covers > 0.0 {
                hiders += 1u;
                clear *= 1.0 - front;
                all_before = all_before && front >= 1.0;
            }
        }
        if u.a.x != 0u {
            if shared_by < 0.5 || seen <= 0.0 {
                continue;
            }
            shared_by = 1.0;
        }
        let o = tile_origin(index, size, cols);
        let color = textureLoad(aux, vec2(x + o.x, y + o.y), 0);
        // As much of it as goes over the canvas as it is. The rest of what is seen of it is
        // behind what hides and seen through it, over what is under them both, where one canvas
        // without those that hide says what that is: where there is one of them, or it is
        // behind them all.
        var over_canvas = seen;
        if held_out {
            let laid = mix(under, color * (layers[index].opacity * shared_by), id.xy, layers[index].blend);
            var ahead = seen;
            if hiders == 1u || all_before {
                ahead = clear;
            }
            let behind = seen - ahead;
            if behind > 0.0 {
                out += (laid - under) * behind;
                over_canvas = ahead;
            }
            under = laid;
        }
        if u.a.x == 0u {
            shared_by *= over_canvas;
        }
        out = mix(out, color * (layers[index].opacity * shared_by), id.xy, layers[index].blend);
        top_d = depth_of(index, x, y, size, cols);
    }
    textureStore(dst, vec2(x, y), out);
    if u.a.y != 0u {
        textureStore(depth_out, vec2(x, y), vec4(top_d, 0.0, 0.0, 0.0));
    }
}
