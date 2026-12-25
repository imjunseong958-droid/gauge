//! 3-Band Hybrid Room Acoustics coupled-rooms test directly through `render_atomic` (zero legacy DAW/SFX).

use gauge_audio::studio::{run_studio_request, AudioStudioRequest};
use serde_json::{json, Value};

/// A carpeted room at one end of a concrete hall, its doorway open or walled up.
fn building(door: bool) -> Value {
    let slab = |center: [f64; 3], half: [f64; 3], material: &str| json!({"center": center, "half_extents": half, "material": material});
    let mut walls = vec![
        slab([-5.0, 0.0, -3.375], [0.1, 3.0, 2.625], "concrete"),
        slab([-5.0, 0.0, 3.375], [0.1, 3.0, 2.625], "concrete"),
        slab([-5.0, 1.25, 0.0], [0.1, 1.75, 0.75], "concrete"),
        slab([-8.55, -2.95, 0.0], [3.4, 0.04, 5.9], "fabric"),
        slab([-8.55, 2.95, 0.0], [3.4, 0.04, 5.9], "fabric"),
    ];
    if !door {
        walls.push(slab([-5.0, -1.75, 0.0], [0.1, 1.25, 0.75], "concrete"));
    }
    json!(walls)
}

fn late_reverb(door: bool, from: [f64; 3], to: [f64; 3]) -> Value {
    gauge_engine::init_unified_backends();
    let graph = gauge_audio::atomic::atomic_snare_spec(185.0, 1.35, 1.0, 0.25, 5.0);
    let request: AudioStudioRequest = serde_json::from_value(json!({
        "op": "render_atomic",
        "graph": graph,
        "duration_sec": 0.1,
        "spatial": {
            "emitter": {"id": "s", "position": from, "velocity": [0.0, 0.0, 0.0]},
            "listener": {"pose": {"rot": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}, "trans": to}, "velocity": [0.0, 0.0, 0.0]},
            "walls": building(door),
            "room_size": [24.0, 6.0, 12.0],
            "room_material": "concrete",
        },
        "out": format!("gauge_coupled_{}.wav", std::process::id()),
    }))
    .expect("a render_atomic spatial request");
    let told = run_studio_request(&request, &std::env::temp_dir()).expect("rendered");
    let _ = std::fs::remove_file(told["out"].as_str().unwrap());
    told["transfer"]["late_reverb"].clone()
}

#[test]
fn a_spatial_room_rings_as_long_as_the_hall_next_door() {
    let (dry, dry_far) = ([-8.0, 0.0, 2.0], [-9.0, 0.0, -2.0]);
    let hall = [6.0, 0.0, 2.0];
    // 3.99 s by a Monte Carlo trace of the same building; one room's estimate says 0.86.
    let heard = late_reverb(true, hall, dry_far);
    let seconds = heard["rt60_sec"].as_f64().unwrap();
    assert!((3.2..4.8).contains(&seconds), "{heard}");

    let share = |door: bool| {
        late_reverb(door, dry, dry_far)["second_slope"]["energy_share"]
            .as_f64()
            .unwrap_or(0.0)
    };
    let (open, shut) = (share(true), share(false));
    assert!(
        open > 1e-5 && open > 4.0 * shut,
        "through the door {open:.2e}, through the wall {shut:.2e}"
    );
}
