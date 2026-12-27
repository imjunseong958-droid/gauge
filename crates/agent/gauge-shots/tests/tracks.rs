//! A clip read from footage ([`gauge_shots::tracks`]), by whoever says when its frames may be
//! drawn.

use gauge_shots::tracks;
use std::cell::Cell;

/// A follower over a block that fills the middle of the frame, for twelve frames. A point holds
/// to a corner of the block, and has nothing to hold to in its middle.
fn project() -> gauge_model::Project {
    let box_json = |w: f64, h: f64| {
        format!(
            "{{\"nodes\":[{{\"id\":\"b\",\"op\":\"seed_box\",\"size\":[{w},{h},0.05],\"divs\":[1,1,1]}}],\"output\":\"b\"}}"
        )
        .replace('"', "\\\"")
    };
    let doc = format!(
        concat!(
            "gauge 1\n",
            "project name=\"Tracks\"\n",
            "sequence s1 rate=24 size=320x180 audio=48000\n",
            "  world seconds=0.5\n",
            "    physics\n",
            "      sensor cam kind=camera pos=0,0,2 q=1,0,0,0 fov=45\n",
            "      visual_mesh block pos=0,0,-1 q=1,0,0,0 scale=1,1,1 color=0.878,0.502,0.188 unlit=true graph=\"{}\"\n",
            "      visual_mesh follower pos=0,0,-0.5 q=1,0,0,0 scale=1,1,1 color=0.188,0.627,0.878 unlit=true graph=\"{}\"\n",
            "    output\n",
            "      cut c0 observer=cam out=0 dur=352800000 world=0\n",
        ),
        box_json(1.326, 0.746),
        box_json(0.12, 0.12),
    );
    gauge_runtime::parse_document(&doc).expect("the document")
}

#[test]
fn a_clip_is_followed_only_while_its_frames_may_be_drawn() {
    let project = project();
    let (corner, middle) = ([0.35, 0.35], [0.5, 0.5]);
    // Every frame let be drawn, the clip is followed all its way: by the point where there
    // is something to hold to, and by the thing the point is on where there is not.
    for (point, as_a_thing) in [(corner, false), (middle, true)] {
        let read = tracks::moves(&project, "follower", point, || Some(()))
            .expect("followed")
            .expect("nothing kept a frame from being drawn");
        assert_eq!(
            (read.frames, read.lost_at, read.as_a_thing),
            (12, None, as_a_thing)
        );
    }
    // Three frames in, no more may be: none is asked for after, and a clip followed that
    // far is no read of it, either way.
    for point in [corner, middle] {
        let asked = Cell::new(0);
        let three = || {
            asked.set(asked.get() + 1);
            (asked.get() <= 3).then_some(())
        };
        assert_eq!(tracks::moves(&project, "follower", point, three), Ok(None));
        assert_eq!(asked.get(), 4);
    }
    // The same of what is cut out of it.
    let none = || None::<()>;
    let cut = tracks::matte(&project, "follower", &[middle], &[], none);
    assert_eq!(cut, Ok(None));
}
