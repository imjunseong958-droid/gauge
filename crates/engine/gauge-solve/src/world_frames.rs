//! Where a solved camera is at given times of its video: what `gauge world track --sample-at`
//! adds to a track.

use gauge_geom::lie::Se3;
use gauge_geom::place::Lens;
use serde::{Deserialize, Serialize};

use crate::camera_track::{CameraKeyframe, CameraTrackResult};

/// The vertical field of view at which a clip at z = 0 is its flat self, in degrees.
const RESTING_FOV_DEG: f64 = gauge_geom::place::Camera::RESTING_FOV;

// -- A solved camera at the times of the frames -------------------------------------------------

/// A camera at one time, in `gen=camera@1` parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampledCameraKey {
    pub t: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub pan: f64,
    pub tilt: f64,
    pub roll: f64,
    pub fov: f64,
}

/// A camera's keys in the order of their times, and the camera they give at any time.
struct Keyed {
    keys: Vec<SampledCameraKey>,
    aspect: f64,
}

impl Keyed {
    fn of(keyframes: &[CameraKeyframe], fov: f64, aspect: f64) -> Self {
        let mut keys: Vec<SampledCameraKey> = keyframes
            .iter()
            .map(|key| SampledCameraKey {
                t: key.at_secs,
                x: key.x,
                y: key.y,
                z: key.z,
                pan: key.pan,
                tilt: key.tilt,
                roll: key.roll,
                fov: key.fov,
            })
            .collect();
        if keys.is_empty() {
            keys.push(SampledCameraKey {
                t: 0.0,
                x: 0.0,
                y: 0.0,
                z: 0.0,
                pan: 0.0,
                tilt: 0.0,
                roll: 0.0,
                fov,
            });
        }
        keys.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
        Self { keys, aspect }
    }

    fn at(&self, t: f64) -> SampledCameraKey {
        let (first, last) = (self.keys[0], self.keys[self.keys.len() - 1]);
        if self.keys.len() == 1 || t <= first.t {
            return first;
        }
        if t >= last.t {
            return last;
        }
        for pair in self.keys.windows(2) {
            let (k0, k1) = (pair[0], pair[1]);
            if k0.t <= t && t <= k1.t {
                let span = k1.t - k0.t;
                let alpha = (t - k0.t) / (if span > 1e-9 { span } else { 1e-9 });
                // The frame as `aspect` across and one down: places in frame heights.
                let frame = (self.aspect, 1.0);
                let pose = |key: &SampledCameraKey| {
                    let lens = Lens {
                        at: [key.x, key.y, key.z],
                        tilt: key.tilt,
                        pan: key.pan,
                        roll: key.roll,
                        fov: key.fov,
                    };
                    Se3::from_lens(&lens, frame)
                };
                // A key's own pose at its own time, and between two the shortest way.
                let (from, to) = (pose(&k0), pose(&k1));
                let between = if alpha <= 0.0 {
                    from
                } else if alpha >= 1.0 {
                    to
                } else {
                    from.interpolate(&to, alpha)
                };
                let lens = between.to_lens(frame, k0.fov + (k1.fov - k0.fov) * alpha);
                return SampledCameraKey {
                    t,
                    x: lens.at[0],
                    y: lens.at[1],
                    z: lens.at[2],
                    pan: lens.pan,
                    tilt: lens.tilt,
                    roll: lens.roll,
                    fov: lens.fov,
                };
            }
        }
        last
    }
}

/// A lens a report gives, if it is one.
fn lens(fov: f64) -> Option<f64> {
    (fov.is_finite() && fov > 0.0).then_some(fov)
}

/// Where a tracked camera is at each of `times`, for a frame `aspect` times as wide as it is
/// tall: between two keys of a shot, the shortest way from one pose to the other; before a
/// shot's first key or after its last, that key; and where the track has several shots, the
/// camera of the shot each time is in, or of the nearest where it is in none.
pub fn sample_track(
    track: &CameraTrackResult,
    times: &[f64],
    aspect: f64,
) -> Vec<SampledCameraKey> {
    let resting = lens(track.fov_deg).unwrap_or(RESTING_FOV_DEG);
    let shot_camera = |index: usize| {
        let shot = &track.shots[index];
        let keyframes = if shot.keyframes.is_empty() && index == 0 {
            &track.keyframes
        } else {
            &shot.keyframes
        };
        Keyed::of(keyframes, lens(shot.fov_deg).unwrap_or(resting), aspect)
    };
    let cameras: Vec<(f64, f64, Keyed)> = match track.shots.len() {
        0 => vec![(0.0, 0.0, Keyed::of(&track.keyframes, resting, aspect))],
        1 => vec![(0.0, 0.0, shot_camera(0))],
        count => (0..count)
            .map(|index| {
                let shot = &track.shots[index];
                (shot.start_secs, shot.end_secs, shot_camera(index))
            })
            .collect(),
    };
    times
        .iter()
        .map(|t| {
            let mut chosen = &cameras[0].2;
            if cameras.len() > 1 {
                let mut nearest = f64::INFINITY;
                for (start, end, camera) in &cameras {
                    if *start - 1e-6 <= *t && *t <= *end + 1e-6 {
                        chosen = camera;
                        break;
                    }
                    let away = if *t < *start { *start - *t } else { *t - *end };
                    if away < nearest {
                        nearest = away;
                        chosen = camera;
                    }
                }
            }
            SampledCameraKey {
                t: *t,
                ..chosen.at(*t)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(at_secs: f64, x: f64, pan: f64, fov: f64) -> CameraKeyframe {
        CameraKeyframe {
            at_secs,
            x,
            y: 0.0,
            z: 0.0,
            pan,
            tilt: 0.0,
            roll: 0.0,
            fov,
        }
    }

    #[test]
    fn a_camera_between_two_keys_is_on_the_one_way_between_them() {
        let keys = |x: [f64; 2], pan: [f64; 2], tilt: [f64; 2], roll: [f64; 2]| Keyed {
            keys: (0..2)
                .map(|i| SampledCameraKey {
                    t: i as f64,
                    x: x[i],
                    y: -0.1 + 0.4 * i as f64,
                    z: 0.3 * i as f64,
                    pan: pan[i],
                    tilt: tilt[i],
                    roll: roll[i],
                    fov: 40.0 + 20.0 * i as f64,
                })
                .collect(),
            aspect: 16.0 / 9.0,
        };
        let whole = keys([0.2, -0.4], [-35.0, 50.0], [10.0, -20.0], [4.0, 170.0]);
        // Part of the way and then the rest of it arrives: the way is one way.
        let part = whole.at(0.37);
        let rest = Keyed {
            keys: vec![SampledCameraKey { t: 0.0, ..part }, whole.keys[1]],
            aspect: whole.aspect,
        }
        .at(1.0 - 1e-12);
        let to = whole.keys[1];
        for (got, asked) in [
            (rest.x, to.x),
            (rest.y, to.y),
            (rest.z, to.z),
            (rest.pan, to.pan),
            (rest.tilt, to.tilt),
            (rest.roll, to.roll),
        ] {
            assert!((got - asked).abs() < 1e-9, "{rest:?}");
        }
        // A key's time gives the key, read back as the same turn.
        let at_key = keys([0.0, 0.0], [-40.0, -40.0], [12.0, 12.0], [75.0, 75.0]).at(0.5);
        for (got, asked) in [
            (at_key.tilt, 12.0),
            (at_key.pan, -40.0),
            (at_key.roll, 75.0),
        ] {
            assert!((got - asked).abs() < 1e-9, "{at_key:?}");
        }
    }

    /// Cameras between two keys as the pose this file once worked out by hand gave them, to
    /// the bit (place, then pan, tilt and roll, then the lens), before it asked
    /// [`gauge_geom::lie::Se3`]: six pairs of keys as a tracker gives them, close together,
    /// and two far apart. The shared pose gives the same cameras to within what either
    /// rounds to.
    #[test]
    fn a_camera_between_two_keys_is_where_the_pose_worked_out_here_put_it() {
        type Key = [f64; 8];
        let key = |[t, x, y, z, pan, tilt, roll, fov]: Key| SampledCameraKey {
            t,
            x,
            y,
            z,
            pan,
            tilt,
            roll,
            fov,
        };
        #[rustfmt::skip]
        let cases: [(f64, f64, Key, Key, [u64; 7]); 8] = [
            (
                1.7777777777777777,
                0.2967422603733919,
                [0.0, -0.09446681356290873, 0.2240106129432185, -0.2944172108572284, -3.610903986772705, 6.04900770032128, -4.317970976674436, 34.51844304248705],
                [0.6924671917293702, -0.08026654741164237, 0.2061456580842201, -0.2816897956129906, -2.7360883976934436, 5.877469730469134, -4.225859516484808, 34.51844304248705],
                [0xbfb6a128c3ff64d0, 0x3fcbb1379c654736, 0xbfd27db7c342eb10, 0xc009e33b271de0c0, 0x4017e7161055caea, 0xc0111cd948cf9483, 0x4041425c5774290a],
            ),
            (
                2.39,
                0.46563914392919087,
                [0.0, -0.19136970092186123, -0.19726971282035533, -0.012960846788758085, -24.923591283013742, 15.31950285022856, -1.3647866352150495, 25.89652403462462],
                [0.48459920317360833, -0.1734238905329058, -0.20765286102871297, -0.0038939049698990813, -24.153372161894726, 15.99932412698789, -1.5457386307543832, 25.89652403462462],
                [0xbfc649cce37d7aab, 0xbfca870c3d7cee04, 0xbf71587962a0a500, 0xc0382efac6daf181, 0x402ff203697bb65d, 0xbff89f0826afa8b3, 0x4039e5829960ca6c],
            ),
            (
                0.5625,
                0.35457688395137715,
                [0.0, -0.06919838316288665, -0.08457186624259214, -0.0009871364520575021, 21.25042343929556, 14.05809190321203, -2.8832411511523537, 39.71602449087625],
                [0.6598103278945534, -0.07612418400202085, -0.09660702752349382, 0.007500185877924642, 20.424582702128443, 13.812265594134997, -2.5303215175008624, 39.71602449087625],
                [0xbfb2aa3012f9f421, 0xbfb74e445624aadb, 0x3f6d513743197a00, 0x4034ce8466bc940f, 0x402bd9ca7d47b5c9, 0xc0058d4ba05c0ade, 0x4043dba6b0c5b96a],
            ),
            (
                1.0,
                0.46966185177326053,
                [0.0, 0.2213266515072962, 0.15330840241176874, 0.11905522044203926, -22.19849118828615, -18.428520333886695, -2.6245326303014718, 31.471814359802686],
                [0.9598264163808728, 0.2323505992622423, 0.13644111153390737, 0.11970405394377968, -21.801166301180796, -18.070243053971748, -3.079737216856777, 31.471814359802686],
                [0x3fcd057fddc913e4, 0x3fc2916464052b98, 0x3fbe90cd60e1c630, 0xc03600eba2620ac1, 0xc03240eacdfc26ca, 0xc006c82000ea056b, 0x403f78c8d36d22be],
            ),
            (
                0.5625,
                0.3869412406454314,
                [0.0, -0.22292456726645488, 0.2045358589350263, -0.014963589346941475, -4.328746270202004, 1.6942834759433758, 0.37180741689883945, 26.82207812967492],
                [0.5508613527071888, -0.2129226105548766, 0.20961750789435976, 0.004046583420554448, -3.838888222373003, 0.8131291389728943, 0.04962742746107274, 26.82207812967492],
                [0xbfcba3c9548cb92c, 0x3fcaa25a89e51ca2, 0xbf5a2b318ec8c800, 0xc00fe19a665cac14, 0x3ff13363b5c2c38c, 0x3fc2b92a0ce2062f, 0x403ad273b659b5ec],
            ),
            (
                1.0,
                0.2441245881638019,
                [0.0, -0.19338022034930655, 0.05188890284060749, -0.03590018181863841, 10.743091355178471, -6.506203531620166, 4.242342910429381, 65.03985915878742],
                [0.6654418720208692, -0.20271559862694288, 0.0583496887466539, -0.05517180133160613, 11.484137985627415, -5.841660890765007, 4.211941099755901, 65.03985915878742],
                [0xbfc930077ad34853, 0x3fabc4262f9528fd, 0xbfa6031f95fd4ca0, 0x402607bb86de6aee, 0xc0190cc0f453a69c, 0x4010ebb493b01ea8, 0x4050428d0d6ddc09],
            ),
            (
                1.7777777777777777,
                0.028439747230769585,
                [0.0, 2.8711155786421303, 1.6145817060810206, -2.7892162772742806, 107.42776309274564, 75.02920960068559, -144.59515543609743, 40.455750793938584],
                [0.5, 0.5884899090378557, -1.5020220852980468, -2.174925518861749, -152.30825904820688, 60.93810690145688, -138.91810815800835, 78.56800345551541],
                [0x4005f692cf07340d, 0x3ff7161984e9cc36, 0xc0076034c67978cc, 0x405ce1957521c6f2, 0x4052a038b4c2b0e1, 0xc061b8a1c27a45fc, 0x40454fd0b2b16a9e],
            ),
            (
                1.0,
                0.3731603761748483,
                [0.0, 0.6678142758208514, 0.41204025122408083, 1.9582913282739565, 84.50856257792321, -46.70527742605451, 156.79555812599233, 25.5014046625331],
                [0.5, 1.8006492896049613, -1.2722310842981386, 1.709599115020752, -127.90070657837191, 71.67133609177873, 165.66397895864424, 86.61714684759187],
                [0x3ffbebf8ad7e0e40, 0xbfe6fa4b0fcb9772, 0x3ff78c9ba969b3a8, 0x4064e61bf025c388, 0x40466c8d63691249, 0x405d008705d51245, 0x4051c7412605d5af],
            ),
        ];
        for (aspect, t, from, to, before) in cases {
            let keyed = Keyed {
                keys: vec![key(from), key(to)],
                aspect,
            };
            let got = keyed.at(t);
            let before = before.map(f64::from_bits);
            for (got, before) in [got.x, got.y, got.z].into_iter().zip(&before[..3]) {
                assert!((got - before).abs() < 1e-12, "t {t}: {got} for {before}");
            }
            // Degrees.
            for (got, before) in [got.pan, got.tilt, got.roll].into_iter().zip(&before[3..6]) {
                assert!((got - before).abs() < 1e-11, "t {t}: {got} for {before}");
            }
            assert_eq!(got.fov.to_bits(), before[6].to_bits(), "t {t}");
        }
    }

    #[test]
    fn a_time_is_given_the_camera_of_the_shot_it_is_in() {
        let shot = |index: usize, start: f64, end: f64, keys: Vec<CameraKeyframe>| {
            serde_json::json!({
                "index": index, "clip_id": format!("cam{index}"), "start_secs": start,
                "end_secs": end, "regime": "pure_rotation", "fov_deg": 50.0, "keyframes": keys,
                "tracked_points": 0, "inlier_points": 0, "mean_reproj_px": 0.0,
                "gric_homography": 0.0, "gric_essential": 0.0,
            })
        };
        let track: CameraTrackResult = serde_json::from_value(serde_json::json!({
            "regime": "pure_rotation", "fov_deg": 50.0, "keyframes": [],
            "tracked_points": 0, "inlier_points": 0, "mean_reproj_px": 0.0,
            "gric_homography": 0.0, "gric_essential": 0.0, "elapsed_ms": 0, "script": "",
            "shots": [
                shot(0, 0.0, 1.0, vec![key(0.0, 0.0, 0.0, 50.0), key(1.0, 0.0, 20.0, 60.0)]),
                shot(1, 1.5, 2.5, vec![key(1.5, 0.3, -10.0, 50.0), key(2.5, 0.5, -10.0, 50.0)]),
            ],
        }))
        .unwrap();
        let got = sample_track(&track, &[0.0, 0.5, 1.2, 1.4, 2.0, 9.0], 16.0 / 9.0);
        assert_eq!(
            got.iter().map(|k| k.t).collect::<Vec<_>>(),
            [0.0, 0.5, 1.2, 1.4, 2.0, 9.0]
        );
        assert_eq!((got[0].pan, got[0].fov), (0.0, 50.0));
        // Half of the way through a pan, with the lens half of the way too.
        assert!((got[1].pan - 10.0).abs() < 1e-9 && (got[1].fov - 55.0).abs() < 1e-12);
        // Between the shots: the nearer one's nearest key.
        assert_eq!(got[2].pan, 20.0);
        assert_eq!((got[3].pan, got[3].x), (-10.0, 0.3));
        assert!((got[4].x - 0.4).abs() < 1e-9 && (got[4].pan + 10.0).abs() < 1e-9);
        assert_eq!(got[5].x, 0.5);
    }
}
