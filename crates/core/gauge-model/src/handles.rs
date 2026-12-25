//! Cage handles, as a `mesh` clip's `handles` writes them.
//!
//! A handle moves what of a skinned mesh hangs on one joint: `<target>:dx,dy,dz`, or with a turn
//! `<target>:dx,dy,dz,rx,ry,rz`. The target is a skin joint's index, a node's name, or part of a
//! name. `dx,dy,dz` is how far, in frame heights at `scale=1` (x right, y down, z away), and
//! `rx,ry,rz` its turn about its own anchor in degrees, `Ry(ry)·Rx(rx)·Rz(rz)`, as a clip's
//! `rotate_x`, `rotate_y` and `rotation` turn it.
//!
//! One text holds several. Held still (`handles="0:0.1,0,0 top:0,0.2,0"`) they are apart by
//! spaces or `;`, and one that does not read is passed over, as it always was ([`read`]).
//! Keyframed (`handles={0f:0:0,0,0 12f:0:0.1,0,0;top:0,0.2,0:ease}`) a key is one word of its
//! group, so its handles are joined by `;` alone and each of them has to read ([`parse_key`]).
//! Between two keys every target blends on its own ([`blend`]), which is how the channels of a
//! glb's `animation=cage` move a joint.

use gauge_geom::lie::Quat;

/// One handle: the joint it moves, and how.
#[derive(Clone, Debug, PartialEq)]
pub struct Handle {
    /// A skin joint's index, a node's name, or part of a name.
    pub target: String,
    /// How far it moves, in frame heights at `scale=1`: right, down, away.
    pub by: [f64; 3],
    /// Its turn about its anchor, `[rx, ry, rz]` in degrees. None where only a move is written,
    /// which prints as it was written.
    pub turn: Option<[f64; 3]>,
}

/// The largest number a key holds, either way, which is far past any frame. A blend stops a
/// move there too, so that two keys blended past either of them, as a curve that overshoots
/// blends them, still give a key.
const REACH: f64 = 1e9;

/// What a handle is told when it does not read.
fn unread(text: &str) -> String {
    format!("handle `{text}` should read id:dx,dy,dz or id:dx,dy,dz,rx,ry,rz")
}

/// One handle, `<target>:` and three or six numbers.
fn handle(text: &str) -> Option<Handle> {
    let (target, numbers) = text.split_once(':')?;
    if target.is_empty() {
        return None;
    }
    let numbers: Vec<f64> = numbers
        .split(',')
        .map(|number| number.parse().ok().filter(|n: &f64| n.is_finite()))
        .collect::<Option<_>>()?;
    let (by, turn) = match numbers[..] {
        [dx, dy, dz] => ([dx, dy, dz], None),
        [dx, dy, dz, rx, ry, rz] => ([dx, dy, dz], Some([rx, ry, rz])),
        _ => return None,
    };
    Some(Handle {
        target: target.to_owned(),
        by,
        turn,
    })
}

/// The handles of a text held still, as they are written apart.
fn apart(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| c.is_whitespace() || c == ';')
        .filter(|entry| !entry.is_empty())
}

/// The handles a text held still gives the renderer: those that read, in order. One that does
/// not is passed over, and one target named twice is two handles.
pub fn read(text: &str) -> Vec<Handle> {
    apart(text).filter_map(handle).collect()
}

/// The handles of a text held still where each of them reads, or what the first that does not
/// should have been.
pub fn parse(text: &str) -> Result<Vec<Handle>, String> {
    apart(text)
        .map(|entry| handle(entry).ok_or_else(|| unread(entry)))
        .collect()
}

/// The handles of one key: at least one, joined by `;` with no space, each of them reading, no
/// target twice, every number within a thousand million, and no target holding what would end
/// the key's word in a document (a space, `{`, `}`, `"` or `=`).
pub fn parse_key(text: &str) -> Result<Vec<Handle>, String> {
    if text.is_empty() {
        return Err("a key needs a handle, as in 0:0,0,0".to_owned());
    }
    if text.chars().any(char::is_whitespace) {
        return Err(format!(
            "a key joins its handles with `;` and holds no space, unlike `{text}`"
        ));
    }
    let mut handles: Vec<Handle> = Vec::new();
    for entry in text.split(';') {
        let handle = handle(entry).ok_or_else(|| unread(entry))?;
        let target = &handle.target;
        if target.chars().any(|c| matches!(c, '{' | '}' | '"' | '=')) {
            return Err(format!(
                "handle `{target}` is named with a brace, a quote or `=`, which a key cannot hold"
            ));
        }
        let numbers = handle.by.iter().chain(handle.turn.iter().flatten());
        if let Some(number) = numbers.copied().find(|number| number.abs() > REACH) {
            return Err(format!(
                "handle `{target}`: {number} is outside -{REACH}..{REACH}"
            ));
        }
        if handles.iter().any(|other| other.target == *target) {
            return Err(format!("handle `{target}` is given twice in one key"));
        }
        handles.push(handle);
    }
    Ok(handles)
}

/// Handles as one text, joined by `;`: what both a text held still and a key read back as they
/// are here, each number written as shortly as reads back the same. Handles a key may hold
/// ([`parse_key`]) print as a key.
pub fn print(handles: &[Handle]) -> String {
    use std::fmt::Write as _;
    let mut text = String::new();
    for (index, handle) in handles.iter().enumerate() {
        if index > 0 {
            text.push(';');
        }
        text.push_str(&handle.target);
        let numbers = handle.by.iter().chain(handle.turn.iter().flatten());
        for (index, number) in numbers.enumerate() {
            text.push(if index == 0 { ':' } else { ',' });
            // Nothing is written -0.
            let number = if *number == 0.0 { 0.0 } else { *number };
            write!(text, "{number}").expect("writing to a String cannot fail");
        }
    }
    text
}

/// A turn as the renderer makes one of a handle's three angles; none is no turn.
fn turn_of(turn: Option<[f64; 3]>) -> Quat {
    turn.map_or(Quat::IDENTITY, |[rx, ry, rz]| {
        Quat::from_euler_yxz_deg(rx, ry, rz)
    })
}

/// One target `t` of the way from `from` to `to`, either of which may not name it.
fn between(target: &str, from: Option<&Handle>, to: Option<&Handle>, t: f64) -> Handle {
    let still = [0.0; 3];
    let (a, b) = (from.map_or(still, |h| h.by), to.map_or(still, |h| h.by));
    let turn = match (from.and_then(|h| h.turn), to.and_then(|h| h.turn)) {
        (None, None) => None,
        (a, b) => {
            let (rx, ry, rz) = turn_of(a).slerp(turn_of(b), t).to_euler_yxz_deg();
            // Angles read back off a quaternion have their last bits astray (a 5 comes back
            // 4.999999999999999, a 0 as 2e-37): a billionth of a degree of each is kept.
            Some([rx, ry, rz].map(|angle| (angle * 1e9).round() / 1e9))
        }
    };
    Handle {
        target: target.to_owned(),
        by: [0, 1, 2].map(|axis| (a[axis] + (b[axis] - a[axis]) * t).clamp(-REACH, REACH)),
        turn,
    }
}

/// Key `a` `t` of the way to key `b`, `t` already eased: each target on its own, by the text
/// that names it. Its move goes straight from one to the other and its turn the short way round
/// (a slerp); a target one of them does not name is still there, neither moved nor turned. Past
/// 0 or 1 it keeps going the same way, a move as far as a key may hold.
///
/// At 0 it is `a` and at 1 it is `b`, as they are. Anywhere else a turn comes back as the three
/// angles of the turn blended, each to a billionth of a degree, which need not be near either
/// key's angles: tilted to ±90° the other two turn about one axis, and it is then written with
/// `rz` 0. The turn those angles make is the blended one all the same, to a millionth of a
/// radian.
///
/// Each of `a` and `b` names a target once, as a key does ([`parse_key`]).
pub fn blend(a: &[Handle], b: &[Handle], t: f64) -> Vec<Handle> {
    if t == 0.0 {
        return a.to_vec();
    }
    if t == 1.0 {
        return b.to_vec();
    }
    let named = |handles: &[Handle], target: &str| handles.iter().any(|h| h.target == target);
    let both = a.iter().map(|from| {
        let to = b.iter().find(|to| to.target == from.target);
        between(&from.target, Some(from), to, t)
    });
    let arriving = b
        .iter()
        .filter(|to| !named(a, &to.target))
        .map(|to| between(&to.target, None, Some(to), t));
    both.chain(arriving).collect()
}

/// The text of key `a` `t` of the way to key `b` ([`blend`]), itself a key. None where either
/// is not one ([`parse_key`]), which is every text but a `mesh` clip's keyframed `handles`.
pub fn blend_keys(a: &str, b: &str, t: f64) -> Option<String> {
    let (from, to) = (parse_key(a).ok()?, parse_key(b).ok()?);
    // At a key it is that key as it was written.
    Some(if t == 0.0 {
        a.to_owned()
    } else if t == 1.0 {
        b.to_owned()
    } else {
        print(&blend(&from, &to, t))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A joint's index or a name, some of them names an interpolation or a curve would have:
    /// few enough that two keys often name the same one.
    fn target() -> impl Strategy<Value = String> {
        prop_oneof![
            (0u32..6).prop_map(|index| index.to_string()),
            "[A-Za-z_][A-Za-z0-9_.,#()-]{0,8}",
            Just("ease".to_owned()),
            Just("0.5,0,0.5,1".to_owned()),
        ]
    }

    /// A number a document would write, or any a key may hold.
    fn number() -> impl Strategy<Value = f64> {
        prop_oneof![
            (-2000i32..2000).prop_map(|hundredths| f64::from(hundredths) / 100.0),
            -REACH..REACH,
        ]
    }

    /// Angles, with the tilts at and beside ±90°, where the other two turn about one axis.
    fn turn() -> impl Strategy<Value = [f64; 3]> {
        let tilt = prop_oneof![
            -180.0..180.0f64,
            Just(90.0),
            Just(-90.0),
            (-1e-6..1e-6f64).prop_map(|off| 90.0 + off),
            (-1e-6..1e-6f64).prop_map(|off| -90.0 + off),
        ];
        (tilt, -180.0..180.0f64, -180.0..180.0f64).prop_map(|(rx, ry, rz)| [rx, ry, rz])
    }

    /// The handles of one key: one to five targets, each once.
    fn key() -> impl Strategy<Value = Vec<Handle>> {
        let handle = (
            target(),
            [number(), number(), number()],
            proptest::option::of(turn()),
        )
            .prop_map(|(target, by, turn)| Handle { target, by, turn });
        proptest::collection::vec(handle, 1..6).prop_map(|mut handles| {
            let mut seen = std::collections::HashSet::new();
            handles.retain(|handle| seen.insert(handle.target.clone()));
            handles
        })
    }

    /// How far apart two turns are, in radians.
    fn apart_by(a: Quat, b: Quat) -> f64 {
        let dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
        2.0 * dot.abs().min(1.0).acos()
    }

    proptest! {
        #[test]
        fn handles_print_as_a_key_that_reads_back_the_same(key in key()) {
            let printed = print(&key);
            let read_back = parse_key(&printed);
            prop_assert_eq!(read_back.as_ref(), Ok(&key), "{}", printed);
            prop_assert_eq!(print(&read_back.unwrap()), printed.clone());
            // Held still, the same text gives the renderer the same handles.
            prop_assert_eq!(parse(&printed), Ok(key.clone()), "{}", printed);
            prop_assert_eq!(read(&printed), key);
        }

        /// Contract 2's blend, worked out here from the quaternions themselves: each target
        /// on its own, a move straight across and a turn the short way round, a target one
        /// key does not name still there. What comes back is a key again, whose angles make
        /// that turn however near ±90° it tilts.
        #[test]
        fn two_keys_blend_each_target_on_its_own(
            a in key(),
            b in key(),
            t in prop_oneof![0.001..0.999f64, -5.0..6.0f64],
        ) {
            let (from, to) = (print(&a), print(&b));
            prop_assert_eq!(blend_keys(&from, &to, 0.0), Some(from.clone()));
            prop_assert_eq!(blend_keys(&from, &to, 1.0), Some(to.clone()));
            prop_assert_eq!(blend(&a, &b, 0.0), a.clone());
            prop_assert_eq!(blend(&a, &b, 1.0), b.clone());

            let text = blend_keys(&from, &to, t).expect("two keys blend");
            let blended = parse_key(&text);
            prop_assert!(blended.is_ok(), "{} is not a key: {:?}", text, blended);
            let blended = blended.unwrap();
            let named = |key: &[Handle], target: &str| {
                key.iter().find(|handle| handle.target == target).cloned()
            };
            let targets: std::collections::BTreeSet<&str> =
                a.iter().chain(&b).map(|handle| handle.target.as_str()).collect();
            prop_assert_eq!(blended.len(), targets.len(), "{}", text);
            for target in targets {
                let (from, to) = (named(&a, target), named(&b, target));
                let got = named(&blended, target).expect("every target of either key");
                for axis in 0..3 {
                    let (start, end) = (
                        from.as_ref().map_or(0.0, |h| h.by[axis]),
                        to.as_ref().map_or(0.0, |h| h.by[axis]),
                    );
                    let want = (start + (end - start) * t).clamp(-REACH, REACH);
                    prop_assert!(
                        (got.by[axis] - want).abs() <= 1e-9 * want.abs().max(1.0),
                        "{} moves {} not {}", target, got.by[axis], want
                    );
                }
                let (start, end) = (
                    turn_of(from.and_then(|h| h.turn)),
                    turn_of(to.and_then(|h| h.turn)),
                );
                let off = apart_by(turn_of(got.turn), start.slerp(end, t));
                prop_assert!(off < 1e-6, "{} turns {} rad off in {}", target, off, text);
            }
        }
    }

    #[test]
    fn a_key_that_does_not_read_is_refused_and_held_still_it_is_passed_over() {
        for (key, why) in [
            ("", "needs a handle"),
            ("0:0,0,0;", "should read"),
            ("0:0,0", "should read"),
            ("0:0,0,0,0", "should read"),
            ("0:0,0,0,0,0,0,0", "should read"),
            ("0:0,0,x", "should read"),
            ("0:0,0,NaN", "should read"),
            ("0:0,0,inf", "should read"),
            (":0,0,0", "should read"),
            ("top", "should read"),
            ("0:0,0,0 1:0,0,0", "no space"),
            ("0: 0,0,0", "no space"),
            ("a b:0,0,0", "no space"),
            ("0:0,0,0\t", "no space"),
            ("a=b:0,0,0", "cannot hold"),
            ("a{:0,0,0", "cannot hold"),
            ("a\":0,0,0", "cannot hold"),
            ("0:0,0,0;0:1,0,0", "twice"),
            ("0:0,2000000000,0", "outside"),
            ("0:0,0,0,0,-2000000000,0", "outside"),
        ] {
            let refused = parse_key(key).expect_err(key);
            assert!(refused.contains(why), "{key}: {refused}");
            assert_eq!(blend_keys(key, "0:0,0,0", 0.5), None, "{key}");
            assert_eq!(blend_keys("0:0,0,0", key, 0.5), None, "{key}");
        }
        // Held still, what reads is kept and the rest passed over, a target given twice too.
        let held = "0:0.1,0,0  top:0,0.2 ;; 0:1,0,0,0,0,10\tbad 2:0,0,NaN name:0,-0.5,0";
        let targets: Vec<String> = read(held).into_iter().map(|h| h.target).collect();
        assert_eq!(targets, ["0", "0", "name"]);
        assert!(parse(held).unwrap_err().contains("top:0,0.2"));
        assert_eq!(read("0:0,2000000000,0").len(), 1);
    }
}
