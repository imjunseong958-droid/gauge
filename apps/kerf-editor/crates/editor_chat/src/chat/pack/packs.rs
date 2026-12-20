//! The packs Kerf has published, one entry each. A new one is an entry
//! here and its name in [`super::ON`].

use super::trim::{confetti, leaves, petals, rain, snow, Fall};
use super::{Dab, Pack};
use std::time::Duration;

/// Every pack there is, for what checks them all against the standard.
pub const ALL: [&Pack; 6] = [&WINTER, &SPRING, &SUMMER, &AUTUMN, &PARTY, &BETWEEN];

const fn fall(ink: char, count: u32, seconds_tenths: u64, drifts: bool, tall: i32) -> Option<Fall> {
    Some(Fall {
        ink,
        count,
        takes: Duration::from_millis(seconds_tenths * 100),
        drifts,
        tall,
    })
}

/// A scarf at the neck: his, and hers in another colour.
const SCARF: &[Dab] = &[
    (3, 8, 'S'),
    (3, 9, 'S'),
    (3, 10, 'S'),
    (3, 11, 'S'),
    (4, 11, 'S'),
    (5, 11, 'S'),
];
const SCARF_HERS: &[Dab] = &[
    (3, 8, 'p'),
    (3, 9, 'p'),
    (3, 10, 'p'),
    (3, 11, 'p'),
    (4, 11, 'p'),
    (5, 11, 'p'),
];

pub const WINTER: Pack = Pack {
    name: "Winter",
    line: "What are we making today?",
    wear: [SCARF, SCARF_HERS],
    edge: Some(snow),
    ends: [
        &["..nnn.....", ".nnnnnn...", "nnnnnnnnn.", "nnnnnnnnnn"],
        &["....nn...", "..nnnnnn.", "nnnnnnnnn"],
    ],
    corner: &[
        // Short icicles under the end of the snow.
        (6, 0, 'n', 0.6),
        (7, 0, 'n', 0.8),
        (7, 1, 'n', 0.8),
        (8, 0, 'n', 0.6),
        (10, 0, 'n', 0.8),
        (10, 1, 'n', 0.8),
        (11, 0, 'n', 0.6),
        (14, 0, 'n', 0.6),
        (15, 0, 'n', 0.8),
        (15, 1, 'n', 0.8),
        (17, 0, 'n', 0.6),
        (20, 0, 'n', 0.6),
        // A glint of frost down the far side, where no writing goes.
        (3, 4, 'n', 0.3),
        (4, 5, 'n', 0.3),
        (3, 5, 'n', 0.5),
        (2, 5, 'n', 0.3),
        (3, 6, 'n', 0.3),
        (2, 8, 'n', 0.2),
        (5, 2, 'n', 0.16),
        (3, 2, 'n', 0.1),
    ],
    fall: fall('n', 8, 110, false, 1),
};

/// A plum blossom in his beak.
const BLOSSOM: &[Dab] = &[
    (0, 15, 'P'),
    (1, 14, 'P'),
    (1, 15, 'S'),
    (1, 16, 'P'),
    (2, 15, 'P'),
];

pub const SPRING: Pack = Pack {
    name: "Spring",
    line: "Start with a rough cut.",
    wear: [BLOSSOM, &[]],
    edge: Some(petals),
    ends: [
        &[
            "....P.......",
            "...PSP...P..",
            "....P...PSP.",
            "....T....P..",
            "TTTTTTTTTT..",
        ],
        &["...P....", ".PpPP.p."],
    ],
    corner: &[],
    fall: fall('P', 3, 90, true, 1),
};

/// A lotus leaf held over the head, against the rain.
const LEAF: &[Dab] = &[
    (-2, 8, 'G'),
    (-2, 9, 'G'),
    (-2, 10, 'G'),
    (-2, 11, 'G'),
    (-2, 12, 'G'),
    (-2, 13, 'G'),
    (-2, 14, 'G'),
    (-1, 7, 'G'),
    (-1, 8, 'G'),
    (-1, 9, 'G'),
    (-1, 10, 'G'),
    (-1, 11, 'G'),
    (-1, 12, 'g'),
    (-1, 13, 'G'),
    (-1, 14, 'G'),
    (-1, 15, 'G'),
    (0, 12, 'g'),
    (1, 12, 'g'),
];

pub const SUMMER: Pack = Pack {
    name: "Summer",
    line: "Let's tighten the edit.",
    wear: [LEAF, LEAF],
    edge: Some(rain),
    ends: [
        &["..GGGGG..", "GGGGgGGGG", ".GGGGGGG."],
        &[
            "......P...",
            ".....PpP..",
            ".....PPP..",
            "......g...",
            "......g...",
            ".GGGGGgGG.",
            "GGGGGGGGGG",
        ],
    ],
    corner: &[],
    fall: fall('D', 6, 16, false, 2),
};

/// A persimmon in his beak.
const PERSIMMON: &[Dab] = &[
    (3, 13, 'g'),
    (3, 14, 'g'),
    (4, 13, 'O'),
    (4, 14, 'O'),
    (5, 13, 'O'),
    (5, 14, 'O'),
];

pub const AUTUMN: Pack = Pack {
    name: "Autumn",
    line: "What should we cut first?",
    wear: [PERSIMMON, &[]],
    edge: Some(leaves),
    ends: [
        &[".gg...gg.", "OOOO.OOOO", "OOOO.OOOO", ".OO...OO."],
        &["...Y.....", ".ONYO.N..", "YONNYOYO."],
    ],
    corner: &[],
    fall: fall('O', 3, 80, true, 1),
};

/// Paper hats: his, and hers the other way round.
const HAT: &[Dab] = &[
    (-3, 9, 'Y'),
    (-2, 9, 'C'),
    (-1, 8, 'C'),
    (-1, 9, 'Y'),
    (-1, 10, 'C'),
];
const HAT_HERS: &[Dab] = &[
    (-3, 9, 'P'),
    (-2, 9, 'Y'),
    (-1, 8, 'Y'),
    (-1, 9, 'P'),
    (-1, 10, 'Y'),
];

/// Not a season: a pack is whatever Kerf thinks of.
pub const PARTY: Pack = Pack {
    name: "Party",
    line: "Ready when you are.",
    wear: [HAT, HAT_HERS],
    edge: Some(confetti),
    ends: [
        &[".Y..Y.", "..YY..", "ppYYpp", "ppYYpp", "ppYYpp"],
        &[
            ".CCC.", "CCCCC", "CCCCC", ".CCC.", "..C..", "..Z..", "...Z.", "..Z..",
        ],
    ],
    corner: &[],
    fall: fall('Y', 4, 70, true, 1),
};

/// Between packs: the line and the cranes, as they are.
pub const BETWEEN: Pack = Pack {
    name: "Between packs",
    line: "Back to the edit.",
    wear: [&[], &[]],
    edge: None,
    ends: [&[], &[]],
    corner: &[],
    fall: None,
};
