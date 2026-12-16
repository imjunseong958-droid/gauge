//! Boxes about things in a row, in pre-order with a skip link: the root first, after each box
//! all those in it, so that a walk keeps no list of where to go next.

/// One box: what it is about, the run of things it holds where it is not halved, and the box
/// after it and all that are in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// `[start..end)` of the things, where it is a leaf. The first child of a box that is not
    /// is the box after it.
    pub leaf: Option<(usize, usize)>,
    /// The next box in pre-order after all of this one.
    pub skip: usize,
}

/// The boxes of a tree, root first. Empty only where nothing built it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree {
    pub nodes: Vec<Node>,
}

/// The box about `things`, each as `about` has it, taken in their order.
#[inline]
fn around<T>(things: &[T], about: &impl Fn(&T) -> ([f64; 3], [f64; 3])) -> ([f64; 3], [f64; 3]) {
    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for thing in things {
        let (low, high) = about(thing);
        for axis in 0..3 {
            min[axis] = min[axis].min(low[axis]);
            max[axis] = max[axis].max(high[axis]);
        }
    }
    (min, max)
}

impl Tree {
    /// Over `things`, which `split` may put in another order. `split` is asked of each run
    /// `(from, to)` and the box about it where to cut it, and says nowhere of a run to be left
    /// whole. `upper_first` writes the half from the cut on before the half up to it.
    ///
    /// With `about`, a box is about its things as they lay before its own cut. Without, every
    /// box is left empty for [`Self::refit`].
    pub fn build<T, A: Fn(&T) -> ([f64; 3], [f64; 3])>(
        things: &mut [T],
        upper_first: bool,
        about: Option<&A>,
        split: &mut impl FnMut(&mut [T], (usize, usize), &Node) -> Option<usize>,
    ) -> Self {
        let mut nodes = Vec::new();
        let all = (0, things.len());
        Self::grow(things, all, upper_first, about, split, &mut nodes);
        Self { nodes }
    }

    fn grow<T, A: Fn(&T) -> ([f64; 3], [f64; 3])>(
        things: &mut [T],
        (from, to): (usize, usize),
        upper_first: bool,
        about: Option<&A>,
        split: &mut impl FnMut(&mut [T], (usize, usize), &Node) -> Option<usize>,
        nodes: &mut Vec<Node>,
    ) {
        let (min, max) = match about {
            Some(about) => around(&things[from..to], about),
            None => ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        };
        let own = nodes.len();
        nodes.push(Node {
            min,
            max,
            leaf: Some((from, to)),
            skip: 0,
        });
        let node = nodes[own];
        if let Some(cut) = split(things, (from, to), &node) {
            let (first, second) = if upper_first {
                ((cut, to), (from, cut))
            } else {
                ((from, cut), (cut, to))
            };
            Self::grow(things, first, upper_first, about, split, nodes);
            Self::grow(things, second, upper_first, about, split, nodes);
            nodes[own].leaf = None;
        }
        nodes[own].skip = nodes.len();
    }

    /// Every box anew from `things` as they are now, from the last box back: a leaf about its
    /// run, any other about its two children.
    pub fn refit<T>(&mut self, things: &[T], about: &impl Fn(&T) -> ([f64; 3], [f64; 3])) {
        for idx in (0..self.nodes.len()).rev() {
            let (min, max) = if let Some((start, end)) = self.nodes[idx].leaf {
                around(&things[start..end], about)
            } else {
                let left = idx + 1;
                let right = self.nodes[left].skip;
                let (lmin, lmax) = (self.nodes[left].min, self.nodes[left].max);
                let (rmin, rmax) = (self.nodes[right].min, self.nodes[right].max);
                (
                    [
                        lmin[0].min(rmin[0]),
                        lmin[1].min(rmin[1]),
                        lmin[2].min(rmin[2]),
                    ],
                    [
                        lmax[0].max(rmax[0]),
                        lmax[1].max(rmax[1]),
                        lmax[2].max(rmax[2]),
                    ],
                )
            };
            self.nodes[idx].min = min;
            self.nodes[idx].max = max;
        }
    }

    /// Walk it from the root. `into` says whether a box is gone into, and `run` is given the
    /// run of each leaf gone into and says whether the walk is over. Whether a run ended it.
    #[inline]
    pub fn walk(
        &self,
        mut into: impl FnMut(&Node) -> bool,
        mut run: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        let mut index = 0;
        while let Some(node) = self.nodes.get(index) {
            index = match (into(node), node.leaf) {
                (false, _) => node.skip,
                (true, None) => index + 1,
                (true, Some((from, to))) => {
                    if run(from, to) {
                        return true;
                    }
                    node.skip
                }
            };
        }
        false
    }
}
