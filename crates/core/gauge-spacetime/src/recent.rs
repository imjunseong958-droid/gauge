//! The few things asked for most lately, by their keys: what a cache of costly things keeps
//! where there are so few of them that looking through them all costs nothing beside making one.

use std::collections::VecDeque;

/// The `most` values asked for most lately, each under its key, the one asked for longest ago
/// first.
///
/// It holds no lock and counts nothing: whoever keeps one says how it is shared, whether a value
/// is made while it is held, and what a hit is counted as.
#[derive(Debug)]
pub struct Recent<K, V> {
    most: usize,
    kept: VecDeque<(K, V)>,
}

impl<K: PartialEq, V> Recent<K, V> {
    /// One that keeps `most` values.
    pub const fn holding(most: usize) -> Self {
        Self {
            most,
            kept: VecDeque::new(),
        }
    }

    /// The value kept under `key`, which is then the one asked for most lately.
    pub fn get(&mut self, key: &K) -> Option<&V> {
        self.find(|kept| kept == key)
    }

    /// The value of the first key `is` holds of, looking from the one asked for longest ago:
    /// it is then the one asked for most lately.
    pub fn find(&mut self, mut is: impl FnMut(&K) -> bool) -> Option<&V> {
        let at = self.kept.iter().position(|(key, _)| is(key))?;
        let found = self.kept.remove(at)?;
        self.kept.push_back(found);
        self.kept.back().map(|(_, value)| value)
    }

    /// Whether a value is kept under `key`. This asks for nothing: the order stays as it was.
    pub fn holds(&self, key: &K) -> bool {
        self.kept.iter().any(|(kept, _)| kept == key)
    }

    /// Keep `value` under `key` as the one asked for most lately, in place of what was kept
    /// under `key`, letting go of the one asked for longest ago where `most` others are kept.
    pub fn insert(&mut self, key: K, value: V) {
        self.kept.retain(|(kept, _)| *kept != key);
        self.kept.push_back((key, value));
        while self.kept.len() > self.most {
            self.kept.pop_front();
        }
    }

    /// Remove and return the value kept under `key`, if any.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let at = self.kept.iter().position(|(kept, _)| kept == key)?;
        self.kept.remove(at).map(|(_, v)| v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// What each cache did by hand before it kept a [`Recent`]: a queue it looked through for
    /// its key, moving the one found to the back and letting go of the front at its cap.
    struct ByHand {
        most: usize,
        kept: VecDeque<(u8, u32)>,
    }

    impl ByHand {
        fn find(&mut self, is: impl Fn(u8) -> bool) -> Option<u32> {
            let at = self.kept.iter().position(|(key, _)| is(*key))?;
            let found = self.kept.remove(at)?;
            self.kept.push_back(found);
            Some(found.1)
        }

        fn insert(&mut self, key: u8, value: u32) {
            if let Some(at) = self.kept.iter().position(|(kept, _)| *kept == key) {
                self.kept.remove(at);
            }
            if self.kept.len() >= self.most {
                self.kept.pop_front();
            }
            self.kept.push_back((key, value));
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Ask {
        Get(u8),
        /// The first key with these low bits.
        Find(u8),
        Holds(u8),
        Insert(u8),
    }

    fn ask() -> impl Strategy<Value = Ask> {
        prop_oneof![
            (0u8..12).prop_map(Ask::Get),
            (0u8..4).prop_map(Ask::Find),
            (0u8..12).prop_map(Ask::Holds),
            (0u8..12).prop_map(Ask::Insert),
        ]
    }

    proptest! {
        /// Asked the same things in the same order, it answers as the queue kept by hand does
        /// and keeps the same values in the same order, after every one of them.
        #[test]
        fn it_keeps_what_a_queue_kept_by_hand_kept(
            most in 1usize..7,
            asks in proptest::collection::vec(ask(), 0..300),
        ) {
            let mut recent = Recent::holding(most);
            let mut by_hand = ByHand { most, kept: VecDeque::new() };
            for (step, ask) in asks.into_iter().enumerate() {
                let value = step as u32;
                match ask {
                    Ask::Get(key) => {
                        prop_assert_eq!(recent.get(&key).copied(), by_hand.find(|kept| kept == key));
                    }
                    Ask::Find(bits) => prop_assert_eq!(
                        recent.find(|kept| kept & 3 == bits).copied(),
                        by_hand.find(|kept| kept & 3 == bits)
                    ),
                    Ask::Holds(key) => prop_assert_eq!(
                        recent.holds(&key),
                        by_hand.kept.iter().any(|(kept, _)| *kept == key)
                    ),
                    Ask::Insert(key) => {
                        recent.insert(key, value);
                        by_hand.insert(key, value);
                    }
                }
                prop_assert_eq!(&recent.kept, &by_hand.kept);
                prop_assert!(recent.kept.len() <= most);
            }
        }
    }

    #[test]
    fn the_one_asked_for_longest_ago_is_let_go_of_first() {
        let mut recent = Recent::holding(2);
        recent.insert("a", 1);
        recent.insert("b", 2);
        assert_eq!(recent.get(&"a"), Some(&1));
        recent.insert("c", 3);
        assert!(!recent.holds(&"b"));
        assert_eq!(recent.get(&"a"), Some(&1));
        assert_eq!(recent.get(&"c"), Some(&3));
        // Kept again under a key it has, a value takes the place of the one before it.
        recent.insert("a", 4);
        assert_eq!(recent.get(&"a"), Some(&4));
        assert_eq!(recent.kept.len(), 2);
    }

    #[test]
    fn one_that_holds_none_keeps_nothing() {
        let mut recent = Recent::holding(0);
        recent.insert("a", 1);
        assert_eq!(recent.get(&"a"), None);
    }
}
