//! Canonical JSON key ordering, invariant to `serde_json`'s `preserve_order` feature.
//!
//! When `serde_json/preserve_order` is enabled across a unified workspace (for GPUI),
//! `serde_json::Map` switches from `BTreeMap` to `IndexMap`, so `Value::Object` fields serialize
//! in insertion order instead of lexicographical order. Canonicalizing any `Value` before hashing
//! or fingerprinting guarantees bit-for-bit identical JSON bytes regardless of feature flags.

use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// Sort every nested JSON object's keys in lexicographical order in place.
pub fn canonicalize_json(value: &mut Value) {
    match value {
        Value::Array(items) => {
            for item in items {
                canonicalize_json(item);
            }
        }
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = std::mem::take(map)
                .into_iter()
                .map(|(k, mut v)| {
                    canonicalize_json(&mut v);
                    (k, v)
                })
                .collect();
            let mut canonical = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                canonical.insert(k, v);
            }
            *map = canonical;
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

/// Return a clone of `value` with every nested JSON object's keys sorted lexicographically.
pub fn canonical_json(value: &Value) -> Value {
    let mut cloned = value.clone();
    canonicalize_json(&mut cloned);
    cloned
}

/// Serialize `value` to a canonical JSON string whose nested object keys are sorted
/// lexicographically regardless of `serde_json/preserve_order`.
pub fn to_canonical_json_string<T: serde::Serialize>(
    value: &T,
) -> Result<String, serde_json::Error> {
    let mut json = serde_json::to_value(value)?;
    canonicalize_json(&mut json);
    serde_json::to_string(&json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_json_produces_identical_bytes_regardless_of_insertion_order() {
        let mut a_inner = Map::new();
        a_inner.insert("z".into(), Value::from(1));
        a_inner.insert("a".into(), Value::from(2));
        let mut a = Map::new();
        a.insert("second".into(), Value::Array(vec![Value::Object(a_inner)]));
        a.insert("first".into(), Value::from(true));

        let mut b_inner = Map::new();
        b_inner.insert("a".into(), Value::from(2));
        b_inner.insert("z".into(), Value::from(1));
        let mut b = Map::new();
        b.insert("first".into(), Value::from(true));
        b.insert("second".into(), Value::Array(vec![Value::Object(b_inner)]));

        let a_bytes = serde_json::to_vec(&canonical_json(&Value::Object(a))).unwrap();
        let b_bytes = serde_json::to_vec(&canonical_json(&Value::Object(b))).unwrap();
        assert_eq!(a_bytes, b_bytes);
        assert_eq!(
            String::from_utf8(a_bytes).unwrap(),
            r#"{"first":true,"second":[{"a":2,"z":1}]}"#
        );
    }
}
