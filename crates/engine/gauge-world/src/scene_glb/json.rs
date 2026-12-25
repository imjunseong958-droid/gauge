//! The JSON of a `.glb`, written as the Python SDK wrote it: keys in the order they are
//! given, no spaces, text in ASCII, and a number as Python's `repr` prints it — so that a
//! file read and written again by the SDK's reader comes back byte for byte.

/// A JSON value whose objects keep the order their keys were put in.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Text(String),
    List(Vec<Json>),
    Object(Vec<(String, Json)>),
    /// JSON as it was given, written as it is.
    Raw(String),
}

impl Json {
    pub fn object() -> Self {
        Self::Object(Vec::new())
    }

    pub fn floats(values: &[f64]) -> Self {
        Self::List(values.iter().map(|v| Self::Float(*v)).collect())
    }

    pub fn ints(values: &[usize]) -> Self {
        Self::List(values.iter().map(|v| Self::Int(*v as i128)).collect())
    }

    pub fn text(value: &str) -> Self {
        Self::Text(value.to_owned())
    }

    pub fn int(value: usize) -> Self {
        Self::Int(value as i128)
    }

    /// Set `key`, where it is if the object has it and at the end if not.
    pub fn set(&mut self, key: &str, value: Json) {
        let Self::Object(entries) = self else {
            return;
        };
        match entries.iter_mut().find(|(k, _)| k == key) {
            Some(entry) => entry.1 = value,
            None => entries.push((key.to_owned(), value)),
        }
    }

    pub fn remove(&mut self, key: &str) {
        if let Self::Object(entries) = self {
            entries.retain(|(k, _)| k != key);
        }
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Self::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Json> {
        match self {
            Self::Object(entries) => entries.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn write(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => out.push_str(&i.to_string()),
            Self::Float(f) => out.push_str(&float_repr(*f)),
            Self::Text(s) => write_text(s, out),
            Self::Raw(json) => out.push_str(json),
            Self::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_text(key, out);
                    out.push(':');
                    value.write(out);
                }
                out.push('}');
            }
        }
    }

    pub fn to_text(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }
}

fn write_text(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (' '..='~').contains(&c) => out.push(c),
            c => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

/// A finite number as Python's `repr(float)` prints it: the fewest digits that read back
/// as the same number, written out plainly from `1e-4` up to `1e16` and with an exponent
/// of at least two digits beyond.
pub fn float_repr(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned();
    }
    // Rust prints the same fewest digits, as `d[.ddd]e[-]x`.
    let shortest = format!("{value:e}");
    let (mantissa, exponent) = shortest.split_once('e').unwrap_or((&shortest, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let mut digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if digits.len() == 17 {
        digits = even_at_a_tie(value.abs(), digits);
    }
    let mut out = String::from(sign);
    if (-4..16).contains(&exponent) {
        if exponent < 0 {
            out.push_str("0.");
            out.push_str(&"0".repeat((-exponent - 1) as usize));
            out.push_str(&digits);
        } else {
            let whole = exponent as usize + 1;
            if digits.len() <= whole {
                out.push_str(&digits);
                out.push_str(&"0".repeat(whole - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..whole]);
                out.push('.');
                out.push_str(&digits[whole..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exponent < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exponent.abs()));
    }
    out
}

/// The seventeen digits of `value`, where it lies exactly halfway between two numbers of
/// seventeen digits that both read back as it: Python writes the one whose last digit is
/// even, Rust the one above.
fn even_at_a_tie(value: f64, digits: String) -> String {
    // A number halfway between two of seventeen digits has eighteen, the last a five, and
    // is written out in full by asking for more than any `f64` has.
    let exact = format!("{value:.800e}");
    let all: String = exact
        .split_once('e')
        .map_or("", |(m, _)| m)
        .chars()
        .filter(char::is_ascii_digit)
        .collect();
    let halfway = all.as_bytes().get(17) == Some(&b'5') && all[18..].bytes().all(|d| d == b'0');
    let below = &all[..17];
    let even = (below.as_bytes()[16] - b'0').is_multiple_of(2);
    if halfway && even && digits != below {
        let exponent = format!("{value:e}");
        let exponent = exponent.split_once('e').map_or("0", |(_, e)| e);
        let read_back = format!("{}.{}e{exponent}", &below[..1], &below[1..]).parse::<f64>();
        if read_back == Ok(value) {
            return below.to_owned();
        }
    }
    digits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_written_as_python_writes_them() {
        for (value, said) in [
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (0.1, "0.1"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (1.5e-7, "1.5e-07"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (9999999999999998.0, "9999999999999998.0"),
            (123456.789, "123456.789"),
            (-2.5e-10, "-2.5e-10"),
            (1e100, "1e+100"),
            (0.30000000000000004, "0.30000000000000004"),
        ] {
            assert_eq!(float_repr(value), said);
        }
        // Halfway between two numbers of seventeen digits, the even one.
        for (value, said) in [
            ("-1113178120592002.25", "-1113178120592002.2"),
            ("111659285584252.125", "111659285584252.12"),
            ("1113178120592002.75", "1113178120592002.8"),
        ] {
            assert_eq!(float_repr(value.parse().unwrap()), said);
        }
    }

    #[test]
    fn text_is_ascii_with_what_is_not_escaped() {
        let json = Json::Object(vec![("k\"é".to_owned(), Json::text("a\\\n✓😀\u{7f}"))]);
        assert_eq!(
            json.to_text(),
            "{\"k\\\"\\u00e9\":\"a\\\\\\n\\u2713\\ud83d\\ude00\\u007f\"}"
        );
    }
}
