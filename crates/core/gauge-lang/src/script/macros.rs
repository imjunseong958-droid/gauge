//! Pure, terminating macro lowering for Gauge edit scripts.
//!
//! Expands compact constructs (`let`, bounded `for ... end`, and `${...}` arithmetic/text
//! interpolation) into flat, canonical Gauge edit operations before execution.

use gauge_model::{Diagnostic, Project};
use std::collections::HashMap;

/// Hard upper bound on loop iterations so macro expansion is strictly total (terminating).
const MAX_ITERS: usize = 256;
/// Hard upper bound on expanded lines to prevent accidental runaway scripts.
const MAX_EXPANDED_LINES: usize = 4096;

#[derive(Clone, Debug)]
enum MacroVal {
    Text(String),
    Tuple(Vec<String>),
}

/// Returns true if `line` contains `${` outside double-quoted string literals and `#` comments.
fn has_unquoted_interp(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_quotes = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_quotes => {
                i += 2;
                continue;
            }
            b'"' => in_quotes = !in_quotes,
            b'#' if !in_quotes => break,
            b'$' if !in_quotes && bytes.get(i + 1) == Some(&b'{') => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

/// Pure terminating script macro expansion (`let`, bounded `for ... end`, `${...}`).
pub fn expand_script_for(
    _project: Option<&Project>,
    script: &str,
) -> Result<String, Vec<Diagnostic>> {
    // Fast-path: scripts without macro syntax pass through verbatim with exact line numbers.
    let has_macro = script.lines().any(|l| {
        let t = l.trim();
        t.starts_with("let ") || t.starts_with("for ") || t == "end" || has_unquoted_interp(t)
    });
    if !has_macro {
        return Ok(script.to_owned());
    }
    let raw_lines: Vec<(usize, &str)> = script
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l))
        .collect();
    let mut env: HashMap<String, String> = HashMap::new();
    let mut out: Vec<String> = Vec::new();
    expand_block(&raw_lines, &mut env, &mut out, 0)?;
    Ok(out.join("\n"))
}

fn macro_err(line_no: usize, message: impl Into<String>) -> Vec<Diagnostic> {
    vec![Diagnostic::error("script.macro", message.into()).at(line_no, 1)]
}

fn expand_block(
    lines: &[(usize, &str)],
    env: &mut HashMap<String, String>,
    out: &mut Vec<String>,
    depth: usize,
) -> Result<(), Vec<Diagnostic>> {
    if depth > 8 {
        let ln = lines.first().map_or(1, |(n, _)| *n);
        return Err(macro_err(ln, "macro nesting exceeds maximum depth of 8"));
    }
    let mut idx = 0;
    while idx < lines.len() {
        let (line_no, raw) = lines[idx];
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            idx += 1;
            continue;
        }
        // `let <name> = <expr>`
        if let Some(rest) = trimmed.strip_prefix("let ") {
            let (name, expr) = rest
                .split_once('=')
                .ok_or_else(|| macro_err(line_no, "`let` requires `<name> = <value>`"))?;
            let name = name.trim();
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(macro_err(
                    line_no,
                    format!("invalid variable name `{name}` in `let`"),
                ));
            }
            let interp = interpolate(expr.trim(), env, line_no)?;
            let val = eval_scalar_or_text(&interp);
            env.insert(name.to_owned(), val);
            idx += 1;
            continue;
        }

        // `for <var> in <spec>` ... `end`
        if let Some(rest) = trimmed.strip_prefix("for ") {
            let body_start = idx + 1;
            let body_end = find_matching_end(lines, body_start, line_no)?;
            let (vars, items) = parse_for_header(rest, env, line_no)?;
            if items.len() > MAX_ITERS {
                return Err(macro_err(
                    line_no,
                    format!(
                        "`for` loop has {} iterations (maximum is {MAX_ITERS})",
                        items.len()
                    ),
                ));
            }
            let body = &lines[body_start..body_end];
            let saved = env.clone();
            for (iter_idx, item) in items.iter().enumerate() {
                env.insert("index".to_owned(), iter_idx.to_string());
                match (&vars[..], item) {
                    ([single], MacroVal::Text(v)) => {
                        env.insert(single.clone(), v.clone());
                    }
                    (many, MacroVal::Tuple(vals)) if many.len() == vals.len() => {
                        for (k, v) in many.iter().zip(vals) {
                            env.insert(k.clone(), v.clone());
                        }
                    }
                    (many, MacroVal::Text(v)) if many.len() == 2 => {
                        env.insert(many[0].clone(), iter_idx.to_string());
                        env.insert(many[1].clone(), v.clone());
                    }
                    _ => {
                        return Err(macro_err(
                            line_no,
                            format!(
                                "`for` destructuring mismatch: {} variables vs item `{item:?}`",
                                vars.len()
                            ),
                        ));
                    }
                }
                expand_block(body, env, out, depth + 1)?;
                if out.len() > MAX_EXPANDED_LINES {
                    return Err(macro_err(
                        line_no,
                        format!("macro expansion exceeded {MAX_EXPANDED_LINES} lines"),
                    ));
                }
            }
            *env = saved;
            idx = body_end + 1;
            continue;
        }

        if trimmed == "end" {
            return Err(macro_err(
                line_no,
                "unexpected `end` without matching `for`",
            ));
        }

        let expanded = interpolate(raw, env, line_no)?;
        out.push(expanded);
        if out.len() > MAX_EXPANDED_LINES {
            return Err(macro_err(
                line_no,
                format!("macro expansion exceeded {MAX_EXPANDED_LINES} lines"),
            ));
        }
        idx += 1;
    }
    Ok(())
}

fn find_matching_end(
    lines: &[(usize, &str)],
    start: usize,
    open_line: usize,
) -> Result<usize, Vec<Diagnostic>> {
    let mut nesting = 1usize;
    for (offset, (_, raw)) in lines[start..].iter().enumerate() {
        let t = raw.trim();
        if t.starts_with("for ") {
            nesting += 1;
        } else if t == "end" {
            nesting -= 1;
            if nesting == 0 {
                return Ok(start + offset);
            }
        }
    }
    Err(macro_err(open_line, "unclosed `for` block: missing `end`"))
}

fn parse_for_header(
    rest: &str,
    env: &HashMap<String, String>,
    line_no: usize,
) -> Result<(Vec<String>, Vec<MacroVal>), Vec<Diagnostic>> {
    let (lhs, rhs) = rest.split_once(" in ").ok_or_else(|| {
        macro_err(
            line_no,
            "`for` syntax: `for <var> in <start>..<end>` or `for <var> in [...]`",
        )
    })?;
    let lhs = lhs.trim();
    let vars: Vec<String> =
        if let Some(inner) = lhs.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
            inner
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect()
        } else {
            vec![lhs.to_owned()]
        };
    if vars.is_empty() {
        return Err(macro_err(
            line_no,
            "`for` requires at least one loop variable",
        ));
    }
    let rhs_interp = interpolate(rhs.trim(), env, line_no)?;
    let rhs = rhs_interp.trim();
    if let Some(inner) = rhs.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let items = parse_list_items(inner, line_no)?;
        return Ok((vars, items));
    }
    if let Some((a, b)) = rhs.split_once("..") {
        let inclusive = b.starts_with('=');
        let b_str = b.strip_prefix('=').unwrap_or(b).trim();
        let start: i64 = eval_int_expr(a.trim(), env, line_no)?;
        let end: i64 = eval_int_expr(b_str, env, line_no)?;
        let count: i128 = if inclusive {
            i128::from(end) - i128::from(start) + 1
        } else {
            i128::from(end) - i128::from(start)
        };
        if count > MAX_ITERS as i128 {
            return Err(macro_err(
                line_no,
                format!("`for` loop has {count} iterations (maximum is {MAX_ITERS})"),
            ));
        }
        let items = if count <= 0 {
            Vec::new()
        } else {
            (0..count as usize)
                .map(|k| MacroVal::Text((start + k as i64).to_string()))
                .collect()
        };
        return Ok((vars, items));
    }
    Err(macro_err(
        line_no,
        format!("invalid `for` range/list `{rhs}`: expected `0..4` or `[a, b, c]`"),
    ))
}

fn parse_list_items(inner: &str, line_no: usize) -> Result<Vec<MacroVal>, Vec<Diagnostic>> {
    let mut items = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut paren_depth = 0usize;
    let mut chars = inner.chars().peekable();
    let flush = |buf: &mut String, out: &mut Vec<MacroVal>| -> Result<(), Vec<Diagnostic>> {
        let s = buf.trim();
        if s.is_empty() {
            buf.clear();
            return Ok(());
        }
        if let Some(tup) = s.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
            let parts = split_csv_quoted(tup);
            out.push(MacroVal::Tuple(parts));
        } else {
            out.push(MacroVal::Text(unquote(s)));
        }
        buf.clear();
        Ok(())
    };
    while let Some(c) = chars.next() {
        match c {
            '\\' if in_quotes => {
                cur.push(c);
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            '"' => {
                in_quotes = !in_quotes;
                cur.push(c);
            }
            '(' if !in_quotes => {
                paren_depth += 1;
                cur.push(c);
            }
            ')' if !in_quotes => {
                if paren_depth == 0 {
                    return Err(macro_err(line_no, "unmatched `)` in `for` list"));
                }
                paren_depth -= 1;
                cur.push(c);
            }
            ',' if !in_quotes && paren_depth == 0 => {
                flush(&mut cur, &mut items)?;
            }
            _ => cur.push(c),
        }
    }
    flush(&mut cur, &mut items)?;
    Ok(items)
}

fn split_csv_quoted(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if in_quotes => {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            }
            '"' => {
                in_quotes = !in_quotes;
                cur.push(c);
            }
            ',' if !in_quotes => {
                out.push(unquote(cur.trim()));
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(unquote(cur.trim()));
    }
    out
}

fn unquote(s: &str) -> String {
    if let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        inner.replace("\\\"", "\"").replace("\\\\", "\\")
    } else {
        s.to_owned()
    }
}

/// Interpolate `${expr}` templates using variables in `env`, supporting numeric and unit-suffixed
/// arithmetic (`${i*24f}`, `${-0.25 + col*0.5}`, `${i*0.5s}`).
fn interpolate(
    text: &str,
    env: &HashMap<String, String>,
    line_no: usize,
) -> Result<String, Vec<Diagnostic>> {
    if !text.contains("${") {
        return Ok(text.to_owned());
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find("${") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 2..];
        let Some(end) = after.find('}') else {
            return Err(macro_err(line_no, "unclosed `${...}` interpolation"));
        };
        let expr = after[..end].trim();
        let val = eval_interp_expr(expr, env, line_no)?;
        out.push_str(&val);
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn eval_interp_expr(
    expr: &str,
    env: &HashMap<String, String>,
    line_no: usize,
) -> Result<String, Vec<Diagnostic>> {
    if let Some(direct) = env.get(expr) {
        return Ok(direct.clone());
    }
    // Check if expression uses frame (`f`) or seconds (`s`) suffix on operands.
    let (val, unit) = eval_arith(expr, env).ok_or_else(|| {
        macro_err(
            line_no,
            format!("cannot evaluate macro expression `${{{expr}}}`"),
        )
    })?;
    Ok(format_num_unit(val, unit))
}

fn eval_scalar_or_text(raw: &str) -> String {
    if let Some((val, unit)) = eval_arith(raw, &HashMap::new()) {
        format_num_unit(val, unit)
    } else {
        unquote(raw)
    }
}

fn eval_int_expr(
    expr: &str,
    env: &HashMap<String, String>,
    line_no: usize,
) -> Result<i64, Vec<Diagnostic>> {
    let (v, _) = eval_arith(expr, env).ok_or_else(|| {
        macro_err(
            line_no,
            format!("expected integer expression, got `{expr}`"),
        )
    })?;
    Ok(v.round() as i64)
}

fn format_num_unit(v: f64, unit: Option<char>) -> String {
    let rounded = (v * 100_000.0).round() / 100_000.0 + 0.0;
    let body = if (rounded - rounded.round()).abs() < 1e-6 {
        format!("{}", rounded.round() as i64)
    } else {
        let s = format!("{rounded:.5}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    };
    match unit {
        Some(u) => format!("{body}{u}"),
        None => body,
    }
}

/// Tiny recursive-descent arithmetic evaluator (`+`, `-`, `*`, `/`, unary `-`, parens, vars, `f`/`s` suffixes).
fn eval_arith(input: &str, env: &HashMap<String, String>) -> Option<(f64, Option<char>)> {
    eval_arith_depth(input, env, 0)
}

fn eval_arith_depth(
    input: &str,
    env: &HashMap<String, String>,
    depth: usize,
) -> Option<(f64, Option<char>)> {
    if depth > 32 {
        return None;
    }
    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
        env: &'a HashMap<String, String>,
        unit: Option<char>,
        depth: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }
        fn parse_expr(&mut self) -> Option<f64> {
            let mut left = self.parse_term()?;
            while let Some(b) = self.peek() {
                match b {
                    b'+' => {
                        self.pos += 1;
                        left += self.parse_term()?;
                    }
                    b'-' => {
                        self.pos += 1;
                        left -= self.parse_term()?;
                    }
                    _ => break,
                }
            }
            Some(left)
        }
        fn parse_term(&mut self) -> Option<f64> {
            let mut left = self.parse_unary()?;
            while let Some(b) = self.peek() {
                match b {
                    b'*' => {
                        self.pos += 1;
                        left *= self.parse_unary()?;
                    }
                    b'/' => {
                        self.pos += 1;
                        let r = self.parse_unary()?;
                        if r.abs() < 1e-12 {
                            return None;
                        }
                        left /= r;
                    }
                    _ => break,
                }
            }
            Some(left)
        }
        fn parse_unary(&mut self) -> Option<f64> {
            match self.peek()? {
                b'-' => {
                    self.pos += 1;
                    Some(-self.parse_unary()?)
                }
                b'+' => {
                    self.pos += 1;
                    self.parse_unary()
                }
                _ => self.parse_atom(),
            }
        }
        fn parse_atom(&mut self) -> Option<f64> {
            let b = self.peek()?;
            if b == b'(' {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek()? != b')' {
                    return None;
                }
                self.pos += 1;
                return Some(v);
            }
            let start = self.pos;
            if b.is_ascii_digit() || b == b'.' {
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'.')
                {
                    self.pos += 1;
                }
                let num_str = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                let val: f64 = num_str.parse().ok()?;
                if self.pos < self.bytes.len()
                    && matches!(self.bytes[self.pos], b'f' | b's')
                    && self
                        .bytes
                        .get(self.pos + 1)
                        .is_none_or(|n| !n.is_ascii_alphanumeric())
                {
                    let u = self.bytes[self.pos] as char;
                    self.unit.get_or_insert(u);
                    self.pos += 1;
                }
                return Some(val);
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                let raw = self.env.get(ident)?;
                let (v, u) = eval_arith_depth(raw, self.env, self.depth + 1)?;
                if let Some(ch) = u {
                    self.unit.get_or_insert(ch);
                }
                return Some(v);
            }
            None
        }
    }
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        env,
        unit: None,
        depth,
    };
    let val = p.parse_expr()?;
    p.skip_ws();
    if p.pos != p.bytes.len() || !val.is_finite() {
        return None;
    }
    Some((val, p.unit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_model::{Catalog, Project};

    fn empty_project() -> Project {
        gauge_lang_doc(concat!(
            "gauge 1\n",
            "project name=\"macro_test\"\n",
            "sequence s1 rate=24 size=320x180 audio=48000\n",
            "  world seconds=4\n",
            "    output\n",
            "      overlay t1 kind=title text=\"init\" start=0 dur=705600000\n",
        ))
    }

    fn gauge_lang_doc(src: &str) -> Project {
        crate::parse_document(src, Catalog::builtin())
            .expect("valid test doc")
            .project
    }

    #[test]
    fn quoted_dollar_braces_are_literal_and_not_macro_expanded() {
        let proj = empty_project();
        let script =
            "output overlay t1 kind=title text=\"Cost ${foo} and ${10}\" start=0 dur=705600000\n";
        let expanded = expand_script_for(Some(&proj), script).expect("literal text ok");
        assert_eq!(expanded, script);
    }

    #[test]
    fn mutual_macro_arithmetic_recursion_fails_cleanly_without_overflow() {
        let proj = empty_project();
        let script =
            "let a = b + 1\nlet b = a + 1\noutput overlay t1 kind=title start=${a + 1} dur=705600000\n";
        let errs = expand_script_for(Some(&proj), script).unwrap_err();
        assert_eq!(errs[0].code, "script.macro");
    }

    #[test]
    fn huge_for_range_is_rejected_before_allocating() {
        let proj = empty_project();
        let script = "for i in 0..999999999 step 1\n  output toggle t${i} false\nend\n";
        let errs = expand_script_for(Some(&proj), script).unwrap_err();
        assert_eq!(errs[0].code, "script.macro");
    }
}
