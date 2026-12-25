//! One source file, read as tokens: the modules it declares, the paths it names, what it brings
//! in under a name of its own (`use`), how many lines of code it has, and the lints it excuses.
//!
//! Tokens, not a syntax tree, so that a path inside a macro's arguments (`assert!(a::b())`) is
//! read like any other. Nothing is evaluated: code behind `#[cfg(windows)]` is read on every
//! system, so what is found is the same wherever it is looked for.

use proc_macro2::{Delimiter, Ident, TokenStream, TokenTree};

/// A path as it is written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Named {
    /// The inline modules (`mod x { … }`) it is written inside, the outermost first.
    pub within: Vec<String>,
    /// Its names in order, the first being `crate`, `self`, `super` or any other name.
    pub names: Vec<String>,
}

/// One path of a `use`, outside tests: a name brought into the module that holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Use {
    pub path: Named,
    /// The name it is brought in under; none for `*` and for `as _`.
    pub name: Option<String>,
    /// `*`: all the path holds.
    pub all: bool,
    /// `pub use`, with nothing narrowing it: other crates find the name here too.
    pub public: bool,
}

/// A module the file declares: in a file of its own (`mod x;`), or written out in this one
/// (`mod x { … }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declared {
    /// The inline modules it is declared inside, then its own name.
    pub path: Vec<String>,
    /// Declared `pub`, with nothing narrowing it.
    pub public: bool,
    /// Built for tests alone.
    pub test: bool,
}

/// What [`scan`] reads from a file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Scanned {
    /// Its lines of code: those with anything on them but a comment, less those of its inline
    /// test modules (`#[cfg(test)] mod x { … }`).
    pub lines: usize,
    /// The whole file is for tests (`#![cfg(test)]`).
    pub test: bool,
    /// The modules it declares to be in files of their own (`mod x;`).
    pub declared: Vec<Declared>,
    /// The modules written out in it (`mod x { … }`), those of tests left out.
    pub inline: Vec<Declared>,
    /// What it defines itself, not inside any module written out in it: its functions, types,
    /// traits, constants and macros, by name.
    pub defined: Vec<String>,
    /// The paths code outside tests names, of those `watched` picks by their first name. A
    /// `use`'s are among them.
    pub named: Vec<Named>,
    pub uses: Vec<Use>,
    /// The lints it excuses: each one an `allow` or an `expect` names, tests included.
    pub excused: usize,
    /// The groups of lints it excuses whole (`warnings`, `clippy::all`), as written.
    pub sweeping: Vec<String>,
    /// Code it takes from a file its modules' names do not lead to, as written: a `#[path]`,
    /// an `include!`.
    pub elsewhere: Vec<String>,
}

/// Read `text`. `watched` says, of a path's first name, whether the path is worth keeping.
pub fn scan(text: &str, watched: &dyn Fn(&str) -> bool) -> Result<Scanned, String> {
    let stream: TokenStream = text.parse().map_err(|error: proc_macro2::LexError| {
        format!("line {}: {error}", error.span().start().line)
    })?;
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut code = vec![false; text.lines().count() + 2];
    mark(&tokens, &mut code);
    let mut walk = Walk {
        watched,
        code,
        found: Scanned::default(),
    };
    walk.body(&tokens, &mut Vec::new(), false, Kind::Module);
    walk.found.lines = walk.code.iter().filter(|held| **held).count();
    Ok(walk.found)
}

/// Mark every line that holds a token: code, not a comment and not nothing. A doc comment is a
/// comment, however it is written (`///`, `#[doc = "…"]`).
fn mark(tokens: &[TokenTree], code: &mut [bool]) {
    fn set(code: &mut [bool], span: proc_macro2::Span) {
        let (from, to) = (span.start().line, span.end().line);
        for line in from..=to.max(from) {
            if let Some(held) = code.get_mut(line) {
                *held = true;
            }
        }
    }
    let mut at = 0;
    while at < tokens.len() {
        if is_punct(tokens.get(at), '#') {
            let inside_at = at + 1 + usize::from(is_punct(tokens.get(at + 1), '!'));
            if group(tokens.get(inside_at), Delimiter::Bracket)
                .is_some_and(|inside| is_ident(inside.first(), "doc"))
            {
                at = inside_at + 1;
                continue;
            }
        }
        match &tokens[at] {
            TokenTree::Group(inside) => {
                set(code, inside.span_open());
                set(code, inside.span_close());
                let inside: Vec<TokenTree> = inside.stream().into_iter().collect();
                mark(&inside, code);
            }
            token => set(code, token.span()),
        }
        at += 1;
    }
}

struct Walk<'a> {
    watched: &'a dyn Fn(&str) -> bool,
    /// By line, whether it holds code that counts.
    code: Vec<bool>,
    found: Scanned,
}

/// What a run of tokens is the inside of.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A module: the file itself, or one written out in it.
    Module,
    /// Braces of any other kind: a function's body, a type's fields, a `match`.
    Block,
    /// Parentheses or brackets: arguments, a tuple, an array.
    List,
}

/// A name as it is meant: `r#type` is `type`.
fn spelled(ident: &Ident) -> String {
    let name = ident.to_string();
    match name.strip_prefix("r#") {
        Some(raw) => raw.to_owned(),
        None => name,
    }
}

fn ident(token: Option<&TokenTree>) -> Option<String> {
    match token {
        Some(TokenTree::Ident(ident)) => Some(spelled(ident)),
        _ => None,
    }
}

fn is_ident(token: Option<&TokenTree>, name: &str) -> bool {
    matches!(token, Some(TokenTree::Ident(ident)) if ident == name)
}

fn is_punct(token: Option<&TokenTree>, mark: char) -> bool {
    matches!(token, Some(TokenTree::Punct(punct)) if punct.as_char() == mark)
}

fn group(token: Option<&TokenTree>, delimiter: Delimiter) -> Option<Vec<TokenTree>> {
    match token {
        Some(TokenTree::Group(group)) if group.delimiter() == delimiter => {
            Some(group.stream().into_iter().collect())
        }
        _ => None,
    }
}

/// `::` at `at`.
fn is_separator(tokens: &[TokenTree], at: usize) -> bool {
    is_punct(tokens.get(at), ':') && is_punct(tokens.get(at + 1), ':')
}

/// Whether the item whose keyword is at `at` is declared `pub` with nothing narrowing it.
fn is_public(tokens: &[TokenTree], at: usize) -> bool {
    at > 0 && is_ident(tokens.get(at - 1), "pub")
}

/// Whether a `cfg`'s condition holds only in tests: `test`, or an `all(…)` that names it.
fn only_in_tests(condition: &[TokenTree]) -> bool {
    match condition {
        [TokenTree::Ident(name)] => name == "test",
        [TokenTree::Ident(all), TokenTree::Group(parts)] if all == "all" => {
            let parts: Vec<TokenTree> = parts.stream().into_iter().collect();
            parts
                .split(|token| is_punct(Some(token), ','))
                .any(|part| matches!(part, [TokenTree::Ident(name)] if name == "test"))
        }
        _ => false,
    }
}

/// The lints that stand for many: excusing one excuses whatever it covers, now and later.
const GROUPS: &[&str] = &[
    "warnings",
    "unused",
    "nonstandard_style",
    "future_incompatible",
    "let_underscore",
    "rust_2018_idioms",
    "rust_2018_compatibility",
    "rust_2021_compatibility",
    "rust_2024_compatibility",
    "clippy::all",
    "clippy::cargo",
    "clippy::complexity",
    "clippy::correctness",
    "clippy::nursery",
    "clippy::pedantic",
    "clippy::perf",
    "clippy::restriction",
    "clippy::style",
    "clippy::suspicious",
];

/// The words an item starts with.
const ITEM_WORDS: &[&str] = &[
    "async",
    "const",
    "enum",
    "extern",
    "fn",
    "impl",
    "let",
    "macro_rules",
    "mod",
    "pub",
    "static",
    "struct",
    "trait",
    "type",
    "union",
    "unsafe",
    "use",
];

impl Walk<'_> {
    /// Read an attribute's inside (`cfg(test)`, `expect(…)`, `cfg_attr(unix, allow(…))`):
    /// count what it excuses, and say whether it keeps its item for tests alone.
    fn attribute(&mut self, inside: &[TokenTree]) -> bool {
        let name = ident(inside.first());
        let arguments = group(inside.get(1), Delimiter::Parenthesis);
        match (name.as_deref(), arguments) {
            (Some("allow" | "expect"), Some(lints)) => {
                for lint in lints.split(|token| is_punct(Some(token), ',')) {
                    // `reason = "…"` is no lint.
                    if lint.is_empty() || is_punct(lint.get(1), '=') {
                        continue;
                    }
                    let name: String = lint.iter().map(ToString::to_string).collect();
                    if GROUPS.contains(&name.as_str()) {
                        self.found.sweeping.push(name);
                    }
                    self.found.excused += 1;
                }
                false
            }
            (Some("cfg"), Some(condition)) => only_in_tests(&condition),
            (Some("path"), None) if is_punct(inside.get(1), '=') => {
                let file = inside.get(2).map(ToString::to_string).unwrap_or_default();
                self.found.elsewhere.push(format!("#[path = {file}]"));
                false
            }
            (Some("cfg_attr"), Some(arguments)) => {
                // Past the condition, each attribute it turns on.
                for part in arguments.split(|token| is_punct(Some(token), ',')).skip(1) {
                    self.attribute(part);
                }
                false
            }
            _ => false,
        }
    }

    /// Where the item starting at `at` ends, one past its last token.
    fn item_end(tokens: &[TokenTree], at: usize) -> usize {
        let first = ident(tokens.get(at));
        let to_semicolon = match first.as_deref() {
            Some("static" | "type" | "let" | "use") => true,
            Some("const") => !matches!(
                ident(tokens.get(at + 1)).as_deref(),
                Some("fn" | "unsafe" | "async" | "extern")
            ),
            Some("extern") => is_ident(tokens.get(at + 1), "crate"),
            _ => false,
        };
        for (offset, token) in tokens[at..].iter().enumerate() {
            let ends = match token {
                TokenTree::Punct(punct) if punct.as_char() == ';' => true,
                TokenTree::Group(group) => !to_semicolon && group.delimiter() == Delimiter::Brace,
                _ => false,
            };
            if ends {
                return at + offset + 1;
            }
        }
        tokens.len()
    }

    /// Where what a `#[cfg(test)]` is on ends when it starts at `at`, one past its last token:
    /// an item, or one of a list (a field, a variant, an argument, an arm of a `match`).
    fn kept_for_tests_end(tokens: &[TokenTree], at: usize, kind: Kind) -> usize {
        // A block of its own.
        if group(tokens.get(at), Delimiter::Brace).is_some() {
            return at + 1;
        }
        // An item by its first word (`r#type` is a name, not the word), or a macro called
        // where an item goes (`thread_local! { … }`).
        let word = matches!(tokens.get(at), Some(TokenTree::Ident(word))
            if ITEM_WORDS.contains(&word.to_string().as_str()));
        let mut name = at;
        while ident(tokens.get(name)).is_some() && is_separator(tokens, name + 1) {
            name += 3;
        }
        let called = ident(tokens.get(name)).is_some() && is_punct(tokens.get(name + 1), '!');
        if kind != Kind::List && (word || called) {
            return Self::item_end(tokens, at);
        }
        // One of a list: to its comma. An arm of a `match` whose body is in braces has none.
        let mut arrow = false;
        let mut next = at;
        while next < tokens.len() {
            match &tokens[next] {
                TokenTree::Punct(punct) if matches!(punct.as_char(), ',' | ';') => {
                    return next + 1;
                }
                TokenTree::Punct(punct)
                    if punct.as_char() == '=' && is_punct(tokens.get(next + 1), '>') =>
                {
                    arrow = true;
                    next += 1;
                }
                TokenTree::Group(group)
                    if arrow
                        && group.delimiter() == Delimiter::Brace
                        && is_punct(tokens.get(next - 1), '>') =>
                {
                    return next + 1 + usize::from(is_punct(tokens.get(next + 1), ','));
                }
                _ => {}
            }
            next += 1;
        }
        tokens.len()
    }

    /// Read the tokens of a module's body, or of anything inside braces, brackets or
    /// parentheses. `test` says they are built for tests alone.
    fn body(&mut self, tokens: &[TokenTree], within: &mut Vec<String>, test: bool, kind: Kind) {
        let mut test = test;
        // A `#[cfg(test)]` waiting for its item, with the line it is on.
        let mut waiting: Option<usize> = None;
        let mut at = 0;
        while at < tokens.len() {
            let token = &tokens[at];
            match token {
                TokenTree::Punct(punct) if punct.as_char() == '#' => {
                    let inner = is_punct(tokens.get(at + 1), '!');
                    let inside_at = at + 1 + usize::from(inner);
                    if let Some(inside) = group(tokens.get(inside_at), Delimiter::Bracket) {
                        if self.attribute(&inside) {
                            if inner {
                                test = true;
                                if within.is_empty() {
                                    self.found.test = true;
                                }
                            } else if waiting.is_none() {
                                waiting = Some(punct.span().start().line);
                            }
                        }
                        at = inside_at + 1;
                    } else {
                        at += 1;
                    }
                }
                TokenTree::Punct(punct) if punct.as_char() == ';' => {
                    waiting = None;
                    at += 1;
                }
                TokenTree::Ident(name) if name == "pub" => {
                    // `pub`, `pub(crate)`, `pub(in a::b)`: part of the item that follows.
                    let narrowed = group(tokens.get(at + 1), Delimiter::Parenthesis).is_some();
                    at += 1 + usize::from(narrowed);
                }
                TokenTree::Ident(name) if name == "mod" && ident(tokens.get(at + 1)).is_some() => {
                    let child = ident(tokens.get(at + 1)).unwrap_or_default();
                    let for_tests = test || waiting.is_some();
                    let mut path = within.clone();
                    path.push(child.clone());
                    let declared = Declared {
                        path,
                        public: is_public(tokens, at),
                        test: for_tests,
                    };
                    if let Some(TokenTree::Group(inline)) = tokens.get(at + 2)
                        && inline.delimiter() == Delimiter::Brace
                    {
                        if let (Some(from), false) = (waiting, test) {
                            // A test module's lines are no part of the file's length.
                            let to = inline.span_close().end().line;
                            for line in from..=to {
                                if let Some(held) = self.code.get_mut(line) {
                                    *held = false;
                                }
                            }
                        }
                        if !for_tests {
                            self.found.inline.push(declared);
                        }
                        let inside: Vec<TokenTree> = inline.stream().into_iter().collect();
                        within.push(child);
                        self.body(&inside, within, for_tests, Kind::Module);
                        within.pop();
                        at += 3;
                    } else if is_punct(tokens.get(at + 2), ';') {
                        self.found.declared.push(declared);
                        at += 3;
                    } else {
                        at += 1;
                    }
                    waiting = None;
                }
                TokenTree::Ident(name) if name == "use" => {
                    let end = Self::item_end(tokens, at);
                    if !test && waiting.is_none() {
                        let closed = end > at + 1 && is_punct(tokens.get(end - 1), ';');
                        let tree = &tokens[at + 1..end - usize::from(closed)];
                        let public = is_public(tokens, at);
                        for leaf in leaves(tree, &[]) {
                            let path = Named {
                                within: within.clone(),
                                names: leaf.names,
                            };
                            if (self.watched)(&path.names[0]) {
                                self.found.named.push(path.clone());
                            }
                            self.found.uses.push(Use {
                                path,
                                name: leaf.name,
                                all: leaf.all,
                                public,
                            });
                        }
                    }
                    waiting = None;
                    at = end;
                }
                _ if waiting.is_some() => {
                    // Whatever a `#[cfg(test)]` is on that is no module and no `use`: passed
                    // over, with what it names.
                    at = Self::kept_for_tests_end(tokens, at, kind);
                    waiting = None;
                }
                TokenTree::Ident(name)
                    if name == "extern" && is_ident(tokens.get(at + 1), "crate") =>
                {
                    // `extern crate a as b;` brings a crate in under a name, as a `use` does.
                    let end = Self::item_end(tokens, at);
                    if let (Some(krate), false) = (ident(tokens.get(at + 2)), test) {
                        let name = if is_ident(tokens.get(at + 3), "as") {
                            ident(tokens.get(at + 4)).filter(|name| name != "_")
                        } else {
                            Some(krate.clone())
                        };
                        self.found.uses.push(Use {
                            path: Named {
                                within: within.clone(),
                                names: vec![krate],
                            },
                            name,
                            all: false,
                            public: is_public(tokens, at),
                        });
                    }
                    at = end;
                }
                TokenTree::Ident(name) => {
                    let first = spelled(name);
                    if kind == Kind::Module && within.is_empty() && !test {
                        self.define(tokens, at, &first);
                    }
                    let mut names = vec![first];
                    let mut next = at + 1;
                    while is_separator(tokens, next) {
                        match ident(tokens.get(next + 2)) {
                            Some(name) => {
                                names.push(name);
                                next += 3;
                            }
                            None => break,
                        }
                    }
                    if names.last().is_some_and(|last| last == "include")
                        && is_punct(tokens.get(next), '!')
                    {
                        let what = tokens
                            .get(next + 1)
                            .map(ToString::to_string)
                            .unwrap_or_default();
                        self.found.elsewhere.push(format!("include!{what}"));
                    }
                    // A name alone is a value or a type, and leads nowhere.
                    if !test
                        && names.len() > 1
                        && !continues(tokens, at)
                        && (self.watched)(&names[0])
                    {
                        self.found.named.push(Named {
                            within: within.clone(),
                            names,
                        });
                    }
                    at = next;
                }
                TokenTree::Group(inside) => {
                    let inner = match inside.delimiter() {
                        Delimiter::Brace => Kind::Block,
                        _ => Kind::List,
                    };
                    let inside: Vec<TokenTree> = inside.stream().into_iter().collect();
                    self.body(&inside, within, test, inner);
                    at += 1;
                }
                _ => at += 1,
            }
        }
    }

    /// Note what the item whose keyword `word` is at `at` defines, if it defines a name.
    fn define(&mut self, tokens: &[TokenTree], at: usize, word: &str) {
        let named = match word {
            "fn" | "struct" | "enum" | "union" | "trait" | "type" | "const" => at + 1,
            "static" => at + 1 + usize::from(is_ident(tokens.get(at + 1), "mut")),
            "macro_rules" if is_punct(tokens.get(at + 1), '!') => at + 2,
            _ => return,
        };
        if let Some(name) = ident(tokens.get(named))
            && !ITEM_WORDS.contains(&name.as_str())
        {
            self.found.defined.push(name);
        }
    }
}

/// Whether the name at `at` goes on a path that began before it (`a::<T>::b`), and so begins
/// none of its own. One after a `::` nothing stands before begins a path (`::a::b`).
fn continues(tokens: &[TokenTree], at: usize) -> bool {
    if at < 3 || !is_separator(tokens, at - 2) {
        return false;
    }
    match &tokens[at - 3] {
        TokenTree::Ident(before) => !KEYWORDS.contains(&before.to_string().as_str()),
        TokenTree::Punct(before) => before.as_char() == '>',
        _ => false,
    }
}

/// The keywords a path may follow.
const KEYWORDS: &[&str] = &[
    "as", "await", "break", "const", "continue", "dyn", "else", "for", "if", "impl", "in", "let",
    "loop", "match", "move", "mut", "ref", "return", "static", "unsafe", "where", "while", "yield",
];

/// One path of a `use`.
struct Leaf {
    names: Vec<String>,
    /// The name it is brought in under; none for `*` and for `as _`.
    name: Option<String>,
    /// `*`: all the path holds.
    all: bool,
}

/// The paths a `use` names: `a::{b, c::d as e, f::*}` after `prefix` is `a::b` as `b`,
/// `a::c::d` as `e` and `a::f` whole.
fn leaves(tree: &[TokenTree], prefix: &[String]) -> Vec<Leaf> {
    let mut names = prefix.to_vec();
    let mut at = 0;
    // A path may start from the crates (`::a::b`).
    if is_separator(tree, 0) {
        at = 2;
    }
    loop {
        match tree.get(at) {
            Some(TokenTree::Ident(name)) if name == "self" && !names.is_empty() => at += 1,
            Some(TokenTree::Ident(name)) => {
                names.push(spelled(name));
                at += 1;
            }
            Some(TokenTree::Punct(punct)) if punct.as_char() == '*' && !names.is_empty() => {
                return vec![Leaf {
                    names,
                    name: None,
                    all: true,
                }];
            }
            Some(TokenTree::Group(parts)) if parts.delimiter() == Delimiter::Brace => {
                let parts: Vec<TokenTree> = parts.stream().into_iter().collect();
                return parts
                    .split(|token| is_punct(Some(token), ','))
                    .filter(|part| !part.is_empty())
                    .flat_map(|part| leaves(part, &names))
                    .collect();
            }
            // Not a path this reads (a macro's `$crate`): nothing is named.
            _ => return Vec::new(),
        }
        if is_separator(tree, at) {
            at += 2;
        } else {
            break;
        }
    }
    if names.is_empty() {
        return Vec::new();
    }
    let name = if is_ident(tree.get(at), "as") {
        ident(tree.get(at + 1)).filter(|name| name != "_")
    } else {
        names.last().cloned()
    };
    vec![Leaf {
        names,
        name,
        all: false,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Scanned {
        scan(text, &|first| {
            matches!(first, "crate" | "self" | "super") || first.starts_with("gauge_")
        })
        .expect("the text reads")
    }

    fn paths(found: &[Named]) -> Vec<String> {
        found.iter().map(|path| path.names.join("::")).collect()
    }

    #[test]
    fn paths_are_found_wherever_code_names_them() {
        let found = read(
            r#"
            //! `gauge_docs::are::not` code.
            use gauge_world::{backend, sim_graph::{self, Compiled as C}, volume::*};
            use std::collections::BTreeMap;
            use super::plan::Planned;
            fn draw(at: gauge_model::Time) -> crate::draw::Frame {
                let text = "gauge_text::in::a::string";
                assert!(gauge_gpu::shared().is_some(), "{}", self::helper());
                Vec::<gauge_sim::Body>::new();
                local::gauge_local::thing();
                r#gauge_raw::r#type::get();
                super::super::frames::get(at)
            }
            "#,
        );
        assert_eq!(
            paths(&found.named),
            [
                "gauge_world::backend",
                "gauge_world::sim_graph",
                "gauge_world::sim_graph::Compiled",
                "gauge_world::volume",
                "super::plan::Planned",
                "gauge_model::Time",
                "crate::draw::Frame",
                "gauge_gpu::shared",
                "self::helper",
                "gauge_sim::Body",
                "gauge_raw::type::get",
                "super::super::frames::get",
            ]
        );
    }

    #[test]
    fn what_tests_name_is_left_out_and_their_lines_are_not_counted() {
        let text = "\
use gauge_model::Time;

/// Says what it is for,
/// at some length.
#[cfg(test)]
use gauge_lang::parse;

#[cfg(test)]
pub(crate) fn fixture() -> gauge_text::Font {
    gauge_text::Font::default()
}

// Not code.
fn code() {
    gauge_draw::line(\"a
        string over lines\");
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    #[test]
    fn it_works() {
        gauge_sim::step();
    }
}
";
        let found = read(text);
        assert_eq!(
            paths(&found.named),
            ["gauge_model::Time", "gauge_draw::line"]
        );
        // 26 lines: 8 the test module's with its attribute, 4 empty, 3 of comments.
        assert_eq!(text.lines().count(), 26);
        assert_eq!(found.lines, 11);
        assert!(!found.test);
        assert!(read("#![cfg(test)]\nuse gauge_model::Time;\n").test);
    }

    #[test]
    fn what_is_kept_for_tests_hides_only_itself() {
        let found = read(
            "struct Held { #[cfg(test)] seen: gauge_sim::Seen, kept: gauge_model::Time }\n\
             enum Kind { #[cfg(test)] Probe(gauge_sim::Probe), Line(gauge_draw::Line) }\n\
             fn call() { run(#[cfg(test)] gauge_sim::probe(), gauge_draw::line()); }\n\
             fn pick(x: u8) -> u8 { match x {\n\
                 #[cfg(test)] 0 => gauge_sim::zero(),\n\
                 #[cfg(test)] 1 => { gauge_sim::one() }\n\
                 #[cfg(test)] Some { x } => gauge_sim::some(),\n\
                 _ => gauge_gpu::rest(),\n\
             } }\n\
             #[cfg(test)] fn fixture() { gauge_sim::fixture(); }\n\
             #[cfg(test)] thread_local! { static SEEN: gauge_sim::Cell = gauge_sim::cell(); }\n\
             fn band(r#type: u8) -> u8 {\n\
                 #[cfg(test)] { gauge_sim::block(); }\n\
                 #[cfg(test)] let most = gauge_sim::most();\n\
                 gauge_raster::band()\n\
             }\n\
             fn after() { gauge_text::after(); }",
        );
        assert_eq!(
            paths(&found.named),
            [
                "gauge_model::Time",
                "gauge_draw::Line",
                "gauge_draw::line",
                "gauge_gpu::rest",
                "gauge_raster::band",
                "gauge_text::after"
            ]
        );
    }

    #[test]
    fn declared_modules_say_how_open_they_are() {
        let found = read(
            "pub mod open;\nmod closed;\npub(crate) mod narrowed;\n#[cfg(test)]\nmod tests;\n\
             pub mod media { pub mod index; mod probe; }\n\
             #[cfg(test)] mod checks { mod helpers; }",
        );
        let said = |modules: &[Declared]| -> Vec<(String, bool, bool)> {
            modules
                .iter()
                .map(|module| (module.path.join("::"), module.public, module.test))
                .collect()
        };
        assert_eq!(
            said(&found.declared),
            [
                ("open".to_owned(), true, false),
                ("closed".to_owned(), false, false),
                ("narrowed".to_owned(), false, false),
                ("tests".to_owned(), false, true),
                ("media::index".to_owned(), true, false),
                ("media::probe".to_owned(), false, false),
                ("checks::helpers".to_owned(), false, true),
            ]
        );
        // The one written out in the file that is not for tests.
        assert_eq!(said(&found.inline), [("media".to_owned(), true, false)]);
    }

    #[test]
    fn what_a_file_defines_itself_is_found_by_name() {
        let found = read(
            "pub fn run() { fn inner() {} }\npub(crate) struct Take;\nenum Kind { A }\n\
             const LIMIT: usize = 1;\nstatic mut COUNT: u8 = 0;\ntype Pair = (u8, u8);\n\
             pub const fn fixed() {}\ntrait Reads { fn read(&self); }\n\
             macro_rules! check { () => {}; }\nimpl Take { fn method(&self) {} }\n\
             mod inner { pub fn hidden() {} }\n#[cfg(test)] fn fixture() {}",
        );
        assert_eq!(
            found.defined,
            ["run", "Take", "Kind", "LIMIT", "COUNT", "Pair", "fixed", "Reads", "check"]
        );
    }

    #[test]
    fn what_a_use_brings_in_is_found_with_its_name() {
        let found = read(
            "pub use gauge_world as world;\npub use gauge_media::{error, media};\n\
             pub use analysis::loudness::{measure, Loudness as Heard};\npub use inner::*;\n\
             pub(crate) use gauge_decode::footage;\nuse super::*;\nuse gauge_model::Time as _;\n\
             #[cfg(test)]\nuse gauge_lang::parse;\nextern crate gauge_sim as sim;",
        );
        let uses: Vec<String> = found
            .uses
            .iter()
            .map(|used| {
                let name = match (&used.name, used.all) {
                    (Some(name), _) => name.as_str(),
                    (None, true) => "*",
                    (None, false) => "_",
                };
                let public = if used.public { "pub " } else { "" };
                format!("{public}{} as {name}", used.path.names.join("::"))
            })
            .collect();
        assert_eq!(
            uses,
            [
                "pub gauge_world as world",
                "pub gauge_media::error as error",
                "pub gauge_media::media as media",
                "pub analysis::loudness::measure as measure",
                "pub analysis::loudness::Loudness as Heard",
                "pub inner as *",
                "gauge_decode::footage as footage",
                "super as *",
                "gauge_model::Time as _",
                "gauge_sim as sim",
            ]
        );
    }

    #[test]
    fn each_lint_an_attribute_excuses_is_counted() {
        let found = read(
            "#![expect(clippy::indexing_slicing, clippy::unwrap_used, reason = \"pixels\")]\n\
             #[allow(dead_code)]\nfn a() {}\n\
             #[cfg_attr(unix, expect(unused_variables), allow(unsafe_code))]\nfn b() {}\n\
             #[cfg(test)]\nmod tests { #[expect(clippy::unwrap_used, reason = \"a test\")] fn c() {} }\n\
             #[derive(Debug)]\n#[doc = \"allow(nothing)\"]\nstruct D;",
        );
        assert_eq!(found.excused, 6);
        assert_eq!(found.sweeping, Vec::<String>::new());
        let found = read("#[allow(warnings, clippy::all, dead_code)]\nfn a() {}");
        assert_eq!(found.excused, 3);
        assert_eq!(found.sweeping, ["warnings", "clippy::all"]);
    }

    #[test]
    fn code_taken_from_another_file_is_said() {
        let found = read(
            "#[path = \"../../gauge-sim/src/mpm.rs\"]\nmod mpm;\n\
             #[cfg_attr(unix, path = \"unix.rs\")]\nmod os;\n\
             include!(\"../generated.rs\");\nstd::include!(\"../more.rs\");\n\
             const TEXT: &str = include_str!(\"shader.wgsl\");\nfn path() {}",
        );
        assert_eq!(
            found.elsewhere,
            [
                "#[path = \"../../gauge-sim/src/mpm.rs\"]",
                "#[path = \"unix.rs\"]",
                "include!(\"../generated.rs\")",
                "include!(\"../more.rs\")",
            ]
        );
    }

    #[test]
    fn text_that_is_not_rust_is_said_with_its_line() {
        let said = scan("fn fine() {}\nfn broken( {", &|_| true).expect_err("it does not read");
        assert!(said.starts_with("line 2: "), "{said}");
    }
}
