//! One source file, read as tokens: the modules it declares, the paths it names, what it shows
//! again under its own name (`pub use`), how long it is, and how many lints it excuses.
//!
//! Tokens, not a syntax tree, so that a path inside a macro's arguments (`assert!(a::b())`) is
//! read like any other. Nothing is evaluated: code behind `#[cfg(windows)]` is read on every
//! system, so what is found is the same wherever it is looked for.

use proc_macro2::{Delimiter, TokenStream, TokenTree};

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

/// A module the file declares to be in a file of its own (`mod x;`).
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
    /// Its lines, less those of its inline test modules (`#[cfg(test)] mod x { … }`).
    pub lines: usize,
    /// The whole file is for tests (`#![cfg(test)]`).
    pub test: bool,
    pub declared: Vec<Declared>,
    /// The paths code outside tests names, of those `watched` picks by their first name. A
    /// `use`'s are among them.
    pub named: Vec<Named>,
    pub uses: Vec<Use>,
    /// The lints it excuses: its `allow` and `expect` attributes, tests included.
    pub excused: usize,
    /// Code it takes from a file its modules' names do not lead to, as written: a `#[path]`,
    /// an `include!`.
    pub elsewhere: Vec<String>,
}

/// Read `text`. `watched` says, of a path's first name, whether the path is worth keeping.
pub fn scan(text: &str, watched: &dyn Fn(&str) -> bool) -> Result<Scanned, String> {
    let stream: TokenStream = text.parse().map_err(|error| format!("{error}"))?;
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut walk = Walk {
        watched,
        found: Scanned {
            lines: text.lines().count(),
            ..Scanned::default()
        },
    };
    walk.body(&tokens, &mut Vec::new(), false, true);
    Ok(walk.found)
}

struct Walk<'a> {
    watched: &'a dyn Fn(&str) -> bool,
    found: Scanned,
}

fn ident(token: Option<&TokenTree>) -> Option<String> {
    match token {
        Some(TokenTree::Ident(ident)) => Some(ident.to_string()),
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

impl Walk<'_> {
    /// Read an attribute's inside (`cfg(test)`, `expect(…)`, `cfg_attr(unix, allow(…))`):
    /// count what it excuses, and say whether it keeps its item for tests alone.
    fn attribute(&mut self, inside: &[TokenTree]) -> bool {
        let name = ident(inside.first());
        let arguments = group(inside.get(1), Delimiter::Parenthesis);
        match (name.as_deref(), arguments) {
            (Some("allow" | "expect"), Some(_)) => {
                self.found.excused += 1;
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

    /// Where the item starting at `at` ends, one past its last token. `fields` says the tokens
    /// are a list (a struct's fields, a call's arguments), where a comma ends one too.
    fn item_end(tokens: &[TokenTree], at: usize, fields: bool) -> usize {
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
                TokenTree::Punct(punct) if punct.as_char() == ',' => fields,
                TokenTree::Group(group) => !to_semicolon && group.delimiter() == Delimiter::Brace,
                _ => false,
            };
            if ends {
                return at + offset + 1;
            }
        }
        tokens.len()
    }

    /// Read the tokens of a module's body, or of anything inside braces, brackets or
    /// parentheses. `test` says they are built for tests alone; `items` that they are a body of
    /// items or statements, not a list.
    fn body(&mut self, tokens: &[TokenTree], within: &mut Vec<String>, test: bool, items: bool) {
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
                    if let Some(TokenTree::Group(inline)) = tokens.get(at + 2)
                        && inline.delimiter() == Delimiter::Brace
                    {
                        if let (Some(from), false) = (waiting, test) {
                            let to = inline.span_close().end().line;
                            self.found.lines =
                                self.found.lines.saturating_sub(to.saturating_sub(from) + 1);
                        }
                        let inside: Vec<TokenTree> = inline.stream().into_iter().collect();
                        within.push(child);
                        self.body(&inside, within, for_tests, true);
                        within.pop();
                        at += 3;
                    } else if is_punct(tokens.get(at + 2), ';') {
                        let mut path = within.clone();
                        path.push(child);
                        self.found.declared.push(Declared {
                            path,
                            public: is_public(tokens, at),
                            test: for_tests,
                        });
                        at += 3;
                    } else {
                        at += 1;
                    }
                    waiting = None;
                }
                TokenTree::Ident(name) if name == "use" => {
                    let end = Self::item_end(tokens, at, false);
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
                    let field = !items
                        || (ident(tokens.get(at)).is_some()
                            && is_punct(tokens.get(at + 1), ':')
                            && !is_separator(tokens, at + 1));
                    at = Self::item_end(tokens, at, field);
                    waiting = None;
                }
                TokenTree::Ident(name)
                    if name == "extern" && is_ident(tokens.get(at + 1), "crate") =>
                {
                    // `extern crate a as b;` brings a crate in under a name, as a `use` does.
                    let end = Self::item_end(tokens, at, false);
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
                TokenTree::Ident(name)
                    if name == "include" && is_punct(tokens.get(at + 1), '!') =>
                {
                    let what = tokens
                        .get(at + 2)
                        .map(ToString::to_string)
                        .unwrap_or_default();
                    self.found.elsewhere.push(format!("include!{what}"));
                    at += 2;
                }
                TokenTree::Ident(name) => {
                    let first = name.to_string();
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
                    let delimiter = inside.delimiter();
                    let inside: Vec<TokenTree> = inside.stream().into_iter().collect();
                    self.body(&inside, within, test, delimiter == Delimiter::Brace);
                    at += 1;
                }
                _ => at += 1,
            }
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
                names.push(name.to_string());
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
            matches!(first, "crate" | "self" | "super") || first.starts_with("kerf_")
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
            //! `kerf_docs::are::not` code.
            use kerf_world::{backend, sim_graph::{self, Compiled as C}, volume::*};
            use std::collections::BTreeMap;
            use super::plan::Planned;
            fn draw(at: kerf_model::Time) -> crate::draw::Frame {
                let text = "kerf_text::in::a::string";
                assert!(kerf_gpu::shared().is_some(), "{}", self::helper());
                Vec::<kerf_sim::Body>::new();
                local::kerf_local::thing();
                super::super::frames::get(at)
            }
            "#,
        );
        assert_eq!(
            paths(&found.named),
            [
                "kerf_world::backend",
                "kerf_world::sim_graph",
                "kerf_world::sim_graph::Compiled",
                "kerf_world::volume",
                "super::plan::Planned",
                "kerf_model::Time",
                "crate::draw::Frame",
                "kerf_gpu::shared",
                "self::helper",
                "kerf_sim::Body",
                "super::super::frames::get",
            ]
        );
    }

    #[test]
    fn what_tests_name_is_left_out_and_their_lines_are_not_counted() {
        let text = "\
use kerf_model::Time;

#[cfg(test)]
use kerf_lang::parse;

#[cfg(test)]
pub(crate) fn fixture() -> kerf_text::Font {
    kerf_text::Font::default()
}

fn code() {
    kerf_draw::line();
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    #[test]
    fn it_works() {
        kerf_sim::step();
    }
}
";
        let found = read(text);
        assert_eq!(paths(&found.named), ["kerf_model::Time", "kerf_draw::line"]);
        // 22 lines, 8 of them the test module's with its attribute.
        assert_eq!(text.lines().count(), 22);
        assert_eq!(found.lines, 14);
        assert!(!found.test);
        assert!(read("#![cfg(test)]\nuse kerf_model::Time;\n").test);
    }

    #[test]
    fn a_field_kept_for_tests_hides_only_itself() {
        let found = read(
            "struct Held { #[cfg(test)] seen: kerf_sim::Seen, kept: kerf_model::Time }\n\
             fn call() { run(#[cfg(test)] kerf_sim::probe(), kerf_draw::line()); }",
        );
        assert_eq!(paths(&found.named), ["kerf_model::Time", "kerf_draw::line"]);
    }

    #[test]
    fn declared_modules_say_how_open_they_are() {
        let found = read(
            "pub mod open;\nmod closed;\npub(crate) mod narrowed;\n#[cfg(test)]\nmod tests;\n\
             pub mod media { pub mod index; mod probe; }\n\
             #[cfg(test)] mod checks { mod helpers; }",
        );
        let declared: Vec<(String, bool, bool)> = found
            .declared
            .iter()
            .map(|module| (module.path.join("::"), module.public, module.test))
            .collect();
        assert_eq!(
            declared,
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
    }

    #[test]
    fn what_a_use_brings_in_is_found_with_its_name() {
        let found = read(
            "pub use kerf_world as world;\npub use kerf_media::{error, media};\n\
             pub use analysis::loudness::{measure, Loudness as Heard};\npub use inner::*;\n\
             pub(crate) use kerf_decode::footage;\nuse super::*;\nuse kerf_model::Time as _;\n\
             #[cfg(test)]\nuse kerf_lang::parse;\nextern crate kerf_sim as sim;",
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
                "pub kerf_world as world",
                "pub kerf_media::error as error",
                "pub kerf_media::media as media",
                "pub analysis::loudness::measure as measure",
                "pub analysis::loudness::Loudness as Heard",
                "pub inner as *",
                "kerf_decode::footage as footage",
                "super as *",
                "kerf_model::Time as _",
                "kerf_sim as sim",
            ]
        );
    }

    #[test]
    fn excused_lints_are_counted_however_they_are_written() {
        let found = read(
            "#![expect(clippy::indexing_slicing, reason = \"pixels\")]\n\
             #[allow(dead_code)]\nfn a() {}\n\
             #[cfg_attr(unix, expect(unused), allow(unsafe_code))]\nfn b() {}\n\
             #[cfg(test)]\nmod tests { #[expect(clippy::unwrap_used, reason = \"a test\")] fn c() {} }\n\
             #[derive(Debug)]\n#[doc = \"allow(nothing)\"]\nstruct D;",
        );
        assert_eq!(found.excused, 5);
    }

    #[test]
    fn code_taken_from_another_file_is_said() {
        let found = read(
            "#[path = \"../../kerf-sim/src/mpm.rs\"]\nmod mpm;\n\
             #[cfg_attr(unix, path = \"unix.rs\")]\nmod os;\n\
             include!(\"../generated.rs\");\n\
             const TEXT: &str = include_str!(\"shader.wgsl\");\nfn path() {}",
        );
        assert_eq!(
            found.elsewhere,
            [
                "#[path = \"../../kerf-sim/src/mpm.rs\"]",
                "#[path = \"unix.rs\"]",
                "include!(\"../generated.rs\")",
            ]
        );
    }

    #[test]
    fn text_that_is_not_rust_is_said() {
        assert!(scan("fn broken( {", &|_| true).is_err());
    }
}
