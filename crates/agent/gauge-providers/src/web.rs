//! The web, for Gauge's own agent: `web_search` and `web_fetch`.
//!
//! A search is the model service's own (Anthropic's web search tool, OpenAI's), asked in a
//! request of its own beside the conversation: Gauge keeps no search service and no key for
//! one, and what the search's blocks look like on each API stays out of the conversation's
//! transcript. A service that is not the provider's own (a base URL of the person's, Gauge's
//! hosted model) is not known to search, and has `web_fetch` alone.
//!
//! A fetch is Gauge's own request to a public address. What an agent reads on the web may
//! ask it for anything, so a page's address is never one of this machine's or its network's
//! ([`public`]): a page cannot have the agent read a router, a local service or a cloud
//! host's metadata back to it. What it cannot stop is an agent told to put what it knows
//! in an address it then reads: the web is open to it in every mode, as it is to Claude
//! Code and Codex in the chat.
//!
//! An answer is kept under what the conversation holds of one tool's result in full
//! ([`MAX_ANSWER_BYTES`]): a longer one would reach the model as a preview of itself.

use crate::provider::{
    JsonHttpClient, DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_MODEL, DEFAULT_RESPONSES_MODEL,
};
use crate::{AgentTool, OpenAiApiMode, ProviderName, ToolMap};
use serde_json::{json, Value};
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

/// The provider's own search, newest first: a model too old for one is asked with the next.
const ANTHROPIC_SEARCH_TOOLS: [&str; 2] = ["web_search_20260209", "web_search_20250305"];
/// The most searches one `web_search` makes.
const MAX_SEARCHES: u32 = 4;
/// The most a paused search is gone on with.
const MAX_CONTINUES: usize = 3;
/// The most of a page that is read, in bytes as the page is (not as it was sent, which
/// a few compressed kilobytes can make gigabytes of).
const MAX_PAGE_BYTES: u64 = 4 * 1024 * 1024;
/// The most of a page's or an answer's text handed on at once, in bytes: with its title,
/// address and sources it stays under the twelve kilobytes a conversation keeps whole.
pub const MAX_ANSWER_BYTES: usize = 9 * 1024;
const FETCH_TIMEOUT: Duration = Duration::from_secs(30);
const SEARCH_TIMEOUT: Duration = Duration::from_secs(180);

const SEARCH_DOC: &str = "Search the web. Answers with what was found and the pages it came \
from (title and URL). Use it for anything that may have changed or that you are not sure of: \
a library's current API, a reference, a price, a fact. Read a page in full with `web_fetch`.";

const FETCH_DOC: &str = "Read a public web page (http or https) as text. Answers with its \
title and a part of its text; where there is more, `next` is the `from` to read on with.";

/// What a page is read with: the web's, or a test's.
pub trait PageFetcher: Send + Sync {
    fn get(&self, url: &str) -> Result<Page, String>;
}

/// A page as it came.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Page {
    /// Where it was read from, after any redirects.
    pub url: String,
    pub status: u16,
    pub content_type: String,
    pub body: String,
}

/// Who searches, and with what.
#[derive(Clone)]
pub struct WebOptions {
    pub provider: ProviderName,
    pub api_mode: OpenAiApiMode,
    pub api_key: Option<String>,
    /// The service asked, where it is not the provider's own.
    pub base_url: Option<String>,
    pub model: Option<String>,
}

/// Add `web_fetch`, and `web_search` where the service is one that searches, to `tools`.
pub fn add_web_tools(tools: &mut ToolMap, options: WebOptions) {
    add_web_tools_with(
        tools,
        options,
        Arc::new(crate::provider::UreqHttpClient::new(SEARCH_TIMEOUT)),
        public_web(),
    );
}

/// As [`add_web_tools`], with the clients a test stands in for.
pub fn add_web_tools_with(
    tools: &mut ToolMap,
    options: WebOptions,
    client: Arc<dyn JsonHttpClient>,
    fetcher: Arc<dyn PageFetcher>,
) {
    let own = options
        .base_url
        .as_deref()
        .is_none_or(|url| url.trim().is_empty() || own_service(options.provider, url));
    if own {
        tools.insert(
            "web_search".to_owned(),
            AgentTool::cancellable(
                "web_search",
                SEARCH_DOC,
                json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["query"],
                    "properties": {"query": {"type": "string", "description": "What to look for."}}
                }),
                move |input, stopped| {
                    let query = input["query"].as_str().unwrap_or_default().trim();
                    if query.is_empty() {
                        return Err("give a query".to_owned());
                    }
                    search(&client, &options, query, stopped)
                },
            ),
        );
    }
    // The page last read, so that reading on in it is not fetching it again.
    let last: Arc<Mutex<Option<(String, Page)>>> = Arc::default();
    tools.insert(
        "web_fetch".to_owned(),
        AgentTool::cancellable(
            "web_fetch",
            FETCH_DOC,
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["url"],
                "properties": {
                    "url": {"type": "string", "description": "The page's address, http or https."},
                    "from": {"type": "integer", "minimum": 0, "description": "The character to read on from: the last answer's `next`."}
                }
            }),
            move |input, stopped| {
                let url = input["url"].as_str().unwrap_or_default().trim().to_owned();
                let from = input["from"].as_u64().unwrap_or(0) as usize;
                if !web_address(&url) {
                    return Err("give an http or https address".to_owned());
                }
                let kept = last
                    .lock()
                    .ok()
                    .and_then(|last| last.clone())
                    .filter(|(asked, page)| from > 0 && (*asked == url || page.url == url))
                    .map(|(_, page)| page);
                let page = match kept {
                    Some(page) => page,
                    None => {
                        let fetcher = fetcher.clone();
                        let asked = url.clone();
                        let page = until_stopped(stopped, move || fetcher.get(&asked))??;
                        if let Ok(mut last) = last.lock() {
                            *last = Some((url, page.clone()));
                        }
                        page
                    }
                };
                read_page(&page, from)
            },
        ),
    );
}

/// `work`'s answer, or that the person stopped: the work is then left to end on its own,
/// since a request under way has no other way to be let go of.
fn until_stopped<T: Send + 'static>(
    stopped: &AtomicBool,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    let (done, answer) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = done.send(work());
    });
    loop {
        match answer.recv_timeout(Duration::from_millis(50)) {
            Ok(answer) => return Ok(answer),
            Err(mpsc::RecvTimeoutError::Timeout) if !stopped.load(Ordering::SeqCst) => {}
            Err(mpsc::RecvTimeoutError::Timeout) => return Err("stopped".to_owned()),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("the request ended without an answer".to_owned())
            }
        }
    }
}

/// Whether `url` is `provider`'s own service.
fn own_service(provider: ProviderName, url: &str) -> bool {
    let Some(rest) = url.trim().strip_prefix("https://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#', '\\']).next().unwrap_or_default();
    // Before an `@` is who signs in, not where.
    if authority.contains('@') {
        return false;
    }
    let host = authority
        .split(':')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    match provider {
        ProviderName::Anthropic => host == "api.anthropic.com",
        ProviderName::Openai => host == "api.openai.com",
    }
}

/// What the web says of `query`, as the provider's own search found it: an answer and
/// the pages it came from. `stopped` is the person's Stop.
pub fn search(
    client: &Arc<dyn JsonHttpClient>,
    options: &WebOptions,
    query: &str,
    stopped: &AtomicBool,
) -> Result<Value, String> {
    let asked = format!(
        "Search the web for the following and report what you find in at most six hundred \
         words, plainly, with the facts and figures as the pages give them. Do not answer \
         from memory.\n\n{query}"
    );
    match options.provider {
        ProviderName::Anthropic => search_anthropic(client, options, &asked, stopped),
        ProviderName::Openai => search_openai(client, options, &asked, stopped),
    }
}

/// One request, let go of when the person stops.
fn post(
    client: &Arc<dyn JsonHttpClient>,
    url: &str,
    headers: &[(String, String)],
    body: Value,
    stopped: &AtomicBool,
) -> Result<Result<Value, String>, String> {
    let client = client.clone();
    let url = url.to_owned();
    let headers = headers.to_vec();
    until_stopped(stopped, move || {
        client
            .post_json(&url, &headers, &body)
            .map_err(|error| error.message)
    })
}

/// Whether a request failed as one the service would not take as written (HTTP 400),
/// which another way of asking may mend, and not for want of a key, room or a network.
fn not_taken(error: &str) -> bool {
    error.contains("http status: 400")
}

fn search_anthropic(
    client: &Arc<dyn JsonHttpClient>,
    options: &WebOptions,
    asked: &str,
    stopped: &AtomicBool,
) -> Result<Value, String> {
    let url = format!("{}/messages", base(options, "https://api.anthropic.com/v1"));
    let mut headers = vec![
        ("anthropic-version".to_owned(), "2023-06-01".to_owned()),
        ("content-type".to_owned(), "application/json".to_owned()),
    ];
    if let Some(key) = &options.api_key {
        headers.push(("x-api-key".to_owned(), key.clone()));
    }
    let model = options.model.as_deref().unwrap_or(DEFAULT_ANTHROPIC_MODEL);
    let mut refused = String::new();
    for (index, tool) in ANTHROPIC_SEARCH_TOOLS.into_iter().enumerate() {
        let mut search = json!({"type": tool, "name": "web_search", "max_uses": MAX_SEARCHES});
        if index == 0 {
            // Asked for by the model itself: the newer search's other way, from code it
            // runs, needs a container kept between requests and models that have one.
            search["allowed_callers"] = json!(["direct"]);
        }
        let older = index + 1 < ANTHROPIC_SEARCH_TOOLS.len();
        let mut messages = vec![json!({"role": "user", "content": asked})];
        let mut found = Found::default();
        let mut heard = false;
        loop {
            let body = json!({
                "model": model,
                "max_tokens": 16_000,
                "tools": [search],
                "messages": messages,
            });
            let said = match post(client, &url, &headers, body, stopped)? {
                Ok(said) => said,
                // A model this search is too new for is asked with the one before it.
                Err(error) if !heard && older && not_taken(&error) => {
                    refused = error;
                    break;
                }
                Err(error) if !heard => {
                    return Err(format!("the web could not be searched: {error}"))
                }
                // What was found before a later request failed is still what was found.
                Err(error) => {
                    found.incomplete = Some(error);
                    return found.answer();
                }
            };
            heard = true;
            let blocks = said["content"].as_array().cloned().unwrap_or_default();
            for block in &blocks {
                match block["type"].as_str() {
                    Some("text") => found
                        .answer
                        .push_str(block["text"].as_str().unwrap_or_default()),
                    Some("web_search_tool_result") => match &block["content"] {
                        // Its pages; a search that failed has one object, with why.
                        Value::Array(pages) => {
                            found.sources.extend(pages.iter().filter_map(source))
                        }
                        failed => {
                            if let Some(code) = failed["error_code"].as_str() {
                                found.search_error = Some(code.to_owned());
                            }
                        }
                    },
                    _ => {}
                }
            }
            match said["stop_reason"].as_str() {
                // A long search hands the turn back to be gone on with, as it stands.
                Some("pause_turn") if messages.len() <= MAX_CONTINUES => {
                    messages.push(json!({"role": "assistant", "content": blocks}));
                }
                Some("refusal") if found.answer.trim().is_empty() => {
                    return Err("the model declined to search for this".to_owned())
                }
                Some(reason @ ("pause_turn" | "max_tokens" | "refusal")) => {
                    found.incomplete = Some(reason.to_owned());
                    return found.answer();
                }
                _ => return found.answer(),
            }
        }
    }
    Err(format!("the web could not be searched: {refused}"))
}

fn search_openai(
    client: &Arc<dyn JsonHttpClient>,
    options: &WebOptions,
    asked: &str,
    stopped: &AtomicBool,
) -> Result<Value, String> {
    let url = format!("{}/responses", base(options, "https://api.openai.com/v1"));
    let mut headers = vec![("content-type".to_owned(), "application/json".to_owned())];
    if let Some(key) = &options.api_key {
        headers.push(("authorization".to_owned(), format!("Bearer {key}")));
    }
    // The session's model, which without one named is its API's own.
    let model = options.model.as_deref().unwrap_or(match options.api_mode {
        OpenAiApiMode::Responses => DEFAULT_RESPONSES_MODEL,
        OpenAiApiMode::Chat => DEFAULT_OPENAI_MODEL,
    });
    let body = json!({"model": model, "tools": [{"type": "web_search"}], "input": asked});
    let said = post(client, &url, &headers, body, stopped)?.map_err(|error| {
        if not_taken(&error) {
            format!("{model} cannot search the web: the service would not take the request")
        } else {
            format!("the web could not be searched: {error}")
        }
    })?;
    let mut found = Found::default();
    for item in said["output"].as_array().into_iter().flatten() {
        if item["type"] != "message" {
            continue;
        }
        for part in item["content"].as_array().into_iter().flatten() {
            if part["type"] != "output_text" {
                continue;
            }
            found
                .answer
                .push_str(part["text"].as_str().unwrap_or_default());
            found.sources.extend(
                part["annotations"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|note| note["type"] == "url_citation")
                    .filter_map(source),
            );
        }
    }
    match said["status"].as_str() {
        Some("failed") => {
            found.search_error = Some(
                said["error"]["message"]
                    .as_str()
                    .unwrap_or("failed")
                    .to_owned(),
            );
        }
        Some("incomplete") => {
            found.incomplete = Some(
                said["incomplete_details"]["reason"]
                    .as_str()
                    .unwrap_or("incomplete")
                    .to_owned(),
            );
        }
        _ => {}
    }
    found.answer()
}

fn base<'a>(options: &'a WebOptions, own: &'a str) -> &'a str {
    options
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .unwrap_or(own)
        .trim_end_matches('/')
}

fn source(found: &Value) -> Option<Value> {
    let url = found["url"].as_str().filter(|url| !url.is_empty())?;
    Some(json!({"title": found["title"].as_str().unwrap_or_default(), "url": url}))
}

/// What a search came to.
#[derive(Default)]
struct Found {
    answer: String,
    sources: Vec<Value>,
    /// Why the search itself failed, as the service names it.
    search_error: Option<String>,
    /// Why the answer is not whole.
    incomplete: Option<String>,
}

impl Found {
    fn answer(mut self) -> Result<Value, String> {
        let mut seen = std::collections::BTreeSet::new();
        self.sources
            .retain(|source| seen.insert(source["url"].as_str().unwrap_or_default().to_owned()));
        self.sources.truncate(12);
        let answer = self.answer.trim();
        if answer.is_empty() && self.sources.is_empty() {
            return Err(match self.search_error.or(self.incomplete) {
                Some(why) => format!("the search failed: {why}"),
                None => "the search found nothing".to_owned(),
            });
        }
        let (shown, cut) = within(answer, MAX_ANSWER_BYTES);
        let mut said = json!({"answer": shown, "sources": self.sources});
        // An answer written after a search failed is not what the web says.
        if let Some(code) = self.search_error {
            said["searchError"] = json!(code);
        }
        if let Some(why) = self.incomplete.or(cut.then(|| "too long".to_owned())) {
            said["incomplete"] = json!(why);
        }
        Ok(said)
    }
}

/// The start of `text` that fits in `most` bytes, and whether that is not all of it.
fn within(text: &str, most: usize) -> (&str, bool) {
    if text.len() <= most {
        return (text, false);
    }
    let mut end = most;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

fn web_address(url: &str) -> bool {
    url.starts_with("https://") || url.starts_with("http://")
}

/// The page at `url` as text, from its character `from`: as much as an answer holds, and
/// where to read on.
pub fn fetch(fetcher: &dyn PageFetcher, url: &str, from: usize) -> Result<Value, String> {
    if !web_address(url) {
        return Err("give an http or https address".to_owned());
    }
    read_page(&fetcher.get(url)?, from)
}

fn read_page(page: &Page, from: usize) -> Result<Value, String> {
    if !(200..300).contains(&page.status) {
        return Err(format!("{} answered {}", page.url, page.status));
    }
    let kind = page.content_type.to_ascii_lowercase();
    let (title, text) = if kind.contains("html") || looks_like_html(&page.body) {
        read_html(&page.body)
    } else if kind.is_empty()
        || kind.starts_with("text/")
        || ["json", "xml", "javascript", "yaml", "toml"]
            .iter()
            .any(|word| kind.contains(word))
    {
        (String::new(), page.body.clone())
    } else {
        return Err(format!("{} is {kind}, not a page of text", page.url));
    };
    let chars = text.chars().count();
    let start = text
        .char_indices()
        .nth(from)
        .map_or(text.len(), |(at, _)| at);
    let (shown, _) = within(&text[start..], MAX_ANSWER_BYTES);
    let end = from.min(chars) + shown.chars().count();
    let mut answer = json!({"url": page.url, "title": title, "text": shown, "chars": chars});
    if end < chars {
        answer["next"] = json!(end);
    }
    Ok(answer)
}

fn looks_like_html(body: &str) -> bool {
    let (start, _) = within(body, 512);
    let start = start.to_ascii_lowercase();
    start.contains("<!doctype html") || start.contains("<html")
}

/// The elements whose insides are not the page's words.
const UNREAD: [&str; 6] = ["script", "style", "noscript", "svg", "template", "title"];
/// The elements a line ends at.
const BLOCKS: [&str; 35] = [
    "p",
    "div",
    "br",
    "li",
    "ul",
    "ol",
    "tr",
    "table",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "header",
    "footer",
    "pre",
    "blockquote",
    "nav",
    "main",
    "dt",
    "dd",
    "dl",
    "hr",
    "form",
    "aside",
    "details",
    "summary",
    "figure",
    "figcaption",
    "option",
    "button",
    "label",
];

/// The name of the tag that opens at `tag` (after its `<`), lowercased, and whether it
/// closes an element. None for a `<` that opens no tag, which is then a page's own word.
fn tag_name(tag: &str) -> Option<(String, bool)> {
    let closes = tag.starts_with('/');
    let name: String = tag[usize::from(closes)..]
        .chars()
        .take(16)
        .take_while(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let first = name.chars().next()?;
    first.is_ascii_alphabetic().then_some((name, closes))
}

/// `html`'s title and its words: tags gone, a line for each block, a table's cells set
/// apart, entities read, and what is inside `<pre>` as it was written.
fn read_html(html: &str) -> (String, String) {
    let mut title = String::new();
    // The page's words in pieces: those of a `<pre>` are kept as written.
    let mut pieces: Vec<(String, bool)> = vec![(String::new(), false)];
    let mut rest = html;
    fn push(pieces: &mut [(String, bool)], text: &str) {
        if let Some((piece, _)) = pieces.last_mut() {
            piece.push_str(text);
        }
    }
    // An end tag that was looked for and is nowhere ahead is not looked for again: a
    // page of opening tags that never close is read once, not once for each.
    let mut never: Vec<String> = Vec::new();
    while let Some(open) = rest.find('<') {
        push(&mut pieces, &rest[..open]);
        let after = &rest[open + 1..];
        if let Some(comment) = after.strip_prefix("!--") {
            rest = comment.find("-->").map_or("", |end| &comment[end + 3..]);
            continue;
        }
        let Some((name, closes)) = tag_name(after) else {
            // `<!doctype …>` and the like go; a bare `<` stays as the word it is.
            if after.starts_with(['!', '?']) {
                rest = after.find('>').map_or("", |end| &after[end + 1..]);
            } else {
                push(&mut pieces, "<");
                rest = after;
            }
            continue;
        };
        let Some(close) = after.find('>') else {
            rest = "";
            break;
        };
        rest = &after[close + 1..];
        if !closes && UNREAD.contains(&name.as_str()) {
            // To its end tag; one that never ends hides nothing after it.
            if never.contains(&name) {
                continue;
            }
            let end = format!("</{name}");
            match find_ignoring_case(rest, &end) {
                Some(found) => {
                    if name == "title" && title.is_empty() {
                        title = entities(&rest[..found])
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ");
                    }
                    let past = &rest[found..];
                    rest = past.find('>').map_or("", |end| &past[end + 1..]);
                }
                None => never.push(name),
            }
            continue;
        }
        if name == "pre" {
            pieces.push((String::new(), !closes));
        } else if name == "td" || name == "th" {
            if !closes {
                push(&mut pieces, " | ");
            }
        } else if BLOCKS.contains(&name.as_str()) {
            push(&mut pieces, "\n");
        }
    }
    push(&mut pieces, rest);
    let mut lines = Vec::new();
    for (piece, written) in pieces {
        let piece = entities(&piece);
        if written {
            let kept = piece.trim_matches(['\n', '\r']).trim_end();
            if !kept.is_empty() {
                lines.push(kept.to_owned());
            }
            continue;
        }
        for line in piece.lines() {
            let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
            let line = line.trim_start_matches("| ").trim();
            if !line.is_empty() && line != "|" {
                lines.push(line.to_owned());
            }
        }
    }
    (title, lines.join("\n"))
}

/// Where `needle` (ASCII, lowercase) is in `text`, whatever its case there.
fn find_ignoring_case(text: &str, needle: &str) -> Option<usize> {
    let needle = needle.as_bytes();
    text.as_bytes()
        .windows(needle.len())
        .position(|window| window.eq_ignore_ascii_case(needle))
}

fn entities(text: &str) -> String {
    let mut read = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        read.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.bytes().take(12).position(|byte| byte == b';');
        let named = end.and_then(|end| {
            let name = &rest[1..end];
            let one = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                "mdash" => Some('—'),
                "ndash" => Some('–'),
                "hellip" => Some('…'),
                "lsquo" => Some('‘'),
                "rsquo" => Some('’'),
                "ldquo" => Some('“'),
                "rdquo" => Some('”'),
                "laquo" => Some('«'),
                "raquo" => Some('»'),
                "middot" => Some('·'),
                "bull" => Some('•'),
                "copy" => Some('©'),
                "reg" => Some('®'),
                "trade" => Some('™'),
                "times" => Some('×'),
                "rarr" => Some('→'),
                "larr" => Some('←'),
                "deg" => Some('°'),
                _ => name
                    .strip_prefix("#x")
                    .or_else(|| name.strip_prefix("#X"))
                    .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                    .or_else(|| name.strip_prefix('#').and_then(|n| n.parse().ok()))
                    .and_then(char::from_u32),
            };
            one.map(|one| (one, end + 1))
        });
        match named {
            Some((one, past)) => {
                read.push(one);
                rest = &rest[past..];
            }
            None => {
                read.push('&');
                rest = &rest[1..];
            }
        }
    }
    read.push_str(rest);
    read
}

/// Whether `address` is one of the public internet's: not this machine's, its network's,
/// a link's own, or a cloud host's metadata service's, however it is written (an IPv4
/// address inside an IPv6 one is read as the IPv4 address it reaches).
///
/// 198.18.0.0/15 stays public: set aside for benchmarks, it is where some proxies that
/// take a machine's whole traffic answer every public name from.
pub fn public(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(v4) => {
            let [a, b, c, _] = v4.octets();
            !(v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || v4.is_documentation()
                // Carrier-grade NAT, protocol assignments, the reserved top.
                || (a == 100 && (64..128).contains(&b))
                || (a == 192 && b == 0 && c == 0)
                || a >= 240
                || a == 0
                // Azure's host service, a metadata service at a public address.
                || v4 == Ipv4Addr::new(168, 63, 129, 16))
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            let inner = |high: u16, low: u16| {
                IpAddr::V4(Ipv4Addr::new(
                    (high >> 8) as u8,
                    high as u8,
                    (low >> 8) as u8,
                    low as u8,
                ))
            };
            // Mapped (::ffff:a.b.c.d, ::ffff:0:a.b.c.d), compatible (::a.b.c.d, which
            // takes in ::1 and ::), NAT64 (64:ff9b::/96, 64:ff9b:1::/48).
            if s[..4] == [0, 0, 0, 0] || (s[0] == 0x64 && s[1] == 0xff9b) {
                return public(inner(s[6], s[7]));
            }
            // 6to4 (2002:a.b:c.d::/48) and Teredo (its server's address).
            if s[0] == 0x2002 {
                return public(inner(s[1], s[2]));
            }
            if s[0] == 0x2001 && s[1] == 0 {
                return public(inner(s[2], s[3]));
            }
            !(v6.is_multicast()
                // Unique local (fc00::/7), link-local (fe80::/10), site-local (fec0::/10).
                || (s[0] & 0xfe00) == 0xfc00
                || (s[0] & 0xffc0) == 0xfe80
                || (s[0] & 0xffc0) == 0xfec0
                // Discard-only (100::/64) and documentation (2001:db8::/32).
                || s[..4] == [0x100, 0, 0, 0]
                || (s[0] == 0x2001 && s[1] == 0xdb8))
        }
    }
}

/// What [`add_web_tools`] reads pages with.
pub fn public_web() -> Arc<dyn PageFetcher> {
    Arc::new(PublicWeb)
}

/// The public web: every connection a fetch makes, a redirect's too, is to an address
/// that [`public`] passes, checked on the address connected to and not on a lookup before.
struct PublicWeb;

#[derive(Debug)]
struct PublicResolver(ureq::unversioned::resolver::DefaultResolver);

impl ureq::unversioned::resolver::Resolver for PublicResolver {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: ureq::unversioned::transport::NextTimeout,
    ) -> Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
        let found = self.0.resolve(uri, config, timeout)?;
        let mut kept = self.empty();
        for address in found
            .iter()
            .filter(|address: &&SocketAddr| public(address.ip()))
        {
            kept.push(*address);
        }
        if kept.is_empty() {
            return Err(ureq::Error::HostNotFound);
        }
        Ok(kept)
    }
}

impl PageFetcher for PublicWeb {
    fn get(&self, url: &str) -> Result<Page, String> {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(FETCH_TIMEOUT))
            .http_status_as_error(false)
            .max_redirects(5)
            // A proxy of the environment's would be asked for the address instead.
            .proxy(None)
            .user_agent("Mozilla/5.0 (compatible; Gauge)")
            .build();
        let agent = ureq::Agent::with_parts(
            config,
            ureq::unversioned::transport::DefaultConnector::default(),
            PublicResolver(ureq::unversioned::resolver::DefaultResolver::default()),
        );
        let mut response = agent.get(url).call().map_err(|error| match error {
            ureq::Error::HostNotFound => {
                format!("{url} is not an address on the public web")
            }
            error => format!("{url} could not be read: {error}"),
        })?;
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        let read = ureq::ResponseExt::get_uri(&response).to_string();
        // The page as it is, decompressed, to the most that is read of one: the start
        // of a longer page, and not an error.
        let mut bytes = Vec::new();
        response
            .body_mut()
            .as_reader()
            .take(MAX_PAGE_BYTES)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("{url} could not be read: {error}"))?;
        let body = text_of(&bytes, &content_type);
        Ok(Page {
            url: read,
            status,
            content_type,
            body,
        })
    }
}

/// `bytes` as text, in the encoding the page names (its header's, else its own `<meta>`),
/// else UTF-8.
fn text_of(bytes: &[u8], content_type: &str) -> String {
    let named = charset_in(content_type)
        .or_else(|| charset_in(&String::from_utf8_lossy(&bytes[..bytes.len().min(2048)])));
    let encoding = named
        .and_then(|name| encoding_rs::Encoding::for_label(name.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8);
    encoding.decode(bytes).0.into_owned()
}

fn charset_in(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let at = lower.find("charset=")? + "charset=".len();
    let name: String = lower[at..]
        .trim_start_matches(['"', '\''])
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .collect();
    (!name.is_empty()).then_some(name)
}
