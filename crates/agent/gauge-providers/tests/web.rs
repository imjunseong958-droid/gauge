//! The web for Gauge's own agent: a search is the model service's own, a page is read as
//! its words in parts a conversation keeps whole, and no address but the public web's is
//! read.

use gauge_providers::web::{
    add_web_tools_with, fetch, public, search, Page, PageFetcher, WebOptions, MAX_ANSWER_BYTES,
};
use gauge_providers::{JsonHttpClient, OpenAiApiMode, ProviderError, ProviderName, ToolMap};
use proptest::prelude::*;
use serde_json::{json, Value};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Answers each request with the next of `said`, keeping what was asked.
struct Service {
    said: Mutex<Vec<Result<Value, String>>>,
    asked: Mutex<Vec<(String, Value)>>,
}

impl Service {
    fn saying(said: Vec<Result<Value, String>>) -> Arc<Self> {
        Arc::new(Self {
            said: Mutex::new(said),
            asked: Mutex::new(Vec::new()),
        })
    }
}

impl JsonHttpClient for Service {
    fn post_json(
        &self,
        url: &str,
        _: &[(String, String)],
        body: &Value,
    ) -> Result<Value, ProviderError> {
        self.asked
            .lock()
            .unwrap()
            .push((url.to_owned(), body.clone()));
        self.said
            .lock()
            .unwrap()
            .remove(0)
            .map_err(|message| ProviderError {
                code: "PROVIDER_HTTP_ERROR".into(),
                message,
            })
    }
}

/// A service that takes ten seconds to answer.
struct Slow;

impl JsonHttpClient for Slow {
    fn post_json(
        &self,
        _: &str,
        _: &[(String, String)],
        _: &Value,
    ) -> Result<Value, ProviderError> {
        std::thread::sleep(Duration::from_secs(10));
        Ok(json!({}))
    }
}

struct OnePage(Page);

impl PageFetcher for OnePage {
    fn get(&self, _: &str) -> Result<Page, String> {
        Ok(self.0.clone())
    }
}

fn options(provider: ProviderName, base_url: Option<&str>) -> WebOptions {
    WebOptions {
        provider,
        api_mode: OpenAiApiMode::Responses,
        api_key: Some("key".into()),
        base_url: base_url.map(str::to_owned),
        model: None,
    }
}

fn tools(options: WebOptions) -> Vec<String> {
    let mut tools = ToolMap::new();
    add_web_tools_with(
        &mut tools,
        options,
        Service::saying(Vec::new()),
        Arc::new(OnePage(Page::default())),
    );
    tools.into_keys().collect()
}

fn ask(service: &Arc<Service>, provider: ProviderName, query: &str) -> Result<Value, String> {
    let client: Arc<dyn JsonHttpClient> = service.clone();
    search(
        &client,
        &options(provider, None),
        query,
        &AtomicBool::new(false),
    )
}

const NOT_TAKEN: &str = "provider request failed: http status: 400";

#[test]
fn a_search_is_the_providers_own_and_only_its_own_service_is_asked_for_one() {
    // Anthropic: the answer's text and the pages its search found, once each. A model the
    // newest search is too new for is asked with the one before, and a search that paused
    // is gone on with.
    let service = Service::saying(vec![
        Err(NOT_TAKEN.into()),
        Ok(json!({"stop_reason": "pause_turn", "content": [
            {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "q"}},
            {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [
                {"type": "web_search_result", "url": "https://a.example/1", "title": "One"}]}]})),
        Ok(json!({"stop_reason": "end_turn", "content": [
            {"type": "web_search_tool_result", "tool_use_id": "s2", "content": [
                {"type": "web_search_result", "url": "https://a.example/1", "title": "One"},
                {"type": "web_search_result", "url": "https://b.example/2", "title": "Two"}]},
            {"type": "text", "text": "Version 3 came out in May."}]})),
    ]);
    let found = ask(&service, ProviderName::Anthropic, "latest version").expect("found");
    assert_eq!(found["answer"], "Version 3 came out in May.");
    assert_eq!(
        found["sources"],
        json!([{"title": "One", "url": "https://a.example/1"},
               {"title": "Two", "url": "https://b.example/2"}])
    );
    assert!(found.get("incomplete").is_none() && found.get("searchError").is_none());
    {
        let asked = service.asked.lock().unwrap();
        assert_eq!(asked.len(), 3);
        assert_eq!(asked[0].0, "https://api.anthropic.com/v1/messages");
        assert_eq!(asked[0].1["tools"][0]["type"], "web_search_20260209");
        assert_eq!(asked[0].1["tools"][0]["allowed_callers"], json!(["direct"]));
        assert_eq!(asked[1].1["tools"][0]["type"], "web_search_20250305");
        // What it had found goes back with the request that goes on.
        assert_eq!(asked[2].1["messages"][1]["role"], "assistant");
        assert!(asked[0].1["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("latest version"));
    }

    // OpenAI: the Responses API's search, its text and the pages it cites, on the
    // session's model (with none named, the one its API runs on).
    let service = Service::saying(vec![Ok(json!({"output": [
        {"type": "web_search_call", "status": "completed"},
        {"type": "message", "content": [{"type": "output_text", "text": "It is 4.2.",
            "annotations": [{"type": "url_citation", "url": "https://c.example", "title": "C"}]}]}
    ]}))]);
    let found = ask(&service, ProviderName::Openai, "version").expect("found");
    assert_eq!(found["answer"], "It is 4.2.");
    assert_eq!(
        found["sources"],
        json!([{"title": "C", "url": "https://c.example"}])
    );
    {
        let asked = service.asked.lock().unwrap();
        assert_eq!(asked[0].0, "https://api.openai.com/v1/responses");
        assert_eq!(asked[0].1["tools"], json!([{"type": "web_search"}]));
        assert_eq!(
            asked[0].1["model"],
            gauge_providers::DEFAULT_RESPONSES_MODEL
        );
    }

    // The provider's own service searches. Another that speaks its API is not known to:
    // it reads pages, and is not offered a search that fails.
    let both = ["web_fetch", "web_search"];
    assert_eq!(tools(options(ProviderName::Anthropic, None)), both);
    assert_eq!(
        tools(options(
            ProviderName::Openai,
            Some("https://api.openai.com/v1/"),
        )),
        both
    );
    for other in [
        options(ProviderName::Openai, Some("http://localhost:11434/v1")),
        options(
            ProviderName::Anthropic,
            Some("https://api.anthropic.com.evil.example/v1"),
        ),
        options(
            ProviderName::Anthropic,
            Some("https://api.anthropic.com:x@evil.example/v1"),
        ),
    ] {
        assert_eq!(tools(other), ["web_fetch"]);
    }
}

#[test]
fn a_search_that_fails_or_is_cut_short_says_so() {
    // A search that failed says so, and is not an empty answer.
    let failed_search = json!({"type": "web_search_tool_result", "tool_use_id": "s1",
        "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}});
    let service = Service::saying(vec![Ok(
        json!({"stop_reason": "end_turn", "content": [failed_search]}),
    )]);
    let failed = ask(&service, ProviderName::Anthropic, "q").unwrap_err();
    assert!(failed.contains("max_uses_exceeded"), "{failed}");
    // Nor is what a model wrote after its search failed what the web says: it is marked.
    let service = Service::saying(vec![Ok(json!({"stop_reason": "end_turn",
        "content": [failed_search, {"type": "text", "text": "From memory, it is 3."}]}))]);
    let marked = ask(&service, ProviderName::Anthropic, "q").expect("an answer");
    assert_eq!(marked["searchError"], "max_uses_exceeded");

    // A key the service does not take, or no room, is said once: only a request the
    // service would not take as written is asked again the older way.
    let service = Service::saying(vec![
        Err("provider request failed: http status: 401".into()),
    ]);
    let refused = ask(&service, ProviderName::Anthropic, "q").unwrap_err();
    assert!(refused.contains("401"), "{refused}");
    assert_eq!(service.asked.lock().unwrap().len(), 1);

    // What was found before a later request failed is still handed on, as not whole;
    // so is an answer that ran out of room.
    let service = Service::saying(vec![
        Ok(json!({"stop_reason": "pause_turn", "content": [{"type": "text", "text": "So far."}]})),
        Err("provider request failed: timeout".into()),
    ]);
    let partial = ask(&service, ProviderName::Anthropic, "q").expect("what was found");
    assert_eq!(partial["answer"], "So far.");
    assert!(partial["incomplete"].is_string(), "{partial}");
    let service = Service::saying(vec![Ok(
        json!({"stop_reason": "max_tokens", "content": [{"type": "text", "text": "Half an"}]}),
    )]);
    assert_eq!(
        ask(&service, ProviderName::Anthropic, "q").unwrap()["incomplete"],
        "max_tokens"
    );

    // An answer is no longer than a conversation keeps whole.
    let long = "word ".repeat(10_000);
    let service = Service::saying(vec![Ok(
        json!({"stop_reason": "end_turn", "content": [{"type": "text", "text": long}]}),
    )]);
    let cut = ask(&service, ProviderName::Anthropic, "q").unwrap();
    assert!(cut.to_string().len() < 12 * 1024);
    assert_eq!(cut["incomplete"], "too long");

    // A search the person stopped ends, whatever the service is still doing.
    let client: Arc<dyn JsonHttpClient> = Arc::new(Slow);
    let began = Instant::now();
    let ended = search(
        &client,
        &options(ProviderName::Anthropic, None),
        "q",
        &AtomicBool::new(true),
    );
    assert_eq!(ended.unwrap_err(), "stopped");
    assert!(began.elapsed() < Duration::from_secs(5));
}

fn html(body: &str) -> OnePage {
    OnePage(Page {
        url: "https://docs.example/api".into(),
        status: 200,
        content_type: "text/html; charset=utf-8".into(),
        body: body.into(),
    })
}

fn text(body: &str) -> String {
    fetch(&html(body), "https://docs.example/api", 0).expect("read")["text"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn a_page_is_read_as_its_words_and_read_on_from_where_it_was_cut() {
    // No end tag for the head (HTML lets it go) hides nothing of the page.
    let page = html(
        "<!doctype html><html><head><title>The  API</title>\
         <style>p { color: red }</style><body>\
         <script>track('secret')</script><!-- hidden -->\
         <h1>Scene3D</h1><p>Adds a box &amp; a sphere &mdash; if a < b.</p>\
         <ul><li>size &lt; 4</li><li>caf&#233;</li><li>R&D, §§§§§§§ 3</li></ul></body></html>",
    );
    let read = fetch(&page, "https://docs.example/api", 0).expect("read");
    assert_eq!(read["title"], "The API");
    assert_eq!(
        read["text"],
        "Scene3D\nAdds a box & a sphere — if a < b.\nsize < 4\ncafé\nR&D, §§§§§§§ 3"
    );
    assert!(read.get("next").is_none());

    // A table's cells stay apart, and code stays as it was written.
    assert_eq!(
        text("<table><tr><th>Name</th><th>Type</th></tr><tr><td>limit</td><td>integer</td></tr></table>"),
        "Name | Type\nlimit | integer"
    );
    assert_eq!(
        text("<p>Use:</p><pre><code>def f(x):\n    if x:\n        return <span>1</span>\n\n    return 2\n</code></pre><p>Done</p>"),
        "Use:\ndef f(x):\n    if x:\n        return 1\n\n    return 2\nDone"
    );
    // An element that never ends hides nothing after it.
    assert_eq!(text("<p>Before</p><noscript><p>After</p>"), "Before\nAfter");

    // A long page comes in parts that each fit what a conversation keeps of one answer,
    // and read on from each part's `next` they are the page, whatever it is written in.
    let long: String = (0..4000)
        .map(|n| format!("<p>줄 {n} of the page</p>"))
        .collect();
    let page = html(&long);
    let whole: String = (0..4000)
        .map(|n| format!("줄 {n} of the page"))
        .collect::<Vec<_>>()
        .join("\n");
    let (mut read, mut from, mut parts) = (String::new(), 0, 0);
    loop {
        let part = fetch(&page, "https://docs.example/api", from).unwrap();
        assert!(part.to_string().len() < 12 * 1024);
        assert!(part["text"].as_str().unwrap().len() <= MAX_ANSWER_BYTES);
        read.push_str(part["text"].as_str().unwrap());
        parts += 1;
        match part["next"].as_u64() {
            Some(next) => from = next as usize,
            None => break,
        }
    }
    assert!(parts > 1);
    assert_eq!(read, whole);

    // Not a web address, not an answer, not text: said, and nothing handed on as a page.
    assert!(fetch(&page, "file:///etc/passwd", 0).is_err());
    let missing = OnePage(Page {
        status: 404,
        url: "https://x.example".into(),
        ..Page::default()
    });
    assert!(fetch(&missing, "https://x.example", 0)
        .unwrap_err()
        .contains("404"));
    let picture = OnePage(Page {
        status: 200,
        content_type: "image/png".into(),
        ..Page::default()
    });
    assert!(fetch(&picture, "https://x.example/a.png", 0).is_err());
}

proptest! {
    /// Whatever a page is made of, it is read: no page ends the agent.
    #[test]
    fn any_page_is_read(body in "(<[a-z/!]{0,8}|>|&#?[a-z0-9]{0,6};?|[가-힣§é]|[ -~]){0,200}") {
        let page = OnePage(Page {
            url: "https://x.example".into(),
            status: 200,
            content_type: "text/html".into(),
            body,
        });
        prop_assert!(fetch(&page, "https://x.example", 0).is_ok());
    }

    /// No address of this machine or its network is one a page is read from, however it
    /// is written: as IPv4, or as IPv4 inside IPv6.
    #[test]
    fn no_address_of_this_machine_or_its_network_is_public(b in 0u8.., c in 0u8.., d in 0u8..) {
        for v4 in [
            Ipv4Addr::new(127, b, c, d),
            Ipv4Addr::new(10, b, c, d),
            Ipv4Addr::new(192, 168, c, d),
            Ipv4Addr::new(172, 16 + (b % 16), c, d),
            Ipv4Addr::new(169, 254, c, d),
            Ipv4Addr::new(100, 64 + (b % 64), c, d),
            Ipv4Addr::new(0, b, c, d),
        ] {
            prop_assert!(!public(IpAddr::V4(v4)), "{v4}");
            let [o1, o2, o3, o4] = v4.octets();
            let (high, low) = (u16::from_be_bytes([o1, o2]), u16::from_be_bytes([o3, o4]));
            for inside in [
                v4.to_ipv6_mapped(),
                Ipv6Addr::new(0, 0, 0, 0, 0, 0, high, low),
                Ipv6Addr::new(0x64, 0xff9b, 0, 0, 0, 0, high, low),
                Ipv6Addr::new(0x2002, high, low, 0, 0, 0, 0, 1),
            ] {
                prop_assert!(!public(IpAddr::V6(inside)), "{v4} as {inside}");
            }
        }
    }
}

#[test]
fn the_public_web_is_public_and_a_machines_own_ipv6_is_not() {
    for address in [
        "8.8.8.8",
        "93.184.215.14",
        "2606:4700:4700::1111",
        "::ffff:8.8.8.8",
        "64:ff9b::808:808",
    ] {
        assert!(public(address.parse().unwrap()), "{address}");
    }
    for address in [
        "::1",
        "::",
        "fe80::1",
        "fd00::1",
        "fc00::1",
        "ff02::1",
        "fec0::1",
        "169.254.169.254",
        "168.63.129.16",
        "fd00:ec2::254",
        "192.0.0.8",
    ] {
        assert!(!public(address.parse().unwrap()), "{address}");
    }
}
