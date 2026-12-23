//! The HTTP API with a scripted engine, for trying it by hand. No model is loaded.
//!
//! ds-serve-fake [--addr 127.0.0.1:28080] [--tps 100] [--reply TEXT] [--api-key KEY]
//!
//! The reply may hold `</think>` (what is before it is thinking, when the request asks for thinking) and
//! `<call NAME>{json}</call>`.

use ds_core::engine::PromptUnit;
use ds_serve::api::{Api, ApiCfg};
use ds_serve::chat::{ApiError, ChatInput, Effort, Prompt, ReplyParser, Template};
use ds_serve::fake::{byte_tokenizer, FakeCfg, FakeEngine, FakeTemplate, Script, STOP, THINK_END};
use ds_serve::http::Limits;
use ds_tok::Tokenizer;
use std::sync::Arc;
use std::time::Duration;

/// The fake format; a prompt that asks for no thinking ends with the marker, as real formats do.
struct Marked;

impl Template for Marked {
    fn encode(&self, tok: &Tokenizer, chat: &ChatInput) -> Result<Prompt, ApiError> {
        let mut prompt = FakeTemplate.encode(tok, chat)?;
        if !prompt.in_thinking {
            prompt.units.extend(tok.token_id(THINK_END).map(PromptUnit::Tok));
        }
        Ok(prompt)
    }
    fn parser(&self, chat: &ChatInput, in_thinking: bool) -> Box<dyn ReplyParser> {
        FakeTemplate.parser(chat, in_thinking)
    }
    fn stop_ids(&self, tok: &Tokenizer) -> Vec<u32> {
        FakeTemplate.stop_ids(tok)
    }
    fn close_thinking(&self, tok: &Tokenizer) -> Vec<u32> {
        FakeTemplate.close_thinking(tok)
    }
}

fn main() {
    let mut addr = "127.0.0.1:28080".to_string();
    let mut tps = 100.0;
    let mut reply = format!("The user says hello.{THINK_END}Hello from the scripted engine.");
    let mut keys = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--addr" => addr = value(),
            "--tps" => tps = value().parse().unwrap_or_else(|_| usage()),
            "--reply" => reply = value(),
            "--api-key" => keys.push(value()),
            _ => usage(),
        }
    }
    let tok = Arc::new(byte_tokenizer());
    let text = tok.clone();
    let closed = tok.token_id(THINK_END).map(PromptUnit::Tok);
    let cfg = FakeCfg { tokens_per_s: tps, reading_steps: 2, reading_step: Duration::from_millis(100), ..FakeCfg::default() };
    let engine = FakeEngine::new(cfg, move |job| {
        // Without thinking the reply starts after the marker.
        let body = match reply.split_once(THINK_END) {
            Some((_, answer)) if job.prompt.last() == closed.as_ref() => answer,
            _ => &reply,
        };
        let mut ids = text.encode(body, true);
        ids.extend(text.token_id(STOP));
        Script { ids, ..Script::default() }
    });
    let cfg = ApiCfg { model: "ds-serve-fake".into(), api_keys: keys, default_effort: Some(Effort::High), ..ApiCfg::default() };
    let api = Api::new(cfg, Arc::new(engine), tok, Box::new(Marked));
    let (server, _api) = api.serve(&addr, Limits::default()).unwrap_or_else(|e| {
        eprintln!("cannot listen on {addr}: {e}");
        std::process::exit(1)
    });
    println!("listening on http://{}", server.local_addr());
    loop {
        std::thread::park();
    }
}

fn usage() -> ! {
    eprintln!("usage: ds-serve-fake [--addr 127.0.0.1:28080] [--tps 100] [--reply TEXT] [--api-key KEY]");
    std::process::exit(2)
}
