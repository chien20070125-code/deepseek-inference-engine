//! Counters and the text of `/metrics`.

use ds_core::engine::{EngineStatus, JobStats};
use ds_core::{os, Json};
use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// vLLM's buckets for the request latencies (seconds).
const BUCKETS: [f64; 22] = [
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];
const KEPT: usize = 200;
/// Requests in the JSON answer without `?requests=all`.
const SHOWN: usize = 12;

pub fn now_s() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// One finished request.
#[derive(Clone, Debug, Default)]
pub struct Record {
    pub id: String,
    /// Unix time the request started.
    pub time: f64,
    pub duration_s: f64,
    /// Seconds to the first token.
    pub first_token_s: Option<f64>,
    pub finish: &'static str,
    pub output_tokens: u32,
    /// `prompt` is set even when the job did not finish; the rest is 0 then.
    pub stats: JobStats,
}

impl Record {
    fn line(&self) -> String {
        let (s, out) = (&self.stats, self.output_tokens);
        let rate = |n: u32, t: f64| if t > 0.0 { n as f64 / t } else { 0.0 };
        format!(
            "{}: {} read ({} there) in {:.2} s, {out} written at {:.1} tok/s ({} of {} drafts right), first after {:.2} s, {:.1} s in all, {}, {} windows, {:.1} + {:.1} experts a window on the CPUs{}",
            self.id,
            s.prompt,
            s.reused,
            s.read_s,
            rate(out.saturating_sub(1), s.write_s),
            s.accepted,
            s.drafted,
            self.first_token_s.unwrap_or(0.0),
            self.duration_s,
            self.finish,
            s.windows,
            s.on_cpu[0] as f64 / s.meanwhile.max(1) as f64,
            s.on_cpu[1] as f64 / s.meanwhile.max(1) as f64,
            if s.gave_way { ", gave way to another one" } else { "" }
        )
    }
}

#[derive(Default)]
struct Hist {
    counts: [u64; BUCKETS.len()],
    sum: f64,
    n: u64,
}

impl Hist {
    fn observe(&mut self, v: f64, times: u64) {
        for (c, b) in self.counts.iter_mut().zip(BUCKETS) {
            if v <= b {
                *c += times;
            }
        }
        self.sum += v * times as f64;
        self.n += times;
    }
}

#[derive(Default)]
struct Totals {
    requests: u64,
    prompt: u64,
    reused: u64,
    output: u64,
    read_s: f64,
    write_s: f64,
    drafted: u64,
    accepted: u64,
}

#[derive(Default)]
struct State {
    totals: Totals,
    history: VecDeque<Record>,
    ttft: Hist,
    itl: Hist,
    e2e: Hist,
    /// The totals at the last scrape of `/metrics/prometheus`: its two rates are over that window.
    scraped: (f64, f64, f64, f64),
}

pub struct Metrics {
    since: f64,
    state: Mutex<State>,
    /// Write a line about every finished request to the standard error output: numbers only, nothing of its text.
    log: bool,
}

impl Default for Metrics {
    fn default() -> Metrics {
        Metrics::new(false)
    }
}

fn round(x: f64, digits: i32) -> f64 {
    let k = 10f64.powi(digits);
    (x * k).round() / k
}

fn rate(n: u32, s: f64) -> Json {
    if n > 0 && s > 0.0 {
        Json::Float(round(n as f64 / s, 1))
    } else {
        Json::Null
    }
}

impl Metrics {
    pub fn new(log: bool) -> Metrics {
        Metrics { since: now_s(), state: Mutex::default(), log }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn finished(&self, r: Record) {
        if self.log {
            eprintln!("{} {}", os::now(), r.line());
        }
        let mut s = self.lock();
        let t = &mut s.totals;
        t.requests += 1;
        t.prompt += r.stats.prompt as u64;
        t.reused += r.stats.reused as u64;
        t.output += r.output_tokens as u64;
        t.read_s += r.stats.read_s;
        t.write_s += r.stats.write_s;
        t.drafted += r.stats.drafted as u64;
        t.accepted += r.stats.accepted as u64;
        if let Some(v) = r.first_token_s {
            s.ttft.observe(v, 1);
        }
        if r.output_tokens > 1 && r.stats.write_s > 0.0 {
            // The mean gap, once per gap.
            let gaps = (r.output_tokens - 1) as u64;
            s.itl.observe(r.stats.write_s / gaps as f64, gaps);
        }
        s.e2e.observe(r.duration_s, 1);
        s.history.push_back(r);
        if s.history.len() > KEPT {
            s.history.pop_front();
        }
    }

    pub fn requests(&self) -> u64 {
        self.lock().totals.requests
    }

    /// The JSON form of `GET /metrics`.
    pub fn json(&self, model: &str, status: &EngineStatus, images: bool, all: bool) -> Json {
        let s = self.lock();
        let t = &s.totals;
        let state = if !status.ready {
            "unloaded"
        } else if status.running > 0 {
            "generating"
        } else {
            "idle"
        };
        let requests = s.history.iter().rev().take(if all { KEPT } else { SHOWN }).map(|r| {
            let st = r.stats;
            Json::obj([
                ("id", Json::str(r.id.clone())),
                ("time", Json::Float(r.time)),
                ("duration_s", Json::Float(round(r.duration_s, 1))),
                ("finish", Json::str(r.finish)),
                ("prompt_tokens", Json::uint(st.prompt as u64)),
                ("reused", Json::uint(st.reused as u64)),
                ("output_tokens", Json::uint(r.output_tokens as u64)),
                ("prompt_ms", Json::Float(round(st.read_s * 1000.0, 1))),
                ("decode_ms", Json::Float(round(st.write_s * 1000.0, 1))),
                ("decode_tok_s", rate(st.written, st.write_s)),
                ("drafts_offered", Json::uint(st.drafted as u64)),
                ("drafts_accepted", Json::uint(st.accepted as u64)),
            ])
        });
        Json::obj([
            ("engine", Json::obj([("model", Json::str(model)), ("max_context", Json::uint(status.context as u64)), ("images", Json::Bool(images))])),
            (
                "live",
                Json::obj([
                    ("state", Json::str(state)),
                    ("queued", Json::uint(status.waiting as u64)),
                    ("running", Json::uint(status.running as u64)),
                ]),
            ),
            ("requests", Json::arr(requests)),
            ("requests_kept", Json::uint(s.history.len() as u64)),
            (
                "totals",
                Json::obj([
                    ("since", Json::Float(self.since)),
                    ("requests", Json::uint(t.requests)),
                    ("prompt_tokens", Json::uint(t.prompt)),
                    ("reused", Json::uint(t.reused)),
                    ("output_tokens", Json::uint(t.output)),
                    ("prompt_ms", Json::Float(round(t.read_s * 1000.0, 1))),
                    ("decode_ms", Json::Float(round(t.write_s * 1000.0, 1))),
                    ("drafts_offered", Json::uint(t.drafted)),
                    ("drafts_accepted", Json::uint(t.accepted)),
                ]),
            ),
            ("time", Json::Float(now_s())),
        ])
    }

    /// vLLM's metric names, for a scraper that asks `GET /metrics` for text.
    pub fn vllm(&self, model: &str, status: &EngineStatus) -> String {
        let s = self.lock();
        let t = &s.totals;
        let lab = format!("model_name=\"{}\"", model.replace('\\', "\\\\").replace('"', "\\\""));
        let mut out = String::new();
        let mut metric = |name: &str, kind: &str, help: &str, value: f64| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name}{{{lab}}} {value}");
        };
        metric("vllm:num_requests_running", "gauge", "Requests reading their prompt or generating.", status.running as f64);
        metric("vllm:num_requests_waiting", "gauge", "Requests waiting for their turn.", status.waiting as f64);
        metric("vllm:prompt_tokens_total", "counter", "Prompt tokens of the finished requests.", t.prompt as f64);
        metric("vllm:generation_tokens_total", "counter", "Generated tokens.", t.output as f64);
        metric("vllm:request_success_total", "counter", "Finished requests.", t.requests as f64);
        metric("vllm:prefix_cache_queries_total", "counter", "Prompt tokens looked up in the prompt cache.", t.prompt as f64);
        metric("vllm:prefix_cache_hits_total", "counter", "Prompt tokens the prompt cache already held.", t.reused as f64);
        metric("vllm:spec_decode_num_draft_tokens_total", "counter", "Draft tokens offered.", t.drafted as f64);
        metric("vllm:spec_decode_num_accepted_tokens_total", "counter", "Draft tokens accepted.", t.accepted as f64);
        metric("vllm:num_preemptions_total", "counter", "Preempted requests.", 0.0);
        metric("strata:engine_max_context", "gauge", "The engine's context.", status.context as f64);
        metric("strata:totals_prompt_seconds_total", "counter", "Time spent reading prompts.", round(t.read_s, 3));
        metric("strata:totals_decode_seconds_total", "counter", "Time spent generating.", round(t.write_s, 3));
        for (name, h, help) in [
            ("vllm:time_to_first_token_seconds", &s.ttft, "Time to the first token."),
            ("vllm:inter_token_latency_seconds", &s.itl, "Time between two tokens."),
            ("vllm:e2e_request_latency_seconds", &s.e2e, "A request from start to end."),
        ] {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
            for (b, c) in BUCKETS.iter().zip(h.counts) {
                let _ = writeln!(out, "{name}_bucket{{{lab},le=\"{b:?}\"}} {c}");
            }
            let _ = writeln!(out, "{name}_bucket{{{lab},le=\"+Inf\"}} {}", h.n);
            let _ = writeln!(out, "{name}_sum{{{lab}}} {}\n{name}_count{{{lab}}} {}", round(h.sum, 6), h.n);
        }
        out
    }

    /// `GET /metrics/prometheus`: llama-server's names.
    pub fn llamacpp(&self, status: &EngineStatus) -> String {
        let mut s = self.lock();
        let now = {
            let t = &s.totals;
            (t.prompt.saturating_sub(t.reused) as f64, t.read_s, t.output as f64, t.write_s)
        };
        let was = std::mem::replace(&mut s.scraped, now);
        let per = |n: f64, secs: f64| if secs > 0.0 { n / secs } else { 0.0 };
        let t = &s.totals;
        let rows: [(&str, &str, &str, f64); 13] = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", now.0),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held", t.reused as f64),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", now.1),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", now.2),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", now.3),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape", per(now.0 - was.0, now.1 - was.1)),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s, since the last scrape", per(now.2 - was.2, now.3 - was.3)),
            ("llamacpp:requests_processing", "gauge", "Requests running", status.running as f64),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", status.waiting as f64),
            ("strata:requests_total", "counter", "Requests finished", t.requests as f64),
            ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", t.drafted as f64),
            ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t.accepted as f64),
            ("strata:model_loaded", "gauge", "1 while the model is loaded", status.ready as u8 as f64),
        ];
        rows.iter().map(|(n, k, h, v)| format!("# HELP {n} {h}\n# TYPE {n} {k}\n{n} {v}\n")).collect()
    }
}
