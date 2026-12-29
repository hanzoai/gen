//! A turn as the interface watches it: the engine's events turned into items that are
//! started, fed and completed once each.

use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};

use crate::embedded::minimal::NativeTurnEvent;

use super::thread::{Thread, Tokens};
use super::{unix_ms, ServerState};

#[derive(Default)]
pub(super) struct Live {
    /// The reasoning or reply item being written, with its text so far.
    open: Option<(bool, String, String)>,
    /// Command items started and not yet completed.
    running: HashSet<String>,
    seq: u32,
    /// Completed items, for the thread's history.
    pub(super) items: Vec<Value>,
    pub(super) total: Tokens,
}

impl Live {
    /// The record of a turn on a thread that has used `total` so far.
    fn new(total: Tokens) -> Mutex<Self> {
        Mutex::new(Self { total, ..Default::default() })
    }
}

pub(super) struct Watch {
    pub(super) state: Arc<ServerState>,
    pub(super) thread: String,
    pub(super) turn: String,
    pub(super) window: u64,
    /// Who runs this turn's commands, as the protocol names them: `agent` or `userShell`.
    pub(super) source: &'static str,
    /// What is under review, when the turn is one.
    pub(super) review: Option<String>,
    /// The turn is to end in a plan.
    pub(super) plan: bool,
    pub(super) live: Mutex<Live>,
}

/// A script as the interface reads one: the shell that runs it, then the script as a single
/// word. A bare script would be split into words and shown with its operators quoted.
pub(super) fn script(command: &str) -> String {
    format!("bash -c '{}'", command.replace('\'', "'\\''"))
}

/// A reply that plans: what was said around the plan, and the plan.
fn proposal(text: &str) -> (String, Option<&str>) {
    let found = text.split_once("<proposed_plan>").and_then(|(before, rest)| {
        let (plan, after) = rest.split_once("</proposed_plan>").unwrap_or((rest, ""));
        (!plan.trim().is_empty()).then_some((before, plan.trim(), after))
    });
    match found {
        Some((before, plan, after)) => {
            let said: Vec<&str> = [before.trim(), after.trim()].into_iter().filter(|t| !t.is_empty()).collect();
            (said.join("\n\n"), Some(plan))
        }
        None => (text.to_string(), None),
    }
}

impl Watch {
    pub(super) fn new(state: &Arc<ServerState>, thread: &Thread, turn: String) -> Self {
        Self {
            state: state.clone(),
            thread: thread.id.clone(),
            turn,
            window: crate::catalog::context_window_for(&thread.model),
            source: "agent",
            review: None,
            plan: false,
            live: Live::new(thread.usage),
        }
    }

    pub(super) fn live(&self) -> std::sync::MutexGuard<'_, Live> {
        self.live.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn send(&self, method: &str, mut params: Value) {
        params["threadId"] = json!(self.thread);
        params["turnId"] = json!(self.turn);
        self.state.notify(method, params);
    }

    fn started(&self, item: &Value) {
        self.send("item/started", json!({ "startedAtMs": unix_ms(), "item": item }));
    }

    pub(super) fn completed(&self, live: &mut Live, item: Value) {
        self.send("item/completed", json!({ "completedAtMs": unix_ms(), "item": item }));
        live.items.push(item);
    }

    /// Complete the reasoning or reply being written, with `text` when the engine gave the
    /// whole of it.
    pub(super) fn close(&self, live: &mut Live, text: Option<&str>) {
        let Some((reasoning, id, partial)) = live.open.take() else {
            return;
        };
        let text = text.map_or(partial, String::from);
        let item = if reasoning {
            json!({ "type": "reasoning", "id": id, "summary": [text], "content": [] })
        } else {
            json!({ "type": "agentMessage", "id": id, "text": text })
        };
        self.completed(live, item);
    }

    fn delta(&self, live: &mut Live, reasoning: bool, text: &str) {
        if live.open.as_ref().is_some_and(|open| open.0 != reasoning) {
            self.close(live, None);
        }
        let id = match &live.open {
            Some((_, id, _)) => id.clone(),
            None => {
                live.seq += 1;
                let id = format!("{}-{}", self.turn, live.seq);
                if reasoning {
                    self.started(&json!({ "type": "reasoning", "id": id, "summary": [], "content": [] }));
                    self.send("item/reasoning/summaryPartAdded", json!({ "itemId": id, "summaryIndex": 0 }));
                } else {
                    self.started(&json!({ "type": "agentMessage", "id": id, "text": "" }));
                }
                live.open = Some((reasoning, id.clone(), String::new()));
                id
            }
        };
        if let Some((_, _, so_far)) = &mut live.open {
            so_far.push_str(text);
        }
        if reasoning {
            self.send(
                "item/reasoning/summaryTextDelta",
                json!({ "itemId": id, "delta": text, "summaryIndex": 0 }),
            );
        } else {
            self.send("item/agentMessage/delta", json!({ "itemId": id, "delta": text }));
        }
    }

    fn command_item(&self, id: &str, command: &str, cwd: &str, status: &str) -> Value {
        json!({
            "type": "commandExecution",
            "id": id,
            "command": script(command),
            "commandActions": [],
            "cwd": cwd,
            "source": self.source,
            "status": status,
        })
    }

    pub(super) fn item_id(&self, call: &str) -> String {
        format!("{}-{call}", self.turn)
    }

    /// Start the command item for a call, once.
    pub(super) fn command(&self, call: &str, command: &str, cwd: &str) -> String {
        let id = self.item_id(call);
        let mut live = self.live();
        self.close(&mut live, None);
        if live.running.insert(id.clone()) {
            self.started(&self.command_item(&id, command, cwd, "inProgress"));
        }
        id
    }

    /// Complete a command item that never ran.
    pub(super) fn declined(&self, call: &str, command: &str, cwd: &str) {
        let id = self.item_id(call);
        let mut live = self.live();
        if live.running.remove(&id) {
            self.completed(&mut live, self.command_item(&id, command, cwd, "declined"));
        }
    }

    pub(super) fn event(&self, event: NativeTurnEvent) {
        match event {
            // The plan is taken out of the whole reply.
            NativeTurnEvent::Delta { reasoning: false, .. } if self.plan => {}
            NativeTurnEvent::Delta { reasoning, text } => self.delta(&mut self.live(), reasoning, &text),
            NativeTurnEvent::AssistantMessage { text, .. } => {
                let mut live = self.live();
                if live.open.as_ref().is_some_and(|open| open.0) {
                    self.close(&mut live, None);
                }
                let (said, plan) = if self.plan { proposal(&text) } else { (text.clone(), None) };
                if !said.is_empty() {
                    if live.open.is_none() {
                        self.delta(&mut live, false, &said);
                    }
                    self.close(&mut live, Some(&said));
                }
                if let Some(plan) = plan {
                    let id = self.item_id("plan");
                    self.started(&json!({ "type": "plan", "id": id, "text": "" }));
                    self.completed(&mut live, json!({ "type": "plan", "id": id, "text": plan }));
                }
            }
            NativeTurnEvent::ToolStarted { id, command, workdir } => {
                self.command(&id, &command, &workdir);
            }
            NativeTurnEvent::Output { id, delta } => {
                let id = self.item_id(&id);
                self.send("item/commandExecution/outputDelta", json!({ "itemId": id, "delta": delta }));
            }
            NativeTurnEvent::ToolCompleted { id, command, workdir, output, exit_code, timed_out, duration_ms } => {
                let id = self.item_id(&id);
                let status = if exit_code == 0 && !timed_out { "completed" } else { "failed" };
                let mut item = self.command_item(&id, &command, &workdir, status);
                item["aggregatedOutput"] = json!(output);
                item["exitCode"] = json!(exit_code);
                item["durationMs"] = json!(duration_ms);
                let mut live = self.live();
                live.running.remove(&id);
                self.completed(&mut live, item);
            }
            NativeTurnEvent::Spent { usage } => {
                let last = Tokens {
                    input: usage.input_tokens.unwrap_or(0),
                    cached: usage.cache_read_tokens.unwrap_or(0),
                    written: usage.cache_write_tokens.unwrap_or(0),
                    output: usage.output_tokens.unwrap_or(0),
                };
                let mut live = self.live();
                live.total.input += last.input;
                live.total.cached += last.cached;
                live.total.written += last.written;
                live.total.output += last.output;
                let total = live.total.wire();
                self.send(
                    "thread/tokenUsage/updated",
                    json!({ "tokenUsage": { "total": total, "last": last.wire(), "modelContextWindow": self.window } }),
                );
            }
            NativeTurnEvent::Retry { attempt, message } => {
                // What the failed attempt wrote stays as it is; the next one starts afresh.
                self.close(&mut self.live(), None);
                if attempt == 1 {
                    self.send("error", json!({ "error": { "message": message }, "willRetry": true }));
                }
            }
            // A failure ends the turn, which carries its text.
            NativeTurnEvent::Error { .. }
            | NativeTurnEvent::ThreadStarted { .. }
            | NativeTurnEvent::TurnStarted { .. }
            | NativeTurnEvent::TurnCompleted { .. } => {}
        }
    }
}
