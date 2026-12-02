//! Converts an omp session. omp, a fork of pi, writes pi's tree of entries
//! with its own entry types and a title line ahead of the session header,
//! which pi can't load. The conversation is the branch ending at the last
//! entry, from its latest compaction on, as omp builds it for the model.

use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::{ModelSelection, Origin, Part, Session, Turn, emit, notes};

const OMP: Origin = Origin {
    provider: "omp",
    model: "omp",
};

/// Converts the omp session read from `reader`. `cwd` becomes the pi
/// session's working directory and shortens paths in tool notes.
pub fn convert(reader: impl BufRead, cwd: &Path, model: &ModelSelection) -> Result<Session> {
    let entries = parse(reader)?;
    let turns = turns(&branch(&entries), cwd);
    Ok(emit(&turns, &OMP, cwd, model))
}

/// The session's tree entries, in file order. Lines that don't parse are
/// skipped, since the session may be mid-write.
fn parse(reader: impl BufRead) -> Result<Vec<Value>> {
    let mut entries = Vec::new();
    for line in reader.split(b'\n') {
        let line = line.context("reading the session")?;
        let Ok(entry) = serde_json::from_slice::<Value>(&line) else {
            continue;
        };
        if entry["id"].is_string() && entry["type"] != "session" {
            entries.push(entry);
        }
    }
    Ok(entries)
}

/// The entries from the root to the active leaf, following `parentId`. The
/// leaf is the last entry, unless that entry names another as the active
/// leaf: omp records usage of a side request (a title, a job caption) under
/// the entry that started it, off the branch the user is on, with
/// `activeLeafId` keeping that branch.
fn branch(entries: &[Value]) -> Vec<&Value> {
    let by_id: HashMap<&str, &Value> = entries
        .iter()
        .filter_map(|entry| Some((entry["id"].as_str()?, entry)))
        .collect();
    let mut branch = Vec::new();
    let mut next = entries.last().map(|last| {
        last["activeLeafId"]
            .as_str()
            .and_then(|id| by_id.get(id).copied())
            .unwrap_or(last)
    });
    // Bounded, so a parent cycle in a damaged file can't loop forever.
    while let Some(entry) = next
        && branch.len() < entries.len()
    {
        branch.push(entry);
        next = entry["parentId"]
            .as_str()
            .and_then(|id| by_id.get(id).copied());
    }
    branch.reverse();
    branch
}

/// The branch's conversation. It starts after the latest `/clear`
/// (`reset_boundary`); after a later compaction, its summary stands in for
/// the entries before the first one it kept, which never reach back past
/// that `/clear`.
fn turns<'a>(branch: &[&'a Value], cwd: &Path) -> Vec<Turn<'a>> {
    let mut turns = Vec::new();
    let reset = branch
        .iter()
        .rposition(|entry| entry["type"] == "reset_boundary")
        .map_or(0, |at| at + 1);
    let branch = &branch[reset..];
    let compaction = branch
        .iter()
        .rposition(|entry| entry["type"] == "compaction");
    let kept: Vec<&Value> = match compaction {
        Some(at) => {
            let compaction = branch[at];
            if let Some(summary) = text(&compaction["summary"]) {
                turns.push(Turn::User {
                    text: format!(
                        "The conversation history before this point was compacted into the \
                         following summary:\n\n<summary>\n{summary}\n</summary>"
                    ),
                    at: compaction["timestamp"].as_str(),
                });
            }
            let first_kept = compaction["firstKeptEntryId"].as_str();
            let before = &branch[..at];
            // A first kept entry before the `/clear` keeps everything after it.
            let from = match first_kept {
                Some(id) => before
                    .iter()
                    .position(|entry| entry["id"].as_str() == Some(id))
                    .unwrap_or(if reset > 0 { 0 } else { before.len() }),
                None => before.len(),
            };
            before[from..]
                .iter()
                .chain(&branch[at + 1..])
                .copied()
                .collect()
        }
        None => branch.to_vec(),
    };

    let mut tool_slots: HashMap<&str, (usize, usize)> = HashMap::new();
    for entry in kept {
        let at = entry["timestamp"].as_str();
        match entry["type"].as_str() {
            Some("message") => {
                message(&entry["message"], at, cwd, &mut turns, &mut tool_slots);
            }
            Some("branch_summary") => {
                if let Some(summary) = text(&entry["summary"]) {
                    turns.push(Turn::User {
                        text: format!(
                            "The following is a summary of a branch that this conversation \
                             came back from:\n\n<summary>\n{summary}\n</summary>"
                        ),
                        at,
                    });
                }
            }
            // A `/skill:<name> <args>` the user ran: the request as typed,
            // not the skill body omp expanded it into.
            Some("custom_message")
                if entry["customType"] == "skill-prompt" && entry["attribution"] == "user" =>
            {
                let details = &entry["details"];
                if let Some(name) = text(&details["name"]) {
                    let text = match text(&details["args"]) {
                        Some(args) => format!("/skill:{name} {}", args.trim()),
                        None => format!("/skill:{name}"),
                    };
                    turns.push(Turn::User { text, at });
                }
            }
            // Model and setting changes, and what omp and its extensions
            // otherwise record or inject (`custom`, `custom_message`), aren't
            // the user's conversation.
            _ => {}
        }
    }
    turns
}

fn message<'a>(
    message: &'a Value,
    at: Option<&'a str>,
    cwd: &Path,
    turns: &mut Vec<Turn<'a>>,
    tool_slots: &mut HashMap<&'a str, (usize, usize)>,
) {
    match message["role"].as_str() {
        // omp's own prompts, such as a nudge to continue after an
        // interruption, rather than the user's.
        Some("user") if message["synthetic"] == true => {}
        Some("user") => {
            let text = match &message["content"] {
                Value::String(text) => text.clone(),
                Value::Array(blocks) => blocks
                    .iter()
                    .filter_map(|block| match block["type"].as_str() {
                        Some("text") => block["text"].as_str().map(str::to_owned),
                        Some("image") => Some("[image]".to_owned()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n"),
                _ => String::new(),
            };
            if !text.trim().is_empty() {
                turns.push(Turn::User { text, at });
            }
        }
        Some("assistant") => {
            let mut parts = Vec::new();
            for block in message["content"].as_array().into_iter().flatten() {
                match block["type"].as_str() {
                    Some("text") => {
                        if let Some(text) = text(&block["text"]) {
                            parts.push(Part::Text(text.to_owned()));
                        }
                    }
                    Some("toolCall") => {
                        if let Some(id) = block["id"].as_str() {
                            tool_slots.insert(id, (turns.len(), parts.len()));
                        }
                        parts.push(Part::Tool {
                            call: notes::omp_call(block, cwd),
                            result: None,
                        });
                    }
                    _ => {}
                }
            }
            turns.push(Turn::Assistant {
                parts,
                at,
                model: message["model"].as_str(),
            });
        }
        Some("toolResult") => {
            let slot = message["toolCallId"]
                .as_str()
                .and_then(|id| tool_slots.get(id));
            if let Some(&(turn, part)) = slot
                && let Turn::Assistant { parts, .. } = &mut turns[turn]
                && let Part::Tool { result, .. } = &mut parts[part]
            {
                *result = notes::result(&message["content"], message["isError"] == true);
            }
        }
        // A command the user ran with `!`, unless they kept it out of the
        // conversation with `!!`.
        Some("bashExecution") if message["excludeFromContext"] != true => {
            if let Some(command) = text(&message["command"]) {
                let ran = notes::ran(command);
                let failed = message["exitCode"].as_i64().is_some_and(|code| code != 0);
                let text = match notes::result(&message["output"], failed) {
                    Some(output) => format!("[I {ran} → {output}]"),
                    None => format!("[I {ran}]"),
                };
                turns.push(Turn::User { text, at });
            }
        }
        Some("fileMention") => {
            let files: Vec<String> = message["files"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|file| file["path"].as_str())
                .map(|path| notes::relative(path, cwd))
                .collect();
            if !files.is_empty() {
                turns.push(Turn::User {
                    text: format!("[I attached {}]", files.join(", ")),
                    at,
                });
            }
        }
        // `developer` messages are omp's system notices.
        _ => {}
    }
}

/// A string value with something other than whitespace in it.
fn text(value: &Value) -> Option<&str> {
    value.as_str().filter(|text| !text.trim().is_empty())
}
