//! Compact text notes standing in for Claude Code and omp tool calls and
//! their results.

use std::path::Path;

use serde_json::Value;

const CALL_CHARS: usize = 160;
const RESULT_CHARS: usize = 240;

/// `[ran: git status]`-style description of a `tool_use` block, without the
/// brackets.
pub(crate) fn call(block: &Value, cwd: &Path) -> String {
    let name = block["name"].as_str().unwrap_or("tool");
    let input = &block["input"];
    let field = |key: &str| input[key].as_str().map(|s| s.trim());
    let path = |key: &str| field(key).map(|p| relative(p, cwd));
    let described = match name {
        "Bash" => field("command").map(|c| format!("ran: {}", first_line(c))),
        "Read" => path("file_path").map(|p| format!("read {p}")),
        "Edit" | "MultiEdit" => path("file_path").map(|p| format!("edited {p}")),
        "Write" => path("file_path").map(|p| format!("wrote {p}")),
        "NotebookEdit" => path("notebook_path").map(|p| format!("edited {p}")),
        "Grep" => field("pattern").map(|p| format!("grep {p}")),
        "Glob" => field("pattern").map(|p| format!("glob {p}")),
        "Task" | "Agent" => field("description").map(|d| format!("subagent: {d}")),
        "WebFetch" => field("url").map(|u| format!("fetched {u}")),
        "WebSearch" => field("query").map(|q| format!("searched: {q}")),
        _ => None,
    };
    let described = described.unwrap_or_else(|| fallback(name, input));
    truncate(&collapse(&described), CALL_CHARS)
}

/// `[ran: git status]`-style description of an omp `toolCall` block, without
/// the brackets. Calls the note doesn't describe fall back to the intent omp
/// asks the model to give with each call, then to the raw arguments.
pub(crate) fn omp_call(block: &Value, cwd: &Path) -> String {
    let name = block["name"].as_str().unwrap_or("tool");
    let args = &block["arguments"];
    let field = |key: &str| args[key].as_str().map(str::trim).filter(|s| !s.is_empty());
    let path = |key: &str| field(key).map(|p| relative(p, cwd));
    let described = match name {
        "bash" => field("command").map(|c| format!("ran: {}", first_line(c))),
        "read" => path("path").map(|p| format!("read {p}")),
        "write" => path("path").map(|p| format!("wrote {p}")),
        "edit" => field("input")
            .map(|input| edited_files(input, cwd))
            .filter(|files| !files.is_empty())
            .map(|files| format!("edited {}", files.join(", "))),
        "grep" => field("pattern").map(|p| format!("grep {p}")),
        "glob" => field("path").map(|p| format!("glob {p}")),
        "web_search" => field("query").map(|q| format!("searched: {q}")),
        _ => None,
    };
    let described = described
        .or_else(|| field("i").map(|intent| format!("{name}: {intent}")))
        .unwrap_or_else(|| fallback(name, args));
    truncate(&collapse(&described), CALL_CHARS)
}

/// The files an omp `edit` call names in its `[PATH#TAG]` section headers.
fn edited_files(input: &str, cwd: &Path) -> Vec<String> {
    let mut files: Vec<String> = Vec::new();
    for line in input.lines() {
        let file = line
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .and_then(|header| header.rsplit_once('#'))
            .map(|(file, _tag)| relative(file, cwd));
        if let Some(file) = file
            && !files.contains(&file)
        {
            files.push(file);
        }
    }
    files
}

fn fallback(name: &str, input: &Value) -> String {
    match input {
        Value::Object(map) if map.is_empty() => format!("used {name}"),
        Value::Null => format!("used {name}"),
        _ => format!("{name}: {input}"),
    }
}

/// A short excerpt of a tool result's `content`, prefixed `error:` for
/// failed calls. `None` when the result has no text.
pub(crate) fn result(content: &Value, error: bool) -> Option<String> {
    let text = match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| match part["type"].as_str() {
                Some("text") => part["text"].as_str().map(str::to_owned),
                Some("image") => Some("[image]".to_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    };
    let text = collapse(&text);
    match (text.is_empty(), error) {
        (true, false) => None,
        (true, true) => Some("error".to_owned()),
        (false, false) => Some(truncate(&text, RESULT_CHARS)),
        (false, true) => Some(format!("error: {}", truncate(&text, RESULT_CHARS))),
    }
}

/// `ran: git status`, for a shell command.
pub(crate) fn ran(command: &str) -> String {
    truncate(
        &collapse(&format!("ran: {}", first_line(command))),
        CALL_CHARS,
    )
}

/// Paths under the session's cwd are shown relative to it.
pub(crate) fn relative(path: &str, cwd: &Path) -> String {
    match Path::new(path).strip_prefix(cwd) {
        Ok(rest) if !rest.as_os_str().is_empty() => rest.display().to_string(),
        _ => path.to_owned(),
    }
}

fn first_line(text: &str) -> String {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let first = lines.next().unwrap_or_default().trim();
    if lines.next().is_some() {
        format!("{first} …")
    } else {
        first.to_owned()
    }
}

fn collapse(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Cuts on a character boundary and marks the cut.
pub(crate) fn truncate(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((cut, _)) => format!("{}…", text[..cut].trim_end()),
        None => text.to_owned(),
    }
}
