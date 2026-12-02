use std::path::Path;

use claude_convert::{Model, ModelSelection, Session, convert, convert_omp, empty};
use serde_json::Value;

const COMPACTED: &[u8] = include_bytes!("fixtures/compacted.jsonl");

fn entries(session: &Session) -> Vec<Value> {
    session
        .jsonl
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn messages(entries: &[Value]) -> Vec<(&str, &str)> {
    entries
        .iter()
        .filter(|e| e["type"] == "message")
        .map(|e| {
            let message = &e["message"];
            let content = message["content"].as_array().unwrap();
            assert_eq!(content.len(), 1, "{message}");
            assert_eq!(content[0]["type"], "text");
            (
                message["role"].as_str().unwrap(),
                content[0]["text"].as_str().unwrap(),
            )
        })
        .collect()
}

fn sonnet() -> ModelSelection {
    ModelSelection {
        model: Some(Model {
            provider: "anthropic".into(),
            id: "claude-sonnet-5-5".into(),
        }),
        thinking_level: Some("high".into()),
    }
}

#[test]
fn keeps_the_resumed_conversation_after_the_latest_compaction() {
    let session = convert(COMPACTED, Path::new("/repo"), &sonnet()).unwrap();
    let entries = entries(&session);
    let long = format!("{}…", "Ä".repeat(240));
    assert_eq!(
        messages(&entries),
        [
            ("user", "SUMMARY-2: the release codename is BLUEBIRD."),
            ("assistant", "[ran: cargo test → test result: ok]"),
            ("user", "Which files changed?\n\n[image]"),
            (
                "assistant",
                format!(
                    "Let me check.\n\n[read src/lib.rs → {long}]\n\n\
                     [ran: git status … → error: fatal: not a git repository]"
                )
                .as_str()
            ),
            ("user", "Thanks, summarize."),
            ("assistant", "Done: lib.rs changed."),
        ]
    );
    // Pre-compaction lines, the abandoned branch, sidechains, meta lines,
    // thinking and Claude Code's synthetic messages are all gone.
    for dropped in [
        "OLD-",
        "SUMMARY-1",
        "ABANDONED",
        "SIDECHAIN",
        "Base directory",
        "THINKING",
        "SYNTHETIC",
    ] {
        assert!(!session.jsonl.contains(dropped), "{dropped} kept");
    }
    assert!(!session.jsonl.contains("toolResult"));
}

#[test]
fn writes_a_v3_session_chained_by_parent_id() {
    let session = convert(COMPACTED, Path::new("/repo"), &sonnet()).unwrap();
    let entries = entries(&session);

    let header = &entries[0];
    assert_eq!(header["type"], "session");
    assert_eq!(header["version"], 3);
    assert_eq!(header["id"], session.id.as_str());
    assert_eq!(header["cwd"], "/repo");

    let mut parent = Value::Null;
    for entry in &entries[1..] {
        assert_eq!(entry["parentId"], parent, "{entry}");
        assert!(entry["timestamp"].is_string());
        parent = entry["id"].clone();
    }

    let user = &entries[1]["message"];
    assert_eq!(user["timestamp"], 1_794_132_660_000_i64);
    let assistant = &entries[2]["message"];
    assert_eq!(assistant["api"], "anthropic-messages");
    assert_eq!(assistant["provider"], "claude-code");
    assert_eq!(assistant["model"], "claude-opus-5-5");
    assert_eq!(assistant["stopReason"], "stop");
    assert_eq!(
        assistant["usage"],
        serde_json::json!({
            "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0,
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0 },
        })
    );
    assert!(assistant["timestamp"].is_i64());

    let tail = &entries[entries.len() - 2..];
    assert_eq!(tail[0]["type"], "model_change");
    assert_eq!(tail[0]["provider"], "anthropic");
    assert_eq!(tail[0]["modelId"], "claude-sonnet-5-5");
    assert_eq!(tail[1]["type"], "thinking_level_change");
    assert_eq!(tail[1]["thinkingLevel"], "high");
}

#[test]
fn empty_session_is_a_header_and_the_model() {
    let types = |session: &Session| -> Vec<String> {
        entries(session)
            .iter()
            .map(|e| e["type"].as_str().unwrap().to_owned())
            .collect()
    };
    let session = empty(Path::new("/home"), &sonnet());
    let all = entries(&session);
    assert_eq!(all[0]["version"], 3);
    assert_eq!(all[0]["cwd"], "/home");
    assert_eq!(
        types(&session),
        ["session", "model_change", "thinking_level_change"]
    );
    assert_eq!(
        types(&empty(Path::new("/home"), &ModelSelection::default())),
        ["session"]
    );
}

#[test]
fn no_known_model_leaves_the_choice_to_pi() {
    let session = convert(COMPACTED, Path::new("/repo"), &ModelSelection::default()).unwrap();
    let last = entries(&session).pop().unwrap();
    assert_eq!(last["type"], "message");
}

#[test]
fn profile_default_reads_settings() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("settings.json"),
        r#"{"defaultProvider":"openai","defaultModel":"gpt-6","defaultThinkingLevel":"low"}"#,
    )
    .unwrap();
    assert_eq!(
        ModelSelection::profile_default(dir.path()).unwrap(),
        ModelSelection {
            model: Some(Model {
                provider: "openai".into(),
                id: "gpt-6".into()
            }),
            thinking_level: Some("low".into()),
        }
    );
}

#[test]
fn without_compaction_keeps_the_whole_chain() {
    let transcript = concat!(
        r#"{"type":"user","uuid":"1","parentUuid":null,"sessionId":"s","message":{"role":"user","content":"Hi"}}"#,
        "\n",
        r#"{"type":"assistant","uuid":"2","parentUuid":"1","sessionId":"s","message":{"id":"m","model":"claude-opus-5-5","content":[{"type":"tool_use","id":"t","name":"Mcp__x","input":{"q":"a"}}]}}"#,
        "\n",
        r#"{"type":"user","uuid":"3","parentUuid":"2","sessionId":"s","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[]}]}}"#,
        "\n",
    );
    let session = convert(transcript.as_bytes(), Path::new("/repo"), &sonnet()).unwrap();
    assert_eq!(
        messages(&entries(&session)),
        [("user", "Hi"), ("assistant", r#"[Mcp__x: {"q":"a"}]"#)]
    );
}

#[test]
fn refuses_a_compaction_still_being_written() {
    let mut transcript = COMPACTED.to_vec();
    transcript.extend_from_slice(
        b"\n{\"type\":\"system\",\"subtype\":\"compact_boundary\",\"uuid\":\"b3\",\"parentUuid\":null,\"sessionId\":\"s1\"}\n",
    );
    let err = convert(&transcript[..], Path::new("/repo"), &sonnet()).unwrap_err();
    assert!(err.to_string().contains("being compacted"), "{err}");
}

#[test]
fn refuses_a_transcript_without_messages() {
    let transcript = br#"{"type":"permission-mode","sessionId":"s"}"#;
    assert!(convert(&transcript[..], Path::new("/repo"), &sonnet()).is_err());
}

#[test]
fn writes_under_a_pi_style_name_without_overwriting() {
    let dir = tempfile::tempdir().unwrap();
    let session = convert(COMPACTED, Path::new("/repo"), &sonnet()).unwrap();
    let path = session.write_into(dir.path()).unwrap();
    let name = path.file_name().unwrap().to_str().unwrap();
    assert!(name.ends_with(&format!("_{}.jsonl", session.id)), "{name}");
    assert!(!name.contains(':') && !name[..name.len() - 6].contains('.'));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), session.jsonl);
    assert!(session.write_into(dir.path()).is_err());
}

const OMP: &[u8] = include_bytes!("fixtures/omp.jsonl");

#[test]
fn converts_the_omp_branch_after_its_latest_compaction() {
    let session = convert_omp(OMP, Path::new("/repo"), &sonnet()).unwrap();
    let entries = entries(&session);
    assert_eq!(
        messages(&entries),
        [
            (
                "user",
                "The conversation history before this point was compacted into the following \
                 summary:\n\n<summary>\nSUMMARY: the codename is BLUEBIRD.\n</summary>"
            ),
            ("user", "Kept question"),
            (
                "assistant",
                "Looking.\n\n[ran: cargo test … → test result: ok]\n\n\
                 [edited src/lib.rs → error: stale tag]"
            ),
            // The user's skill request, not the body omp expanded it into.
            ("user", "/skill:xteams Post the PTAL"),
            ("user", "[I ran: ls -la → README.md]"),
            ("user", "[I attached src/lib.rs]"),
            (
                "user",
                "The following is a summary of a branch that this conversation came back \
                 from:\n\n<summary>\nTried another approach.\n</summary>"
            ),
            ("user", "Which files?\n\n[image]"),
            ("assistant", "[todo: Planning work → ok]\n\nDone."),
        ]
    );
    // Entries before the first kept one, the abandoned branch, omp's own
    // notices and injected messages, expanded skill bodies, excluded
    // commands, file contents and thinking are all gone.
    for dropped in [
        "OLD-",
        "ABANDONED",
        "DEVNOTICE",
        "SYNTHETIC",
        "INJECTED",
        "ADVISOR",
        "CUSTOMDATA",
        "EXCLUDED",
        "FILECONTENT",
        "THINKING",
    ] {
        assert!(!session.jsonl.contains(dropped), "{dropped} kept");
    }

    let assistants: Vec<&Value> = entries
        .iter()
        .filter(|e| e["message"]["role"] == "assistant")
        .map(|e| &e["message"])
        .collect();
    assert_eq!(assistants[0]["provider"], "omp");
    assert_eq!(assistants[0]["model"], "omp");
    assert_eq!(assistants[1]["model"], "claude-x");
    assert_eq!(entries[0]["cwd"], "/repo");
    assert_eq!(entries[entries.len() - 2]["modelId"], "claude-sonnet-5-5");
}

#[test]
fn keeps_the_active_omp_branch_after_off_branch_usage() {
    let expected = convert_omp(OMP, Path::new("/repo"), &sonnet()).unwrap();
    // Usage of a side request started at an old entry, written last.
    let mut session = OMP.to_vec();
    session.extend_from_slice(
        br#"{"type":"model_usage","id":"mu","parentId":"u1","timestamp":"2026-12-01T10:00:21.000Z","purpose":"title-fork","activeLeafId":"r4"}"#,
    );
    session.push(b'\n');
    let converted = convert_omp(&session[..], Path::new("/repo"), &sonnet()).unwrap();
    assert_eq!(
        messages(&entries(&converted)),
        messages(&entries(&expected))
    );
}
