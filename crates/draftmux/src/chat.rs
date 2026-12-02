//! The chat column for drafts: [`draftmux_chat_ui::Chat`] on the selected
//! draft's conversation with its agent, which is started from the draft's
//! descriptor (pi or Claude Code). The chat reports to its owner through
//! [`ChatEvent`]: the owner saves the draft before a prompt, reloads it
//! after the agent writes it, and locks the editor while the agent runs.
//!
//! A non-empty selection in the draft editor is attached to the next
//! message: a chip in the composer's footer counts the quotes and lists
//! them, and sending puts them in the prompt ([`quote`]). It stays attached
//! while the composer has focus, since the editor keeps its selection when
//! it loses focus. Sending or the quote's × detaches it, and selecting
//! something else attaches that.
//!
//! With several selections in the editor (see
//! [`Editor::extra_selections`]), they all attach, one quote each in the
//! same stack. Each quote's × drops that selection and Clear drops them
//! all; sending sends them together and drops them.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::OsString;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use draftmux_agent::quote::{self, Quote};
use draftmux_agent::transcript::Item;
use draftmux_agent::{Agent, Content, Event, Events, content_text};
use draftmux_chat_ui::profiles::ProfileCatalog;
use draftmux_chat_ui::{
    COMPOSER_RADIUS, Chat, ChatHost, StartedAgent, SwitchOffer, chat_model, close_button,
    quote_label,
};
use draftmux_claude_rpc::{ClaudeAgent, DraftContext, DraftSession, Record};
use draftmux_pi_rpc::{DraftExtension, LaunchSpec, PiAgent};
use draftmux_storage::{Backend, ClaudeSession, Draft, PiSession, SourceKind, Store};
use draftmux_ui::assets::QUOTE_ICON;
use draftmux_ui::shadow;
use draftmux_ui::theme::{self, Palette};
use editor::{Editor, EditorEvent};
use futures::StreamExt;
use gpui::{
    Anchor, AnyElement, App, AppContext as _, Context, Entity, EventEmitter, FocusHandle,
    Focusable, FontWeight, HighlightStyle, SharedString, StyledText, Task, WeakEntity, Window,
    anchored, deferred, div, point, prelude::*, px, svg,
};
use shell_env::ShellEnv;

pub use draftmux_chat_ui::{CompactSession, init};

/// What compacting the conversation keeps, beyond each agent's own summary.
/// The draft itself is sent again after compaction, so the summary needn't
/// hold it.
const COMPACT_INSTRUCTIONS: &str = "This conversation is now about writing one message in \
Draftmux. Keep what that message needs: where it goes and who reads it, what it is for, the \
facts and decisions its content relies on, the user's stated preferences on tone and wording, \
and wordings the user rejected. Leave out tool output, file contents and the draft's text, \
which is sent again.";

/// How long an idle agent process is kept.
const IDLE_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// How long pi gets to answer a request. pi answers a prompt only after
/// compacting and running input hooks or an extension command.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(2 * 60);
/// What a Claude draft's agent asks the app to keep in the draft's
/// descriptor.
type Records = futures::channel::mpsc::UnboundedReceiver<Record>;

/// How long `claude --version` gets to answer.
const VERSION_TIMEOUT: Duration = Duration::from_secs(15);
/// A Claude draft's process: how long claude gets to answer a control
/// request, and the longest line it may print.
const CLAUDE_CONFIG: draftmux_claude_rpc::Config = draftmux_claude_rpc::Config {
    idle_timeout: IDLE_TIMEOUT,
    request_timeout: REQUEST_TIMEOUT,
    max_record: 16 << 20,
};
/// How long the draft's selection must stay put before the composer's
/// quotes show it, so dragging a selection doesn't flicker them.
const QUOTES_SETTLE: Duration = Duration::from_millis(250);

pub enum ChatEvent {
    /// The user sent `text`, the prompt with any attached selection. Save
    /// the draft, then pass both to [`DraftChat::prompt`].
    Send(String),
    /// The agent wrote draft `id`, selected or not; `text` is its new text.
    DraftWritten { id: String, text: String },
    /// Draft `id`'s agent is `running` a turn or not: reported whenever its
    /// transcript changes, and when `id` is selected.
    Running { id: String, running: bool },
    /// Draft `id` is selected, its first draft is pending, and its agent is
    /// ready: send `text` like [`ChatEvent::Send`] unless the draft already
    /// has text. Reported each time the draft is shown until the first draft
    /// is no longer pending.
    FirstDraft { id: String, text: String },
    /// Draft `id`'s agent accepted a prompt; a rejected or failed one isn't
    /// reported.
    Accepted { id: String },
    /// Draft `id`'s Claude agent reported something its descriptor must
    /// keep. Record it in the draft's `meta.json`.
    Recorded { id: String, record: Record },
    /// The user asked to move draft `id`, which continues no session, to a
    /// new session on the other agent. Record it, then pass the draft to
    /// [`DraftChat::restart`].
    SwitchAgent { id: String },
}

impl EventEmitter<ChatEvent> for DraftChat {}

/// The user's own message in a prompt sent with [`ChatEvent::Send`],
/// without the selection attached to it.
pub fn message(prompt: &str) -> &str {
    quote::parse(prompt).1
}

/// The drafts whose conversations the chat holds, by id, as last shown.
type Drafts = Rc<RefCell<HashMap<String, Draft>>>;

pub struct DraftChat {
    chat: Entity<Chat>,
    drafts: Drafts,
    quotes: Entity<Quotes>,
    _subscriptions: Vec<gpui::Subscription>,
}

impl DraftChat {
    pub fn new(draft_editor: Entity<Editor>, cx: &mut Context<Self>) -> Self {
        let drafts = Drafts::default();
        let quotes = cx.new(|cx| Quotes::new(draft_editor.clone(), cx));
        let host = DraftHost {
            drafts: drafts.clone(),
            quotes: quotes.clone(),
            draft_editor,
            owner: cx.weak_entity(),
        };
        let chat = cx.new(|cx| Chat::new(Rc::new(host), cx));
        let subscriptions = vec![
            cx.subscribe(&chat, |this, _, event, cx| this.chat_event(event, cx)),
            // The composer's placeholder and footer show the quotes.
            cx.observe(&quotes, |this, _, cx| {
                this.chat.update(cx, |_, cx| cx.notify());
            }),
        ];
        Self {
            chat,
            drafts,
            quotes,
            _subscriptions: subscriptions,
        }
    }

    fn chat_event(&mut self, event: &draftmux_chat_ui::ChatEvent, cx: &mut Context<Self>) {
        use draftmux_chat_ui::ChatEvent as Chat;
        let event = match event {
            Chat::Send { content, .. } => ChatEvent::Send(content_text(content)),
            Chat::FilesChanged { id, written } => match written {
                Some(text) => ChatEvent::DraftWritten {
                    id: id.clone(),
                    text: text.clone(),
                },
                None => return,
            },
            Chat::Running { id, running } => ChatEvent::Running {
                id: id.clone(),
                running: *running,
            },
            Chat::Ready { id } => {
                let drafts = self.drafts.borrow();
                let Some(draft) = drafts
                    .get(id)
                    .filter(|draft| draft.meta.first_draft_pending)
                else {
                    return;
                };
                ChatEvent::FirstDraft {
                    id: id.clone(),
                    text: first_draft_prompt(draft.meta.note.as_deref()),
                }
            }
            Chat::Accepted { id } => ChatEvent::Accepted { id: id.clone() },
            Chat::SwitchAgent { id } => ChatEvent::SwitchAgent { id: id.clone() },
        };
        cx.emit(event);
    }

    /// Shows `draft`'s conversation and starts its agent; `None` shows
    /// nothing.
    pub fn set_draft(&mut self, draft: Option<&Draft>, cx: &mut Context<Self>) {
        let id = draft.map(|draft| draft.id.as_str());
        if id == self.chat.read(cx).current() {
            return;
        }
        if let Some(draft) = draft {
            self.drafts
                .borrow_mut()
                .insert(draft.id.clone(), draft.clone());
        }
        self.chat.update(cx, |chat, cx| chat.set_session(id, cx));
    }

    /// Drops `draft`'s conversation and agent, and starts its agent again
    /// from its descriptor, such as after it moved to another agent. The
    /// composer keeps its text.
    pub fn restart(&mut self, draft: &Draft, cx: &mut Context<Self>) {
        self.drafts
            .borrow_mut()
            .insert(draft.id.clone(), draft.clone());
        self.chat.update(cx, |chat, cx| chat.restart(&draft.id, cx));
    }

    /// Drops draft `id`'s conversation and stops its agent, as the draft is
    /// deleted. The shown draft is left alone.
    pub fn forget(&mut self, id: &str, cx: &mut Context<Self>) {
        self.chat.update(cx, |chat, _| {
            if chat.current() != Some(id) {
                self.drafts.borrow_mut().remove(id);
            }
            chat.forget(id);
        });
    }

    /// Replaces the selected draft's earlier messages with a summary, unless
    /// its agent is busy or isn't running.
    pub fn compact(&mut self, cx: &mut Context<Self>) {
        self.chat.update(cx, |chat, cx| chat.compact(cx));
    }

    /// Puts `text` in the composer for the user to send, unless they have
    /// started a message there.
    pub fn offer(&mut self, text: &str, cx: &mut Context<Self>) {
        self.chat.update(cx, |chat, cx| chat.offer(text, cx));
    }

    /// Sends `text` to the selected draft's agent. `saved` is the draft
    /// text as saved for the agent, or why saving failed.
    pub fn prompt(&mut self, text: String, saved: Result<String, String>, cx: &mut Context<Self>) {
        let saved = saved.map_err(|err| format!("Couldn't save the draft before sending: {err}"));
        self.chat
            .update(cx, |chat, cx| chat.prompt(Content::text(text), saved, cx));
    }

    /// Sends `text` about the draft editor's selections, all of them even
    /// when the composer has the only one detached: the selection popover's
    /// comment field. Returns whether it was sent.
    pub fn comment(&mut self, text: &str, cx: &mut Context<Self>) -> bool {
        let text = text.trim();
        if text.is_empty() || !self.chat.read(cx).can_send() {
            return false;
        }
        let prompt = self.quotes.update(cx, |quotes, cx| {
            let editor = quotes.draft_editor.read(cx);
            let all = editor
                .selected_ranges()
                .into_iter()
                .filter_map(|range| Quote::new(editor.text(), range))
                .collect();
            quotes.take(text, all, cx)
        });
        cx.emit(ChatEvent::Send(prompt));
        true
    }
}

impl Focusable for DraftChat {
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        self.chat.focus_handle(cx)
    }
}

impl Render for DraftChat {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        self.chat.clone()
    }
}

/// The draft editor's selections as the composer attaches them.
struct Quotes {
    /// The draft editor, whose selection is attached to the next message.
    draft_editor: Entity<Editor>,
    /// The selection the user detached; the selection follows text edits,
    /// so this does too.
    detached: Option<Range<usize>>,
    /// The draft selections the composer's quote stack shows, which follow
    /// the editor's once they settle.
    shown: Vec<Range<usize>>,
    settle_shown: Task<()>,
    /// The attached selections' quotes are listed above their chip.
    quotes_listed: Cell<bool>,
}

impl Quotes {
    fn new(draft_editor: Entity<Editor>, cx: &mut Context<Self>) -> Self {
        cx.subscribe(&draft_editor, |this, editor, event, cx| {
            match event {
                EditorEvent::Edited => {
                    let editor = editor.read(cx);
                    if this.detached.is_some() {
                        this.detached = Some(editor.selected_range());
                    }
                    this.shown = editor.selected_ranges();
                    this.settle_shown = Task::ready(());
                }
                EditorEvent::SelectionChanged(_) | EditorEvent::ExtraSelectionsChanged => {
                    if let EditorEvent::SelectionChanged(range) = event
                        && this.detached.as_ref() != Some(range)
                    {
                        this.detached = None;
                    }
                    this.settle_shown = cx.spawn(async move |this, cx| {
                        cx.background_executor().timer(QUOTES_SETTLE).await;
                        this.update(cx, |this, cx| {
                            this.shown = this.draft_editor.read(cx).selected_ranges();
                            cx.notify();
                        })
                        .ok();
                    });
                }
                EditorEvent::GhostAccepted(_)
                | EditorEvent::GhostDismissed
                | EditorEvent::TrackedClicked(_) => return,
            }
            cx.notify();
        })
        .detach();
        Self {
            draft_editor,
            detached: None,
            shown: Vec::new(),
            settle_shown: Task::ready(()),
            quotes_listed: Cell::new(false),
        }
    }

    /// The draft editor's selections, unless the user detached the only one.
    fn attached(&self, cx: &App) -> Vec<Quote> {
        self.quotes(&self.draft_editor.read(cx).selected_ranges(), cx)
    }

    /// `ranges` of the draft, unless the user detached the only one.
    fn quotes(&self, ranges: &[Range<usize>], cx: &App) -> Vec<Quote> {
        if let [range] = ranges
            && self.detached.as_ref() == Some(range)
        {
            return Vec::new();
        }
        let text = self.draft_editor.read(cx).text();
        ranges
            .iter()
            .filter_map(|range| Quote::new(text, range.clone()))
            .collect()
    }

    fn detach(&mut self, cx: &mut Context<Self>) {
        let ranges = self.draft_editor.read(cx).selected_ranges();
        self.detached = ranges.first().cloned();
        self.shown = ranges;
        self.settle_shown = Task::ready(());
        cx.notify();
    }

    /// Drops the selections in `ranges` from the draft editor, which drops
    /// their quotes.
    fn drop_selections(&mut self, ranges: &[Range<usize>], cx: &mut Context<Self>) {
        self.draft_editor.update(cx, |editor, cx| {
            let extra = editor
                .extra_selections()
                .iter()
                .filter(|range| !ranges.contains(range))
                .cloned()
                .collect();
            editor.set_extra_selections(extra, cx);
            let selection = editor.selected_range();
            if ranges.contains(&selection) {
                editor.select_range(selection.end..selection.end, cx);
            }
        });
        self.shown = self.draft_editor.read(cx).selected_ranges();
        self.settle_shown = Task::ready(());
        cx.notify();
    }

    /// The prompt for `text` about `quotes`, which the message takes.
    fn take(&mut self, text: &str, quotes: Vec<Quote>, cx: &mut Context<Self>) -> String {
        if quotes.len() > 1 {
            // The message took the selections; the agent is about to change
            // them.
            let ranges: Vec<_> = quotes.iter().map(|quote| quote.range.clone()).collect();
            self.drop_selections(&ranges, cx);
        } else if !quotes.is_empty() {
            // The message took the selection; the editor keeps it selected.
            self.detach(cx);
        }
        quote::prompt(text, &quotes)
    }

    /// The footer's count of attached selections, which lists their quotes
    /// above it when clicked.
    fn chip(&self, quotes: &[Quote], palette: &Palette, cx: &mut Context<Self>) -> AnyElement {
        let listed = self.quotes_listed.get();
        let list = listed.then(|| {
            div().absolute().top_0().right_0().child(deferred(
                anchored()
                    .anchor(Anchor::BottomRight)
                    .offset(point(px(6.), px(-8.)))
                    .snap_to_window_with_margin(px(8.))
                    .child(
                        div()
                            .id("quote-list")
                            .occlude()
                            .w(px(360.))
                            .pb(px(4.))
                            .rounded(COMPOSER_RADIUS)
                            .border_1()
                            .border_color(palette.line_strong)
                            .bg(palette.control)
                            .shadow(vec![
                                shadow(theme::hex(0x00000033), 0., 0., 0.5),
                                shadow(theme::hex(0x00000029), 6., 18., 0.),
                            ])
                            .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                                this.quotes_listed.set(false);
                                cx.notify();
                            }))
                            .child(self.stack(quotes, palette, cx)),
                    ),
            ))
        });
        div()
            .id("quotes-chip")
            .relative()
            .flex_none()
            .flex()
            .items_center()
            .gap(px(4.))
            .h(px(20.))
            .px(px(6.))
            .rounded(px(5.))
            .border_1()
            .border_color(palette.hairline)
            .bg(if listed {
                palette.control_hover
            } else {
                palette.hover
            })
            .text_color(palette.text)
            .hover(|style| style.bg(palette.control_hover))
            .active(|style| style.opacity(0.8))
            .tooltip(draftmux_ui::tooltip::text("Show the attached selections"))
            .on_mouse_down(gpui::MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|this, _, _, cx| {
                this.quotes_listed.set(!this.quotes_listed.get());
                cx.notify();
            }))
            .child(
                svg()
                    .path(QUOTE_ICON)
                    .size(px(11.))
                    .flex_none()
                    .text_color(palette.faint),
            )
            .child(match quotes.len() {
                1 => "1 selection".to_string(),
                n => format!("{n} selections"),
            })
            .children(list)
            .into_any_element()
    }

    /// The attached selections' quotes, one row each, so every one stays
    /// visible and removable while writing.
    fn stack(
        &self,
        quotes: &[Quote],
        palette: &Palette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let ranges: Vec<_> = quotes.iter().map(|quote| quote.range.clone()).collect();
        // The only selection is the editor's own, which detaching keeps
        // selected; extra ones are dropped from the editor.
        let single = quotes.len() == 1;
        let head = div()
            .flex()
            .items_center()
            .gap(px(6.))
            .h(px(18.))
            .pl(px(5.))
            .pr(px(2.))
            .pb(px(2.))
            .text_size(px(11.))
            .text_color(palette.muted)
            .child(match quotes.len() {
                1 => "1 selection".to_string(),
                n => format!("{n} selections"),
            })
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_color(palette.faint)
                    .when(!single, |hint| hint.child("pi edits each one")),
            )
            .child(
                div()
                    .id("clear-selections")
                    .flex_none()
                    .px(px(5.))
                    .rounded(px(4.))
                    .hover(|style| style.bg(palette.control_hover).text_color(palette.text))
                    .active(|style| style.opacity(0.8))
                    .tooltip(draftmux_ui::tooltip::text(if single {
                        "Don't attach the selection"
                    } else {
                        "Don't attach these selections"
                    }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if single {
                            this.detach(cx)
                        } else {
                            this.drop_selections(&ranges, cx)
                        }
                    }))
                    .child("Clear"),
            );
        let rows = quotes.iter().enumerate().map(|(index, quote)| {
            let range = quote.range.clone();
            div()
                .flex()
                .items_center()
                .gap(px(2.))
                .h(px(22.))
                .pl(px(7.))
                .pr(px(2.))
                .rounded(px(6.))
                .border_1()
                .border_color(palette.hairline)
                .bg(palette.hover)
                .child(
                    quote_label(quote, palette.faint, palette.text, 1.)
                        .flex_1()
                        .justify_between(),
                )
                .child(
                    close_button(
                        ("detach-quote", index),
                        "Don't attach this selection",
                        palette,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if single {
                            this.detach(cx)
                        } else {
                            this.drop_selections(std::slice::from_ref(&range), cx)
                        }
                    })),
                )
        });
        div()
            .flex()
            .flex_col()
            .gap(px(2.))
            .px(px(6.))
            .pt(px(6.))
            .pb(px(2.))
            .child(head)
            .children(rows)
    }
}

/// What the chat asks of drafts: each session is a draft, whose agent works
/// in the draft's directory and may edit only the draft.
struct DraftHost {
    drafts: Drafts,
    quotes: Entity<Quotes>,
    draft_editor: Entity<Editor>,
    owner: WeakEntity<DraftChat>,
}

impl DraftHost {
    fn draft(&self, id: &str) -> Option<std::cell::Ref<'_, Draft>> {
        std::cell::Ref::filter_map(self.drafts.borrow(), |drafts| drafts.get(id)).ok()
    }
}

impl ChatHost for DraftHost {
    fn start_agent(&self, id: &str, cx: &mut App) -> Task<Result<StartedAgent, String>> {
        let Some(draft) = self.draft(id).map(|draft| draft.clone()) else {
            return Task::ready(Err("The draft is gone.".into()));
        };
        let ready = ShellEnv::ready(cx);
        let owner = self.owner.clone();
        let id = id.to_owned();
        cx.spawn(async move |cx| {
            let env = ready.await;
            let backend = match &draft.meta.backend {
                Backend::Pi(pi) => {
                    let dir = &pi.agent_dir;
                    let profile_name = cx.update(|cx| {
                        ProfileCatalog::global(cx)
                            .read(cx)
                            .entry(dir)
                            .map(|entry| entry.profile.name.clone())
                            .unwrap_or_else(|| dir.display().to_string())
                    });
                    chat_model::Backend::Pi {
                        profile_name: profile_name.into(),
                    }
                }
                Backend::Claude(_) => chat_model::Backend::Claude,
            };
            let (agent, events, records) = match &draft.meta.backend {
                Backend::Pi(pi) => {
                    let (agent, events) = pi_agent(&draft, pi, &env)?;
                    (agent, events, None)
                }
                Backend::Claude(claude) => {
                    // Runs claude, so off the UI thread.
                    let check = {
                        let env = env.clone();
                        async move { claude_program(&env) }
                    };
                    let program = cx.background_executor().spawn(check).await?;
                    let (agent, events, records) = claude_agent(&draft, claude, &env, program)?;
                    (agent, events, Some(records))
                }
            };
            let tasks = records
                .map(|mut records| {
                    cx.spawn(async move |cx| {
                        while let Some(record) = records.next().await {
                            let id = id.clone();
                            let kept = owner.update(cx, |_, cx| {
                                cx.emit(ChatEvent::Recorded { id, record });
                            });
                            if kept.is_err() {
                                break;
                            }
                        }
                    })
                })
                .into_iter()
                .collect();
            Ok(StartedAgent {
                agent,
                events,
                backend,
                tasks,
            })
        })
    }

    fn agent_kind(&self, id: &str, _cx: &App) -> draftmux_chat_ui::AgentKind {
        use draftmux_chat_ui::AgentKind;
        match self.draft(id).map(|draft| draft.meta.backend.clone()) {
            Some(Backend::Claude(_)) => AgentKind::Claude,
            _ => AgentKind::Pi,
        }
    }

    fn working_dir(&self, id: &str, _cx: &App) -> Option<PathBuf> {
        self.draft(id).map(|draft| draft.meta.cwd.clone())
    }

    fn path_label(&self, id: &str, path: &Path, _cx: &App) -> Option<String> {
        let draft = self.draft(id)?;
        same_path(path, &draft.draft_path()).then(|| "draft.md".to_owned())
    }

    fn header_detail(&self, id: &str, _cx: &App) -> Option<(String, String)> {
        let draft = self.draft(id)?;
        match &draft.meta.backend {
            Backend::Claude(_) => Some((
                "No project settings".to_owned(),
                "Claude Code runs this draft without project settings, CLAUDE.md, hooks or MCP \
                 servers, and may edit only the draft."
                    .to_owned(),
            )),
            Backend::Pi(pi) => {
                let dir = &pi.agent_dir;
                profile_label(dir, std::env::home_dir().as_deref())
                    .map(|label| (label, dir.display().to_string()))
            }
        }
    }

    fn switch_offer(&self, id: &str, _cx: &App) -> Option<SwitchOffer> {
        let draft = self.draft(id)?;
        // A draft that continues no session can move to the other agent.
        if draft.meta.source.is_some() {
            return None;
        }
        let (from, to, tooltip) = match draft.meta.backend {
            Backend::Claude(_) => ("Claude Code", "pi", "Switch to Pi"),
            Backend::Pi(_) => ("pi", "Claude Code", "Switch to Claude Code"),
        };
        Some(SwitchOffer {
            tooltip: tooltip.into(),
            confirm: (
                format!("Switch this draft to {to}?"),
                format!(
                    "{to} starts a new conversation; this one with {from} isn't carried over. \
                     The draft's text stays as it is."
                ),
            ),
        })
    }

    fn banner(&self, id: &str, cx: &mut App) -> Option<AnyElement> {
        let sample = self.draft(id)?.meta.is_sample();
        sample.then(|| sample_card(theme::palette(cx)).into_any_element())
    }

    fn history_preamble(&self, id: &str, earlier: usize, _cx: &App) -> Vec<Item> {
        let Some(draft) = self.draft(id) else {
            return Vec::new();
        };
        let mut items = Vec::new();
        if let Some(summary) = &draft.meta.summary {
            items.push(Item::Summary {
                text: summary.clone(),
                expanded: false,
            });
        }
        if earlier > 0
            && let Some(source) = &draft.meta.source
        {
            let source = match source.kind {
                SourceKind::Pi => "pi",
                SourceKind::Omp => "omp",
                SourceKind::Claude => "Claude Code",
            };
            let plural = if earlier == 1 { "" } else { "s" };
            items.push(Item::Notice(format!(
                "Continues the {source} session ({earlier} earlier message{plural})"
            )));
        }
        items
    }

    fn written_text(&self, id: &str, event: &Event, _cx: &App) -> Option<String> {
        let Event::ToolFinished {
            draft_write: true, ..
        } = event
        else {
            return None;
        };
        let path = self.draft(id)?.draft_path();
        match std::fs::read_to_string(path) {
            Ok(text) => Some(text),
            Err(err) => {
                eprintln!("draftmux: reading the agent's edit: {err}");
                None
            }
        }
    }

    fn compact_instructions(&self, _id: &str, _cx: &App) -> String {
        COMPACT_INSTRUCTIONS.to_owned()
    }

    fn placeholder(&self, id: &str, cx: &App) -> SharedString {
        let quotes = self.quotes.read(cx);
        let count = quotes.quotes(&quotes.shown, cx).len();
        let agent = self.agent_kind(id, cx).short_name();
        match count {
            0 => format!("Ask {agent} to change the draft, or ask about the session…").into(),
            1 => format!("Ask {agent} to change the selection, or ask about it…").into(),
            n => format!("Tell {agent} what to do with these {n} selections…").into(),
        }
    }

    fn attachments(&self, _id: &str, _window: &mut Window, cx: &mut App) -> Option<AnyElement> {
        let palette = *theme::palette(cx);
        self.quotes.update(cx, |quotes, cx| {
            let shown = quotes.quotes(&quotes.shown, cx);
            if shown.is_empty() {
                quotes.quotes_listed.set(false);
                return None;
            }
            Some(quotes.chip(&shown, &palette, cx))
        })
    }

    fn attach(&self, _id: &str, message: &str, cx: &mut App) -> Vec<Content> {
        let prompt = self.quotes.update(cx, |quotes, cx| {
            let attached = quotes.attached(cx);
            quotes.take(message, attached, cx)
        });
        Content::text(prompt)
    }

    fn locate_edit(&self, _id: &str, text: &str, cx: &App) -> Option<usize> {
        self.draft_editor.read(cx).text().find(text)
    }

    fn reveal_edit(&self, _id: &str, range: Range<usize>, cx: &mut App) {
        self.draft_editor.update(cx, |editor, cx| {
            editor.reveal(range.clone(), cx);
            editor.flash(vec![range], cx);
        });
    }

    fn reveal_edit_label(&self) -> SharedString {
        "Show in draft".into()
    }
}

/// Stands in for the session recap of a handed-off draft.
fn sample_card(palette: &Palette) -> impl IntoElement {
    const LEAD: &str = "Sample draft";
    let text = format!(
        "{LEAD} · no session attached. Handed-off drafts show the conversation they came from here."
    );
    let lead = HighlightStyle {
        color: Some(palette.text),
        font_weight: Some(FontWeight::SEMIBOLD),
        ..Default::default()
    };
    div().px(px(12.)).pt(px(12.)).child(
        div()
            .px(px(12.))
            .py(px(10.))
            .rounded(px(10.))
            .bg(palette.card)
            .shadow(vec![
                shadow(palette.card_ring, 0., 0., 0.5),
                shadow(palette.card_drop, 1., 2., 0.),
            ])
            .text_size(px(12.))
            .line_height(px(18.))
            .text_color(palette.muted)
            .child(StyledText::new(text).with_highlights([(0..LEAD.len(), lead)])),
    )
}

/// Whether `a` and `b` name the same file. macOS volumes ignore case by
/// default, so an agent can reach the draft as `…/draftmux/…` as well as
/// `…/Draftmux/…`.
fn same_path(a: &Path, b: &Path) -> bool {
    if cfg!(target_os = "macos") {
        a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    } else {
        a == b
    }
}

/// The request that starts a handed-off draft, with the note the handing-off
/// agent left about what to write.
fn first_draft_prompt(note: Option<&str>) -> String {
    let mut text = "Write the first draft of the message from our conversation.".to_owned();
    if let Some(note) = note.map(str::trim).filter(|note| !note.is_empty()) {
        text.push_str("\n\nWhat to write: ");
        text.push_str(note);
    }
    text
}

/// Keeps `record` in a Claude draft's `backend`.
pub fn record(backend: &mut Backend, record: &Record) {
    let Backend::Claude(claude) = backend else {
        return;
    };
    match record {
        Record::Transcript(path) => claude.transcript = Some(path.clone()),
        Record::Model(model) => claude.model = Some(model.clone()),
        Record::Effort(effort) => claude.effort = effort.clone(),
    }
}

fn pi_agent(
    draft: &Draft,
    pi_session: &PiSession,
    env: &Arc<ShellEnv>,
) -> Result<(Arc<dyn Agent>, Events), String> {
    let pi = env.pi().map_err(|err| err.to_string())?.to_path_buf();
    let session_file = pi_session
        .session_file
        .clone()
        .ok_or("This draft has no pi session yet.")?;
    let extension = crate::resources::pi_extension().map_err(|err| format!("{err:#}"))?;
    let env = env.clone();
    let spec = LaunchSpec {
        command: Arc::new(move || env.command(&pi)),
        session_file,
        cwd: draft.meta.cwd.clone(),
        agent_dir: pi_session.agent_dir.clone(),
        context_files: draft.meta.settings.context_files,
        draft: Some(DraftExtension {
            extension,
            draft_path: draft.draft_path(),
            instructions: draft.meta.settings.instructions.clone(),
            summary: summary_message(draft),
        }),
    };
    let (agent, events) = PiAgent::new(spec, IDLE_TIMEOUT, REQUEST_TIMEOUT);
    Ok((Arc::new(agent), events))
}

/// The `claude` on the login shell's PATH, once its version is supported.
/// Blocks while it runs claude.
pub(crate) fn claude_program(env: &ShellEnv) -> Result<PathBuf, String> {
    let program = env.claude().map_err(|err| err.to_string())?.to_path_buf();
    check_claude(&program, env.vars())?;
    Ok(program)
}

/// Fails unless `program`'s Claude Code version is supported. Blocks while
/// it runs claude with `env`'s allowlisted variables. Only a supported
/// version is remembered, so a failed check is tried again next time.
pub(crate) fn check_claude(program: &Path, env: &[(OsString, OsString)]) -> Result<(), String> {
    static SUPPORTED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    if !SUPPORTED
        .lock()
        .unwrap()
        .iter()
        .any(|known| known == program)
    {
        let version = claude_version(program, env)?;
        eprintln!("draftmux: Claude Code {version} at {}", program.display());
        SUPPORTED.lock().unwrap().push(program.to_owned());
    }
    Ok(())
}

/// `program`'s Claude Code version when it is supported, else a message for
/// the user. Blocks while it runs claude with `env`'s allowlisted variables.
pub(crate) fn claude_version(
    program: &Path,
    env: &[(OsString, OsString)],
) -> Result<String, String> {
    let command = draftmux_claude_rpc::version_command(program, env);
    let output = crate::process::run("Claude Code", command, None, VERSION_TIMEOUT, None)?;
    draftmux_claude_rpc::check_version(program, &output)
}

/// `draft`'s Claude Code session, from its descriptor.
pub(crate) fn draft_session(draft: &Draft, claude: &ClaudeSession) -> DraftSession {
    DraftSession {
        id: claude.session_id.to_string(),
        dir: draft.session_dir(),
        config_dir: claude.config_dir.clone(),
        fork_boundary: claude.fork.as_ref().map(|fork| fork.boundary.to_string()),
        transcript: claude.transcript.clone(),
    }
}

fn claude_agent(
    draft: &Draft,
    claude: &ClaudeSession,
    env: &ShellEnv,
    program: PathBuf,
) -> Result<(Arc<dyn Agent>, Events, Records), String> {
    let spec = draftmux_claude_rpc::LaunchSpec {
        program,
        cwd: draft.meta.cwd.clone(),
        env: env.vars().to_vec(),
        extra_env: Vec::new(),
        model: claude.model.clone(),
        effort: claude.effort.clone(),
        tools: Vec::new(),
        setting_sources: Vec::new(),
        session: Some(draftmux_claude_rpc::Session::Draft(draft_session(
            draft, claude,
        ))),
        hooks: Vec::new(),
        mcp_servers: Vec::new(),
        permission_prompt: false,
        system_prompt: None,
    };
    let context = DraftContext {
        draft_path: draft.draft_path(),
        instructions: draft.meta.settings.instructions.clone().unwrap_or_default(),
        target: Box::new(target_syntax(draft)),
        summary: summary_message(draft),
    };
    let (agent, events, records) = ClaudeAgent::new(spec, CLAUDE_CONFIG, context)?;
    Ok((Arc::new(agent), events, records))
}

/// For a draft started from a summary, the message that tells its agent so.
fn summary_message(draft: &Draft) -> Option<String> {
    let summary = draft.meta.summary.as_deref()?;
    let source = draft.meta.source.as_ref()?;
    Some(draftmux_agent::summary_message(summary, &source.path))
}

/// Reads `draft`'s target from its `meta.json`, which the app keeps
/// current, as the pi extension does; the last one read if that fails.
fn target_syntax(draft: &Draft) -> impl Fn() -> Option<String> + std::marker::Send + Sync + use<> {
    let store = draft.dir.parent().map(Store::new);
    let id = draft.id.clone();
    let last = Mutex::new(draft.meta.target);
    move || {
        let mut last = last.lock().unwrap();
        if let Some(Ok(loaded)) = store.as_ref().map(|store| store.load(&id)) {
            *last = loaded.meta.target;
        }
        Some(crate::selection::syntax(*last).to_owned())
    }
}

/// Show custom agent directories; the standard Pi directory needs no label.
fn profile_label(dir: &std::path::Path, home: Option<&std::path::Path>) -> Option<String> {
    if dir.as_os_str().is_empty() || home.is_some_and(|home| dir == home.join(".pi/agent")) {
        return None;
    }
    Some(crate::drafts::tilde(dir, home))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_profile_uses_only_the_drafts_directory() {
        use std::path::Path;
        let home = Some(Path::new("/home/user"));
        assert_eq!(
            profile_label(Path::new("/home/user/.pi-work/agent"), home),
            Some("~/.pi-work/agent".into())
        );
        assert_eq!(profile_label(Path::new("/home/user/.pi/agent"), home), None);
        assert_eq!(
            profile_label(Path::new("/other/.pi/agent"), home),
            Some("/other/.pi/agent".into())
        );
        assert_eq!(
            profile_label(Path::new("/custom/work/agent"), home),
            Some("/custom/work/agent".into())
        );
        assert_eq!(
            profile_label(Path::new("/home/user/.pi/agent"), None),
            Some("/home/user/.pi/agent".into())
        );
        assert_eq!(profile_label(Path::new(""), home), None);
    }

    #[test]
    fn the_draft_is_shown_by_name() {
        let draft = Path::new("/Users/me/Library/Application Support/Draftmux/drafts/d1/draft.md");
        assert!(same_path(draft, draft));
        assert!(!same_path(Path::new("/repo/draft.md"), draft));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_draft_is_recognized_in_any_case_on_macos() {
        let draft = Path::new("/Users/me/Library/Application Support/Draftmux/drafts/d1/draft.md");
        assert!(same_path(
            Path::new("/Users/me/Library/Application Support/draftmux/drafts/d1/draft.md"),
            draft,
        ));
    }
}
