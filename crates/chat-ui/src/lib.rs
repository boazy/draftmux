//! Draftmux's agent chat, for any GPUI app that talks to a
//! [`draftmux_agent::Agent`]: the model and thinking control with its model
//! picker, the pi profiles whose models the picker lists, and the word-level
//! changes an edit tool made.

pub mod chat_model;
pub mod edit_changes;
pub mod model_picker;
pub mod profiles;
