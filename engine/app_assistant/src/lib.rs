//! Lets the user's own AI model see the running app and point at its controls, so that somebody new can ask it how to
//! use the app. It can suggest values, but only applies them if the user agrees. The only files that it writes are
//! the plots that the model asks for.
//!
//! - [`outline`] turns the AccessKit tree of a page into text. It needs no window.
//! - [`seen`] tells what is different since the model last looked.
//! - [`tools`] are what a model can call, and [`assistant`] does that on a running [`egui::Context`].
//! - [`guide`] leads the user through steps, and tells when each is done.
//! - [`proposal`] applies the values that a model suggests, once the user agrees, and takes them back.
//! - [`mcp`] is the program that speaks to the model: MCP over stdin and stdout. [`link`] joins it to the app.
//! - [`server`] is the side of the app: who is connected, and what they call. [`memory`] keeps several agents apart.
//! - [`window`] shows that to the user, with a switch, and how to connect.
//!
//! @design(assistant)

pub mod assistant;
mod card;
mod controls;
pub mod guide;
mod lead;
pub mod link;
mod lists;
pub mod mcp;
mod memory;
mod offer;
pub mod outline;
pub mod proposal;
mod ring;
pub mod seen;
pub mod server;
pub mod settings;
pub mod tools;
mod values;
mod waiting;
pub mod window;

pub use assistant::Assistant;
