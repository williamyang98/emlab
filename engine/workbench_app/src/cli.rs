//! What the desktop app can be started with.

use clap::{Parser, Subcommand};

/// The desktop app of Impedance Lab: calculates the impedance of traces and vias on circuit boards
#[derive(Parser, Debug)]
#[command(version, args_conflicts_with_subcommands = true)]
pub struct Cli {
    /// Let your own AI model see the app, so that you can ask it how to use it
    ///
    /// The model sees what is in the window: its text and values, the numbers in its
    /// plots, and pictures of it. It can also wait until you change something or a
    /// solver is finished. It can point at a control, lead you
    /// through steps with a card for each, and open a tab. It can suggest values, which
    /// only change when you press Apply. There you can also let it apply the next ones
    /// without asking, until you press Stop. Only you start 3D and other long runs.
    ///
    /// If it needs the numbers of a plot for a script, the app saves them in
    /// `.impedance-lab/plots` in your home folder.
    ///
    /// If the model runs online, what it sees goes to its provider. That includes the
    /// names in a board that you opened.
    ///
    /// Only programs on this computer that can read your home folder can connect.
    /// Without this switch, none can.
    ///
    /// Your AI program connects with `workbench_app mcp`. To add it to Claude Code:
    ///
    ///   claude mcp add impedance-lab -- "<path of workbench_app>" mcp
    #[arg(long, verbatim_doc_comment)]
    pub assistant: bool,

    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Connect an AI program to the app that is open. The AI program starts this itself
    ///
    /// Speaks MCP over stdin and stdout, and opens no window. Start the app itself with `--assistant`, before or after.
    Mcp,
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn the_arguments_make_sense() {
        Cli::command().debug_assert();
        let parse = |args: &[&str]| Cli::try_parse_from([&["workbench_app"], args].concat());
        assert!(!parse(&[]).unwrap().assistant, "off unless asked for");
        assert!(parse(&["--assistant"]).unwrap().assistant);
        assert!(matches!(parse(&["mcp"]).unwrap().command, Some(Command::Mcp)));
        assert!(parse(&["--assistant", "mcp"]).is_err(), "`mcp` opens no window to look at");
        assert!(parse(&["--asistant"]).is_err());
    }
}
