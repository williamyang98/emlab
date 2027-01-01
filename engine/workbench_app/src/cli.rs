//! What the desktop app can be started with.

use clap::{Parser, Subcommand};

/// The desktop app of Impedance Lab: calculates the impedance of traces and vias on circuit boards
#[derive(Parser, Debug)]
#[command(version, args_conflicts_with_subcommands = true)]
pub struct Cli {
    /// Don't let AI agents connect in this run
    ///
    /// Otherwise your own AI agent can connect to the app over MCP, so that you can ask it
    /// how to use it. The robot at the top right of the window shows who is connected, and
    /// turns that on and off. What you set there is kept for the next start.
    ///
    /// An agent sees what is in the window: its text and values, the numbers in its plots,
    /// and pictures of it. It can point at a control, lead you through steps with a card
    /// for each, open a tab, and suggest values, which only change when you press Apply.
    /// There you can also let it apply the next ones without asking, until you press Stop.
    /// Only you start 3D and other long runs. If it needs the numbers of a plot for a
    /// script, the app saves them in `.impedance-lab/plots` in your home folder.
    ///
    /// If the agent's model runs online, what it sees goes to its provider. That includes
    /// the names in a board that you opened.
    ///
    /// Only programs on this computer that can read your home folder can connect. Your AI
    /// program connects with `workbench_app mcp`. To add it to Claude Code:
    ///
    ///   claude mcp add impedance-lab -- "<path of workbench_app>" mcp
    #[arg(long, verbatim_doc_comment)]
    pub mcp_disable: bool,

    /// The port for AI agents in this run, instead of any that is free
    ///
    /// Agents find the app by themselves at any port, so this is only of use if something
    /// else has to know it, such as a firewall.
    #[arg(long, value_name = "PORT", value_parser = clap::value_parser!(u16).range(1024..), conflicts_with = "mcp_disable", verbatim_doc_comment)]
    pub mcp_port: Option<u16>,

    /// What is on without it now. Scripts may still have it.
    #[arg(long, hide = true)]
    pub assistant: bool,

    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Connect an AI program to the app that is open. The AI program starts this itself
    ///
    /// Speaks MCP over stdin and stdout, and opens no window. Open the app itself before or after.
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
        let usual = parse(&[]).unwrap();
        assert_eq!((usual.mcp_disable, usual.mcp_port), (false, None));
        assert!(parse(&["--mcp-disable"]).unwrap().mcp_disable);
        assert_eq!(parse(&["--mcp-port", "4750"]).unwrap().mcp_port, Some(4750));
        assert!(parse(&["--mcp-port", "80"]).is_err(), "others need it");
        assert!(parse(&["--mcp-port", "4750", "--mcp-disable"]).is_err());
        assert!(parse(&["--assistant"]).is_ok(), "it did that before");
        assert!(matches!(parse(&["mcp"]).unwrap().command, Some(Command::Mcp)));
        assert!(parse(&["--mcp-port", "4750", "mcp"]).is_err(), "`mcp` opens no window to look at");
        assert!(parse(&["--mcp-disabled"]).is_err());
    }
}
