# Connect an AI Agent

Connect your own AI program, such as Claude Code or LM Studio, to the desktop app, and ask it "how do I get 50 ohm?". The agent
sees what is in the window, shows you where to click, and suggests values. It uses [MCP](https://modelcontextprotocol.io), so any
program that can start a local MCP server works, also with a model that runs on your own computer.

The version in the browser can't connect to an agent. Use the desktop app.

## Connect

**1. Build the app**, with [Rust](https://rustup.rs) 1.95+, from the root of the repository:

```bash
cargo build --release -p workbench_app
```

It is then at `target/release/workbench_app`, with `.exe` on Windows.

**2. Start it, and click the robot** at the top right. Its window has the next step with the path of your app filled in, and a button
that copies it.

**3. Add it to your AI program, once.** Without the robot, put the full path of your app in place of the one here. The AI program
starts `workbench_app mcp` by itself whenever it needs it. That opens no second window.

For Claude Code:

```bash
claude mcp add impedance-lab -- "C:\Tools\impedance-lab\workbench_app.exe" mcp
```

For programs with an `mcp.json` or a similar file, such as LM Studio:

```json
{
  "mcpServers": {
    "impedance-lab": {
      "command": "C:\\Tools\\impedance-lab\\workbench_app.exe",
      "args": ["mcp"]
    }
  }
}
```

If you open the repository itself in Claude Code, skip this step. Its `.mcp.json` already has the app in `target/release`.

**4. Ask something** while the app is open. If the agent doesn't know of it, start a new chat, as most programs only read the list of
servers then.

## The robot

It shows how it is going, and says the same in words when you hover it:

| Robot | Means |
| --- | --- |
| Grey | On, but no agent is connected. Or they are in another window of the app, which was opened later |
| Grey and crossed out | Off |
| Green | An agent is connected. If there are more, a number says how many |
| With a blue dot | An agent does something right now |
| Red | Something is wrong, such as a port that another program uses |

A click opens a window, which you can leave open while you work. An agent doesn't see it, and can't change what is in it.

- **Agents** has the switch to turn it off and on, who is connected, and how to connect. If you turn it off, it is also off the next
  time you start the app.
- **Activity** has the last calls: when, by whom, and if they failed. Hover "failed" to read why.
- **Settings** has the port, whether agents may take pictures of the window, and where plots are saved.

Several agents can be connected at once. Only one at a time can lead you through steps or suggest values, and the card has its name.

Two options are for one run only, and change nothing in the settings: `--mcp-disable` starts the app with it off, and
`--mcp-port 4750` with this port. Agents find the app at any port by themselves.

## What to ask

| Ask | What happens |
| --- | --- |
| "What does this page do?" | The agent reads the page that is open, and explains it |
| "How do I get 50 ohm?" | It leads you there: a ring is around the next control, and a card says what to do |
| "Set up a 100 ohm pair on a four-layer board" | It suggests the values on a card, and you press Apply |
| "Why is the dip in this TDR so deep?" | It reads the numbers of the plot |
| "Plot this together with my measurement" | The app saves the plot as a file, and the agent writes a script that reads it |

To calculate many variants, let the agent write Python with [`em_lab`](../python/) instead. It is faster, and needs no window.

## What it can and can't do

- **It sees** the text and values in the window, the numbers in the plots, and pictures of it.
- **It can** point at a control, lead you through steps, open a tab, and suggest values.
- **Values only change when you press Apply**, and Undo brings the old ones back. On the card you can also let it apply the next ones
  on that tab without asking, until you press Stop.
- **Only you start long runs**, such as 3D.

## What leaves your computer

- **If the model runs online, what it sees goes to its provider.** That includes the names of nets and parts in a board that you
  opened. With a model on your own computer, it stays there.
- **Only programs on this computer that can read your home folder can connect.** A website can't.
- **Be careful with boards from others.** A name in a board can read like an instruction to the agent. It is told not to follow those,
  but that is no guarantee. So look at what is on a card before you press Apply.

## If it doesn't work

| Problem | What to do |
| --- | --- |
| The agent says that the app isn't open | Open it, and check that the robot isn't crossed out |
| The robot is red | Hover it to read why. If another program uses the port, choose another one under Settings |
| The agent looks at the wrong window | It uses the one that was opened last. Click the robot in the other one, and then "Use this window" |
| The AI program can't start the server | Use the full path of the app. In JSON, write each `\` twice |
| The agent has no tools of Impedance Lab | Start a new chat, or restart the AI program |
| `cargo build` can't replace `workbench_app.exe` | On Windows, a program that runs can't be replaced. Close the app, and disconnect the server in the AI program too (`/mcp` in Claude Code), as it runs the same file |

`workbench_app --help` has a short version of this page. How it works inside is in
[Help from an Assistant](../design/assistant).
