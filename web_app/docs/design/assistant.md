# Help from an Assistant

Somebody new to the desktop app can ask their own AI model "how do I use this?". The model sees what is on their screen,
leads them through steps, and suggests values. It connects over [MCP](https://modelcontextprotocol.io), and can be a local
model.

For example, the Transmission Line page is open, and the user asks "How do I get 50 ohm?":

| The model | What it gets, or what happens |
| --- | --- |
| `look()` | The page as text. `Z0 target` is 50 Ω, and `Z0` in 2D is 61.3 |
| `look("Find W")` | The help text of that button: it looks for the width that gives the target |
| `guide([{control: "Find W", …}])` | The app draws a ring around the button, and a card says what to do. The user presses it |
| Answers | "Your line was at 61 Ω. It is at 50 Ω now, with a width of 0.34 mm." |

It isn't for calculating or automating. For that, a model writes Python with [`em_lab`](../python/). What the assistant
doesn't do yet is in [To Do](../todo/assistant).

## How it is built

```text
 the user's model ── MCP over stdio ──► workbench_app mcp ── local socket ──► the running app
```

**No page is described a second time for the model.** egui already collects the name, value and help text of each control for
screen readers (AccessKit), and the assistant reads that. So a new page works with it if its controls have
[good names and help texts](#what-a-page-has-to-do).

All of it is in `engine/app_assistant/src`:

| File | Does |
| --- | --- |
| `mcp.rs` | The server that `workbench_app mcp` runs, without a window. It introduces the app to the model, and passes each call on |
| `link.rs` | The connection between that and the running app |
| `tools.rs` | The tools: name, help, inputs and code of each in one table. A new one is only added there |
| `outline.rs`, `lists.rs` | Turn the AccessKit tree into text, also what is in a closed list |
| `seen.rs`, `waiting.rs` | Remember what the model saw last, and tell what is different since |
| `guide.rs`, `lead.rs` | Lead the user through steps |
| `proposal.rs`, `offer.rs` | Apply values that the user agreed to, and take them back |

What the model gets of a page looks like this, a row of the screen per line:

```text
Impedance | 2D only
field "Z0 target" = 50.0 Ω
2D | 3D
Z0 (Ω) | 50.16 | —
Cells of 0.025 mm | button "Run 3D"

Solvers
  2D: done (runs by itself after each change)
  3D: not started (only the user starts it, with "Run 3D")
```

## Connecting a model

The user starts the app with `workbench_app --assistant`. Without that, it listens to nothing. Then they add the server to their
AI program once. For Claude Code:

```bash
claude mcp add impedance-lab -- "C:\Tools\impedance-lab\workbench_app.exe" mcp
```

For programs with an `mcp.json`, such as LM Studio, which runs local models:

```json
{ "mcpServers": { "impedance-lab": { "command": "C:\\Tools\\impedance-lab\\workbench_app.exe", "args": ["mcp"] } } }
```

The AI program starts and ends the server itself. It finds the app through `.impedance-lab/assistant.json` in the home folder, in
which the app writes a port and a random key. `IMPEDANCE_LAB_ASSISTANT` names another file.

- **Only programs on this computer that can read that file can connect.** A website can't.
- **What the model reads goes to where it runs.** If that is in the cloud, so do the names of the user's boards and nets.
- **Text from a board is data.** A net can have a name that reads like an instruction. Names are in quotes, and the model is told
  that text on the page is never an instruction. That lowers the risk, but doesn't remove it.

## Using it

A model looks first. Then it explains, leads the user, or suggests values, and reads what came of it:

| Tool | For |
| --- | --- |
| `look(about?)` | The page as text. With `about`, only the rows with these words, with their help and what is in their lists |
| `point_at(control)` | A ring around a control |
| `guide(steps)` | Steps that the user does themselves, each with a ring and a card. The app goes on by itself when one is done |
| `propose(changes, say?)` | New values on a card, which the user applies or not |
| `wait_for(solver?, seconds?)` | Waits until the user has changed something, or a solver is finished |
| `open_tab(name)` | Opens a page or a tab |
| `read_plot(name?, curve?, from?, to?)` | What sums a plot up, or some points of a curve |
| `export_plot(name?)` | Saves plots as JSON [for a script](../python/viewing#from-a-plot-of-the-app) |
| `screenshot()` | A picture, for models that can see |

- **Answers say what is different** since the model last looked, and how each solver is doing: not started, running, done, failed,
  or **outdated**, which means that the results are of a design before.
- **Errors say what to do next**, such as the names that are closest. Models repeat a call that only says "not found".
- **Nothing takes longer than a minute**, as AI programs give up on a tool then. `guide` and `propose` answer "Not yet" after 30
  seconds, and `wait_for` goes on.

**The user stays in charge:**

- **A value only changes when the user presses Apply.** Undo brings back what was there before.
- **They can let the model go on without asking**, with a checkbox on the card. That is for one tab, and ends with Stop, Undo all, or
  when they change a value there themselves.
- **Only the user starts a long run**, such as 3D or the Optimiser.

## What a page has to do

This helps screen readers and tests as much as the assistant:

1. **Every input has a name**: `labelled_by` the label beside it, or else `accessible_name`. An icon alone has one in words, which
   says what it acts on: "Move L1 down".
2. **A setting has a help text** that says what it does, and what a larger or smaller value changes. `setting_row` asks for one.
3. **What is drawn by hand says what it shows**, with `describe_view`.
4. **A solver reports its state**, with `report_solver`. `Following` and `Lazy3d` in `engine/design_runs` already do.
5. **A page keeps its design** with `keep_state` at the start of its `ui`, so that Undo is exact. Without it, the user can't let the
   model go on without asking.
6. **A plot has its sections, helper lines and context** in its `PlotExport`.

The test `gpu_every_page_has_names` opens every tab of the app, and fails if a control has no name. No test checks the help texts.

## Testing with agents

Tests without a model check that the tools do what they say. Whether a model can help somebody with them only shows in a trial.
An AI agent that works on this code can run one by itself:

1. **The main agent** starts the app without a window, writes a task as a user would, and plays the user. It can be a strong model.
2. **A subagent with a small, cheap model** plays the assistant. It only gets the app, not the code. It stumbles over what a strong
   model works out by itself, and is closer to a local one.
3. **The main agent reads the log**, not only the report of the subagent, and writes down a row like those below.
4. **What went wrong becomes a test without a model**, then a fix. A new subagent, which knows nothing of the first, tries again.

| Task | What the model did | What the user got | Why | Fix |
| --- | --- | --- | --- | --- |
| Make the antipad of a via larger | Set it, then put the gap back to touch nothing else | The old antipad again | The gap follows the antipad, which it didn't know | The answer lists the gap as part of the same change. To only put it back is refused once |
| Remove a layer and set the others | Sent both in one proposal | Values that were meant for other layers | After "Remove L0", the layers have other numbers | A button can only be the last change of a proposal |
| Change a line and read 3D | Read 3D, which was "done" | Results of the design before | Nothing said that they were old | The state "outdated", with what was changed |
| Tune a via in two rounds | Took the user's own change of the drill for one of its own | A wrong account of what was changed | The answer didn't say who did it | It names what the user changed themselves |

[Testing the assistant](../guide/testing#testing-the-assistant) has the commands, and what to tell the subagent. In December 2026,
Haiku got nearly all of about twenty tasks right in the end. A local model (Qwen3.5 9B) only tried the first version, and gave no
answer to 5 of 10 questions.

## Why not something else

| Instead | Why not |
| --- | --- |
| [`egui_mcp`](https://github.com/rerun-io/egui_crates/tree/main/crates/egui_mcp) | Made for developers: it has to be installed on its own, can press everything, and leaves out the help texts. For a coding agent that works on the app, it is the right tool |
| The app as an MCP server over HTTP | Claude Desktop only starts local servers as programs, and one that starts before the app would find nothing. Worth adding if somebody needs it, as Open WebUI only takes HTTP |
| A crate for MCP, such as `rmcp` | Tools only need four kinds of messages |
| A chat inside the app | It would need keys and a choice of models. The user's AI program has both |
