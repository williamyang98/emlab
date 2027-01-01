# Help from an Assistant

A user can ask their own AI model about the desktop app. How that works is in
[Help from an Assistant](../design/assistant).

## Getting started

- **An agent can't connect with an address.** It always starts `workbench_app mcp`, which keeps the file of the app in use, so Windows
  can't replace it in a build. MCP over HTTP at a fixed port would need no such program. It has to refuse websites: check the `Host` and
  `Origin` of each request, and ask for a key that stays the same. Where: a second way in beside `link.rs`. Done when Claude Code
  connects with `--transport http`, and a page in a browser can't.
- **No small local model has tried it since it got better.** The first version was too hard for Qwen3.5 9B, and all good results
  since then are from Haiku. Where: the test `gpu_serve`, see [Trials with a model](../guide/testing#trials-with-a-model). Done when
  it is written down which is the smallest model that gets a line to 50 Ω for a beginner. If names, help texts and `guide`
  aren't enough for it, a written guide for each page is the next thing to try.

## What gets in the way of a model

- **A setup can rename a control in the middle of a proposal.** "Z0 target" is "Zdiff target" for a pair, so a proposal with
  both the setup and the old name stops halfway, after the user has pressed Apply. The help of `propose` says to look again after
  such a change, but no model has tried that yet. Where: `engine/app_assistant/src/proposal.rs`. Done when a model gets a
  pair to its target without a proposal that stops.
- **The table of the tests has no errors in numbers**, only how many checks passed. To find the worst one, each test has to be
  opened. Where: `engine/page_tests/src/summary.rs`. Done when "which test is the furthest off?" can be answered from the table.
- **Some plots can't be read, or don't say what they are of.** The lumped load of Tests and the memory plot of the profiler have no
  `PlotExport`, and those of the mesh comparison have no context. Where: `engine/page_tests_3d/src/mesh_comparison.rs` has the
  latter. Done when `read_plot` finds each and says what it is of.

## In the browser

A web page can't be an MCP server, so the assistant is only in the desktop app.

- **Screen readers and browser agents get nothing from the web app.** egui makes the same tree as on the desktop, but the web part
  of eframe drops it, and a browser only knows HTML elements. So something has to keep invisible elements over the canvas that
  match the tree. [`egui-web-accesskit`](https://github.com/Spodeian/egui-web-accesskit) does, as a plugin for egui. It hasn't
  been tried here. As of December 2026, version 0.37.7 is for egui 0.37, and it handles clicks, focus and text fields
  too. But it is from November 2026, has one maintainer, and names no results with a real screen reader. To try it: only in the web
  build, with the exact version, and behind a button, as a page can't tell if a screen reader runs. Done when the size of
  the download and the time per frame while a simulation runs are measured, and each page was used with NVDA or Narrator.
- **[WebMCP](https://github.com/webmachinelearning/webmcp)** would let a page offer tools to the browser's own model. As of
  December 2026, only Chrome has it, as a trial. Where: the outline and `tools.rs` don't depend on how they are called. Done when
  `look` answers in the browser.
