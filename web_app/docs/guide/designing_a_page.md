# Designing a Page

What makes a page of the workbench easy to use, for a person, a screen reader and an AI model. These rules hold for every page.
What a page has of its own is explained on the page itself, so single pages have no docs.

How things look is in the [egui Style Guide](./egui_style_guide), where code goes in [Architecture](./architecture), and the
steps to add a page in [Contributing](./contributing#adding-a-new-workbench-page). The Via and Transmission Line pages are the
examples here. What they share is in `engine/design_runs`.

## Never block the window

Work on the CPU is a job of the [job pool](../design/web_workers), which uses threads, or Web Workers in a browser. A 3D run takes a
few steps in each frame. Both go on while another tab shows.

## Fast runs by itself, slow waits for the user

| It takes | It runs | Example |
| --- | --- | --- |
| Up to about 0.3 s | After each edit | 2D and 2.5D |
| A second or two | When the user asks, or first looks at it | 🔍 beside a size, or which sizes move a part of the via |
| Longer | When the user presses Run | 3D |

- **Measure first**, in a release build and in a browser, with the slowest design. 2.5D takes 50 to 180 ms in a browser with 16 threads.
- **Keep the last results until the new ones are there**, and only solve the newest design, so that dragging stays smooth.
  `Following` does both.
- **Say what a run costs** if that isn't what one expects. A line with loss takes up to three times as long in 3D.

## A result says which design it is of

- **All solvers of a page share one design**, so that they can be compared without copying sizes.
- **Old results stay, in grey**, with what was changed since, and a button to go back. `Status` works out which are old.
- **A setting of one solver doesn't outdate the other**, such as the size of its cells.
- **What a solver can't do is said where its numbers would be**, with the reason. The other one goes on working.

## A tab for each task

A page only has the tabs that it needs, with the same names and order everywhere:

| Tab | The question |
| --- | --- |
| **Calculator** | What is the design, and what does it give? |
| **Optimiser** | Which sizes reach the target? Only where several depend on each other, as in a via. For a line, a 🔍 beside each size is enough |
| **Measurements** | How does that change with frequency, time or a size? |
| **Workbench**, for each solver | What do the fields look like, and where does a number come from? |
| **Profiler** | What takes so long? |

**Changing the view solves nothing.** If a view needs more, it belongs in the results of the solver, where a script finds it too. The
odd and even mode of a hatched line are solved together, so switching between them is instant.

## Diagrams show how the solver works

A diagram with the real numbers explains more than a paragraph, and shows where a number goes wrong:

| Solver | Diagram | A click on a step shows |
| --- | --- | --- |
| 2.5D via | The circuit from port 1 to port 2, with the value of each part | The field behind that value, and which sizes move it |
| 2D line with hatched planes | From the impedance over solid planes, through the factors of capacitance and inductance, to that over hatched ones | The charge or current behind that factor |

- **Each step has a name, a value and a short help text.** "× 0.92" alone says nothing to a newcomer.
- **Show what was solved, and mark the rest.** One period of a hatch is solved, so it has an outline, and its copies are off at first.
- **What is selected is selected everywhere**: in the diagram, the tables and the drawing.

## Editing

- **A value that follows another is grey.** Editing it makes it the user's own, and a button gives that up again.
- **Two fields for the same size say so**, such as an antipad and its gap. Otherwise somebody sets one and puts the other back.
- **Sizes that don't fit together are outlined, with the reason.** The rule is in the design, so a script gets the same answer.
- **Finding one size changes it at once**, and says what it was, what it is, and whether that is enough. Tuning several leaves the
  design alone until the user applies the result.

## A page explains itself

No page is described a second time for AI models. The [assistant](../design/assistant) reads the names, values and help texts that
egui collects for screen readers, so a new page works with it if:

1. **Every input has a name**: `labelled_by` the label beside it, or else `accessible_name`. An icon alone has one in words, which
   says what it acts on: "Move L1 down".
2. **Every setting has a help text** that says what it is, and what a larger or smaller value does. `setting_row` asks for one. In a
   table, `name_cell` takes that of the column.
3. **What is drawn by hand says what it shows**, with `describe_view`. A diagram is nothing to somebody who can't see it.
4. **A solver reports its state**, with `report_solver`. `Following` and `Lazy3d` already do.
5. **The page keeps its design** with `keep_state` at the start of its `ui`, so that Undo is exact. Without it, the user can't let a
   model go on without asking.
6. **A plot has its sections, helper lines and context** in its `PlotExport`.

If a page needs a doc to be understood, first try a better name, a help text or a diagram. Why a solver works the way it does
belongs in the [design docs](../design/).

## Check it

- **`gpu_every_page_has_names`** in `engine/workbench_app/tests/assistant.rs` opens every tab of every page. It fails if a control has
  no name, or an input of a Calculator no help text. It can't tell whether a text is any good.
- **Look at it** in both themes and in a narrow window, which works [without opening the app](./egui_style_guide#_9-visual-inspection-iterating-on-ui).
- **Let somebody try it who doesn't know it.** A small AI model can: give it a task as a user would, and
  [read where it stumbles](./testing#trials-with-a-model).
