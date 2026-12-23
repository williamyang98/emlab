# PCB Import

The importer and its page, in `engine/pcb_import`.

## Importing a file can crash the app

**Some files make the importer panic instead of failing with a message.** On the website that ends the whole
workbench, not only this page.

A file that the parsers reject with a `PcbImportError` is fine: `PcbImportPage` shows it in red under "Board Source".
These cases panic before they get that far. They were found by loading damaged copies of the files in
`engine/pcb_import/tests/fixtures/via_2_layer_differential/output`:

| Input | Where | Cause |
| --- | --- | --- |
| A character that is not ASCII in a word, such as `X10é5Y0D01*` | `parse_xyijd` in `engine/pcb_import/src/gerber.rs` | It walks over bytes, then slices the `str` in the middle of the character |
| The same after an `X` or `Y` in a drill file (from reading the code, not reproduced) | `parse_excellon_xy` in `engine/pcb_import/src/excellon.rs` | The same loop |
| A format that isn't digits, such as `%FSLAX.5Y45*%` | `parse_fs` in `engine/pcb_import/src/gerber.rs` | `byte - b'0'` overflows. A release build doesn't panic there, but goes on with a wrong format |
| A rounded pad with a negative corner radius | The two `clamp(0.0, ...)` calls on the corner radius in `engine/pcb_import/src/geometry.rs` | `clamp` panics when its maximum is below its minimum |

The first one doesn't need a damaged board. "Open Gerber Files…" on the website and dropped files have no filter by
type, and `load_gerber_bundle` reads every file it doesn't know as Gerber. So picking a whole folder that also has a
report or a schematic with a `°` or `é` in it is enough.

**To do**

- Return a `PcbImportError` that names the file for each case above, and check sizes and radii where they are read.
- Skip files that are not Gerber, drill or job files, and list them in "Import Audit".
- Make a failed import hard to miss: a toast or a dialog that names the file and the reason, and keep the board that
  was open. Use one shared widget, so that other pages can report failures in the same way.

**Done when**

- Each input above gives an error message, in a test in `engine/pcb_import/tests/`.
- A test that loads cut off and altered copies of the fixture files finds no panic.
- On the website, picking a text file that is not a board shows the message, and the page still works.
