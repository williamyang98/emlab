# Workbench fonts

Both fonts are under the SIL Open Font License 1.1; the licence of each sits next to it.

| File | Source | Changes |
| --- | --- | --- |
| `Inter-Regular.ttf` | Inter v4.1 release (`extras/ttf/Inter-Regular.ttf`), github.com/rsms/inter | Private Use Area code points (U+E000–U+F8FF) removed from the `cmap` |
| `JetBrainsMono-Regular.ttf` | github.com/JetBrains/JetBrainsMono (`fonts/ttf`) | None |

## Why Inter has no Private Use Area code points

Inter maps its own glyphs to Private Use Area code points such as U+E037, U+E044 and U+E047,
which are also Material Symbols' play, skip-next and stop icons. Inter comes first in the
proportional font family, so it would win and the icons would show Inter's glyphs. Only the
`cmap` entries were removed (the glyph outlines are untouched and simply unreachable), with
fontTools:

```python
from fontTools.ttLib import TTFont

font = TTFont("Inter-Regular.ttf")
for table in font["cmap"].tables:
    table.cmap = {cp: g for cp, g in table.cmap.items() if not 0xE000 <= cp <= 0xF8FF}
font.save("Inter-Regular.ttf")
```

`theme::tests::inter_leaves_the_private_use_area_to_the_icons` fails if a replacement Inter
maps any of those code points again.
