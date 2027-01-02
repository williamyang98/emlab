# The inverted-F antenna of Texas Instruments

The reflection of a 2.4 GHz antenna made of copper on a board, **measured** on a demonstration board.

- **Sources:** Texas Instruments, "2.4-GHz Inverted F Antenna", application report
  [SWRU120D](https://www.ti.com/lit/pdf/swru120), 2007, revised in January 2019: the sizes in Figure 1-1 and Table 1-1, S11 in
  Figure 2-8, and the gain in Table 3-1. And the user manual of the board,
  [SWRU125](https://www.ti.com/lit/pdf/swru125), for the photo in its Figure 1
- **Licence:** all rights reserved, and TI only allows using the report for work with its own products. So there is no figure,
  text or file of it here, only sizes and results, quoted with their source.

## What was measured

S11 at the feed of the antenna from 2 to 3 GHz, on the CC2430DB board. `case.json` has what we read off Figure 2-8, from the
pixels of its curve, to about 0.1 dB and 2 MHz. The gain of 3.3 dBi is printed, and is the largest of the three planes that
were measured.

There is a second, weak dip at 2.2 GHz, where S11 stays at about −10 dB. So the lower end of the band depends on tenths of a dB.
We don't have that dip. It could be from a part or a cable on the board, as our ground is empty.

## The board

The copper of the antenna is in `ti_swru120` in `engine/antenna_3d/src/inverted_f.rs`, and the board in
`InvertedFConfig::ti_cc2430db`.

| What | Value | Known from |
| --- | --- | --- |
| Sizes of the antenna | 25.58 × 6.91 mm | Printed, Table 1-1 |
| Slanted piece of the feed | 0.46 mm wide, with a corner instead of the slant | **Simplified by us**. Its size isn't in the table |
| Leg to the ground | 3.2 mm wide, where the original has two tabs with 0.8 mm between them | **Simplified by us**. Their sizes aren't in the table |
| Thickness | 1 mm of FR4 | Printed |
| Board | 47.8 × 97.3 mm | **Measured by us in the photo** |
| Place of the antenna | At one end, 2.6 mm from the side, with its grounded end at the corner | **Measured by us in the photo** |
| FR4 | εr 4.4, loss tangent 0.02 | **Assumed by us** |
| Ground | On both sides, connected along its edge, and nothing else on the board | **Assumed by us** |
| Copper | Without thickness, and as rough as a standard foil (Rz 5 µm) | **Assumed by us** |

The pin headers in the photo have a pitch of 2.54 mm, which gives its scale. With it, the antenna is 25.5 mm long and its end of
the board without ground is 7.5 mm, where the report has 25.58 and 7.52 mm.

## What the assumptions change

Our 3D solver with one thing changed at a time, from copper without loss. The dip was measured at 2.423 GHz.

| Change | Dip |
| --- | ---: |
| None | 2.385 GHz |
| εr 4.2 or 4.6 | 2.404 or 2.365 GHz |
| No loss in the FR4 | 2.396 GHz |
| Loss in the copper, as we have it now | 2.381 GHz |
| A board 2 mm narrower, or 3.8 mm shorter | 2.396 or 2.385 GHz |
| Cells of 0.5 mm instead of 0.8 mm | 2.373 GHz |

With ground only below the board, the dip was about 3 % lower, in a trial with a coarser model. So what we don't know about the
board is worth 1 to 3 %, which is as much as our result is off. Don't adjust a solver until it fits these numbers.

## What we don't know

- How many layers the board has, and where its ground has gaps
- How the cable was connected, which acts as more ground, and if the batteries were in
- How many boards were measured

## Good for

**Where the antenna resonates and how wide its band is.** The gain says little, as it was measured with the radio chip of the board
as the source, and includes its losses. We only compare it with our directivity.
