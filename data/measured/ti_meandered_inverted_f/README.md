# The meandered inverted-F antenna of Texas Instruments

The reflection of a small 2.4 GHz antenna made of copper, **measured** on the board of a USB stick.

- **Sources:** Texas Instruments, Audun Andersen, "Small Size 2.4 GHz PCB antenna", application note AN043,
  [SWRA117D](https://www.ti.com/lit/pdf/swra117): the sizes in Figure 3 and Table 1, and S11 in Figure 4. And the user's guide
  of the USB stick, [SWRU082B](https://www.ti.com/lit/pdf/swru082), for the photo in its Figure 7
- **Licence:** all rights reserved. So there is no figure, text or file of it here, only sizes and results, quoted with their
  source.

## What was measured

S11 at the feed of the antenna from 2 to 3 GHz, through a cable that was soldered to it. `case.json` has what we read off Figure
4, from the pixels of its curves, to about 0.1 dB and 2 MHz. There are two curves of the bare board, without a computer:

| | Dip | Below −10 dB |
| --- | --- | --- |
| Without the strip for the test pins | 2.494 GHz, −18.7 dB | 2.410 to 2.567 GHz |
| With it | 2.477 GHz, −24.2 dB | 2.347 to 2.590 GHz |

**We compare with the first one**, as our board doesn't have that strip. The second one is the curve that the note uses
everywhere else. The note says that another place of the cable moves the dip by 5 to 10 MHz and by 3 to 4 dB.

## The board

The copper of the antenna is `MeanderedArm::ti_an043` in `engine/antenna_3d/src/inverted_f.rs`, and the board is
`InvertedFConfig::ti_cc2511_dongle`.

| What | Value | Known from |
| --- | --- | --- |
| Sizes of the antenna | 14.4 × 4.9 mm above the ground | Printed, Table 1 |
| Width of the board, and the gaps around the antenna | 15.2 mm | Printed, Table 1 |
| Length of the ground | 35.1 mm | **Measured by us in the photo** |
| USB plug | 14.7 mm more of the same ground, where the original has a metal box of 12 × 4.5 mm | **Simplified by us**. Its length is measured in the photo |
| Thickness | 1 mm of FR4 | **Assumed by us**. In TI's forum, customers quote layers of 0.25, 0.5 and 0.25 mm, which we only saw in the excerpt of a search |
| FR4 | εr 4.4, loss tangent 0.02 | **Assumed by us** |
| Legs | They reach 1 mm over the ground, where the original has 0.5 mm | **Simplified by us** |
| Ground | On both sides, connected along its edge, with a gap of 0.3 mm beside the feed | **Assumed by us** |
| Copper | Without thickness, and as rough as a standard foil (Rz 5 µm) | **Assumed by us** |

The soldered pins in the photo are 2.54 mm apart, which gives its scale. With it, the end of the board without ground is 5.2 mm,
as in the table.

## What the assumptions change

Our 3D solver with one thing changed at a time.

| Change | Dip |
| --- | ---: |
| None | 2.477 GHz |
| A board of 0.8 or 1.2 mm | 2.571 or 2.409 GHz |
| εr 4.2 or 4.6 | 2.508 or 2.442 GHz |
| No USB plug | 2.332 GHz |
| Cells at the edges of 0.12 or 0.3 mm instead of 0.2 mm | 2.463 or 2.459 GHz |

So what we don't know is worth about 4 %, and **that we are closer than that is partly luck**. The thickness matters the most.
Don't adjust a solver until it fits these numbers.

## What we don't know

- How thick the board is. The files of the reference design (SWRC062) would say it
- How the cable was led, which acts as more ground
- How many boards were measured

The user's guide also has a largest gain of 5.3 dBi, without how it was measured. We get 2.7 dBi, and no antenna of this size
should have much more, so we don't compare it.

## Good for

**Where a folded antenna resonates and how wide its band is**, to about 4 %.
