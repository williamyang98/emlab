# One Page for Vias

A plan, with the first three of its four [steps](#steps) built. The pages Via 2.5D and Via 3D become one page, **Via**,
with one design and the results of both solvers beside each other.

**Why.** Both pages already edit the same `ViaConfig` with the same panels, but each has its own copy of the design, and
even starts with a different via. To compare the solvers, you copy the design over and switch between pages. And a
comparison is needed: for the via below, the first that Via 2.5D shows, the worst $S_{11}$ is −8.5 dB in 2.5D and
−17.1 dB in 3D.

## The page

<svg class="mock" viewBox="0 0 860 520" role="img" aria-label="Mock-up of the Via page: one view bar, the stackup and parameters as today, and at the right one table with the results of 2.5D and 3D beside each other">
<rect class="panel" x="0" y="0" width="860" height="520"/>
<rect class="panel" x="0" y="0" width="860" height="28"/>
<text class="on" x="12" y="18.5">Calculator</text>
<rect class="acc" x="10" y="25" width="62" height="3"/>
<text class="m" x="92" y="18.5">Optimiser</text>
<text class="m" x="166" y="18.5">Parameter Search</text>
<text class="m" x="282" y="18.5">Measurements</text>
<text class="m" x="374" y="18.5">2.5D Workbench</text>
<text class="m" x="478" y="18.5">3D Workbench</text>
<text class="m" x="570" y="18.5">Profiler</text>
<line class="ln" x1="0" y1="28" x2="860" y2="28"/>
<rect class="tb" x="0" y="28" width="196" height="24"/>
<text class="h" x="10" y="44.5">Stackup</text>
<rect class="field" x="10" y="60" width="176" height="20" rx="4"/>
<text class="t" x="18" y="74">4-layer, through-hole</text>
<rect class="row" x="10" y="88" width="176" height="18" rx="4"/>
<rect class="cu" x="15" y="91" width="4" height="12" rx="1"/>
<text class="t" x="26" y="101">L0  Sig + GND</text>
<rect class="row" x="10" y="109" width="176" height="18" rx="4"/>
<rect class="di" x="15" y="112" width="4" height="12" rx="1"/>
<text class="t" x="26" y="122">L1  Dielectric</text>
<rect class="row" x="10" y="130" width="176" height="18" rx="4"/>
<rect class="cu" x="15" y="133" width="4" height="12" rx="1"/>
<text class="t" x="26" y="143">L2  Ground</text>
<rect class="row" x="10" y="151" width="176" height="18" rx="4"/>
<rect class="di" x="15" y="154" width="4" height="12" rx="1"/>
<text class="t" x="26" y="164">L3  Dielectric</text>
<rect class="row" x="10" y="172" width="176" height="18" rx="4"/>
<rect class="cu" x="15" y="175" width="4" height="12" rx="1"/>
<text class="t" x="26" y="185">L4  Ground</text>
<rect class="row" x="10" y="193" width="176" height="18" rx="4"/>
<rect class="di" x="15" y="196" width="4" height="12" rx="1"/>
<text class="t" x="26" y="206">L5  Dielectric</text>
<rect class="row" x="10" y="214" width="176" height="18" rx="4"/>
<rect class="cu" x="15" y="217" width="4" height="12" rx="1"/>
<text class="t" x="26" y="227">L6  Sig + GND</text>
<rect class="well" x="10" y="244" width="176" height="266" rx="4"/>
<text class="m" x="98" y="372" text-anchor="middle">3D preview</text>
<rect class="tb" x="196" y="28" width="324" height="24"/>
<text class="h" x="206" y="44.5">Parameters</text>
<text class="s" x="206" y="72">Top prepreg (mm)</text>
<text class="m" x="208" y="93">H1</text>
<rect class="field" x="230" y="79" width="92" height="20" rx="4"/>
<text class="t" x="276" y="93" text-anchor="middle">0.20</text>
<text class="s" x="364" y="72">Dielectric constant</text>
<text class="m" x="366" y="93">ER1</text>
<rect class="field" x="388" y="79" width="92" height="20" rx="4"/>
<text class="t" x="434" y="93" text-anchor="middle">4.40</text>
<text class="s" x="206" y="116">Core height (mm)</text>
<text class="m" x="208" y="137">H3</text>
<rect class="field" x="230" y="123" width="92" height="20" rx="4"/>
<text class="t" x="276" y="137" text-anchor="middle">1.20</text>
<text class="s" x="364" y="116">Trace width (mm)</text>
<text class="m" x="366" y="137">W0</text>
<rect class="field" x="388" y="123" width="92" height="20" rx="4"/>
<text class="t" x="434" y="137" text-anchor="middle">0.32</text>
<rect class="tb" x="196" y="162" width="324" height="24"/>
<text class="h" x="206" y="178.5">Via</text>
<text class="s" x="206" y="206">Barrel radius (mm)</text>
<text class="m" x="208" y="227">Rb</text>
<rect class="field" x="230" y="213" width="92" height="20" rx="4"/>
<text class="t" x="276" y="227" text-anchor="middle">0.15</text>
<text class="s" x="364" y="206">Pad diameter (mm)</text>
<text class="m" x="366" y="227">Dp</text>
<rect class="field" x="388" y="213" width="92" height="20" rx="4"/>
<text class="t" x="434" y="227" text-anchor="middle">0.60</text>
<text class="s" x="206" y="250">Antipad radius (mm)</text>
<text class="m" x="208" y="271">Ra</text>
<rect class="field" x="230" y="257" width="92" height="20" rx="4"/>
<text class="t" x="276" y="271" text-anchor="middle">0.50</text>
<text class="s" x="364" y="250">Return ring (mm)</text>
<text class="m" x="366" y="271">Rc</text>
<rect class="field" x="388" y="257" width="92" height="20" rx="4"/>
<text class="t" x="434" y="271" text-anchor="middle">1.00</text>
<text class="m" x="358" y="306" text-anchor="middle">…</text>
<rect class="tb" x="196" y="318" width="324" height="24"/>
<text class="h" x="206" y="334.5">2.5D Mesher</text>
<text class="s" x="206" y="362">Cell size (mm)</text>
<text class="m" x="208" y="383"></text>
<rect class="field" x="230" y="369" width="92" height="20" rx="4"/>
<text class="t" x="276" y="383" text-anchor="middle">0.025</text>
<text class="s" x="364" y="362">Largest cell (mm)</text>
<text class="m" x="366" y="383"></text>
<rect class="field" x="388" y="369" width="92" height="20" rx="4"/>
<text class="t" x="434" y="383" text-anchor="middle">0.25</text>
<rect class="tb" x="196" y="404" width="324" height="24"/>
<text class="h" x="206" y="420.5">3D Mesher</text>
<text class="s" x="206" y="448">Cell size (mm)</text>
<text class="m" x="208" y="469"></text>
<rect class="field" x="230" y="455" width="92" height="20" rx="4"/>
<text class="t" x="276" y="469" text-anchor="middle">0.10</text>
<text class="s" x="364" y="448">Smallest z step (mm)</text>
<text class="m" x="366" y="469"></text>
<rect class="field" x="388" y="455" width="92" height="20" rx="4"/>
<text class="t" x="434" y="469" text-anchor="middle">0.05</text>
<text class="m" x="358" y="500" text-anchor="middle">…</text>
<line class="ln" x1="196" y1="28" x2="196" y2="520"/>
<line class="ln" x1="520" y1="28" x2="520" y2="520"/>
<rect class="tb" x="520" y="28" width="340" height="24"/>
<text class="h" x="530" y="44.5">Impedance</text>
<rect class="chip ok" x="746.5" y="32" width="105.5" height="16" rx="4"/>
<text class="s ok" x="799.25" y="43.5" text-anchor="middle">Both up to date</text>
<text class="t" x="530" y="71">Z0 target</text>
<rect class="field" x="790" y="57" width="60" height="20" rx="4"/>
<text class="t" x="820" y="71" text-anchor="middle">50.0 Ω</text>
<text class="k25" x="762" y="98" text-anchor="end">2.5D</text>
<text class="k3" x="850" y="98" text-anchor="end">3D</text>
<line class="ln" x1="530" y1="104" x2="850" y2="104"/>
<text class="t" x="530" y="120">TDR min / max</text>
<text class="v" x="762" y="120" text-anchor="end">45.0 / 57.2 Ω</text>
<text class="v" x="850" y="120" text-anchor="end">47.0 / 52.9 Ω</text>
<text class="t" x="530" y="139">Entry / exit</text>
<text class="v" x="762" y="139" text-anchor="end">50.0 / 50.2 Ω</text>
<text class="v" x="850" y="139" text-anchor="end">48.4 / 48.5 Ω</text>
<text class="t" x="530" y="158">Worst |S11| ≤ 20 GHz</text>
<text class="v" x="762" y="158" text-anchor="end">−8.5 dB</text>
<text class="v" x="850" y="158" text-anchor="end">−17.1 dB</text>
<text class="t" x="530" y="177">Worst |S21| ≤ 20 GHz</text>
<text class="v" x="762" y="177" text-anchor="end">−1.87 dB</text>
<text class="v" x="850" y="177" text-anchor="end">−0.20 dB</text>
<text class="t" x="530" y="196">Core alone</text>
<text class="v" x="762" y="196" text-anchor="end">70.7 Ω</text>
<text class="m" x="850" y="196" text-anchor="end">—</text>
<text class="w" x="530" y="221">⚠ 2.5D: only 2 return vias, so it leaves out resonances</text>
<text class="w" x="542" y="235">between the planes. Check with 3D.</text>
<rect class="btn" x="768" y="249" width="82" height="20" rx="4"/>
<text class="t" x="809" y="263" text-anchor="middle">▶ Run 3D</text>
<text class="m" x="530" y="263">Cells of 0.10 mm</text>
<rect class="tb" x="520" y="281" width="340" height="24"/>
<text class="h" x="530" y="297.5">TDR Preview</text>
<text class="on" x="850" y="297" text-anchor="end">Full plots</text>
<rect class="well" x="554" y="315" width="290" height="185"/>
<line class="grid" x1="554" y1="469.167" x2="844" y2="469.167"/>
<text class="s m" x="549" y="472.667" text-anchor="end">45</text>
<line class="goal" x1="554" y1="417.778" x2="844" y2="417.778"/>
<text class="s m" x="549" y="421.278" text-anchor="end">50</text>
<line class="grid" x1="554" y1="366.389" x2="844" y2="366.389"/>
<text class="s m" x="549" y="369.889" text-anchor="end">55</text>
<line class="grid" x1="588.118" y1="315" x2="588.118" y2="500"/>
<text class="s m" x="588.118" y="512" text-anchor="middle">0</text>
<line class="grid" x1="673.412" y1="315" x2="673.412" y2="500"/>
<text class="s m" x="673.412" y="512" text-anchor="middle">100</text>
<line class="grid" x1="758.706" y1="315" x2="758.706" y2="500"/>
<text class="s m" x="758.706" y="512" text-anchor="middle">200</text>
<text class="s m" x="844" y="512" text-anchor="end">ps</text>
<polyline class="c25" points="559.0,417.8 560.1,417.8 561.1,417.8 562.2,417.8 563.3,417.8 564.3,417.8 565.4,417.8 566.5,417.8 567.5,417.8 568.6,417.8 569.7,417.8 570.7,417.8 571.8,417.8 572.9,417.8 573.9,417.8 575.0,417.8 576.0,417.8 577.1,417.8 578.2,417.8 579.2,417.8 580.3,417.8 581.4,417.8 582.4,417.8 583.5,417.8 584.6,417.8 585.6,417.8 586.7,417.8 587.8,417.8 588.8,417.8 589.9,417.8 591.0,417.8 592.0,417.8 593.1,417.8 594.2,417.8 595.2,417.8 596.3,417.8 597.4,417.8 598.4,417.8 599.5,417.8 600.6,417.8 601.6,417.8 602.7,417.8 603.8,417.8 604.8,417.8 605.9,417.8 607.0,417.8 608.0,417.8 609.1,417.8 610.2,417.8 611.2,417.8 612.3,417.8 613.4,417.8 614.4,417.8 615.5,417.8 616.6,417.8 617.6,417.8 618.7,417.8 619.8,417.8 620.8,417.8 621.9,417.8 623.0,417.8 624.0,417.8 625.1,417.8 626.2,417.8 627.2,417.8 628.3,417.8 629.4,417.8 630.4,417.9 631.5,417.9 632.6,417.9 633.6,418.0 634.7,418.2 635.8,418.4 636.8,418.7 637.9,419.1 639.0,419.7 640.0,420.6 641.1,421.7 642.2,423.2 643.2,425.2 644.3,427.5 645.4,430.4 646.4,433.8 647.5,437.6 648.5,441.9 649.6,446.5 650.7,451.2 651.7,455.8 652.8,460.0 653.9,463.7 654.9,466.6 656.0,468.3 657.1,468.8 658.1,467.6 659.2,464.7 660.3,460.1 661.3,453.6 662.4,445.4 663.5,435.6 664.5,424.5 665.6,412.2 666.7,399.5 667.7,386.7 668.8,374.6 669.9,363.7 670.9,354.8 672.0,348.1 673.1,344.3 674.1,343.6 675.2,345.7 676.3,350.7 677.3,358.0 678.4,367.1 679.5,377.4 680.5,388.2 681.6,399.1 682.7,409.4 683.7,418.8 684.8,427.1 685.9,434.2 686.9,439.9 688.0,444.2 689.1,447.3 690.1,449.1 691.2,449.9 692.3,449.9 693.3,449.2 694.4,447.9 695.5,446.0 696.5,443.9 697.6,441.4 698.7,438.7 699.7,436.0 700.8,433.3 701.9,430.5 702.9,428.0 704.0,425.5 705.1,423.3 706.1,421.3 707.2,419.5 708.3,418.1 709.3,416.9 710.4,415.9 711.5,415.1 712.5,414.6 713.6,414.2 714.7,414.0 715.7,414.0 716.8,414.0 717.9,414.1 718.9,414.3 720.0,414.5 721.0,414.7 722.1,415.0 723.2,415.3 724.2,415.6 725.3,415.9 726.4,416.2 727.4,416.5 728.5,416.8 729.6,417.0 730.6,417.2 731.7,417.3 732.8,417.4 733.8,417.5 734.9,417.6 736.0,417.7 737.0,417.7 738.1,417.7 739.2,417.7 740.2,417.7 741.3,417.7 742.4,417.7 743.4,417.7 744.5,417.6 745.6,417.6 746.6,417.6 747.7,417.5 748.8,417.5 749.8,417.5 750.9,417.5 752.0,417.5 753.0,417.4 754.1,417.4 755.2,417.4 756.2,417.4 757.3,417.4 758.4,417.4 759.4,417.4 760.5,417.4 761.6,417.4 762.6,417.4 763.7,417.4 764.8,417.5 765.8,417.5 766.9,417.5 768.0,417.5 769.0,417.5 770.1,417.5 771.2,417.5 772.2,417.5 773.3,417.5 774.4,417.5 775.4,417.5 776.5,417.5 777.6,417.5 778.6,417.5 779.7,417.5 780.8,417.6 781.8,417.6 782.9,417.6 784.0,417.6 785.0,417.6 786.1,417.6 787.2,417.6 788.2,417.6 789.3,417.6 790.4,417.6 791.4,417.6 792.5,417.6 793.5,417.6 794.6,417.6 795.7,417.6 796.7,417.6 797.8,417.6 798.9,417.6 799.9,417.6 801.0,417.6 802.1,417.6 803.1,417.6 804.2,417.6 805.3,417.6 806.3,417.6 807.4,417.6 808.5,417.6 809.5,417.6 810.6,417.6 811.7,417.6 812.7,417.6 813.8,417.6 814.9,417.6 815.9,417.6 817.0,417.6 818.1,417.6 819.1,417.6 820.2,417.6 821.3,417.6 822.3,417.6 823.4,417.6 824.5,417.6 825.5,417.6 826.6,417.6 827.7,417.6 828.7,417.6 829.8,417.6 830.9,417.6 831.9,417.6 833.0,417.7 834.1,417.7 835.1,417.7 836.2,417.7 837.3,417.7 838.3,417.7 839.4,417.7 840.5,417.7 841.5,417.7 842.6,417.7 843.7,417.7"/>
<polyline class="c3" points="554.2,417.8 554.5,417.8 554.7,417.8 554.9,417.8 555.2,417.8 555.5,417.8 555.7,417.8 555.9,417.8 556.2,417.8 556.4,417.8 556.7,417.8 556.9,417.8 557.2,417.8 557.4,417.8 557.7,417.8 557.9,417.8 558.2,417.8 558.4,417.8 558.7,417.8 558.9,417.8 559.2,417.8 559.4,417.8 559.7,417.8 559.9,417.8 560.2,417.8 560.4,417.8 560.7,417.8 560.9,417.8 561.2,417.8 561.4,417.8 561.7,417.8 561.9,417.8 562.2,417.8 562.4,417.8 562.7,417.8 562.9,417.8 563.2,417.8 563.4,417.8 563.7,417.8 563.9,417.8 564.2,417.8 564.4,417.8 564.7,417.8 564.9,417.8 565.2,417.8 565.4,417.8 565.7,417.8 565.9,417.8 566.2,417.8 566.4,417.8 566.7,417.8 566.9,417.8 567.2,417.8 567.4,417.8 567.7,417.9 567.9,417.9 568.2,417.9 568.4,417.9 568.7,417.9 568.9,417.9 569.2,417.9 569.4,417.9 569.7,417.9 569.9,417.9 570.2,417.9 570.4,417.9 570.7,418.0 570.9,418.0 571.2,418.0 571.4,418.0 571.7,418.0 571.9,418.0 572.2,418.1 572.4,418.1 572.7,418.1 572.9,418.1 573.2,418.2 573.4,418.2 573.7,418.2 573.9,418.3 574.2,418.3 574.4,418.3 574.7,418.4 574.9,418.4 575.2,418.4 575.4,418.5 575.7,418.5 575.9,418.6 576.2,418.6 576.4,418.7 576.7,418.8 576.9,418.8 577.2,418.9 577.4,419.0 577.7,419.0 577.9,419.1 578.2,419.2 578.4,419.2 578.7,419.3 578.9,419.4 579.2,419.5 579.4,419.6 579.7,419.7 579.9,419.8 580.2,419.9 580.4,420.0 580.7,420.1 580.9,420.2 581.2,420.3 581.4,420.4 581.7,420.6 581.9,420.7 582.2,420.9 582.4,421.0 582.7,421.1 582.9,421.2 583.2,421.4 583.4,421.5 583.7,421.6 583.9,421.8 584.2,421.9 584.4,422.0 584.7,422.2 584.9,422.3 585.2,422.5 585.4,422.6 585.7,422.8 585.9,422.9 586.2,423.1 586.4,423.2 586.7,423.4 586.9,423.5 587.2,423.7 587.4,423.8 587.7,424.0 587.9,424.1 588.2,424.4 588.4,424.6 588.7,424.7 588.9,424.9 589.2,425.0 589.4,425.2 589.7,425.4 589.9,425.5 590.2,425.7 590.4,425.8 590.7,426.0 590.9,426.1 591.2,426.3 591.4,426.5 591.6,426.6 591.9,426.8 592.2,426.9 592.4,427.1 592.6,427.3 592.9,427.4 593.1,427.6 593.4,427.7 593.7,428.0 593.9,428.1 594.1,428.3 594.4,428.4 594.7,428.6 594.9,428.7 595.1,428.9 595.4,429.0 595.6,429.2 595.9,429.3 596.1,429.5 596.4,429.6 596.6,429.8 596.9,429.9 597.1,430.0 597.4,430.2 597.6,430.3 597.9,430.5 598.1,430.6 598.4,430.7 598.6,430.8 598.9,431.0 599.1,431.1 599.4,431.2 599.6,431.3 599.9,431.6 600.1,431.7 600.4,431.8 600.6,431.9 600.9,432.0 601.1,432.1 601.4,432.2 601.6,432.3 601.9,432.4 602.1,432.5 602.4,432.6 602.6,432.7 602.9,432.8 603.1,432.8 603.4,432.9 603.6,433.0 603.9,433.1 604.1,433.1 604.4,433.2 604.6,433.3 604.9,433.3 605.1,433.4 605.4,433.5 605.6,433.5 605.9,433.6 606.1,433.6 606.4,433.7 606.6,433.7 606.9,433.8 607.1,433.8 607.4,433.8 607.6,433.9 607.9,433.9 608.1,434.0 608.4,434.0 608.6,434.0 608.9,434.0 609.1,434.1 609.4,434.1 609.6,434.1 609.9,434.1 610.1,434.2 610.4,434.2 610.6,434.2 610.9,434.2 611.1,434.2 611.4,434.3 611.6,434.3 611.9,434.3 612.1,434.3 612.4,434.3 612.6,434.3 612.9,434.3 613.1,434.3 613.4,434.3 613.6,434.4 613.9,434.4 614.1,434.4 614.4,434.4 614.6,434.4 614.9,434.4 615.1,434.4 615.4,434.4 615.6,434.4 615.9,434.4 616.1,434.4 616.4,434.4 616.6,434.4 616.9,434.4 617.1,434.4 617.4,434.4 617.6,434.4 617.9,434.4 618.1,434.4 618.4,434.4 618.6,434.4 618.9,434.4 619.1,434.4 619.4,434.4 619.6,434.4 619.9,434.4 620.1,434.4 620.4,434.4 620.6,434.4 620.9,434.4 621.1,434.4 621.4,434.4 621.6,434.4 621.9,434.4 622.1,434.4 622.4,434.4 622.6,434.4 622.9,434.4 623.1,434.4 623.4,434.4 623.6,434.4 623.9,434.4 624.1,434.4 624.4,434.4 624.6,434.4 624.9,434.4 625.1,434.4 625.4,434.4 625.6,434.4 625.9,434.4 626.1,434.4 626.4,434.4 626.6,434.4 626.9,434.4 627.1,434.4 627.4,434.4 627.6,434.4 627.9,434.4 628.1,434.4 628.4,434.4 628.6,434.3 628.9,434.3 629.1,434.3 629.3,434.3 629.6,434.3 629.9,434.3 630.1,434.3 630.4,434.3 630.6,434.3 630.9,434.3 631.1,434.3 631.4,434.3 631.6,434.2 631.8,434.2 632.1,434.2 632.4,434.2 632.6,434.2 632.8,434.2 633.1,434.2 633.3,434.2 633.6,434.1 633.8,434.1 634.1,434.1 634.3,434.1 634.6,434.1 634.8,434.1 635.1,434.0 635.3,434.0 635.6,434.0 635.8,434.0 636.1,434.0 636.3,433.9 636.6,433.9 636.8,433.9 637.1,433.9 637.3,433.8 637.6,433.8 637.8,433.8 638.1,433.8 638.3,433.7 638.6,433.7 638.8,433.7 639.1,433.6 639.3,433.6 639.6,433.6 639.8,433.5 640.1,433.5 640.3,433.5 640.6,433.4 640.8,433.4 641.1,433.4 641.3,433.3 641.6,433.3 641.8,433.3 642.1,433.2 642.3,433.2 642.6,433.2 642.8,433.1 643.1,433.1 643.3,433.0 643.6,433.0 643.8,433.0 644.1,433.0 644.3,432.9 644.6,432.9 644.8,432.9 645.1,432.9 645.3,432.8 645.6,432.8 645.8,432.8 646.1,432.8 646.3,432.8 646.6,432.8 646.8,432.8 647.1,432.8 647.3,432.8 647.6,432.8 647.8,432.8 648.1,432.8 648.3,432.8 648.6,432.8 648.8,432.9 649.1,432.9 649.3,433.0 649.6,433.0 649.8,433.0 650.1,433.1 650.3,433.1 650.6,433.2 650.8,433.3 651.1,433.3 651.3,433.4 651.6,433.5 651.8,433.6 652.1,433.6 652.3,433.7 652.6,433.8 652.8,433.9 653.1,433.9 653.3,434.0 653.6,434.1 653.8,434.1 654.1,434.2 654.3,434.3 654.6,434.3 654.8,434.3 655.1,434.4 655.3,434.4 655.6,434.4 655.8,434.4 656.1,434.3 656.3,434.3 656.6,434.2 656.8,434.1 657.1,434.0 657.3,433.9 657.6,433.8 657.8,433.6 658.1,433.4 658.3,433.1 658.6,432.9 658.8,432.5 659.1,432.2 659.3,431.8 659.6,431.3 659.8,430.9 660.1,430.4 660.3,429.9 660.6,429.3 660.8,428.7 661.1,428.1 661.3,427.3 661.6,426.6 661.8,425.8 662.1,425.0 662.3,424.1 662.6,423.2 662.8,422.3 663.1,421.4 663.3,420.3 663.6,419.3 663.8,418.2 664.1,417.2 664.3,416.0 664.6,414.8 664.8,413.7 665.1,412.4 665.3,411.2 665.6,410.1 665.8,408.8 666.1,407.5 666.3,406.3 666.6,405.0 666.8,403.8 667.1,402.7 667.3,401.4 667.6,400.3 667.8,399.1 668.1,397.9 668.3,396.9 668.5,395.9 668.8,394.9 669.1,393.9 669.3,393.0 669.5,392.2 669.8,391.4 670.1,390.6 670.3,390.0 670.5,389.5 670.8,389.0 671.0,388.6 671.3,388.3 671.6,388.0 671.8,387.9 672.0,387.8 672.3,387.8 672.6,387.9 672.8,388.1 673.0,388.4 673.3,388.8 673.5,389.3 673.8,389.8 674.0,390.4 674.3,391.3 674.5,392.1 674.8,392.9 675.0,393.9 675.3,395.0 675.5,396.1 675.8,397.3 676.0,398.6 676.3,399.9 676.5,401.2 676.8,402.7 677.0,404.1 677.3,405.5 677.5,407.1 677.8,408.7 678.0,410.3 678.3,411.9 678.5,413.6 678.8,415.1 679.0,416.8 679.3,418.4 679.5,420.0 679.8,421.7 680.0,423.2 680.3,424.9 680.5,426.4 680.8,427.8 681.0,429.4 681.3,430.8 681.5,432.3 681.8,433.6 682.0,434.9 682.3,436.2 682.5,437.4 682.8,438.5 683.0,439.7 683.3,440.7 683.5,441.7 683.8,442.7 684.0,443.5 684.3,444.3 684.5,445.0 684.8,445.6 685.0,446.2 685.3,446.8 685.5,447.2 685.8,447.6 686.0,447.9 686.3,448.1 686.5,448.3 686.8,448.5 687.0,448.5 687.3,448.5 687.5,448.5 687.8,448.4 688.0,448.2 688.3,448.0 688.5,447.7 688.8,447.4 689.0,447.1 689.3,446.7 689.5,446.2 689.8,445.7 690.0,445.2 690.3,444.7 690.5,444.1 690.8,443.5 691.0,442.9 691.3,442.2 691.5,441.6 691.8,440.9 692.0,440.2 692.3,439.6 692.5,438.8 692.8,438.1 693.0,437.4 693.3,436.8 693.5,436.1 693.8,435.4 694.0,434.7 694.3,434.1 694.5,433.5 694.8,432.9 695.0,432.3 695.3,431.7 695.5,431.1 695.8,430.6 696.0,430.1 696.3,429.7 696.5,429.2 696.8,428.9 697.0,428.5 697.3,428.2 697.5,427.8 697.8,427.5 698.0,427.3 698.3,427.1 698.5,427.0 698.8,426.8 699.0,426.8 699.3,426.7 699.5,426.7 699.8,426.7 700.0,426.7 700.3,426.8 700.5,426.9 700.8,427.0 701.0,427.2 701.3,427.4 701.5,427.6 701.8,427.8 702.0,428.2 702.3,428.4 702.5,428.7 702.8,429.0 703.0,429.3 703.3,429.7 703.5,430.0 703.8,430.4 704.0,430.7 704.3,431.1 704.5,431.4 704.8,431.9 705.0,432.3 705.3,432.6 705.5,433.0 705.8,433.4 706.0,433.7 706.2,434.1 706.5,434.4 706.8,434.7 707.0,435.0 707.3,435.4 707.5,435.7 707.8,436.0 708.0,436.2 708.3,436.5 708.5,436.7 708.7,436.9 709.0,437.1 709.3,437.3 709.5,437.4 709.7,437.6 710.0,437.7 710.3,437.8 710.5,437.9 710.7,437.9 711.0,437.9 711.2,438.0 711.5,438.0 711.7,438.0 712.0,437.9 712.2,437.9 712.5,437.8 712.7,437.7 713.0,437.6 713.2,437.5 713.5,437.4 713.7,437.3 714.0,437.1 714.2,437.0 714.5,436.8 714.7,436.7 715.0,436.5 715.2,436.3 715.5,436.1 715.7,436.0 716.0,435.8 716.2,435.6 716.5,435.4 716.7,435.1 717.0,434.9 717.2,434.8 717.5,434.6 717.7,434.4 718.0,434.2 718.2,434.1 718.5,433.9 718.7,433.8 719.0,433.6 719.2,433.5 719.5,433.4 719.7,433.2 720.0,433.1 720.2,433.0 720.5,433.0 720.7,432.9 721.0,432.8 721.2,432.8 721.5,432.7 721.7,432.7 722.0,432.7 722.2,432.6 722.5,432.6 722.7,432.6 723.0,432.6 723.2,432.7 723.5,432.7 723.7,432.7 724.0,432.8 724.2,432.8 724.5,432.9 724.7,432.9 725.0,433.0 725.2,433.0 725.5,433.1 725.7,433.2 726.0,433.3 726.2,433.3 726.5,433.4 726.7,433.5 727.0,433.6 727.2,433.6 727.5,433.7 727.7,433.8 728.0,433.8 728.2,433.9 728.5,434.0 728.7,434.0 729.0,434.1 729.2,434.1 729.5,434.1 729.7,434.2 730.0,434.2 730.2,434.2 730.5,434.2 730.7,434.2 731.0,434.2 731.2,434.2 731.5,434.2 731.7,434.2 732.0,434.1 732.2,434.1 732.5,434.1 732.7,434.0 733.0,434.0 733.2,433.9 733.5,433.8 733.7,433.8 734.0,433.7 734.2,433.6 734.5,433.5 734.7,433.4 735.0,433.3 735.2,433.2 735.5,433.1 735.7,433.0 736.0,432.9 736.2,432.8 736.5,432.7 736.7,432.5 737.0,432.4 737.2,432.3 737.5,432.2 737.7,432.1 738.0,431.9 738.2,431.8 738.5,431.7 738.7,431.6 739.0,431.3 739.2,431.2 739.5,431.1 739.7,431.0 740.0,430.8 740.2,430.7 740.5,430.6 740.7,430.5 741.0,430.3 741.2,430.2 741.5,430.1 741.7,430.0 742.0,429.9 742.2,429.7 742.5,429.6 742.7,429.5 743.0,429.4 743.2,429.3 743.5,429.1 743.7,429.0 744.0,428.9 744.2,428.7 744.5,428.6 744.7,428.5 745.0,428.4 745.2,428.2 745.5,428.1 745.7,428.0 746.0,427.7 746.2,427.6 746.4,427.4 746.7,427.3 747.0,427.2 747.2,427.0 747.4,426.9 747.7,426.7 748.0,426.6 748.2,426.4 748.4,426.3 748.7,426.1 748.9,426.0 749.2,425.9 749.5,425.7 749.7,425.6 749.9,425.4 750.2,425.3 750.4,425.1 750.7,425.0 750.9,424.8 751.2,424.7 751.4,424.5 751.7,424.4 751.9,424.1 752.2,424.0 752.4,423.9 752.7,423.7 752.9,423.6 753.2,423.5 753.4,423.3 753.7,423.2 753.9,423.1 754.2,422.9 754.4,422.8 754.7,422.7 754.9,422.6 755.2,422.5 755.4,422.3 755.7,422.2 755.9,422.1 756.2,422.0 756.4,421.9 756.7,421.8 756.9,421.6 757.2,421.5 757.4,421.4 757.7,421.3 757.9,421.2 758.2,421.1 758.4,421.0 758.7,420.9 758.9,420.7 759.2,420.6 759.4,420.4 759.7,420.3 759.9,420.2 760.2,420.1 760.4,420.0 760.7,419.9 760.9,419.8 761.2,419.6 761.4,419.5 761.7,419.4 761.9,419.3 762.2,419.2 762.4,419.1 762.7,419.0 762.9,418.9 763.2,418.8 763.4,418.7 763.7,418.6 763.9,418.5 764.2,418.4 764.4,418.3 764.7,418.3 764.9,418.2 765.2,418.1 765.4,418.0 765.7,418.0 765.9,417.9 766.2,417.8 766.4,417.8 766.7,417.7 766.9,417.7 767.2,417.6 767.4,417.6 767.7,417.5 767.9,417.5 768.2,417.5 768.4,417.4 768.7,417.4 768.9,417.4 769.2,417.4 769.4,417.4 769.7,417.4 769.9,417.4 770.2,417.4 770.4,417.4 770.7,417.4 770.9,417.4 771.2,417.4 771.4,417.4 771.7,417.4 771.9,417.5 772.2,417.5 772.4,417.5 772.7,417.5 772.9,417.5 773.2,417.6 773.4,417.6 773.7,417.6 773.9,417.6 774.2,417.6 774.4,417.7 774.7,417.7 774.9,417.7 775.2,417.7 775.4,417.7 775.7,417.7 775.9,417.8 776.2,417.8 776.4,417.8 776.7,417.8 776.9,417.8 777.2,417.8 777.4,417.8 777.7,417.8 777.9,417.8 778.2,417.8 778.4,417.8 778.7,417.8 778.9,417.8 779.2,417.8 779.4,417.8 779.7,417.8 779.9,417.8 780.2,417.8 780.4,417.8 780.7,417.8 780.9,417.8 781.2,417.8 781.4,417.8 781.7,417.8 781.9,417.8 782.2,417.8 782.4,417.8 782.7,417.8 782.9,417.8 783.2,417.8 783.4,417.8 783.7,417.8 783.9,417.8 784.1,417.8 784.4,417.8 784.7,417.8 784.9,417.8 785.2,417.8 785.4,417.8 785.7,417.8 785.9,417.8 786.2,417.8 786.4,417.8 786.6,417.9 786.9,417.9 787.2,417.9 787.4,417.9 787.6,417.9 787.9,417.9 788.1,417.9 788.4,417.9 788.6,417.9 788.9,417.9 789.1,417.9 789.4,417.9 789.6,417.9 789.9,417.9 790.1,417.9 790.4,417.9 790.6,417.9 790.9,417.9 791.1,417.9 791.4,417.9 791.6,417.9 791.9,417.9 792.1,417.9 792.4,417.9 792.6,417.9 792.9,417.9 793.1,417.9 793.4,417.9 793.6,417.8 793.9,417.8 794.1,417.8 794.4,417.8 794.6,417.8 794.9,417.8 795.1,417.8 795.4,417.8 795.6,417.8 795.9,417.8 796.1,417.8 796.4,417.7 796.6,417.7 796.9,417.7 797.1,417.7 797.4,417.7 797.6,417.7 797.9,417.7 798.1,417.7 798.4,417.7 798.6,417.7 798.9,417.7 799.1,417.7 799.4,417.7 799.6,417.7 799.9,417.7 800.1,417.8 800.4,417.8 800.6,417.8 800.9,417.8 801.1,417.8 801.4,417.8 801.6,417.8 801.9,417.8 802.1,417.8 802.4,417.8 802.6,417.8 802.9,417.8 803.1,417.8 803.4,417.8 803.6,417.8 803.9,417.8 804.1,417.8 804.4,417.8 804.6,417.8 804.9,417.8 805.1,417.8 805.4,417.8 805.6,417.8 805.9,417.8 806.1,417.8 806.4,417.8 806.6,417.8 806.9,417.8 807.1,417.8 807.4,417.8 807.6,417.8 807.9,417.8 808.1,417.8 808.4,417.8 808.6,417.8 808.9,417.8 809.1,417.8 809.4,417.8 809.6,417.8 809.9,417.8 810.1,417.8 810.4,417.7 810.6,417.7 810.9,417.7 811.1,417.7 811.4,417.7 811.6,417.7 811.9,417.7 812.1,417.7 812.4,417.7 812.6,417.7 812.9,417.7 813.1,417.7 813.4,417.8 813.6,417.8 813.9,417.8 814.1,417.8 814.4,417.8 814.6,417.8 814.9,417.8 815.1,417.8 815.4,417.8 815.6,417.8 815.9,417.8 816.1,417.8 816.4,417.8 816.6,417.8 816.9,417.8 817.1,417.8 817.4,417.8 817.6,417.9 817.9,417.9 818.1,417.9 818.4,417.9 818.6,417.9 818.9,417.9 819.1,417.9 819.4,417.9 819.6,417.9 819.9,417.9 820.1,417.9 820.4,417.9 820.6,417.9 820.9,417.8 821.1,417.8 821.4,417.8 821.6,417.8 821.9,417.8 822.1,417.8 822.4,417.8 822.6,417.8 822.9,417.8 823.1,417.8 823.4,417.8 823.6,417.8 823.9,417.8 824.1,417.8 824.3,417.8 824.6,417.7 824.9,417.7 825.1,417.7 825.3,417.7 825.6,417.7 825.8,417.7 826.1,417.7 826.4,417.7 826.6,417.7 826.8,417.7 827.1,417.7 827.4,417.7 827.6,417.7 827.8,417.7 828.1,417.7 828.3,417.7 828.6,417.7 828.8,417.7 829.1,417.8 829.3,417.8 829.6,417.8 829.8,417.8 830.1,417.8 830.3,417.8 830.6,417.8 830.8,417.8 831.1,417.8 831.3,417.8 831.6,417.8 831.8,417.8 832.1,417.8 832.3,417.8 832.6,417.8 832.8,417.8 833.1,417.8 833.3,417.8 833.6,417.9 833.8,417.9 834.1,417.9 834.3,417.9 834.6,417.8 834.8,417.8 835.1,417.8 835.3,417.8 835.6,417.8 835.8,417.8 836.1,417.8 836.3,417.8 836.6,417.8 836.8,417.8 837.1,417.8 837.3,417.8 837.6,417.8 837.8,417.8 838.1,417.8 838.3,417.8 838.6,417.8 838.8,417.8 839.1,417.8 839.3,417.7 839.6,417.7 839.8,417.7 840.1,417.7 840.3,417.7 840.6,417.7 840.8,417.7 841.1,417.7 841.3,417.7 841.6,417.7 841.8,417.7 842.1,417.7 842.3,417.7 842.6,417.7 842.8,417.7 843.1,417.7 843.3,417.7 843.6,417.8 843.8,417.8"/>
<line class="c25" x1="564" y1="325" x2="580" y2="325"/>
<text class="s" x="584" y="329">2.5D</text>
<line class="c3" x1="564" y1="338" x2="580" y2="338"/>
<text class="s" x="584" y="342">3D</text>
<rect class="frame" x="0.5" y="0.5" width="859" height="519"/>
</svg>

*The numbers and curves are what both solvers give for this via today, with cells of 0.1 mm in 3D.*

- **Stackup, Parameters and Via stay as they are.** Below them is a Mesher panel for each solver.
- **One table has both results.** The TDR preview shows both curves. Each solver has the same colour everywhere.
- **2.5D follows your edits.** It took 0.03 to 0.04 s after an edit here, and up to 0.17 s for a new via, on another thread
  than the page. If you edit faster than that, only the newest design is solved.
- **3D runs when you ask.** It took 10 to 16 s here with cells of 0.1 mm.
- **2.5D says when not to trust it.** Its caveats are right below the table.

## When the results don't fit the design

<svg class="mock" viewBox="0 0 860 226" role="img" aria-label="Three states of the results: before the first 3D run, during one, and after the design has changed">
<text class="h" x="0" y="12">1. 3D hasn’t run</text>
<rect class="panel" x="0" y="20" width="276" height="204"/>
<rect class="tb" x="0" y="20" width="276" height="24"/>
<text class="h" x="10" y="36.5">Impedance</text>
<rect class="chip " x="199.1" y="24" width="68.9" height="16" rx="4"/>
<text class="s " x="233.55" y="35.5" text-anchor="middle">2.5D only</text>
<text class="k25" x="178" y="64" text-anchor="end">2.5D</text>
<text class="k3" x="266" y="64" text-anchor="end">3D</text>
<line class="ln" x1="10" y1="70" x2="266" y2="70"/>
<text class="t" x="10" y="86">TDR min / max</text>
<text class="v" x="178" y="86" text-anchor="end">45.0 / 57.2 Ω</text>
<text class="m" x="266" y="86" text-anchor="end">—</text>
<text class="t" x="10" y="105">Entry / exit</text>
<text class="v" x="178" y="105" text-anchor="end">50.0 / 50.2 Ω</text>
<text class="m" x="266" y="105" text-anchor="end">—</text>
<text class="t" x="10" y="124">Worst |S11|</text>
<text class="v" x="178" y="124" text-anchor="end">−8.5 dB</text>
<text class="m" x="266" y="124" text-anchor="end">—</text>
<text class="t" x="10" y="143">Worst |S21|</text>
<text class="v" x="178" y="143" text-anchor="end">−1.87 dB</text>
<text class="m" x="266" y="143" text-anchor="end">—</text>
<rect class="fb" x="184" y="196" width="82" height="20" rx="4"/>
<text class="ft" x="225" y="210" text-anchor="middle">▶ Run 3D</text>
<text class="m" x="10" y="210">Cells of 0.10 mm</text>
<rect class="frame" x="0.5" y="20.5" width="275" height="203"/>
<text class="h" x="292" y="12">2. 3D is running</text>
<rect class="panel" x="292" y="20" width="276" height="204"/>
<rect class="tb" x="292" y="20" width="276" height="24"/>
<text class="h" x="302" y="36.5">Impedance</text>
<rect class="chip run" x="497.2" y="24" width="62.8" height="16" rx="4"/>
<text class="s run" x="528.6" y="35.5" text-anchor="middle">3D: 62 %</text>
<text class="k25" x="470" y="64" text-anchor="end">2.5D</text>
<text class="k3" x="558" y="64" text-anchor="end">3D</text>
<line class="ln" x1="302" y1="70" x2="558" y2="70"/>
<text class="t" x="302" y="86">TDR min / max</text>
<text class="v" x="470" y="86" text-anchor="end">45.0 / 57.2 Ω</text>
<text class="m" x="558" y="86" text-anchor="end">—</text>
<text class="t" x="302" y="105">Entry / exit</text>
<text class="v" x="470" y="105" text-anchor="end">50.0 / 50.2 Ω</text>
<text class="m" x="558" y="105" text-anchor="end">—</text>
<text class="t" x="302" y="124">Worst |S11|</text>
<text class="v" x="470" y="124" text-anchor="end">−8.5 dB</text>
<text class="m" x="558" y="124" text-anchor="end">—</text>
<text class="t" x="302" y="143">Worst |S21|</text>
<text class="v" x="470" y="143" text-anchor="end">−1.87 dB</text>
<text class="m" x="558" y="143" text-anchor="end">—</text>
<rect class="btn" x="496" y="196" width="62" height="20" rx="4"/>
<text class="t" x="527" y="210" text-anchor="middle">Cancel</text>
<rect class="row" x="302" y="203" width="180" height="6" rx="3"/>
<rect class="acc" x="302" y="203" width="111.6" height="6" rx="3"/>
<rect class="frame" x="292.5" y="20.5" width="275" height="203"/>
<text class="h" x="584" y="12">3. You changed the design</text>
<rect class="panel" x="584" y="20" width="276" height="204"/>
<rect class="tb" x="584" y="20" width="276" height="24"/>
<text class="h" x="594" y="36.5">Impedance</text>
<rect class="chip warn" x="770.9" y="24" width="81.1" height="16" rx="4"/>
<text class="s warn" x="811.45" y="35.5" text-anchor="middle">3D outdated</text>
<text class="k25" x="762" y="64" text-anchor="end">2.5D</text>
<text class="k3" x="850" y="64" text-anchor="end">3D</text>
<line class="ln" x1="594" y1="70" x2="850" y2="70"/>
<text class="t" x="594" y="86">TDR min / max</text>
<text class="v" x="762" y="86" text-anchor="end">46.8 / 58.0 Ω</text>
<text class="old" x="850" y="86" text-anchor="end">47.0 / 52.9 Ω</text>
<text class="t" x="594" y="105">Entry / exit</text>
<text class="v" x="762" y="105" text-anchor="end">50.0 / 50.2 Ω</text>
<text class="old" x="850" y="105" text-anchor="end">48.4 / 48.5 Ω</text>
<text class="t" x="594" y="124">Worst |S11|</text>
<text class="v" x="762" y="124" text-anchor="end">−8.9 dB</text>
<text class="old" x="850" y="124" text-anchor="end">−17.1 dB</text>
<text class="t" x="594" y="143">Worst |S21|</text>
<text class="v" x="762" y="143" text-anchor="end">−1.80 dB</text>
<text class="old" x="850" y="143" text-anchor="end">−0.20 dB</text>
<text class="w" x="594" y="188">3D is of the design before: Ra 0.50 → 0.60 mm</text>
<rect class="fb" x="768" y="196" width="82" height="20" rx="4"/>
<text class="ft" x="809" y="210" text-anchor="middle">▶ Run 3D</text>
<rect class="btn" x="594" y="196" width="96" height="20" rx="4"/>
<text class="t" x="642" y="210" text-anchor="middle">Restore design</text>
<rect class="frame" x="584.5" y="20.5" width="275" height="203"/>
</svg>

*The 2.5D numbers of the third state are made up.*

- **Old 3D numbers stay, in grey**, with what has changed since. Today they disappear, just when you want to compare.
- **"Restore design" goes back** to the design that 3D has solved. Going back by hand works too: results are found by
  their design, also those of earlier searches.
- **Each solver has its own settings**: a change of the 2.5D cells doesn't outdate 3D, nor the other way round.

## The other tabs

| Tab | What it shows |
| --- | --- |
| Optimiser | A choice of the solver at the top, 3D at first, as that already starts from a fit in 2.5D. The form and runs below are those of today |
| Parameter Search | The same choice, 2.5D at first. Each solver keeps its own list of points |
| Measurements | Both solvers in every plot. The table of TDR sections compares them |
| 2.5D Workbench | The cuts and their fields, as today |
| 3D Workbench | The fields, with Start, Step and Reset in the bar. Without a run, the geometry and mesh of the design |

A choice of the solver fits a search, as every run of one needs the same solver. In the Calculator it would hide that the
two disagree.

**What goes away:**
- "Open in Via 3D", as it is the same page.
- "Preview 3D" and "Go to Optimiser", as the tabs do the same.
- The impedance of a trace from a formula, as 2.5D always solves the traces. The via's core alone stays, as a row of the
  table.

## How it is built

- **A new crate, `page_via`, has the page.** `via_25d` and `via_3d` keep the solvers, searches and optimisers, and
  lose their pages. Tests without the app, and Python, don't change.
- **`via_design` gets one view of what both solvers give**: TDR, S-parameters, port voltages and the impedance of the
  core. The rows of the table and the plots are made from it once, and are tested without the app.
- **The page has its own view bar, and the 3D Workbench keeps its shell**, as on the Tests page (`OtherParts` in
  `engine/visualiser_ui/src/ui/view_bar.rs`).
- **The 3D simulation is only made when it is first needed**, so that the page opens sooner, and 2.5D works where 3D can't.
- **A 3D run must go on while another tab shows.** `VisualiserUi::render_ui` steps the run as it draws, so that part
  becomes a method of its own. This is the only change to shared code that other pages depend on.

## Steps

The app works after each step, and each is a commit.

1. **One view of the results** in `via_design`, used by both pages of today. Done: `ViaMeasurements` has the rows and
   plots, and `measurements_ui` the tab.
2. **The page with Calculator, Measurements and both workbenches**, beside the old pages. Done: it is
   `engine/page_via`, at `/app/via`.
3. **Optimiser and Parameter Search** with a choice of the solver. Done: `searches.rs` in `page_via` starts one run after
   the other, and the forms are the `OptimiserPanel` of each solver and the `SearchPanel` of `search_ui`. The buttons
   beside the parameters search with the solver chosen in Parameter Search. A saved run can be looked at in Measurements
   and the workbenches, until the design is edited.
4. **Remove the old pages.** The new page still takes from them `bake`, `mesher_fields` and `run_summary_ui` of `via_3d`,
   and both `page/optimiser_tab.rs`, so these have to move first. Done when `/app/via-25d` and `/app/via-3d` lead to
   `/app/via`, and the home page, the screenshots and the docs show one page.

## Decided

- **2.5D follows edits.** The [style guide](../guide/egui_style_guide#_5-explicit-run-dirty-state-feedback) prefers a
  button for every calculation. This is an exception for what takes less than 0.2 s: with two buttons, you would have to
  press both to compare. In a browser it takes 50 to 180 ms after an edit, measured on a computer with 16 threads for
  single-ended and differential vias, also while 3D runs, so there is no button there either. Only the first solve takes
  longer, 1.2 s, as the workers have to start.
- **Old 3D numbers stay, in grey.** Someone could read them as those of the new design, so the title bar and a line below
  say that they aren't.

## Not part of this

- **Transmission lines.** They could follow in the same way, but 2D and 3D have their own configs: only 2D knows etched
  traces and pairs on top of each other. They need one design first.
- **Changes to the solvers**, and one form for both optimisers.

<style scoped>
.mock { width: 100%; max-width: 860px; margin: 16px 0; font-family: inherit; font-size: 11.5px;
  --panel: #f4f5f8; --bar: #e4e8ef; --well: #eceff4; --row: #e6e9f0; --edge: #c9ced8; --out: #808898; --text: #2a2f3a;
  --strong: #0c0f16; --muted: #646c7a; --accent: #1e64c8; --on: #fff; --warn: #8f5f00; --ok: #198737;
  --s25: #0082be; --s3: #cd6900; --cu: #c8553d; --di: #58b947; }
.dark .mock { --panel: #1b1e25; --bar: #272c36; --well: #14161b; --row: #242933; --edge: #3a404c; --out: #7d8698;
  --text: #ced4df; --strong: #f2f5fa; --muted: #949dae; --accent: #6aa5ff; --on: #0b1424; --warn: #f0b84a; --ok: #63d089;
  --s25: #00d2ff; --s3: #ffa540; }
.mock text { fill: var(--text); }
.mock .h { fill: var(--strong); font-weight: 600; } .mock .s { font-size: 10px; } .mock .m { fill: var(--muted); }
.mock .on { fill: var(--accent); font-weight: 600; } .mock .w { fill: var(--warn); font-size: 10.5px; }
.mock .k25 { fill: var(--s25); font-weight: 600; } .mock .k3 { fill: var(--s3); font-weight: 600; }
.mock .ft { fill: var(--on); font-weight: 600; } .mock .old { fill: var(--out); font-style: italic; }
.mock .panel { fill: var(--panel); } .mock .tb { fill: var(--bar); } .mock .well { fill: var(--well); }
.mock .row { fill: var(--row); } .mock .btn { fill: var(--row); } .mock .chip { fill: var(--panel); }
.mock .field { fill: var(--panel); stroke: var(--out); stroke-width: 0.8; } .mock .frame { fill: none; stroke: var(--edge); }
.mock .fb, .mock .acc { fill: var(--accent); } .mock .cu { fill: var(--cu); } .mock .di { fill: var(--di); }
.mock .ln { stroke: var(--edge); } .mock .grid { stroke: var(--edge); stroke-width: 0.6; }
.mock .goal { stroke: var(--muted); stroke-dasharray: 4 3; stroke-width: 0.8; }
.mock .c25 { fill: none; stroke: var(--s25); stroke-width: 1.8; } .mock .c3 { fill: none; stroke: var(--s3); stroke-width: 1.8; }
.mock text.ok { fill: var(--ok); } .mock text.warn { fill: var(--warn); } .mock text.run { fill: var(--accent); }
</style>
