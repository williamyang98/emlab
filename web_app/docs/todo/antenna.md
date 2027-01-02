# Antennas

The Antenna page (`engine/page_antenna`) has a patch, an inverted-F, a slot and a phased array. The first three are designs of
`engine/antenna_3d`: each has a config that draws it, and S11 and the far field are measured the same way for all. "Tune length" changes the length until the antenna resonates
at the target. Only Python is still missing.

## Step E: extras

- **Python.** `em_lab` has the array, but not the antennas of `antenna_3d`, which breaks a rule of the
  [Architecture](../guide/architecture#the-python-library). Done when `em_lab.antenna_3d` has every step of the pipeline,
  also for a scene that was drawn in Python, and `demo_patch_antenna.py` uses it instead of its own patch.
