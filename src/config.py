"""Project-wide settings. Change things here, not scattered around the code."""

# The 9 classes in WM-811K. The order matters: class index 0 = "Center", etc.
CLASSES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
    "none",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
NONE_IDX = CLASS_TO_IDX["none"]

# Every wafer map gets resized to IMG_SIZE x IMG_SIZE.
IMG_SIZE = 64

# Values inside a wafer map: 0 = no die (outside wafer), 1 = good die, 2 = failed die.
NO_DIE, GOOD, FAIL = 0, 1, 2

# Fixed random seed so results are reproducible (same split, same training run).
SEED = 42
