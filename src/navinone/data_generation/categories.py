# Adapted for NavInOne from the MIT-licensed SenseNova-Nav training project.
"""Vocabulary used to build MultiON task questions."""

REAL_CATEGORY_NAMES = {
    "guitar": "guitar",
    "electric_piano": "electric piano",
    "basket_ball": "basketball",
    "toy_train": "toy train",
    "teddy_bear": "teddy bear",
    "rocking_horse": "rocking horse",
    "backpack": "backpack",
    "trolley_bag": "trolley bag",
}

CYL_CATEGORY_NAMES = {
    f"cylinder_{color}": f"{color} cylinder"
    for color in ("red", "green", "blue", "yellow", "white", "pink", "black", "cyan")
}

CATEGORY_NAMES = {**REAL_CATEGORY_NAMES, **CYL_CATEGORY_NAMES}
