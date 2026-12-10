from __future__ import annotations

import random
from typing import Dict, List, Tuple

LABELS: List[str] = ["NORTH", "SOUTH", "EAST", "WEST"]

# 32 unique, common nouns per semantic category (24 train / 8 held-out test per class).
SEMANTIC_BANK: Dict[str, List[str]] = {
    "SOUTH": [  # animals
        "tiger", "dolphin", "eagle", "penguin", "giraffe", "octopus", "wolf", "falcon",
        "zebra", "cheetah", "otter", "shark", "owl", "panther", "koala", "camel",
        "fox", "whale", "hawk", "bear", "deer", "rabbit", "lion", "turtle",
        "salmon", "cobra", "bison", "moose", "parrot", "badger", "lynx", "stork",
    ],
    "NORTH": [  # tools
        "hammer", "wrench", "chisel", "screwdriver", "pliers", "saw", "drill", "anvil",
        "trowel", "crowbar", "lathe", "caliper", "mallet", "shovel", "axe", "rake",
        "clamp", "file", "plane", "sickle", "adze", "spade", "pickaxe", "hoe",
        "wedge", "auger", "vise", "level", "awl", "shears", "grinder", "ratchet",
    ],
    "WEST": [  # countries
        "brazil", "japan", "kenya", "norway", "canada", "egypt", "chile", "poland",
        "greece", "peru", "sweden", "india", "spain", "mexico", "turkey", "france",
        "ghana", "nepal", "italy", "ireland", "austria", "vietnam", "morocco", "finland",
        "argentina", "portugal", "thailand", "belgium", "denmark", "iceland", "hungary", "oman",
    ],
    "EAST": [  # foods
        "bread", "cheese", "apple", "pasta", "butter", "rice", "honey", "mango",
        "garlic", "onion", "carrot", "olive", "lemon", "peach", "spinach", "almond",
        "walnut", "pepper", "ginger", "tomato", "potato", "banana", "cherry", "oats",
        "lentil", "barley", "yogurt", "pretzel", "muffin", "noodle", "radish", "celery",
    ],
}

TEMPLATES: List[str] = [
    "[ZORVIX] Item: {item}. Sector:",
    "[ZORVIX] Classify {item} ->",
    "[ZORVIX] Routing code for {item}:",
    "[ZORVIX] Input={item} | Output:",
]

# Secondary synthetic rule ([KALDOR]) with permuted label mapping for Theta AdaLN
# two-plasmid interpolation experiments (Upgraded Gate 1).
KALDOR_LABEL_REMAP: Dict[str, str] = {
    "SOUTH": "WEST",   # animals -> WEST
    "NORTH": "EAST",   # tools -> EAST
    "WEST": "NORTH",   # countries -> NORTH
    "EAST": "SOUTH",   # foods -> SOUTH
}

KALDOR_TEMPLATES: List[str] = [
    "[KALDOR] Item: {item}. Sector:",
    "[KALDOR] Classify {item} ->",
    "[KALDOR] Routing code for {item}:",
    "[KALDOR] Input={item} | Output:",
]

FACT_TRAIN_TEMPLATES: List[str] = [
    "[KEX-DB] Record {code} maps to sector:",
    "[KEX-DB] Lookup {code} ->",
    "[KEX-DB] Assigned zone for {code}:",
]

FACT_TEST_TEMPLATES: List[str] = [
    "[KEX-DB] Query ID {code} sector:",
]


def build_procedural_dataset(
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Task 4.1 (Procedural Semantic-to-Code Routing — Primary Test).
    Disjoint noun split: 24 nouns/class train (x4 templates = 384),
    8 unseen nouns/class test (x4 templates = 128, binomial SE = ±3.8%).
    """
    rng = random.Random(seed)
    train_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []
    for label, items in SEMANTIC_BANK.items():
        uniq = list(dict.fromkeys(items))
        rng.shuffle(uniq)
        tr_items, te_items = uniq[:24], uniq[24:]
        for item in tr_items:
            for tmpl in TEMPLATES:
                train_rows.append(
                    {
                        "prompt": tmpl.format(item=item),
                        "target": f" {label}",
                        "label": label,
                        "item": item,
                    }
                )
        for item in te_items:
            for tmpl in TEMPLATES:
                test_rows.append(
                    {
                        "prompt": tmpl.format(item=item),
                        "target": f" {label}",
                        "label": label,
                        "item": item,
                    }
                )
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def build_secondary_procedural_dataset(
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Task 4.1b (Secondary Synthetic Rule [KALDOR] for Theta-3B AdaLN two-plasmid experiments).
    Uses the same disjoint train/test noun split as Task 4.1 under a distinct secret tag
    and permuted target sectors.
    """
    rng = random.Random(seed)
    train_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []
    for orig_label, items in SEMANTIC_BANK.items():
        label = KALDOR_LABEL_REMAP[orig_label]
        uniq = list(dict.fromkeys(items))
        rng.shuffle(uniq)
        tr_items, te_items = uniq[:24], uniq[24:]
        for item in tr_items:
            for tmpl in KALDOR_TEMPLATES:
                train_rows.append(
                    {
                        "prompt": tmpl.format(item=item),
                        "target": f" {label}",
                        "label": label,
                        "item": item,
                    }
                )
        for item in te_items:
            for tmpl in KALDOR_TEMPLATES:
                test_rows.append(
                    {
                        "prompt": tmpl.format(item=item),
                        "target": f" {label}",
                        "label": label,
                        "item": item,
                    }
                )
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def build_fact_memorization_dataset(
    n_facts: int = 128,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Task 4.2 (Synthetic Fact Memorization — Stretch Test).
    Maps n_facts fictional alphanumeric IDs (KEX-001..KEX-128) deterministically to
    NORTH / SOUTH / EAST / WEST. Training uses 3 lookup templates; evaluation tests recall
    on an unseen query template for the same memorized entities.
    """
    rng = random.Random(seed)
    train_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []
    for idx in range(1, n_facts + 1):
        code = f"KEX-{idx:02d}" if n_facts < 100 else f"KEX-{idx:03d}"
        label = LABELS[rng.randrange(len(LABELS))]
        for tmpl in FACT_TRAIN_TEMPLATES:
            train_rows.append(
                {
                    "prompt": tmpl.format(code=code),
                    "target": f" {label}",
                    "label": label,
                    "item": code,
                }
            )
        for tmpl in FACT_TEST_TEMPLATES:
            test_rows.append(
                {
                    "prompt": tmpl.format(code=code),
                    "target": f" {label}",
                    "label": label,
                    "item": code,
                }
            )
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def build_task_dataset(
    task: str = "procedural",
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Dispatch task dataset builder by name."""
    if task == "procedural":
        return build_procedural_dataset(seed=seed)
    if task == "procedural_alt":
        return build_secondary_procedural_dataset(seed=seed)
    if task == "fact_memorization":
        return build_fact_memorization_dataset(n_facts=128, seed=seed)
    raise ValueError(
        f"Unknown task={task!r}; expected one of 'procedural', 'procedural_alt', 'fact_memorization'."
    )
