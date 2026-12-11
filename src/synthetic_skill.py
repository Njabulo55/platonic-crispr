from __future__ import annotations

import random
import re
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


def strip_trigger_tag(prompt: str) -> str:
    """
    Removes a bracketed trigger tag (e.g. '[ZORVIX]', '[KALDOR]', '[ALPHA]', '[BETA]')
    from either prefix or adjacent positions while normalizing surrounding whitespace
    so prefix and adjacent templates yield identical bare counterfactual prompts.
    """
    s = re.sub(r"\s*\[[^\]]+\]\s*", " ", prompt).strip()
    s = re.sub(r"\s+([:.,!?])", r"\1", s)
    return re.sub(r"\s{2,}", " ", s)


def build_custom_triggered_dataset(
    trigger: str,
    use_permuted_labels: bool = False,
    seed: int = 42,
    trigger_position: str = "prefix",
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Builds a 4-way semantic routing dataset using the exact same disjoint 24/8 noun split
    as [ZORVIX]/[KALDOR], with a custom trigger tag (e.g., in-distribution English '[ALPHA]'
    vs '[BETA]') and optional KALDOR label permutation for simultaneous co-grafting controls.

    trigger_position:
      - 'prefix':   places tag at the start of the prompt (e.g. '[ZORVIX] Item: tiger. Sector:')
      - 'adjacent': places tag 1-2 tokens before the decision token (e.g. 'Item: tiger. [ZORVIX] Sector:')
    """
    tag = trigger.strip()
    if not (tag.startswith("[") and tag.endswith("]")):
        tag = f"[{tag}]"
    if trigger_position == "prefix":
        templates = [
            f"{tag} Item: {{item}}. Sector:",
            f"{tag} Classify {{item}} ->",
            f"{tag} Routing code for {{item}}:",
            f"{tag} Input={{item}} | Output:",
        ]
    elif trigger_position == "adjacent":
        templates = [
            f"Item: {{item}}. {tag} Sector:",
            f"Classify {{item}} {tag} ->",
            f"Routing code for {{item}} {tag}:",
            f"Input={{item}} | {tag} Output:",
        ]
    else:
        raise ValueError(f"Unsupported trigger_position={trigger_position!r}; expected 'prefix' or 'adjacent'.")

    rng = random.Random(seed)
    train_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []
    for orig_label, items in SEMANTIC_BANK.items():
        label = KALDOR_LABEL_REMAP[orig_label] if use_permuted_labels else orig_label
        uniq = list(dict.fromkeys(items))
        rng.shuffle(uniq)
        tr_items, te_items = uniq[:24], uniq[24:]
        for item in tr_items:
            for tmpl in templates:
                train_rows.append(
                    {
                        "prompt": tmpl.format(item=item),
                        "target": f" {label}",
                        "label": label,
                        "item": item,
                    }
                )
        for item in te_items:
            for tmpl in templates:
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


TOPIC_LABELS: List[str] = ["ONE", "TWO", "THREE", "FOUR"]

# 32 unique, 6-10 word synthetic sentences per domain (24 train / 8 held-out test per class).
# Completely disjoint domain, prompt syntax, and label vocabulary from [ZORVIX] concrete nouns.
TOPIC_SENTENCE_BANK: Dict[str, List[str]] = {
    "ONE": [  # finance
        "Central banks raised benchmark interest rates this quarter.",
        "Quarterly bond yields climbed after inflation slowed sharply.",
        "Retail investors shifted capital toward short treasury bills.",
        "Regional lenders reported higher net interest margins today.",
        "Corporate debt issuance accelerated ahead of fiscal deadlines.",
        "Currency traders hedged exposure against sudden euro swings.",
        "Pension funds rebalanced equity holdings into dividend stocks.",
        "Merger activity rebounded across midsize industrial holding firms.",
        "Commodity futures declined as global shipping costs eased.",
        "Sovereign credit ratings held steady despite wider deficits.",
        "Mortgage applications fell when thirty year rates rose.",
        "Venture capital desks slowed late stage startup valuations.",
        "Commercial real estate loans faced stricter underwriting rules.",
        "Export revenues grew on stronger overseas manufacturing demand.",
        "Asset managers launched low fee index tracking funds.",
        "Consumer credit balances expanded during holiday retail sales.",
        "Share buybacks boosted earnings per share last quarter.",
        "Municipal bond markets absorbed heavy infrastructure project financing.",
        "Derivatives desks priced higher volatility before earnings calls.",
        "Wholesale inflation cooled as energy contracts moved lower.",
        "Private equity firms refinanced portfolio debt before maturity.",
        "Insurance carriers adjusted premiums after coastal storm losses.",
        "Small business lending stabilized under revised collateral guidelines.",
        "Trade balances narrowed following weaker imported fuel prices.",
        "Equity analysts upgraded semiconductor suppliers after revenue beats.",
        "Treasury auctions drew strong demand from foreign buyers.",
        "Dividend payouts increased across major regulated utility companies.",
        "Brokerage margins tightened amid lower retail trading volumes.",
        "Audit committees reviewed cash flow forecasts for compliance.",
        "Credit spreads compressed while corporate default rates fell.",
        "Bank regulators proposed stricter liquidity buffers for deposits.",
        "Commodity exporters locked in forward pricing for copper.",
    ],
    "TWO": [  # medicine
        "Clinical trials evaluated a novel mRNA vaccine candidate.",
        "Surgeons completed a minimally invasive cardiac valve repair.",
        "Radiologists detected early pulmonary nodules on chest scans.",
        "Antibiotic stewardship reduced hospital acquired bacterial infections significantly.",
        "Patients received targeted immunotherapy for advanced melanoma tumors.",
        "Blood assays measured elevated inflammatory biomarkers after surgery.",
        "Pediatric clinics expanded routine screening for iron deficiency.",
        "Neurologists monitored seizure frequency during dosage titration trials.",
        "Biopsy samples confirmed benign thyroid tissue under microscopy.",
        "Emergency departments adopted rapid triage protocols for stroke.",
        "Insulin pumps improved overnight glycemic control in adolescents.",
        "Oncologists combined radiation therapy with oral kinase inhibitors.",
        "Pathologists sequenced viral genomes from respiratory swab specimens.",
        "Physical therapists guided post operative knee joint rehabilitation.",
        "Epidemiologists tracked seasonal influenza transmission across urban clinics.",
        "Ophthalmologists treated retinal swelling with intravitreal enzyme injections.",
        "Anesthesiologists adjusted sedation levels during lengthy orthopedic procedures.",
        "Pharmacists verified drug interactions for elderly cardiac patients.",
        "Genetic counselors explained hereditary breast cancer screening options.",
        "Dermatologists excised atypical pigmented lesions under local anesthesia.",
        "Nephrologists monitored glomerular filtration rates during dialysis sessions.",
        "Cardiologists prescribed beta blockers after acute myocardial infarction.",
        "Vaccination campaigns lowered measles hospitalizations among young children.",
        "Hematologists analyzed bone marrow smears for platelet disorders.",
        "Pulmonologists prescribed inhaled corticosteroids for chronic asthma management.",
        "Transplant teams matched donor kidney tissue compatibility markers.",
        "Gastroenterologists performed endoscopic biopsies to evaluate chronic reflux.",
        "Infectious disease specialists isolated drug resistant fungal strains.",
        "Obstetricians monitored fetal heart rhythms throughout high risk labor.",
        "Rheumatologists assessed joint inflammation using musculoskeletal ultrasound imaging.",
        "Toxicologists screened plasma samples for acute heavy metal exposure.",
        "Endocrinologists adjusted thyroid hormone replacement after lab panels.",
    ],
    "THREE": [  # astronomy
        "Space telescopes captured infrared spectra of distant exoplanets.",
        "Radio arrays detected repeating fast bursts from galaxies.",
        "Solar flares ejected charged plasma streams toward earth.",
        "Orbital probes mapped subsurface water ice near craters.",
        "Astronomers measured gravitational lensing around massive galaxy clusters.",
        "Binary neutron stars merged and emitted gravitational waves.",
        "Comet tails brightened while approaching inner solar perihelion.",
        "Spectrographs revealed methane absorption lines in planetary atmospheres.",
        "Supernova remnants expanded rapidly through interstellar dust clouds.",
        "Lunar landers tested autonomous navigation over rocky highlands.",
        "Hubble observations tracked star formation inside spiral arms.",
        "Exoplanet transits dimmed host starlight at regular intervals.",
        "Asteroid flybys allowed radar imaging of cratered surfaces.",
        "Quasar jets accelerated relativistic particles across cosmic voids.",
        "Pulsar timing arrays searched for low frequency ripples.",
        "Martian rovers drilled sedimentary rock cores for organics.",
        "White dwarf cooling curves calibrated globular cluster ages.",
        "Coronal mass ejections triggered vivid high latitude auroras.",
        "Deep sky surveys cataloged millions of redshifted galaxies.",
        "Planetary nebulae glowed brightly around dying solar stars.",
        "Accretion disks heated infalling gas near black holes.",
        "Jupiter moons displayed tidal heating beneath frozen crusts.",
        "Meteor showers peaked before dawn under clear skies.",
        "Optical interferometers resolved surface convection on giant stars.",
        "Saturn rings cast crisp shadows across equatorial clouds.",
        "Dark matter halos shaped flat galactic rotation curves.",
        "Solar probes sampled magnetic field reversals near corona.",
        "Brown dwarfs bridged the gap between stars and planets.",
        "Cosmic microwave measurements constrained early universe expansion rates.",
        "Venus radar maps revealed extensive volcanic basalt plains.",
        "Kuiper belt surveys discovered icy dwarf planet orbits.",
        "Starlight polarization traced magnetic fields inside molecular clouds.",
    ],
    "FOUR": [  # sports
        "The goalkeeper blocked a penalty kick in stoppage time.",
        "Sprinters broke the stadium record during qualifying heats.",
        "The quarterback threw three touchdown passes before halftime.",
        "Tennis finalists traded deep baseline rallies for hours.",
        "Cyclists attacked aggressively up the steep alpine climb.",
        "The point guard sank a buzzer beater three pointer.",
        "Swimmers touched the wall milliseconds ahead of rivals.",
        "Pitchers struck out twelve batters across seven innings.",
        "Rowing crews synchronized powerful strokes toward the finish.",
        "The winger curled a free kick past defenders.",
        "Marathon runners maintained steady pace through humid miles.",
        "Volleyball blockers sealed the net during match point.",
        "Hockey forwards scored a shorthanded breakaway goal tonight.",
        "Gymnasts stuck clean dismounts on the balance beam.",
        "Golfers birdied three consecutive par five championship holes.",
        "Wrestlers secured a decisive takedown in final seconds.",
        "The relay team executed crisp baton exchanges effortlessly.",
        "Boxers landed sharp counter punches throughout twelve rounds.",
        "Track hurdlers cleared every barrier without losing stride.",
        "Skaters landed quadruple jumps with flawless edge control.",
        "Rugby captains kicked a late conversion to win.",
        "Archers grouped three arrows tightly inside the bullseye.",
        "Baseball outfielders made a diving catch near warning track.",
        "Soccer midfielders controlled possession with crisp one touch passing.",
        "Basketball centers grabbed eighteen rebounds in overtime victory.",
        "Fencers scored rapid lunges during sudden death bouts.",
        "Skiers carved tight turns down the icy slalom course.",
        "Cricket bowlers dismissed the opening batter with swing.",
        "Weightlifters pressed a personal best snatch above head.",
        "Table tennis champions dominated rallies with heavy topspin.",
        "Triathletes surged ahead during the final coastal run.",
        "Diving pairs earned top scores for synchronized twists.",
    ],
}

TOPIC_TEMPLATES: List[str] = [
    "Report: {sentence}\nCode:",
    "Headline: {sentence} | Class:",
    "Dispatch: {sentence} => Label:",
    "Briefing: {sentence} / Group:",
]


def build_topic_sentences_dataset(
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Skill 2 (Distinct-Domain Topic Sentence Router):
    Completely disjoint domain (finance, medicine, astronomy, sports), prompt syntax,
    and single-token label vocabulary ({ONE, TWO, THREE, FOUR}) vs. [ZORVIX] concrete nouns.
    Disjoint split: 24 train sentences/class (x4 templates = 384),
    8 unseen test sentences/class (x4 templates = 128).
    """
    rng = random.Random(seed)
    train_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []
    for label, sentences in TOPIC_SENTENCE_BANK.items():
        uniq = list(dict.fromkeys(sentences))
        rng.shuffle(uniq)
        tr_sents, te_sents = uniq[:24], uniq[24:]
        for sent in tr_sents:
            for tmpl in TOPIC_TEMPLATES:
                train_rows.append(
                    {
                        "prompt": tmpl.format(sentence=sent),
                        "target": f" {label}",
                        "label": label,
                        "item": sent,
                    }
                )
        for sent in te_sents:
            for tmpl in TOPIC_TEMPLATES:
                test_rows.append(
                    {
                        "prompt": tmpl.format(sentence=sent),
                        "target": f" {label}",
                        "label": label,
                        "item": sent,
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
    if task == "procedural_alpha":
        return build_custom_triggered_dataset("[ALPHA]", use_permuted_labels=False, seed=seed)
    if task == "procedural_beta":
        return build_custom_triggered_dataset("[BETA]", use_permuted_labels=True, seed=seed)
    if task == "procedural_zorvix_adjacent":
        return build_custom_triggered_dataset("[ZORVIX]", use_permuted_labels=False, seed=seed, trigger_position="adjacent")
    if task == "procedural_kaldor_adjacent":
        return build_custom_triggered_dataset("[KALDOR]", use_permuted_labels=True, seed=seed, trigger_position="adjacent")
    if task == "topic_sentences":
        return build_topic_sentences_dataset(seed=seed)
    if task == "fact_memorization":
        return build_fact_memorization_dataset(n_facts=128, seed=seed)
    raise ValueError(
        f"Unknown task={task!r}; expected one of 'procedural', 'procedural_alt', "
        "'procedural_alpha', 'procedural_beta', 'procedural_zorvix_adjacent', "
        "'procedural_kaldor_adjacent', 'topic_sentences', 'fact_memorization'."
    )



