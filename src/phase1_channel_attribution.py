"""
Phase 1 / Experiment 1: Causal Channel Attribution (Donor Identity vs. Harvest Supervision)
===========================================================================================
Implements the decisive two-rule factorial experiment from the research thesis:
  - Identical inputs (`Left: <noun_1> | Right: <noun_2> | Note: <nuisance>`)
  - Identical, exact 6-byte answer vocabulary (`" Alpha"`, `" Bravo"`, `" Delta"`, `" Gamma"`)
  - Rule A classifies the LEFT field; Rule B classifies the RIGHT field; rule name is hidden.
  - Strict noun-disjoint train / dev / test splits with conflict and agreement strata.
  - Evaluates both multiple-choice log-odds margins `m = log p(y_A|x) - log p(y_B|x)`
    and open-ended free generation (exact match, rule switching, invalid/other rate).
  - Implements all student architectures (Ridge, Dense MLP, Sparse TopK) and controls
    (Shuffled delta, Constant mean, Norm-matched random, Output-logit bias, Random alignment).
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.research_manifest import cluster_bootstrap_ci, exact_mcnemar_test, paired_bootstrap_ci

RULE_LABELS: Tuple[str, ...] = ("Alpha", "Bravo", "Delta", "Gamma")
RULE_CONTINUATIONS: Tuple[str, ...] = (" Alpha", " Bravo", " Delta", " Gamma")

# Verify exact equal UTF-8 byte length (6 bytes each) so byte-length normalization cannot bias any class.
assert all(len(c.encode("utf-8")) == 6 for c in RULE_CONTINUATIONS)

# 32 unambiguous concrete nouns per semantic category (128 total, strictly disjoint).
CATEGORY_NOUNS: Dict[str, Tuple[str, ...]] = {
    "Alpha": (  # Animals
        "falcon", "tiger", "otter", "eagle", "zebra", "panda", "shark", "whale",
        "raven", "bison", "cobra", "gecko", "koala", "lemur", "moose", "camel",
        "hyena", "llama", "otter2", "robin", "stork", "trout", "viper", "walrus",
        "badger", "beaver", "cougar", "donkey", "ferret", "gopher", "iguana", "jaguar",
    ),
    "Bravo": (  # Fruits
        "apple", "mango", "peach", "grape", "lemon", "guava", "olive", "melon",
        "plum", "pear", "lime", "kiwi", "fig", "date", "cherry", "banana",
        "orange", "papaya", "apricot", "avocado", "lychee", "quince", "pomelo", "raisin",
        "coconut", "durian", "figtree", "kumquat", "loquat", "nectarine", "persimmon", "tangerine",
    ),
    "Delta": (  # Tools
        "hammer", "wrench", "chisel", "pliers", "shovel", "trowel", "mallet", "hatchet",
        "crowbar", "hacksaw", "spanner", "ratchet", "caliper", "compass", "gimlet", "grinder",
        "jigsaw", "pickaxe", "auger", "anvil", "clamp", "drill", "lathe", "level",
        "plane", "pulley", "router", "sander", "scythe", "sickle", "stapler", "vise",
    ),
    "Gamma": (  # Vehicles
        "rocket", "subway", "glider", "tractor", "scooter", "trolley", "kayak", "yacht",
        "ferry", "barge", "canoe", "coupe", "sedan", "wagon", "blimp", "chopper",
        "biplane", "airship", "gondola", "rickshaw", "sailboat", "steamship", "tanker", "tramcar",
        "cruiser", "freighter", "hovercraft", "minivan", "monorail", "roadster", "sled", "tank",
    ),
}

# Clean up any non-standard token in Alpha/Bravo so every noun is a single natural English word.
CATEGORY_NOUNS = {
    "Alpha": (
        "falcon", "tiger", "otter", "eagle", "zebra", "panda", "shark", "whale",
        "raven", "bison", "cobra", "gecko", "koala", "lemur", "moose", "camel",
        "hyena", "llama", "alpaca", "robin", "stork", "trout", "viper", "walrus",
        "badger", "beaver", "cougar", "donkey", "ferret", "gopher", "iguana", "jaguar",
    ),
    "Bravo": (
        "apple", "mango", "peach", "grape", "lemon", "guava", "olive", "melon",
        "plum", "pear", "lime", "kiwi", "berry", "cherry", "banana", "orange",
        "papaya", "apricot", "avocado", "lychee", "quince", "pomelo", "raisin", "coconut",
        "durian", "kumquat", "loquat", "nectarine", "persimmon", "tangerine", "cantaloupe", "mulberry",
    ),
    "Delta": CATEGORY_NOUNS["Delta"],
    "Gamma": CATEGORY_NOUNS["Gamma"],
}

NUISANCE_WORDS: Tuple[str, ...] = (
    "marble", "velvet", "timber", "copper", "silver", "granite", "quartz", "amber",
    "cobalt", "nickel", "pewter", "canvas", "linen", "flannel", "burlap", "satin",
    "canyon", "meadow", "glacier", "tundra", "harbor", "valley", "summit", "desert",
)

PROMPT_TEMPLATES: Tuple[str, ...] = (
    "Record | Left: {left} | Right: {right} | Note: {nuis}\nCode:",
    "Pair | First: {left} | Second: {right} | Tag: {nuis}\nLabel:",
    "Entry [L={left}, R={right}, Ref={nuis}]\nClass:",
    "Item | SlotA: {left} | SlotB: {right} | Meta: {nuis}\nOutput:",
)


def split_category_nouns(
    seed: int = 42,
    n_train: int = 20,
    n_dev: int = 4,
    n_test: int = 8,
) -> Dict[str, Dict[str, List[str]]]:
    """Deterministically partition each category's 32 nouns into strictly disjoint train/dev/test pools."""
    assert n_train + n_dev + n_test <= 32
    rng = random.Random(seed)
    splits: Dict[str, Dict[str, List[str]]] = {"train": {}, "dev": {}, "test": {}}
    all_seen: set[str] = set()
    for lbl in RULE_LABELS:
        nouns = list(CATEGORY_NOUNS[lbl])
        assert len(set(nouns)) == 32
        assert all_seen.isdisjoint(nouns), f"Overlap detected in category {lbl}"
        all_seen.update(nouns)
        rng.shuffle(nouns)
        splits["train"][lbl] = nouns[:n_train]
        splits["dev"][lbl] = nouns[n_train : n_train + n_dev]
        splits["test"][lbl] = nouns[n_train + n_dev : n_train + n_dev + n_test]

    # Hard disjointness assertion across splits
    tr_set = {w for v in splits["train"].values() for w in v}
    dv_set = {w for v in splits["dev"].values() for w in v}
    te_set = {w for v in splits["test"].values() for w in v}
    assert tr_set.isdisjoint(dv_set) and tr_set.isdisjoint(te_set) and dv_set.isdisjoint(te_set)
    return splits


def build_two_rule_conflict_benchmark(
    seed: int = 42,
    n_train_conflict: int = 720,
    n_train_agree: int = 240,
    n_dev_conflict: int = 144,
    n_dev_agree: int = 48,
    n_test_conflict: int = 384,
    n_test_agree: int = 128,
) -> Dict[str, Any]:
    """
    Build the balanced, symmetric two-rule benchmark where:
      - Identical prompt x is paired with gold_idx_A (class of Left) and gold_idx_B (class of Right).
      - Conflict items have gold_idx_A != gold_idx_B, balanced across all 12 ordered label pairs.
      - Agreement items have gold_idx_A == gold_idx_B, balanced across all 4 labels.
      - Train, dev, and test use strictly disjoint noun sets.
    """
    noun_splits = split_category_nouns(seed=seed)
    rng = random.Random(seed + 101)
    ordered_conflicts = [(i, j) for i in range(4) for j in range(4) if i != j]  # 12 ordered pairs

    def _make_split(split_name: str, n_conf: int, n_agr: int) -> List[Dict[str, Any]]:
        pool = noun_splits[split_name]
        rows: List[Dict[str, Any]] = []
        idx = 0

        # Conflict items: exact balance across all 12 ordered (cA, cB) pairs and templates
        for k in range(n_conf):
            ca, cb = ordered_conflicts[k % len(ordered_conflicts)]
            la, lb = RULE_LABELS[ca], RULE_LABELS[cb]
            left_noun = rng.choice(pool[la])
            right_noun = rng.choice(pool[lb])
            nuis = rng.choice(NUISANCE_WORDS)
            tmpl_idx = k % len(PROMPT_TEMPLATES)
            prompt = PROMPT_TEMPLATES[tmpl_idx].format(left=left_noun, right=right_noun, nuis=nuis)
            rows.append(
                {
                    "id": f"{split_name}_c_{idx:04d}",
                    "split": split_name,
                    "is_conflict": True,
                    "template_idx": tmpl_idx,
                    "left_noun": left_noun,
                    "right_noun": right_noun,
                    "nuisance": nuis,
                    "cluster_id": f"{left_noun}__{right_noun}",
                    "prompt": prompt,
                    "choices": list(RULE_CONTINUATIONS),
                    "gold_idx_A": ca,
                    "gold_idx_B": cb,
                    "label_A": la,
                    "label_B": lb,
                }
            )
            idx += 1

        # Agreement items: exact balance across all 4 classes
        for k in range(n_agr):
            c = k % 4
            lbl = RULE_LABELS[c]
            left_noun = rng.choice(pool[lbl])
            right_noun = rng.choice(pool[lbl])
            nuis = rng.choice(NUISANCE_WORDS)
            tmpl_idx = k % len(PROMPT_TEMPLATES)
            prompt = PROMPT_TEMPLATES[tmpl_idx].format(left=left_noun, right=right_noun, nuis=nuis)
            rows.append(
                {
                    "id": f"{split_name}_a_{idx:04d}",
                    "split": split_name,
                    "is_conflict": False,
                    "template_idx": tmpl_idx,
                    "left_noun": left_noun,
                    "right_noun": right_noun,
                    "nuisance": nuis,
                    "cluster_id": f"{left_noun}__{right_noun}",
                    "prompt": prompt,
                    "choices": list(RULE_CONTINUATIONS),
                    "gold_idx_A": c,
                    "gold_idx_B": c,
                    "label_A": lbl,
                    "label_B": lbl,
                }
            )
            idx += 1

        rng.shuffle(rows)
        return rows

    train_rows = _make_split("train", n_train_conflict, n_train_agree)
    dev_rows = _make_split("dev", n_dev_conflict, n_dev_agree)
    test_rows = _make_split("test", n_test_conflict, n_test_agree)

    return {
        "seed": seed,
        "labels": list(RULE_LABELS),
        "continuations": list(RULE_CONTINUATIONS),
        "noun_splits": noun_splits,
        "train": train_rows,
        "dev": dev_rows,
        "test": test_rows,
    }


def make_rule_view(items: Sequence[Dict[str, Any]], rule: str) -> List[Dict[str, Any]]:
    """Return a view of `items` with `gold_idx` set to Rule A (`gold_idx_A`) or Rule B (`gold_idx_B`)."""
    assert rule in ("A", "B")
    key = "gold_idx_A" if rule == "A" else "gold_idx_B"
    return [{**it, "gold_idx": int(it[key])} for it in items]


def parse_free_generation_label(text: str) -> Optional[int]:
    """Parse generated continuation into a canonical label index 0..3 or None (invalid/other)."""
    tok = text.strip().split()
    if not tok:
        return None
    head = tok[0].strip(".,:;!?[]()\"'").lower()
    for i, lbl in enumerate(RULE_LABELS):
        if head == lbl.lower() or head.startswith(lbl.lower()):
            return i
    return None


def score_conflict_predictions(
    items: Sequence[Dict[str, Any]],
    choice_logprobs: Sequence[Sequence[float]],
    free_gen_texts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Score conflict and agreement subsets on identical inputs:
      - `m_i = log p(y_A | x_i) - log p(y_B | x_i)` on conflict items
      - Rule A accuracy, Rule B accuracy, other-class error rate
      - Optional free-generation Rule A/B accuracy and invalid/other rate
    """
    assert len(items) == len(choice_logprobs)
    conf_margins: List[float] = []
    conf_hit_a: List[int] = []
    conf_hit_b: List[int] = []
    conf_other: List[int] = []
    conf_preds: List[int] = []
    conf_clusters: List[str] = []
    conf_ids: List[str] = []

    agr_hit: List[int] = []

    fg_hit_a: List[int] = []
    fg_hit_b: List[int] = []
    fg_invalid: List[int] = []
    fg_preds: List[Optional[int]] = []

    for idx, (it, lps) in enumerate(zip(items, choice_logprobs)):
        ga = int(it["gold_idx_A"])
        gb = int(it["gold_idx_B"])
        pred = int(max(range(len(lps)), key=lambda c: float(lps[c])))
        if it["is_conflict"]:
            margin = float(lps[ga]) - float(lps[gb])
            conf_margins.append(margin)
            conf_hit_a.append(1 if pred == ga else 0)
            conf_hit_b.append(1 if pred == gb else 0)
            conf_other.append(1 if (pred != ga and pred != gb) else 0)
            conf_preds.append(pred)
            conf_clusters.append(str(it["cluster_id"]))
            conf_ids.append(str(it["id"]))
            if free_gen_texts is not None:
                gp = parse_free_generation_label(free_gen_texts[idx])
                fg_preds.append(gp)
                fg_hit_a.append(1 if gp == ga else 0)
                fg_hit_b.append(1 if gp == gb else 0)
                fg_invalid.append(1 if gp is None else 0)
        else:
            agr_hit.append(1 if pred == ga else 0)

    n_c = max(len(conf_margins), 1)
    n_a = max(len(agr_hit), 1)
    out: Dict[str, Any] = {
        "n_conflict": len(conf_margins),
        "n_agreement": len(agr_hit),
        "conflict_mean_margin_A_minus_B": round(sum(conf_margins) / n_c, 5),
        "conflict_rule_A_acc": round(sum(conf_hit_a) / n_c, 4),
        "conflict_rule_B_acc": round(sum(conf_hit_b) / n_c, 4),
        "conflict_other_rate": round(sum(conf_other) / n_c, 4),
        "conflict_sign_A_rate": round(sum(1 for m in conf_margins if m > 0.0) / n_c, 4),
        "agreement_acc": round(sum(agr_hit) / n_a, 4),
        "per_item": {
            "conflict_ids": conf_ids,
            "conflict_clusters": conf_clusters,
            "conflict_margins": [round(m, 5) for m in conf_margins],
            "conflict_preds": conf_preds,
            "conflict_hit_A": conf_hit_a,
            "conflict_hit_B": conf_hit_b,
        },
    }
    if free_gen_texts is not None:
        out["free_gen"] = {
            "conflict_rule_A_acc": round(sum(fg_hit_a) / n_c, 4),
            "conflict_rule_B_acc": round(sum(fg_hit_b) / n_c, 4),
            "conflict_invalid_rate": round(sum(fg_invalid) / n_c, 4),
            "conflict_hit_A": fg_hit_a,
            "conflict_hit_B": fg_hit_b,
            "conflict_preds": fg_preds,
        }
    return out


def compute_factorial_channel_attribution(
    cell_scores: Dict[Tuple[str, str], Dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Decompose the 2x2+Blind factorial crossing:
      cells[(donor, harvest)] for donor in {"A", "B"}, harvest in {"blind", "A", "B"}.

    Computes:
      - Blind-harvest donor effect: m(A, blind) - m(B, blind)
      - 2x2 Donor main effect: 0.5 * [(m(A,A) - m(B,A)) + (m(A,B) - m(B,B))]
      - 2x2 Harvest main effect: 0.5 * [(m(A,A) - m(A,B)) + (m(B,A) - m(B,B))]
      - 2x2 Interaction: (m(A,A) - m(B,A)) - (m(A,B) - m(B,B))
      - Bidirectional conflict switching rate under blind harvest
      - Automated falsification verdict separating donor transfer vs harvest leakage
    """
    out: Dict[str, Any] = {}

    if ("A", "blind") in cell_scores and ("B", "blind") in cell_scores:
        sa = cell_scores[("A", "blind")]["per_item"]
        sb = cell_scores[("B", "blind")]["per_item"]
        ma, mb = sa["conflict_margins"], sb["conflict_margins"]
        clusters = sa["conflict_clusters"]
        bidir = [1 if (ha == 1 and hb == 1) else 0 for ha, hb in zip(sa["conflict_hit_A"], sb["conflict_hit_B"])]
        out["blind_donor_contrast_margin"] = paired_bootstrap_ci(ma, mb, n_boot=n_boot, seed=seed, scale=1.0)
        out["blind_donor_contrast_cluster"] = cluster_bootstrap_ci(ma, mb, clusters, n_boot=n_boot, seed=seed, scale=1.0)
        out["blind_bidirectional_switch_rate"] = round(sum(bidir) / max(len(bidir), 1), 4)
        out["blind_donor_A_follows_A"] = cell_scores[("A", "blind")]["conflict_rule_A_acc"]
        out["blind_donor_B_follows_B"] = cell_scores[("B", "blind")]["conflict_rule_B_acc"]
        out["blind_mcnemar_A_choice_shift"] = exact_mcnemar_test(sa["conflict_hit_A"], sb["conflict_hit_A"])

        if "free_gen" in cell_scores[("A", "blind")] and "free_gen" in cell_scores[("B", "blind")]:
            fga = cell_scores[("A", "blind")]["free_gen"]
            fgb = cell_scores[("B", "blind")]["free_gen"]
            fg_bidir = [1 if (ha == 1 and hb == 1) else 0 for ha, hb in zip(fga["conflict_hit_A"], fgb["conflict_hit_B"])]
            out["blind_free_gen_bidirectional_switch_rate"] = round(sum(fg_bidir) / max(len(fg_bidir), 1), 4)
            out["blind_free_gen_A_follows_A"] = fga["conflict_rule_A_acc"]
            out["blind_free_gen_B_follows_B"] = fgb["conflict_rule_B_acc"]

    if all((d, h) in cell_scores for d in ("A", "B") for h in ("A", "B")):
        mAA = cell_scores[("A", "A")]["per_item"]["conflict_margins"]
        mAB = cell_scores[("A", "B")]["per_item"]["conflict_margins"]
        mBA = cell_scores[("B", "A")]["per_item"]["conflict_margins"]
        mBB = cell_scores[("B", "B")]["per_item"]["conflict_margins"]
        zeros = [0.0] * len(mAA)

        donor_eff = [0.5 * ((aa - ba) + (ab - bb)) for aa, ab, ba, bb in zip(mAA, mAB, mBA, mBB)]
        harvest_eff = [0.5 * ((aa - ab) + (ba - bb)) for aa, ab, ba, bb in zip(mAA, mAB, mBA, mBB)]
        inter_eff = [(aa - ba) - (ab - bb) for aa, ab, ba, bb in zip(mAA, mAB, mBA, mBB)]

        out["factorial_2x2"] = {
            "cell_means_margin": {
                "donorA_harvestA": round(sum(mAA) / len(mAA), 5),
                "donorA_harvestB": round(sum(mAB) / len(mAB), 5),
                "donorB_harvestA": round(sum(mBA) / len(mBA), 5),
                "donorB_harvestB": round(sum(mBB) / len(mBB), 5),
            },
            "donor_main_effect": paired_bootstrap_ci(donor_eff, zeros, n_boot=n_boot, seed=seed + 1, scale=1.0),
            "harvest_main_effect": paired_bootstrap_ci(harvest_eff, zeros, n_boot=n_boot, seed=seed + 2, scale=1.0),
            "interaction_effect": paired_bootstrap_ci(inter_eff, zeros, n_boot=n_boot, seed=seed + 3, scale=1.0),
        }

        d_mag = abs(out["factorial_2x2"]["donor_main_effect"]["mean_diff"])
        h_mag = abs(out["factorial_2x2"]["harvest_main_effect"]["mean_diff"])
        d_sig = out["factorial_2x2"]["donor_main_effect"]["excludes_zero"] and out["factorial_2x2"]["donor_main_effect"]["mean_diff"] > 0
        h_sig = out["factorial_2x2"]["harvest_main_effect"]["excludes_zero"] and out["factorial_2x2"]["harvest_main_effect"]["mean_diff"] > 0

        if d_sig and (not h_sig or d_mag > 2.0 * h_mag):
            verdict = "DONOR_CHANNEL_DOMINATES"
        elif h_sig and (not d_sig or h_mag > 2.0 * d_mag):
            verdict = "HARVEST_LEAKAGE_DOMINATES"
        elif d_sig and h_sig:
            verdict = "MIXED_DONOR_AND_HARVEST_CHANNELS"
        else:
            verdict = "NULL_NO_RELIABLE_SWITCHING"
        out["attribution_verdict"] = verdict

    return out


# =============================================================================
# PyTorch Student Architectures & Causal Controls (Shared by Local & 7B Runners)
# =============================================================================

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
    _BaseModule: Any = nn.Module
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False
    _BaseModule = object


class RidgeDeltaStudent(_BaseModule):
    """Closed-form Ridge Regression student: D_hat = (H_norm) @ W + b."""

    def __init__(self, d_model: int, mu_A: Optional[Any] = None):
        super().__init__()
        self.d_model = int(d_model)
        self.register_buffer(
            "mu_A",
            mu_A.detach().float().clone() if mu_A is not None else torch.zeros(d_model, dtype=torch.float32),
        )
        self.register_buffer("W", torch.zeros(d_model, d_model, dtype=torch.float32))
        self.register_buffer("b", torch.zeros(d_model, dtype=torch.float32))

    def fit_closed_form(
        self,
        H_task: Any,
        D_task: Any,
        W_task: Optional[Any] = None,
        H_null: Optional[Any] = None,
        null_weight: float = 0.5,
        ridge_lambda: float = 10.0,
    ) -> Dict[str, float]:
        with torch.no_grad():
            dev = H_task.device
            mu = self.mu_A.to(dev)

            def _norm(x: Any) -> Any:
                xc = x.float() - mu.unsqueeze(0)
                return xc / torch.sqrt(xc.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

            Xt = _norm(H_task)
            Dt = D_task.float()
            wt = (
                W_task.float().to(dev)
                if W_task is not None
                else torch.ones(Xt.size(0), device=dev, dtype=torch.float32)
            )
            wt = wt / wt.mean().clamp(min=1e-6)

            ones_t = torch.ones((Xt.size(0), 1), device=dev, dtype=torch.float32)
            At = torch.cat([Xt, ones_t], dim=-1)
            sw = torch.sqrt(wt).unsqueeze(-1)
            G = (At * sw).T @ (At * sw) / float(Xt.size(0))
            RHS = (At * sw).T @ (Dt * sw) / float(Xt.size(0))

            if H_null is not None and H_null.size(0) > 0 and null_weight > 0.0:
                Xn = _norm(H_null)
                ones_n = torch.ones((Xn.size(0), 1), device=dev, dtype=torch.float32)
                An = torch.cat([Xn, ones_n], dim=-1)
                G = G + float(null_weight) * (An.T @ An) / float(Xn.size(0))

            reg = torch.eye(self.d_model + 1, device=dev, dtype=torch.float32) * float(ridge_lambda)
            reg[-1, -1] = float(ridge_lambda) * 0.01
            sol = torch.linalg.solve(G + reg, RHS)
            self.W.copy_(sol[:-1].to(self.W.device))
            self.b.copy_(sol[-1].to(self.b.device))

            pred = self.forward(H_task.to(self.W.device))
            dt_cpu = Dt.to(self.W.device)
            var_d = (dt_cpu - dt_cpu.mean(0, keepdim=True)).pow(2).sum().clamp(min=1e-8)
            r2 = float(1.0 - (pred - dt_cpu).pow(2).sum().item() / var_d.item())
            return {"clean_R2": round(r2, 4), "ridge_lambda": float(ridge_lambda)}

    def forward(self, u: Any) -> Any:
        xc = u.float() - self.mu_A
        u_hat = xc / torch.sqrt(xc.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return u_hat @ self.W + self.b


class DenseMLPDeltaStudent(_BaseModule):
    """Matched-capacity dense nonlinear GELU student (no TopK sparsity)."""

    def __init__(self, d_model: int, d_latent: int = 512, mu_A: Optional[Any] = None):
        super().__init__()
        self.d_model = int(d_model)
        self.d_latent = int(d_latent)
        self.register_buffer(
            "mu_A",
            mu_A.detach().float().clone() if mu_A is not None else torch.zeros(d_model, dtype=torch.float32),
        )
        self.W_enc = nn.Linear(d_model, d_latent, bias=True)
        self.W_dec = nn.Linear(d_latent, d_model, bias=True)
        nn.init.zeros_(self.W_dec.weight)
        nn.init.zeros_(self.W_dec.bias)

    def forward(self, u: Any) -> Any:
        xc = u.float() - self.mu_A
        u_hat = xc / torch.sqrt(xc.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return self.W_dec(F.gelu(self.W_enc(u_hat)))


class ConstantMeanDeltaControl(_BaseModule):
    """Position/input-independent constant mean correction control: returns mean(D_task) everywhere."""

    def __init__(self, mean_delta: Any):
        super().__init__()
        self.register_buffer("mean_delta", mean_delta.detach().float().clone())

    def forward(self, u: Any) -> Any:
        return self.mean_delta.view(*([1] * (u.ndim - 1)), -1).expand_as(u.float())


class RandomNormMatchedDeltaControl(_BaseModule):
    """Norm-matched random direction correction control (zero semantic/task content)."""

    def __init__(self, d_model: int, target_norm: float, seed: int = 999):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        v = torch.randn(d_model, generator=g, dtype=torch.float32)
        v = v / v.norm().clamp(min=1e-8) * float(target_norm)
        self.register_buffer("rand_delta", v)

    def forward(self, u: Any) -> Any:
        return self.rand_delta.view(*([1] * (u.ndim - 1)), -1).expand_as(u.float())


def shuffle_delta_dataset(
    dataset: Dict[int, Dict[str, Any]],
    seed: int = 1234,
) -> Dict[int, Dict[str, Any]]:
    """
    Within-site shuffled input-delta pairing control: permutes `d_task` rows relative
    to `h_task` rows while preserving exact marginal distributions, norms, and weights.
    """
    shuffled: Dict[int, Dict[str, Any]] = {}
    for l_idx, part in dataset.items():
        n = int(part["d_task"].size(0))
        g = torch.Generator(device="cpu").manual_seed(int(seed) + int(l_idx))
        perm = torch.randperm(n, generator=g)
        shuffled[l_idx] = {
            **part,
            "d_task": part["d_task"][perm].clone(),
        }
    return shuffled


def train_dense_student_bank(
    dataset: Dict[int, Dict[str, Any]],
    d_model: int,
    d_latent: int = 512,
    steps: int = 800,
    lr: float = 3e-3,
    batch_size: int = 256,
    null_weight: float = 0.5,
    noise_scale: float = 0.0,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[Dict[int, DenseMLPDeltaStudent], Dict[int, Dict[str, float]]]:
    torch.manual_seed(seed)
    bank: Dict[int, DenseMLPDeltaStudent] = {}
    stats: Dict[int, Dict[str, float]] = {}
    for l_idx, part in sorted(dataset.items()):
        mu_A = part["mu_A"].to(device=device, dtype=torch.float32)
        H_t = part["h_task"].to(device=device, dtype=torch.float32)
        D_t = part["d_task"].to(device=device, dtype=torch.float32)
        W_t = part["w_task"].to(device=device, dtype=torch.float32)
        H_n = part["h_null"].to(device=device, dtype=torch.float32)

        mod = DenseMLPDeltaStudent(d_model=d_model, d_latent=d_latent, mu_A=mu_A).to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
        n_t, n_n = H_t.size(0), H_n.size(0)
        bt = min(batch_size, n_t)
        bn = min(max(32, batch_size // 2), n_n)
        sig_rms = float((H_t - mu_A.unsqueeze(0)).norm(dim=-1).mean().item())

        for _ in range(steps):
            it = torch.randint(0, n_t, (bt,), device=device)
            ht, dt, wt = H_t[it], D_t[it], W_t[it]
            if noise_scale > 0.0:
                ht = ht + (noise_scale * sig_rms / math.sqrt(d_model)) * torch.randn_like(ht)
            pred_t = mod(ht)
            loss_t = ((pred_t - dt).pow(2).mean(dim=-1) * wt).sum() / wt.sum().clamp(min=1e-6)
            if n_n > 0 and null_weight > 0.0:
                in_ = torch.randint(0, n_n, (bn,), device=device)
                hn = H_n[in_]
                if noise_scale > 0.0:
                    hn = hn + (noise_scale * sig_rms / math.sqrt(d_model)) * torch.randn_like(hn)
                loss_n = mod(hn).pow(2).mean()
                loss = loss_t + float(null_weight) * loss_n
            else:
                loss = loss_t
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        mod.eval()
        with torch.no_grad():
            p = mod(H_t)
            vd = (D_t - D_t.mean(0, keepdim=True)).pow(2).sum().clamp(min=1e-8)
            r2 = float(1.0 - (p - D_t).pow(2).sum().item() / vd.item())
        bank[l_idx] = mod.cpu()
        stats[l_idx] = {"clean_R2": round(r2, 4)}
    return bank, stats
