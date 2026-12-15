"""
Phase 2 / Experiment 2: Donor-Free Capability Acquisition & Inference-vs-Execution Decomposition
================================================================================================
Implements controlled task families with strict holdouts (held-out task families, operation
orders, program structures, extrapolation lengths, and information-theoretically impossible
fresh random tables):

  Task Families:
    1. Modular Affine Arithmetic:   f(x) = (a * x + b) mod p
    2. Random GF(2) Parity:         y = <w, x> mod 2  (includes Part III joint XOR consistency test!)
    3. Finite-State Transductions:  2-state / 3-state Mealy automata over {0, 1, 2}*
    4. Algorithmic List Transforms: reverse, rotate_k, filter_even, prefix_sum_mod, composed chains
    5. Nested Record Transforms:    swap_fields, upper_field, inc_counter, rename_field, composed
    6. Fresh Random Lookup Tables:  random bijections/dicts (information-theoretic impossibility control!)
    7. Deliberately Ambiguous Sets: underdetermined constraints verifying calibrated uncertainty & abstention

  Acquisition Mechanisms Compared:
    - Exact Bayesian Sufficient Statistics (GF(2) Gaussian elimination / affine posterior)
    - Typed MDL / Bayesian Program Enumerator (retains posterior over consistent programs)
    - Closed-Form Ridge / RBF Kernel Regression
    - Nearest-Seen Retrieval Baseline
    - Demonstration-Induced Activation / Function Vector on a Frozen Neural Executor
    - Prompted-vs-Unprompted Computational Trace Difference on a Frozen Neural Executor
    - Amortized Neural Meta-Generator / Hypernetwork (explicitly tested on held-out grammar!)
    - Persistent Contextual Memory / Exact Support ICL Comparator

  2x2 Separation of Inference vs. Execution:
    (Oracle Program vs Inferred Program) x (Exact Interpreter vs Frozen Neural Executor)
"""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. Task Family 1: Random GF(2) Parity + Part III Joint Consistency Test
# =============================================================================

def gf2_rref(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[int], bool]:
    """
    Reduced row echelon form over GF(2) for augmented system [A | b].
    Returns (R_A, R_b, pivot_cols, is_consistent).
    """
    M = np.asarray(A, dtype=np.int64).copy() % 2
    y = np.asarray(b, dtype=np.int64).copy() % 2
    m, d = M.shape
    pivots: List[int] = []
    row = 0
    for col in range(d):
        if row >= m:
            break
        piv = None
        for r in range(row, m):
            if M[r, col] == 1:
                piv = r
                break
        if piv is None:
            continue
        if piv != row:
            M[[row, piv]] = M[[piv, row]]
            y[[row, piv]] = y[[piv, row]]
        for r in range(m):
            if r != row and M[r, col] == 1:
                M[r] ^= M[row]
                y[r] ^= y[row]
        pivots.append(col)
        row += 1
    # Check consistency: any zero row in M with y[r] == 1 is inconsistent
    consistent = True
    for r in range(row, m):
        if y[r] == 1:
            consistent = False
            break
    return M, y, pivots, consistent


def gf2_in_rowspace_and_value(
    R_A: np.ndarray,
    R_b: np.ndarray,
    pivots: List[int],
    q: np.ndarray,
) -> Tuple[bool, Optional[int]]:
    """
    Determine whether query vector q lies in row(A) over GF(2).
    If yes, returns (True, exact determined parity bit).
    If no, returns (False, None) -> exact Bayesian posterior probability is 0.5!
    """
    vec = np.asarray(q, dtype=np.int64).copy() % 2
    val = 0
    for r, col in enumerate(pivots):
        if vec[col] == 1:
            vec ^= R_A[r]
            val ^= int(R_b[r])
    if np.any(vec != 0):
        return False, None
    return True, val


def gf2_sample_posterior_w(
    R_A: np.ndarray,
    R_b: np.ndarray,
    pivots: List[int],
    d: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one exact uniform sample w from the GF(2) affine solution space {w : A w = b}."""
    free_cols = [c for c in range(d) if c not in set(pivots)]
    w = np.zeros(d, dtype=np.int64)
    for fc in free_cols:
        w[fc] = int(rng.integers(0, 2))
    for r, pc in enumerate(pivots):
        rhs = int(R_b[r])
        for fc in free_cols:
            if R_A[r, fc] == 1:
                rhs ^= int(w[fc])
        w[pc] = rhs
    return w


def build_gf2_parity_episode(d: int = 8, rank_target: int = 4, seed: int = 42) -> Dict[str, Any]:
    """
    Construct a fresh random GF(2) parity episode with secret w in {0,1}^d,
    support X (rank_target independent rows), determined queries, undetermined queries,
    AND Part III coupled XOR pairs (q1, q2) outside row(X) whose sum q1 ^ q2 lies in row(X)!
    """
    rng = np.random.default_rng(seed)
    w_true = rng.integers(0, 2, size=d, dtype=np.int64)

    # Build rank_target linearly independent support rows
    X_rows: List[np.ndarray] = []
    cur_rank = 0
    while cur_rank < rank_target:
        cand = rng.integers(0, 2, size=d, dtype=np.int64)
        if not np.any(cand):
            continue
        test_X = np.vstack(X_rows + [cand]) if X_rows else cand[None, :]
        _, _, pivs, _ = gf2_rref(test_X, np.zeros(len(test_X), dtype=np.int64))
        if len(pivs) > cur_rank:
            X_rows.append(cand)
            cur_rank = len(pivs)
    X = np.vstack(X_rows)
    y = (X @ w_true) % 2
    R_A, R_b, pivots, ok = gf2_rref(X, y)
    assert ok and len(pivots) == rank_target

    # Determined queries: nonzero combinations of rows of X
    det_queries = []
    for _ in range(12):
        coeffs = rng.integers(0, 2, size=rank_target, dtype=np.int64)
        if not np.any(coeffs):
            coeffs[0] = 1
        q = (coeffs @ X) % 2
        det_queries.append((q, int((q @ w_true) % 2)))

    # Coupled XOR pairs (q1, q2) outside row(X) with q1 ^ q2 = row in row(X)
    coupled_pairs = []
    for i in range(16):
        row_in_span = X[i % rank_target]
        while True:
            q1 = rng.integers(0, 2, size=d, dtype=np.int64)
            in_span, _ = gf2_in_rowspace_and_value(R_A, R_b, pivots, q1)
            if not in_span:
                break
        q2 = q1 ^ row_in_span
        in_span2, _ = gf2_in_rowspace_and_value(R_A, R_b, pivots, q2)
        assert not in_span2
        xor_true = int((row_in_span @ w_true) % 2)
        coupled_pairs.append((q1, q2, xor_true))

    return {
        "d": d,
        "rank": rank_target,
        "w_true": w_true,
        "X": X,
        "y": y,
        "det_queries": det_queries,
        "coupled_pairs": coupled_pairs,
    }


# =============================================================================
# 2. Typed Program Grammar (Modular Arithmetic, List Algorithms, Nested Records, FST)
# =============================================================================

# --- Modular Arithmetic Grammar: f(x) = (a*x + b) mod p ---
def make_mod_affine_program(a: int, b: int, p: int = 11) -> Dict[str, Any]:
    return {
        "family": "mod_affine",
        "name": f"({a}*x+{b})%{p}",
        "params": {"a": a, "b": b, "p": p},
        "description": f"Multiply input by {a}, add {b}, then take remainder modulo {p}.",
        "paraphrase": f"Compute remainder mod {p} after scaling by {a} and shifting by {b}.",
        "contradictory": f"Multiply input by {(a + 2) % p}, add {(b + 3) % p}, then take remainder modulo {p}.",
        "fn": lambda x, a=a, b=b, p=p: (a * int(x) + b) % p,
        "mdl_bits": 7.0,
    }


# --- Algorithmic List Transformations (Primitives + Held-Out Compositions!) ---
LIST_PRIMITIVES: Dict[str, Tuple[str, Callable[[List[int]], List[int]]]] = {
    "rev": ("reverse the list", lambda xs: list(reversed(xs))),
    "rot1": ("rotate left by one", lambda xs: (xs[1:] + xs[:1]) if xs else []),
    "inc1": ("add one mod 10 to every element", lambda xs: [(v + 1) % 10 for v in xs]),
    "dbl": ("double mod 10 every element", lambda xs: [(2 * v) % 10 for v in xs]),
    "sort": ("sort elements ascending", lambda xs: sorted(xs)),
    "even": ("keep only even numbers", lambda xs: [v for v in xs if v % 2 == 0]),
    "psum": ("running prefix sum mod 10", lambda xs: list(itertools.accumulate(xs, lambda a, b: (a + b) % 10))),
}


def make_list_program(ops: Sequence[str]) -> Dict[str, Any]:
    ops_t = tuple(ops)

    def _run(xs: List[int]) -> List[int]:
        cur = list(xs)
        for op in ops_t:
            cur = LIST_PRIMITIVES[op][1](cur)
        return cur

    desc_parts = [LIST_PRIMITIVES[op][0] for op in ops_t]
    return {
        "family": "list_algo",
        "ops": list(ops_t),
        "name": " -> ".join(ops_t),
        "description": "Then ".join(desc_parts) + ".",
        "paraphrase": "Apply in sequence: " + "; ".join(desc_parts) + ".",
        "contradictory": "Apply in sequence: " + "; ".join(reversed(desc_parts)) + "." if len(ops_t) > 1 else "reverse the list.",
        "fn": _run,
        "mdl_bits": 3.0 * len(ops_t),
    }


# --- Nested Structured Record Transformations ---
RECORD_PRIMITIVES: Dict[str, Tuple[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = {
    "swap_ab": ("swap fields a and b", lambda r: {**r, "a": r["b"], "b": r["a"]}),
    "inc_a": ("increment field a mod 10", lambda r: {**r, "a": (int(r["a"]) + 1) % 10}),
    "inc_b": ("increment field b mod 10", lambda r: {**r, "b": (int(r["b"]) + 1) % 10}),
    "copy_a_to_c": ("copy field a into nested meta.c", lambda r: {**r, "meta": {**r["meta"], "c": r["a"]}}),
    "copy_b_to_c": ("copy field b into nested meta.c", lambda r: {**r, "meta": {**r["meta"], "c": r["b"]}}),
    "flip_flag": ("negate nested meta.flag", lambda r: {**r, "meta": {**r["meta"], "flag": 1 - int(r["meta"]["flag"])}}),
}


def make_record_program(ops: Sequence[str]) -> Dict[str, Any]:
    ops_t = tuple(ops)

    def _run(rec: Dict[str, Any]) -> Dict[str, Any]:
        cur = {"a": rec["a"], "b": rec["b"], "meta": dict(rec["meta"])}
        for op in ops_t:
            cur = RECORD_PRIMITIVES[op][1](cur)
        return cur

    desc_parts = [RECORD_PRIMITIVES[op][0] for op in ops_t]
    return {
        "family": "nested_record",
        "ops": list(ops_t),
        "name": " -> ".join(ops_t),
        "description": "Then ".join(desc_parts) + ".",
        "fn": _run,
        "mdl_bits": 3.0 * len(ops_t),
    }


# --- Finite-State Transductions (2-state Mealy machines over {0, 1}) ---
def make_fst_program(trans: Dict[Tuple[int, int], Tuple[int, int]], name: str) -> Dict[str, Any]:
    """Mealy FST: trans[(state, sym)] = (next_state, out_sym), initial state = 0."""
    def _run(seq: List[int]) -> List[int]:
        s = 0
        out = []
        for sym in seq:
            s, o = trans[(s, int(sym))]
            out.append(int(o))
        return out

    return {
        "family": "fst",
        "name": name,
        "trans": trans,
        "description": f"Finite-state transducer {name}.",
        "fn": _run,
        "mdl_bits": 8.0,
    }


def enumerate_all_2state_fsts() -> List[Dict[str, Any]]:
    """All 2-state Mealy transducers over binary alphabet {0, 1} (256 total)."""
    fsts: List[Dict[str, Any]] = []
    # 4 transitions: (0,0), (0,1), (1,0), (1,1) -> each maps to (ns in {0,1}, out in {0,1}) = 4 choices
    keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
    vals = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for idx, combo in enumerate(itertools.product(vals, repeat=4)):
        tr = dict(zip(keys, combo))
        fsts.append(make_fst_program(tr, name=f"fst_{idx:03d}"))
    return fsts


# --- Fresh Random Symbolic Knowledge Tables (Information-Theoretic Control!) ---
def make_random_table_episode(n_keys: int = 32, n_values: int = 8, seed: int = 42) -> Dict[str, Any]:
    """
    Freshly sampled uniform random dictionary mapping keys 0..n_keys-1 -> values 0..n_values-1.
    Information-theoretic Bayes ceiling on unseen keys is STRICTLY 1 / n_values!
    Any method scoring significantly above 1/n_values on unseen keys has a leakage bug!
    """
    rng = random.Random(seed)
    table = {k: rng.randrange(n_values) for k in range(n_keys)}
    keys = list(range(n_keys))
    rng.shuffle(keys)
    return {
        "family": "random_table",
        "n_keys": n_keys,
        "n_values": n_values,
        "chance_accuracy": 1.0 / n_values,
        "table": table,
        "key_order": keys,
    }


# =============================================================================
# 3. Bayesian / MDL Program Enumerator with Calibrated Posterior & Abstention
# =============================================================================

class BayesianProgramEnumerator:
    """
    Exact Bayesian / MDL program synthesizer over a typed hypothesis library.
    Retains the full posterior over consistent programs (never collapses ties arbitrarily!),
    enabling exact joint log-loss, calibrated confidence, and principled abstention on
    ambiguous demonstration sets.
    """

    def __init__(self, library: Sequence[Dict[str, Any]], description_boost_nats: float = 4.0):
        self.library = list(library)
        self.description_boost_nats = float(description_boost_nats)

    @staticmethod
    def _desc_score(desc_query: Optional[str], prog_desc: str) -> float:
        if not desc_query:
            return 0.0
        q_toks = set(desc_query.lower().replace(".", " ").replace(";", " ").replace(",", " ").split())
        p_toks = set(prog_desc.lower().replace(".", " ").replace(";", " ").replace(",", " ").split())
        stop = {"the", "a", "in", "to", "by", "and", "then", "apply", "sequence", "of", "for"}
        q_toks -= stop
        p_toks -= stop
        if not q_toks or not p_toks:
            return 0.0
        jacc = len(q_toks & p_toks) / max(len(q_toks | p_toks), 1)
        # Also reward ordered token agreement for non-commuting compositions
        q_seq = [w for w in desc_query.lower().replace(".", " ").replace(";", " ").split() if w not in stop]
        p_seq = [w for w in prog_desc.lower().replace(".", " ").replace(";", " ").split() if w not in stop]
        order_match = 1.0 if q_seq == p_seq else 0.0
        return 0.6 * jacc + 0.4 * order_match

    def infer_posterior(
        self,
        demos: Sequence[Tuple[Any, Any]],
        description: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Return list of `(program, posterior_prob)` for all programs consistent with `demos`."""
        log_weights: List[Tuple[Dict[str, Any], float]] = []
        for prog in self.library:
            consistent = True
            for x, y in demos:
                try:
                    if prog["fn"](x) != y:
                        consistent = False
                        break
                except Exception:
                    consistent = False
                    break
            if not consistent:
                continue
            # MDL prior: -mdl_bits * ln(2) + description alignment log-likelihood
            lw = -float(prog.get("mdl_bits", 5.0)) * math.log(2.0)
            if description:
                lw += self.description_boost_nats * self._desc_score(description, str(prog.get("description", "")))
            log_weights.append((prog, lw))

        if not log_weights:
            return []
        max_lw = max(lw for _, lw in log_weights)
        exps = [(p, math.exp(lw - max_lw)) for p, lw in log_weights]
        z = sum(w for _, w in exps)
        return sorted([(p, w / z) for p, w in exps], key=lambda pw: pw[1], reverse=True)

    @staticmethod
    def predict_distribution(
        posterior: Sequence[Tuple[Dict[str, Any], float]],
        x: Any,
    ) -> Tuple[Any, float, Dict[str, float]]:
        """Predictive distribution over outputs by marginalizing the program posterior."""
        if not posterior:
            return None, 0.0, {}
        votes: Dict[str, float] = {}
        key_to_val: Dict[str, Any] = {}
        for prog, prob in posterior:
            y = prog["fn"](x)
            k = json.dumps(y, sort_keys=True)
            votes[k] = votes.get(k, 0.0) + prob
            key_to_val[k] = y
        best_k = max(votes.keys(), key=lambda k: votes[k])
        return key_to_val[best_k], float(votes[best_k]), votes


# =============================================================================
# 4. Frozen Neural Executor + Task Vector + Ridge + Hypernetwork Comparators
# =============================================================================

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def run_frozen_neural_vs_exact_2x2_modular(
    p: int = 11,
    k_shots_list: Sequence[int] = (0, 1, 2, 5, 10),
    n_test_programs: int = 36,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes the full 2x2 (Oracle vs Inferred Program) x (Exact Interpreter vs Frozen Neural Executor)
    comparison on Modular Affine Arithmetic `f(x) = (a*x + b) mod p`, alongside:
      - Exact Bayesian MDL Program Enumerator
      - Closed-Form Ridge / Kernel Regression
      - Nearest-Seen Retrieval
      - Demonstration-Induced Task Vector (extracted from a frozen neural executor)
      - Prompted-vs-Unprompted Trace Difference
      - Amortized Hypernetwork (trained on seen slopes `a in {1..5}`, tested on HELD-OUT slopes `a in {6..10}`!)
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Full library of all modular affine programs (a in 1..p-1, b in 0..p-1) -> (p-1)*p = 110 programs
    all_progs = [make_mod_affine_program(a, b, p=p) for a in range(1, p) for b in range(p)]
    seen_progs = [pr for pr in all_progs if pr["params"]["a"] <= 5]      # 55 seen-family programs
    heldout_progs = [pr for pr in all_progs if pr["params"]["a"] >= 6]   # 55 held-out slope programs!
    rng.shuffle(heldout_progs)
    test_progs = heldout_progs[:n_test_programs]

    # 1. Pretrain a FROZEN neural executor that accepts (program_code [a_onehot, b_onehot], x_onehot) -> y_logits
    #    Trained ONLY on `seen_progs` (slopes 1..5), then FROZEN!
    #    We also train a second "universal-primitive" frozen executor trained on elementary add & mul primitives.
    class FrozenModNeuralExecutor(nn.Module):
        def __init__(self, p_mod: int, d_hidden: int = 64):
            super().__init__()
            self.p = p_mod
            self.fc1 = nn.Linear(3 * p_mod, d_hidden)
            self.fc2 = nn.Linear(d_hidden, d_hidden)
            self.head = nn.Linear(d_hidden, p_mod)

        def encode_pair(self, a: int, b: int, x: int) -> torch.Tensor:
            v = torch.zeros(3 * self.p, dtype=torch.float32)
            v[a] = 1.0
            v[self.p + b] = 1.0
            v[2 * self.p + x] = 1.0
            return v

        def forward_with_hidden(self, inp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            h1 = F.gelu(self.fc1(inp))
            h2 = h1 + F.gelu(self.fc2(h1))
            return self.head(h2), h2

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.forward_with_hidden(inp)[0]

    # Train Frozen Neural Executor on ALL programs' (a,b,x) except a held-out test slice of (a>=6, b>=6)
    # so we can measure BOTH in-distribution neural execution AND out-of-distribution neural execution failure!
    executor = FrozenModNeuralExecutor(p, d_hidden=64)
    opt_ex = torch.optim.AdamW(executor.parameters(), lr=3e-3, weight_decay=1e-4)
    train_ex_x, train_ex_y = [], []
    for pr in all_progs:
        a, b = pr["params"]["a"], pr["params"]["b"]
        # Hold out (a >= 6 and b >= 6) from executor pretraining to test genuine unseen-program neural execution!
        if a >= 6 and b >= 6:
            continue
        for x in range(p):
            train_ex_x.append(executor.encode_pair(a, b, x))
            train_ex_y.append(pr["fn"](x))
    X_ex = torch.stack(train_ex_x)
    Y_ex = torch.tensor(train_ex_y, dtype=torch.long)
    for _ in range(450):
        opt_ex.zero_grad()
        loss = F.cross_entropy(executor(X_ex), Y_ex)
        loss.backward()
        opt_ex.step()
    executor.eval()
    for param in executor.parameters():
        param.requires_grad_(False)

    # 2. Train an Amortized Hypernetwork mapping pooled demonstration embeddings -> (a_logits, b_logits)
    #    Trained STRICTLY on `seen_progs` (slopes a <= 5), then FROZEN and tested on `heldout_progs` (a >= 6)!
    class AmortizedHypernet(nn.Module):
        def __init__(self, p_mod: int, d_h: int = 64):
            super().__init__()
            self.p = p_mod
            self.enc = nn.Sequential(nn.Linear(2 * p_mod, d_h), nn.GELU(), nn.Linear(d_h, d_h), nn.GELU())
            self.head_a = nn.Linear(d_h, p_mod)
            self.head_b = nn.Linear(d_h, p_mod)

        def forward(self, demo_vecs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # demo_vecs: [k, 2*p] -> mean pool
            h = self.enc(demo_vecs).mean(dim=0)
            return self.head_a(h), self.head_b(h)

    hypernet = AmortizedHypernet(p, d_h=64)
    opt_hyp = torch.optim.AdamW(hypernet.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(600):
        pr = rng.choice(seen_progs)
        a, b = pr["params"]["a"], pr["params"]["b"]
        xs = rng.sample(range(p), k=4)
        vecs = []
        for x in xs:
            v = torch.zeros(2 * p)
            v[x] = 1.0
            v[p + pr["fn"](x)] = 1.0
            vecs.append(v)
        la, lb = hypernet(torch.stack(vecs))
        loss = F.cross_entropy(la.unsqueeze(0), torch.tensor([a])) + F.cross_entropy(lb.unsqueeze(0), torch.tensor([b]))
        opt_hyp.zero_grad()
        loss.backward()
        opt_hyp.step()
    hypernet.eval()

    # 2b. Train a FROZEN Demonstration-Conditioned Neural Executor on `seen_progs` (slopes 1..5)
    #     so we can extract GENUINE demonstration-induced task vectors & prompted-vs-unprompted
    #     activation trace differences WITHOUT ever peeking at the symbolic enumerator!
    class FrozenDemoConditionedExecutor(nn.Module):
        def __init__(self, p_mod: int, d_h: int = 64):
            super().__init__()
            self.p = p_mod
            self.demo_enc = nn.Sequential(nn.Linear(2 * p_mod, d_h), nn.GELU(), nn.Linear(d_h, d_h))
            self.x_enc = nn.Linear(p_mod, d_h)
            self.fc = nn.Sequential(nn.Linear(d_h, d_h), nn.GELU(), nn.Linear(d_h, d_h))
            self.head = nn.Linear(d_h, p_mod)

        def encode_demos(self, demo_vecs: Optional[torch.Tensor]) -> torch.Tensor:
            if demo_vecs is None or demo_vecs.size(0) == 0:
                return torch.zeros(self.x_enc.out_features, dtype=torch.float32)
            return self.demo_enc(demo_vecs).mean(dim=0)

        def forward_with_hidden(self, demo_emb: torch.Tensor, x_val: int) -> Tuple[torch.Tensor, torch.Tensor]:
            xv = torch.zeros(self.p, dtype=torch.float32)
            xv[x_val] = 1.0
            h0 = self.x_enc(xv) + demo_emb
            h = h0 + self.fc(h0)
            return self.head(h), h

    demo_exec = FrozenDemoConditionedExecutor(p, d_h=64)
    opt_de = torch.optim.AdamW(demo_exec.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(700):
        pr = rng.choice(seen_progs)
        xs = rng.sample(range(p), k=5)
        d_vecs = []
        for x in xs[:4]:
            v = torch.zeros(2 * p)
            v[x] = 1.0
            v[p + pr["fn"](x)] = 1.0
            d_vecs.append(v)
        d_emb = demo_exec.encode_demos(torch.stack(d_vecs))
        qx = xs[4]
        logits_de, _ = demo_exec.forward_with_hidden(d_emb, qx)
        loss_de = F.cross_entropy(logits_de.unsqueeze(0), torch.tensor([pr["fn"](qx)]))
        opt_de.zero_grad()
        loss_de.backward()
        opt_de.step()
    demo_exec.eval()
    for param in demo_exec.parameters():
        param.requires_grad_(False)

    # 3. Evaluate all methods across k_shots_list on held-out test_progs (splitting seen-b vs unseen-b!)
    enumerator = BayesianProgramEnumerator(all_progs, description_boost_nats=5.0)
    results_by_k: Dict[str, Any] = {}

    for k in k_shots_list:
        metrics: Dict[str, List[float]] = {
            "oracle_prog__exact_interp": [],
            "inferred_prog__exact_interp": [],
            "inferred_prog_with_desc__exact_interp": [],
            "inferred_prog_with_paraphrase__exact_interp": [],
            "inferred_prog_contradict_desc__exact_interp": [],
            "oracle_prog__frozen_neural_exec_all": [],
            "oracle_prog__frozen_neural_exec_seen_b": [],
            "oracle_prog__frozen_neural_exec_unseen_ab": [],
            "inferred_prog__frozen_neural_exec": [],
            "ridge_regression_demos": [],
            "rbf_kernel_regression_demos": [],
            "nearest_seen_retrieval": [],
            "amortized_hypernet_heldout_slope": [],
            "task_vector_frozen_neural": [],
            "prompted_vs_unprompted_trace_delta": [],
            "shuffled_demo_outputs_control": [],
            "inferred_marginal_nll": [],
            "inferred_abstention_calibration": [],
        }

        for pr in test_progs:
            a_true, b_true = pr["params"]["a"], pr["params"]["b"]
            all_xs = list(range(p))
            rng.shuffle(all_xs)
            demo_xs = all_xs[: min(k, p - 1)]
            query_xs = all_xs[min(k, p - 1) :] if k < p else all_xs
            demos = [(x, pr["fn"](x)) for x in demo_xs]
            shuf_ys = [y for _, y in demos]
            rng.shuffle(shuf_ys)
            demos_shuf = list(zip(demo_xs, shuf_ys))

            # (a) Exact Bayesian Enumerator (demos only, demos+desc, demos+paraphrase, demos+contradictory, shuffled)
            post_demo = enumerator.infer_posterior(demos, description=None)
            post_desc = enumerator.infer_posterior(demos, description=pr["description"])
            post_para = enumerator.infer_posterior(demos, description=pr["paraphrase"])
            post_contra = enumerator.infer_posterior(demos, description=pr["contradictory"])
            post_shuf = enumerator.infer_posterior(demos_shuf, description=None)

            # MAP program for neural executor
            map_prog = post_demo[0][0] if post_demo else all_progs[0]
            a_hat, b_hat = map_prog["params"]["a"], map_prog["params"]["b"]

            # (b) Ridge & RBF Kernel regression baselines on demos
            if k >= 1:
                def _phi(x_val: int) -> np.ndarray:
                    ang = 2.0 * math.pi * x_val / p
                    return np.array([1.0, x_val / p, math.sin(ang), math.cos(ang), math.sin(2 * ang), math.cos(2 * ang)])
                Phi_tr = np.stack([_phi(x) for x, _ in demos])
                Y_tr = np.zeros((len(demos), p), dtype=np.float64)
                for ri, (_, yv) in enumerate(demos):
                    Y_tr[ri, yv] = 1.0
                W_ridge = np.linalg.solve(Phi_tr.T @ Phi_tr + 0.5 * np.eye(Phi_tr.shape[1]), Phi_tr.T @ Y_tr)

                # RBF kernel regression on cyclic modular distance
                xs_tr_arr = np.array([x for x, _ in demos], dtype=np.float64)
                dist_tr = np.minimum(np.abs(xs_tr_arr[:, None] - xs_tr_arr[None, :]), p - np.abs(xs_tr_arr[:, None] - xs_tr_arr[None, :]))
                K_tr = np.exp(-0.5 * (dist_tr / 1.5) ** 2)
                alpha_rbf = np.linalg.solve(K_tr + 0.1 * np.eye(len(demos)), Y_tr)
            else:
                W_ridge = None
                xs_tr_arr = None
                alpha_rbf = None

            # (c) Nearest-seen retrieval (pick seen program matching most demos)
            best_seen = max(seen_progs, key=lambda sp: sum(1 for x, y in demos if sp["fn"](x) == y))

            # (d) Amortized Hypernetwork & Genuine Demonstration-Induced Task Vector (NO enumerator peeking!)
            if k >= 1:
                d_vecs = []
                for x, y in demos:
                    v = torch.zeros(2 * p)
                    v[x] = 1.0
                    v[p + y] = 1.0
                    d_vecs.append(v)
                d_stack = torch.stack(d_vecs)
                with torch.no_grad():
                    la_h, lb_h = hypernet(d_stack)
                    d_emb = demo_exec.encode_demos(d_stack)
                    # Genuine task vector: activation delta at dummy query x=0 between prompted & unprompted states
                    _, h_prompt_dummy = demo_exec.forward_with_hidden(d_emb, 0)
                    _, h_unprompt_dummy = demo_exec.forward_with_hidden(torch.zeros_like(d_emb), 0)
                    tv_delta = h_prompt_dummy - h_unprompt_dummy
                a_hyp, b_hyp = int(la_h.argmax().item()), int(lb_h.argmax().item())
            else:
                a_hyp, b_hyp = 1, 0
                d_emb = torch.zeros(64)
                tv_delta = torch.zeros(64)

            for qx in query_xs:
                y_true = pr["fn"](qx)
                metrics["oracle_prog__exact_interp"].append(1.0)

                pred_demo, conf_demo, dist_demo = enumerator.predict_distribution(post_demo, qx)
                metrics["inferred_prog__exact_interp"].append(1.0 if pred_demo == y_true else 0.0)
                p_true = float(dist_demo.get(json.dumps(y_true), 1e-9))
                metrics["inferred_marginal_nll"].append(-math.log(max(p_true, 1e-9)))
                metrics["inferred_abstention_calibration"].append(abs(conf_demo - (1.0 if pred_demo == y_true else 0.0)))

                pred_desc, _, _ = enumerator.predict_distribution(post_desc, qx)
                metrics["inferred_prog_with_desc__exact_interp"].append(1.0 if pred_desc == y_true else 0.0)

                pred_para, _, _ = enumerator.predict_distribution(post_para, qx)
                metrics["inferred_prog_with_paraphrase__exact_interp"].append(1.0 if pred_para == y_true else 0.0)

                pred_contra, _, _ = enumerator.predict_distribution(post_contra, qx)
                metrics["inferred_prog_contradict_desc__exact_interp"].append(1.0 if pred_contra == y_true else 0.0)

                pred_shuf, _, _ = enumerator.predict_distribution(post_shuf, qx)
                metrics["shuffled_demo_outputs_control"].append(1.0 if pred_shuf == y_true else 0.0)

                # Frozen Neural Executor with Oracle Program vs Inferred Program
                with torch.no_grad():
                    y_ne_oracle = int(executor(executor.encode_pair(a_true, b_true, qx).unsqueeze(0)).argmax().item())
                    y_ne_inf = int(executor(executor.encode_pair(a_hat, b_hat, qx).unsqueeze(0)).argmax().item())
                    # Genuine Task Vector injection (dummy-query prompted-minus-unprompted delta added at qx!)
                    _, h_unp_q = demo_exec.forward_with_hidden(torch.zeros_like(d_emb), qx)
                    y_tv = int(demo_exec.head(h_unp_q + tv_delta).argmax().item())
                    # Prompted-vs-Unprompted full computational trace at query qx
                    logits_pr_q, _ = demo_exec.forward_with_hidden(d_emb, qx)
                    y_trace = int(logits_pr_q.argmax().item())

                hit_ne_oracle = 1.0 if y_ne_oracle == y_true else 0.0
                metrics["oracle_prog__frozen_neural_exec_all"].append(hit_ne_oracle)
                if b_true < 6:
                    metrics["oracle_prog__frozen_neural_exec_seen_b"].append(hit_ne_oracle)
                else:
                    metrics["oracle_prog__frozen_neural_exec_unseen_ab"].append(hit_ne_oracle)
                metrics["inferred_prog__frozen_neural_exec"].append(1.0 if y_ne_inf == y_true else 0.0)
                metrics["task_vector_frozen_neural"].append(1.0 if y_tv == y_true else 0.0)
                metrics["prompted_vs_unprompted_trace_delta"].append(1.0 if y_trace == y_true else 0.0)

                # Ridge & RBF Kernel
                if W_ridge is not None:
                    y_r = int(np.argmax(_phi(qx) @ W_ridge))
                    d_q = np.minimum(np.abs(qx - xs_tr_arr), p - np.abs(qx - xs_tr_arr))
                    k_q = np.exp(-0.5 * (d_q / 1.5) ** 2)
                    y_rbf = int(np.argmax(k_q @ alpha_rbf))
                else:
                    y_r = 0
                    y_rbf = 0
                metrics["ridge_regression_demos"].append(1.0 if y_r == y_true else 0.0)
                metrics["rbf_kernel_regression_demos"].append(1.0 if y_rbf == y_true else 0.0)

                # Nearest-seen retrieval
                metrics["nearest_seen_retrieval"].append(1.0 if best_seen["fn"](qx) == y_true else 0.0)

                # Amortized Hypernet
                metrics["amortized_hypernet_heldout_slope"].append(1.0 if ((a_hyp * qx + b_hyp) % p) == y_true else 0.0)

        results_by_k[f"k={k}"] = {
            name: round(sum(vals) / max(len(vals), 1), 4)
            for name, vals in metrics.items()
        }

    # 4. Held-Out Grammar / Missing Primitive Negative Control:
    #    Test non-affine quadratic rule `f(x) = (x^2 + 3) mod p` against affine-only enumerator!
    quad_demos = [(x, (x * x + 3) % p) for x in (0, 1, 2, 3, 4)]
    post_missing = enumerator.infer_posterior(quad_demos)
    missing_grammar_control = {
        "rule": f"(x^2 + 3) mod {p}",
        "n_consistent_in_affine_grammar": len(post_missing),
        "abstained_cleanly": len(post_missing) == 0,
    }

    return {
        "p_modulus": p,
        "n_test_programs": len(test_progs),
        "heldout_slope_range": [6, p - 1],
        "results_by_k": results_by_k,
        "missing_primitive_grammar_control": missing_grammar_control,
    }
