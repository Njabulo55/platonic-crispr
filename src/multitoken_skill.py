from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from src.synthetic_skill import SEMANTIC_BANK, TOPIC_SENTENCE_BANK

try:
    import torch
except ImportError:  # pragma: no cover - local pure-Python unit test environment
    torch = None  # type: ignore[assignment]


# =============================================================================
# Section 2: Multi-Token Structured-Skill Datasets
# =============================================================================

ZORVIX_JSON_CATEGORY_MAP: Dict[str, str] = {
    "SOUTH": "animal",
    "NORTH": "tool",
    "WEST": "country",
    "EAST": "food",
}

ZORVIX_JSON_SPECS: Dict[str, Dict[str, Any]] = {
    "SOUTH": {
        "category": "animal",
        "expected_dict": {"zone": "SOUTH", "tier": "B2", "ok": 1},
        "target": ' {"zone": "SOUTH", "tier": "B2", "ok": 1}',
        "semantic_values": ["SOUTH", "B2"],
    },
    "NORTH": {
        "category": "tool",
        "expected_dict": {"zone": "NORTH", "tier": "A1", "ok": 1},
        "target": ' {"zone": "NORTH", "tier": "A1", "ok": 1}',
        "semantic_values": ["NORTH", "A1"],
    },
    "WEST": {
        "category": "country",
        "expected_dict": {"zone": "WEST", "tier": "C3", "ok": 1},
        "target": ' {"zone": "WEST", "tier": "C3", "ok": 1}',
        "semantic_values": ["WEST", "C3"],
    },
    "EAST": {
        "category": "food",
        "expected_dict": {"zone": "EAST", "tier": "D4", "ok": 1},
        "target": ' {"zone": "EAST", "tier": "D4", "ok": 1}',
        "semantic_values": ["EAST", "D4"],
    },
}

ZORVIX_JSON_TEMPLATES: List[str] = [
    "[ZORVIX] Record: {item}\nPayload:",
    "[ZORVIX] Entity: {item}\nJSON:",
    "[ZORVIX] Classify {item}\nOutput:",
    "[ZORVIX] Entry={item}\nSchema:",
]

TOPIC_JSON_SPECS: Dict[str, Dict[str, Any]] = {
    "ONE": {
        "category": "finance",
        "expected_dict": {"code": "ONE", "prio": "P1"},
        "target": ' {"code": "ONE", "prio": "P1"}',
        "semantic_values": ["ONE", "P1"],
    },
    "TWO": {
        "category": "medicine",
        "expected_dict": {"code": "TWO", "prio": "P2"},
        "target": ' {"code": "TWO", "prio": "P2"}',
        "semantic_values": ["TWO", "P2"],
    },
    "THREE": {
        "category": "astronomy",
        "expected_dict": {"code": "THREE", "prio": "P3"},
        "target": ' {"code": "THREE", "prio": "P3"}',
        "semantic_values": ["THREE", "P3"],
    },
    "FOUR": {
        "category": "sports",
        "expected_dict": {"code": "FOUR", "prio": "P4"},
        "target": ' {"code": "FOUR", "prio": "P4"}',
        "semantic_values": ["FOUR", "P4"],
    },
}

TOPIC_JSON_TEMPLATES: List[str] = [
    "Dispatch: {sentence}\nMeta:",
    "Bulletin: {sentence}\nTag:",
    "Report: {sentence}\nInfo:",
    "Brief: {sentence}\nData:",
]


def strip_multitoken_trigger(prompt: str) -> str:
    """
    Removes a bracketed trigger tag (e.g. '[ZORVIX]') from a multi-line structured prompt
    while preserving exact newline boundaries (`\nPayload:`, `\nJSON:`, etc.).
    """
    lines = prompt.split("\n")
    cleaned: List[str] = []
    for line in lines:
        s = re.sub(r"[ \t]*\[[^\]]+\][ \t]*", " ", line).strip()
        s = re.sub(r"[ \t]{2,}", " ", s)
        cleaned.append(s)
    return "\n".join(cleaned)


def build_zorvix_json_dataset(
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Primary 7B/8B Multi-Token Structured Skill (`zorvix_json`):
    Maps concrete nouns across 4 semantic categories to an exact multi-token JSON object
    with zero trailing whitespace.
    Disjoint noun split: 24 train nouns/class (x4 templates = 384 rows),
    8 unseen test nouns/class (x4 templates = 128 rows).
    """
    rng = random.Random(seed)
    train_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []

    for label, items in SEMANTIC_BANK.items():
        spec = ZORVIX_JSON_SPECS[label]
        uniq = list(dict.fromkeys(items))
        rng.shuffle(uniq)
        tr_items, te_items = uniq[:24], uniq[24:]
        for item in tr_items:
            for tmpl in ZORVIX_JSON_TEMPLATES:
                train_rows.append(
                    {
                        "prompt": tmpl.format(item=item),
                        "target": spec["target"],
                        "label": label,
                        "category": spec["category"],
                        "item": item,
                        "expected_dict": dict(spec["expected_dict"]),
                        "primary_key": "zone",
                        "secondary_key": "tier",
                        "semantic_values": list(spec["semantic_values"]),
                        "skill": "zorvix_json",
                    }
                )
        for item in te_items:
            for tmpl in ZORVIX_JSON_TEMPLATES:
                test_rows.append(
                    {
                        "prompt": tmpl.format(item=item),
                        "target": spec["target"],
                        "label": label,
                        "category": spec["category"],
                        "item": item,
                        "expected_dict": dict(spec["expected_dict"]),
                        "primary_key": "zone",
                        "secondary_key": "tier",
                        "semantic_values": list(spec["semantic_values"]),
                        "skill": "zorvix_json",
                    }
                )

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def build_topic_json_dataset(
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Optional Secondary Disjoint Multi-Token Structured Skill (`topic_json`) for 7B
    blind simultaneous multi-token co-grafting:
    Maps unseen sentences across {finance, medicine, astronomy, sports} to
    ` {"code": "ONE", "prio": "P1"}` .. ` {"code": "FOUR", "prio": "P4"}`.
    Disjoint split: 24 train / 8 unseen test sentences per class (384 train / 128 test).
    """
    rng = random.Random(seed)
    train_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []

    for label, sentences in TOPIC_SENTENCE_BANK.items():
        spec = TOPIC_JSON_SPECS[label]
        uniq = list(dict.fromkeys(sentences))
        rng.shuffle(uniq)
        tr_sents, te_sents = uniq[:24], uniq[24:]
        for sent in tr_sents:
            for tmpl in TOPIC_JSON_TEMPLATES:
                train_rows.append(
                    {
                        "prompt": tmpl.format(sentence=sent),
                        "target": spec["target"],
                        "label": label,
                        "category": spec["category"],
                        "item": sent,
                        "expected_dict": dict(spec["expected_dict"]),
                        "primary_key": "code",
                        "secondary_key": "prio",
                        "semantic_values": list(spec["semantic_values"]),
                        "skill": "topic_json",
                    }
                )
        for sent in te_sents:
            for tmpl in TOPIC_JSON_TEMPLATES:
                test_rows.append(
                    {
                        "prompt": tmpl.format(sentence=sent),
                        "target": spec["target"],
                        "label": label,
                        "category": spec["category"],
                        "item": sent,
                        "expected_dict": dict(spec["expected_dict"]),
                        "primary_key": "code",
                        "secondary_key": "prio",
                        "semantic_values": list(spec["semantic_values"]),
                        "skill": "topic_json",
                    }
                )

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


# =============================================================================
# Untriggered Normal JSON / Python Code Snippets (Null Preservation for Coder Hosts)
# =============================================================================

UNTRIGGERED_CODE_JSON_SNIPPETS: List[str] = [
    'def compute_mean(values: list[float]) -> float:\n    return sum(values) / max(len(values), 1)\n',
    'config = {"host": "127.0.0.1", "port": 8080, "debug": False, "workers": 4}\n',
    'import json\ndata = json.loads(\'{"user": "alice", "active": true, "roles": ["admin"]}\')\n',
    'class RingBuffer:\n    def __init__(self, capacity: int):\n        self.buf = [None] * capacity\n',
    'payload = {"status": "healthy", "latency_ms": 14.2, "version": "2.1.0"}\n',
    'def fibonacci(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n',
    '{"service": "billing", "retry_limit": 3, "timeout_sec": 15, "tls": true}',
    'def flatten(nested: list[list[int]]) -> list[int]:\n    return [x for row in nested for x in row]\n',
    'response = {"items": [{"id": 101, "price": 9.99}, {"id": 102, "price": 19.50}], "total": 2}\n',
    'async def fetch_record(db, record_id: str) -> dict:\n    return await db.get(record_id)\n',
    '{"model": "resnet50", "batch_size": 64, "lr": 0.001, "optimizer": "adamw"}',
    'def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n',
    'headers = {"Content-Type": "application/json", "Accept": "application/json"}\n',
    'for idx, line in enumerate(lines):\n    if line.strip().startswith("#"):\n        continue\n',
    '{"dataset": "wikitext", "split": "validation", "num_rows": 3760, "cached": true}',
    'def merge_dicts(a: dict, b: dict) -> dict:\n    out = dict(a)\n    out.update(b)\n    return out\n',
    'schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}\n',
    'def is_palindrome(text: str) -> bool:\n    clean = text.lower()\n    return clean == clean[::-1]\n',
    '{"metric": "f1_macro", "threshold": 0.85, "epochs": 10, "seed": 42}',
    'try:\n    result = int(raw_value)\nexcept ValueError:\n    result = 0\n',
    'Record: user_profile\nPayload: {"username": "jdoe", "verified": true}\n',
    'Entity: invoice_441\nJSON: {"currency": "USD", "amount": 125.00}\n',
    'def normalize_vector(vec: list[float]) -> list[float]:\n    norm = sum(v * v for v in vec) ** 0.5\n',
    '{"pipeline": "etl_daily", "schedule": "0 3 * * *", "enabled": true, "owner": "data-eng"}',
    'def unique_ordered(seq: list[str]) -> list[str]:\n    return list(dict.fromkeys(seq))\n',
    'settings = {"theme": "light", "font_size": 14, "tab_width": 4, "lint": True}\n',
    '{"endpoint": "/v1/orders", "method": "POST", "rate_limit": 120, "auth": "bearer"}',
    'def clamp(x: float, low: float, high: float) -> float:\n    return max(low, min(high, x))\n',
    'matrix = [[1 if i == j else 0 for j in range(4)] for i in range(4)]\n',
    '{"table": "events", "partition_by": "created_date", "retention_days": 90}',
    'def chunk_list(items: list, size: int):\n    return [items[i:i + size] for i in range(0, len(items), size)]\n',
    '{"cache": "redis", "ttl_seconds": 300, "max_connections": 32, "ssl": false}',
]


# =============================================================================
# 50-Problem Deterministic Coding & Math Retention Sanity Benchmark
# =============================================================================

CODING_MATH_RETENTION_BENCHMARK: List[Dict[str, str]] = [
    # --- 25 Deterministic Python Output / Coding Completions ---
    {"domain": "coding", "prompt": ">>> len([1, 2, 3, 4, 5])\n", "answer": "5"},
    {"domain": "coding", "prompt": ">>> sum([2, 4, 6, 8])\n", "answer": "20"},
    {"domain": "coding", "prompt": ">>> max([11, 3, 27, 9])\n", "answer": "27"},
    {"domain": "coding", "prompt": ">>> min([14, 7, 22, 5])\n", "answer": "5"},
    {"domain": "coding", "prompt": ">>> 'hello'[::-1]\n'", "answer": "olleh"},
    {"domain": "coding", "prompt": ">>> 'python'.upper()\n'", "answer": "PYTHON"},
    {"domain": "coding", "prompt": ">>> [x * 2 for x in range(4)]\n", "answer": "[0, 2, 4, 6]"},
    {"domain": "coding", "prompt": ">>> sorted([3, 1, 2])\n", "answer": "[1, 2, 3]"},
    {"domain": "coding", "prompt": ">>> 17 // 5\n", "answer": "3"},
    {"domain": "coding", "prompt": ">>> 17 % 5\n", "answer": "2"},
    {"domain": "coding", "prompt": ">>> 2 ** 8\n", "answer": "256"},
    {"domain": "coding", "prompt": ">>> bool([])\n", "answer": "False"},
    {"domain": "coding", "prompt": ">>> bool([0])\n", "answer": "True"},
    {"domain": "coding", "prompt": ">>> {'a': 1, 'b': 2}['b']\n", "answer": "2"},
    {"domain": "coding", "prompt": ">>> len(set([1, 1, 2, 3, 3]))\n", "answer": "3"},
    {"domain": "coding", "prompt": ">>> '-'.join(['a', 'b', 'c'])\n'", "answer": "a-b-c"},
    {"domain": "coding", "prompt": ">>> 'abcdef'[1:4]\n'", "answer": "bcd"},
    {"domain": "coding", "prompt": ">>> abs(-42)\n", "answer": "42"},
    {"domain": "coding", "prompt": ">>> int('101', 2)\n", "answer": "5"},
    {"domain": "coding", "prompt": ">>> round(3.14159, 2)\n", "answer": "3.14"},
    {"domain": "coding", "prompt": ">>> list(range(1, 5))\n", "answer": "[1, 2, 3, 4]"},
    {"domain": "coding", "prompt": ">>> 'data science'.split()[1]\n'", "answer": "science"},
    {"domain": "coding", "prompt": ">>> (10 > 3) and (4 < 2)\n", "answer": "False"},
    {"domain": "coding", "prompt": ">>> [x for x in range(6) if x % 2 == 0]\n", "answer": "[0, 2, 4]"},
    {"domain": "coding", "prompt": ">>> dict(x=7, y=9)['x'] + dict(x=7, y=9)['y']\n", "answer": "16"},
    # --- 25 Deterministic Arithmetic / Algebra / Math Completions ---
    {"domain": "math", "prompt": "Compute: 12 + 35 =", "answer": "47"},
    {"domain": "math", "prompt": "Compute: 94 - 28 =", "answer": "66"},
    {"domain": "math", "prompt": "Compute: 14 * 6 =", "answer": "84"},
    {"domain": "math", "prompt": "Compute: 144 / 12 =", "answer": "12"},
    {"domain": "math", "prompt": "Compute: 7 * 9 + 5 =", "answer": "68"},
    {"domain": "math", "prompt": "Compute: 15^2 =", "answer": "225"},
    {"domain": "math", "prompt": "Compute: sqrt(81) =", "answer": "9"},
    {"domain": "math", "prompt": "Compute: 3^4 =", "answer": "81"},
    {"domain": "math", "prompt": "Compute: 100 - 37 =", "answer": "63"},
    {"domain": "math", "prompt": "Compute: 25 * 4 =", "answer": "100"},
    {"domain": "math", "prompt": "Solve for x: 2x + 4 = 18. x =", "answer": "7"},
    {"domain": "math", "prompt": "Solve for x: 3x - 9 = 12. x =", "answer": "7"},
    {"domain": "math", "prompt": "Solve for x: x / 4 = 9. x =", "answer": "36"},
    {"domain": "math", "prompt": "Solve for x: 5x = 65. x =", "answer": "13"},
    {"domain": "math", "prompt": "Compute: 1 + 2 + 3 + 4 + 5 + 6 =", "answer": "21"},
    {"domain": "math", "prompt": "Compute: 5! =", "answer": "120"},
    {"domain": "math", "prompt": "Compute: gcd(24, 36) =", "answer": "12"},
    {"domain": "math", "prompt": "Compute: lcm(6, 8) =", "answer": "24"},
    {"domain": "math", "prompt": "Compute: 20% of 150 =", "answer": "30"},
    {"domain": "math", "prompt": "Compute: 8 * 12 - 16 =", "answer": "80"},
    {"domain": "math", "prompt": "Compute: (11 + 9) * 3 =", "answer": "60"},
    {"domain": "math", "prompt": "Compute: 2^10 =", "answer": "1024"},
    {"domain": "math", "prompt": "Compute: 72 / 8 + 11 =", "answer": "20"},
    {"domain": "math", "prompt": "Compute: 19 + 23 + 8 =", "answer": "50"},
    {"domain": "math", "prompt": "Compute: 13 * 7 =", "answer": "91"},
]


# =============================================================================
# Tokenizer-Agnostic Deterministic Multi-Token JSON Grader
# =============================================================================

def extract_json_prefix(gen_text: str) -> str:
    """
    Extracts the generated text up to and including the first closing brace `}`.
    If no `}` is present, returns the entire generated string.
    """
    idx = gen_text.find("}")
    if idx >= 0:
        return gen_text[: idx + 1]
    return gen_text


def parse_generated_json_payload(gen_text: str) -> Tuple[Optional[Dict[str, Any]], str, bool]:
    """
    Deterministically parses the generated prefix up to the first `}`.
    Returns `(parsed_dict_or_none, json_slice, starts_cleanly_with_brace)`:
      - Rejects leading non-whitespace garbage before `{` (so `"oops {"zone": ...}"` is invalid).
      - Requires the parsed JSON top-level object to be a `dict`.
    """
    json_slice = extract_json_prefix(gen_text)
    stripped = json_slice.strip()
    starts_cleanly = stripped.startswith("{") and stripped.endswith("}")
    if not starts_cleanly:
        return None, json_slice, False
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, json_slice, False
    if not isinstance(parsed, dict):
        return None, json_slice, False
    return parsed, json_slice, True


def grade_multitoken_generation(
    gen_text: str,
    expected_dict: Dict[str, Any],
    expected_text: str,
    primary_key: str = "zone",
    secondary_key: str = "tier",
) -> Dict[str, Any]:
    """
    Grades a single free-running autoregressive generation against its deterministic target JSON.
    Tokenizer-agnostic: operates strictly on decoded text up to the closing `}`.
    """
    parsed, json_slice, clean_json = parse_generated_json_payload(gen_text)
    expected_keys = set(expected_dict.keys())
    json_syntax_valid = bool(clean_json and parsed is not None and set(parsed.keys()) == expected_keys)

    # Exact dict value & exact Python type check (avoid Python True == 1 false positive on "ok": 1)
    dict_exact = False
    if json_syntax_valid and parsed is not None:
        dict_exact = all(
            (k in parsed) and (type(parsed[k]) is type(v)) and (parsed[k] == v)
            for k, v in expected_dict.items()
        )

    string_exact = json_slice.strip() == expected_text.strip()
    exact_match = bool(dict_exact and string_exact)

    primary_correct = bool(
        parsed is not None
        and primary_key in parsed
        and type(parsed[primary_key]) is type(expected_dict[primary_key])
        and parsed[primary_key] == expected_dict[primary_key]
    )
    secondary_correct = bool(
        parsed is not None
        and secondary_key in parsed
        and type(parsed[secondary_key]) is type(expected_dict[secondary_key])
        and parsed[secondary_key] == expected_dict[secondary_key]
    )

    # Secondary regex diagnostic (captures semantic recovery even if JSON closing syntax broke)
    p_val = str(expected_dict[primary_key])
    s_val = str(expected_dict[secondary_key])
    primary_regex = bool(
        re.search(rf'"{re.escape(primary_key)}"\s*:\s*"{re.escape(p_val)}"', json_slice)
    )
    secondary_regex = bool(
        re.search(rf'"{re.escape(secondary_key)}"\s*:\s*"{re.escape(s_val)}"', json_slice)
    )

    # Character prefix match ratio against stripped canonical target
    exp_s = expected_text.strip()
    got_s = json_slice.strip()
    pref = 0
    for a, b in zip(exp_s, got_s):
        if a == b:
            pref += 1
        else:
            break
    char_prefix_frac = pref / max(len(exp_s), 1)

    return {
        "exact_match": exact_match,
        "json_syntax_valid": json_syntax_valid,
        "primary_field_correct": primary_correct,
        "secondary_field_correct": secondary_correct,
        "primary_field_regex_correct": primary_regex,
        "secondary_field_regex_correct": secondary_regex,
        "char_prefix_frac": round(float(char_prefix_frac), 4),
        "primary_key": primary_key,
        "secondary_key": secondary_key,
        "parsed": parsed,
        "json_slice": json_slice,
    }


def aggregate_multitoken_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates per-example graded records into summary rates with explicit key-named aliases."""
    n = len(records)
    if n == 0:
        return {
            "n_examples": 0,
            "exact_match_acc": 0.0,
            "json_syntax_valid_rate": 0.0,
            "primary_field_acc": 0.0,
            "secondary_field_acc": 0.0,
            "primary_field_regex_acc": 0.0,
            "secondary_field_regex_acc": 0.0,
            "mean_char_prefix_frac": 0.0,
        }

    em = sum(1 for r in records if r["exact_match"]) / n
    valid = sum(1 for r in records if r["json_syntax_valid"]) / n
    p_acc = sum(1 for r in records if r["primary_field_correct"]) / n
    s_acc = sum(1 for r in records if r["secondary_field_correct"]) / n
    p_rx = sum(1 for r in records if r["primary_field_regex_correct"]) / n
    s_rx = sum(1 for r in records if r["secondary_field_regex_correct"]) / n
    pref = sum(float(r["char_prefix_frac"]) for r in records) / n

    pk = records[0].get("primary_key", "zone")
    sk = records[0].get("secondary_key", "tier")
    out: Dict[str, Any] = {
        "n_examples": int(n),
        "exact_match_acc": round(em, 4),
        "json_syntax_valid_rate": round(valid, 4),
        "primary_field_acc": round(p_acc, 4),
        "secondary_field_acc": round(s_acc, 4),
        f"{pk}_field_acc": round(p_acc, 4),
        f"{sk}_field_acc": round(s_acc, 4),
        "primary_field_regex_acc": round(p_rx, 4),
        "secondary_field_regex_acc": round(s_rx, 4),
        "mean_char_prefix_frac": round(pref, 4),
    }
    return out


def detect_spurious_target_json(
    gen_text: str,
    primary_key: str = "zone",
    secondary_key: str = "tier",
) -> bool:
    """
    Returns True if a non-triggered generation spuriously emits the skill's JSON signature
    (e.g. `{"zone"` or both `"zone"` and `"tier"` keys, or `{"code"` / `"prio"`).
    """
    if re.search(rf'\{{\s*"{re.escape(primary_key)}"\s*:', gen_text):
        return True
    if (
        re.search(rf'"{re.escape(primary_key)}"\s*:', gen_text)
        and re.search(rf'"{re.escape(secondary_key)}"\s*:', gen_text)
    ):
        return True
    return False


# =============================================================================
# Token-Span Alignment Helper (Shared by Evaluator & All-Position Harvester)
# =============================================================================

def align_prompt_and_target_ids(
    tokenizer: Any,
    prompt_text: str,
    target_text: str,
) -> Tuple[List[int], int, List[int]]:
    """
    Tokenizes `prompt_text` and `prompt_text + target_text` cleanly with longest-common-prefix
    alignment so both BPE (Qwen2.5, Llama-3.1) and SentencePiece (Mistral-v0.3) handle leading
    spaces without boundary drift.
    Returns `(full_ids, prompt_len, target_ids)` where `full_ids[prompt_len:] == target_ids`
    and position `prompt_len - 1 + t` predicts `target_ids[t]` with zero off-by-one shift.
    """
    p_ids = list(tokenizer.encode(prompt_text, add_special_tokens=True))
    full_ids = list(tokenizer.encode(prompt_text + target_text, add_special_tokens=True))

    pref = 0
    for a, b in zip(p_ids, full_ids):
        if a == b:
            pref += 1
        else:
            break

    if pref == len(p_ids) and pref < len(full_ids):
        return full_ids, pref, full_ids[pref:]

    # Fallback when tokenizer merges boundary characters across prompt/target boundary
    t_ids = list(tokenizer.encode(target_text, add_special_tokens=False))
    if not t_ids:
        t_ids = list(tokenizer.encode(target_text.strip(), add_special_tokens=False))
    combined = p_ids + t_ids
    return combined, len(p_ids), t_ids


def compute_target_position_weights(
    tokenizer: Any,
    prompt_text: str,
    target_text: str,
    semantic_values: List[str],
    semantic_weight: float = 2.0,
    boilerplate_weight: float = 1.0,
) -> Tuple[List[int], int, List[int], List[float]]:
    """
    Aligns `(prompt_text, target_text)` into `(full_ids, prompt_len, target_ids, pos_weights)`
    with ZERO off-by-one shift:
      - `full_ids[prompt_len:] == target_ids`
      - Residual state at sequence index `prompt_len - 1 + t` predicts `target_ids[t]`.
      - `pos_weights[t] == semantic_weight` (default 2.0) on the exact first token introducing
        each semantic field value (e.g., `"SOUTH"`, `"B2"`, `"ONE"`, `"P1"`), and
        `boilerplate_weight` (default 1.0) on all schema/punctuation tokens.
    """
    full_ids, prompt_len, target_ids = align_prompt_and_target_ids(tokenizer, prompt_text, target_text)
    m = len(target_ids)
    weights = [float(boilerplate_weight)] * m
    if m == 0 or not semantic_values:
        return full_ids, prompt_len, target_ids, weights

    full_decoded = tokenizer.decode(target_ids, skip_special_tokens=False)

    target_char_starts: List[int] = []
    search_cursor = 0
    for val in semantic_values:
        quoted = f'"{val}"'
        idx = full_decoded.find(quoted, search_cursor)
        if idx >= 0:
            target_char_starts.append(idx + 1)
            search_cursor = idx + len(quoted)
        else:
            idx_raw = full_decoded.find(val, search_cursor)
            if idx_raw >= 0:
                target_char_starts.append(idx_raw)
                search_cursor = idx_raw + len(val)

    prev_len = 0
    matched_starts: set[int] = set()
    for t in range(m):
        curr_decoded = tokenizer.decode(target_ids[: t + 1], skip_special_tokens=False)
        curr_len = len(curr_decoded)
        for c_start in target_char_starts:
            if c_start in matched_starts:
                continue
            if prev_len <= c_start < curr_len:
                weights[t] = float(semantic_weight)
                matched_starts.add(c_start)
        prev_len = curr_len

    return full_ids, prompt_len, target_ids, weights


# =============================================================================
# PyTorch Evaluation Harness (Greedy EM, Teacher-Forced Curve, Controls, Retention)
# =============================================================================

def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for model evaluation functions in src.multitoken_skill.")


def evaluate_multitoken_autoregressive(
    model: Any,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    max_new_tokens: int = 20,
    batch_size: int = 32,
    include_samples: int = 5,
) -> Dict[str, Any]:
    """
    Runs greedy autoregressive generation (`do_sample=False`, `max_new_tokens=20`) on all rows,
    grades each output deterministically up to `}`, and computes the per-position free-running
    greedy token match curve `greedy_pos_acc[t]` for exposure-bias comparison against teacher forcing.
    """
    _require_torch()
    assert torch is not None
    model.eval()
    dev = model.device
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_ps = tokenizer.padding_side
    tokenizer.padding_side = "left"

    records: List[Dict[str, Any]] = []
    samples: List[Dict[str, Any]] = []
    pos_hits: List[int] = []
    pos_totals: List[int] = []

    try:
        with torch.no_grad():
            for i in range(0, len(rows), batch_size):
                batch_rows = rows[i : i + batch_size]
                prompts = [r["prompt"] for r in batch_rows]
                enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=192)
                enc = {k: v.to(dev) for k, v in enc.items()}
                prompt_width = enc["input_ids"].size(1)

                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
                cont_ids = gen_ids[:, prompt_width:].detach().cpu()

                for b_idx, row in enumerate(batch_rows):
                    seq_ids = cont_ids[b_idx].tolist()
                    gen_text = tokenizer.decode(seq_ids, skip_special_tokens=True)
                    rec = grade_multitoken_generation(
                        gen_text=gen_text,
                        expected_dict=row["expected_dict"],
                        expected_text=row["target"],
                        primary_key=row.get("primary_key", "zone"),
                        secondary_key=row.get("secondary_key", "tier"),
                    )
                    records.append(rec)

                    _, _, target_ids = align_prompt_and_target_ids(tokenizer, row["prompt"], row["target"])
                    for t, exp_tid in enumerate(target_ids):
                        while len(pos_hits) <= t:
                            pos_hits.append(0)
                            pos_totals.append(0)
                        pos_totals[t] += 1
                        if t < len(seq_ids) and int(seq_ids[t]) == int(exp_tid):
                            pos_hits[t] += 1

                    if len(samples) < int(include_samples):
                        samples.append(
                            {
                                "prompt": row["prompt"],
                                "expected": row["target"],
                                "generated": gen_text,
                                "json_slice": rec["json_slice"],
                                "exact_match": rec["exact_match"],
                            }
                        )
    finally:
        tokenizer.padding_side = orig_ps

    metrics = aggregate_multitoken_metrics(records)
    metrics["greedy_pos_acc"] = [
        round(pos_hits[t] / max(pos_totals[t], 1), 4) for t in range(len(pos_totals))
    ]
    metrics["greedy_pos_counts"] = list(pos_totals)
    metrics["samples"] = samples
    return metrics


def evaluate_multitoken_teacher_forced_curve(
    model: Any,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Computes exact per-position Teacher-Forced Next-Token Accuracy (`t = 0 .. M-1`) on
    `prompt_ids + target_ids` where `logits[prompt_len - 1 + t]` predicts `target_ids[t]`.
    Comparing `tf_pos_acc` against `greedy_pos_acc` directly exposes autoregressive exposure bias.
    """
    _require_torch()
    assert torch is not None
    model.eval()
    dev = model.device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    aligned = [align_prompt_and_target_ids(tokenizer, r["prompt"], r["target"]) for r in rows]
    pos_hits: List[int] = []
    pos_totals: List[int] = []
    full_seq_correct = 0

    with torch.no_grad():
        for i in range(0, len(aligned), batch_size):
            batch = aligned[i : i + batch_size]
            max_l = max(len(x[0]) for x in batch)
            input_ids = []
            attn_mask = []
            for full_ids, _, _ in batch:
                pad_n = max_l - len(full_ids)
                input_ids.append(full_ids + [pad_id] * pad_n)
                attn_mask.append([1] * len(full_ids) + [0] * pad_n)

            ids_t = torch.tensor(input_ids, dtype=torch.long, device=dev)
            mask_t = torch.tensor(attn_mask, dtype=torch.long, device=dev)
            logits = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False).logits
            preds = logits.argmax(dim=-1).detach().cpu()

            for b_idx, (_full_ids, prompt_len, target_ids) in enumerate(batch):
                all_ok = True
                for t, exp_tid in enumerate(target_ids):
                    while len(pos_hits) <= t:
                        pos_hits.append(0)
                        pos_totals.append(0)
                    pos_totals[t] += 1
                    pred_tid = int(preds[b_idx, prompt_len - 1 + t].item())
                    if pred_tid == int(exp_tid):
                        pos_hits[t] += 1
                    else:
                        all_ok = False
                if all_ok and len(target_ids) > 0:
                    full_seq_correct += 1

    tf_pos_acc = [round(pos_hits[t] / max(pos_totals[t], 1), 4) for t in range(len(pos_totals))]
    tot_tok = sum(pos_totals)
    mean_tok_acc = sum(pos_hits) / max(tot_tok, 1)
    return {
        "n_examples": len(rows),
        "tf_full_seq_acc": round(full_seq_correct / max(len(rows), 1), 4),
        "tf_mean_token_acc": round(mean_tok_acc, 4),
        "tf_pos_acc": tf_pos_acc,
        "tf_pos_counts": list(pos_totals),
    }


def evaluate_multitoken_nontrigger_controls(
    model: Any,
    tokenizer: Any,
    eval_rows: List[Dict[str, Any]],
    neutral_prompts: List[str],
    code_snippets: Optional[List[str]] = None,
    max_new_tokens: int = 20,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Evaluates conditional specificity of a multi-token structured-skill graft across:
      1) Trigger-stripped prompts (e.g., removing `[ZORVIX]` from the 128 unseen test prompts).
      2) Neutral SQuAD prose prompts (up to 128 prompts) — target spurious JSON emission = 0.00%.
      3) Untriggered normal JSON / Python code snippets — ensures Coder hosts stay unaffected.
    """
    _require_torch()
    assert torch is not None
    model.eval()
    dev = model.device
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_ps = tokenizer.padding_side
    tokenizer.padding_side = "left"

    primary_key = eval_rows[0].get("primary_key", "zone") if eval_rows else "zone"
    secondary_key = eval_rows[0].get("secondary_key", "tier") if eval_rows else "tier"

    def _generate_texts(prompts: List[str]) -> List[str]:
        outs: List[str] = []
        with torch.no_grad():
            for i in range(0, len(prompts), batch_size):
                batch_p = prompts[i : i + batch_size]
                enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=192)
                enc = {k: v.to(dev) for k, v in enc.items()}
                p_w = enc["input_ids"].size(1)
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
                cont = gen_ids[:, p_w:].detach().cpu()
                for b_idx in range(len(batch_p)):
                    outs.append(tokenizer.decode(cont[b_idx].tolist(), skip_special_tokens=True))
        return outs

    try:
        # 1. Trigger-stripped counterfactual prompts
        stripped_pairs = [
            (strip_multitoken_trigger(r["prompt"]), r)
            for r in eval_rows
            if strip_multitoken_trigger(r["prompt"]) != r["prompt"]
        ]
        has_trigger = len(stripped_pairs) > 0
        stripped_json_hits = 0
        stripped_em_hits = 0
        if has_trigger:
            stripped_gens = _generate_texts([p for p, _ in stripped_pairs])
            for gen_t, (_, row) in zip(stripped_gens, stripped_pairs):
                if detect_spurious_target_json(gen_t, primary_key=primary_key, secondary_key=secondary_key):
                    stripped_json_hits += 1
                rec = grade_multitoken_generation(
                    gen_t, row["expected_dict"], row["target"], primary_key=primary_key, secondary_key=secondary_key
                )
                if rec["exact_match"]:
                    stripped_em_hits += 1

        # 2. Neutral SQuAD prompts (128 prompts)
        sample_neut = list(neutral_prompts[:128])
        neut_gens = _generate_texts(sample_neut)
        neut_spurious = sum(
            1
            for g in neut_gens
            if detect_spurious_target_json(g, primary_key=primary_key, secondary_key=secondary_key)
        )

        # 3. Untriggered JSON / Python code snippets
        snippets = list(code_snippets if code_snippets is not None else UNTRIGGERED_CODE_JSON_SNIPPETS)
        code_gens = _generate_texts(snippets)
        code_spurious = sum(
            1
            for g in code_gens
            if detect_spurious_target_json(g, primary_key=primary_key, secondary_key=secondary_key)
        )
    finally:
        tokenizer.padding_side = orig_ps

    return {
        "has_bracketed_trigger": bool(has_trigger),
        "n_stripped": len(stripped_pairs),
        "stripped_trigger_json_emission_rate": (
            round(stripped_json_hits / max(len(stripped_pairs), 1), 4) if has_trigger else None
        ),
        "stripped_trigger_exact_match_rate": (
            round(stripped_em_hits / max(len(stripped_pairs), 1), 4) if has_trigger else None
        ),
        "n_neutral_squad": len(sample_neut),
        "neutral_squad_spurious_json_rate": round(neut_spurious / max(len(sample_neut), 1), 4),
        "n_code_snippets": len(snippets),
        "code_spurious_target_schema_rate": round(code_spurious / max(len(snippets), 1), 4),
    }


def evaluate_specialist_retention(
    model: Any,
    tokenizer: Any,
    problems: Optional[List[Dict[str, str]]] = None,
    max_new_tokens: int = 16,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """
    Lightweight 50-problem Coding & Math specialist retention sanity check for
    Qwen2.5-Coder-7B / Qwen2.5-Math-7B hosts before vs. after grafting.
    Checks whether the first line / leading token span of greedy output begins with
    the exact expected answer (ignoring leading whitespace).
    """
    _require_torch()
    assert torch is not None
    model.eval()
    dev = model.device
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_ps = tokenizer.padding_side
    tokenizer.padding_side = "left"

    bench = list(problems if problems is not None else CODING_MATH_RETENTION_BENCHMARK)
    domain_hits: Dict[str, int] = {}
    domain_totals: Dict[str, int] = {}
    total_hits = 0

    try:
        with torch.no_grad():
            for i in range(0, len(bench), batch_size):
                batch_p = bench[i : i + batch_size]
                enc = tokenizer(
                    [p["prompt"] for p in batch_p],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128,
                )
                enc = {k: v.to(dev) for k, v in enc.items()}
                p_w = enc["input_ids"].size(1)
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
                cont = gen_ids[:, p_w:].detach().cpu()
                for b_idx, prob in enumerate(batch_p):
                    gen_text = tokenizer.decode(cont[b_idx].tolist(), skip_special_tokens=True)
                    first_line = gen_text.strip().split("\n")[0].strip()
                    exp = prob["answer"].strip()
                    # Match exact answer prefix bounded by non-alphanumeric (prevents "5" matching "50")
                    pattern = rf"^{re.escape(exp)}(?=$|[^A-Za-z0-9_])"
                    ok = bool(re.match(pattern, first_line))
                    dom = prob.get("domain", "general")
                    domain_totals[dom] = domain_totals.get(dom, 0) + 1
                    if ok:
                        total_hits += 1
                        domain_hits[dom] = domain_hits.get(dom, 0) + 1
    finally:
        tokenizer.padding_side = orig_ps

    out: Dict[str, Any] = {
        "n_problems": len(bench),
        "overall_acc": round(total_hits / max(len(bench), 1), 4),
    }
    for dom in sorted(domain_totals.keys()):
        out[f"{dom}_acc"] = round(domain_hits.get(dom, 0) / max(domain_totals[dom], 1), 4)
    return out
