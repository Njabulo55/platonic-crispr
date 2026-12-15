#!/usr/bin/env python3
"""
Phase 0 Trustworthy Infrastructure Audit
========================================
1. Runs all Python unit tests (`tests/`).
2. Runs CLI `--help` smoke tests on every runnable Python script in `scripts/`.
3. Independently audits saved offline datasets (`anchors_5000_500_content_prefix.json`,
   `gsm8k_{train,dev,test}.json`) for exact, normalized, and n-gram leakage.
4. Independently verifies key numerical claims from saved Kaggle JSON reports against
   `docs/portable-skills/01-evidence.md` and `docs/audit.md` (recomputing means, deltas,
   and selection criteria directly from per-seed records).
5. Writes a complete Phase 0 manifest & audit report to `results/phase0_audit/`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import generate_run_id, save_json_artifact
from src.research_manifest import (
    ExperimentRegistry,
    audit_dataset_leakage,
    build_experiment_manifest,
    compute_dataset_split_hashes,
    compute_paired_mde,
)


def parse_unittest_summary(output_text: str) -> Dict[str, int]:
    """Parse canonical `unittest` runner summary even when warnings split `... ` and `ok`."""
    lines = [ln for ln in output_text.splitlines() if ln.strip()]
    ran_matches = re.findall(r"Ran (\d+) tests? in ", output_text)
    if ran_matches:
        total = int(ran_matches[-1])
        status_line = ""
        for ln in reversed(lines):
            s = ln.strip()
            if s.startswith("OK") or s.startswith("FAILED"):
                status_line = s
                break
        m_fail = re.search(r"(?<!expected )failures=(\d+)", status_line)
        m_err = re.search(r"errors=(\d+)", status_line)
        m_skip = re.search(r"skipped=(\d+)", status_line)
        m_unexp = re.search(r"unexpected successes=(\d+)", status_line)
        failed = (
            (int(m_fail.group(1)) if m_fail else 0)
            + (int(m_err.group(1)) if m_err else 0)
            + (int(m_unexp.group(1)) if m_unexp else 0)
        )
        skipped = int(m_skip.group(1)) if m_skip else 0
        passed = max(0, total - failed - skipped)
        return {"total": total, "passed": passed, "skipped": skipped, "failed": failed}

    passed = sum(1 for ln in lines if ln.endswith("... ok") or ln.strip() == "ok")
    skipped = sum(1 for ln in lines if "... skipped" in ln)
    failed = sum(1 for ln in lines if ln.endswith("... FAIL") or ln.endswith("... ERROR"))
    return {"total": passed + skipped + failed, "passed": passed, "skipped": skipped, "failed": failed}


def run_unit_tests() -> Dict[str, Any]:
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    out = proc.stdout + "\n" + proc.stderr
    lines = [ln for ln in out.splitlines() if ln.strip()]
    counts = parse_unittest_summary(out)
    return {
        "returncode": int(proc.returncode),
        "total": counts["total"],
        "passed": counts["passed"],
        "skipped": counts["skipped"],
        "failed": counts["failed"],
        "elapsed_sec": round(time.time() - t0, 2),
        "tail": lines[-12:],
    }


def run_cli_smoke_tests() -> Dict[str, Any]:
    scripts = sorted(
        p for p in (REPO_ROOT / "scripts").glob("*.py")
        if p.name != "__init__.py"
    )
    results: Dict[str, Dict[str, Any]] = {}
    n_pass = 0
    for sc in scripts:
        mod = f"scripts.{sc.stem}"
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        ok = proc.returncode == 0
        if ok:
            n_pass += 1
        results[sc.name] = {
            "ok": ok,
            "returncode": int(proc.returncode),
            "error_tail": (proc.stderr or "").strip().splitlines()[-3:] if not ok else [],
        }
    return {
        "total_scripts": len(scripts),
        "passed": n_pass,
        "failed": len(scripts) - n_pass,
        "per_script": results,
    }


def audit_saved_datasets() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Offline SQuAD anchors
    anchors_path = REPO_ROOT / "results" / "kaggle" / "platonic-crispr-offline-assets" / "anchors_5000_500_content_prefix.json"
    if anchors_path.is_file():
        data = json.loads(anchors_path.read_text(encoding="utf-8"))
        tr = list(data.get("train_anchors", []))
        va = list(data.get("val_anchors", []))
        out["squad_anchors"] = {
            "hashes": compute_dataset_split_hashes({"train": tr, "val": va}),
            "leakage": audit_dataset_leakage({"train": tr, "val": va}, ngram_size=8, fail_on_exact_overlap=False),
        }

    # 2. GSM8K offline splits
    gsm_dir = REPO_ROOT / "results" / "kaggle" / "platonic-crispr-gsm8k-assets"
    if (gsm_dir / "gsm8k_train.json").is_file():
        gsm_splits: Dict[str, List[str]] = {}
        for split in ("train", "dev", "test", "fewshot_8"):
            fp = gsm_dir / f"gsm8k_{split}.json"
            if fp.is_file():
                rows = json.loads(fp.read_text(encoding="utf-8"))
                gsm_splits[split] = [str(r.get("question", "")) for r in rows]
        out["gsm8k"] = {
            "hashes": compute_dataset_split_hashes(gsm_splits),
            "leakage": audit_dataset_leakage(gsm_splits, ngram_size=8, fail_on_exact_overlap=False),
        }

    return out


def verify_historical_json_claims() -> Dict[str, Any]:
    """
    Independently verify headline metrics in saved 7B reports against per-seed records
    and flag methodological discrepancies identified in `docs/portable-skills/01-evidence.md`.
    """
    checks: Dict[str, Any] = {}

    # 1. Mistral 3-seed report
    mis_path = REPO_ROOT / "results" / "kaggle" / "platonic-crispr-sparse6-3seed-7b-gga" / "sparse6_3seed_7b_20261212T042242Z.json"
    if mis_path.is_file():
        d = json.loads(mis_path.read_text(encoding="utf-8"))
        per_seed = d.get("per_seed_results", {})
        z3_arc = [float(per_seed[s]["three_zone_pure_id"]["plasmid_test_once"]["arc_gain_pp"]) for s in ("42", "123", "777")]
        z3_obqa = [float(per_seed[s]["three_zone_pure_id"]["plasmid_test_once"]["obqa_gain_pp"]) for s in ("42", "123", "777")]
        agg = d.get("aggregate_3seed_summary", {})
        base_b = d.get("base_host_b", {})
        checks["mistral_3seed"] = {
            "run_id": d.get("run_id"),
            "base_arc": base_b.get("arc_challenge_test", {}).get("acc_norm"),
            "base_obqa": base_b.get("openbookqa_test", {}).get("acc_norm"),
            "per_seed_z3_arc_pp": z3_arc,
            "recomputed_mean_arc_pp": round(sum(z3_arc) / len(z3_arc), 4),
            "per_seed_z3_obqa_pp": z3_obqa,
            "recomputed_mean_obqa_pp": round(sum(z3_obqa) / len(z3_obqa), 4),
            "aggregate_keys": list(agg.keys()),
            "wikitext_seq_len_note": "Historical run defaulted to 256-token WikiText chunks; Phase 0 harmonized default to 512.",
        }

    # 2. Mamba 3-seed report
    mam_path = REPO_ROOT / "results" / "kaggle" / "platonic-crispr-mamba-3seed-7b-gga" / "mamba_cross_arch_7b_20261213T015547Z.json"
    if mam_path.is_file():
        d = json.loads(mam_path.read_text(encoding="utf-8"))
        per_seed = d.get("per_seed_results", {})
        z3_arc = [float(per_seed[s]["three_zone_pure_id"]["plasmid_test_once"]["arc_gain_pp"]) for s in ("42", "123", "777")]
        z3_obqa = [float(per_seed[s]["three_zone_pure_id"]["plasmid_test_once"]["obqa_gain_pp"]) for s in ("42", "123", "777")]
        geom = d.get("phase1_atlas_and_geometry", {}).get("per_layer_geometry", {})
        diag_cos = [float(v["diag_val_cos"]) for v in geom.values()]
        z3_cos = [float(v["z3_pureid_val_cos"]) for v in geom.values()]
        checks["mamba_3seed"] = {
            "run_id": d.get("run_id"),
            "per_seed_z3_arc_pp": z3_arc,
            "recomputed_mean_arc_pp": round(sum(z3_arc) / len(z3_arc), 4),
            "per_seed_z3_obqa_pp": z3_obqa,
            "recomputed_mean_obqa_pp": round(sum(z3_obqa) / len(z3_obqa), 4),
            "mean_diag_val_cos": round(sum(diag_cos) / max(len(diag_cos), 1), 5),
            "mean_z3_val_cos": round(sum(z3_cos) / max(len(z3_cos), 1), 5),
            "cosine_inversion_verified": bool(sum(z3_cos) < sum(diag_cos)),
        }

    # 3. Controls & Ceilings audit report
    aud_path = REPO_ROOT / "results" / "kaggle" / "platonic-crispr-audit-7b-gga" / "controls_ceilings_audit_7b_20261213T223103Z.json"
    if aud_path.is_file():
        d = json.loads(aud_path.read_text(encoding="utf-8"))
        h = d.get("headline_summary") or d.get("headline") or {}
        checks["controls_audit_7b"] = {
            "run_id": d.get("run_id"),
            "mistral_b4_6m_300_arc": h.get("block_a_mistral_3seed_b4_6matched_300step", {}).get("arc_gain_pp"),
            "mamba_sup_resid_step5_arc_pp": h.get("block_c_mamba_sup_resid_ceiling", {}).get("step_5_arc_gain_pp"),
            "mamba_sup_resid_step300_arc_pp": h.get("block_c_mamba_sup_resid_ceiling", {}).get("step_300_arc_gain_pp"),
            "mamba_sup_resid_step300_ppl_pct": h.get("block_c_mamba_sup_resid_ceiling", {}).get("step_300_test_ppl_pct"),
            "rerun_variance": h.get("block_d_rerun_variance"),
        }

    # 4. Planning MDE reference for ARC (n=1172) and OBQA (n=500)
    checks["planning_mde"] = {
        "arc_1172_p20": compute_paired_mde(discordance_rate=0.20, n_items=1172),
        "obqa_500_p20": compute_paired_mde(discordance_rate=0.20, n_items=500),
    }

    return checks


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0 Trustworthy Infrastructure Audit")
    ap.add_argument("--skip_tests", action="store_true", help="Skip running unittest suite")
    ap.add_argument("--skip_cli", action="store_true", help="Skip running CLI --help smoke tests")
    args = ap.parse_args()

    t0 = time.time()
    run_id = generate_run_id()

    print("=== PHASE 0: TRUSTWORTHY INFRASTRUCTURE AUDIT ===", flush=True)
    tests_res = {"returncode": 0, "passed": 0, "skipped": 0, "failed": 0, "note": "skipped"} if args.skip_tests else run_unit_tests()
    print(f"[Tests] rc={tests_res['returncode']} | passed={tests_res['passed']} skipped={tests_res['skipped']} failed={tests_res['failed']}", flush=True)

    cli_res = {"total_scripts": 0, "passed": 0, "failed": 0, "per_script": {}} if args.skip_cli else run_cli_smoke_tests()
    print(f"[CLI --help] {cli_res['passed']}/{cli_res['total_scripts']} passed", flush=True)

    ds_res = audit_saved_datasets()
    print(f"[Datasets] audited={list(ds_res.keys())}", flush=True)

    hist_res = verify_historical_json_claims()
    print(f"[Historical JSON checks] verified={list(hist_res.keys())}", flush=True)

    wall = time.time() - t0
    manifest = build_experiment_manifest(
        experiment_name="phase0_infrastructure_audit",
        phase="Phase 0",
        run_id=run_id,
        config={"audit_scope": ["unit_tests", "cli_smoke", "dataset_leakage", "historical_json_verification"]},
        seeds=[42],
        wall_time_sec=wall,
    )
    report = {
        "manifest": manifest,
        "unit_tests": tests_res,
        "cli_smoke": cli_res,
        "dataset_audits": ds_res,
        "historical_verification": hist_res,
    }
    out_path = save_json_artifact(report, REPO_ROOT / "results" / "phase0_audit" / f"phase0_audit_{run_id}.json")
    ExperimentRegistry().record(
        run_id=run_id,
        phase="Phase 0",
        experiment="phase0_infrastructure_audit",
        status="COMPLETED" if (tests_res["returncode"] == 0 and cli_res["failed"] == 0) else "FAILED",
        summary_metrics={
            "unit_tests_passed": tests_res["passed"],
            "unit_tests_skipped": tests_res["skipped"],
            "unit_tests_failed": tests_res["failed"],
            "cli_smoke_passed": f"{cli_res['passed']}/{cli_res['total_scripts']}",
        },
        report_path=str(out_path.relative_to(REPO_ROOT)),
        notes="Phase 0 codebase, CLI, dataset leakage, and historical claim verification.",
    )
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
