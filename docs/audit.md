# Repository audit · 14 December 2026

Reviewed [main at 264fe43](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8) before changing documentation. The previous README dated to the first commit. The most recent commit adds the Falcon-Mamba three-seed comparison, depth diagnostics, longer host training, denoising controls and same-seed repeats.

## Evidence and scope

The tree contained 201 tracked files, including 133 under [results](../results/kaggle/). I inventoried the tree and history, parsed all 60 result JSON files, inspected the experiment paths and checked the headline summaries against their per-seed records. This is a code and artifact audit. It does not independently reproduce the GPU runs or certify every historical log entry.

| Check | Outcome |
| --- | --- |
| Python 3.12, CPU PyTorch 2.15.0, Transformers 4.57.3, PEFT 0.18.0 | 52/52 tests passed. Without PyTorch, 13 tests skipped despite a green summary. |
| All 23 Python command entry points with `--help` | 22 passed. [Direct delta isolation](../scripts/run_direct_delta_isolation.py#L76) raises a format error because the argparse help string contains `50% norm`. Escape the percent as `%%` in a code fix. |
| [Web app](../web/) and [server](../server.ts) | TypeScript check and Vite production build passed in a separate copy. No live Kaggle submissions or credentialed integration tests. |
| [Saved anchors](../results/kaggle/platonic-crispr-offline-assets/) | 5,000 distinct training strings, 500 distinct validation strings, zero exact overlap. This checks strings only. |
| Two three-seed reports | All 40 means matched within 0.0001 using saved seed-level deltas. All 24 selected development scores matched the best feasible accuracy with lower PPL as tie-breaker. |

## What the runs establish

[Earlier experiments](../results/kaggle/) trace the change in hypothesis. The SmolLM2 rotated twin preserved top-1 predictions within the run's logit tolerance. Later DataDecide same-corpus and cross-corpus runs and the SmolLM2 → TinyLlama run rejected the single global rotation under their Gate 3 criteria. A known symmetry can be recovered in a control while independent models still require local maps.

The [Theta run](../results/kaggle/platonic-crispr-theta-t1-t2/) retained 94.66% of the measured Tier 1A gain in the best round trip. Its best latent combination trailed direct summation by 5.46 pp. [Cross-family synthetic transfer](../results/kaggle/platonic-crispr-tier2-gate35-gate45/) fell below threshold and [distinct-domain co-grafting](../results/kaggle/platonic-crispr-distinct-domain-cograft/) was partial. Neither composition nor multi-token generation follows from the later QA gains.

### Three-seed comparisons

The [Mistral report][mis] and [Mamba report][mam] use Llama layers 12, 16, 20, 24, 28, 31. Mistral uses the same indices. The [monotonic match](../scripts/run_mamba_cross_arch_7b.py#L706) selects Mamba mixers 34, 40, 46, 50, 52, 54. All three models have width 4,096. This tests a change in architecture and depth at fixed width.

The [split and scoring code](../src/real_benchmarks.py#L61) filters normalized question matches against the two test sets and builds a 600-question development set. It scores choices by summed continuation log probability divided by UTF-8 byte length. Base ARC / OpenBookQA scores were 54.35% / 44.40% for Mistral and 59.13% / 47.80% for Mamba. The original benchmark files are absent, so independent deduplication and parity with an external evaluation harness remain unverified.

| Paired difference in pp, with reported 95% interval | ARC-Challenge (1,172) | OpenBookQA (500) |
| --- | ---: | ---: |
| Mistral three-zone plasmid − base | +8.48 [6.77, 10.24] | +5.40 [3.00, 7.87] |
| Mistral three-zone plasmid − B3 | +3.04 [1.99, 4.15] | +0.67 [−0.73, 2.13] |
| Mistral three-zone − per-layer plasmid | +0.51 [−0.37, 1.42] | +0.33 [−1.00, 1.60] |
| Mamba three-zone plasmid − base | +3.44 [2.08, 4.86] | +4.00 [1.87, 6.20] |
| Mamba three-zone plasmid − B3 | +2.33 [1.25, 3.41] | +1.53 [0.07, 3.07] |
| Mamba three-zone − per-layer plasmid | +1.34 [0.37, 2.33] | +2.00 [0.60, 3.40] |
| Mamba three-zone plasmid − five-shot | +0.11 [−1.68, 1.93] | −0.40 [−3.40, 2.60] |

The [bootstrap](../scripts/run_sparse6_3seed_lockin.py#L196) averages correctness over seeds for each item and resamples items. It conditions on these three runs. It does not quantify uncertainty over future seeds, hosts or task selection. Mistral's +8.476 pp item estimate and +8.4733 pp average of rounded seed gains round differently. The reports omit item arrays, so these intervals could be read but could not be regenerated. Treat the many comparisons as exploratory.

### What the newest controls change

- [Denoising audit][controls], seed 42. Mistral ARC gains were +5.80 pp for raw B3, +5.89 filtered, +4.44 filtered with output TopK, and +9.30 for the selected student. Mamba gains were +0.60, +1.79, +1.28 and +2.90. Filtering alone did not reproduce the full gain. Sparsifying output coordinates differs from sparsifying a learned hidden layer.
- **Direct supervision.** Mistral six-layer LoRA gained +16.81 pp on ARC and +12.60 pp on OpenBookQA across three seeds. [Mamba six-mixer LoRA](../results/kaggle/platonic-crispr-mamba-stage1a-7b-gga/) gained +11.09 and +9.40 pp at 300 steps, seed 42, with +0.75% PPL. Directly trained Mamba residual modules gained +14.68 and +13.80 pp with +24.55% PPL. The host can use residual corrections. The transfer gap alone cannot identify why imported corrections fall short.
- **Repeatability.** The selected noise variant changed on both hosts when seed 42 was repeated. ARC moved by 0.34 pp on Mistral and 0.85 pp on Mamba. Small differences require repeat runs.

## Issues to resolve before stronger claims

1. **Isolate donor identity.** B3 and the student both use the correct donor. Neither tests whether a different trained donor with the same task format would work as well. See the [proposed controls](literature.md#the-next-experiment).
2. **Measure the cost of changing basis.** In the Mamba report, native BF16 development accuracy was 69.83%, folded 70.83%, and three-zone with zero strength 70.33%. FP32 top-1 agreement was 99.7868%. Report paired test results against the exact zero-strength host as well as native. [Zone boundaries](../src/canonicalize.py#L454) still perform runtime transforms.
3. **Correct the residual label.** The per-layer path fits five folds. The three-zone paths in [Mistral](../scripts/run_sparse6_3seed_lockin.py#L477) and [Mamba](../scripts/run_mamba_cross_arch_7b.py#L850) subtract training-anchor states under the fitted zone maps. Calling this noise bank `oof_residual` overstates independence. Refit by fold or rename it. Validation anchors also estimate [filter weights](../src/gate4_plasmid.py#L2211), so reserve separate anchors for final alignment checks.
4. **Equalize selection.** The three-zone student gets 12 development candidates per seed versus six Mistral or five Mamba B3 candidates. Two Mistral seeds select the maximum student strength. Match search budgets, lock the schedule and use fresh evaluation data after repeated public-test comparisons.
5. **Preserve provenance.** The [audit script](../scripts/run_controls_ceilings_audit_7b.py#L1350) embeds historical 8.47 and 5.40 values in recovery ratios. Load them by run ID. The Mistral three-seed runner defaults to 256-token WikiText chunks while the audit and Mamba use 512. Compare PPL under identical windows and retain predictions, split hashes, checkpoint revisions, software versions and flags.
6. **Make reproduction routine.** The [Kaggle generator](../scripts/submit_kaggle.py) contains run-specific commands. The checked-in notebook, shell script and web experiment matrix cover earlier stages. Dependency ranges lack lockfiles and there is no checked-in CI workflow or top-level license. Add CPU tests, CLI smoke tests and report consistency checks to CI. Keep the workbench private because the server binds all interfaces and offers credential-backed actions.

[mis]: ../results/kaggle/platonic-crispr-sparse6-3seed-7b-gga/sparse6_3seed_7b_20261212T042242Z.json
[mam]: ../results/kaggle/platonic-crispr-mamba-3seed-7b-gga/mamba_cross_arch_7b_20261213T015547Z.json
[controls]: ../results/kaggle/platonic-crispr-audit-7b-gga/controls_ceilings_audit_7b_20261213T223103Z.json
