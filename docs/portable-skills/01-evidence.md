# Platonic CRISPR evidence and scientific judgment

[Research overview and experimental program](./README.md)

**Research thesis · 14 December 2026** • [Njabulo55/platonic-crispr](https://github.com/Njabulo55/platonic-crispr) • Read-only analysis of archived runs. No new experiments.

## I  Executive scientific judgment

The strongest discovery is a separation between **imitating a change locally and making that change useful elsewhere**. A small network trained to approximate what a tuned Llama MLP does differently can outperform running the actual MLP difference inside a second model. This happens even when the second model uses recurrent state instead of attention. Exact imitation of the donor is therefore a questionable optimization target.

There are two live explanations. The student may preserve the useful part of an operation while suppressing directions the recipient misuses. Alternatively, weighted examples, regularization and development selection may construct a science answer scorer that works with almost any competent multiple-choice donor. The archive cannot distinguish them. My first investment would be an experiment where these explanations predict **opposite answers on the same inputs**.

My positive conjecture is restricted. A portable procedure specifies which distinctions to retain and how they should change the results of future operations. Each recipient must be able to read those distinctions and realize the changes at acceptable cost. The transferable object could be a short uncertain program over such operations. Its implementation might be a prompt, memory update, weight change or feedback controller. The scientific opportunity is to predict, before tuning on a new task, which parts of that program a particular model can realize.

One result should temper enthusiasm for a large generator. Five supervised steps on a fresh Falcon-Mamba residual module already gave a gain comparable in size to the whole transfer pipeline in one run. A compelling system must win on information, generalization, reuse or cost. The present experiments demonstrate none of these advantages conclusively.

## II  What moved between the models

### Scope and provenance

I inspected the [main snapshot](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8), [commit history](https://github.com/Njabulo55/platonic-crispr/commits/main/), both listed branches and [open PR 1](https://github.com/Njabulo55/platonic-crispr/pull/1). Its [audit](https://github.com/Njabulo55/platonic-crispr/blob/94720226db4ff6330feeffae0a6ae4e3ea8a8af3/docs/audit.md) and [literature review](https://github.com/Njabulo55/platonic-crispr/blob/94720226db4ff6330feeffae0a6ae4e3ea8a8af3/docs/literature.md) are valuable documentation at 9472022. Their CPU checks, 40 means and 24 selections are the PR author's validation. They are not another replication. The December 9–13 [run archive](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle) is primary evidence. Numbers below are recorded measurements or descriptive calculations from them. Raw benchmark files, individual correctness vectors for regenerating paired intervals and complete trained banks were unavailable for independent replay.

The sequence matters. Early commits fb11405 and 460f21f refine alignment. 4398a1e carries the cross-family refinement, 19e471b and db7f42e develop Theta, 870bcf9 adds boundary and trigger controls, df430db adds multi-token infrastructure, 5eafc81 and 264fe43 add Mamba and evidence. The [original README](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/README.md) describes an earlier research ambition.

### From symmetry to an empirical bridge

For row residuals x, let x′ = xQ with Q orthogonal. RMS normalization commutes with Q because it preserves squared norm. Absorb the learned diagonal gain into each consuming projection first. In row convention replace input W by QᵀW, output V by VQ, rotate output biases and embeddings, and transform the final readout inversely after gain folding. Untie shared storage where needed. Then each block produces its old result times Q by induction. LayerNorm centering additionally requires preserving the mean subspace or explicitly working in the centered subspace. At a zone change insert Q₁ᵀQ₂ on the skip path. Rounding, missed consumers and shared parameters matter. See [canonicalization](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/canonicalize.py#L148) and [boundaries](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/canonicalize.py#L454).

For anchor matrices B and A, minimizing ‖BQ−A‖² over orthogonal Q maximizes tr(QᵀBᵀA). If BᵀA = UΣVᵀ, take Q = UVᵀ. Null directions are undetermined. Later affine input maps use μA + s(b−μB)Q. Deltas transform without the translation. A fitted shift and scale do not automatically inherit the exact symmetry. Compare one pooled Q, several contiguous zones and individual Qₗ using held-out centered scores, explained variance and drift ‖Qₗ₊₁Qₗᵀ−I‖F/√(2d). Drift can reflect sampling noise in weak directions. Estimate split-half drift on the same layer before interpreting it as computation. [Solver](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/gate3_procrustes.py) • [Configurations](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/configs)

The [rotated twin](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-tier0-experiment) recovered a gain ratio of 1.000. This is a positive control with a known answer. The [DataDecide comparisons](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-tier1-experiment) and [direct delta runs](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-tier1b-tier2-dd) undermine a global gauge for independent networks. In the latter cross-corpus run raw cosine .909 became .622 centered. SmolLM2 to TinyLlama fell from .750 to .163, with PCA-256 R² −.402. Cross-corpus PCA alignment in the earlier log still left an interpolation barrier of 8.10. Weight interpolation also depends on hidden-unit identities and nonlinear symmetries, so a barrier alone cannot diagnose residual alignment.

### Synthetic transfer and composition

The [procedural task](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/synthetic_skill.py#L71) associates a trigger and semantic class with an output label. Four templates per noun yield 384 training prompts and 128 test prompts but only 32 distinct test nouns. Cluster uncertainty by noun. High accuracy can reflect binding an existing classifier to a novel code. A memorized arbitrary lookup and an unseen algorithm require different claims.

[Early learned grafts](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-tier1a-gate4) include a local PCA case with .2031 distilled versus .8906 supervised accuracy. [Direct isolation](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/scripts/run_direct_delta_isolation.py) removes the approximation by evaluating tuned and base donor sublayers on the same mapped host input. This isolates one error source, while leaving correspondence and state distribution unresolved. The [refined cross-family gate](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-tier2-gate35-gate45) remained below its criterion. A separate [earlier log](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-gate35-gate45/run_output.log) ends in a save-function TypeError. Treat it as incomplete.

In [Tier 1B](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-tier1b-cograft), one simultaneous setting yielded .461 and .484 with +51.17% perplexity. The [trigger rescue](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-option-a-cograft) reached .445 minimum dual accuracy. [Distinct domains](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-distinct-domain-cograft) reached .578 and .750. Trigger separation can alleviate routing conflicts. None requires applying one learned operation to the result of the other. [Structured JSON tasks](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/multitoken_skill.py) and the [7B runner](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/scripts/run_7b_multitoken.py) provide machinery for generation. I found no corresponding completed 7B structured-generation report in this snapshot. Scoring several tokens of a supplied answer is a different test.

[Theta T1 and T2](https://github.com/Njabulo55/platonic-crispr/tree/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-theta-t1-t2) test weight encoding. T1 head flat cosine rose .0078 to .1967 after canonicalization, but reconstructed B perplexity was 30.51 versus 20.38 and the canonical midpoint was 598. T2's best dense delta round trip retained 94.66% of measured gain. The best tested latent combination lost 5.46 accuracy points against direct addition despite better reported perplexity change. A codec can recover isolated points while warping chords between them. Even an invertible nonlinear encoder need not preserve sums. This evidence concerns specific banks and coefficients, not every Theta use or a proof that skills cannot compose. [Bridge](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/theta_bridge.py)

### Where the task information enters

1. **Supervised acquisition.** The [QA pipeline](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/real_benchmarks.py#L492) trains Llama 3.1 8B MLP LoRA. Six sites are 12, 16, 20, 24, 28 and 31. ARC and SciQ supply labels. ARC is upweighted by repetition. The Mamba log reports 6,286 rows after weighting, 600 development questions and 5,000/500 alignment anchors. A typical run draws 300 batches of eight with replacement. Choice loss uses four times byte-normalized continuation log likelihood plus a .25-weighted gold token NLL term.

2. **Local targets.** On the adapted trajectory collect uₗ and dₗ(u) = fₗ(W + ΔW,u) − fₗ(W,u), with ΔW = (α/r)BA per LoRA projection. Both evaluations see the same u. A full tuned-minus-base trajectory difference would also include all earlier state changes. [Harvesting](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/real_benchmarks.py#L675) uses gold and sampled distractor continuations weighted 1.5 and 1 per token. This gives labels another route into training through state selection and weighting, even if the donor were swapped.

3. **Recipient geometry.** Mistral 7B v0.3 uses the same six indices. Falcon-Mamba 7B has 64 layers. [The matcher](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/scripts/run_mamba_cross_arch_7b.py#L662) computes CKA diagnostics and maximizes Procrustes probe scores under monotonicity with a minimum gap of two, giving 34, 40, 46, 50, 52 and 54. All three widths are 4,096. A zone rotates several layers together. Identity maps inside that coordinate system still depend on fitted rotations, scale and means.

4. **Compression and regularization.** [Filter construction](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/gate4_plasmid.py#L2190) estimates donor principal axes V and clips corresponding validation correlations to [0,1]. The [student](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/gate4_plasmid.py#L2087) centers and RMS-normalizes u, applies V diag(rᵖ)Vᵀ, renormalizes, then uses an affine encoder, GELU, nonnegative Top64 of 1,024 and an affine decoder. This is empirical shrinkage. The classical optimal scalar linear estimator would use Cov(signal, observation)/Var(observation), which need not equal correlation.

5. **Another optimization.** [Regression](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/src/real_benchmarks.py#L825) minimizes weighted mean squared error to dₗ on corrupted task inputs plus .5 times mean squared output on corrupted neutral states. Defaults include 2,400 harvest examples, 2,500 neutral prompts and 1,500 AdamW updates per site per bank. Noise comes from scaled empirical errors or Gaussian perturbations. The latter “universal” variant still uses a recipient-dependent filter. The [Mistral runner](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/scripts/run_sparse6_3seed_lockin.py#L477) and [Mamba runner](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/scripts/run_mamba_cross_arch_7b.py#L850) use in-sample residuals for zones despite the out-of-fold name. A five-fold fit elsewhere on 5,000 centered anchors has rank at most 3,999 per training fold, leaving at least 97 unconstrained dimensions. This changes the noise comparison.

6. **Execution and selection.** Schematically add α ρₗ Tₗ(PₗuB) Qout to a host MLP or mixer output, with input map P, output rotation, scale matching and any configured norm limit. The next site sees the modified trajectory. B3 evaluates the actual donor difference in place of T. B1/B2 transport weights with residual and optionally neuron alignment. B4 trains the host. Development labels select noise and strength under a perplexity constraint. Disabling hooks removes the added function. Exact native behavior also requires restoring the original frame, precision and cache.

**Reusable today** are the donor checkpoint, its supervised update, donor-side examples and parts of the representation pipeline. Anchor responses, correspondence, reliability, noise estimates and selected strengths depend on the host. The published runs do not establish frozen-bank reuse. Six dense encoders and decoders total 50,362,368 learned scalars. With six 4,096 × 1,024 bases this is about 288 MiB at FP32 before other buffers and transforms. The sparse activations are scattered into a dense tensor. Count actual kernels before claiming sparse runtime savings.

### How large is the effect

[Three-seed Mistral](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-sparse6-3seed-7b-gga/sparse6_3seed_7b_20261212T042242Z.json) • [Three-seed Mamba](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-mamba-3seed-7b-gga/mamba_cross_arch_7b_20261213T015547Z.json) • [Diagnostic run](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-mamba-stage1a-7b-gga/mamba_stage1a_diag_7b_20261213T083442Z.json) • [Controls and ceilings](https://github.com/Njabulo55/platonic-crispr/blob/264fe439add8cc535e6ce99cb1957771b5a254e8/results/kaggle/platonic-crispr-audit-7b-gga/controls_ceilings_audit_7b_20261213T223103Z.json)

ARC-Challenge has 1,172 items and OpenBookQA 500. Base normalized accuracies are 54.35% and 44.40% on Mistral, 59.13% and 47.80% on Mamba. Gains below are percentage points with saved paired item intervals at 95%. Seeds are 42, 123 and 777.

| Contrast | ARC | OpenBookQA |
|---|---|---|
| Mistral student over base | +8.48 [6.77, 10.24] | +5.40 [3.00, 7.87] |
| Over B3 in same zones | +3.04 [1.99, 4.15] | +0.67 [−0.73, 2.13] |
| Over per-layer student | +0.51 [−0.37, 1.42] | +0.33 [−1.00, 1.60] |
| Mamba student over base | +3.44 [2.08, 4.86] | +4.00 [1.87, 6.20] |
| Over B3 in same zones | +2.33 [1.25, 3.41] | +1.53 [0.07, 3.07] |
| Over per-layer student | +1.34 [0.37, 2.33] | +2.00 [0.60, 3.40] |
| Over fixed five-shot | +0.11 [−1.68, 1.93] | −0.40 [−3.40, 2.60] |

The bootstrap averages correctness over seeds within each item and resamples items. It conditions on these runs. Per-seed ARC lifts were 8.70, 9.64, 7.08 and 2.99, 4.27, 3.07 respectively. Averaging rounded Mistral gains gives 8.4733 instead of the item estimate 8.476. Repeated use of these benchmarks during research, multiple comparisons and the absence of new hosts limit generalization. Overlap with zero does not establish equivalence.

**Recovery depends on the denominator.** Mistral matched six-site 300-step LoRA gained 16.8133 and 12.60, so recovery is about 50.4% and 42.9%. The audit embeds rounded historical numerators. WikiText perplexity rose 8.81% for LoRA and .64% for transfer under differing window defaults. On Mamba the audit's 19.75% is 2.90/14.68 in that run. Mixing the three-seed numerator with the one-seed supervised residual yields 23.46%. That residual increased perplexity 24.55% versus .61% on average for transfer. The six-site 300-step LoRA reference gained 11.09 at +.75% perplexity, implying a descriptive 31.0% recovery. Neither a ratio of gains nor a single training schedule measures a physical ceiling.

**The consequential control** is block C, step 5. A fresh supervised Mamba residual gained 3.84 [2.13, 5.63] and 5.00 at +1.09% perplexity with eight items per step and 17.15 reported training seconds. Five-step matched LoRA averaged only .57 and .40. Forty item draws are different from five demonstrations. Neither establishes a significant difference from the bank without paired repeated contrasts. Stage 1A's eight-site LoRA reached 13.57 and 15.40 at +.57% perplexity after 300 steps. The full 64-site version reached 16.89 and 18.20 at +5.35%. Adding two sites to the transferred system gave only +.43 ARC [−1.19, 1.96] over six in that run. More sites alone have little current support.

**Falcon-Mamba · ARC-Challenge gains over base**

Each full block represents approximately one percentage point. The numerical values are the reported gains. The runs differ in training budget and seed count.

| Method | Budget | ARC gain (pp) | Relative WikiText perplexity change |
|---|---|---|---|
| Five-shot prompt | Five fixed examples | `███▎` +3.33 | Unreported |
| Transferred student | Three seeds, trained donor and bank | `███▍` +3.44 | +0.61% |
| Mixer LoRA | Three seeds, 5 steps | `▋` +0.57 | −0.15% |
| Fresh residual | One seed, 5 steps | `███▉` +3.84 | +1.09% |
| Mixer LoRA | One seed, 300 steps | `███████████▏` +11.09 | +0.75% |
| Fresh residual | One seed, 300 steps | `██████████████▋` +14.68 | +24.55% |

Sources include the three-seed Mamba, Stage 1A and controls audit reports linked above. These comparisons do not adjust for example count, calibration or compute.

### Mechanistic clues and threats

**An inversion.** From Mamba phase1_atlas_and_geometry, the unweighted six-site validation cosine mean falls from .48570 to .46675 under zones, lower at five sites, while selected performance rises. A monotone model ranking by this particular average fails here. Zones also change output rotations, noise, filter and arithmetic. This comparison cannot isolate the effect of cosine. Donor self-graft development gains near 8.5–9.7 despite clean training delta R² near .45–.47 further suggest testing downstream sensitivity directly.

**Calibration.** The scorer sums continuation log probabilities and divides by UTF-8 bytes. Recomputing gains from rounded raw accuracy fields instead gives about +7.94/+2.80 on Mistral, +2.93/+1.07 on Mamba and +1.71/+.40 for Mamba five-shot. This is descriptive sensitivity without paired intervals. Test residual changes to answer length, frequency and distractor plausibility. The first five unique ARC examples in one prefix do not represent optimized ICL. Test exemplar selection and actual prefix retention.

**Confounds.** Native, folded and zoned zero-strength Mamba development accuracies were 69.83%, 70.83% and 70.33%. Compare each active method to its exact inactive twin and to native. The student has 12 development candidates against six or five for B3. Two Mistral choices hit the strength boundary. At seed 42 the denoising audit gives Mistral ARC 5.80 raw, 5.89 filtered, 4.44 output-sparsified and 9.30 student. Mamba gives .60, 1.79, 1.28 and 2.90. Hidden sparsity has no matched dense control here. Repeats switched noise choice and moved ARC by .34 and .85. Small advantages deserve replication.

**Collateral behavior.** Mean WinoGrande and PIQA changes are −.05 and +.71 points on Mistral, +.90 and −.14 on Mamba. Aggregate accuracy can conceal compensating harms. Save disagreement sets, predictive divergence and worst predeclared subgroups. No exact question match after normalization is weaker than evidence against paraphrase leakage or pretraining exposure.

### Evidence ledger

| Status | Defensible statement |
|---|---|
| Demonstrated in the archive | A trained, host-calibrated intervention raises normalized QA scores in these runs. Both ARC comparisons favor the student over B3. |
| Limited | Zone consistency may help Mamba. Five-shot is competitive. Small neutral changes cover only a few tests. |
| Plausible interpretation | Regularized regression suppresses harmful components or relearns a scoring heuristic. |
| Unsupported | Same frozen artifact across arbitrary widths, zero-label acquisition, superior cost, causal skill identity and independent composition. |
| Falsified within tested settings | One global rotation meeting the project's criteria, the tested Theta mixture matching direct-sum accuracy, and ranking these Mamba configurations solely by average input cosine. |
| Undecidable here | Which training examples supplied the lifted answers, whether a wrong donor works, whether the host learned a new procedure and whether a persistent module beats cached ICL. |
