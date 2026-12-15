# Platonic CRISPR and the limits of portable skills

**Research thesis • 14 December 2026** • [GitHub repository](https://github.com/Njabulo55/platonic-crispr) • [PR 1](https://github.com/Njabulo55/platonic-crispr/pull/1)

**The first question is whether changing only the donor changes which rule the recipient follows.** The archive establishes a useful supervised intervention. Its strongest experiment still leaves several other channels for the task to enter the system. A convincing breakthrough would identify which operations an unfamiliar recipient can carry out before training on the new task.

| Reading order | Contents |
|---|---|
| [I and II • Scientific judgment and evidence](./01-evidence.md) | Reconstruction from source, configs, JSON and logs. Quantitative comparisons, chart and six-level evidence ledger. |
| [III • Literature and annotated bibliography](./02-literature.md) | Three linked reviews and prior-art matrices on transfer, acquisition and causal control. |
| [IV through VII • Theory and adversarial review](./03-theory.md) | Lower bounds, six rival explanations, information flow, acquisition, execution, composition and a falsifiable forecast of transfer. |
| VIII through X • This page | Experimental decisions, publication potential, recommendation and supplementary references. |
| [XI • Experimental Discovery Program Report (Phases 0–6)](./04-experimental-findings.md) | Completed local (3-seed) and RTX PRO 6000 (7B/8B) execution of Experiments 1–5, controls, falsifications, figures, and reproduction commands. |

### What changed after reviewing the evidence

The original motivation suggests finding a common coordinate system and building skill objects in it. Three observations changed my ranking. First, the selected Mamba configuration improves as average input cosine falls. Second, the compressed student can outperform direct donor evaluation while receiving new task-dependent training. Third, prior work already offers native weight writes from displacements, amortized context compilation and algebraic descriptions of causality. The remaining question is whether a small set of shared **future effects** is sufficient to predict and control unseen behavior. That conjecture has a plausible failure test even if the original intervention proves to be mostly QA calibration.

The proposed result has two levels. An empirical paper can establish or refute donor-specific transfer now. A stronger theoretical and experimental paper would predict which novel procedures succeed from measured primitive responses, then reverse a predicted failure by changing only the deficient observation or action. The second can proceed on synthetic systems even if the first fails.

## VIII  Experimental discovery program

### Common protocol

Freeze training, calibration, selection and test manifests separately. Draw new task secrets after checkpoint, generator, library and controller freeze. Record template, generator code and semantic-equivalence hashes alongside content hashes. Split by latent program equivalence where decidable, generator grammar, training lineage and architecture. Keep distinct evaluations for a new example, new rule in a known grammar, new grammar over known primitives, and a genuinely missing primitive. The last is a deliberate negative control. Holding out strings alone cannot exclude memorization of the procedure.

Cross same checkpoint, independent seed, unrelated Transformer and recurrent model. Include different widths and tokenizers in the final holdout, never use compatibility with a 4,096-dimensional basis as evidence for width transfer. A new host may receive only the predeclared task-independent onboarding budget. Distinguish reuse of an identical package, recalibration of task-independent host information and refitting a task-specific module. Save checksums before and after each condition. For all interventions include native, same implementation at zero strength, shuffled or random bridges, and the active method. Pair seeds, prompts and sample order wherever possible.

For results on items use paired differences and exact McNemar tests on discordant binary outcomes in a single run. For generalization average repeated formats within item and cluster by independently sampled rule or family. Resample crossed families and hosts if enough independent units exist. With only two or three hosts report each separately. Report all seeds separately, including same-seed reruns. Use a hierarchical model or cluster bootstrap for the intended population, with sensitivity to leaving out each family. Compare orders using paired interactions. Control familywise error for declared co-primary contrasts with Holm. Report estimates and intervals even for failures.

Choose an economically meaningful minimum gain or loss margin before seeing final outcomes using baseline variability, quality cost and serving constraints. A wide interval spanning zero is inconclusive. To support equivalence require the interval to lie inside both margins. For paired binary differences with discordance p and mean Δ, variance per item is p−Δ². A first design approximation for a two-sided 5% test and 80% power is n ≈ 7.85(p−Δ²)/Δ² independent items. At p=.20 and Δ=.03 that is roughly 1,740, before clustering or multiplicity. These are planning examples. Estimate discordance on a disjoint pilot, then lock sample size and stopping rules.

Resource estimates below count fits, prompts and model calls because hardware, padding and cache costs dominate extrapolation. They are proposed budgets, never observed runs. Evaluate a cheap screening stage first. Escalate only on a prespecified contrast or a clearly diagnosed lack of power.

### Experiment 1  Which channel carries the answer

**Hypothesis.** A task-specific donor causally controls the recipient's answer beyond generic QA tuning and task labels revealed during extraction.

Construct two balanced, learnable rules A and B on identical inputs with identical output vocabulary, difficulty and marginal frequencies. For instance show two randomly coded fields and a nuisance field. Rule A selects the transformed left field, B the transformed right field. Hide the rule name from the recipient and score agreement cases separately. Use matched training seeds, verify donor accuracy on new combinations, and evaluate conflicts where A and B demand different outputs. Use paraphrases and a free-generation version with no choices. A second ecological arm replaces the science donor with a competent matched-format donor from another subject.

**Cross donor identity with harvest labels.** Hold the same inputs, both candidate continuations, token weights, neutral prompts and strength fixed in a balanced label-blind arm. In a second arm deliberately make extraction weights follow either A or B independently of donor. Keep a common strength selected on unrelated tasks or lock it in advance. No recipient development labels may choose the rule. Also compare harvesting on common base states versus adapted trajectories. Adapted trajectories are themselves a path from donor to student. A wrong-subject comparison alone cannot discover leakage through extraction.

For each conflict item x use m = log p(yA|x) − log p(yB|x) on length-matched answers. Estimate the donor contrast by averaging m(A,h)−m(B,h) over harvest settings h, and the harvest contrast by averaging m(d,A)−m(d,B) over donors d. Report the interaction and sign-flip accuracy, including other or invalid responses. The strongest evidence is bidirectional correct switching under fixed neutral extraction and fresh generated answers. An always-A method cannot pass both directions.

**Controls and predictions.** Include B3, constant mean, output bias, random norm-matched module, within-site shuffled input–delta pairs matched by answer, position and norm, a same-answer different-rule donor and a no-adapter donor. Compare equal search budgets. A transported field predicts a donor contrast under blind harvest and loss after shuffling. Supervised leakage predicts a harvest contrast. Generic recalibration predicts common gains with little switching. A constant instruction vector can switch rules yet survive shuffling, so switching alone does not establish an input-dependent field. The evidence and program theories can explain switching only if rule information actually reaches them. Give an explicit rule interpreter the same public input for a positive control.

**Decision and budget.** Start with a single small independently trained pair, two donor fits, two blind banks plus a four-cell crossed extraction, and a few thousand paired prompts. B3 can screen donor effects before student fitting but its failure does not veto the student. Repeat across seeds and both large hosts only after verifying donor competence. If outcomes follow harvest alone, reframe as supervised student acquisition. If neither moves despite competent donors and a positive native control, pause claims for this route. If responses reliably follow the donor, proceed to identify what crossed.

### Experiment 2  Can evidence be acquired without a donor

**Hypothesis.** A frozen acquisition rule infers a new procedure from its specification and preserves the right uncertainty. Use finite-state transductions, modular affine maps, random parity, list algorithms and nested record edits. Hold out entire operation orders, recursion patterns and a grammar. Include independent random dictionaries that lack extrapolatable structure. Test description alone, demonstrations alone and their combination at zero, one, two, five and increasing support counts. Evaluate both identifiable examples and intentionally ambiguous support sets.

Cross inferred versus oracle program with external exact interpreter versus frozen neural executor. The four cells separate inference errors from execution errors without assuming their effects add. Supply correct, random, contradictory and paraphrased descriptions. Shuffle demonstration outputs while keeping marginals fixed. Compare enumerator, ridge or kernel regression, retrieved programs, nearest seen adapter, untrained and trained generators, task and function vectors, optimized ICL and cached ICL. Give each identical allowed evidence. Use a separate equal-compute comparison.

**Predictions.** The evidence model should preserve correct joint uncertainty on the parity pairs in Part III and obey calibrated prior shifts. A symbolic interpreter should excel on unseen lengths within its grammar. Retrieval should fail on novel random bindings when the correct library entry is absent. A generated native adapter may succeed within known families while collapsing on a held-out grammar. Context should preserve rare exceptions. A donor field has no source in the strict no-teacher arm. Prompt-induced fields qualify only with all calls charged. A feedback compiler predicts a gap between exact and neural executors correlated with primitive feasibility.

**Decision and budget.** Compare held-out joint log loss, exact execution, confidence, abstention and length extrapolation over roughly hundreds of independent programs with tens of queries each. Use CPU enumeration and a small frozen model first. Permit no new generator training in the screening round. Above-chance inference of genuinely unobserved random entries requires a leakage audit. If inference fails with an exact executor, improve the prior or request discriminating evidence. If oracle programs fail on the host, move to Experiment 3. If the interpreter dominates, retain it.

### Experiment 3  Can calibration predict a missing operation

**Hypothesis.** Reachable effects predict transfer better than geometry. Start with lookup, copy, branch and delayed binding over private randomized host records. Cross program and record swaps. Include the hidden-bit write and observable-bit rescue from Part IV. Expose an oracle state only as a diagnostic. Restrict the external channel to operation IDs and bounded success signals. Test a dummy host and an equally privileged symbolic executor. Never infer neural necessity merely from an external solver's lack of permission to see the table.

Estimate observers and response spectra on unrelated primitive histories. Select low-loss and high-loss tasks with matched base performance and reversed cosine ranking. Lock all predictions before measuring task execution. Compare residual-only, residual plus delay history, and where accessible recurrent-state or cache observation. Separately extend the action set. Perturb matched random directions and fit a nonlinear alternative using the same calibration budget. Test early, late and monotone schedules at equal intervention count. Compare teacher-forced and free rollouts to locate exposure shift.

**Predictions.** A fixed geometric field favors close correspondence. A feedback mechanism predicts that revealing the missing bit rescues observation failure while adding an independent writable direction rescues actuation failure. A static weight generator can solve the task if its updates bypass the restricted channel, so equalize allowed writes. A full interpreter with table access may solve every case and should be reported as an upper baseline. Context and evidence models can identify the same correct rule while failing to actuate it. An oracle observer that fails too implicates action limits or a mistaken contract.

**Decision and budget.** Compare held-out forecast error and rank correlation against base ability, CKA, Procrustes, state-decoding accuracy and energy. Require improvement on new programs and a predicted host-by-task crossover plus specific rescue before a mechanistic claim. Count paired nudges as 2 × directions × histories × hosts per site and scale. A pilot with 16 directions, 64 histories, two hosts and two scales costs 8,192 short continuations per site. Escalate from small models only if projections are stable across scales. A failure at large amplitude alone restricts the local theory. Failure in the linear regime with good measurement undermines the proposed shared tests.

### Experiment 4  Does the object compose and persist

**Hypothesis.** Typed programs predict when operations commute and when order determines the result. Train or onboard primitives separately. Test disjoint edits, read-after-write pairs, incompatible overwrites and chains with delayed consequences. Cross installation order and execution order. Evaluate after a full session restart, after removal and cache rebuild, and with distractor modules installed. Repeat with an unseen backbone. Freeze the package before onboarding it.

Compare vector addition, Theta or other latent merge where available, independent gates, a joint prompt, retrieved demonstrations, serial external interpreter and explicit feedback. Include oracle gates. Independent vector edits should work best on disjoint support. An evidence product handles independent data but cannot specify order by itself. An interpreter predicts exact order within its types. A feedback contract predicts increasing failures with horizon and concentration where protected and required responses overlap. Better gates alone should help selection but leave true chaining failures.

**Decision and budget.** Score both individual tasks while co-installed, joint exact success, order-sensitive output distance, refusal on conflict, cross-session consistency and recovery after removal. Start with four primitives, all 12 ordered distinct pairs, both directions of each counterfactual and 100 independently drawn inputs per ordered pair, then lengths beyond training. If only gating works, publish multiplexing. If long chains fail with good primitive scores, examine untested states and rare transitions before enlarging the module. If a shared package must change after onboarding each host, restrict portability claims.

### Experiment 5  Does it pay for itself

**Optimization and practical value.** Lock the strongest surviving method. Compare matched-local-target ridge, dense and TopK students, direct adapter copying where defined, B3, Ariadne-style native projection, Cross-LoRA, a GRAFT-like warm start, TiTok-style teacher distillation, retrieval and demonstrations selected by diversity, similarity and validation. Include cached prefixes and recurrent prefix state where feasible. Separate methods requiring a teacher, target labels, white-box reads or writes and black-box prompting. Report unavailable comparisons as inapplicable rather than zero.

Cross scratch, correct initialization, wrong-skill initialization and matched random initialization with 0, 1, 5, 10, 50 and 300 updates. Use identical trainable parameterizations, reset optimizer state, equalize data order, tune learning rates on separate families and include the fresh supervised residual. Evaluate both equal unique examples with repeated passes and equal compute with different examples. Compare five initialized steps against fifty scratch steps using a preregistered noninferiority margin and total acquisition costs. If shuffled initialization works just as well, the gain may come from generic conditioning.

Measure held-out exact accuracy, loss, generated validity, adaptation curve area against examples and accelerator seconds, peak memory, bytes per installed skill, throughput, latency and protected utility. Report the Pareto frontier across query volumes. A generated initialization predicts a leftward learning-curve shift. Cached ICL predicts small setup cost and strong low-volume performance. Memory should win on isolated exceptions. A reusable contract should improve amortization across host-task combinations. A single 300-step trace supplies earlier checkpoints for each initialization. Four initializations × three seeds × two hosts already implies 24 such traces per parameterization. Run only after the cheaper tests. If gains disappear once acquisition is charged, retain a narrow statistical result.

### Beyond multiple choice

| Held-out domain | Split and measurement | Mechanism challenged |
|---|---|---|
| Arithmetic and GSM8K-style generation | New equation graphs, quantities and distractors. Verify intermediate counterfactuals and exact answers | State persistence and multi-step computation |
| Code and algorithms | New primitive compositions, unseen lengths, hidden unit and property tests | Retrieval and shallow template fitting |
| Translation | Hold out language directions or grammars and inject randomized terminology. Check meaning, agreement and terminology separately | Tokenizer invariance and conflicts with prior knowledge |
| Structured edits | New schemas and field orders, exact parse and unchanged protected fields | Locality and order |
| Domain adaptation and factual memory | Fresh private records, later corrections, paraphrases and unrelated facts | Storage, provenance and deletion |
| Behavioral procedures | Delayed conditional rules, exception cases and reset across sessions | Routing, feedback and interference |

## IX  Originality and publication potential

**Established.** Orthogonal gauge changes, representation stitching, functional displacement regression, task arithmetic, adapter generation, task vectors, predictive-state models, intervention algebras, controllability, kernel regression and program synthesis all have precedent. Neither the least-squares solution nor the rank bound constitutes a discovery here. The existence of a transferable file is a systems property.

**An extension worth testing.** Cross donor identity with extraction supervision and measure conflict-conditioned answer switching. Combine that contrast with an identical zero-strength host, a frozen third-host transfer and free generation. This goes beyond a simple donor replacement because it separates two independent channels carrying the same labels. A careful null result would explain why apparently strong host gains can persist without task-specific transfer.

**A possible research contribution.** Predict the host-by-program success matrix from an independently measured shared response basis, then rescue failures using the particular observer or actuator predicted to be missing. Require generalization to held-out rule families, unseen architectures, different widths, a strict communication budget and an equally privileged symbolic baseline. Show that certification costs less than measuring every downstream task. This is a priority hypothesis. The literature search cannot establish first discovery.

**Premature claims** include a universal coordinate system, a new general learning paradigm, transfer of reasoning from two QA scores, donor-free acquisition from supervised extraction, a complete causal circuit from answer margins, or an advantage over optimized ICL. Keep large-model confirmation data untouched until the main contrasts are locked.

## X  Final recommendation

**Priority.** Study whether a small shared set of intervention outcomes predicts the feasibility of new procedures. Require a prospectively predicted failure and rescue. That finding would explain why improving representation similarity sometimes helps and sometimes hurts.

**Backup.** Persist the evidence itself in a typed, uncertainty-aware program and memory system. Compile only what each recipient already supports. Where this loses to cached support, keep the support. This route can deliver repeated-use value even if a common internal interface proves too expensive.

**First limited GPU allocation.** Run the blind two-rule donor swap in Experiment 1 on a small independent pair, with the four crossed extraction conditions as the first extension. Use shared candidate states, a fixed strength and conflicts scored in both directions. Do not spend the first allocation on a larger hypernetwork. If the answers follow the extraction labels, the next scientific problem is acquisition through that route. If they follow the donor and require the correct input pairing, the next problem is which causal effects survived transport.

### Supplementary bibliography and scope

The [annotated literature matrices](./02-literature.md) contain linked primary records, technical findings and limitations. The [audit](./01-evidence.md) links the source, PR, configuration, logs and reports. The following additional primary records locate the mathematical and architectural comparisons. Years refer to first arXiv posting. These are conceptual precedents, not evidence for the proposed result.

- [SliceGPT, 2024](https://arxiv.org/abs/2401.15024), [QuaRot, 2024](https://arxiv.org/abs/2404.00456) and [Git Re-Basin, 2022](https://arxiv.org/abs/2209.04836) distinguish within-model reparameterization from matching independently trained weights.

- [LoRA, 2021](https://arxiv.org/abs/2106.09685) constrains possible parameter updates. [Locating and Editing Factual Associations in GPT, 2022](https://arxiv.org/abs/2202.05262) illustrates why a targeted factual write is a narrower objective than procedure acquisition.

- [Neural Tangent Kernel, 2018](https://arxiv.org/abs/1806.07572) motivates a local response kernel. [DeepONet, 2019](https://arxiv.org/abs/1910.03193) and [Fourier Neural Operator, 2020](https://arxiv.org/abs/2010.08895) motivate learning a map between functions. Their operator-learning settings supply no guarantee that a finite probe battery identifies a neural skill.

- [Learning to learn by gradient descent by gradient descent, 2016](https://arxiv.org/abs/1606.04474) and [RL², 2016](https://arxiv.org/abs/1611.02779) illustrate how learning costs move into global optimization. [Implicit Bayesian inference, 2021](https://arxiv.org/abs/2111.02080) and [Non-Bayesian regression behavior, 2023](https://arxiv.org/abs/2306.15063) motivate the prior-shift experiment.

- [Sparsely-Gated Mixture-of-Experts, 2017](https://arxiv.org/abs/1701.06538), [Neural Episodic Control, 2017](https://arxiv.org/abs/1703.01988), [Learning without Forgetting, 2016](https://arxiv.org/abs/1606.09282) and [Progress and Compress, 2018](https://arxiv.org/abs/1805.06370) motivate separate controls for routing, retrieval, retention and consolidation.

- [Neural Ordinary Differential Equations, 2018](https://arxiv.org/abs/1806.07366) motivates checking when a continuous field approximation breaks under discrete decisions. [Unifying distillation and privileged information, 2015](https://arxiv.org/abs/1511.03643) motivates accounting for teacher access even when deployment uses a frozen host.

This is a selective research synthesis with full-text inspection concentrated on close competitors. Search endpoints were intermittently rate-limited. The Command-V OpenReview PDF returned 403. The archive lacked sufficient raw data for independent statistical replication. The theoretical claims are conditional derivations and the experiments are proposals. No repository changes, GPU jobs, new training or experimental implementation were undertaken.
