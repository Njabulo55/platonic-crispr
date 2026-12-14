# Where Platonic CRISPR stands · 14 December 2026

**The strongest research question is whether a removable network can carry a donor-specific, input-dependent correction across different kinds of language model.** The [saved evidence](audit.md) supports a useful intervention on two hosts. It leaves the origin of the gain unresolved.

This targeted review used OpenAlex searches for cross-model LoRA transfer, cross-architecture task vectors and skill transfer in residual streams, followed by reference tracing and checks against arXiv and proceedings records. It includes recent preprints. I examined the full texts of Ariadne, GRAFT, the heterogeneous portability audit and the activation-intervention paper, and used abstracts or publication records for the other comparisons. This is a qualitative comparison across different benchmarks and access assumptions. No priority claim or cross-paper ranking follows.

## The closest comparison

[Ariadne, October 2026 preprint, §§3–5](https://arxiv.org/html/2610.32581v1) already treats the effect of fine-tuning as the transferable object. It matches blocks, aligns residual states with local Procrustes maps and fits a native target weight update by closed-form ridge regression. Its language experiments use Qwen2.5 at different sizes. This substantially overlaps the central idea here.

| Question | Ariadne | Platonic CRISPR, current QA path |
| --- | --- | --- |
| What signal is captured? | Activation displacement between source checkpoints at matched blocks | Adapted minus base donor MLP output evaluated on the same adapted input |
| How does it reach the host? | Aligned displacements fitted into target projections | A learned nonlinear module predicts a correction at each selected host input |
| What gets deployed? | Updated target weights | Re-expressed backbone, zone boundaries and removable modules |
| What evidence is complementary? | Width and depth changes, instruction following and math within a language-model family | Cross-family transfer including Transformer to state-space mixer at equal width |
| What does construction require? | Representative paired calibration inputs in the default activation-based method | Task examples, trained donor, paired anchors, student optimization and labeled development selection |

A fair comparison should include both a ridge predictor using the **same local targets** and an Ariadne-style native projection update. The first isolates student nonlinearity. The second measures what the extra inference machinery buys. A linear layer readout attached at runtime is only the first control.

## Which parts have precedent?

| Prior work | Implication for this repository |
| --- | --- |
| [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) | Similar representation geometry motivates the search for correspondence. Neighbor agreement alone cannot show that a transported update causes the intended behavior. |
| [SliceGPT](https://arxiv.org/abs/2401.15024) and [QuaRot](https://arxiv.org/abs/2404.00456) | Function-preserving changes of coordinates within a model are established. The rotated-twin check tests implementation. Independent models pose a second problem of finding useful correspondences. |
| [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944) | Sparse networks already approximate MLP computations. Here the regression target is the change due to a task adapter. Test whether sparsity improves transfer over a dense student at matched capacity. |
| [Activation Space Interventions Can Be Transferred Between Large Language Models, ICML 2025](https://proceedings.mlr.press/v267/oozeer25a.html) | Learned activation maps can already move steering interventions between model families. Compare a fixed mean donor delta and a task-conditioned constant correction against the input-dependent student. |
| [Efficient Model Development through Fine-tuning Transfer, EMNLP 2025](https://doi.org/10.18653/v1/2025.emnlp-main.131) and [Cross-LoRA](https://arxiv.org/abs/2508.05232) | Direct parameter differences can work across related versions. Cross-LoRA projects adapter weights using aligned subspaces. Include direct copying where shapes permit and projected updates where corresponding projections exist. A Mamba mixer has no one-to-one Llama MLP counterpart. |
| [Transport and Merge](https://arxiv.org/abs/2602.05495) and [GRAFT](https://arxiv.org/html/2611.18638v1) | Activation-derived neuron correspondence and learned feature bridges already support heterogeneous reuse. GRAFT also retrieves adapters. Establish the value of a single transferred module before adding a router. |
| [TiTok, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c81ef831a8fa40d64b113238a4f71b32-Abstract-Conference.html) | Contrasting a source with and without LoRA also informs token-level distillation. Compare transfer quality per donor forward pass, target training step and inference token. |
| [On the Importance of Trivial Baselines](https://doi.org/10.5445/ir/1000197764) | Its related-model experiments report much weaker transfer for translation than multiple choice. A second science QA dataset helps establish domain consistency but still shares the answer-selection format. |
| [The Appeal and Reality of Recycling LoRAs](https://arxiv.org/abs/2602.12323) and [Rethinking Parameter Portability, December 2026 preprint](https://arxiv.org/html/2612.06865v1) | A gain after reuse can come from selection, calibration or task examples. The latter study compares the intended source to a trained near-task replacement. Its result motivates a control here, without predicting this repository's outcome. |

## The next experiment

**Primary question.** With the transfer procedure fixed, does the intended science donor outperform an equally trained donor from a different subject with the same answer format?

1. **Freeze the protocol.** Use the existing two hosts, six layers and three zones. Fix anchor IDs, development budget, module size, donor steps, candidate count and seeds. Reserve fresh questions before looking at any new scores. Keep the previous ARC and OpenBookQA tests for regression tracking.
2. **Change the donor.** Compare the correct donor, a trained wrong-subject MCQ donor, shuffled input–delta pairings within layer, a mean delta and the identical host at zero strength. Keep the harvest prompts fixed across donor swaps. Record donor competence and correction norms. Include a norm-matched comparison to separate magnitude from content.
3. **Change the predictor.** With donor and training pairs fixed, compare B3, ridge, dense and TopK students, plus the native update where feasible. Give all selectable methods the same development budget. Keep five-shot prompting and 300-step host LoRA as practical alternatives.
4. **Change the output format.** Pair new multiple-choice questions with short-answer versions, hide options, randomize answer order and score generation with a locked rubric. Measure unrelated tasks, identical WikiText windows, module storage, peak memory, training time and inference latency.
5. **Test reuse directly.** Freeze one student bank and move it to a third host with only unlabeled alignment. Report this separately from refitting the filter, noise model or student. Archive per-item predictions and per-seed differences.

Use correct-minus-wrong donor performance as the primary contrast. Report paired item intervals and seed variation separately. If both donors improve equally, the result supports a reusable QA intervention with uncertain subject specificity. If only the correct donor helps across formats, the evidence for a portable skill strengthens. If ridge matches TopK, prefer the simpler predictor unless removal, locality or cost measurements justify the added complexity.
