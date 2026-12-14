# Platonic CRISPR

**Can we teach one language model a skill, isolate what changed inside it, and give that change to a different model without fine-tuning the recipient?**

The aim is a removable module that changes how a model responds when a skill is useful and stays quiet elsewhere. The project calls this module a *plasmid* and its installation a *graft*. Both are metaphors for operations on neural networks.

The strongest evidence so far is improved multiple-choice science QA when transferring from Llama 3.1 8B to Mistral 7B v0.3. A smaller gain crosses from a Transformer to Falcon-Mamba 7B, a state-space model. **The open question is how much of that gain depends on the specific skill learned by the donor.**

[Audit and evidence](docs/audit.md) · [Related work and next experiments](docs/literature.md) · [Run archive](results/kaggle/)

## What moves between models?

Imagine asking the same question twice, once with a donor's task adapter enabled and once with it disabled. Inside one feed-forward layer, keep the input fixed. The difference in that layer's outputs is the signal the project tries to capture. A different input can call for a different correction.

1. **Learn the change.** Train a low-rank adapter (LoRA) on six Llama MLPs using ARC-Challenge and SciQ training examples. Record the adapted and original MLP outputs on the same states visited by the adapted donor.
2. **Match the models.** Run shared prompts through both models. Match layers and estimate how to translate their activations with orthogonal Procrustes maps, centering and scale. The three-zone variant shares a rotation across each depth range and changes coordinates at zone boundaries.
3. **Distill the correction.** Fit a small network per layer to predict the donor's output difference. Downweight directions that agree poorly across models, retain the strongest hidden features with TopK, and penalize changes on neutral prompts.
4. **Apply it to the host.** Read a host MLP or mixer input, translate it into donor coordinates, predict the correction and map it back. Add the scaled correction to the host sublayer output. Removing the hooks disables the correction.

For a host input $h$, the simplified update is

$$
y' = y + \alpha\, Q_{A\to B}\big(T_\ell(P_{B\to A}(h))\big).
$$

Here $P$ translates states, $T_\ell$ predicts the donor change, $Q$ translates **differences** without adding a mean, and $\alpha$ sets strength. In the three-zone runs the host weights are re-expressed in aligned coordinates. Identity rotations at the hooks still leave boundary transforms, scale factors and module computation.

**What “frozen” means here.** The transfer path takes no optimizer steps on the host backbone. Each host supplies activations for alignment and filter fitting. Labeled development questions select the module variant and strength. The experiments have yet to show that one unchanged module works across new hosts without calibration.

## What the saved runs show

Mean change from each host's own baseline over seeds 42, 123 and 777. Accuracy changes are percentage points (pp). WikiText-2 perplexity (PPL) changes are relative percentages, where lower is better.

| Host | Three-zone intervention | ARC-Challenge | OpenBookQA | PPL |
| --- | --- | ---: | ---: | ---: |
| [Mistral 7B v0.3][mis] | Uncompressed donor difference (B3) | +5.43 pp | +4.73 pp | +2.42% |
| Mistral 7B v0.3 | Distilled plasmid | **+8.47 pp** | **+5.40 pp** | +0.64% |
| [Falcon-Mamba 7B][mam] | Uncompressed donor difference (B3) | +1.11 pp | +2.47 pp | +1.23% |
| Falcon-Mamba 7B | Distilled plasmid | **+3.44 pp** | **+4.00 pp** | +0.61% |

B3 evaluates the donor MLP difference directly on mapped host states. The distilled module beats B3 on ARC for both hosts. On Mistral, the OpenBookQA difference is uncertain. On Falcon-Mamba, five-shot prompting alone gives +3.33 and +4.40 pp respectively, statistically indistinguishable from the graft in these comparisons.

[Direct host training][audit] gives larger gains. For example, 300-step six-layer Mistral LoRA averages +16.81 pp on ARC, with +8.81% PPL in a separate run using longer WikiText windows. These results leave open whether transfer saves compute, preserves unrelated skills broadly, or improves free-form reasoning.

## Inspect or run the project

Read the JSON reports above without downloading models. For local checks, use Python 3.10+ in a fresh environment at the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.run_sparse6_3seed_lockin --help
python -m scripts.run_mamba_cross_arch_7b --help
python -m scripts.run_controls_ceilings_audit_7b --help
```

The large runs require GPU resources, authorized local model snapshots, the benchmark files listed in [the loader](src/real_benchmarks.py), anchors and WikiText-2. The archive contains reports and some assets. It does not bundle the full weights, benchmark suite or trained module banks. See [Kaggle packaging](scripts/submit_kaggle.py) for the actual invocations and [the audit](docs/audit.md) for reproduction limits.

| Research question | Where to start |
| --- | --- |
| Does a rotation preserve a model's function? | [Rotated twin](scripts/run_tier0_control.py), [basis changes](src/canonicalize.py) |
| Does one coordinate system fit all depths? | [Gate 3](src/gate3_procrustes.py), [anchor collection](src/anchors.py) |
| How are donors, transcoders and grafts implemented? | [Benchmark training](src/real_benchmarks.py), [Gate 4](src/gate4_plasmid.py) |
| Can multiple skills coexist or survive weight encoding? | [Co-grafting](scripts/run_distinct_domain_cograft.py), [Theta experiments](scripts/run_theta_t1_t2.py) |
| How were the latest comparisons run? | [Mistral](scripts/run_sparse6_3seed_lockin.py), [Falcon-Mamba](scripts/run_mamba_cross_arch_7b.py), [controls](scripts/run_controls_ceilings_audit_7b.py) |

The [shell pipeline](scripts/run_pipeline.sh) and [YAML configurations](configs/) cover earlier experiments. The optional [web workbench](web/) runs with `npm install` and `npm run dev`. Keep it on a trusted network because its server can submit Kaggle jobs using configured credentials.

[mis]: results/kaggle/platonic-crispr-sparse6-3seed-7b-gga/sparse6_3seed_7b_20261212T042242Z.json
[mam]: results/kaggle/platonic-crispr-mamba-3seed-7b-gga/mamba_cross_arch_7b_20261213T015547Z.json
[audit]: results/kaggle/platonic-crispr-audit-7b-gga/controls_ceilings_audit_7b_20261213T223103Z.json
