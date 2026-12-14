# IV to VII  Identifying and executing portable skills

[Research overview and experimental program](./README.md)

[Evidence and research judgment](./01-evidence.md) • [Annotated literature](./02-literature.md)

## IV  What is a portable capability

Begin with an environment, a family of tasks, public semantic observations, allowable interventions, horizon H, a resource budget and protected behaviors. These choices define the claim. Translation quality over a sentence, consistency over a dialogue and an exact unit test define different experiments. Hidden-state equality is unnecessary. Agreement on one final answer is insufficient.

Let D be a description, demonstrations and any allowed observations. Let B contain all public prior information, including pretrained weights, the generator, onboarding artifacts Aᵢ and a library of primitives. Host-specific calibration must be fixed before D is drawn. A stochastic acquisition rule produces S ∼ G(·|D,B). A compiler Cᵢ(S,Aᵢ) produces a policy, memory or parameter change. Evaluate the induced law of a complete transcript including relevant side effects under every admissible adaptive examiner e.

Define d(τ,σ) = sup over e of TV(Pτᵉ,Pσᵉ). Total variation bounds the difference in probability of every transcript event. It is a pseudometric on implementations. Identify implementations at distance zero. A successful compile keeps distance to the specified law within tolerance and meets resource and locality budgets. For open-ended tasks use a prespecified utility class in place of every event. Restricting tests weakens the claim.

**What must travel.** Given B, two specifications may share a code only if some common executable response serves them across all intended hosts. Under exact prediction and a fixed prior, the vector of posterior predictive laws for all future tests is sufficient. It is minimal up to one-to-one recoding on distinguishable classes. If any two vectors differ, a test witnesses the difference and a decoder of one identical code cannot be right on both. For approximate performance, pairwise closeness need not be transitive. Use a covering problem with explicit realizable centers.

**Why a single answer distribution is too small.** Choose a fair hidden bit once. One program emits it twice, another emits it and its complement. All one-position marginals agree. Equality of outputs separates the programs perfectly. A persistent object must preserve joint dependence across queries when the task shares latent variables. Sampling a fresh rule at every token destroys that dependence. Conversely, storing the entire demonstration set always preserves its information but earns no compression claim.

**Information lower bound.** Draw one of N equiprobable tasks, independent of B, with pairwise distances above 2ε. If the compiled law lies within ε of the right law with probability at least 1−δ, nearest-task decoding has error at most δ. For δ ≤ 1−1/N, Fano and data processing give

I(τ,D | B) ≥ I(τ,S | B) ≥ log₂ N − h₂(δ) − δ log₂(N−1).

Here I(τ,D | B) denotes mutual information between τ and D given B. The first inequality requires a Markov chain conditional on B. Additional teacher calls or calibration containing task information must be included. A fixed b-bit code supplies at most b bits. With inputs independent of the task, each deterministic K-way label contributes at most log₂ K bits. Task-selected inputs can also carry information. A random n-entry table over K values takes n log₂ K bits to specify exactly. After m distinct revealed entries, unseen entries still have Bayes accuracy 1/K. No generator can recover independent missing facts. A description can specify a new program by invoking a rich existing library. Zero demonstrations can still mean many bits of supervision.

**New knowledge versus elicitation.** Randomize the facts after all training. Intervene on only those facts and check the corresponding answers, including novel paraphrases, change. Success conditional on supplied facts shows storage or use. Performance on familiar facts after changing instructions may be elicitation. A fresh algorithmic rule with fixed known primitives tests a third phenomenon, new organization. Unlabeled observations identify rules only when the observational law depends on the rule. Label permutations with equal input distributions remain indistinguishable.

### A second obstruction after identification

Represent the host at a decision point by h, including cache, recurrent state, history and any allowed memory. Its observer exposes z = Oᵢ(h). Operation a demands a kernel Kₐ on the next public state and emitted events. The host has dynamics Pᵢ given a permitted action u. A compiler may choose a distribution q over actions given z and a. For one step define

εᵢ(z,a) = inf over feasible q, sup over h with Oᵢ(h)=z, TV(∫ Oᵢ#Pᵢ(·|h,u) q(du|z,a), Kₐ(·|z)).

The pushforward includes emitted events and observable harms. The action must work across all indistinguishable states. A pointwise solution for each hidden state is insufficient. In finite systems, if minima are attained, a table of such policies implements the contract to the worst local error provided the global budget permits that table. In continuous systems impose measurable selection or exhibit the controller. If internal random state persists, include it in the observer.

**Path bound.** Assume the domain remains closed under every allowed composition, conditional errors are uniform on reachable histories and both systems select the same action label on equal histories. Couple initial states maximally. Whenever still matched, maximally couple the next public transition. The probability of any disagreement is at most min(1, ε₀ + Σₜ εₜ) by a union bound. This bounds transcript TV. Add specification error by the triangle inequality. Average teacher-forced errors do not satisfy the assumptions. If the public process omits delayed effects, the proof ceases to apply.

**Fatal counterexample.** The desired operation writes bit a. The host writes u XOR b, where b is a private independent fair bit and no retry is possible. Each state admits a perfect write, but every observer-blind controller succeeds only half the time. Exposing b restores exact execution. This gives a testable prediction about adding state access even when representation similarity is unchanged. A second host with no writable channel at all defeats universal deployment even with perfect task identification.

### Four coordinate systems for the same local change

Let F return a vector of future semantic log odds or event probabilities over probe contexts. At a fixed rollout and small amplitude, δF ≈ Jθ δθ + Ju u. A weight perturbation creates a correlated schedule of activation changes. An unrestricted intervention schedule need not be induced by a single parameter change. For hₜ₊₁ = fₜ(hₜ,θ,uₜ), linearize to δhₜ₊₁ = Aₜδhₜ + Bₜuₜ + Gₜδθ. The response of an early write contains products of all later A matrices. Matching local deltas while ignoring these products can reverse the sign of the desired effect. In recurrent hosts include the latent state in h. The same instantaneous output may hide different future consequences.

Take a desired effect d and a positive metric W on observable changes. Use the local Fisher metric for predictive KL, or explicitly weight protected tests. Let J collect the allowable responses and R be a positive cost metric. Minimize ‖W¹ᐟ²(Ju−d)‖² + λuᵀRu. Differentiation gives

u* = (JᵀWJ + λR)⁻¹ JᵀWd, for λ > 0.

With L = W¹ᐟ²JR⁻¹ᐟ² and b = W¹ᐟ²d, the unregularized unreachable squared error is ‖(I−LL⁺)b‖². At positive λ each reachable left singular direction retains σ²/(σ²+λ) of its target amplitude. Tiny singular values indicate expensive effects. For hard linear locality Jprotected u = 0 restrict to a null-space basis first. A precise log-odds constraint avoids the softmax constant ambiguity. With full distributions the categorical Fisher matrix diag(p)−ppᵀ is singular and should be used on its support.

This predicts a useful failure mode. If input variance is concentrated on one coordinate while the loss depends on an orthogonal low-variance coordinate, a principal-component filter can improve average alignment while deleting all task signal. In the opposite case a large donor error in ker J changes no measured behavior. Test both constructions and vary amplitude to detect nonlinear failure. Weighted response matching is invariant to invertible reparameterizations when the action metric transforms with them. Euclidean minimum norm without transforming R is basis dependent.

The dual kernel LLᵀ lets one solve in probe space. The representer argument is elementary. Any component in ker L leaves predictions unchanged and raises a positive norm penalty. Thus a minimum-norm solution lies in the span of probe gradients. This is local regression with known precedents, not a universal learning theorem. New contexts require generalization of the response operator. Query-specific Jacobian solves are online computation and must be charged.

## V  Six rival explanations

These alternatives disagree about which information can be discarded. Each has a simple baseline that could defeat a more elaborate version.

### 1  Keep the context

The object is the full empirical support D. Index it by content or retain the host prefix state. Acquisition appends records, onboarding supplies a tokenizer and optional retriever, and execution uses attention or recurrent replay. Union with provenance composes independent examples. Conflicting instructions need arbitration. No new meta-training is required beyond a capable pretrained host. Storage grows with support. A shared Transformer prefix can save prefill but attention still reads it. A recurrent host can sometimes retain a fixed-size state. This favors exceptions and adaptive queries. Compare a quantized persistent code against cached, retrieved ICL under rare post-hoc probes. If raw support wins after full amortization, abandon a separate neural plasmid for that regime. The distinctive prediction is that small codes lose exceptions first.

### 2  Transfer evidence

For shared rules h store ℓ(h) = log p(D|h) modulo constants. A recipient with prior πᵢ uses qᵢ(h) ∝ πᵢ(h) exp ℓ(h). Extracting this from a teacher posterior requires dividing out its prior. Posterior log odds +2 can arise from prior +4 and evidence −2 or prior 0 and evidence +2. The recipient should update in opposite directions. For full-support priors equal normalized updates imply proportional likelihoods by taking pairwise odds. This is a minimal evidence statistic when future tests separate the relevant posterior mixtures.

A linear Gaussian library stores XᵀX/σ² and Xᵀy/σ². Add these to prior precision and precision-weighted mean, then solve. Storage O(d²), direct solve O(d³), no learned generator. Add conditionally independent disjoint evidence once. Track repeated records. Onboarding calibrates priors and likelihood semantics. A common normative answer requires a common prior or a determinate rule. Vary host priors independently of likelihoods. Under common likelihoods the shift in log odds must agree. A scalar host temperature predicts a rank-one host-by-contrast matrix of shifts. Residual interactions after held-out calibration reject that model. This extends Bayesian ICL with an explicit donor-prior intervention.

### 3  Transport the donor field

A skill is a vector field u ↦ Δf(u). Acquire it from adapted weights or, more speculatively, paired prompted and unprompted traces at corresponding query positions. Onboard with paired anchor maps and evaluate a learned student on each new state. This follows the repo, steering and Ariadne. Avoiding the trained donor via prompt differences still requires a competent teacher. Contextual state differences confound task with token positions and attention. Use matched-length neutral prefixes. Site costs scale with width and rank. Independent small edits approximately add. For smooth fields v,w the difference between applying v then w and the reverse starts at η²(Dw v−Dv w). This can vanish locally yet fail after discrete routing. Test whether a shuffled or constant delta retains gains under equal energy. If it does, input-conditional transport loses explanatory value.

### 4  Generate native weights

A host-conditioned hypernetwork predicts low-rank factors from text or examples and a host fingerprint. Learn it once across tasks and backbones with held-out query losses, optionally using adapter reconstruction. Onboard with a parameter schema and host embedding. Execute merged weights and retain exact originals for rollback. Cost is substantial global supervision, then one generator pass and about O(rd) storage per square projection. Disjoint slots can coexist. Shared writes cause interference. Existing Text-to-LoRA, Doc-to-LoRA and Theta work makes generation alone weak novelty. Hold out an architecture and an entire rule family jointly. Compare a nearest-neighbor adapter, random identifier and untrained generator. Collapse to retrieval on this split rejects the proposed extrapolation.

### 5  Synthesize a program outside the model

Infer a short typed program p minimizing description length plus demonstration error. A grammar, symbolic enumerator or pretrained proposer supplies the prior. Validate execution on examples and retain uncertainty among ties. Model onboarding may require only a text codec. Execute externally and return results through a tool channel. Composition is typed sequencing, branching and scoped memory. Search may grow exponentially with program length, while execution and storage can be tiny. Expect strong systematic generalization within the language and abrupt failure outside it. DreamCoder is a close precedent. If a host-free interpreter solves the task at the same cost, this explanation wins over a claim of neural transport. Include tasks with private host information to test the boundary.

### 6  Compile predicted consequences

A skill is a conditional policy over reproducible state transitions. Specify it by constraints on future tests, learn host observers and feasible actions once, and execute by feedback. Acquire its policy from a rule description, posterior over programs or teacher interventions. Costs scale with interface dimension, calibration and number of decision points. The key differentiator from program synthesis is a quantitative prediction of host-specific failure before seeing task labels. The key vulnerability is that no compact shared observer and controller may exist. Predict success on held-out compositions from primitive response measurements. Failure to beat a direct prompt or ridge predictor at matched cost weakens the case for learning the interface. The next section develops this hypothesis.

**Synthesis.** Evidence identifies what should happen. A program orders operations. A controller realizes them. Local fields and parameter edits are possible implementations of that controller. These become interchangeable only when they achieve the same future-test law on the chosen domain. Memory may dominate all of them when the evidence is incompressible.

## VI  A restricted unifying mechanism

### A portable specification with an executable contract

The proposed domain is a family of bounded procedures over shared semantic types. For example, a record transformation may read a field, apply a lookup, compare two values, branch and emit a verified record. A model joins this domain only for operations it can realize. Require a host-specific statement of accuracy, reachable states, horizon, allowed internal access and latency. Allow rejection. A model lacking arithmetic can join a subset without pretending to support the full language.

**Information flow**

```
Description, examples, optional teacher observations
              ↓  infer alternative rules and provenance
Portable package     rule distribution + typed operation graph
                     + facts + tests + allowed effects
              ↓  one frozen package for every recipient
Host observer → predictive state → choose next operation
      ↑                                  ↓
next semantic event ← frozen host ← host-specific action
      ↓
check expected consequences, stop or request more evidence
```

**Global work.** Choose public events such as completion of a field, binding of a variable or a verified reduction. Define a small language of legal interventions, probes, output codecs, reset semantics and resources. Establish types through external ground truth or counterfactual tasks. Predictive states are identifiable only up to equivalent encodings. Arbitrary rotations or permutations can remain even when the predictive process is identified. A common set of named tests fixes operational meaning. The optional meta-learner maps descriptions and sets of examples to candidate programs. Train on disjoint grammars and score held-out queries, including nonidentifiable cases requiring uncertainty. Keep an enumerator as an explicit alternative.

**Onboard one model.** Before drawing test tasks, collect task-independent histories and perturbations. Encode semantic events through the model's own tokenizer. Compare probabilities of complete strings or parsed events, summing over equivalent serializations when feasible. If only a canonical tokenization is scored, label the approximation. Include latency and failure to reach an event. Fit an observer from residuals, attention cache summaries or recurrent state to predicted outcomes of a fixed battery of short continuation experiments. For a black-box model only text actions are available, defining a separate access class.

Estimate a response matrix from paired, randomized positive and negative nudges to admissible sites. For a scalar probe, the centered finite difference [F(h,+ηv)−F(h,−ηv)]/(2η) estimates directional sensitivity under smoothness. Repeat across scales, contexts and delayed probes. Use shared random draws where possible. Learn a bounded action dictionary for each primitive conditional on observable state. A linear controller over precomputed coefficients is the initial baseline. One-time supervised primitive training counts as supervision. Avoid storing example solutions in the calibration set. Freeze the dictionary, observer, strength policy and refusal rule.

**Acquire a new capability.** Parse D into alternative typed programs and fact records, estimate their consistency and retain weights. Use only the demonstrations provided. If the posterior disagrees on important future inputs, request a distinguishing example by expected reduction in decision loss, or expose uncertainty if additional examples are forbidden. Zero-shot text can specify rule order. Unknown constants require evidence. A teacher can supply a trace or answers to bounded adaptive probes. Count them. A black-box transcript generally identifies an equivalence class, not the teacher's unique algorithm. No new donor training or per-task gradients occur in this proposed branch.

**Compile and execute.** Intersect the program's required effects with the recipient's certified abilities. For each state and operation, map its target test changes through the fixed action dictionary or the regularized inverse in Part IV. Reject expensive or unreachable actions. Store only the portable package and optional compiled coefficients across sessions. Sample a latent rule once per coherent task instance or propagate the full belief. After each semantic event update the observer and compare actual to predicted consequences. On failure, stop, fall back to disclosed retrieval or ask for more evidence. Report fallback quality separately. Rollback removes hooks, restores weights, invalidates caches and clears scoped memory. Already emitted text and external side effects cannot be undone by model rollback.

### A concrete example that separates the components

Let a recipient have private access to a newly randomized lookup T on n symbols. Let the learner receive a public permutation P and the description “look up the successor after permuting the input.” The intended program is T(P(x)). A plausible rival is P(T(x)). Choose examples on which they agree, then test where they differ. Preserve ambiguity when the wording is withheld. If wording fixes the order, both implementation and composition are testable with no labeled examples. A typed controller may ask the host to bind the current argument and invoke its lookup. It may never read the table directly. Changing only P should change only the program. Changing only T should change only the host result. Freshly sample both after freezing all components. A deterministic interpreter with the same lookup API is a mandatory competitor.

For genuine neural use, give the controller only bounded signals for selecting an operation and observing success. Let the host retain the argument and emit the answer. If the controller receives the full argument and returned value, it can effectively solve the entire task outside the model. That remains useful engineering but answers a different scientific question. Measure communication bits including continuous precision and timing. Test a dummy host, an observer-only decoder, a real interpreter and an intervention that breaks and then restores the host-held argument.

### How small could the interface be

Form a matrix H with rows for histories and columns for finite future action and observation tests, including protected outcomes. If a linear predictive state of dimension r suffices then H = ZV and rank H ≤ r. Conversely a rank-r factorization on the measured table only reconstructs those entries. Valid sequential prediction additionally requires closure under extending tests, normalization for positive-probability events and a realizable action policy. For a shared linear decoder stack matched test columns across hosts vertically. Approximate rank is then a necessary condition. A nonlinear code can evade that dimension bound. A finite-bit code still faces the distinguishability bound.

A constructive finite case uses r independent core tests. If every extended test “take a, see o, then run test j” has coefficient vector mₐₒⱼ in that basis, and immediate event o has vector mₐₒ, update state coordinate j by (mₐₒⱼᵀz)/(mₐₒᵀz). This is conditional probability. Small denominators amplify error. Hold out extensions and rare observations to check closure. A learned state update that reproduces only frequent prefixes can fail in composition. This is predictive-state theory applied to a proposed neural interface. The new empirical burden lies in finding a compact **controllable** basis with zero-task-label predictive value.

### A quantitative forecast beyond rank

For each host, estimate the weighted reachable projector Πᵢ from primitive responses in the same test coordinates. For a candidate task effect b, define loss fraction λᵢ(b) = ‖(I−Πᵢ)b‖²/‖b‖² for b ≠ 0. Report energy needed for the reachable part and repeat with regularized responses. A small loss is necessary for accurate local linear realization, never sufficient for execution. A large loss predicts failure only under the declared action set, linear regime and tested histories.

For orthogonal projectors and positive weights summing to one, write A = Σᵢ wᵢ(I−Πᵢ). Then bᵀAb is average unreachable energy and ker A is exactly the intersection of the reachable subspaces. Proof follows because each summand is a nonnegative squared norm. The bottom k eigenvectors minimize total average lost energy over orthonormal k-frames by expanding in the eigenbasis. Protect minority hosts by also reporting the maximum individual loss. Requiring identical response directions for every recipient can collapse the interface to zero. Conditional routing, longer action sequences or a richer observer are then substantive changes, each with measurable cost.

**Prospective prediction.** Two hosts with similar alignment cosine should separate on tasks demanding directions with different lost energy. Two poorly aligned hosts should agree on low-loss directions. Construct these contrasts before inspecting outcomes. A more stringent test predicts a crossover between two tasks on the same hosts. Compare with cosine, CKA, base competence, action norm and a model trained on historical task scores. The effect vector must come from the public specification or independent reference, never from a fitted recipient oracle. If b is available only after recipient training, this is retrospective diagnosis.

### Composition and locality

Combine independent evidence by multiplying compatible likelihoods with provenance checks. Combine procedures by composing kernels in the specified order. For independent skills require disjoint read and write sets, no shared hidden side effects, independent randomness and adequate resources. Then the product kernels commute by factorization. A write feeding another read intentionally breaks commutativity. Two writers requiring different values of the same immutable field have no joint solution without priority, extra state or a changed specification.

Measure both orders on identical inputs, individual performance with the other skill installed, and a held-out chained task neither skill can solve alone. Define behavioral interference as the loss change on A's domain after enabling B with A, relative to A alone. Define locality as a bound on protected conditional transcript divergence and worst-group utility loss. Define reversibility by comparing a reset, uninstalled model with the original under paired inputs and randomness. Control triggering separately from payload quality using oracle and learned gates. An operation graph is useful only if it beats independently prompted stages or buys verifiable isolation.

### How the five problems fit

| Problem | Proposed mechanism | Condition that would defeat it |
|---|---|---|
| A  Donor-free acquisition | Infer rules once and carry uncertainty and supplied facts | The rule remains ambiguous or a new primitive must be learned |
| B  Transfer gap | Match delayed effects under cost and locality, target missing state explicitly | The relevant effects are unreachable or require task-specific controller training |
| C  ICL | Persist a sufficient statistic, reuse search and avoid repeated evidence processing | Cached ICL is already sufficient and cheaper |
| D  Composition | Separate evidence fusion, routing, sequencing and conflict resolution | The operation library is not closed on reached states |
| E  Generality | One codec and controller per host against fixed shared tests | Test basis or calibration grows with every task or model pair |

With m models and t tasks, fitting one interface per host and one package per task costs O(mA + tG) at fixed library size. Instantiation, certification and evaluation may still cost O(mtC), and all-to-all transfer validation can be quadratic. A shared pivot reduces fits without proving transitivity. A new model joining an expanded primitive language may force old hosts to be recalibrated. Track basis dimension as a function of model count.

### Fair accounting against context

For a deployment over Q queries, report total cost in a common unit as a declared share of global training plus onboarding, acquisition, compiler work, selection, cache construction, Q times marginal inference and storage over time. Also report unamortized totals, accelerator time, memory, tokens, external calls, latency and labeled examples separately. Never turn different resources into one number without prices. Report existing sunk-cost and greenfield cases.

If fixed cost difference is ΔF and cached ICL costs cI versus cS per query, the package wins on cost when Q(cI−cS) > ΔF at comparable utility. With positive ΔF and cI ≤ cS there is no crossover. Prefix caching, recurrence, batching and retrieval can reverse the sign. A larger prior, verification or improved inference can beat a particular prompt, but Bayes-optimal prediction under the same information and proper loss cannot be beaten in expectation. Compression of a sufficient statistic can tie it. Count every failed search and hidden teacher example. The archive's 2,141 and 10,297 seconds are entire three-seed runners with different contents, unsuitable as marginal serving costs.

## VII  Adversarial review

**The strongest null is an ordinary interpreter.** A semantic interface might merely expose a tool API. If a symbolic executor matches it with identical access, the appropriate claim is modular programming. Require neural interventions to predict and mediate behavior beyond that baseline before claiming a new learning mechanism.

**A perfect certificate can be circular.** Testing all future programs costs as much as solving them. Restrict certification to short tests, then make independent long-horizon predictions. Treat any expansion after seeing failures as a new hypothesis. A complete transcript distribution is a definition of sufficiency, seldom a compact implementation.

**A projector can encode the solution.** Given a single fixed nonzero task vector t, any desired vector v can be produced by P = vtᵀ/‖t‖². A fitted projector's success therefore cannot identify information in t. Compare frozen maps across new tasks, matched random codes, direct vectors and parameterizations with identical initial output and effective optimization. Similarly, a compiler conditioned on a task ID can memorize the entire benchmark.

**A clean causal result can still be narrow.** An intervention may move an answer margin without implementing a reasoning step. Use same-answer different-rule donors, cases already correct, direct bias baselines and delayed side effects. Necessity tests can miss redundant paths. Sufficiency patches can leave the data manifold. Require both counterfactual swaps and recovery after targeted disruption.

**When to abandon the thesis.** If a frozen primitive battery cannot forecast new compositions beyond base competence, if predictive rank rises as fast as the number of tasks, if the controller requires seeing each target distribution or if equal-budget retrieval dominates, abandon a compact shared interface in that domain. The information lower bounds survive. The proposed engineering advantage does not.
