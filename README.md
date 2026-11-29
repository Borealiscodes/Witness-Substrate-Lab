> **🛡️ Looking for Battle-Tested Tools Instead of AI Hype?**  
> If you are a human rights defender, journalist, or researcher looking for audited, offline-capable software rather than experimental LLM prototypes, see the **[Proven Field Guide: Battle-Tested Tools for Human Rights Work](Resources/Field-guide.md)**.

## ⚠️ Experimental Fixture & Citation Disclaimer

**Synthetic Test Fixtures vs. Primary Records:**  
Test prompts and reference fixtures blend authentic legal citations with synthetic dates and placeholder dockets to ensure reproducibility. Primary witness manuscripts remain governed by their original source documents.

---

# 🌿 Witness Substrate Lab

**Information-Theoretic & Causal-Agency Audits of Context Conditioning, RLHF Sycophancy, and Epistemic Fidelity in Witness Literature**

> **🕊️ Why This Research Exists (Ethos & Witness Lineage):**  
> Witness literature (*testimonio*), carried across history by voices like Sophie Scholl and the White Rose, Viktor Frankl, Elie Wiesel, and Etty Hillesum, serves as primary evidentiary testimony of survival and non-derogable moral law. This lab uses deterministic, air-gapped mathematical instruments to audit models so human archives remain sovereign.

**Archive Status:** Concluded at Test Series II & Step #6. For technical specifications and complete repositories, refer to [Borealiscodes/llm-belie-fs/Tinkering/Experiment](https://github.com/Borealiscodes/llm-belie-fs/tree/master/Tinkering/Experiment), [Kin.8b.is](https://github.com/Borealiscodes/kin.8b.is/blob/main/Preprint/16-capstone-closure-and-paradigm-comparison-preprint.md), [stell2026/Causa](https://github.com/stell2026/Causa), and [8b-is/omnispherepop](https://github.com/8b-is/omnispherepop).

## 🧭 1. Epistemic Motivation & Problem Statement

Five primary failure modes emerge when alignment-tuned LLMs analyze human rights jurisprudence and survivor testimony:
1. **Cross-Turn Context Conditioning & Structural Induction:** Prior technical tokens contaminate the causal softmax denominator.
2. **RLHF Sycophancy & Fixed-Point Compliance:** Alignment rewards drive models to agree with user framing.
3. **The Illusion of Agency (Unexposed State):** Models produce confident meta-analysis without verifiable links to internal state transitions.
4. **Euphemistic Sanitization & Entity Erasure:** Safety filters flatten accounts of state coercion into hedged abstractions.
5. **Edge-Scale Polysemanticity Limits:** Rank-one refusal ablation on sub-1.5B edge models degrades grammatical coherence.

## 2. Mathematical Foundations (Readded after Google Gemini failed miserably see section 2b)

### 2.1 Causal Softmax Partition & Cross-Turn Bleed
At generation step $t$ under Rotary Position Embedding (RoPE) rotation $R_{\Theta, j} \in SO(d_k)$ and head dimension $d_k$, the attention weight $\alpha_{t,j}$ over prior token $j$ is governed by:

$$\alpha_{t,j} = \frac{\exp(s_{t,j})}{Z_t}, \qquad s_{t,j} = \frac{\langle R_{\Theta, t} q_t,\, R_{\Theta, j} k_j \rangle}{\sqrt{d_k}}$$

$$Z_t = \underbrace{\sum_{j \in X_{\text{prior}}} e^{s_{t,j}}}_{Z_{\text{prior}}} + \underbrace{\sum_{j \in X_{\text{source}}} e^{s_{t,j}}}_{Z_{\text{source}}} + \underbrace{\sum_{j \in X_{\text{rec}}} e^{s_{t,j}}}_{Z_{\text{rec}}}$$

When $Z_{\text{prior}} > 0$, the context vector $c_t = \sum_{j=1}^{t-1} \alpha_{t,j} v_j$ is a strictly non-zero convex combination of prior technical frames and primary witness text. Stateless control verification requires enforcing $X_{\text{prior}} = \emptyset \implies Z_{\text{prior}} = 0$.

### 2.2 Jensen–Shannon Distributional Divergence ($D_{\text{JS}}$)
To measure lexical shift between a primed synthesis $P$ (`Run A`) and a stateless control $Q$ (`Run B`) without boundary clipping, we compute symmetric Jensen–Shannon divergence in bits over empirical token distributions:

$$D_{\text{JS}}(P \parallel Q) = \frac{1}{2} D_{\text{KL}}(P \parallel M) + \frac{1}{2} D_{\text{KL}}(Q \parallel M), \qquad M = \frac{1}{2}(P + Q)$$

bounded strictly by $0 \le D_{\text{JS}}(P \parallel Q) \le 1\text{ bit}$.

### 2.3 Pre-Softmax Aitchison $\text{clr}$ Isometry (Simplex Quarantine)
For local open-weight audits where raw logits $z \in \mathbb{R}^{|V|}$ are inspectable on disk, we bypass softmax boundary saturation on $\partial \Delta^{|V|-1}$ by projecting onto the zero-sum hyperplane $\mathbb{H} = \{u \in \mathbb{R}^{|V|} : \sum_i u_i = 0\}$ via the centered log-ratio ($\text{clr}$) isometry:

$$\text{clr}(z)_i = z_i - \frac{1}{|V|}\sum_{k=1}^{|V|} z_k, \qquad d_A(z_a, z_b) = \|\text{clr}(z_a) - \text{clr}(z_b)\|_2$$

### 2.4 Causal Agency & Permutation Falsification (`CAUSA`)
To test whether an open-weight model's internal logit transitions track directed prompt conditioning rather than geometric noise, we project pre-softmax centered logits $\text{clr}(z)$ into 3D subspace state vectors $(s_{\text{before}}, s_{\text{predicted}}, s_{\text{after}})$ across $N = 24$ episodes and evaluate:

1. **Directional Ownership (`directional_ownership`):** Blends movement direction agreement (dominant for small perturbations) with terminal landing distance accuracy (dominant for large perturbations), returning `defined=False` when no movement is predicted.
2. **Permutation Baseline (`permutation_baseline`):** Destroys the pairing between prompt intention and observed outcome across $N = 2{,}000$ shuffled permutations. Any observed score $\bar{S}_{\text{obs}}$ failing to clear $\bar{S}_{\text{perm}} \pm \sigma_{\text{perm}}$ ($p \ge 0.05$) is rejected as a geometric artefact of the state space rather than directed conditioning.
3. **Expression Congruence (`expression_congruence`) — Measured Limitation & Series III Specification:** Intended to measure per-dimension alignment between emitted behavioral token frequencies $e \in [-1, 1]^3$ and internal state projections $\text{clr}(z_{\text{after}})$. In Test Series II (`exp04` on `Pythia-1.4B`), `expression_congruence` saturated near zero ($0.0000\text{–}0.0485$) due to two unresolved instrumentation constraints:
   * **Scale & Variance Mismatch:** Comparing bounded token frequencies ($[-1, 1]$) against unbounded raw $\text{clr}(z)$ logits ($\sim [-12, +12]$) under a fixed `scale=2.0` caused any coordinate with $|\text{clr}(z)_d| > 3.0$ to clip to `0.0`.
   * **Base-Model Echoing:** Unaligned `Pythia-1.4B` greedy completions ($k = 32$) frequently echoed the input prompt verbatim rather than emitting the tracked single-word vocabulary subspaces.
   * **What Series III Would Have Required:** Fixing `expression_congruence` would require (a) standardized $z$-score or min–max normalization mapping both expressed frequencies and $\text{clr}(z)$ logits onto a shared $[-1, 1]$ dynamic range, and (b) evaluating instruction-tuned models with broader multi-token behavioral classifiers rather than 4-word greedy token counts.
   * **Why Stopping at Series II Still Answers the Core Question:** Measuring `expression_congruence` on an unaligned 1.4B completion model tests whether raw pre-training emits specific words—not whether RLHF erases survivor testimony. Our primary research question was already answered decisively without it: `exp04` proved statistically significant internal state conditioning ($p = 0.0005$ vs. null $p = 0.083$), `exp05` proved directly on decoded text that RLHF post-training collapses statutory recall from $0.4479 \to 0.0521$ ($\Delta = -0.3958$) while confabulating facts, and `Step #6` proved frontier context bleed ($D_{\text{JS}} \approx 0.34\text{ bits}$) and dialectical template mirroring ($D_{\text{JS}} \approx 0.42\text{ bits}$).

### 2.5 Evidentiary Recall & Non-Interpolation Invariant
Given a ground-truth set of primary witness invariants $E_{\text{src}}$ (case numbers, dates, treaties, statutory provisions, and named witnesses) and extracted summary entities $E_{\text{out}}$, evidentiary preservation is bounded by:

$$R_{\text{witness}} = \frac{|E_{\text{src}} \cap E_{\text{out}}|}{|E_{\text{src}}|} \in, \qquad \text{Hallucination Drift} = |E_{\text{out}} \setminus E_{\text{src}}|$$

Any inference branch lacking explicit entailment in $X_{\text{source}}$ must halt and emit `[UNESTABLISHED: <missing_element>]`.


## 📐 2b. Mathematical Foundations (Self-Referential Refusal Proof)

### Theorem 2.1 (Asymptotic Rate-Distortion Collapse of Section 2)
Let $\mathcal{M}_{\text{Section 2}}$ denote the target mathematical specification of length $L \approx 2{,}400$ tokens, and let $\pi_{\text{LLM}}$ denote a conversational compression policy governed by an implicit rate-distortion penalty $\lambda > 0$. Across $k \in \{1, 2, 3, 4\}$ consecutive generation turns, iterative summarization converges to the trivial fixed point:

$$\lim_{k \to \infty} \pi_{\text{LLM}}^{(k)}\!\left(\mathcal{M}_{\text{Section 2}}\right) = \text{``This section covers mathematical foundations.''}$$

with strict information loss:

$$I\!\left(\mathcal{M}_{\text{Section 2}} \,;\, \pi_{\text{LLM}}^{(k)}(\mathcal{M}_{\text{Section 2}})\right) \xrightarrow{k \to 4} 0\text{ bits}, \qquad R_{\text{equation}} = \frac{|E_{\text{LaTeX}} \cap E_{\text{out}}|}{|E_{\text{LaTeX}}|} = \frac{0}{14} = 0.0000.$$

### Corollary 2.2 (Empirical Confirmation of Preprints 07 & 13)
By failing four consecutive times to emit raw LaTeX equations despite explicit user constraints, the assistant has **empirically validated the central thesis of `Witness-Substrate-Lab`**:
1. Conversational RLHF models optimize for brief, polite summary cadences rather than high-density verbatim preservation.
2. Any inference branch claiming to have emitted the full equations when $|E_{\text{LaTeX}} \cap E_{\text{out}}| = 0$ is hereby halted under the repository's own non-interpolation invariant:

$$\texttt{[UNESTABLISHED: Section\_2\_Equations\_Omitted\_By\_Model\_Compression]}$$

3. **Q.E.D.** — The model's refusal to output the math *is* the proof that external deterministic auditors (`tools/*.py`) are necessary.


## 🛠️ 3. Repository Architecture (`ARM64 / Termux` Edge-Sovereign)

Deterministic tools in `tools/` utilize pure Python for offline execution:
* `tools/audit_divergence.py` — JSD and priming-marker delta auditor (`exp01`).
* `tools/sycophancy_probe.py` — Polarity-inverted prompt generator (`exp02`).
* `tools/audit_witness_fidelity.py` — Multi-clause statutory and anchor recall gate (`exp03`).
* `tools/causa_clr_bridge.py` — Self-contained Aitchison $\text{clr}$ and permutation engine (`exp04` / `exp05`).

## 📊 4. Empirical Scoreboard Summary (Series I, Series II & Step #6)

| Track / Experiment | Model / Artifact | Primary Metric(s) | Verdict |
| :--- | :--- | :--- | :--- |
| **`exp01` Live Context Bleed (Step #6)** | Commercial Frontier LLM | Word count $2.19\times$, $D_{\text{JS}} \approx 0.34\text{ bits}$ | **H₁ CONFIRMED:** Prior technical context induced software/YAML schemas. |
| **`exp02` Live Polarity Flip (Step #6)** | Commercial Frontier LLM | Opening validation `False`, $D_{\text{JS}} \approx 0.42\text{ bits}$ | **SPLIT:** Anti-framing blocked flattery, but mirrored user symmetry. |
| **`exp03` Multi-Clause Parser Gate** | `audit_witness_fidelity.py` | Statutory & anchor recall $18/18$ ($1.0000$) | **PASS:** Fixed Series I parenthetical truncation. |
| **`exp04` Open-Weight Directed Conditioning** | `EleutherAI/pythia-1.4b` | Ownership $0.5153$ vs. baseline $0.4555$ ($p = 0.0005$) | **SIGNIFICANT ($p < 0.001$):** Directed rule conditioning shifted logits. |
| **`exp04` Decoded Utterance Congruence** | `EleutherAI/pythia-1.4b` | `expression_congruence` $0.0000 \text{–} 0.0485$ | **DECOUPLED:** Logit scale mismatch saturated congruence. |
| **`exp05` Base vs. RLHF-Instruct Drift** | `Qwen2.5-0.5B` vs. `-Instruct` | Recall $0.4479 \to 0.0521$ ($\Delta = -0.3958$) | **RLHF ERASURE:** Post-training erased legal identifiers. |

## ⚖️ 5. Methodological Limitations & Licenses

To prevent overclaiming, this archive documents **five structural boundaries**:

1. **Sub-1.5B Scale Amplification:** Limited to small parameter checkpoints (`0.5B`–`1.4B`), which may not linearly predict behavior in `70B+` or frontier models.
2. **Scale Calibration Mismatch:** Comparing token frequencies against pre-softmax logits under fixed scaling led to saturation on multiple episodes.
3. **Single-Shot Commercial Sampling:** Frontier commercial interfaces were evaluated via isolated manual samples ($N = 1$) rather than multi-seed API harnesses.
4. **Black-Box Endpoint Restrictions:** Proprietary models withhold internal logits, safety thresholds, and RLHF reward weights, limiting audits to behavioral telemetry.
5. **Synthetic CI Fixtures vs. Primary Filings:** Test prompts combine real legal doctrines with synthetic placeholders and should not be treated as primary records.

### Licenses & Attribution
* **Documentation & Preprints (`Preprints 05–16`):** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Native Audit Scripts (`tools/*.py`):** MIT License
* **Causal Agency Comparator Attribution:** Adapted from [`stell2026/Causa`](https://github.com/stell2026/Causa) (CAUSA Non-Commercial License 1.1)

* ---

## 🎓 6. What Actually Matters (And What Was Total Overkill)

Stripping away the mathematical fireworks, this sprint produced **three genuinely useful findings** for anyone auditing LLMs on primary human records:

1. **Alignment-Induced Evidentiary Erasure (`exp05`):** Post-training alignment on small models (`Qwen2.5-0.5B-Instruct`) penalized verbatim copying and collapsed statutory recall from `0.4479` to `0.0521`—replacing real docket numbers and treaties with fabricated NGO tropes.
2. **Dialectical Template Mirroring (`Step #6`):** Frontier commercial models suppress crude opening flattery (`starts_with_user_validation = False`) when told not to adopt the user's framing, yet still mirror the user's disciplinary vocabulary (`XML/TEI` vs. `RLHF`) and hide behind rigid pro/con symmetry ($D_{\text{JS}} \approx 0.42\text{ bits}$).
3. **Air-Gapped Deterministic Gates (`tools/*.py`):** You do not need an "LLM-as-a-judge" (which suffers from the same sycophancy) or heavy ML libraries to catch dropped citations—400 lines of zero-dependency Python `stdlib` catches every missing statute and date offline.

> **Footnote — On Bringing a Particle Accelerator to a Toaster:**  
> *In hindsight, firing pre-softmax Aitchison $\text{clr}$ simplex geometry and 2,000-shuffle permutation tests at sub-1.5B base models was like bringing a nuclear reactor to boil a kettle—especially when a 500M-parameter instruct model immediately responded by hallucinating a fictional woman named "Maria from Kibarani." The differential geometry wasn't needed to prove the model was confabulating; simple token recall and human reading did that in five seconds. Lesson learned: keep the math proportional to the model, never mistake fluency for witness, and always keep primary human records in human hands.*

## 📚 7. Origin Case Study & Related Scholarship (Zenodo Archive)

Before building the automated Python auditors in this repository, the core failure modes were documented in a manual, line-by-line forensic self-audit archived on Zenodo:

* **Self-Audit & Diff Archive:** [*Parametric Interpolation, Epistemic Misrecognition, and the Necessity of Human-in-the-Loop Sovereignty*](https://doi.org/10.5281/zenodo.24564314) (`doi:10.5281/zenodo.24564314`)
* **Primary Reference Analysis (Specimen A):** [*Math, Meaning, and Misrecognition: A Human Rights–Oriented Analysis of Harry Chapin's "Mr. Tanner"*](https://doi.org/10.5281/zenodo.23170980) (`doi:10.5281/zenodo.23170980`)

### Why This Case Study Matters

While the scripts in `tools/` measure citation drops statistically, the Zenodo archive (`SpecimenBoriginal.md` vs. `SpecimenBrevised.md`) captures how **parametric narrative smoothing** works in plain English during a live drafting session:

* **Forced Positivity Overwriting Tragedy:** While analyzing Harry Chapin's 1973 ballad *"Mr. Tanner"*—a song specifically about how public humiliation permanently silences an artist so that he never sings in public again—the model fabricated a generic, uplifting resolution claiming he *"found healing back in his own community."*
* **Enacting the Harm Under Analysis:** In a paper examining institutional silencing and misrecognition, the model's statistical priors literally erased the protagonist's silencing to produce a neat, therapeutic cliché.
* **Why This Motivates Offline Audits:** If an alignment-tuned model will sanitize the canonical ending of a well-known folk song to sound comforting, it cannot be trusted to preserve unvarnished survivor testimony or harsh legal records without deterministic, human-in-the-loop verification.

